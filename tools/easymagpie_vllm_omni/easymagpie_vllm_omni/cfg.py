# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Native acoustic CFG using vLLM-Omni's synchronized companion requests."""
from __future__ import annotations

import copy
import functools
import math

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def validate_cfg_scale(scale):
    scale = float(scale)
    if not math.isfinite(scale) or scale < 1:
        raise ValueError("cfg_scale must be finite and at least 1 (1 disables guidance)")
    return scale


def install_cfg_support():
    """Use upstream pair scheduling and retain omni metadata on our companion requests."""
    from vllm.v1.engine.input_processor import InputProcessor
    from vllm_omni.engine.async_engine_utils import upgrade_to_omni_request
    from vllm_omni.model_executor.models.audex.cfg import apply_cfg_patches

    apply_cfg_patches()
    original = InputProcessor.process_inputs
    if getattr(original, "_easymagpie_cfg_metadata", False):
        return

    @functools.wraps(original)
    def process_inputs(self, *args, **kwargs):
        request = original(self, *args, **kwargs)
        prompt = kwargs.get("prompt")
        info = prompt.get("additional_information", {}) if isinstance(prompt, dict) else {}
        if info.get("cfg_role") == "uncond":
            # vLLM-Omni 0.26 upgrades ordinary requests after processing, but
            # its companion path omits that step. Preserve speaker, language,
            # target text, and pair metadata before final-stage tagging.
            request = upgrade_to_omni_request(request, prompt)
        return request

    process_inputs._easymagpie_cfg_metadata = True
    InputProcessor.process_inputs = process_inputs


def expand_cfg_prompts(prompt, sampling_params):
    """Create a hidden, length-matched unconditional request; ordinary requests are unchanged."""
    from vllm_omni.model_executor.stage_input_processors.bagel import ExpandedPrompt

    extra = getattr(sampling_params, "extra_args", None) or {}
    scale = validate_cfg_scale(extra.get("cfg_scale", 1))
    if scale == 1:
        return []
    if extra.get("cfg_role") != "cond" or not extra.get("cfg_pair_id") or not isinstance(prompt, dict):
        raise ValueError("Guided requests require a conditional role, pair ID, and token prompt")
    companion = copy.deepcopy(prompt)
    info = companion.setdefault("additional_information", {})
    info.update(cfg_role="uncond", cfg_scale=scale, cfg_pair_id=extra["cfg_pair_id"])
    return [
        ExpandedPrompt(
            prompt=companion,
            role="uncond",
            request_id_suffix="__cfg_uncond",
            sampling_params_override={
                "extra_args": dict(cfg_scale=scale, cfg_role="uncond", cfg_pair_id=extra["cfg_pair_id"])
            },
        )
    ]


def collect_cfg_pairs(query_info, predicted_indices):
    """Reject missing/desynchronized companions rather than silently running unguided."""
    groups = {}
    for index in predicted_indices:
        info = query_info.get(index)
        if info is None:
            continue
        pair_id, role, scale = info
        roles = groups.setdefault(pair_id, {})
        if role in roles:
            raise RuntimeError("Duplicate CFG role in one model step")
        roles[role] = (index, scale)
    pairs = []
    for roles in groups.values():
        if set(roles) != {"cond", "uncond"}:
            raise RuntimeError("CFG companions must decode the same position in the same model step")
        cond, scale = roles["cond"]
        uncond, other_scale = roles["uncond"]
        if scale != other_scale:
            raise RuntimeError("CFG companions have different guidance scales")
        pairs.append((cond, uncond, scale))
    return pairs


def blend_cfg_logits(logits: torch.Tensor, pairs):
    if not pairs:
        return logits
    result = logits.float().clone()
    for cond, uncond, scale in pairs:
        guided = result[uncond] + validate_cfg_scale(scale) * (result[cond] - result[uncond])
        result[cond] = guided
        result[uncond] = guided
    return result


def synchronize_cfg_codes(codes, pairs):
    for cond, uncond, _ in pairs:
        codes[uncond] = codes[cond]
    return codes
