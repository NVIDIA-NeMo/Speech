# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep native codec outputs alive until audio EOS, across text transport closes."""
import sys
from functools import wraps
from types import MethodType


def bind_codec_output_lifetime(processor):
    if getattr(processor, '_easymagpie_connector_owned', False):
        return processor
    original = processor._update_streaming_request_state

    def update(self, state, request, prompt):
        # vLLM's text-stream close evicts an already parked output state. The
        # codec still owes decoded audio; its engine terminal owns retirement.
        if not request.resumable:
            return
        return original(state, request, prompt)

    processor._update_streaming_request_state = MethodType(update, processor)
    processor._easymagpie_connector_owned = True
    return processor


def install_codec_output_lifetime():
    from vllm_omni.engine import stage_init_utils

    original = stage_init_utils.build_llm_stage_output_processor
    if getattr(original, '_easymagpie_codec_lifetime', False):
        return

    @wraps(original)
    def build(plan, stage_vllm_config, *args, **kwargs):
        processor = original(plan, stage_vllm_config, *args, **kwargs)
        model = stage_vllm_config.model_config
        architectures = getattr(model.hf_config, 'architectures', ()) or ()
        stage = getattr(plan.replicas[0].metadata, 'model_stage', None)
        if processor is not None and (
            'EasyMagpieCodecForConditionalGeneration' in architectures or stage == 'easymagpie_codec'
        ):
            bind_codec_output_lifetime(processor)
            print('EASYMAGPIE_CODEC_OUTPUT_LIFETIME_ENABLED', stage, architectures, flush=True)
        return processor

    build._easymagpie_codec_lifetime = True
    stage_init_utils.build_llm_stage_output_processor = build
    # Some entrypoint modules import this factory before plugin initialization.
    for name, module in list(sys.modules.items()):
        if (
            name.startswith('vllm_omni.')
            and module is not None
            and getattr(module, 'build_llm_stage_output_processor', None) is original
        ):
            module.build_llm_stage_output_processor = build
