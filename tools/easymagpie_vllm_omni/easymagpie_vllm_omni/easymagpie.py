# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""vLLM registry adapter for converted EasyMagpieTTS artifacts."""

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from easymagpie_vllm_omni.config import estimate_speaker_prompt_len
from easymagpie_vllm_omni.multimodal import (
    EasyMagpieDummyInputsBuilder,
    EasyMagpieMultiModalProcessor,
    EasyMagpieProcessingInfo,
)
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    SupportsMambaPrefixCaching,
    SupportsMultiModal,
)
from vllm.model_executor.models.interfaces_base import VllmModelForTextGeneration
from vllm.model_executor.models.nemotron_h import NemotronHForCausalLM
from vllm.multimodal import MULTIMODAL_REGISTRY


@MULTIMODAL_REGISTRY.register_processor(
    EasyMagpieMultiModalProcessor,
    info=EasyMagpieProcessingInfo,
    dummy_inputs=EasyMagpieDummyInputsBuilder,
)
class EasyMagpieTTSForConditionalGeneration(
    VllmModelForTextGeneration,
    HasInnerState,
    IsHybrid,
    SupportsMambaPrefixCaching,
    SupportsMultiModal,
    nn.Module,
):
    """Expose the shared vLLM interface and construct the selected model.

    vLLM inspects the protocol signatures and capabilities before calling
    ``__new__``. The returned v1 or v2 instance implements inference.
    """

    requires_raw_input_tokens: bool = True
    get_mamba_state_dtype_from_config = NemotronHForCausalLM.get_mamba_state_dtype_from_config
    get_mamba_state_shape_from_config = NemotronHForCausalLM.get_mamba_state_shape_from_config
    get_mamba_state_copy_func = NemotronHForCausalLM.get_mamba_state_copy_func

    def __new__(cls, *, vllm_config: VllmConfig, prefix: str = ""):
        model_class = _model_class(vllm_config.model_config.hf_config)
        return model_class(vllm_config=vllm_config, prefix=prefix)

    estimate_prompt_len = staticmethod(estimate_speaker_prompt_len)

    @staticmethod
    def get_prompt_len(speaker_id: str, model_path: str, *, tokenize: Callable[[str], Iterable[int]]) -> int:
        """Return the selected model's prefill length for a named speaker."""
        hf_config = SimpleNamespace(**json.loads((Path(model_path) / "config.json").read_text()))
        return _model_class(hf_config).get_prompt_len(speaker_id, model_path, tokenize=tokenize)

    @staticmethod
    def audio_eos_stop_token_id(hf_config: Any) -> int:
        """Return the selected model's backbone stop token for audio EOS."""
        return _model_class(hf_config).audio_eos_stop_token_id(hf_config)


def _model_class(hf_config: Any):
    predictor = getattr(hf_config, "acoustic_predictor_type", "local_transformer")
    if predictor == "local_transformer":
        from easymagpie_vllm_omni.v1.model import EasyMagpieTTSForConditionalGeneration as EasyMagpieV1

        return EasyMagpieV1
    if predictor == "acoustic_codes_predictor":
        from easymagpie_vllm_omni.v2.model import EasyMagpieTTSForConditionalGeneration as EasyMagpieV2

        return EasyMagpieV2
    raise ValueError(f"Unsupported EasyMagpie acoustic_predictor_type: {predictor!r}")
