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
"""vLLM registry entry point for converted EasyMagpieTTS models."""

from easymagpie_vllm_omni.v1.model import EasyMagpieTTSForConditionalGeneration as EasyMagpieV1
from vllm.config import VllmConfig


class EasyMagpieTTSForConditionalGeneration(EasyMagpieV1):
    """Expose the shared vLLM model interface and select the implementation at load."""

    def __new__(cls, *, vllm_config: VllmConfig, prefix: str = ""):
        hf_config = vllm_config.model_config.hf_config
        predictor = getattr(hf_config, "acoustic_predictor_type", "local_transformer")
        if predictor == "local_transformer":
            return EasyMagpieV1(vllm_config=vllm_config, prefix=prefix)
        if predictor == "acoustic_codes_predictor":
            from easymagpie_vllm_omni.v2.model import EasyMagpieTTSForConditionalGeneration as EasyMagpieV2

            return EasyMagpieV2(vllm_config=vllm_config, prefix=prefix)
        raise ValueError(f"Unsupported EasyMagpie acoustic_predictor_type: {predictor!r}")
