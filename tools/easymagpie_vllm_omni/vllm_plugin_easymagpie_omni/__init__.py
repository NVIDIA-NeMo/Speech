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
"""Register EasyMagpieTTS models and pipeline with vLLM-Omni."""

_TARGET = "easymagpie_vllm_omni.easymagpie:EasyMagpieTTSForConditionalGeneration"
_ARCHS = ("EasyMagpieTTS", "EasyMagpieTTSForConditionalGeneration")
_CODEC_ARCH = "EasyMagpieCodecForConditionalGeneration"
_CODEC_TARGET = "easymagpie_vllm_omni.codec.model:EasyMagpieCodecForConditionalGeneration"


def register() -> None:
    """Register model architectures in both vLLM registries."""
    import os

    from easymagpie_vllm_omni.serving_defaults import configure_supported_runtime

    # General plugins can also be discovered while serving unrelated models.
    if 'EASYMAGPIE_FAST_TIMESTAMPS' in os.environ or 'easymagpie_omni' in os.environ.get('VLLM_PLUGINS', '').split(
        ','
    ):
        configure_supported_runtime()
    from easymagpie_vllm_omni.compat_latest import install_protocol_aliases

    install_protocol_aliases()
    from easymagpie_vllm_omni.codec.config import EasyMagpieCodecConfig
    from transformers import AutoConfig
    from vllm import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP, MambaModelConfig

    try:
        AutoConfig.register(EasyMagpieCodecConfig.model_type, EasyMagpieCodecConfig)
    except ValueError:
        # Plugin reloads may encounter the same model type already registered.
        pass
    MODELS_CONFIG_MAP.setdefault(_CODEC_ARCH, MambaModelConfig)

    registries = [ModelRegistry]
    omni_available = False
    try:
        from vllm_omni.model_executor.models import OmniModelRegistry

        registries.append(OmniModelRegistry)
        omni_available = True
    except Exception:
        # vllm_omni not installed — stock vLLM registration is enough.
        pass

    for registry in registries:
        for arch in _ARCHS:
            if arch not in registry.get_supported_archs():
                registry.register_model(arch, _TARGET)
        if _CODEC_ARCH not in registry.get_supported_archs():
            registry.register_model(_CODEC_ARCH, _CODEC_TARGET)

    if omni_available:
        from easymagpie_vllm_omni.compat_latest import install_omni_runtime_hooks

        install_omni_runtime_hooks()
        _register_pipeline()
        _register_streaming_compatibility()
        _register_serving_adapter()


def _register_streaming_compatibility() -> None:
    """Keep resumable turn boundaries distinct from request completion."""
    from easymagpie_vllm_omni.omni_compat import patch_streaming_lifecycle

    patch_streaming_lifecycle()
    from easymagpie_vllm_omni.timestamp_observer import patch_alignment_transport

    patch_alignment_transport()
    import os

    if os.environ.get("EASYMAGPIE_TIMESTAMP_PROFILE"):
        from easymagpie_vllm_omni.timestamp_profile import install_timestamp_profiling

        install_timestamp_profiling()

    # These upstream hooks are process-wide. Ordinary deployments must never
    # install them implicitly; the dedicated longform launcher opts in before
    # creating any engine or worker processes.
    if os.environ.get("EASYMAGPIE_ENABLE_LONGFORM") == "1":
        from easymagpie_vllm_omni.cfg import install_cfg_support

        install_cfg_support()


def _register_serving_adapter() -> None:
    """Install optional ``/v1/audio/speech`` support."""
    import logging

    try:
        from easymagpie_vllm_omni.serving_adapter import apply_serving_patches

        apply_serving_patches()
    except Exception:  # pragma: no cover - serving support is best-effort
        logging.getLogger(__name__).exception(
            "EasyMagpie: /v1/audio/speech serving support could not be installed "
            "(model + pipeline registration still succeeded)."
        )


def _register_pipeline() -> None:
    """Register the EasyMagpieTTS and standalone EasyMagpie LM pipelines."""
    from easymagpie_vllm_omni.pipeline import EASYMAGPIE_LM_PIPELINE, EASYMAGPIE_PIPELINE
    from vllm_omni.config.pipeline_registry import register_pipeline

    register_pipeline(EASYMAGPIE_PIPELINE)
    register_pipeline(EASYMAGPIE_LM_PIPELINE)
