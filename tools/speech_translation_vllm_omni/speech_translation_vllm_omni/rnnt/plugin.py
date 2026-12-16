# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from functools import cache

from .checkpoint import MODEL_ARCH, MODEL_TYPE


@cache
def register_model() -> None:
    """Register the RNNT architecture and .nemo loader for the translation pipeline."""
    from pathlib import Path

    from transformers import AutoConfig, PretrainedConfig
    from vllm import ModelRegistry
    from vllm.model_executor.model_loader import BaseModelLoader, register_model_loader
    from vllm_omni.model_executor.models import OmniModelRegistry

    class RNNTConfig(PretrainedConfig):
        model_type = MODEL_TYPE

    @register_model_loader("nemo_rnnt")
    class RNNTLoader(BaseModelLoader):
        def download_model(self, model_config) -> None:
            Path(model_config.hf_config.checkpoint).resolve(strict=True)

        def load_weights(self, model, model_config) -> None:
            model.load_checkpoint()

    AutoConfig.register(MODEL_TYPE, RNNTConfig, exist_ok=True)
    for registry in (ModelRegistry, OmniModelRegistry):
        registry.register_model(MODEL_ARCH, f"{__package__}.model:{MODEL_ARCH}")
