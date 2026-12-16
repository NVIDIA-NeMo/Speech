# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from functools import cache

from . import RNNT_STAGE_ID, RNNT_SUBDIR
from .rnnt.checkpoint import MODEL_ARCH, MODEL_TYPE
from .rnnt.plugin import register_model


@cache
def register() -> None:
    from dataclasses import replace

    from transformers import AutoConfig
    from vllm import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP, MambaModelConfig
    from vllm_omni.config.pipeline_registry import register_pipeline
    from vllm_omni.config.stage_config import StageExecutionType, StagePipelineConfig
    from vllm_omni.entrypoints.openai.api_server import router
    from vllm_omni.model_executor.models import OmniModelRegistry

    from .serving import create_realtime_call
    from .tts.codec.config import EasyMagpieCodecConfig
    from .tts.omni_compat import patch_streaming_lifecycle
    from .tts.pipeline import EASYMAGPIE_PIPELINE

    register_model()
    codec_arch = "EasyMagpieCodecForConditionalGeneration"
    AutoConfig.register(EasyMagpieCodecConfig.model_type, EasyMagpieCodecConfig, exist_ok=True)
    MODELS_CONFIG_MAP.setdefault(codec_arch, MambaModelConfig)
    talker_arch = "EasyMagpieTTSForConditionalGeneration"
    for registry in (ModelRegistry, OmniModelRegistry):
        registry.register_model(talker_arch, f"{__package__}.tts.easymagpie:{talker_arch}")
        registry.register_model(codec_arch, f"{__package__}.tts.codec.model:{codec_arch}")
    patch_streaming_lifecycle()

    rnnt = StagePipelineConfig(
        stage_id=RNNT_STAGE_ID,
        model_stage=MODEL_TYPE,
        model_arch=MODEL_ARCH,
        model_subdir=RNNT_SUBDIR,
        execution_type=StageExecutionType.LLM_GENERATION,
        engine_output_type="text",
    )
    register_pipeline(
        replace(
            EASYMAGPIE_PIPELINE,
            model_type="rnnt_easymagpie",
            hf_architectures=(),
            stages=(*EASYMAGPIE_PIPELINE.stages, rnnt),
        )
    )
    router.add_api_route("/v1/realtime/calls", create_realtime_call, methods=["POST"], status_code=201)
