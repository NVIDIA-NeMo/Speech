# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Workers for Omni's native MRv2 lifecycle, without legacy runner patches."""
from contextlib import contextmanager

from vllm.sampling_params import SamplingParams
from vllm_omni.worker.gpu_ar_worker import GPUARWorker
from vllm_omni.worker.gpu_generation_worker import GPUGenerationWorker


@contextmanager
def control_sampler_warmup(vocabulary):
    """Bound synthetic profiling requests, restoring the native factory afterward."""
    descriptor = SamplingParams.__dict__['for_sampler_warmup']
    original = SamplingParams.for_sampler_warmup

    def bounded(cls, *args, **kwargs):
        params = original(*args, **kwargs)
        for name in ('logprobs', 'prompt_logprobs'):
            count = getattr(params, name, None)
            if count is not None:
                setattr(params, name, vocabulary if count < 0 else min(count, vocabulary))
        return params

    SamplingParams.for_sampler_warmup = classmethod(bounded)
    try:
        yield
    finally:
        SamplingParams.for_sampler_warmup = descriptor


class EasyMagpieGPUARWorker(GPUARWorker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._control_vocab = int(self.model_config.hf_config.vocab_size)
        limit = self.model_config.max_logprobs
        self.model_config.max_logprobs = self._control_vocab if limit < 0 else min(limit, self._control_vocab)

    def determine_available_memory(self, *args, **kwargs):
        with control_sampler_warmup(self._control_vocab):
            return super().determine_available_memory(*args, **kwargs)

    def _compile_or_warm_up_model(self, *args, **kwargs):
        with control_sampler_warmup(self._control_vocab):
            return super()._compile_or_warm_up_model(*args, **kwargs)


class EasyMagpieCodecGPUGenerationWorker(GPUGenerationWorker):
    from easymagpie_vllm_omni.codec_runner_v2 import EasyMagpieCodecModelRunner as model_runner_cls
