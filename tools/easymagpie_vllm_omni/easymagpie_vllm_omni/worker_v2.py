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
    import os as _os

    if _os.environ.get('EASYMAGPIE_CHUNK_TIMESTAMP_HEAD') == '1':
        from easymagpie_vllm_omni.chunk_timestamp_runner import ChunkTimestampARModelRunner as model_runner_cls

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

    def compile_or_warm_up_model(self, *args, **kwargs):
        result = super().compile_or_warm_up_model(*args, **kwargs)
        import os

        if os.environ.get('EASYMAGPIE_VLLM_CODEC_CUDA_GRAPHS') == '1':
            import torch

            with torch.inference_mode():
                model = self.model_runner.get_model()
                maximum = min(
                    int(os.environ.get('EASYMAGPIE_VLLM_CODEC_GRAPH_MAX_BATCH', '32')),
                    self.model_runner.vllm_config.scheduler_config.max_num_seqs,
                )
                frames = tuple(
                    int(value) for value in os.environ.get('EASYMAGPIE_VLLM_CODEC_GRAPH_FRAMES', '1,6,8').split(',')
                )
                status = model.prewarm_codec_graphs(
                    range(1, maximum + 1),
                    frames,
                    descending=os.environ.get('EASYMAGPIE_VLLM_CODEC_GRAPH_WARM_DESCENDING', '0') == '1',
                )
            print('NATIVE_CODEC_GRAPHS_PREWARMED', status, flush=True)
        return result
