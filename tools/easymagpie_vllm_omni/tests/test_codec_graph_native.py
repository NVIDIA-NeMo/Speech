# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for native codec graph warmup on current vLLM metadata."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('vllm')
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA runtime required')


def test_uniform_warmup_metadata_keeps_native_routing():
    from easymagpie_vllm_omni.codec.cuda_graph import uniform_codec_metadata

    meta = uniform_codec_metadata(4, 6, torch.device('cuda'))
    assert (meta.num_prefills, meta.num_prefill_tokens, meta.num_decodes, meta.num_reqs) == (4, 24, 0, 4)
    assert meta.codec_uniform and meta.codec_max_query_len == 6
    assert meta.state_indices_tensor_p.tolist() == [0, 1, 2, 3]
    assert meta.query_start_loc_p.tolist() == [0, 6, 12, 18, 24]
    assert meta.has_initial_states_p.tolist() == [False] * 4
    assert meta.seq_lens.tolist() == [6] * 4


@pytest.mark.parametrize('descending', [False, True])
def test_native_worker_warms_only_configured_capacity(monkeypatch, descending):
    from easymagpie_vllm_omni.worker_v2 import EasyMagpieCodecGPUGenerationWorker, GPUGenerationWorker

    sentinel = object()
    monkeypatch.setattr(GPUGenerationWorker, 'compile_or_warm_up_model', lambda self: sentinel)
    calls = []

    def warm(batches, frames, *, descending=False):
        assert torch.is_inference_mode_enabled()
        calls.append((list(batches), frames, descending))
        return {'enabled': True}

    worker = object.__new__(EasyMagpieCodecGPUGenerationWorker)
    worker.model_runner = SimpleNamespace(
        get_model=lambda: SimpleNamespace(prewarm_codec_graphs=warm),
        vllm_config=SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=8)),
    )
    monkeypatch.setenv('EASYMAGPIE_VLLM_CODEC_CUDA_GRAPHS', '1')
    monkeypatch.setenv('EASYMAGPIE_VLLM_CODEC_GRAPH_MAX_BATCH', '32')
    monkeypatch.setenv('EASYMAGPIE_VLLM_CODEC_GRAPH_FRAMES', '1,6,8')
    monkeypatch.setenv('EASYMAGPIE_VLLM_CODEC_GRAPH_WARM_DESCENDING', str(int(descending)))
    assert worker.compile_or_warm_up_model() is sentinel
    assert calls == [(list(range(1, 9)), (1, 6, 8), descending)]
    calls.clear()
    monkeypatch.setenv('EASYMAGPIE_VLLM_CODEC_CUDA_GRAPHS', '0')
    assert worker.compile_or_warm_up_model() is sentinel
    assert not calls
