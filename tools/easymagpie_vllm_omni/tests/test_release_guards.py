# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch


def _model():
    import easymagpie_vllm_omni.easymagpie as m

    model = m.EasyMagpieTTSForConditionalGeneration.__new__(m.EasyMagpieTTSForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.vllm_config = NS(
        compilation_config=NS(cudagraph_mode=m.CUDAGraphMode.FULL, cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32])
    )
    return m, model


@pytest.mark.parametrize('supported', [True, False])
def test_sparse_sampling_accepts_owned_gpu_and_native_dispatch(supported):
    m, model = _model()
    starts = torch.tensor([0, 1, 5, 6], device='cuda', dtype=torch.int32)
    meta = {'attention': NS(max_query_len=4, query_start_loc=starts)}
    if supported:
        meta['mamba'] = NS(num_decodes=2, num_prefills=1, num_decode_tokens=2)
    model._gpu_query_dispatch = True
    with patch.object(m, 'get_forward_context', return_value=NS(attn_metadata=meta)):
        result = model._get_query_dispatch()
    assert result[1] == 2 and model._query_dispatch_for_sampling
    assert result[0][:2].tolist() == [0, 5]
    assert result[2].tolist() == [4]
    with patch.object(m, 'get_forward_context', return_value=NS(attn_metadata=None)):
        assert model._get_query_dispatch() == (None, 0, None)
    assert not model._query_dispatch_for_sampling


@pytest.mark.parametrize('tokens', [0, 2, torch.tensor(1)])
def test_speculative_or_tensor_decode_counts_fall_back(tokens):
    from easymagpie_vllm_omni.gpu_query_dispatch import query_dispatch_from_metadata

    starts = torch.tensor([0, 1, 4], device='cuda', dtype=torch.int32)
    assert (
        query_dispatch_from_metadata(NS(num_decodes=1, num_prefills=1, num_decode_tokens=tokens), starts, []) is None
    )


@pytest.mark.parametrize('policy', ['any', 'majority'])
def test_public_no_predict_never_samples_only_a_subset(policy):
    from easymagpie_vllm_omni.acoustic_predictor import EasyMagpieAcousticCodesPredictor

    predictor = EasyMagpieAcousticCodesPredictor.__new__(EasyMagpieAcousticCodesPredictor)
    torch.nn.Module.__init__(predictor)
    predictor.arch = NS(audio_eos_id=4101)
    predictor.num_codebooks = 4
    predictor.audio_eos_policy = policy
    seen = []

    def sample(hidden_states, **kwargs):
        seen.append(kwargs['sample_indices'])
        return torch.zeros((hidden_states.shape[0], 4), device=hidden_states.device, dtype=torch.long)

    predictor._generate_codes_pass = sample
    predictor.generate_codes(
        torch.zeros((8, 2), device='cuda'),
        positions=torch.arange(8, device='cuda'),
        predict=None,
        sample_indices=torch.tensor([1], device='cuda'),
    )
    assert seen == [None]
