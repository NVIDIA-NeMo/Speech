# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selected-row top-k/sampling preserves original values, codes and RNG state."""

from types import SimpleNamespace as NS

import pytest
import torch
from easymagpie_vllm_omni.fused_acoustic_sampling import sample_topk, sanitize_logits
from easymagpie_vllm_omni.selected_acoustic_sampling import sample_selected_topk, sanitize_selected_logits


@pytest.mark.parametrize('index_dtype', [torch.int32, torch.int64])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize('shape', [(64, 1, 7), (512, 3, 32), (4096, 1, 1)])
@pytest.mark.parametrize('temperature', [0.7, 2.0, 1e-4])
def test_selected_logits_topk_and_codes_are_exact(dtype, shape, temperature, index_dtype):
    n, channels, chosen = shape
    vocab = 4097
    torch.manual_seed(1331)
    logits = (torch.randn(n, channels, vocab, device='cuda', dtype=dtype) * 17).round_()
    logits[0, 0, :6] = torch.tensor(
        [float('nan'), float('inf'), -float('inf'), -0.0, 0.0, 1000.0], device='cuda', dtype=dtype
    )
    # Noncontiguous, unordered occurrence indices; include row zero's specials.
    rows = (
        torch.cat(
            (torch.zeros(1, device='cuda', dtype=torch.long), torch.randperm(n - 1, device='cuda')[: chosen - 1] + 1)
        )
        .to(index_dtype)
        .repeat_interleave(2)[::2]
    )
    expected = sanitize_logits(logits).index_select(0, rows)
    actual = sanitize_selected_logits(logits, rows)
    assert torch.equal(expected, actual) and torch.equal(torch.signbit(expected), torch.signbit(actual))
    full_values, full_indices = torch.topk(sanitize_logits(logits), 80, dim=-1)
    values, indices = torch.topk(actual, 80, dim=-1)
    assert torch.equal(values, full_values.index_select(0, rows))
    assert torch.equal(indices, full_indices.index_select(0, rows))
    predict = torch.zeros(n, dtype=torch.bool, device='cuda')
    predict[rows] = True
    if chosen > 1:
        predict[rows[-1]] = False
    noise = torch.randn(n, channels + 3, 80, device='cuda')[:, 1 : 1 + channels]
    original = torch.full((n, channels + 3), 4100, device='cuda', dtype=torch.long)
    candidate = original.clone()
    previous = sample_topk(full_values, full_indices, noise, predict, original, 1, temperature, 4096, 4101, 4100)
    selected = sample_selected_topk(values, indices, noise, predict, candidate, rows, 1, temperature, 4096, 4101, 4100)
    assert torch.equal(candidate, original) and torch.equal(selected, previous)


class _Block(torch.nn.Module):
    def __init__(self, channel, n):
        super().__init__()
        self.num_codes = 1
        self.codebook_indices = (channel,)
        self.seen = []
        self.register_buffer('logits', torch.randn(n, 1, 4097, device='cuda', dtype=torch.bfloat16) * 2)

    def forward(self, hidden, positions):
        self.seen.append(hidden.clone())
        return hidden

    def compute_logits(self, hidden):
        raw = self.logits + hidden[:, :1, None].transpose(1, 2)
        return torch.stack((raw, raw), dim=-1)[..., 0] if getattr(self, 'strided', False) else raw


class _Embedder(torch.nn.Module):
    def embed_codebooks(self, codes, indices):
        return (codes.to(torch.bfloat16) * 1e-4).expand(-1, 8)


@pytest.mark.parametrize('n,selected_count', [(16, 1), (128, 7), (512, 32)])
@pytest.mark.parametrize('index_dtype', [torch.int32, torch.int64])
@pytest.mark.parametrize('no_predict', [False, True])
@pytest.mark.parametrize('strided', [False, True])
@pytest.mark.parametrize('retry_pass', [False, True])
def test_complete_predictor_preserves_every_cache_row_and_rng(
    n, selected_count, retry_pass, index_dtype, no_predict, strided
):
    from easymagpie_vllm_omni.acoustic_predictor import EasyMagpieAcousticCodesPredictor

    torch.manual_seed(443)
    predictor = EasyMagpieAcousticCodesPredictor.__new__(EasyMagpieAcousticCodesPredictor)
    torch.nn.Module.__init__(predictor)
    predictor.arch = NS(mask_token_id=4100, audio_eos_id=4101, codebook_size=4096)
    predictor.num_codebooks = 4
    predictor._sample_top_k = 80
    predictor.temperature = 0.7
    predictor._fused_sampling = True
    predictor.cfg_pairs = []
    predictor.blocks = torch.nn.ModuleList([_Block(i, n) for i in range(4)])
    predictor.audio_embedder = _Embedder()
    predictor._gumbel_buf = torch.empty(n, 4, 80, device='cuda')
    hidden = torch.randn(n, 8, device='cuda', dtype=torch.bfloat16)
    positions = torch.arange(n, device='cuda')
    rows = torch.randperm(n, device='cuda')[:selected_count].to(index_dtype)
    predict = torch.zeros(n, device='cuda', dtype=torch.bool)
    predict[rows] = True
    kwargs = {}
    if retry_pass:
        kwargs = dict(preserve_codes=torch.randint(0, 4096, (n, 4), device='cuda'), retry=predict, eos_free=True)
    if no_predict:
        predict = None
    for block in predictor.blocks:
        block.strided = strided
    states = []
    outputs = []
    histories = []
    for enabled in [False, True]:
        predictor._selected_sampling = enabled
        for block in predictor.blocks:
            block.seen.clear()
        torch.cuda.manual_seed(887)
        outputs.append(
            predictor._generate_codes_pass(
                hidden.clone(), positions=positions, predict=predict, sample_indices=rows, **kwargs
            )
        )
        states.append(torch.cuda.get_rng_state().clone())
        histories.append([block.seen[0].clone() for block in predictor.blocks])
    assert torch.equal(outputs[0], outputs[1]) and torch.equal(states[0], states[1])
    assert all(torch.equal(a, b) and a.shape[0] == n for a, b in zip(*histories))
