# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused sampling retains the original top-k, RNG inputs and selected codes."""
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('triton')
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')

from easymagpie_vllm_omni.fused_acoustic_sampling import sample_topk, sanitize_logits


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_sanitization_preserves_finite_values_and_special_cases(dtype):
    values = torch.tensor(
        [float('nan'), float('inf'), -float('inf'), -0.0, 0.0, -101, 101, -100, 100, 1e-10],
        dtype=dtype,
        device='cuda',
    )
    expected = torch.nan_to_num(values, nan=0.0, posinf=100.0, neginf=-100.0).clamp(-100, 100)
    actual = sanitize_logits(values)
    assert torch.equal(actual, expected)
    assert torch.equal(torch.signbit(actual), torch.signbit(expected))


@pytest.mark.parametrize('batch,codes', [(1, 1), (7, 3), (32, 1)])
@pytest.mark.parametrize('temperature', [0.7, 2.0, 1e-4])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_sampling_preserves_codes_with_strided_noise(batch, codes, temperature, dtype):
    torch.manual_seed(439)
    for _ in range(4):
        logits = torch.randn(batch, codes, 4097, device='cuda', dtype=dtype) * 23
        values, indices = torch.topk(logits, 80, dim=-1)
        # The production predictor draws all codebooks at once, then passes a
        # noncontiguous view for the current block. No RNG operation is fused.
        source = torch.rand(batch, 16, 80, device='cuda').clamp_min_(1e-20)
        source.log_().neg_().log_().neg_()
        noise = source[:, 2 : 2 + codes]
        old_noise = noise.clone()
        predict = torch.arange(batch, device='cuda') % 3 != 1
        picked = (values / temperature + noise).argmax(-1, keepdim=True)
        expected = indices.gather(-1, picked).squeeze(-1)
        expected = torch.where(expected == 4096, 4097, expected)
        expected = torch.where(predict[:, None], expected, 4098)
        destination = torch.full((batch, 16), -123, dtype=torch.long, device='cuda')
        actual = sample_topk(values, indices, noise, predict, destination, 2, temperature, 4096, 4097, 4098)
        assert torch.equal(actual, expected)
        assert torch.equal(destination[:, 2 : 2 + codes], expected)
        assert torch.equal(noise, old_noise)
        assert bool((destination[:, :2] == -123).all())
        assert bool((destination[:, 2 + codes :] == -123).all())


def test_ties_eos_and_mask_keep_original_order():
    values = torch.zeros(3, 1, 80, device='cuda', dtype=torch.bfloat16)
    indices = torch.arange(80, device='cuda').expand(3, 1, 80).contiguous()
    indices[0, 0, 0] = 4096
    noise = torch.zeros(3, 1, 80, device='cuda')
    predict = torch.tensor([True, False, True], device='cuda')
    destination = torch.empty(3, 16, dtype=torch.long, device='cuda')
    actual = sample_topk(values, indices, noise, predict, destination, 4, 0.7, 4096, 4097, 4098)
    assert actual[:, 0].tolist() == [4097, 4098, 0]


def test_sampling_replays_in_cuda_graph_with_new_noise_and_masks():
    torch.manual_seed(447)
    values, indices = torch.topk(torch.randn(32, 1, 4097, device='cuda', dtype=torch.bfloat16), 80, dim=-1)
    noise = torch.zeros(32, 1, 80, device='cuda')
    predict = torch.ones(32, dtype=torch.bool, device='cuda')
    destination = torch.empty(32, 16, dtype=torch.long, device='cuda')

    def run():
        return sample_topk(values, indices, noise, predict, destination, 0, 0.7, 4096, 4097, 4098)

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    for step in range(8):
        noise.normal_()
        predict.copy_(torch.arange(32, device='cuda') % 3 != step % 3)
        picked = (values / 0.7 + noise).argmax(-1, keepdim=True)
        expected = indices.gather(-1, picked).squeeze(-1)
        expected = torch.where(expected == 4096, 4097, expected)
        expected = torch.where(predict[:, None], expected, 4098)
        graph.replay()
        assert torch.equal(actual, expected)
        assert torch.equal(destination[:, :1], expected)
