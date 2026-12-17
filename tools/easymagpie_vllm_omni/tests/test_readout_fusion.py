# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Readout optimizations preserve causal rows, precision and padding semantics."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
triton = pytest.importorskip('triton')
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')

from easymagpie_vllm_omni.batched_readout_fusion import _merged_width, _prepare, _scatter
from easymagpie_vllm_omni.compiled_readout_fusion import eager_fusion, eager_last_fusion, last_fusion_supported


@pytest.fixture
def fp32_matmul():
    previous_matmul = torch.backends.cuda.matmul.allow_tf32
    previous_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_matmul
        torch.backends.cudnn.allow_tf32 = previous_cudnn


def make_head(conditioning=True):
    head = torch.nn.Module()
    head.num_channels = 44
    head.encoder_receptive_field = 4
    head.readout_type = 'causal_encoder'
    head.use_context_conditioning = conditioning
    head.use_language_conditioning = conditioning
    head.mixture_logits = torch.nn.Parameter(torch.randn(44))
    head.language_mixture_logits = torch.nn.Embedding(2, 44)
    head.down = torch.nn.Linear(44, 144, bias=False)
    head.up = torch.nn.Linear(144, 1, bias=False)
    head.encoder = torch.nn.ModuleList(
        [
            torch.nn.ModuleDict(
                {
                    'norm': torch.nn.LayerNorm(144),
                    'context': torch.nn.Linear(144, 144, bias=False),
                    'temporal': torch.nn.Conv1d(144, 144, 3, groups=144),
                }
            )
            for _ in range(2)
        ]
    )
    head.log_temperature = torch.nn.Parameter(torch.tensor(-0.1))
    head.blank_bias = torch.nn.Parameter(torch.tensor(0.2))
    return head.cuda().eval()


@pytest.mark.parametrize('batch', [1, 4, 32])
@pytest.mark.parametrize('width', [17, 65])
@pytest.mark.parametrize('conditioning', [False, True])
@torch.no_grad()
def test_last_row_matches_full_causal_encoder(batch, width, conditioning, fp32_matmul):
    head = make_head(conditioning)
    data = torch.rand(batch, 44, 5, width, device='cuda')
    data[0, :, :2] = 0
    context = torch.randn(batch, 44, device='cuda')
    meta = torch.zeros(batch, 5, device='cuda', dtype=torch.long)
    meta[:, 0] = 40
    meta[:, 1] = width - 3
    meta[0, 1] = 0
    text = torch.arange(width - 1, device='cuda')[None].expand(batch, -1) + 16
    past = torch.arange(-4, 1, device='cuda')
    words = torch.arange(width - 1, device='cuda')
    expected = eager_fusion(head, data, context, meta, text, past, words, 1)
    for dtype in (torch.bfloat16, torch.float16):
        with torch.autocast('cuda', dtype=dtype):
            actual = eager_last_fusion(head, data, context, meta, text, past, words, 1)
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected, atol=5e-6, rtol=8e-5)


def test_unsupported_temporal_geometry_falls_back():
    head = make_head()
    assert last_fusion_supported(head)
    head.encoder[0]['temporal'].stride = (2,)
    assert not last_fusion_supported(head)


@torch.no_grad()
def test_mixed_width_gather_and_scatter_preserve_blank_and_history():
    channels, receptive, width = 4, 4, 65
    sources, rows = [], []
    for source_width in (9, 17, 65):
        history = torch.randn(channels, receptive, source_width, device='cuda')
        evidence = torch.randn(channels, source_width, device='cuda')
        meta = torch.tensor([20, source_width - 2, 0, 0, 0], device='cuda')
        text = torch.arange(source_width - 1, device='cuda')
        context = torch.randn(channels, device='cuda')
        output = torch.full((source_width - 1,), float('nan'), device='cuda')
        sources.append(
            SimpleNamespace(
                history=history,
                original=history.clone(),
                evidence=evidence,
                meta=meta,
                text=text,
                context=context,
                output=output,
            )
        )
        rows.append(
            [value.data_ptr() for value in (history, evidence, meta, text, context, output)] + [source_width - 1]
        )
    table = torch.tensor(rows, device='cuda', dtype=torch.long)
    data = torch.empty(3, channels, receptive + 1, width, device='cuda')
    context = torch.empty(3, channels, device='cuda')
    meta = torch.empty(3, 5, device='cuda', dtype=torch.long)
    text = torch.empty(3, width - 1, device='cuda', dtype=torch.long)
    block = 256
    _prepare[(3, triton.cdiv(channels * (receptive + 1) * width, block))](
        table, data, context, meta, text, C=channels, R=receptive, W=width, BLOCK=block, ROW=7, MIXED=True, SRC_FIELD=6
    )
    for index, source in enumerate(sources):
        dense = torch.cat((source.original, source.evidence[:, None]), 1)
        source_width = dense.size(-1)
        expected = torch.zeros(channels, receptive + 1, width, device='cuda')
        expected[..., : source_width - 1] = dense[..., :-1]
        expected[..., -1] = dense[..., -1]
        torch.testing.assert_close(data[index], expected, rtol=0, atol=0)
        torch.testing.assert_close(context[index], source.context, rtol=0, atol=0)
        torch.testing.assert_close(meta[index], source.meta, rtol=0, atol=0)
    probabilities = torch.rand(3, width, device='cuda')
    _scatter[(3, triton.cdiv(channels * receptive * width, block))](
        table, data, probabilities, meta, C=channels, R=receptive, W=width, BLOCK=block, ROW=7, MIXED=True, SRC_FIELD=6
    )
    for index, source in enumerate(sources):
        expected = torch.cat((source.original[:, 1:], source.evidence[:, None]), 1)
        torch.testing.assert_close(source.history, expected, rtol=0, atol=0)
        nt = source.output.numel() - 1
        expected = torch.cat((probabilities[index, :nt], probabilities[index, -1:]))
        torch.testing.assert_close(source.output, expected, rtol=0, atol=0)


def test_mixed_width_batching_bounds_padding_and_preserves_language_groups():
    table = (None, 51, 27, 33)

    def entries(widths):
        return [(SimpleNamespace(text=torch.empty(width - 1), language=0),) for width in widths]

    assert _merged_width(entries([17, 33, 65, 65]), table) == 65
    assert _merged_width(entries([17] * 31 + [1025]), table) is None
    assert _merged_width(entries([17] * 3), table) is None
    assert _merged_width(entries([17] * 4), None) is None
    mixed = entries([17] * 4)
    mixed[0][0].language = 1
    assert _merged_width(mixed, table) is None
