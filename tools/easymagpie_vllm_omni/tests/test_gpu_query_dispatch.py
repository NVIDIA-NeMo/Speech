# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU query partition matches the original dynamic index order and padding."""

import bisect
import random
from types import SimpleNamespace as NS

import pytest
import torch
from easymagpie_vllm_omni.gpu_query_dispatch import partition_query_starts, query_dispatch_from_metadata

CAPTURES = [1, 2, 4, 8, 16, 24, 32, 64]


@pytest.mark.parametrize('n', [1, 2, 3, 5, 7, 9, 15, 16, 17, 23, 24, 31, 32, 64])
@pytest.mark.parametrize('pattern', [0, 1, 2, 3, 4])
@pytest.mark.parametrize('dtype', [torch.int32, torch.int64])
@pytest.mark.parametrize('capture', [False, True])
def test_stable_query_order_and_original_graph_padding(n, pattern, dtype, capture):
    rng = random.Random(87 + n)
    lengths = (
        [3] * n
        if pattern == 0
        else (
            [1] * n
            if pattern == 1
            else (
                [1 if i % 2 else 4 for i in range(n)]
                if pattern == 2
                else [rng.randint(1, 6) for _ in range(n)] if pattern == 3 else [1, 3] + [0] * max(0, n - 2)
            )
        )
    )[:n]
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    starts = torch.tensor(offsets, device='cuda', dtype=dtype)
    expected_decode = starts[:-1][(starts[1:] - starts[:-1]) == 1]
    expected_prefill = starts[1:][(starts[1:] - starts[:-1]) != 1] - 1
    nd = int(expected_decode.numel())
    np = int(expected_prefill.numel())
    sizes = CAPTURES if capture else []
    if sizes:
        i = bisect.bisect_left(sizes, nd)
        if i < len(sizes):
            expected_decode = torch.nn.functional.pad(expected_decode, (0, sizes[i] - nd))
    actual, count, prefill = partition_query_starts(starts, nd, np, sizes)
    assert count == nd and torch.equal(actual, expected_decode) and torch.equal(prefill, expected_prefill)


@pytest.mark.parametrize('dtype', [torch.int32, torch.int64])
def test_query_partition_replays_new_gpu_layout_without_host_reads(dtype):
    starts = torch.tensor([0, 1, 4, 5, 9, 10], device='cuda', dtype=dtype)
    meta = {'mamba': NS(num_decodes=3, num_prefills=2)}
    query_dispatch_from_metadata(meta, starts, CAPTURES)
    graph = torch.cuda.CUDAGraph()
    # A hidden GPU->CPU shape read would make this capture fail.
    with torch.cuda.graph(graph):
        decode, count, prefill = query_dispatch_from_metadata(meta, starts, CAPTURES)
    starts.copy_(torch.tensor([0, 3, 4, 8, 9, 10], device='cuda', dtype=dtype))
    graph.replay()
    assert count == 3 and decode.tolist() == [3, 8, 9, 0] and prefill.tolist() == [2, 7]


def test_missing_counts_cpu_and_unsupported_layout_keep_original_fallback():
    starts = torch.tensor([0, 1, 4], device='cuda', dtype=torch.int32)
    assert query_dispatch_from_metadata(NS(), starts, CAPTURES) is None
    assert query_dispatch_from_metadata(NS(num_decodes=0, num_prefills=0), starts, CAPTURES) is None
    assert (
        query_dispatch_from_metadata(NS(num_decodes=torch.tensor(1, device='cuda'), num_prefills=1), starts, CAPTURES)
        is None
    )
    assert query_dispatch_from_metadata(NS(num_decodes=1, num_prefills=1), starts.cpu(), CAPTURES) is None
    assert (
        query_dispatch_from_metadata(NS(num_decodes=1, num_prefills=1), starts.repeat_interleave(2)[::2], CAPTURES)
        is None
    )


def test_model_dispatch_matches_old_partition():
    from unittest.mock import patch

    import easymagpie_vllm_omni.easymagpie as model_module

    model = model_module.EasyMagpieTTSForConditionalGeneration.__new__(
        model_module.EasyMagpieTTSForConditionalGeneration
    )
    torch.nn.Module.__init__(model)
    model.vllm_config = NS(
        compilation_config=NS(cudagraph_mode=model_module.CUDAGraphMode.FULL, cudagraph_capture_sizes=CAPTURES)
    )
    starts = torch.tensor([0, 1, 5, 6, 9, 10], device='cuda', dtype=torch.int32)
    context = NS(
        attn_metadata={
            'attention': NS(max_query_len=4, query_start_loc=starts),
            'mamba': NS(num_decodes=3, num_prefills=2),
        }
    )
    with patch.object(model_module, 'get_forward_context', return_value=context):
        model._gpu_query_dispatch = False
        expected = model._get_query_dispatch()
        model._gpu_query_dispatch = True
        actual = model._get_query_dispatch()
    assert expected[1] == actual[1] and torch.equal(expected[0], actual[0]) and torch.equal(expected[2], actual[2])
