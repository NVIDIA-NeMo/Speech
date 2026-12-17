# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selected acoustic sampling must also accept the original synchronized dispatch."""

import ast
import bisect
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('lengths', [[3, 1, 1], [1, 5, 1, 4], [1, 3, 1, 1, 2], [4, 2]])
@pytest.mark.parametrize('capture', [False, True])
def test_native_dispatch_supplies_sampling_indices_without_gpu_partition(lengths, capture):
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    starts = torch.tensor(offsets, dtype=torch.int32)
    dispatch = _dispatch(starts, max(lengths))
    model = NS(
        _gpu_query_dispatch=False,
        _select_query_layout=lambda _: (max(lengths), starts),
        vllm_config=NS(compilation_config=NS(cudagraph_mode=int(capture), cudagraph_capture_sizes=[1, 2, 4, 8])),
    )
    decode, count, prefill = dispatch(model)
    expected_decode = [offsets[i] for i, length in enumerate(lengths) if length == 1]
    expected_prefill = [offsets[i + 1] - 1 for i, length in enumerate(lengths) if length != 1]
    assert count == len(expected_decode)
    if capture:
        padded = next(size for size in [1, 2, 4, 8] if size >= count)
        expected_decode.extend([0] * (padded - count))
    assert decode.tolist() == expected_decode
    assert prefill.tolist() == expected_prefill
    assert model._query_dispatch_for_sampling is True


@pytest.mark.parametrize('metadata', [None, NS(max_query_len=1)])
def test_pure_decode_or_warmup_retains_existing_full_row_sampling(metadata):
    model = NS(_select_query_layout=lambda _: (1, torch.tensor([0, 1])))
    assert _dispatch(None, 1, metadata=metadata)(model) == (None, 0, None)
    assert model._query_dispatch_for_sampling is False


def _dispatch(starts, maximum, metadata=True):
    source = Path(
        os.environ.get(
            'EASYMAGPIE_TEST_MODEL_SOURCE',
            Path(__file__).resolve().parents[1] / 'easymagpie_vllm_omni/easymagpie.py',
        )
    ).read_text()
    tree = ast.parse(source)
    method = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == '_get_query_dispatch'
    )
    namespace = dict(
        torch=torch,
        bisect=bisect,
        os=os,
        CUDAGraphMode=NS(NONE=0),
        get_forward_context=lambda: NS(attn_metadata=metadata),
    )
    exec(ast.get_source_segment(source, method), namespace)
    return namespace['_get_query_dispatch']
