# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pointer metadata reuse retains sources and refreshes on ownership changes."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

pytestmark = pytest.mark.unit
PACKAGE = Path(os.environ.get('EASYMAGPIE_TEST_PACKAGE', Path(__file__).resolve().parents[1] / 'easymagpie_vllm_omni'))


@pytest.fixture
def operation():
    spec = importlib.util.spec_from_file_location('tested_readout_metadata', PACKAGE / 'readout_metadata.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.channel_pointers


def test_fixed_sources_reuse_exact_pointer_descriptors(operation):
    index, graph = NS(), object()
    queries = tuple(torch.zeros(7, 2, 3) for _ in range(3))
    keys = tuple(torch.zeros(11, 1, 3) for _ in range(3))
    first = operation(index, graph, queries, keys)
    assert operation(index, graph, queries, keys) is first
    for layer, (q, k) in enumerate(zip(queries, keys)):
        base, stride, key = first[layer]
        for row in [0, 2, 6]:
            assert base + row * stride == q[row].data_ptr()
        assert key == k.data_ptr()
    assert index.readout_channel_layout[0] is graph
    assert index.readout_channel_layout[1] is queries
    assert index.readout_channel_layout[2] is keys


@pytest.mark.parametrize('change', ['graph', 'query', 'key'])
def test_rebound_owner_rebuilds_descriptors(operation, change):
    index, graph = NS(), object()
    queries, keys = (torch.zeros(3, 2, 4),), (torch.zeros(9, 1, 4),)
    first = operation(index, graph, queries, keys)
    if change == 'graph':
        graph = object()
    elif change == 'query':
        queries = tuple(q.clone() for q in queries)
    else:
        keys = tuple(k.clone() for k in keys)
    second = operation(index, graph, queries, keys)
    assert second is not first
    assert second[0][0] == queries[0].data_ptr() and second[0][2] == keys[0].data_ptr()


def test_mutable_sources_are_recomputed_after_rebinding(operation):
    index, graph = NS(), object()
    queries, keys = [torch.zeros(3, 2, 4)], [torch.zeros(9, 1, 4)]
    first = operation(index, graph, queries, keys)
    queries[0] = torch.ones(3, 2, 4)
    second = operation(index, graph, queries, keys)
    assert second[0][0] != first[0][0] and second[0][0] == queries[0].data_ptr()
    assert not hasattr(index, 'readout_channel_layout')
