# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Owned layout reuse must preserve guarded enqueue and stream handoffs."""
import ast
import os
import sys
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

pytestmark = pytest.mark.unit
PACKAGE = Path(os.environ.get('EASYMAGPIE_TEST_PACKAGE', Path(__file__).resolve().parents[1] / 'easymagpie_vllm_omni'))


@pytest.fixture
def case(monkeypatch):
    function, capacity = _method()
    current = NS(cuda_stream=17, wait_stream=Mock())
    lookup = Mock(return_value=current)
    monkeypatch.setattr(torch.cuda, 'current_stream', lookup)
    queries = tuple(torch.zeros(32, 4, 8, dtype=torch.bfloat16) for _ in range(3))
    keys = tuple(torch.zeros(128, 2, 8, dtype=torch.bfloat16) for _ in range(3))
    graph = NS(
        q=queries, k=keys, meta=torch.zeros(5), history=torch.zeros(2, 4, 16), routes=[], last_consumer_stream=None
    )
    cache = NS(
        persistent_graph=graph,
        persistent_key=(capacity(12), capacity(3), capacity(2), 0, torch.bfloat16),
        graph_text_count=3,
    )
    index = NS(last_observed=11, upper_bound=2)
    runner = NS(cohort_metadata=True, cohort_stream=None, pending=[], pending_inputs=[], defer=True)
    args = dict(
        queries=queries,
        keys=keys,
        start=2,
        key_length=12,
        offset=11,
        text_positions=[1, 2, 3],
        language=0,
        cache=cache,
        index=index,
    )
    return NS(
        function=function,
        runner=runner,
        args=args,
        cache=cache,
        index=index,
        graph=graph,
        lookup=lookup,
        current=current,
    )


def test_owned_layout_hit_preserves_complete_pending_input_and_history(case):
    c = case
    first = c.function(c.runner, **c.args)
    marker = c.cache.validated_single_layout
    c.index.last_observed = c.args['offset'] = 12
    c.args['key_length'] = 13
    second = c.function(c.runner, **c.args)
    assert c.cache.validated_single_layout is marker
    assert first.shape == second.shape == (4,)
    entry = c.runner.pending_inputs[-1]
    assert entry[0] is c.graph and entry[1] is c.index
    assert entry[2:4] == (12, 3)
    assert entry[4] is c.args['queries'] and entry[5] is c.args['keys']
    assert entry[6:] == (True, [], True, 2, 13)
    assert c.cache.history is c.graph.history and c.cache.routes is c.graph.routes


@pytest.mark.parametrize(
    'failure',
    [
        'query_dtype',
        'query_stride',
        'key_stride',
        'query_count',
        'query_bounds',
        'key_bounds',
        'observation_gap',
        'missing_graph',
        'empty_text',
        'capacity',
    ],
)
def test_guards_still_reject_after_a_cached_valid_layout(case, failure):
    c = case
    assert c.function(c.runner, **c.args) is not None
    if failure == 'query_dtype':
        c.args['queries'] = tuple(q.double() for q in c.args['queries'])
    elif failure == 'query_stride':
        c.args['queries'] = (c.args['queries'][0].transpose(1, 2),) + c.args['queries'][1:]
    elif failure == 'key_stride':
        c.args['keys'] = (c.args['keys'][0].transpose(1, 2),) + c.args['keys'][1:]
    elif failure == 'query_count':
        c.args['queries'] = c.args['queries'][:2]
    elif failure == 'query_bounds':
        c.args['start'] = 32
    elif failure == 'key_bounds':
        # Same logical graph capacity; a new smaller owned buffer must revalidate.
        c.args['keys'] = tuple(k[:11] for k in c.args['keys'])
    elif failure == 'observation_gap':
        c.index.last_observed = 10
    elif failure == 'missing_graph':
        c.cache.persistent_graph = None
    elif failure == 'empty_text':
        c.args['text_positions'] = []
    else:
        c.cache.persistent_key = None
    before = len(c.runner.pending_inputs)
    assert c.function(c.runner, **c.args) is None
    assert len(c.runner.pending_inputs) == before


def test_new_tensor_tuple_revalidates_and_retains_owners(case):
    c = case
    c.function(c.runner, **c.args)
    old = c.cache.validated_single_layout
    c.args['queries'] = tuple(q.clone() for q in c.args['queries'])
    c.function(c.runner, **c.args)
    new = c.cache.validated_single_layout
    assert new is not old and new[0] is c.args['queries'] and new[1] is c.args['keys'] and new[2] is c.graph


def test_text_growth_updates_positions_even_on_layout_hit(case):
    c = case
    c.function(c.runner, **c.args)
    old = c.cache.validated_single_layout
    c.args['text_positions'].append(9)
    assert c.function(c.runner, **c.args).shape == (5,)
    assert c.cache.validated_single_layout is old
    assert c.runner.pending_inputs[-1][7] == [1, 2, 3, 9]
    assert c.cache.graph_text_count == 4


@pytest.mark.parametrize('cohort', [False, True])
def test_stream_resolution_and_cross_stream_wait_are_preserved(case, cohort):
    c = case
    previous = NS(cuda_stream=91)
    c.graph.last_consumer_stream = previous
    c.runner.cohort_stream = c.current if cohort else None
    assert c.function(c.runner, **c.args) is not None
    assert c.lookup.call_count == (0 if cohort else 1)
    c.current.wait_stream.assert_called_once_with(previous)


def test_mutable_containers_do_not_enter_owned_layout_cache(case):
    c = case
    c.args['queries'] = list(c.args['queries'])
    assert c.function(c.runner, **c.args) is not None
    assert not hasattr(c.cache, 'validated_single_layout')


@pytest.mark.parametrize('cohort', [False, True])
@pytest.mark.parametrize('count', [1, 8])
def test_flush_records_identical_consumer_stream_with_one_cohort_lookup(case, cohort, count):
    c = case
    source = (PACKAGE / 'persistent_readout_graph.py').read_text()
    node = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == 'flush')
    namespace = dict(torch=torch)
    exec(ast.get_source_segment(source, node), namespace)
    graphs = [NS(meta=torch.zeros(1)) for _ in range(count)]
    runner = NS(
        pending=[(graph,) for graph in graphs],
        pending_inputs=[],
        fusion=NS(run=Mock()),
        cohort_metadata=cohort,
        cohort_stream=None,
    )
    namespace['flush'](runner)
    assert all(graph.last_consumer_stream is c.current for graph in graphs)
    assert c.lookup.call_count == (1 if cohort else count)
    runner.fusion.run.assert_called_once()


def test_observer_exception_clears_cohort_stream(case, monkeypatch):
    c = case
    source = (PACKAGE / 'timestamp_observer.py').read_text()
    node = next(
        n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == 'finish_forward'
    )
    namespace = dict(torch=torch)
    exec(ast.get_source_segment(source, node), namespace)
    module = ModuleType('easymagpie_vllm_omni.batched_key_history')
    module.copy_key_history = lambda *args: True
    monkeypatch.setitem(sys.modules, module.__name__, module)
    steps = NS(cohort_metadata=True, cohort_stream=None, flush=Mock())
    observer = NS(
        _queries=[(str(i), i, 1, 11, False, 11, True) for i in range(4)],
        _states={},
        _key=(torch.zeros(1),),
        max_len=32,
        fast_readout=NS(device_step_graphs=steps),
        _readout_query=Mock(side_effect=RuntimeError('forced readout failure')),
    )
    with pytest.raises(RuntimeError, match='forced readout failure'):
        namespace['finish_forward'](observer)
    assert steps.cohort_stream is None
    steps.flush.assert_not_called()


def _method():
    source = (PACKAGE / 'persistent_readout_graph.py').read_text()
    tree = ast.parse(source)
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'observe_existing_single')
    capacity_source = (PACKAGE / 'readout_graph.py').read_text()
    capacity = next(
        n for n in ast.walk(ast.parse(capacity_source)) if isinstance(n, ast.FunctionDef) and n.name == '_capacity'
    )
    namespace = dict(torch=torch, os=os)
    exec(ast.get_source_segment(capacity_source, capacity), namespace)
    exec(ast.get_source_segment(source, node), namespace)
    return namespace['observe_existing_single'], namespace['_capacity']
