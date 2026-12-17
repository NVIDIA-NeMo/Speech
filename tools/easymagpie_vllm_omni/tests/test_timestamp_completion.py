# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise native streaming cleanup using the handler's actual requested outputs."""
import ast
import asyncio
import importlib.metadata
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('timestamps', [False, True])
def test_audio_first_waits_for_ar_completion(timestamps):
    requested = _requested_modalities(timestamps=timestamps)
    seen, closed = asyncio.run(
        _route_events(requested, [(1, True, False, 'pcm'), (0, False, False, 'last_frame'), (0, True, False, 'eos')])
    )
    assert seen == [(1, False, 'pcm'), (0, False, 'last_frame'), (0, True, 'eos')]
    assert closed == ['request']


@pytest.mark.parametrize('timestamps', [False, True])
def test_resumable_text_segment_does_not_finish_request(timestamps):
    requested = _requested_modalities(timestamps=timestamps)
    seen, closed = asyncio.run(
        _route_events(
            requested,
            [
                (0, True, True, 'segment'),
                (1, False, False, 'pcm'),
                (0, True, False, 'eos'),
                (1, True, False, 'pcm_end'),
            ],
        )
    )
    assert seen == [(0, False, 'segment'), (1, False, 'pcm'), (0, False, 'eos'), (1, True, 'pcm_end')]
    assert closed == ['request']


@pytest.mark.parametrize('timestamps', [False, True])
def test_ar_first_keeps_audio_as_final_output(timestamps):
    requested = _requested_modalities(timestamps=timestamps)
    seen, closed = asyncio.run(_route_events(requested, [(0, True, False, 'eos'), (1, True, False, 'pcm')]))
    assert seen == [(0, False, 'eos'), (1, True, 'pcm')]
    assert closed == ['request']


def test_audio_only_does_not_retire_inflight_ar():
    requested = _requested_modalities(timestamps=False)
    seen, closed = asyncio.run(_route_events(requested, [(1, True, False, 'pcm')]))
    assert seen == [(1, False, 'pcm')]
    assert closed == []


def _requested_modalities(*, timestamps):
    default = Path(__file__).resolve().parents[1] / 'easymagpie_vllm_omni' / 'serving_stream.py'
    source = Path(os.environ.get('EASYMAGPIE_TEST_STREAM_SOURCE', default)).read_text()
    tree = ast.parse(source)
    handler = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == 'EasyMagpieStreamingSpeechHandler'
    )
    calls = [
        node
        for node in ast.walk(handler)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'generate'
    ]
    assert len(calls) == 1
    value = next(keyword.value for keyword in calls[0].keywords if keyword.arg == 'output_modalities')
    return eval(
        compile(ast.Expression(value), str(default), 'eval'),
        {'__builtins__': {}},
        {'alignment': object() if timestamps else None},
    )


def _native_route():
    try:
        versions = tuple(importlib.metadata.version(name) for name in ('vllm', 'vllm-omni'))
    except importlib.metadata.PackageNotFoundError:
        pytest.skip('Requires the pinned serving runtime; no model or GPU is needed')
    if versions != ('0.35.0', '0.34.0'):
        pytest.skip('Requires the pinned vLLM 0.35.0 / Omni 0.34.0 routing implementation')
    source = importlib.metadata.distribution('vllm-omni').locate_file('vllm_omni/engine/orchestrator.py').read_text()
    tree = ast.parse(source)
    route = next(
        node for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef) and node.name == '_route_output'
    )
    # Execute the installed routing logic against queue/stage doubles without
    # importing the GPU runtime, starting engines, or reproducing its algorithm.
    namespace = {
        'OutputMessage': lambda **fields: SimpleNamespace(**fields),
        'StageMetricsMessage': lambda **fields: SimpleNamespace(**fields),
    }
    exec('from __future__ import annotations\n' + ast.get_source_segment(source, route), namespace)
    return namespace['_route_output']


async def _route_events(requested, events):
    route = _native_route()
    queue = asyncio.Queue()
    closed = []
    segment_finished = {0: False, 1: False}
    required = {index for index, modality in enumerate(('latent', 'audio')) if modality in requested}
    assert required
    state = SimpleNamespace(
        trace=None,
        streaming=SimpleNamespace(
            enabled=True, segment=lambda index: SimpleNamespace(finished=segment_finished[index])
        ),
        stage_submit_ts={0: 0.0, 1: 0.0},
        session_owned=False,
        finished_stage_ids=set(),
        finished_final_output_stage_ids=set(),
        final_output_stage_ids=required,
        final_stage_id=1,
        yield_stage_id=None,
        pending_final_output=None,
        skip_legacy_stage_forward=True,
    )

    async def cleanup(ids):
        closed.extend(ids)

    async def intercept(*args):
        return False

    router = SimpleNamespace(
        stage_pools=[SimpleNamespace(final_output=True), SimpleNamespace(final_output=True)],
        _cfg_tracker=SimpleNamespace(is_companion=lambda _: False, cleanup_parent=lambda _: []),
        output_async_queue=queue,
        async_chunk=True,
        _pd_pair=None,
        _intercept_stage_output=intercept,
        _cleanup_request_ids=cleanup,
        request_states={'request': state},
    )
    seen = []
    for stage, finished, segment, payload in events:
        if closed:
            seen.append(('dropped_after_cleanup', stage, payload))
            continue
        segment_finished[stage] = segment
        output = SimpleNamespace(request_id='request', finished=finished, payload=payload)
        await route(router, stage, 0, output, state, None)
        while not queue.empty():
            result = queue.get_nowait()
            seen.append((result.stage_id, result.finished, result.engine_outputs.payload))
    return seen, closed
