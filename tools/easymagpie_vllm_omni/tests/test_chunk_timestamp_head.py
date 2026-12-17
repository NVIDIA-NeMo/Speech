# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chunk flushing must preserve every causal frame, including terminal tails."""
import importlib.util
import itertools
import json
import os
import struct
import sys
import threading
from collections import OrderedDict, defaultdict
from contextlib import nullcontext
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
    package = ModuleType('easymagpie_vllm_omni')
    package.__path__ = [str(PACKAGE)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    modules = {}
    for name in ['chunk_timestamp_head', 'device_alignment_wire']:
        key = package.__name__ + '.' + name
        spec = importlib.util.spec_from_file_location(key, PACKAGE / (name + '.py'))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, key, module)
        spec.loader.exec_module(module)
        modules[name] = module
    m = modules['chunk_timestamp_head']
    h = object.__new__(m.ChunkedTimestampHead)
    h.head = None
    h.stream = None
    h.lock = threading.RLock()
    h.identities = itertools.count()
    h.tasks = {}
    h.pending = defaultdict(list)
    h.chunks = defaultdict(int)
    h.generated = defaultdict(int)
    h.limits = {}
    h.cancelled = OrderedDict()
    h.audit = False
    h.stats = dict(
        captured_windows=0,
        published_frames=0,
        head_calls=0,
        head_rows=0,
        chunk_flushes=0,
        eos_flushes=0,
        limit_flushes=0,
        max_probability_error=0.0,
    )
    h._report = Mock()
    calls = []

    def forward(data, context, meta, text, language, last):
        calls.append((data.clone(), text.clone(), language, last))
        return torch.tensor([[0.2, 0.8]]).expand(data.shape[0], -1).clone()

    h._forward = forward
    monkeypatch.setattr(torch.cuda, 'stream', lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, 'Event', lambda: NS(record=lambda _: None, synchronize=lambda: None))
    monkeypatch.setattr(torch.Tensor, 'record_stream', lambda *args: None)
    empty = torch.empty

    def cpu_empty(*args, **kwargs):
        kwargs.pop('pin_memory', None)
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, 'empty', cpu_empty)
    return NS(head=h, module=m, decode=modules['device_alignment_wire'].decode_alignment_bytes, calls=calls)


def emit(c, request='a', step=0, valid=1, eos=False, sampled=1, width=2, language=0, last=False):
    window = c.module.ChunkWindow(
        torch.full((1, 1, 3, width), float(step)),
        torch.zeros(1, 1),
        torch.zeros(1, 5, dtype=torch.long),
        torch.full((1, width - 1), step, dtype=torch.long),
        0,
        language,
        last,
    )
    posterior = NS(_chunk_window=window)
    packet = dict(frame_step=step, token_indices=[0], valid_codec_frames=valid, audio_eos=eos)
    packet = c.head.enqueue(request, packet, posterior)
    raw = c.module._encode(packet, struct.pack('<f', 0.0))
    output = NS(
        req_ids=[request],
        sampled_token_ids=[[0] * sampled],
        multimodal_outputs=[dict(alignment=torch.frombuffer(bytearray(raw), dtype=torch.uint8))],
    )
    result = c.head.materialize(output).multimodal_outputs[0].get('alignment')
    return [] if result is None else c.decode(result.numpy().tobytes())


def test_chunk_668_keeps_all_frames_in_order(case):
    published = [(step, emit(case, step=step)) for step in range(20)]
    assert [step for step, packets in published if packets] == [5, 11, 19]
    assert [[p['frame_step'] for p in packets] for _, packets in published if packets] == [
        list(range(6)),
        list(range(6, 12)),
        list(range(12, 20)),
    ]
    assert len(case.calls) == 3
    assert case.head.stats['published_frames'] == 20
    assert not case.head.tasks


@pytest.mark.parametrize('valid_tail', [0, 1])
def test_eos_flushes_partial_tail_and_retains_status(case, valid_tail):
    assert not emit(case, step=0)
    packets = emit(case, step=1, valid=valid_tail, eos=True)
    assert [p['frame_step'] for p in packets] == [0, 1]
    assert packets[-1]['audio_eos'] and packets[-1]['valid_codec_frames'] == valid_tail
    assert case.head.stats['published_frames'] == 1 + valid_tail


def test_budget_flush_without_eos_and_warmup_steps(case):
    case.head.register_limit('a', 4)
    for _ in range(2):
        case.head.materialize(NS(req_ids=['a'], sampled_token_ids=[[0]], multimodal_outputs=[{}]))
    assert not emit(case, step=0)
    packets = emit(case, step=1)
    assert len(packets) == 2 and not packets[-1]['audio_eos']
    assert case.head.stats['limit_flushes'] == 1


def test_interleaving_does_not_mix_request_histories(case):
    for step in range(5):
        assert not emit(case, request='a', step=step)
        assert not emit(case, request='b', step=100 + step)
    a = emit(case, request='a', step=5)
    b = emit(case, request='b', step=105)
    assert [p['frame_step'] for p in a] == list(range(6))
    assert [p['frame_step'] for p in b] == list(range(100, 106))
    assert case.calls[0][0][:, 0, 0, 0].tolist() == list(range(6))
    assert case.calls[1][0][:, 0, 0, 0].tolist() == list(range(100, 106))


def test_incremental_text_keeps_original_width_language_and_nn_branch(case):
    assert not emit(case, step=0, width=2)
    assert not emit(case, step=1, width=4, language=1)
    packets = emit(case, step=2, width=2, last=True, eos=True)
    assert [p['frame_step'] for p in packets] == [0, 1, 2]
    assert [(x.shape[-1], language, last) for x, _, language, last in case.calls] == [
        (2, 0, False),
        (4, 1, False),
        (2, 0, True),
    ]
    assert [text.unique().item() for _, text, _, _ in case.calls] == [0, 1, 2]


def test_cancel_releases_pending_and_unpublished_windows(case):
    assert not emit(case, request='a')
    assert not emit(case, request='b')
    case.head.cancel(['a'])
    assert 'a' not in case.head.pending and 'b' in case.head.pending
    assert not emit(case, request='a', step=1)
    assert 'a' not in case.head.pending and not case.head.tasks


def test_task_cannot_be_consumed_by_another_request(case):
    window = NS()
    packet = case.head.enqueue('a', dict(valid_codec_frames=1, audio_eos=False), NS(_chunk_window=window))
    raw = case.module._encode(packet, struct.pack('<f', 0.0))
    output = NS(
        req_ids=['b'],
        sampled_token_ids=[[0]],
        multimodal_outputs=[dict(alignment=torch.frombuffer(bytearray(raw), dtype=torch.uint8))],
    )
    with pytest.raises(ValueError, match='another request'):
        case.head.materialize(output)


def test_status_decoder_drops_post_eos_without_leaking_window(case):
    packet = case.head.enqueue('a', dict(valid_codec_frames=1, audio_eos=False), NS(_chunk_window=NS()))
    encoded = json.dumps(dict(packet=packet, blank=True, gpu_frame_status=True)).encode()
    raw = (
        struct.pack('<II', (1 << 31) | (4 + len(encoded) + 20), len(encoded))
        + encoded
        + struct.pack('<fIIII', 0.0, 0, 0, 1, 0)
    )
    output = NS(
        req_ids=['a'],
        sampled_token_ids=[[0]],
        multimodal_outputs=[dict(alignment=torch.frombuffer(bytearray(raw), dtype=torch.uint8))],
    )
    case.head.materialize(output)
    assert not case.head.tasks and not case.calls


@pytest.mark.parametrize('native_materializer', [False, True])
def test_foreground_callback_materializes_once_with_either_native_capability(monkeypatch, native_materializer):
    class Base:
        def get_model(self):
            return self.model

        def _materialize_native_output(self, output):
            return output.get_output()

        def _uses_native_output_materializer(self):
            return native_materializer

        def _finalize_native_data_plane_output(self, output):
            return output

    for name in [
        'vllm',
        'vllm.v1',
        'vllm.v1.outputs',
        'vllm_omni',
        'vllm_omni.worker_v2',
        'vllm_omni.worker_v2.omni_ar_model_runner',
    ]:
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules['vllm.v1.outputs'].AsyncModelRunnerOutput = object
    sys.modules['vllm_omni.worker_v2.omni_ar_model_runner'].OmniARModelRunner = Base
    name = 'chunk_runner_under_test'
    spec = importlib.util.spec_from_file_location(name, PACKAGE / 'chunk_timestamp_runner.py')
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    runner = module.ChunkTimestampARModelRunner()
    value = object()
    head = NS(materialize=Mock(return_value=value))
    runner.model = NS(_timestamp_observer=NS(chunk_head=head))
    raw = object()
    output = NS(copy_event=object(), get_output=lambda: raw)
    assert not runner._uses_native_output_materializer()
    if runner._uses_native_output_materializer():
        result = runner._materialize_native_output(output)
    else:
        result = runner._finalize_native_data_plane_output(output.get_output())
    assert result is value
    head.materialize.assert_called_once_with(raw)


def test_tail_limit_counts_preceding_stream_segments_once(case):
    case.head.register_limit('a', 2048)
    assert not emit(case, step=0)
    assert not emit(case, step=1)
    case.head.register_tail_limit('a', 2)
    assert not emit(case, step=2)
    packets = emit(case, step=3)
    assert [p['frame_step'] for p in packets] == [0, 1, 2, 3]
    assert case.head.limits['a'] == 4
