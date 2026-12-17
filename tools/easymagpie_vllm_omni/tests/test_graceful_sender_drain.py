# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Queued native audio drains on completion; explicit abort still cancels."""
import importlib.metadata
from collections import defaultdict, deque
from threading import Condition, Lock
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('vllm')
if tuple(importlib.metadata.version(name) for name in ('vllm', 'vllm-omni')) != ('0.35.0', '0.34.0'):
    pytest.skip('Native sender regression targets the supported 0.35/0.34 runtime', allow_module_level=True)
from easymagpie_vllm_omni.compat_latest import install_protocol_aliases

install_protocol_aliases()
pytest.importorskip('vllm_omni')
from easymagpie_vllm_omni.graceful_sender_drain import bind_graceful_sender_drain
from vllm.v1.request import RequestStatus
from vllm_omni.data_entry_keys import CodesStruct, MetaStruct, OmniPayloadStruct
from vllm_omni.distributed.omni_connectors.transfer_adapter.chunk_transfer_adapter import OmniChunkTransferAdapter


def fixture(patched, when='before', failure=None):
    a = object.__new__(OmniChunkTransferAdapter)
    a._sender_state_lock = Lock()
    a._save_cond = Condition()
    a._sender_tokens = {}
    a._segment_generation = defaultdict(int)
    a.requests_num_chunks_sent = defaultdict(int)
    a.put_req_chunk = defaultdict(int)
    a.ramp_chunk_count = defaultdict(int)
    a.request_payload = {}
    a.code_prompt_token_ids = defaultdict(list)
    a._adaptive_states = {}
    a._pending_streaming_prefills = {}
    a._pending_save_reqs = deque()
    a.request_ids_mapping = {'q': 'external'}
    a.requests_origin_status = {}
    a._processor_accepts_step_tokens = {}
    a.waiting_for_chunk_waiting_requests = deque()
    a.waiting_for_chunk_running_requests = deque()
    a._held_non_active = deque()
    a.cleanup_receiver = lambda rid: None
    errors = []
    a.record_send_failure = lambda rid, message: errors.append((rid, message))
    puts = []
    stored = {}

    class Connector:
        stage_id = 0

        def put(self, **kwargs):
            data = kwargs['data']
            terminal = bool(data.meta.finished)
            if terminal and failure == 'raise':
                raise RuntimeError('simulated connector failure')
            if terminal and failure == 'false':
                return False, 0, None
            puts.append((kwargs['put_key'], terminal))
            stored[kwargs['put_key']] = data
            if not terminal and when == 'after_put':
                a.cleanup_sender('external')
            return True, 1, None

    a.connector = Connector()

    def processor(transfer_manager, multimodal_output, request, is_finished=False):
        if multimodal_output is None:
            return None
        if when == 'during_processor':
            a.cleanup_sender('external')
        codes = torch.zeros(8, 16, dtype=torch.long)
        codes[-1, 0] = 4097
        return OmniPayloadStruct(
            codes=CodesStruct(audio=codes), meta=MetaStruct(finished=torch.tensor(False), codec_streaming=True)
        )

    a.custom_process_next_stage_input_func = processor
    req = NS(
        request_id='q',
        external_req_id='external',
        resumable=True,
        status=RequestStatus.RUNNING,
        _omni_segment_generation=0,
        additional_information={},
        is_finished=lambda: False,
    )
    if patched:
        assert bind_graceful_sender_drain(a)
    data = a._admit_save(
        {'codes.audio': torch.zeros(8, 16, dtype=torch.long)},
        req,
        True,
        confirmed_num_computed_tokens=108,
        segment_generation=0,
        snapshot=False,
    )
    endreq = NS(**vars(req))
    endreq.resumable = False
    endreq._omni_segment_generation = 1
    terminal = a._admit_save(
        None,
        endreq,
        False,
        confirmed_num_computed_tokens=108,
        segment_generation=1,
        force_request_finished=True,
        snapshot=False,
    )
    assert data and terminal
    a.put_req_chunk['external'] = 4
    return a, req, data, terminal, puts, stored, errors


@pytest.mark.parametrize('when', ['before', 'during_processor', 'after_put'])
@pytest.mark.parametrize('patched', [False, True])
def test_graceful_cleanup_preserves_every_admitted_audio_chunk(when, patched):
    a, req, data, terminal, puts, stored, errors = fixture(patched, when)
    if when == 'before':
        a.cleanup_sender('external')
    a._send_single_request(data)
    a._send_single_request(terminal)
    frames = sum(
        int(x.codes.audio.shape[0]) for x in stored.values() if x.codes is not None and x.codes.audio is not None
    )
    assert frames == (8 if patched or when == 'after_put' else 0)
    if patched:
        assert puts == [('external_0_4', False), ('external_0_5', True)]
    assert not a._sender_tokens


@pytest.mark.parametrize('status', [RequestStatus.FINISHED_ABORTED, RequestStatus.FINISHED_ERROR])
def test_explicit_abort_or_error_preserves_native_cancellation(status):
    a, req, data, terminal, puts, stored, errors = fixture(True)
    a.finish_requests('q', status, {'q': req})
    a._send_single_request(data)
    a._send_single_request(terminal)
    assert puts == [('external_0_4', True)]
    assert not a._sender_tokens


def test_reused_external_id_cannot_join_a_draining_generation():
    a, req, data, terminal, puts, stored, errors = fixture(True)
    new = NS(**vars(req))
    new.request_id = 'next'
    blocked = a._admit_save(None, new, False, confirmed_num_computed_tokens=109, segment_generation=2, snapshot=False)
    assert blocked is None and errors[0][0] == 'next'
    a.cleanup_sender('external')
    a._send_single_request(data)
    a._send_single_request(terminal)
    assert puts == [('external_0_4', False), ('external_0_5', True)]
    assert not a._sender_tokens


@pytest.mark.parametrize('failure', ['false', 'raise'])
def test_failed_terminal_put_reclaims_sender_generation(failure):
    a, req, data, terminal, puts, stored, errors = fixture(True, failure=failure)
    a.cleanup_sender('external')
    a._send_single_request(data)
    if failure == 'raise':
        with pytest.raises(RuntimeError, match='simulated connector failure'):
            a._send_single_request(terminal)
    else:
        a._send_single_request(terminal)
        assert errors
    assert not a._sender_tokens
