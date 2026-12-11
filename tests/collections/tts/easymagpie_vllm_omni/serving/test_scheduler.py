# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the EasyMagpie streaming schedulers."""
from __future__ import annotations

import threading
from collections import deque
from collections.abc import Iterable
from threading import Lock
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from easymagpie_vllm_omni.scheduler import (
    EasyMagpieARAsyncScheduler,
    EasyMagpieCodecScheduler,
    _codec_segment_resets_state,
    _commit_native_codec_chunk,
    _set_segment_finished,
)
from vllm.v1.request import RequestStatus
from vllm_omni.core.sched.omni_ar_scheduler import OmniARAsyncScheduler
from vllm_omni.core.sched.omni_generation_scheduler import OmniGenerationScheduler
from vllm_omni.distributed.omni_connectors.transfer_adapter.chunk_transfer_adapter import OmniChunkTransferAdapter


def test_stage_zero_resumes_with_the_latest_text_tokens(monkeypatch):
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    session = SimpleNamespace(
        num_computed_tokens=71, num_tokens=72, additional_information={"text_token": [10], "text_token_start": 0}
    )
    update = SimpleNamespace(additional_information={"text_token": [20], "text_token_start": 1})
    monkeypatch.setattr(OmniARAsyncScheduler, "_update_request_as_session", lambda self, session, update: None)

    scheduler._update_request_as_session(session, update)

    assert session.additional_information == {"text_token": [20], "text_token_start": 1}


def test_scheduler_output_marks_only_the_matching_segment():
    matching = SimpleNamespace(request_id="matching", is_segment_finished=False)
    other = SimpleNamespace(request_id="other", is_segment_finished=False)
    outputs = {0: SimpleNamespace(outputs=[matching, other])}

    _set_segment_finished(outputs, "matching", True)

    assert matching.is_segment_finished is True
    assert other.is_segment_finished is False


@pytest.mark.parametrize("computed", [0, 2])
def test_native_codec_chunk_appends_prompt_without_resetting_state(computed):
    adapter, request = _codec_receiver(computed)
    payload = {"codes": {"audio": torch.ones((3, 2), dtype=torch.long)}}

    assert _receive_codec_chunk(adapter, request, payload)
    assert request.prompt_token_ids == request._all_token_ids == [0] * (computed + 3)
    assert request.num_prompt_tokens == computed + 3
    assert request.num_computed_tokens == computed
    assert request.additional_information["codes"]["audio"].shape == (3, 2)


@pytest.mark.parametrize("boundary", ["is_segment_finished", "finished"])
def test_native_codec_control_marker_never_replays_consumed_frames(boundary):
    adapter, request = _codec_receiver(3)
    request.additional_information = {"codes": {"audio": torch.ones((3, 2), dtype=torch.long)}}
    request.model_intermediate_buffer = request.additional_information

    assert _receive_codec_chunk(adapter, request, {"meta": {boundary: True}})
    assert request.prompt_token_ids == request._all_token_ids == [0, 0, 0]
    assert request.num_prompt_tokens == request.num_computed_tokens == 3
    assert "codes" not in request.additional_information
    assert "codes" not in request.model_intermediate_buffer
    assert adapter._finished_load_reqs == {"request"}
    assert request.resumable == (boundary == "is_segment_finished")


def _receive_codec_chunk(adapter, request, payload):
    return _commit_native_codec_chunk(
        adapter, request, (payload, 1), stage_id=1, req_id="request", chunk_id=1, connector_get_key="request_0_1"
    )


def _codec_receiver(computed):
    adapter = object.__new__(OmniChunkTransferAdapter)
    adapter._easymagpie_num_quantizers = 2
    adapter.model_mode = "generation"
    adapter.get_req_chunk = {"request": 1}
    adapter.segment_finished_requests = set()
    adapter.upstream_exhausted_requests = set()
    adapter._finished_load_reqs = set()
    request = SimpleNamespace(
        prompt_token_ids=[0] * max(1, computed),
        _all_token_ids=[0] * max(1, computed),
        request_id="request",
        resumable=True,
        num_computed_tokens=computed,
        num_prompt_tokens=max(1, computed),
        additional_information=None,
        update_block_hashes=lambda: None,
    )
    return adapter, request


def test_terminal_text_update_does_not_finish_the_existing_codec_request(monkeypatch):
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler.requests = {"stream": SimpleNamespace(resumable=True)}
    accepted = []
    monkeypatch.setattr(OmniGenerationScheduler, "add_request", lambda self, request: accepted.append(request))

    first_http = SimpleNamespace(request_id="http", resumable=False)
    next_text = SimpleNamespace(request_id="stream", resumable=True)
    final_text = SimpleNamespace(request_id="stream", resumable=False)
    for request in (first_http, next_text, final_text):
        scheduler.add_request(request)

    assert accepted == [first_http, next_text]


def test_codec_segment_stop_consumes_late_boundary_readiness(monkeypatch):
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler.chunk_transfer_adapter = SimpleNamespace(
        segment_finished_requests={"request"},
        _finished_load_reqs={"request"},
        requests_with_ready_chunks={"request"},
    )
    scheduler._easymagpie_reset_on_update = set()
    scheduler._easymagpie_segment_requests = set()
    scheduler._easymagpie_stopped_sessions = []
    request = SimpleNamespace(
        request_id="request",
        additional_information={"meta": {"codec_streaming": True}},
        num_computed_tokens=0,
    )
    monkeypatch.setattr(OmniGenerationScheduler, "_handle_stopped_request", lambda self, request: False)

    assert scheduler._handle_stopped_request(request) is False

    assert scheduler.chunk_transfer_adapter.segment_finished_requests == set()
    assert scheduler.chunk_transfer_adapter._finished_load_reqs == set()
    assert scheduler.chunk_transfer_adapter.requests_with_ready_chunks == set()


@pytest.mark.parametrize("cached", [False, True])
def test_dialogue_boundary_resets_codec_before_consuming_queued_update(monkeypatch, cached):
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler.chunk_transfer_adapter = SimpleNamespace(
        segment_finished_requests={"request"},
        _finished_load_reqs={"request"},
        requests_with_ready_chunks={"request"},
    )
    scheduler._easymagpie_reset_on_update = set()
    scheduler._easymagpie_stopped_sessions = []
    scheduler._easymagpie_segment_requests = set()
    request = SimpleNamespace(
        request_id="request",
        additional_information={"meta": {"codec_streaming": torch.tensor(False)}},
    )
    if cached:
        request.model_intermediate_buffer = request.additional_information
        cached_reqs = SimpleNamespace(req_ids=[request.request_id])
        OmniChunkTransferAdapter.attach_cached_additional_information(
            SimpleNamespace(scheduled_cached_reqs=cached_reqs), {request.request_id: request}
        )
        assert request.additional_information is None
    update = SimpleNamespace()
    base_updates = []

    def fake_base_update(self, session, streaming_update):
        base_updates.append((session, streaming_update))

    def fake_base_stop(self, session):
        # OmniGenerationScheduler consumes an already queued update synchronously.
        self._update_request_as_session(session, update)
        return False

    monkeypatch.setattr(OmniGenerationScheduler, "_update_request_as_session", fake_base_update)
    monkeypatch.setattr(OmniGenerationScheduler, "_handle_stopped_request", fake_base_stop)

    assert _codec_segment_resets_state(request) is True
    assert scheduler._handle_stopped_request(request) is False
    assert base_updates == [(request, update)]
    assert scheduler._easymagpie_reset_on_update == set()
    assert scheduler._easymagpie_stopped_sessions == []
    assert scheduler._easymagpie_segment_requests == {"request"}
    assert scheduler.chunk_transfer_adapter.segment_finished_requests == set()


def test_dialogue_boundary_resets_codec_before_a_late_prewarm():
    adapter, request = _codec_receiver(56)
    request.additional_information = {"meta": {"codec_streaming": False}}
    request.streaming_queue = []
    request._output_token_ids = [12]
    request.block_hashes = [object()]
    adapter.receives_chunks = True
    adapter.requests_with_ready_chunks = set()
    adapter._easymagpie_chunk_lock = Lock()
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler.chunk_transfer_adapter = adapter
    scheduler._easymagpie_reset_on_update = set()
    queued, released = [], []
    scheduler._enqueue_waiting_request = queued.append
    scheduler._release_replaced_streaming_prompt_cache = released.append

    assert not scheduler._handle_stopped_request(request)
    assert request.status == RequestStatus.WAITING
    assert queued == [request]

    assert _receive_codec_chunk(adapter, request, {"codes": {"audio": torch.ones((6, 2), dtype=torch.long)}})
    assert request.prompt_token_ids == request._all_token_ids == [0] * 6
    assert request.num_prompt_tokens == 6
    assert request.num_computed_tokens == 0
    assert request._output_token_ids == request.block_hashes == []
    assert scheduler._easymagpie_reset_on_update == set()
    assert released == [request]


@pytest.mark.parametrize("computed", [0, 3])
def test_native_codec_segment_caches_only_previously_admitted_requests(monkeypatch, computed):
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler.chunk_transfer_adapter = SimpleNamespace(segment_finished_requests=set())
    scheduler._easymagpie_reset_on_update = set()
    output = SimpleNamespace(request_id="request", is_segment_finished=False)
    request = SimpleNamespace(request_id="request", additional_information={}, num_computed_tokens=computed)

    def fake_base_stop(self, session):
        return False

    def fake_base_update(self, scheduler_output, model_runner_output):
        self._handle_stopped_request(request)
        return {0: SimpleNamespace(outputs=[output])}

    monkeypatch.setattr(OmniGenerationScheduler, "_handle_stopped_request", fake_base_stop)
    monkeypatch.setattr(OmniGenerationScheduler, "update_from_output", fake_base_update)
    resumed = []
    monkeypatch.setattr(
        EasyMagpieCodecScheduler, "_resume_codec_after_segment", lambda self, session: resumed.append(session)
    )

    scheduler.update_from_output(None, None)

    assert output.is_segment_finished is True
    assert resumed == ([request] if computed else [])
    assert scheduler._easymagpie_segment_requests is None


def test_native_codec_streaming_update_preserves_state_and_resumes_polling():
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler.chunk_transfer_adapter = SimpleNamespace(segment_finished_requests={"request"})
    scheduler.num_waiting_for_streaming_input = 1
    scheduler.log_stats = False

    class _SkippedWaiting(list):
        def remove_requests(self, requests):
            for request in requests:
                self.remove(request)

    original_prompt = [0, 0, 0, 0, 0]
    original_all_tokens = [0, 0, 0, 0, 0]
    session = SimpleNamespace(
        request_id="request",
        prompt_token_ids=original_prompt,
        _all_token_ids=original_all_tokens,
        num_prompt_tokens=5,
        num_computed_tokens=5,
        additional_information={"codes": {"audio": torch.ones((2, 2), dtype=torch.long)}},
        arrival_time=1.0,
        sampling_params="old",
        _output_token_ids=[],
        update_block_hashes=lambda: None,
        status=RequestStatus.WAITING_FOR_STREAMING_REQ,
    )
    scheduler.deferred_waiting = _SkippedWaiting([session])
    scheduler.deferred_waiting.discard = scheduler.deferred_waiting.remove
    scheduler.kv_holding_waiting = _SkippedWaiting([session])
    enqueued = []
    scheduler._enqueue_waiting_request = enqueued.append
    update = SimpleNamespace(
        prompt_token_ids=[0],
        additional_information=None,
        arrival_time=2.0,
        sampling_params="new",
    )

    scheduler._update_request_as_session(session, update)

    assert session.prompt_token_ids is original_prompt
    assert session._all_token_ids is original_all_tokens
    assert session.num_prompt_tokens == 5
    assert session.num_computed_tokens == 5
    assert session.additional_information["codes"]["audio"].shape == (2, 2)
    assert session.arrival_time == 2.0
    assert session.sampling_params == "new"
    assert session.status == RequestStatus.WAITING
    assert scheduler.num_waiting_for_streaming_input == 0
    assert scheduler.chunk_transfer_adapter.segment_finished_requests == set()
    assert scheduler.deferred_waiting == []
    assert scheduler.kv_holding_waiting == []
    assert enqueued == [session]


@pytest.mark.parametrize(
    ("status", "queue_name", "num_waiting"),
    [
        (RequestStatus.WAITING, "waiting", 0),
        (RequestStatus.WAITING_FOR_STREAMING_REQ, "kv_holding_waiting", 1),
    ],
)
def test_native_codec_segment_resume_stays_on_cached_request_path(status, queue_name, num_waiting):
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler.chunk_transfer_adapter = SimpleNamespace(segment_finished_requests={"request"})
    scheduler.num_waiting_for_streaming_input = num_waiting
    scheduler.running = []

    class _RequestQueue(list):
        def remove_requests(self, requests):
            for request in requests:
                self.remove(request)

    session = SimpleNamespace(
        request_id="request",
        prompt_token_ids=[0] * 6,
        _all_token_ids=[0] * 6,
        num_prompt_tokens=6,
        num_computed_tokens=6,
        status=status,
    )
    scheduler.waiting = _RequestQueue()
    scheduler.kv_holding_waiting = _RequestQueue()
    scheduler.deferred_waiting = _RequestQueue()
    scheduler.deferred_waiting.discard = scheduler.deferred_waiting.remove
    scheduler.deferred_waiting.append(session)
    getattr(scheduler, queue_name).append(session)

    scheduler._resume_codec_after_segment(session)

    assert scheduler.waiting == []
    assert scheduler.kv_holding_waiting == []
    assert scheduler.deferred_waiting == []
    assert scheduler.running == [session]
    assert session.status == RequestStatus.RUNNING
    assert session.prompt_token_ids == [0] * 6
    assert session._all_token_ids == [0] * 6
    assert session.num_prompt_tokens == 6
    assert session.num_computed_tokens == 6
    assert scheduler.num_waiting_for_streaming_input == 0
    assert scheduler.chunk_transfer_adapter.segment_finished_requests == set()


@pytest.mark.parametrize("queue", [(), ("update",), ("update", None)])
def test_acoustic_eos_ends_incremental_text_stream_and_drops_queued_input(
    monkeypatch: pytest.MonkeyPatch,
    queue: tuple[str | None, ...],
) -> None:
    """Audio EOS ends the utterance; a speculative async successor then only targets a finished request.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
        queue: Streaming updates pending when the request stops.
    """
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    request = _stopped_stream(last_token=7, queue=queue, text_stream=True)
    seen = []

    def fake_handle_stopped_request(self, req: SimpleNamespace) -> bool:
        """Record the request's resumability and queue, and finish it when it is no longer resumable.

        Args:
            req: Stopped request passed to the base handler.

        Returns:
            Whether the request is finished.
        """
        seen.append((req.resumable, list(req.streaming_queue)))
        return not req.resumable

    monkeypatch.setattr(OmniARAsyncScheduler, "_handle_stopped_request", fake_handle_stopped_request)

    assert scheduler._handle_stopped_request(request) is True
    assert seen == [(False, [])]


@pytest.mark.parametrize("queue", [(), ("next reply",)])
def test_acoustic_eos_ends_only_the_reply_of_a_dialogue_session(
    monkeypatch: pytest.MonkeyPatch,
    queue: tuple[str, ...],
) -> None:
    """A dialogue session ends one reply per EOS and resumes the retained state with the next reply.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
        queue: Streaming updates pending when the request stops.
    """
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    request = _stopped_stream(last_token=7, queue=queue, text_stream=False)
    monkeypatch.setattr(OmniARAsyncScheduler, "_handle_stopped_request", lambda self, req: not req.resumable)

    assert scheduler._handle_stopped_request(request) is False
    assert request.resumable is True and list(request.streaming_queue) == list(queue)


@pytest.mark.parametrize(
    ("info", "text_stream"),
    [
        ({"text_token": [2, 3], "text_token_start": 0}, True),
        ({"text": "Hello.", "reset_codec_on_segment": True}, False),
    ],
)
def test_new_stage0_session_records_whether_it_streams_one_utterance(
    monkeypatch: pytest.MonkeyPatch,
    info: dict[str, Any],
    text_stream: bool,
) -> None:
    """Verify a new Stage-0 session records whether it is an incremental text stream.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
        info: Additional information of the first request.
        text_stream: Whether the request is expected to be recorded as a text stream.
    """
    from vllm_omni.engine.serialization import serialize_additional_information

    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    scheduler.requests = {}
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(stage_id=0))
    scheduler.chunk_transfer_adapter = None
    monkeypatch.setattr(OmniARAsyncScheduler, "add_request", lambda self, request: None)
    request = SimpleNamespace(
        request_id="session",
        resumable=True,
        prompt_token_ids=[0, 0, 0],
        num_prompt_tokens=3,
        additional_information=serialize_additional_information(info),
    )

    scheduler.add_request(request)

    assert request._easymagpie_text_stream is text_stream


def test_segment_limit_keeps_stream_resumable_with_its_queued_update(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify a segment-limit stop keeps a text stream resumable with its queued update.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
    """
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    request = _stopped_stream(last_token=0, queue=("update",), text_stream=True)
    monkeypatch.setattr(OmniARAsyncScheduler, "_handle_stopped_request", lambda self, req: not req.resumable)

    assert scheduler._handle_stopped_request(request) is False
    assert request.resumable is True and list(request.streaming_queue) == ["update"]


def test_acoustic_tail_limit_ends_incremental_text_stream_before_the_final_sentinel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The limit of the acoustic tail ends the utterance; the stream does not pause for the final sentinel.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
    """
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    request = _stopped_stream(last_token=0, text_stream=True, info={"text_token": []})
    monkeypatch.setattr(OmniARAsyncScheduler, "_handle_stopped_request", lambda self, req: not req.resumable)

    assert scheduler._handle_stopped_request(request) is True
    assert request.resumable is False


@pytest.mark.parametrize("resumable", [False, True])
def test_late_placeholder_input_for_a_finished_stream_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
    resumable: bool,
) -> None:
    """The orchestrator turns an update for an unknown stream into add_request; it must not start synthesis.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
        resumable: Whether the late input is marked resumable.
    """
    from vllm_omni.engine.serialization import serialize_additional_information

    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    scheduler.requests = {}
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(stage_id=0))
    scheduler.chunk_transfer_adapter = None
    admitted = []
    monkeypatch.setattr(OmniARAsyncScheduler, "add_request", lambda self, request: admitted.append(request))
    late = SimpleNamespace(
        request_id="stream",
        resumable=resumable,
        prompt_token_ids=[0],
        num_prompt_tokens=1,
        additional_information=serialize_additional_information({"text_token": [], "text_token_start": 5}),
    )

    scheduler.add_request(late)

    assert admitted == []


def test_fresh_stream_prefill_is_still_admitted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify a fresh stream prefill is admitted.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
    """
    from vllm_omni.engine.serialization import serialize_additional_information

    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    scheduler.requests = {}
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(stage_id=0))
    scheduler.chunk_transfer_adapter = None
    admitted = []
    monkeypatch.setattr(OmniARAsyncScheduler, "add_request", lambda self, request: admitted.append(request))
    fresh = SimpleNamespace(
        request_id="stream",
        resumable=True,
        prompt_token_ids=[0, 0, 0],
        num_prompt_tokens=3,
        additional_information=serialize_additional_information({"text_token": [2, 3], "text_token_start": 0}),
    )

    scheduler.add_request(fresh)

    assert admitted == [fresh]


@pytest.mark.parametrize("terminal_arrives_first", [False, True])
def test_native_codec_terminal_prewarm_cannot_recreate_finished_stream(
    monkeypatch: pytest.MonkeyPatch,
    terminal_arrives_first: bool,
) -> None:
    """Verify native codec terminal prewarm cannot recreate finished stream.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
        terminal_arrives_first: Whether the terminal prewarm precedes connector completion.
    """
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler._easymagpie_pending_terminal = set()
    stream = SimpleNamespace(
        request_id="completed-stream",
        streaming_queue=deque(),
        status=RequestStatus.FINISHED_STOPPED,
    )
    scheduler.requests = {stream.request_id: stream}
    scheduler.chunk_transfer_adapter = SimpleNamespace(
        cleanup_receiver=lambda request_id: None, _easymagpie_chunk_lock=threading.RLock()
    )
    admitted = []
    monkeypatch.setattr(OmniGenerationScheduler, "add_request", lambda self, req: admitted.append(req))
    monkeypatch.setattr(OmniGenerationScheduler, "_free_request", lambda self, req, delay_free_blocks=False: None)
    terminal = SimpleNamespace(
        request_id=stream.request_id,
        resumable=False,
        prompt_token_ids=[0],
        _all_token_ids=[0],
        num_prompt_tokens=1,
        update_block_hashes=lambda: None,
    )

    if terminal_arrives_first:
        scheduler.add_request(terminal)
    scheduler._free_request(stream)
    scheduler.requests.clear()
    if not terminal_arrives_first:
        # The connector can finish the codec before the orchestrator forwards
        # the final prewarm. Admitting it again would own the active window but
        # wait forever for chunk zero, which the completed stream already read.
        late_prewarm = SimpleNamespace(**vars(terminal))
        late_prewarm.resumable = True
        scheduler.add_request(late_prewarm)
        scheduler.add_request(terminal)

    assert admitted == []
    assert scheduler._easymagpie_pending_terminal == set()


@pytest.mark.parametrize("request_ids", ["closed", ("closed",), None])
def test_native_codec_abort_clears_pending_terminal_tracking(
    monkeypatch: pytest.MonkeyPatch,
    request_ids: str | Iterable[str] | None,
) -> None:
    """Verify native codec abort clears pending terminal tracking.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
        request_ids: Request identities to finish, or None for all requests.
    """
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler._easymagpie_pending_terminal = {"closed", "other"}
    scheduler.requests = {}
    scheduler.chunk_transfer_adapter = SimpleNamespace(
        _easymagpie_chunk_lock=threading.RLock(), _cancelled_load_reqs=set()
    )
    calls = []
    monkeypatch.setattr(
        OmniGenerationScheduler, "finish_requests", lambda self, ids, status: calls.append((ids, status)) or []
    )

    assert scheduler.finish_requests(request_ids, RequestStatus.FINISHED_ABORTED) == []

    expected = set() if request_ids is None else {"other"}
    assert scheduler._easymagpie_pending_terminal == expected
    assert calls == [(request_ids, RequestStatus.FINISHED_ABORTED)]


def _stopped_stream(
    *,
    last_token: int,
    text_stream: bool,
    queue: Iterable[Any] = (),
    info: dict[str, Any] | None = None,
) -> SimpleNamespace:
    """Build a resumable Stage-0 request that has just stopped on ``last_token``.

    Args:
        last_token: Last sampled token; 7 is the configured stop token.
        text_stream: Whether the request is an incremental text stream.
        queue: Streaming updates pending when the request stops.
        info: Metadata of the segment that stopped, or None for a request without metadata.

    Returns:
        A request namespace with output tokens, sampling parameters, and a streaming queue.
    """
    return SimpleNamespace(
        resumable=True,
        streaming_queue=deque(queue),
        output_token_ids=[0, last_token],
        sampling_params=SimpleNamespace(stop_token_ids=[7], ignore_eos=False),
        eos_token_id=None,
        _easymagpie_text_stream=text_stream,
        additional_information=info,
    )
