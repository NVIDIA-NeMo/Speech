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
"""Tests for the vLLM-Omni 0.24 async scheduler compatibility layer."""
from __future__ import annotations

import threading
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import torch
from easymagpie_vllm_omni.scheduler import (
    EasyMagpieARAsyncScheduler,
    EasyMagpieCodecScheduler,
    _codec_segment_resets_state,
    _poll_native_codec_chunk,
    _set_segment_finished,
)
from vllm.v1.request import RequestStatus
from vllm_omni.core.sched.omni_ar_scheduler import OmniARAsyncScheduler
from vllm_omni.core.sched.omni_generation_scheduler import OmniGenerationScheduler
from vllm_omni.distributed.omni_connectors.transfer_adapter.chunk_transfer_adapter import OmniChunkTransferAdapter

if TYPE_CHECKING:
    from collections.abc import Iterable

    from vllm.v1.request import Request
    from vllm_omni.request import OmniRequest


def test_no_stop_is_inert_for_non_resumable_requests(monkeypatch):
    """A plain HTTP request never hits a segment stop, so the override must pass
    ``super()`` through unchanged and leave request accounting untouched."""
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    scheduler.requests = {}
    request = SimpleNamespace(
        async_tokens_to_discard=0,
        num_computed_tokens=20,
        num_output_placeholders=0,
    )

    def fake_update_request_with_output(self, req, new_token_ids):
        return new_token_ids, False  # no stop this step

    def fake_update_from_output(self, scheduler_output, model_runner_output):
        self._update_request_with_output(request, [7])
        return "outputs"

    monkeypatch.setattr(OmniARAsyncScheduler, "_update_request_with_output", fake_update_request_with_output)
    monkeypatch.setattr(OmniARAsyncScheduler, "update_from_output", fake_update_from_output)

    outputs = scheduler.update_from_output(None, None)

    assert outputs == "outputs"
    assert request.async_tokens_to_discard == 0
    assert request.num_computed_tokens == 20
    assert request.num_output_placeholders == 0


def test_terminal_stop_without_discard_is_inert(monkeypatch):
    """HTTP requests end on a normal audio-EOS stop (not a resumable segment
    stop), so omni arms no discard and the override must not roll anything back."""
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    scheduler.requests = {}
    request = SimpleNamespace(
        async_tokens_to_discard=0,
        num_computed_tokens=20,
        num_output_placeholders=0,
    )

    def fake_update_request_with_output(self, req, new_token_ids):
        req.num_output_placeholders = 0  # terminal stop, nothing else in flight
        return new_token_ids, True

    def fake_update_from_output(self, scheduler_output, model_runner_output):
        self._update_request_with_output(request, [7])
        return "outputs"  # omni does not arm a discard for a terminal stop

    monkeypatch.setattr(OmniARAsyncScheduler, "_update_request_with_output", fake_update_request_with_output)
    monkeypatch.setattr(OmniARAsyncScheduler, "update_from_output", fake_update_from_output)

    outputs = scheduler.update_from_output(None, None)

    assert outputs == "outputs"
    assert request.async_tokens_to_discard == 0
    assert request.num_computed_tokens == 20


@pytest.mark.parametrize("remaining_placeholders", [0, 1, 2])
def test_segment_stop_discards_and_rolls_back_exact_inflight_count(monkeypatch, remaining_placeholders):
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    scheduler.requests = {}
    request = SimpleNamespace(
        async_tokens_to_discard=0,
        num_computed_tokens=20,
        num_output_placeholders=remaining_placeholders + 1,
    )

    def fake_update_request_with_output(self, req, new_token_ids):
        req.num_output_placeholders -= 1  # stopping token returned
        return new_token_ids, True

    def fake_update_from_output(self, scheduler_output, model_runner_output):
        self._update_request_with_output(request, [7])
        request.async_tokens_to_discard = 1
        request.num_output_placeholders = 0
        return "outputs"

    monkeypatch.setattr(OmniARAsyncScheduler, "_update_request_with_output", fake_update_request_with_output)
    monkeypatch.setattr(OmniARAsyncScheduler, "update_from_output", fake_update_from_output)

    outputs = scheduler.update_from_output(None, None)

    assert outputs == "outputs"
    assert request.async_tokens_to_discard == remaining_placeholders
    assert request.num_computed_tokens == 20 - remaining_placeholders


def test_terminal_streaming_output_clears_segment_marker(monkeypatch):
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    scheduler.requests = {}
    request = SimpleNamespace(
        request_id="request",
        resumable=False,
        async_tokens_to_discard=0,
        num_computed_tokens=20,
        num_output_placeholders=1,
    )
    output = SimpleNamespace(request_id="request", is_segment_finished=True)

    def fake_update_request_with_output(self, req, new_token_ids):
        req.num_output_placeholders = 0
        return new_token_ids, True

    def fake_update_from_output(self, scheduler_output, model_runner_output):
        self._update_request_with_output(request, [7])
        return {0: SimpleNamespace(outputs=[output])}

    monkeypatch.setattr(OmniARAsyncScheduler, "_update_request_with_output", fake_update_request_with_output)
    monkeypatch.setattr(OmniARAsyncScheduler, "update_from_output", fake_update_from_output)

    scheduler.update_from_output(None, None)

    assert output.is_segment_finished is False


def test_final_streaming_sentinel_marks_session_non_resumable(monkeypatch):
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    request = SimpleNamespace(resumable=True, streaming_queue=deque([None]))

    def fake_handle_stopped_request(self, req):
        assert req.resumable is False
        return True

    monkeypatch.setattr(OmniARAsyncScheduler, "_handle_stopped_request", fake_handle_stopped_request)

    assert scheduler._handle_stopped_request(request) is True
    assert request.resumable is False


def test_empty_streaming_queue_remains_resumable_while_waiting(monkeypatch):
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    request = SimpleNamespace(resumable=True, streaming_queue=deque())
    monkeypatch.setattr(OmniARAsyncScheduler, "_handle_stopped_request", lambda self, req: False)

    assert scheduler._handle_stopped_request(request) is False
    assert request.resumable is True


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


def test_fresh_stream_prefill_is_still_admitted_with_its_prompt_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify a fresh stream prefill is admitted and records its prompt length.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
    """
    from vllm_omni.engine.serialization import deserialize_additional_information, serialize_additional_information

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
    assert deserialize_additional_information(fresh.additional_information)["_stream_prompt_len"] == 3


def test_final_streaming_update_sends_terminal_codec_payload_for_waiting_session(monkeypatch):
    class _Session(SimpleNamespace):
        def is_finished(self):
            return RequestStatus.is_finished(self.status)

    session = _Session(
        request_id="request",
        external_req_id="request",
        status=RequestStatus.WAITING_FOR_STREAMING_REQ,
        resumable=True,
        additional_information={"reset_codec_on_segment": True},
    )
    terminal_payloads = []
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    scheduler.requests = {session.request_id: session}
    scheduler.chunk_transfer_adapter = SimpleNamespace(save_async=lambda **kwargs: terminal_payloads.append(kwargs))
    final_update = SimpleNamespace(request_id="request", resumable=False)
    base_updates = []
    monkeypatch.setattr(OmniARAsyncScheduler, "add_request", lambda self, request: base_updates.append(request))

    scheduler.add_request(final_update)

    assert base_updates == [final_update]
    assert len(terminal_payloads) == 1
    terminal_request = terminal_payloads[0]["request"]
    assert terminal_request is not session
    assert terminal_request.is_finished()
    assert terminal_request.resumable is False
    assert terminal_payloads[0]["multimodal_output"] is None
    assert terminal_payloads[0]["is_segment_finished"] is True
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert session.resumable is True


def test_resume_uses_exact_discard_count_and_forwards_chunk_metadata(monkeypatch):
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(stage_id=0))
    session = SimpleNamespace(
        async_tokens_to_discard=0,
        num_computed_tokens=20,
        num_output_placeholders=2,
        num_tokens=23,
        max_tokens=1,
        additional_information={"text_token": [1]},
    )
    update = SimpleNamespace(max_tokens=5, additional_information={"text_token": [2, 3]})

    def fake_update_request_as_session(self, req, streaming_update):
        req.async_tokens_to_discard = 1
        req.num_computed_tokens -= req.num_output_placeholders
        req.num_output_placeholders = 0

    monkeypatch.setattr(OmniARAsyncScheduler, "_update_request_as_session", fake_update_request_as_session)

    scheduler._update_request_as_session(session, update)

    assert session.async_tokens_to_discard == 2
    assert session.num_computed_tokens == 18
    assert session.max_tokens == 5
    assert session.additional_information == {"text_token": [2, 3]}


def test_scheduler_output_marks_only_the_matching_segment():
    matching = SimpleNamespace(request_id="matching", is_segment_finished=False)
    other = SimpleNamespace(request_id="other", is_segment_finished=False)
    outputs = {0: SimpleNamespace(outputs=[matching, other])}

    _set_segment_finished(outputs, "matching", True)

    assert matching.is_segment_finished is True
    assert other.is_segment_finished is False


@pytest.mark.parametrize(
    "empty_codes", [None, torch.empty(0, dtype=torch.long), torch.empty((0, 2), dtype=torch.long)]
)
def test_native_codec_terminal_only_chunk_does_not_replay_previous_audio(empty_codes: torch.Tensor | None) -> None:
    """A final wire notification must not reuse codes retained by native metadata merging.

    Args:
        empty_codes: Empty audio codes in the terminal payload, or None to omit codes.
    """
    payload = {"meta": {"finished": True}}
    if empty_codes is not None:
        payload["codes"] = {"audio": empty_codes}
    adapter = object.__new__(OmniChunkTransferAdapter)
    adapter.connector = SimpleNamespace(stage_id=1, get=lambda *args: (payload, 0))
    adapter.model_mode = "generation"
    adapter._easymagpie_num_quantizers = 2
    adapter._easymagpie_chunk_lock = threading.Lock()
    adapter.get_req_chunk = {"request": 1}
    adapter.request_ids_mapping = {}
    adapter.finished_requests = set()
    adapter.segment_finished_requests = set()
    adapter._finished_load_reqs = set()
    request = SimpleNamespace(
        prompt_token_ids=[0, 0, 0],
        request_id="request",
        _all_token_ids=[0, 0, 0],
        num_computed_tokens=3,
        num_prompt_tokens=3,
        resumable=True,
        additional_information={"codes": {"audio": torch.ones((3, 2), dtype=torch.long)}},
        update_block_hashes=lambda: None,
    )

    assert _poll_native_codec_chunk(adapter, request) is True
    assert request.prompt_token_ids == [0, 0, 0]
    assert request._all_token_ids == [0, 0, 0]
    assert request.num_prompt_tokens == request.num_computed_tokens == 3
    assert request.resumable is False
    assert adapter.finished_requests == adapter._finished_load_reqs == {"request"}
    assert adapter.get_req_chunk == {"request": 2}


def test_native_codec_chunk_appends_prompt_without_resetting_state(monkeypatch):
    adapter = object.__new__(OmniChunkTransferAdapter)
    adapter._easymagpie_num_quantizers = 2
    adapter._easymagpie_chunk_lock = threading.Lock()
    adapter.get_req_chunk = {"request": 1}
    request = SimpleNamespace(
        prompt_token_ids=[0, 0],
        request_id="request",
        _all_token_ids=[0, 0],
        num_computed_tokens=2,
        num_prompt_tokens=2,
        additional_information=None,
        update_block_hashes=lambda: None,
    )

    def fake_poll(self, req):
        req.prompt_token_ids = [0]
        req._all_token_ids[:] = []
        req.num_computed_tokens = 0
        req.additional_information = {"codes": {"audio": torch.ones((3, 2), dtype=torch.long)}}
        return True

    monkeypatch.setattr(OmniChunkTransferAdapter, "_poll_single_request", fake_poll)

    assert _poll_native_codec_chunk(adapter, request) is True
    assert request.prompt_token_ids == [0, 0, 0, 0, 0]
    assert request._all_token_ids == [0, 0, 0, 0, 0]
    assert request.num_prompt_tokens == 5
    assert request.num_computed_tokens == 2
    assert request.additional_information["codes"]["audio"].shape == (3, 2)

    prewarm_request = SimpleNamespace(
        prompt_token_ids=[0],
        request_id="request",
        _all_token_ids=[0],
        num_computed_tokens=0,
        num_prompt_tokens=1,
        additional_information=None,
        update_block_hashes=lambda: None,
    )
    assert _poll_native_codec_chunk(adapter, prewarm_request) is True
    assert prewarm_request.prompt_token_ids == [0, 0, 0]
    assert prewarm_request._all_token_ids == [0, 0, 0]
    assert prewarm_request.num_computed_tokens == 0


@pytest.mark.parametrize("capacity", [1, 2])
def test_native_codec_pressure_keeps_computed_streams_off_new_request_path(
    monkeypatch: pytest.MonkeyPatch,
    capacity: int,
) -> None:
    """Verify native codec pressure keeps computed streams off new request path.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
        capacity: Maximum number of physical token rows or sequence slots.
    """
    adapter = object.__new__(OmniChunkTransferAdapter)
    adapter.connector = SimpleNamespace(stage_id=1)
    adapter.scheduler_max_num_seqs = capacity
    adapter._active_window = 0
    adapter._active_streams = {}
    adapter._held_non_active = deque()
    adapter.finished_requests = set()
    adapter.waiting_for_chunk_waiting_requests = deque()
    adapter.waiting_for_chunk_running_requests = deque()
    adapter._finished_load_reqs = set()
    adapter.requests_origin_status = {}
    streams = [
        SimpleNamespace(request_id=f"stream-{i}", status=RequestStatus.RUNNING, num_computed_tokens=140)
        for i in range(capacity + 1)
    ]
    adapter.requests_with_ready_chunks = {stream.request_id for stream in streams}

    def fake_init(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Initialize the minimal scheduler state needed by the pressure test.

        Args:
            *args: Additional positional arguments forwarded to the base API or accepted by the test double.
            **kwargs: Additional keyword arguments forwarded to the base API or accepted by the test double.
        """
        self.chunk_transfer_adapter = adapter
        self.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(num_stacked_codebooks=16))
        )

    monkeypatch.setattr(OmniGenerationScheduler, "__init__", fake_init)
    EasyMagpieCodecScheduler()

    class _Waiting(list):
        """Test double for Waiting behavior."""

        def prepend_requests(self, requests: Iterable[Request]) -> None:
            """Record requests returned to the waiting queue.

            Args:
                requests: Live requests indexed by physical identity.
            """
            self[:0] = requests

    waiting = _Waiting()
    running = list(streams)
    adapter.process_pending_chunks(waiting, running)

    # Re-admitting a computed stream through scheduled_new_reqs schedules all
    # 146 historical placeholders against only its current six-frame payload.
    assert waiting == []
    assert running == streams[:capacity]
    assert list(adapter._held_non_active) == streams[capacity:]

    # Held requests keep their cached state across ticks, and the next stream
    # can proceed after a terminal chunk releases an active-window entry.
    adapter.restore_queues(waiting, running)
    running.remove(streams[0])
    adapter.finished_requests.add(streams[0].request_id)
    adapter._evict_finished_active_streams({streams[0].request_id})
    adapter.process_pending_chunks(waiting, running)
    assert waiting == []
    assert running == streams[1:]
    assert all(stream.num_computed_tokens == 140 for stream in running)


@pytest.mark.parametrize("resumable", [False, True])
def test_native_codec_prewarm_waits_for_real_payload_before_admission(
    monkeypatch: pytest.MonkeyPatch,
    resumable: bool,
) -> None:
    """Verify native codec prewarm waits for real payload before admission.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
        resumable: Whether further input chunks may arrive.
    """
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler._easymagpie_pending_terminal = set()
    scheduler.requests = {}
    request = SimpleNamespace(
        request_id="new-stream",
        resumable=resumable,
        prompt_token_ids=[0] * 20,
        _all_token_ids=[0] * 20,
        num_prompt_tokens=20,
        num_computed_tokens=0,
        update_block_hashes=lambda: None,
    )
    admitted = []
    monkeypatch.setattr(OmniGenerationScheduler, "add_request", lambda self, req: admitted.append(req))

    scheduler.add_request(request)

    assert admitted == [request]
    assert request.prompt_token_ids == []
    assert request._all_token_ids == []
    assert request.num_prompt_tokens == 0


def test_native_codec_abort_releases_active_stream_for_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify native codec abort releases active stream for reuse.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
    """
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler._easymagpie_pending_terminal = set()
    request = SimpleNamespace(request_id="aborted")
    adapter = object.__new__(OmniChunkTransferAdapter)
    adapter._active_window = 1
    adapter._easymagpie_chunk_lock = threading.RLock()
    adapter._active_streams = {"aborted": request}
    adapter.finished_requests = set()
    adapter.segment_finished_requests = set()
    adapter.get_req_chunk = {"aborted": 2}
    adapter.requests_with_ready_chunks = {"aborted"}
    adapter.request_ids_mapping = {}
    adapter.requests_origin_status = {}
    adapter._cancelled_load_reqs = set()
    adapter._finished_load_reqs = set()
    scheduler.chunk_transfer_adapter = adapter
    monkeypatch.setattr(OmniGenerationScheduler, "_free_request", lambda self, req, delay_free_blocks=False: "freed")

    assert scheduler._free_request(request) == "freed"

    replacement = SimpleNamespace(request_id="replacement")
    adapter._promote_active_streams([replacement])
    assert adapter._active_streams == {"replacement": replacement}
    assert "aborted" not in adapter.requests_with_ready_chunks


def test_retired_codec_receive_task_cannot_recreate_receiver_maps(monkeypatch: pytest.MonkeyPatch) -> None:
    """A receive task dequeued before abort must drain without polling again.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
    """
    scheduler, adapter, request = _codec_receiver_for_retirement()
    monkeypatch.setattr(OmniGenerationScheduler, "_free_request", lambda self, req, delay_free_blocks=False: "freed")
    calls = []
    adapter.connector.get = lambda *args: calls.append(args)

    assert scheduler._free_request(request) == "freed"
    # The native recv loop writes this mapping after dequeue, outside the poll lock.
    adapter.request_ids_mapping[request.request_id] = request.external_req_id
    before = dict(vars(request))
    assert _poll_native_codec_chunk(adapter, request) is True
    assert vars(request) == before
    assert calls == []
    assert not adapter.get_req_chunk
    assert not adapter.request_ids_mapping
    assert not adapter._finished_load_reqs


def test_codec_retirement_waits_for_active_receive_before_clearing_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """An active native receive cannot republish its counters after cleanup.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
    """
    scheduler, adapter, request = _codec_receiver_for_retirement()
    monkeypatch.setattr(OmniGenerationScheduler, "_free_request", lambda self, req, delay_free_blocks=False: "freed")
    entered, release, retiring = threading.Event(), threading.Event(), threading.Event()

    def blocked_get(*args: Any) -> tuple[dict[str, dict[str, torch.Tensor]], int]:
        """Signal entry and block until released, then return one codec frame.

        Args:
            *args: Ignored connector ``get`` arguments.

        Returns:
            A payload with one two-codebook audio frame and its size.
        """
        entered.set()
        assert release.wait(timeout=2)
        return {"codes": {"audio": torch.ones((1, 2), dtype=torch.long)}}, 0

    def retire() -> Any:
        """Signal retirement start and free the request.

        Returns:
            The result of the scheduler's ``_free_request``.
        """
        retiring.set()
        return scheduler._free_request(request)

    adapter.connector.get = blocked_get
    with ThreadPoolExecutor(max_workers=2) as executor:
        poll = executor.submit(_poll_native_codec_chunk, adapter, request)
        assert entered.wait(timeout=2)
        free = executor.submit(retire)
        try:
            assert retiring.wait(timeout=2)
            with pytest.raises(TimeoutError):
                free.result(timeout=0.05)
        finally:
            release.set()
        assert poll.result(timeout=2) is True
        assert free.result(timeout=2) == "freed"
    assert not adapter.get_req_chunk
    assert not adapter.request_ids_mapping
    assert not adapter._finished_load_reqs


def test_codec_retirement_does_not_accumulate_cancellation_identities(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify repeated codec retirements drain dequeued receives without retaining cancellation identities.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
    """
    scheduler, adapter, request = _codec_receiver_for_retirement()
    monkeypatch.setattr(OmniGenerationScheduler, "_free_request", lambda self, req, delay_free_blocks=False: None)
    for index in range(64):
        request = SimpleNamespace(**{**vars(request), "request_id": f"codec-{index}"})
        scheduler._free_request(request)
        # Even repeated dequeued tasks must drain using the request marker,
        # without growing a process-lifetime set of retired identities.
        for _ in range(2):
            adapter.request_ids_mapping[request.request_id] = request.external_req_id
            assert _poll_native_codec_chunk(adapter, request) is True
        assert not adapter._cancelled_load_reqs
        assert not adapter.request_ids_mapping


@pytest.mark.parametrize("fail_after_cleanup", [False, True])
def test_codec_output_cleanup_does_not_restore_retired_cancellation_ids(
    monkeypatch: pytest.MonkeyPatch,
    fail_after_cleanup: bool,
) -> None:
    """Native output handling calls adapter.cleanup() after _free_request().

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
        fail_after_cleanup: Whether native output handling raises after the adapter cleanup.
    """
    scheduler, adapter, request = _codec_receiver_for_retirement()
    scheduler.requests = {request.request_id: request, "live": SimpleNamespace()}
    adapter._cancelled_load_reqs.add("live")
    for name in (
        "put_req_chunk",
        "request_payload",
        "code_prompt_token_ids",
        "requests_num_chunks_sent",
        "_pending_streaming_prefills",
    ):
        setattr(adapter, name, {})

    def free(
        self,
        req: SimpleNamespace,
        delay_free_blocks: bool = False,
    ) -> None:
        """Remove the request from the scheduler's request map.

        Args:
            req: Request to free.
            delay_free_blocks: Unused block-freeing flag.
        """
        del self.requests[req.request_id]

    def native_update(
        self,
        scheduler_output: Any,
        model_runner_output: Any,
    ) -> dict[Any, Any]:
        """Free the request and run the adapter cleanup, optionally failing afterwards.

        Args:
            scheduler_output: Unused scheduler output.
            model_runner_output: Unused model runner output.

        Returns:
            An empty engine-core output map.

        Raises:
            RuntimeError: If ``fail_after_cleanup`` is set.
        """
        self._free_request(request)
        # Exercise the real pinned adapter cleanup following native generation
        # output handling, including the zero-token pending-finish path.
        adapter.cleanup(request.request_id, request.external_req_id)
        if fail_after_cleanup:
            raise RuntimeError("output failure after cleanup")
        return {}

    monkeypatch.setattr(OmniGenerationScheduler, "_free_request", free)
    monkeypatch.setattr(OmniGenerationScheduler, "update_from_output", native_update)
    if fail_after_cleanup:
        with pytest.raises(RuntimeError, match="output failure after cleanup"):
            scheduler.update_from_output(None, None)
    else:
        assert scheduler.update_from_output(None, None) == {}

    assert request._easymagpie_receiver_retired
    assert scheduler._easymagpie_freed_receiver_ids is None
    assert adapter._cancelled_load_reqs == {"live"}
    # A callback dequeued before normal completion is still protected by the
    # actual retired Request even after its cancellation identity is released.
    adapter.request_ids_mapping[request.request_id] = request.external_req_id
    assert _poll_native_codec_chunk(adapter, request) is True
    assert not adapter.request_ids_mapping
    assert adapter._cancelled_load_reqs == {"live"}


def test_repeated_codec_abort_drops_unknown_ids_and_preserves_live_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify aborting already freed codec requests leaves only live cancellation identities.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
    """
    scheduler, adapter, request = _codec_receiver_for_retirement()
    scheduler.requests = {"live": request}
    scheduler._easymagpie_pending_terminal = set()
    adapter._cancelled_load_reqs.add("live")

    def finish(
        self,
        ids: Iterable[str],
        status: RequestStatus,
    ) -> list[tuple[str, int]]:
        """Mark the requests as cancelled on the adapter.

        Args:
            ids: Request identifiers to finish.
            status: Unused finish status.

        Returns:
            An empty list of finished requests.
        """
        self.chunk_transfer_adapter._cancelled_load_reqs.update(ids)
        return []

    monkeypatch.setattr(OmniGenerationScheduler, "finish_requests", finish)
    for index in range(64):
        assert scheduler.finish_requests((f"already-freed-{index}",), RequestStatus.FINISHED_ABORTED) == []
        assert adapter._cancelled_load_reqs == {"live"}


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


def test_native_codec_empty_segment_marker_wakes_scheduler_without_resetting_state(monkeypatch):
    adapter = object.__new__(OmniChunkTransferAdapter)
    adapter._easymagpie_num_quantizers = 2
    adapter._easymagpie_chunk_lock = threading.Lock()
    adapter.segment_finished_requests = set()
    adapter._finished_load_reqs = set()
    request = SimpleNamespace(
        prompt_token_ids=[0, 0, 0],
        request_id="request",
        _all_token_ids=[0, 0, 0],
        num_computed_tokens=3,
        num_prompt_tokens=3,
        additional_information={"codes": {"audio": torch.ones((3, 2), dtype=torch.long)}},
        update_block_hashes=lambda: None,
    )

    def fake_poll(self, req):
        # The base adapter resets these fields before deciding that an empty
        # non-terminal segment marker is not a schedulable codec chunk.
        req.prompt_token_ids = []
        req._all_token_ids[:] = []
        req.num_prompt_tokens = 0
        req.num_computed_tokens = 0
        req.additional_information = {"meta": {"is_segment_finished": True}}
        self.segment_finished_requests.add(req.request_id)
        return False

    monkeypatch.setattr(OmniChunkTransferAdapter, "_poll_single_request", fake_poll)

    assert _poll_native_codec_chunk(adapter, request) is True
    assert request.prompt_token_ids == [0, 0, 0]
    assert request._all_token_ids == [0, 0, 0]
    assert request.num_prompt_tokens == 3
    assert request.num_computed_tokens == 3
    assert adapter._finished_load_reqs == {"request"}


def test_codec_segment_stop_consumes_late_boundary_readiness(monkeypatch):
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler._easymagpie_pending_terminal = set()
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
        additional_information={"meta": {"codec_streaming": False}},
    )
    monkeypatch.setattr(OmniGenerationScheduler, "_handle_stopped_request", lambda self, request: False)

    assert scheduler._handle_stopped_request(request) is False

    assert scheduler.chunk_transfer_adapter.segment_finished_requests == set()
    assert scheduler.chunk_transfer_adapter._finished_load_reqs == set()
    assert scheduler.chunk_transfer_adapter.requests_with_ready_chunks == set()


def test_dialogue_boundary_resets_codec_before_consuming_queued_update(monkeypatch):
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler._easymagpie_pending_terminal = set()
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


def test_native_codec_update_marks_resumable_segment_output(monkeypatch):
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler._easymagpie_pending_terminal = set()
    scheduler.chunk_transfer_adapter = SimpleNamespace(segment_finished_requests=set())
    scheduler._easymagpie_reset_on_update = set()
    output = SimpleNamespace(request_id="request", is_segment_finished=False)
    request = SimpleNamespace(request_id="request", additional_information={})

    def fake_base_stop(self, session):
        return False

    def fake_base_update(self, scheduler_output, model_runner_output):
        self._handle_stopped_request(request)
        return {0: SimpleNamespace(outputs=[output])}

    monkeypatch.setattr(OmniGenerationScheduler, "_handle_stopped_request", fake_base_stop)
    monkeypatch.setattr(OmniGenerationScheduler, "update_from_output", fake_base_update)
    monkeypatch.setattr(EasyMagpieCodecScheduler, "_resume_codec_after_segment", lambda self, session: None)

    scheduler.update_from_output(None, None)

    assert output.is_segment_finished is True
    assert scheduler._easymagpie_segment_requests is None


def test_native_codec_streaming_update_preserves_state_and_resumes_polling():
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler._easymagpie_pending_terminal = set()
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
    scheduler.skipped_waiting = _SkippedWaiting([session])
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
    assert scheduler.skipped_waiting == []
    assert enqueued == [session]


@pytest.mark.parametrize(
    ("status", "queue_name", "num_waiting"),
    [
        (RequestStatus.WAITING, "waiting", 0),
        (RequestStatus.WAITING_FOR_STREAMING_REQ, "skipped_waiting", 1),
    ],
)
@pytest.mark.parametrize("computed_tokens", [0, 6])
def test_native_codec_segment_resume_stays_on_cached_request_path(
    status,
    queue_name,
    num_waiting,
    computed_tokens,
):
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler._easymagpie_pending_terminal = set()
    scheduler.chunk_transfer_adapter = SimpleNamespace(segment_finished_requests={"request"})
    scheduler.num_waiting_for_streaming_input = num_waiting
    scheduler.running = []

    class _RequestQueue(list):
        def add_request(self, request: OmniRequest) -> None:
            """Admit a request or apply its next streaming update.

            Args:
                request: Incoming engine request.
            """
            self.append(request)

        def remove_requests(self, requests):
            for request in requests:
                self.remove(request)

    session = SimpleNamespace(
        request_id="request",
        prompt_token_ids=[0] * computed_tokens,
        _all_token_ids=[0] * computed_tokens,
        num_prompt_tokens=computed_tokens,
        num_computed_tokens=computed_tokens,
        status=status,
    )
    scheduler.waiting = _RequestQueue()
    scheduler.skipped_waiting = _RequestQueue()
    getattr(scheduler, queue_name).append(session)

    scheduler._resume_codec_after_segment(session)

    assert scheduler.waiting == ([] if computed_tokens else [session])
    assert scheduler.skipped_waiting == []
    assert scheduler.running == ([session] if computed_tokens else [])
    assert session.status == (RequestStatus.RUNNING if computed_tokens else RequestStatus.WAITING)
    assert session.prompt_token_ids == [0] * computed_tokens
    assert session._all_token_ids == [0] * computed_tokens
    assert session.num_prompt_tokens == computed_tokens
    assert session.num_computed_tokens == computed_tokens
    assert scheduler.num_waiting_for_streaming_input == 0
    assert scheduler.chunk_transfer_adapter.segment_finished_requests == set()


@pytest.mark.parametrize(
    "status", [RequestStatus.RUNNING, RequestStatus.WAITING_FOR_CHUNK, RequestStatus.WAITING_FOR_STREAMING_REQ]
)
@pytest.mark.parametrize("resumable", [True, False])
def test_codec_final_input_update_waits_for_connector_terminal_payload(
    monkeypatch: pytest.MonkeyPatch,
    status: RequestStatus,
    resumable: bool,
) -> None:
    """Verify codec final input update waits for connector terminal payload.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
        status: Final request status to exercise.
        resumable: Whether further input chunks may arrive.
    """
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler._easymagpie_pending_terminal = set()
    session = SimpleNamespace(request_id="request", status=status, resumable=resumable, streaming_queue=deque())
    scheduler.requests = {"request": session}
    scheduler.chunk_transfer_adapter = SimpleNamespace(finished_requests=set())
    calls = []
    monkeypatch.setattr(OmniGenerationScheduler, "add_request", lambda self, request: calls.append(request))
    terminal_update = SimpleNamespace(request_id="request", resumable=False)

    scheduler.add_request(terminal_update)

    assert calls == []
    assert session.streaming_queue == deque()
    assert session.resumable is resumable
    assert session.status == status


@pytest.mark.parametrize("new_request", [True, False])
@pytest.mark.parametrize("resumable", [True, False])
def test_codec_initial_requests_and_resumable_updates_are_forwarded(
    monkeypatch: pytest.MonkeyPatch,
    new_request: bool,
    resumable: bool,
) -> None:
    """Verify codec initial requests and resumable updates are forwarded.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
        new_request: Whether the request starts a new session.
        resumable: Whether further input chunks may arrive.
    """
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler._easymagpie_pending_terminal = set()
    scheduler.requests = {} if new_request else {"request": SimpleNamespace(streaming_queue=None)}
    calls = []
    monkeypatch.setattr(OmniGenerationScheduler, "add_request", lambda self, request: calls.append(request))
    request = SimpleNamespace(
        request_id="request",
        resumable=resumable,
        prompt_token_ids=[0],
        _all_token_ids=[0],
        num_prompt_tokens=1,
        update_block_hashes=lambda: None,
    )

    scheduler.add_request(request)

    assert calls == [request]


def _codec_receiver_for_retirement() -> tuple[EasyMagpieCodecScheduler, OmniChunkTransferAdapter, SimpleNamespace]:
    """Build a codec scheduler, its native chunk adapter, and an aborted request ready for retirement.

    Returns:
        The scheduler, the adapter with empty receiver state, and the aborted codec request.
    """
    adapter = object.__new__(OmniChunkTransferAdapter)
    adapter._easymagpie_chunk_lock = threading.RLock()
    adapter._easymagpie_num_quantizers = 2
    adapter.connector = SimpleNamespace(stage_id=1, get=lambda *args: None)
    adapter.model_mode = "generation"
    adapter._active_window = 1
    adapter._active_streams = {}
    adapter.get_req_chunk = defaultdict(int)
    adapter.finished_requests = set()
    adapter.segment_finished_requests = set()
    adapter.requests_with_ready_chunks = set()
    adapter.request_ids_mapping = {}
    adapter.requests_origin_status = {}
    adapter._cancelled_load_reqs = set()
    adapter._finished_load_reqs = set()
    request = SimpleNamespace(
        request_id="retired-codec",
        external_req_id="external",
        status=RequestStatus.FINISHED_ABORTED,
        prompt_token_ids=[0, 0],
        _all_token_ids=[0, 0],
        num_computed_tokens=2,
        num_prompt_tokens=2,
        additional_information=None,
        update_block_hashes=lambda: None,
    )
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler.chunk_transfer_adapter = adapter
    return scheduler, adapter, request


def _stopped_stream(
    *,
    last_token: int,
    text_stream: bool,
    queue: Iterable[Any] = (),
) -> SimpleNamespace:
    """Build a resumable Stage-0 request that has just stopped on ``last_token``.

    Args:
        last_token: Last sampled token; 7 is the configured stop token.
        text_stream: Whether the request is an incremental text stream.
        queue: Streaming updates pending when the request stops.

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
    )
