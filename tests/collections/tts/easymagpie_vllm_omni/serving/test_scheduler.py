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
"""Tests for the vLLM-Omni async scheduler compatibility layer (append-only 0.26/0.32 and chunk-replacing 0.34 codec paths)."""
from __future__ import annotations

import threading
from collections import deque
from types import SimpleNamespace

import easymagpie_vllm_omni.scheduler as scheduler_module
import pytest
import torch
from easymagpie_vllm_omni.scheduler import (
    EasyMagpieARAsyncScheduler,
    EasyMagpieCodecScheduler,
    TalkerFirstAudioPriority,
    _codec_segment_resets_state,
    _poll_native_codec_chunk,
    _set_segment_finished,
    split_for_first_chunk_priority,
)
from vllm.v1.request import RequestStatus
from vllm_omni.core.sched.omni_ar_scheduler import OmniARAsyncScheduler
from vllm_omni.core.sched.omni_generation_scheduler import OmniGenerationScheduler
from vllm_omni.distributed.omni_connectors.transfer_adapter.chunk_transfer_adapter import OmniChunkTransferAdapter


class _UnhashableSafeSet(list):
    """``deferred_waiting`` stand-in: fake sessions are SimpleNamespaces, which are not hashable."""

    def discard(self, item):
        while item in self:
            self.remove(item)


@pytest.fixture
def append_mode(monkeypatch):
    """The append-only codec chunk path of vLLM-Omni 0.26/0.32 (the 0.34 image selects chunk replacement)."""
    monkeypatch.setattr(scheduler_module, "_CHUNK_REPLACEMENT", False)


@pytest.fixture
def replacement_mode(monkeypatch):
    """The chunk-replacing codec path of vLLM-Omni 0.34 (Model Runner V2), where the codec model owns its state."""
    monkeypatch.setattr(scheduler_module, "_CHUNK_REPLACEMENT", True)


def test_no_stop_is_inert_for_non_resumable_requests(monkeypatch):
    """A plain HTTP request never hits a segment stop, so the override must pass
    ``super()`` through unchanged and leave request accounting untouched."""
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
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
    """vLLM-Omni 0.24 contract: hardcoded discard of 1 and no rollback, which the plugin corrects."""
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    scheduler._omni_corrects_stop = False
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


@pytest.mark.parametrize("remaining_placeholders", [0, 1, 2])
def test_segment_stop_is_rolled_back_exactly_once_when_omni_already_corrects(monkeypatch, remaining_placeholders):
    """vLLM-Omni 0.26 contract: omni discards the outstanding tokens and rolls back itself; the plugin must not repeat it."""
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    scheduler._omni_corrects_stop = True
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
        outstanding = request.num_output_placeholders
        if outstanding > 0:
            request.async_tokens_to_discard = outstanding
            request.num_computed_tokens -= outstanding
            request.num_output_placeholders = 0
        return "outputs"

    monkeypatch.setattr(OmniARAsyncScheduler, "_update_request_with_output", fake_update_request_with_output)
    monkeypatch.setattr(OmniARAsyncScheduler, "update_from_output", fake_update_from_output)

    assert scheduler.update_from_output(None, None) == "outputs"
    assert request.async_tokens_to_discard == remaining_placeholders
    assert request.num_computed_tokens == 20 - remaining_placeholders  # not 20 - 2 * remaining_placeholders


def test_omni_stop_correction_detection_and_override(monkeypatch):
    import inspect as _inspect

    from easymagpie_vllm_omni import scheduler as scheduler_module

    monkeypatch.delenv("EASYMAGPIE_SEGMENT_STOP_CORRECTION", raising=False)
    monkeypatch.setattr(_inspect, "getsource", lambda obj: "request.async_tokens_to_discard = outstanding_async_tokens")
    assert scheduler_module._omni_corrects_segment_stop() is True  # 0.26-style source
    monkeypatch.setattr(_inspect, "getsource", lambda obj: "request.async_tokens_to_discard = 1  # hardcoded")
    assert scheduler_module._omni_corrects_segment_stop() is False  # 0.24-style source
    monkeypatch.setattr(_inspect, "getsource", lambda obj: (_ for _ in ()).throw(OSError("no source")))
    assert scheduler_module._omni_corrects_segment_stop() is False  # undetectable: keep the 0.24 correction
    monkeypatch.setenv("EASYMAGPIE_SEGMENT_STOP_CORRECTION", "off")
    assert scheduler_module._omni_corrects_segment_stop() is True
    monkeypatch.setenv("EASYMAGPIE_SEGMENT_STOP_CORRECTION", "on")
    assert scheduler_module._omni_corrects_segment_stop() is False


def test_terminal_streaming_output_clears_segment_marker(monkeypatch):
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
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
    assert terminal_payloads[0]["is_segment_finished"] is False
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert session.resumable is True


def test_resume_forwards_chunk_metadata_and_keeps_the_base_rollback(monkeypatch):
    """vLLM 0.27+ removed ``async_tokens_to_discard``: the base update owns the rollback, we only forward metadata."""
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(stage_id=0))
    session = SimpleNamespace(
        num_computed_tokens=20,
        num_output_placeholders=2,
        num_tokens=23,
        max_tokens=1,
        additional_information={"text_token": [1]},
    )
    update = SimpleNamespace(max_tokens=5, additional_information={"text_token": [2, 3]})

    def fake_update_request_as_session(self, req, streaming_update):
        req.num_computed_tokens -= req.num_output_placeholders
        req.num_output_placeholders = 0
        req.max_tokens = streaming_update.max_tokens

    monkeypatch.setattr(OmniARAsyncScheduler, "_update_request_as_session", fake_update_request_as_session)

    scheduler._update_request_as_session(session, update)

    assert session.num_computed_tokens == 18
    assert session.max_tokens == 5
    assert session.additional_information == {"text_token": [2, 3]}


def test_resume_recomputes_the_last_token_when_everything_is_already_computed(monkeypatch):
    scheduler = object.__new__(EasyMagpieARAsyncScheduler)
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(stage_id=0))
    session = SimpleNamespace(num_computed_tokens=23, num_tokens=23, additional_information=None)
    update = SimpleNamespace(additional_information=None)
    monkeypatch.setattr(OmniARAsyncScheduler, "_update_request_as_session", lambda self, req, update: None)

    scheduler._update_request_as_session(session, update)

    assert session.num_computed_tokens == 22  # never leave num_new_tokens == 0 for the scheduler


def test_scheduler_output_marks_only_the_matching_segment():
    matching = SimpleNamespace(request_id="matching", is_segment_finished=False)
    other = SimpleNamespace(request_id="other", is_segment_finished=False)
    outputs = {0: SimpleNamespace(outputs=[matching, other])}

    _set_segment_finished(outputs, "matching", True)

    assert matching.is_segment_finished is True
    assert other.is_segment_finished is False


def test_native_codec_chunk_appends_prompt_without_resetting_state(append_mode, monkeypatch):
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


def test_native_codec_empty_segment_marker_wakes_scheduler_without_resetting_state(append_mode, monkeypatch):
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


def _codec_request(prompt, computed, info):
    return SimpleNamespace(
        prompt_token_ids=list(prompt),
        request_id="request",
        _all_token_ids=list(prompt),
        num_computed_tokens=computed,
        num_prompt_tokens=len(prompt),
        additional_information=info,
        update_block_hashes=lambda: None,
    )


def _codec_adapter():
    adapter = object.__new__(OmniChunkTransferAdapter)
    adapter._easymagpie_num_quantizers = 2
    adapter._easymagpie_chunk_lock = threading.Lock()
    adapter.segment_finished_requests = set()
    adapter._finished_load_reqs = set()
    return adapter


@pytest.mark.parametrize("payload_is_terminal", [False, True])
def test_native_codec_empty_payload_does_not_replay_the_previous_chunk(append_mode, monkeypatch, payload_is_terminal):
    """vLLM-Omni 0.26 keeps the previous chunk's codes in additional_information when an empty payload arrives."""
    adapter = _codec_adapter()
    stale = torch.ones((3, 2), dtype=torch.long)
    request = _codec_request([0, 0, 0], 3, {"codes": {"audio": stale}})

    def fake_poll(self, req):
        req.prompt_token_ids = [0]  # the base adapter's scheduler-boundary placeholder
        req._all_token_ids[:] = []
        req.num_computed_tokens = 0
        # the same codes dict, hence the same tensor object, survives the merge
        req.additional_information = {"codes": request.additional_information["codes"], "meta": {"is_segment_finished": True}}
        return True

    monkeypatch.setattr(OmniChunkTransferAdapter, "_poll_single_request", fake_poll)

    assert _poll_native_codec_chunk(adapter, request) is True
    assert request.prompt_token_ids == [0, 0, 0]  # no frames appended: the stale chunk is not scheduled again
    assert request.num_prompt_tokens == 3
    assert request.num_computed_tokens == 3


def test_native_codec_new_chunk_after_an_earlier_one_is_scheduled(append_mode, monkeypatch):
    adapter = _codec_adapter()
    request = _codec_request([0, 0, 0], 3, {"codes": {"audio": torch.ones((3, 2), dtype=torch.long)}})

    def fake_poll(self, req):
        req.prompt_token_ids = [0]
        req._all_token_ids[:] = []
        req.num_computed_tokens = 0
        req.additional_information = {"codes": {"audio": torch.zeros((4, 2), dtype=torch.long)}}  # a new tensor
        return True

    monkeypatch.setattr(OmniChunkTransferAdapter, "_poll_single_request", fake_poll)

    assert _poll_native_codec_chunk(adapter, request) is True
    assert request.prompt_token_ids == [0] * 7  # 3 retained + 4 new frames
    assert request.num_computed_tokens == 3


def _replacing_entry(prompt, computed, info):
    """A pending connector entry as the 0.34 receive loop hands it to ``_poll_single_request``."""
    return SimpleNamespace(request=_codec_request(prompt, computed, info))


def _replacing_adapter():
    adapter = _codec_adapter()
    adapter._refresh_generation_chunk_prefill_state = lambda request: None
    return adapter


def test_replacement_mode_schedules_exactly_the_frames_of_the_new_chunk(replacement_mode, monkeypatch):
    adapter = _replacing_adapter()
    entry = _replacing_entry([0, 0, 0], 3, {"codes": {"audio": torch.ones((3, 2), dtype=torch.long)}})

    def fake_poll(self, req):
        req.request.additional_information = {"codes": {"audio": torch.zeros((4, 2), dtype=torch.long)}}  # a new tensor
        return True

    monkeypatch.setattr(OmniChunkTransferAdapter, "_poll_single_request", fake_poll)

    assert _poll_native_codec_chunk(adapter, entry) is True
    assert entry.request.prompt_token_ids == [0] * 4  # the prompt is replaced, not appended to
    assert entry.request.num_computed_tokens == 0


def test_replacement_mode_boundary_payload_clears_the_previous_chunks_codes(replacement_mode, monkeypatch):
    adapter = _replacing_adapter()
    stale = torch.ones((3, 2), dtype=torch.long)
    entry = _replacing_entry([0, 0, 0], 3, {"codes": {"audio": stale}})

    def fake_poll(self, req):
        # the same codes dict, hence the same tensor object, survives the merge of a payload without codes
        req.request.additional_information = {"codes": req.request.additional_information["codes"], "meta": {"is_segment_finished": True}}
        return True

    monkeypatch.setattr(OmniChunkTransferAdapter, "_poll_single_request", fake_poll)

    assert _poll_native_codec_chunk(adapter, entry) is True
    assert entry.request.additional_information["codes"]["audio"].shape == (0, 2)  # a boundary step decodes nothing
    assert entry.request.prompt_token_ids == [0, 0, 0]


def test_replacement_mode_reports_nothing_received_without_touching_the_request(replacement_mode, monkeypatch):
    adapter = _replacing_adapter()
    entry = _replacing_entry([0, 0, 0], 3, {"codes": {"audio": torch.ones((3, 2), dtype=torch.long)}})
    monkeypatch.setattr(OmniChunkTransferAdapter, "_poll_single_request", lambda self, req: False)

    assert _poll_native_codec_chunk(adapter, entry) is False
    assert entry.request.prompt_token_ids == [0, 0, 0]
    assert entry.request.num_computed_tokens == 3


def test_replacement_mode_segment_resume_leaves_the_session_on_the_new_request_path(replacement_mode):
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler.chunk_transfer_adapter = SimpleNamespace(segment_finished_requests={"request"})
    scheduler.running = []
    scheduler.waiting = [SimpleNamespace(request_id="request")]
    session = SimpleNamespace(request_id="request", num_computed_tokens=6, status=RequestStatus.WAITING)

    scheduler._resume_codec_after_segment(session)  # the codec model owns the state; nothing to move

    assert scheduler.running == []
    assert session.status == RequestStatus.WAITING
    assert scheduler.chunk_transfer_adapter.segment_finished_requests == {"request"}


def test_codec_segment_stop_consumes_late_boundary_readiness(monkeypatch):
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler.chunk_transfer_adapter = SimpleNamespace(
        segment_finished_requests={"request"},
        _finished_load_reqs={"request"},
        requests_with_ready_chunks={"request"},
        _easymagpie_chunk_lock=threading.Lock(),
    )
    scheduler._easymagpie_reset_on_update = set()
    scheduler._easymagpie_segment_requests = set()
    scheduler._easymagpie_stopped_sessions = []
    scheduler._release_replaced_streaming_prompt_cache = lambda request: None  # KV-cache release is not under test
    request = SimpleNamespace(
        request_id="request",
        additional_information={"meta": {"codec_streaming": False}},
        prompt_token_ids=[0],
        _all_token_ids=[0],
        _output_token_ids=[],
        block_hashes=[],
        num_prompt_tokens=1,
        num_computed_tokens=1,
    )
    monkeypatch.setattr(OmniGenerationScheduler, "_handle_stopped_request", lambda self, request: False)

    assert scheduler._handle_stopped_request(request) is False

    assert scheduler.chunk_transfer_adapter.segment_finished_requests == set()
    assert scheduler.chunk_transfer_adapter._finished_load_reqs == set()
    assert scheduler.chunk_transfer_adapter.requests_with_ready_chunks == set()


def test_dialogue_boundary_resets_codec_before_consuming_queued_update(monkeypatch):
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
    scheduler.chunk_transfer_adapter = SimpleNamespace(segment_finished_requests=set())
    scheduler._easymagpie_reset_on_update = set()
    output = SimpleNamespace(request_id="request", is_segment_finished=False)
    request = SimpleNamespace(request_id="request", additional_information={}, num_computed_tokens=0)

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


def test_native_codec_streaming_update_preserves_state_and_resumes_polling(append_mode):
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler.chunk_transfer_adapter = SimpleNamespace(segment_finished_requests={"request"})
    scheduler.num_waiting_for_streaming_input = 1
    scheduler.log_stats = False
    scheduler.deferred_waiting = _UnhashableSafeSet()
    scheduler.kv_holding_waiting = []
    scheduler.defer_block_free = False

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

    scheduler.deferred_waiting.append(session)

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
    assert scheduler.deferred_waiting == []  # admitted again: no longer deferred
    assert enqueued == []  # only a KV-holding session is re-enqueued by the 0.34 update path


def test_native_codec_segment_resume_stays_on_cached_request_path(append_mode):
    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler.chunk_transfer_adapter = SimpleNamespace(segment_finished_requests={"request"})
    scheduler.num_waiting_for_streaming_input = 1
    scheduler.running = []
    scheduler.kv_holding_waiting = []
    scheduler.deferred_waiting = _UnhashableSafeSet()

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
        status=RequestStatus.WAITING_FOR_STREAMING_REQ,
    )
    scheduler.waiting = _RequestQueue()
    scheduler.waiting.append(session)

    scheduler._resume_codec_after_segment(session)

    assert scheduler.waiting == []
    assert scheduler.running == [session]
    assert session.status == RequestStatus.RUNNING
    assert session.prompt_token_ids == [0] * 6
    assert session._all_token_ids == [0] * 6
    assert session.num_prompt_tokens == 6
    assert session.num_computed_tokens == 6
    assert scheduler.num_waiting_for_streaming_input == 0
    assert scheduler.chunk_transfer_adapter.segment_finished_requests == set()


@pytest.mark.parametrize("prompt_len", [0, 6])
@pytest.mark.parametrize(
    ("status", "queue_name", "num_waiting"),
    [
        (RequestStatus.WAITING, "waiting", 0),
        (RequestStatus.WAITING_FOR_STREAMING_REQ, "skipped_waiting", 1),
    ],
)
def test_cold_codec_segment_stays_on_new_request_path(prompt_len, status, queue_name, num_waiting):
    class _RequestQueue(list):
        def remove_requests(self, requests):
            for request in requests:
                self.remove(request)

    scheduler = object.__new__(EasyMagpieCodecScheduler)
    scheduler.waiting = _RequestQueue()
    scheduler.skipped_waiting = _RequestQueue()
    scheduler.running = []
    scheduler.num_waiting_for_streaming_input = num_waiting
    scheduler.chunk_transfer_adapter = SimpleNamespace(segment_finished_requests={"request"})
    session = SimpleNamespace(
        request_id="request",
        prompt_token_ids=[0] * prompt_len,
        num_computed_tokens=0,
        status=status,
    )
    getattr(scheduler, queue_name).append(session)

    scheduler._resume_codec_after_segment(session)

    assert scheduler.running == []
    assert getattr(scheduler, queue_name) == [session]
    assert scheduler.num_waiting_for_streaming_input == num_waiting
    assert session.status == status
    assert session.num_computed_tokens == 0


def _priority_request(name, prompt_tokens, computed):
    return SimpleNamespace(name=name, prompt_token_ids=list(range(prompt_tokens)), num_computed_tokens=computed)


def test_first_chunk_priority_defers_ongoing_streams_for_one_step():
    new = _priority_request("new", 6, 0)
    ongoing = [_priority_request("a", 8, 16), _priority_request("b", 8, 24)]
    admitted = _priority_request("admitted", 6, 0)

    kept, deferred = split_for_first_chunk_priority([new], [*ongoing, admitted], deferred_last_step=False)

    assert kept == [admitted]
    assert deferred == ongoing


def test_first_chunk_priority_never_defers_two_steps_in_a_row():
    new = _priority_request("new", 6, 0)
    ongoing = [_priority_request("a", 8, 16)]

    kept, deferred = split_for_first_chunk_priority([new], ongoing, deferred_last_step=True)

    assert kept == ongoing
    assert deferred == []


@pytest.mark.parametrize("waiting", [[], [_priority_request("empty", 0, 0)], [_priority_request("resumed", 8, 8)]])
def test_first_chunk_priority_keeps_running_without_a_ready_first_chunk(waiting):
    ongoing = [_priority_request("a", 8, 16), _priority_request("b", 8, 0)]

    kept, deferred = split_for_first_chunk_priority(waiting, ongoing, deferred_last_step=False)

    assert kept == ongoing
    assert deferred == []


def _talker_request(frames, arrival_time=0.0, pending=1):
    return SimpleNamespace(
        num_output_tokens=frames,
        arrival_time=arrival_time,
        is_prefill_chunk=False,
        num_tokens_with_spec=10 + pending,
        num_output_placeholders=0,
        num_computed_tokens=10,
    )


def _first_audio_policy(**kwargs):
    return TalkerFirstAudioPriority(clock=lambda: 10.0, **kwargs)


def test_first_audio_priority_is_off_unless_enabled(monkeypatch):
    monkeypatch.delenv("EASYMAGPIE_TALKER_FIRST_AUDIO_PRIORITY", raising=False)
    assert TalkerFirstAudioPriority.from_env() is None
    monkeypatch.setenv("EASYMAGPIE_TALKER_FIRST_AUDIO_PRIORITY", "1")
    monkeypatch.setenv("EASYMAGPIE_TALKER_FIRST_AUDIO_MAX_CONSECUTIVE", "2")
    policy = TalkerFirstAudioPriority.from_env()
    assert (policy.frames, policy.lead_s, policy.frames_per_second, policy.max_consecutive) == (4, 1.0, 12.5, 2)


@pytest.mark.parametrize(
    "name, value",
    [
        ("EASYMAGPIE_TALKER_FIRST_AUDIO_FRAMES", "0"),
        ("EASYMAGPIE_TALKER_FIRST_AUDIO_LEAD_S", "-1"),
        ("EASYMAGPIE_TALKER_FRAMES_PER_SECOND", "0"),
        ("EASYMAGPIE_TALKER_FIRST_AUDIO_MAX_CONSECUTIVE", "-1"),
    ],
)
def test_first_audio_priority_rejects_invalid_settings(monkeypatch, name, value):
    monkeypatch.setenv("EASYMAGPIE_TALKER_FIRST_AUDIO_PRIORITY", "1")
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        TalkerFirstAudioPriority.from_env()


def test_first_audio_priority_defers_only_streams_ahead_of_real_time():
    policy = _first_audio_policy()
    starting = _talker_request(frames=1, arrival_time=9.9)
    far_ahead = _talker_request(frames=50, arrival_time=9.0)  # 4.0 s audio after 1.0 s -> lead 3.0 s
    near_real_time = _talker_request(frames=20, arrival_time=9.0)  # 1.6 s audio after 1.0 s -> lead 0.6 s

    assert policy.select([starting, far_ahead, near_real_time])

    assert not policy.defers(starting)
    assert policy.defers(far_ahead)
    assert not policy.defers(near_real_time)
    assert policy.counts["deferred_requests"] == 1


def test_first_audio_priority_is_inactive_without_a_starting_stream():
    policy = _first_audio_policy()
    far_ahead = _talker_request(frames=50, arrival_time=9.0)

    assert not policy.select([far_ahead])
    assert not policy.defers(far_ahead)


def test_first_audio_priority_cap_forces_one_full_step():
    policy = _first_audio_policy(max_consecutive=2)
    decoding = [_talker_request(frames=1, arrival_time=9.9), _talker_request(frames=50, arrival_time=9.0)]

    assert [policy.select(decoding) for _ in range(5)] == [True, True, False, True, True]
    assert policy.counts == {"priority_steps": 4, "forced_full_steps": 1}
    assert not policy.select([_talker_request(frames=50, arrival_time=9.0)])
    assert policy.consecutive == 0


def test_phase_admission_uses_first_audio_priority_only_for_decode_steps():
    scheduler = EasyMagpieARAsyncScheduler.__new__(EasyMagpieARAsyncScheduler)
    scheduler.phase_admission_enabled = True
    scheduler.first_audio_priority = _first_audio_policy()
    far_ahead = _talker_request(frames=50, arrival_time=9.0)
    prefill = _talker_request(frames=0, arrival_time=9.9, pending=36)
    scheduler.first_audio_priority.select([_talker_request(frames=1, arrival_time=9.9), far_ahead])

    scheduler.phase_admission_phase = "decode"
    assert not scheduler._phase_running_eligible(far_ahead)
    assert not scheduler._phase_running_eligible(prefill)

    scheduler.phase_admission_phase = "prefill"
    assert scheduler._phase_running_eligible(prefill)
    assert not scheduler._phase_running_eligible(far_ahead)

    scheduler.first_audio_priority = None
    scheduler.phase_admission_phase = "decode"
    assert scheduler._phase_running_eligible(far_ahead)
