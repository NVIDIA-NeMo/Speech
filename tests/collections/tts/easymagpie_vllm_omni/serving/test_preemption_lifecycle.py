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
"""Non-CFG preemption end to end on CPU: scheduler, model replay and Stage-1 sender together, plus the lifecycle.

``test_scheduler_parity.py`` proves the scheduler equals stock, ``test_recompute_replay.py`` proves the model replay
and ``test_sender_dedup.py`` proves the sender, each alone. The tests here run the three together: the real
``EasyMagpieARAsyncScheduler`` decides every span, the real model ``preprocess`` executes it (one step in flight, as in
vLLM's async engine), and the real ``save_async`` receives each output. They also cover abort of a preempted request
and streaming sessions around a preemption.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
import torch
from easymagpie_vllm_omni.config import NO_AUDIO_FRAME
from easymagpie_vllm_omni.connector_lifecycle import install_committed_token_dedup
from easymagpie_vllm_omni.scheduler import EasyMagpieARAsyncScheduler
from test_recompute_replay import PROMPT, _embedding, _feedback, _fields, _live, _merge, _model, _request, _run
from test_scheduler_parity import _scheduler
from test_sender_dedup import _adapter
from vllm.sampling_params import SamplingParams
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.request import OmniRequest

_ROWS_PER_REQUEST = 16
_PRESSURE_BLOCKS = 12
_MAX_TOKENS = 12


def test_preempted_requests_replay_and_stream_exactly_like_unpreempted_ones() -> None:
    """Scheduler + model + sender under pressure: every row, frame and finish equals an unpreempted run.

    The pool is too small for both requests, so the newest is preempted while a step is in flight, recomputed and
    finished. Every decode row the model executed (original or replayed) must equal the row of a run with an ample
    pool, and the frames sent to Stage 1 must be the reference frames: once, in order, none lost at the preemption.
    """
    reference = _Engine(num_blocks=64)
    reference.add("first")
    reference.add("second")
    reference.run()
    pressured = _Engine(num_blocks=_PRESSURE_BLOCKS)
    pressured.add("first")
    pressured.add("second")
    pressured.run()

    assert not reference.preempted, "the reference must not be under pressure"
    assert pressured.preempted and pressured.resumed, "the scenario must preempt and recompute"
    assert not pressured.scheduler.has_unfinished_requests()
    for request_id in ("first", "second"):
        assert pressured.sent(request_id) == reference.sent(request_id)
        assert pressured.sent(request_id) == [
            f"{request_id}@{position}" for position in range(PROMPT - 1, PROMPT + _MAX_TOKENS - 1)
        ]
        for position, observations in pressured.rows[request_id].items():
            for fields, embedding in observations:
                expected_fields, expected_embedding = reference.rows[request_id][position][0]
                assert fields == expected_fields, (request_id, position)
                assert torch.equal(embedding, expected_embedding), (request_id, position)
    assert reference.forced == {"first": [], "second": []}
    replayed = [(rid, pos, codes) for rid, rows in pressured.forced.items() for pos, codes in rows]
    assert replayed, "no row was replayed with forced codes"
    for request_id, position, codes in replayed:
        assert torch.equal(codes, pressured.sampled[request_id][position]), (request_id, position)
    assert any(len(o) > 1 for rows in pressured.rows.values() for o in rows.values()), "no row was replayed"
    assert pressured.free_blocks == pressured.idle_free_blocks


def test_harness_detects_a_lost_in_flight_frame() -> None:
    """The comparison is sensitive: without the committed-token sender dedup the preempted frame is lost."""
    pressured = _Engine(num_blocks=_PRESSURE_BLOCKS, dedup=False)
    pressured.add("first")
    pressured.add("second")
    pressured.run()

    assert pressured.preempted
    assert any(
        pressured.sent(request_id)
        != [f"{request_id}@{position}" for position in range(PROMPT - 1, PROMPT + _MAX_TOKENS - 1)]
        for request_id in ("first", "second")
    )


def test_abort_of_a_preempted_request_frees_it_and_ignores_its_late_output() -> None:
    """Abort while preempted: nothing is left behind, a late in-flight output is dropped, the survivor is unharmed.

    The request is aborted in the schedule that preempted it, while its last step is still in flight, so its output
    arrives after the abort.
    """
    reference = _Engine(num_blocks=64)
    reference.add("first")
    reference.add("second")
    reference.run()
    engine = _Engine(num_blocks=_PRESSURE_BLOCKS)
    engine.add("first")
    engine.add("second")
    aborted: list[str] = []

    def abort_preempted(step: Any) -> None:
        if step.preempted_req_ids and not aborted:
            (victim,) = step.preempted_req_ids
            assert engine.scheduler.requests[victim].status == RequestStatus.PREEMPTED
            assert victim in engine._in_flight.output.req_ids, "the victim's last step must still be in flight"
            engine.scheduler.finish_requests(victim, RequestStatus.FINISHED_ABORTED)
            aborted.append(victim)
            assert victim not in engine.scheduler.requests
            assert victim not in {r.request_id for r in engine.scheduler.waiting}

    engine.run(after_schedule=abort_preempted)

    (victim,) = aborted
    survivor = "first" if victim == "second" else "second"
    assert victim == "second", "stock policy preempts the newest request"
    assert not engine.scheduler.has_unfinished_requests()
    assert engine.free_blocks == engine.idle_free_blocks, "the aborted request leaked blocks"
    assert victim in engine.finished_ids_sent_to_worker, "the worker must be told to drop the aborted request"
    assert engine.sent(survivor) == reference.sent(survivor)
    sent_by_victim = engine.sent(victim)
    assert sent_by_victim == reference.sent(victim)[: len(sent_by_victim)], "frames duplicated or out of order"
    assert len(sent_by_victim) < _MAX_TOKENS, "the aborted request must not run to completion"


def test_parked_session_is_never_preempted_and_keeps_its_state() -> None:
    """A streaming session waiting for its next input is not in the running queue, so pressure cannot preempt it."""
    engine = _Engine(num_blocks=_PRESSURE_BLOCKS, model=False)
    engine.add("session", max_tokens=3, resumable=True)
    engine.run_until(lambda: engine.scheduler.requests["session"].status == RequestStatus.WAITING_FOR_STREAMING_REQ)
    held = engine.free_blocks
    assert held < engine.idle_free_blocks
    engine.add("second")
    engine.add("third")
    engine.run()

    session = engine.scheduler.requests["session"]
    assert "session" not in engine.preempted
    assert engine.preempted, "the others must be under pressure"
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert session.num_computed_tokens > 0
    assert engine.free_blocks == held, "the session's blocks are kept"


def test_update_queued_for_a_preempted_session_is_applied_after_resume() -> None:
    """A text update arriving while its session is preempted is queued, and applied once the session resumes."""
    engine = _Engine(num_blocks=_PRESSURE_BLOCKS, model=False)
    engine.add("first", max_tokens=_MAX_TOKENS)
    engine.add("session", max_tokens=_MAX_TOKENS, resumable=True)
    queued: list[int] = []

    def queue_update(step: Any) -> None:
        if "session" in (step.preempted_req_ids or ()) and not queued:
            session = engine.scheduler.requests["session"]
            assert session.status == RequestStatus.PREEMPTED
            engine.add("session", prompt=1, max_tokens=4, resumable=True)
            queued.append(len(session.streaming_queue))
            engine.add("session", prompt=1, max_tokens=4, resumable=False)

    engine.run(after_schedule=queue_update)

    session_id = "session"
    assert queued == [1], "the update must be queued, not applied, while the session is preempted"
    assert session_id in engine.resumed
    assert not engine.scheduler.has_unfinished_requests()
    assert session_id not in engine.scheduler.requests
    assert engine.free_blocks == engine.idle_free_blocks
    assert engine.segment_stops[session_id] >= 1, "the queued update must start a new segment after the resume"


def test_text_stream_ends_at_the_limit_of_its_acoustic_tail_before_the_final_sentinel() -> None:
    """An incremental text stream ends when its acoustic tail stops at the limit; it does not wait for the sentinel.

    The sender gets a segment end for the text segment only, and the terminal chunk from the tail's last step. A
    stream paused after its tail would send the terminal chunk after a segment end, and the last stage would drop its
    audio. The final sentinel then arrives late and is dropped.
    """
    engine = _Engine(num_blocks=64, model=False)
    engine.add("session", max_tokens=3, resumable=True, info={"text_token": [2, 3, 4], "text_token_start": 0})
    engine.run_until(lambda: engine.scheduler.requests["session"].status == RequestStatus.WAITING_FOR_STREAMING_REQ)
    engine.add("session", prompt=1, max_tokens=2, resumable=True, info={"text_token": []})
    engine.run()

    assert "session" not in engine.scheduler.requests, "the stream paused after its acoustic tail"
    tasks = [task for task in engine.adapter._pending_save_reqs if task["request"].request_id == "session"]
    assert [task["is_finished"] for task in tasks].count(True) == 1 and tasks[-1]["is_finished"]
    assert engine.segment_stops["session"] == 1, "only the text segment ends with a segment boundary"
    assert len(engine.sent("session")) == 5
    assert engine.free_blocks == engine.idle_free_blocks
    engine.add("session", prompt=1, resumable=False)
    assert "session" not in engine.scheduler.requests and not engine.scheduler.has_unfinished_requests()


@pytest.mark.parametrize("update_before_pause", [True, False])
def test_session_preempted_while_its_step_ends_the_segment_keeps_its_history(update_before_pause: bool) -> None:
    """A session preempted while its in-flight step ends a segment pauses with nothing computed; it must resume.

    Only async scheduling reaches this: the step that ends the segment is applied after the preemption. vLLM-Omni then
    drops the session from the waiting queue as a stopped preempted request, and stock vLLM keeps as prompt only the
    "computed" output tokens, which after a preemption are none. The session must instead keep exactly the history of
    an unpreempted pause, be recomputed from position 0 and finish like the unpreempted run.

    Args:
        update_before_pause: Whether the next segment is queued before the pause or arrives after it.
    """
    reference = _run_session(force=False, update_before_pause=update_before_pause)
    forced = _run_session(force=True, update_before_pause=update_before_pause)

    assert "session" not in reference.preempted
    assert forced.forced_at_placeholders == 1, "the forced preemption must hit the in-flight segment-ending step"
    assert "session" in forced.preempted
    assert forced.recomputed_from_zero, "the session is recomputed from position 0"
    assert not forced.scheduler.has_unfinished_requests(), "the session was lost"
    assert forced.history == reference.history, "the session keeps exactly the history of an unpreempted pause"
    assert forced.free_blocks == forced.idle_free_blocks


# ---------------------------------------------------------------- helpers


def _run_session(*, force: bool, update_before_pause: bool) -> _Engine:
    """Run an older request and a newer three-segment session; optionally preempt it as its first segment ends.

    The preemption is forced through stock vLLM: the older request's allocation fails once while the session's
    in-flight step is the last of its segment, so stock preempts the newest running request, the session.

    Args:
        force: Whether to force the preemption.
        update_before_pause: Whether the second segment is queued before the first one ends or after it pauses.

    Returns:
        The finished engine with ``history`` (the session's prompt at every span scheduled as new data),
        ``forced_at_placeholders`` and ``recomputed_from_zero``.
    """
    engine = _Engine(num_blocks=64, model=False)
    engine.add("first", max_tokens=_MAX_TOKENS)
    engine.add("session", max_tokens=3, resumable=True)
    session = engine.scheduler.requests["session"]
    manager = engine.scheduler.kv_cache_manager
    allocate_slots = manager.allocate_slots
    engine.forced_at_placeholders = None
    engine.recomputed_from_zero = False
    engine.history = []
    segments = 2

    def failing_allocate_slots(request: Any, *args: Any, **kwargs: Any) -> Any:
        ends_segment = (
            session.status == RequestStatus.RUNNING
            and session.num_output_placeholders == 1
            and session.num_output_tokens + 1 >= session.max_tokens
        )
        if force and engine.forced_at_placeholders is None and ends_segment and request.request_id == "first":
            engine.forced_at_placeholders = session.num_output_placeholders
            return None
        return allocate_slots(request, *args, **kwargs)

    manager.allocate_slots = failing_allocate_slots

    def record_session_span(step: Any) -> None:
        # A session span (the initial prompt, each resumed segment, or a recompute) reaches the worker as new data.
        new = {req.req_id: req.num_computed_tokens for req in step.scheduled_new_reqs}
        if "session" in new:
            engine.history.append(list(session.prompt_token_ids))
            engine.recomputed_from_zero |= engine.forced_at_placeholders is not None and new["session"] == 0

    if update_before_pause:
        engine.add("session", prompt=1, max_tokens=3, resumable=True)
        segments -= 1
    for _ in range(80):
        if not engine.scheduler.has_unfinished_requests() and engine._in_flight is None:
            break
        engine.step(after_schedule=record_session_span)
        if session.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            # The session paused: deliver the next segment, or close it after the last one.
            engine.add("session", prompt=1, max_tokens=3, resumable=segments > 0)
            segments -= 1
    return engine


@dataclass
class _Flight:
    """One scheduled step whose output has not been delivered to the scheduler yet."""

    step: Any
    output: ModelRunnerOutput


class _Engine:
    """Scheduler, model and sender driven like vLLM's async engine: step N is scheduled while step N-1 is in flight."""

    num_blocks: int

    def __init__(self, num_blocks: int, *, model: bool = True, dedup: bool = True) -> None:
        self.num_blocks = num_blocks
        self.scheduler = _scheduler(EasyMagpieARAsyncScheduler, num_blocks, max_num_seqs=4)
        self.adapter = _adapter()
        # vLLM-Omni 0.32 reads it on a session update; Stage 0 receives no chunks.
        self.adapter.receives_chunks = False
        if dedup:
            install_committed_token_dedup(self.adapter)
        self.scheduler.chunk_transfer_adapter = self.adapter
        self.model = _model() if model else None
        self.infos: dict[str, dict[str, Any]] = {}
        self.slots: dict[str, int] = {}
        self.rows: dict[str, dict[int, list[tuple[Any, torch.Tensor]]]] = {}
        self.forced: dict[str, list[tuple[int, torch.Tensor]]] = {}
        self.sampled: dict[str, dict[int, torch.Tensor]] = {}
        self.preempted: set[str] = set()
        self.resumed: set[str] = set()
        self.finished_ids_sent_to_worker: set[str] = set()
        self.segment_stops: dict[str, int] = {}
        self._in_flight: _Flight | None = None
        self.idle_free_blocks = self.free_blocks

    @property
    def free_blocks(self) -> int:
        """Free blocks of the shared pool."""
        return self.scheduler.kv_cache_manager.block_pool.get_num_free_blocks()

    def add(self, request_id: str, *, prompt: int = PROMPT, max_tokens: int = _MAX_TOKENS, **flags: Any) -> None:
        """Add a request, or a streaming update for an existing session.

        Args:
            request_id: Request identity; a known session id adds an update.
            prompt: Prompt token count.
            max_tokens: Segment token limit.
            **flags: ``resumable`` for streaming sessions. A non-resumable request with a known session id is the
                closing sentinel of that session. ``info`` replaces the default request metadata.
        """
        info = flags.get("info", {"speaker_id": "eng", "text_tokens": [2, 3]})
        self.scheduler.add_request(
            OmniRequest(
                request_id=request_id,
                external_req_id=request_id,
                prompt_token_ids=[0] * prompt,
                sampling_params=SamplingParams(max_tokens=max_tokens, temperature=0, detokenize=False),
                pooling_params=None,
                additional_information=serialize_additional_information(info),
                resumable=bool(flags.get("resumable")),
            )
        )
        if request_id not in self.slots and flags.get("resumable", True) is not False:
            self.slots[request_id] = len(self.slots)
            self.infos[request_id] = _request()
            self.rows[request_id] = {}
            self.forced[request_id] = []
            self.sampled[request_id] = {}

    def run(self, after_schedule: Any = None, limit: int = 120) -> None:
        """Step until nothing is left to schedule or in flight.

        Args:
            after_schedule: Called with each schedule output, before the previous step's output is delivered.
            limit: Step bound.
        """
        for _ in range(limit):
            if not self.scheduler.has_unfinished_requests() and self._in_flight is None:
                return
            scheduled = self.step(after_schedule)
            # vLLM 0.32 queues a waiting request that holds cache blocks apart from ``waiting``.
            idle = not self.scheduler.waiting and not self.scheduler.kv_holding_waiting
            if not scheduled and self._in_flight is None and idle:
                return
        raise AssertionError("the scenario did not finish")

    def run_until(self, condition: Any, limit: int = 60) -> None:
        """Step until a condition holds.

        Args:
            condition: Predicate over the engine.
            limit: Step bound.
        """
        for _ in range(limit):
            if condition():
                return
            self.step()
        raise AssertionError("the condition never held")

    def step(self, after_schedule: Any = None) -> bool:
        """Schedule one step, execute it, deliver the previous step's output.

        Args:
            after_schedule: Called with the schedule output before the previous output is delivered.

        Returns:
            Whether the step scheduled any tokens.
        """
        scheduler = self.scheduler
        total = {rid: r.num_tokens + r.num_output_placeholders for rid, r in scheduler.requests.items()}
        step = scheduler.schedule()
        self.preempted |= set(step.preempted_req_ids or ())
        self.resumed |= set(step.scheduled_cached_reqs.resumed_req_ids)
        self.finished_ids_sent_to_worker |= set(step.finished_req_ids)
        flight = self._execute(step, total) if step.num_scheduled_tokens else None
        if after_schedule is not None:
            after_schedule(step)
        if self._in_flight is not None:
            scheduler.update_from_output(self._in_flight.step, self._in_flight.output)
        self._in_flight = flight
        self._count_segment_stops()
        return bool(step.num_scheduled_tokens)

    def sent(self, request_id: str) -> list[str]:
        """Frames enqueued for Stage 1 for a request, in enqueue order."""
        return [
            task["multimodal_output"]["frame"]
            for task in self.adapter._pending_save_reqs
            if task["request"].request_id == request_id and task["multimodal_output"]
        ]

    def _count_segment_stops(self) -> None:
        """Count the segment boundaries the sender saw per session."""
        for task in self.adapter._pending_save_reqs:
            if task["is_segment_finished"]:
                self.segment_stops[task["request"].request_id] = 0
        for request_id in list(self.segment_stops):
            self.segment_stops[request_id] = sum(
                1
                for task in self.adapter._pending_save_reqs
                if task["request"].request_id == request_id and task["is_segment_finished"]
            )

    def _execute(self, step: Any, total: dict[str, int]) -> _Flight:
        """Run the model on every scheduled span and build the output the worker would return.

        Args:
            step: Schedule output.
            total: Tokens plus placeholders of each request before the schedule.

        Returns:
            The step and its model output, to deliver one step later.
        """
        spans = [
            (req.req_id, req.num_computed_tokens, step.num_scheduled_tokens[req.req_id])
            for req in step.scheduled_new_reqs
        ]
        cached = step.scheduled_cached_reqs
        spans += [
            (rid, cached.num_computed_tokens[i], step.num_scheduled_tokens[rid])
            for i, rid in enumerate(cached.req_ids)
        ]
        ids = [rid for rid, _, _ in spans]
        payloads = []
        for rid, position, count in spans:
            assert position + count >= total[rid], "chunked recompute is outside this scenario"
            if self.model is not None:
                self._run_model(rid, position, count)
            payloads.append({"frame": f"{rid}@{position + count - 1}"})
        output = ModelRunnerOutput(
            req_ids=ids, req_id_to_index={rid: i for i, rid in enumerate(ids)}, sampled_token_ids=[[0] for _ in ids]
        )
        output.inter_stage_outputs = payloads
        return _Flight(step, output)

    def _run_model(self, request_id: str, position: int, count: int) -> None:
        """Execute one span like the runner: preprocess, record the decode rows, store the sampled feedback.

        Args:
            request_id: Request of the span.
            position: First absolute position.
            count: Span length.
        """
        model, info = self.model, self.infos[request_id]
        start = self.slots[request_id] * _ROWS_PER_REQUEST
        _run(model, info, position, count, start=start)
        for offset in range(count):
            absolute = position + offset
            if absolute >= PROMPT:
                row = start + offset
                observation = (_live(_fields(model, row)), _embedding(model, row))
                self.rows[request_id].setdefault(absolute, []).append(observation)
                if bool(model._dec_forced[row]):
                    self.forced[request_id].append((absolute, model._dec_forced_codes[row].clone()))
        last = position + count - 1
        if last < PROMPT:
            _merge(
                info,
                dict(last_audio_codes=torch.full((1, 2), NO_AUDIO_FRAME), last_phoneme_token=torch.tensor([[1, 2]])),
            )
        else:
            self.sampled[request_id][last] = _feedback(info, model, start + count - 1, step=last - PROMPT)
