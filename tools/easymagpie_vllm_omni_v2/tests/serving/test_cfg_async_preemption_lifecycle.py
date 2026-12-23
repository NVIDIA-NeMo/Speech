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
"""Async CFG preemption end to end on CPU: scheduler, model replay and Stage-1 sender under the native queue.

The synchronous counterpart is ``test_cfg_preemption_lifecycle.py``. Here the real ``EasyMagpieCFGAsyncScheduler``
runs like the native two-deep batch queue: every step executes on the model as soon as it is scheduled (the device
runs steps in submission order), but its result is applied only after the next step has been scheduled. A pair is
therefore usually preempted while its last step is in flight. That step's row must enter the model history, its
frame must reach Stage 1 exactly once (B10), and the recompute must equal an unpreempted run row by row.
"""
from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from easymagpie_vllm_omni.cfg_pairing import is_cfg_hidden_id
from test_cfg_async_scheduler import async_scheduler
from test_cfg_preemption_lifecycle import _AMPLE_BLOCKS, _FRAMES, _MAX_TOKENS, _PRESSURE_BLOCKS, _Engine, _Span
from test_cfg_scheduler import _request
from test_cfg_streaming import _chunk
from test_recompute_replay import MASK, ROWS, _live
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm_omni.engine.serialization import deserialize_additional_information, serialize_additional_information
from vllm_omni.worker.gpu_model_runner import OmniGPUModelRunner


def test_async_preempted_pairs_replay_and_stream_exactly_like_unpreempted_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scheduler + model + sender under pressure and the two-deep queue: every row, frame and finish is unchanged.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
    """
    reference = _run_pairs(monkeypatch, _AMPLE_BLOCKS)
    pressured = _run_pairs(monkeypatch, _PRESSURE_BLOCKS)

    assert not reference.preempted, "the reference must not be under pressure"
    assert pressured.preempted and pressured.resumed == pressured.preempted
    assert pressured.in_flight_at_preemption, "a pair must be preempted with its step in flight"
    _assert_same_rows_and_frames(reference, pressured, ("first", "second", "third"))
    replayed = [(label, position, codes) for label, rows in pressured.forced.items() for position, codes in rows]
    assert replayed, "no row was replayed with forced codes"
    for label, position, codes in replayed:
        assert torch.equal(codes, pressured.sampled[label.removesuffix("#uncond")][position]), (label, position)
    for logical in pressured.preempted:
        assert {label for label, _, _ in replayed if label.removesuffix("#uncond") == logical} == {
            logical,
            f"{logical}#uncond",
        }, "a branch was not replayed"


def test_async_mixed_pairs_and_plain_requests_replay_exactly_under_pressure(monkeypatch: pytest.MonkeyPatch) -> None:
    """A plain request between pairs is preempted and recomputed like a single-branch unit under the async queue.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
    """
    reference = _run_pairs(monkeypatch, _AMPLE_BLOCKS, plain=True)
    pressured = _run_pairs(monkeypatch, _PRESSURE_BLOCKS, plain=True)

    assert pressured.preempted and pressured.resumed == pressured.preempted
    _assert_same_rows_and_frames(reference, pressured, ("first", "second", "third", "plain"))


def test_async_abort_of_a_pair_preempted_with_its_step_in_flight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Abort a pair in the step that preempted it, before its in-flight result arrives; survivors are unharmed.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
    """
    reference = _run_pairs(monkeypatch, _AMPLE_BLOCKS)
    engine = _AsyncEngine(monkeypatch, _PRESSURE_BLOCKS)
    for logical in ("first", "second", "third"):
        engine.add(logical)
    aborted: list[str] = []

    def abort_preempted(step: Any) -> None:
        if step.preempted_req_ids and not aborted:
            victim = engine.logical_of[next(iter(step.preempted_req_ids))]
            pair = engine.pairs[victim]
            assert any(set(pair.physical_ids) <= set(old.num_scheduled_tokens) for old, _ in engine.pending)
            engine.scheduler.finish_requests(victim, RequestStatus.FINISHED_ABORTED)
            aborted.append(victim)
            assert not any(rid in engine.scheduler.requests for rid in pair.physical_ids)

    engine.run(after_schedule=abort_preempted)

    (victim,) = aborted
    assert engine.free_blocks == engine.idle_free_blocks, "the aborted pair leaked blocks"
    assert set(engine.pairs[victim].physical_ids) <= engine.finished_ids_sent_to_worker
    for logical in ("first", "second", "third"):
        sent = engine.sent(logical)
        if logical == victim:
            assert sent == reference.sent(logical)[: len(sent)], "frames duplicated or out of order"
            assert len(sent) < _MAX_TOKENS, "the aborted pair must not run to completion"
        else:
            assert sent == reference.sent(logical)


def test_async_pair_preempted_while_its_final_step_is_in_flight_still_sends_every_frame_and_the_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pair preempted while the step that ends it is in flight finishes from that result, with nothing lost.

    GPU regression (R4 bench, ``r4_eager_a1_forced_1``): the in-flight result stopped the preempted request, but the
    sender judged "already sent" by computed tokens, which the preemption had reset to 0; the finish was dropped, the
    codec processor never flushed its buffered frames and the client hung. The preemption is forced the way the
    bench does it: the pair's growth is reported as larger than the pool once, while its final step is in flight.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
    """
    reference = _run_pairs(monkeypatch, _AMPLE_BLOCKS)
    engine = _AsyncEngine(monkeypatch, _AMPLE_BLOCKS)
    for logical in ("first", "second"):
        engine.add(logical)
    scheduler, conditional_id = engine.scheduler, engine.pairs["second"].conditional_id
    original = scheduler._growth_blocks
    forced: list[str] = []

    def growth_blocks(request: Any) -> int:
        """Report the pair's growth as impossible once, while its final step is in flight."""
        final_in_flight = (
            request.request_id == conditional_id
            and request.num_output_placeholders == 1
            and request.num_output_tokens == _MAX_TOKENS - 1
        )
        if final_in_flight and not forced:
            forced.append(request.request_id)
            return 10**6
        return original(request)

    monkeypatch.setattr(scheduler, "_growth_blocks", growth_blocks)
    engine.run()

    assert forced and "second" in engine.preempted and "second" in engine.in_flight_at_preemption
    assert "second" not in engine.resumed, "the in-flight result finished the pair; nothing is left to recompute"
    for logical in ("first", "second"):
        assert engine.sent(logical) == reference.sent(logical), f"{logical}: frames lost or duplicated"
        finishes = [
            task
            for task in engine.adapter._pending_save_reqs
            if task["request"].request_id == logical and task["is_finished"]
        ]
        assert len(finishes) == 1, f"{logical}: the finish must reach Stage 1 exactly once"
    assert not any(is_cfg_hidden_id(task["request"].request_id) for task in engine.adapter._pending_save_reqs)
    assert engine.free_blocks == engine.idle_free_blocks
    assert not scheduler.requests and not scheduler.waiting and not scheduler.running


@pytest.mark.parametrize("segment", [1, 2])
@pytest.mark.parametrize("update_before_pause", [True, False])
def test_async_stream_preempted_while_its_step_ends_the_segment_replays_like_an_unpreempted_pause(
    monkeypatch: pytest.MonkeyPatch, update_before_pause: bool, segment: int
) -> None:
    """A CFG stream preempted with its segment-ending step in flight is recomputed through the streaming update path.

    The scheduler re-queues the paused stream and recomputes it from position 0 (R4). The worker receives that
    recompute as a streaming update: the runner merges the next segment's metadata into the request state it kept,
    and the model must replay the whole session (initial prompt rebuilt, every earlier decode row replayed with its
    sampled codes) and build the first row of the next segment exactly like an unpreempted resume, for both branches.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
        update_before_pause: Whether the next text segment is queued before the pause or arrives after it.
        segment: Text segment whose last step is in flight at the preemption; the second one replays audio rows.
    """
    reference = _run_stream(monkeypatch, force=None, update_before_pause=update_before_pause)
    forced = _run_stream(monkeypatch, force=segment, update_before_pause=update_before_pause)

    assert not reference.preempted and not reference.stream_recomputes
    assert forced.forced_at is not None, "the forced preemption never matched the segment end"
    assert forced.preempted == {"stream"} and forced.in_flight_at_preemption == {"stream"}
    assert forced.stream_recomputes, "the stream was not recomputed through a streaming update"
    assert set(forced.stream_recomputes) == {"stream", "stream#uncond"}, "both branches are recomputed"
    for label, (count, processed_end) in forced.stream_recomputes.items():
        # One span from position 0 through the first row of the next segment, replaying everything processed.
        assert count == processed_end + 1, label

    assert not forced.scheduler.has_unfinished_requests()
    for logical in ("older", "stream"):
        sent = forced.sent(logical)
        assert sent == reference.sent(logical), logical
        assert len(set(sent)) == len(sent), f"{logical}: a frame reached Stage 1 twice"
    for label, rows in forced.rows.items():
        assert rows.keys() == reference.rows[label].keys(), label
        for position, observations in rows.items():
            expected_fields, expected_embedding = reference.rows[label][position][0]
            for fields, embedding in observations:
                assert _live(fields) == _live(expected_fields), (label, position)
                assert torch.equal(embedding, expected_embedding), (label, position)
    replayed = {label: rows for label, rows in forced.forced.items() if rows}
    assert set(replayed) == {"stream", "stream#uncond"}, "both stream branches must replay, nothing else"
    for label, rows in replayed.items():
        for position, codes in rows:
            assert torch.equal(codes, forced.sampled["stream"][position]), (label, position)
        if segment > 1:
            assert any((codes != MASK).all() for _, codes in rows), f"{label}: no replayed row fed sampled audio"
    for label in ("stream", "stream#uncond"):
        assert forced.infos_by_label[label]["text_tokens"] == reference.infos_by_label[label]["text_tokens"], label
    assert forced.free_blocks == forced.idle_free_blocks, "blocks leaked"
    assert not forced.scheduler._cfg_retiring


# ---------------------------------------------------------------- helpers


def _run_pairs(monkeypatch: pytest.MonkeyPatch, num_blocks: int, *, plain: bool = False) -> _AsyncEngine:
    """Run three pairs (and optionally a plain request between them) to completion under the async queue.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
        num_blocks: Pool size.
        plain: Whether a plain request arrives between the second and the third pair.

    Returns:
        The finished engine.
    """
    engine = _AsyncEngine(monkeypatch, num_blocks)
    engine.add("first")
    engine.add("second")
    if plain:
        engine.add("plain", guided=False)
    engine.add("third")
    engine.run()
    return engine


def _assert_same_rows_and_frames(reference: _AsyncEngine, pressured: _AsyncEngine, logicals: tuple[str, ...]) -> None:
    """Compare every executed decode row and every Stage-1 frame of a pressured run with an unpressured one.

    Args:
        reference: Run with an ample pool.
        pressured: Run under pressure.
        logicals: Public requests of both runs.
    """
    assert not pressured.scheduler.has_unfinished_requests()
    for logical in logicals:
        assert pressured.sent(logical) == reference.sent(logical) == [f"{logical}@{p}" for p in _FRAMES], logical
    for label, rows in pressured.rows.items():
        assert rows.keys() == reference.rows[label].keys(), label
        for position, observations in rows.items():
            expected_fields, expected_embedding = reference.rows[label][position][0]
            for fields, embedding in observations:
                assert _live(fields) == _live(expected_fields), (label, position)
                assert torch.equal(embedding, expected_embedding), (label, position)
    for engine in (reference, pressured):
        for logical in logicals:
            if logical in engine.pairs:
                for position, observations in engine.rows[logical].items():
                    for (fields, _), (private, _) in zip(observations, engine.rows[f"{logical}#uncond"][position]):
                        assert private["audio"] == fields["audio"], (logical, position)
    assert pressured.free_blocks == pressured.idle_free_blocks, "blocks leaked"
    assert not pressured.scheduler._cfg_retiring
    assert not any(is_cfg_hidden_id(task["request"].request_id) for task in pressured.adapter._pending_save_reqs)


class _AsyncEngine(_Engine):
    """The synchronous lifecycle engine, driven like the native two-deep async batch queue."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, num_blocks: int) -> None:
        self._monkeypatch = monkeypatch
        super().__init__(num_blocks)
        self.pending: deque = deque()
        self.in_flight_at_preemption: set[str] = set()

    def _build_scheduler(self, num_blocks: int) -> Any:
        """Build the scheduler under test.

        Args:
            num_blocks: Size of the cache block pool.

        Returns:
            The async mixed CFG scheduler.
        """
        return async_scheduler(self._monkeypatch, max_num_seqs=8, num_blocks=num_blocks)

    def run(self, after_schedule: Any = None, limit: int = 200) -> None:
        """Step until every request has finished and every retirement is applied.

        Args:
            after_schedule: Called with each schedule output, before the model executes it.
            limit: Step bound.
        """
        for _ in range(limit):
            if not self.scheduler.has_unfinished_requests() and not self.scheduler._cfg_retiring and not self.pending:
                return
            self.step(after_schedule)
        raise AssertionError("the scenario did not finish")

    def step(self, after_schedule: Any = None) -> None:
        """Schedule and execute one step; apply the oldest result once two are unconsumed.

        Args:
            after_schedule: Called with the schedule output before the model executes it.
        """
        scheduler = self.scheduler
        if not scheduler.has_unfinished_requests() and not scheduler._cfg_retiring:
            self._apply()
            return
        step = scheduler.schedule()
        for rid in step.preempted_req_ids or ():
            self.preempted.add(self.logical_of[rid])
            # vLLM 0.27+ turns the placeholders of a victim's in-flight steps into stale output.
            if scheduler.requests[rid].num_stale_output_tokens:
                self.in_flight_at_preemption.add(self.logical_of[rid])
        self.resumed |= {self.logical_of[rid] for rid in step.scheduled_cached_reqs.resumed_req_ids}
        self.finished_ids_sent_to_worker |= set(step.finished_req_ids)
        if after_schedule is not None:
            after_schedule(step)
        if step.num_scheduled_tokens:
            output = self._execute(step)
        else:
            output = ModelRunnerOutput(req_ids=[], req_id_to_index={}, sampled_token_ids=[])
        self.pending.append((step, output))
        if len(self.pending) == 2:
            self._apply()

    def _apply(self) -> None:
        """Apply the oldest unconsumed result."""
        if self.pending:
            step, output = self.pending.popleft()
            self.scheduler.update_from_output(step, output)

    def _spans(self, step: Any) -> list[_Span]:
        """List the scheduled spans like the synchronous engine, counting the output placeholders in flight.

        Args:
            step: Schedule output.

        Returns:
            Spans in execution order with disjoint rows.
        """
        found = {req.req_id: req.num_computed_tokens for req in step.scheduled_new_reqs}
        cached = step.scheduled_cached_reqs
        found.update({rid: cached.num_computed_tokens[i] for i, rid in enumerate(cached.req_ids)})
        spans, row = [], 0
        for rid in sorted(found, key=lambda r: (self.logical_of[r], is_cfg_hidden_id(r))):
            count = step.num_scheduled_tokens[rid]
            request = self.scheduler.requests[rid]
            # Each scheduled step adds one placeholder for the token it will sample.
            assert found[rid] + count == request.num_tokens + request.num_output_placeholders - 1, rid
            spans.append(_Span(rid, found[rid], count, row))
            row += count
        assert row <= ROWS, "the scenario needs more batch rows than the model fixture has"
        return spans


def _run_stream(monkeypatch: pytest.MonkeyPatch, *, force: int | None, update_before_pause: bool) -> _StreamEngine:
    """Run an older pair and a newer three-segment CFG stream; optionally preempt the stream as its first segment ends.

    The preemption is forced the way the bench does it: the stream's growth is reported as larger than the pool once,
    while its segment-ending step is in flight, so the pre-pass preempts the newest unit, the stream itself.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
        force: Text segment (1-based) at whose end the preemption is forced; ``None`` for no preemption.
        update_before_pause: Whether the second segment is queued before the first one ends or after it pauses.

    Returns:
        The finished engine.
    """
    engine = _StreamEngine(monkeypatch, _AMPLE_BLOCKS)
    engine.add("older")
    engine.add_stream()
    if update_before_pause:
        engine.deliver_next_segment()
    scheduler, conditional_id = engine.scheduler, engine.pairs["stream"].conditional_id
    original = scheduler._growth_blocks

    def growth_blocks(request: Any) -> int:
        """Report the stream's growth as impossible once, while its in-flight step ends the segment."""
        ends_segment = (
            request.request_id == conditional_id
            and request.num_output_placeholders == 1
            and request.num_output_tokens + 1 >= request.max_tokens
        )
        # Segment ``k`` carries the text that starts at position 2 * (k - 1).
        info = deserialize_additional_information(request.additional_information)
        in_segment = force is not None and info.get("text_token_start") == 2 * (force - 1)
        if in_segment and engine.forced_at is None and ends_segment:
            engine.forced_at = request.num_output_tokens
            return scheduler.kv_cache_manager.block_pool.num_gpu_blocks
        return original(request)

    scheduler._growth_blocks = growth_blocks
    engine.run()
    return engine


class _StreamEngine(_AsyncEngine):
    """The async engine with a resumable CFG stream whose session updates reach the model like the runner's."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, num_blocks: int) -> None:
        super().__init__(monkeypatch, num_blocks)
        self.segments = [_text_segment(2), _text_segment(4)]
        self.closed = False
        self.forced_at: int | None = None
        self.stream_recomputes: dict[str, tuple[int, int]] = {}
        self._row_owner: dict[int, str] = {}

    @property
    def infos_by_label(self) -> dict[str, dict[str, Any]]:
        """Request state of every physical request, keyed by role."""
        return {self.label[rid]: info for rid, info in self.infos.items()}

    def add_stream(self) -> None:
        """Add the stream's initial two-token segment; its model state is built from the scheduled request."""
        self.scheduler.add_request(_chunk(initial=True))
        pair = self.scheduler.cfg_pairs["stream"]
        self.pairs["stream"] = pair
        for rid in pair.physical_ids:
            self.logical_of[rid] = "stream"
            self.label[rid] = "stream#uncond" if is_cfg_hidden_id(rid) else "stream"
            self.rows[self.label[rid]], self.forced[self.label[rid]], self.sampled[self.label[rid]] = {}, [], {}

    def deliver_next_segment(self) -> None:
        """Queue the stream's next text segment, or close the stream after the last one."""
        if self.segments:
            self.scheduler.add_request(self.segments.pop(0))
        elif not self.closed:
            self.closed = True
            self.scheduler.add_request(_request("stream", prompt=[0], info={}))

    def run(self, after_schedule: Any = None, limit: int = 200) -> None:
        """Step until every request, including the parked stream, has finished and every retirement is applied.

        A stream parked for input does not count as unfinished, so the next segment (or the close) is delivered
        before every step in which the stream waits for it.

        Args:
            after_schedule: Called with each schedule output, before the model executes it.
            limit: Step bound.
        """
        for _ in range(limit):
            conditional = self.scheduler.requests.get(self.pairs["stream"].conditional_id)
            if conditional is not None and conditional.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                self.deliver_next_segment()
            if not self.scheduler.requests and not self.scheduler._cfg_retiring and not self.pending:
                return
            self.step(after_schedule)
        raise AssertionError("the scenario did not finish")

    def _execute(self, step: Any) -> ModelRunnerOutput:
        """Apply new request data like the runner, then run the model with the runner's prompt-length view.

        A new request creates its state from the scheduled metadata. A stream's later session span (a resumed segment
        or a recompute) is a streaming update: its metadata is merged into the kept state by the runner's merge.

        Args:
            step: Schedule output.

        Returns:
            The runner output.
        """
        for new in step.scheduled_new_reqs:
            rid = new.req_id
            incoming = deserialize_additional_information(self.scheduler.requests[rid].additional_information)
            if rid not in self.infos:
                self.infos[rid] = incoming
                continue
            if not self.scheduler.requests[rid].resumable:
                continue  # complete-text state is created by ``add`` and kept by the worker across recompute
            if new.num_computed_tokens == 0:
                # A session span from position 0 for a known stream is the recompute after its preemption.
                processed_end = self.infos[rid]["_processed_end"]
                self.stream_recomputes[self.label[rid]] = (step.num_scheduled_tokens[rid], processed_end)
            self.infos[rid] = _merge_streaming_info(self.infos[rid], incoming)
        self._row_owner = {span.row: span.request_id for span in self._spans(step)}
        original = self.model.preprocess

        def preprocess(ids: torch.Tensor, embeds: Any, *, start: int, **call: Any) -> Any:
            # The runner reports the request's grown prompt: a stream's session rows are labelled prefill.
            request = self.scheduler.requests[self._row_owner[start]]
            if request.resumable:
                call.update(
                    _omni_prompt_len=request.num_prompt_tokens,
                    _omni_is_prefill=call["_omni_num_computed_tokens"] < request.num_prompt_tokens,
                )
            return original(ids, embeds, start=start, **call)

        self.model.preprocess = preprocess
        try:
            return super()._execute(step)
        finally:
            del self.model.preprocess


def _text_segment(start: int) -> Any:
    """Build the stream's next two-token text segment with ids inside the model fixture's text vocabulary.

    Args:
        start: Position of the segment's first text token.

    Returns:
        The update request.
    """
    update = _chunk()
    update.additional_information = serialize_additional_information(
        {"text_token": [6 + start, 7 + start], "text_token_start": start}
    )
    return update


def _merge_streaming_info(cached: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Merge a streaming update into kept request state with the vLLM-Omni runner's own merge.

    Args:
        cached: Request state kept by the worker.
        incoming: Metadata of the new session span.

    Returns:
        The merged request state.
    """
    runner = SimpleNamespace(
        model=SimpleNamespace(), model_intermediate_buffer={"r": cached}, requests={"r": SimpleNamespace()}
    )
    OmniGPUModelRunner._update_streaming_input_additional_info(
        runner, SimpleNamespace(model_intermediate_buffer=incoming), "r"
    )
    return runner.model_intermediate_buffer["r"]
