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
"""Async CFG scheduling with stock admission and whole-unit preemption.

The rules are those of the synchronous scheduler (``test_cfg_preemption.py``): admission by current need, per-step
growth and, when a block is missing, preemption of the newest unit followed by recompute. Async scheduling runs them
under the native two-deep batch queue: the next step is scheduled while the previous one is still unconsumed, so a
unit is usually preempted with one step in flight. Like stock vLLM, the preempted unit's blocks return to the pool at
once, the in-flight step's output is still committed exactly once, and the unit is recomputed from position 0 only
after that output is committed.
"""
from __future__ import annotations

from collections import Counter, deque
from types import SimpleNamespace
from typing import Any, Callable

import pytest
from easymagpie_vllm_omni.cfg_async_scheduler import EasyMagpieCFGAsyncScheduler
from easymagpie_vllm_omni.cfg_pairing import CFGPairingError
from test_cfg_async_scheduler import _finished, async_scheduler
from test_cfg_concurrency import _batch_output, _guided, _plain
from test_cfg_preemption import _arrivals, _stock_plain, _stock_scheduler, _summary
from test_cfg_scheduler import _request
from test_cfg_streaming import _chunk
from vllm.v1.request import RequestStatus
from vllm_omni.engine.serialization import serialize_additional_information

# Block size 4: a 3-token prompt holds 1 attention + 1 Mamba block per branch (4 per pair). Requests stop by length
# after 4 generated tokens.
_PAIR_PROMPT_BLOCKS = 4
_MAX_TOKENS = 4


def test_async_units_are_admitted_by_prompt_need_not_by_full_history(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two pairs whose full histories do not fit together are both admitted: only the prompt is needed now.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
    """
    scheduler = async_scheduler(monkeypatch, max_num_seqs=4, num_blocks=10)
    scheduler.add_request(_guided("first"))
    scheduler.add_request(_guided("second"))

    step = scheduler.schedule()

    assert len(step.num_scheduled_tokens) == 4
    assert not step.preempted_req_ids
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 9 - 2 * _PAIR_PROMPT_BLOCKS


def test_newest_pair_is_preempted_whole_while_its_step_is_in_flight(monkeypatch: pytest.MonkeyPatch) -> None:
    """The newest pair is preempted whole with one step in flight; that step commits once; the pair is recomputed.

    Stock vLLM returns a preempted request's blocks to the pool at once and marks its in-flight output stale but
    deliverable, so that output is still appended when it arrives. The pair is resumed only after that, from position 0, with
    every committed token.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
    """
    scheduler = async_scheduler(monkeypatch, max_num_seqs=6, num_blocks=10)
    manager = scheduler.kv_cache_manager
    free = manager.block_pool.get_num_free_blocks()
    for name in ("first", "second", "third"):
        scheduler.add_request(_guided(name))
    first, second, third = (scheduler.cfg_pairs[name] for name in ("first", "second", "third"))
    victims = second.physical_ids
    observed: dict[str, Any] = {}

    def on_schedule(step: Any, pending: deque) -> None:
        if step.preempted_req_ids and "preempting" not in observed:
            observed["preempting"] = step
            observed["in_flight"] = list(pending)
            observed["victims"] = {
                rid: (
                    scheduler.requests[rid].status,
                    scheduler.requests[rid].num_computed_tokens,
                    scheduler.requests[rid].num_output_placeholders,
                    scheduler.requests[rid].num_stale_output_tokens,
                    scheduler.requests[rid].num_output_tokens,
                    scheduler.requests[rid].num_preemptions,
                    any(manager.get_blocks(rid).get_block_ids()),
                )
                for rid in victims
            }
            observed["deferred"] = list(scheduler.deferred_frees)
            observed["waiting"] = [r.request_id for r in scheduler.waiting]
            observed["running"] = {r.request_id for r in scheduler.running}
        if set(step.scheduled_cached_reqs.resumed_req_ids) & set(victims) and "resume" not in observed:
            observed["resume"] = step
            observed["resume_tokens"] = {rid: scheduler.requests[rid].num_tokens for rid in victims}
            observed["resume_placeholders"] = {rid: scheduler.requests[rid].num_output_placeholders for rid in victims}

    run = _drive(scheduler, on_schedule=on_schedule)

    step = observed["preempting"]
    assert set(step.preempted_req_ids) == set(victims), "the newest admitted pair is the victim, both branches"
    assert set(step.num_scheduled_tokens) == set(first.physical_ids), "the older pair keeps progressing"
    assert not set(third.physical_ids) & observed["running"], "nothing is admitted in a preempting step"
    assert observed["waiting"][:2] == list(victims), "the victim pair queues first, as one unit"
    assert len(observed["in_flight"]) == 1 and set(victims) <= set(observed["in_flight"][0].num_scheduled_tokens)
    for rid, (status, computed, placeholders, stale, outputs, preemptions, holds_blocks) in observed[
        "victims"
    ].items():
        assert status == RequestStatus.PREEMPTED and computed == 0 and preemptions == 1, rid
        # vLLM 0.27+ turns the in-flight step's placeholder into delivered stale output.
        assert (placeholders, stale) == (0, 1), "the step in flight is still delivered"
        assert not holds_blocks, "stock returns a preempted request's blocks at once"
    assert not observed["deferred"], "preempted blocks are not parked behind a fence"

    resume = observed["resume"]
    assert set(resume.scheduled_cached_reqs.resumed_req_ids) >= set(victims), "both branches resume in one step"
    assert {resume.num_scheduled_tokens[rid] for rid in victims} == set(observed["resume_tokens"].values())
    assert len(set(observed["resume_tokens"].values())) == 1
    assert set(observed["resume_placeholders"].values()) == {1}, "the in-flight output was committed before resume"
    assert run.tokens == {name: _MAX_TOKENS for name in ("first", "second", "third")}, "every output exactly once"
    assert manager.block_pool.get_num_free_blocks() == free, "no block is leaked"


def test_preemption_with_no_step_in_flight_recomputes_and_completes(monkeypatch: pytest.MonkeyPatch) -> None:
    """With every result applied before the next schedule, the victim has nothing in flight and still recomputes.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
    """
    scheduler = async_scheduler(monkeypatch, max_num_seqs=6, num_blocks=10)
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    for name in ("first", "second", "third"):
        scheduler.add_request(_guided(name))

    run = _drive(scheduler, depth=1)

    assert run.preempted, "the scenario must preempt"
    assert all(placeholders == 0 for _, placeholders in run.preempted)
    assert run.resumed >= {rid for rid, _ in run.preempted}
    assert run.tokens == {name: _MAX_TOKENS for name in ("first", "second", "third")}
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free


def test_a_unit_is_not_resumable_while_its_step_is_in_flight(monkeypatch: pytest.MonkeyPatch) -> None:
    """The resume gate: a preempted unit with an unconfirmed step cannot be admitted until that step is applied.

    Results are applied in submission order and nothing is admitted in a preempting step, so the native queue never
    offers such a unit for admission; the gate makes it an invariant rather than a consequence of engine ordering.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
    """
    scheduler = async_scheduler(monkeypatch, max_num_seqs=6, num_blocks=10)
    for name in ("first", "second", "third"):
        scheduler.add_request(_guided(name))
    victims = scheduler.cfg_pairs["second"].physical_ids
    pending: deque = deque()
    for _ in range(40):
        step = scheduler.schedule()
        pending.append(step)
        if step.preempted_req_ids:
            break
        if len(pending) == 2:
            older = pending.popleft()
            scheduler.update_from_output(older, _batch_output(older))
    else:
        raise AssertionError("the scenario never preempted")
    assert set(step.preempted_req_ids) == set(victims)

    assert not any(scheduler._can_schedule_history(scheduler.requests[rid]) for rid in victims)
    older = pending.popleft()
    scheduler.update_from_output(older, _batch_output(older))
    assert all(scheduler._can_schedule_history(scheduler.requests[rid]) for rid in victims)
    scheduler.update_from_output(step, _batch_output(step))


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("num_blocks", [9, 10, 12, 16, 64])
def test_random_async_workloads_never_split_a_pair_and_always_finish(
    monkeypatch: pytest.MonkeyPatch, seed: int, num_blocks: int
) -> None:
    """Random CFG and plain arrivals under the two-deep queue: pairs move together, every output commits once.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
        seed: Workload seed.
        num_blocks: Pool size; the smallest pools preempt, the largest do not.
    """
    run = _run_workload(monkeypatch, seed, num_blocks)

    assert run.tokens == dict.fromkeys(run.arrivals, _MAX_TOKENS), "every request completes, every output once"
    assert run.free_after == run.free_before, "no block is leaked"
    assert not run.scheduler._cfg_retiring and not run.scheduler.deferred_frees


def test_random_async_workloads_exercise_in_flight_pair_and_plain_preemption(monkeypatch: pytest.MonkeyPatch) -> None:
    """Coverage guard: pressure must preempt pairs and plain requests, with and without a step in flight.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
    """
    runs = [_run_workload(monkeypatch, seed, num_blocks) for seed in range(12) for num_blocks in (9, 10, 12)]

    assert sum(any(run.is_pair(rid) for rid, _ in run.preempted) for run in runs) >= 8
    assert sum(any(not run.is_pair(rid) for rid, _ in run.preempted) for run in runs) >= 8
    assert any(placeholders for run in runs for _, placeholders in run.preempted), "a victim with a step in flight"
    assert all({rid for rid, _ in run.preempted} <= run.resumed for run in runs)


@pytest.mark.parametrize("max_tokens", [4, 5, 6])
def test_plain_requests_schedule_exactly_like_stock_async_vllm(
    monkeypatch: pytest.MonkeyPatch, max_tokens: int
) -> None:
    """Non-CFG units in the async CFG scheduler are stock: every step's decisions equal the stock async scheduler's.

    The lengths move a request's last step across a block boundary, where stock does not grow a request whose
    in-flight step already reaches its limit.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
        max_tokens: Generation limit of every request.
    """
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    compared = 0
    for seed in range(10):
        for num_blocks in (8, 9, 10, 12, 20):
            arrivals = _arrivals(seed, cfg_share=0.0)
            stock = _stock_scheduler(AsyncScheduler, num_blocks)
            ours = async_scheduler(monkeypatch, max_num_seqs=4, num_blocks=num_blocks)
            stock_pending: deque = deque()
            our_pending: deque = deque()
            last = max(a["step"] for a in arrivals)
            for step_index in range(160):
                for arrival in arrivals:
                    if arrival["step"] == step_index:
                        for scheduler, request in (
                            (stock, _stock_plain(arrival["id"])),
                            (ours, _plain(arrival["id"])),
                        ):
                            # The request caches its limit at construction.
                            request.sampling_params.max_tokens = request.max_tokens = max_tokens
                            scheduler.add_request(request)
                if step_index > last and not stock.has_unfinished_requests() and not stock_pending:
                    break
                stock_step, our_step = stock.schedule(), ours.schedule()
                assert _summary(stock, stock_step) == _summary(ours, our_step), (seed, num_blocks, step_index)
                compared += bool(stock_step.preempted_req_ids)
                stock_pending.append(stock_step)
                our_pending.append(our_step)
                if len(stock_pending) == 2:
                    older = stock_pending.popleft()
                    stock.update_from_output(older, _batch_output(older))
                    older = our_pending.popleft()
                    ours.update_from_output(older, _batch_output(older))
            assert not ours.has_unfinished_requests()
    assert compared > 0, "the stock comparison must include preemption"


def test_abort_of_a_preempted_pair_with_its_step_in_flight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Aborting a pair preempted with a step in flight drops both branches; its late result is discarded.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
    """
    scheduler = async_scheduler(monkeypatch, max_num_seqs=6, num_blocks=10)
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    for name in ("first", "second", "third"):
        scheduler.add_request(_guided(name))
    victims = scheduler.cfg_pairs["second"].physical_ids
    cleanup: set[str] = set()

    def on_schedule(step: Any, pending: deque) -> None:
        cleanup.update(step.finished_req_ids)
        if step.preempted_req_ids and "second" in scheduler.cfg_pairs:
            assert set(step.preempted_req_ids) == set(victims)
            assert any(set(victims) <= set(old.num_scheduled_tokens) for old in pending), "a step is in flight"
            assert _finished(scheduler.finish_requests("second", RequestStatus.FINISHED_ABORTED)) == [("second", 0)]
            assert not set(victims) & set(scheduler.requests) and "second" not in scheduler.cfg_pairs
            assert not set(victims) & {r.request_id for r in scheduler.waiting}

    run = _drive(scheduler, on_schedule=on_schedule)

    assert "second" not in run.tokens or run.tokens["second"] < _MAX_TOKENS, "the aborted pair does not complete"
    assert run.tokens["first"] == run.tokens["third"] == _MAX_TOKENS
    assert set(victims) <= cleanup, "the worker must drop both branches"
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free


@pytest.mark.parametrize("branch", [None, "conditional_id", "unconditional_id"])
def test_abort_of_a_preempted_pair_waiting_with_nothing_in_flight(
    monkeypatch: pytest.MonkeyPatch, branch: str | None
) -> None:
    """Aborting a preempted pair after its in-flight step retired drops both branches before any resume.

    The pair is cancelled from the public id or from either physical branch while it waits preempted with every
    output committed and no step in flight. Both branches leave every queue, the pair is never resumed, the worker
    is told to drop both, the other pairs complete and the pool ends free.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
        branch: Pair attribute naming the cancelled id, or ``None`` for the public request id.
    """
    scheduler = async_scheduler(monkeypatch, max_num_seqs=6, num_blocks=10)
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    for name in ("first", "second", "third"):
        scheduler.add_request(_guided(name))
    pair = scheduler.cfg_pairs["second"]
    victims = pair.physical_ids
    cancelled = "second" if branch is None else getattr(pair, branch)
    cleanup: set[str] = set()
    aborted: list[Any] = []

    def on_schedule(step: Any, pending: deque) -> None:
        cleanup.update(step.finished_req_ids)

    def on_consume(step: Any) -> None:
        if aborted or "second" not in scheduler.cfg_pairs or not set(victims) & set(step.num_scheduled_tokens):
            return
        states = [scheduler.requests[rid] for rid in victims]
        if not all(r.status == RequestStatus.PREEMPTED for r in states):
            return
        assert all(r.num_output_placeholders == 0 and r.num_computed_tokens == 0 for r in states), "nothing in flight"
        assert set(victims) <= {r.request_id for r in scheduler.waiting}, "the preempted pair waits"
        aborted.extend(_finished(scheduler.finish_requests(cancelled, RequestStatus.FINISHED_ABORTED)))
        assert not set(victims) & set(scheduler.requests) and "second" not in scheduler.cfg_pairs
        assert not set(victims) & {r.request_id for r in scheduler.waiting}
        assert not set(victims) & {r.request_id for r in scheduler.running}

    run = _drive(scheduler, on_schedule=on_schedule, on_consume=on_consume)

    assert aborted == [("second", 0)], "the pair was cancelled while waiting preempted"
    assert not set(victims) & run.resumed, "a cancelled pair is never recomputed"
    assert run.tokens["second"] < _MAX_TOKENS, "the aborted pair does not complete"
    assert run.tokens["first"] == run.tokens["third"] == _MAX_TOKENS
    assert set(victims) <= cleanup, "the worker must drop both branches"
    assert not scheduler.requests and not scheduler.waiting and not scheduler.running
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free


def test_stock_preemption_still_fails_loudly_if_the_pre_pass_mispredicts(monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole-unit pre-pass is the only preemption path: a stock preemption could split a pair and latches.

    Args:
        monkeypatch: Fixture used to build the scheduler and hide the growth from the pre-pass.
    """
    scheduler = async_scheduler(monkeypatch, max_num_seqs=6, num_blocks=10)
    for name in ("first", "second", "third"):
        scheduler.add_request(_guided(name))
    monkeypatch.setattr(type(scheduler), "_growth_blocks", lambda self, request: 0)

    with pytest.raises(CFGPairingError, match="pre-pass"):
        _drive(scheduler)
    assert scheduler._cfg_failure is not None


@pytest.mark.parametrize("update_before_pause", [True, False])
def test_stream_preempted_while_its_step_ends_the_segment_keeps_its_history(
    monkeypatch: pytest.MonkeyPatch, update_before_pause: bool
) -> None:
    """A stream preempted while its in-flight step ends a text segment pauses with nothing computed; it must resume.

    Only async scheduling reaches this: the step that ends the segment is applied after the preemption. Stock vLLM
    then keeps the "computed" output tokens of the session as prompt, which after a preemption are none, and loses
    the history. The stream must instead keep exactly the history of an unpreempted pause, be recomputed from
    position 0 (both branches in one step) and produce the same tokens.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
        update_before_pause: Whether the next text segment is queued before the pause or arrives after it.
    """
    reference = _run_stream(monkeypatch, force=False, update_before_pause=update_before_pause)
    forced = _run_stream(monkeypatch, force=True, update_before_pause=update_before_pause)

    assert not reference.preempted
    assert forced.forced_at is not None, "the forced preemption never matched the segment end"
    assert {rid for rid, _ in forced.preempted} == set(forced.stream_ids), "the stream pair is preempted whole"
    assert all(placeholders == 1 for _, placeholders in forced.preempted), "its segment-ending step is in flight"
    assert forced.recomputed, "the stream is recomputed from position 0"
    for tokens, positions in forced.recomputed:
        assert len(set(tokens.values())) == 1 and set(positions.values()) == {0}
    assert forced.tokens == reference.tokens
    assert forced.history == reference.history, "the session keeps exactly the history of an unpreempted pause"
    assert forced.free_after == forced.free_before


@pytest.mark.parametrize("update_before_pause", [True, False])
def test_stream_preempted_at_its_segment_end_is_queued_once(
    monkeypatch: pytest.MonkeyPatch, update_before_pause: bool
) -> None:
    """A stream preempted while its segment-ending step is in flight waits in the admission queue once per branch.

    The preemption queues the stream, and the in-flight result pauses or resumes it, which queues it again on vLLM
    0.32. A second entry would count a parked stream twice against the sequence limit.

    Args:
        monkeypatch: Fixture used to build the async scheduler and observe its queue.
        update_before_pause: Whether the next text segment is queued before the pause or arrives after it.
    """
    duplicates: list[list[str]] = []
    schedule = EasyMagpieCFGAsyncScheduler.schedule

    def observed_schedule(self: EasyMagpieCFGAsyncScheduler, *args: Any, **kwargs: Any) -> Any:
        queued = [request.request_id for request in self.waiting]
        if len(queued) != len(set(queued)):
            duplicates.append(queued)
        return schedule(self, *args, **kwargs)

    monkeypatch.setattr(EasyMagpieCFGAsyncScheduler, "schedule", observed_schedule)
    forced = _run_stream(monkeypatch, force=True, update_before_pause=update_before_pause)

    assert forced.forced_at is not None, "the forced preemption never matched the segment end"
    assert duplicates == []


# ---------------------------------------------------------------- helpers


class _Run(SimpleNamespace):
    """What one driven scenario did."""

    def is_pair(self, rid: str) -> bool:
        """Whether a preempted physical identity belonged to a CFG pair."""
        return rid in self.pair_ids


def _drive(
    scheduler: Any,
    *,
    arrivals: list[dict[str, Any]] = (),
    depth: int = 2,
    limit: int = 400,
    on_schedule: Callable[[Any, deque], None] | None = None,
    on_consume: Callable[[Any], None] | None = None,
) -> _Run:
    """Run the scheduler like the native batch queue until every request and retirement is done.

    Each iteration schedules one step; once ``depth`` steps are unconsumed, the oldest result is applied. Every step
    is checked for pair atomicity and for admission in a preempting step.

    Args:
        scheduler: Async CFG scheduler.
        arrivals: Requests added at given iterations (``step``, ``id``, ``cfg``).
        depth: Unconsumed steps before the oldest is applied: 2 is the native queue, 1 applies every result at once.
        limit: Iteration bound.
        on_schedule: Called with each step and the still unconsumed earlier steps, before it is queued.
        on_consume: Called with each step right after its result is applied, before the next schedule.

    Returns:
        Public tokens committed per request, preempted identities with their in-flight tokens, and resumed identities.
    """
    run = _Run(tokens=Counter(), preempted=[], resumed=set(), pair_ids=set())
    pending: deque = deque()
    last = max((a["step"] for a in arrivals), default=-1)

    def consume() -> None:
        older = pending.popleft()
        for client in scheduler.update_from_output(older, _batch_output(older)).values():
            for output in client.outputs:
                run.tokens[output.request_id] += len(output.new_token_ids)
        if on_consume is not None:
            on_consume(older)

    for index in range(limit):
        for arrival in arrivals:
            if arrival["step"] == index:
                scheduler.add_request(_guided(arrival["id"]) if arrival["cfg"] else _plain(arrival["id"]))
        if index > last and not scheduler.requests and not scheduler._cfg_retiring and not pending:
            return run
        for pair in scheduler.cfg_pairs.values():
            run.pair_ids.update(pair.physical_ids)
        step = scheduler.schedule()
        for pair in scheduler.cfg_pairs.values():
            for ids in (step.num_scheduled_tokens, step.preempted_req_ids, step.scheduled_cached_reqs.resumed_req_ids):
                assert len(set(ids) & set(pair.physical_ids)) in (0, 2), f"step {index}: pair split"
        if step.preempted_req_ids:
            assert (
                not step.scheduled_new_reqs and not step.scheduled_cached_reqs.resumed_req_ids
            ), f"step {index}: a step that preempted admitted or resumed a unit"
        for rid in step.preempted_req_ids or ():
            # vLLM 0.27+ turns the placeholders of a victim's in-flight steps into stale output.
            run.preempted.append((rid, scheduler.requests[rid].num_stale_output_tokens))
        for rid in step.scheduled_cached_reqs.resumed_req_ids:
            # Recompute from position 0 with every committed token, and only once nothing else is in flight.
            assert step.num_scheduled_tokens[rid] == scheduler.requests[rid].num_tokens, f"step {index}: {rid}"
            assert scheduler.requests[rid].num_output_placeholders == 1, f"step {index}: {rid} resumed in flight"
            run.resumed.add(rid)
        assert all(r.num_output_placeholders <= 2 for r in scheduler.requests.values())
        if on_schedule is not None:
            on_schedule(step, pending)
        pending.append(step)
        if len(pending) >= depth:
            consume()
        if not scheduler.requests and index > last:
            while pending:
                consume()
    raise AssertionError("the scenario did not finish")


def _run_workload(monkeypatch: pytest.MonkeyPatch, seed: int, num_blocks: int) -> _Run:
    """Run a random mixed workload to completion under the native queue.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
        seed: Workload seed.
        num_blocks: Pool size.

    Returns:
        The run, with the arrivals and the free-block counts before and after.
    """
    scheduler = async_scheduler(monkeypatch, max_num_seqs=4, num_blocks=num_blocks)
    arrivals = _arrivals(seed)
    free_before = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    run = _drive(scheduler, arrivals=arrivals)
    run.arrivals = {a["id"] for a in arrivals}
    run.scheduler = scheduler
    run.free_before = free_before
    run.free_after = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    return run


def _run_stream(monkeypatch: pytest.MonkeyPatch, *, force: bool, update_before_pause: bool) -> _Run:
    """Run an older pair and a newer three-segment stream; optionally preempt the stream as its first segment ends.

    The preemption is forced the way the bench does it (``arm_forced_unit_preemption``): the stream's growth is
    reported as larger than the pool once, so the pre-pass preempts the newest unit, which is the stream itself.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
        force: Whether to force the preemption.
        update_before_pause: Whether the second segment is queued before the first one ends or after it pauses.

    Returns:
        The run, with the stream's committed tokens, the prompt of every scheduled session span and the recompute
        spans after the forced preemption.
    """
    scheduler = async_scheduler(monkeypatch, max_num_seqs=6, num_blocks=64)
    free_before = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    scheduler.add_request(_guided("older"))
    scheduler.add_request(_chunk(initial=True))
    stream = scheduler.cfg_pairs["stream"]
    segments = [_segment(2), _segment(4)]
    if update_before_pause:
        scheduler.add_request(segments.pop(0))
    state = SimpleNamespace(forced_at=None, recomputed=[], history=[])
    original = scheduler._growth_blocks

    def growth_blocks(request: Any) -> int:
        """Report the stream's growth as impossible once, while its in-flight step ends the segment."""
        ends_segment = (
            request.request_id == stream.conditional_id
            and request.num_output_placeholders == 1
            and request.num_output_tokens + 1 >= request.max_tokens
        )
        if force and state.forced_at is None and ends_segment:
            state.forced_at = request.num_output_tokens
            return scheduler.kv_cache_manager.block_pool.num_gpu_blocks
        return original(request)

    scheduler._growth_blocks = growth_blocks
    run = _drive(scheduler, on_schedule=lambda step, pending: _stream_step(scheduler, stream, segments, state, step))
    run.forced_at, run.recomputed, run.history = state.forced_at, state.recomputed, state.history
    run.stream_ids = stream.physical_ids
    run.free_before = free_before
    run.free_after = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    return run


def _stream_step(scheduler: Any, stream: Any, segments: list, state: SimpleNamespace, step: Any) -> None:
    """Record the stream's session spans, then feed the next segment when it pauses or close it after the last one.

    Args:
        scheduler: Async CFG scheduler.
        stream: The stream's pair.
        segments: Updates not yet delivered.
        state: Recorded session prompts and recompute spans.
        step: The step just scheduled.
    """
    conditional = scheduler.requests.get(stream.conditional_id)
    if conditional is None:
        return
    new = {req.req_id: req.num_computed_tokens for req in step.scheduled_new_reqs}
    if stream.conditional_id in new:
        # A session span (the initial prompt, each resumed segment, or a recompute) reaches the worker as new data.
        state.history.append(list(conditional.prompt_token_ids))
        if state.forced_at is not None and new[stream.conditional_id] == 0 and len(state.history) > 1:
            state.recomputed.append(
                (
                    {rid: step.num_scheduled_tokens.get(rid) for rid in stream.physical_ids},
                    {rid: new.get(rid) for rid in stream.physical_ids},
                )
            )
    if conditional.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
        # The session paused: deliver the next segment, or close the stream after the last one.
        scheduler.add_request(segments.pop(0) if segments else _request("stream", prompt=[0], info={}))


def _segment(start: int) -> Any:
    """Build the stream's next two-token text segment.

    Args:
        start: Position of the segment's first text token.

    Returns:
        The update request.
    """
    update = _chunk()
    update.additional_information = serialize_additional_information(
        {"text_token": [10 + start, 20 + start], "text_token_start": start}
    )
    return update
