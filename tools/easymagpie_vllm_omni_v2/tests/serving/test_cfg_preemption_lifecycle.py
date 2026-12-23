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
"""Synchronous CFG preemption end to end on CPU: scheduler, model replay and Stage-1 sender together.

``test_cfg_preemption.py`` proves the scheduler decisions and ``test_cfg_recompute.py`` proves the model replay of one
pair, each alone. The tests here run the real ``EasyMagpieCFGScheduler``, the real model ``preprocess`` with the
forward-time row pairing, and the real ``save_async`` (behind the CFG transfer filter) together, the way the
synchronous engine drives them: schedule, execute, deliver the output, schedule again. Every row the model executes
for a pair that was preempted and recomputed must equal the row of a run with an ample pool, and the frames sent to
Stage 1 must be the reference frames, once and in order, for the public branch only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from easymagpie_vllm_omni.cfg_pairing import CFGPair, CFGPairingLayout, CFGPairingTransferFilter, is_cfg_hidden_id
from easymagpie_vllm_omni.config import NO_AUDIO_FRAME
from test_cfg_concurrency import _guided, _mixed_scheduler, _plain
from test_recompute_replay import PROMPT, ROWS, _embedding, _feedback, _fields, _live, _merge, _model, _request
from test_sender_dedup import _adapter
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

_MAX_TOKENS = 6
_PRESSURE_BLOCKS = 14
_PRIVATE_CODE = 6  # a frame no public branch ever samples in this fixture (its frames use codes 0-4)
_AMPLE_BLOCKS = 64
_FRAMES = [PROMPT - 1 + index for index in range(_MAX_TOKENS)]


def test_preempted_pairs_replay_and_stream_exactly_like_unpreempted_ones() -> None:
    """Scheduler + model + sender under pressure: every row, frame and finish equals an unpreempted run.

    The pool is too small for three pairs, so the newest pair is preempted whole, recomputed in one aligned step and
    finished. Every decode row either branch executed (original or replayed) must equal the row of a run with an ample
    pool, replayed rows must carry the conditional branch's sampled frame as forced feedback on both branches, and Stage 1
    must receive the reference frames of the public branch only.
    """
    reference = _run_pairs(_AMPLE_BLOCKS)
    pressured = _run_pairs(_PRESSURE_BLOCKS)

    assert not reference.preempted, "the reference must not be under pressure"
    assert pressured.preempted and pressured.resumed, "the scenario must preempt and recompute"
    assert pressured.preempted == pressured.resumed
    assert not pressured.scheduler.has_unfinished_requests()
    for logical in ("first", "second", "third"):
        assert pressured.sent(logical) == reference.sent(logical)
        assert pressured.sent(logical) == [f"{logical}@{position}" for position in _FRAMES]
        for branch in (logical, f"{logical}#uncond"):
            assert pressured.rows[branch].keys() == reference.rows[branch].keys()
            for position, observations in pressured.rows[branch].items():
                expected_fields, expected_embedding = reference.rows[branch][position][0]
                for fields, embedding in observations:
                    assert _live(fields) == _live(expected_fields), (branch, position)
                    assert torch.equal(embedding, expected_embedding), (branch, position)
    for engine in (reference, pressured):
        # Absolute check (a run compared with itself cannot see a consistently wrong feedback path): the private
        # branch never uses its own audio, it carries the public branch's input at every row, replayed or not.
        for logical in ("first", "second", "third"):
            for position, observations in engine.rows[logical].items():
                for (fields, _), (private, _) in zip(observations, engine.rows[f"{logical}#uncond"][position]):
                    assert private["audio"] == fields["audio"], (logical, position)
    assert all(not rows for rows in reference.forced.values())
    replayed = [(rid, pos, codes) for rid, rows in pressured.forced.items() for pos, codes in rows]
    assert replayed, "no row was replayed with forced codes"
    for label, position, codes in replayed:
        conditional = label.removesuffix("#uncond")
        assert torch.equal(codes, pressured.sampled[conditional][position]), (label, position)
    for logical in pressured.preempted:
        assert {label for label, _, _ in replayed if label.removesuffix("#uncond") == logical} == {
            logical,
            f"{logical}#uncond",
        }, "a branch was not replayed"
    assert pressured.free_blocks == pressured.idle_free_blocks, "blocks leaked"
    assert not any(is_cfg_hidden_id(task["request"].request_id) for task in pressured.adapter._pending_save_reqs)


def test_mixed_pairs_and_plain_requests_replay_exactly_under_pressure() -> None:
    """A plain request between pairs is preempted and recomputed like a single-branch unit, beside the pairs."""
    reference = _run_pairs(_AMPLE_BLOCKS, plain=True)
    pressured = _run_pairs(_PRESSURE_BLOCKS, plain=True)

    assert pressured.preempted and pressured.resumed == pressured.preempted
    assert not pressured.scheduler.has_unfinished_requests()
    for logical in ("first", "second", "third", "plain"):
        assert pressured.sent(logical) == reference.sent(logical) == [f"{logical}@{p}" for p in _FRAMES]
    for request_id, rows in pressured.rows.items():
        for position, observations in rows.items():
            expected_fields, expected_embedding = reference.rows[request_id][position][0]
            for fields, embedding in observations:
                assert _live(fields) == _live(expected_fields), (request_id, position)
                assert torch.equal(embedding, expected_embedding), (request_id, position)
    assert pressured.free_blocks == pressured.idle_free_blocks


def test_abort_of_a_preempted_pair_frees_both_branches_and_leaves_the_others_intact() -> None:
    """Abort the public id of a pair in the step that preempted it: nothing is left behind, survivors are unharmed."""
    reference = _run_pairs(_AMPLE_BLOCKS)
    engine = _Engine(_PRESSURE_BLOCKS)
    for logical in ("first", "second", "third"):
        engine.add(logical)
    aborted: list[str] = []

    def abort_preempted(step: Any) -> None:
        if step.preempted_req_ids and not aborted:
            victims = {engine.logical_of[rid] for rid in step.preempted_req_ids}
            whole = {rid for logical in victims for rid in engine.pairs[logical].physical_ids}
            assert set(step.preempted_req_ids) == whole, "a pair must be preempted as one unit"
            victim = sorted(victims)[0]
            pair = engine.pairs[victim]
            for rid in pair.physical_ids:
                assert engine.scheduler.requests[rid].status == RequestStatus.PREEMPTED
            engine.scheduler.finish_requests(victim, RequestStatus.FINISHED_ABORTED)
            aborted.append(victim)
            assert not any(rid in engine.scheduler.requests for rid in pair.physical_ids)
            assert victim not in engine.scheduler.cfg_pairs
            queued = {r.request_id for r in engine.scheduler.waiting}
            assert not queued & set(pair.physical_ids)

    engine.run(after_schedule=abort_preempted)

    (victim,) = aborted
    assert not engine.scheduler.has_unfinished_requests()
    assert engine.free_blocks == engine.idle_free_blocks, "the aborted pair leaked blocks"
    pair = engine.pairs[victim]
    assert set(pair.physical_ids) <= engine.finished_ids_sent_to_worker, "the worker must drop both branches"
    for logical in ("first", "second", "third"):
        sent = engine.sent(logical)
        if logical == victim:
            assert sent == reference.sent(logical)[: len(sent)], "frames duplicated or out of order"
            assert len(sent) < _MAX_TOKENS, "the aborted pair must not run to completion"
        else:
            assert sent == reference.sent(logical)


# ---------------------------------------------------------------- helpers


def _run_pairs(num_blocks: int, *, plain: bool = False) -> _Engine:
    """Run three pairs (and optionally a plain request between them) to completion.

    Args:
        num_blocks: Pool size.
        plain: Whether a plain request arrives between the second and the third pair.

    Returns:
        The finished engine.
    """
    engine = _Engine(num_blocks)
    engine.add("first")
    engine.add("second")
    if plain:
        engine.add("plain", guided=False)
    engine.add("third")
    engine.run()
    return engine


@dataclass
class _Span:
    """One scheduled span of one physical request."""

    request_id: str
    position: int
    count: int
    row: int = 0


class _Engine:
    """Real CFG scheduler, model rows and sender driven like the synchronous engine."""

    def __init__(self, num_blocks: int) -> None:
        self.scheduler = self._build_scheduler(num_blocks)
        self.adapter = _adapter()
        # vLLM-Omni 0.32 reads it on a session update; Stage 0 receives no chunks.
        self.adapter.receives_chunks = False
        self.scheduler.chunk_transfer_adapter = CFGPairingTransferFilter(self.adapter)
        self.model = _model()
        self.model.arch.cfg_capability = {"version": 1}
        self.model.cfg_context_embedding = torch.full((1, 4), 0.5)
        self.pairs: dict[str, CFGPair] = {}
        self.logical_of: dict[str, str] = {}
        self.label: dict[str, str] = {}
        self.infos: dict[str, dict[str, Any]] = {}
        self.rows: dict[str, dict[int, list[tuple[Any, torch.Tensor]]]] = {}
        self.forced: dict[str, list[tuple[int, torch.Tensor]]] = {}
        self.sampled: dict[str, dict[int, torch.Tensor]] = {}
        self.preempted: set[str] = set()
        self.resumed: set[str] = set()
        self.finished_ids_sent_to_worker: set[str] = set()
        self.idle_free_blocks = self.free_blocks

    def _build_scheduler(self, num_blocks: int) -> Any:
        """Build the scheduler under test.

        Args:
            num_blocks: Size of the cache block pool.

        Returns:
            The synchronous mixed CFG scheduler.
        """
        return _mixed_scheduler(max_num_seqs=8, num_blocks=num_blocks)

    @property
    def free_blocks(self) -> int:
        """Free blocks of the shared pool."""
        return self.scheduler.kv_cache_manager.block_pool.get_num_free_blocks()

    def add(self, logical: str, *, guided: bool = True) -> None:
        """Add a guided pair or a plain request and create the model-side state of its branches.

        Args:
            logical: Public request identity.
            guided: Whether the request is a CFG pair.
        """
        request = _guided(logical) if guided else _plain(logical)
        # The request caches its limit at construction; the pair's private branch is built from the parameters.
        request.sampling_params.max_tokens = request.max_tokens = _MAX_TOKENS
        self.scheduler.add_request(request)
        if guided:
            pair = self.scheduler.cfg_pairs[logical]
            self.pairs[logical] = pair
            for rid in pair.physical_ids:
                self.infos[rid] = _request(use_cfg=True, cfg_scale=2.5, **pair.metadata(rid))
        else:
            self.infos[logical] = _request()
        for rid in self.pairs[logical].physical_ids if guided else (logical,):
            self.logical_of[rid] = logical
            # Private identities are random per run: records are keyed by role so runs can be compared.
            self.label[rid] = f"{logical}#uncond" if is_cfg_hidden_id(rid) else logical
            self.rows[self.label[rid]], self.forced[self.label[rid]], self.sampled[self.label[rid]] = {}, [], {}

    def run(self, after_schedule: Any = None, limit: int = 120) -> None:
        """Step until every request has finished.

        Args:
            after_schedule: Called with each schedule output, before the model executes it.
            limit: Step bound.
        """
        for _ in range(limit):
            if not self.scheduler.has_unfinished_requests():
                return
            self.step(after_schedule)
        raise AssertionError("the scenario did not finish")

    def step(self, after_schedule: Any = None) -> None:
        """Schedule one step, execute it and deliver its output.

        Args:
            after_schedule: Called with the schedule output before the model executes it.
        """
        scheduler = self.scheduler
        step = scheduler.schedule()
        self.preempted |= {self.logical_of[rid] for rid in step.preempted_req_ids or ()}
        self.resumed |= {self.logical_of[rid] for rid in step.scheduled_cached_reqs.resumed_req_ids}
        self.finished_ids_sent_to_worker |= set(step.finished_req_ids)
        if after_schedule is not None:
            after_schedule(step)
        if not step.num_scheduled_tokens or not scheduler._cfg_step_pending:
            return
        output = self._execute(step)
        scheduler.update_from_output(step, output)

    def sent(self, logical: str) -> list[str]:
        """Frames enqueued for Stage 1 for a public request, in enqueue order."""
        return [
            task["multimodal_output"]["frame"]
            for task in self.adapter._pending_save_reqs
            if task["request"].request_id == logical and task.get("multimodal_output")
        ]

    def _execute(self, step: Any) -> ModelRunnerOutput:
        """Run the model on every scheduled span and build the output the worker would return.

        Args:
            step: Schedule output.

        Returns:
            The runner output, with physical rows in reverse order to catch positional pairing assumptions.
        """
        spans = self._spans(step)
        self.model.begin_preprocess_step(ROWS)
        for span in spans:
            info = self.infos[span.request_id]
            ids = torch.zeros(ROWS, dtype=torch.long)[span.row : span.row + span.count]
            call = dict(
                info,
                _omni_num_computed_tokens=span.position,
                _omni_prompt_len=PROMPT,
                _omni_is_prefill=span.position < PROMPT,
            )
            _, _, update = self.model.preprocess(ids, None, start=span.row, **call)
            _merge(info, update)
        by_id = {span.request_id: span for span in spans}
        pairs = [pair for pair in self.pairs.values() if pair.conditional_id in by_id]
        layout = CFGPairingLayout(
            tuple(pair.conditional_id for pair in pairs),
            tuple(_rows(by_id[pair.conditional_id]) for pair in pairs),
            tuple(_rows(by_id[pair.unconditional_id]) for pair in pairs),
        )
        self.model._share_conditional_inputs(ROWS, torch.device("cpu"), None, layout)
        for span in spans:
            self._observe(span)
        ids = [span.request_id for span in reversed(spans)]
        output = ModelRunnerOutput(
            req_ids=ids, req_id_to_index={rid: i for i, rid in enumerate(ids)}, sampled_token_ids=[[0] for _ in ids]
        )
        output.inter_stage_outputs = [
            {"frame": f"{self.logical_of[rid]}@{by_id[rid].position + by_id[rid].count - 1}"} for rid in ids
        ]
        return output

    def _spans(self, step: Any) -> list[_Span]:
        """List the scheduled spans, a pair's branches adjacent, and assign each its batch rows.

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
            assert found[rid] + count == request.num_tokens, "chunked recompute is outside this scenario"
            spans.append(_Span(rid, found[rid], count, row))
            row += count
        assert row <= ROWS, "the scenario needs more batch rows than the model fixture has"
        return spans

    def _observe(self, span: _Span) -> None:
        """Record the decode rows of a span, then store the sampled feedback like postprocess would.

        Args:
            span: Executed span.
        """
        model, info = self.model, self.infos[span.request_id]
        for offset in range(span.count):
            absolute, row = span.position + offset, span.row + offset
            if absolute >= PROMPT:
                observation = (_fields(model, row), _embedding(model, row))
                self.rows[self.label[span.request_id]].setdefault(absolute, []).append(observation)
                if bool(model._dec_forced[row]):
                    self.forced[self.label[span.request_id]].append((absolute, model._dec_forced_codes[row].clone()))
        last = span.position + span.count - 1
        if last < PROMPT:
            _merge(
                info,
                dict(last_audio_codes=torch.full((1, 2), NO_AUDIO_FRAME), last_phoneme_token=torch.tensor([[1, 2]])),
            )
        else:
            row = span.row + span.count - 1
            frame = _feedback(info, model, row, step=last - PROMPT)
            self.sampled[self.label[span.request_id]][last] = frame
            if is_cfg_hidden_id(span.request_id):
                # The private branch samples its own, different codes; the model must still feed it the public ones.
                _merge(info, dict(last_audio_codes=torch.full((1, 2), _PRIVATE_CODE)))


def _rows(span: _Span) -> tuple[int, ...]:
    """Return the batch rows of a span."""
    return tuple(range(span.row, span.row + span.count))
