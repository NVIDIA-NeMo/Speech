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
"""Differential tests: the EasyMagpie schedulers grow and preempt exactly like stock vLLM.

The legacy EasyMagpie v1 service runs stock vLLM and has no scheduler logic of its own. The V2 non-CFG scheduler must
behave the same: admission by current need, per-step growth, and the stock reaction to KV pressure (the newest request
is preempted and later recomputed). Each scenario drives the stock ``AsyncScheduler`` and ``EasyMagpieARAsyncScheduler``
with the same hybrid KV cache, the same scripted arrivals and the same model outputs, with one step in flight as vLLM's
async engine does, and compares every step.

The CFG schedulers decide preemption in a whole-unit pre-pass before stock runs. Its growth prediction and its release
of stale blocks must equal what stock's running loop then does, including for requests with a step in flight.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from easymagpie_vllm_omni.scheduler import EasyMagpieARAsyncScheduler
from test_cfg_async_preemption import _drive
from test_cfg_async_scheduler import async_scheduler
from test_cfg_preemption import _arrivals
from test_cfg_scheduler import _config
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.request import OmniRequest

_BLOCK_SIZE = 4


@dataclass(frozen=True)
class _Arrival:
    """One scripted request."""

    step: int
    request_id: str
    prompt_tokens: int
    max_tokens: int


def test_scripted_pressure_matches_stock_step_by_step() -> None:
    """Two long requests overrun a small pool: the newest is preempted, recomputed and both complete, as in stock."""
    arrivals = [_Arrival(0, "first", 3, 12), _Arrival(0, "second", 3, 12)]

    trace = _assert_same_as_stock(arrivals, num_blocks=12)

    assert trace.preempted, "the scenario must exercise preemption"
    assert trace.resumed, "the preempted request must be recomputed"
    assert trace.finished == {"first", "second"}


@pytest.mark.parametrize("num_blocks", [8, 9, 10, 12, 20, 64])
@pytest.mark.parametrize("seed", range(8))
def test_random_workloads_match_stock_step_by_step(seed: int, num_blocks: int) -> None:
    """Random arrivals, lengths and pool sizes: every scheduling decision equals stock's.

    Pools of 8 to 12 blocks preempt; 20 and 64 blocks have no pressure. Smaller pools cannot finish even under stock.
    """
    arrivals = _random_arrivals(seed)

    trace = _assert_same_as_stock(arrivals, num_blocks=num_blocks)

    assert trace.finished == {arrival.request_id for arrival in arrivals}


def test_random_workloads_exercise_preemption_and_resume() -> None:
    """Guard the coverage of the random scenarios: pressure must actually preempt and resume."""
    traces = [
        _assert_same_as_stock(_random_arrivals(seed), num_blocks=num_blocks)
        for seed in range(8)
        for num_blocks in (8, 9, 10)
    ]

    assert sum(bool(trace.preempted) for trace in traces) >= 20
    assert sum(bool(trace.resumed) for trace in traces) >= 20


def test_harness_detects_a_different_scheduling_policy() -> None:
    """The comparison is sensitive: a scheduler with another slot limit diverges from stock."""
    arrivals = [_Arrival(0, "first", 3, 12), _Arrival(0, "second", 3, 12), _Arrival(0, "third", 3, 12)]

    with pytest.raises(AssertionError, match="step"):
        _assert_same_as_stock(arrivals, num_blocks=64, ours_max_num_seqs=2, stock_max_num_seqs=4)


@pytest.mark.parametrize("num_blocks", [9, 10, 12, 16])
@pytest.mark.parametrize("seed", range(8))
def test_async_cfg_pre_pass_predicts_stock_growth_with_a_step_in_flight(
    monkeypatch: pytest.MonkeyPatch, seed: int, num_blocks: int
) -> None:
    """The async CFG pre-pass predicts, for every running request, the blocks stock then allocates.

    Mixed CFG and plain arrivals run under the native two-deep queue, so most running requests have a step in flight.
    Stock frees stale blocks only up to the processed position (computed minus in-flight tokens); the pre-pass must
    release on the same basis, or it frees blocks an in-flight step still reads.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
        seed: Workload seed.
        num_blocks: Pool size; the smaller pools preempt.
    """
    scheduler = async_scheduler(monkeypatch, max_num_seqs=4, num_blocks=num_blocks)
    probe = _GrowthProbe(scheduler)

    _drive(scheduler, arrivals=_arrivals(seed))

    assert probe.compared, "stock grew no running request"
    assert probe.mismatches == [], "the pre-pass prediction differs from stock"


def test_async_cfg_pre_pass_parity_covers_steps_in_flight_and_preemption(monkeypatch: pytest.MonkeyPatch) -> None:
    """Coverage guard of the pre-pass parity: requests grow with a step in flight, and the pre-pass preempts.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
    """
    probes = []
    for seed in range(8):
        for num_blocks in (9, 10, 12):
            scheduler = async_scheduler(monkeypatch, max_num_seqs=4, num_blocks=num_blocks)
            probes.append(_GrowthProbe(scheduler))
            _drive(scheduler, arrivals=_arrivals(seed))

    assert sum(probe.in_flight_releases for probe in probes) >= 50
    assert sum(probe.preempted for probe in probes) >= 8


@dataclass
class _Trace:
    """What happened in one scenario."""

    preempted: set[str]
    resumed: set[str]
    finished: set[str]


def _random_arrivals(seed: int) -> list[_Arrival]:
    """Build a seeded scripted workload of 3 to 6 requests.

    Prompts have at least two tokens: a fresh request whose whole prompt is the single placeholder token ``[0]`` is a
    stream leftover that the scheduler drops on purpose (``is_late_stream_input``), whereas a real synthesis request
    always carries speaker and context rows.
    """
    rng = random.Random(seed)
    return [
        _Arrival(
            step=rng.randint(0, 6),
            request_id=f"r{index}",
            prompt_tokens=rng.randint(2, 6),
            max_tokens=rng.randint(2, 14),
        )
        for index in range(rng.randint(3, 6))
    ]


def _assert_same_as_stock(
    arrivals: list[_Arrival], num_blocks: int, ours_max_num_seqs: int = 4, stock_max_num_seqs: int = 4
) -> _Trace:
    """Run both schedulers on the same script and compare every step.

    Args:
        arrivals: Scripted requests.
        num_blocks: KV pool size shared by both schedulers.
        ours_max_num_seqs: Sequence slots of the EasyMagpie scheduler.
        stock_max_num_seqs: Sequence slots of the stock scheduler.

    Returns:
        What the stock scheduler did, for coverage assertions.
    """
    stock = _scheduler(AsyncScheduler, num_blocks, stock_max_num_seqs)
    ours = _scheduler(EasyMagpieARAsyncScheduler, num_blocks, ours_max_num_seqs)
    in_flight: dict[str, Any] = {}
    trace = _Trace(set(), set(), set())
    finished_by: dict[str, set[str]] = {"stock": set(), "ours": set()}

    for step in range(120):
        for arrival in arrivals:
            if arrival.step == step:
                stock.add_request(_stock_request(arrival))
                ours.add_request(_omni_request(arrival))
        if not stock.has_unfinished_requests() and not ours.has_unfinished_requests() and not in_flight:
            if step > max(arrival.step for arrival in arrivals):
                break
        stock_step = stock.schedule()
        our_step = ours.schedule()
        assert _summary(stock, stock_step) == _summary(ours, our_step), f"step {step}: schedule differs"
        trace.preempted |= set(stock_step.preempted_req_ids or ())
        trace.resumed |= set(stock_step.scheduled_cached_reqs.resumed_req_ids)

        if in_flight:
            stock.update_from_output(in_flight["stock"], _output_for(in_flight["stock"]))
            ours.update_from_output(in_flight["ours"], _output_for(in_flight["ours"]))
            assert _state(stock) == _state(ours), f"step {step}: state after output differs"
            for name, sched in (("stock", stock), ("ours", ours)):
                finished_by[name] |= {rid for rid in _all_ids(arrivals) if rid not in sched.requests}
        in_flight = {"stock": stock_step, "ours": our_step} if stock_step.num_scheduled_tokens else {}
    if in_flight:
        stock.update_from_output(in_flight["stock"], _output_for(in_flight["stock"]))
        ours.update_from_output(in_flight["ours"], _output_for(in_flight["ours"]))
        for name, sched in (("stock", stock), ("ours", ours)):
            finished_by[name] |= {rid for rid in _all_ids(arrivals) if rid not in sched.requests}

    assert not stock.has_unfinished_requests(), "the scenario did not complete under stock"
    assert finished_by["stock"] == finished_by["ours"]
    trace.finished = finished_by["stock"]
    return trace


def _all_ids(arrivals: list[_Arrival]) -> set[str]:
    return {arrival.request_id for arrival in arrivals}


def _summary(scheduler: Any, step: Any) -> dict[str, Any]:
    """Everything one scheduling step decides, in a comparable form."""
    cached = step.scheduled_cached_reqs
    return {
        "new": [(req.req_id, req.num_computed_tokens, req.block_ids) for req in step.scheduled_new_reqs],
        "cached": list(cached.req_ids),
        "resumed": sorted(cached.resumed_req_ids),
        "cached_computed": list(cached.num_computed_tokens),
        "cached_new_blocks": [blocks for blocks in cached.new_block_ids],
        "tokens": dict(step.num_scheduled_tokens),
        "total_tokens": step.total_num_scheduled_tokens,
        "preempted": sorted(step.preempted_req_ids or ()),
        "finished": sorted(step.finished_req_ids),
        "free_blocks": scheduler.kv_cache_manager.block_pool.get_num_free_blocks(),
        "running": [request.request_id for request in scheduler.running],
        "waiting": [request.request_id for request in scheduler.waiting],
    }


def _state(scheduler: Any) -> dict[str, tuple[Any, ...]]:
    """Per-request accounting after a step's output is consumed."""
    return {
        request_id: (
            request.status.name,
            request.num_computed_tokens,
            request.num_output_placeholders,
            request.num_output_tokens,
            request.num_preemptions,
        )
        for request_id, request in sorted(scheduler.requests.items())
    }


def _output_for(step: Any) -> ModelRunnerOutput:
    """One sampled token for each scheduled request."""
    ids = list(step.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=ids, req_id_to_index={rid: i for i, rid in enumerate(ids)}, sampled_token_ids=[[0] for _ in ids]
    )


def _scheduler(cls: type, num_blocks: int, max_num_seqs: int) -> Any:
    """Build a scheduler over a small hybrid (attention + Mamba) cache."""
    config = _config(num_blocks)
    config.scheduler_config.max_num_seqs = max_num_seqs
    config.scheduler_config.async_scheduling = True
    attention = FullAttentionSpec(block_size=_BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32)
    mamba = MambaSpec(block_size=_BLOCK_SIZE, shapes=((8,),), dtypes=(torch.float32,), mamba_cache_mode="none")
    caches = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["backbone.attn"], attention), KVCacheGroupSpec(["backbone.mamba"], mamba)],
    )
    return cls(
        vllm_config=config,
        kv_cache_config=caches,
        structured_output_manager=SimpleNamespace(accept_tokens=lambda request, new_token_ids: True),
        block_size=_BLOCK_SIZE,
        mm_registry=SimpleNamespace(supports_multimodal_inputs=lambda model: False),
    )


def _stock_request(arrival: _Arrival) -> Request:
    """Build the stock request of an arrival."""
    return Request(
        request_id=arrival.request_id,
        prompt_token_ids=[0] * arrival.prompt_tokens,
        sampling_params=SamplingParams(max_tokens=arrival.max_tokens, temperature=0, detokenize=False),
        pooling_params=None,
    )


def _omni_request(arrival: _Arrival) -> OmniRequest:
    """Build the EasyMagpie request of an arrival."""
    return OmniRequest(
        request_id=arrival.request_id,
        external_req_id=arrival.request_id,
        prompt_token_ids=[0] * arrival.prompt_tokens,
        sampling_params=SamplingParams(max_tokens=arrival.max_tokens, temperature=0, detokenize=False),
        pooling_params=None,
        additional_information=serialize_additional_information({"speaker_id": "eng", "text_tokens": [2, 3]}),
    )


class _GrowthProbe:
    """Record the pre-pass prediction and stock's allocation for each running request, per schedule.

    Attributes:
        compared: Running-request allocations by stock checked against a prediction.
        in_flight_releases: Stock releases of a request with a step in flight.
        preempted: Units preempted by the pre-pass.
        mismatches: ``(request, kind, pre-pass, stock)`` for every difference.
    """

    def __init__(self, scheduler: Any) -> None:
        self.compared = 0
        self.in_flight_releases = 0
        self.preempted = 0
        self.mismatches: list[tuple[str, str, int, int]] = []
        self._predicted: dict[str, int] = {}
        self._released: dict[str, int] = {}
        manager = scheduler.kv_cache_manager
        coordinator = manager.coordinator
        growth_blocks = scheduler._growth_blocks
        preempt_units = scheduler._preempt_units_for_growth
        remove_skipped_blocks = coordinator.remove_skipped_blocks
        allocate_slots = manager.allocate_slots
        update_after_schedule = scheduler._update_after_schedule

        def pre_pass() -> list[str]:
            self._predicted.clear()
            self._released.clear()
            preempted = preempt_units()
            self.preempted += bool(preempted)
            return preempted

        def predict(request: Any) -> int:
            blocks = growth_blocks(request)
            self._predicted[request.request_id] = blocks
            return blocks

        def release(request_id: str, processed: int, num_prompt_tokens: int | None = None) -> None:
            if not scheduler._cfg_stock_scheduling:
                self._released[request_id] = processed
            elif request_id in self._released and scheduler.requests[request_id].status == RequestStatus.RUNNING:
                self.in_flight_releases += bool(scheduler.requests[request_id].num_in_flight_tokens)
                if self._released[request_id] != processed:
                    self.mismatches.append((request_id, "release", self._released[request_id], processed))
            remove_skipped_blocks(request_id, processed, num_prompt_tokens=num_prompt_tokens)

        def allocate(request: Any, *args: Any, **kwargs: Any) -> Any:
            running = scheduler._cfg_stock_scheduling and request.status == RequestStatus.RUNNING
            before = manager.block_pool.get_num_free_blocks()
            blocks = allocate_slots(request, *args, **kwargs)
            if running and blocks is not None:
                self.compared += 1
                allocated = before - manager.block_pool.get_num_free_blocks()
                predicted = self._predicted.get(request.request_id)
                if predicted != allocated:
                    self.mismatches.append((request.request_id, "blocks", predicted, allocated))
            return blocks

        def check_skipped(output: Any) -> None:
            # Growth predicted for a running request that stock does not schedule would preempt for nothing.
            for request_id, predicted in self._predicted.items():
                request = scheduler.requests.get(request_id)
                if predicted and request is not None and request.status == RequestStatus.RUNNING:
                    if request_id not in output.num_scheduled_tokens:
                        self.mismatches.append((request_id, "skipped", predicted, 0))
            update_after_schedule(output)

        scheduler._preempt_units_for_growth = pre_pass
        scheduler._growth_blocks = predict
        coordinator.remove_skipped_blocks = release
        manager.allocate_slots = allocate
        scheduler._update_after_schedule = check_skipped
