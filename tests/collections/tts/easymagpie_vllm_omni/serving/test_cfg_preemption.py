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
"""Synchronous CFG scheduling with stock admission and whole-unit preemption.

The V2 service must schedule like the legacy v1 service, which runs stock vLLM: admission by current need,
per-step growth, and, when a block is missing, preemption of the newest request followed by recompute. A CFG pair is
one logical unit of two physical histories, so the same rules apply to the unit: both branches are admitted, grown,
preempted and resumed together. Non-CFG requests are single-branch units and must be indistinguishable from stock.
"""
from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any

import pytest
from easymagpie_vllm_omni.cfg_pairing import CFGPairingError, is_cfg_hidden_id
from test_cfg_concurrency import _batch_output, _guided, _mixed_scheduler, _plain
from vllm.v1.request import RequestStatus

# Block size 4: a 3-token prompt holds 1 attention + 1 Mamba block per branch (4 per pair) and grows to a second
# attention block at the 5th token (6 per pair). Requests stop by length after 4 generated tokens.
_PAIR_PROMPT_BLOCKS = 4


def test_units_are_admitted_by_prompt_need_not_by_full_history() -> None:
    """Two pairs whose full histories do not fit together are both admitted: only the prompt is needed now."""
    scheduler = _mixed_scheduler(max_num_seqs=4, num_blocks=10)
    scheduler.add_request(_guided("first"))
    scheduler.add_request(_guided("second"))

    step = scheduler.schedule()

    assert len(step.num_scheduled_tokens) == 4
    assert not step.preempted_req_ids
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 9 - 2 * _PAIR_PROMPT_BLOCKS


def test_cache_pressure_preempts_the_newest_pair_whole_and_recomputes_it() -> None:
    """The older pair grows, the newest pair is preempted as one unit, queued first, and recomputed in one step."""
    scheduler = _mixed_scheduler(max_num_seqs=6, num_blocks=10)
    scheduler.add_request(_guided("first"))
    scheduler.add_request(_guided("second"))
    scheduler.add_request(_guided("third"))
    first, second = scheduler.cfg_pairs["first"], scheduler.cfg_pairs["second"]

    seen = []
    for _ in range(40):
        step = scheduler.schedule()
        seen.append(step)
        if step.preempted_req_ids:
            break
        scheduler.update_from_output(step, _batch_output(step))
    else:
        raise AssertionError("the scenario never preempted")

    assert set(step.preempted_req_ids) == set(second.physical_ids), "the newest admitted pair is the victim"
    assert not set(step.num_scheduled_tokens) & set(second.physical_ids)
    assert set(step.num_scheduled_tokens) == set(first.physical_ids), "the older pair keeps progressing"
    assert "third" not in {r.request_id for r in scheduler.running}, "nothing is admitted in a preempting step"
    queue = [r.request_id for r in scheduler.waiting]
    assert queue[:2] == list(second.physical_ids), "the victim pair queues first, as one unit"
    for rid in second.physical_ids:
        request = scheduler.requests[rid]
        assert request.status == RequestStatus.PREEMPTED and request.num_computed_tokens == 0
        assert request.num_preemptions == 1
    scheduler.update_from_output(step, _batch_output(step))

    resumed_at = None
    for index in range(40):
        step = scheduler.schedule()
        resumed = set(step.scheduled_cached_reqs.resumed_req_ids)
        if resumed:
            resumed_at = step
            break
        scheduler.update_from_output(step, _batch_output(step))
        if not scheduler.requests:
            break
    assert resumed_at is not None
    assert resumed == set(second.physical_ids), "both branches resume in the same step"
    generated = {scheduler.requests[rid].num_tokens for rid in second.physical_ids}
    assert len(generated) == 1
    assert {resumed_at.num_scheduled_tokens[rid] for rid in second.physical_ids} == generated
    assert set(resumed_at.scheduled_cached_reqs.num_computed_tokens) == {0}


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("num_blocks", [9, 10, 12, 16, 64])
def test_random_mixed_workloads_never_split_a_pair_and_always_finish(seed: int, num_blocks: int) -> None:
    """Random CFG and plain arrivals over pools from tight to ample: pairs move together, all requests complete.

    Args:
        seed: Workload seed.
        num_blocks: Pool size; the smallest pools preempt, the largest do not.
    """
    result = _run_workload(seed, num_blocks)

    assert result.finished == result.arrivals
    assert result.free_after == result.free_before, "no block is leaked"


def test_random_workloads_exercise_pair_and_plain_preemption() -> None:
    """Guard the coverage of the random scenarios: pressure must preempt pairs and plain requests and resume them."""
    results = [_run_workload(seed, num_blocks) for seed in range(12) for num_blocks in (9, 10, 12)]

    assert sum(bool(r.preempted_pairs) for r in results) >= 8
    assert sum(bool(r.preempted_plain) for r in results) >= 8
    assert all(r.preempted == r.resumed for r in results)


def test_plain_requests_schedule_exactly_like_stock_vllm() -> None:
    """Non-CFG units inside the CFG scheduler are stock: every step's decisions equal the stock scheduler's."""
    from vllm.v1.core.sched.scheduler import Scheduler

    compared = 0
    for seed in range(10):
        for num_blocks in (8, 9, 10, 12, 20):
            arrivals = _arrivals(seed, cfg_share=0.0)
            stock = _stock_scheduler(Scheduler, num_blocks)
            ours = _mixed_scheduler(max_num_seqs=4, num_blocks=num_blocks)
            for step_index in range(120):
                for arrival in arrivals:
                    if arrival["step"] == step_index:
                        stock.add_request(_stock_plain(arrival["id"]))
                        ours.add_request(_plain(arrival["id"]))
                if not stock.has_unfinished_requests() and step_index > max(a["step"] for a in arrivals):
                    break
                stock_step, our_step = stock.schedule(), ours.schedule()
                assert _summary(stock, stock_step) == _summary(ours, our_step), (seed, num_blocks, step_index)
                stock.update_from_output(stock_step, _batch_output(stock_step))
                ours.update_from_output(our_step, _batch_output(our_step))
                compared += bool(stock_step.preempted_req_ids)
            assert not ours.has_unfinished_requests()
    assert compared > 0, "the stock comparison must include preemption"


def test_abort_of_a_preempted_pair_frees_it_from_either_branch() -> None:
    """Aborting one branch of a preempted pair removes both and leaves the other pair running."""
    scheduler = _mixed_scheduler(max_num_seqs=4, num_blocks=10)
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    scheduler.add_request(_guided("first"))
    scheduler.add_request(_guided("second"))
    second = scheduler.cfg_pairs["second"]
    step = _step_until_preemption(scheduler)

    assert set(step.preempted_req_ids) == set(second.physical_ids)
    scheduler.update_from_output(step, _batch_output(step))
    scheduler.finish_requests(second.unconditional_id, RequestStatus.FINISHED_ABORTED)

    assert set(scheduler.requests) == set(scheduler.cfg_pairs["first"].physical_ids)
    assert "second" not in scheduler.cfg_pairs and not scheduler.waiting
    while scheduler.requests:
        step = scheduler.schedule()
        assert not step.preempted_req_ids
        scheduler.update_from_output(step, _batch_output(step))
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free


def test_stock_preemption_still_fails_loudly_if_the_pre_pass_mispredicts(monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole-unit pre-pass is the only preemption path: a stock preemption could split a pair and is rejected.

    Args:
        monkeypatch: Fixture hiding the growth from the pre-pass.
    """
    scheduler = _mixed_scheduler(max_num_seqs=4, num_blocks=10)
    scheduler.add_request(_guided("first"))
    scheduler.add_request(_guided("second"))
    monkeypatch.setattr(type(scheduler), "_growth_blocks", lambda self, request: 0)

    with pytest.raises(CFGPairingError, match="pre-pass"):
        for _ in range(40):
            step = scheduler.schedule()
            scheduler.update_from_output(step, _batch_output(step))
    assert not scheduler.requests, "a rejected step cleans every history"


def test_recompute_that_could_never_fit_the_token_budget_is_rejected_loudly() -> None:
    """A victim whose prompt plus generated tokens exceed the step budget could never be resumed: fail, do not stall."""
    scheduler = _mixed_scheduler(max_num_seqs=4, num_blocks=10, token_budget=8)
    scheduler.add_request(_guided("first"))
    scheduler.add_request(_guided("second"))
    for _ in range(2):
        step = scheduler.schedule()
        scheduler.update_from_output(step, _batch_output(step))
    assert len(scheduler.running) == 4
    scheduler.max_num_scheduled_tokens = 7

    with pytest.raises(CFGPairingError, match="token budget"):
        for _ in range(40):
            step = scheduler.schedule()
            scheduler.update_from_output(step, _batch_output(step))


def test_a_pair_that_alone_exceeds_the_pool_is_rejected_at_admission() -> None:
    """Preemption cannot help a unit larger than the whole pool, so it is refused up front instead of livelocking."""
    scheduler = _mixed_scheduler(max_num_seqs=4, num_blocks=7)

    with pytest.raises(ValueError, match="exceed the total cache capacity"):
        scheduler.add_request(_guided("huge"))
    assert not scheduler.requests and not scheduler.cfg_pairs


# ---------------------------------------------------------------- helpers


class _Result(SimpleNamespace):
    """What one random workload did."""


def _step_until_preemption(scheduler: Any) -> Any:
    """Schedule and feed outputs until a step preempts, and return that step.

    Args:
        scheduler: CFG scheduler under test.

    Returns:
        The preempting step, whose output has not been delivered.
    """
    for _ in range(40):
        step = scheduler.schedule()
        if step.preempted_req_ids:
            return step
        scheduler.update_from_output(step, _batch_output(step))
    raise AssertionError("the scenario never preempted")


def _arrivals(seed: int, cfg_share: float = 0.5) -> list[dict[str, Any]]:
    """Build a seeded workload of 3 to 6 requests, some guided.

    Args:
        seed: Workload seed.
        cfg_share: Probability of a request being guided.

    Returns:
        Arrival step, identity and whether the request is guided.
    """
    rng = random.Random(seed)
    return [
        {"step": rng.randint(0, 6), "id": f"r{index}", "cfg": rng.random() < cfg_share}
        for index in range(rng.randint(3, 6))
    ]


def _run_workload(seed: int, num_blocks: int) -> _Result:
    """Run a random mixed workload to completion, checking pair atomicity at every step.

    Args:
        seed: Workload seed.
        num_blocks: Pool size.

    Returns:
        Finished and preempted requests with the free-block counts before and after.
    """
    scheduler = _mixed_scheduler(max_num_seqs=4, num_blocks=num_blocks)
    arrivals = _arrivals(seed)
    result = _Result(
        arrivals={a["id"] for a in arrivals},
        finished=set(),
        preempted=set(),
        resumed=set(),
        preempted_pairs=set(),
        preempted_plain=set(),
        free_before=scheduler.kv_cache_manager.block_pool.get_num_free_blocks(),
    )
    for index in range(200):
        for arrival in arrivals:
            if arrival["step"] == index:
                scheduler.add_request(_guided(arrival["id"]) if arrival["cfg"] else _plain(arrival["id"]))
        if not scheduler.has_unfinished_requests() and index > max(a["step"] for a in arrivals):
            break
        step = scheduler.schedule()
        for pair in scheduler.cfg_pairs.values():
            for ids in (step.num_scheduled_tokens, step.preempted_req_ids, step.scheduled_cached_reqs.resumed_req_ids):
                assert len(set(ids) & set(pair.physical_ids)) in (0, 2), f"step {index}: pair split"
        if step.preempted_req_ids:
            assert (
                not step.scheduled_new_reqs and not step.scheduled_cached_reqs.resumed_req_ids
            ), f"step {index}: a step that preempted admitted or resumed a unit"
        for rid in step.preempted_req_ids:
            public = rid.split(":")[-1] if is_cfg_hidden_id(rid) else rid
            result.preempted.add(rid)
            (result.preempted_pairs if public != rid or rid in scheduler.cfg_pairs else result.preempted_plain).add(
                rid
            )
        result.resumed |= set(step.scheduled_cached_reqs.resumed_req_ids)
        before = set(scheduler.requests)
        scheduler.update_from_output(step, _batch_output(step))
        result.finished |= {rid for rid in before - set(scheduler.requests) if not is_cfg_hidden_id(rid)}
    else:
        raise AssertionError("the workload did not finish")
    result.free_after = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    return result


def _summary(scheduler: Any, step: Any) -> dict[str, Any]:
    """Everything one scheduling step decides, in a comparable form.

    Args:
        scheduler: Scheduler that produced the step.
        step: Its scheduler output.

    Returns:
        The step's decisions and the queues and pool after it.
    """
    cached = step.scheduled_cached_reqs
    return {
        # Block identities are an allocator detail (admission allocates before growth here); the counts are the policy.
        "new": [(r.req_id, r.num_computed_tokens, [len(g) for g in r.block_ids]) for r in step.scheduled_new_reqs],
        "cached": list(cached.req_ids),
        "resumed": sorted(cached.resumed_req_ids),
        "cached_computed": list(cached.num_computed_tokens),
        "cached_new_blocks": [None if b is None else [len(g) for g in b] for b in cached.new_block_ids],
        "tokens": dict(step.num_scheduled_tokens),
        "preempted": sorted(step.preempted_req_ids or ()),
        "finished": sorted(step.finished_req_ids),
        "free_blocks": scheduler.kv_cache_manager.block_pool.get_num_free_blocks(),
        "running": [r.request_id for r in scheduler.running],
        "waiting": [r.request_id for r in scheduler.waiting],
    }


def _stock_scheduler(cls: type, num_blocks: int) -> Any:
    """Build the stock scheduler over the same hybrid cache as the CFG test scheduler.

    Args:
        cls: Stock scheduler class.
        num_blocks: Pool size.

    Returns:
        The stock scheduler.
    """
    import torch
    from test_cfg_scheduler import _config
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec

    config = _config(num_blocks)
    config.scheduler_config.max_num_seqs = 4
    config.scheduler_config.max_num_batched_tokens = 128
    attention = FullAttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32)
    mamba = MambaSpec(block_size=4, shapes=((8,),), dtypes=(torch.float32,), mamba_cache_mode="none")
    caches = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["backbone.attn", "predictor.attn"], attention),
            KVCacheGroupSpec(["backbone.mamba"], mamba),
        ],
    )
    return cls(
        vllm_config=config,
        kv_cache_config=caches,
        structured_output_manager=SimpleNamespace(accept_tokens=lambda request, new_token_ids: True),
        block_size=4,
        mm_registry=SimpleNamespace(supports_multimodal_inputs=lambda model: False),
    )


def _stock_plain(request_id: str) -> Any:
    """Build the stock request matching ``_plain``.

    Args:
        request_id: Request identity.

    Returns:
        A stock request with the same prompt and limits.
    """
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    return Request(
        request_id=request_id,
        prompt_token_ids=[0, 0, 0],
        sampling_params=SamplingParams(max_tokens=4, stop_token_ids=[1], temperature=0, detokenize=False),
        pooling_params=None,
    )
