# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of when the admission decode fence arms: fixed cold-prompt length, or any whole-prompt prefill."""
from collections import Counter
from types import SimpleNamespace

from easymagpie_vllm_omni.admission_fence import AdmissionDecodeFence
from vllm.v1.request import RequestStatus


def make_fence(cold_tokens):
    fence = object.__new__(AdmissionDecodeFence)  # skip __init__: it needs a real scheduler and stage id
    fence.cold_tokens = cold_tokens
    fence.remaining, fence.owners, fence.epoch_steps, fence.counts = 0, {}, 0, Counter()
    return fence


def prefill_step(prompt_len, *, computed_before=0, scheduled=None):
    owner = SimpleNamespace(
        status=RequestStatus.RUNNING, num_preemptions=0, num_computed_tokens=prompt_len, is_prefill_chunk=False
    )
    scheduler = SimpleNamespace(phase_admission_phase="prefill", requests={"r": owner})
    data = SimpleNamespace(req_id="r", num_computed_tokens=computed_before, prompt_token_ids=list(range(prompt_len)))
    output = SimpleNamespace(
        num_scheduled_tokens={"r": prompt_len if scheduled is None else scheduled}, scheduled_new_reqs=[data]
    )
    return scheduler, output


def test_cold_length_rules():
    assert make_fence(36)._cold_length(36) == 36
    assert make_fence(36)._cold_length(35) is None
    assert make_fence(0)._cold_length(1) == 1 and make_fence(0)._cold_length(73) == 73
    assert make_fence(0)._cold_length(0) is None and make_fence(0)._cold_length(None) is None


def test_fixed_length_fence_arms_only_for_its_length():
    for prompt_len, armed in ((36, True), (50, False)):
        fence = make_fence(36)
        fence.after_schedule(*prefill_step(prompt_len))
        assert bool(fence.remaining) is armed, prompt_len
        if armed:
            assert fence.remaining == fence.limit and list(fence.owners) == ["r"]


def test_any_length_fence_arms_for_every_whole_prompt_prefill():
    for prompt_len in (13, 36, 71, 73):
        fence = make_fence(0)
        fence.after_schedule(*prefill_step(prompt_len))
        assert fence.remaining == fence.limit, prompt_len


def test_partial_or_resumed_prefill_never_arms():
    for kwargs in ({"scheduled": 20}, {"computed_before": 8}):  # chunked prefill, or a request that already had tokens
        fence = make_fence(0)
        fence.after_schedule(*prefill_step(40, **kwargs))
        assert not fence.remaining and not fence.owners, kwargs
