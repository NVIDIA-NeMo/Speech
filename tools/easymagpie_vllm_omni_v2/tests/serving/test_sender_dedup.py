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
"""Stage-0 sender dedup across preemption: every Stage-1 frame is sent exactly once.

vLLM-Omni's ``save_async`` skips a callback while ``num_computed_tokens - placeholders`` is below what was already
sent. A preemption resets ``num_computed_tokens`` to zero, so the frame of a step that was in flight at preemption
time is dropped. The EasyMagpie sender must judge by the committed token count, which preemption does not reset.

The scenarios run the real ``EasyMagpieARAsyncScheduler`` (async) with the real ``OmniChunkTransferAdapter.save_async``;
only the background save thread is replaced by an inspectable queue.
"""
from __future__ import annotations

import threading
from collections import defaultdict, deque
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from easymagpie_vllm_omni.connector_lifecycle import install_committed_token_dedup
from easymagpie_vllm_omni.scheduler import EasyMagpieARAsyncScheduler
from test_cfg_scheduler import _config
from vllm.sampling_params import SamplingParams
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm_omni.core.sched.omni_ar_scheduler import OmniARAsyncScheduler
from vllm_omni.distributed.omni_connectors.transfer_adapter.chunk_transfer_adapter import OmniChunkTransferAdapter
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.request import OmniRequest

_REQUEST_IDS = ("first", "second")


def test_frame_of_step_in_flight_at_preemption_is_sent_once() -> None:
    """The frame produced by a step in flight when its request was preempted is still sent, once and in order."""
    run = _run_pressure_scenario(install=True)

    assert run.preemptions, "the scenario must preempt a request"
    for request_id in _REQUEST_IDS:
        assert run.sent(request_id) == run.produced(request_id)
    assert run.finished


def test_stock_sender_drops_the_in_flight_frame() -> None:
    """Pin the upstream defect the fix works around: without it the in-flight frame is lost (B10)."""
    run = _run_pressure_scenario(install=False)

    lost = [frame for frame in run.produced("second") if frame not in run.sent("second")]
    assert run.preemptions
    assert lost, "if this fails, vLLM-Omni fixed B10 and the sender override can be removed"


def test_sender_is_identical_to_stock_without_preemption() -> None:
    """With no preemption the override enqueues exactly what the stock sender enqueues."""
    stock = _run_pressure_scenario(install=False, num_blocks=64)
    fixed = _run_pressure_scenario(install=True, num_blocks=64)

    assert not stock.preemptions
    assert not fixed.preemptions
    for request_id in _REQUEST_IDS:
        assert fixed.sent(request_id) == stock.sent(request_id) == stock.produced(request_id)
    assert fixed.flags() == stock.flags()


def test_duplicate_callback_of_a_resumed_request_is_not_resent() -> None:
    """A callback that repeats an already sent output must not enqueue it again."""
    adapter = _adapter()
    install_committed_token_dedup(adapter)
    request = _request(num_prompt_tokens=3, num_output_tokens=4)

    adapter.save_async({"frame": "a"}, request, False)
    request.num_computed_tokens = 0  # preempted: stock would now compare 0 with the earlier watermark
    request.num_output_tokens = 3  # and a stale callback for an output the sender already passed
    adapter.save_async({"frame": "stale"}, request, False)
    request.num_output_tokens = 5
    adapter.save_async({"frame": "b"}, request, False)

    assert [task["multimodal_output"]["frame"] for task in adapter._pending_save_reqs] == ["a", "b"]


def test_new_segment_of_a_session_restarts_the_watermark() -> None:
    """A streaming segment stop clears outputs and the native watermark; the next segment is not mistaken for a repeat."""
    adapter = _adapter()
    install_committed_token_dedup(adapter)
    request = _request(num_prompt_tokens=3, num_output_tokens=30)
    adapter.save_async({"frame": "end-of-segment-1"}, request, True)

    adapter.requests_num_chunks_sent.pop(request.external_req_id, None)  # native cleanup at the segment stop
    request.num_prompt_tokens = 8
    request.num_output_tokens = 1
    adapter.save_async({"frame": "segment-2"}, request, False)

    assert [task["multimodal_output"]["frame"] for task in adapter._pending_save_reqs] == [
        "end-of-segment-1",
        "segment-2",
    ]


def test_install_is_idempotent_and_ignores_downstream_adapters() -> None:
    """Installing twice keeps one override; an adapter of a later stage keeps the native guard."""
    adapter = _adapter()
    install_committed_token_dedup(adapter)
    first = adapter._confirmed_num_computed_tokens
    install_committed_token_dedup(adapter)
    downstream = _adapter(stage_id=1)
    native = downstream._confirmed_num_computed_tokens
    install_committed_token_dedup(downstream)

    assert adapter._confirmed_num_computed_tokens is first
    assert downstream._confirmed_num_computed_tokens == native


def test_scheduler_installs_the_override_on_its_stage_zero_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Constructing the scheduler wires the committed-token basis into the adapter Omni created."""
    adapter = _adapter()

    def fake_init(self: Any, *args: Any, **kwargs: Any) -> None:
        self.chunk_transfer_adapter = adapter
        self.vllm_config = _config(8)

    monkeypatch.setattr(OmniARAsyncScheduler, "__init__", fake_init)
    scheduler = EasyMagpieARAsyncScheduler()

    assert scheduler.chunk_transfer_adapter is adapter
    request = _request(num_prompt_tokens=3, num_output_tokens=4)
    assert adapter._confirmed_num_computed_tokens(request) == 7


def test_cfg_transfer_filter_installs_the_override_on_its_stage_zero_adapter() -> None:
    """The CFG profiles get the committed-token basis too, also where the scheduler reads it through the filter."""
    from easymagpie_vllm_omni.cfg_pairing import CFGPairingTransferFilter

    adapter = _adapter()
    transfer = CFGPairingTransferFilter(adapter)

    request = _request(num_prompt_tokens=3, num_output_tokens=4)
    assert adapter._confirmed_num_computed_tokens(request) == 7
    assert transfer._confirmed_num_computed_tokens(request) == 7


class _Request:
    """The request fields the sender reads; ``num_tokens`` follows the prompt and output counts."""

    request_id = external_req_id = "rid"
    num_output_placeholders = 0
    resumable = False

    def __init__(self, num_prompt_tokens: int, num_output_tokens: int) -> None:
        self.num_prompt_tokens = num_prompt_tokens
        self.num_output_tokens = num_output_tokens
        self.num_computed_tokens = num_prompt_tokens + num_output_tokens - 1

    @property
    def num_tokens(self) -> int:
        """Prompt plus committed output tokens."""
        return self.num_prompt_tokens + self.num_output_tokens

    def is_finished(self) -> bool:
        """Report an unfinished request."""
        return False


def _request(num_prompt_tokens: int, num_output_tokens: int) -> _Request:
    """Build the request the sender reads."""
    return _Request(num_prompt_tokens, num_output_tokens)


def _adapter(stage_id: int = 0) -> OmniChunkTransferAdapter:
    """Build a native adapter whose save thread is replaced by an inspectable queue."""
    adapter = object.__new__(OmniChunkTransferAdapter)
    adapter.connector = SimpleNamespace(stage_id=stage_id)
    adapter.requests_num_chunks_sent = defaultdict(int)
    adapter._pending_save_reqs = deque()
    adapter._save_cond = threading.Condition()
    adapter.custom_process_next_stage_input_func = None
    adapter._sender_state_lock = threading.Lock()
    adapter._sender_tokens = {}
    adapter._segment_generation = defaultdict(int)
    adapter._send_failures = {}
    adapter._send_failure_lock = threading.Lock()
    adapter._receive_failures = {}
    adapter._receive_failure_lock = threading.Lock()
    adapter.segment_finished_requests = set()
    adapter.waiting_for_chunk_waiting_requests = deque()
    adapter.waiting_for_chunk_running_requests = deque()
    adapter._held_non_active = deque()
    adapter.finished_requests = set()
    for name in ("process_pending_chunks", "restore_queues", "postprocess_scheduler_output", "cleanup_receiver"):
        setattr(adapter, name, lambda *args, **kwargs: None)
    adapter.finish_requests = lambda *args, **kwargs: None
    return adapter


class _Run:
    """Result of one scheduler scenario."""

    def __init__(self, adapter: OmniChunkTransferAdapter, produced: dict[str, int]) -> None:
        self.adapter = adapter
        self._produced = produced
        self.preemptions: list[str] = []
        self.finished = False

    def produced(self, request_id: str) -> list[str]:
        """Frames the model produced for a request, in step order."""
        return [f"{request_id}#{index}" for index in range(1, self._produced[request_id] + 1)]

    def sent(self, request_id: str) -> list[str]:
        """Frames enqueued for Stage 1 for a request, in enqueue order."""
        return [
            task["multimodal_output"]["frame"]
            for task in self.adapter._pending_save_reqs
            if task["request"].request_id == request_id
        ]

    def flags(self) -> list[tuple[str, bool, bool]]:
        """Request, finished and segment-finished flag of every enqueued task."""
        return [
            (task["request"].request_id, task["is_finished"], task["is_segment_finished"])
            for task in self.adapter._pending_save_reqs
        ]


def _run_pressure_scenario(install: bool, num_blocks: int = 12) -> _Run:
    """Run two requests with one step in flight, as vLLM's async engine does, on a small hybrid cache.

    With 12 blocks the later request is preempted at schedule 10 while its step is in flight. With 64 blocks nothing
    is preempted.
    """
    config = _config(num_blocks)
    config.scheduler_config.max_num_seqs = 4
    config.scheduler_config.async_scheduling = True
    attention = FullAttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32)
    mamba = MambaSpec(block_size=4, shapes=((8,),), dtypes=(torch.float32,), mamba_cache_mode="none")
    caches = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["backbone.attn"], attention), KVCacheGroupSpec(["backbone.mamba"], mamba)],
    )
    scheduler = EasyMagpieARAsyncScheduler(
        vllm_config=config,
        kv_cache_config=caches,
        structured_output_manager=SimpleNamespace(should_advance=lambda request, **kwargs: False),
        block_size=4,
        mm_registry=SimpleNamespace(supports_multimodal_inputs=lambda model: False),
    )
    adapter = _adapter()
    if install:
        install_committed_token_dedup(adapter)
    scheduler.chunk_transfer_adapter = adapter

    for request_id in _REQUEST_IDS:
        scheduler.add_request(
            OmniRequest(
                request_id=request_id,
                external_req_id=request_id,
                prompt_token_ids=[0, 0, 0],
                sampling_params=SamplingParams(max_tokens=12, temperature=0, detokenize=False),
                pooling_params=None,
                additional_information=serialize_additional_information({"speaker_id": "eng", "text_tokens": [2, 3]}),
            )
        )

    produced: dict[str, int] = defaultdict(int)
    run = _Run(adapter, produced)

    def output_for(step: Any) -> ModelRunnerOutput:
        ids = list(step.num_scheduled_tokens)
        out = ModelRunnerOutput(
            req_ids=ids, req_id_to_index={rid: i for i, rid in enumerate(ids)}, sampled_token_ids=[[0] for _ in ids]
        )
        payloads = []
        for rid in ids:
            produced[rid] += 1
            payloads.append({"frame": f"{rid}#{produced[rid]}"})
        out.inter_stage_outputs = payloads
        return out

    in_flight = None
    for _ in range(60):
        if not scheduler.has_unfinished_requests() and in_flight is None:
            break
        step = scheduler.schedule()
        run.preemptions.extend(step.preempted_req_ids)
        if in_flight is not None:
            scheduler.update_from_output(in_flight, output_for(in_flight))
        in_flight = step if step.num_scheduled_tokens else None
    if in_flight is not None:
        scheduler.update_from_output(in_flight, output_for(in_flight))
    run.finished = not scheduler.has_unfinished_requests()
    return run
