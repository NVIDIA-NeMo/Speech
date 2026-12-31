# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Run the actual pinned scheduler and hybrid cache allocator on CPU.

These tests allocate real engine cache block identities, not GPU storage. They
do not establish numerical model/cache parity or replace a GPU engine run.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import torch
from easymagpie_vllm_omni.cfg_pairing import CFGPairingError, CFGPairingTransferFilter
from easymagpie_vllm_omni.cfg_scheduler import EasyMagpieCFGScheduler, validate_cfg_config
from vllm.config import SchedulerConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.distributed.omni_connectors.transfer_adapter.chunk_transfer_adapter import OmniChunkTransferAdapter
from vllm_omni.engine.serialization import deserialize_additional_information, serialize_additional_information
from vllm_omni.request import OmniRequest

if TYPE_CHECKING:
    from easymagpie_vllm_omni.cfg_pairing import CFGPair
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks


def test_allocates_separate_backbone_mamba_and_predictor_cache_histories() -> None:
    """Verify allocates separate backbone mamba and predictor cache histories."""
    scheduler = _scheduler()
    scheduler.add_request(_request())
    pair = next(iter(scheduler.cfg_pairs.values()))
    first = scheduler.schedule()
    assert first.num_scheduled_tokens == dict.fromkeys(pair.physical_ids, 3)
    physical = {req.req_id: req for req in first.scheduled_new_reqs}
    for gid in range(2):
        cond_blocks = physical[pair.conditional_id].block_ids[gid]
        uncond_blocks = physical[pair.unconditional_id].block_ids[gid]
        assert cond_blocks and uncond_blocks
        assert set(cond_blocks).isdisjoint(uncond_blocks)
    for rid in pair.physical_ids:
        info = deserialize_additional_information(physical[rid].additional_information)
        assert info == {"use_cfg": True, "speaker_id": "eng", "text_tokens": [2, 3], **pair.metadata(rid)}
    # Request-owned mutable token histories are independent.
    conditional, unconditional = (scheduler.requests[rid] for rid in pair.physical_ids)
    assert conditional._all_token_ids is not unconditional._all_token_ids
    assert conditional._output_token_ids is not unconditional._output_token_ids

    outputs = scheduler.update_from_output(first, _output(pair, conditional_token=0, unconditional_token=1))
    assert [out.request_id for out in outputs[0].outputs] == [pair.conditional_id]
    assert [list(scheduler.requests[rid].output_token_ids) for rid in pair.physical_ids] == [[0], [0]]
    second = scheduler.schedule()
    assert second.num_scheduled_tokens == dict.fromkeys(pair.physical_ids, 1)
    assert second.scheduled_cached_reqs.num_computed_tokens == [3, 3]
    scheduler.update_from_output(second, _output(pair, conditional_token=1, unconditional_token=0))
    assert not scheduler.cfg_pairs
    assert scheduler.requests == {}
    # Both physical identities still reach the worker cleanup notification.
    assert scheduler.schedule().finished_req_ids == set(pair.physical_ids)


def test_cfg_synthesis_requires_reconverted_artifact_and_complete_text() -> None:
    """Verify CFG synthesis requires reconverted artifact and complete text."""
    scheduler = _scheduler()
    config = scheduler.vllm_config.model_config.hf_config
    config.use_codec_latent_audio_embedding = True
    config.codec_num_levels_per_group = [8, 8, 16]
    del config.cfg_capability
    info = {"use_cfg": True, "speaker_id": "eng", "text_tokens": [2, 3]}
    with pytest.raises(ValueError, match="reconvert"):
        scheduler.add_request(_request(info=info))
    assert scheduler.requests == {} and not scheduler.cfg_pairs
    config.cfg_capability = {"version": 1, "context_cas_disabled": False}
    config.cfg_unk_token_id = 12
    with pytest.raises(ValueError, match="complete target text"):
        scheduler.add_request(_request(info={"use_cfg": True, "speaker_id": "eng"}))
    scheduler.add_request(_request(info=info))
    pair = next(iter(scheduler.cfg_pairs.values()))
    assert scheduler.schedule().num_scheduled_tokens == dict.fromkeys(pair.physical_ids, 3)


def test_codec_connector_never_receives_hidden_payload_or_completion() -> None:
    """Verify codec connector never receives hidden payload or completion."""
    scheduler = _scheduler()
    transfers = []
    # Add a transfer spy only after scheduling so native block allocation and
    # request-data construction still execute without a transport connection.
    scheduler.add_request(_request())
    pair = next(iter(scheduler.cfg_pairs.values()))
    step = scheduler.schedule()
    scheduler.chunk_transfer_adapter = CFGPairingTransferFilter(_TransferSpy(transfers))
    output = _output(pair, conditional_token=1, unconditional_token=0)
    output.inter_stage_outputs = [{"codes": "private"}, {"codes": "public"}]
    result = scheduler.update_from_output(step, output)
    assert transfers == [(pair.conditional_id, {"codes": "public"}, True)]
    assert [out.request_id for out in result[0].outputs] == [pair.conditional_id]
    assert result[0].finished_requests == {pair.conditional_id}


@pytest.mark.parametrize("branch", ["conditional_id", "unconditional_id"])
def test_abort_from_either_branch_frees_both_and_allows_slot_reuse(branch: str) -> None:
    """Verify abort from either branch frees both and allows slot reuse.

    Args:
        branch: Physical branch selected for cancellation.
    """
    scheduler = _scheduler()
    free_before = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    scheduler.add_request(_request())
    pair = next(iter(scheduler.cfg_pairs.values()))
    step = scheduler.schedule()
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() < free_before
    aborted = scheduler.finish_requests(getattr(pair, branch), RequestStatus.FINISHED_ABORTED)
    assert [(request.request_id, request.client_index) for request in aborted] == [("speech", 0)]
    assert not scheduler.cfg_pairs
    assert scheduler.requests == {}
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free_before
    # A late output from the cancelled step must not resurrect either history.
    scheduler.update_from_output(step, _output(pair))
    scheduler.add_request(_request("replacement"))
    assert scheduler.schedule().total_num_scheduled_tokens == 6


def test_insufficient_cache_rejects_pair_before_admission() -> None:
    """Reject a pair that cannot fit without allocating a partial history."""
    scheduler = _scheduler(num_blocks=4)
    request = _request()
    free_before = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    with pytest.raises(ValueError, match="cache"):
        scheduler.add_request(request)
    assert request.num_computed_tokens == 0
    assert not scheduler.requests and not scheduler.running and not scheduler.waiting
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free_before


def test_paired_scheduler_rejects_a_second_inflight_step() -> None:
    """Verify paired scheduler rejects a second inflight step."""
    scheduler = _scheduler()
    scheduler.add_request(_request())
    scheduler.schedule()
    with pytest.raises(CFGPairingError, match="synchronous"):
        scheduler.schedule()


def test_stock_preemption_of_one_branch_is_rejected_without_replaying_either_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify a stock preemption of one branch (the whole-unit pre-pass missed it) is rejected, replaying neither.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
    """
    scheduler = _scheduler()
    free_before = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    scheduler.add_request(_request())
    pair = next(iter(scheduler.cfg_pairs.values()))
    first = scheduler.schedule()
    scheduler.update_from_output(first, _output(pair))
    conditional = scheduler.requests[pair.conditional_id]
    allocate = scheduler.kv_cache_manager.allocate_slots

    def no_shadow_capacity(
        request: OmniRequest,
        *args: Any,
        **kwargs: Any,
    ) -> KVCacheBlocks | None:
        """Reject cache allocation for the private branch under pressure.

        Args:
            request: Incoming engine request.
            *args: Additional positional arguments forwarded to the base API or accepted by the test double.
            **kwargs: Additional keyword arguments forwarded to the base API or accepted by the test double.

        Returns:
            Allocated public cache blocks, or None when the private branch cannot fit.
        """
        return None if request.request_id == pair.unconditional_id else allocate(request, *args, **kwargs)

    monkeypatch.setattr(scheduler.kv_cache_manager, "allocate_slots", no_shadow_capacity)
    with pytest.raises(CFGPairingError, match="pre-pass"):
        scheduler.schedule()
    assert conditional.num_computed_tokens == 3
    assert not scheduler.requests
    assert not scheduler.running
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free_before


def test_failure_admitting_second_branch_cleans_first_and_restores_public_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify failure admitting second branch cleans first and restores public metadata.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
    """
    scheduler = _scheduler()
    request = _request()
    info = request.additional_information
    add_request = OmniARScheduler.add_request

    def fail_shadow(self, incoming: OmniRequest) -> None:
        """Fail admission of the private branch to check atomic cleanup.

        Args:
            incoming: Incoming engine request.

        Raises:
            RuntimeError: If the asserted test contract is violated.
        """
        if incoming.request_id != request.request_id:
            raise RuntimeError("admission failed")
        add_request(self, incoming)

    monkeypatch.setattr(OmniARScheduler, "add_request", fail_shadow)
    with pytest.raises(RuntimeError, match="admission failed"):
        scheduler.add_request(request)
    assert not scheduler.requests
    assert not scheduler.waiting
    assert not scheduler.cfg_pairs
    assert request.additional_information is info


def test_runner_failure_cleans_both_histories(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify runner failure cleans both histories.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
    """
    scheduler = _scheduler()
    free_before = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    scheduler.add_request(_request())
    pair = next(iter(scheduler.cfg_pairs.values()))
    step = scheduler.schedule()

    def fail_output(self, *args: Any) -> None:
        """Raise a model-output error to check paired-history cleanup.

        Args:
            *args: Additional positional arguments forwarded to the base API or accepted by the test double.

        Raises:
            RuntimeError: If the asserted test contract is violated.
        """
        raise RuntimeError("output failed")

    monkeypatch.setattr(OmniARScheduler, "update_from_output", fail_output)
    with pytest.raises(RuntimeError, match="output failed"):
        scheduler.update_from_output(step, _output(pair))
    assert not scheduler.requests
    assert not scheduler.cfg_pairs
    assert scheduler._cfg_step_pending is False
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free_before


def test_cfg_rejects_incomplete_text_obsolete_probe_and_unbounded_stream() -> None:
    """Reject unsupported inputs before admitting any physical histories."""
    scheduler = _scheduler()
    requests = [
        _request(info={"speaker_id": "eng"}),
        _request(info={"speaker_id": "eng", "_cfg_pairing_probe": True, "use_cfg": True}),
        _request(resumable=True),
    ]
    for request in requests:
        with pytest.raises(ValueError):
            scheduler.add_request(request)
        assert not scheduler.cfg_pairs
        assert scheduler.requests == {}


def test_pair_rejects_long_prompts_and_queues_another_logical_request() -> None:
    """Reject oversized prompts but allow another logical request to queue."""
    scheduler = _scheduler()
    with pytest.raises(ValueError, match="token budget"):
        scheduler.add_request(_request(prompt=[0] * 65))
    scheduler.add_request(_request())
    scheduler.add_request(_request("another"))
    assert len(scheduler.requests) == 4
    assert scheduler.schedule().num_scheduled_tokens == dict.fromkeys(scheduler.cfg_pairs["speech"].physical_ids, 3)
    assert len(scheduler.waiting) == 2


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("model_config", "enforce_eager", False),
        ("scheduler_config", "async_scheduling", True),
        ("scheduler_config", "enable_chunked_prefill", True),
        ("cache_config", "enable_prefix_caching", True),
        ("scheduler_config", "max_num_seqs", 1),
        ("parallel_config", "tensor_parallel_size", 2),
        ("parallel_config", "pipeline_parallel_size", 2),
    ],
)
def test_cfg_validates_unsupported_execution_modes(
    section: str,
    key: str,
    value: object,
) -> None:
    """Verify CFG validates unsupported execution modes.

    Args:
        section: Configuration section to modify.
        key: Configuration key to modify.
        value: Value to validate or stage.
    """
    config = _config()
    setattr(getattr(config, section), key, value)
    with pytest.raises(ValueError, match="CFG synthesis"):
        validate_cfg_config(config)


def _config(num_blocks: int = 64) -> SimpleNamespace:
    """Build the minimal engine configuration used by scheduler tests.

    Args:
        num_blocks: Number of available cache blocks.

    Returns:
        The engine configuration used to build a real scheduler test instance.
    """
    return SimpleNamespace(
        scheduler_config=SchedulerConfig(
            max_model_len=64,
            is_encoder_decoder=False,
            max_num_batched_tokens=128,
            max_num_seqs=2,
            enable_chunked_prefill=False,
            async_scheduling=False,
        ),
        model_config=SimpleNamespace(
            enforce_eager=True,
            is_encoder_decoder=False,
            is_diffusion=False,
            max_model_len=64,
            enable_return_routed_experts=False,
            stage_id=0,
            uses_mrope=False,
            runner_type="generate",
            supports_multimodal_inputs=False,
            return_sampling_mask=False,
            # v2 artifacts name their codec layout (main's EasyMagpieOmniArch.from_hf_config).
            hf_config=SimpleNamespace(
                acoustic_predictor_type="acoustic_codes_predictor",
                codebook_size=1024,
                use_codec_latent_audio_embedding=True,
                codec_num_levels_per_group=[8, 8, 16],
            ),
        ),
        cache_config=SimpleNamespace(
            num_gpu_blocks=num_blocks,
            enable_prefix_caching=False,
            mamba_cache_mode="none",
            enable_mamba_shared_prefix_checkpoint=False,
            block_size=4,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_index=0,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        observability_config=SimpleNamespace(
            kv_cache_metrics=False, enable_mfu_metrics=False, per_request_spec_decode_metrics="none"
        ),
        ec_manager_config=SimpleNamespace(get_encoder_cache_manager_obj=lambda: None),
        is_mm_encoder_only=False,
        num_lookahead_tokens=0,
        num_prefill_lookahead_tokens=0,
        max_concurrent_batches=1,
        max_in_flight_tokens=128,
        aux_output_config=SimpleNamespace(enabled=False),
        lora_config=None,
        kv_events_config=None,
        kv_transfer_config=None,
        ec_transfer_config=None,
        speculative_config=None,
        num_speculative_tokens=0,
        use_v2_model_runner=False,
    )


def _scheduler(num_blocks: int = 64) -> EasyMagpieCFGScheduler:
    """Construct the CFG synthesis scheduler with a real test cache allocator.

    Args:
        num_blocks: Number of available cache blocks.

    Returns:
        The CFG synthesis scheduler using the configured test cache.
    """
    attention = FullAttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32)
    mamba = MambaSpec(block_size=4, shapes=((8,),), dtypes=(torch.float32,), mamba_cache_mode="none")
    caches = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["backbone.attn", "code_predictor.cache_layers.0", "code_predictor.cache_layers.1"], attention
            ),
            KVCacheGroupSpec(["backbone.mamba"], mamba),
        ],
    )
    config = _config(num_blocks)
    config.model_config.hf_config.use_codec_latent_audio_embedding = True
    config.model_config.hf_config.codec_num_levels_per_group = [8, 8, 16]
    config.model_config.hf_config.cfg_capability = {"version": 1, "context_cas_disabled": False}
    config.model_config.hf_config.cfg_unk_token_id = 12
    return EasyMagpieCFGScheduler(
        vllm_config=config,
        kv_cache_config=caches,
        structured_output_manager=SimpleNamespace(accept_tokens=lambda request, new_token_ids: True),
        block_size=4,
    )


def _request(
    request_id: str = "speech",
    *,
    info: dict[str, Any] | None = None,
    prompt: list[int] | None = None,
    resumable: bool = False,
) -> OmniRequest:
    """Build an engine request with configurable text metadata and resumability.

    Args:
        request_id: Public request identity.
        info: Additional request metadata.
        prompt: Prepared model prompt.
        resumable: Whether further input chunks may arrive.

    Returns:
        The configured OmniRequest with serialized additional information.
    """
    return OmniRequest(
        request_id=request_id,
        external_req_id=request_id,
        prompt_token_ids=[0, 0, 0] if prompt is None else prompt,
        sampling_params=SamplingParams(max_tokens=4, stop_token_ids=[1], temperature=0, detokenize=False),
        pooling_params=None,
        resumable=resumable,
        additional_information=serialize_additional_information(
            {"use_cfg": True, "speaker_id": "eng", "text_tokens": [2, 3]} if info is None else info
        ),
    )


def _output(
    pair: CFGPair,
    conditional_token: int = 0,
    unconditional_token: int = 0,
) -> ModelRunnerOutput:
    # Deliberately reverse physical rows to catch positional pairing assumptions.
    """Build an engine output for public identity and completion checks.

    Args:
        pair: Public and private request identities.
        conditional_token: Token sampled by the public branch.
        unconditional_token: Token sampled by the private branch before shared feedback.

    Returns:
        The configured output record for the engine or scheduler test.
    """
    ids = list(reversed(pair.physical_ids))
    return ModelRunnerOutput(
        req_ids=ids,
        req_id_to_index={rid: index for index, rid in enumerate(ids)},
        sampled_token_ids=[[unconditional_token], [conditional_token]],
    )


class _TransferSpy:
    """Record the chunks the scheduler hands to the codec transfer adapter.

    Each record holds the request identity, the payload, and whether the chunk ends the request.
    """

    _confirmed_num_computed_tokens = staticmethod(OmniChunkTransferAdapter._confirmed_num_computed_tokens)

    def __init__(self, saved: list[tuple[str, Any, bool]]) -> None:
        self.saved = saved

    def save_async(
        self,
        multimodal_output: dict[str, Any] | None,
        request: OmniRequest,
        is_segment_finished: bool = False,
        **kwargs: Any,
    ) -> None:
        self.saved.append((request.request_id, multimodal_output, request.is_finished()))

    def finish_requests(self, request_ids: Any, finished_status: RequestStatus, requests: dict[str, Any]) -> list:
        return []

    def cleanup_receiver(self, request_id: str) -> None:
        pass
