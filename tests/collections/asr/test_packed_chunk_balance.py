# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nemo.collections.asr.parts.packed_chunk_balance import PackedChunkBalance, _balanced_destinations
from nemo.collections.asr.parts.packed_sequence import PackedEncoderActivations, lengths_to_cu_seqlens
from tests.collections.asr.conftest import asr_cpu_mp_start_method
from tests.collections.asr.test_parallel_expert_encoder import _MEL_FEATURES, build_toy_packed_pe_encoder


@pytest.mark.unit
def test_chunk_planner_preserves_chunks_and_improves_heaviest_rank():
    lengths = [[12, 12, 12, 12], [4]]
    assert _balanced_destinations(lengths, 12) == [[1, 0, 0, 0], [1]]
    assert _balanced_destinations([[8, 2], [8, 2]], 12) == [[0, 0], [1, 1]]


@pytest.mark.unit
@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_chunk_exchange_preserves_results_and_gradients_across_shards(tmp_path):
    mp.start_processes(
        _check_chunk_exchange,
        args=(str(tmp_path / "rendezvous"), "gloo", 4),
        nprocs=4,
        join=True,
        start_method=asr_cpu_mp_start_method(),
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not dist.is_nccl_available() or torch.cuda.device_count() < 2, reason="requires two CUDA devices and NCCL"
)
def test_chunk_exchange_with_nccl(tmp_path):
    mp.spawn(_check_chunk_exchange, args=(str(tmp_path / "rendezvous"), "nccl", 2), nprocs=2, join=True)


def _encode(packed, weight):
    chunks = packed.data.split(packed.lengths.tolist())
    encoded = torch.cat([weight * (chunk + chunk.mean(0)) for chunk in chunks])
    return packed.with_data(encoded)


def _check_chunk_exchange(rank, rendezvous, backend, world_size):
    timeout = timedelta(seconds=35)
    device = torch.device(f"cuda:{rank}" if backend == "nccl" else "cpu")
    if backend == "nccl":
        torch.cuda.set_device(rank)
    else:
        torch.set_num_threads(1)
    dist.init_process_group(
        backend, init_method=f"file://{rendezvous}", rank=rank, world_size=world_size, timeout=timeout
    )
    try:
        shards = [[rank, rank + 1] for rank in range(0, world_size, 2)]
        data_groups = [dist.new_group(ranks=ranks, backend=backend, timeout=timeout) for ranks in shards]
        control_groups = [dist.new_group(ranks=ranks, backend="gloo", timeout=timeout) for ranks in shards]
        shard = rank // 2
        group = data_groups[shard]
        planner = PackedChunkBalance(group, control_groups[shard], lambda lengths: lengths, 12)
        try:
            lengths = torch.tensor([48] if rank % 2 == 0 else [4])
            planner.start(lengths if rank != 3 else None)
            plan = planner.finish()
            if shard == 1:
                assert plan is None
            else:
                assert plan is not None
                expected = (12, 12, 12) if rank == 0 else (12, 4)
                assert plan.output_lengths == expected
                _check_batch(plan, group, [12, 12, 12, 12] if rank == 0 else [4], rank, device)

            # A layout mismatch makes the entire shard keep its local chunks.
            planner.start(lengths)
            plan = planner.finish()
            assert plan is not None
            if rank % 2 == 0:
                actual_chunks = [11, 12, 12, 12]
            else:
                actual_chunks = [4]
            seen = []
            _check_batch(plan, group, actual_chunks, rank, device, seen)
            assert seen == [tuple(actual_chunks)]

            # No encoder call is needed when a shard is entirely audio-free.
            planner.start(None)
            planner.clear()
            planner.start(torch.tensor([8]))
            assert planner.finish() is None
            _check_transformer_branch(planner, group, device)
        finally:
            planner.close()
    finally:
        dist.destroy_process_group()


def _check_batch(plan, group, chunk_lengths, rank, device, seen=None):
    lengths = torch.tensor(chunk_lengths, device=device)
    frames = sum(chunk_lengths)
    features = torch.arange(3 * frames, dtype=torch.float64, device=device).reshape(frames, 3) * (rank + 1) / 127
    reference_data = features.clone().requires_grad_()
    actual_data = features.clone().requires_grad_()
    metadata = (lengths, lengths_to_cu_seqlens(lengths), max(chunk_lengths))
    reference_weight = torch.tensor(0.75, dtype=features.dtype, device=device, requires_grad=True)
    actual_weight = reference_weight.detach().clone().requires_grad_()
    reference = _encode(PackedEncoderActivations.from_validated(reference_data, *metadata), reference_weight).data

    def encode(packed):
        if seen is not None:
            seen.append(tuple(packed.lengths.tolist()))
        return _encode(packed, actual_weight)

    actual = plan.apply(PackedEncoderActivations.from_validated(actual_data, *metadata), encode)
    torch.testing.assert_close(actual, reference)
    cotangent = torch.linspace(0.5, 1.5, frames, dtype=features.dtype, device=device).unsqueeze(1) * (rank + 1)
    (actual * cotangent).sum().backward()
    (reference * cotangent).sum().backward()
    torch.testing.assert_close(actual_data.grad, reference_data.grad)
    dist.all_reduce(actual_weight.grad, group=group)
    dist.all_reduce(reference_weight.grad, group=group)
    torch.testing.assert_close(actual_weight.grad, reference_weight.grad)


def _check_transformer_branch(planner, group, device):
    encoder = build_toy_packed_pe_encoder().to(device)
    samples_per_frame = encoder.subsampling_factor
    chunk_duration = 12 * encoder.frame_shift_seconds * samples_per_frame
    for parameter in encoder.asr_encoder.parameters():
        dist.broadcast(parameter.detach(), src=dist.get_global_rank(group, 0), group=group)
    reference_encoder = deepcopy(encoder.asr_encoder)
    lengths = torch.tensor([48] if dist.get_rank(group) == 0 else [4], device=device)
    feature_lengths = lengths * samples_per_frame
    frames = int(feature_lengths.sum())
    features = torch.randn(frames, _MEL_FEATURES, device=device)
    require_input_grad = device.type == "cpu"
    reference_data = features.clone().requires_grad_(require_input_grad)
    actual_data = features.clone().requires_grad_(require_input_grad)
    metadata = (feature_lengths, lengths_to_cu_seqlens(feature_lengths), frames)
    reference = encoder._forward_packed_branch(
        reference_encoder, PackedEncoderActivations.from_validated(reference_data, *metadata), chunk_duration
    )
    planner.start(lengths.cpu())
    with encoder.balance_asr_chunks(planner):
        actual = encoder._forward_packed_branch(
            encoder.asr_encoder, PackedEncoderActivations.from_validated(actual_data, *metadata), chunk_duration
        )
    assert encoder._asr_chunk_balance is None
    torch.testing.assert_close(actual.data, reference.data)
    torch.testing.assert_close(actual.lengths, lengths)
    cotangent = torch.randn_like(actual.data)
    actual.data.backward(cotangent)
    reference.data.backward(cotangent)
    if require_input_grad:
        torch.testing.assert_close(actual_data.grad, reference_data.grad)
    for parameter, reference in zip(encoder.asr_encoder.parameters(), reference_encoder.parameters(), strict=True):
        assert (parameter.grad is None) == (reference.grad is None)
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad, group=group)
            dist.all_reduce(reference.grad, group=group)
            torch.testing.assert_close(parameter.grad, reference.grad, atol=2e-5, rtol=1e-5)
