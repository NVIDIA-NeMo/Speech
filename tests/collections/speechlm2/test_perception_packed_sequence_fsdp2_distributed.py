# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

import multiprocessing.forkserver as _mp_forkserver
import os
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

from nemo.collections.asr.modules.audio_preprocessing import AudioToMelSpectrogramPreprocessor
from nemo.collections.asr.modules.transformer_encoder import TransformerEncoder
from nemo.collections.asr.parts.packed_chunk_balance import _ChunkExchange
from nemo.collections.asr.parts.packed_sequence import pack_encoder_output
from nemo.collections.speechlm2.models.salm_automodel import _fully_shard_perception
from nemo.collections.speechlm2.modules.perception import AudioPerceptionModule, IdentityConnector
from nemo.collections.speechlm2.parts.asr_chunk_balancing import ASRChunkBalancing
from nemo.collections.speechlm2.parts.cp_helpers import (
    encode_audio_with_cp_distribution,
    get_cp_mesh,
    get_perception_fsdp_group,
    get_perception_fsdp_mesh,
)
from nemo.collections.speechlm2.parts.parallel import AutomodelParallelStrategy
from tests.collections.asr.test_parallel_expert_encoder import _MEL_FEATURES, build_toy_packed_pe_encoder

_FORKSERVER_PRELOAD_ENV = "_NEMO_FSDP2_CPU_FORKSERVER"
if os.environ.get(_FORKSERVER_PRELOAD_ENV) == "1":
    # Pre-initialize single-threaded CPU execution and the PyTorch FakeTensor CUDA guard
    # inside the clean forkserver process before forking workers.
    torch.set_num_threads(1)
    torch._C._ensureCUDADeviceGuardSet()


class _FeaturePassthrough(torch.nn.Module):
    def forward(self, input_signal, length):
        return input_signal, length


class _RepeatFeaturePreprocessor(torch.nn.Module):
    def forward(self, input_signal, length):
        return input_signal.unsqueeze(1).expand(-1, 128, -1).contiguous(), length


class _WorldCpMesh:
    def size(self):
        return dist.get_world_size()

    def get_group(self):
        return dist.group.WORLD


class _ScalePerception(torch.nn.Module):
    supports_sequence_packed_output = True

    def __init__(self, device):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor([2.0], device=device))

    def forward_sequence_packed(self, *, input_signal, input_signal_length, **kwargs):
        return pack_encoder_output(input_signal.unsqueeze(-1) * self.scale, input_signal_length)


def _make_perception(device, *, retain_packed_output_dropout_mask=False) -> AudioPerceptionModule:
    encoder = TransformerEncoder(
        feat_in=8,
        d_model=32,
        n_heads=2,
        n_layers=2,
        subsampling_factor=1,
        drop_rate=0.2 if retain_packed_output_dropout_mask else 0.0,
        retain_packed_output_dropout_mask=retain_packed_output_dropout_mask,
        dropout_pre_encoder=0.0,
        dropout_emb=0.0,
        self_attention_model="rope",
        qk_norm=True,
        sync_max_audio_length=False,
    ).to(device)
    perception = AudioPerceptionModule.__new__(AudioPerceptionModule)
    torch.nn.Module.__init__(perception)
    perception.preprocessor = _FeaturePassthrough()
    perception._modules["encoder"] = encoder
    perception.modality_adapter = IdentityConnector()
    perception.proj = torch.nn.Linear(32, 24, device=device)
    perception.spec_augmentation = None
    perception.rote = None
    return perception.train()


def _make_pee_perception(device) -> AudioPerceptionModule:
    encoder = build_toy_packed_pe_encoder().to(device=device, dtype=torch.bfloat16)
    perception = AudioPerceptionModule.__new__(AudioPerceptionModule)
    torch.nn.Module.__init__(perception)
    perception.preprocessor = _RepeatFeaturePreprocessor()
    perception._modules['encoder'] = encoder
    perception.modality_adapter = IdentityConnector()
    perception.proj = torch.nn.Linear(encoder.d_model, 24, device=device, dtype=torch.bfloat16)
    perception.spec_augmentation = None
    perception.rote = None
    return perception.train()


def _run_fsdp2_packed_perception_test(rank: int, world_size: int, init_file: str, retain_packed_output_dropout_mask):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        device = torch.device("cuda", rank)
        mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp",))

        # Exercise the production custom perception entry point. Rank 1 owns no
        # valid tokens, while rank 0 has audio; both ranks must reach identical
        # FSDP2 collectives and materialize gradients for every sharded parameter.
        perception = _make_perception(device, retain_packed_output_dropout_mask=retain_packed_output_dropout_mask)
        perception.set_activation_checkpointing(retain_packed_output_dropout_mask)
        perception = _fully_shard_perception(perception, mesh, wrap_asr_layers=retain_packed_output_dropout_mask)
        optimizer = torch.optim.AdamW(perception.parameters(), lr=1e-2)
        optimizer_parameters = tuple(parameter for group in optimizer.param_groups for parameter in group["params"])
        projection_parameter = perception.proj.weight
        projection_before = projection_parameter.detach().full_tensor().clone()
        if rank == 0:
            features = torch.randn(1, 8, 12, device=device, requires_grad=True)
            lengths = torch.tensor([12], device=device)
        else:
            features = torch.empty(1, 8, 0, device=device, requires_grad=True)
            lengths = torch.tensor([0], device=device)
        packed = perception.forward_sequence_packed(input_signal=features, input_signal_length=lengths)
        packed.data.float().sum().backward()

        assert features.grad is not None
        assert all(parameter.grad is not None for parameter in optimizer_parameters)
        optimizer.step()
        projection_after = projection_parameter.detach().full_tensor()
        assert not torch.equal(projection_before, projection_after)
        assert optimizer.state[projection_parameter]["step"] == 1

        # A second step gives every rank an all-empty batch, covering the zero-token
        # collective case independently of the uneven-rank step above.
        optimizer.zero_grad(set_to_none=True)
        empty_features = torch.empty(1, 8, 0, device=device, requires_grad=True)
        empty_lengths = torch.tensor([0], device=device)
        empty = perception.forward_sequence_packed(
            input_signal=empty_features,
            input_signal_length=empty_lengths,
        )
        empty.data.sum().backward()
        assert empty_features.grad is not None
        assert all(parameter.grad is not None for parameter in optimizer_parameters)

        # Exercise the CP distribution/gather path with an FSDP2-sharded custom
        # packed method. B=1 forces one CP rank to encode a dummy row.
        scaled = _fully_shard_perception(_ScalePerception(device), mesh)
        audios = torch.tensor([[1.0, 2.0, 3.0]], device=device)
        audio_lens = torch.tensor([3], device=device)
        embeddings = encode_audio_with_cp_distribution(
            scaled,
            audios,
            audio_lens,
            chunk_size_seconds=None,
            sampling_rate=1,
            cp_mesh=_WorldCpMesh(),
            fsdp_sync_group=dist.group.WORLD,
            sequence_packed=True,
            packed_cp_gather=True,
        )
        assert len(embeddings) == 1
        torch.testing.assert_close(embeddings[0][:, 0], audios[0] * 2.0)
        embeddings[0].sum().backward()
        assert all(parameter.grad is not None for parameter in scaled.parameters())
    finally:
        dist.destroy_process_group()


def _run_fsdp2_canonical_pee_test(rank: int, world_size: int, init_file: str):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(0)
        device = torch.device("cuda", rank)
        mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp",))
        perception = _fully_shard_perception(_make_pee_perception(device), mesh)

        frames = 32 if rank == 0 else 16
        raw_audio = torch.randn(1, frames, device=device, dtype=torch.bfloat16, requires_grad=True)
        lengths = torch.tensor([frames if rank == 0 else 0], device=device)
        packed = perception.forward_sequence_packed(input_signal=raw_audio, input_signal_length=lengths)
        packed.data.float().sum().backward()

        assert raw_audio.grad is not None and torch.isfinite(raw_audio.grad).all()
        assert all(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in perception.parameters()
            if parameter.requires_grad
        )
        perception.zero_grad(set_to_none=True)
        empty_audio = torch.randn(1, 16, device=device, dtype=torch.bfloat16, requires_grad=True)
        empty = perception.forward_sequence_packed(
            input_signal=empty_audio,
            input_signal_length=torch.tensor([0], device=device),
        )
        empty.data.sum().backward()
        # With no valid samples, the packed feature stacker has no reason to retain
        # an autograd edge to the waveform. The distributed invariant is that every
        # trainable parameter still receives a zero gradient and reaches the same
        # FSDP collectives on every rank.
        assert all(parameter.grad is not None for parameter in perception.parameters() if parameter.requires_grad)

        perception.zero_grad(set_to_none=True)
        cp_audio = torch.randn(1, 24, device=device, dtype=torch.bfloat16)
        embeddings = encode_audio_with_cp_distribution(
            perception,
            cp_audio,
            torch.tensor([24], device=device),
            chunk_size_seconds=None,
            sampling_rate=1,
            cp_mesh=_WorldCpMesh(),
            fsdp_sync_group=dist.group.WORLD,
            sequence_packed=True,
            packed_cp_gather=True,
        )
        assert len(embeddings) == 1 and embeddings[0].shape[-1] == 24
        assert torch.isfinite(embeddings[0]).all()
        embeddings[0].float().sum().backward()
        assert all(parameter.grad is not None for parameter in perception.parameters() if parameter.requires_grad)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="Test requires 2 GPUs")
@pytest.mark.gpu
def test_canonical_pee_packed_perception_fsdp2_empty_rank_all_empty_and_cp(tmp_path):
    mp.spawn(
        _run_fsdp2_canonical_pee_test,
        args=(2, str(tmp_path / "canonical_pee_fsdp2_init")),
        nprocs=2,
        join=True,
    )


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="Test requires 2 GPUs")
@pytest.mark.gpu
@pytest.mark.parametrize("retain_packed_output_dropout_mask", [False, True])
def test_packed_perception_fsdp2_custom_forward_empty_rank_and_cp_gather(tmp_path, retain_packed_output_dropout_mask):
    mp.spawn(
        _run_fsdp2_packed_perception_test,
        args=(2, str(tmp_path / "fsdp2_init"), retain_packed_output_dropout_mask),
        nprocs=2,
        join=True,
    )


@pytest.mark.skipif(not dist.is_nccl_available() or torch.cuda.device_count() < 2, reason="Test requires 2 GPUs")
@pytest.mark.gpu
@pytest.mark.parametrize("cp_size", [1, 2])
def test_balanced_transformer_pee_matches_sharded_perception(tmp_path, cp_size):
    mp.spawn(
        _run_balanced_pee_test,
        args=(str(tmp_path / "balanced_pee_init"), "cuda", 2 // cp_size, cp_size, 1, 1),
        nprocs=2,
        join=True,
    )


@pytest.mark.unit
@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize(
    ("dp_size", "cp_size", "tp_size", "dp_replicas"),
    [(2, 1, 2, 1), (1, 2, 2, 1), (2, 2, 1, 1), (2, 2, 1, 2)],
)
def test_balanced_transformer_pee_with_parallel_subgroups(
    tmp_path, dp_size, cp_size, tp_size, dp_replicas, _cpu_forkserver_ready
):
    mp.start_processes(
        _run_balanced_pee_test,
        args=(str(tmp_path / "balanced_pee_subgroups"), "cpu", dp_size, cp_size, tp_size, dp_replicas),
        nprocs=4,
        join=True,
        start_method="forkserver" if _cpu_forkserver_ready else "spawn",
    )


def _run_balanced_pee_test(rank, init_file, device_type, dp_size, cp_size, tp_size, dp_replicas):
    world_size = dp_size * cp_size * tp_size
    device = torch.device(device_type, rank) if device_type == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    else:
        torch.set_num_threads(1)
    timeout = timedelta(seconds=45)
    backend = "gloo" if device.type == "cpu" else "nccl"
    dist.init_process_group(
        backend, init_method=f"file://{init_file}", rank=rank, world_size=world_size, timeout=timeout
    )
    balancer = ASRChunkBalancing()
    try:
        torch.manual_seed(0)
        if device.type == "cuda":
            strategy = AutomodelParallelStrategy(dp_size=dp_size, cp_size=cp_size)
            mesh, _ = strategy.create_device_mesh()
        else:
            mesh = init_device_mesh(
                "cpu",
                (dp_replicas, dp_size // dp_replicas, cp_size, tp_size),
                mesh_dim_names=("dp_replicate", "dp_shard", "cp", "tp"),
            )
            mesh["dp_replicate", "dp_shard"]._flatten("dp")
            mesh["dp_replicate", "dp_shard", "cp"]._flatten("dp_cp")
            mesh["dp_shard", "cp"]._flatten("dp_shard_cp")
        fsdp_mesh = get_perception_fsdp_mesh(mesh, use_native_layout=True)
        legacy_mesh = get_perception_fsdp_mesh(mesh)
        assert legacy_mesh.size() == dp_size
        reference = _make_balance_perception(device)
        perception = _make_balance_perception(device)
        reference.load_state_dict(perception.state_dict())
        reference = _fully_shard_perception(reference, fsdp_mesh, wrap_asr_layers=True)
        perception = _fully_shard_perception(perception, fsdp_mesh, wrap_asr_layers=True)
        balancer.setup_perception(perception, mesh, fsdp_mesh, sequence_packed=True)
        cp_mesh, _, _ = get_cp_mesh(mesh)
        sync_group = get_perception_fsdp_group(mesh, fsdp_mesh=fsdp_mesh)
        assert dist.get_process_group_ranks(sync_group) == list(range(rank % tp_size, world_size, tp_size))
        first_dp_rank = rank < cp_size * tp_size
        original_exchange = _ChunkExchange._exchange
        for uneven in (True, False, True):
            if uneven:
                # With CP there are three real rows, one padded row, and long chunks on CP rank zero.
                long_audio = [25600, 14400, 2400] if cp_size > 1 else [25600]
                samples = long_audio if first_dp_rank else [2400]
            else:
                samples = [2400] if first_dp_rank else []
            host_lengths = torch.tensor(samples, dtype=torch.long)
            lengths = host_lengths.to(device)
            cu_seqlens = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
            signal = torch.randn(sum(samples), generator=torch.Generator().manual_seed(1)).to(device)

            def encode(model):
                return encode_audio_with_cp_distribution(
                    model,
                    signal,
                    lengths,
                    audio_cu_seqlens=cu_seqlens,
                    chunk_size_seconds=None,
                    sampling_rate=16000,
                    cp_mesh=cp_mesh,
                    fsdp_sync_group=sync_group,
                    return_dummy_loss=True,
                    sequence_packed=True,
                    packed_cp_gather=True,
                )

            reference_out, ref_dummy = encode(reference)
            training_batches = iter([({"audio_lens": host_lengths}, 0, 0)])
            with (
                balancer.stage_batches(training_batches) as staged,
                patch.object(_ChunkExchange, "_exchange", autospec=True, side_effect=original_exchange) as exchange,
            ):
                next(staged)
                actual, dummy = encode(perception)
            balances = uneven and (dp_replicas == 1 or first_dp_rank)
            assert exchange.call_count == (2 if balances else 0)
            for got, want in zip(actual, reference_out, strict=True):
                torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)
                if tp_size > 1:
                    peers = [torch.empty_like(got) for _ in range(tp_size)]
                    dist.all_gather(peers, got.detach(), group=mesh["tp"].get_group())
                    torch.testing.assert_close(peers[0], peers[1], atol=0, rtol=0)
            if dummy is not None:
                assert ref_dummy is not None
                loss, expected_loss = dummy, ref_dummy
            else:
                assert ref_dummy is None
                loss = sum(row.square().sum() for row in actual)
                expected_loss = sum(row.square().sum() for row in reference_out)
            loss.backward()
            expected_loss.backward()
            for param, expected in zip(perception.parameters(), reference.parameters(), strict=True):
                assert (param.grad is None) == (expected.grad is None)
                if param.grad is not None:
                    torch.testing.assert_close(param.grad.to_local(), expected.grad.to_local(), atol=5e-5, rtol=5e-5)
            perception.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
    finally:
        balancer.close()
        dist.destroy_process_group()


def _make_balance_perception(device):
    encoder = build_toy_packed_pe_encoder(chunk_size_seconds=0.32).to(device)
    perception = AudioPerceptionModule.__new__(AudioPerceptionModule)
    torch.nn.Module.__init__(perception)
    perception.preprocessor = AudioToMelSpectrogramPreprocessor(
        sample_rate=16000, features=_MEL_FEATURES, dither=0.0
    ).to(device)
    perception._modules['encoder'] = encoder
    perception.modality_adapter = IdentityConnector()
    perception.proj = torch.nn.Linear(encoder.d_model, 24, device=device)
    perception.spec_augmentation = None
    perception.rote = None
    perception.set_activation_checkpointing(True)
    return perception.train()


_FORKSERVER_PRELOADED = False


def _noop_worker():
    return None


@pytest.fixture(scope="module")
def _cpu_forkserver_ready():
    """Start a clean single-threaded forkserver with this module preloaded once per shard."""
    global _FORKSERVER_PRELOADED
    if _FORKSERVER_PRELOADED:
        return True
    if "forkserver" not in mp.get_all_start_methods():
        return False
    if _mp_forkserver._forkserver._forkserver_pid is not None:
        return False
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload([__name__])
    env_overrides = {
        _FORKSERVER_PRELOAD_ENV: "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    previous = {key: os.environ.get(key) for key in env_overrides}
    os.environ.update(env_overrides)
    try:
        _mp_forkserver.ensure_running()
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    proc = ctx.Process(target=_noop_worker)
    proc.start()
    proc.join()
    if proc.exitcode != 0:
        return False
    _FORKSERVER_PRELOADED = True
    return True
