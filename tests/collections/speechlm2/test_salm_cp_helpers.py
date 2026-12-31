# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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
"""CPU-only tests for the CP-helper module.

The ``cp_size > 1`` path in ``encode_audio_with_cp_distribution`` requires
a real ``torch.distributed`` process group; it's exercised by the 2-GPU
smoke. These tests cover the fallback contracts that run on every machine
(``cp_mesh is None``, ``B_aud == 0``).
"""
import pytest
import torch

from nemo.collections.asr.parts.packed_sequence import pack_encoder_output
from nemo.collections.speechlm2.parts.cp_helpers import encode_audio_with_cp_distribution, get_cp_mesh


def test_get_cp_mesh_none():
    assert get_cp_mesh(None) == (None, 1, 0)


class _DummyCpDim:
    """Stand-in for ``device_mesh['cp']`` whose ``.size()`` is 1 (CP inactive)."""

    def size(self):
        return 1


class _DummyDeviceMesh:
    """Minimal ``DeviceMesh``-like object exposing only the bits ``get_cp_mesh`` reads."""

    def __init__(self, cp_size: int = 1, has_cp: bool = True):
        self.mesh_dim_names = ("dp", "cp", "tp") if has_cp else ("dp", "tp")
        self._cp_size = cp_size

    def __getitem__(self, key):
        if key == "cp":

            class _Dim:
                def __init__(self, size):
                    self._size = size

                def size(self):
                    return self._size

            return _Dim(self._cp_size)
        raise KeyError(key)


def test_get_cp_mesh_cp_size_one():
    assert get_cp_mesh(_DummyDeviceMesh(cp_size=1)) == (None, 1, 0)


def test_get_cp_mesh_no_cp_dim():
    assert get_cp_mesh(_DummyDeviceMesh(has_cp=False)) == (None, 1, 0)


class _PerceptionStub:
    """Stand-in for ``self.perception``: returns a deterministic embedding per audio."""

    def __init__(self, hidden_size: int = 4):
        self.hidden_size = hidden_size
        self.spk_targets_calls = []

    def __call__(self, *, input_signal, input_signal_length, spk_targets=None):
        self.spk_targets_calls.append(None if spk_targets is None else spk_targets.detach().clone())
        # Pretend each audio of length L produces L // 2 frames of embeddings;
        # encode the row index into the first column so we can verify ordering.
        B, T = input_signal.shape
        if B == 0:
            return torch.zeros(0, 0, self.hidden_size, dtype=torch.float32), input_signal_length
        # Frame count per row scales with audio_lens.
        out_lens = (input_signal_length // 2).clamp(min=1)
        max_out = int(out_lens.max().item())
        embs = torch.zeros(B, max_out, self.hidden_size, dtype=torch.float32)
        for i in range(B):
            embs[i, : int(out_lens[i].item()), 0] = float(i)  # marker
        return embs, out_lens


def test_encode_audio_no_cp_returns_unpadded_list():
    perception = _PerceptionStub(hidden_size=4)
    audios = torch.zeros(3, 1600, dtype=torch.float32)
    audio_lens = torch.tensor([800, 1200, 1600], dtype=torch.long)
    embs = encode_audio_with_cp_distribution(
        perception,
        audios,
        audio_lens,
        chunk_size_seconds=None,
        sampling_rate=16000,
        cp_mesh=None,
    )
    # 3 audios → 3 embedding tensors with row-specific lengths.
    assert len(embs) == 3
    assert perception.spk_targets_calls[-1] is None
    expected_lens = [400, 600, 800]
    for i, e in enumerate(embs):
        assert e.shape == (expected_lens[i], 4)
        # Marker preserved.
        assert torch.all(e[:, 0] == float(i))


def test_encode_audio_empty_batch_returns_empty():
    perception = _PerceptionStub()
    audios = torch.zeros(0, 1600, dtype=torch.float32)
    audio_lens = torch.zeros(0, dtype=torch.long)
    embs = encode_audio_with_cp_distribution(
        perception,
        audios,
        audio_lens,
        chunk_size_seconds=None,
        sampling_rate=16000,
        cp_mesh=None,
    )
    assert embs == []


def test_encode_audio_no_cp_forwards_spk_targets():
    perception = _PerceptionStub(hidden_size=4)
    audios = torch.zeros(2, 1600, dtype=torch.float32)
    audio_lens = torch.tensor([800, 1600], dtype=torch.long)
    spk_targets = torch.arange(16, dtype=torch.float32).reshape(2, 4, 2)
    encode_audio_with_cp_distribution(
        perception,
        audios,
        audio_lens,
        chunk_size_seconds=None,
        sampling_rate=16000,
        cp_mesh=None,
        spk_targets=spk_targets,
    )
    assert torch.equal(perception.spk_targets_calls[-1], spk_targets)


class _FakeCpMesh:
    def size(self):
        return 2

    def get_group(self):
        return "fake-cp-group"


class _TrainablePerceptionStub(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(2.0))
        self.num_calls = 0
        self.last_input_signal_shape = None
        self.last_input_signal_length = None
        self.spk_targets_calls = []
        self.supports_sequence_packed_output = True
        self.sequence_packed_calls = 0

    def forward(self, *, input_signal, input_signal_length, spk_targets=None):
        self.num_calls += 1
        self.last_input_signal_shape = tuple(input_signal.shape)
        self.last_input_signal_length = input_signal_length.detach().cpu().tolist()
        self.spk_targets_calls.append(None if spk_targets is None else spk_targets.detach().clone())
        B = input_signal.shape[0]
        embs = input_signal[:, : max(1, min(2, input_signal.shape[1]))].unsqueeze(-1) * self.scale
        lens = torch.full((B,), embs.shape[1], dtype=input_signal_length.dtype, device=input_signal_length.device)
        return embs, lens

    def forward_sequence_packed(self, **kwargs):
        self.sequence_packed_calls += 1
        cu_seqlens = kwargs.pop("input_signal_cu_seqlens", None)
        if cu_seqlens is not None:
            offsets = cu_seqlens.tolist()
            rows = [
                kwargs["input_signal"][offsets[row] : offsets[row + 1]]
                for row in range(kwargs["input_signal_length"].numel())
            ]
            kwargs["input_signal"] = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
        embs, lens = self.forward(**kwargs)
        return pack_encoder_output(embs, lens)


def test_encode_audio_cp_distribution_preserves_local_autograd(monkeypatch):
    perception = _TrainablePerceptionStub()
    audios = torch.tensor([[1.0, 2.0, 0.0], [3.0, 4.0, 0.0]])
    audio_lens = torch.tensor([3, 3], dtype=torch.long)

    def fake_all_gather(local_stack, group):
        assert group == "fake-cp-group"
        remote_stack = torch.zeros_like(local_stack)
        return (local_stack, remote_stack)

    def fake_lens_all_gather(gathered_lens, local_lens, group):
        assert group == "fake-cp-group"
        gathered_lens[0].copy_(local_lens)
        gathered_lens[1].fill_(2)

    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.get_rank", lambda group: 0)
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.get_backend", lambda group: "nccl")
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.all_gather", fake_lens_all_gather)
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.differentiable_all_gather", fake_all_gather)
    spk_targets = torch.arange(8, dtype=torch.float32).reshape(2, 2, 2)

    embs = encode_audio_with_cp_distribution(
        perception,
        audios,
        audio_lens,
        chunk_size_seconds=None,
        sampling_rate=16000,
        cp_mesh=_FakeCpMesh(),
        spk_targets=spk_targets,
    )

    assert torch.equal(perception.spk_targets_calls[-1], spk_targets[:1])
    assert embs[0].requires_grad
    embs[0].sum().backward()
    assert perception.scale.grad is not None
    assert perception.scale.grad.item() == pytest.approx(3.0)


def test_encode_audio_empty_rank_runs_dummy_when_fsdp_group_has_audio(monkeypatch):
    perception = _TrainablePerceptionStub()
    audios = torch.zeros(0, 1600, dtype=torch.float32)
    audio_lens = torch.zeros(0, dtype=torch.long)
    all_reduce_calls = []

    def fake_all_reduce(tensor, op=None, group=None):
        all_reduce_calls.append((int(tensor.item()), group))
        tensor.fill_(1)

    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.is_available", lambda: True)
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.is_initialized", lambda: True)
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.all_reduce", fake_all_reduce)

    embs, dummy_audio_loss = encode_audio_with_cp_distribution(
        perception,
        audios,
        audio_lens,
        chunk_size_seconds=None,
        sampling_rate=16000,
        cp_mesh=None,
        fsdp_sync_group="fake-fsdp-group",
        return_dummy_loss=True,
    )

    assert embs == []
    assert perception.num_calls == 1
    assert perception.last_input_signal_shape == (1, 16000)
    assert perception.last_input_signal_length == [16000]
    assert all_reduce_calls == [(0, "fake-fsdp-group")]
    assert dummy_audio_loss is not None
    assert dummy_audio_loss.requires_grad
    assert dummy_audio_loss.item() == pytest.approx(0.0)
    dummy_audio_loss.backward()
    assert perception.scale.grad is not None
    assert perception.scale.grad.item() == pytest.approx(0.0)


def test_encode_audio_empty_rank_skips_dummy_when_fsdp_group_has_no_audio(monkeypatch):
    perception = _TrainablePerceptionStub()
    audios = torch.zeros(0, 1600, dtype=torch.float32)
    audio_lens = torch.zeros(0, dtype=torch.long)
    all_reduce_calls = []

    def fake_all_reduce(tensor, op=None, group=None):
        all_reduce_calls.append((int(tensor.item()), group))

    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.is_available", lambda: True)
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.is_initialized", lambda: True)
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.all_reduce", fake_all_reduce)

    embs, dummy_audio_loss = encode_audio_with_cp_distribution(
        perception,
        audios,
        audio_lens,
        chunk_size_seconds=None,
        sampling_rate=16000,
        cp_mesh=None,
        fsdp_sync_group="fake-fsdp-group",
        return_dummy_loss=True,
    )

    assert embs == []
    assert perception.num_calls == 0
    assert all_reduce_calls == [(0, "fake-fsdp-group")]
    assert dummy_audio_loss is None


def test_encode_audio_nonempty_rank_participates_in_fsdp_audio_probe(monkeypatch):
    perception = _TrainablePerceptionStub()
    audios = torch.tensor([[1.0, 2.0, 0.0]])
    audio_lens = torch.tensor([3], dtype=torch.long)
    all_reduce_calls = []

    def fake_all_reduce(tensor, op=None, group=None):
        all_reduce_calls.append((int(tensor.item()), group))

    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.is_available", lambda: True)
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.is_initialized", lambda: True)
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.all_reduce", fake_all_reduce)

    embs, dummy_audio_loss = encode_audio_with_cp_distribution(
        perception,
        audios,
        audio_lens,
        chunk_size_seconds=None,
        sampling_rate=16000,
        cp_mesh=None,
        fsdp_sync_group="fake-fsdp-group",
        return_dummy_loss=True,
    )

    assert len(embs) == 1
    assert perception.num_calls == 1
    assert all_reduce_calls == [(1, "fake-fsdp-group")]
    assert dummy_audio_loss is None


def test_sequence_packed_cp_uses_flat_gather_and_preserves_local_autograd(monkeypatch):
    perception = _TrainablePerceptionStub()
    audios = torch.tensor([[1.0, 2.0, 0.0], [3.0, 4.0, 0.0]])
    audio_lens = torch.tensor([3, 3], dtype=torch.long)
    gathered_shapes = []

    def fake_all_gather(local_flat, group):
        assert group == "fake-cp-group"
        gathered_shapes.append(tuple(local_flat.shape))
        return (local_flat, torch.full_like(local_flat, 7.0))

    def fake_lens_all_gather(gathered_lens, local_lens, group):
        assert group == "fake-cp-group"
        gathered_lens[0].copy_(local_lens)
        gathered_lens[1].copy_(local_lens)

    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.get_rank", lambda group: 0)
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.get_backend", lambda group: "nccl")
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.all_gather", fake_lens_all_gather)
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.differentiable_all_gather", fake_all_gather)

    embs = encode_audio_with_cp_distribution(
        perception,
        audios,
        audio_lens,
        chunk_size_seconds=None,
        sampling_rate=16000,
        cp_mesh=_FakeCpMesh(),
        sequence_packed=True,
        packed_cp_gather=True,
    )

    assert perception.sequence_packed_calls == 1
    assert gathered_shapes == [(2, 1)]
    assert len(embs) == 2
    torch.testing.assert_close(embs[1], torch.full((2, 1), 7.0))
    embs[0].sum().backward()
    assert perception.scale.grad.item() == pytest.approx(3.0)


def test_packed_waveform_cp_slices_before_local_frontend(monkeypatch):
    perception = _TrainablePerceptionStub()
    audios = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    audio_lens = torch.tensor([2, 5], dtype=torch.long)
    audio_cu_seqlens = torch.tensor([0, 2, 7], dtype=torch.long)

    def fake_all_gather(local_flat, group):
        return (local_flat, torch.zeros_like(local_flat))

    def fake_lens_all_gather(gathered_lens, local_lens, group):
        gathered_lens[0].copy_(local_lens)
        gathered_lens[1].copy_(local_lens)

    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.get_rank", lambda group: 0)
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.get_backend", lambda group: "nccl")
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.all_gather", fake_lens_all_gather)
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.differentiable_all_gather", fake_all_gather)

    embs = encode_audio_with_cp_distribution(
        perception,
        audios,
        audio_lens,
        audio_cu_seqlens=audio_cu_seqlens,
        chunk_size_seconds=None,
        sampling_rate=16000,
        cp_mesh=_FakeCpMesh(),
        sequence_packed=True,
        packed_cp_gather=True,
    )

    assert perception.last_input_signal_shape == (1, 2)
    assert perception.last_input_signal_length == [2]
    assert len(embs) == 2


def test_packed_waveform_cp_cuts_speaker_targets_to_the_local_rows(monkeypatch):
    """A rank pads its packed audio to its own rows only, so its speaker targets get the same width."""
    perception = _TrainablePerceptionStub()
    audios = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    audio_lens = torch.tensor([2, 5], dtype=torch.long)
    audio_cu_seqlens = torch.tensor([0, 2, 7], dtype=torch.long)
    spk_targets = torch.arange(20, dtype=torch.float32).reshape(2, 5, 2)
    spk_target_lengths = torch.tensor([2, 5], dtype=torch.long)

    def fake_all_gather(local_stack, group):
        return (local_stack, torch.zeros_like(local_stack))

    def fake_lens_all_gather(gathered_lens, local_lens, group):
        gathered_lens[0].copy_(local_lens)
        gathered_lens[1].copy_(local_lens)

    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.get_rank", lambda group: 0)
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.dist.all_gather", fake_lens_all_gather)
    monkeypatch.setattr("nemo.collections.speechlm2.parts.cp_helpers.differentiable_all_gather", fake_all_gather)

    encode_audio_with_cp_distribution(
        perception,
        audios,
        audio_lens,
        audio_cu_seqlens=audio_cu_seqlens,
        chunk_size_seconds=None,
        sampling_rate=16000,
        cp_mesh=_FakeCpMesh(),
        spk_targets=spk_targets,
        spk_target_lengths=spk_target_lengths,
    )

    assert perception.last_input_signal_shape == (1, 2)
    assert torch.equal(perception.spk_targets_calls[-1], spk_targets[:1, :2])
