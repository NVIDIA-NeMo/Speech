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

"""Capacity mode of the packed path: fixed-size buffers, bounded metadata, no host read, same results."""

import copy
import random

import pytest
import torch
from functorch.compile import aot_function

from torch._inductor import config as inductor_config
from torch._inductor.compile_fx import compile_fx_inner
from torch._inductor.decomposition import select_decomp_table

from nemo.collections.asr.losses.ctc import CTCLoss
from nemo.collections.asr.modules import ConformerEncoder, ConvASRDecoder, TransformerEncoder
from nemo.collections.asr.modules import transformer_encoder_utils as transformer_encoder_utils_module
from nemo.collections.asr.modules.audio_preprocessing import AudioToMelSpectrogramPreprocessor
from nemo.collections.asr.modules.transformer.transformer_decoders import TransformerDecoder
from nemo.collections.asr.parts.packed_sequence import (
    PackedCapacity,
    PackedEncoderActivations,
    lengths_to_cu_seqlens,
    packed_encoder_position_ids,
    packed_slot_layout,
    unpack_encoder_output,
)
from nemo.collections.asr.parts.submodules import packed_attention as packed_attention_module
from nemo.collections.asr.parts.submodules.batchnorm import replace_bn_with_fused_bn_all
from nemo.collections.asr.parts.submodules.broadcast_dropout import BroadcastDropout
from nemo.collections.asr.parts.submodules.conformer_modules import packed_depthwise_conv_kernel_available
from nemo.collections.asr.parts.submodules.multi_head_attention import RotaryPositionalEncoding
from nemo.collections.asr.parts.submodules.packed_attention import (
    PackedAttentionContext,
    packed_attention,
    packed_cross_attention,
)
from nemo.collections.asr.parts.submodules.spectr_augment import SpecAugment, SpecCutout
from nemo.core.utils.optional_libs import TRITON_AVAILABLE

SAMPLE_RATE = 16_000


def _preprocessor():
    return AudioToMelSpectrogramPreprocessor(
        sample_rate=SAMPLE_RATE,
        features=16,
        n_fft=512,
        window_size=0.025,
        window_stride=0.01,
        normalize={
            "_target_": "nemo.collections.asr.parts.submodules.batchnorm.MaskedBatchNorm1d",
            "affine": False,
            "eps": 1e-3,
        },
        dither=0.0,
        pad_to=0,
    )


def _encoder(n_layers=2, subsampling_factor=4, **overrides):
    return ConformerEncoder(
        **overrides,
        feat_in=16,
        n_layers=n_layers,
        d_model=16,
        n_heads=2,
        ff_expansion_factor=2,
        subsampling="striding",
        subsampling_factor=subsampling_factor,
        subsampling_conv_channels=4,
        conv_kernel_size=5,
        self_attention_model="rel_pos",
        dropout=0.0,
        dropout_pre_encoder=0.0,
        dropout_emb=0.0,
        dropout_att=0.0,
    )


def _waveforms(lengths, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(int(sum(lengths)), generator=generator, dtype=torch.float64) * 0.1


def _dynamic_batch(audio, lengths):
    lengths = torch.tensor(lengths, dtype=torch.int64)
    cu_seqlens = torch.nn.functional.pad(lengths.cumsum(0), (1, 0)).to(torch.int32)
    return audio, lengths, cu_seqlens


def _bounded_features(features: PackedEncoderActivations, capacity: PackedCapacity, rows: int, bound: int):
    """The content of dynamic packed features in a capacity buffer, as the bounded featurizer lays it out."""
    data = torch.zeros((rows, features.data.shape[1]), dtype=features.data.dtype)
    data[: features.data.shape[0]] = features.data
    lengths = torch.zeros(capacity.num_utterances, dtype=torch.int64)
    lengths[: features.lengths.numel()] = features.lengths
    cu_seqlens = torch.nn.functional.pad(lengths.cumsum(0), (1, 0)).to(torch.int32)
    return PackedEncoderActivations(data, lengths, cu_seqlens, max_seqlen=bound, bounded=True)


def _bounded_batch(audio, lengths, capacity: PackedCapacity):
    """The same batch in capacity buffers: zero samples after the content, zero-length utterance slots."""
    buffer = torch.zeros(capacity.samples, dtype=audio.dtype)
    buffer[: audio.numel()] = audio
    padded_lengths = torch.zeros(capacity.num_utterances, dtype=torch.int64)
    padded_lengths[: len(lengths)] = torch.tensor(lengths)
    cu_seqlens = torch.nn.functional.pad(padded_lengths.cumsum(0), (1, 0)).to(torch.int32)
    return buffer, padded_lengths, cu_seqlens


# feature frames per utterance, and the encoder frames after the 4x subsampling
CASES = {
    "several": ([128, 3, 50], [32, 1, 13]),
    "single_frame": ([3], [1]),
    "empty": ([], []),
}


def _same_features_on(lengths, slots, rows, device):
    """Dynamic features and the same content in a buffer of ``rows`` frames and ``slots`` utterances."""
    generator = torch.Generator().manual_seed(5)
    longest = max(lengths, default=0)
    lengths = torch.tensor(lengths, dtype=torch.int64)
    data = torch.randn(int(lengths.sum()), 16, generator=generator)
    dynamic = PackedEncoderActivations(
        data.to(device), lengths.to(device), lengths_to_cu_seqlens(lengths).to(device), max_seqlen=longest
    )
    buffer = torch.full((rows, 16), 1e3)  # the slack rows hold no zeros
    buffer[: data.shape[0]] = data
    slot_lengths = torch.zeros(slots, dtype=torch.int64)
    slot_lengths[: lengths.numel()] = lengths
    bounded = PackedEncoderActivations(
        buffer.to(device),
        slot_lengths.to(device),
        lengths_to_cu_seqlens(slot_lengths).to(device),
        max_seqlen=160,
        bounded=True,
    )
    return dynamic, bounded


def _check_bounded_equals_dynamic(case, device, momentum=0.1, batch_norm_bias=True):
    """Bounded against dynamic in float32 training: outputs, gradients and the batch norm state."""
    lengths, encoder_lengths = CASES[case]
    dynamic, bounded = _same_features_on(lengths, slots=5, rows=256, device=device)
    torch.manual_seed(6)
    encoder_a = _encoder().train()
    encoder_b = _encoder().train()
    if not batch_norm_bias:
        for encoder in (encoder_a, encoder_b):
            for layer in encoder.layers:
                layer.conv.batch_norm = torch.nn.BatchNorm1d(16, bias=False)
    encoder_a, encoder_b = encoder_a.to(device), encoder_b.to(device)
    encoder_b.load_state_dict(encoder_a.state_dict())
    for encoder in (encoder_a, encoder_b):
        for layer in encoder.layers:
            layer.conv.batch_norm.momentum = momentum

    dyn_encoded = encoder_a.forward_sequence_packed(dynamic)
    encoded = encoder_b.forward_sequence_packed(bounded)
    valid = sum(encoder_lengths)
    assert dyn_encoded.lengths.tolist() == encoder_lengths
    assert encoded.lengths.tolist() == encoder_lengths + [0] * (5 - len(lengths))
    assert encoded.data.shape[0] > valid and torch.isfinite(encoded.data).all()
    torch.testing.assert_close(encoded.data[:valid], dyn_encoded.data, atol=1e-5, rtol=1e-4)

    weights = torch.randn(valid, 16, device=device)
    (dyn_encoded.data * weights).sum().backward()
    (encoded.data[:valid] * weights).sum().backward()
    difference, norm = 0.0, 0.0
    for (name, parameter), (_, reference) in zip(encoder_b.named_parameters(), encoder_a.named_parameters()):
        # without utterances the gradients are zero, and present
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        difference += float((parameter.grad - reference.grad).double().square().sum())
        norm += float(reference.grad.double().square().sum())
    # summed over all parameters: some gradients (the depthwise bias before the batch norm) are rounding noise.
    # On CUDA the channels-last subsampling convolutions round differently on the bounded batch's longer slot axis:
    # 3e-4 of one weight gradient in float32, 1e-15 in float64.
    tolerance = 1e-7 if device == "cuda" else 1e-8
    assert difference <= tolerance * norm, (difference, norm)
    expected = {name: buffer for name, buffer in encoder_a.named_buffers() if "batch_norm" in name}
    # a batch counts when it has the two frames of a variance estimate (see masked_batch_norm)
    counted = int(valid > 1)
    assert all(int(buffer) == counted for name, buffer in expected.items() if name.endswith("num_batches_tracked"))
    for name, buffer in encoder_b.named_buffers():
        if name in expected:
            torch.testing.assert_close(buffer, expected[name], atol=1e-6, rtol=1e-4, msg=name)


def _check_ctc_counts_the_utterances_in_use(reduction, device, dtype):
    """An unused slot between the utterances: the means are those of the dynamic batch of the two utterances."""
    generator = torch.Generator().manual_seed(7)
    lengths = torch.tensor([9, 14])
    log_probs = torch.randn(23, 5, generator=generator, dtype=torch.float64).log_softmax(-1).to(device, dtype)
    targets = torch.tensor([[1, 2, 3], [3, 3, 1]])
    target_lengths = torch.tensor([3, 3])
    dynamic = PackedEncoderActivations(
        log_probs, lengths.to(device), lengths_to_cu_seqlens(lengths).to(device), max_seqlen=14
    )
    slot_lengths = torch.tensor([9, 0, 14, 0, 0])
    bounded = PackedEncoderActivations(
        torch.cat([log_probs, log_probs.new_full((6, 5), 7.0)]),
        slot_lengths.to(device),
        lengths_to_cu_seqlens(slot_lengths).to(device),
        max_seqlen=20,
        bounded=True,
    )
    bounded_targets = torch.zeros((5, 4), dtype=torch.long)
    bounded_targets[[0, 2], :3] = targets
    bounded_target_lengths = torch.tensor([3, 0, 3, 0, 0])
    loss = CTCLoss(num_classes=4, reduction=reduction, zero_infinity=True)
    expected = loss.forward_packed(dynamic, targets, target_lengths)
    actual = loss.forward_packed(bounded, bounded_targets, bounded_target_lengths)
    if reduction == "none":
        assert actual[[1, 3, 4]].abs().sum() == 0
        actual = actual[[0, 2]]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


class TestPackedCapacityMode:
    """Bounded buffers reproduce the dynamic packed path at the content rows, through features, encoder and loss."""

    lengths = [9_000, 4_100, 12_480]
    capacity = PackedCapacity(num_utterances=5, samples=32_000, max_samples=16_000)

    def _run(self, preprocessor, encoder, loss, audio, lengths, cu_seqlens, capacity, targets, target_lengths):
        features = preprocessor.forward_packed(audio, lengths, cu_seqlens, capacity=capacity)
        encoded = encoder.forward_sequence_packed(features)
        log_probs = torch.log_softmax(
            encoded.data @ torch.ones(encoded.data.shape[1], 7, dtype=encoded.data.dtype) * 0.1
            + torch.arange(7, dtype=encoded.data.dtype) * 0.01,
            dim=-1,
        )
        losses = loss.forward_packed(encoded.with_data(log_probs), targets, target_lengths)
        return features, encoded, losses

    def test_bounded_equals_dynamic(self):
        torch.manual_seed(0)
        preprocessor = _preprocessor().double().train()
        encoder = _encoder().double().train()
        loss = CTCLoss(num_classes=6, reduction="none", zero_infinity=True)
        audio = _waveforms(self.lengths)
        targets = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0], [2, 2, 1, 3]])
        target_lengths = torch.tensor([3, 2, 4])

        dynamic = self._run(
            preprocessor, encoder, loss, *_dynamic_batch(audio, self.lengths), None, targets, target_lengths
        )
        # the running statistics moved in the first pass; reset them so both passes see the same state
        for module in (preprocessor, encoder):
            for name, buffer in module.named_buffers():
                if name.endswith("running_mean"):
                    buffer.zero_()
                elif name.endswith("running_var"):
                    buffer.fill_(1.0)
                elif name.endswith("num_batches_tracked"):
                    buffer.zero_()
        bounded_targets = torch.zeros((self.capacity.num_utterances, 6), dtype=torch.long)
        bounded_targets[:3, :4] = targets
        bounded_target_lengths = torch.zeros(self.capacity.num_utterances, dtype=torch.long)
        bounded_target_lengths[:3] = target_lengths
        bounded = self._run(
            preprocessor,
            encoder,
            loss,
            *_bounded_batch(audio, self.lengths, self.capacity),
            self.capacity,
            bounded_targets,
            bounded_target_lengths,
        )

        dyn_features, dyn_encoded, dyn_losses = dynamic
        features, encoded, losses = bounded
        assert features.bounded and encoded.bounded
        frames_capacity, frame_bound = preprocessor.featurizer.packed_frame_capacity(self.capacity)
        assert features.data.shape == (frames_capacity, 16) and features.max_seqlen == frame_bound
        spectrum = preprocessor.featurizer.forward_packed(
            *_bounded_batch(audio, self.lengths, self.capacity), linear_spec=True, capacity=self.capacity
        )
        assert spectrum.bounded and spectrum.data.shape[0] == frames_capacity
        assert features.lengths[:3].tolist() == dyn_features.lengths.tolist() and features.lengths[3:].tolist() == [
            0,
            0,
        ]
        content = int(dyn_features.cu_seqlens[-1])
        # the featurizer runs in float32; the STFT over the longer guard buffer rounds differently
        torch.testing.assert_close(features.data[:content], dyn_features.data, atol=2e-5, rtol=1e-4)
        assert torch.isfinite(features.data).all()

        assert encoded.lengths[:3].tolist() == dyn_encoded.lengths.tolist()
        assert encoded.max_seqlen >= dyn_encoded.max_seqlen
        assert encoded.data.shape[0] >= int(encoded.cu_seqlens[-1])
        encoded_content = int(dyn_encoded.cu_seqlens[-1])
        torch.testing.assert_close(encoded.data[:encoded_content], dyn_encoded.data, atol=1e-3, rtol=1e-3)
        assert torch.isfinite(encoded.data).all()
        torch.testing.assert_close(losses[:3], dyn_losses, atol=1e-3, rtol=1e-3)
        assert torch.isfinite(losses).all()

        # the same features in a capacity buffer: the encoder and the loss agree exactly (float64)
        encoder.eval()
        with torch.no_grad():
            dyn_again = encoder.forward_sequence_packed(dyn_features)
            same = _bounded_features(dyn_features, self.capacity, frames_capacity, frame_bound)
            again = encoder.forward_sequence_packed(same)
        torch.testing.assert_close(again.data[:encoded_content], dyn_again.data, atol=1e-9, rtol=1e-9)
        assert torch.isfinite(again.data).all()

        # the padded view of a bounded batch drops the slack rows
        padded = unpack_encoder_output(encoded)
        assert padded.shape == (self.capacity.num_utterances, encoded.max_seqlen, 16)
        first = int(encoded.lengths[0])
        torch.testing.assert_close(padded[0, :first], encoded.data[:first])
        assert padded[3:].abs().sum() == 0

    def test_bounded_gradients_equal_dynamic(self):
        torch.manual_seed(1)
        preprocessor = _preprocessor().double().train()
        audio = _waveforms(self.lengths, seed=3)
        encoder_a = _encoder().double().train()
        encoder_b = _encoder().double().train()
        encoder_b.load_state_dict(encoder_a.state_dict())
        loss = CTCLoss(num_classes=6, reduction="sum", zero_infinity=True)
        targets = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0], [2, 2, 1, 3]])
        target_lengths = torch.tensor([3, 2, 4])

        with torch.no_grad():
            dyn_features = preprocessor.forward_packed(*_dynamic_batch(audio, self.lengths))
            rows, bound = preprocessor.featurizer.packed_frame_capacity(self.capacity)
            features = _bounded_features(dyn_features, self.capacity, rows, bound)
        head = torch.randn(16, 7, dtype=torch.float64) * 0.1

        dyn_encoded = encoder_a.forward_sequence_packed(dyn_features)
        dyn_loss = loss.forward_packed(
            dyn_encoded.with_data(torch.log_softmax(dyn_encoded.data @ head, dim=-1)), targets, target_lengths
        )
        dyn_loss.backward()

        bounded_targets = torch.zeros((self.capacity.num_utterances, 6), dtype=torch.long)
        bounded_targets[:3, :4] = targets
        bounded_target_lengths = torch.zeros(self.capacity.num_utterances, dtype=torch.long)
        bounded_target_lengths[:3] = target_lengths
        encoded = encoder_b.forward_sequence_packed(features)
        bounded_loss = loss.forward_packed(
            encoded.with_data(torch.log_softmax(encoded.data @ head, dim=-1)), bounded_targets, bounded_target_lengths
        )
        bounded_loss.backward()

        torch.testing.assert_close(bounded_loss, dyn_loss, atol=1e-7, rtol=1e-7)
        for (name, parameter), (_, reference) in zip(encoder_b.named_parameters(), encoder_a.named_parameters()):
            if reference.grad is None:
                assert parameter.grad is None or parameter.grad.abs().sum() == 0, name
                continue
            assert torch.isfinite(parameter.grad).all(), name
            torch.testing.assert_close(parameter.grad, reference.grad, atol=1e-7, rtol=1e-6, msg=name)
        # the running statistics of the batch norms moved over the content rows only
        buffers = dict(encoder_a.named_buffers())
        assert any(name.endswith("running_mean") and buffer.abs().sum() > 0 for name, buffer in buffers.items())
        for name, buffer in encoder_b.named_buffers():
            torch.testing.assert_close(buffer, buffers[name], atol=1e-9, rtol=1e-9, msg=name)

    def _same_features(self):
        preprocessor = _preprocessor().double().train()
        with torch.no_grad():
            dyn_features = preprocessor.forward_packed(*_dynamic_batch(_waveforms(self.lengths), self.lengths))
        rows, bound = preprocessor.featurizer.packed_frame_capacity(self.capacity)
        return dyn_features, _bounded_features(dyn_features, self.capacity, rows, bound)

    @torch.no_grad()
    def test_bounded_refuses_converted_batch_norm(self):
        """A converted SyncBatchNorm takes batch statistics over the processes, which capacity mode does not cover."""
        dyn_features, features = self._same_features()
        encoder = torch.nn.SyncBatchNorm.convert_sync_batchnorm(_encoder().double()).train()
        encoder.forward_sequence_packed(dyn_features)
        with pytest.raises(NotImplementedError, match="SyncBatchNorm"):
            encoder.forward_sequence_packed(features)
        # no batch statistics once the norms are frozen
        for layer in encoder.layers:
            layer.conv.batch_norm.eval()
        encoder.forward_sequence_packed(features)

    @torch.no_grad()
    @pytest.mark.parametrize("norm", ["frozen", "fused", "no_running_stats"])
    def test_bounded_equals_dynamic_by_norm_mode(self, norm):
        """The norm's own mode decides: running statistics or an affine take every row, batch statistics the content."""
        dyn_features, features = self._same_features()
        encoder = _encoder().double().train()
        if norm == "frozen":
            for layer in encoder.layers:
                layer.conv.batch_norm.eval()
        elif norm == "fused":
            replace_bn_with_fused_bn_all(encoder)
        else:
            for layer in encoder.layers:
                layer.conv.batch_norm = torch.nn.BatchNorm1d(16, track_running_stats=False).double()
            encoder.eval()
        dynamic = encoder.forward_sequence_packed(dyn_features)
        bounded = encoder.forward_sequence_packed(features)
        torch.testing.assert_close(bounded.data[: dynamic.data.shape[0]], dynamic.data, atol=1e-9, rtol=1e-9)
        for name, buffer in encoder.named_buffers():
            if name.endswith("num_batches_tracked"):
                assert buffer == 0, name

    @torch.no_grad()
    def test_bounded_equals_dynamic_limited_context(self):
        """The slack rows have no keys under a limited attention context either."""
        dyn_features, features = self._same_features()
        encoder = _encoder(att_context_size=[3, 2]).double().eval()
        dynamic = encoder.forward_sequence_packed(dyn_features)
        bounded = encoder.forward_sequence_packed(features)
        torch.testing.assert_close(bounded.data[: dynamic.data.shape[0]], dynamic.data, atol=1e-9, rtol=1e-9)
        assert torch.isfinite(bounded.data).all()

    @torch.no_grad()
    def test_bounded_refuses_utterance_norms(self):
        """Instance and group normalization index the rows by utterance, which the slack rows have none of."""
        dyn_features, features = self._same_features()
        encoder = _encoder(conv_norm_type="instance_norm").double().eval()
        encoder.forward_sequence_packed(dyn_features)
        with pytest.raises(NotImplementedError, match="capacity-mode"):
            encoder.forward_sequence_packed(features)

    def test_batch_means_count_the_utterances_in_use(self):
        """The CTC batch means of a bounded batch divide by the utterances with frames, not by the slots."""
        torch.manual_seed(4)
        lengths = torch.tensor([6, 4, 0, 0], dtype=torch.int64)
        cu_seqlens = torch.nn.functional.pad(lengths.cumsum(0), (1, 0)).to(torch.int32)
        log_probs = torch.log_softmax(torch.randn(12, 5, dtype=torch.float64), dim=-1)
        bounded = PackedEncoderActivations(log_probs, lengths, cu_seqlens, max_seqlen=6, bounded=True)
        dynamic = PackedEncoderActivations(log_probs[:10].clone(), lengths[:2], cu_seqlens[:3], max_seqlen=6)
        targets = torch.tensor([[1, 2, 0], [3, 0, 0], [0, 0, 0], [0, 0, 0]])
        target_lengths = torch.tensor([2, 1, 0, 0])
        for reduction in ("mean_batch", "mean", "mean_volume", "sum"):
            loss = CTCLoss(num_classes=4, reduction=reduction, zero_infinity=True)
            expected = loss.forward_packed(dynamic, targets[:2], target_lengths[:2])
            actual = loss.forward_packed(bounded, targets, target_lengths)
            torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9, msg=reduction)

    def test_slot_layout_and_context_bounds(self):
        lengths = torch.tensor([5, 0, 3, 0], dtype=torch.int64)
        cu_seqlens = torch.nn.functional.pad(lengths.cumsum(0), (1, 0)).to(torch.int32)
        data = torch.zeros(12, 2)
        packed = PackedEncoderActivations(data, lengths, cu_seqlens, max_seqlen=6, bounded=True)
        layout = packed_slot_layout(packed, alignment=2, gap=3)
        assert layout.total_slots == 12 + 4 * (3 + 1) + 2
        assert layout.token_valid.tolist() == [True] * 8 + [False] * 4
        assert layout.token_slots[8:].tolist() == [layout.total_slots - 1] * 4
        assert layout.token_slots[:5].tolist() == list(range(5))
        # the empty slot still owns its gap, the third utterance starts after it: slots 8 + 4 = 12, 13, 14
        assert layout.slot_offsets.tolist() == [0, 8, 12, 18]
        assert layout.token_slots[5:8].tolist() == [12, 13, 14]
        # the rows after the valid tokens get position zero
        assert packed_encoder_position_ids(packed).tolist() == [0, 1, 2, 3, 4, 0, 1, 2] + [0] * 4
        scattered = layout.scatter(torch.arange(12, dtype=torch.float32).unsqueeze(1).expand(12, 2))
        assert torch.equal(
            layout.gather(scattered)[:8], torch.arange(8, dtype=torch.float32).unsqueeze(1).expand(8, 2)
        )
        context = PackedAttentionContext(packed)
        assert context.bounded and context.total_tokens == 12 and context.max_seqlen == 6
        assert context.valid_rows().tolist() == [True] * 8 + [False] * 4
        from_lengths = PackedAttentionContext.from_lengths(lengths, total_capacity=12, max_seqlen=6)
        assert from_lengths.bounded and from_lengths.cu_seqlens.tolist() == cu_seqlens.tolist()
        with pytest.raises(ValueError):
            PackedAttentionContext.from_lengths(lengths, total_capacity=12)
        for bound, error in ((6.0, TypeError), (True, TypeError), (-1, ValueError), (2**31, ValueError)):
            with pytest.raises(error, match="max_seqlen"):
                PackedEncoderActivations(data, lengths, cu_seqlens, max_seqlen=bound, bounded=True)

    @pytest.mark.parametrize(
        "bounds, error",
        [
            ({"total_capacity": -1, "max_seqlen": 6}, ValueError),
            ({"total_capacity": 12, "max_seqlen": 2**31}, ValueError),
            ({"total_capacity": 12.0, "max_seqlen": 6}, TypeError),
            ({"total_capacity": 12, "max_seqlen": True}, TypeError),
            ({"total_capacity": torch.tensor(12), "max_seqlen": 6}, TypeError),
        ],
    )
    def test_context_bounds_are_checked(self, bounds, error):
        with pytest.raises(error, match="total_capacity|max_seqlen"):
            PackedAttentionContext.from_lengths(torch.tensor([5, 3]), **bounds)

    def test_reference_attention_without_utterances_keeps_gradient_edges(self):
        context = PackedAttentionContext.from_lengths(torch.tensor([0, 0]), total_capacity=6, max_seqlen=8)
        q, k, v = (torch.randn(6, 2, 4, requires_grad=True) for _ in range(3))
        for out in (packed_attention(q, k, v, context), packed_cross_attention(q, k, v, context, context)):
            assert torch.equal(out, torch.zeros_like(q))
            for gradient in torch.autograd.grad(out.sum(), (q, k, v)):
                assert torch.equal(gradient, torch.zeros_like(q))

    def test_front_end_statistics_equal_dynamic(self):
        audio = _waveforms(self.lengths)
        states = []
        for capacity in (None, self.capacity):
            preprocessor = _preprocessor().double().train()
            if capacity is None:
                batch = _dynamic_batch(audio, self.lengths)
            else:
                batch = _bounded_batch(audio, self.lengths, capacity)
            preprocessor.forward_packed(*batch, capacity=capacity)
            states.append({name: buffer.clone() for name, buffer in preprocessor.named_buffers() if "running" in name})
        assert states[0] and all(float(buffer.abs().sum()) > 0 for buffer in states[0].values())
        for name, expected in states[0].items():
            # the featurizer runs in float32, as in test_bounded_equals_dynamic
            torch.testing.assert_close(states[1][name], expected, atol=2e-5, rtol=1e-4, msg=name)

    def test_non_finite_slack_reaches_no_gradient(self):
        """NaN in the slack samples and in the slack feature rows: results and gradients as with zeros there."""
        # with this buffer size a frame of the slack rows covers a slack sample
        capacity = PackedCapacity(num_utterances=5, samples=40_036, max_samples=16_000)
        audio = _waveforms(self.lengths).float()
        torch.manual_seed(2)
        preprocessor, encoder = _preprocessor().train(), _encoder().train()
        results = []
        for fill in (0.0, float("nan")):
            modules = copy.deepcopy(preprocessor), copy.deepcopy(encoder)
            buffer, lengths, cu_seqlens = _bounded_batch(audio, self.lengths, capacity)
            buffer[audio.numel() :] = fill
            features = modules[0].forward_packed(buffer, lengths, cu_seqlens, capacity=capacity)
            content = int(features.cu_seqlens[-1])
            from_features = modules[1].forward_sequence_packed(features)
            data = features.data.clone()
            data[content:] = fill
            encoded = modules[1].forward_sequence_packed(features.with_data(data))
            rows = int(encoded.cu_seqlens[-1])
            (from_features.data[:rows].square().sum() + encoded.data[:rows].square().sum()).backward()
            gradients = [parameter.grad for parameter in modules[1].parameters()]
            results.append([features.data, from_features.data, encoded.data, *gradients])
        for with_zeros, with_nan in zip(*results):
            assert torch.isfinite(with_nan).all() and torch.equal(with_nan, with_zeros)

    def test_batch_norm_without_bias_equals_dynamic(self):
        _check_bounded_equals_dynamic("several", "cpu", batch_norm_bias=False)

    def test_normalization_block_keeps_its_call_without_a_capacity(self):
        """A block with ``forward_packed(frames)`` only serves the packed front end without a capacity."""

        class FramesOnly(torch.nn.Module):
            def __init__(self, num_features):
                super().__init__()

            def forward(self, features, lengths):
                return features

            def forward_packed(self, frames):
                return frames - 1.0

        preprocessor = AudioToMelSpectrogramPreprocessor(
            sample_rate=SAMPLE_RATE, features=16, n_fft=512, normalize=FramesOnly, dither=0.0, pad_to=0
        )
        reference = AudioToMelSpectrogramPreprocessor(
            sample_rate=SAMPLE_RATE, features=16, n_fft=512, normalize=None, dither=0.0, pad_to=0
        )
        batch = _dynamic_batch(_waveforms(self.lengths).float(), self.lengths)
        features, expected = preprocessor.forward_packed(*batch), reference.forward_packed(*batch)
        torch.testing.assert_close(features.data, expected.data - 1.0)

    @pytest.mark.parametrize("fill", [float("nan"), float("inf")])
    def test_subsampling_with_non_finite_slack(self, fill):
        """The subsampling called on its own: outputs and parameter gradients as with zeros in the slack rows."""
        encoder = _encoder()
        results = []
        for slack in (0.0, fill):
            _, bounded = _same_features_on([12, 7], slots=3, rows=32, device="cpu")
            data = bounded.data.clone()
            data[19:] = slack
            encoder.zero_grad()
            subsampled = encoder.pre_encode.forward_packed(bounded.with_data(data))
            subsampled.data[: int(subsampled.cu_seqlens[-1])].square().sum().backward()
            results.append(
                [subsampled.data, *(parameter.grad.clone() for parameter in encoder.pre_encode.parameters())]
            )
        for with_zeros, with_fill in zip(*results):
            assert torch.isfinite(with_fill).all() and torch.equal(with_fill, with_zeros)

    @pytest.mark.parametrize("fill", [float("nan"), float("inf")])
    def test_encoder_without_subsampling_with_non_finite_slack(self, fill):
        """Pre-encoded states go to the row-wise layers directly: the encoder zeroes their slack rows itself."""
        encoder = _encoder().train()
        results = []
        for slack in (0.0, fill):
            _, bounded = _same_features_on([12, 7], slots=3, rows=32, device="cpu")
            data = bounded.data.clone()
            data[19:] = slack
            module = copy.deepcopy(encoder)
            encoded = module.forward_sequence_packed(bounded.with_data(data), None, bypass_pre_encode=True)
            encoded.data[:19].square().sum().backward()
            gradients = [parameter.grad for parameter in module.layers.parameters()]
            results.append([encoded.data, *gradients])
        for with_zeros, with_fill in zip(*results):
            assert torch.isfinite(with_fill).all() and torch.equal(with_fill, with_zeros)

    @pytest.mark.parametrize(
        "options",
        [{"stochastic_depth_drop_prob": 0.5}, {"att_context_size": [[-1, -1], [4, 2]]}],
        ids=["depth", "context"],
    )
    def test_bounded_training_refuses_host_draws(self, options):
        """Stochastic depth and a random attention context are drawn on the host; evaluation draws nothing."""
        _, bounded = _same_features_on([128, 3, 50], slots=5, rows=256, device="cpu")
        encoder = _encoder(**options)
        with pytest.raises(NotImplementedError, match="drawn on the host"):
            encoder.train().forward_sequence_packed(bounded)
        assert encoder.eval().forward_sequence_packed(bounded).bounded

    @pytest.mark.parametrize("reduction", ["pooling", "striding"])
    @pytest.mark.parametrize("reduction_position", [0, -1])
    def test_bounded_refuses_reduction_layers(self, reduction, reduction_position):
        dyn_features, bounded = _same_features_on([128, 3, 50], slots=5, rows=256, device="cpu")
        encoder = _encoder(reduction=reduction, reduction_position=reduction_position, reduction_factor=2).eval()
        with pytest.raises(NotImplementedError, match="without reduction layers"):
            encoder.forward_sequence_packed(bounded)
        with pytest.raises(NotImplementedError, match="without reduction layers"):
            encoder.reduction_subsampling.forward_packed(bounded)
        assert not encoder.forward_sequence_packed(dyn_features).bounded

    def test_capacity_check(self):
        capacity = PackedCapacity(num_utterances=3, samples=100, max_samples=60)
        capacity.check(torch.tensor([60, 40]))
        capacity.check(torch.tensor([], dtype=torch.long))
        capacity.check(torch.tensor([60, 0, 40]), min_samples=40)
        with pytest.raises(ValueError, match="has 39 samples"):
            capacity.check(torch.tensor([60, 39]), min_samples=40)
        with pytest.raises(ValueError, match="min_samples"):
            capacity.check(torch.tensor([60]), min_samples=-1)
        with pytest.raises(TypeError, match="min_samples"):
            capacity.check(torch.tensor([60]), min_samples=1.5)
        with pytest.raises(TypeError, match="lengths"):
            capacity.check([60, 40])
        for lengths in ([10, 10, 10, 10], [61], [60, 41], [-1], [1.0], [[1]]):
            with pytest.raises(ValueError):
                capacity.check(torch.tensor(lengths))

    @pytest.mark.parametrize("reduction", ["none", "sum", "mean", "mean_batch", "mean_volume"])
    def test_ctc_counts_the_utterances_in_use(self, reduction):
        _check_ctc_counts_the_utterances_in_use(reduction, "cpu", torch.float64)

    @pytest.mark.parametrize("rows, bound", [(6, 8), (6, 0), (0, 0)])
    @pytest.mark.parametrize("reduction", ["none", "sum", "mean", "mean_batch"])
    def test_ctc_without_utterances(self, reduction, rows, bound):
        """Zero on the padded kernel, also for a capacity without a frame, and backward runs.

        (mean_volume divides by no labels, as without bounds.)
        """
        lengths = torch.zeros(3, dtype=torch.int64)
        log_probs = torch.zeros(rows, 5, dtype=torch.float64, requires_grad=True)
        bounded = PackedEncoderActivations(log_probs, lengths, lengths_to_cu_seqlens(lengths), bound, bounded=True)
        loss = CTCLoss(num_classes=4, reduction=reduction, zero_infinity=True)
        result = loss.forward_packed(bounded, torch.zeros((3, 2), dtype=torch.long), lengths)
        assert result.abs().sum() == 0
        result.sum().backward()
        assert log_probs.grad.abs().sum() == 0

    @pytest.mark.parametrize("momentum", [0.1, None])
    @pytest.mark.parametrize("case", ["single_frame", "empty"])
    def test_small_batches_equal_dynamic(self, case, momentum):
        """One valid frame or none: outputs, gradients and batch norm state as without slack rows."""
        _check_bounded_equals_dynamic(case, "cpu", momentum=momentum)


class TestPackedCapacityConsumers:
    """Other consumers of a bounded batch: augmentation and the Transformer encoder work, the rest refuses it."""

    lengths = [9, 0, 14, 3, 0]

    def _features(self, slack, fill=7.0):
        """Features of five utterances, two of them empty, with ``slack`` rows of ``fill`` after them."""
        generator = torch.Generator().manual_seed(3)
        lengths = torch.tensor(self.lengths)
        data = torch.cat([torch.randn(int(lengths.sum()), 16, generator=generator), torch.full((slack, 16), fill)])
        return PackedEncoderActivations(
            data,
            lengths,
            lengths_to_cu_seqlens(lengths),
            max_seqlen=20 if slack else max(self.lengths),
            padded_length=20,
            bounded=slack > 0,
        )

    @pytest.mark.parametrize("kind", ["masks", "relative_width", "length_following", "cutout"])
    def test_augmentation_equals_dynamic(self, kind):
        """The same masks on the utterances as without slack rows, and the slack rows untouched."""

        def run(slack):
            torch.manual_seed(4)
            if kind == "cutout":
                augment = SpecCutout(rect_masks=3, rect_time=5, rect_freq=6, rng=random.Random(0))
            elif kind == "length_following":
                # at least one frequency mask per slot: the last, empty slot has one, which the slack rows must not get
                augment = SpecAugment(
                    freq_masks=2, min_freq_masks=2, time_masks=3, freq_width=4, time_width=5, time_masks_per_frames=5
                )
            else:
                time_width = 0.3 if kind == "relative_width" else 5
                augment = SpecAugment(freq_masks=2, time_masks=2, freq_width=4, time_width=time_width)
            return augment.forward_packed(self._features(slack))

        expected, actual = run(slack=0), run(slack=6)
        rows = expected.data.shape[0]
        assert actual.bounded and not torch.equal(expected.data, self._features(0).data)
        assert torch.equal(actual.data[:rows], expected.data)
        assert torch.equal(actual.data[rows:], torch.full((6, 16), 7.0))

    @torch.no_grad()
    def test_interctc_capture_and_ctc_head_equal_dynamic(self):
        """The InterCTC capture of a bounded batch and the CTC head on it stay bounded, with the dynamic content."""
        lengths, encoder_lengths = CASES["several"]
        dynamic, bounded = _same_features_on(lengths, slots=5, rows=256, device="cpu")
        torch.manual_seed(8)
        encoder = _encoder().eval()
        head = ConvASRDecoder(feat_in=16, num_classes=4).eval()
        loss = CTCLoss(num_classes=4, reduction="mean_batch", zero_infinity=True)
        targets = torch.zeros((5, 2), dtype=torch.long)
        targets[:3] = torch.tensor([[1, 2], [3, 0], [2, 2]])
        target_lengths = torch.tensor([2, 1, 2, 0, 0])
        guid = getattr(encoder, "model_guid", None)
        encoder.update_access_cfg({"interctc": {"capture_layers": [0]}}, guid=guid)
        try:
            results = []
            for features in (dynamic, bounded):
                # reset_registry switches the access off
                encoder.set_access_enabled(access_enabled=True, guid=guid)
                encoder.forward_sequence_packed(features)
                (registry,) = encoder.get_module_registry(encoder).values()
                (capture,) = registry["interctc/layer_output_0"]
                encoder.reset_registry()
                log_probs = head.forward_packed(capture)
                assert capture.bounded == log_probs.bounded == features.bounded
                slots = capture.lengths.numel()
                value = loss.forward_packed(log_probs, targets[:slots], target_lengths[:slots])
                results.append((capture, log_probs, value))
        finally:
            encoder.reset_registry()
            encoder.set_access_enabled(access_enabled=False, guid=guid)
            # the access configuration is global: later tests must not see this capture
            encoder.access_cfg.pop("interctc")
            encoder.interctc_capture_at_layers = None
        (dyn_capture, dyn_log_probs, dyn_value), (capture, log_probs, value) = results
        valid = sum(encoder_lengths)
        assert capture.lengths.tolist() == encoder_lengths + [0, 0] and capture.data.shape[0] > valid
        torch.testing.assert_close(capture.data[:valid], dyn_capture.data, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(log_probs.data[:valid], dyn_log_probs.data, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(value, dyn_value, atol=1e-5, rtol=1e-4)

    @pytest.mark.parametrize("fill", [float("nan"), float("inf")])
    def test_ctc_head_with_non_finite_slack(self, fill):
        """Slack rows of NaN or Inf reach neither the loss nor the gradients of the CTC head."""
        generator = torch.Generator().manual_seed(9)
        states = torch.randn(8, 16, generator=generator, dtype=torch.float64)
        lengths = torch.tensor([5, 3])
        dynamic = PackedEncoderActivations(states, lengths, lengths_to_cu_seqlens(lengths), max_seqlen=5)
        slot_lengths = torch.tensor([5, 3, 0])
        bounded = PackedEncoderActivations(
            torch.cat([states, torch.full((4, 16), fill, dtype=torch.float64)]),
            slot_lengths,
            lengths_to_cu_seqlens(slot_lengths),
            max_seqlen=6,
            bounded=True,
        )
        targets = torch.tensor([[1, 2], [3, 0], [0, 0]])
        target_lengths = torch.tensor([2, 1, 0])
        head = ConvASRDecoder(feat_in=16, num_classes=4).double()
        loss = CTCLoss(num_classes=4, reduction="mean_batch", zero_infinity=True)
        results = []
        for features, slots in ((dynamic, 2), (bounded, 3)):
            head.zero_grad()
            value = loss.forward_packed(head.forward_packed(features), targets[:slots], target_lengths[:slots])
            value.backward()
            results.append((value.detach(), [parameter.grad.clone() for parameter in head.parameters()]))
        (dyn_value, dyn_grads), (value, grads) = results
        torch.testing.assert_close(value, dyn_value)
        assert any(grad.abs().sum() > 0 for grad in dyn_grads)
        for grad, dyn_grad in zip(grads, dyn_grads):
            torch.testing.assert_close(grad, dyn_grad)

    def test_broadcast_dropout_refuses_a_bounded_context(self):
        context = PackedAttentionContext.from_lengths(torch.tensor([3, 2]), total_capacity=8, max_seqlen=4)
        with pytest.raises(NotImplementedError, match="capacity mode"):
            BroadcastDropout(0.1).train()(torch.zeros(8, 4), context)

    @pytest.mark.parametrize("padding", ["scalar", "per_utterance"])
    def test_feature_stacking_equals_dynamic(self, padding):
        """The stacked frames of the content as without slack rows; the slots after them hold the padding (zeros)."""
        encoder = _transformer_encoder()

        def run(slack):
            features = self._features(slack, fill=float('nan'))
            if padding == "per_utterance":
                padding_rows = torch.arange(len(self.lengths) * 16, dtype=torch.float32).view(len(self.lengths), 16)
                features = PackedEncoderActivations(
                    features.data,
                    features.lengths,
                    features.cu_seqlens,
                    features.max_seqlen,
                    padding_value=padding_rows,
                    padded_length=features.padded_length,
                    bounded=features.bounded,
                )
            return encoder.pre_encode.stack_packed(features)

        expected, actual = run(slack=0), run(slack=6)
        rows = expected.data.shape[0]
        # 26 valid frames and 6 slack rows, five utterances that each fill at most one slot more
        assert actual.bounded and actual.data.shape[0] == (32 + 5 + 1) // 2 and actual.max_seqlen == 10
        assert torch.equal(actual.lengths, expected.lengths) and torch.equal(actual.cu_seqlens, expected.cu_seqlens)
        assert torch.equal(actual.data[:rows], expected.data)
        assert torch.equal(actual.data[rows:], torch.zeros_like(actual.data[rows:]))

    @pytest.mark.parametrize("pre_encoded", [False, True])
    @pytest.mark.parametrize("attention", ["full", "causal"])
    @pytest.mark.parametrize("position", ["rope", "abs_pos", "no_pos", "rel_pos"])
    def test_transformer_encoder_equals_dynamic(self, position, attention, pre_encoded):
        """Outputs of the content and the parameter gradients as without slack rows, also for non-finite slack."""
        _check_transformer_bounded_equals_dynamic(
            self, position, attention, pre_encoded, device="cpu", dtype=torch.float32
        )

    def test_transformer_encoder_without_utterances(self):
        """A bounded batch whose slots are all unused keeps every parameter in the backward pass."""
        encoder = _transformer_encoder(position="rel_pos")
        lengths = torch.zeros(3, dtype=torch.int64)
        features = PackedEncoderActivations(
            torch.full((6, 16), float('nan')), lengths, lengths_to_cu_seqlens(lengths), max_seqlen=20, bounded=True
        )
        encoded = encoder.forward_sequence_packed(features, None)
        assert encoded.bounded and encoded.data.shape == (5, 32) and torch.isfinite(encoded.data).all()
        encoded.data.sum().backward()
        for name, parameter in encoder.named_parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        # the rows are no tokens: the attention gives zeros for them, whatever they hold
        attention = encoder.layers[0].attn
        attended = attention.forward_sequence_packed(
            torch.full((5, 32), 1000.0, requires_grad=True),
            lengths=lengths,
            cu_seqlens=lengths_to_cu_seqlens(lengths),
            max_seqlen=10,
            pos_emb=torch.zeros(1, 19, 32),
            padded_length=10,
            bounded=True,
        )
        assert torch.equal(attended, attention.out_proj(torch.zeros(5, 32)))


def _transformer_encoder(position="rope", attention="full", pos_emb_max_len=5000, n_layers=2):
    torch.manual_seed(5)
    return TransformerEncoder(
        feat_in=16,
        d_model=32,
        n_heads=2,
        n_layers=n_layers,
        subsampling_factor=2,
        drop_rate=0.0,
        dropout_pre_encoder=0.0,
        dropout_emb=0.0,
        self_attention_model=position,
        attn_mode=attention,
        pos_emb_max_len=pos_emb_max_len,
        sync_max_audio_length=False,
    )


def _check_transformer_bounded_equals_dynamic(consumers, position, attention, pre_encoded, *, device, dtype):
    """The Transformer encoder on a bounded batch with non-finite slack rows against the same content without them.

    The position tables start shorter than the bound of the lengths, and there are more slack rows than the bound,
    so the bounded forward has to extend the tables and to keep the positions of the slack rows in range.
    Returns the attention backend that ran.
    """
    encoder = _transformer_encoder(position, attention, pos_emb_max_len=8).to(device)

    def run(slack):
        features = consumers._features(slack, fill=float('nan'))
        if pre_encoded:
            generator = torch.Generator().manual_seed(6)
            states = torch.randn(int(features.lengths.sum()), 32, generator=generator)
            states = torch.cat([states, torch.full((slack, 32), float('nan'))])
            features = PackedEncoderActivations(
                states, features.lengths, features.cu_seqlens, features.max_seqlen, bounded=features.bounded
            )
        features = PackedEncoderActivations(
            features.data.to(device),
            features.lengths.to(device),
            features.cu_seqlens.to(device),
            features.max_seqlen,
            padded_length=features.padded_length,
            bounded=features.bounded,
        )
        encoder.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=dtype, enabled=dtype != torch.float32):
            encoded = encoder.forward_sequence_packed(features, None, bypass_pre_encode=pre_encoded)
        valid = int(encoded.cu_seqlens[-1])
        generator = torch.Generator().manual_seed(7)
        weights = torch.randn(valid, 32, generator=generator).to(device)
        (encoded.data[:valid].float() * weights).sum().backward()
        # the parameters of the subsampling get no gradient from pre-encoded states
        gradients = {
            name: parameter.grad.clone()
            for name, parameter in encoder.named_parameters()
            if parameter.grad is not None
        }
        return encoded, gradients

    # the bounded batch first: the dynamic one extends the position tables as well
    (actual, actual_gradients), (expected, expected_gradients) = run(slack=46), run(slack=0)
    rows = expected.data.shape[0]
    assert actual.bounded and actual.data.shape[0] > rows and actual.max_seqlen >= expected.max_seqlen
    assert torch.equal(actual.lengths, expected.lengths)
    tolerance = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(actual.data[:rows].float(), expected.data.float(), rtol=tolerance, atol=tolerance)
    assert torch.isfinite(actual.data).all()
    assert expected_gradients and expected_gradients.keys() == actual_gradients.keys()
    for name, gradient in expected_gradients.items():
        torch.testing.assert_close(actual_gradients[name], gradient, rtol=tolerance, atol=tolerance, msg=name)
    return encoder.layers[0].attn._last_sequence_packed_backend


@pytest.mark.gpu
@pytest.mark.usefixtures("fast_triton_tiles")
@pytest.mark.skipif(not (torch.cuda.is_available() and TRITON_AVAILABLE), reason="requires CUDA and Triton")
class TestPackedCapacityModeCuda:
    """Bounded against dynamic on CUDA, where the Triton kernels run."""

    @pytest.mark.parametrize("case", list(CASES))
    def test_bounded_equals_dynamic(self, case):
        assert packed_depthwise_conv_kernel_available(torch.zeros(1, 16, device="cuda"))
        _check_bounded_equals_dynamic(case, "cuda")

    @pytest.mark.parametrize("reduction", ["none", "sum", "mean", "mean_batch", "mean_volume"])
    def test_ctc_kernel_counts_the_utterances_in_use(self, reduction):
        _check_ctc_counts_the_utterances_in_use(reduction, "cuda", torch.float32)

    def test_ctc_kernel_is_captured(self):
        """A CUDA graph of the loss and its backward; the replay follows new contents."""
        lengths = torch.tensor([9, 0, 14, 0, 0], device="cuda")
        logits = torch.randn(29, 5, device="cuda", requires_grad=True)
        targets = torch.tensor([[1, 2, 3], [0, 0, 0], [3, 3, 1], [0, 0, 0], [0, 0, 0]], device="cuda")
        target_lengths = torch.tensor([3, 0, 3, 0, 0], device="cuda")
        loss = CTCLoss(num_classes=4, reduction="mean_batch", zero_infinity=True)

        def step():
            packed = PackedEncoderActivations(
                logits.log_softmax(-1), lengths, lengths_to_cu_seqlens(lengths), max_seqlen=20, bounded=True
            )
            value = loss.forward_packed(packed, targets, target_lengths)
            return value, torch.autograd.grad(value, logits)[0]

        step()  # the kernels compile outside the capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = step()
        with torch.no_grad():
            logits.copy_(torch.randn(29, 5, device="cuda"))
        graph.replay()
        replayed = [tensor.clone() for tensor in captured]
        for actual, expected in zip(replayed, step()):
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestPackedCapacityAttentionCuda:
    """Attention without a position term on CUDA, bounded against dynamic."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
    @pytest.mark.parametrize("dropout_p", [0.0, 0.3, 1.0])
    @pytest.mark.parametrize("kind", ["self", "cross", "causal"])
    def test_bounded_equals_dynamic(self, kind, dropout_p, dtype, monkeypatch):
        """Content rows and their gradients as without slack rows, slack rows and their gradients zero.

        Float32 runs memory-efficient attention and FlexAttention, bfloat16 FlashAttention.
        With dropout 1 no kernel runs.
        """
        flash_provider = packed_attention_module._flash_attention_varlen

        def unwritten_slack_rows(q):
            flash = flash_provider(q)
            if flash is None:
                return None

            def call(q, k, v, cu_seqlens_q, *args, **kwargs):
                out = flash(q, k, v, cu_seqlens_q, *args, **kwargs)
                # FlashAttention leaves the rows past the content unwritten: any value may stand there
                slack = torch.arange(out.shape[0], device=out.device) >= cu_seqlens_q[-1]
                return torch.where(slack.view(-1, 1, 1), 7.0, out)

            return call

        monkeypatch.setattr(packed_attention_module, "_flash_attention_varlen", unwritten_slack_rows)
        query_lengths = torch.tensor([5, 0, 13, 3, 0], device="cuda")
        key_lengths = torch.tensor([9, 4, 0, 30, 0], device="cuda") if kind == "cross" else query_lengths
        query_rows, key_rows = int(query_lengths.sum()), int(key_lengths.sum())
        generator = torch.Generator().manual_seed(0)
        content = [
            torch.randn(rows, 2, 16, generator=generator).to("cuda", dtype)
            for rows in (query_rows, key_rows, key_rows)
        ]
        upstream = torch.randn(query_rows, 2, 16, generator=generator).to("cuda", dtype)

        def run(slack, *, max_seqlen=40, slack_fill=7.0):
            contexts = [
                PackedAttentionContext.from_lengths(
                    lengths,
                    total_capacity=int(lengths.sum()) + slack if slack else None,
                    max_seqlen=(int(lengths.max()) if max_seqlen is None else max_seqlen) if slack else None,
                )
                for lengths in (query_lengths, key_lengths)
            ]
            if kind != "cross":
                contexts[1] = contexts[0]
            # the slack rows hold values the result must not depend on
            inputs = [torch.cat([t, t.new_full((slack,) + t.shape[1:], slack_fill)]) for t in content]
            inputs = [t.requires_grad_() for t in inputs]
            torch.manual_seed(1)
            if kind == "self":
                out = packed_attention(*inputs, contexts[0], dropout_p=dropout_p)
            else:
                out = packed_cross_attention(*inputs, *contexts, causal=kind == "causal", dropout_p=dropout_p)
            gradients = torch.autograd.grad((out[:query_rows] * upstream).sum() + out[query_rows:].sum(), inputs)
            return out, gradients

        expected, expected_gradients = run(slack=0)
        # memory-efficient attention strides its Philox dropout counter by max_seqlen,
        # so a loose bound draws another mask than dynamic;
        # equal max_seqlen matches dynamic bitwise, and a loose bound is independent of the slack rows
        same_mask = not (dtype == torch.float32 and 0.0 < dropout_p < 1.0)
        actual, gradients = run(slack=6, max_seqlen=40 if same_mask else None)
        assert actual.shape[0] == query_rows + 6
        assert torch.equal(actual[query_rows:], torch.zeros_like(actual[query_rows:]))
        torch.testing.assert_close(actual[:query_rows], expected, atol=1e-6, rtol=1e-6)
        for gradient, expected_gradient in zip(gradients, expected_gradients):
            rows = expected_gradient.shape[0]
            assert torch.equal(gradient[rows:], torch.zeros_like(gradient[rows:]))
            torch.testing.assert_close(gradient[:rows], expected_gradient, atol=1e-6, rtol=1e-6)
        if dtype == torch.float32 and (dropout_p == 0.0 or not same_mask):
            loose_a, grads_a = run(slack=6, max_seqlen=40, slack_fill=float("nan"))
            loose_b, grads_b = run(slack=6, max_seqlen=40, slack_fill=float("inf"))
            assert torch.equal(loose_a[query_rows:], torch.zeros_like(loose_a[query_rows:]))
            torch.testing.assert_close(loose_a, loose_b, atol=0.0, rtol=0.0)
            for grad_a, grad_b, expected_gradient in zip(grads_a, grads_b, expected_gradients):
                rows = expected_gradient.shape[0]
                assert torch.equal(grad_a[rows:], torch.zeros_like(grad_a[rows:]))
                torch.testing.assert_close(grad_a, grad_b, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("head_dim", [12, 16])
    @pytest.mark.parametrize("kind", ["self", "cross", "causal"])
    def test_memory_efficient_attention_copies_nothing_to_the_cpu(self, kind, head_dim):
        """Float32 packed attention and cross-attention run bounded batches without a synchronizing host copy."""
        query_lengths = torch.tensor([5, 0, 13, 3, 0], device="cuda")
        key_lengths = torch.tensor([9, 4, 0, 30, 0], device="cuda") if kind == "cross" else query_lengths
        q_cap, k_cap = 32, (48 if kind == "cross" else 32)
        q = torch.randn(q_cap, 2, head_dim, device="cuda", requires_grad=True)
        k = torch.randn(k_cap, 2, head_dim, device="cuda", requires_grad=True)
        v = torch.randn(k_cap, 2, head_dim, device="cuda", requires_grad=True)

        def step():
            q_ctx = PackedAttentionContext.from_lengths(query_lengths, total_capacity=q_cap, max_seqlen=40)
            k_ctx = (
                q_ctx
                if kind != "cross"
                else PackedAttentionContext.from_lengths(key_lengths, total_capacity=k_cap, max_seqlen=40)
            )
            if kind == "self":
                out = packed_attention(q, k, v, q_ctx, dropout_p=0.3)
            else:
                out = packed_cross_attention(q, k, v, q_ctx, k_ctx, causal=kind == "causal", dropout_p=0.3)
            return torch.autograd.grad(out.sum(), (q, k, v))

        step()  # warm up allocator and kernel caches before arming sync detection
        torch.cuda.set_sync_debug_mode("error")
        try:
            grads = step()
        finally:
            torch.cuda.set_sync_debug_mode("default")
        assert all(torch.isfinite(grad).all() for grad in grads)

    @pytest.mark.parametrize("traced", [False, True])
    @pytest.mark.parametrize("kind", ["cross", "causal"])
    def test_memory_efficient_attention_is_captured(self, kind, traced):
        """Float32 packed cross-attention is captured in a CUDA graph, eager and traced with Inductor."""
        torch.manual_seed(0)
        causal = kind == "causal"
        q_cap, k_cap, head_dim = 40, (40 if causal else 56), 12
        q = torch.randn(q_cap, 2, head_dim, device="cuda", requires_grad=True)
        k = torch.randn(k_cap, 2, head_dim, device="cuda", requires_grad=True)
        v = torch.randn(k_cap, 2, head_dim, device="cuda", requires_grad=True)
        q_lengths = torch.tensor([5, 0, 13, 3, 4, 0], device="cuda")
        k_lengths = q_lengths.clone() if causal else torch.tensor([9, 4, 0, 30, 1, 0], device="cuda")

        def step(q_in, k_in, v_in, ql, kl):
            q_ctx = PackedAttentionContext.from_lengths(ql, total_capacity=q_cap, max_seqlen=40)
            k_ctx = q_ctx if causal else PackedAttentionContext.from_lengths(kl, total_capacity=k_cap, max_seqlen=40)
            out = packed_cross_attention(q_in, k_in, v_in, q_ctx, k_ctx, causal=causal)
            loss = (out**2).sum()
            grads = torch.autograd.grad(loss, (q_in, k_in, v_in))
            return tuple(tensor.detach() for tensor in (out, *grads))

        compiled_graphs = []

        def inductor(graph_module, example_inputs):
            compiled_graphs.append(graph_module)
            return compile_fx_inner(graph_module, example_inputs)

        run = step
        if traced:
            with inductor_config.patch(_fast_inductor_options()):
                run = aot_function(step, fw_compiler=inductor, decompositions=select_decomp_table())
                run(q, k, v, q_lengths, k_lengths)
        else:
            run(q, k, v, q_lengths, k_lengths)
        assert len(compiled_graphs) == int(traced)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(q, k, v, q_lengths, k_lengths)
        with torch.no_grad():
            q.copy_(torch.randn_like(q))
            k.copy_(torch.randn_like(k))
            v.copy_(torch.randn_like(v))
            q_lengths.copy_(torch.tensor([0, 10, 2, 0, 15, 7], device="cuda"))
            if causal:
                k_lengths.copy_(q_lengths)
            else:
                k_lengths.copy_(torch.tensor([3, 0, 15, 8, 12, 0], device="cuda"))
        graph.replay()
        assert len(compiled_graphs) == int(traced)
        replayed = [tensor.clone() for tensor in captured]
        expected = step(q, k, v, q_lengths, k_lengths)
        for actual, wanted in zip(replayed, expected):
            torch.testing.assert_close(actual, wanted, atol=1e-5, rtol=1e-5)

    def test_memory_efficient_attention_dropout_replay_draws_fresh_masks(self):
        """Replaying a captured float32 dropout step draws fresh masks on every replay."""
        torch.manual_seed(0)
        q_cap = 32
        q = torch.randn(q_cap, 2, 16, device="cuda", requires_grad=True)
        k = torch.randn(q_cap, 2, 16, device="cuda", requires_grad=True)
        v = torch.randn(q_cap, 2, 16, device="cuda", requires_grad=True)
        lengths = torch.tensor([6, 0, 12, 4], device="cuda")

        def step(q_in, k_in, v_in, seq_lengths):
            ctx = PackedAttentionContext.from_lengths(seq_lengths, total_capacity=q_cap, max_seqlen=20)
            out = packed_cross_attention(q_in, k_in, v_in, ctx, ctx, causal=True, dropout_p=0.3)
            grads = torch.autograd.grad((out**2).sum(), (q_in, k_in, v_in))
            return tuple(tensor.detach() for tensor in (out, *grads))

        with inductor_config.patch(_fast_inductor_options()):
            run = aot_function(step, fw_compiler=compile_fx_inner, decompositions=select_decomp_table())
            run(q, k, v, lengths)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(q, k, v, lengths)
        graph.replay()
        first = [tensor.clone() for tensor in captured]
        graph.replay()
        second = [tensor.clone() for tensor in captured]
        assert all(torch.isfinite(tensor).all() for tensor in (*first, *second))
        assert (first[0] - second[0]).abs().max() > 1e-3

        def forward(q_in, k_in, v_in, seq_lengths):
            ctx = PackedAttentionContext.from_lengths(seq_lengths, total_capacity=q_cap, max_seqlen=20)
            return packed_cross_attention(q_in, k_in, v_in, ctx, ctx, causal=True, dropout_p=0.3)

        compiled = torch.compile(forward, fullgraph=True, mode="reduce-overhead")
        out_a = compiled(q, k, v, lengths)
        grads_a = tuple(g.clone() for g in torch.autograd.grad((out_a**2).sum(), (q, k, v)))
        out_a = out_a.detach().clone()
        out_b = compiled(q, k, v, lengths)
        grads_b = torch.autograd.grad((out_b**2).sum(), (q, k, v))
        assert all(torch.isfinite(tensor).all() for tensor in (out_a, out_b, *grads_a, *grads_b))
        assert (out_a - out_b.detach()).abs().max() > 1e-3

    def test_float32_decoder_packed_is_captured(self):
        """TransformerDecoder.forward_packed in float32 traces with Inductor and replays in a CUDA graph."""
        torch.manual_seed(0)
        decoder = (
            TransformerDecoder(
                num_layers=2,
                hidden_size=64,
                inner_size=128,
                num_attention_heads=4,
                attn_score_dropout=0.0,
                attn_layer_dropout=0.0,
                ffn_dropout=0.0,
            )
            .to("cuda")
            .train()
        )

        class _PackedDecoder(torch.nn.Module):
            def __init__(self, module):
                super().__init__()
                self.module = module

            def forward(self, dec_in, dec_ctx, enc_in, enc_ctx):
                return self.module.forward_packed(dec_in, dec_ctx, enc_in, enc_ctx)

        wrapped = _PackedDecoder(decoder)
        named_parameters = dict(wrapped.named_parameters())
        param_names = list(named_parameters)
        q_cap, k_cap = 32, 48
        dec_in = torch.randn(q_cap, 64, device="cuda", requires_grad=True)
        enc_in = torch.randn(k_cap, 64, device="cuda", requires_grad=True)
        loss_weights = torch.randn(q_cap, 64, device="cuda")
        q_lengths = torch.tensor([5, 0, 11, 4, 0], device="cuda")
        k_lengths = torch.tensor([8, 4, 0, 18, 0], device="cuda")
        tensors = [*named_parameters.values(), dec_in, enc_in, loss_weights, q_lengths, k_lengths]

        def step(inputs):
            state = dict(zip(param_names, inputs))
            dec_x, enc_x, weights, ql, kl = inputs[len(param_names) :]
            q_ctx = PackedAttentionContext.from_lengths(ql, total_capacity=q_cap, max_seqlen=24)
            k_ctx = PackedAttentionContext.from_lengths(kl, total_capacity=k_cap, max_seqlen=32)
            out = torch.func.functional_call(wrapped, state, (dec_x, q_ctx, enc_x, k_ctx))
            loss = (torch.where(q_ctx.valid_rows().unsqueeze(1), out, 0.0) * weights).sum()
            grads = torch.autograd.grad(loss, (*inputs[: len(param_names)], dec_x, enc_x))
            return tuple(tensor.detach() for tensor in (out, *grads))

        compiled_graphs = []

        def inductor(graph_module, example_inputs):
            compiled_graphs.append(graph_module)
            return compile_fx_inner(graph_module, example_inputs)

        with inductor_config.patch(_fast_inductor_options()):
            run = aot_function(step, fw_compiler=inductor, decompositions=select_decomp_table())
            run(tensors)
        assert len(compiled_graphs) == 1
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(tensors)
        with torch.no_grad():
            dec_in.copy_(torch.randn_like(dec_in))
            enc_in.copy_(torch.randn_like(enc_in))
            q_lengths.copy_(torch.tensor([0, 9, 6, 7, 3], device="cuda"))
            k_lengths.copy_(torch.tensor([4, 14, 0, 12, 6], device="cuda"))
        graph.replay()
        assert len(compiled_graphs) == 1
        replayed = [tensor.clone() for tensor in captured]
        expected = step(tensors)
        # verify non-trivial gradients on both decoder and encoder inputs
        assert expected[-2].abs().max() > 1e-1 and expected[-1].abs().max() > 1e-1
        for actual, wanted in zip(replayed, expected):
            torch.testing.assert_close(actual, wanted, atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
@pytest.mark.usefixtures("fast_triton_tiles")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestPackedCapacityTransformerCuda:
    """The Transformer encoder on CUDA, bounded against dynamic."""

    @pytest.mark.parametrize("pre_encoded", [False, True])
    @pytest.mark.parametrize("attention", ["full", "causal"])
    @pytest.mark.parametrize("position", ["rope", "abs_pos", "no_pos"])
    def test_flash_attention_equals_dynamic(self, position, attention, pre_encoded, monkeypatch):
        """bfloat16 runs FlashAttention, which leaves the rows past the content unwritten: anything may stand there."""
        probe = torch.zeros(1, 2, 16, device="cuda", dtype=torch.bfloat16)
        flash = transformer_encoder_utils_module._select_flash_attention_varlen(probe, static_eligible=True)
        if flash is None:
            pytest.skip("no variable-length FlashAttention provider")

        def unwritten_slack_rows(q, k, v, cu_seqlens_q, *args, **kwargs):
            out = flash(q, k, v, cu_seqlens_q, *args, **kwargs)
            slack = torch.arange(out.shape[0], device=out.device) >= cu_seqlens_q[-1]
            return torch.where(slack.view(-1, 1, 1), float("nan"), out)

        monkeypatch.setattr(
            transformer_encoder_utils_module,
            "_get_flash_attention_varlen_for_device",
            lambda device: unwritten_slack_rows,
        )
        backend = _check_transformer_bounded_equals_dynamic(
            TestPackedCapacityConsumers(), position, attention, pre_encoded, device="cuda", dtype=torch.bfloat16
        )
        assert backend == "flash_attention_varlen"

    @pytest.mark.parametrize("pre_encoded", [False, True])
    @pytest.mark.parametrize("position", ["rope", "abs_pos", "no_pos", "rel_pos"])
    def test_attention_copies_nothing_to_the_cpu(self, position, pre_encoded):
        """Under bfloat16 autocast the bounded forward runs without a synchronizing copy, as a capture needs it."""
        expected_backend = "rel_pos_triton" if position == "rel_pos" else "flash_attention_varlen"
        if expected_backend == "rel_pos_triton" and not TRITON_AVAILABLE:
            pytest.skip("the rel_pos kernel needs Triton")
        probe = torch.zeros(1, 2, 16, device="cuda", dtype=torch.bfloat16)
        if (
            expected_backend == "flash_attention_varlen"
            and transformer_encoder_utils_module._select_flash_attention_varlen(probe, static_eligible=True) is None
        ):
            pytest.skip("no variable-length FlashAttention provider")
        encoder = _transformer_encoder(position).to("cuda")
        features = TestPackedCapacityConsumers()._features(slack=46)
        width = 32 if pre_encoded else 16
        features = PackedEncoderActivations(
            torch.randn(features.data.shape[0], width, device="cuda"),
            features.lengths.to("cuda"),
            features.cu_seqlens.to("cuda"),
            features.max_seqlen,
            bounded=True,
        )

        def step():
            encoder.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                encoded = encoder.forward_sequence_packed(features, None, bypass_pre_encode=pre_encoded)
            torch.where(encoded.valid_rows().unsqueeze(1), encoded.data.float(), 0.0).sum().backward()

        step()  # the first call fills the caches (position tables, provider lookup)
        torch.cuda.set_sync_debug_mode("error")
        try:
            step()
        finally:
            torch.cuda.set_sync_debug_mode("default")
        assert encoder.layers[0].attn._last_sequence_packed_backend == expected_backend

    @pytest.mark.parametrize(
        "position, attention, expected_backend",
        [
            ("rope", "full", "flex_attention_reference"),
            ("rel_pos", "full", "rel_pos_triton"),
            ("rel_pos", "causal", "flex_attention_reference"),
        ],
    )
    def test_float32_attention_equals_dynamic(self, position, attention, expected_backend):
        if expected_backend == "rel_pos_triton" and not TRITON_AVAILABLE:
            pytest.skip("the rel_pos kernel needs Triton")
        backend = _check_transformer_bounded_equals_dynamic(
            TestPackedCapacityConsumers(), position, attention, False, device="cuda", dtype=torch.float32
        )
        assert backend == expected_backend

    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="the rel_pos kernel needs Triton")
    @pytest.mark.parametrize("pre_encoded", [False, True])
    def test_rel_pos_kernel_bfloat16_equals_dynamic(self, pre_encoded):
        backend = _check_transformer_bounded_equals_dynamic(
            TestPackedCapacityConsumers(), "rel_pos", "full", pre_encoded, device="cuda", dtype=torch.bfloat16
        )
        assert backend == "rel_pos_triton"


class _CapacityStep(torch.nn.Module):
    """Features, encoder and a loss on capacity buffers, without augmentation and dropout."""

    def __init__(self, kind: str, capacity: PackedCapacity, ctc: bool):
        super().__init__()
        self.kind, self.capacity = kind, capacity
        self.preprocessor = _preprocessor()
        if kind == "conformer":
            self.encoder = (
                _encoder(n_layers=1)
                if ctc
                else _encoder(n_layers=1, subsampling_factor=2, conv_norm_type="layer_norm")
            )
        else:
            self.encoder = _transformer_encoder("rel_pos" if kind == "transformer_rel_pos" else "rope", n_layers=1)
        self.head = torch.nn.Linear(16 if kind == "conformer" else 32, 7)
        # every utterance of the test is long enough for its two labels: an infinite loss would show
        self.loss = CTCLoss(num_classes=6, reduction="mean_batch", zero_infinity=False) if ctc else None

    def forward(self, audio, lengths, targets, target_lengths):
        features = self.preprocessor.forward_packed(
            audio, lengths, lengths_to_cu_seqlens(lengths), capacity=self.capacity
        )
        if self.kind == "conformer":
            encoded = self.encoder.forward_sequence_packed(features)
        else:
            # FlashAttention takes half precision; the float32 reference attention copies lengths to the CPU
            with torch.autocast("cuda", dtype=torch.bfloat16):
                encoded = self.encoder.forward_sequence_packed(features, None)
        log_probs = self.head(encoded.data.float()).log_softmax(-1)
        if self.loss is not None:
            return self.loss.forward_packed(encoded.with_data(log_probs), targets, target_lengths)
        # weights that do not sum to zero: the normalization of the log probabilities stays in the gradient
        weights = torch.linspace(0.5, 1.5, log_probs.shape[1], device=log_probs.device)
        return torch.where(encoded.valid_rows().unsqueeze(1), log_probs * weights, 0.0).sum()


@pytest.mark.gpu
@pytest.mark.usefixtures("fast_triton_tiles")
@pytest.mark.skipif(not (torch.cuda.is_available() and TRITON_AVAILABLE), reason="requires CUDA and Triton")
class TestPackedCapacityStepCuda:
    """The step from the waveform buffers to the gradients in a CUDA graph."""

    capacity = PackedCapacity(num_utterances=5, samples=32_000, max_samples=16_000)

    @pytest.mark.parametrize("traced", [False, True])
    @pytest.mark.parametrize("kind", ["conformer", "transformer", "transformer_rel_pos"])
    def test_step_is_captured(self, kind, traced):
        """A CUDA graph of the step, eager and traced ahead of time into one graph that Inductor compiles.

        The replay follows new contents of the buffers, with other lengths and another number of utterances.
        The eager step ends in the CTC loss; the traced one in a plain scalar of the valid rows,
        since a trace needs every kernel as a custom operator, which the packed CTC kernel is not.
        """
        if kind == "transformer":
            probe = torch.zeros(1, 2, 16, device="cuda", dtype=torch.bfloat16)
            if transformer_encoder_utils_module._select_flash_attention_varlen(probe, static_eligible=True) is None:
                pytest.skip("no variable-length FlashAttention provider")
        torch.manual_seed(0)
        module = _CapacityStep(kind, self.capacity, ctc=not traced).to("cuda").train()
        named_parameters, named_buffers = dict(module.named_parameters()), dict(module.named_buffers())
        names = [*named_parameters, *named_buffers]
        # the rotary tables are plain tensors of their modules, neither parameters nor buffers:
        # a trace takes every tensor of the step as an input, so they are set for the call like the state
        tables = [
            (submodule, name)
            for submodule in module.modules()
            if isinstance(submodule, RotaryPositionalEncoding)
            for name in ("cos", "sin")
        ]
        audio = torch.zeros(self.capacity.samples, device="cuda")
        lengths = torch.zeros(self.capacity.num_utterances, dtype=torch.int64, device="cuda")
        targets = torch.zeros((self.capacity.num_utterances, 2), dtype=torch.long, device="cuda")
        target_lengths = torch.zeros_like(lengths)
        table_tensors = [getattr(owner, name) for owner, name in tables]
        batch = [audio, lengths, targets, target_lengths]
        tensors = [*named_parameters.values(), *named_buffers.values(), *table_tensors, *batch]

        def fill(sample_lengths, seed):
            content = _waveforms(sample_lengths, seed).float()
            audio.zero_()
            audio[: content.numel()] = content
            lengths.zero_()
            lengths[: len(sample_lengths)] = torch.tensor(sample_lengths)
            targets.zero_()
            targets[: len(sample_lengths)] = torch.tensor([1 + seed, 2])
            target_lengths.zero_()
            target_lengths[: len(sample_lengths)] = 2

        def step(tensors):
            """The loss and its gradients as a function of the parameters, the buffers, the tables and the batch."""
            state = dict(zip(names, tensors))
            try:
                for (owner, name), tensor in zip(tables, tensors[len(names) :]):
                    setattr(owner, name, tensor)
                value = torch.func.functional_call(module, state, tuple(tensors[-len(batch) :]))
            finally:
                for (owner, name), tensor in zip(tables, table_tensors):
                    setattr(owner, name, tensor)
            gradients = torch.autograd.grad(value, tensors[: len(named_parameters)])
            return tuple(tensor.detach() for tensor in (value, *gradients))

        compiled_graphs = []

        def inductor(graph_module, example_inputs):
            compiled_graphs.append(graph_module)
            return compile_fx_inner(graph_module, example_inputs)

        fill([9_000, 4_100, 12_480], seed=1)
        first_loss = float(step(tensors)[0])  # state that the modules create in their first call, and the kernels
        run = step
        if traced:
            with inductor_config.patch(_fast_inductor_options()):
                run = aot_function(step, fw_compiler=inductor, decompositions=select_decomp_table())
                torch.testing.assert_close(run(tensors)[0], step(tensors)[0], rtol=1e-2, atol=0.0)
        assert len(compiled_graphs) == int(traced)  # the whole step is one graph
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(tensors)
        fill([15_000, 1_500, 3_000, 8_000], seed=2)
        graph.replay()
        assert len(compiled_graphs) == int(traced)  # nothing was compiled in the capture or for the replay
        replayed = [tensor.clone() for tensor in captured]
        expected = step(tensors)

        assert torch.isfinite(replayed[0]) and abs(float(replayed[0]) - first_loss) > 1e-3
        tolerance = 1e-4 if kind == "conformer" else 1e-2  # bfloat16 in the Transformer
        torch.testing.assert_close(replayed[0], expected[0], rtol=tolerance, atol=0.0)
        # against the largest gradient: some gradients are rounding noise
        scale = max(float(gradient.abs().max()) for gradient in expected[1:])
        for actual, wanted in zip(replayed[1:], expected[1:]):
            assert torch.isfinite(actual).all()
            assert float((actual - wanted).abs().max()) <= tolerance * scale


def _fast_inductor_options():
    """Disable slow Inductor runtime autotune benchmarking while preserving full tracing and codegen."""
    candidates = {
        "triton.autotune_pointwise": False,
        "triton.persistent_reductions": False,
        "triton.autotune_cublasLt": False,
        "triton.cudagraphs": False,
        "triton.cudagraph_trees": False,
        "triton.tile_reductions": False,
        "triton.prefer_nd_tiling": False,
        "triton.multi_kernel": 0,
        "benchmark_epilogue_fusion": False,
        "benchmark_fusion": False,
        "epilogue_fusion": False,
        "combo_kernels": False,
        "coordinate_descent_tuning": False,
        "loop_ordering_after_fusion": False,
        "fx_graph_cache": False,
        "bundle_triton_into_fx_graph_cache": False,
        "layout_optimization": False,
        "reorder_for_locality": False,
        "reorder_for_peak_memory": False,
        "split_reductions": False,
        "size_asserts": False,
        "alignment_asserts": False,
    }
    options = {}
    for key, value in candidates.items():
        obj = inductor_config
        parts = key.split(".")
        if all(hasattr(obj, part) and ((obj := getattr(obj, part)) is not None or True) for part in parts[:-1]):
            if hasattr(obj, parts[-1]):
                options[key] = value
    return options
