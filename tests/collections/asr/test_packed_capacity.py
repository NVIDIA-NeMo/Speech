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

import pytest
import torch

from nemo.collections.asr.losses.ctc import CTCLoss
from nemo.collections.asr.modules import ConformerEncoder
from nemo.collections.asr.modules.audio_preprocessing import AudioToMelSpectrogramPreprocessor
from nemo.collections.asr.parts.packed_sequence import (
    PackedCapacity,
    PackedEncoderActivations,
    lengths_to_cu_seqlens,
    packed_slot_layout,
    unpack_encoder_output,
)
from nemo.collections.asr.parts.submodules.batchnorm import replace_bn_with_fused_bn_all
from nemo.collections.asr.parts.submodules.conformer_modules import packed_depthwise_conv_kernel_available
from nemo.collections.asr.parts.submodules.packed_attention import (
    PackedAttentionContext,
    packed_attention,
    packed_cross_attention,
)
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


def _encoder(**overrides):
    return ConformerEncoder(
        **overrides,
        feat_in=16,
        n_layers=2,
        d_model=16,
        n_heads=2,
        ff_expansion_factor=2,
        subsampling="striding",
        subsampling_factor=4,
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
    lengths = torch.zeros(capacity.utterances, dtype=torch.int64)
    lengths[: features.lengths.numel()] = features.lengths
    cu_seqlens = torch.nn.functional.pad(lengths.cumsum(0), (1, 0)).to(torch.int32)
    return PackedEncoderActivations(data, lengths, cu_seqlens, max_seqlen=bound, bounded=True)


def _bounded_batch(audio, lengths, capacity: PackedCapacity):
    """The same batch in capacity buffers: zero samples after the content, zero-length utterance slots."""
    buffer = torch.zeros(capacity.samples, dtype=audio.dtype)
    buffer[: audio.numel()] = audio
    padded_lengths = torch.zeros(capacity.utterances, dtype=torch.int64)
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


def _check_bounded_equals_dynamic(case, device, momentum=0.1):
    """Bounded against dynamic in float32 training: outputs, gradients and the batch norm state."""
    lengths, encoder_lengths = CASES[case]
    dynamic, bounded = _same_features_on(lengths, slots=5, rows=256, device=device)
    torch.manual_seed(6)
    encoder_a = _encoder().to(device).train()
    encoder_b = _encoder().to(device).train()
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
    # summed over all parameters: some gradients (the depthwise bias before the batch norm) are rounding noise
    assert difference <= 1e-8 * norm, (difference, norm)
    expected = {name: buffer for name, buffer in encoder_a.named_buffers() if "batch_norm" in name}
    assert all(int(buffer) == 1 for name, buffer in expected.items() if name.endswith("num_batches_tracked"))
    for name, buffer in encoder_b.named_buffers():
        if name in expected:
            torch.testing.assert_close(buffer, expected[name], atol=1e-6, rtol=1e-4, msg=name)


class TestPackedCapacityMode:
    """Bounded buffers reproduce the dynamic packed path at the content rows, through features, encoder and loss."""

    lengths = [9_000, 4_100, 12_480]
    capacity = PackedCapacity(utterances=5, samples=32_000, max_samples=16_000)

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
        bounded_targets = torch.zeros((self.capacity.utterances, 6), dtype=torch.long)
        bounded_targets[:3, :4] = targets
        bounded_target_lengths = torch.zeros(self.capacity.utterances, dtype=torch.long)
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
        assert padded.shape == (self.capacity.utterances, encoded.max_seqlen, 16)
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

        bounded_targets = torch.zeros((self.capacity.utterances, 6), dtype=torch.long)
        bounded_targets[:3, :4] = targets
        bounded_target_lengths = torch.zeros(self.capacity.utterances, dtype=torch.long)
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
        """A batch norm without the masked form (SyncBatchNorm) would count the slack rows: refused."""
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

    @pytest.mark.parametrize("momentum", [0.1, None])
    @pytest.mark.parametrize("case", ["single_frame", "empty"])
    def test_small_batches_equal_dynamic(self, case, momentum):
        """One valid frame or none: outputs, gradients and batch norm state as without slack rows."""
        _check_bounded_equals_dynamic(case, "cpu", momentum=momentum)


@pytest.mark.gpu
@pytest.mark.skipif(not (torch.cuda.is_available() and TRITON_AVAILABLE), reason="requires CUDA and Triton")
class TestPackedCapacityModeCuda:
    """Bounded against dynamic on CUDA, where the Triton kernels run."""

    @pytest.mark.parametrize("case", list(CASES))
    def test_bounded_equals_dynamic(self, case):
        assert packed_depthwise_conv_kernel_available(torch.zeros(1, 16, device="cuda"))
        _check_bounded_equals_dynamic(case, "cuda")


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestPackedCapacityAttentionCuda:
    """Attention without a position term on CUDA, bounded against dynamic."""

    @pytest.mark.parametrize("dtype, tolerance", [(torch.float32, 1e-6), (torch.bfloat16, 2e-2)], ids=str)
    @pytest.mark.parametrize("dropout_p", [0.0, 0.3, 1.0])
    @pytest.mark.parametrize("kind", ["self", "cross", "causal"])
    def test_bounded_equals_dynamic(self, kind, dropout_p, dtype, tolerance):
        """Content rows and their gradients as without slack rows, slack rows and their gradients zero.

        Float32 runs memory-efficient attention and FlexAttention, bfloat16 FlashAttention where it is installed.
        """
        query_lengths = torch.tensor([5, 0, 13, 3, 0], device="cuda")
        key_lengths = torch.tensor([9, 4, 0, 30, 0], device="cuda") if kind == "cross" else query_lengths
        query_rows, key_rows = int(query_lengths.sum()), int(key_lengths.sum())
        generator = torch.Generator().manual_seed(0)
        content = [
            torch.randn(rows, 2, 16, generator=generator).to("cuda", dtype)
            for rows in (query_rows, key_rows, key_rows)
        ]
        upstream = torch.randn(query_rows, 2, 16, generator=generator).to("cuda", dtype)

        def run(slack):
            contexts = [
                PackedAttentionContext.from_lengths(
                    lengths,
                    total_capacity=int(lengths.sum()) + slack if slack else None,
                    max_seqlen=40 if slack else None,
                )
                for lengths in (query_lengths, key_lengths)
            ]
            if kind != "cross":
                contexts[1] = contexts[0]
            # the slack rows hold values the result must not depend on
            inputs = [torch.cat([t, t.new_full((slack,) + t.shape[1:], 7.0)]) for t in content]
            inputs = [t.requires_grad_() for t in inputs]
            torch.manual_seed(1)
            if kind == "self":
                out = packed_attention(*inputs, contexts[0], dropout_p=dropout_p)
            else:
                out = packed_cross_attention(*inputs, *contexts, causal=kind == "causal", dropout_p=dropout_p)
            gradients = torch.autograd.grad((out[:query_rows] * upstream).sum() + out[query_rows:].sum(), inputs)
            return out, gradients

        expected, expected_gradients = run(slack=0)
        actual, gradients = run(slack=6)
        assert actual.shape[0] == query_rows + 6
        assert torch.equal(actual[query_rows:], torch.zeros_like(actual[query_rows:]))
        torch.testing.assert_close(actual[:query_rows], expected, atol=tolerance, rtol=tolerance)
        for gradient, expected_gradient in zip(gradients, expected_gradients):
            rows = expected_gradient.shape[0]
            assert torch.equal(gradient[rows:], torch.zeros_like(gradient[rows:]))
            torch.testing.assert_close(gradient[:rows], expected_gradient, atol=tolerance, rtol=tolerance)
