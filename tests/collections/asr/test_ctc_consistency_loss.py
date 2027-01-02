# SPDX-FileCopyrightText: Copyright (c) 2027, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

import pytest
import torch
import torch.nn.functional as F

from nemo.collections.asr.losses import CTCConsistencyLoss
from nemo.collections.asr.parts.packed_sequence import PackedEncoderActivations, pack_encoder_output


def _reference_per_seq_kl(log_probs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Per-utterance reference KL(sg(p_partner) || p_own) summed over valid frames."""
    half = lengths.numel() // 2
    per_seq = []
    for i in range(lengths.numel()):
        partner = i + half if i < half else i - half
        length = int(lengths[i])
        if length == 0:
            per_seq.append(log_probs.new_zeros((), dtype=torch.float32))
            continue
        own = log_probs[i, :length].float()
        other = log_probs[partner, :length].float().detach()
        per_seq.append(F.kl_div(own, other, reduction="sum", log_target=True))
    return torch.stack(per_seq)


def _reduce_reference(
    per_seq: torch.Tensor,
    lengths: torch.Tensor,
    target_lengths: torch.Tensor | None,
    reduction: str,
) -> torch.Tensor:
    if reduction == "none":
        return per_seq
    if reduction == "sum":
        return per_seq.sum()
    if reduction == "mean_volume":
        denom = target_lengths.sum() if target_lengths is not None else lengths.sum()
        return per_seq.sum() / denom.to(torch.float32).clamp(min=1)
    active = (lengths > 0).sum().clamp(min=1).to(torch.float32)
    if reduction == "mean_batch":
        return per_seq.sum() / active
    denom = target_lengths if target_lengths is not None else lengths
    return (per_seq / denom.to(torch.float32).clamp(min=1)).sum() / active


def _make_bounded_packed(
    flat_data: torch.Tensor,
    lengths: torch.Tensor,
    *,
    row_capacity: int,
    utterance_capacity: int,
    max_seqlen: int,
    slack_value: float = 0.0,
) -> PackedEncoderActivations:
    """Embed a token-flat tensor into capacity-mode buffers with trailing slack rows and empty slots."""
    rows, vocab = flat_data.shape
    padded_data = flat_data.new_full((row_capacity, vocab), slack_value)
    padded_data[:rows] = flat_data
    padded_lengths = F.pad(lengths.to(torch.long), (0, utterance_capacity - lengths.numel()))
    cu_seqlens = F.pad(padded_lengths.cumsum(0), (1, 0)).to(torch.int32)
    return PackedEncoderActivations(
        data=padded_data,
        lengths=padded_lengths,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        bounded=True,
    )


class TestCTCConsistencyLoss:
    """Padded and sequence-packed CR-CTC consistency loss against per-pair KL reference."""

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction", ["none", "mean", "sum", "mean_batch", "mean_volume"])
    @pytest.mark.parametrize("with_targets", [False, True])
    def test_matches_per_pair_kl_reference(self, reduction, with_targets):
        torch.manual_seed(13)
        half_lengths = [11, 7, 3]
        lengths = torch.tensor(half_lengths * 2, dtype=torch.long)
        target_lengths = torch.tensor([5, 4, 2] * 2, dtype=torch.long) if with_targets else None
        raw = torch.randn(len(lengths), max(half_lengths) + 2, 17, dtype=torch.float32)

        ref_logits = raw.clone().requires_grad_()
        pad_logits = raw.clone().requires_grad_()
        pkd_logits = raw.clone().requires_grad_()

        ref_per_seq = _reference_per_seq_kl(F.log_softmax(ref_logits, dim=-1), lengths)
        expected = _reduce_reference(ref_per_seq, lengths, target_lengths, reduction)

        criterion = CTCConsistencyLoss(reduction=reduction)
        padded_out = criterion(
            log_probs=F.log_softmax(pad_logits, dim=-1),
            input_lengths=lengths,
            target_lengths=target_lengths,
        )
        packed = pack_encoder_output(F.log_softmax(pkd_logits, dim=-1), lengths)
        packed_out = criterion.forward_packed(packed, target_lengths=target_lengths)

        torch.testing.assert_close(padded_out, expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(packed_out, expected, rtol=1e-5, atol=1e-6)

        expected.sum().backward()
        padded_out.sum().backward()
        packed_out.sum().backward()
        torch.testing.assert_close(pad_logits.grad, ref_logits.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(pkd_logits.grad, ref_logits.grad, rtol=1e-5, atol=1e-6)

    @pytest.mark.unit
    def test_identical_views_give_zero_loss_and_zero_gradient(self):
        torch.manual_seed(3)
        half = torch.randn(3, 9, 13)
        raw = torch.cat([half, half], dim=0)
        lengths = torch.tensor([9, 5, 2, 9, 5, 2], dtype=torch.long)

        criterion = CTCConsistencyLoss(reduction="sum")
        pad_logits = raw.clone().requires_grad_()
        pad_loss = criterion(log_probs=F.log_softmax(pad_logits, dim=-1), input_lengths=lengths)
        assert pad_loss.item() == pytest.approx(0.0, abs=1e-6)
        pad_loss.backward()
        torch.testing.assert_close(pad_logits.grad, torch.zeros_like(pad_logits), atol=1e-6, rtol=1e-5)

        pkd_logits = raw.clone().requires_grad_()
        pkd_loss = criterion.forward_packed(pack_encoder_output(F.log_softmax(pkd_logits, dim=-1), lengths))
        assert pkd_loss.item() == pytest.approx(0.0, abs=1e-6)
        pkd_loss.backward()
        torch.testing.assert_close(pkd_logits.grad, torch.zeros_like(pkd_logits), atol=1e-6, rtol=1e-5)

    @pytest.mark.unit
    def test_stop_gradient_blocks_partner_branch(self):
        torch.manual_seed(5)
        lengths = torch.tensor([4, 2, 4, 2], dtype=torch.long)
        raw = torch.randn(4, 4, 9)
        lp = F.log_softmax(raw, dim=-1).detach().requires_grad_()

        criterion = CTCConsistencyLoss(reduction="sum")
        loss = criterion(log_probs=lp, input_lengths=lengths)
        loss.backward()

        # With stop-gradient on the partner distribution, d/d(log p_own) KL(sg(p_partner) || p_own) = -p_partner.
        expected_grad = torch.zeros_like(lp)
        for i, length in enumerate(lengths.tolist()):
            partner = i + 2 if i < 2 else i - 2
            expected_grad[i, :length] = -lp[partner, :length].detach().exp()
        torch.testing.assert_close(lp.grad, expected_grad, rtol=1e-5, atol=1e-6)

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction", ["none", "mean", "sum", "mean_batch", "mean_volume"])
    def test_bounded_packed_with_slack_and_nan_matches_unbounded(self, reduction):
        torch.manual_seed(17)
        lengths = torch.tensor([7, 4, 7, 4], dtype=torch.long)
        target_lengths = torch.tensor([3, 2, 3, 2], dtype=torch.long)
        valid_rows = int(lengths.sum())
        raw_flat = F.log_softmax(torch.randn(valid_rows, 11), dim=-1)

        unbounded_data = raw_flat.clone().requires_grad_()
        unbounded = PackedEncoderActivations(
            data=unbounded_data,
            lengths=lengths,
            cu_seqlens=F.pad(lengths.cumsum(0), (1, 0)).to(torch.int32),
            max_seqlen=7,
            bounded=False,
        )
        bounded = _make_bounded_packed(
            raw_flat,
            lengths,
            row_capacity=valid_rows + 10,
            utterance_capacity=lengths.numel() + 3,
            max_seqlen=12,
            slack_value=float("nan"),
        )
        bounded_data = bounded.data.detach().clone().requires_grad_()
        bounded = bounded.with_data(bounded_data)
        padded_targets = F.pad(target_lengths, (0, 3))

        criterion = CTCConsistencyLoss(reduction=reduction)
        expected = criterion.forward_packed(unbounded, target_lengths=target_lengths)
        actual = criterion.forward_packed(bounded, target_lengths=padded_targets)
        if reduction == "none":
            torch.testing.assert_close(actual[: lengths.numel()], expected, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(actual[lengths.numel() :], torch.zeros(3))
        else:
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

        expected.sum().backward()
        actual.sum().backward()
        torch.testing.assert_close(bounded_data.grad[:valid_rows], unbounded_data.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(bounded_data.grad[valid_rows:], torch.zeros_like(bounded_data.grad[valid_rows:]))

    @pytest.mark.unit
    def test_padded_nan_beyond_lengths_does_not_leak(self):
        torch.manual_seed(19)
        lengths = torch.tensor([5, 3, 5, 3], dtype=torch.long)
        clean = F.log_softmax(torch.randn(4, 8, 9), dim=-1)
        dirty = clean.clone()
        for i, length in enumerate(lengths.tolist()):
            dirty[i, length:] = float("nan")
        clean_lp = clean.detach().requires_grad_()
        dirty_lp = dirty.detach().requires_grad_()

        criterion = CTCConsistencyLoss(reduction="sum")
        expected = criterion(log_probs=clean_lp, input_lengths=lengths)
        actual = criterion(log_probs=dirty_lp, input_lengths=lengths)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

        expected.backward()
        actual.backward()
        for i, length in enumerate(lengths.tolist()):
            torch.testing.assert_close(dirty_lp.grad[i, :length], clean_lp.grad[i, :length], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(dirty_lp.grad[i, length:], torch.zeros_like(dirty_lp.grad[i, length:]))

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction", ["none", "mean", "sum", "mean_batch", "mean_volume"])
    def test_empty_batch_and_zero_length_utterances(self, reduction):
        criterion = CTCConsistencyLoss(reduction=reduction)
        empty_lp = torch.zeros(0, 4, 5, requires_grad=True)
        empty_out = criterion(log_probs=empty_lp, input_lengths=torch.zeros(0, dtype=torch.long))
        if reduction == "none":
            assert empty_out.shape == (0,)
        else:
            assert empty_out.item() == 0.0
            empty_out.backward()
            assert empty_lp.grad.shape == empty_lp.shape

        zero_lengths = torch.zeros(2, dtype=torch.long)
        zero_pad = torch.zeros(2, 3, 5, requires_grad=True)
        out_pad = criterion(log_probs=zero_pad, input_lengths=zero_lengths)
        torch.testing.assert_close(out_pad, torch.zeros_like(out_pad))
        out_pad.sum().backward()
        torch.testing.assert_close(zero_pad.grad, torch.zeros_like(zero_pad))

        zero_flat = torch.zeros(0, 5, requires_grad=True)
        zero_packed = PackedEncoderActivations(
            data=zero_flat,
            lengths=zero_lengths,
            cu_seqlens=torch.zeros(3, dtype=torch.int32),
            max_seqlen=0,
            bounded=False,
        )
        out_pkd = criterion.forward_packed(zero_packed)
        torch.testing.assert_close(out_pkd, torch.zeros_like(out_pkd))
        out_pkd.sum().backward()
        assert zero_flat.grad.shape == (0, 5)

    @pytest.mark.unit
    def test_bfloat16_inputs_compute_in_float32(self):
        torch.manual_seed(23)
        lengths = torch.tensor([6, 4, 6, 4], dtype=torch.long)
        lp_fp32 = F.log_softmax(torch.randn(4, 6, 15), dim=-1)
        lp_bf16 = lp_fp32.to(torch.bfloat16)
        criterion = CTCConsistencyLoss(reduction="sum")
        out_bf16 = criterion(log_probs=lp_bf16, input_lengths=lengths)
        out_ref = criterion(log_probs=lp_bf16.float(), input_lengths=lengths)
        assert out_bf16.dtype == torch.float32
        torch.testing.assert_close(out_bf16, out_ref)

    @pytest.mark.unit
    def test_validation_and_error_cases(self):
        with pytest.raises(ValueError, match="reduction"):
            CTCConsistencyLoss(reduction="invalid")
        with pytest.raises(TypeError, match="check_lengths"):
            CTCConsistencyLoss(check_lengths=1)

        criterion = CTCConsistencyLoss()
        with pytest.raises(TypeError, match="PackedEncoderActivations"):
            criterion.forward_packed(torch.zeros(2, 4, 5))
        with pytest.raises(ValueError, match="even batch size"):
            criterion(log_probs=torch.zeros(3, 4, 5), input_lengths=torch.tensor([4, 3, 2]))
        with pytest.raises(ValueError, match="matching lengths"):
            criterion(log_probs=torch.zeros(4, 4, 5), input_lengths=torch.tensor([4, 3, 4, 2]))
        with pytest.raises(ValueError, match="input_lengths must be in"):
            criterion(log_probs=torch.zeros(2, 4, 5), input_lengths=torch.tensor([5, 5]))
        with pytest.raises(ValueError, match="target_lengths shape"):
            criterion(
                log_probs=torch.zeros(2, 4, 5),
                input_lengths=torch.tensor([4, 4]),
                target_lengths=torch.tensor([2]),
            )
        bad_packed = pack_encoder_output(torch.zeros(4, 5, 6), torch.tensor([5, 3, 3, 5]))
        with pytest.raises(ValueError, match="not two views"):
            criterion.forward_packed(bad_packed)


@pytest.mark.run_only_on("GPU")
class TestCTCConsistencyLossCompiledAndCaptured:
    """Verify Torch Inductor tracing and CUDA graph capture/replay in capacity mode."""

    def test_packed_bounded_under_inductor_fullgraph_matches_eager(self):
        torch.manual_seed(31)
        device = torch.device("cuda")
        half_lengths = [120, 85, 64, 43]
        lengths = torch.tensor(half_lengths * 2, dtype=torch.long, device=device)
        target_lengths = torch.tensor([30, 22, 18, 12] * 2, dtype=torch.long, device=device)
        valid_rows = int(lengths.sum())
        row_capacity = valid_rows + 128
        utterance_capacity = lengths.numel() + 4
        raw_logits = torch.randn(row_capacity, 1025, device=device, dtype=torch.bfloat16)
        padded_lengths = F.pad(lengths, (0, 4))
        cu_seqlens = F.pad(padded_lengths.cumsum(0), (1, 0)).to(torch.int32)
        padded_targets = F.pad(target_lengths, (0, 4))

        criterion = CTCConsistencyLoss(reduction="mean_volume")

        def step(logits, lens, cu, tgt_lens):
            packed = PackedEncoderActivations(
                data=F.log_softmax(logits.float(), dim=-1),
                lengths=lens,
                cu_seqlens=cu,
                max_seqlen=256,
                bounded=True,
            )
            return criterion.forward_packed(packed, target_lengths=tgt_lens)

        eager_logits = raw_logits.clone().requires_grad_()
        eager_loss = step(eager_logits, padded_lengths, cu_seqlens, padded_targets)
        eager_loss.backward()

        compiled_step = torch.compile(step, backend="inductor", fullgraph=True)
        compiled_logits = raw_logits.clone().requires_grad_()
        compiled_loss = compiled_step(compiled_logits, padded_lengths, cu_seqlens, padded_targets)
        compiled_loss.backward()

        torch.testing.assert_close(compiled_loss, eager_loss, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(compiled_logits.grad, eager_logits.grad, rtol=1e-2, atol=1e-3)

    def test_packed_bounded_under_cuda_graph_replay(self):
        torch.manual_seed(37)
        device = torch.device("cuda")
        row_capacity = 256
        utterance_capacity = 8
        vocab = 64

        criterion = CTCConsistencyLoss(reduction="sum")
        static_lp = torch.zeros(row_capacity, vocab, device=device, dtype=torch.float32, requires_grad=True)
        static_lengths = torch.zeros(utterance_capacity, device=device, dtype=torch.long)
        static_cu = torch.zeros(utterance_capacity + 1, device=device, dtype=torch.int32)

        def fill(half_lengths: list[int], seed: int) -> None:
            g = torch.Generator(device=device).manual_seed(seed)
            lens = torch.tensor(half_lengths * 2, dtype=torch.long, device=device)
            static_lengths.zero_()
            static_lengths[: lens.numel()].copy_(lens)
            static_cu.zero_()
            static_cu[1:].copy_(static_lengths.cumsum(0).to(torch.int32))
            with torch.no_grad():
                static_lp.copy_(F.log_softmax(torch.randn(row_capacity, vocab, device=device, generator=g), dim=-1))
            if static_lp.grad is not None:
                static_lp.grad.zero_()

        def run():
            packed = PackedEncoderActivations(
                data=static_lp,
                lengths=static_lengths,
                cu_seqlens=static_cu,
                max_seqlen=64,
                bounded=True,
            )
            out = criterion.forward_packed(packed)
            out.backward()
            return out

        fill([20, 15], seed=1)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                if static_lp.grad is not None:
                    static_lp.grad.zero_()
                run()
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        if static_lp.grad is not None:
            static_lp.grad.zero_()
        with torch.cuda.graph(graph, stream=stream):
            static_out = run()

        # Replay with a different active utterance count and different lengths.
        fill([30, 18, 12], seed=2)
        graph.replay()
        replayed_loss = static_out.detach().clone()
        replayed_grad = static_lp.grad.detach().clone()

        eager_lp = static_lp.detach().clone().requires_grad_()
        eager_packed = PackedEncoderActivations(
            data=eager_lp,
            lengths=static_lengths.clone(),
            cu_seqlens=static_cu.clone(),
            max_seqlen=64,
            bounded=True,
        )
        eager_loss = criterion.forward_packed(eager_packed)
        eager_loss.backward()

        torch.testing.assert_close(replayed_loss, eager_loss, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(replayed_grad, eager_lp.grad, rtol=1e-5, atol=1e-6)
