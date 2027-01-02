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

import inspect

import pytest
import torch
import torch.nn.functional as F

from nemo.collections.asr.losses import CTCConsistencyLoss
from nemo.collections.asr.losses.ctc import CTCLoss
from nemo.collections.asr.parts.packed_sequence import PackedEncoderActivations


class TestCTCConsistencyLoss:
    @pytest.mark.unit
    def test_default_reduction_matches_ctc_loss(self):
        ctc_default = inspect.signature(CTCLoss.__init__).parameters["reduction"].default
        assert CTCConsistencyLoss().reduction == ctc_default == "mean_batch"

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction", ["none", "mean", "sum", "mean_batch", "mean_volume"])
    @pytest.mark.parametrize("with_targets", [False, True])
    def test_matches_per_pair_kl_reference(self, reduction, with_targets):
        torch.manual_seed(0)
        half_lengths = [7, 3, 5]
        half_targets = [4, 2, 3]
        padded, lengths, target_lengths = _make_two_view_padded(half_lengths, half_targets, vocab=11)
        tgt = target_lengths if with_targets else None

        criterion = CTCConsistencyLoss(reduction=reduction)
        expected = _reference_kl(padded, lengths, target_lengths=tgt, reduction=reduction)

        padded_in = padded.detach().clone().requires_grad_(True)
        padded_out = criterion(log_probs=padded_in, input_lengths=lengths, target_lengths=tgt)
        torch.testing.assert_close(padded_out, expected, rtol=1e-5, atol=1e-6)

        packed_in = _pack_from_padded(padded, lengths)
        packed_data = packed_in.data.detach().clone().requires_grad_(True)
        packed_out = criterion.forward_packed(packed_in.with_data(packed_data), target_lengths=tgt)
        torch.testing.assert_close(packed_out, expected, rtol=1e-5, atol=1e-6)

        padded_out.sum().backward()
        packed_out.sum().backward()
        expected_grad = _pack_from_padded(padded_in.grad, lengths).data
        torch.testing.assert_close(packed_data.grad, expected_grad, rtol=1e-5, atol=1e-6)
        # Padded frames past each utterance length receive exact zero gradient.
        for i, length in enumerate(lengths.tolist()):
            assert torch.all(padded_in.grad[i, length:] == 0)

    @pytest.mark.unit
    def test_identical_views_give_zero_loss_and_zero_gradient(self):
        torch.manual_seed(1)
        half_lengths = [6, 4]
        half_logits = torch.randn(2, 6, 9)
        logits = torch.cat([half_logits, half_logits], dim=0).requires_grad_(True)
        log_probs = F.log_softmax(logits, dim=-1)
        lengths = torch.tensor(half_lengths * 2, dtype=torch.long)

        criterion = CTCConsistencyLoss(reduction="sum")
        loss = criterion(log_probs=log_probs, input_lengths=lengths)
        torch.testing.assert_close(loss, torch.zeros(()), atol=1e-6, rtol=0.0)
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits), atol=1e-6, rtol=0.0)

    @pytest.mark.unit
    def test_stop_gradient_blocks_partner_branch(self):
        torch.manual_seed(2)
        v1_logits = torch.randn(2, 5, 7, requires_grad=True)
        v2_logits = torch.randn(2, 5, 7, requires_grad=True)
        lengths = torch.tensor([5, 3, 5, 3], dtype=torch.long)

        v1_lp = F.log_softmax(v1_logits, dim=-1)
        v2_lp = F.log_softmax(v2_logits, dim=-1)
        both = torch.cat([v1_lp, v2_lp], dim=0)

        criterion = CTCConsistencyLoss(reduction="none")
        per_seq = criterion(log_probs=both, input_lengths=lengths)
        # Backpropagating only through view-1 losses must leave view-2 gradients identically zero.
        per_seq[:2].sum().backward()
        assert v1_logits.grad is not None and v1_logits.grad.abs().sum().item() > 0.0
        assert v2_logits.grad is None or torch.all(v2_logits.grad == 0)

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction", ["none", "mean", "sum", "mean_batch", "mean_volume"])
    def test_packed_bounded_capacity_ignores_slack_and_nonfinite_padding(self, reduction):
        torch.manual_seed(3)
        half_lengths = [6, 4, 2]
        half_targets = [3, 2, 1]
        padded, lengths, target_lengths = _make_two_view_padded(half_lengths, half_targets, vocab=8)
        unbounded = _pack_from_padded(padded, lengths)

        extra_rows = 7
        extra_utts = 3
        bounded_data = torch.cat(
            [unbounded.data, torch.full((extra_rows, unbounded.data.shape[-1]), float("nan"))], dim=0
        )
        bounded_data[-2:, :] = float("inf")
        bounded_data.requires_grad_(True)
        bounded_lengths = F.pad(lengths, (0, extra_utts))
        bounded_targets = F.pad(target_lengths, (0, extra_utts))
        bounded_cu = F.pad(bounded_lengths.cumsum(0), (1, 0)).to(torch.int32)
        bounded = PackedEncoderActivations(
            data=bounded_data,
            lengths=bounded_lengths,
            cu_seqlens=bounded_cu,
            max_seqlen=max(half_lengths),
            bounded=True,
        )

        criterion = CTCConsistencyLoss(reduction=reduction)
        ref_data = unbounded.data.detach().clone().requires_grad_(True)
        ref_out = criterion.forward_packed(unbounded.with_data(ref_data), target_lengths=target_lengths)
        bounded_out = criterion.forward_packed(bounded, target_lengths=bounded_targets)

        if reduction == "none":
            torch.testing.assert_close(bounded_out[: lengths.numel()], ref_out, rtol=1e-5, atol=1e-6)
            assert torch.all(bounded_out[lengths.numel() :] == 0)
        else:
            torch.testing.assert_close(bounded_out, ref_out, rtol=1e-5, atol=1e-6)

        ref_out.sum().backward()
        bounded_out.sum().backward()
        valid_rows = unbounded.data.shape[0]
        torch.testing.assert_close(bounded_data.grad[:valid_rows], ref_data.grad, rtol=1e-5, atol=1e-6)
        assert torch.all(bounded_data.grad[valid_rows:] == 0)
        assert torch.isfinite(bounded_data.grad).all()

    @pytest.mark.unit
    def test_padded_ignores_nonfinite_padding_frames(self):
        torch.manual_seed(4)
        padded, lengths, target_lengths = _make_two_view_padded([5, 2], [3, 1], vocab=6)
        clean = padded.detach().clone().requires_grad_(True)
        poisoned = padded.detach().clone()
        poisoned[1, 2:, :] = float("nan")
        poisoned[3, 2:, :] = float("inf")
        poisoned.requires_grad_(True)

        criterion = CTCConsistencyLoss(reduction="mean_volume")
        clean_loss = criterion(log_probs=clean, input_lengths=lengths, target_lengths=target_lengths)
        poisoned_loss = criterion(log_probs=poisoned, input_lengths=lengths, target_lengths=target_lengths)
        torch.testing.assert_close(poisoned_loss, clean_loss, rtol=1e-5, atol=1e-6)

        clean_loss.backward()
        poisoned_loss.backward()
        torch.testing.assert_close(poisoned.grad, clean.grad, rtol=1e-5, atol=1e-6)
        assert torch.isfinite(poisoned.grad).all()

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction", ["none", "mean", "sum", "mean_batch", "mean_volume"])
    def test_empty_batch_and_zero_length_utterances(self, reduction):
        criterion = CTCConsistencyLoss(reduction=reduction)

        # Empty padded batch (B = 0) keeps autograd attached for all reductions including none.
        empty_lp = torch.zeros(0, 4, 5, requires_grad=True)
        empty_lens = torch.zeros(0, dtype=torch.long)
        empty_out = criterion(log_probs=empty_lp, input_lengths=empty_lens)
        assert empty_out.shape == ((0,) if reduction == "none" else ())
        assert empty_out.requires_grad
        empty_out.sum().backward()
        assert empty_lp.grad is not None and empty_lp.grad.shape == empty_lp.shape

        # Empty packed batch (B = 0, T = 0).
        empty_packed_data = torch.zeros(0, 5, requires_grad=True)
        empty_packed = PackedEncoderActivations(
            data=empty_packed_data,
            lengths=torch.zeros(0, dtype=torch.long),
            cu_seqlens=torch.zeros(1, dtype=torch.int32),
            max_seqlen=0,
            bounded=False,
        )
        empty_packed_out = criterion.forward_packed(empty_packed)
        assert empty_packed_out.shape == ((0,) if reduction == "none" else ())
        assert empty_packed_out.requires_grad
        empty_packed_out.sum().backward()
        assert empty_packed_data.grad is not None and empty_packed_data.grad.shape == (0, 5)

        # Bounded packed batch with all-zero lengths and NaN slack rows.
        zero_bounded_data = torch.full((6, 5), float("nan"), requires_grad=True)
        zero_bounded = PackedEncoderActivations(
            data=zero_bounded_data,
            lengths=torch.zeros(4, dtype=torch.long),
            cu_seqlens=torch.zeros(5, dtype=torch.int32),
            max_seqlen=4,
            bounded=True,
        )
        zero_bounded_out = criterion.forward_packed(zero_bounded)
        assert torch.all(zero_bounded_out == 0)
        zero_bounded_out.sum().backward()
        assert torch.all(zero_bounded_data.grad == 0) and torch.isfinite(zero_bounded_data.grad).all()

        # Non-empty batch where one pair has length 0 and another has positive length.
        torch.manual_seed(5)
        padded, lengths, target_lengths = _make_two_view_padded([4, 0], [2, 0], vocab=6)
        out_padded = criterion(log_probs=padded, input_lengths=lengths, target_lengths=target_lengths)
        out_packed = criterion.forward_packed(_pack_from_padded(padded, lengths), target_lengths=target_lengths)
        torch.testing.assert_close(out_padded, out_packed, rtol=1e-5, atol=1e-6)
        assert torch.isfinite(out_padded).all()

    @pytest.mark.unit
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_low_precision_inputs_compute_in_float32_forward_and_backward(self, dtype):
        torch.manual_seed(6)
        padded_f32, lengths, target_lengths = _make_two_view_padded([5, 4], [3, 2], vocab=12)
        padded_lp = padded_f32.to(dtype).detach().requires_grad_(True)
        criterion = CTCConsistencyLoss(reduction="mean_volume")

        loss_padded = criterion(log_probs=padded_lp, input_lengths=lengths, target_lengths=target_lengths)
        assert loss_padded.dtype == torch.float32
        loss_padded.backward()
        assert padded_lp.grad is not None and padded_lp.grad.dtype == dtype and torch.isfinite(padded_lp.grad).all()

        packed_f32 = _pack_from_padded(padded_f32, lengths)
        packed_data = packed_f32.data.to(dtype).detach().requires_grad_(True)
        loss_packed = criterion.forward_packed(packed_f32.with_data(packed_data), target_lengths=target_lengths)
        assert loss_packed.dtype == torch.float32
        torch.testing.assert_close(loss_packed, loss_padded, rtol=1e-4, atol=1e-5)
        loss_packed.backward()
        assert packed_data.grad is not None and packed_data.grad.dtype == dtype
        assert torch.isfinite(packed_data.grad).all()

    @pytest.mark.unit
    def test_validation_and_error_cases(self):
        with pytest.raises(ValueError, match="reduction"):
            CTCConsistencyLoss(reduction="invalid")
        with pytest.raises(TypeError, match="check_lengths"):
            CTCConsistencyLoss(check_lengths=1)  # type: ignore[arg-type]

        criterion = CTCConsistencyLoss()
        lp = F.log_softmax(torch.randn(3, 4, 5), dim=-1)
        with pytest.raises(ValueError, match="even batch size"):
            criterion(log_probs=lp, input_lengths=torch.tensor([4, 4, 4]))

        lp4 = F.log_softmax(torch.randn(4, 5, 6), dim=-1)
        with pytest.raises(ValueError, match="matching lengths"):
            criterion(log_probs=lp4, input_lengths=torch.tensor([5, 3, 5, 4]))
        with pytest.raises(ValueError, match="input_lengths must be in"):
            criterion(log_probs=lp4, input_lengths=torch.tensor([-1, 3, -1, 3]))
        with pytest.raises(ValueError, match="target_lengths must be non-negative"):
            criterion(
                log_probs=lp4,
                input_lengths=torch.tensor([5, 3, 5, 3]),
                target_lengths=torch.tensor([2, -1, 2, -1]),
            )
        with pytest.raises(TypeError, match="integer dtype"):
            criterion(log_probs=lp4, input_lengths=torch.tensor([5.0, 3.0, 5.0, 3.0]))
        with pytest.raises(TypeError, match="integer dtype"):
            criterion(
                log_probs=lp4,
                input_lengths=torch.tensor([5, 3, 5, 3]),
                target_lengths=torch.tensor([True, True, True, True]),
            )

        # check_lengths=False skips host validation on padded inputs.
        no_check = CTCConsistencyLoss(check_lengths=False)
        assert torch.isfinite(no_check(log_probs=lp4, input_lengths=torch.tensor([5, 3, 5, 3])))

        # Unbounded forward_packed rejects mismatched zero positions, odd batches, bad types, and target shape mismatch.
        for bad_lens in ([5, 0, 0, 5], [5, 5, 0], [5, 3, 5, 4]):
            lens = torch.tensor(bad_lens, dtype=torch.long)
            cu = F.pad(lens.cumsum(0), (1, 0)).to(torch.int32)
            bad_packed = PackedEncoderActivations(
                data=F.log_softmax(torch.randn(int(lens.sum()), 6), dim=-1),
                lengths=lens,
                cu_seqlens=cu,
                max_seqlen=5,
                bounded=False,
            )
            with pytest.raises(ValueError, match="two views"):
                criterion.forward_packed(bad_packed)

        good_lens = torch.tensor([4, 2, 4, 2], dtype=torch.long)
        good_cu = F.pad(good_lens.cumsum(0), (1, 0)).to(torch.int32)
        good_packed = PackedEncoderActivations(
            data=F.log_softmax(torch.randn(12, 6), dim=-1),
            lengths=good_lens,
            cu_seqlens=good_cu,
            max_seqlen=4,
            bounded=False,
        )
        with pytest.raises(TypeError, match="check_lengths"):
            criterion.forward_packed(good_packed, check_lengths="false")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="target_lengths shape"):
            criterion.forward_packed(good_packed, target_lengths=torch.tensor([1, 2]))
        with pytest.raises(TypeError, match="PackedEncoderActivations"):
            criterion.forward_packed(lp4)  # type: ignore[arg-type]

        # check_lengths=True overrides bounded=True validation skip.
        bad_bounded_lens = torch.tensor([4, 3, 4, 2, 0], dtype=torch.long)
        bad_bounded = PackedEncoderActivations(
            data=F.log_softmax(torch.randn(16, 6), dim=-1),
            lengths=bad_bounded_lens,
            cu_seqlens=F.pad(bad_bounded_lens.cumsum(0), (1, 0)).to(torch.int32),
            max_seqlen=4,
            bounded=True,
        )
        with pytest.raises(ValueError, match="two views"):
            criterion.forward_packed(bad_bounded, check_lengths=True)


class TestCTCConsistencyLossCompiledAndCaptured:
    @pytest.mark.unit
    @pytest.mark.run_only_on("GPU")
    @pytest.mark.parametrize("reduction", ["mean_volume", "mean", "none"])
    def test_packed_bounded_under_inductor_fullgraph_matches_eager(self, reduction):
        torch.manual_seed(31)
        device = torch.device("cuda")
        half_lengths = [120, 85, 64, 43]
        lengths = torch.tensor(half_lengths * 2, dtype=torch.long, device=device)
        target_lengths = torch.tensor([30, 22, 18, 12] * 2, dtype=torch.long, device=device)
        valid_rows = int(lengths.sum())
        row_capacity = valid_rows + 128
        raw_log_probs = F.log_softmax(torch.randn(row_capacity, 1025, device=device), dim=-1).to(torch.bfloat16)
        raw_log_probs[valid_rows:] = float("nan")
        padded_lengths = F.pad(lengths, (0, 4))
        cu_seqlens = F.pad(padded_lengths.cumsum(0), (1, 0)).to(torch.int32)
        padded_targets = F.pad(target_lengths, (0, 4))

        criterion = CTCConsistencyLoss(reduction=reduction)

        def step(log_probs, lens, cu, tgt_lens):
            # Pass bfloat16 log_probs with NaN slack rows directly to verify float32 upcast and slack isolation.
            packed = PackedEncoderActivations(
                data=log_probs,
                lengths=lens,
                cu_seqlens=cu,
                max_seqlen=256,
                bounded=True,
            )
            return criterion.forward_packed(packed, target_lengths=tgt_lens)

        eager_lp = raw_log_probs.clone().requires_grad_()
        eager_loss = step(eager_lp, padded_lengths, cu_seqlens, padded_targets)
        eager_loss.sum().backward()

        compiled_step = torch.compile(step, backend="inductor", fullgraph=True)
        compiled_lp = raw_log_probs.clone().requires_grad_()
        compiled_loss = compiled_step(compiled_lp, padded_lengths, cu_seqlens, padded_targets)
        compiled_loss.sum().backward()

        torch.testing.assert_close(compiled_loss, eager_loss, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(compiled_lp.grad, eager_lp.grad, rtol=1e-3, atol=1e-3)
        assert torch.all(compiled_lp.grad[valid_rows:] == 0)
        assert torch.isfinite(compiled_lp.grad).all()

    @pytest.mark.unit
    @pytest.mark.run_only_on("GPU")
    def test_packed_bounded_under_cuda_graph_replay(self):
        torch.manual_seed(32)
        device = torch.device("cuda")
        row_capacity = 256
        utt_capacity = 8
        vocab = 32

        static_log_probs = torch.zeros(row_capacity, vocab, device=device, dtype=torch.float32, requires_grad=True)
        static_lengths = torch.zeros(utt_capacity, dtype=torch.long, device=device)
        static_cu = torch.zeros(utt_capacity + 1, dtype=torch.int32, device=device)
        static_targets = torch.zeros(utt_capacity, dtype=torch.long, device=device)
        criterion = CTCConsistencyLoss(reduction="mean_volume")

        def load_batch(half_lens, half_tgts, seed):
            gen = torch.Generator(device=device).manual_seed(seed)
            lens = torch.tensor(half_lens * 2, dtype=torch.long, device=device)
            tgts = torch.tensor(half_tgts * 2, dtype=torch.long, device=device)
            valid = int(lens.sum())
            with torch.no_grad():
                static_log_probs.fill_(float("nan"))
                logits = torch.randn(valid, vocab, device=device, generator=gen)
                static_log_probs[:valid].copy_(F.log_softmax(logits, dim=-1))
                static_lengths.zero_()
                static_lengths[: lens.numel()].copy_(lens)
                static_targets.zero_()
                static_targets[: tgts.numel()].copy_(tgts)
                static_cu[0] = 0
                static_cu[1:].copy_(static_lengths.cumsum(0).to(torch.int32))

        def run_step():
            packed = PackedEncoderActivations(
                data=static_log_probs,
                lengths=static_lengths,
                cu_seqlens=static_cu,
                max_seqlen=64,
                bounded=True,
            )
            return criterion.forward_packed(packed, target_lengths=static_targets)

        # Warmup before capture.
        load_batch([30, 20], [12, 8], seed=100)
        warm_stream = torch.cuda.Stream()
        warm_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm_stream):
            for _ in range(2):
                static_log_probs.grad = None
                loss = run_step()
                loss.backward()
        torch.cuda.current_stream().wait_stream(warm_stream)

        # Capture forward + backward with zero host-device syncs.
        graph = torch.cuda.CUDAGraph()
        static_log_probs.grad = None
        with torch.cuda.graph(graph):
            captured_loss = run_step()
            captured_loss.backward()

        # Replay on a different batch shape (different utterance count and frame total) with NaN slack.
        load_batch([15, 25, 18], [6, 9, 7], seed=200)
        graph.replay()
        torch.cuda.synchronize()
        replayed_loss = captured_loss.detach().clone()
        replayed_grad = static_log_probs.grad.detach().clone()

        static_log_probs.grad = None
        eager_loss = run_step()
        eager_loss.backward()
        torch.testing.assert_close(replayed_loss, eager_loss, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(replayed_grad, static_log_probs.grad, rtol=1e-5, atol=1e-6)
        assert torch.all(replayed_grad[116:] == 0)
        assert torch.isfinite(replayed_grad).all()


def _make_two_view_padded(
    half_lengths: list[int], half_targets: list[int], vocab: int, *, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    half = len(half_lengths)
    max_frames = max(half_lengths) if half_lengths else 0
    logits = torch.randn(2 * half, max_frames, vocab, dtype=dtype)
    log_probs = F.log_softmax(logits.float(), dim=-1).to(dtype)
    lengths = torch.tensor(half_lengths * 2, dtype=torch.long)
    target_lengths = torch.tensor(half_targets * 2, dtype=torch.long)
    return log_probs, lengths, target_lengths


def _pack_from_padded(padded: torch.Tensor, lengths: torch.Tensor) -> PackedEncoderActivations:
    pieces = [padded[i, : int(lengths[i])] for i in range(lengths.numel())]
    data = torch.cat(pieces, dim=0) if pieces else padded.new_empty((0, padded.shape[-1]))
    cu_seqlens = F.pad(lengths.cumsum(0), (1, 0)).to(torch.int32)
    max_seqlen = int(lengths.max()) if lengths.numel() > 0 else 0
    return PackedEncoderActivations(
        data=data,
        lengths=lengths,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        bounded=False,
    )


def _reference_kl(
    log_probs: torch.Tensor,
    lengths: torch.Tensor,
    *,
    target_lengths: torch.Tensor | None,
    reduction: str,
) -> torch.Tensor:
    """Straightforward per-pair reference using ``F.kl_div(..., log_target=True)`` on unpadded slices."""
    batch_size = log_probs.shape[0]
    half = batch_size // 2
    per_seq = []
    for i in range(batch_size):
        partner = i + half if i < half else i - half
        length = int(lengths[i])
        if length == 0:
            per_seq.append(log_probs.new_zeros((), dtype=torch.float32))
            continue
        own = log_probs[i, :length].float()
        tgt = log_probs[partner, :length].detach().float()
        per_seq.append(F.kl_div(own, tgt, reduction="sum", log_target=True))
    per_seq_t = torch.stack(per_seq) if per_seq else log_probs.new_empty((0,), dtype=torch.float32)
    if reduction == "none":
        return per_seq_t
    if reduction == "sum":
        return per_seq_t.sum()
    if reduction == "mean_volume":
        denom = target_lengths.sum() if target_lengths is not None else lengths.sum()
        return per_seq_t.sum() / denom.to(torch.float32).clamp(min=1)
    active = (lengths > 0).sum().clamp(min=1).to(torch.float32)
    if reduction == "mean_batch":
        return per_seq_t.sum() / active
    denom = target_lengths if target_lengths is not None else lengths
    return (per_seq_t / denom.to(torch.float32).clamp(min=1)).sum() / active
