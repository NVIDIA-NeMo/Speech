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

import pytest
import torch
from functorch.compile import aot_function, make_boxed_func

from nemo.collections.asr.losses import ctc as ctc_module
from nemo.collections.asr.losses.ctc import CTCLoss
from nemo.collections.asr.parts.packed_sequence import pack_encoder_output
from nemo.core.utils.optional_libs import TRITON_AVAILABLE

CUDA_TRITON_AVAILABLE = TRITON_AVAILABLE and torch.cuda.is_available()


class TestPackedCTCLoss:
    """`forward_packed` against `forward`: loss and gradient parity, edge cases and input checks."""

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction", ["none", "mean", "sum", "mean_batch", "mean_volume"])
    def test_loss_and_gradient_match_padded(self, reduction):
        torch.manual_seed(7)
        lengths = torch.tensor([8, 5, 2])
        target_lengths = torch.tensor([3, 1, 0])
        targets = torch.tensor([[1, 1, 2], [2, 0, 0], [0, 0, 0]])
        dense_logits = torch.randn(3, 11, 5, dtype=torch.float64, requires_grad=True)
        packed_logits = dense_logits.detach().clone().requires_grad_()
        criterion = CTCLoss(num_classes=4, reduction=reduction)
        expected = criterion(
            log_probs=dense_logits.log_softmax(-1),
            targets=targets,
            input_lengths=lengths,
            target_lengths=target_lengths,
        )
        packed = pack_encoder_output(packed_logits.log_softmax(-1), lengths)
        actual = criterion.forward_packed(packed, targets, target_lengths)
        torch.testing.assert_close(actual, expected)
        expected.sum().backward()
        actual.sum().backward()
        torch.testing.assert_close(packed_logits.grad, dense_logits.grad)

    @pytest.mark.unit
    @pytest.mark.parametrize("zero_infinity", [False, True])
    def test_impossible_alignment(self, zero_infinity):
        logits = torch.tensor([[[1.0, 0.5, -0.5]]], requires_grad=True)
        lengths = torch.tensor([1])
        targets = torch.tensor([[0, 0]])
        target_lengths = torch.tensor([2])
        criterion = CTCLoss(num_classes=2, zero_infinity=zero_infinity)
        packed = pack_encoder_output(logits.log_softmax(-1), lengths)
        actual = criterion.forward_packed(packed, targets, target_lengths)
        if zero_infinity:
            assert actual.item() == 0.0
            actual.backward()
            torch.testing.assert_close(logits.grad, torch.zeros_like(logits))
        else:
            assert torch.isposinf(actual)

    @pytest.mark.unit
    @pytest.mark.parametrize("zero_infinity", [False, True])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
    def test_batch_without_frames(self, zero_infinity, dtype, device):
        """No utterance has a frame: the loss of ``forward`` on one padding frame, and backward runs.

        Float32 on CUDA runs the kernel, every other case the padded kernel.
        """
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        lengths = torch.zeros(2, dtype=torch.long, device=device)
        targets = torch.tensor([[1, 0], [0, 0]], device=device)
        target_lengths = torch.tensor([1, 0], device=device)
        dense_logits = torch.zeros(2, 1, 3, dtype=dtype, device=device, requires_grad=True)
        packed_logits = torch.zeros(2, 0, 3, dtype=dtype, device=device, requires_grad=True)
        criterion = CTCLoss(num_classes=2, reduction="none", zero_infinity=zero_infinity)
        expected = criterion(
            log_probs=dense_logits.log_softmax(-1),
            targets=targets,
            input_lengths=lengths,
            target_lengths=target_lengths,
        )
        packed = pack_encoder_output(packed_logits.log_softmax(-1), lengths)
        actual = criterion.forward_packed(packed, targets, target_lengths)
        torch.testing.assert_close(actual, expected)
        assert actual.tolist() == [0.0 if zero_infinity else float("inf"), 0.0]
        if zero_infinity:
            actual.sum().backward()
            assert packed_logits.grad.shape == packed_logits.shape

    @pytest.mark.unit
    def test_rejects_padded_log_probs(self):
        criterion = CTCLoss(num_classes=2)
        with pytest.raises(TypeError, match="PackedEncoderActivations"):
            criterion.forward_packed(torch.zeros(1, 3, 3), torch.zeros(1, 1, dtype=torch.long), torch.tensor([1]))


@pytest.mark.skipif(not CUDA_TRITON_AVAILABLE, reason="the packed CTC loss kernel needs CUDA and Triton")
@pytest.mark.gpu
class TestPackedCTCLossKernel:
    """On CUDA `forward_packed` runs the Triton kernel over the token-flat log probabilities:
    loss and gradient parity with the padded `forward`, the edge cases of the recursion, dtypes."""

    @staticmethod
    def _compare(criterion, logits, lengths, targets, target_lengths, *, atol=1e-5, rtol=1e-5, autocast=False):
        """Loss and gradient of `forward_packed` (the kernel) against `forward` (padded) on the same logits."""
        dense = logits.detach().clone().requires_grad_()
        flat = logits.detach().clone().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            expected = criterion(
                log_probs=dense.log_softmax(-1), targets=targets, input_lengths=lengths, target_lengths=target_lengths
            )
            packed = pack_encoder_output(flat.log_softmax(-1), lengths)
            actual = criterion.forward_packed(packed, targets, target_lengths)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        expected.sum().backward()
        actual.sum().backward()
        torch.testing.assert_close(flat.grad, dense.grad, atol=atol, rtol=rtol)
        return actual

    @staticmethod
    def _small_case(device):
        torch.manual_seed(7)
        lengths = torch.tensor([8, 5, 2], device=device)
        target_lengths = torch.tensor([3, 1, 0], device=device)
        targets = torch.tensor([[1, 1, 2], [2, 0, 0], [0, 0, 0]], device=device)
        logits = torch.randn(3, 11, 5, device=device)
        return logits, lengths, targets, target_lengths

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction", ["none", "mean", "sum", "mean_batch", "mean_volume"])
    def test_loss_and_gradient_match_padded(self, reduction):
        logits, lengths, targets, target_lengths = self._small_case("cuda")
        criterion = CTCLoss(num_classes=4, reduction=reduction)
        self._compare(criterion, logits, lengths, targets, target_lengths)

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction", ["none", "mean", "sum", "mean_batch", "mean_volume"])
    @pytest.mark.parametrize("on_cpu", ["targets", "target_lengths", "both"])
    def test_cpu_target_metadata(self, reduction, on_cpu):
        # the targets and their lengths may stay on the CPU, as forward accepts them
        logits, lengths, targets, target_lengths = self._small_case("cuda")
        if on_cpu != "target_lengths":
            targets = targets.cpu()
        if on_cpu != "targets":
            target_lengths = target_lengths.cpu()
        self._compare(CTCLoss(num_classes=4, reduction=reduction), logits, lengths, targets, target_lengths)

    @pytest.mark.unit
    def test_kernel_path_is_taken(self, monkeypatch):
        def no_unpack(*args, **kwargs):
            raise AssertionError("forward_packed formed the padded log probabilities on CUDA")

        monkeypatch.setattr(ctc_module, "unpack_encoder_output", no_unpack)
        logits, lengths, targets, target_lengths = self._small_case("cuda")
        self._compare(CTCLoss(num_classes=4), logits, lengths, targets, target_lengths)

    @pytest.mark.unit
    def test_packed_ctc_loss_function(self):
        from nemo.collections.asr.parts.triton.ctc_loss import packed_ctc_loss

        logits, lengths, targets, target_lengths = self._small_case("cuda")
        log_probs = logits.log_softmax(-1)
        packed = pack_encoder_output(log_probs, lengths)
        losses = packed_ctc_loss(
            packed.data, packed.cu_seqlens, packed.lengths, targets, target_lengths, blank=4, zero_infinity=False
        )
        expected = torch.nn.functional.ctc_loss(
            log_probs.transpose(0, 1), targets, lengths, target_lengths, blank=4, reduction="none"
        )
        assert losses.shape == (3,) and losses.dtype == torch.float32
        torch.testing.assert_close(losses, expected, atol=1e-5, rtol=1e-5)

    @pytest.mark.unit
    def test_repeated_and_blank_labels(self):
        # a repeated label needs the blank between its two copies, and a blank id inside the targets is a label
        # that may not skip, as in the padded kernel
        torch.manual_seed(3)
        lengths = torch.tensor([9, 9, 7], device="cuda")
        targets = torch.tensor([[1, 1, 2, 2], [4, 4, 1, 0], [2, 4, 2, 0]], device="cuda")
        target_lengths = torch.tensor([4, 3, 3], device="cuda")
        logits = torch.randn(3, 9, 5, device="cuda")
        self._compare(CTCLoss(num_classes=4, reduction="none"), logits, lengths, targets, target_lengths)

    @pytest.mark.unit
    def test_empty_targets(self):
        torch.manual_seed(5)
        lengths = torch.tensor([6, 3], device="cuda")
        targets = torch.zeros(2, 0, dtype=torch.long, device="cuda")
        target_lengths = torch.tensor([0, 0], device="cuda")
        logits = torch.randn(2, 6, 3, device="cuda")
        self._compare(CTCLoss(num_classes=2, reduction="none"), logits, lengths, targets, target_lengths)

    @pytest.mark.unit
    @pytest.mark.parametrize("zero_infinity", [False, True])
    def test_zero_length_utterance(self, zero_infinity):
        # an utterance without frames: loss zero without targets, infinite (or zero) with targets, no gradient
        torch.manual_seed(11)
        lengths = torch.tensor([5, 0, 3], device="cuda")
        targets = torch.tensor([[1, 2], [1, 0], [2, 0]], device="cuda")
        target_lengths = torch.tensor([2, 1, 1], device="cuda")
        logits = torch.randn(3, 5, 4, device="cuda")
        criterion = CTCLoss(num_classes=3, reduction="none", zero_infinity=zero_infinity)
        losses = self._compare(criterion, logits, lengths, targets, target_lengths)
        assert losses[1].item() == (0.0 if zero_infinity else float("inf"))
        target_lengths[1] = 0
        losses = self._compare(criterion, logits, lengths, targets, target_lengths)
        assert losses[1].item() == 0.0

    @pytest.mark.unit
    @pytest.mark.parametrize("zero_infinity", [False, True])
    def test_impossible_alignment(self, zero_infinity):
        logits = torch.tensor([[[1.0, 0.5, -0.5]], [[0.2, 0.1, 0.0]]], device="cuda", requires_grad=True)
        lengths = torch.tensor([1, 1], device="cuda")
        targets = torch.tensor([[0, 0], [1, 0]], device="cuda")
        target_lengths = torch.tensor([2, 1], device="cuda")
        criterion = CTCLoss(num_classes=2, reduction="none", zero_infinity=zero_infinity)
        packed = pack_encoder_output(logits.log_softmax(-1), lengths)
        actual = criterion.forward_packed(packed, targets, target_lengths)
        if zero_infinity:
            assert actual[0].item() == 0.0
            actual.sum().backward()
            torch.testing.assert_close(logits.grad[0], torch.zeros_like(logits[0]))
            assert logits.grad[1].abs().sum() > 0
        else:
            assert torch.isposinf(actual[0])
            assert torch.isfinite(actual[1])

    @pytest.mark.unit
    def test_production_shape(self):
        # long utterances of different lengths, a vocabulary of 1,027 classes, one target per six frames
        torch.manual_seed(13)
        lengths = torch.tensor([667, 401, 123, 50, 599, 300], device="cuda")
        target_lengths = lengths // 6
        targets = torch.randint(0, 1026, (6, int(target_lengths.max())), device="cuda")
        logits = torch.randn(6, 667, 1027, device="cuda")
        # both kernels form the posteriors from alpha + beta + nll in float32, which at magnitude 1e3 carries 1e-4
        criterion = CTCLoss(num_classes=1026, reduction="mean_batch")
        # float32 scores of about 1e4 over 1,500 frames: both kernels round at about 1e-3
        self._compare(criterion, logits, lengths, targets, target_lengths, atol=2e-3, rtol=2e-3)

    @pytest.mark.unit
    def test_float32_under_autocast(self):
        logits, lengths, targets, target_lengths = self._small_case("cuda")
        self._compare(CTCLoss(num_classes=4, reduction="sum"), logits, lengths, targets, target_lengths, autocast=True)

    @pytest.mark.unit
    def test_bfloat16_log_probs(self):
        # bfloat16 log probabilities are read as they are; the padded kernel takes them through autocast's float32 cast
        logits, lengths, targets, target_lengths = self._small_case("cuda")
        dense = logits.to(torch.bfloat16).requires_grad_()
        flat = dense.detach().clone().requires_grad_()
        criterion = CTCLoss(num_classes=4, reduction="sum")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            expected = criterion(
                log_probs=dense.log_softmax(-1), targets=targets, input_lengths=lengths, target_lengths=target_lengths
            )
        packed = pack_encoder_output(flat.log_softmax(-1), lengths)
        assert packed.data.dtype == torch.bfloat16
        actual = criterion.forward_packed(packed, targets, target_lengths)
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        expected.backward()
        actual.backward()
        assert flat.grad.dtype == torch.bfloat16
        torch.testing.assert_close(flat.grad, dense.grad)

    @pytest.mark.unit
    def test_float64_takes_padded_path(self, monkeypatch):
        # the kernel computes in float32; float64 log probabilities keep the padded kernel and its precision
        def no_kernel(*args, **kwargs):
            raise AssertionError("forward_packed ran the kernel on float64 log probabilities")

        monkeypatch.setattr(ctc_module, "packed_ctc_loss", no_kernel)
        logits, lengths, targets, target_lengths = self._small_case("cuda")
        criterion = CTCLoss(num_classes=4, reduction="none")
        losses = self._compare(criterion, logits.double(), lengths, targets, target_lengths, atol=1e-10, rtol=1e-10)
        assert losses.dtype == torch.float64

    @pytest.mark.unit
    def test_kernel_rejects_float64(self):
        from nemo.collections.asr.parts.triton.ctc_loss import packed_ctc_loss

        logits, lengths, targets, target_lengths = self._small_case("cuda")
        packed = pack_encoder_output(logits.double().log_softmax(-1), lengths)
        with pytest.raises(TypeError, match="float32"):
            packed_ctc_loss(packed.data, packed.cu_seqlens, packed.lengths, targets, target_lengths, blank=4)

    @pytest.mark.unit
    def test_over_allocated_targets_and_filler_utterances(self):
        # the static-shape regime of a captured step: the targets buffer is far wider than the longest target
        # and holds junk beyond each length, and the batch is padded with zero-length utterances at the end;
        # loss and gradient must not depend on any of it
        from nemo.collections.asr.parts.triton.ctc_loss import packed_ctc_loss

        torch.manual_seed(17)
        lengths = torch.tensor([9, 7, 4], device="cuda")
        target_lengths = torch.tensor([4, 3, 2], device="cuda")
        targets = torch.randint(0, 5, (3, 4), device="cuda")
        log_probs = torch.randn(20, 6, device="cuda").log_softmax(-1)
        cu_seqlens = torch.tensor([0, 9, 16, 20], dtype=torch.int32, device="cuda")
        tight = log_probs.detach().clone().requires_grad_()
        loss_tight = packed_ctc_loss(tight, cu_seqlens, lengths, targets, target_lengths, blank=5)
        loss_tight.sum().backward()

        wide_targets = torch.randint(0, 5, (5, 32), device="cuda")
        wide_targets[:3, :4] = targets
        wide_lengths = torch.cat([lengths, lengths.new_zeros(2)])
        wide_target_lengths = torch.cat([target_lengths, target_lengths.new_zeros(2)])
        wide_cu_seqlens = torch.tensor([0, 9, 16, 20, 20, 20], dtype=torch.int32, device="cuda")
        wide = log_probs.detach().clone().requires_grad_()
        loss_wide = packed_ctc_loss(wide, wide_cu_seqlens, wide_lengths, wide_targets, wide_target_lengths, blank=5)
        loss_wide.sum().backward()
        torch.testing.assert_close(loss_wide[:3], loss_tight)
        assert loss_wide[3:].abs().sum().item() == 0.0
        torch.testing.assert_close(wide.grad, tight.grad)

    @pytest.mark.unit
    @pytest.mark.parametrize("num_classes", [300, 12])
    def test_gapped_layout_has_no_gradient_between_utterances(self, num_classes):
        # frames before, between and after the utterances get a zero gradient,
        # also when the allocator hands the backward memory that holds other values;
        # the longest target has 19 states, fewer than the classes (300) and more (12)
        from nemo.collections.asr.parts.triton.ctc_loss import packed_ctc_loss

        torch.manual_seed(23)
        lengths = torch.tensor([50, 30], device="cuda")
        cu_seqlens = torch.tensor([20, 90, 120], dtype=torch.int32, device="cuda")
        targets = torch.randint(0, num_classes - 1, (2, 9), device="cuda")
        target_lengths = torch.tensor([9, 5], device="cuda")
        logits = torch.randn(1024, num_classes, device="cuda", requires_grad=True)
        dense = torch.zeros(2, 50, num_classes, device="cuda")
        dense[0] = logits.detach()[20:70]
        dense[1, :30] = logits.detach()[90:120]
        dense.requires_grad_()
        loss = packed_ctc_loss(
            logits.log_softmax(-1), cu_seqlens, lengths, targets, target_lengths, blank=num_classes - 1
        )
        expected = torch.nn.functional.ctc_loss(
            dense.log_softmax(-1).transpose(0, 1),
            targets,
            lengths,
            target_lengths,
            blank=num_classes - 1,
            reduction="none",
        )
        # the backward asks for a buffer of this size, and the caching allocator hands it this freed block of NaN
        junk = torch.full(logits.shape, float("nan"), device="cuda")
        del junk
        loss.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(loss, expected, atol=1e-4, rtol=1e-4)
        inside = torch.zeros(1024, dtype=torch.bool, device="cuda")
        inside[20:70] = inside[90:120] = True
        assert logits.grad[~inside].abs().max().item() == 0.0
        torch.testing.assert_close(logits.grad[20:70], dense.grad[0], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(logits.grad[90:120], dense.grad[1][:30], atol=1e-4, rtol=1e-4)

    @pytest.mark.unit
    @pytest.mark.parametrize("num_classes", [5, 7, 8, 40])
    def test_states_against_classes(self, num_classes):
        # the longest target has 7 states: more than the classes (5), as many (7) and fewer (8, 40)
        torch.manual_seed(29)
        lengths = torch.tensor([14, 9, 11], device="cuda")
        target_lengths = torch.tensor([3, 3, 2], device="cuda")
        targets = torch.randint(0, num_classes - 1, (3, 3), device="cuda")
        logits = torch.randn(3, 14, num_classes, device="cuda")
        criterion = CTCLoss(num_classes=num_classes - 1, reduction="none")
        self._compare(criterion, logits, lengths, targets, target_lengths)

    @pytest.mark.unit
    @pytest.mark.parametrize("num_classes, num_labels", [(33, 20), (1027, 514)])
    def test_more_states_than_classes(self, num_classes, num_labels):
        # 41 states against 33 classes, and 1029 states against 1027 classes (several class blocks per row)
        torch.manual_seed(31)
        lengths = torch.tensor([3 * num_labels, 2 * num_labels + 7], device="cuda")
        target_lengths = torch.tensor([num_labels, num_labels - 3], device="cuda")
        targets = torch.randint(0, num_classes - 1, (2, num_labels), device="cuda")
        logits = torch.randn(2, 3 * num_labels, num_classes, device="cuda")
        criterion = CTCLoss(num_classes=num_classes - 1, reduction="none")
        # float32 scores of about 1e4 over 1,500 frames: both kernels round at about 1e-3
        self._compare(criterion, logits, lengths, targets, target_lengths, atol=2e-3, rtol=2e-3)

    @pytest.mark.unit
    @pytest.mark.parametrize("num_classes", [40, 41])
    def test_many_rows_with_short_targets(self, num_classes):
        # many frames, 11 states and few classes: the posteriors share the gradient rows,
        # which every thread must have read before one writes
        criterion = CTCLoss(num_classes=num_classes - 1, reduction="none")
        lengths = torch.full((100,), 120, device="cuda")
        target_lengths = torch.full((100,), 5, device="cuda")
        for seed in range(3):
            torch.manual_seed(seed)
            targets = torch.randint(0, num_classes - 1, (100, 5), device="cuda")
            logits = torch.randn(100, 120, num_classes, device="cuda")
            # float32 scores of about 1e4 over 1,500 frames: both kernels round at about 1e-3
        self._compare(criterion, logits, lengths, targets, target_lengths, atol=2e-3, rtol=2e-3)

    @pytest.mark.unit
    def test_many_utterances_with_empty_ones(self):
        # a frame finds its utterance by a search over the start offsets, which empty utterances share with the next
        torch.manual_seed(31)
        lengths = torch.randint(1, 40, (37,))
        lengths[[0, 5, 6, 36]] = 0
        lengths = lengths.cuda()
        target_lengths = lengths // 3
        targets = torch.randint(0, 5, (37, 13), device="cuda")
        logits = torch.randn(37, 40, 6, device="cuda")
        self._compare(CTCLoss(num_classes=5, reduction="none"), logits, lengths, targets, target_lengths)

    @pytest.mark.unit
    def test_cuda_graph_replay(self):
        # under capture no host read is possible, so the width of the targets buffer sizes the states;
        # replays with other targets, lengths and junk beyond the lengths in the same buffers
        # must give the eager loss and gradient, which the longest target of each batch sizes
        from nemo.collections.asr.parts.triton.ctc_loss import packed_ctc_loss

        torch.manual_seed(19)
        lengths = torch.tensor([70, 7, 4, 0], device="cuda")
        cu_seqlens = torch.tensor([0, 70, 77, 81, 81], dtype=torch.int32, device="cuda")
        log_probs = torch.randn(81, 6, device="cuda").log_softmax(-1).requires_grad_()
        targets = torch.randint(0, 5, (4, 32), device="cuda")
        target_lengths = torch.tensor([4, 3, 2, 0], device="cuda")

        def reference(targets, target_lengths):
            leaf = log_probs.detach().clone().requires_grad_()
            loss = packed_ctc_loss(leaf, cu_seqlens, lengths, targets, target_lengths, blank=5)
            loss.sum().backward()
            return loss.detach(), leaf.grad

        # the warm-up compiles the specialization of the capture, where the width stands in for the longest target
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            full_width = torch.tensor([32, 0, 0, 0], device="cuda")
            packed_ctc_loss(log_probs, cu_seqlens, lengths, targets, full_width, blank=5).sum().backward()
        torch.cuda.current_stream().wait_stream(stream)
        log_probs.grad = None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_loss = packed_ctc_loss(log_probs, cu_seqlens, lengths, targets, target_lengths, blank=5)
            static_loss.sum().backward()
        static_grad = log_probs.grad

        batches = [
            (targets.clone(), target_lengths.clone()),
            (torch.randint(0, 5, (4, 32), device="cuda"), torch.tensor([32, 2, 1, 0], device="cuda")),
            (torch.randint(0, 5, (4, 32), device="cuda"), torch.tensor([0, 1, 2, 0], device="cuda")),
        ]
        for new_targets, new_target_lengths in batches:
            targets.copy_(new_targets)
            target_lengths.copy_(new_target_lengths)
            graph.replay()
            expected_loss, expected_grad = reference(new_targets, new_target_lengths)
            torch.testing.assert_close(static_loss, expected_loss, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(static_grad, expected_grad, atol=1e-5, rtol=1e-5)
            assert static_loss[3].item() == 0.0

    @pytest.mark.unit
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_operator_checks(self, dtype):
        # the fake implementation against the kernel's outputs, the schema and the registered backward;
        # distinct labels and full-length targets, so that the gradient and every alpha are reproducible
        torch.manual_seed(29)
        lengths = torch.tensor([8, 5, 4], device="cuda")
        target_lengths = torch.tensor([3, 3, 3], device="cuda")
        targets = torch.tensor([[1, 2, 3], [2, 0, 1], [0, 3, 2]], device="cuda")
        logits = torch.randn(3, 8, 5, device="cuda", dtype=dtype)
        packed = pack_encoder_output(logits.log_softmax(-1).requires_grad_(), lengths)
        args = (packed.data, packed.cu_seqlens, packed.lengths, targets, target_lengths, 4, 7)
        results = torch.library.opcheck(torch.ops.nemo_asr.packed_ctc_loss_fwd, args)
        assert set(results.values()) == {"SUCCESS"}

    @pytest.mark.unit
    def test_consumer_without_gradient(self):
        # a consumer that returns no gradient for the loss leaves the log probabilities without one
        from nemo.collections.asr.parts.triton.ctc_loss import packed_ctc_loss

        class AddWithoutFirstGradient(torch.autograd.Function):
            @staticmethod
            def forward(ctx, first, second):
                return first + second

            @staticmethod
            def backward(ctx, grad_output):
                return None, grad_output

        logits, lengths, targets, target_lengths = self._small_case("cuda")
        logits.requires_grad_()
        packed = pack_encoder_output(logits.log_softmax(-1), lengths)
        loss = packed_ctc_loss(packed.data, packed.cu_seqlens, packed.lengths, targets, target_lengths, blank=4)
        other = torch.ones(3, device="cuda", requires_grad=True)
        AddWithoutFirstGradient.apply(loss, other).sum().backward()
        assert logits.grad is None
        torch.testing.assert_close(other.grad, torch.ones_like(other))

    @pytest.mark.unit
    def test_strided_inputs(self):
        from nemo.collections.asr.parts.triton.ctc_loss import packed_ctc_loss

        logits, lengths, targets, target_lengths = self._small_case("cuda")
        packed = pack_encoder_output(logits.log_softmax(-1), lengths)
        results = []
        for strided in (False, True):
            leaf = packed.data.repeat_interleave(2, dim=1).requires_grad_()
            wide_targets = targets.repeat_interleave(2, dim=1)
            log_probs, labels = leaf[:, ::2], wide_targets[:, ::2]
            if not strided:
                log_probs, labels = log_probs.contiguous(), labels.contiguous()
            loss = packed_ctc_loss(log_probs, packed.cu_seqlens, packed.lengths, labels, target_lengths, blank=4)
            loss.sum().backward()
            results.append((loss.detach(), leaf.grad))
        torch.testing.assert_close(results[1][0], results[0][0], atol=0.0, rtol=0.0)
        torch.testing.assert_close(results[1][1], results[0][1], atol=1e-6, rtol=1e-6)

    @pytest.mark.unit
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("zero_infinity", [False, True])
    def test_ahead_of_time_trace(self, zero_infinity, dtype):
        # a trace on fake tensors launches no kernel and reads no length: it records the two operators,
        # and gives the eager loss and gradient, also for other contents of the same shapes
        from nemo.collections.asr.parts.triton.ctc_loss import packed_ctc_loss

        def losses(logits, cu_seqlens, lengths, targets, target_lengths, check_lengths=False):
            return packed_ctc_loss(
                logits.log_softmax(-1),
                cu_seqlens,
                lengths,
                targets,
                target_lengths,
                blank=5,
                zero_infinity=zero_infinity,
                check_lengths=check_lengths,
            )

        recorded = []

        def record(graph_module, example_inputs):
            recorded.append({node.target for node in graph_module.graph.nodes})
            return make_boxed_func(graph_module)

        traced = aot_function(losses, fw_compiler=record, bw_compiler=record)
        torch.manual_seed(23)
        cu_seqlens = torch.tensor([0, 9, 16, 20], dtype=torch.int32, device="cuda")
        lengths = torch.tensor([9, 7, 4], device="cuda")
        weights = torch.tensor([0.5, 1.0, 2.0], device="cuda")
        # the last utterance of the second batch has four labels on four frames, two of them equal: no alignment
        batches = [
            (torch.randint(0, 5, (3, 8), device="cuda"), torch.tensor([4, 3, 2], device="cuda")),
            (torch.tensor([[1, 2, 3, 4, 0, 1, 2, 3], [0] * 8, [3, 3, 1, 2, 0, 0, 0, 0]], device="cuda"), [8, 0, 4]),
        ]
        for targets, target_lengths in batches:
            target_lengths = torch.as_tensor(target_lengths, device="cuda")
            logits = torch.randn(20, 6, device="cuda", dtype=dtype)
            results = []
            for function, kwargs in ((traced, {}), (losses, {"check_lengths": True})):
                leaf = logits.clone().requires_grad_()
                loss = function(leaf, cu_seqlens, lengths, targets, target_lengths, **kwargs)
                (loss * weights).sum().backward()
                results.append((loss.detach(), leaf.grad))
            (traced_loss, traced_grad), (eager_loss, eager_grad) = results
            torch.testing.assert_close(traced_loss, eager_loss, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(traced_grad, eager_grad, atol=1e-5, rtol=1e-5, equal_nan=True)
        assert torch.isposinf(eager_loss[2]) != zero_infinity
        forward_graph, backward_graph = recorded
        assert torch.ops.nemo_asr.packed_ctc_loss_fwd.default in forward_graph
        assert torch.ops.nemo_asr.packed_ctc_loss_bwd.default in backward_graph

    @pytest.mark.unit
    def test_rejects_target_lengths_beyond_width(self):
        logits, lengths, targets, target_lengths = self._small_case("cuda")
        packed = pack_encoder_output(logits.log_softmax(-1), lengths)
        with pytest.raises(ValueError, match="targets width"):
            CTCLoss(num_classes=4).forward_packed(packed, targets, target_lengths + 1)

    @pytest.mark.unit
    @pytest.mark.parametrize("zero_infinity", [False, True])
    def test_rejects_negative_target_lengths(self, zero_infinity):
        # a negative length is malformed input, not an impossible alignment that zero_infinity may zero
        logits, lengths, targets, target_lengths = self._small_case("cuda")
        packed = pack_encoder_output(logits.log_softmax(-1), lengths)
        target_lengths[0] = -1
        with pytest.raises(ValueError, match="negative"):
            CTCLoss(num_classes=4, zero_infinity=zero_infinity).forward_packed(packed, targets, target_lengths)

    @pytest.mark.unit
    @pytest.mark.parametrize("starts", [[10, 0, 13], [0, 5, 13]])
    def test_rejects_overlapping_utterances(self, starts):
        # the gradient kernel finds the utterance of a frame by a search over the start offsets
        from nemo.collections.asr.parts.triton.ctc_loss import packed_ctc_loss

        logits, lengths, targets, target_lengths = self._small_case("cuda")
        packed = pack_encoder_output(logits.log_softmax(-1), lengths)
        cu_seqlens = torch.tensor(starts + [15], dtype=torch.int32, device="cuda")
        with pytest.raises(ValueError, match="end at or before"):
            packed_ctc_loss(packed.data, cu_seqlens, packed.lengths, targets, target_lengths, blank=4)

    @pytest.mark.unit
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_half_precision_with_states_fitting_the_classes(self, dtype):
        # 7 states in 40 classes, the production case of the gradient kernel, against the padded loss on the same values
        torch.manual_seed(41)
        lengths = torch.tensor([30, 17, 41, 9], device="cuda")
        target_lengths = torch.tensor([3, 2, 3, 1], device="cuda")
        targets = torch.randint(0, 39, (4, 3), device="cuda")
        logits = torch.randn(4, 41, 40, device="cuda")
        flat = logits.detach().clone().requires_grad_()
        dense = logits.detach().clone().requires_grad_()
        packed = pack_encoder_output(flat.log_softmax(-1).to(dtype), lengths)
        criterion = CTCLoss(num_classes=39, reduction="sum")
        actual = criterion.forward_packed(packed, targets, target_lengths)
        expected = criterion(
            log_probs=dense.log_softmax(-1).to(dtype).float(),
            targets=targets,
            input_lengths=lengths,
            target_lengths=target_lengths,
        )
        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)
        actual.backward()
        expected.backward()
        torch.testing.assert_close(flat.grad, dense.grad, atol=2e-2, rtol=2e-2)

    @pytest.mark.unit
    def test_cuda_graph_replay_with_states_fitting_the_classes(self):
        # the gradient kernel keeps its posteriors in the gradient rows here, which a replay must refill each time
        from nemo.collections.asr.parts.triton.ctc_loss import packed_ctc_loss

        torch.manual_seed(43)
        lengths = torch.tensor([60, 25, 0, 31], device="cuda")
        cu_seqlens = torch.tensor([0, 60, 85, 85, 116], dtype=torch.int32, device="cuda")
        targets = torch.randint(0, 39, (4, 8), device="cuda")
        target_lengths = torch.tensor([8, 5, 0, 6], device="cuda")
        log_probs = torch.randn(116, 40, device="cuda").log_softmax(-1).requires_grad_()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            packed_ctc_loss(log_probs, cu_seqlens, lengths, targets, target_lengths, blank=39).sum().backward()
        torch.cuda.current_stream().wait_stream(stream)
        log_probs.grad = None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_loss = packed_ctc_loss(log_probs, cu_seqlens, lengths, targets, target_lengths, blank=39)
            static_loss.sum().backward()
        static_grad = log_probs.grad
        for seed in range(2):
            torch.manual_seed(seed)
            with torch.no_grad():
                log_probs.copy_(torch.randn(116, 40, device="cuda").log_softmax(-1))
            graph.replay()
            leaf = log_probs.detach().clone().requires_grad_()
            expected = packed_ctc_loss(leaf, cu_seqlens, lengths, targets, target_lengths, blank=39)
            expected.sum().backward()
            torch.testing.assert_close(static_loss, expected, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(static_grad, leaf.grad, atol=1e-5, rtol=1e-5)

    @pytest.mark.unit
    def test_no_frames(self):
        # an empty batch and a batch without frames have no gradient
        from nemo.collections.asr.parts.triton.ctc_loss import packed_ctc_loss

        for lengths, cu_seqlens in (([], [0]), ([0, 0], [0, 0, 0])):
            lengths = torch.tensor(lengths, dtype=torch.long, device="cuda")
            cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device="cuda")
            log_probs = torch.randn(5, 6, device="cuda").log_softmax(-1).requires_grad_()
            targets = torch.zeros(lengths.numel(), 2, dtype=torch.long, device="cuda")
            loss = packed_ctc_loss(log_probs, cu_seqlens, lengths, targets, torch.zeros_like(lengths), blank=5)
            loss.sum().backward()
            assert loss.shape == lengths.shape
            assert log_probs.grad.abs().max().item() == 0.0
