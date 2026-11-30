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


from copy import copy

import torch

from nemo.collections.asr.parts.turbo_transducer.backend import TurboTransducerBackend
from nemo.collections.asr.parts.turbo_transducer.types import (
    FusedVocabBackwardMode,
    TransducerLossInputs,
    check_turbo_joint_backend,
)
from nemo.core.utils.optional_libs import TRITON_AVAILABLE

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    from nemo.collections.asr.parts.turbo_transducer.rnnt_joint_fused_vocab_consistency_triton import (
        _RnntJointFusedVocabConsistencyTritonFunction,
    )
    from nemo.collections.asr.parts.turbo_transducer.rnnt_joint_fused_vocab_triton import (
        _check_joint_inputs,
        _RnntJointFusedVocabTritonFunction,
        _select_pruning_starts,
    )

    @triton.jit(do_not_specialize=["time", "dest_width", "range_size"])
    def _row_indices(
        out,
        starts,
        offsets,
        states,
        lengths,
        row_offsets,
        time,
        dest_width,
        range_size,
        block: tl.constexpr,
    ):
        frame = tl.program_id(0).to(tl.int64)
        b, t = frame // time, frame % time
        full_width = tl.load(states + b)
        width = tl.minimum(full_width, range_size)
        pos = tl.program_id(1) * block + tl.arange(0, block)
        u = pos if starts is None else pos + tl.load(starts + frame)
        if dest_width is None:
            # Backward pruning selects rows from the full packed hidden tensor.
            index = tl.load(offsets + b) + t * full_width + u
        else:
            index = frame * dest_width + u
        row = tl.load(row_offsets + b) + t * width + pos
        tl.store(out + row, index, mask=(t < tl.load(lengths + b)) & (pos < width))

    @triton.jit
    def _init_score_planes(
        targets,
        lengths,
        target_plane,
        blank_plane,
        valid_targets,
        time,
        states,
        length_stride,
        target_stride_b,
        target_stride_u,
        vocab_size,
        fill: tl.constexpr,
        block: tl.constexpr,
    ):
        frame = tl.program_id(0).to(tl.int64)
        b = frame // time
        u = tl.program_id(1) * block + tl.arange(0, block)
        # Check labels here so the vocabulary loop only scores them. Scatter preserves NaN for a missing
        # or out-of-vocabulary label inside the transcript and ignores padding after the transcript.
        # Checking before or after the vocabulary loop cost 2% or 13%, respectively, on RTX A6000.
        inside = u < tl.load(lengths + b * length_stride)
        token = tl.load(targets + b * target_stride_b + u * target_stride_u, mask=inside & (u < states - 1), other=-1)
        valid = (token >= 0) & (token < vocab_size)
        if frame % time == 0:
            tl.store(valid_targets + b * states + u, valid, mask=u < states)
        address = frame * states + u
        tl.store(target_plane + address, tl.where(inside & ~valid, float("nan"), fill), mask=u < states)
        tl.store(blank_plane + address, fill, mask=u < states)


class PackedLattice:
    """Map packed joint rows to the [B, T, U+1] lattice used by the loss.

    With forward pruning, starts[b, t] gives the first target state in a window of up to width
    states. Excluded transitions have zero probability, so the windows must admit a complete
    alignment for a finite loss. Backward computes the exact gradient of that pruned loss.

    With backward_width alone, forward scores the full lattice. Backward keeps both outgoing
    gradients in the window with the largest sum of absolute target and blank gradients per frame.
    This approximates the full gradient without renormalizing it. For paired batches, teacher and
    student contribute to the same window. A nonpositive width or one covering U+1 disables
    backward pruning.
    """

    def __init__(
        self,
        src_lengths,
        tgt_lengths,
        shape,
        starts=None,
        width=None,
        backward_width=None,
        paired=False,
    ):
        self.shape = shape
        self.paired = paired
        batch, time, states = shape
        if src_lengths.shape != (batch,) or tgt_lengths.shape != (batch,):
            raise ValueError("Expected one source length and one target length per utterance")
        self.src_lengths = src_lengths.clamp(0, time)
        self.tgt_lengths = tgt_lengths
        self.states = (tgt_lengths + 1).clamp(0, states).to(torch.int32)
        self.width = states if width is None else width
        if backward_width is not None and type(backward_width) is not int:
            raise ValueError("Backward pruning width must be an integer")
        self.backward_width = backward_width if backward_width and 0 < backward_width < states else None
        self.unpruned_utterance_row_starts = None
        self.starts = None
        self.packed_states = self.states
        if starts is not None:
            if self.backward_width:
                raise ValueError("Use either forward or backward pruning")
            expected_batch = batch // 2 if paired else batch
            if starts.shape != (expected_batch, time):
                raise ValueError("Expected one pruning range per frame or paired frame")
            if starts.dtype not in (torch.int32, torch.int64) or not 1 <= self.width <= states:
                raise ValueError("Expected integer pruning starts and a width within the target dimension")
            self.packed_states = self.states.clamp(max=self.width)
            if paired:
                starts = starts.repeat(2, 1)
            self.starts = starts.clamp(0, states - self.width).to(torch.int32)
        frames = self.src_lengths.to(torch.int64)
        self.offsets = torch.nn.functional.pad((frames * self.packed_states).cumsum(0), (1, 0))
        counts = [self.offsets[-1]]
        if self.backward_width:
            rows = frames * self.states.clamp(max=self.backward_width)
            self.pruned_utterance_row_offsets = torch.nn.functional.pad(rows.cumsum(0), (1, 0))
            counts.append(self.pruned_utterance_row_offsets[-1])
        if paired:
            if batch % 2:
                raise ValueError("Consistency loss requires a double batch")
            half = batch // 2
            match = (src_lengths[:half] == src_lengths[half:]) & (tgt_lengths[:half] == tgt_lengths[half:])
            counts.append(match.all().long())
        host_counts = torch.stack(counts).tolist()
        self.rows = host_counts[0]
        if self.backward_width:
            self.backward_count = host_counts[1]
        if paired and not host_counts[-1]:
            raise ValueError("Consistency loss requires matching teacher and student lengths")

    def indices(self, *, local=False):
        return self._indices(
            self.rows,
            self.offsets,
            None if local else self.starts,
            self.width,
            self.width if local else self.shape[2],
        )

    def target_ids(self, targets):
        batch, time, states = self.shape
        labels = torch.nn.functional.pad(targets[:, : states - 1], (0, 1), value=-1)
        u = torch.arange(states, device=labels.device)
        labels = torch.where(u < self.tgt_lengths[:, None], labels, -1)
        rows = self.indices()
        return labels.reshape(-1)[(rows // (time * states)) * states + rows % states]

    def _indices(self, count, row_offsets, starts, width, dest_width):
        batch, time, _ = self.shape
        out = self.offsets.new_empty(count)
        with torch.cuda.device(out.device):
            _row_indices[(batch * time, triton.cdiv(width, 64))](
                out,
                starts,
                self.offsets,
                self.states,
                self.src_lengths,
                row_offsets,
                time,
                dest_width,
                width,
                64,
            )
        return out

    def new_score_planes(self, targets, vocab_size, *, consistency=False):
        batch, time, states = self.shape
        if targets.ndim != 2 or targets.shape[0] != batch or targets.shape[1] < states - 1:
            raise ValueError("Expected a target ID for each nonterminal state in every transcript")
        target = torch.empty(self.shape, device=targets.device, dtype=torch.float32)
        blank = torch.empty_like(target)
        valid_targets = torch.empty((batch, states), device=targets.device, dtype=torch.bool)
        fill = 0.0 if self.starts is None else float("-inf")
        with torch.cuda.device(targets.device):
            _init_score_planes[(batch * time, triton.cdiv(states, 128))](
                targets,
                self.tgt_lengths,
                target,
                blank,
                valid_targets,
                time,
                states,
                self.tgt_lengths.stride(0),
                *targets.stride(),
                vocab_size,
                fill,
                128,
            )
        kl = target.new_zeros((batch // 2, time, self.width)) if consistency else None
        return (target, blank, kl), valid_targets

    def backward_layout(self, target_grad, blank_grad, paired):
        """Select a window per frame, using packed score gradients or full score planes."""
        layout = copy(self)
        starts = _select_pruning_starts(
            target_grad,
            blank_grad,
            self.src_lengths,
            self.tgt_lengths.clamp(max=self.shape[2] - 1),
            self.backward_width,
            paired,
            packed_layout=self if blank_grad.ndim == 1 else None,
        )
        layout.starts = starts.repeat(2, 1) if paired else starts
        layout.width = self.backward_width
        layout.packed_states = self.states.clamp(max=layout.width)
        layout.offsets, layout.rows = self.pruned_utterance_row_offsets, self.backward_count
        layout.backward_width = None
        layout.unpruned_utterance_row_starts = self.offsets
        return layout

    def selected_rows(self, target_grad, blank_grad, paired):
        layout = self.backward_layout(target_grad, blank_grad, paired)
        return self.packed_indices_for(layout)

    def packed_indices_for(self, layout):
        """Return the original packed row index of each row in the pruned layout."""
        return self._indices(layout.rows, layout.offsets, layout.starts, layout.width, dest_width=None)


def rnnt_joint_fused_vocab(
    joint_hidden: torch.Tensor,
    targets: torch.Tensor,
    layout: PackedLattice,
    weight: torch.Tensor,
    bias: torch.Tensor,
    blank_id: int,
    use_high_precision_mm: bool = False,
    input_grad_full_precision: bool = False,
    weight_grad_full_precision: bool = False,
    backend: str | TurboTransducerBackend | None = TurboTransducerBackend.TRITON,
    mm_full_precision: bool = False,
    backward_mode: str | None = None,
    *,
    row_labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute target/blank log-probabilities without materializing the vocabulary logits.

    Only the Triton backend is implemented (``backend=None`` selects it).

    BF16 activations use BF16 matmul operands even with FP32 master parameters. ``mm_full_precision=True``
    promotes operands to FP32; ``use_high_precision_mm=True`` also promotes operands and requests IEEE input
    precision in Triton. FP32 chunked GEMMs use PyTorch's matmul precision setting.
    Chunked backward (the default) accumulates weight gradients in FP32. In atomic backward,
    input_grad_full_precision and weight_grad_full_precision control the accumulator dtypes.

    Each packed hidden row has one target ID (-1 at a terminal state). Outputs use lattice shape [B, T, U+1].
    With backward pruning, the gradient of ``joint_hidden`` is a sparse COO tensor with one dense hidden vector
    per selected packed row. Without backward pruning it is dense. Weight and bias gradients are always dense.
    """
    scores = score_packed_joint(
        joint_hidden,
        row_labels,
        layout,
        weight=weight,
        bias=bias,
        blank_id=blank_id,
        use_high_precision_mm=use_high_precision_mm,
        input_grad_full_precision=input_grad_full_precision,
        weight_grad_full_precision=weight_grad_full_precision,
        backend=backend,
        mm_full_precision=mm_full_precision,
        backward_mode=backward_mode,
    )
    target, blank, _ = _score_planes(scores, layout, targets, weight.shape[0])
    return target, blank


def rnnt_joint_fused_vocab_with_consistency(
    joint_hidden: torch.Tensor,
    targets: torch.Tensor,
    layout: PackedLattice,
    weight: torch.Tensor,
    bias: torch.Tensor,
    blank_id: int,
    consistency_symmetrical: bool = True,
    use_high_precision_mm: bool = False,
    input_grad_full_precision: bool = False,
    weight_grad_full_precision: bool = False,
    backend: str | TurboTransducerBackend | None = TurboTransducerBackend.TRITON,
    mm_full_precision: bool = False,
    backward_mode: str | None = None,
    *,
    row_labels: torch.Tensor,
) -> TransducerLossInputs:
    """Compute target and blank log-probabilities and per-position KL for paired utterances.

    The first B utterances are teachers and the next B are their students, with matching lengths
    and transcripts. KL(teacher || student) trains the student. Symmetric consistency averages
    both KL directions, treating the target distribution in each direction as constant.

    The two score planes have shape [2B, T, U+1]. KL has shape [B, T, U+1] on the full lattice
    or [B, T, width] for shared pruning windows. Backward-only pruning restricts the consistency
    gradient to the same windows as the RNN-T gradients.
    With backward pruning, the gradient of ``joint_hidden`` is a sparse COO tensor with one dense hidden vector
    per selected packed row. Without backward pruning it is dense. Weight and bias gradients are always dense.
    """
    scores = score_packed_joint(
        joint_hidden,
        row_labels,
        layout,
        weight=weight,
        bias=bias,
        blank_id=blank_id,
        consistency=True,
        symmetrical=consistency_symmetrical,
        use_high_precision_mm=use_high_precision_mm,
        input_grad_full_precision=input_grad_full_precision,
        weight_grad_full_precision=weight_grad_full_precision,
        backend=backend,
        mm_full_precision=mm_full_precision,
        backward_mode=backward_mode,
    )
    return TransducerLossInputs(*_score_planes(scores, layout, targets, weight.shape[0]))


def score_packed_joint(
    hidden,
    labels,
    layout,
    *,
    weight,
    bias,
    blank_id,
    consistency=False,
    symmetrical=True,
    backend=None,
    use_high_precision_mm=False,
    input_grad_full_precision=False,
    weight_grad_full_precision=False,
    backward_mode=None,
    mm_full_precision=False,
    grad_bound=None,
):
    _check_backend(backend)
    _check_joint_inputs(hidden, labels, weight, bias, blank_id)
    backward_lattice = layout if layout.backward_width else None
    # Chunked backward avoids BF16 atomics (emulated on RTX A6000). On GB300 it was twice as fast
    # as atomic backward for BF16 [64, 150, 73] lattices, hidden size 640, and vocabularies 1025 and 16385.
    mode = FusedVocabBackwardMode("chunked" if backward_mode is None else backward_mode)
    if consistency:
        if not layout.paired or hidden.shape[0] % 2:
            raise ValueError("Consistency loss requires a double batch of matching teacher and student rows")
        if grad_bound is not None:
            raise ValueError("Consistency loss does not support logit gradient clamping")
        return _RnntJointFusedVocabConsistencyTritonFunction.apply(
            hidden,
            labels,
            weight,
            bias,
            blank_id,
            symmetrical,
            use_high_precision_mm,
            input_grad_full_precision,
            weight_grad_full_precision,
            mode,
            mm_full_precision,
            backward_lattice,
        )
    target, blank = _RnntJointFusedVocabTritonFunction.apply(
        hidden,
        labels,
        weight,
        bias,
        blank_id,
        use_high_precision_mm,
        input_grad_full_precision,
        weight_grad_full_precision,
        mode,
        mm_full_precision,
        backward_lattice,
        grad_bound,
    )
    return target, blank, None


def _score_planes(scores, layout, targets, vocab_size):
    from nemo.collections.asr.parts.triton.rnnt_joint import packed_scatter

    target, blank, kl = scores
    if target.numel() != layout.rows:
        raise ValueError("Expected one score per packed lattice row")
    planes, valid_targets = layout.new_score_planes(targets, vocab_size, consistency=kl is not None)
    return packed_scatter(target, blank, *planes, kl, layout, 0, valid_targets)


def _check_backend(backend: str | TurboTransducerBackend | None):
    """Only the Triton backend is implemented: reject other backends, require Triton"""
    check_turbo_joint_backend(backend)
    if not TRITON_AVAILABLE:
        raise ModuleNotFoundError("Triton is required for the `fused_vocab` Joint, but it is not installed")
