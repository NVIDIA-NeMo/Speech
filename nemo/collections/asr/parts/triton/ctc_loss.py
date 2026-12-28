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

"""CTC loss over sequence-packed log probabilities.

The log probabilities of a packed batch are one token-flat ``(T_total, D)`` buffer,
utterance ``b`` at the rows ``[cu_seqlens[b], cu_seqlens[b + 1])``.
The kernels read that buffer and write the gradient in the same layout,
so the loss needs neither the padded ``(B, T, D)`` copy that ``torch.nn.functional.ctc_loss`` takes
nor its padded gradient.

The forward kernel runs one program per utterance, which walks the utterance's frames.
It runs the alpha recursion over the extended label sequence
``blank, l_1, blank, l_2, ..., l_U, blank`` (``S = 2 U + 1`` states, one lane per state)
and stores every alpha row into ``(T_total, S_max)``, as the padded kernel stores its ``(B, T, S)`` alphas.
The backward runs two kernels.
The first, again one program per utterance, runs the beta recursion from the last frame
and forms the state posteriors from the stored alphas.
The second, one program per frame, writes each frame's gradient row into the token-flat gradient:
``exp(log_probs) - posterior`` summed per class,
which is the gradient of the padded kernel
(the gradient with respect to the logits when ``log_probs`` is a ``log_softmax`` output).
With more states than classes the first kernel writes the rows itself, which needs no memory for the posteriors.
The posteriors of the blank states are reduced in registers;
the label states are scattered with atomic adds,
as the padded CUDA kernel does for its non-blank labels.

The design follows RETURNN's packed full-sum loss
(``ctc_loss_packed`` and ``FastBaumWelchPackedOp`` in ``returnn/torch/util/native_op.py`` and ``returnn/native_op.py``
of https://github.com/rwth-i6/returnn):
the scores are addressed in the token-flat buffer through per-sequence start offsets,
the posteriors are scattered back into a buffer of the same layout,
the gradient is ``exp(log_probs) - posterior`` masked per frame,
the shapes are static (no host synchronization in the kernels, so a CUDA graph can capture them),
and the state count follows the longest target of the batch rather than the width of the targets buffer,
so an over-allocated buffer costs nothing (RETURNN's content-sized FSA edge layout).
It differs in three points:
the CTC topology is built into the recursion instead of a generic FSA edge list,
the recursions walk the frames of each utterance in one program instead of frame-wise kernels over all edges,
and the alphas are stored while the betas are recomputed in the backward,
instead of keeping the posteriors of all frames from the forward.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.autograd.function import FunctionCtx

__all__ = ["PACKED_CTC_LOSS_DTYPES", "packed_ctc_loss"]

# the dtypes the kernels read; the recursion runs in float32 either way
PACKED_CTC_LOSS_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def packed_ctc_loss(
    log_probs: Tensor,
    cu_seqlens: Tensor,
    lengths: Tensor,
    targets: Tensor,
    target_lengths: Tensor,
    *,
    blank: int,
    zero_infinity: bool = False,
    check_lengths: bool = True,
) -> Tensor:
    """CTC loss per utterance over token-flat log probabilities.

    Same semantics as ``torch.nn.functional.ctc_loss`` with ``reduction="none"``:
    the loss of an utterance that cannot be aligned is ``inf``,
    or zero with ``zero_infinity``, which also zeroes its gradient,
    and the gradient is the one with respect to the logits of a ``log_softmax``.
    The label scatter of the backward uses atomic adds,
    so the summation order of repeated labels varies between runs,
    as it does in the padded CUDA kernel.

    Args:
        log_probs: log probabilities of all utterances concatenated along time, shape ``(T_total, D)``
            with the blank among the ``D`` classes; float32, bfloat16 or float16, computed in float32.
        cu_seqlens: cumulative frame counts, shape ``(B + 1,)``, integer.
            The frames of an utterance end at or before the start of the next one.
        lengths: frames per utterance, shape ``(B,)``, integer.
        targets: padded target ids, shape ``(B, U)``, integer.
        target_lengths: target ids per utterance, shape ``(B,)``, integer, between 0 and ``U``.
        blank: index of the blank class.
        zero_infinity: replace an infinite loss and its gradient by zero.
        check_lengths: read ``target_lengths`` and ``cu_seqlens`` from the device,
            to reject a length outside ``[0, U]`` or overlapping utterances
            and to size the recursion by the longest target; a CUDA-graph capture skips the read.
            Pass False where the read is impossible or unwanted (traced code, a bounded batch):
            ``U`` then sizes the recursion,
            and the caller must guarantee the layout and the lengths,
            since a length beyond ``U`` writes out of bounds.

    Returns:
        The loss per utterance, shape ``(B,)``, float32.
    """
    if log_probs.ndim != 2:
        raise ValueError(f"log_probs must have shape (T_total, D), got {tuple(log_probs.shape)}.")
    if not log_probs.is_cuda:
        raise RuntimeError("The packed CTC loss kernel requires CUDA tensors.")
    if log_probs.dtype not in PACKED_CTC_LOSS_DTYPES:
        raise TypeError(f"log_probs must be float32, bfloat16 or float16, got {log_probs.dtype}.")
    batch_size = lengths.numel()
    if cu_seqlens.shape != (batch_size + 1,):
        raise ValueError(f"cu_seqlens must have shape ({batch_size + 1},), got {tuple(cu_seqlens.shape)}.")
    if targets.ndim != 2 or targets.shape[0] != batch_size:
        raise ValueError(f"targets must have shape ({batch_size}, U), got {tuple(targets.shape)}.")
    if target_lengths.shape != (batch_size,):
        raise ValueError(f"target_lengths must have shape ({batch_size},), got {tuple(target_lengths.shape)}.")
    if not 0 <= blank < log_probs.shape[1]:
        raise ValueError(f"blank must be a class index below {log_probs.shape[1]}, got {blank}.")
    # The host checks of the padded kernel (no negative length, none beyond the targets width),
    # and the longest target sizes the states, so that an over-allocated targets buffer costs nothing.
    # Without the read (``check_lengths`` off, or a graph capture) the width stands in.
    longest = targets.shape[1]
    if check_lengths and batch_size and not torch.cuda.is_current_stream_capturing():
        shortest, longest = (int(bound) for bound in torch.aminmax(target_lengths))
        if shortest < 0:
            raise ValueError(f"target_lengths must not be negative, got {shortest}.")
        if longest > targets.shape[1]:
            raise ValueError(f"target_lengths must not exceed the targets width {targets.shape[1]}, got {longest}.")
        if bool((cu_seqlens[:-2] + lengths[:-1] > cu_seqlens[1:-1]).any()):
            raise ValueError("Each utterance must end at or before the start of the next one in cu_seqlens.")
    loss, _ = torch.ops.nemo_asr.packed_ctc_loss_fwd(
        log_probs, cu_seqlens, lengths, targets, target_lengths, blank, 2 * longest + 1
    )
    if zero_infinity:
        # the mask passes no gradient to such an utterance, which zeroes the gradient of its frames
        return torch.where(torch.isposinf(loss), 0.0, loss)
    return loss


# custom operators with fake implementations: a trace on fake tensors records them and launches no kernel
@torch.library.custom_op("nemo_asr::packed_ctc_loss_fwd", mutates_args=(), device_types="cuda")
def _ctc_loss_fwd(
    log_probs: Tensor,
    cu_seqlens: Tensor,
    lengths: Tensor,
    targets: Tensor,
    target_lengths: Tensor,
    blank: int,
    num_states_max: int,
) -> tuple[Tensor, Tensor]:
    # a compiled graph may feed the op any layout
    log_probs, targets = log_probs.contiguous(), targets.contiguous()
    batch_size, target_width = targets.shape
    alpha = torch.empty((log_probs.shape[0], num_states_max), device=log_probs.device, dtype=torch.float32)
    loss = torch.empty((batch_size,), device=log_probs.device, dtype=torch.float32)
    if batch_size:
        _alpha_kernel[(batch_size,)](
            log_probs,
            cu_seqlens.contiguous(),
            lengths.contiguous(),
            targets,
            target_lengths.contiguous(),
            alpha,
            loss,
            log_probs.shape[1],
            target_width,
            num_states_max,
            blank,
            BLOCK_S=_state_block(num_states_max),
            num_warps=_num_warps(num_states_max),
        )
    return loss, alpha


@_ctc_loss_fwd.register_fake
def _ctc_loss_fwd_fake(
    log_probs: Tensor,
    cu_seqlens: Tensor,
    lengths: Tensor,
    targets: Tensor,
    target_lengths: Tensor,
    blank: int,
    num_states_max: int,
) -> tuple[Tensor, Tensor]:
    del cu_seqlens, lengths, target_lengths, blank
    return (
        log_probs.new_empty((targets.shape[0],), dtype=torch.float32),
        log_probs.new_empty((log_probs.shape[0], num_states_max), dtype=torch.float32),
    )


@torch.library.custom_op("nemo_asr::packed_ctc_loss_bwd", mutates_args=(), device_types="cuda")
def _ctc_loss_bwd(
    log_probs: Tensor,
    cu_seqlens: Tensor,
    lengths: Tensor,
    targets: Tensor,
    target_lengths: Tensor,
    alpha: Tensor,
    loss: Tensor,
    grad_output: Tensor,
    blank: int,
) -> Tensor:
    log_probs, targets = log_probs.contiguous(), targets.contiguous()
    batch_size, target_width = targets.shape
    total_frames, num_classes = log_probs.shape
    num_states_max = alpha.shape[1]
    if not batch_size or not total_frames:
        return torch.zeros_like(log_probs)
    cu_seqlens, lengths, target_lengths = cu_seqlens.contiguous(), lengths.contiguous(), target_lengths.contiguous()
    # with more states than classes the posteriors do not fit into the gradient rows: the recursion writes the rows
    rows_in_recursion = num_states_max > num_classes
    if rows_in_recursion:
        grad = torch.zeros(log_probs.shape, device=log_probs.device, dtype=torch.float32)
    else:
        # the row kernel writes every row, a frame outside every utterance (a gapped layout) with zeros
        grad = torch.empty(log_probs.shape, device=log_probs.device, dtype=torch.float32)
    grad_output = grad_output.contiguous().to(torch.float32)
    _beta_kernel[(batch_size,)](
        log_probs,
        cu_seqlens,
        lengths,
        targets,
        target_lengths,
        alpha,
        loss,
        grad_output,
        grad,
        num_classes,
        target_width,
        num_states_max,
        blank,
        BLOCK_S=_state_block(num_states_max),
        BLOCK_D=_class_block(num_classes),
        WRITE_ROWS=rows_in_recursion,
        num_warps=_num_warps(num_states_max),
    )
    if not rows_in_recursion:
        _grad_row_kernel[(total_frames,)](
            log_probs,
            cu_seqlens,
            lengths,
            targets,
            target_lengths,
            grad_output,
            grad,
            batch_size,
            num_classes,
            target_width,
            blank,
            BLOCK_S=_state_block(num_states_max),
            BLOCK_D=_class_block(num_classes),
            num_warps=4,
        )
    return grad.to(log_probs.dtype)


@_ctc_loss_bwd.register_fake
def _ctc_loss_bwd_fake(
    log_probs: Tensor,
    cu_seqlens: Tensor,
    lengths: Tensor,
    targets: Tensor,
    target_lengths: Tensor,
    alpha: Tensor,
    loss: Tensor,
    grad_output: Tensor,
    blank: int,
) -> Tensor:
    del cu_seqlens, lengths, targets, target_lengths, alpha, loss, grad_output, blank
    return log_probs.new_empty(tuple(log_probs.shape))


def _setup_context(ctx: FunctionCtx, inputs: tuple, output: tuple[Tensor, Tensor]) -> None:
    log_probs, cu_seqlens, lengths, targets, target_lengths, blank, _ = inputs
    loss, alpha = output
    ctx.save_for_backward(log_probs, cu_seqlens, lengths, targets, target_lengths, alpha, loss)
    ctx.blank = blank
    # no zeros for the unused gradient of the alphas
    ctx.set_materialize_grads(False)


def _autograd_backward(ctx: FunctionCtx, d_loss: Tensor | None, d_alpha: Tensor | None) -> tuple[Tensor | None, ...]:
    del d_alpha  # the alphas are an internal output of the forward
    if d_loss is None:
        return (None,) * 7
    log_probs, cu_seqlens, lengths, targets, target_lengths, alpha, loss = ctx.saved_tensors
    grad = torch.ops.nemo_asr.packed_ctc_loss_bwd(
        log_probs, cu_seqlens, lengths, targets, target_lengths, alpha, loss, d_loss, ctx.blank
    )
    return grad, None, None, None, None, None, None


torch.library.register_autograd("nemo_asr::packed_ctc_loss_fwd", _autograd_backward, setup_context=_setup_context)


def _state_block(num_states_max: int) -> int:
    return max(16, triton.next_power_of_2(num_states_max))


def _class_block(num_classes: int) -> int:
    return min(1024, max(16, triton.next_power_of_2(num_classes)))


def _num_warps(num_states_max: int) -> int:
    return 4 if num_states_max <= 512 else 8


@triton.jit
def _logsumexp3(a, b, c):
    peak = tl.maximum(tl.maximum(a, b), c)
    finite_peak = tl.where(peak == float("-inf"), 0.0, peak)
    total = tl.exp(a - finite_peak) + tl.exp(b - finite_peak) + tl.exp(c - finite_peak)
    return tl.where(peak == float("-inf"), float("-inf"), finite_peak + tl.log(total))


@triton.jit
def _extended_labels(targets_ptr, b, target_width, state, valid, blank):
    """``l'_s``: the blank at even states, ``targets[b, (s - 1) // 2]`` at odd states; blank beyond the utterance."""
    is_label = valid & (state % 2 == 1)
    return tl.load(targets_ptr + b * target_width + (state - 1) // 2, mask=is_label, other=blank).to(tl.int32)


@triton.jit
def _frame_log_probs(log_probs_ptr, row, num_classes, label, valid):
    return tl.load(log_probs_ptr + row * num_classes + label, mask=valid, other=float("-inf")).to(tl.float32)


@triton.jit
def _alpha_kernel(
    log_probs_ptr,
    cu_seqlens_ptr,
    lengths_ptr,
    targets_ptr,
    target_lengths_ptr,
    alpha_ptr,
    loss_ptr,
    num_classes,
    target_width,
    num_states_max,
    blank,
    BLOCK_S: tl.constexpr,
):
    b = tl.program_id(0)
    start = tl.load(cu_seqlens_ptr + b).to(tl.int64)
    num_frames = tl.load(lengths_ptr + b).to(tl.int32)
    num_labels = tl.load(target_lengths_ptr + b).to(tl.int32)
    num_states = 2 * num_labels + 1
    state = tl.arange(0, BLOCK_S)
    valid = state < num_states
    label = _extended_labels(targets_ptr, b, target_width, state, valid, blank)
    # the skip over the blank between two different labels; a target id equal to the blank is a label like any other,
    # as in the padded kernel
    label_before = tl.gather(label, tl.maximum(state - 2, 0), 0)
    can_skip = valid & (state >= 2) & (state % 2 == 1) & (label != label_before)

    loss = tl.where(num_labels == 0, 0.0, float("inf"))
    if num_frames > 0:
        # the paths start in the first blank or the first label
        alpha = tl.where(
            valid & (state < 2), _frame_log_probs(log_probs_ptr, start, num_classes, label, valid), float("-inf")
        )
        tl.store(alpha_ptr + start * num_states_max + state, alpha, mask=valid)
        # the scores of the next frame are loaded one step ahead, off the recursion's dependency chain
        next_log_probs = _frame_log_probs(log_probs_ptr, start + 1, num_classes, label, valid & (num_frames > 1))
        for t in range(1, num_frames):
            row = start + t
            frame_log_probs = next_log_probs
            next_log_probs = _frame_log_probs(log_probs_ptr, row + 1, num_classes, label, valid & (t + 1 < num_frames))
            stay = alpha
            advance = tl.where(state >= 1, tl.gather(alpha, tl.maximum(state - 1, 0), 0), float("-inf"))
            skip = tl.where(can_skip, tl.gather(alpha, tl.maximum(state - 2, 0), 0), float("-inf"))
            alpha = _logsumexp3(stay, advance, skip) + frame_log_probs
            alpha = tl.where(valid, alpha, float("-inf"))
            tl.store(alpha_ptr + row * num_states_max + state, alpha, mask=valid)
        # the paths end in the last blank or the last label
        last = tl.max(tl.where(state == num_states - 1, alpha, float("-inf")), 0)
        before_last = tl.max(tl.where(state == num_states - 2, alpha, float("-inf")), 0)
        loss = -_logsumexp3(last, before_last, float("-inf"))
    tl.store(loss_ptr + b, loss)


@triton.jit
def _beta_kernel(
    log_probs_ptr,
    cu_seqlens_ptr,
    lengths_ptr,
    targets_ptr,
    target_lengths_ptr,
    alpha_ptr,
    loss_ptr,
    grad_output_ptr,
    grad_ptr,
    num_classes,
    target_width,
    num_states_max,
    blank,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WRITE_ROWS: tl.constexpr,
):
    b = tl.program_id(0)
    start = tl.load(cu_seqlens_ptr + b).to(tl.int64)
    num_frames = tl.load(lengths_ptr + b).to(tl.int32)
    num_labels = tl.load(target_lengths_ptr + b).to(tl.int32)
    num_states = 2 * num_labels + 1
    state = tl.arange(0, BLOCK_S)
    valid = state < num_states
    label = _extended_labels(targets_ptr, b, target_width, state, valid, blank)
    label_after = tl.gather(label, tl.minimum(state + 2, BLOCK_S - 1), 0)
    can_skip = valid & (state + 2 < num_states) & (state % 2 == 1) & (label != label_after)

    nll = tl.load(loss_ptr + b)
    scale = tl.load(grad_output_ptr + b)

    beta = tl.full([BLOCK_S], float("-inf"), tl.float32)
    # the scores and alphas of the next frame are loaded one step ahead, off the recursion's dependency chain
    last_row = start + num_frames - 1
    next_log_probs = _frame_log_probs(log_probs_ptr, last_row, num_classes, label, valid & (num_frames > 0))
    next_alpha = tl.load(
        alpha_ptr + last_row * num_states_max + state, mask=valid & (num_frames > 0), other=float("-inf")
    )
    for i in range(0, num_frames):
        t = num_frames - 1 - i
        row = start + t
        frame_log_probs = next_log_probs
        alpha = next_alpha
        next_log_probs = _frame_log_probs(log_probs_ptr, row - 1, num_classes, label, valid & (t > 0))
        next_alpha = tl.load(alpha_ptr + (row - 1) * num_states_max + state, mask=valid & (t > 0), other=float("-inf"))
        if i == 0:
            beta = tl.where(valid & (state >= num_states - 2), frame_log_probs, float("-inf"))
        else:
            stay = beta
            advance = tl.where(
                valid & (state + 1 < num_states), tl.gather(beta, tl.minimum(state + 1, BLOCK_S - 1), 0), float("-inf")
            )
            skip = tl.where(can_skip, tl.gather(beta, tl.minimum(state + 2, BLOCK_S - 1), 0), float("-inf"))
            beta = tl.where(valid, _logsumexp3(stay, advance, skip) + frame_log_probs, float("-inf"))
        # the posterior of state s at frame t; nothing when the gradient is zero, so that inf - inf never enters
        posterior = tl.where(valid & (scale != 0.0), tl.exp(alpha + beta + nll - frame_log_probs) * scale, 0.0)
        if WRITE_ROWS:
            _store_grad_row(
                log_probs_ptr, grad_ptr, row, num_classes, blank, scale, label, posterior, state, valid, BLOCK_D
            )
        else:
            tl.store(grad_ptr + row * num_classes + state, posterior, mask=valid)


@triton.jit
def _grad_row_kernel(
    log_probs_ptr,
    cu_seqlens_ptr,
    lengths_ptr,
    targets_ptr,
    target_lengths_ptr,
    grad_output_ptr,
    grad_ptr,
    batch_size,
    num_classes,
    target_width,
    blank,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    # the utterance of the row is the last one that starts at or before it
    low = 0
    high = batch_size
    while high - low > 1:
        middle = (low + high) // 2
        if tl.load(cu_seqlens_ptr + middle).to(tl.int64) <= row:
            low = middle
        else:
            high = middle
    b = low
    start = tl.load(cu_seqlens_ptr + b).to(tl.int64)
    if (row >= start) & (row < start + tl.load(lengths_ptr + b)):
        num_states = 2 * tl.load(target_lengths_ptr + b).to(tl.int32) + 1
        state = tl.arange(0, BLOCK_S)
        valid = state < num_states
        label = _extended_labels(targets_ptr, b, target_width, state, valid, blank)
        scale = tl.load(grad_output_ptr + b)
        posterior = tl.load(grad_ptr + row * num_classes + state, mask=valid, other=0.0)
        _store_grad_row(
            log_probs_ptr, grad_ptr, row, num_classes, blank, scale, label, posterior, state, valid, BLOCK_D
        )
    else:
        classes = tl.arange(0, BLOCK_D)
        for class_start in range(0, num_classes, BLOCK_D):
            c = class_start + classes
            tl.store(grad_ptr + row * num_classes + c, tl.zeros([BLOCK_D], tl.float32), mask=c < num_classes)


@triton.jit
def _store_grad_row(
    log_probs_ptr, grad_ptr, row, num_classes, blank, scale, label, posterior, state, valid, BLOCK_D: tl.constexpr
):
    """The gradient row of one frame from the posteriors of its states."""
    classes = tl.arange(0, BLOCK_D)
    blank_posterior = tl.sum(tl.where(valid & (state % 2 == 0), posterior, 0.0), 0)
    # the posteriors may come from the front of this very row: every thread has read its own before any writes
    tl.debug_barrier()
    for class_start in range(0, num_classes, BLOCK_D):
        c = class_start + classes
        class_valid = c < num_classes
        probs = tl.exp(tl.load(log_probs_ptr + row * num_classes + c, mask=class_valid, other=0.0).to(tl.float32))
        grad_row = probs * scale - tl.where(c == blank, blank_posterior, 0.0)
        tl.store(grad_ptr + row * num_classes + c, grad_row, mask=class_valid)
    # the label posteriors go into the stored row, so the stores must be complete first
    tl.debug_barrier()
    tl.atomic_add(grad_ptr + row * num_classes + label, -posterior, mask=valid & (state % 2 == 1))
