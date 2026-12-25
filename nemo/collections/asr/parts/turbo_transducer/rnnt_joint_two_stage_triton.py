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

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from nemo.collections.asr.parts.turbo_transducer import (
    rnnt_joint_fused_vocab_consistency_triton as paired,
)
from nemo.collections.asr.parts.turbo_transducer import (
    rnnt_joint_fused_vocab_triton as vocab,
)
from nemo.collections.asr.parts.turbo_transducer.rnnt_joint_fused_vocab_consistency_triton import (
    _accumulate_pair_gradients,
    _online_exp_sums_update,
    _pair_grad_logits_chunk,
    _score_pairs,
)
from nemo.collections.asr.parts.turbo_transducer.rnnt_joint_fused_vocab_triton import (
    _accumulate_vocab_gradients,
    _load_lattice_row_grads,
    _project_vocab_block,
    _recompute_vocab_block,
    _rnnt_grad_logits,
)
from nemo.collections.asr.parts.turbo_transducer.types import FusedVocabBackwardMode
from nemo.collections.asr.parts.turbo_transducer.utils_triton import (
    autotune,
    block_offsets_int64,
    can_use_tensor_descriptors,
    launch_kernel_on_device,
    load_rows_block,
    make_tensor_descriptor,
    matmul,
)


class PackedVocab(torch.autograd.Function):
    """Project one tile of packed rows. For KL, the student rows follow the matching teacher rows."""

    @staticmethod
    def forward(ctx, hidden, labels, weight, bias, blank_id, config, consistency, symmetrical, grad_bound):
        rows, hidden_dim = hidden.shape
        # Cast once per tile. Keep the original parameter for version checks and FP32 gradient storage.
        matmul_weight = (
            weight.to(torch.bfloat16)
            if hidden.dtype == torch.bfloat16 and not config.mm_full_precision and not config.use_high_precision_mm
            else weight.contiguous()
        )
        target = hidden.new_zeros(rows, dtype=torch.float32)
        blank = torch.empty_like(target)
        log_sum = torch.empty_like(target)
        if consistency:
            kernel = _packed_pairs_fwd_triton_kernel
            grid = lambda meta: (triton.cdiv(rows // 2, meta["PAIR_BLOCK"]),)
            kl = target.new_empty(rows // 2)
            peak = None
            outputs = dict(consistency_kl_out_ptr=kl, pair_flattened_size=rows // 2, SYMMETRICAL=symmetrical)
        else:
            kernel = _packed_vocab_fwd_triton_kernel
            grid = lambda meta: (triton.cdiv(rows, meta["FLATTENED_BATCH_BLOCK"]),)
            kl = None
            peak = torch.empty_like(target)
            outputs = dict(peak_out_ptr=peak, flattened_batch_size=rows)
        launch_kernel_on_device(
            kernel,
            grid,
            hidden,
            joint_hidden_ptr=hidden,
            targets_ptr=labels,
            weight_ptr=matmul_weight,
            bias_ptr=bias,
            target_logprobs_out_ptr=target,
            blank_logprobs_out_ptr=blank,
            log_sum_exp_out_ptr=log_sum,
            autotune_size_class=vocab._autotune_size_class(rows),
            hidden_dim=hidden_dim,
            vocab_size=weight.size(0),
            blank_id=blank_id,
            USE_HIGH_PRECISION_MM=config.use_high_precision_mm,
            MM_FULL_PRECISION=config.mm_full_precision,
            TENSOR_DESCRIPTORS_ALLOWED=can_use_tensor_descriptors(hidden, matmul_weight),
            **outputs,
        )
        ctx.save_for_backward(hidden, labels, weight, bias, log_sum, peak, matmul_weight)
        ctx.config = config
        ctx.blank_id = blank_id
        ctx.symmetrical = symmetrical
        ctx.grad_bound = grad_bound
        return target, blank, kl

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_target, grad_blank, grad_kl):
        hidden, labels, weight, bias, log_sum, peak, matmul_weight = ctx.saved_tensors
        config = ctx.config
        rows, hidden_dim = hidden.shape
        vocab_size = weight.size(0)
        score_grads = dict(
            targets_ptr=labels,
            weight_ptr=matmul_weight,
            bias_ptr=bias,
            log_sum_exp_ptr=log_sum,
            grad_target_scores_ptr=grad_target.contiguous(),
            grad_blank_scores_ptr=grad_blank.contiguous(),
            hidden_dim=hidden_dim,
            vocab_size=vocab_size,
            blank_id=ctx.blank_id,
            USE_HIGH_PRECISION_MM=config.use_high_precision_mm,
            MM_FULL_PRECISION=config.mm_full_precision,
        )
        consistency = grad_kl is not None
        if consistency:
            score_grads.update(grad_consistency_kl_ptr=grad_kl.contiguous(), SYMMETRICAL=ctx.symmetrical)
        else:
            score_grads.update(peak_ptr=peak, grad_bound_ptr=ctx.grad_bound)

        if config.backward_mode == FusedVocabBackwardMode.ATOMIC.value:
            grad_hidden = torch.zeros_like(
                hidden, dtype=torch.float32 if config.input_grad_full_precision else hidden.dtype
            )
            grad_weight = torch.zeros_like(
                weight, dtype=torch.float32 if config.weight_grad_full_precision else weight.dtype
            )
            grad_bias = torch.zeros_like(
                bias, dtype=torch.float32 if config.weight_grad_full_precision else bias.dtype
            )
            vocab._check_atomic_accumulators(grad_hidden, grad_weight, grad_bias)
            if consistency:
                kernel = _packed_pairs_bwd_triton_kernel
                score_grads['pair_flattened_size'] = rows // 2
                grid = lambda meta: (
                    triton.cdiv(rows // 2, meta["PAIR_BLOCK"]),
                    triton.cdiv(vocab_size, meta["VOCAB_BLOCK"]),
                )
            else:
                kernel = _packed_vocab_bwd_triton_kernel
                score_grads['flattened_batch_size'] = rows
                grid = lambda meta: (
                    triton.cdiv(rows, meta["FLATTENED_BATCH_BLOCK"]),
                    triton.cdiv(vocab_size, meta["VOCAB_BLOCK"]),
                )
            launch_kernel_on_device(
                kernel,
                grid,
                hidden,
                joint_hidden_ptr=hidden,
                grad_joint_hidden_out_ptr=grad_hidden,
                grad_weight_out_ptr=grad_weight,
                grad_bias_out_ptr=grad_bias,
                autotune_size_class=vocab._autotune_size_class(rows),
                **score_grads,
            )
        else:
            grad_hidden, grad_weight, grad_bias = _chunked_backward(hidden, matmul_weight, consistency, score_grads)
        return (grad_hidden.to(hidden.dtype), None, grad_weight.to(weight.dtype), grad_bias.to(bias.dtype)) + (
            None,
        ) * 5


def _chunked_backward(hidden, weight, consistency, score_grads):
    """Reuse a bounded buffer for the logits gradients of each chunk and its matching student rows."""
    vocab_size, hidden_dim = weight.shape
    halves = 2 if consistency else 1
    rows = hidden.shape[0] // halves
    dtype = (
        torch.bfloat16
        if hidden.dtype == weight.dtype == torch.bfloat16
        and not (score_grads["MM_FULL_PRECISION"] or score_grads["USE_HIGH_PRECISION_MM"])
        else torch.float32
    )
    padding = vocab._CHUNKED_BWD_VOCAB_PADDING
    padded_vocab_size = triton.cdiv(vocab_size, padding) * padding
    multiple = vocab._CHUNKED_BWD_ROWS_MULTIPLE
    capacity = vocab.CHUNKED_BWD_GRAD_LOGITS_BUFFER_BYTES // (halves * padded_vocab_size * dtype.itemsize)
    chunk_rows = min(rows, max(1, capacity // multiple) * multiple)
    # All chunks need the same autotune key. Tuning resets the accumulated bias gradient.
    size_class = int(halves * chunk_rows * padded_vocab_size >= vocab._AUTOTUNE_MIN_GRAD_LOGITS)
    padded_weight = weight.new_zeros((padded_vocab_size, hidden_dim), dtype=dtype)
    padded_weight[:vocab_size] = weight
    grad_logits = padded_weight.new_empty((halves * chunk_rows, padded_vocab_size))
    grad_hidden = torch.empty_like(hidden)
    grad_weight = torch.zeros_like(padded_weight, dtype=torch.float32)
    grad_bias = hidden.new_zeros(vocab_size, dtype=torch.float32)
    if consistency:
        kernel = _packed_pairs_bwd_grad_logits_triton_kernel
        score_grads.update(hidden_ptr=hidden, student_lattice_offset=rows)
        block = "PAIR_BLOCK"
    else:
        kernel = _packed_vocab_bwd_grad_logits_triton_kernel
        block = "FLATTENED_BATCH_BLOCK"
    with torch.autocast('cuda', enabled=False):
        for start in range(0, rows, chunk_rows):
            size = min(chunk_rows, rows - start)
            if consistency:
                score_grads.update(teacher_hidden_row_start=start, student_hidden_row_start=rows + start)
            else:
                score_grads.update(joint_hidden_ptr=hidden[start : start + size])
            grid = lambda meta: (triton.cdiv(size, meta[block]) * triton.cdiv(padded_vocab_size, meta["VOCAB_BLOCK"]),)
            launch_kernel_on_device(
                kernel,
                grid,
                hidden,
                grad_logits_out_ptr=grad_logits,
                grad_bias_out_ptr=grad_bias,
                chunk_start=start,
                chunk_size=size,
                padded_vocab_size=padded_vocab_size,
                autotune_size_class=size_class,
                TENSOR_DESCRIPTORS_ALLOWED=can_use_tensor_descriptors(hidden, weight, grad_logits),
                **score_grads,
            )
            for side in range(halves):
                first = start + side * rows
                chunk = grad_logits[side * size : (side + 1) * size]
                dest = grad_hidden[first : first + size]
                if dest.dtype == dtype:
                    torch.mm(chunk, padded_weight, out=dest)
                else:
                    dest.copy_(torch.mm(chunk, padded_weight))
                vocab._addmm_full_precision_(grad_weight, chunk.T, hidden[first : first + size].to(dtype))
    return grad_hidden, grad_weight[:vocab_size], grad_bias


@triton.jit
def _load_row_labels(row_offsets, row_mask, targets_ptr):
    targets = tl.load(targets_ptr + row_offsets, mask=row_mask, other=-1)
    return targets != -1, targets


@autotune(
    configs=vocab._fwd_autotune_configs(),
    key=[
        "hidden_dim",
        "vocab_size",
        "USE_HIGH_PRECISION_MM",
        "MM_FULL_PRECISION",
        "TENSOR_DESCRIPTORS_ALLOWED",
        "autotune_size_class",
    ],
)
# In all kernels, shape-dependent integer arguments are not specialized to avoid recompilation
# for each new batch shape (Triton specializes integers equal to 1 and divisible by 16 by default).
# `autotune_size_class` is not used by the kernels: it is only a part of the autotune key, see `_AUTOTUNE_MIN_ROWS`.
@triton.jit(do_not_specialize=["flattened_batch_size", "autotune_size_class"])
def _packed_vocab_fwd_triton_kernel(
    joint_hidden_ptr,
    targets_ptr,
    weight_ptr,
    bias_ptr,
    target_logprobs_out_ptr,
    blank_logprobs_out_ptr,
    log_sum_exp_out_ptr,
    peak_out_ptr,
    flattened_batch_size: int,
    autotune_size_class: int,
    hidden_dim: tl.constexpr,
    vocab_size: tl.constexpr,
    blank_id: tl.constexpr,
    FLATTENED_BATCH_BLOCK: tl.constexpr,
    HIDDEN_BLOCK: tl.constexpr,
    VOCAB_BLOCK: tl.constexpr,
    USE_HIGH_PRECISION_MM: tl.constexpr,
    MM_FULL_PRECISION: tl.constexpr = False,
    TENSOR_DESCRIPTORS: tl.constexpr = False,
    TENSOR_DESCRIPTORS_ALLOWED: tl.constexpr = False,
):
    """
    Forward for the rows of the joint hidden [flattened_batch_size, hidden_dim]. The rows are packed positions
    from the full lattice or the pruning ranges. The kernel writes scores in the same packed order.
    With `TENSOR_DESCRIPTORS` (autotune config) and `TENSOR_DESCRIPTORS_ALLOWED` (see `can_use_tensor_descriptors`),
    the tiles of the joint hidden and of the weight are loaded with tensor descriptors, otherwise - with pointers
    and explicit masks.
    """
    USE_TENSOR_DESCRIPTORS: tl.constexpr = TENSOR_DESCRIPTORS and TENSOR_DESCRIPTORS_ALLOWED
    compute_dtype = tl.float32
    # NB: the flags go first, Triton 3.3 does not support `and` with a comparison of dtypes on the left
    matmul_dtype = (
        tl.bfloat16
        if not (USE_HIGH_PRECISION_MM or MM_FULL_PRECISION) and joint_hidden_ptr.dtype.element_ty == tl.bfloat16
        else compute_dtype
    )

    flattened_batch_block_index = tl.program_id(axis=0)
    flattened_batch_start = flattened_batch_block_index * FLATTENED_BATCH_BLOCK
    flattened_batch_offsets = flattened_batch_start + tl.arange(0, FLATTENED_BATCH_BLOCK)
    flattened_batch_valid_mask = flattened_batch_offsets < flattened_batch_size

    output_target_mask, targets = _load_row_labels(flattened_batch_offsets, flattened_batch_valid_mask, targets_ptr)

    vocab_offsets_in_block = tl.arange(0, VOCAB_BLOCK)
    hidden_rows = block_offsets_int64(flattened_batch_start, FLATTENED_BATCH_BLOCK)
    if USE_TENSOR_DESCRIPTORS:
        # the loads are bounded by the shapes of the descriptors: zeros outside the matrices, as for the masked loads
        joint_hidden_descriptor = make_tensor_descriptor(
            joint_hidden_ptr,
            shape=[flattened_batch_size, hidden_dim],
            strides=[hidden_dim, 1],
            block_shape=[FLATTENED_BATCH_BLOCK, HIDDEN_BLOCK],
        )
        weight_descriptor = make_tensor_descriptor(
            weight_ptr,
            shape=[vocab_size, hidden_dim],
            strides=[hidden_dim, 1],
            block_shape=[VOCAB_BLOCK, HIDDEN_BLOCK],
        )
    else:
        joint_hidden_descriptor = joint_hidden_ptr
        weight_descriptor = weight_ptr

    peak = tl.full([FLATTENED_BATCH_BLOCK], value=-float("inf"), dtype=compute_dtype)
    exp_sum = tl.zeros([FLATTENED_BATCH_BLOCK], dtype=compute_dtype)
    blank_logits = tl.zeros([FLATTENED_BATCH_BLOCK], dtype=compute_dtype)
    target_logits = tl.zeros([FLATTENED_BATCH_BLOCK], dtype=compute_dtype)

    # Outer loop over vocab chunks
    for vocab_start in tl.range(0, vocab_size, VOCAB_BLOCK):
        vocab_offsets = vocab_start + vocab_offsets_in_block
        vocab_mask = vocab_offsets < vocab_size
        weight_rows = block_offsets_int64(vocab_start, VOCAB_BLOCK)
        contains_blank = vocab_start <= blank_id and blank_id < vocab_start + VOCAB_BLOCK

        bias_chunk = tl.load(bias_ptr + vocab_offsets, mask=vocab_mask, other=0.0).to(compute_dtype)

        block_logits = tl.zeros([FLATTENED_BATCH_BLOCK, VOCAB_BLOCK], dtype=compute_dtype)
        block_logits = _project_vocab_block(
            block_logits,
            joint_hidden_descriptor,
            weight_descriptor,
            hidden_rows,
            weight_rows,
            flattened_batch_start,
            vocab_start,
            flattened_batch_valid_mask,
            vocab_mask,
            hidden_dim,
            HIDDEN_BLOCK,
            matmul_dtype,
            USE_HIGH_PRECISION_MM,
            USE_TENSOR_DESCRIPTORS,
        )
        block_logits += bias_chunk[None, :]
        # Mask invalid vocab positions
        block_logits = tl.where(vocab_mask[None, :], block_logits, -float("inf"))

        # Online log-sum-exp
        peak, exp_sum, _ = _online_exp_sums_update(block_logits, None, peak, exp_sum, None, WITH_WEIGHTED_SUM=False)
        # Extract blank and target logits from this chunk
        target_logits += tl.sum(tl.where(vocab_offsets[None, :] == targets[:, None], block_logits, 0.0), axis=-1)
        if contains_blank:
            blank_logits += tl.sum(tl.where((vocab_offsets == blank_id)[None, :], block_logits, 0.0), axis=-1)

    # Backward processes one vocabulary block at a time, so save the maximum over the whole row.
    # Keep it separate from log(exp_sum): adding the two in FP32 can round away the correction.
    log_sum = tl.log(exp_sum)
    target_logprob = (target_logits - peak) - log_sum
    blank_logprob = (blank_logits - peak) - log_sum
    tl.store(peak_out_ptr + flattened_batch_offsets, peak, mask=flattened_batch_valid_mask)
    tl.store(blank_logprobs_out_ptr + flattened_batch_offsets, blank_logprob, mask=flattened_batch_valid_mask)
    tl.store(target_logprobs_out_ptr + flattened_batch_offsets, target_logprob, mask=output_target_mask)

    tl.store(
        log_sum_exp_out_ptr + flattened_batch_offsets,
        log_sum,
        mask=flattened_batch_valid_mask,
    )


@autotune(
    configs=vocab._bwd_autotune_configs(),
    key=[
        "hidden_dim",
        "vocab_size",
        "USE_HIGH_PRECISION_MM",
        "MM_FULL_PRECISION",
        "autotune_size_class",
    ],
    reset_to_zero=["grad_joint_hidden_out_ptr", "grad_weight_out_ptr", "grad_bias_out_ptr"],
)
@triton.jit(do_not_specialize=["flattened_batch_size", "autotune_size_class"])
def _packed_vocab_bwd_triton_kernel(
    joint_hidden_ptr,
    targets_ptr,
    weight_ptr,
    bias_ptr,
    peak_ptr,
    grad_bound_ptr,
    log_sum_exp_ptr,
    grad_target_scores_ptr,
    grad_blank_scores_ptr,
    grad_joint_hidden_out_ptr,
    grad_weight_out_ptr,
    grad_bias_out_ptr,
    flattened_batch_size: int,
    autotune_size_class: int,
    hidden_dim: tl.constexpr,
    vocab_size: tl.constexpr,
    blank_id: tl.constexpr,
    FLATTENED_BATCH_BLOCK: tl.constexpr,
    HIDDEN_BLOCK: tl.constexpr,
    VOCAB_BLOCK: tl.constexpr,
    USE_HIGH_PRECISION_MM: tl.constexpr = False,
    MM_FULL_PRECISION: tl.constexpr = False,
):
    """
    Atomic backward for one block of packed rows and vocabulary columns.
    """
    compute_dtype = tl.float32
    # NB: the flags go first, Triton 3.3 does not support `and` with a comparison of dtypes on the left
    matmul_dtype = (
        tl.bfloat16
        if not (USE_HIGH_PRECISION_MM or MM_FULL_PRECISION) and joint_hidden_ptr.dtype.element_ty == tl.bfloat16
        else compute_dtype
    )
    # CUDA enumerates the x grid dimension fastest. Remap that physical order so all vocab blocks for a
    # flattened-batch tile execute consecutively, preserving joint-hidden and gradient cache locality.
    num_flattened_batch_blocks = tl.num_programs(axis=0)
    num_vocab_blocks = tl.num_programs(axis=1)
    linear_program_index = tl.program_id(axis=1) * num_flattened_batch_blocks + tl.program_id(axis=0)
    flattened_batch_index = linear_program_index // num_vocab_blocks
    vocab_block_index = linear_program_index % num_vocab_blocks
    vocab_block_start = vocab_block_index * VOCAB_BLOCK
    flattened_batch_start = flattened_batch_index * FLATTENED_BATCH_BLOCK

    vocab_offsets = vocab_block_start + tl.arange(0, VOCAB_BLOCK)
    vocab_mask = vocab_offsets < vocab_size
    weight_rows = block_offsets_int64(vocab_block_start, VOCAB_BLOCK)

    bias_chunk = tl.load(bias_ptr + vocab_offsets, mask=vocab_mask, other=0.0).to(compute_dtype)

    flattened_batch_offsets = flattened_batch_start + tl.arange(0, FLATTENED_BATCH_BLOCK)
    flattened_batch_mask = flattened_batch_offsets < flattened_batch_size
    output_target_mask, targets = _load_row_labels(flattened_batch_offsets, flattened_batch_mask, targets_ptr)
    lse, grad_target, grad_blank = _load_lattice_row_grads(
        flattened_batch_offsets,
        flattened_batch_mask,
        output_target_mask,
        log_sum_exp_ptr,
        grad_target_scores_ptr,
        grad_blank_scores_ptr,
        compute_dtype,
    )

    # rows of the joint hidden and of its gradient
    flattened_batch_flat_indices = block_offsets_int64(flattened_batch_start, FLATTENED_BATCH_BLOCK)
    logits_block = tl.zeros([FLATTENED_BATCH_BLOCK, VOCAB_BLOCK], dtype=compute_dtype)

    # Inner loop 1: recompute logits
    for hidden_start in tl.range(0, hidden_dim, HIDDEN_BLOCK):
        # hidden_chunk: [FLATTENED_BATCH_BLOCK, HIDDEN_BLOCK]
        hidden_chunk = load_rows_block(
            joint_hidden_ptr,
            flattened_batch_flat_indices,
            flattened_batch_mask,
            hidden_start,
            hidden_dim,
            HIDDEN_BLOCK,
        ).to(matmul_dtype)
        # weight_chunk: [VOCAB_BLOCK, HIDDEN_BLOCK]
        weight_chunk_t = load_rows_block(
            weight_ptr, weight_rows, vocab_mask, hidden_start, hidden_dim, HIDDEN_BLOCK
        ).T.to(matmul_dtype)

        logits_block += matmul(hidden_chunk, weight_chunk_t, USE_HIGH_PRECISION=USE_HIGH_PRECISION_MM).to(
            compute_dtype
        )

    logits_block += bias_chunk[None, :]
    # Compute grad_logits
    peak = tl.load(peak_ptr + flattened_batch_offsets, mask=flattened_batch_mask, other=0)
    probabilities_block = tl.exp((logits_block - peak[:, None]) - lse[:, None])
    grad_logits_block = _rnnt_grad_logits(
        probabilities_block, grad_target, grad_blank, targets, vocab_offsets, blank_id
    )
    if grad_bound_ptr is not None:
        bound = tl.load(grad_bound_ptr + flattened_batch_offsets, mask=flattened_batch_mask, other=0)
        grad_logits_block = tl.minimum(tl.maximum(grad_logits_block, -bound[:, None]), bound[:, None])
    # A masked loss sends zero gradients even when the recomputed probabilities are NaN.
    active = flattened_batch_mask & ((grad_blank != 0) | (grad_target != 0))
    grad_logits_block = tl.where(active[:, None] & vocab_mask[None, :], grad_logits_block, 0.0)
    _accumulate_vocab_gradients(
        joint_hidden_ptr,
        weight_ptr,
        grad_joint_hidden_out_ptr,
        grad_weight_out_ptr,
        grad_bias_out_ptr,
        flattened_batch_flat_indices,
        flattened_batch_mask,
        weight_rows,
        vocab_offsets,
        vocab_mask,
        grad_logits_block,
        hidden_dim,
        HIDDEN_BLOCK,
        matmul_dtype,
        USE_HIGH_PRECISION_MM,
    )


@autotune(
    configs=vocab._bwd_chunked_grad_logits_autotune_configs(),
    key=[
        "hidden_dim",
        "vocab_size",
        "USE_HIGH_PRECISION_MM",
        "MM_FULL_PRECISION",
        "TENSOR_DESCRIPTORS_ALLOWED",
        "autotune_size_class",
    ],
    reset_to_zero=["grad_bias_out_ptr"],
)
@triton.jit(do_not_specialize=["chunk_start", "chunk_size", "autotune_size_class"])
def _packed_vocab_bwd_grad_logits_triton_kernel(
    joint_hidden_ptr,
    targets_ptr,
    weight_ptr,
    bias_ptr,
    peak_ptr,
    grad_bound_ptr,
    log_sum_exp_ptr,
    grad_target_scores_ptr,
    grad_blank_scores_ptr,
    grad_logits_out_ptr,
    grad_bias_out_ptr,
    chunk_start: int,
    chunk_size: int,
    autotune_size_class: int,
    hidden_dim: tl.constexpr,
    vocab_size: tl.constexpr,
    padded_vocab_size: tl.constexpr,
    blank_id: tl.constexpr,
    FLATTENED_BATCH_BLOCK: tl.constexpr,
    HIDDEN_BLOCK: tl.constexpr,
    VOCAB_BLOCK: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    USE_HIGH_PRECISION_MM: tl.constexpr = False,
    MM_FULL_PRECISION: tl.constexpr = False,
    TENSOR_DESCRIPTORS: tl.constexpr = False,
    TENSOR_DESCRIPTORS_ALLOWED: tl.constexpr = False,
):
    """
    Recompute logits for rows [chunk_start, chunk_start + chunk_size) of the flattened batch and store grad logits
    into grad_logits_out [chunk_size, padded_vocab_size] (zeros for padded vocab and invalid rows).
    Grad bias is accumulated with atomics (one atomic per vocab column per program).
    With `TENSOR_DESCRIPTORS` (autotune config) and `TENSOR_DESCRIPTORS_ALLOWED` (see `can_use_tensor_descriptors`),
    the tiles of the joint hidden, of the weight and of the grad logits are loaded / stored with tensor descriptors,
    otherwise - with pointers and explicit masks.
    """
    USE_TENSOR_DESCRIPTORS: tl.constexpr = TENSOR_DESCRIPTORS and TENSOR_DESCRIPTORS_ALLOWED
    compute_dtype = tl.float32
    # NB: the flags go first, Triton 3.3 does not support `and` with a comparison of dtypes on the left
    matmul_dtype = (
        tl.bfloat16
        if not (USE_HIGH_PRECISION_MM or MM_FULL_PRECISION) and joint_hidden_ptr.dtype.element_ty == tl.bfloat16
        else compute_dtype
    )

    # Grouped ordering: GROUP_SIZE consecutive flattened-batch blocks share vocab blocks for L2 reuse
    program_index = tl.program_id(axis=0)
    num_flattened_batch_blocks = tl.cdiv(chunk_size, FLATTENED_BATCH_BLOCK)
    NUM_VOCAB_BLOCKS: tl.constexpr = (padded_vocab_size + VOCAB_BLOCK - 1) // VOCAB_BLOCK
    num_programs_in_group = GROUP_SIZE * NUM_VOCAB_BLOCKS
    first_flattened_batch_block_index = (program_index // num_programs_in_group) * GROUP_SIZE
    current_group_size = min(num_flattened_batch_blocks - first_flattened_batch_block_index, GROUP_SIZE)
    program_index_in_group = program_index % num_programs_in_group
    flattened_batch_block_index = first_flattened_batch_block_index + program_index_in_group % current_group_size
    vocab_block_index = program_index_in_group // current_group_size

    hidden_row_start = flattened_batch_block_index * FLATTENED_BATCH_BLOCK
    chunk_offsets = hidden_row_start + tl.arange(0, FLATTENED_BATCH_BLOCK)
    chunk_mask = chunk_offsets < chunk_size
    flattened_batch_offsets = chunk_start + chunk_offsets
    vocab_start = vocab_block_index * VOCAB_BLOCK
    vocab_offsets = vocab_start + tl.arange(0, VOCAB_BLOCK)
    vocab_mask = vocab_offsets < vocab_size
    logits_block = _recompute_vocab_block(
        joint_hidden_ptr,
        weight_ptr,
        bias_ptr,
        hidden_row_start,
        chunk_size,
        chunk_mask,
        vocab_start,
        hidden_dim,
        vocab_size,
        FLATTENED_BATCH_BLOCK,
        HIDDEN_BLOCK,
        VOCAB_BLOCK,
        matmul_dtype,
        USE_HIGH_PRECISION_MM,
        USE_TENSOR_DESCRIPTORS,
    )
    if USE_TENSOR_DESCRIPTORS:
        grad_logits_descriptor = make_tensor_descriptor(
            grad_logits_out_ptr,
            shape=[chunk_size, padded_vocab_size],
            strides=[padded_vocab_size, 1],
            block_shape=[FLATTENED_BATCH_BLOCK, VOCAB_BLOCK],
        )

    output_target_mask, targets = _load_row_labels(flattened_batch_offsets, chunk_mask, targets_ptr)
    lse, grad_target, grad_blank = _load_lattice_row_grads(
        flattened_batch_offsets,
        chunk_mask,
        output_target_mask,
        log_sum_exp_ptr,
        grad_target_scores_ptr,
        grad_blank_scores_ptr,
        compute_dtype,
    )

    peak = tl.load(peak_ptr + flattened_batch_offsets, mask=chunk_mask, other=0)
    probabilities_block = tl.exp((logits_block - peak[:, None]) - lse[:, None])
    grad_logits_block = _rnnt_grad_logits(
        probabilities_block, grad_target, grad_blank, targets, vocab_offsets, blank_id
    )
    if grad_bound_ptr is not None:
        bound = tl.load(grad_bound_ptr + flattened_batch_offsets, mask=chunk_mask, other=0)
        grad_logits_block = tl.minimum(tl.maximum(grad_logits_block, -bound[:, None]), bound[:, None])
    active = chunk_mask & ((grad_blank != 0) | (grad_target != 0))
    grad_logits_block = tl.where(active[:, None] & vocab_mask[None, :], grad_logits_block, 0.0)

    tl.atomic_add(
        grad_bias_out_ptr + vocab_offsets,
        tl.sum(grad_logits_block, axis=0),
        mask=vocab_mask,
        sem="relaxed",  # no need to guarantee order of adding - no read inside kernel
    )
    if USE_TENSOR_DESCRIPTORS:
        grad_logits_descriptor.store(
            [flattened_batch_block_index * FLATTENED_BATCH_BLOCK, vocab_start],
            grad_logits_block.to(grad_logits_out_ptr.dtype.element_ty),
        )
    else:
        tl.store(
            grad_logits_out_ptr + chunk_offsets.to(tl.int64)[:, None] * padded_vocab_size + vocab_offsets[None, :],
            grad_logits_block.to(grad_logits_out_ptr.dtype.element_ty),
            mask=chunk_mask[:, None] & (vocab_offsets < padded_vocab_size)[None, :],
        )


@autotune(
    configs=paired._fwd_autotune_configs(),
    key=[
        "hidden_dim",
        "vocab_size",
        "USE_HIGH_PRECISION_MM",
        "MM_FULL_PRECISION",
        "SYMMETRICAL",
        "TENSOR_DESCRIPTORS_ALLOWED",
        "autotune_size_class",
    ],
)
# In all kernels, shape-dependent integer arguments are not specialized to avoid recompilation
# for each new batch shape (Triton specializes integers equal to 1 and divisible by 16 by default).
# `autotune_size_class` is not used by the kernels: it is only a part of the autotune key.
@triton.jit(
    do_not_specialize=[
        "pair_flattened_size",
        "autotune_size_class",
    ]
)
def _packed_pairs_fwd_triton_kernel(
    joint_hidden_ptr,
    targets_ptr,
    weight_ptr,
    bias_ptr,
    target_logprobs_out_ptr,
    blank_logprobs_out_ptr,
    log_sum_exp_out_ptr,
    consistency_kl_out_ptr,
    pair_flattened_size: int,
    autotune_size_class: int,
    hidden_dim: tl.constexpr,
    vocab_size: tl.constexpr,
    blank_id: tl.constexpr,
    PAIR_BLOCK: tl.constexpr,
    HIDDEN_BLOCK: tl.constexpr,
    VOCAB_BLOCK: tl.constexpr,
    SYMMETRICAL: tl.constexpr,
    USE_HIGH_PRECISION_MM: tl.constexpr,
    MM_FULL_PRECISION: tl.constexpr = False,
    TENSOR_DESCRIPTORS: tl.constexpr = False,
    TENSOR_DESCRIPTORS_ALLOWED: tl.constexpr = False,
):
    pair_start = tl.program_id(axis=0) * PAIR_BLOCK
    teacher_offsets = pair_start + tl.arange(0, PAIR_BLOCK)
    pair_mask = teacher_offsets < pair_flattened_size
    teacher_lattice_offsets = teacher_offsets
    student_lattice_offsets = teacher_offsets + pair_flattened_size
    target_mask, targets = _load_row_labels(teacher_offsets, pair_mask, targets_ptr)
    _score_pairs(
        joint_hidden_ptr,
        weight_ptr,
        bias_ptr,
        target_logprobs_out_ptr,
        blank_logprobs_out_ptr,
        log_sum_exp_out_ptr,
        consistency_kl_out_ptr,
        pair_start,
        pair_flattened_size,
        teacher_lattice_offsets,
        student_lattice_offsets,
        pair_mask,
        target_mask,
        targets,
        hidden_dim,
        vocab_size,
        blank_id,
        PAIR_BLOCK,
        HIDDEN_BLOCK,
        VOCAB_BLOCK,
        SYMMETRICAL,
        USE_HIGH_PRECISION_MM,
        MM_FULL_PRECISION,
        TENSOR_DESCRIPTORS,
        TENSOR_DESCRIPTORS_ALLOWED,
    )


@autotune(
    configs=paired._bwd_autotune_configs(),
    key=[
        "hidden_dim",
        "vocab_size",
        "USE_HIGH_PRECISION_MM",
        "MM_FULL_PRECISION",
        "SYMMETRICAL",
        "autotune_size_class",
    ],
    reset_to_zero=["grad_joint_hidden_out_ptr", "grad_weight_out_ptr", "grad_bias_out_ptr"],
)
@triton.jit(
    do_not_specialize=[
        "pair_flattened_size",
        "autotune_size_class",
    ]
)
def _packed_pairs_bwd_triton_kernel(
    joint_hidden_ptr,
    targets_ptr,
    weight_ptr,
    bias_ptr,
    log_sum_exp_ptr,
    grad_target_scores_ptr,
    grad_blank_scores_ptr,
    grad_consistency_kl_ptr,
    grad_joint_hidden_out_ptr,
    grad_weight_out_ptr,
    grad_bias_out_ptr,
    pair_flattened_size: int,
    autotune_size_class: int,
    hidden_dim: tl.constexpr,
    vocab_size: tl.constexpr,
    blank_id: tl.constexpr,
    PAIR_BLOCK: tl.constexpr,
    HIDDEN_BLOCK: tl.constexpr,
    VOCAB_BLOCK: tl.constexpr,
    SYMMETRICAL: tl.constexpr,
    USE_HIGH_PRECISION_MM: tl.constexpr = False,
    MM_FULL_PRECISION: tl.constexpr = False,
):
    # all vocab blocks for a pair block execute consecutively (see the single-row kernel)
    num_pair_blocks = tl.num_programs(axis=0)
    num_vocab_blocks = tl.num_programs(axis=1)
    linear_program_index = tl.program_id(axis=1) * num_pair_blocks + tl.program_id(axis=0)
    pair_block_index = linear_program_index // num_vocab_blocks
    vocab_block_index = linear_program_index % num_vocab_blocks
    vocab_block_start = vocab_block_index * VOCAB_BLOCK
    pair_start = pair_block_index * PAIR_BLOCK

    pair_offsets = pair_start + tl.arange(0, PAIR_BLOCK)
    pair_mask = pair_offsets < pair_flattened_size
    teacher_lattice_offsets = pair_offsets
    student_lattice_offsets = pair_offsets + pair_flattened_size
    target_mask, targets = _load_row_labels(pair_offsets, pair_mask, targets_ptr)
    teacher_rows = block_offsets_int64(pair_start, PAIR_BLOCK)
    student_rows = block_offsets_int64(pair_start + pair_flattened_size, PAIR_BLOCK)
    _accumulate_pair_gradients(
        joint_hidden_ptr,
        weight_ptr,
        bias_ptr,
        log_sum_exp_ptr,
        grad_target_scores_ptr,
        grad_blank_scores_ptr,
        grad_consistency_kl_ptr,
        grad_joint_hidden_out_ptr,
        grad_weight_out_ptr,
        grad_bias_out_ptr,
        teacher_rows,
        student_rows,
        vocab_block_start,
        teacher_lattice_offsets,
        student_lattice_offsets,
        pair_mask,
        target_mask,
        targets,
        True,
        hidden_dim,
        vocab_size,
        blank_id,
        PAIR_BLOCK,
        HIDDEN_BLOCK,
        VOCAB_BLOCK,
        SYMMETRICAL,
        USE_HIGH_PRECISION_MM,
        MM_FULL_PRECISION,
    )


@autotune(
    configs=paired._bwd_chunked_grad_logits_autotune_configs(),
    key=[
        "hidden_dim",
        "vocab_size",
        "USE_HIGH_PRECISION_MM",
        "MM_FULL_PRECISION",
        "SYMMETRICAL",
        "TENSOR_DESCRIPTORS_ALLOWED",
        "autotune_size_class",
    ],
    reset_to_zero=["grad_bias_out_ptr"],
)
@triton.jit(
    do_not_specialize=[
        "student_lattice_offset",
        "teacher_hidden_row_start",
        "student_hidden_row_start",
        "chunk_start",
        "chunk_size",
        "autotune_size_class",
    ]
)
def _packed_pairs_bwd_grad_logits_triton_kernel(
    hidden_ptr,
    targets_ptr,
    weight_ptr,
    bias_ptr,
    log_sum_exp_ptr,
    grad_target_scores_ptr,
    grad_blank_scores_ptr,
    grad_consistency_kl_ptr,
    grad_logits_out_ptr,
    grad_bias_out_ptr,
    student_lattice_offset: int,
    teacher_hidden_row_start: int,
    student_hidden_row_start: int,
    chunk_start: int,
    chunk_size: int,
    autotune_size_class: int,
    hidden_dim: tl.constexpr,
    vocab_size: tl.constexpr,
    padded_vocab_size: tl.constexpr,
    blank_id: tl.constexpr,
    PAIR_BLOCK: tl.constexpr,
    HIDDEN_BLOCK: tl.constexpr,
    VOCAB_BLOCK: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    SYMMETRICAL: tl.constexpr,
    USE_HIGH_PRECISION_MM: tl.constexpr = False,
    MM_FULL_PRECISION: tl.constexpr = False,
    TENSOR_DESCRIPTORS: tl.constexpr = False,
    TENSOR_DESCRIPTORS_ALLOWED: tl.constexpr = False,
):
    # Grouped ordering: GROUP_SIZE consecutive pair blocks share vocab blocks for L2 reuse
    program_index = tl.program_id(axis=0)
    num_pair_blocks = tl.cdiv(chunk_size, PAIR_BLOCK)
    NUM_VOCAB_BLOCKS: tl.constexpr = (padded_vocab_size + VOCAB_BLOCK - 1) // VOCAB_BLOCK
    num_programs_in_group = GROUP_SIZE * NUM_VOCAB_BLOCKS
    first_pair_block_index = (program_index // num_programs_in_group) * GROUP_SIZE
    current_group_size = min(num_pair_blocks - first_pair_block_index, GROUP_SIZE)
    program_index_in_group = program_index % num_programs_in_group
    pair_block_index = first_pair_block_index + program_index_in_group % current_group_size
    vocab_block_index = program_index_in_group // current_group_size

    chunk_block_start = pair_block_index * PAIR_BLOCK
    chunk_offsets = chunk_block_start + tl.arange(0, PAIR_BLOCK)
    chunk_mask = chunk_offsets < chunk_size
    teacher_lattice_offsets = chunk_start + chunk_offsets
    student_lattice_offsets = teacher_lattice_offsets + student_lattice_offset
    target_mask, targets = _load_row_labels(teacher_lattice_offsets, chunk_mask, targets_ptr)
    _pair_grad_logits_chunk(
        hidden_ptr,
        weight_ptr,
        bias_ptr,
        log_sum_exp_ptr,
        grad_target_scores_ptr,
        grad_blank_scores_ptr,
        grad_consistency_kl_ptr,
        grad_logits_out_ptr,
        grad_bias_out_ptr,
        teacher_hidden_row_start,
        student_hidden_row_start,
        chunk_block_start,
        chunk_size,
        vocab_block_index,
        teacher_lattice_offsets,
        student_lattice_offsets,
        chunk_mask,
        target_mask,
        targets,
        True,
        hidden_dim,
        vocab_size,
        blank_id,
        PAIR_BLOCK,
        HIDDEN_BLOCK,
        VOCAB_BLOCK,
        SYMMETRICAL,
        USE_HIGH_PRECISION_MM,
        MM_FULL_PRECISION,
        padded_vocab_size,
        TENSOR_DESCRIPTORS,
        TENSOR_DESCRIPTORS_ALLOWED,
    )
