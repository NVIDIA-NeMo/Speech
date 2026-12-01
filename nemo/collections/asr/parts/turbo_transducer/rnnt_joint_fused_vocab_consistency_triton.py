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

"""
Triton `fused_vocab` Joint with the consistency (KL) loss computed inside the kernels.

The joint hidden tensor contains paired rows [2N,H], rows [0, N) are the teacher pass, rows [N, 2N) are the
student pass of the same utterances (identical lengths and targets). The KL divergence at each lattice position needs
both full distributions over the vocabulary, so each program processes *pairs* of rows: a teacher row and the
corresponding student row, offset by the half of the flattened batch. Both rows share each loaded weight tile.

Forward computes target/blank log-probabilities for both rows and the per-position KL without materializing logits.
Backward recomputes logits for both rows and adds the consistency gradient to the RNN-T gradient wrt logits before
the single contraction with the vocabulary projection weight (atomic or chunked algorithm, see
`FusedVocabBackwardMode`). With backward pruning, one target window is selected per teacher/student frame pair, and
the consistency gradient is also restricted to this window (the loss value is computed exactly).
With two-pass pruning, the second forward pass packs only the rows in the ranges shared by the teacher and student.
Both the RNN-T and consistency losses are computed on those ranges.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from nemo.collections.asr.parts.turbo_transducer.rnnt_joint_fused_vocab_triton import (
    _AUTOTUNE_MIN_GRAD_LOGITS,
    _CHUNKED_BWD_ROWS_MULTIPLE,
    _CHUNKED_BWD_VOCAB_PADDING,
    FusedVocabBackwardMode,
    _addmm_full_precision_,
    _autotune_size_class,
    _check_atomic_accumulators,
    _hidden_gradient,
    _load_lattice_row_grads,
    _load_row_labels,
)
from nemo.collections.asr.parts.turbo_transducer.utils_triton import (
    autotune,
    block_offsets_int64,
    can_use_tensor_descriptors,
    cuda_device_guard,
    launch_kernel_on_device,
    load_rows_block,
    make_tensor_descriptor,
    make_tile_configs,
    matmul,
)

# Size of the grad logits buffer (teacher and student rows) used by CHUNKED backward
CHUNKED_BWD_GRAD_LOGITS_BUFFER_BYTES = 128 * 1024**2
# Logit for padded vocabulary columns in forward: exp underflows to zero, finite to keep differences zero
_PADDED_VOCAB_LOGIT: tl.constexpr = tl.constexpr(-1.0e30)


# Autotune configs: (PAIR_BLOCK, HIDDEN_BLOCK, VOCAB_BLOCK, num_warps, num_stages), see the comments for the configs
# of the kernels without the consistency loss. Two tiles of logits [PAIR_BLOCK, VOCAB_BLOCK] (teacher, student)
# are kept in registers: 2 * PAIR_BLOCK * VOCAB_BLOCK / (32 * num_warps) must not exceed 128.
_BLOCK_NAMES = ["PAIR_BLOCK", "HIDDEN_BLOCK", "VOCAB_BLOCK"]


def _fwd_autotune_configs():
    tiles = [
        (32, 32, 128, 4, 3),
        (64, 32, 64, 4, 3),
        (64, 32, 128, 4, 3),
        (64, 32, 128, 8, 3),
        (64, 64, 128, 8, 3),
        (128, 32, 64, 8, 3),
        (64, 64, 64, 4, 3),  # best for 1025, 8193 (RTX PRO 6000 Blackwell)
        # Larger vocab tiles, best on RTX A6000 (sm_86): 10% faster for vocab 1025, 18% for vocab 16385
        (32, 32, 256, 4, 3),
        (64, 32, 256, 8, 3),
    ]
    tensor_descriptor_tiles = [
        (64, 64, 128, 4, 3),  # best on GB300 (sm_103) for vocab 1025 - 16385
        (64, 64, 64, 4, 3),
        (64, 64, 256, 8, 3),
    ]
    return make_tile_configs(_BLOCK_NAMES, tiles, tensor_descriptor_tiles)


def _bwd_autotune_configs():
    tiles = [
        (64, 32, 64, 4, 2),
        (64, 32, 128, 8, 2),
        (64, 32, 256, 8, 2),
        (128, 32, 64, 8, 2),
        (128, 32, 128, 8, 2),
        (128, 32, 128, 8, 1),
        (64, 32, 128, 4, 2),  # best for 1025, 8193 (RTX PRO 6000 Blackwell)
    ]
    return make_tile_configs(_BLOCK_NAMES, tiles)


def _bwd_chunked_grad_logits_autotune_configs():
    tiles = [
        (32, 64, 128, 4, 4),
        (64, 32, 128, 4, 4),
        (64, 64, 128, 8, 3),
        (64, 32, 256, 8, 3),
        (128, 32, 128, 8, 3),
        (128, 64, 64, 8, 3),
        (64, 32, 128, 4, 3),  # best for 8193 (RTX PRO 6000 Blackwell)
        (64, 32, 64, 4, 4),  # best for 1025 (RTX PRO 6000 Blackwell)
    ]
    tensor_descriptor_tiles = [
        (64, 64, 64, 4, 3),  # best on GB300 (sm_103) for vocab 16385
        (64, 64, 128, 4, 3),
        (64, 32, 64, 4, 3),  # best on GB300 (sm_103) for vocab 1025
    ]
    return make_tile_configs(_BLOCK_NAMES, tiles, tensor_descriptor_tiles, GROUP_SIZE=8)


@autotune(
    configs=_fwd_autotune_configs(),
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
def _rnnt_joint_fused_vocab_consistency_fwd_triton_kernel(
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
    """
    Teacher rows are [0, pair_flattened_size) of the flattened batch, student rows are offset by pair_flattened_size.
    The rows are packed positions of the full lattice or the pruning ranges. Log-probabilities and consistency loss
    are stored in packed order.
    Log-softmax and KL accumulators are computed online over vocabulary blocks with running max and exp-sums:
    KL(teacher || student) = sum(p_teacher * (z_teacher - z_student)) - (lse_teacher - lse_student)
    Target and blank logits are computed after the vocabulary loop from the gathered weight rows: extracting them
    from each block of logits needs more registers than the two logits accumulators leave. They must be consistent with the logits used for the log-sum-exp,
    otherwise the log-probability of a label with the probability close to 1 can be positive (negative loss):
    - the matmul does not round its operands (BF16 operands, or `USE_HIGH_PRECISION_MM`): dot products computed
      by CUDA cores, see `_target_blank_logits`. They differ from the logits of the blocks only by the order of
      the FP32 accumulation (~1e-7 of the magnitude of the logits);
    - the matmul rounds FP32 operands to TF32 (`MATMUL_ROUNDS_OPERANDS_TO_TF32`; the error is ~1e-3 of
      the magnitude of the logits, which is larger than the log-probabilities of the confident predictions):
      the same matmul for the labels of the rows, see `_target_blank_logits_matmul`.
    In both cases the log-probabilities are limited by 0.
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

    # The matmul (tensor cores) rounds FP32 operands to TF32, 10 bits of mantissa instead of 23, unless the IEEE
    # precision is requested (`USE_HIGH_PRECISION_MM`); BF16 operands are used without rounding.
    # The flag selects how the target and blank logits are computed after the loop over the vocabulary: they must
    # be computed from the same (rounded) operands as the blocks of logits, see the docstring.
    # NB: the flag goes first, see above
    MATMUL_ROUNDS_OPERANDS_TO_TF32: tl.constexpr = not USE_HIGH_PRECISION_MM and matmul_dtype != tl.bfloat16

    pair_start = tl.program_id(axis=0) * PAIR_BLOCK
    teacher_offsets = pair_start + tl.arange(0, PAIR_BLOCK)
    pair_mask = teacher_offsets < pair_flattened_size
    student_offsets = teacher_offsets + pair_flattened_size

    # Each pair shares a transcript, so load its target label once.
    target_mask, targets = _load_row_labels(teacher_offsets, pair_mask, targets_ptr)

    vocab_offsets_in_block = tl.arange(0, VOCAB_BLOCK)
    teacher_rows = block_offsets_int64(pair_start, PAIR_BLOCK)
    student_rows = block_offsets_int64(pair_start + pair_flattened_size, PAIR_BLOCK)
    if USE_TENSOR_DESCRIPTORS:
        # the loads are bounded by the shapes of the descriptors: zeros outside the matrices, as for the masked loads;
        # the rows of the teacher end with the first half of the joint hidden
        teacher_hidden_descriptor = make_tensor_descriptor(
            joint_hidden_ptr,
            shape=[pair_flattened_size, hidden_dim],
            strides=[hidden_dim, 1],
            block_shape=[PAIR_BLOCK, HIDDEN_BLOCK],
        )
        student_hidden_descriptor = make_tensor_descriptor(
            joint_hidden_ptr,
            shape=[2 * pair_flattened_size, hidden_dim],
            strides=[hidden_dim, 1],
            block_shape=[PAIR_BLOCK, HIDDEN_BLOCK],
        )
        weight_descriptor = make_tensor_descriptor(
            weight_ptr,
            shape=[vocab_size, hidden_dim],
            strides=[hidden_dim, 1],
            block_shape=[VOCAB_BLOCK, HIDDEN_BLOCK],
        )
    teacher_max = tl.full([PAIR_BLOCK], value=float("-inf"), dtype=compute_dtype)
    teacher_exp_sum = tl.zeros([PAIR_BLOCK], dtype=compute_dtype)
    teacher_kl_sum = tl.zeros([PAIR_BLOCK], dtype=compute_dtype)
    student_max = tl.full([PAIR_BLOCK], value=float("-inf"), dtype=compute_dtype)
    student_exp_sum = tl.zeros([PAIR_BLOCK], dtype=compute_dtype)
    student_kl_sum = tl.zeros([PAIR_BLOCK], dtype=compute_dtype)

    for vocab_start in tl.range(0, vocab_size, VOCAB_BLOCK):
        vocab_offsets = vocab_start + vocab_offsets_in_block
        vocab_mask = vocab_offsets < vocab_size
        weight_rows = block_offsets_int64(vocab_start, VOCAB_BLOCK)
        bias_chunk = tl.load(bias_ptr + vocab_offsets, mask=vocab_mask, other=0.0).to(compute_dtype)
        teacher_logits = tl.zeros([PAIR_BLOCK, VOCAB_BLOCK], dtype=compute_dtype) + bias_chunk[None, :]
        student_logits = tl.zeros([PAIR_BLOCK, VOCAB_BLOCK], dtype=compute_dtype) + bias_chunk[None, :]
        for hidden_start in tl.range(0, hidden_dim, HIDDEN_BLOCK):
            # weight tile is shared by teacher and student rows
            if USE_TENSOR_DESCRIPTORS:
                weight_chunk_t = weight_descriptor.load([vocab_start, hidden_start]).T.to(matmul_dtype)
                teacher_hidden_chunk = teacher_hidden_descriptor.load([pair_start, hidden_start]).to(matmul_dtype)
            else:
                weight_chunk_t = load_rows_block(
                    weight_ptr, weight_rows, vocab_mask, hidden_start, hidden_dim, HIDDEN_BLOCK
                ).T.to(matmul_dtype)
                teacher_hidden_chunk = load_rows_block(
                    joint_hidden_ptr,
                    teacher_rows,
                    pair_mask,
                    hidden_start,
                    hidden_dim,
                    HIDDEN_BLOCK,
                    CACHE_VOLATILE=True,
                ).to(matmul_dtype)
            teacher_logits += matmul(teacher_hidden_chunk, weight_chunk_t, USE_HIGH_PRECISION=USE_HIGH_PRECISION_MM)
            if USE_TENSOR_DESCRIPTORS:
                student_hidden_chunk = student_hidden_descriptor.load(
                    [pair_start + pair_flattened_size, hidden_start]
                ).to(matmul_dtype)
            else:
                student_hidden_chunk = load_rows_block(
                    joint_hidden_ptr,
                    student_rows,
                    pair_mask,
                    hidden_start,
                    hidden_dim,
                    HIDDEN_BLOCK,
                    CACHE_VOLATILE=True,
                ).to(matmul_dtype)
            student_logits += matmul(student_hidden_chunk, weight_chunk_t, USE_HIGH_PRECISION=USE_HIGH_PRECISION_MM)

        if vocab_start + VOCAB_BLOCK > vocab_size:
            # only the last block has padded vocab columns. Their logits are zero for both rows (zero-padded loads);
            # a large finite negative value excludes them from the exp-sums and keeps the logits difference zero
            teacher_logits = tl.where(vocab_mask[None, :], teacher_logits, _PADDED_VOCAB_LOGIT)
            student_logits = tl.where(vocab_mask[None, :], student_logits, _PADDED_VOCAB_LOGIT)
        logits_diff = teacher_logits - student_logits

        teacher_max, teacher_exp_sum, teacher_kl_sum = _online_exp_sums_update(
            teacher_logits, logits_diff, teacher_max, teacher_exp_sum, teacher_kl_sum, WITH_WEIGHTED_SUM=True
        )
        student_max, student_exp_sum, student_kl_sum = _online_exp_sums_update(
            student_logits, -logits_diff, student_max, student_exp_sum, student_kl_sum, WITH_WEIGHTED_SUM=SYMMETRICAL
        )

    teacher_lse = teacher_max + tl.log(teacher_exp_sum)
    student_lse = student_max + tl.log(student_exp_sum)
    if MATMUL_ROUNDS_OPERANDS_TO_TF32:
        # the same matmul as for the blocks of logits, only for the labels of the rows: the same rounding
        teacher_target_logits, teacher_blank_logits = _target_blank_logits_matmul(
            joint_hidden_ptr,
            teacher_offsets,
            weight_ptr,
            bias_ptr,
            targets,
            pair_mask,
            blank_id,
            hidden_dim,
            vocab_size,
            PAIR_BLOCK,
            HIDDEN_BLOCK,
        )
        student_target_logits, student_blank_logits = _target_blank_logits_matmul(
            joint_hidden_ptr,
            student_offsets,
            weight_ptr,
            bias_ptr,
            targets,
            pair_mask,
            blank_id,
            hidden_dim,
            vocab_size,
            PAIR_BLOCK,
            HIDDEN_BLOCK,
        )
    else:
        # no rounding in the matmul: dot products (faster than the matmul for the labels of the rows)
        teacher_target_logits, teacher_blank_logits = _target_blank_logits(
            joint_hidden_ptr,
            teacher_offsets,
            weight_ptr,
            bias_ptr,
            targets,
            pair_mask,
            blank_id,
            hidden_dim,
            vocab_size,
            HIDDEN_BLOCK,
        )
        student_target_logits, student_blank_logits = _target_blank_logits(
            joint_hidden_ptr,
            student_offsets,
            weight_ptr,
            bias_ptr,
            targets,
            pair_mask,
            blank_id,
            hidden_dim,
            vocab_size,
            HIDDEN_BLOCK,
        )
    if SYMMETRICAL:
        # 0.5 * sum((p_teacher - p_student) * (log p_teacher - log p_student)); log-sum-exp terms cancel out
        consistency_kl = 0.5 * (teacher_kl_sum / teacher_exp_sum + student_kl_sum / student_exp_sum)
    else:
        consistency_kl = teacher_kl_sum / teacher_exp_sum - (teacher_lse - student_lse)

    tl.store(
        blank_logprobs_out_ptr + teacher_offsets,
        _limit_logprobs(teacher_blank_logits - teacher_lse),
        mask=pair_mask,
    )
    tl.store(
        target_logprobs_out_ptr + teacher_offsets,
        _limit_logprobs(teacher_target_logits - teacher_lse),
        mask=target_mask,
    )
    tl.store(log_sum_exp_out_ptr + teacher_offsets, teacher_lse, mask=pair_mask)
    tl.store(
        blank_logprobs_out_ptr + student_offsets,
        _limit_logprobs(student_blank_logits - student_lse),
        mask=pair_mask,
    )
    tl.store(
        target_logprobs_out_ptr + student_offsets,
        _limit_logprobs(student_target_logits - student_lse),
        mask=target_mask,
    )
    tl.store(log_sum_exp_out_ptr + student_offsets, student_lse, mask=pair_mask)
    tl.store(consistency_kl_out_ptr + teacher_offsets, consistency_kl, mask=pair_mask)


@autotune(
    configs=_bwd_autotune_configs(),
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
def _rnnt_joint_fused_vocab_consistency_bwd_triton_kernel(
    joint_hidden_ptr,
    targets_ptr,
    grad_row_to_unpruned_row_ptr,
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
    """
    Atomic backward for a block of packed teacher/student pairs and vocabulary columns.
    Student scores follow the pair_flattened_size teacher scores. With backward pruning,
    grad_row_to_unpruned_row_ptr maps each half to the packed hidden rows to read. Gradients accumulate in selection order.
    """
    compute_dtype = tl.float32
    # NB: the flags go first, Triton 3.3 does not support `and` with a comparison of dtypes on the left
    matmul_dtype = (
        tl.bfloat16
        if not (USE_HIGH_PRECISION_MM or MM_FULL_PRECISION) and joint_hidden_ptr.dtype.element_ty == tl.bfloat16
        else compute_dtype
    )
    # all vocab blocks for a pair block execute consecutively (see the single-row kernel)
    num_pair_blocks = tl.num_programs(axis=0)
    num_vocab_blocks = tl.num_programs(axis=1)
    linear_program_index = tl.program_id(axis=1) * num_pair_blocks + tl.program_id(axis=0)
    pair_block_index = linear_program_index // num_vocab_blocks
    vocab_block_index = linear_program_index % num_vocab_blocks
    vocab_block_start = vocab_block_index * VOCAB_BLOCK
    pair_start = pair_block_index * PAIR_BLOCK

    vocab_offsets = vocab_block_start + tl.arange(0, VOCAB_BLOCK)
    vocab_mask = vocab_offsets < vocab_size
    weight_rows = block_offsets_int64(vocab_block_start, VOCAB_BLOCK)

    # start of the last hidden block: the loops for the gradients iterate over hidden blocks in reverse order
    LAST_HIDDEN_START: tl.constexpr = (tl.cdiv(hidden_dim, HIDDEN_BLOCK) - 1) * HIDDEN_BLOCK

    bias_chunk = tl.load(bias_ptr + vocab_offsets, mask=vocab_mask, other=0.0).to(compute_dtype)

    pair_offsets = pair_start + tl.arange(0, PAIR_BLOCK)
    pair_mask = pair_offsets < pair_flattened_size
    student_lattice_offsets = pair_offsets + pair_flattened_size
    # labels without a mask: the labels from the masked load fail to compile in Triton 3.7
    targets = tl.load(targets_ptr + tl.minimum(pair_offsets, pair_flattened_size - 1))
    target_mask = pair_mask & (targets != -1)
    teacher_lse, teacher_grad_target, teacher_grad_blank = _load_lattice_row_grads(
        pair_offsets,
        pair_mask,
        target_mask,
        log_sum_exp_ptr,
        grad_target_scores_ptr,
        grad_blank_scores_ptr,
        compute_dtype,
    )
    student_lse, student_grad_target, student_grad_blank = _load_lattice_row_grads(
        student_lattice_offsets,
        pair_mask,
        target_mask,
        log_sum_exp_ptr,
        grad_target_scores_ptr,
        grad_blank_scores_ptr,
        compute_dtype,
    )
    grad_consistency_kl = tl.load(grad_consistency_kl_ptr + pair_offsets, mask=pair_mask, other=0.0).to(
        compute_dtype
    )
    teacher_rows = block_offsets_int64(pair_start, PAIR_BLOCK)
    student_rows = block_offsets_int64(pair_start + pair_flattened_size, PAIR_BLOCK)
    teacher_grad_rows, student_grad_rows = teacher_rows, student_rows
    if grad_row_to_unpruned_row_ptr is not None:
        teacher_rows = tl.load(grad_row_to_unpruned_row_ptr + pair_offsets, mask=pair_mask, other=0)
        student_rows = tl.load(
            grad_row_to_unpruned_row_ptr + pair_offsets + pair_flattened_size, mask=pair_mask, other=0
        )
    teacher_logits = tl.zeros([PAIR_BLOCK, VOCAB_BLOCK], dtype=compute_dtype) + bias_chunk[None, :]
    student_logits = tl.zeros([PAIR_BLOCK, VOCAB_BLOCK], dtype=compute_dtype) + bias_chunk[None, :]

    # Inner loop 1: recompute logits for teacher and student rows
    for hidden_start in tl.range(0, hidden_dim, HIDDEN_BLOCK):
        teacher_hidden_chunk = load_rows_block(
            joint_hidden_ptr, teacher_rows, pair_mask, hidden_start, hidden_dim, HIDDEN_BLOCK
        ).to(matmul_dtype)
        student_hidden_chunk = load_rows_block(
            joint_hidden_ptr, student_rows, pair_mask, hidden_start, hidden_dim, HIDDEN_BLOCK
        ).to(matmul_dtype)
        weight_chunk_t = load_rows_block(
            weight_ptr, weight_rows, vocab_mask, hidden_start, hidden_dim, HIDDEN_BLOCK
        ).T.to(matmul_dtype)
        teacher_logits += matmul(teacher_hidden_chunk, weight_chunk_t, USE_HIGH_PRECISION=USE_HIGH_PRECISION_MM)
        student_logits += matmul(student_hidden_chunk, weight_chunk_t, USE_HIGH_PRECISION=USE_HIGH_PRECISION_MM)

    teacher_grad_logits, student_grad_logits = _paired_grad_logits(
        teacher_logits,
        student_logits,
        teacher_lse,
        student_lse,
        teacher_grad_target,
        teacher_grad_blank,
        student_grad_target,
        student_grad_blank,
        grad_consistency_kl,
        targets,
        pair_mask,
        vocab_offsets,
        vocab_size,
        blank_id,
        SYMMETRICAL,
    )
    grad_bias_acc = tl.sum(teacher_grad_logits, axis=0) + tl.sum(student_grad_logits, axis=0)

    # Inner loop 2: grad joint hidden, reverse iteration for cache reuse
    teacher_grad_logits_matmul = teacher_grad_logits.to(matmul_dtype)
    student_grad_logits_matmul = student_grad_logits.to(matmul_dtype)
    for r_hidden_idx in tl.range(0, hidden_dim, HIDDEN_BLOCK):
        hidden_start = LAST_HIDDEN_START - r_hidden_idx
        hidden_offsets = hidden_start + tl.arange(0, HIDDEN_BLOCK)
        hidden_mask = hidden_offsets < hidden_dim

        weight_chunk = load_rows_block(weight_ptr, weight_rows, vocab_mask, hidden_start, hidden_dim, HIDDEN_BLOCK).to(
            matmul_dtype
        )

        # need atomic: different vocab parts write to the same place
        teacher_grad_hidden_delta = matmul(
            teacher_grad_logits_matmul, weight_chunk, USE_HIGH_PRECISION=USE_HIGH_PRECISION_MM
        )
        tl.atomic_add(
            grad_joint_hidden_out_ptr + teacher_grad_rows[:, None] * hidden_dim + hidden_offsets[None, :],
            teacher_grad_hidden_delta.to(grad_joint_hidden_out_ptr.dtype.element_ty),
            mask=pair_mask[:, None] & hidden_mask[None, :],
            sem="relaxed",
        )
        student_grad_hidden_delta = matmul(
            student_grad_logits_matmul, weight_chunk, USE_HIGH_PRECISION=USE_HIGH_PRECISION_MM
        )
        tl.atomic_add(
            grad_joint_hidden_out_ptr + student_grad_rows[:, None] * hidden_dim + hidden_offsets[None, :],
            student_grad_hidden_delta.to(grad_joint_hidden_out_ptr.dtype.element_ty),
            mask=pair_mask[:, None] & hidden_mask[None, :],
            sem="relaxed",
        )

    # Inner loop 3: grad weight; teacher and student contributions are summed before a single atomic
    for r_hidden_idx in tl.range(0, hidden_dim, HIDDEN_BLOCK):
        hidden_start = LAST_HIDDEN_START - r_hidden_idx
        hidden_offsets = hidden_start + tl.arange(0, HIDDEN_BLOCK)
        hidden_mask = hidden_offsets < hidden_dim

        teacher_hidden_chunk_t = load_rows_block(
            joint_hidden_ptr, teacher_rows, pair_mask, hidden_start, hidden_dim, HIDDEN_BLOCK
        ).T.to(matmul_dtype)
        student_hidden_chunk_t = load_rows_block(
            joint_hidden_ptr, student_rows, pair_mask, hidden_start, hidden_dim, HIDDEN_BLOCK
        ).T.to(matmul_dtype)

        grad_weight_delta = matmul(
            teacher_hidden_chunk_t, teacher_grad_logits_matmul, USE_HIGH_PRECISION=USE_HIGH_PRECISION_MM
        )
        grad_weight_delta += matmul(
            student_hidden_chunk_t, student_grad_logits_matmul, USE_HIGH_PRECISION=USE_HIGH_PRECISION_MM
        )
        # need atomic: different batch parts write to the same place
        tl.atomic_add(
            grad_weight_out_ptr + vocab_offsets[:, None] * hidden_dim + hidden_offsets[None, :],
            grad_weight_delta.T.to(grad_weight_out_ptr.dtype.element_ty),
            mask=vocab_mask[:, None] & hidden_mask[None, :],
            sem="relaxed",
        )

    tl.atomic_add(grad_bias_out_ptr + vocab_offsets, grad_bias_acc, mask=vocab_mask, sem="relaxed")


@autotune(
    configs=_bwd_chunked_grad_logits_autotune_configs(),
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
def _rnnt_joint_fused_vocab_consistency_bwd_grad_logits_triton_kernel(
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
    """
    Recompute logits for teacher pair rows [chunk_start, chunk_start + chunk_size) and the corresponding student rows,
    store grad logits into grad_logits_out [2 * chunk_size, padded_vocab_size]: teacher rows first, then student rows.
    Hidden rows are read from `hidden_ptr` [*, hidden_dim] starting at `teacher_hidden_row_start` and
    `student_hidden_row_start` (the packed batch, or the selected rows gathered for this chunk).
    With `TENSOR_DESCRIPTORS` (autotune config) and `TENSOR_DESCRIPTORS_ALLOWED` (see `can_use_tensor_descriptors`),
    the tiles of the hidden, of the weight and of the grad logits are loaded / stored with tensor descriptors,
    otherwise - with pointers and explicit masks.
    """
    USE_TENSOR_DESCRIPTORS: tl.constexpr = TENSOR_DESCRIPTORS and TENSOR_DESCRIPTORS_ALLOWED
    compute_dtype = tl.float32
    # NB: the flags go first, Triton 3.3 does not support `and` with a comparison of dtypes on the left
    matmul_dtype = (
        tl.bfloat16
        if not (USE_HIGH_PRECISION_MM or MM_FULL_PRECISION) and hidden_ptr.dtype.element_ty == tl.bfloat16
        else compute_dtype
    )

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
    vocab_start = vocab_block_index * VOCAB_BLOCK
    vocab_offsets = vocab_start + tl.arange(0, VOCAB_BLOCK)
    vocab_mask = vocab_offsets < vocab_size
    weight_rows = block_offsets_int64(vocab_start, VOCAB_BLOCK)

    teacher_hidden_rows = block_offsets_int64(teacher_hidden_row_start + chunk_block_start, PAIR_BLOCK)
    student_hidden_rows = block_offsets_int64(student_hidden_row_start + chunk_block_start, PAIR_BLOCK)
    if USE_TENSOR_DESCRIPTORS:
        # the loads and the stores are bounded by the shapes of the descriptors, as with the explicit masks:
        # the rows of the teacher and of the student end with the chunk, the vocabulary of the grad logits is padded
        teacher_hidden_descriptor = make_tensor_descriptor(
            hidden_ptr,
            shape=[teacher_hidden_row_start + chunk_size, hidden_dim],
            strides=[hidden_dim, 1],
            block_shape=[PAIR_BLOCK, HIDDEN_BLOCK],
        )
        student_hidden_descriptor = make_tensor_descriptor(
            hidden_ptr,
            shape=[student_hidden_row_start + chunk_size, hidden_dim],
            strides=[hidden_dim, 1],
            block_shape=[PAIR_BLOCK, HIDDEN_BLOCK],
        )
        weight_descriptor = make_tensor_descriptor(
            weight_ptr,
            shape=[vocab_size, hidden_dim],
            strides=[hidden_dim, 1],
            block_shape=[VOCAB_BLOCK, HIDDEN_BLOCK],
        )
        teacher_grad_logits_descriptor = make_tensor_descriptor(
            grad_logits_out_ptr,
            shape=[chunk_size, padded_vocab_size],
            strides=[padded_vocab_size, 1],
            block_shape=[PAIR_BLOCK, VOCAB_BLOCK],
        )
        student_grad_logits_descriptor = make_tensor_descriptor(
            grad_logits_out_ptr,
            shape=[2 * chunk_size, padded_vocab_size],
            strides=[padded_vocab_size, 1],
            block_shape=[PAIR_BLOCK, VOCAB_BLOCK],
        )

    teacher_logits = tl.zeros([PAIR_BLOCK, VOCAB_BLOCK], dtype=compute_dtype)
    student_logits = tl.zeros([PAIR_BLOCK, VOCAB_BLOCK], dtype=compute_dtype)
    for hidden_start in tl.range(0, hidden_dim, HIDDEN_BLOCK):
        if USE_TENSOR_DESCRIPTORS:
            weight_chunk_t = weight_descriptor.load([vocab_start, hidden_start]).T.to(matmul_dtype)
            teacher_hidden_chunk = teacher_hidden_descriptor.load(
                [teacher_hidden_row_start + chunk_block_start, hidden_start]
            ).to(matmul_dtype)
        else:
            weight_chunk_t = load_rows_block(
                weight_ptr, weight_rows, vocab_mask, hidden_start, hidden_dim, HIDDEN_BLOCK, TRANSPOSED=True
            ).to(matmul_dtype)
            teacher_hidden_chunk = load_rows_block(
                hidden_ptr, teacher_hidden_rows, chunk_mask, hidden_start, hidden_dim, HIDDEN_BLOCK
            ).to(matmul_dtype)
        teacher_logits += matmul(teacher_hidden_chunk, weight_chunk_t, USE_HIGH_PRECISION=USE_HIGH_PRECISION_MM)
        if USE_TENSOR_DESCRIPTORS:
            student_hidden_chunk = student_hidden_descriptor.load(
                [student_hidden_row_start + chunk_block_start, hidden_start]
            ).to(matmul_dtype)
        else:
            student_hidden_chunk = load_rows_block(
                hidden_ptr, student_hidden_rows, chunk_mask, hidden_start, hidden_dim, HIDDEN_BLOCK
            ).to(matmul_dtype)
        student_logits += matmul(student_hidden_chunk, weight_chunk_t, USE_HIGH_PRECISION=USE_HIGH_PRECISION_MM)

    bias_chunk = tl.load(bias_ptr + vocab_offsets, mask=vocab_mask, other=0.0).to(compute_dtype)
    teacher_logits += bias_chunk[None, :]
    student_logits += bias_chunk[None, :]

    # labels without a mask: the labels from the masked load fail to compile in Triton 3.7
    targets = tl.load(targets_ptr + tl.minimum(teacher_lattice_offsets, student_lattice_offset - 1))
    target_mask = chunk_mask & (targets != -1)
    teacher_lse, teacher_grad_target, teacher_grad_blank = _load_lattice_row_grads(
        teacher_lattice_offsets,
        chunk_mask,
        target_mask,
        log_sum_exp_ptr,
        grad_target_scores_ptr,
        grad_blank_scores_ptr,
        compute_dtype,
    )
    student_lse, student_grad_target, student_grad_blank = _load_lattice_row_grads(
        student_lattice_offsets,
        chunk_mask,
        target_mask,
        log_sum_exp_ptr,
        grad_target_scores_ptr,
        grad_blank_scores_ptr,
        compute_dtype,
    )
    grad_consistency_kl = tl.load(grad_consistency_kl_ptr + teacher_lattice_offsets, mask=chunk_mask, other=0.0).to(
        compute_dtype
    )

    teacher_grad_logits, student_grad_logits = _paired_grad_logits(
        teacher_logits,
        student_logits,
        teacher_lse,
        student_lse,
        teacher_grad_target,
        teacher_grad_blank,
        student_grad_target,
        student_grad_blank,
        grad_consistency_kl,
        targets,
        chunk_mask,
        vocab_offsets,
        vocab_size,
        blank_id,
        SYMMETRICAL,
    )

    tl.atomic_add(
        grad_bias_out_ptr + vocab_offsets,
        tl.sum(teacher_grad_logits, axis=0) + tl.sum(student_grad_logits, axis=0),
        mask=vocab_mask,
        sem="relaxed",
    )
    if USE_TENSOR_DESCRIPTORS:
        teacher_grad_logits_descriptor.store(
            [chunk_block_start, vocab_start], teacher_grad_logits.to(grad_logits_out_ptr.dtype.element_ty)
        )
        student_grad_logits_descriptor.store(
            [chunk_size + chunk_block_start, vocab_start], student_grad_logits.to(grad_logits_out_ptr.dtype.element_ty)
        )
    else:
        output_mask = chunk_mask[:, None] & (vocab_offsets < padded_vocab_size)[None, :]
        teacher_out_rows = chunk_offsets.to(tl.int64)
        tl.store(
            grad_logits_out_ptr + teacher_out_rows[:, None] * padded_vocab_size + vocab_offsets[None, :],
            teacher_grad_logits.to(grad_logits_out_ptr.dtype.element_ty),
            mask=output_mask,
        )
        student_out_rows = teacher_out_rows + chunk_size
        tl.store(
            grad_logits_out_ptr + student_out_rows[:, None] * padded_vocab_size + vocab_offsets[None, :],
            student_grad_logits.to(grad_logits_out_ptr.dtype.element_ty),
            mask=output_mask,
        )


class _RnntJointFusedVocabConsistencyTritonFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        joint_hidden: torch.Tensor,
        targets: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        blank_id: int,
        symmetrical: bool,
        use_high_precision_mm: bool,
        input_grad_full_precision: bool,
        weight_grad_full_precision: bool,
        backward_mode: FusedVocabBackwardMode,
        mm_full_precision: bool,
        backward_lattice=None,
    ):

        num_rows, hidden_dim = joint_hidden.shape
        pair_flattened_size = num_rows // 2
        vocab_size = weight.shape[0]

        joint_hidden = joint_hidden.contiguous()
        targets = targets.contiguous()
        weight = weight.contiguous()
        bias = bias.contiguous()
        # Cast once, rather than reloading and converting FP32 master weights in every vocabulary tile.
        matmul_weight = (
            weight.to(torch.bfloat16)
            if joint_hidden.dtype == torch.bfloat16 and not mm_full_precision and not use_high_precision_mm
            else weight
        )

        target_logprobs = joint_hidden.new_zeros(num_rows, dtype=torch.float32)
        blank_logprobs = torch.empty_like(target_logprobs)
        log_sum_exp_scores = torch.empty_like(target_logprobs)
        consistency_kl = target_logprobs.new_empty(pair_flattened_size)

        fwd_grid = lambda META: (triton.cdiv(pair_flattened_size, META["PAIR_BLOCK"]),)
        launch_kernel_on_device(
            _rnnt_joint_fused_vocab_consistency_fwd_triton_kernel,
            fwd_grid,
            joint_hidden,
            joint_hidden_ptr=joint_hidden,
            targets_ptr=targets,
            weight_ptr=matmul_weight,
            bias_ptr=bias,
            target_logprobs_out_ptr=target_logprobs,
            blank_logprobs_out_ptr=blank_logprobs,
            log_sum_exp_out_ptr=log_sum_exp_scores,
            consistency_kl_out_ptr=consistency_kl,
            pair_flattened_size=pair_flattened_size,
            autotune_size_class=_autotune_size_class(2 * pair_flattened_size),
            hidden_dim=hidden_dim,
            vocab_size=vocab_size,
            blank_id=blank_id,
            SYMMETRICAL=symmetrical,
            USE_HIGH_PRECISION_MM=use_high_precision_mm,
            MM_FULL_PRECISION=mm_full_precision,
            TENSOR_DESCRIPTORS_ALLOWED=can_use_tensor_descriptors(joint_hidden, matmul_weight),
        )

        ctx.save_for_backward(joint_hidden, weight, bias, targets, log_sum_exp_scores, matmul_weight)
        ctx.backward_lattice = backward_lattice
        ctx.blank_id = blank_id
        ctx.symmetrical = symmetrical
        ctx.use_high_precision_mm = use_high_precision_mm
        ctx.mm_full_precision = mm_full_precision
        ctx.input_grad_full_precision = input_grad_full_precision
        ctx.weight_grad_full_precision = weight_grad_full_precision
        ctx.backward_mode = backward_mode
        return target_logprobs, blank_logprobs, consistency_kl

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_target_scores, grad_blank_scores, grad_consistency_kl):
        (joint_hidden, weight, bias, targets, log_sum_exp_scores, matmul_weight) = ctx.saved_tensors
        grad_target_scores = grad_target_scores.contiguous()
        grad_blank_scores = grad_blank_scores.contiguous()
        grad_consistency_kl = grad_consistency_kl.contiguous()
        grad_row_to_unpruned_row = None
        if ctx.backward_lattice is not None:
            grad_row_to_unpruned_row = ctx.backward_lattice.selected_rows(grad_target_scores, grad_blank_scores, True)
            targets = targets.index_select(0, grad_row_to_unpruned_row)
            grad_target_scores = grad_target_scores.index_select(0, grad_row_to_unpruned_row)
            grad_blank_scores = grad_blank_scores.index_select(0, grad_row_to_unpruned_row)
            log_sum_exp_scores = log_sum_exp_scores.index_select(0, grad_row_to_unpruned_row)
            grad_consistency_kl = grad_consistency_kl.index_select(
                0, grad_row_to_unpruned_row[: grad_row_to_unpruned_row.numel() // 2]
            )
        hidden_dim = joint_hidden.shape[1]
        pair_flattened_size = len(targets) // 2
        vocab_size = weight.shape[0]
        device = joint_hidden.device

        if ctx.backward_mode == FusedVocabBackwardMode.CHUNKED:
            grad_joint_hidden, grad_weight, grad_bias = _rnnt_joint_fused_vocab_consistency_bwd_chunked(
                joint_hidden=joint_hidden,
                targets=targets,
                weight=weight,
                bias=bias,
                log_sum_exp_scores=log_sum_exp_scores,
                grad_target_scores=grad_target_scores,
                grad_blank_scores=grad_blank_scores,
                grad_consistency_kl=grad_consistency_kl,
                blank_id=ctx.blank_id,
                symmetrical=ctx.symmetrical,
                use_high_precision_mm=ctx.use_high_precision_mm,
                mm_full_precision=ctx.mm_full_precision,
                matmul_weight=matmul_weight,
                grad_row_to_unpruned_row=grad_row_to_unpruned_row,
            )
        else:
            grad_joint_hidden = torch.zeros(
                (len(targets), hidden_dim),
                dtype=torch.float32 if ctx.input_grad_full_precision else joint_hidden.dtype,
                device=device,
            )
            grad_weight = torch.zeros(
                [vocab_size, hidden_dim],
                dtype=torch.float32 if ctx.weight_grad_full_precision else weight.dtype,
                device=device,
            )
            grad_bias = torch.zeros(
                [vocab_size], dtype=torch.float32 if ctx.weight_grad_full_precision else bias.dtype, device=device
            )
            _check_atomic_accumulators(grad_joint_hidden, grad_weight, grad_bias)
            bwd_grid = lambda META: (
                triton.cdiv(pair_flattened_size, META["PAIR_BLOCK"]),
                triton.cdiv(vocab_size, META["VOCAB_BLOCK"]),
            )
            with cuda_device_guard(joint_hidden):
                _rnnt_joint_fused_vocab_consistency_bwd_triton_kernel[bwd_grid](
                    joint_hidden_ptr=joint_hidden,
                    targets_ptr=targets,
                    grad_row_to_unpruned_row_ptr=grad_row_to_unpruned_row,
                    weight_ptr=matmul_weight,
                    bias_ptr=bias,
                    log_sum_exp_ptr=log_sum_exp_scores,
                    grad_target_scores_ptr=grad_target_scores,
                    grad_blank_scores_ptr=grad_blank_scores,
                    grad_consistency_kl_ptr=grad_consistency_kl,
                    grad_joint_hidden_out_ptr=grad_joint_hidden,
                    grad_weight_out_ptr=grad_weight,
                    grad_bias_out_ptr=grad_bias,
                    pair_flattened_size=pair_flattened_size,
                    autotune_size_class=_autotune_size_class(2 * pair_flattened_size),
                    hidden_dim=hidden_dim,
                    vocab_size=vocab_size,
                    blank_id=ctx.blank_id,
                    SYMMETRICAL=ctx.symmetrical,
                    USE_HIGH_PRECISION_MM=ctx.use_high_precision_mm,
                    MM_FULL_PRECISION=ctx.mm_full_precision,
                )
            grad_joint_hidden = grad_joint_hidden.to(joint_hidden.dtype)
            grad_weight = grad_weight.to(weight.dtype)
            grad_bias = grad_bias.to(bias.dtype)

        grad_joint_hidden = _hidden_gradient(grad_joint_hidden, grad_row_to_unpruned_row, joint_hidden.shape)
        return (grad_joint_hidden, None, grad_weight, grad_bias) + (None,) * 8


def _rnnt_joint_fused_vocab_consistency_bwd_chunked(
    joint_hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    log_sum_exp_scores: torch.Tensor,
    grad_target_scores: torch.Tensor,
    grad_blank_scores: torch.Tensor,
    grad_consistency_kl: torch.Tensor,
    blank_id: int,
    symmetrical: bool,
    use_high_precision_mm: bool,
    mm_full_precision: bool,
    matmul_weight: torch.Tensor,
    grad_row_to_unpruned_row=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Chunked backward over teacher/student pairs: the Triton kernel writes grad logits for the chunk pairs
    [2 * chunk_size, padded_vocab_size] (teacher rows first) to a bounded buffer, then GEMMs compute grad joint hidden
    and accumulate grad weight in full precision. No atomics except for grad bias.
    With backward pruning, teacher and student rows are gathered into one buffer, teacher rows first.
    Their hidden gradients are stored in the same order within each half.
    """
    hidden_dim = joint_hidden.shape[1]
    pair_flattened_size = len(targets) // 2
    vocab_size = weight.shape[0]
    device = joint_hidden.device

    use_low_precision_mm = joint_hidden.dtype == torch.bfloat16 and not mm_full_precision and not use_high_precision_mm
    grad_logits_dtype = torch.bfloat16 if use_low_precision_mm else torch.float32
    padded_vocab_size = triton.cdiv(vocab_size, _CHUNKED_BWD_VOCAB_PADDING) * _CHUNKED_BWD_VOCAB_PADDING
    # the buffer holds both teacher and student rows of the chunk
    chunk_pairs = CHUNKED_BWD_GRAD_LOGITS_BUFFER_BYTES // (2 * padded_vocab_size * grad_logits_dtype.itemsize)
    chunk_pairs = max(chunk_pairs // _CHUNKED_BWD_ROWS_MULTIPLE, 1) * _CHUNKED_BWD_ROWS_MULTIPLE
    chunk_pairs = max(min(chunk_pairs, pair_flattened_size), 1)
    # NB: the size class of the first (largest) chunk is used for all chunks: autotuning resets the bias gradient
    # accumulated by the kernel, so it must be possible only for the first chunk (the same autotune key)
    autotune_size_class = int(2 * chunk_pairs * padded_vocab_size >= _AUTOTUNE_MIN_GRAD_LOGITS)

    # zero rows for padded vocab: grad logits there are zeros, padding only keeps GEMM operands aligned
    weight_padded = torch.zeros([padded_vocab_size, hidden_dim], dtype=grad_logits_dtype, device=device)
    weight_padded[:vocab_size] = matmul_weight
    grad_logits_buffer = torch.empty([2 * chunk_pairs, padded_vocab_size], dtype=grad_logits_dtype, device=device)

    # each element of grad joint hidden is computed by a single GEMM => store directly in the output dtype
    grad_joint_hidden = joint_hidden.new_empty((len(targets), hidden_dim))
    grad_weight_padded = torch.zeros([padded_vocab_size, hidden_dim], dtype=torch.float32, device=device)
    grad_bias = torch.zeros([vocab_size], dtype=torch.float32, device=device)
    # all chunks must have the same autotune key
    tensor_descriptors_allowed = can_use_tensor_descriptors(joint_hidden, matmul_weight, grad_logits_buffer)

    # GEMMs use the dtypes selected above also if backward is called inside autocast
    with cuda_device_guard(joint_hidden), torch.autocast(joint_hidden.device.type, enabled=False):
        for chunk_start in range(0, pair_flattened_size, chunk_pairs):
            chunk_size = min(chunk_pairs, pair_flattened_size - chunk_start)
            half_starts = (chunk_start, pair_flattened_size + chunk_start)
            if grad_row_to_unpruned_row is not None:
                chunk_hidden_rows = torch.cat(
                    [grad_row_to_unpruned_row[start : start + chunk_size] for start in half_starts]
                )
                hidden = joint_hidden.index_select(0, chunk_hidden_rows)
                teacher_hidden_row_start, student_hidden_row_start = 0, chunk_size
            else:
                hidden = joint_hidden
                teacher_hidden_row_start, student_hidden_row_start = half_starts
            grid = lambda META: (
                triton.cdiv(chunk_size, META["PAIR_BLOCK"]) * triton.cdiv(padded_vocab_size, META["VOCAB_BLOCK"]),
            )
            launch_kernel_on_device(
                _rnnt_joint_fused_vocab_consistency_bwd_grad_logits_triton_kernel,
                grid,
                joint_hidden,
                hidden_ptr=hidden,
                targets_ptr=targets,
                weight_ptr=matmul_weight,
                bias_ptr=bias,
                log_sum_exp_ptr=log_sum_exp_scores,
                grad_target_scores_ptr=grad_target_scores,
                grad_blank_scores_ptr=grad_blank_scores,
                grad_consistency_kl_ptr=grad_consistency_kl,
                grad_logits_out_ptr=grad_logits_buffer,
                grad_bias_out_ptr=grad_bias,
                student_lattice_offset=pair_flattened_size,
                teacher_hidden_row_start=teacher_hidden_row_start,
                student_hidden_row_start=student_hidden_row_start,
                chunk_start=chunk_start,
                chunk_size=chunk_size,
                autotune_size_class=autotune_size_class,
                hidden_dim=hidden_dim,
                vocab_size=vocab_size,
                padded_vocab_size=padded_vocab_size,
                blank_id=blank_id,
                SYMMETRICAL=symmetrical,
                USE_HIGH_PRECISION_MM=use_high_precision_mm,
                MM_FULL_PRECISION=mm_full_precision,
                TENSOR_DESCRIPTORS_ALLOWED=tensor_descriptors_allowed,
            )
            grad_logits_chunk = grad_logits_buffer[: 2 * chunk_size]
            if grad_row_to_unpruned_row is not None:
                # gathered rows of the teacher and the student are contiguous => one GEMM for each gradient
                grad = torch.mm(grad_logits_chunk, weight_padded)
                grad_hidden_by_side = grad_joint_hidden.view(2, pair_flattened_size, hidden_dim)
                grad_hidden_by_side[:, chunk_start : chunk_start + chunk_size].copy_(
                    grad.view(2, chunk_size, hidden_dim)
                )
                _addmm_full_precision_(grad_weight_padded, grad_logits_chunk.T, hidden.to(grad_logits_dtype))
                continue

            for half_index, row_start in enumerate(half_starts):
                grad_logits_half = grad_logits_chunk[half_index * chunk_size : (half_index + 1) * chunk_size]
                grad_joint_hidden_rows = grad_joint_hidden[row_start : row_start + chunk_size]
                if grad_joint_hidden_rows.dtype == grad_logits_dtype:
                    torch.mm(grad_logits_half, weight_padded, out=grad_joint_hidden_rows)
                else:
                    grad_joint_hidden_rows.copy_(torch.mm(grad_logits_half, weight_padded))
                _addmm_full_precision_(
                    grad_weight_padded,
                    grad_logits_half.T,
                    joint_hidden[row_start : row_start + chunk_size].to(grad_logits_dtype),
                )

    grad_weight = grad_weight_padded[:vocab_size].to(weight.dtype)
    grad_bias = grad_bias.to(bias.dtype)
    return grad_joint_hidden, grad_weight, grad_bias


@triton.jit
def _online_exp_sums_update(
    block_logits,
    block_values,
    running_max,
    running_exp_sum,
    running_weighted_sum,
    WITH_WEIGHTED_SUM: tl.constexpr,
):
    """
    Online update over vocabulary blocks: exp_sum = sum(exp(logits - max)),
    weighted_sum = sum(exp(logits - max) * values); both are rescaled when the running max changes.
    """
    new_max = tl.maximum(running_max, tl.max(block_logits, axis=-1))
    scale = tl.exp(running_max - new_max)
    block_exp = tl.exp(block_logits - new_max[:, None])
    running_exp_sum = running_exp_sum * scale + tl.sum(block_exp, axis=-1)
    if WITH_WEIGHTED_SUM:
        running_weighted_sum = running_weighted_sum * scale + tl.sum(block_exp * block_values, axis=-1)
    return new_max, running_exp_sum, running_weighted_sum


@triton.jit
def _target_blank_logits(
    joint_hidden_ptr,
    rows,
    weight_ptr,
    bias_ptr,
    targets,
    blank_mask,
    blank_id: tl.constexpr,
    hidden_dim: tl.constexpr,
    vocab_size: tl.constexpr,
    HIDDEN_BLOCK: tl.constexpr,
):
    """
    Target and blank logits of the hidden rows: dot products with the gathered weight rows (CUDA cores).
    Bias and weight rows are gathered without the target mask. With the target mask,
    `TritonGPURemoveLayoutConversions` in Triton 3.7 fails ("'tt.load' op failed to verify that mask type
    matches ptr type"). Instead, the labels are clamped to the vocabulary: the parameters are never read outside
    the tensors for the positions without a target (label -1) and for the labels outside the vocabulary (invalid
    input). The target logit is NaN for a label outside the vocabulary.
    """
    compute_dtype = tl.float32
    target_is_valid = (targets >= 0) & (targets < vocab_size)
    safe_targets = tl.minimum(tl.maximum(targets, 0), vocab_size - 1)
    target_logits = tl.load(bias_ptr + safe_targets).to(compute_dtype)
    blank_logits = tl.zeros_like(target_logits) + tl.load(bias_ptr + blank_id).to(compute_dtype)
    hidden_rows = rows.to(tl.int64) * hidden_dim
    target_weight_rows = safe_targets.to(tl.int64) * hidden_dim
    for hidden_start in tl.range(0, hidden_dim, HIDDEN_BLOCK):
        hidden_offsets = hidden_start + tl.arange(0, HIDDEN_BLOCK)
        hidden_mask = hidden_offsets < hidden_dim
        hidden_chunk = tl.load(
            joint_hidden_ptr + hidden_rows[:, None] + hidden_offsets[None, :],
            mask=blank_mask[:, None] & hidden_mask[None, :],
            other=0.0,
        ).to(compute_dtype)
        target_weight_chunk = tl.load(
            weight_ptr + target_weight_rows[:, None] + hidden_offsets[None, :],
            mask=hidden_mask[None, :],
            other=0.0,
        ).to(compute_dtype)
        blank_weight_chunk = tl.load(
            weight_ptr + blank_id * hidden_dim + hidden_offsets, mask=hidden_mask, other=0.0
        ).to(compute_dtype)
        target_logits += tl.sum(hidden_chunk * target_weight_chunk, axis=1)
        blank_logits += tl.sum(hidden_chunk * blank_weight_chunk[None, :], axis=1)
    return tl.where(target_is_valid, target_logits, float("nan")), blank_logits


@triton.jit
def _target_blank_logits_matmul(
    joint_hidden_ptr,
    rows,
    weight_ptr,
    bias_ptr,
    targets,
    blank_mask,
    blank_id: tl.constexpr,
    hidden_dim: tl.constexpr,
    vocab_size: tl.constexpr,
    PAIR_BLOCK: tl.constexpr,
    HIDDEN_BLOCK: tl.constexpr,
):
    """
    Target and blank logits of the hidden rows for FP32 matmul operands: the logits of the labels of the rows,
    computed as the blocks of logits in the loop over the vocabulary (bias, then the same matmul for each block
    of the hidden dimension, the operands are rounded to TF32 by the matmul). The dot products
    of `_target_blank_logits` are computed from the operands that are not rounded.
    The labels of the columns are the targets of the rows: [rows, hidden] x [hidden, rows] => the target logit
    of a row is on the diagonal. The weight row of the blank is the first column of a block of the minimal size.
    The labels are clamped to the vocabulary, the target logit is NaN for a label outside the vocabulary,
    see `_target_blank_logits`.
    """
    compute_dtype = tl.float32
    BLANK_COLUMNS: tl.constexpr = 16  # minimal block of the matmul; all columns except the first are zeros
    blank_column_offsets = tl.arange(0, BLANK_COLUMNS)
    is_blank_column = blank_column_offsets == 0
    target_is_valid = (targets >= 0) & (targets < vocab_size)
    safe_targets = tl.minimum(tl.maximum(targets, 0), vocab_size - 1)
    target_bias = tl.load(bias_ptr + safe_targets).to(compute_dtype)
    target_logits_block = tl.zeros([PAIR_BLOCK, PAIR_BLOCK], dtype=compute_dtype) + target_bias[None, :]
    blank_logits_block = tl.zeros([PAIR_BLOCK, BLANK_COLUMNS], dtype=compute_dtype) + tl.load(bias_ptr + blank_id).to(
        compute_dtype
    )
    hidden_rows = rows.to(tl.int64) * hidden_dim
    target_weight_rows = safe_targets.to(tl.int64) * hidden_dim
    for hidden_start in tl.range(0, hidden_dim, HIDDEN_BLOCK):
        hidden_offsets = hidden_start + tl.arange(0, HIDDEN_BLOCK)
        hidden_mask = hidden_offsets < hidden_dim
        hidden_chunk = tl.load(
            joint_hidden_ptr + hidden_rows[:, None] + hidden_offsets[None, :],
            mask=blank_mask[:, None] & hidden_mask[None, :],
            other=0.0,
        ).to(compute_dtype)
        # weight rows in the transposed layout: [HIDDEN_BLOCK, labels].
        # NB: pointers and masks of the full shape, Triton < 3.5 does not broadcast them to each other
        target_weight_chunk_t = tl.load(
            weight_ptr + target_weight_rows[None, :] + hidden_offsets[:, None],
            mask=hidden_mask[:, None] & (safe_targets >= 0)[None, :],
            other=0.0,
        ).to(compute_dtype)
        blank_weight_chunk_t = tl.load(
            weight_ptr + blank_id * hidden_dim + hidden_offsets[:, None] + 0 * blank_column_offsets[None, :],
            mask=hidden_mask[:, None] & is_blank_column[None, :],
            other=0.0,
        ).to(compute_dtype)
        target_logits_block += matmul(hidden_chunk, target_weight_chunk_t)
        blank_logits_block += matmul(hidden_chunk, blank_weight_chunk_t)
    row_indices = tl.arange(0, PAIR_BLOCK)
    target_logits = tl.sum(tl.where(row_indices[:, None] == row_indices[None, :], target_logits_block, 0.0), axis=1)
    blank_logits = tl.sum(tl.where(is_blank_column[None, :], blank_logits_block, 0.0), axis=1)
    return tl.where(target_is_valid, target_logits, float("nan")), blank_logits


@triton.jit
def _limit_logprobs(logprobs):
    """Log-probabilities limited by 0. NaN values are preserved (`tl.minimum` can replace NaN with the limit)"""
    return tl.where(logprobs > 0.0, 0.0, logprobs)


@triton.jit
def _paired_grad_logits(
    teacher_logits,
    student_logits,
    teacher_lse,
    student_lse,
    teacher_grad_target,
    teacher_grad_blank,
    student_grad_target,
    student_grad_blank,
    grad_consistency_kl,
    targets,
    row_mask,
    vocab_offsets,
    vocab_size: tl.constexpr,
    blank_id: tl.constexpr,
    SYMMETRICAL: tl.constexpr,
):
    """
    Gradient wrt teacher/student logits of the RNN-T log-probabilities and the consistency loss.
    The consistency gradient treats the other distribution as a constant target in each KL direction:
    student += coef * grad_kl * (p_student - p_teacher); teacher -= the same value when symmetrical (coef = 0.5),
    otherwise teacher gets no consistency gradient (coef = 1).
    Terms are grouped by probabilities with per-row coefficients to keep few [rows, vocab] tensors alive.
    Gradients are zero for invalid rows and padded vocabulary columns without masking the [rows, vocab] outputs:
    probabilities are zero there (+inf log-sum-exp, -inf logits), upstream gradients of invalid rows are zero.
    """
    # A pair with zero RNN-T gradients can still receive a gradient from the consistency loss.
    row_mask = row_mask & (
        (teacher_grad_target != 0)
        | (student_grad_target != 0)
        | (teacher_grad_blank != 0)
        | (student_grad_blank != 0)
        | (grad_consistency_kl != 0)
    )
    logits_mask = row_mask[:, None] & (vocab_offsets < vocab_size)[None, :]
    teacher_logits = tl.where(logits_mask, teacher_logits, -float("inf"))
    student_logits = tl.where(logits_mask, student_logits, -float("inf"))
    teacher_lse = tl.where(row_mask, teacher_lse, float("inf"))
    student_lse = tl.where(row_mask, student_lse, float("inf"))
    consistency_coef = (0.5 if SYMMETRICAL else 1.0) * grad_consistency_kl
    teacher_probabilities = tl.exp(teacher_logits - teacher_lse[:, None])
    student_probabilities = tl.exp(student_logits - student_lse[:, None])
    is_target_col = vocab_offsets[None, :] == targets[:, None]
    is_blank_col = (vocab_offsets == blank_id)[None, :]

    teacher_coef = -(teacher_grad_target + teacher_grad_blank)
    if SYMMETRICAL:
        teacher_coef += consistency_coef
    teacher_grad_logits = teacher_coef[:, None] * teacher_probabilities
    if SYMMETRICAL:
        teacher_grad_logits -= consistency_coef[:, None] * student_probabilities
    teacher_grad_logits += tl.where(is_target_col, teacher_grad_target[:, None], 0.0)
    teacher_grad_logits += tl.where(is_blank_col, teacher_grad_blank[:, None], 0.0)

    student_coef = consistency_coef - (student_grad_target + student_grad_blank)
    student_grad_logits = (
        student_coef[:, None] * student_probabilities - consistency_coef[:, None] * teacher_probabilities
    )
    student_grad_logits += tl.where(is_target_col, student_grad_target[:, None], 0.0)
    student_grad_logits += tl.where(is_blank_col, student_grad_blank[:, None], 0.0)
    return teacher_grad_logits, student_grad_logits
