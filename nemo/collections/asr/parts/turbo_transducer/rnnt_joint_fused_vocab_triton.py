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

from nemo.collections.asr.parts.turbo_transducer.types import FusedVocabBackwardMode
from nemo.collections.asr.parts.turbo_transducer.utils_triton import (
    BF16_ATOMICS_AVAILABLE,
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


# Size of the grad logits buffer used by CHUNKED backward; 128 MiB keeps GEMMs efficient for vocab sizes 1k-8k
CHUNKED_BWD_GRAD_LOGITS_BUFFER_BYTES = 128 * 1024**2
_CHUNKED_BWD_ROWS_MULTIPLE = 256
_CHUNKED_BWD_VOCAB_PADDING = 64  # padded vocab rows keep GEMM operands aligned (e.g., vocab 8193 -> 8256)

# The configs of the kernels are autotuned by timing them on the first batch, and the result is cached on disk.
# A small batch (e.g., a smoke run with 2 utterances) does not load the GPU enough to compare the configs.
# The kernels are autotuned separately for the launches below and above these sizes (`autotune_size_class`,
# a part of the autotune key), so that a small first batch does not select the config for the full-size batches.
_AUTOTUNE_MIN_ROWS = 2**17  # rows of the joint hidden: forward and atomic backward kernels
_AUTOTUNE_MIN_GRAD_LOGITS = 2**24  # elements of the grad logits of a chunk: chunked backward kernel


# Autotune configs: (FLATTENED_BATCH_BLOCK, HIDDEN_BLOCK, VOCAB_BLOCK, num_warps, num_stages).
# The best config is selected by Triton on the first call of a kernel for each combination of (hidden dim, vocab size,
# precision flags, dtypes) by timing each config on the actual batch; with Triton 3.4+ the result is cached on disk
# (the key of the cache includes the GPU architecture). The best tiles depend on the GPU, the vocab size and the
# version of Triton (register allocation of the bundled `ptxas`), so the lists cover different tile shapes; configs
# that do not fit a GPU (shared memory) are skipped by the autotuner.
# Rule for new configs: the tile of logits [FLATTENED_BATCH_BLOCK, VOCAB_BLOCK] is kept in registers, and
# FLATTENED_BATCH_BLOCK * VOCAB_BLOCK / (32 * num_warps) elements per thread must not exceed 128 (255 registers
# per thread on all GPUs). Otherwise, the kernel is 2-50 times slower (measured on RTX A6000).
# The configs with tensor descriptors (`TENSOR_DESCRIPTORS` meta-parameter, see `make_tile_configs`) load / store
# the tiles with TMA. They are benchmarked together with the other configs on the GPUs with compute capability 9.0+.
_BLOCK_NAMES = ["FLATTENED_BATCH_BLOCK", "HIDDEN_BLOCK", "VOCAB_BLOCK"]


def _fwd_autotune_configs():
    tiles = [
        (64, 32, 64, 4, 3),  # small tiles, low register pressure
        (128, 32, 128, 4, 3),
        (128, 64, 128, 8, 3),
        (256, 32, 128, 8, 3),
        # Larger vocab tiles: the joint hidden tile is reloaded for each vocab tile.
        # Best on RTX A6000 (sm_86): 4% faster for vocab 1025, 18% for vocab 16385 than the configs above
        (64, 32, 256, 4, 3),
        (128, 32, 256, 8, 3),
        (64, 64, 128, 4, 3),  # best without tensor descriptors on GB300 (sm_103) for vocab 1025 - 16385
    ]
    tensor_descriptor_tiles = [
        # best on GB300 (sm_103) for vocab 1025 - 16385: 20-25% faster than the best config without the descriptors
        (128, 64, 128, 4, 3),
        (128, 64, 256, 8, 3),
        (64, 64, 128, 4, 3),
    ]
    return make_tile_configs(_BLOCK_NAMES, tiles, tensor_descriptor_tiles)


def _bwd_autotune_configs():
    # Atomic backward: 2 loops over the hidden blocks with the tile of grad logits kept in registers, atomic adds
    tiles = [
        (64, 32, 64, 8, 2),  # small tiles, low register pressure
        (128, 32, 256, 8, 2),
        (128, 32, 256, 8, 1),
        (256, 32, 128, 8, 2),
        (256, 32, 128, 8, 1),
        # best on GB300 (sm_103) for vocab 1025 - 16385: 35% faster than the configs above
        (256, 64, 128, 8, 2),
        (128, 64, 128, 4, 2),
    ]
    return make_tile_configs(_BLOCK_NAMES, tiles)


def _bwd_chunked_grad_logits_autotune_configs():
    # GEMM-like kernel ([FLATTENED_BATCH_BLOCK, hidden] x [hidden, VOCAB_BLOCK] + epilogue), atomics only for grad bias
    tiles = [
        (128, 32, 128, 4, 4),  # best on RTX A6000 (sm_86) for vocab 1025 - 16385
        (128, 64, 128, 4, 3),
        (128, 64, 128, 8, 3),
        (128, 32, 256, 8, 3),
        (128, 64, 256, 8, 3),
        (256, 32, 128, 8, 3),
        (256, 64, 128, 8, 3),
        (64, 64, 128, 4, 4),
        (128, 64, 64, 4, 4),
        (64, 32, 256, 4, 4),
        (64, 64, 128, 4, 3),  # best without tensor descriptors on GB300 (sm_103) for vocab 16385
    ]
    tensor_descriptor_tiles = [
        (64, 64, 128, 4, 3),  # best on GB300 (sm_103) for vocab 16385
        (128, 64, 128, 4, 3),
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
        "TENSOR_DESCRIPTORS_ALLOWED",
        "autotune_size_class",
    ],
)
# In all kernels, shape-dependent integer arguments are not specialized to avoid recompilation
# for each new batch shape (Triton specializes integers equal to 1 and divisible by 16 by default).
# `autotune_size_class` is not used by the kernels: it is only a part of the autotune key, see `_AUTOTUNE_MIN_ROWS`.
@triton.jit(do_not_specialize=["flattened_batch_size", "autotune_size_class"])
def _rnnt_joint_fused_vocab_fwd_triton_kernel(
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
        for hidden_start in tl.range(0, hidden_dim, HIDDEN_BLOCK):
            if USE_TENSOR_DESCRIPTORS:
                hidden_chunk = joint_hidden_descriptor.load([flattened_batch_start, hidden_start]).to(matmul_dtype)
                weight_chunk_t = weight_descriptor.load([vocab_start, hidden_start]).T.to(matmul_dtype)
            else:
                # hidden chunk: do not cache
                hidden_chunk = load_rows_block(
                    joint_hidden_ptr,
                    hidden_rows,
                    flattened_batch_valid_mask,
                    hidden_start,
                    hidden_dim,
                    HIDDEN_BLOCK,
                    CACHE_VOLATILE=True,
                ).to(matmul_dtype)
                weight_chunk_t = load_rows_block(
                    weight_ptr, weight_rows, vocab_mask, hidden_start, hidden_dim, HIDDEN_BLOCK
                ).T.to(matmul_dtype)

            block_logits += matmul(hidden_chunk, weight_chunk_t, USE_HIGH_PRECISION=USE_HIGH_PRECISION_MM).to(
                compute_dtype
            )

        block_logits += bias_chunk[None, :]
        # Mask invalid vocab positions
        block_logits = tl.where(vocab_mask[None, :], block_logits, -float("inf"))

        # Online log-sum-exp
        new_peak = tl.maximum(peak, tl.max(block_logits, axis=-1))
        exp_sum = exp_sum * tl.exp(peak - new_peak) + tl.sum(tl.exp(block_logits - new_peak[:, None]), axis=-1)
        peak = new_peak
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
    configs=_bwd_autotune_configs(),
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
def _rnnt_joint_fused_vocab_bwd_triton_kernel(
    joint_hidden_ptr,
    targets_ptr,
    grad_row_to_unpruned_row_ptr,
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
    Each packed row indexes its joint hidden state and gradient directly unless pruning is enabled.
    When supplied, grad_row_to_unpruned_row_ptr maps each packed gradient row to the hidden row to read.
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

    # start of the last hidden block: the loops for the gradients iterate over hidden blocks in reverse order
    LAST_HIDDEN_START: tl.constexpr = (tl.cdiv(hidden_dim, HIDDEN_BLOCK) - 1) * HIDDEN_BLOCK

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
    grad_rows = block_offsets_int64(flattened_batch_start, FLATTENED_BATCH_BLOCK)
    flattened_batch_flat_indices = grad_rows
    if grad_row_to_unpruned_row_ptr is not None:
        flattened_batch_flat_indices = tl.load(
            grad_row_to_unpruned_row_ptr + flattened_batch_offsets, mask=flattened_batch_mask, other=0
        )
    logits_block = tl.zeros([FLATTENED_BATCH_BLOCK, VOCAB_BLOCK], dtype=compute_dtype)

    # Inner loop 1: recompute logits
    for hidden_start in tl.range(0, hidden_dim, HIDDEN_BLOCK):
        # hidden_chunk: [FLATTENED_BATCH_BLOCK, HIDDEN_BLOCK]
        hidden_chunk = load_rows_block(
            joint_hidden_ptr, flattened_batch_flat_indices, flattened_batch_mask, hidden_start, hidden_dim, HIDDEN_BLOCK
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
    grad_bias_acc = tl.sum(grad_logits_block, axis=0)

    # Inner loop 2: compute grad_hidden and grad_weight in reverse iteration for cache reuse
    grad_logits_matmul = grad_logits_block.to(matmul_dtype)
    for r_hidden_idx in tl.range(0, hidden_dim, HIDDEN_BLOCK):
        hidden_start = LAST_HIDDEN_START - r_hidden_idx
        hidden_offsets = hidden_start + tl.arange(0, HIDDEN_BLOCK)
        hidden_mask = hidden_offsets < hidden_dim

        weight_chunk = load_rows_block(weight_ptr, weight_rows, vocab_mask, hidden_start, hidden_dim, HIDDEN_BLOCK).to(
            matmul_dtype
        )

        grad_hidden_delta = matmul(grad_logits_matmul, weight_chunk, USE_HIGH_PRECISION=USE_HIGH_PRECISION_MM).to(
            grad_joint_hidden_out_ptr.dtype.element_ty
        )

        # need atomic: different vocab parts write to the same place
        tl.atomic_add(
            grad_joint_hidden_out_ptr + grad_rows[:, None] * hidden_dim + hidden_offsets[None, :],
            grad_hidden_delta,
            mask=flattened_batch_mask[:, None] & hidden_mask[None, :],
            sem="relaxed",  # no need to guarantee order of adding - no read inside kernel
        )

    for r_hidden_idx in tl.range(0, hidden_dim, HIDDEN_BLOCK):
        hidden_start = LAST_HIDDEN_START - r_hidden_idx
        hidden_offsets = hidden_start + tl.arange(0, HIDDEN_BLOCK)
        hidden_mask = hidden_offsets < hidden_dim

        joint_hidden_chunk_t = load_rows_block(
            joint_hidden_ptr, flattened_batch_flat_indices, flattened_batch_mask, hidden_start, hidden_dim, HIDDEN_BLOCK
        ).T.to(matmul_dtype)

        grad_weight_delta = matmul(
            joint_hidden_chunk_t, grad_logits_matmul, USE_HIGH_PRECISION=USE_HIGH_PRECISION_MM
        ).T.to(grad_weight_out_ptr.dtype.element_ty)

        # need atomic: different batch parts write to the same place
        tl.atomic_add(
            grad_weight_out_ptr + vocab_offsets[:, None] * hidden_dim + hidden_offsets[None, :],
            grad_weight_delta,
            mask=vocab_mask[:, None] & hidden_mask[None, :],
            sem="relaxed",  # no need to guarantee order of adding - no read inside kernel
        )

    # Atomic add into global grads; different batch parts write to the same place
    tl.atomic_add(
        grad_bias_out_ptr + vocab_offsets,
        grad_bias_acc,
        mask=vocab_mask,
        sem="relaxed",  # no need to guarantee order of adding - no read inside kernel
    )


@autotune(
    configs=_bwd_chunked_grad_logits_autotune_configs(),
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
def _rnnt_joint_fused_vocab_bwd_grad_logits_triton_kernel(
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
    weight_rows = block_offsets_int64(vocab_start, VOCAB_BLOCK)

    hidden_rows = block_offsets_int64(hidden_row_start, FLATTENED_BATCH_BLOCK)
    if USE_TENSOR_DESCRIPTORS:
        # the loads and the store are bounded by the shapes of the descriptors, as with the explicit masks:
        # the rows of the joint hidden end with the chunk, the vocabulary of the grad logits is padded
        joint_hidden_descriptor = make_tensor_descriptor(
            joint_hidden_ptr,
            shape=[chunk_size, hidden_dim],
            strides=[hidden_dim, 1],
            block_shape=[FLATTENED_BATCH_BLOCK, HIDDEN_BLOCK],
        )
        weight_descriptor = make_tensor_descriptor(
            weight_ptr,
            shape=[vocab_size, hidden_dim],
            strides=[hidden_dim, 1],
            block_shape=[VOCAB_BLOCK, HIDDEN_BLOCK],
        )
        grad_logits_descriptor = make_tensor_descriptor(
            grad_logits_out_ptr,
            shape=[chunk_size, padded_vocab_size],
            strides=[padded_vocab_size, 1],
            block_shape=[FLATTENED_BATCH_BLOCK, VOCAB_BLOCK],
        )

    logits_block = tl.zeros([FLATTENED_BATCH_BLOCK, VOCAB_BLOCK], dtype=compute_dtype)
    for hidden_start in tl.range(0, hidden_dim, HIDDEN_BLOCK):
        if USE_TENSOR_DESCRIPTORS:
            hidden_chunk = joint_hidden_descriptor.load([hidden_row_start, hidden_start]).to(matmul_dtype)
            weight_chunk_t = weight_descriptor.load([vocab_start, hidden_start]).T.to(matmul_dtype)
        else:
            hidden_chunk = load_rows_block(
                joint_hidden_ptr, hidden_rows, chunk_mask, hidden_start, hidden_dim, HIDDEN_BLOCK
            ).to(matmul_dtype)
            weight_chunk_t = load_rows_block(
                weight_ptr, weight_rows, vocab_mask, hidden_start, hidden_dim, HIDDEN_BLOCK, TRANSPOSED=True
            ).to(matmul_dtype)
        logits_block += matmul(hidden_chunk, weight_chunk_t, USE_HIGH_PRECISION=USE_HIGH_PRECISION_MM).to(
            compute_dtype
        )

    bias_chunk = tl.load(bias_ptr + vocab_offsets, mask=vocab_mask, other=0.0).to(compute_dtype)
    logits_block += bias_chunk[None, :]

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


class _RnntJointFusedVocabTritonFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        joint_hidden: torch.Tensor,
        targets: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        blank_id: int,
        use_high_precision_mm: bool = False,
        input_grad_full_precision: bool = False,
        weight_grad_full_precision: bool = False,
        backward_mode: FusedVocabBackwardMode = FusedVocabBackwardMode.CHUNKED,
        mm_full_precision: bool = False,
        backward_lattice=None,
        grad_bound=None,
    ):

        joint_hidden = joint_hidden.contiguous()
        targets = targets.contiguous()
        weight = weight.contiguous()
        bias = bias.contiguous()
        # Cast once, rather than reloading and converting FP32 master weights in every vocabulary tile.
        # Keep the original parameter for its version check and FP32 gradient storage.
        matmul_weight = (
            weight.to(torch.bfloat16)
            if joint_hidden.dtype == torch.bfloat16 and not mm_full_precision and not use_high_precision_mm
            else weight
        )

        target_logprobs = joint_hidden.new_zeros(joint_hidden.shape[0], dtype=torch.float32)
        blank_logprobs = torch.empty_like(target_logprobs)
        log_sum = target_logprobs.new_empty((2, len(targets)))
        hidden_dim = joint_hidden.shape[-1]
        flattened_batch_size = joint_hidden.shape[0]

        fwd_grid = lambda META: (triton.cdiv(flattened_batch_size, META["FLATTENED_BATCH_BLOCK"]),)

        launch_kernel_on_device(
            _rnnt_joint_fused_vocab_fwd_triton_kernel,
            fwd_grid,
            joint_hidden,
            joint_hidden_ptr=joint_hidden,
            targets_ptr=targets,
            weight_ptr=matmul_weight,
            bias_ptr=bias,
            target_logprobs_out_ptr=target_logprobs,
            blank_logprobs_out_ptr=blank_logprobs,
            peak_out_ptr=log_sum[0],
            log_sum_exp_out_ptr=log_sum[1],
            flattened_batch_size=flattened_batch_size,
            autotune_size_class=_autotune_size_class(flattened_batch_size),
            hidden_dim=hidden_dim,
            vocab_size=matmul_weight.shape[0],
            blank_id=blank_id,
            USE_HIGH_PRECISION_MM=use_high_precision_mm,
            MM_FULL_PRECISION=mm_full_precision,
            TENSOR_DESCRIPTORS_ALLOWED=can_use_tensor_descriptors(joint_hidden, matmul_weight),
        )

        ctx.save_for_backward(joint_hidden, weight, bias, targets, log_sum, matmul_weight)
        ctx.grad_bound = grad_bound
        ctx.backward_lattice = backward_lattice
        ctx.blank_id = blank_id
        ctx.use_high_precision_mm = use_high_precision_mm
        ctx.mm_full_precision = mm_full_precision
        ctx.input_grad_full_precision = input_grad_full_precision
        ctx.weight_grad_full_precision = weight_grad_full_precision
        ctx.backward_mode = backward_mode
        return target_logprobs, blank_logprobs

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_target_scores, grad_blank_scores):
        (joint_hidden, weight, bias, targets, log_sum, matmul_weight) = ctx.saved_tensors
        blank_id = ctx.blank_id
        use_high_precision_mm = ctx.use_high_precision_mm
        mm_full_precision = ctx.mm_full_precision
        input_grad_full_precision = ctx.input_grad_full_precision
        if input_grad_full_precision is None:
            input_grad_full_precision = use_high_precision_mm
        weight_grad_full_precision = ctx.weight_grad_full_precision
        if weight_grad_full_precision is None:
            weight_grad_full_precision = use_high_precision_mm

        grad_target_scores = grad_target_scores.contiguous()
        grad_blank_scores = grad_blank_scores.contiguous()
        grad_bound = ctx.grad_bound
        grad_row_to_unpruned_row = None
        if ctx.backward_lattice is not None:
            grad_row_to_unpruned_row = ctx.backward_lattice.selected_rows(grad_target_scores, grad_blank_scores, False)
            targets = targets.index_select(0, grad_row_to_unpruned_row)
            grad_target_scores = grad_target_scores.index_select(0, grad_row_to_unpruned_row)
            grad_blank_scores = grad_blank_scores.index_select(0, grad_row_to_unpruned_row)
            log_sum = log_sum.index_select(1, grad_row_to_unpruned_row)
            if grad_bound is not None:
                grad_bound = grad_bound.index_select(0, grad_row_to_unpruned_row)
        if ctx.backward_mode == FusedVocabBackwardMode.CHUNKED:
            grad_joint_hidden, grad_weight, grad_bias = _rnnt_joint_fused_vocab_bwd_chunked(
                joint_hidden=joint_hidden,
                targets=targets,
                weight=weight,
                bias=bias,
                log_sum=log_sum,
                grad_target_scores=grad_target_scores,
                grad_blank_scores=grad_blank_scores,
                blank_id=blank_id,
                use_high_precision_mm=use_high_precision_mm,
                mm_full_precision=mm_full_precision,
                matmul_weight=matmul_weight,
                grad_row_to_unpruned_row=grad_row_to_unpruned_row,
                grad_bound=grad_bound,
            )
            grad_joint_hidden = _hidden_gradient(grad_joint_hidden, grad_row_to_unpruned_row, joint_hidden.shape)
            return (grad_joint_hidden, None, grad_weight, grad_bias) + (None,) * 8

        flattened_batch_size, hidden_dim = len(targets), joint_hidden.shape[1]
        vocab_size = weight.shape[0]
        device = joint_hidden.device

        grad_joint_hidden = torch.zeros(
            (flattened_batch_size, hidden_dim),
            dtype=torch.float32 if input_grad_full_precision else joint_hidden.dtype,
            device=device,
        )

        grad_weight = torch.zeros(
            [vocab_size, hidden_dim],
            dtype=torch.float32 if weight_grad_full_precision else weight.dtype,
            device=device,
        )
        grad_bias = torch.zeros(
            [vocab_size], dtype=torch.float32 if weight_grad_full_precision else bias.dtype, device=device
        )

        _check_atomic_accumulators(grad_joint_hidden, grad_weight, grad_bias)

        bwd_grid = lambda META: (
            triton.cdiv(flattened_batch_size, META["FLATTENED_BATCH_BLOCK"]),
            triton.cdiv(vocab_size, META["VOCAB_BLOCK"]),
        )

        with cuda_device_guard(joint_hidden):
            _rnnt_joint_fused_vocab_bwd_triton_kernel[bwd_grid](
                joint_hidden_ptr=joint_hidden,
                targets_ptr=targets,
                grad_row_to_unpruned_row_ptr=grad_row_to_unpruned_row,
                weight_ptr=matmul_weight,
                bias_ptr=bias,
                log_sum_exp_ptr=log_sum[1],
                peak_ptr=log_sum[0],
                grad_bound_ptr=grad_bound,
                grad_target_scores_ptr=grad_target_scores,
                grad_blank_scores_ptr=grad_blank_scores,
                grad_joint_hidden_out_ptr=grad_joint_hidden,
                grad_weight_out_ptr=grad_weight,
                grad_bias_out_ptr=grad_bias,
                flattened_batch_size=flattened_batch_size,
                autotune_size_class=_autotune_size_class(flattened_batch_size),
                hidden_dim=hidden_dim,
                vocab_size=vocab_size,
                blank_id=blank_id,
                USE_HIGH_PRECISION_MM=use_high_precision_mm,
                MM_FULL_PRECISION=mm_full_precision,
            )

        # convert grad to desired dtype
        grad_weight = grad_weight.to(weight.dtype)
        grad_bias = grad_bias.to(bias.dtype)
        grad_joint_hidden = grad_joint_hidden.to(joint_hidden.dtype)

        grad_joint_hidden = _hidden_gradient(grad_joint_hidden, grad_row_to_unpruned_row, joint_hidden.shape)
        return (grad_joint_hidden, None, grad_weight, grad_bias) + (None,) * 8


def _hidden_gradient(values, grad_row_to_unpruned_row, shape):
    if grad_row_to_unpruned_row is None:
        return values
    # Packed pruning windows enumerate unique rows in ascending order.
    return torch.sparse_coo_tensor(
        grad_row_to_unpruned_row.unsqueeze(0),
        values,
        shape,
        is_coalesced=True,
        check_invariants=torch.sparse.check_sparse_tensor_invariants.is_enabled(),
    )


def _check_joint_inputs(
    joint_hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    blank_id: int,
):
    """
    Check the dtypes and the shapes of the inputs of the fused Joint. The kernels index all tensors by the shape
    of the joint hidden, so inconsistent shapes would silently read wrong data.
    The values (lengths, labels) are not checked to avoid host-device synchronization.
    """
    if joint_hidden.dim() != 2:
        raise ValueError(f"Expected packed joint hidden [N, H], got {list(joint_hidden.shape)}")
    if joint_hidden.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError(
            f"Joint hidden must be float32, bfloat16 or float16, got {joint_hidden.dtype} "
            "(log-probabilities and gradients are computed in float32)"
        )
    num_rows, hidden_dim = joint_hidden.shape
    if weight.dim() != 2 or weight.shape[1] != hidden_dim or tuple(bias.shape) != (weight.shape[0],):
        raise ValueError(
            f"Expected weight [vocab_size, {hidden_dim}] and bias [vocab_size] for joint hidden "
            f"{list(joint_hidden.shape)}, got weight {list(weight.shape)}, bias {list(bias.shape)}"
        )
    if not 0 <= blank_id < weight.shape[0]:
        raise ValueError(f"Blank id {blank_id} is outside the vocabulary of size {weight.shape[0]}")
    if targets.shape != (num_rows,) or targets.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected one integer target ID per packed joint row")


def _autotune_size_class(num_rows: int) -> int:
    """Class of the number of rows of the joint hidden for the autotune key, see `_AUTOTUNE_MIN_ROWS`"""
    return int(num_rows >= _AUTOTUNE_MIN_ROWS)


def _check_atomic_accumulators(*accumulators: torch.Tensor):
    """Atomic backward accumulates the gradients with `tl.atomic_add`: BF16 accumulators require Triton 3.4+"""
    if not BF16_ATOMICS_AVAILABLE and any(accumulator.dtype == torch.bfloat16 for accumulator in accumulators):
        raise RuntimeError(
            "Atomic backward of the fused Joint with BF16 gradients requires Triton 3.4+ (BF16 atomics), "
            f"found Triton {triton.__version__}. Update Triton or use the chunked backward (`backward_mode='chunked'`)."
        )


def _rnnt_joint_fused_vocab_bwd_chunked(
    joint_hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    log_sum: torch.Tensor,
    grad_target_scores: torch.Tensor,
    grad_blank_scores: torch.Tensor,
    blank_id: int,
    use_high_precision_mm: bool,
    mm_full_precision: bool,
    matmul_weight: torch.Tensor,
    *,
    grad_row_to_unpruned_row=None,
    grad_bound=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Backward by row chunks of the flattened batch: Triton kernel recomputes logits and writes grad logits
    [chunk_size, padded_vocab_size] to a bounded buffer, then GEMMs compute grad joint hidden for the chunk
    and accumulate grad weight in full precision. No atomics except for grad bias.
    With backward pruning, each chunk gathers its selected hidden rows and writes their gradients in the same order.
    Hidden rows outside the windows receive zero gradient.
    """
    flattened_batch_size, hidden_dim = len(targets), joint_hidden.shape[1]
    vocab_size = weight.shape[0]
    device = joint_hidden.device

    use_low_precision_mm = joint_hidden.dtype == torch.bfloat16 and not mm_full_precision and not use_high_precision_mm
    grad_logits_dtype = torch.bfloat16 if use_low_precision_mm else torch.float32
    padded_vocab_size = triton.cdiv(vocab_size, _CHUNKED_BWD_VOCAB_PADDING) * _CHUNKED_BWD_VOCAB_PADDING
    chunk_rows = CHUNKED_BWD_GRAD_LOGITS_BUFFER_BYTES // (padded_vocab_size * grad_logits_dtype.itemsize)
    chunk_rows = max(chunk_rows // _CHUNKED_BWD_ROWS_MULTIPLE, 1) * _CHUNKED_BWD_ROWS_MULTIPLE
    chunk_rows = max(min(chunk_rows, flattened_batch_size), 1)
    # NB: the size class of the first (largest) chunk is used for all chunks. Autotuning resets the bias gradient
    # accumulated by the kernel (`reset_to_zero`), so it must be possible only for the first chunk:
    # all chunks must have the same autotune key
    autotune_size_class = int(chunk_rows * padded_vocab_size >= _AUTOTUNE_MIN_GRAD_LOGITS)

    # zero rows for padded vocab: grad logits there are zeros, padding only keeps GEMM operands aligned
    weight_padded = torch.zeros([padded_vocab_size, hidden_dim], dtype=grad_logits_dtype, device=device)
    weight_padded[:vocab_size] = matmul_weight
    grad_logits_buffer = torch.empty([chunk_rows, padded_vocab_size], dtype=grad_logits_dtype, device=device)

    # each element of grad joint hidden is computed by a single GEMM => store directly in the output dtype
    grad_joint_hidden = joint_hidden.new_empty((flattened_batch_size, hidden_dim))
    grad_weight_padded = torch.zeros([padded_vocab_size, hidden_dim], dtype=torch.float32, device=device)
    grad_bias = torch.zeros([vocab_size], dtype=torch.float32, device=device)

    # all chunks must have the same autotune key: the buffers of the chunks are views with the same alignment
    tensor_descriptors_allowed = can_use_tensor_descriptors(joint_hidden, matmul_weight, grad_logits_buffer)

    # GEMMs use the dtypes selected above also if backward is called inside autocast
    with cuda_device_guard(joint_hidden), torch.autocast(joint_hidden.device.type, enabled=False):
        for chunk_start in range(0, flattened_batch_size, chunk_rows):
            chunk_size = min(chunk_rows, flattened_batch_size - chunk_start)
            stop = chunk_start + chunk_size
            joint_hidden_chunk = (
                joint_hidden[chunk_start:stop]
                if grad_row_to_unpruned_row is None
                else joint_hidden.index_select(0, grad_row_to_unpruned_row[chunk_start:stop])
            ).to(grad_logits_dtype)
            grid = lambda META: (
                triton.cdiv(chunk_size, META["FLATTENED_BATCH_BLOCK"])
                * triton.cdiv(padded_vocab_size, META["VOCAB_BLOCK"]),
            )
            launch_kernel_on_device(
                _rnnt_joint_fused_vocab_bwd_grad_logits_triton_kernel,
                grid,
                joint_hidden,
                joint_hidden_ptr=joint_hidden_chunk,
                targets_ptr=targets,
                weight_ptr=matmul_weight,
                bias_ptr=bias,
                log_sum_exp_ptr=log_sum[1],
                peak_ptr=log_sum[0],
                grad_bound_ptr=grad_bound,
                grad_target_scores_ptr=grad_target_scores,
                grad_blank_scores_ptr=grad_blank_scores,
                grad_logits_out_ptr=grad_logits_buffer,
                grad_bias_out_ptr=grad_bias,
                chunk_start=chunk_start,
                chunk_size=chunk_size,
                autotune_size_class=autotune_size_class,
                hidden_dim=hidden_dim,
                vocab_size=vocab_size,
                padded_vocab_size=padded_vocab_size,
                blank_id=blank_id,
                USE_HIGH_PRECISION_MM=use_high_precision_mm,
                MM_FULL_PRECISION=mm_full_precision,
                TENSOR_DESCRIPTORS_ALLOWED=tensor_descriptors_allowed,
            )
            grad_logits_chunk = grad_logits_buffer[:chunk_size]
            grad_joint_hidden_chunk = grad_joint_hidden[chunk_start : chunk_start + chunk_size]
            if grad_joint_hidden_chunk.dtype == grad_logits_dtype:
                torch.mm(grad_logits_chunk, weight_padded, out=grad_joint_hidden_chunk)
            else:
                grad_joint_hidden_chunk.copy_(torch.mm(grad_logits_chunk, weight_padded))
            _addmm_full_precision_(grad_weight_padded, grad_logits_chunk.T, joint_hidden_chunk)

    grad_weight = grad_weight_padded[:vocab_size].to(weight.dtype)
    grad_bias = grad_bias.to(bias.dtype)
    return grad_joint_hidden, grad_weight, grad_bias


def _addmm_full_precision_(accumulator: torch.Tensor, mat1: torch.Tensor, mat2: torch.Tensor):
    """accumulator += mat1 @ mat2, accumulator can be in higher precision than mat1, mat2 (no rounding of the sum)"""
    if mat1.dtype == accumulator.dtype:
        accumulator.addmm_(mat1, mat2)
        return
    try:
        # bf16 operands, fp32 output: GEMM epilogue adds to the fp32 accumulator directly
        torch.addmm(accumulator, mat1, mat2, out_dtype=accumulator.dtype, out=accumulator)
    except TypeError:
        # older torch without out_dtype: one bf16 rounding per chunk result, chunks are still summed in fp32
        accumulator += torch.mm(mat1, mat2)


def _select_pruning_starts(
    grad_target, grad_blank, src_lengths, tgt_lengths, range_size, paired=False, packed_layout=None
):
    """
    Select the start of the target window for each frame, maximizing abs(target grad) + abs(blank grad) in the window.
    With `paired`, the batch is a double batch [teacher; student] with identical lengths in both halves:
    one window is selected per teacher/student frame pair from their summed importance, output is [B // 2, T].
    """
    batch_size, max_src_len, max_tgt_len_plus_1 = grad_blank.shape if packed_layout is None else packed_layout.shape
    num_frames = (batch_size // 2 if paired else batch_size) * max_src_len
    starts = torch.empty([num_frames // max_src_len, max_src_len], dtype=torch.int32, device=grad_blank.device)
    with cuda_device_guard(grad_blank):
        _select_pruning_starts_kernel[(num_frames,)](
            grad_target,
            grad_blank,
            src_lengths,
            tgt_lengths,
            starts,
            max_src_len,
            max_tgt_len_plus_1,
            num_frames,
            range_size,
            BLOCK_SIZE=triton.next_power_of_2(max_tgt_len_plus_1),
            PAIRED=paired,
            offsets_ptr=None if packed_layout is None else packed_layout.offsets,
        )
    return starts


@triton.jit(do_not_specialize=["max_src_len", "max_tgt_len_plus_1", "paired_frame_offset"])
def _select_pruning_starts_kernel(
    grad_target_ptr,
    grad_blank_ptr,
    src_lengths_ptr,
    tgt_lengths_ptr,
    starts_out_ptr,
    max_src_len,
    max_tgt_len_plus_1,
    paired_frame_offset,
    range_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    PAIRED: tl.constexpr = False,
    offsets_ptr=None,
):
    frame_index = tl.program_id(0)
    batch_index = frame_index // max_src_len
    src_index = frame_index % max_src_len
    src_length = tl.load(src_lengths_ptr + batch_index)
    tgt_length = tl.load(tgt_lengths_ptr + batch_index)
    tgt_offsets = tl.arange(0, BLOCK_SIZE)
    row_mask = (src_index < src_length) & (tgt_offsets < max_tgt_len_plus_1)
    row = frame_index.to(tl.int64) * max_tgt_len_plus_1
    if offsets_ptr is not None:
        row = tl.load(offsets_ptr + batch_index) + src_index.to(tl.int64) * (tgt_length + 1)
    grad_target = tl.load(
        grad_target_ptr + row + tgt_offsets,
        mask=row_mask & (tgt_offsets < tgt_length),
        other=0.0,
    )
    grad_blank = tl.load(
        grad_blank_ptr + row + tgt_offsets,
        mask=row_mask & (tgt_offsets <= tgt_length),
        other=0.0,
    )
    importance = tl.abs(grad_target) + tl.abs(grad_blank)
    if PAIRED:
        # student frame of the pair: same lengths, offset by the half of the double batch
        pair_base = tl.cast(paired_frame_offset, tl.int64) * max_tgt_len_plus_1
        if offsets_ptr is not None:
            pair_base = tl.load(offsets_ptr + paired_frame_offset // max_src_len)
        paired_offsets = pair_base + row + tgt_offsets
        paired_grad_target = tl.load(
            grad_target_ptr + paired_offsets, mask=row_mask & (tgt_offsets < tgt_length), other=0.0
        )
        paired_grad_blank = tl.load(
            grad_blank_ptr + paired_offsets, mask=row_mask & (tgt_offsets <= tgt_length), other=0.0
        )
        importance += tl.abs(paired_grad_target) + tl.abs(paired_grad_blank)
    prefix = tl.cumsum(importance)
    end_indices = tl.minimum(tgt_offsets + range_size - 1, BLOCK_SIZE - 1)
    before_indices = tl.maximum(tgt_offsets - 1, 0)
    window_importance = tl.gather(prefix, end_indices, 0) - tl.where(
        tgt_offsets > 0, tl.gather(prefix, before_indices, 0), 0.0
    )
    candidate_mask = tgt_offsets <= tl.maximum(tgt_length + 1 - range_size, 0)
    window_importance = tl.where(candidate_mask, window_importance, float('-inf'))
    # argmax breaks ties toward the first window, including zero-gradient and padded frames.
    start = tl.argmax(window_importance, axis=0, tie_break_left=True)
    # non-finite gradients (e.g., NaN loss): argmax can return a window that is not a candidate
    start = tl.minimum(start, tl.maximum(tgt_length + 1 - range_size, 0))
    tl.store(starts_out_ptr + frame_index, start.to(tl.int32))


@triton.jit
def _load_row_labels(row_offsets, row_mask, targets_ptr):
    targets = tl.load(targets_ptr + row_offsets, mask=row_mask, other=-1)
    return targets != -1, targets


@triton.jit
def _load_lattice_row_grads(
    lattice_offsets,
    output_blank_mask,
    output_target_mask,
    log_sum_exp_ptr,
    grad_target_scores_ptr,
    grad_blank_scores_ptr,
    compute_dtype: tl.constexpr,
):
    """Load log-sum-exp (saved in forward) and upstream target/blank gradients for lattice rows"""
    lse = tl.load(log_sum_exp_ptr + lattice_offsets, mask=output_blank_mask, other=0.0).to(compute_dtype)
    grad_target = tl.load(grad_target_scores_ptr + lattice_offsets, mask=output_target_mask, other=0.0)
    grad_blank = tl.load(grad_blank_scores_ptr + lattice_offsets, mask=output_blank_mask, other=0.0)
    return lse, grad_target.to(compute_dtype), grad_blank.to(compute_dtype)


@triton.jit
def _rnnt_grad_logits(probabilities, grad_target, grad_blank, targets, vocab_offsets, blank_id: tl.constexpr):
    """
    Each log-probability contributes its upstream gradient times (one-hot label minus softmax).
    Sum the target and blank contributions for this block of vocabulary columns.
    """
    return (
        -((grad_target + grad_blank)[:, None] * probabilities)
        + tl.where((vocab_offsets == blank_id)[None, :], grad_blank[:, None], 0.0)
        + tl.where(vocab_offsets[None, :] == targets[:, None], grad_target[:, None], 0.0)
    )
