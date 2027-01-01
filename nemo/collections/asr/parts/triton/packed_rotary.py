# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused rotary embeddings for packed BF16 query and key tensors."""

import torch
import triton
import triton.language as tl


def apply_packed_rotary(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate contiguous query and key heads without gathering position tables."""
    torch._assert_async(((positions >= 0) & (positions < cos.shape[0])).all(), "Rotary position is out of bounds.")
    q_out, k_out = torch.empty_like(q), torch.empty_like(k)
    head_dim = q.shape[-1]
    row_width = q.shape[1] * head_dim
    with torch.cuda.device(q.device):
        _packed_rotary[(q.shape[0],)](
            q,
            k,
            cos,
            sin,
            positions,
            q_out,
            k_out,
            cos.shape[0],
            head_dim,
            row_width,
            triton.next_power_of_2(row_width),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return q_out, k_out


@triton.jit
def _packed_rotary(
    q,
    k,
    cos,
    sin,
    positions,
    q_out,
    k_out,
    table_size,
    HEAD_DIM: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    column = tl.arange(0, BLOCK)
    lane = column % HEAD_DIM
    first_half = lane < HEAD_DIM // 2
    peer = column + tl.where(first_half, HEAD_DIM // 2, -(HEAD_DIM // 2))
    position = tl.load(positions + row).to(tl.int64)
    valid = column < ROW_WIDTH
    table_valid = valid & (position >= 0) & (position < table_size)
    c = tl.load(cos + position * HEAD_DIM + lane, table_valid, other=0).to(tl.bfloat16).to(tl.float32)
    s = tl.load(sin + position * HEAD_DIM + lane, table_valid, other=0).to(tl.bfloat16).to(tl.float32)
    offset = row * ROW_WIDTH + column
    peer_offset = row * ROW_WIDTH + peer
    tl.store(q_out + offset, _rotate(q, offset, peer_offset, first_half, c, s, valid), valid)
    tl.store(k_out + offset, _rotate(k, offset, peer_offset, first_half, c, s, valid), valid)


@triton.jit
def _rotate(x, offset, peer_offset, first_half, cos, sin, valid):
    value = tl.load(x + offset, valid, other=0).to(tl.float32)
    peer = tl.load(x + peer_offset, valid, other=0).to(tl.float32)
    peer = tl.where(first_half, -peer, peer)
    # Eager BF16 rounds each product before adding them.
    unrotated = (value * cos).to(tl.bfloat16).to(tl.float32)
    rotated = (peer * sin).to(tl.bfloat16).to(tl.float32)
    return unrotated + rotated
