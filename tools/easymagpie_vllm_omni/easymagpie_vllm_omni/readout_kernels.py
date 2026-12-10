# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Passive grouped-query attention for the alignment branch, never the TTS output.

Keep the denominator over ALL causal physical positions. The two kernels avoid
expanding grouped keys, allocating per-head causal masks, and synchronizing on
GPU validation predicates. FP32 products/reductions also cover BF16 backbones.
"""
from __future__ import annotations

import torch


def grouped_attention(query, key, *, start_position):
    """Return [heads, rows, physical keys] for Q[R,H,D], K[K,KV,D]."""
    rows, heads, dim = query.shape
    keys, kv_heads, key_dim = key.shape
    tensor_position = isinstance(start_position, torch.Tensor)
    if (
        dim != key_dim
        or heads % kv_heads
        or (not tensor_position and (start_position < 0 or start_position + rows > keys))
    ):
        raise ValueError('Invalid grouped-query attention shapes/physical positions')
    if not query.is_cuda:
        q = query.permute(1, 0, 2).float()
        k = key.permute(1, 0, 2).float().repeat_interleave(heads // kv_heads, 0)
        logits = (q @ k.transpose(-1, -2)) * dim**-0.5
        visible = torch.arange(keys)[None, :] <= (torch.arange(rows) + start_position)[:, None]
        return logits.masked_fill(~visible, -torch.inf).softmax(-1)
    import triton

    logits = torch.empty((heads, rows, keys), device=query.device, dtype=torch.float32)
    output = torch.empty_like(logits)
    _qk_scores[(triton.cdiv(keys, 64), rows, heads)](
        query,
        key,
        logits,
        *query.stride(),
        *key.stride(),
        keys,
        rows,
        heads // kv_heads,
        start_position,
        dim**-0.5,
        D=dim,
        BD=triton.next_power_of_2(dim),
        BK=64,
        TENSOR_POSITION=tensor_position,
    )
    _causal_softmax[(heads * rows,)](logits, output, keys, rows, start_position, B=triton.next_power_of_2(keys))
    return output


try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:

    @triton.jit(do_not_specialize=['NK', 'NR', 'START'])
    def _qk_scores(
        Q,
        K,
        O,
        QR: tl.constexpr,
        QH: tl.constexpr,
        QD: tl.constexpr,
        KK: tl.constexpr,
        KH: tl.constexpr,
        KD: tl.constexpr,
        NK,
        NR,
        GROUP: tl.constexpr,
        START,
        SCALE: tl.constexpr,
        D: tl.constexpr,
        BD: tl.constexpr,
        BK: tl.constexpr,
        TENSOR_POSITION: tl.constexpr,
    ):
        tile, row, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        ix = tile * BK + tl.arange(0, BK)
        d = tl.arange(0, BD)
        q = tl.load(Q + row * QR + head * QH + d * QD, d < D, 0).to(tl.float32)
        k = tl.load(
            K + ix[:, None] * KK + (head // GROUP) * KH + d[None, :] * KD, (ix[:, None] < NK) & (d[None, :] < D), 0
        ).to(tl.float32)
        value = tl.sum(k * q[None, :], 1) * SCALE
        position = tl.load(START) if TENSOR_POSITION else START
        value = tl.where(ix <= position + row, value, -float('inf'))
        tl.store(O + (head * NR + row) * NK + ix, value, ix < NK)

    @triton.jit(do_not_specialize=['N', 'R', 'START'])
    def _causal_softmax(I, O, N, R, START, B: tl.constexpr):
        row = tl.program_id(0)
        x = tl.arange(0, B)
        a = tl.load(I + row * N + x, x < N, -float('inf'))
        p = tl.exp(a - tl.max(a, 0))
        p = p / tl.sum(p, 0)
        tl.store(O + row * N + x, p, x < N)
