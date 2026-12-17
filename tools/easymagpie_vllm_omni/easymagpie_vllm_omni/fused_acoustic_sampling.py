# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fuse pointwise sampling after the unchanged PyTorch top-k and RNG draw."""
import struct
from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _sanitize(IN, OUT, N: tl.constexpr, BLOCK: tl.constexpr):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(IN + x, x < N, 0).to(tl.float32)
    v = tl.where(v != v, 0.0, tl.minimum(tl.maximum(v, -100.0), 100.0))
    tl.store(OUT + x, v, x < N)


def sanitize_logits(logits):
    out = torch.empty_like(logits)
    _sanitize[(triton.cdiv(logits.numel(), 512),)](logits, out, N=logits.numel(), BLOCK=512)
    return out


@triton.jit
def _sample(
    VALUES,
    IDS,
    NOISE,
    PREDICT,
    OUT,
    CODES,
    K: tl.constexpr,
    C: tl.constexpr,
    Q: tl.constexpr,
    OFFSET: tl.constexpr,
    NB: tl.constexpr,
    NC: tl.constexpr,
    INVERSE: tl.constexpr,
    CODEBOOK: tl.constexpr,
    EOS: tl.constexpr,
    MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // C
    c = row % C
    k = tl.arange(0, BLOCK)
    v = tl.load(VALUES + row * K + k, k < K, 0)
    # Tensor/scalar division computes in opmath dtype and then rounds back
    # to the logits dtype BEFORE adding float32 Gumbel noise.
    divided = (v.to(tl.float32) * INVERSE).to(v.dtype).to(tl.float32)
    noise = tl.load(NOISE + b * NB + c * NC + k, k < K, 0)
    scores = tl.where(k < K, divided + noise, -float('inf'))
    pick = tl.argmax(scores, axis=0, tie_break_left=True)
    code = tl.load(IDS + row * K + pick)
    code = tl.where(code == CODEBOOK, EOS, code)
    code = tl.where(tl.load(PREDICT + b), code, MASK)
    tl.store(OUT + row, code)
    tl.store(CODES + b * Q + OFFSET + c, code)


def sample_topk(values, indices, noise, predict, codes, offset, temperature, codebook, eos, mask):
    b, c, k = values.shape
    out = torch.empty((b, c), dtype=torch.long, device=values.device)
    # Match the scalar reciprocal in PyTorch's opmath float32 division.
    inverse = _inverse_float32(float(temperature))
    _sample[(b * c,)](
        values,
        indices,
        noise,
        predict,
        out,
        codes,
        K=k,
        C=c,
        Q=codes.shape[1],
        OFFSET=offset,
        NB=noise.stride(0),
        NC=noise.stride(1),
        INVERSE=inverse,
        CODEBOOK=codebook,
        EOS=eos,
        MASK=mask,
        BLOCK=triton.next_power_of_2(k),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@lru_cache(maxsize=32)
def _inverse_float32(temperature):
    value = struct.unpack('f', struct.pack('f', temperature))[0]
    return struct.unpack('f', struct.pack('f', 1.0 / value))[0]
