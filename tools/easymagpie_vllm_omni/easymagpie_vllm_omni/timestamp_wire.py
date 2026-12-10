# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fuse posterior/audio packing and next-step phoneme classification.

The content bit describes a phoneme already predicted in this forward pass.
It can therefore accompany the existing host handoff, without reading GPU
feedback synchronously before the next autoregressive step.
"""
import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _pack(
    CODES,
    PHONES,
    META,
    OUT,
    CS: tl.constexpr,
    PS: tl.constexpr,
    NC: tl.constexpr,
    S: tl.constexpr,
    SP: tl.constexpr,
    W: tl.constexpr,
    BOS: tl.constexpr,
    EOS: tl.constexpr,
    PAD: tl.constexpr,
    MULTITURN: tl.constexpr,
    HAS_PHONES: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    physical = tl.load(META + row * 6)
    pointer = tl.load(META + row * 6 + 1).to(tl.pointer_type(tl.float32))
    count = tl.load(META + row * 6 + 2)
    ended_pointer = tl.load(META + row * 6 + 3)
    ended_host = tl.load(META + row * 6 + 4) != 0
    next_valid = tl.load(META + row * 6 + 5) != 0
    x = tl.arange(0, B)
    codes = tl.load(CODES + physical * CS + x, x < NC, 0).to(tl.float32)
    p = tl.load(pointer + tl.maximum(x - NC, 0), (x >= NC) & (x < NC + count), 0)
    value = tl.where(x < NC, codes, p)
    flag = tl.full((), False, tl.int1)
    if HAS_PHONES:
        channels = tl.arange(0, SP)
        tokens = tl.load(PHONES + physical * PS + channels, channels < S, EOS)
        content = (channels < S) & (tokens != BOS) & (tokens != EOS)
        if PAD >= 0:
            content = content & (tokens != PAD)
            if MULTITURN:
                content = content & (tl.load(PHONES + physical * PS) != PAD)
        ended = tl.load(ended_pointer.to(tl.pointer_type(tl.uint8)), ended_pointer != 0, 0) != 0
        flag = (tl.sum(content.to(tl.int32), 0) > 0) & (~ended) & (~ended_host) & next_valid
    value = tl.where(x == W - 1, flag.to(tl.float32), value)
    tl.store(OUT + row * W + x, value, x < W)


def pack_timestamp_wire(
    codes,
    probabilities,
    indices,
    *,
    cache,
    phonemes=None,
    ended=None,
    next_valid=None,
    bos=-1,
    eos=-1,
    pad=None,
    multiturn=False,
):
    """One metadata upload and one packing kernel for the scheduled cohort."""
    count = len(indices)
    if not count or len(probabilities) != count:
        raise ValueError('Invalid timestamp wire cohort')
    if codes.dtype != torch.long or not codes.is_cuda:
        raise ValueError('Timestamp wire requires CUDA int64 acoustic codes')
    references = [None if p is None else p.float().contiguous().reshape(-1) for p in probabilities]
    width = max((p.numel() for p in references if p is not None), default=0)
    capacity = triton.next_power_of_2(codes.shape[1] + width + 1)
    key = (count, capacity)
    if key not in cache:
        host = torch.empty(count, 6, dtype=torch.long, pin_memory=True)
        cache[key] = (
            host,
            host.numpy(),
            torch.empty(count, 6, dtype=torch.long, device=codes.device),
            torch.empty(count, capacity, dtype=torch.float32, device=codes.device),
        )
    host, array, metadata, wire = cache[key]
    rows = []
    for i, (physical, p) in enumerate(zip(indices, references)):
        end = ended[i] if ended is not None else False
        if isinstance(end, torch.Tensor) and end.device.type == 'cuda':
            if end.device != codes.device or end.dtype != torch.bool or end.numel() != 1:
                raise ValueError('Phoneme-ended metadata must be one local CUDA bool')
            pointer, constant = end.data_ptr(), 0
        else:
            pointer, constant = 0, int(bool(end))
        rows.append(
            (
                physical,
                0 if p is None else p.data_ptr(),
                0 if p is None else p.numel(),
                pointer,
                constant,
                int(next_valid[i]) if next_valid is not None else 0,
            )
        )
    array[:] = rows
    metadata.copy_(host, non_blocking=True)
    s = 1 if phonemes is None else phonemes.shape[1]
    _pack[(count,)](
        codes,
        codes if phonemes is None else phonemes,
        metadata,
        wire,
        CS=codes.stride(0),
        PS=codes.stride(0) if phonemes is None else phonemes.stride(0),
        NC=codes.shape[1],
        S=s,
        SP=triton.next_power_of_2(s),
        W=capacity,
        BOS=bos,
        EOS=eos,
        PAD=-1 if pad is None else pad,
        MULTITURN=multiturn,
        HAS_PHONES=phonemes is not None,
        B=capacity,
        num_warps=4,
    )
    return wire
