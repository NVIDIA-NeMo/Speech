# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stable GPU query partition using native host counts, without nonzero/D2H."""
import bisect

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['N', 'ND', 'NP'])
def _partition(STARTS, DECODE, PREFILL, N, ND, NP, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    start = tl.load(STARTS + i, i < N, 0)
    end = tl.load(STARTS + i + 1, i < N, 0)
    decode = (i < N) & (end - start == 1)
    prefill = (i < N) & ~decode
    dr = tl.cumsum(decode.to(tl.int32), 0) - 1
    pr = tl.cumsum(prefill.to(tl.int32), 0) - 1
    tl.store(DECODE + dr, start, decode & (dr < ND))
    tl.store(PREFILL + pr, end - 1, prefill & (pr < NP))


def partition_query_starts(starts, num_decodes, num_prefills, capture_sizes=()):
    count = starts.numel() - 1
    padded = num_decodes
    if capture_sizes:
        index = bisect.bisect_left(capture_sizes, num_decodes)
        if index < len(capture_sizes):
            padded = capture_sizes[index]
    decode = torch.zeros(padded, device=starts.device, dtype=starts.dtype)
    prefill = torch.zeros(num_prefills, device=starts.device, dtype=starts.dtype)
    if count:
        _partition[(1,)](
            starts,
            decode,
            prefill,
            N=count,
            ND=num_decodes,
            NP=num_prefills,
            BLOCK=triton.next_power_of_2(count),
            num_warps=1,
        )
    return decode, num_decodes, prefill


def query_dispatch_from_metadata(metadata, starts, capture_sizes=()):
    if (
        not isinstance(starts, torch.Tensor)
        or not starts.is_cuda
        or not starts.is_contiguous()
        or starts.ndim != 1
        or starts.numel() < 2
        or starts.dtype not in (torch.int32, torch.int64)
    ):
        return None
    metas = metadata.values() if isinstance(metadata, dict) else [metadata]
    for meta in metas:
        nd = getattr(meta, 'num_decodes', None)
        np = getattr(meta, 'num_prefills', None)
        # Refuse tensor-valued counts: reading them would reintroduce a sync.
        if not isinstance(nd, int) or not isinstance(np, int):
            continue
        if nd < 0 or np < 0 or nd + np != starts.numel() - 1:
            continue
        nd_tokens = getattr(meta, 'num_decode_tokens', nd)
        if not isinstance(nd_tokens, int) or nd_tokens != nd:
            continue
        return partition_query_starts(starts, nd, np, capture_sizes)
    return None


@torch.no_grad()
def warm_query_dispatch(device, max_sequences):
    if torch.device(device).type != 'cuda':
        return
    count = 1
    while count <= triton.next_power_of_2(max_sequences):
        lengths = [1 if i % 2 == 0 else 3 for i in range(count)]
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        for dtype in [torch.int32, torch.int64]:
            starts = torch.tensor(offsets, device=device, dtype=dtype)
            partition_query_starts(
                starts, sum(x == 1 for x in lengths), sum(x != 1 for x in lengths), [1, 2, 4, 8, 16, 24, 32, 64]
            )
        count *= 2
    print('GPU_QUERY_DISPATCH_PREWARMED', max_sequences, flush=True)
