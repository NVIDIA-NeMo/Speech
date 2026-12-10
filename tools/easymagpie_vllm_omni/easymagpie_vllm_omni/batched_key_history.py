# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Copy only the current forward's K rows into separate request histories."""
import torch
import triton
import triton.language as tl


@triton.jit
def _copy(
    TABLE,
    K0,
    K1,
    K2,
    DTYPE: tl.constexpr,
    KV: tl.constexpr,
    D: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = TABLE + tl.program_id(0) * 6
    start, offset, length = tl.load(row + 3), tl.load(row + 4), tl.load(row + 5)
    x = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if tl.program_id(1) * BLOCK < length * KV * D:
        token, inner = x // (KV * D), x % (KV * D)
        h, d = inner // D, inner % D
        for layer in tl.static_range(3):
            target = tl.load(row + layer).to(tl.pointer_type(DTYPE))
            source = (K0, K1, K2)[layer]
            stride = (S0, S1, S2)[layer]
            value = tl.load(
                source + (start + token) * stride[0] + h * stride[1] + d * stride[2], x < length * KV * D, 0
            )
            tl.store(target + (offset + token) * KV * D + inner, value, x < length * KV * D)


def copy_key_history(active, states, sources, max_len):
    """Return False for the existing small-batch/unsupported fallback.

    Validation completes before changing any history or logical length. Source
    views may have packed-QKV row strides. Duplicate requests use the original
    ordered copy path rather than racing overlapping writes.
    """
    if len(active) < 4 or not isinstance(sources, (tuple, list)) or len(sources) != 3:
        return False
    first = sources[0]
    if first.dtype not in (torch.bfloat16, torch.float16, torch.float32) or not first.is_cuda:
        return False
    if any(k.dtype != first.dtype or not k.is_cuda or k.shape[1:] != first.shape[1:] for k in sources):
        return False
    ids = [query[0] for _, query in active]
    if len(set(ids)) != len(ids):
        return False
    device = first.device
    stream = torch.cuda.current_stream(device)
    rows = []
    work = 0
    touched = []
    for _, query in active:
        request_id, start, length, offset = query[:4]
        state = states[request_id]
        if offset + length > max_len:
            raise ValueError('Timestamp key history overflow')
        if min(start, length, offset) < 0 or any(start + length > k.size(0) for k in sources):
            return False
        cached = getattr(state, '_batched_history_pointers', None)
        if cached is None:
            keys = tuple(state.keys)
            if len(keys) != 3 or any(
                k.dtype != first.dtype or k.device != device or k.shape[1:] != first.shape[1:] or not k.is_contiguous()
                for k in keys
            ):
                return False
            cached = (tuple(k.data_ptr() for k in keys), keys, {})
            state._batched_history_pointers = cached
        pointers, keys, streams = cached
        if stream.cuda_stream not in streams:
            for k in keys:
                k.record_stream(stream)
            streams[stream.cuda_stream] = stream
        rows.append((*pointers, start, offset, length))
        touched.append((state, length))
        work = max(work, length)
    if work:
        for k in sources:
            k.record_stream(stream)
        table = torch.tensor(rows, dtype=torch.int64, pin_memory=True).to(device, non_blocking=True)
        kv, d = first.shape[1:]
        dtype = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}[first.dtype]
        _copy[(len(rows), triton.cdiv(work * kv * d, 256))](
            table,
            *sources,
            DTYPE=dtype,
            KV=kv,
            D=d,
            S0=sources[0].stride(),
            S1=sources[1].stride(),
            S2=sources[2].stride(),
            BLOCK=256,
            num_warps=4,
        )
    for state, length in touched:
        state.key_length += length
    return True
