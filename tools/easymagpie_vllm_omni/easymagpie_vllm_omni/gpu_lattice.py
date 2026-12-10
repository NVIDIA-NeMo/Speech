# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Original-score lattice with sparse word pooling and one-CTA advancement.

Sparse pooling retains each word's ascending-token FP64 accumulation order.
The fused recurrence uses the original pairwise scores and first-index ties.
Larger lattices retain the previously validated multi-kernel implementation.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from easymagpie_vllm_omni.gpu_lattice_legacy import GpuWordLattice as _LegacyLattice
from easymagpie_vllm_omni.gpu_lattice_legacy import _pool, _snapshot, _status
from easymagpie_vllm_omni.gpu_lattice_legacy import advance_lattice_batch as _legacy_batch
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=['S', 'W', 'T'])
def _sparse_pool(P, SPARSE, EMIT, S, W, T, MS, B: tl.constexpr, BW: tl.constexpr, BT: tl.constexpr, M: tl.constexpr):
    t = tl.arange(0, BT)
    total = tl.sum(tl.load(P + t, t < T, 0).to(tl.float64), 0) + tl.load(P + T).to(tl.float64)
    w = tl.arange(0, BW)
    mass = tl.full((BW,), 0, tl.float64)
    for slot in range(M):
        ptr = SPARSE + (slot * W + w) * 2
        index = tl.load(ptr, (w < W) & (slot < MS), -1)
        denom = tl.load(ptr + 1, (w < W) & (slot < MS), 1).to(tl.float64)
        valid = (w < W) & (index >= 0) & (index < T)
        probability = tl.load(P + index, valid, 0).to(tl.float64)
        mass += tl.where(valid, (probability / total) / denom, 0.0)
    gap = tl.maximum(0.0, 1.0 - tl.sum(tl.where(w < W, mass, 0.0), 0))
    s = tl.arange(0, B)
    word = tl.minimum(s // 2, BW - 1)
    value = tl.gather(mass, word, axis=0)
    value = tl.where(s % 2 == 0, gap, value)
    tl.store(EMIT + s, libdevice.log(value), s < S)


@triton.jit
def _advance_all(DP, NEXT, E, BACK, META, S, B: tl.constexpr, PENALTY: tl.constexpr):
    j = tl.arange(0, B)
    i = tl.arange(0, B)
    step = tl.load(META)
    if tl.load(META + 3) > 0:
        emission = tl.load(E + j, j < S, 0)
        if step == 0:
            score = emission - PENALTY * (j // 2).to(tl.float64)
            which = tl.full((B,), 0, tl.int32)
        else:
            previous = tl.load(DP + i, i < S, -float('inf'))
            skipped = tl.maximum(0, j[None, :] // 2 - (i[:, None] + 1) // 2)
            transition = -PENALTY * skipped.to(tl.float64)
            value = previous[:, None] + tl.where(j[None, :] >= i[:, None], transition, -float('inf'))
            maximum = tl.max(value, 0)
            which = tl.min(tl.where((value == maximum[None, :]) & (i[:, None] < S), i[:, None], 2147483647), 0)
            score = maximum + emission
        tl.store(NEXT + j, score, j < S)
        tl.store(BACK + step * S + j, which, j < S)


@triton.jit
def _fused_lattice(
    TABLE,
    CODES,
    CS: tl.constexpr,
    CN: tl.constexpr,
    STACK: tl.constexpr,
    EOS: tl.constexpr,
    BC: tl.constexpr,
    B: tl.constexpr,
    BW: tl.constexpr,
    BT: tl.constexpr,
    M: tl.constexpr,
    SPARSE: tl.constexpr,
    PENALTY: tl.constexpr,
):
    row = TABLE + tl.program_id(0) * 17
    p = tl.load(row).to(tl.pointer_type(tl.float32))
    owners = tl.load(row + 1).to(tl.pointer_type(tl.float64))
    emission = tl.load(row + 2).to(tl.pointer_type(tl.float64))
    dp = tl.load(row + 3).to(tl.pointer_type(tl.float64))
    nxt = tl.load(row + 4).to(tl.pointer_type(tl.float64))
    back = tl.load(row + 5).to(tl.pointer_type(tl.int32))
    meta = tl.load(row + 6).to(tl.pointer_type(tl.int32))
    starts = tl.load(row + 7).to(tl.pointer_type(tl.int32))
    ends = tl.load(row + 8).to(tl.pointer_type(tl.int32))
    out = tl.load(row + 9).to(tl.pointer_type(tl.int32))
    path = tl.load(row + 10).to(tl.pointer_type(tl.int32))
    physical = tl.load(row + 11)
    words = tl.load(row + 12)
    tokens = tl.load(row + 13)
    states = tl.load(row + 14)
    if SPARSE:
        sparse = tl.load(row + 15).to(tl.pointer_type(tl.int32))
        _sparse_pool(p, sparse, emission, states, words, tokens, tl.load(row + 16), B, BW, BT, M)
    else:
        _pool(p, owners, emission, B, states, words, tokens, BW, BT)
    _status(CODES, meta, starts, ends, out, physical, CS, CN, STACK, EOS, BC)
    tl.debug_barrier()
    _advance_all(dp, nxt, emission, back, meta, states, B, PENALTY)
    tl.debug_barrier()
    _snapshot(nxt, dp, back, meta, starts, ends, out, path, states, words, B, BW)


class GpuWordLattice(_LegacyLattice):
    def __init__(self, owners, word_count, device, **kwargs):
        super().__init__(owners, word_count, device, **kwargs)
        self._install_sparse(owners)

    def _install_sparse(self, owners):
        columns = [[] for _ in range(self.words)]
        for index, found in enumerate(owners):
            for word in found:
                columns[word].append((index, len(found)))
        self.sparse_slots = max(1, max(map(len, columns), default=0))
        data = [
            [columns[word][slot] if slot < len(columns[word]) else (-1, 1) for word in range(self.words)]
            for slot in range(self.sparse_slots)
        ]
        self.sparse = torch.tensor(data, dtype=torch.int32, pin_memory=True).to(self.dp.device, non_blocking=True)

    def update_mapping(self, mapping):
        super().update_mapping(mapping)
        self._install_sparse(mapping['owners'])

    def step(self, posterior, codes, physical, *, stacking=1, audio_eos=1024, owners=None):
        own = self.owners if owners is None else owners
        output = advance_lattice_batch(
            [(self, posterior, physical, own)], codes, stacking=stacking, audio_eos=audio_eos
        )[0]
        return output.clone()


def advance_lattice_batch(items, codes, *, stacking, audio_eos):
    if not items:
        return []
    states = max(item[0].states for item in items)
    b = triton.next_power_of_2(states)
    if b > 128:
        return _legacy_batch(items, codes, stacking=stacking, audio_eos=audio_eos)
    stream = torch.cuda.current_stream(codes.device)
    codes.record_stream(stream)
    rows = []
    words = tokens = slots = 0
    sparse = True
    penalty = items[0][0].penalty
    for lattice, p, physical, owners in items:
        if lattice.penalty != penalty:
            raise ValueError('Batch skip penalties differ')
        if lattice.calls >= lattice.max_steps:
            raise ValueError('GPU lattice capacity exceeded')
        lattice.calls += 1
        lattice.last_stream = stream
        for tensor in [
            p,
            owners,
            lattice.emission,
            lattice.dp,
            lattice.next,
            lattice.back,
            lattice.meta,
            lattice.starts,
            lattice.ends,
            lattice.output,
            lattice.path,
            lattice.sparse,
        ]:
            tensor.record_stream(stream)
        nt = p.numel() - 1
        sparse &= owners.data_ptr() == lattice.owners.data_ptr()
        rows.append(
            [
                p.data_ptr(),
                owners.data_ptr(),
                lattice.emission.data_ptr(),
                lattice.dp.data_ptr(),
                lattice.next.data_ptr(),
                lattice.back.data_ptr(),
                lattice.meta.data_ptr(),
                lattice.starts.data_ptr(),
                lattice.ends.data_ptr(),
                lattice.output.data_ptr(),
                lattice.path.data_ptr(),
                int(physical),
                lattice.words,
                nt,
                lattice.states,
                lattice.sparse.data_ptr(),
                lattice.sparse_slots,
            ]
        )
        words = max(words, lattice.words)
        tokens = max(tokens, nt)
        slots = max(slots, lattice.sparse_slots)
    table = torch.tensor(rows, dtype=torch.int64, pin_memory=True).to(codes.device, non_blocking=True)
    _fused_lattice[(len(items),)](
        table,
        codes,
        CS=codes.stride(0),
        CN=codes.size(1),
        STACK=stacking,
        EOS=audio_eos,
        BC=triton.next_power_of_2(codes.size(1)),
        B=b,
        BW=triton.next_power_of_2(max(words, 1)),
        BT=triton.next_power_of_2(max(tokens, 1)),
        M=slots,
        SPARSE=sparse,
        PENALTY=penalty,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return [item[0].output for item in items]
