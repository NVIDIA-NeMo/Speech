# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Original-score FP64 lattice, device state and causal per-prefix traceback.

First-index ties and the unconstrained endpoint match the native CPU decoder.
No current posterior or path is read on the host by the GPU worker.
"""
from __future__ import annotations
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=['S', 'W', 'T'])
def _pool(P, OWN, EMIT, N: tl.constexpr, S, W, T, BW: tl.constexpr, BT: tl.constexpr):
    w = tl.arange(0, BW)
    t = tl.arange(0, BT)
    p = tl.load(P + t, t < T, 0).to(tl.float64)
    blank = tl.load(P + T).to(tl.float64)
    total = tl.sum(p, 0) + blank
    mass = tl.full((BW,), 0, tl.float64)
    # Match native accumulation order and the two divisions independently.
    for i in range(T):
        value = tl.load(P + i).to(tl.float64) / total
        owners = tl.load(OWN + i * W + w, w < W, 0).to(tl.float64)
        mass += tl.where(owners > 0, value / owners, 0.0)
    gap = tl.maximum(0.0, 1.0 - tl.sum(tl.where(w < W, mass, 0.0), 0))
    s = tl.arange(0, N)
    word = s // 2
    # word states are odd; each gap shares the same full-row residual.
    value = tl.sum(tl.where(w[:, None] == word[None, :], mass[:, None], 0.0), 0)
    value = tl.where(s % 2 == 0, gap, value)
    tl.store(EMIT + s, libdevice.log(value), s < S)


@triton.jit(do_not_specialize=['PHYSICAL'])
def _status(
    CODES,
    META,
    STARTS,
    ENDS,
    OUT,
    PHYSICAL,
    CS: tl.constexpr,
    CN: tl.constexpr,
    STACK: tl.constexpr,
    EOS: tl.constexpr,
    BC: tl.constexpr,
):
    # META: lattice steps, codec frames, closed, accepted_this_step, was_closed.
    steps = tl.load(META)
    frames = tl.load(META + 1)
    closed = tl.load(META + 2)
    c = tl.arange(0, BC)
    v = tl.load(CODES + PHYSICAL * CS + c, c < CN, 0)
    valid = tl.min(tl.where((c < CN) & (v == EOS), c % STACK, STACK), 0)
    eos = valid < STACK
    tl.store(META + 3, tl.where(closed != 0, 0, valid))
    tl.store(META + 4, closed)
    tl.store(OUT, closed)
    if closed == 0:
        tl.store(OUT + 1, valid)
        tl.store(OUT + 2, eos)
        tl.store(OUT + 3, frames)
        tl.store(OUT + 4, frames + valid)
        if valid > 0:
            tl.store(STARTS + steps, frames)
            tl.store(ENDS + steps, frames + valid)
            tl.store(META + 1, frames + valid)
        tl.store(META + 2, eos)


@triton.jit(do_not_specialize=['S'])
def _advance(DP, NEXT, E, BACK, META, S, B: tl.constexpr, PENALTY: tl.constexpr):
    j = tl.program_id(0) * 16 + tl.arange(0, 16)
    i = tl.arange(0, B)
    step = tl.load(META)
    valid = tl.load(META + 3)
    if valid > 0:
        e = tl.load(E + j, j < S, 0)
        if step == 0:
            score = e - PENALTY * (j // 2).to(tl.float64)
            which = tl.full((16,), 0, tl.int32)
        else:
            p = tl.load(DP + i, i < S, -float('inf'))
            skip = tl.maximum(0, j[None, :] // 2 - (i[:, None] + 1) // 2)
            tr = -PENALTY * skip.to(tl.float64)
            value = p[:, None] + tl.where(j[None, :] >= i[:, None], tr, -float('inf'))
            maximum = tl.max(value, 0)
            which = tl.min(tl.where((value == maximum[None, :]) & (i[:, None] < S), i[:, None], 2147483647), 0)
            score = maximum + e
        tl.store(NEXT + j, score, j < S)
        tl.store(BACK + step * S + j, which, j < S)


@triton.jit(do_not_specialize=['S', 'W'])
def _snapshot(NEXT, DP, BACK, META, STARTS, ENDS, OUT, PATH, S, W, B: tl.constexpr, BW: tl.constexpr):
    valid = tl.load(META + 3)
    steps = tl.load(META)
    was_closed = tl.load(META + 4)
    if was_closed == 0:
        x = tl.arange(0, B)
        w = tl.arange(0, BW)
        if valid > 0:
            dp = tl.load(NEXT + x, x < S, -float('inf'))
            tl.store(DP + x, dp, x < S)
            steps += 1
            tl.store(META, steps)
        else:
            dp = tl.load(DP + x, x < S, -float('inf'))
        last = tl.min(tl.where((dp == tl.max(dp, 0)) & (x < S), x, 2147483647), 0)
        first = tl.full((BW,), -1, tl.int32)
        stop = tl.full((BW,), -1, tl.int32)
        state = last
        for reverse in range(steps):
            t = steps - 1 - reverse
            tl.store(PATH + t, state)
            belongs = (state % 2 == 1) & (w == state // 2) & (w < W)
            first = tl.where(belongs, tl.load(STARTS + t), first)
            stop = tl.where(belongs & (stop < 0), tl.load(ENDS + t), stop)
            if t > 0:
                state = tl.load(BACK + t * S + state)
        tl.store(OUT + 5, steps)
        tl.store(OUT + 6, tl.where(steps > 0, last, 0))
        tl.store(OUT + 7 + w, first, w < W)
        tl.store(OUT + 7 + W + w, stop, w < W)


class GpuWordLattice:
    def __init__(self, owners, word_count, device, *, max_steps=2048, penalty=2.0):
        self.words = int(word_count)
        self.states = 2 * self.words + 1
        self.max_steps = int(max_steps)
        self.penalty = float(penalty)
        if self.words < 0:
            raise ValueError('GPU word count cannot be negative')
        dense = torch.zeros(len(owners), self.words, dtype=torch.float64)
        for i, found in enumerate(owners):
            for w in found:
                dense[i, w] = len(found)
        self.owners = dense.pin_memory().to(device, non_blocking=True)
        self.meta = torch.zeros(5, dtype=torch.int32, device=device)
        self.dp = torch.full((self.states,), -torch.inf, dtype=torch.float64, device=device)
        self.next = torch.empty_like(self.dp)
        self.emission = torch.empty_like(self.dp)
        self.back = torch.empty(self.max_steps, self.states, dtype=torch.int32, device=device)
        self.starts = torch.empty(self.max_steps, dtype=torch.int32, device=device)
        self.ends = torch.empty_like(self.starts)
        self.output = torch.zeros(7 + 2 * self.words, dtype=torch.int32, device=device)
        self.path = torch.empty(self.max_steps, dtype=torch.int32, device=device)
        self.calls = 0

    def update_mapping(self, mapping):
        words = int(mapping['word_count'])
        ids = tuple(mapping.get('token_ids', ()))
        previous = getattr(self, 'input_ids', ())
        if words < self.words or ids[: len(previous)] != previous:
            raise ValueError('Incremental mapping must extend the existing input prefix')
        device = self.dp.device
        stream = torch.cuda.current_stream(device)
        previous_stream = getattr(self, 'last_stream', None)
        if previous_stream is not None and previous_stream.cuda_stream != stream.cuda_stream:
            stream.wait_stream(previous_stream)
        dense = torch.zeros(len(mapping['owners']), words, dtype=torch.float64)
        for i, found in enumerate(mapping['owners']):
            for word in found:
                dense[i, word] = len(found)
        self.owners = dense.pin_memory().to(device, non_blocking=True)
        if words != self.words:
            old = self.states
            new = 2 * words + 1
            for value in [self.dp, self.next, self.emission, self.back, self.output]:
                value.record_stream(stream)
            dp = torch.full((new,), -torch.inf, dtype=torch.float64, device=device)
            dp[:old].copy_(self.dp)
            back = torch.empty(self.max_steps, new, dtype=torch.int32, device=device)
            back[: self.calls, :old].copy_(self.back[: self.calls])
            self.dp = dp
            self.next = torch.empty_like(dp)
            self.emission = torch.empty_like(dp)
            self.back = back
            self.output = torch.zeros(7 + 2 * words, dtype=torch.int32, device=device)
            self.words = words
            self.states = new
        self.input_ids = ids
        self.mapping_version = int(mapping.get('version', getattr(self, 'mapping_version', 0) + 1))

    def step(self, posterior, codes, physical, *, stacking=1, audio_eos=1024, owners=None):
        if self.calls >= self.max_steps:
            raise ValueError('GPU lattice history capacity exceeded')
        self.calls += 1
        t = posterior.numel() - 1
        w = self.words
        s = self.states
        own = self.owners if owners is None else owners
        _pool[(1,)](
            posterior,
            own,
            self.emission,
            N=triton.next_power_of_2(s),
            S=s,
            W=w,
            T=t,
            BW=triton.next_power_of_2(max(w, 1)),
            BT=triton.next_power_of_2(max(t, 1)),
            enable_fp_fusion=False,
        )
        _status[(1,)](
            codes,
            self.meta,
            self.starts,
            self.ends,
            self.output,
            int(physical),
            CS=codes.stride(0),
            CN=codes.size(1),
            STACK=stacking,
            EOS=audio_eos,
            BC=triton.next_power_of_2(codes.size(1)),
        )
        _advance[(triton.cdiv(s, 16),)](
            self.dp,
            self.next,
            self.emission,
            self.back,
            self.meta,
            S=s,
            B=triton.next_power_of_2(s),
            PENALTY=self.penalty,
            enable_fp_fusion=False,
        )
        _snapshot[(1,)](
            self.next,
            self.dp,
            self.back,
            self.meta,
            self.starts,
            self.ends,
            self.output,
            self.path,
            S=s,
            W=w,
            B=triton.next_power_of_2(s),
            BW=triton.next_power_of_2(max(w, 1)),
            enable_fp_fusion=False,
        )
        return self.output.clone()


@triton.jit
def _batch_pool(TABLE, N: tl.constexpr, BW: tl.constexpr, BT: tl.constexpr):
    row = tl.program_id(0)
    t = TABLE + row * 15
    _pool(
        tl.load(t).to(tl.pointer_type(tl.float32)),
        tl.load(t + 1).to(tl.pointer_type(tl.float64)),
        tl.load(t + 2).to(tl.pointer_type(tl.float64)),
        N,
        tl.load(t + 14),
        tl.load(t + 12),
        tl.load(t + 13),
        BW,
        BT,
    )


@triton.jit
def _batch_status(
    TABLE, CODES, CS: tl.constexpr, CN: tl.constexpr, STACK: tl.constexpr, EOS: tl.constexpr, BC: tl.constexpr
):
    t = TABLE + tl.program_id(0) * 15
    _status(
        CODES,
        tl.load(t + 6).to(tl.pointer_type(tl.int32)),
        tl.load(t + 7).to(tl.pointer_type(tl.int32)),
        tl.load(t + 8).to(tl.pointer_type(tl.int32)),
        tl.load(t + 9).to(tl.pointer_type(tl.int32)),
        tl.load(t + 11),
        CS,
        CN,
        STACK,
        EOS,
        BC,
    )


@triton.jit
def _batch_advance(TABLE, B: tl.constexpr, PENALTY: tl.constexpr):
    t = TABLE + tl.program_id(1) * 15
    _advance(
        tl.load(t + 3).to(tl.pointer_type(tl.float64)),
        tl.load(t + 4).to(tl.pointer_type(tl.float64)),
        tl.load(t + 2).to(tl.pointer_type(tl.float64)),
        tl.load(t + 5).to(tl.pointer_type(tl.int32)),
        tl.load(t + 6).to(tl.pointer_type(tl.int32)),
        tl.load(t + 14),
        B,
        PENALTY,
    )


@triton.jit
def _batch_snapshot(TABLE, B: tl.constexpr, BW: tl.constexpr):
    t = TABLE + tl.program_id(0) * 15
    _snapshot(
        tl.load(t + 4).to(tl.pointer_type(tl.float64)),
        tl.load(t + 3).to(tl.pointer_type(tl.float64)),
        tl.load(t + 5).to(tl.pointer_type(tl.int32)),
        tl.load(t + 6).to(tl.pointer_type(tl.int32)),
        tl.load(t + 7).to(tl.pointer_type(tl.int32)),
        tl.load(t + 8).to(tl.pointer_type(tl.int32)),
        tl.load(t + 9).to(tl.pointer_type(tl.int32)),
        tl.load(t + 10).to(tl.pointer_type(tl.int32)),
        tl.load(t + 14),
        tl.load(t + 12),
        B,
        BW,
    )


def advance_lattice_batch(items, codes, *, stacking, audio_eos):
    """Four launches per scheduled cohort, regardless of its request count."""
    if not items:
        return []
    rows = []
    states = words = tokens = 0
    penalty = items[0][0].penalty
    stream = torch.cuda.current_stream(codes.device)
    codes.record_stream(stream)
    for lattice, p, physical, owners in items:
        if lattice.penalty != penalty:
            raise ValueError('Batch skip penalties differ')
        if lattice.calls >= lattice.max_steps:
            raise ValueError('GPU lattice capacity exceeded')
        lattice.calls += 1
        lattice.last_stream = stream
        # Raw-pointer metadata bypasses tensor argument lifetime tracking. A
        # completed request can be released on another stream before this cohort
        # finishes; preserve every source and destination until its last use.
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
        ]:
            tensor.record_stream(stream)
        nt = p.numel() - 1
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
            ]
        )
        states = max(states, lattice.states)
        words = max(words, lattice.words)
        tokens = max(tokens, nt)
    host = torch.tensor(rows, dtype=torch.int64, pin_memory=True)
    table = host.to(codes.device, non_blocking=True)
    b = triton.next_power_of_2(states)
    bw = triton.next_power_of_2(max(words, 1))
    _batch_pool[(len(items),)](table, N=b, BW=bw, BT=triton.next_power_of_2(max(tokens, 1)), enable_fp_fusion=False)
    _batch_status[(len(items),)](
        table,
        codes,
        CS=codes.stride(0),
        CN=codes.size(1),
        STACK=stacking,
        EOS=audio_eos,
        BC=triton.next_power_of_2(codes.size(1)),
    )
    _batch_advance[(triton.cdiv(states, 16), len(items))](table, B=b, PENALTY=penalty, enable_fp_fusion=False)
    _batch_snapshot[(len(items),)](table, B=b, BW=bw, enable_fp_fusion=False)
    return [lattice.output for lattice, _, _, _ in items]
