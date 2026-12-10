# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Causal phoneme-position indexing without GPU predicates read on the host."""
from __future__ import annotations
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['offset'])
def _append(POSITIONS, COUNT, FLAG, offset):
    count = tl.load(COUNT)
    content = tl.load(FLAG)
    if content:
        tl.store(POSITIONS + count, offset)
    tl.store(COUNT, count + content.to(tl.int64))


@triton.jit(do_not_specialize=['offset', 'nt'])
def _metadata(META, COUNT, FLAG, offset, nt):
    count = tl.load(COUNT)
    x = tl.arange(0, 8)
    value = tl.where(
        x == 0,
        offset,
        tl.where(
            x == 1, nt, tl.where(x == 2, count, tl.where(x == 3, tl.maximum(count - 1, 0), tl.load(FLAG).to(tl.int64)))
        ),
    )
    tl.store(META + x, value, x < 5)


class DevicePhonemePositions:
    def __init__(self, max_length, device, *, initial=(), last_observed=-1, deferred=False):
        self.deferred = bool(deferred)
        self.pending = False
        self.last_stream = None
        self.limit = int(max_length)
        if self.limit < 1:
            raise ValueError('Phoneme position capacity must be positive')
        initial = tuple(map(int, initial))
        if any(p < 0 or p >= self.limit for p in initial) or any(a >= b for a, b in zip(initial, initial[1:])):
            raise ValueError('Initial phoneme positions must increase within capacity')
        self.capacity = max(16, 1 << (self.limit - 1).bit_length())
        self.positions = torch.zeros(self.capacity, dtype=torch.long, device=device)
        if initial:
            values = torch.tensor(initial, dtype=torch.long, pin_memory=True).to(device, non_blocking=True)
            self.positions[: len(initial)].copy_(values)
        self.count = torch.full((), len(initial), dtype=torch.long, device=device)
        self.last_flag = torch.zeros((), dtype=torch.bool, device=device)
        self.upper_bound = len(initial)
        self.last_observed = int(last_observed)

    def append(self, content, offset):
        if (
            not content.is_cuda
            or content.dtype != torch.bool
            or content.numel() != 1
            or content.device != self.positions.device
        ):
            raise ValueError('Content must be one local CUDA bool')
        offset = int(offset)
        if offset <= self.last_observed or not 0 <= offset < self.limit or self.upper_bound >= self.limit:
            raise ValueError('Phoneme observations must increase within capacity')
        self.flush_pending()
        self.upper_bound += 1  # A capacity bound, never the device predicate.
        self.last_observed = offset
        self.last_flag = content.reshape(())
        self.last_flag.record_stream(torch.cuda.current_stream(content.device))
        if self.deferred:
            self.pending = True
        else:
            self._append_now(offset)

    def _append_now(self, offset):
        stream = torch.cuda.current_stream(self.positions.device)
        if self.last_stream is not None and self.last_stream.cuda_stream != stream.cuda_stream:
            stream.wait_stream(self.last_stream)
        _append[(1,)](self.positions, self.count, self.last_flag, offset, num_warps=1)
        self.last_stream = stream

    def flush_pending(self):
        if self.pending:
            self._append_now(self.last_observed)
            self.pending = False

    def fill_metadata(self, destination, *, offset, text_count):
        if self.last_observed != offset:
            raise ValueError('Readout metadata must describe the current causal observation')
        self.flush_pending()
        _metadata[(1,)](destination, self.count, self.last_flag, int(offset), int(text_count), num_warps=1)
