# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pack a scheduled cohort's binary alignment tensors with one CUDA launch."""
from __future__ import annotations

import json
import struct

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(META, OUTPUT, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    table = META.to(tl.pointer_type(tl.int64)) + row * 5
    header_offset = tl.load(table)
    output_offset = tl.load(table + 1)
    header_size = tl.load(table + 2)
    pointer = tl.load(table + 3).to(tl.pointer_type(tl.uint8))
    posterior_size = tl.load(table + 4)
    x = tl.arange(0, BLOCK)
    header = tl.load(META + header_offset + x, x < header_size, 0)
    posterior = tl.load(
        pointer + tl.maximum(x - header_size, 0), (x >= header_size) & (x < header_size + posterior_size), 0
    )
    tl.store(
        OUTPUT + output_offset + x, tl.where(x < header_size, header, posterior), x < header_size + posterior_size
    )


def pack_device_alignment_packets(packets, probabilities, *, include_blank=False):
    if len(packets) != len(probabilities):
        raise ValueError('Binary alignment cohort length mismatch')
    if not packets:
        return []
    device = probabilities[0].device
    headers, references, lengths = [], [], []
    for packet, p in zip(packets, probabilities):
        if p.dtype != torch.float32 or not p.is_cuda or p.device != device:
            raise ValueError('Binary alignment cohort requires one CUDA float32 device')
        if 'probabilities' in packet or 'blank_probability' in packet:
            raise ValueError('Posterior values must stay on the device')
        p = p.contiguous().reshape(-1)
        if include_blank and not p.numel():
            raise ValueError('A blank posterior requires at least one value')
        encoded = json.dumps(
            dict(packet=packet, blank=bool(include_blank)), ensure_ascii=False, separators=(',', ':'), allow_nan=False
        ).encode('utf-8')
        size = 4 + len(encoded) + p.numel() * 4
        if size >= 1 << 31:
            raise ValueError('Alignment packet exceeds binary wire capacity')
        header = struct.pack('<II', size | (1 << 31), len(encoded)) + encoded
        headers.append(header)
        references.append(p)
        lengths.append(len(header) + p.numel() * 4)
    payload = bytearray(40 * len(packets) + sum(map(len, headers)))
    header_offset, output_offset = 40 * len(packets), 0
    for i, (header, p, length) in enumerate(zip(headers, references, lengths)):
        struct.pack_into(
            '<QQQQQ', payload, i * 40, header_offset, output_offset, len(header), p.data_ptr(), p.numel() * 4
        )
        payload[header_offset : header_offset + len(header)] = header
        header_offset += len(header)
        output_offset += length
    # Fresh owned pinned metadata for every launch: no ring reuse can race a
    # nonblocking H2D copy. Raw-pointee lifetimes are tracked on the launch stream.
    host = torch.frombuffer(payload, dtype=torch.uint8).pin_memory()
    metadata = host.to(device=device, non_blocking=True)
    output = torch.empty(sum(lengths), dtype=torch.uint8, device=device)
    stream = torch.cuda.current_stream(device)
    for p in references:
        p.record_stream(stream)
    _pack[(len(packets),)](metadata, output, BLOCK=triton.next_power_of_2(max(lengths)))
    return list(output.split(lengths))
