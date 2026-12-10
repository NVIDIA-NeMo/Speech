# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU classification and EOS-aware binary timestamp publication, without D2H waits."""
from __future__ import annotations

import json
import struct

import torch
import triton
import triton.language as tl


@triton.jit
def _classify(
    TOKENS,
    VALID,
    INDICES,
    OUTPUT,
    stride: tl.constexpr,
    width: tl.constexpr,
    bos: tl.constexpr,
    eos: tl.constexpr,
    pad: tl.constexpr,
    multiturn: tl.constexpr,
    indexed: tl.constexpr,
    index_stride: tl.constexpr,
    base,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if indexed:
        physical = tl.load(INDICES + row * index_stride)
    else:
        physical = base + row
    x = tl.arange(0, BLOCK)
    values = tl.load(TOKENS + physical * stride + x, x < width, eos)
    content = (x < width) & (values != bos) & (values != eos)
    if pad >= 0:
        content = content & (values != pad)
        if multiturn:
            content = content & (tl.load(TOKENS + physical * stride) != pad)
    flag = (tl.sum(content.to(tl.int32), 0) > 0) & (tl.load(VALID + physical) != 0)
    tl.store(OUTPUT + row, flag)


def classify_consumed_phonemes(tokens, valid, *, indices=None, base=0, bos, eos, pad=None, multiturn=False):
    count = indices.numel() if indices is not None else 1
    result = torch.empty(count, dtype=torch.bool, device=tokens.device)
    width = tokens.size(1)
    _classify[(count,)](
        tokens,
        valid,
        valid if indices is None else indices,
        result,
        stride=tokens.stride(0),
        width=width,
        bos=bos,
        eos=eos,
        pad=-1 if pad is None else pad,
        multiturn=multiturn,
        indexed=indices is not None,
        index_stride=1 if indices is None else indices.stride(0),
        base=int(base),
        BLOCK=triton.next_power_of_2(width),
        num_warps=1,
    )
    return result


@triton.jit
def _pack(
    META,
    CODES,
    OUTPUT,
    code_stride: tl.constexpr,
    code_count: tl.constexpr,
    stacking: tl.constexpr,
    audio_eos: tl.constexpr,
    CODE_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    table = META.to(tl.pointer_type(tl.int64)) + row * 7
    header_offset = tl.load(table)
    output_offset = tl.load(table + 1)
    header_size = tl.load(table + 2)
    probabilities = tl.load(table + 3).to(tl.pointer_type(tl.uint8))
    posterior_size = tl.load(table + 4)
    physical = tl.load(table + 5)
    closed_pointer = tl.load(table + 6).to(tl.pointer_type(tl.uint8))
    was_closed = tl.load(closed_pointer) != 0
    c = tl.arange(0, CODE_BLOCK)
    codes = tl.load(CODES + physical * code_stride + c, c < code_count, 0)
    stop = tl.min(tl.where((c < code_count) & (codes == audio_eos), c % stacking, stacking), 0)
    is_eos = stop < stacking
    tl.store(closed_pointer, (was_closed | is_eos).to(tl.uint8))
    x = tl.arange(0, BLOCK)
    header = tl.load(META + header_offset + x, x < header_size, 0)
    p = tl.load(
        probabilities + tl.maximum(x - header_size, 0), (x >= header_size) & (x < header_size + posterior_size), 0
    )
    tl.store(OUTPUT + output_offset + x, tl.where(x < header_size, header, p), x < header_size + posterior_size)
    # Four little-endian uint32 status words follow the raw float32 posterior.
    # x86/CUDA use the same byte order. No probability is converted or rounded.
    status = (OUTPUT + output_offset + header_size + posterior_size).to(tl.pointer_type(tl.int32))
    # Header length need not align to4, so store trailer bytes rather than an
    # unaligned int32 vector. The fields are bounded by the small stacking factor.
    byte = tl.arange(0, 16)
    field = byte // 4
    value = tl.where(
        field == 0, stop, tl.where(field == 1, is_eos.to(tl.int32), tl.where(field == 2, was_closed.to(tl.int32), 0))
    )
    encoded = (value.to(tl.uint32) >> (8 * (byte % 4))) & 255
    tl.store(OUTPUT + output_offset + header_size + posterior_size + byte, encoded.to(tl.uint8))


def pack_device_progress_packets(packets, probabilities, indices, closed, codes, *, stacking, audio_eos):
    if not (len(packets) == len(probabilities) == len(indices) == len(closed)):
        raise ValueError('Invalid device-progress packet cohort')
    if not packets:
        return []
    device = codes.device
    headers = []
    references = []
    lengths = []
    for packet, p in zip(packets, probabilities):
        if p.dtype != torch.float32 or not p.is_cuda or p.device != device:
            raise ValueError('Device-progress packets require local CUDA float32 posteriors')
        p = p.contiguous().reshape(-1)
        encoded = json.dumps(
            dict(packet=packet, blank=True, gpu_frame_status=True),
            ensure_ascii=False,
            separators=(',', ':'),
            allow_nan=False,
        ).encode()
        size = 4 + len(encoded) + p.numel() * 4 + 16
        if size >= 1 << 31:
            raise ValueError('Packet exceeds wire capacity')
        header = struct.pack('<II', size | (1 << 31), len(encoded)) + encoded
        headers.append(header)
        references.append(p)
        lengths.append(len(header) + p.numel() * 4 + 16)
    payload = bytearray(56 * len(packets) + sum(map(len, headers)))
    hpos, opos = 56 * len(packets), 0
    for i, (header, p, physical, end, length) in enumerate(zip(headers, references, indices, closed, lengths)):
        if end.dtype != torch.bool or end.numel() != 1 or end.device != device:
            raise ValueError('EOS latch must be one local CUDA bool')
        struct.pack_into(
            '<QQQQQQQ', payload, i * 56, hpos, opos, len(header), p.data_ptr(), p.numel() * 4, physical, end.data_ptr()
        )
        payload[hpos : hpos + len(header)] = header
        hpos += len(header)
        opos += length
    host = torch.frombuffer(payload, dtype=torch.uint8).pin_memory()
    metadata = host.to(device=device, non_blocking=True)
    output = torch.empty(sum(lengths), dtype=torch.uint8, device=device)
    stream = torch.cuda.current_stream(device)
    for tensor in references + list(closed):
        tensor.record_stream(stream)
    _pack[(len(packets),)](
        metadata,
        codes,
        output,
        code_stride=codes.stride(0),
        code_count=codes.size(1),
        stacking=int(stacking),
        audio_eos=int(audio_eos),
        CODE_BLOCK=triton.next_power_of_2(codes.size(1)),
        BLOCK=triton.next_power_of_2(max(lengths)),
    )
    return list(output.split(lengths))
