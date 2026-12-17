# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Private binary observations carried by Omni's existing async tensor transport.

No posterior is read on the GPU worker. The public decoded dictionaries remain
identical to the legacy JSON observations, including exact float32 values.
"""
from __future__ import annotations

import json
import math
import struct

import torch

_BINARY = 1 << 31


def pack_device_alignment_packet(packet, probabilities, *, include_blank=False):
    if probabilities.dtype != torch.float32 or not probabilities.is_cuda:
        raise ValueError('Device alignment wire requires CUDA float32 probabilities')
    if 'probabilities' in packet or 'blank_probability' in packet:
        raise ValueError('Posterior values must stay on the device')
    probabilities = probabilities.contiguous().reshape(-1)
    # PyTorch may retain an arbitrary stride for a contiguous zero/one-element
    # view. Byte reinterpretation still requires an explicit unit stride.
    if probabilities.stride(0) != 1:
        probabilities = probabilities.clone(memory_format=torch.contiguous_format)
    if include_blank and not probabilities.numel():
        raise ValueError('A blank posterior requires at least one value')
    encoded = json.dumps(
        dict(packet=packet, blank=bool(include_blank)), ensure_ascii=False, separators=(',', ':'), allow_nan=False
    ).encode('utf-8')
    size = 4 + len(encoded) + probabilities.numel() * 4
    if size >= _BINARY:
        raise ValueError('Alignment packet exceeds binary wire capacity')
    header = bytearray(struct.pack('<II', size | _BINARY, len(encoded)) + encoded)
    # Own pinned storage per publication: a later frame must never overwrite an
    # in-flight host-to-device copy. PyTorch tracks the nonblocking copy lifetime.
    host = torch.frombuffer(header, dtype=torch.uint8).pin_memory()
    device = host.to(device=probabilities.device, non_blocking=True)
    return torch.cat((device, probabilities.view(torch.uint8)))


def decode_alignment_bytes(raw, *, packet_callback=None):
    records, offset = [], 0
    while offset < len(raw):
        if len(raw) - offset < 4:
            raise ValueError('Truncated alignment packet header')
        tagged = struct.unpack_from('<I', raw, offset)[0]
        offset += 4
        binary, size = bool(tagged & _BINARY), tagged & ~_BINARY
        end = offset + size
        if not size or end > len(raw):
            raise ValueError('Truncated or invalid alignment packet body')
        if not binary:
            records.append(json.loads(raw[offset:end]))
        else:
            if size < 4:
                raise ValueError('Truncated binary alignment header')
            json_size = struct.unpack_from('<I', raw, offset)[0]
            start = offset + 4
            values_start = start + json_size
            if not json_size or values_start > end or (end - values_start) % 4:
                raise ValueError('Invalid binary alignment posterior length')
            envelope = json.loads(raw[start:values_start])
            packet = envelope['packet']
            if packet_callback is not None:
                packet_callback(packet)
            count = (end - values_start) // 4
            if packet.pop('_gpu_lattice_snapshot', False):
                debug_words = packet.pop('_gpu_debug_posterior_words', None)
                snapshot_count = count if debug_words is None else 7 + 2 * debug_words
                values = list(struct.unpack_from('<' + 'i' * snapshot_count, raw, values_start))
                if debug_words is not None:
                    p_count = count - snapshot_count
                    probabilities = list(
                        struct.unpack_from('<' + 'f' * p_count, raw, values_start + 4 * snapshot_count)
                    )
                    packet['blank_probability'] = probabilities.pop()
                    packet['probabilities'] = probabilities
                if len(values) < 7 or (len(values) - 7) % 2:
                    raise ValueError('Invalid GPU lattice snapshot size')
                if not values[0]:
                    packet['gpu_lattice_snapshot'] = values
                    packet.update(valid_codec_frames=values[1], audio_eos=bool(values[2]), codec_frame_start=values[3])
                    records.append(packet)
                offset = end
                continue
            trailer = 16 if envelope.get('gpu_frame_status') else 0
            if trailer:
                valid, eos, closed, _ = struct.unpack_from('<IIII', raw, end - trailer)
                if closed:
                    offset = end
                    continue
                packet.update(valid_codec_frames=valid, audio_eos=bool(eos))
                count -= 4

            values = list(struct.unpack_from('<' + 'f' * count, raw, values_start))
            if not all(math.isfinite(value) for value in values):
                raise ValueError('Nonfinite alignment posterior')
            if envelope['blank']:
                if not values:
                    raise ValueError('Missing blank posterior')
                packet['blank_probability'] = values.pop()
            packet['probabilities'] = values
            records.append(packet)
        offset = end
    return records
