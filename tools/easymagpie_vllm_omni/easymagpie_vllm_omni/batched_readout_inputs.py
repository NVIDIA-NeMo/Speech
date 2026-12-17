# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One GPU preparation launch for a cohort's Q/K, text and phoneme metadata."""

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare(
    TABLE,
    ROW: tl.constexpr,
    L: tl.constexpr,
    DTYPE: tl.constexpr,
    QNUMS: tl.constexpr,
    KNUMS: tl.constexpr,
    BLOCK: tl.constexpr,
    BP: tl.constexpr,
    BT: tl.constexpr,
):
    row = TABLE + tl.program_id(0) * ROW
    tile = tl.program_id(1)
    x = tile * BLOCK + tl.arange(0, BLOCK)
    if tile == 0:
        target_meta = tl.load(row).to(tl.pointer_type(tl.int64))
        positions = tl.load(row + 1).to(tl.pointer_type(tl.int64))
        count_ptr = tl.load(row + 2).to(tl.pointer_type(tl.int64))
        flag = tl.load(tl.load(row + 3).to(tl.pointer_type(tl.uint8))) != 0
        target_positions = tl.load(row + 4).to(tl.pointer_type(tl.int64))
        offset, nt, cap = tl.load(row + 5), tl.load(row + 6), tl.load(row + 7)
        count = tl.load(count_ptr)
        if tl.load(row + 8) != 0:
            if flag:
                tl.store(positions + count, offset)
            count += flag.to(tl.int64)
            tl.store(count_ptr, count)
        tl.debug_barrier()
        p = tl.arange(0, BP)
        tl.store(target_positions + p, tl.load(positions + p, p < cap, 0), p < cap)
        m = tl.arange(0, 8)
        value = tl.where(
            m == 0,
            offset,
            tl.where(
                m == 1, nt, tl.where(m == 2, count, tl.where(m == 3, tl.maximum(count - 1, 0), flag.to(tl.int64)))
            ),
        )
        tl.store(target_meta + m, value, m < 5)
        target_text = tl.load(row + 12).to(tl.pointer_type(tl.int64))
        ntext, text_offset = tl.load(row + 13), tl.load(row + 14)
        t = tl.arange(0, BT)
        tl.store(target_text + t, tl.load(TABLE + text_offset + t, t < ntext, 0), t < ntext)
    if tl.load(row + 11) != 0:
        start, count = tl.load(row + 9), tl.load(row + 10)
        for layer in tl.static_range(L):
            ptrs = row + 15 + 4 * layer
            source_q = tl.load(ptrs).to(tl.pointer_type(DTYPE))
            target_q = tl.load(ptrs + 1).to(tl.pointer_type(DTYPE))
            source_k = tl.load(ptrs + 2).to(tl.pointer_type(DTYPE))
            target_k = tl.load(ptrs + 3).to(tl.pointer_type(DTYPE))
            tl.store(target_q + x, tl.load(source_q + x, x < QNUMS[layer], 0), x < QNUMS[layer])
            k = start * KNUMS[layer] + x
            tl.store(target_k + k, tl.load(source_k + k, x < count * KNUMS[layer], 0), x < count * KNUMS[layer])


def _graph_pointers(graph, stream):
    cached = getattr(graph, '_preparation_pointers', None)
    if cached is None:
        targets = [
            graph.meta,
            graph.phonemes,
            graph.text,
            graph.history,
            graph.output,
            graph.context,
            *graph.q,
            *graph.k,
        ]
        cached = (tuple(value.data_ptr() if value is not None else 0 for value in targets), targets, {})
        graph._preparation_pointers = cached
    pointers, targets, streams = cached
    if stream.cuda_stream not in streams:
        for value in targets:
            if value is not None:
                value.record_stream(stream)
        # Retain the stream object so its handle cannot be recycled while the
        # graph lives. Allocator stream associations persist until storage free.
        streams[stream.cuda_stream] = stream
    return pointers


def _index_pointers(index, stream):
    cached = getattr(index, '_preparation_pointers', None)
    if cached is None:
        cached = (index.positions.data_ptr(), index.count.data_ptr(), {})
        index._preparation_pointers = cached
    positions, count, streams = cached
    if stream.cuda_stream not in streams:
        index.positions.record_stream(stream)
        index.count.record_stream(stream)
        streams[stream.cuda_stream] = stream
    return positions, count


def prepare_readout_inputs(entries, fusion_entries=None):
    if not entries:
        return
    device = entries[0][0].meta.device
    stream = torch.cuda.current_stream(device)
    waited = set()
    layers = len(entries[0][4])
    row_width = 15 + 4 * layers + (6 if fusion_entries is not None else 0)
    if fusion_entries is not None:
        assert len(entries) == len(fusion_entries)
    fused_evidence = (
        fusion_entries is not None
        and len(entries) >= 4
        and all(getattr(entry[0], '_fused_evidence', False) for entry in entries)
    )
    if fused_evidence:
        row_width += 18
    rows, text, references = [], [], []
    cached_channels = os.environ.get('EASYMAGPIE_READOUT_POINTER_CACHE', '0') == '1'
    if cached_channels:
        from easymagpie_vllm_omni.readout_metadata import channel_pointers
    largest_phonemes = largest_text = work = 1
    qnums = tuple(q.numel() for q in entries[0][0].q)
    knums = tuple(k.size(1) * k.size(2) for k in entries[0][5])
    dtype = entries[0][4][0].dtype
    for ordinal, entry in enumerate(entries):
        graph, index, offset, nt, queries, keys, same, text_update, copy_channels = entry[:9]
        query_start, key_length = entry[9:] if len(entry) == 11 else (0, keys[0].size(0))
        previous = getattr(index, 'last_stream', None)
        if previous is not None and previous.cuda_stream != stream.cuda_stream and previous.cuda_stream not in waited:
            stream.wait_stream(previous)
            waited.add(previous.cuda_stream)
        static = _graph_pointers(graph, stream)
        positions, count_pointer = _index_pointers(index, stream)
        cap = graph.phonemes.numel()
        start = offset if same else 0
        count = key_length - offset if same else 0
        row = [
            static[0],
            positions,
            count_pointer,
            index.last_flag.data_ptr(),
            static[1],
            offset,
            nt,
            cap,
            int(getattr(index, 'pending', False)),
            start,
            count,
            int(copy_channels),
            static[2],
            len(text_update),
            row_width * len(entries) + len(text),
        ]
        if cached_channels:
            descriptors = channel_pointers(index, graph, queries, keys)
            for layer, ((q, k), (query_pointer, query_stride, key_pointer)) in enumerate(
                zip(zip(queries, keys), descriptors)
            ):
                row.extend(
                    (
                        query_pointer + query_start * query_stride,
                        static[6 + layer],
                        key_pointer,
                        static[6 + layers + layer],
                    )
                )
                references.extend((q, k))
        else:
            for layer, (q, k) in enumerate(zip(queries, keys)):
                row.extend(
                    (
                        q.data_ptr() + query_start * q.stride(0) * q.element_size(),
                        static[6 + layer],
                        k.data_ptr(),
                        static[6 + layers + layer],
                    )
                )
                references.extend((q, k))
        references.append(index.last_flag)
        if fusion_entries is not None:
            fused_graph, out, *_ = fusion_entries[ordinal]
            assert fused_graph is graph
            row.extend((static[3], static[4], static[0], static[2], static[5], out.data_ptr()))
            references.append(out)
        if fused_evidence:
            from easymagpie_vllm_omni.fused_evidence import _row

            row.extend(_row(graph, stream))
        rows.extend(row)
        text.extend(text_update)
        index.pending = False
        index.last_stream = stream
        largest_phonemes = max(largest_phonemes, cap)
        largest_text = max(largest_text, len(text_update))
        work = max(work, max(qnums), count * max(knums))
    recorded = set()
    for value in references:
        if id(value) not in recorded:
            value.record_stream(stream)
            recorded.add(id(value))
    table = torch.tensor(rows + text, dtype=torch.long, pin_memory=True).to(device, non_blocking=True)
    _prepare[(len(entries), triton.cdiv(work, 256))](
        table,
        ROW=row_width,
        L=layers,
        DTYPE={
            torch.bfloat16: tl.bfloat16,
            torch.float16: tl.float16,
            torch.float32: tl.float32,
            torch.float64: tl.float64,
        }[dtype],
        QNUMS=qnums,
        KNUMS=knums,
        BLOCK=256,
        BP=triton.next_power_of_2(largest_phonemes),
        BT=triton.next_power_of_2(largest_text),
        num_warps=4,
    )
    if fused_evidence:
        return (table, row_width, 15 + 4 * layers, 21 + 4 * layers)
    return (table, row_width, 15 + 4 * layers) if fusion_entries is not None else None
