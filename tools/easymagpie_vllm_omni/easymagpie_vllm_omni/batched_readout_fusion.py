# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent attention graphs feeding a single graph for each encoder batch.

All captured encoder inputs have dedicated persistent storage. Raw-pointer
gathers/scatters explicitly retain tensors on their consuming CUDA stream.
"""

import os
from collections import OrderedDict, defaultdict

import torch
import triton
import triton.language as tl
from easymagpie_vllm_omni.batched_fuser import collect_evidence, fuse_batch
from easymagpie_vllm_omni.readout_graph import _Step as NativeStep


class EvidenceStep(NativeStep):
    def __init__(self, head, queries, keys, capacities, language):
        from easymagpie_vllm_omni.fused_evidence import supported

        super().__init__(head, queries, keys, capacities, language)
        self._fused_evidence = supported(head, queries)

    def _forward(self):
        return collect_evidence(self)


@triton.jit
def _prepare(
    TABLE,
    DATA,
    CONTEXT,
    META,
    TEXT,
    C: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
    ROW: tl.constexpr,
    MIXED: tl.constexpr = False,
    SRC_FIELD: tl.constexpr = 16,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    x = tile * BLOCK + tl.arange(0, BLOCK)
    t = TABLE + row * ROW
    history = tl.load(t).to(tl.pointer_type(tl.float32))
    evidence = tl.load(t + 1).to(tl.pointer_type(tl.float32))
    metadata = tl.load(t + 2).to(tl.pointer_type(tl.int64))
    text = tl.load(t + 3).to(tl.pointer_type(tl.int64))
    context = tl.load(t + 4).to(tl.pointer_type(tl.float32))
    source_width = tl.load(t + SRC_FIELD) + 1 if MIXED else W
    channel = x // ((R + 1) * W)
    time = x // W % (R + 1)
    word = x % W
    source_word = tl.where(word == W - 1, source_width - 1, word)
    valid_word = (word < source_width - 1) | (word == W - 1)
    a = tl.load(
        history + channel * R * source_width + time * source_width + source_word,
        (x < C * (R + 1) * W) & (time < R) & valid_word,
        0.0,
    )
    b = tl.load(evidence + channel * source_width + source_word, (x < C * (R + 1) * W) & (time == R) & valid_word, 0.0)
    tl.store(DATA + row * C * (R + 1) * W + x, tl.where(time < R, a, b), x < C * (R + 1) * W)
    if tile == 0:
        z = tl.arange(0, BLOCK)
        tl.store(META + row * 5 + z, tl.load(metadata + z, z < 5, 0), z < 5)
        tl.store(TEXT + row * (W - 1) + z, tl.load(text + z, (z < W - 1) & (z < source_width - 1), 0), z < W - 1)
        tl.store(CONTEXT + row * C + z, tl.load(context + z, z < C, 0.0), z < C)


@triton.jit
def _scatter(
    TABLE,
    DATA,
    OUTPUT,
    META,
    C: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
    ROW: tl.constexpr,
    MIXED: tl.constexpr = False,
    SRC_FIELD: tl.constexpr = 16,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    x = tile * BLOCK + tl.arange(0, BLOCK)
    t = TABLE + row * ROW
    history = tl.load(t).to(tl.pointer_type(tl.float32))
    target = tl.load(t + 5).to(tl.pointer_type(tl.float32))
    source_width = tl.load(t + SRC_FIELD) + 1 if MIXED else W
    c = x // (R * source_width)
    time = x // source_width % R
    word = x % source_width
    source_word = tl.where(word == source_width - 1, W - 1, word)
    value = tl.load(
        DATA + row * C * (R + 1) * W + c * (R + 1) * W + (time + 1) * W + source_word, x < C * R * source_width, 0.0
    )
    tl.store(history + x, value, x < C * R * source_width)
    if tile == 0:
        z = tl.arange(0, BLOCK)
        nt = tl.load(META + row * 5 + 1)
        p = tl.load(OUTPUT + row * W + tl.where(z < nt, z, W - 1), z <= nt, 0.0)
        tl.store(target + z, p, z <= nt)


class _Fusion:
    def __init__(self, head, batch, width, language, device):
        self.head = head
        self.batch = batch
        self.width = width
        self.language = language
        c = head.num_channels
        r = head.encoder_receptive_field
        self.data = torch.zeros(batch, c, r + 1, width, device=device)
        self.context = torch.zeros(batch, c, device=device)
        self.meta = torch.zeros(batch, 5, device=device, dtype=torch.long)
        self.text = torch.zeros(batch, width - 1, device=device, dtype=torch.long)
        self.past = torch.arange(-r, 1, device=device)
        self.words = torch.arange(width - 1, device=device)
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                self.forward()
        torch.cuda.current_stream(device).wait_stream(self.stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.output = self.forward()
        torch.cuda.current_stream(device).wait_stream(self.stream)

    def forward(self):
        from easymagpie_vllm_omni.compiled_readout_fusion import (
            compiled_fusion,
            compiled_last_fusion,
            last_fusion_supported,
        )

        function = compiled_last_fusion if self.batch >= 4 and last_fusion_supported(self.head) else compiled_fusion
        return function(self.head, self.data, self.context, self.meta, self.text, self.past, self.words, self.language)


class BatchedReadoutFusion:
    def __init__(self, head):
        self.head = head
        self.chunked = None
        if os.environ.get('EASYMAGPIE_CHUNK_TIMESTAMP_HEAD') == '1':
            from easymagpie_vllm_omni.chunk_timestamp_head import ChunkedTimestampHead

            self.chunked = ChunkedTimestampHead(head)
        self.max_graphs = max(1, int(os.environ.get('EASYMAGPIE_READOUT_GRAPH_CACHE', '128')))
        self.graphs = OrderedDict()
        self.retired = []
        self.evidence_streams = {}

    def _replay_evidence(self, pending, shared_table=None):
        fused = (
            [entry for entry in pending if getattr(entry[0], '_fused_evidence', False)] if len(pending) >= 4 else []
        )
        if fused:
            from easymagpie_vllm_omni.fused_evidence import run

            run(
                fused,
                (
                    shared_table
                    if shared_table is not None and len(shared_table) == 4 and len(fused) == len(pending)
                    else None
                ),
            )
            pending = [entry for entry in pending if not getattr(entry[0], '_fused_evidence', False)]
        if not pending:
            return
        if len(pending) < 4:
            for graph, *_ in pending:
                graph.graph.replay()
            return
        device = pending[0][0].meta.device
        current = torch.cuda.current_stream(device)
        key = str(device)
        if key not in self.evidence_streams:
            self.evidence_streams[key] = [torch.cuda.Stream(device=device) for _ in range(4)]
        streams = self.evidence_streams[key]
        from easymagpie_vllm_omni.batched_readout_inputs import _graph_pointers

        for ordinal, stream in enumerate(streams):
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for graph, *_ in pending[ordinal :: len(streams)]:
                    _graph_pointers(graph, stream)
                    graph.graph.replay()
        for stream in streams:
            current.wait_stream(stream)

    def run(self, pending, shared_table=None):
        if self.chunked is not None:
            return self.chunked.capture(self, pending, shared_table)
        groups = defaultdict(list)
        merged_width = _merged_width(pending, shared_table)
        mixed = merged_width is not None
        if mixed:
            groups[(merged_width, pending[0][0].language)] = pending
        else:
            for entry in pending:
                graph, out, nt, cache, np = entry
                groups[(graph.text.numel() + 1, graph.language)].append(entry)
        self._replay_evidence(pending, shared_table)
        self.retired = [(event, obj) for event, obj in self.retired if not event.query()]
        group_start = 0
        for (width, language), entries in groups.items():
            key = (len(entries), width, language)
            device = entries[0][0].meta.device
            if key not in self.graphs:
                self.graphs[key] = _Fusion(self.head, len(entries), width, language, device)
                if len(self.graphs) > self.max_graphs:
                    _, old = self.graphs.popitem(last=False)
                    event = torch.cuda.Event()
                    event.record(torch.cuda.current_stream(device))
                    self.retired.append((event, old))
            fusion = self.graphs[key]
            self.graphs.move_to_end(key)
            table = []
            stream = torch.cuda.current_stream(device)
            if shared_table is None:
                for graph, out, nt, cache, np in entries:
                    for value in [graph.history, graph.output, graph.meta, graph.text, graph.context, out]:
                        if value is not None:
                            value.record_stream(stream)
                    table.append(
                        [
                            graph.history.data_ptr(),
                            graph.output.data_ptr(),
                            graph.meta.data_ptr(),
                            graph.text.data_ptr(),
                            graph.context.data_ptr(),
                            out.data_ptr(),
                        ]
                    )
                host = torch.tensor(table, dtype=torch.long, pin_memory=True)
                metadata = host.to(device, non_blocking=True)
                row_width = 6
            else:
                shared, row_width, fusion_offset = shared_table[:3]
                metadata = shared[group_start * row_width + fusion_offset :]
                group_start += len(entries)
            c = self.head.num_channels
            r = self.head.encoder_receptive_field
            block = max(256, triton.next_power_of_2(max(width, c, 5)))
            _prepare[(len(entries), triton.cdiv(c * (r + 1) * width, block))](
                metadata,
                fusion.data,
                fusion.context,
                fusion.meta,
                fusion.text,
                C=c,
                R=r,
                W=width,
                BLOCK=block,
                ROW=row_width,
                MIXED=mixed,
            )
            fusion.graph.replay()
            _scatter[(len(entries), triton.cdiv(c * r * width, block))](
                metadata,
                fusion.data,
                fusion.output,
                fusion.meta,
                C=c,
                R=r,
                W=width,
                BLOCK=block,
                ROW=row_width,
                MIXED=mixed,
            )
            for graph, out, nt, cache, np in entries:
                cache.history = graph.history


def _merged_width(pending, shared_table):
    """Bound padding so a long request cannot inflate an entire short cohort."""
    if len(pending) < 4 or shared_table is None or len(shared_table) != 4:
        return None
    if len({entry[0].language for entry in pending}) != 1:
        return None
    widths = [entry[0].text.numel() + 1 for entry in pending]
    width = max(widths)
    return width if width * len(widths) <= 2 * sum(widths) else None
