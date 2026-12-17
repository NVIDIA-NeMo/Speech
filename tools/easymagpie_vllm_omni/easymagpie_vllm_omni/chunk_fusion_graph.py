# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Owned, bounded CUDA graphs for independent causal timestamp windows."""
from collections import OrderedDict

import torch
import triton
import triton.language as tl


class ChunkFusionCache:
    def __init__(self, head, maximum=64):
        self.head = head
        self.maximum = maximum
        self.graphs = OrderedDict()
        self.retired = []
        self.stats = dict(hits=0, misses=0, rows=0, padded_rows=0)

    def run(self, windows, language, last):
        count = len(windows)
        bucket = triton.next_power_of_2(count)
        width = windows[0].data.size(-1)
        key = (bucket, width, language, last)
        stream = torch.cuda.current_stream(windows[0].data.device)
        pointers = [count]
        owned = set()
        for window in windows:
            for name in ('data', 'context', 'meta', 'text'):
                tensor = getattr(window, name)
                identity = id(tensor)
                if identity not in owned:
                    tensor.record_stream(stream)
                    owned.add(identity)
                pointers.append(tensor.data_ptr() + window.row * tensor.stride(0) * tensor.element_size())
        pointers.extend([0] * (4 * (bucket - count)))
        host = torch.tensor(pointers, dtype=torch.long, pin_memory=True)
        if key not in self.graphs:
            self.graphs[key] = _ChunkFusion(self.head, bucket, width, language, last, host)
            self.stats['misses'] += 1
            if len(self.graphs) > self.maximum:
                self.retired.append(self.graphs.popitem(last=False)[1])
        else:
            self.stats['hits'] += 1
        graph = self.graphs[key]
        self.graphs.move_to_end(key)
        graph.pointers.copy_(host, non_blocking=True)
        graph.graph.replay()
        self.stats['rows'] += count
        self.stats['padded_rows'] += bucket
        return graph.output[:count]

    def complete(self):
        # Called only after the head-stream event and all D2H copies complete.
        self.retired.clear()


class _ChunkFusion:
    def __init__(self, head, batch, width, language, last, pointers):
        self.head, self.language, self.last = head, language, last
        device = next(head.parameters()).device
        channels, receptive = head.num_channels, head.encoder_receptive_field
        self.data = torch.empty(batch, channels, receptive + 1, width, device=device)
        self.context = torch.empty(batch, channels, device=device)
        self.meta = torch.empty(batch, 5, dtype=torch.long, device=device)
        self.text = torch.empty(batch, width - 1, dtype=torch.long, device=device)
        self.past = torch.arange(-receptive, 1, device=device)
        self.words = torch.arange(width - 1, device=device)
        self.pointers = torch.empty(1 + batch * 4, dtype=torch.long, device=device)
        self.pointers.copy_(pointers, non_blocking=True)
        for _ in range(3):
            self.forward()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream(device)):
            self.output = self.forward()

    def forward(self):
        from easymagpie_vllm_omni.compiled_readout_fusion import compiled_fusion, compiled_last_fusion

        batch, channels, frames, width = self.data.shape
        block = max(256, triton.next_power_of_2(max(channels, width, 5)))
        _gather_windows[(batch, triton.cdiv(channels * frames * width, block))](
            self.pointers,
            self.data,
            self.context,
            self.meta,
            self.text,
            C=channels,
            T=frames,
            W=width,
            BLOCK=block,
        )
        function = compiled_last_fusion if self.last else compiled_fusion
        return function(self.head, self.data, self.context, self.meta, self.text, self.past, self.words, self.language)


@triton.jit
def _gather_windows(
    TABLE, DATA, CONTEXT, META, TEXT, C: tl.constexpr, T: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    valid = row < tl.load(TABLE)
    table = TABLE + 1 + row * 4
    source = tl.load(table, valid, 0).to(tl.pointer_type(tl.float32))
    x = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(source + x, valid & (x < C * T * W), 0.0)
    tl.store(DATA + row * C * T * W + x, values, x < C * T * W)
    if tl.program_id(1) == 0:
        z = tl.arange(0, BLOCK)
        context = tl.load(table + 1, valid, 0).to(tl.pointer_type(tl.float32))
        meta = tl.load(table + 2, valid, 0).to(tl.pointer_type(tl.int64))
        text = tl.load(table + 3, valid, 0).to(tl.pointer_type(tl.int64))
        tl.store(CONTEXT + row * C + z, tl.load(context + z, valid & (z < C), 0.0), z < C)
        tl.store(META + row * 5 + z, tl.load(meta + z, valid & (z < 5), 0), z < 5)
        tl.store(TEXT + row * (W - 1) + z, tl.load(text + z, valid & (z < W - 1), 0), z < W - 1)
