# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Persistent per-stream GPU history; cohort graph replay and batched posterior gather."""
from __future__ import annotations

import os
from collections import OrderedDict, defaultdict

import torch
import triton
import triton.language as tl
from easymagpie_vllm_omni.batched_readout_fusion import BatchedReadoutFusion
from easymagpie_vllm_omni.batched_readout_fusion import EvidenceStep as _Step
from easymagpie_vllm_omni.readout_graph import _capacity


@triton.jit
def _gather(TABLE, OUT, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x = tl.arange(0, BLOCK)
    p = tl.load(TABLE + row * 4).to(tl.pointer_type(tl.float32))
    target = tl.load(TABLE + row * 4 + 1).to(tl.pointer_type(tl.float32))
    nt = tl.load(TABLE + row * 4 + 2)
    cap = tl.load(TABLE + row * 4 + 3)
    value = tl.load(p + tl.where(x < nt, x, cap), x <= nt, 0.0)
    tl.store(target + x, value, x <= nt)


class PersistentReadoutStepGraphs:
    def __init__(self, head):
        self.fusion = BatchedReadoutFusion(head)
        from easymagpie_vllm_omni.compiled_readout_fusion import prewarm_compiled_fusion

        prewarm_compiled_fusion(head)
        self.head = head
        self.free = defaultdict(list)
        self.cohorts = OrderedDict()
        self.defer = False
        self.pending = []
        self.capture_supported = True
        self.retired = []
        self.pending_inputs = []

    def release(self, cache):
        graph = getattr(cache, 'persistent_graph', None)
        if graph is not None:
            self.free[cache.persistent_key].append(graph)
            cache.persistent_graph = None

    @torch.no_grad()
    def observe(self, queries, keys, offset, text_positions, phoneme_positions, language, cache, index):
        stream = torch.cuda.current_stream(queries[0].device)
        previous_stream = getattr(index, 'last_stream', None)
        if previous_stream is not None and previous_stream.cuda_stream != stream.cuda_stream:
            stream.wait_stream(previous_stream)
        nt = len(text_positions)
        np = index.upper_bound
        key = (_capacity(keys[0].size(0)), _capacity(nt), _capacity(np), language, queries[0].dtype)
        previous = getattr(cache, 'persistent_graph', None)
        same = previous is not None and cache.persistent_key == key
        if same:
            graph = previous
        else:
            graph = self.free[key].pop() if self.free[key] else _Step(self.head, queries, keys, key[:3], language)
            graph_stream = getattr(graph, 'last_consumer_stream', None)
            if graph_stream is not None and graph_stream.cuda_stream != stream.cuda_stream:
                stream.wait_stream(graph_stream)
            graph.history.zero_()
            if cache.history is not None:
                old = cache.history
                graph.history[..., : old.size(-1) - 1].copy_(old[..., :-1])
                graph.history[..., -1].copy_(old[..., -1])
            for i, target in enumerate(graph.routes):
                target.zero_()
                if i < len(cache.routes):
                    old = cache.routes[i]
                    target[:, : old.size(1), : old.size(2)].copy_(old)
            for target, source in zip(graph.k, keys):
                target[: source.size(0)].copy_(source)
            graph.text.zero_()
            graph.phonemes.zero_()
            if graph.context is not None:
                graph.context.copy_(cache.prepared.context_biases[0, : self.head.num_channels])
            graph.weights.copy_(cache.prepared.composition_head_weights[0])
            if self.head.num_layers > 2:
                graph.path_weights.copy_(cache.prepared.composition_path_weights[0])
                for target, source in zip(graph.layer_weights, cache.prepared.composition_layer_weights[0]):
                    target.copy_(source)
            if previous is not None:
                self.free[cache.persistent_key].append(previous)
            cache.persistent_graph = graph
            cache.persistent_key = key
        copy_channels = all(
            value.is_contiguous() and value.dtype == queries[0].dtype for value in (*queries, *keys)
        ) and queries[0].dtype in (torch.bfloat16, torch.float16, torch.float32)
        if not copy_channels:
            for target, source in zip(graph.q, queries):
                target.copy_(source)
            if same:
                for target, source in zip(graph.k, keys):
                    target[offset : source.size(0)].copy_(source[offset:])
        text_update = []
        if not same or cache.graph_text_count != nt:
            text_update = list(text_positions)
            cache.graph_text_count = nt
        if index.last_observed != offset:
            raise ValueError('Readout metadata must describe the current causal observation')
        self.pending_inputs.append((graph, index, offset, nt, queries, keys, same, text_update, copy_channels))
        # Retain views of persistent state, with no clone or host predicate.
        # Keep persistent tensors; materialize logical views only on fallback.
        cache.routes = graph.routes
        cache.history = graph.history
        out = graph.history.new_empty(nt + 1)
        self.pending.append((graph, out, nt, cache, np))
        if not self.defer:
            self.flush()
        return out

    def flush(self):
        pending, self.pending = self.pending, []
        inputs, self.pending_inputs = self.pending_inputs, []
        shared_table = None
        if inputs:
            from easymagpie_vllm_omni.batched_readout_inputs import prepare_readout_inputs

            assert len(inputs) == len(pending)
            pairs = sorted(zip(inputs, pending), key=lambda pair: (pair[1][0].text.numel() + 1, pair[1][0].language))
            inputs, pending = map(list, zip(*pairs))
            shared_table = prepare_readout_inputs(inputs, pending)
        if pending:
            self.fusion.run(pending, shared_table)
            for graph, *_ in pending:
                graph.last_consumer_stream = torch.cuda.current_stream(graph.meta.device)
