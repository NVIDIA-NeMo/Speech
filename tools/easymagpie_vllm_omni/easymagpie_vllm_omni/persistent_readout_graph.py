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
        self.cohort_metadata = os.environ.get('EASYMAGPIE_COHORT_READOUT_METADATA', '0') == '1'
        self.cohort_stream = None

    def release(self, cache):
        graph = getattr(cache, 'persistent_graph', None)
        if graph is not None:
            self.free[cache.persistent_key].append(graph)
            cache.persistent_graph = None

    @torch.no_grad()
    def observe(self, queries, keys, offset, text_positions, phoneme_positions, language, cache, index):
        stream = self.cohort_stream or torch.cuda.current_stream(queries[0].device)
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
            if self.free[key]:
                graph = self.free[key].pop()
            elif self.fusion.chunked is not None:
                from easymagpie_vllm_omni.chunk_timestamp_head import GPU_CAPTURE_LOCK

                with GPU_CAPTURE_LOCK:
                    graph = _Step(self.head, queries, keys, key[:3], language)
            else:
                graph = _Step(self.head, queries, keys, key[:3], language)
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

    def observe_existing_single(
        self, queries, keys, start, key_length, offset, text_positions, language, cache, index
    ):
        """Reuse a prepared stream without allocating six input tensor views.

        Return None for initialization, resizing or unsupported layouts; the
        caller then uses the original complete observe path. Sources retain
        their original tensor ownership and are addressed with a row offset.
        """
        graph = getattr(cache, 'persistent_graph', None)
        if graph is None or not text_positions or index.last_observed != offset or key_length != offset + 1:
            return None
        nt = len(text_positions)
        np = index.upper_bound
        key = (_capacity(key_length), _capacity(nt), _capacity(np), language, queries[0].dtype)
        if cache.persistent_key != key:
            return None
        # Only immutable tuples owned by the observer are reusable. Their
        # tensor buffers have fixed metadata; writes change values, not layout.
        # Strong references prevent object identity recycling across requests.
        marker = getattr(cache, 'validated_single_layout', None)
        reusable = self.cohort_metadata and isinstance(queries, tuple) and isinstance(keys, tuple)
        hit = reusable and marker is not None and marker[0] is queries and marker[1] is keys and marker[2] is graph
        if not hit:
            if queries[0].dtype not in (torch.bfloat16, torch.float16, torch.float32):
                return None
            if len(queries) != len(graph.q) or len(keys) != len(graph.k):
                return None
            if any(
                q.dtype != queries[0].dtype
                or q.device != graph.meta.device
                or q.stride(1) != q.size(2)
                or q.stride(2) != 1
                or not 0 <= start < q.size(0)
                for q in queries
            ):
                return None
            if any(
                k.dtype != queries[0].dtype
                or k.device != graph.meta.device
                or not k.is_contiguous()
                or not offset < key_length <= k.size(0)
                for k in keys
            ):
                return None
            if reusable:
                marker = (queries, keys, graph, min(q.size(0) for q in queries), min(k.size(0) for k in keys))
                cache.validated_single_layout = marker
        elif not 0 <= start < marker[3] or not offset < key_length <= marker[4]:
            return None
        stream = self.cohort_stream or torch.cuda.current_stream(graph.meta.device)
        previous = getattr(graph, 'last_consumer_stream', None)
        if previous is not None and previous.cuda_stream != stream.cuda_stream:
            stream.wait_stream(previous)
        text_update = []
        if cache.graph_text_count != nt:
            text_update = list(text_positions)
            cache.graph_text_count = nt
        self.pending_inputs.append(
            (graph, index, offset, nt, queries, keys, True, text_update, True, start, key_length)
        )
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
            if self.cohort_metadata:
                stream = self.cohort_stream or torch.cuda.current_stream(pending[0][0].meta.device)
                for graph, *_ in pending:
                    graph.last_consumer_stream = stream
            else:
                for graph, *_ in pending:
                    graph.last_consumer_stream = torch.cuda.current_stream(graph.meta.device)
