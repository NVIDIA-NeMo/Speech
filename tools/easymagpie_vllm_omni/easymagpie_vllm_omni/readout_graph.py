# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay the complete single-frame readout, including composition, in one graph.

Only buffer capacities are specialized. Current physical position, consumed text
and phoneme counts, and new-phoneme identity are device inputs on every replay.
Invisible capacity padding never participates in attention, pooling, or routing.
"""
from __future__ import annotations

import weakref
from collections import OrderedDict

import torch
from easymagpie_vllm_omni.readout_kernels import grouped_attention


class ReadoutStepGraphs:
    def __init__(self, head):
        self.head = head
        self.graphs = OrderedDict()

    @torch.no_grad()
    def observe(self, queries, keys, offset, text_positions, phoneme_positions, language, cache):
        head = self.head
        nt, np = len(text_positions), len(phoneme_positions)
        capacities = (_capacity(keys[0].size(0)), _capacity(nt), _capacity(np))
        graph_key = capacities + (language, queries[0].dtype)
        if graph_key not in self.graphs:
            self.graphs[graph_key] = _Step(head, queries, keys, capacities, language)
            if len(self.graphs) > 16:
                self.graphs.popitem(last=False)
        graph = self.graphs[graph_key]
        self.graphs.move_to_end(graph_key)
        same_request = (
            graph.last_cache is not None and graph.last_cache() is cache and graph.last_position == offset - 1
        )
        for target, source in zip(graph.q, queries):
            target.copy_(source)
        for target, source in zip(graph.k, keys):
            if same_request:
                target[offset : source.size(0)].copy_(source[offset:])
            else:
                target[: source.size(0)].copy_(source)
        # These lists contain CPU metadata, never attention values. Retain their
        # device copies until new source positions are consumed.
        if cache.graph_text_count != nt:
            cache.graph_text = torch.tensor(text_positions, pin_memory=True, dtype=torch.long).to(
                device=queries[0].device, non_blocking=True
            )
            cache.graph_text_count = nt
        if cache.graph_phoneme_count != np:
            cache.graph_phonemes = torch.tensor(phoneme_positions, pin_memory=True, dtype=torch.long).to(
                device=queries[0].device, non_blocking=True
            )
            cache.graph_phoneme_count = np
        graph.text[:nt].copy_(cache.graph_text)
        if np:
            graph.phonemes[:np].copy_(cache.graph_phonemes)
        new_phoneme = bool(np and phoneme_positions[-1] == offset)
        graph.meta.copy_(
            torch.tensor([offset, nt, np, max(0, np - 1), int(new_phoneme)], dtype=torch.long, pin_memory=True),
            non_blocking=True,
        )
        conditioning_key = getattr(cache, 'conditioning_key', None)
        same_conditioning = same_request or (
            conditioning_key is not None and graph.conditioning_key == conditioning_key
        )
        if not same_conditioning:
            request = cache.prepared
            if graph.context is not None:
                graph.context.copy_(request.context_biases[0, : head.num_channels])
            if head.use_attention_composition:
                graph.weights.copy_(request.composition_head_weights[0])
                if head.num_layers > 2:
                    graph.path_weights.copy_(request.composition_path_weights[0])
                    for target, source in zip(graph.layer_weights, request.composition_layer_weights[0]):
                        target.copy_(source)
        graph.conditioning_key = conditioning_key
        if not same_request:
            graph.history.zero_()
            if cache.history is not None:
                old = cache.history
                graph.history[..., : old.size(-1) - 1].copy_(old[..., :-1])
                graph.history[..., -1].copy_(old[..., -1])
            for index, target in enumerate(graph.routes):
                target.zero_()
                if index < len(cache.routes):
                    old = cache.routes[index]
                    target[:, : old.size(1), : old.size(2)].copy_(old)
        graph.graph.replay()
        graph.last_position = offset
        graph.last_cache = weakref.ref(cache)
        cache.routes = [p[:, :np, :nt].clone() for p in graph.routes]
        cache.history = torch.cat((graph.history[..., :nt], graph.history[..., -1:]), -1)
        return torch.cat((graph.output[:nt], graph.output[-1:]), -1)


def _capacity(size):
    return max(16, 1 << (max(1, size) - 1).bit_length())


class _Step:
    def __init__(self, head, queries, keys, capacities, language):
        self.head, self.language = head, language
        nk, nt, np = capacities
        self.q = tuple(torch.zeros_like(q) for q in queries)
        self.k = tuple(k.new_zeros(nk, k.size(1), k.size(2)) for k in keys)
        device = queries[0].device
        self.meta = torch.zeros(5, device=device, dtype=torch.long)
        self.text = torch.zeros(nt, device=device, dtype=torch.long)
        self.phonemes = torch.zeros(np, device=device, dtype=torch.long)
        self.text_index = torch.arange(nt, device=device)
        self.phoneme_index = torch.arange(np, device=device)
        self.past = torch.arange(-head.encoder_receptive_field, 1, device=device)
        self.context = torch.zeros(head.num_channels, device=device) if head.use_context_conditioning else None
        self.weights = torch.zeros_like(head.composition_head_logits) if head.use_attention_composition else None
        self.path_weights = (
            torch.zeros_like(head.composition_path_logits)
            if head.use_attention_composition and head.num_layers > 2
            else None
        )
        self.layer_weights = (
            [
                torch.zeros(head.composition_num_routes, index + 2, device=device)
                for index in range(max(0, head.num_layers - 2))
            ]
            if head.use_attention_composition
            else []
        )
        self.routes = (
            [torch.zeros(head.composition_num_routes, np, nt, device=device) for _ in range(head.num_layers - 1)]
            if head.use_attention_composition
            else []
        )
        self.history = torch.zeros(head.num_channels, head.encoder_receptive_field, nt + 1, device=device)
        self.conditioning_key = None
        self.last_position = None
        self.last_cache = None
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._forward()
        torch.cuda.current_stream(device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self._forward()
        torch.cuda.current_stream(device).wait_stream(stream)

    def _forward(self):
        head = self.head
        position, nt, np, pindex, is_phoneme = self.meta.unbind()
        text_visible = self.text_index < nt
        phoneme_visible = self.phoneme_index < np
        direct, composed, previous = [], [], []
        for index, (q, k) in enumerate(zip(self.q, self.k)):
            probabilities = grouped_attention(q, k, start_position=self.meta)
            lexical = probabilities.index_select(-1, self.text) * text_visible
            direct.append(torch.cat((lexical, (1 - lexical.sum(-1, keepdim=True)).clamp_min(0)), -1))
            if not head.use_attention_composition:
                continue
            routes = torch.einsum('hqt,rh->rqt', lexical, self.weights[index, 0])
            if index:
                lower = (
                    previous[0]
                    if index == 1
                    else sum(
                        self.layer_weights[index - 2][:, ordinal, None, None] * values
                        for ordinal, values in enumerate(previous)
                    )
                )
                pattn = probabilities.index_select(-1, self.phonemes) * phoneme_visible
                indirect = torch.einsum('hqp,rh->rqp', pattn, self.weights[index, 1]) @ lower
                composed.append(torch.cat((indirect, (1 - indirect.sum(-1, keepdim=True)).clamp_min(0)), -1))
                if index + 1 == head.num_layers:
                    continue
                gate = self.path_weights[index - 1, :, None, None]
                routes = (1 - gate) * routes + gate * indirect
            pmap = self.routes[index]
            which = pindex.reshape(1)
            pmap.index_copy_(1, which, torch.where(is_phoneme.bool(), routes, pmap.index_select(1, which)))
            previous.append(pmap)
        evidence = torch.cat(direct + composed, 0)
        if head.readout_type == 'causal_encoder':
            dense = torch.cat((self.history, evidence), 1)
            physical = self.past + position
            visible = torch.cat(
                (
                    (self.text[None] <= physical[:, None]) & text_visible,
                    torch.ones(physical.size(0), 1, device=physical.device, dtype=torch.bool),
                ),
                -1,
            )
            visible &= (dense.sum(0).sum(-1) > 0)[:, None]
            output = head._fuse_chunk(dense, self.language, self.context, visible)[-1]
            self.history.copy_(dense[:, -head.encoder_receptive_field :])
        else:
            visible = torch.cat((text_visible, torch.ones(1, device=position.device, dtype=torch.bool)))[None]
            output = head._fuse_chunk(evidence, self.language, self.context, visible)[-1]
        return output
