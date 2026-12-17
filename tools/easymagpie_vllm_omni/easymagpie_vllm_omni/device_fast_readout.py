# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Incremental, passive implementation of the native learned attention readout.

CPU metadata describes physical positions; no GPU predicate is read back during
collection/composition/fusion. Only the final posterior crosses the wire. Native
learned fusion is reused, with its exact finite physical receptive field.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from easymagpie_vllm_omni.readout_graph import ReadoutStepGraphs
from easymagpie_vllm_omni.readout_kernels import grouped_attention


class DeviceAwareFastCausalReadout:
    def __init__(self, readout, runtime):
        if readout.qk_adapters:
            raise ValueError('Fast readout requires unadapted native Q/K')
        self.readout, self.runtime = readout, runtime
        self.fusion = _FusionGraphs(readout)
        self.step_graphs = ReadoutStepGraphs(readout)
        from easymagpie_vllm_omni.persistent_readout_graph import PersistentReadoutStepGraphs

        self.device_step_graphs = PersistentReadoutStepGraphs(readout)

    @torch.no_grad()
    def observe_existing_single(
        self, queries, keys, *, start, key_length, offset, text_positions, language, cache, device_phonemes
    ):
        if (
            device_phonemes is None
            or cache.prepared is None
            or cache.language != language
            or cache.last_position != offset - 1
        ):
            return None
        language_id = self.readout.language_index(language) if self.readout.use_language_conditioning else 0
        result = self.device_step_graphs.observe_existing_single(
            queries, keys, start, key_length, offset, text_positions, language_id, cache, device_phonemes
        )
        if result is not None:
            cache.last_position = offset
            cache.device_route_bound = True
        return result

    @torch.no_grad()
    def observe(
        self,
        queries,
        keys,
        *,
        offset,
        text_positions,
        phoneme_positions,
        context,
        language,
        cache,
        device_phonemes=None,
    ):
        """Consume each physical query once, including text warmup before audio."""
        if device_phonemes is None and getattr(cache, 'device_route_bound', False):
            graph = getattr(cache, 'persistent_graph', None)
            previous_stream = getattr(graph, 'last_consumer_stream', None)
            current_stream = torch.cuda.current_stream(queries[0].device)
            if previous_stream is not None and previous_stream.cuda_stream != current_stream.cuda_stream:
                current_stream.wait_stream(previous_stream)
            self.device_step_graphs.release(cache)
            if cache.history is not None and cache.history.size(-1) != cache.graph_text_count + 1:
                cache.history = torch.cat((cache.history[..., : cache.graph_text_count], cache.history[..., -1:]), -1)

            # A multi-query fallback supplies explicit consumed positions. Trim
            # capacity-only rows before invoking the unchanged native fallback.
            cache.routes = [p[:, : len(phoneme_positions), : cache.graph_text_count].clone() for p in cache.routes]
            cache.device_route_bound = False
        head = self.readout
        length, device = queries[0].size(0), queries[0].device
        if not text_positions:
            return None
        first = max(offset, text_positions[0])
        if first >= offset + length:
            return None
        if cache.last_position is not None and first != cache.last_position + 1:
            raise ValueError('Fast readout requires contiguous physical observations')
        if cache.prepared is not None and cache.language != language:
            raise ValueError('Language changed within a readout stream')
        if cache.prepared is None:
            turn = self.runtime.AttentionAlignmentTurn(
                0,
                torch.empty(0, device=device, dtype=torch.long),
                torch.tensor(text_positions, device=device),
                torch.empty(0, device=device, dtype=torch.long),
                language=language,
            )
            cache.prepared = head.prepare_request(self.runtime.AttentionReadoutRequest([turn], text_context=context))
            cache.language = language
        # Queries before the first text key cannot contribute direct evidence.
        # Retain any earlier new phoneme query needed for composed routes, and
        # keep all physical K positions in the softmax denominator.
        earliest = min([first] + [p for p in phoneme_positions if offset <= p < offset + length])
        if earliest > offset:
            queries = tuple(q[earliest - offset :] for q in queries)
            length -= earliest - offset
            offset = earliest
        request = cache.prepared
        if queries[0].is_cuda and length == 1 and head.readout_type == 'causal_encoder':
            language_id = head.language_index(language) if head.use_language_conditioning else 0
            if device_phonemes is not None:
                values = self.device_step_graphs.observe(
                    queries, keys, offset, text_positions, phoneme_positions, language_id, cache, device_phonemes
                )
                cache.device_route_bound = True
            else:
                values = self.step_graphs.observe(
                    queries, keys, offset, text_positions, phoneme_positions, language_id, cache
                )
            cache.last_position = offset
            return values
        text = torch.tensor(text_positions, device=device, dtype=torch.long)
        phonemes = torch.tensor(phoneme_positions, device=device, dtype=torch.long)
        new_p = [p for p in phoneme_positions if offset <= p < offset + length]
        new_indices = torch.tensor([phoneme_positions.index(p) for p in new_p], device=device, dtype=torch.long)
        new_queries = torch.tensor([p - offset for p in new_p], device=device, dtype=torch.long)
        current = slice(first - offset, length)
        direct, composed, previous = [], [], []
        for index, (q, k) in enumerate(zip(queries, keys)):
            probabilities = grouped_attention(q, k, start_position=offset)
            lexical = probabilities.index_select(-1, text)
            selected = lexical[:, current]
            direct.append(torch.cat((selected, (1.0 - selected.sum(-1, keepdim=True)).clamp_min(0)), -1))
            if not head.use_attention_composition:
                continue
            weights = request.composition_head_weights[0][index]
            routes = torch.einsum('hqt,rh->rqt', lexical, weights[0])
            if index:
                if index == 1:
                    lower = previous[0]
                else:
                    mix = request.composition_layer_weights[0][index - 2]
                    lower = sum(mix[:, j, None, None] * p for j, p in enumerate(previous))
                p_attn = torch.einsum('hqp,rh->rqp', probabilities.index_select(-1, phonemes), weights[1])
                indirect = p_attn @ lower
                selected = indirect[:, current]
                composed.append(torch.cat((selected, (1.0 - selected.sum(-1, keepdim=True)).clamp_min(0)), -1))
                if index + 1 == head.num_layers:
                    continue
                gate = request.composition_path_weights[0][index - 1][:, None, None]
                routes = (1.0 - gate) * routes + gate * indirect
            old = cache.routes[index] if index < len(cache.routes) else None
            pmap = routes.new_zeros(head.composition_num_routes, len(phoneme_positions), len(text_positions))
            if old is not None:
                pmap[:, : old.size(1), : old.size(2)] = old
            if new_p:
                pmap.index_copy_(1, new_indices, routes.index_select(1, new_queries))
            previous.append(pmap)
        cache.routes = previous
        evidence = torch.cat(direct + composed, 0)
        context_bias = request.context_biases[0, : head.num_channels] if head.use_context_conditioning else None
        language_id = head.language_index(language) if head.use_language_conditioning else 0
        if head.readout_type == 'causal_encoder':
            receptive = head.encoder_receptive_field
            history = evidence.new_zeros(head.num_channels, receptive, evidence.size(-1))
            if cache.history is not None:
                old = cache.history
                history[..., : old.size(-1) - 1] = old[..., :-1]
                history[..., -1] = old[..., -1]
            dense = torch.cat((history, evidence), 1)
            physical = torch.arange(first - receptive, offset + length, device=device)
            visible = torch.cat(
                (text[None] <= physical[:, None], torch.ones_like(physical[:, None], dtype=torch.bool)), -1
            )
            visible &= (dense.sum(0).sum(-1) > 0)[:, None]
            if self.device_step_graphs.fusion.chunked is not None:
                cache.history = dense[:, -receptive:] if receptive else dense[:, :0]
                cache.last_position = offset + length - 1
                return None
            values = self.fusion(dense, language_id, context_bias, visible)[receptive:]
            cache.history = dense[:, -receptive:] if receptive else dense[:, :0]
        else:
            values = head._fuse_chunk(evidence, language_id, context_bias)
        cache.last_position = offset + length - 1
        return values[-1]


@dataclass
class FastReadoutCache:
    conditioning_key: object = None
    prepared: object = None
    history: torch.Tensor | None = None
    routes: list = field(default_factory=list)
    language: str | None = None
    last_position: int | None = None
    graph_text: torch.Tensor | None = None
    graph_phonemes: torch.Tensor | None = None
    graph_text_count: int = 0
    graph_phoneme_count: int = 0


class _FusionGraphs:
    """Bucket only the lexical width; invisible padding contributes no mass.

    All requests share immutable weights and this serial GPU execution buffer;
    stream-specific composition/encoder history remains in FastReadoutCache.
    CUDA graph replay replaces dozens of tiny learned-fusion kernel launches.
    """

    def __init__(self, head):
        self.head, self.graphs = head, {}

    def __call__(self, dense, language, context, visible):
        head = self.head
        if not dense.is_cuda:
            return head._fuse_chunk(dense, language, context, visible)
        width = dense.size(-1)
        capacity = max(16, 1 << (width - 1).bit_length())
        key = (capacity, dense.size(1), language, context is not None)
        if key not in self.graphs:
            data = dense.new_zeros(dense.size(0), dense.size(1), capacity)
            mask = torch.zeros(dense.size(1), capacity, device=dense.device, dtype=torch.bool)
            bias = None if context is None else context.new_zeros(context.shape)
            # Initialization/capture never advances a request's causal cache.
            stream = torch.cuda.Stream(device=dense.device)
            stream.wait_stream(torch.cuda.current_stream(dense.device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    head._fuse_chunk(data, language, bias, mask)
            torch.cuda.current_stream(dense.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = head._fuse_chunk(data, language, bias, mask)
            torch.cuda.current_stream(dense.device).wait_stream(stream)
            if len(self.graphs) >= 16:
                self.graphs.pop(next(iter(self.graphs)))
            self.graphs[key] = data, mask, bias, output, graph
        data, mask, bias, output, graph = self.graphs[key]
        data.zero_()
        mask.zero_()
        data[..., : width - 1].copy_(dense[..., :-1])
        data[..., -1].copy_(dense[..., -1])
        mask[..., : width - 1].copy_(visible[..., :-1])
        mask[..., -1].copy_(visible[..., -1])
        if bias is not None:
            bias.copy_(context)
        graph.replay()
        # A fresh tensor is required: the next request reuses graph outputs.
        return torch.cat((output[..., : width - 1], output[..., -1:]), -1)
