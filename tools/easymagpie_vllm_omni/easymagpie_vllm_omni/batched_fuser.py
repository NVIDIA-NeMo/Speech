# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Batch the unchanged causal encoder math across independent requests.

Grouping by physical lexical capacity preserves each request's pooling width.
There is no cross-request attention, pooling, or temporal convolution.
"""
from collections import defaultdict
import torch
import torch.nn.functional as F
from easymagpie_vllm_omni.readout_kernels import grouped_attention


def fuse_batch(head, evidence, language, context, visible):
    # evidence[B,C,T,W], visible[B,T,W]. All normalization dimensions match NeMo.
    with torch.autocast(device_type='cuda', enabled=False):
        evidence = evidence.float()
        b, c, t, w = evidence.shape
        logits = head.mixture_logits.float()[None].expand(b, -1)
        if head.use_language_conditioning:
            logits = logits + head.language_mixture_logits.weight[language].float()[None]
        if context is not None:
            logits = logits + context.float()
        mixture = (logits.softmax(1)[:, :, None, None] * evidence).sum(1)
        values = F.layer_norm(evidence.permute(0, 2, 3, 1), (head.num_channels,))
        hidden = F.silu(F.linear(values, head.down.weight.float()))
        conditioning = logits - head.mixture_logits.float()[None]
        hidden = (hidden + F.linear(conditioning, head.down.weight.float())[:, None, None]) * visible[..., None]
        for block in head.encoder:
            norm = block['norm']
            normalized = F.layer_norm(hidden, (hidden.size(-1),), norm.weight.float(), norm.bias.float())
            pooled = (normalized * visible[..., None]).sum(2) / visible.sum(2).clamp_min(1)[..., None]
            normalized = normalized + F.linear(pooled, block['context'].weight.float())[:, :, None]
            normalized = (
                normalized.masked_fill(~visible[..., None], 0.0).permute(0, 2, 3, 1).reshape(b * w, hidden.size(-1), t)
            )
            conv = block['temporal']
            update = F.conv1d(
                F.pad(normalized, (conv.kernel_size[0] - 1, 0)),
                conv.weight.float(),
                conv.bias.float(),
                groups=conv.groups,
            )
            update = update.reshape(b, w, hidden.size(-1), t).permute(0, 3, 1, 2)
            hidden = (hidden + F.silu(update)) * visible[..., None]
        residual = F.linear(hidden, head.up.weight.float()).squeeze(-1)
        scores = mixture.clamp_min(1e-6).log() / head.log_temperature.float().clamp(-2.3, 2.3).exp() + residual
        scores = torch.cat((scores[..., :-1], scores[..., -1:] + head.blank_bias.float()), -1)
        valid = visible.any(-1, keepdim=True)
        scores = scores.masked_fill(~visible, -torch.inf).masked_fill(~valid, 0.0)
        return scores.softmax(-1).masked_fill(~visible, 0.0)


def _groups(graphs):
    groups = defaultdict(list)
    for graph in graphs:
        groups[(graph.text.numel(), graph.language)].append(graph)
    return groups


def warm_fuser_shapes(graphs, warmed):
    for (width, language), group in _groups(graphs).items():
        key = (len(group), width, language)
        if len(group) == 1 or key in warmed:
            continue
        h = group[0].head
        device = group[0].meta.device
        t = h.encoder_receptive_field + 1
        data = torch.zeros(len(group), h.num_channels, t, width + 1, device=device)
        mask = torch.zeros(len(group), t, width + 1, device=device, dtype=torch.bool)
        context = torch.zeros(len(group), h.num_channels, device=device) if h.use_context_conditioning else None
        for _ in range(3):
            fuse_batch(h, data, language, context, mask)
        warmed.add(key)


def fuse_cohort(graphs):
    outputs = {}
    for (width, language), group in _groups(graphs).items():
        h = group[0].head
        dense = []
        masks = []
        for g in group:
            evidence = collect_evidence(g)
            current = torch.cat((g.history, evidence), 1)
            dense.append(current)
            position, nt, _, _, _ = g.meta.unbind()
            physical = g.past + position
            visible = torch.cat(
                (
                    (g.text[None] <= physical[:, None]) & (g.text_index < nt),
                    torch.ones(physical.size(0), 1, device=physical.device, dtype=torch.bool),
                ),
                -1,
            )
            visible &= (current.sum(0).sum(-1) > 0)[:, None]
            masks.append(visible)
        if len(group) == 1:
            values = h._fuse_chunk(dense[0], language, group[0].context, masks[0])[-1:]
        else:
            context = torch.stack([g.context for g in group]) if h.use_context_conditioning else None
            values = fuse_batch(h, torch.stack(dense), language, context, torch.stack(masks))[:, -1]
        for g, current, value in zip(group, dense, values):
            g.history.copy_(current[:, -h.encoder_receptive_field :])
            outputs[id(g)] = value
    return [outputs[id(g)] for g in graphs]


def collect_evidence(self):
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
    return evidence
