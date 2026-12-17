# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile the passive causal encoder; caller owns its CUDA graph/storage."""

import torch
from easymagpie_vllm_omni.batched_fuser import fuse_batch


def eager_fusion(head, data, context, meta, text, past, words, language):
    batch = data.size(0)
    physical = meta[:, 0, None] + past[None]
    mask = (text[:, None] <= physical[:, :, None]) & (words[None, None] < meta[:, 1, None, None])
    visible = torch.cat((mask, torch.ones(batch, past.numel(), 1, device=mask.device, dtype=torch.bool)), -1)
    visible = visible & (data.sum(1).sum(-1) > 0)[..., None]
    return fuse_batch(head, data, language, context if head.use_context_conditioning else None, visible)[
        :, -1
    ].contiguous()


# Do not introduce nested CUDA-graph capture: the outer fusion graph owns it.
# Dynamic batch/lexical widths share compilation wherever Dynamo permits.
compiled_fusion = torch.compile(eager_fusion, fullgraph=True, dynamic=True, options={'triton.cudagraphs': False})


def prewarm_compiled_fusion(head):
    """Compile both singleton and dynamic-batch paths before serving requests."""
    device = next(head.parameters()).device
    if device.type != 'cuda' or head.readout_type != 'causal_encoder':
        return
    # Load-time and runner contexts can differ. Compile both before readiness;
    # otherwise the first user request may pay a second Dynamo compilation.
    for inference in (False, True):
        with torch.inference_mode(inference), torch.no_grad():
            for batch in (1, 8):
                width = 17
                past = torch.arange(-head.encoder_receptive_field, 1, device=device)
                data = torch.zeros(batch, head.num_channels, past.numel(), width, device=device)
                context = torch.zeros(batch, head.num_channels, device=device)
                meta = torch.zeros(batch, 5, device=device, dtype=torch.long)
                text = torch.zeros(batch, width - 1, device=device, dtype=torch.long)
                words = torch.arange(width - 1, device=device)
                compiled_fusion(head, data, context, meta, text, past, words, 0)
                if batch >= 4 and last_fusion_supported(head):
                    compiled_last_fusion(head, data, context, meta, text, past, words, 0)
    torch.cuda.synchronize(device)


def eager_last_fusion(head, data, context, meta, text, past, words, language):
    """Evaluate only the causal dependency cone of the current output row.

    Every input row and every lexical position needed by the final row is
    retained. At each temporal layer, earlier outputs outside that cone cannot
    influence the current row and need not be materialized.
    """
    import torch.nn.functional as F

    with torch.autocast(device_type='cuda', enabled=False):
        b, c, t, w = data.shape
        physical = meta[:, 0, None] + past[None]
        mask = (text[:, None] <= physical[:, :, None]) & (words[None, None] < meta[:, 1, None, None])
        visible = torch.cat((mask, torch.ones(b, past.numel(), 1, device=mask.device, dtype=torch.bool)), -1)
        visible = visible & (data.sum(1).sum(-1) > 0)[..., None]
        logits = head.mixture_logits.float()[None].expand(b, -1)
        if head.use_language_conditioning:
            logits = logits + head.language_mixture_logits.weight[language].float()[None]
        if head.use_context_conditioning:
            logits = logits + context.float()
        mixture = (logits.softmax(1)[:, :, None] * data[:, :, -1].float()).sum(1)
        values = F.layer_norm(data.float().permute(0, 2, 3, 1), (c,))
        hidden = F.silu(F.linear(values, head.down.weight.float()))
        conditioning = logits - head.mixture_logits.float()[None]
        hidden = (hidden + F.linear(conditioning, head.down.weight.float())[:, None, None]) * visible[..., None]
        for block in head.encoder:
            norm = block['norm']
            normalized = F.layer_norm(hidden, (hidden.size(-1),), norm.weight.float(), norm.bias.float())
            pooled = (normalized * visible[..., None]).sum(2) / visible.sum(2).clamp_min(1)[..., None]
            normalized = normalized + F.linear(pooled, block['context'].weight.float())[:, :, None]
            normalized = (
                normalized.masked_fill(~visible[..., None], 0.0)
                .permute(0, 2, 3, 1)
                .reshape(b * w, hidden.size(-1), hidden.size(1))
            )
            conv = block['temporal']
            trim = conv.kernel_size[0] - 1
            update = F.conv1d(normalized, conv.weight.float(), conv.bias.float(), groups=conv.groups)
            update = update.reshape(b, w, hidden.size(-1), hidden.size(1) - trim).permute(0, 3, 1, 2)
            visible = visible[:, trim:]
            hidden = (hidden[:, trim:] + F.silu(update)) * visible[..., None]
        residual = F.linear(hidden[:, -1], head.up.weight.float()).squeeze(-1)
        scores = mixture.clamp_min(1e-6).log() / head.log_temperature.float().clamp(-2.3, 2.3).exp() + residual
        scores = torch.cat((scores[..., :-1], scores[..., -1:] + head.blank_bias.float()), -1)
        visible = visible[:, -1]
        valid = visible.any(-1, keepdim=True)
        scores = scores.masked_fill(~visible, -torch.inf).masked_fill(~valid, 0.0)
        return scores.softmax(-1).masked_fill(~visible, 0.0).contiguous()


compiled_last_fusion = torch.compile(
    eager_last_fusion, fullgraph=True, dynamic=True, options={'triton.cudagraphs': False}
)


def last_fusion_supported(head):
    return (
        head.readout_type == 'causal_encoder'
        and len(head.encoder) > 0
        and head.encoder_receptive_field == sum(block['temporal'].kernel_size[0] - 1 for block in head.encoder)
        and all(
            block['temporal'].stride == (1,)
            and block['temporal'].dilation == (1,)
            and block['temporal'].padding == (0,)
            for block in head.encoder
        )
    )
