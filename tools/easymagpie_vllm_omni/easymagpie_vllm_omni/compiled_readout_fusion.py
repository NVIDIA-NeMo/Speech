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
    torch.cuda.synchronize(device)
