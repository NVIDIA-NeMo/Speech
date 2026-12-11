# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Private packed-attention helpers shared by Transformer encoder execution paths."""

from functools import lru_cache

import torch
from torch.nn.attention.flex_attention import flex_attention


_flex_attention_compiled = torch.compile(flex_attention, dynamic=True)


def _get_flex_attention(x):
    """Select compiled CUDA FlexAttention or its eager CPU implementation."""
    return _flex_attention_compiled if x.is_cuda else flex_attention


def _apply_packed_rope(rope, q, k, position_ids):
    """Apply rotary embeddings to token-flat query and key tensors."""
    cos = rope.cos.index_select(0, position_ids).unsqueeze(1).to(q.dtype)
    sin = rope.sin.index_select(0, position_ids).unsqueeze(1).to(q.dtype)
    return rope._apply_rotary(q, cos, sin), rope._apply_rotary(k, cos.to(k.dtype), sin.to(k.dtype))


def _select_flash_attention_varlen(x, *, static_eligible):
    """Return the varlen provider after cheap per-input checks and cached device probing."""
    if not static_eligible or not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16) or x.shape[0] == 0:
        return None
    return _get_flash_attention_varlen_for_device(x.device)


@lru_cache(maxsize=None)
def _get_flash_attention_varlen_for_device(device):
    """Resolve and cache a variable-length FlashAttention provider for one CUDA device."""
    if torch.version.cuda is None or torch.cuda.get_device_capability(device)[0] < 8:
        return None
    return _get_flash_attention_varlen()


@lru_cache(maxsize=1)
def _get_flash_attention_varlen():
    """Resolve the external or ATen variable-length FlashAttention implementation."""
    try:
        from flash_attn import flash_attn_varlen_func
    except (ImportError, ModuleNotFoundError):
        flash_forward = getattr(torch.ops.aten, "_flash_attention_forward", None)
        if flash_forward is None:
            return None

        def torch_flash_attention_varlen(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            *,
            dropout_p,
            softmax_scale,
            causal,
        ):
            """Adapt the ATen FlashAttention operator to the external provider signature."""
            return flash_forward(
                q,
                k,
                v,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                dropout_p,
                causal,
                False,
                scale=softmax_scale,
            )[0]

        torch_flash_attention_varlen._sequence_packed_provider = "aten"
        return torch_flash_attention_varlen
    return flash_attn_varlen_func


def _forward_sequence_packed_layer(layer, x, **kwargs):
    """Preserve packed execution through PyTorch's activation-checkpoint wrapper."""
    wrapped = getattr(layer, '_checkpoint_wrapped_module', None)
    if wrapped is None:
        return layer._forward_sequence_packed(x, **kwargs)
    packed_forward = getattr(wrapped, '_forward_sequence_packed', None)
    checkpoint_fn = getattr(layer, 'checkpoint_fn', None)
    if packed_forward is None or checkpoint_fn is None:
        raise TypeError(
            f"Activation-checkpoint wrapper around {type(wrapped).__name__} cannot execute sequence-packed layers."
        )
    return checkpoint_fn(packed_forward, x, **kwargs)
