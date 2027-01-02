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

import sys
from collections.abc import Callable
from functools import lru_cache
from importlib.util import find_spec

import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from nemo.utils.dependency import is_module_available

_HAVE_TRITON = is_module_available("triton")

if _HAVE_TRITON:
    from nemo.collections.asr.parts.triton.rel_pos_attention import (
        PACKED_REL_POS_ATTENTION_DTYPES,
        packed_rel_pos_attention,
    )


def _flash_package_available(name: str) -> bool:
    # Probe outside the compiled forward. Import the extension only at dispatch.
    if name in sys.modules:
        return sys.modules[name] is not None
    return find_spec(name) is not None


_EXTERNAL_FLASH_ATTN_INSTALLED = _flash_package_available("flash_attn")
# The Hopper extension can expose a namespace containing only its compiled
# module. Its Python interface is also available as a top-level module.
_FLASH_ATTN_3_PACKAGE = next(
    (name for name in ("flash_attn_interface", "flash_attn_3") if _flash_package_available(name)), None
)


def _get_flex_attention(x):
    """Select compiled CUDA FlexAttention or its eager CPU implementation."""
    # An outer `torch.compile` captures `flex_attention` itself.
    if not x.is_cuda or torch.compiler.is_compiling():
        return flex_attention
    return _compiled_flex_attention()


@lru_cache(maxsize=1)
def _compiled_flex_attention() -> Callable:
    """Compile FlexAttention on first use, so that importing this module does not load the compiler."""
    return torch.compile(flex_attention, dynamic=True)


def _causal_mask(b, h, q_idx, kv_idx):
    """Return whether a query may attend to a key under causal attention."""
    return q_idx >= kv_idx


def _apply_packed_rope(rope, q, k, position_ids):
    """Apply rotary embeddings to query and key tensors ending in (time, heads, head_dim)."""
    # the tables are plain tensors read here without the module's forward: bring them to the queries' device
    # (a wrapper that moved the parameters and buffers alone leaves them behind), at their provisioned length
    rope.extend_pe(rope.cos.size(0), q.device)
    if _can_fuse_packed_rope(rope, q, k, position_ids):
        from nemo.collections.asr.parts.triton.packed_rotary import apply_packed_rotary

        return apply_packed_rotary(q, k, rope.cos, rope.sin, position_ids)
    cos = rope.cos.index_select(0, position_ids).unsqueeze(1).to(q.dtype)
    sin = rope.sin.index_select(0, position_ids).unsqueeze(1).to(q.dtype)
    return rope._apply_rotary(q, cos, sin), rope._apply_rotary(k, cos.to(k.dtype), sin.to(k.dtype))


def _can_fuse_packed_rope(rope, q, k, position_ids) -> bool:
    if not (
        _HAVE_TRITON
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and torch.version.cuda is not None
        and q.is_cuda
        and q.dtype == k.dtype == torch.bfloat16
        and q.ndim == 3
        and q.shape == k.shape
        and rope.d_k_rot == q.shape[-1]
        and 0 < q.shape[1] * q.shape[2] <= 1024
        and q.shape[0] > 0
        and q.is_contiguous()
        and k.is_contiguous()
        and position_ids.shape == q.shape[:1]
        and position_ids.dtype in (torch.int32, torch.int64)
        and position_ids.is_contiguous()
    ):
        return False

    from nemo.collections.asr.parts.submodules.multi_head_attention import RotaryPositionalEncoding

    tensors = (q, k, rope.cos, rope.sin, position_ids)
    return (
        type(rope) is RotaryPositionalEncoding
        and all(type(t) is torch.Tensor for t in tensors)
        and rope.cos.shape == rope.sin.shape
        and rope.cos.ndim == 2
        and rope.cos.shape[1] == rope.d_k_rot
        and rope.cos.dtype in (torch.bfloat16, torch.float32)
        and rope.sin.dtype in (torch.bfloat16, torch.float32)
        and rope.cos.is_contiguous()
        and rope.sin.is_contiguous()
        and q.device == k.device == position_ids.device == rope.cos.device == rope.sin.device
        and torch.cuda.get_device_capability(q.device)[0] >= 8
        and all(torch.autograd.forward_ad.unpack_dual(t).tangent is None for t in tensors)
    )


def _packed_flex_attention_reference(
    attn,
    q,
    k,
    v,
    *,
    lengths,
    pos_emb,
    padded_length,
    causal,
    sequence_offsets,
    use_math_reference=False,
    bounded=False,
):
    """Evaluate packed attention one sequence at a time without padded activations.

    The utterance boundaries are copied from the GPU to the CPU, also for a bounded batch (capacity mode),
    whose rows after the valid tokens come back as zeros.
    """
    if sequence_offsets is None:
        sequence_offsets = tuple(torch.cat([lengths.new_zeros(1), lengths.cumsum(0)]).tolist())
    outputs = []
    attn_fn = _get_flex_attention(q)
    for offset, end in zip(sequence_offsets[:-1], sequence_offsets[1:]):
        length = end - offset
        if length == 0:
            continue
        qi = q[offset:end].transpose(0, 1).unsqueeze(0)
        ki = k[offset:end].transpose(0, 1).unsqueeze(0)
        vi = v[offset:end].transpose(0, 1).unsqueeze(0)
        score_mod = None
        if attn._uses_rel_pos:
            if pos_emb is None or padded_length is None:
                raise ValueError("Packed relative-position attention requires max-length positional metadata.")
            pos_i = pos_emb[:, padded_length - length : padded_length + length - 1]
            score_mod, qi = attn._build_rel_pos_score_mod(qi, pos_i)
        if use_math_reference:
            out = _packed_math_attention_reference(qi, ki, vi, causal=causal, score_mod=score_mod)
        else:
            block_mask = None
            if causal:
                block_mask = create_block_mask(_causal_mask, B=1, H=1, Q_LEN=length, KV_LEN=length, device=q.device)
            out = attn_fn(qi, ki, vi, block_mask=block_mask, score_mod=score_mod)
        outputs.append(out.squeeze(0).transpose(0, 1))
    if not outputs:
        # Keep every attention branch in the autograd graph even when a rank owns
        # no valid tokens. FSDP/DDP otherwise observes missing gradients for q/k
        # (and relative-position parameters), which can break collectives when
        # another rank in the same step has non-empty input.
        # Empty slices: a bounded batch without utterances has all its rows here, which are not tokens.
        anchor = q[:0].sum() + k[:0].sum() + v[:0].sum()
        if attn._uses_rel_pos:
            anchor = anchor + 0.0 * (attn.pos_bias_u.sum() + attn.pos_bias_v.sum())
            anchor = anchor + sum(0.0 * parameter.sum() for parameter in attn.linear_pos.parameters())
        return torch.zeros_like(v) + anchor.to(v.dtype)
    if bounded:
        valid_tokens = sequence_offsets[-1]
        outputs.append(v.new_zeros((v.shape[0] - valid_tokens,) + tuple(v.shape[1:])))
    return torch.cat(outputs, dim=0)


def _packed_math_attention_reference(q, k, v, *, causal, score_mod):
    """Compute differentiable CPU reference attention for one packed sequence."""
    scores = torch.matmul(q, k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
    if score_mod is not None:
        scores = scores + score_mod._relative_position_bias
    if causal:
        causal_mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device).tril()
        scores = scores.masked_fill(~causal_mask, torch.finfo(scores.dtype).min)
    return torch.matmul(torch.softmax(scores, dim=-1).to(v.dtype), v)


def _can_use_rel_pos_kernel(x: torch.Tensor) -> bool:
    """Return whether rel_pos attention over ``x`` can run the Triton relative-position attention kernel."""
    return _HAVE_TRITON and x.is_cuda and x.dtype in PACKED_REL_POS_ATTENTION_DTYPES


def _rel_pos_kernel_attention(
    attn: torch.nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    pos_emb: torch.Tensor,
    seq_starts: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seqlen: int,
) -> torch.Tensor:
    """Transformer-XL attention of token-flat Q/K/V on the Triton kernel; the caller bounds ``seq_lens``."""
    # pos_emb has rows for the padded length, which can be more than max_seqlen.
    # The kernel accepts only the rows for max_seqlen.
    center = pos_emb.size(1) // 2
    pos_emb = pos_emb[0, center - max_seqlen + 1 : center + max_seqlen]
    p = attn.linear_pos(pos_emb).view(-1, attn.n_heads, attn.head_dim).to(q.dtype)
    return packed_rel_pos_attention(
        q + attn.pos_bias_u.to(q.dtype),
        k,
        v,
        q + attn.pos_bias_v.to(q.dtype),
        p,
        seq_starts,
        seq_lens,
        max_seqlen,
        check_lengths=False,
    )


def _select_flash_attention_varlen(x, *, static_eligible, dtype=None, prefer_fa3: bool = False):
    """Return the varlen provider after cheap per-input checks and cached device probing.

    ``dtype`` is the dtype the attention will compute in when that is not the dtype of ``x``.
    """
    dtype = x.dtype if dtype is None else dtype
    if not static_eligible or not x.is_cuda or dtype not in (torch.float16, torch.bfloat16) or x.shape[0] == 0:
        return None
    if prefer_fa3 and dtype == torch.bfloat16 and not torch.are_deterministic_algorithms_enabled():
        return _get_flash_attention_varlen_for_device(x.device, prefer_fa3=True)
    return _get_flash_attention_varlen_for_device(x.device)


def _can_use_flash_attention_varlen(q):
    """Return whether packed Q can use an available variable-length FlashAttention provider."""
    static_eligible = q.shape[-1] <= 256 and q.shape[-1] % 8 == 0
    return _select_flash_attention_varlen(q, static_eligible=static_eligible) is not None


def _can_use_flash_attention_varlen_layout(x, head_dim, dtype=None, *, prefer_fa3: bool = False):
    """Return whether a packed layout can use variable-length FlashAttention.

    ``dtype`` is as for ``_select_flash_attention_varlen``.
    """
    static_eligible = head_dim <= 256 and head_dim % 8 == 0
    provider = _select_flash_attention_varlen(x, static_eligible=static_eligible, dtype=dtype, prefer_fa3=prefer_fa3)
    return provider is not None


@lru_cache(maxsize=None)
def _get_flash_attention_varlen_for_device(device, *, prefer_fa3: bool = False):
    """Resolve and cache a variable-length FlashAttention provider for one CUDA device."""
    if torch.version.cuda is None:
        return None
    major, minor = torch.cuda.get_device_capability(device)
    if major < 8:
        return None
    if prefer_fa3 and (major, minor) == (9, 0):
        return _get_flash_attention_3_varlen()
    return _get_flash_attention_varlen()


@lru_cache(maxsize=1)
def _get_flash_attention_varlen():
    """Resolve the external or ATen variable-length FlashAttention implementation."""
    if _EXTERNAL_FLASH_ATTN_INSTALLED:
        try:
            from flash_attn import flash_attn_varlen_func
        except ImportError:
            # an install that does not import, or one without this function: the ATen operator serves
            pass
        else:
            return flash_attn_varlen_func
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


@lru_cache(maxsize=1)
def _get_flash_attention_3_varlen() -> Callable:
    """Adapt the optional Hopper provider to the shared varlen interface."""
    try:
        if _FLASH_ATTN_3_PACKAGE == "flash_attn_3":
            from flash_attn_3 import flash_attn_interface
        elif _FLASH_ATTN_3_PACKAGE == "flash_attn_interface":
            import flash_attn_interface
        else:
            raise ImportError("FlashAttention 3 package not found")
        varlen = flash_attn_interface.flash_attn_varlen_func
    except (AttributeError, ImportError, OSError) as error:
        raise ImportError(
            "packed_flash_attention_3 requires a compatible Hopper build of FlashAttention 3 "
            "with variable-length forward and backward support."
        ) from error

    def flash_attention_3_varlen(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, *, dropout_p, softmax_scale, causal
    ):
        if dropout_p != 0.0:
            raise ValueError("FlashAttention 3 does not support attention dropout.")
        return varlen(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
        )

    flash_attention_3_varlen._sequence_packed_provider = "fa3"
    return flash_attention_3_varlen


def _forward_sequence_packed_layer(layer, x, *, retain_output_dropout_mask=False, **kwargs):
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
    if retain_output_dropout_mask and _can_retain_output_dropout_mask(layer, wrapped, x):
        from nemo.collections.asr.parts.triton.packed_dropout import dropout_with_compact_mask

        # Ending the region at the linear lets non-reentrant replay stop after saving the linear's inputs.
        residual, projected = checkpoint_fn(packed_forward, x, return_ffn_projection=True, **kwargs)
        return residual + dropout_with_compact_mask(projected, wrapped.drop.p)
    return checkpoint_fn(packed_forward, x, **kwargs)


def _can_retain_output_dropout_mask(layer, wrapped, x):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl

    dropout = getattr(wrapped, "drop", None)
    return (
        _HAVE_TRITON
        and x.is_cuda
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(x.device)[0] >= 8
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and x.numel() > 0
        and getattr(layer, "checkpoint_impl", None) == CheckpointImpl.NO_REENTRANT
        and not torch._C._are_functorch_transforms_active()
        and torch.is_grad_enabled()
        and type(dropout) is torch.nn.Dropout
        and dropout.training
        and 0 < dropout.p < 1
        and not dropout.inplace
        and not (
            dropout._forward_hooks
            or dropout._forward_pre_hooks
            or dropout._backward_hooks
            or dropout._backward_pre_hooks
        )
    )
