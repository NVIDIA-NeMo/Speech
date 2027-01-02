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

"""Self- and cross-attention over sequence-packed activations with explicit per-sequence boundaries."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from nemo.collections.asr.parts.packed_sequence import (
    PackedEncoderActivations,
    lengths_to_cu_seqlens,
    packed_encoder_position_ids,
    packed_sequence_ids,
    zero_slack_rows,
)
from nemo.core.utils.optional_libs import TRITON_AVAILABLE

if TRITON_AVAILABLE:
    from nemo.collections.asr.parts.triton.rel_pos_attention import attention_spans, packed_rel_pos_attention

__all__ = [
    "ChunkedKeyWindow",
    "PackedAttentionContext",
    "packed_attention",
    "packed_attention_unsupported_reason",
    "packed_cross_attention",
]

# The memory-efficient attention kernel takes head widths that are multiples of 4 in float32 and of 8 in half precision;
# the head axis is zero-padded to a multiple of this, which changes neither the scores nor the context vectors.
EFFICIENT_HEAD_DIM_MULTIPLE = 8


@dataclass(frozen=True)
class ChunkedKeyWindow:
    """A limited attention context, for example for cache-aware streaming.

    The window divides each utterance into chunks of ``chunk`` frames.
    All frames in a chunk attend to the same range of frames. The range starts ``left`` frames before the first frame
    of the chunk, and ends ``right`` frames after the last frame of the chunk.

    These examples show the window for each ``att_context_style``:

    - ``regular`` with ``[60, 4]`` is ``ChunkedKeyWindow(60, 4)``. Frame 60 attends to frames 0 to 64.
    - ``chunked_limited`` with ``[60, 4]`` is ``ChunkedKeyWindow(60, 0, chunk=5)``.
      Frames 60 to 64 are one chunk, and all of them attend to frames 0 to 64.
      Frame 64 is the last frame of the chunk, so it attends to no frames after it.
    - ``chunked_limited_with_rc`` with ``[60, 5, 4]`` is ``ChunkedKeyWindow(60, 4, chunk=5)``.
      Frames 60 to 64 are one chunk, and all of them attend to frames 0 to 68.
      Frame 64 attends to the 4 frames after the chunk.

    Args:
        left: number of frames before the first frame of the chunk. None means no limit.
        right: number of frames after the last frame of the chunk. None means no limit.
        chunk: number of frames in each chunk. With the default of 1, each frame is its own chunk.
    """

    left: int | None
    right: int | None
    chunk: int = 1

    def __post_init__(self):
        if self.chunk < 1 or min(side for side in (self.left, self.right, 0) if side is not None) < 0:
            raise ValueError(f"chunk must be at least 1, and left and right must not be negative, got {self}.")


class PackedAttentionContext:
    """Packing metadata of one batch, shared by all attention layers of a packed forward.

    Each frame attends to one contiguous range of frames in its utterance.
    ``key_window`` limits this range.

    Args:
        packed: the packed activations entering the encoder layers; only their sequence metadata is used.
        key_window: the limited attention context, or None for the full context.
    """

    def __init__(
        self,
        packed: PackedEncoderActivations,
        *,
        key_window: ChunkedKeyWindow | None = None,
    ):
        self.lengths = packed.lengths
        self.cu_seqlens = packed.cu_seqlens
        # a bound in capacity mode (PackedEncoderActivations.bounded), the longest utterance otherwise
        self.max_seqlen = packed.max_seqlen
        # the rows of the token axis: the valid tokens, or the capacity of a bounded batch
        self.total_tokens = packed.total_tokens
        self.bounded = packed.bounded
        self.device = packed.data.device
        self.sequence_ids = packed_sequence_ids(packed)
        self.position_ids = packed_encoder_position_ids(packed)
        self.key_window = key_window
        self._sequence_slices = None
        self._seq_lens = None
        self._key_spans = None
        self._attention_spans = None
        self._efficient_self_meta = None

    @classmethod
    def from_lengths(
        cls,
        lengths: Tensor,
        *,
        total_capacity: int | None = None,
        max_seqlen: int | None = None,
    ) -> "PackedAttentionContext":
        """Metadata for token-flat ids or states whose sequences have these lengths, in packing order.

        With ``total_capacity`` and ``max_seqlen`` the context is bounded and nothing is copied to the CPU,
        so the values of the lengths are not checked: the caller keeps them within the two bounds.

        Args:
            lengths: sequence lengths of shape ``(B,)`` in an integer dtype, none negative,
                with a sum that fits the int32 offsets of the variable-length kernels.
            total_capacity: the rows of the token buffer of a bounded context, at least the sum of the lengths;
                an int in ``[0, 2**31 - 1]``.
            max_seqlen: a bound of the lengths of a bounded context; an int in ``[0, 2**31 - 1]``.
        """
        if lengths.ndim != 1:
            raise ValueError(f"lengths must have shape (B,), got {tuple(lengths.shape)}.")
        if lengths.dtype == torch.bool or lengths.is_floating_point() or lengths.is_complex():
            raise TypeError(f"lengths must have an integer dtype, got {lengths.dtype}.")
        lengths = lengths.to(torch.int64)
        if total_capacity is not None or max_seqlen is not None:
            if total_capacity is None or max_seqlen is None:
                raise ValueError("total_capacity and max_seqlen come together for a bounded context.")
            for name, bound in (("total_capacity", total_capacity), ("max_seqlen", max_seqlen)):
                if not isinstance(bound, int) or isinstance(bound, bool):
                    raise TypeError(f"{name} must be an int, got {type(bound).__name__}.")
                if not 0 <= bound <= torch.iinfo(torch.int32).max:
                    raise ValueError(f"{name} must be in [0, 2**31 - 1], got {bound}.")
            placeholder = lengths.new_empty((total_capacity, 0), dtype=torch.float32)
            packed = PackedEncoderActivations.from_validated(
                placeholder, lengths, lengths_to_cu_seqlens(lengths), max_seqlen, bounded=True
            )
            return cls(packed)
        # one host copy serves the checks and the host values the kernels need
        host_lengths = lengths.tolist()
        if any(length < 0 for length in host_lengths):
            raise ValueError(f"lengths must not be negative, got {host_lengths}.")
        total_tokens = sum(host_lengths)
        if total_tokens > torch.iinfo(torch.int32).max:
            raise ValueError(f"lengths must sum to at most 2**31 - 1 tokens, got {total_tokens}.")
        placeholder = lengths.new_empty((total_tokens, 0), dtype=torch.float32)
        packed = PackedEncoderActivations.from_validated(
            placeholder, lengths, lengths_to_cu_seqlens(lengths), max(host_lengths, default=0)
        )
        return cls(packed)

    def valid_rows(self) -> Tensor:
        """Boolean mask of the rows that hold valid tokens, shape ``(T_total,)``."""
        return torch.arange(self.total_tokens, device=self.device) < self.cu_seqlens[-1].to(torch.int64)

    @property
    def sequence_slices(self) -> tuple[tuple[int, int], ...]:
        """Host copies of the utterance boundaries, for the per-utterance reference path."""
        if self._sequence_slices is None:
            offsets = self.cu_seqlens.tolist()
            self._sequence_slices = tuple(zip(offsets[:-1], offsets[1:]))
        return self._sequence_slices

    def key_spans(self) -> tuple[Tensor, Tensor]:
        """The keys of every token as a span ``[start, end)`` of the token axis, two tensors of shape ``(T_total,)``.

        The utterance of the token, narrowed to the key window when the context has one.
        """
        if self._key_spans is None:
            offsets = self.cu_seqlens.to(torch.int64)
            sequence_ids = self.sequence_ids
            if self.bounded:
                # the slack rows belong to no utterance: the sentinel gives them an empty span
                sequence_ids = torch.where(sequence_ids < self.lengths.numel(), sequence_ids, -1)
            first = offsets[sequence_ids]
            start, end = first, torch.where(sequence_ids < 0, first, offsets[sequence_ids + 1])
            if self.key_window is not None:
                window = self.key_window
                chunk_start = self.position_ids - self.position_ids % window.chunk
                if window.left is not None:
                    start = first + (chunk_start - window.left).clamp(min=0)
                if window.right is not None:
                    end = torch.minimum(first + chunk_start + window.chunk + window.right, end)
            self._key_spans = (start, end)
        return self._key_spans

    @property
    def reach(self) -> tuple[int, int]:
        """The maximum distance from a frame to the frames that it attends to, before it and after it.

        For ``ChunkedKeyWindow(60, 0, chunk=5)``, the reach is ``(64, 4)``.
        The last frame of a chunk attends to 64 frames before it. The first frame attends to 4 frames after it.
        The reach is never more than ``max_seqlen - 1``.
        """
        longest = max(self.max_seqlen - 1, 0)
        if self.key_window is None:
            return longest, longest
        left, right, extra = self.key_window.left, self.key_window.right, self.key_window.chunk - 1
        return tuple(longest if side is None else min(extra + side, longest) for side in (left, right))

    def attention_spans(self) -> Tensor:
        """The attention mask for the Triton kernel. All layers share one copy."""
        if self._attention_spans is None:
            self._attention_spans = attention_spans(*self.key_spans())
        return self._attention_spans

    @property
    def seq_starts(self) -> Tensor:
        """First token of every utterance, shape ``(B,)`` int32, for the Triton kernel."""
        return self.cu_seqlens[:-1]

    @property
    def seq_lens(self) -> Tensor:
        """Tokens of every utterance, shape ``(B,)`` int32, for the Triton kernel."""
        if self._seq_lens is None:
            self._seq_lens = self.lengths.to(torch.int32)
        return self._seq_lens


def packed_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    context: PackedAttentionContext,
    *,
    pos_query: Tensor | None = None,
    pos_emb: Tensor | None = None,
    dropout_p: float = 0.0,
    scale: float | None = None,
) -> Tensor:
    """Attend within utterances over token-flat queries, keys and values.

    On CUDA, this function uses FlashAttention if FlashAttention supports the inputs.
    FlashAttention does not support float32, relative positions or a limited context.
    For all other inputs on CUDA, this function uses the Triton kernel.

    On the CPU and for float64, this function uses dense attention and processes one utterance at a time.
    Dense attention copies the utterance boundaries to the CPU, so it cannot run in a CUDA graph capture.

    Args:
        q: queries, shape ``(T_total, H, d_k)``.
        k: keys, shape ``(T_total, H, d_k)``.
        v: values, shape ``(T_total, H, d_k)``.
        context: packing metadata of the batch.
        pos_query: queries with their position bias added, shape ``(T_total, H, d_k)``;
            with ``pos_emb`` the Transformer-XL position term ``pos_query[i] . pos_emb[c - (i - j)]``
            of query position ``i`` and key position ``j`` is scaled like the content scores and added to them;
            both or neither.
        pos_emb: projected relative position embeddings, shape ``(sum(context.reach) + 1, H, d_k)``, dtype of ``q``.
            The table has one row for each distance, from ``context.reach[0]`` frames before the query
            to ``context.reach[1]`` frames after it. Row ``c = context.reach[0]`` is distance zero.
        dropout_p: dropout on the attention weights, in ``[0, 1]``;
            ``1.0`` drops every weight, so the result is zero on every path.
        scale: finite score scale, ``1 / sqrt(d_k)`` by default; zero gives uniform weights,
            a negative scale turns the order of the scores around;
            a one-element tensor or NumPy scalar is read as a number, so it must not require a gradient.

    Returns:
        Context vectors of shape ``(T_total, H, d_k)``.

    Raises:
        ValueError: for inputs that do not match the context or each other (shape, dtype of ``q``, ``k``,
            ``v``, ``pos_query`` and ``pos_emb``, device) and for scalars outside their ranges,
            checked before the dispatch so that the backends reject these calls alike.
        NotImplementedError: if the inputs require the Triton kernel and Triton is not installed.
    """
    if not 0.0 <= dropout_p <= 1.0:
        raise ValueError(f"dropout_p must be in [0, 1], got {dropout_p}.")
    if isinstance(scale, Tensor) and scale.requires_grad:
        raise ValueError("scale is read as a number, so it must not require a gradient.")
    scale = None if scale is None else float(scale)
    if scale is not None and not math.isfinite(scale):
        raise ValueError(f"scale must be finite, got {scale}.")
    tensors = {"q": q, "k": k, "v": v, "pos_query": pos_query, "pos_emb": pos_emb}
    for name, tensor in tensors.items():
        if tensor is not None and tensor.device != context.device:
            raise ValueError(f"{name} is on {tensor.device}, the context on {context.device}.")
    if q.ndim != 3 or q.shape[0] != context.total_tokens or k.shape != q.shape or v.shape != q.shape:
        raise ValueError(
            "q, k and v must share one shape (T_total, H, d_k), "
            f"with the {context.total_tokens} tokens of the context, "
            f"got {tuple(q.shape)}, {tuple(k.shape)} and {tuple(v.shape)}."
        )
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(f"q, k and v must share one dtype, got {q.dtype}, {k.dtype} and {v.dtype}.")
    if (pos_query is None) != (pos_emb is None):
        raise ValueError("pos_query and pos_emb come together: give both or neither.")
    if pos_query is not None and (pos_query.dtype != q.dtype or pos_emb.dtype != q.dtype):
        raise ValueError(
            f"pos_query and pos_emb must have the dtype {q.dtype} of q, got {pos_query.dtype} and {pos_emb.dtype}."
        )
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    pos_emb_shape = (sum(context.reach) + 1, *q.shape[1:])
    if pos_query is not None and (pos_query.shape != q.shape or pos_emb.shape != pos_emb_shape):
        raise ValueError(
            f"pos_query must have the shape {tuple(q.shape)} of q "
            f"and pos_emb the shape {pos_emb_shape}, one row for each distance that the context allows, "
            f"got {tuple(pos_query.shape)} and {tuple(pos_emb.shape)}."
        )
    if context.bounded:
        # the kernels neither read nor write the slack rows, so their gradients there are undefined;
        # zeroing the inputs routes those gradients to nothing (the backward of where drops them)
        q, k, v = (_zero_slack_rows(t, context) for t in (q, k, v))
        if pos_query is not None:
            pos_query = _zero_slack_rows(pos_query, context)
    if context.total_tokens == 0:
        # keep every projection in the autograd graph when a rank holds no valid token,
        # so distributed gradient reductions see the same parameters on all ranks
        anchor = q.sum() + k.sum()
        if pos_query is not None:
            anchor = anchor + pos_query.sum() + pos_emb.sum()
        return v + 0.0 * anchor.to(v.dtype)
    if dropout_p == 1.0:
        # every weight is dropped, as nn.Dropout(1.0) on the attention weights would:
        # zeros that keep the inputs in the autograd graph, the same on every backend
        # (FlashAttention raises for it).
        # Each input is zeroed on its own, so that no sum of large values overflows on the way.
        out = 0.0 * q + 0.0 * k + 0.0 * v
        for position_input in (pos_query, pos_emb):
            if position_input is not None:
                out = out + (0.0 * position_input).sum().to(out.dtype)
        return out
    if scale <= 0.0:
        # the kernels take a positive scale: the sign of the scale, or its zero, goes into the query side
        # of the content scores and of the position term, which the scale multiplies alike
        factor = -1.0 if scale < 0.0 else 0.0
        q = factor * q
        pos_query = None if pos_query is None else factor * pos_query
        scale = -scale if scale < 0.0 else 1.0
    if q.is_cuda and q.dtype != torch.float64:
        # variable-length FlashAttention knows the utterance boundaries only, not a window inside them
        flash = _flash_attention_varlen(q) if pos_query is None and context.key_window is None else None
        if flash is not None:
            out = flash(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                context.cu_seqlens,
                context.cu_seqlens,
                context.max_seqlen,
                context.max_seqlen,
                dropout_p=dropout_p,
                softmax_scale=scale,
                causal=False,
            )
            return _zero_slack_rows(out, context)
        reason = packed_attention_unsupported_reason(q.device, q.dtype)
        if reason is not None:
            raise NotImplementedError(reason)
        # the context guarantees max_seqlen, so the kernel does not have to read the lengths back from the GPU
        return packed_rel_pos_attention(
            q,
            k,
            v,
            pos_query,
            pos_emb,
            context.seq_starts,
            context.seq_lens,
            context.max_seqlen,
            spans=None if context.key_window is None else context.attention_spans(),
            lookback=context.reach[0],
            dropout_p=dropout_p,
            scale=scale,
            check_lengths=False,
        )
    return _reference_packed_attention(
        q,
        k,
        v,
        context,
        rel_pos_bias=None if pos_query is None else torch.einsum("thd,rhd->thr", pos_query, pos_emb),
        dropout_p=dropout_p,
        scale=scale,
    )


def packed_attention_unsupported_reason(device: torch.device, dtype: torch.dtype) -> str | None:
    """Return an error message if this device and dtype require Triton and Triton is not installed, or None."""
    if device.type == 'cuda' and dtype != torch.float64 and not TRITON_AVAILABLE:
        return "Attention over packed sequences on CUDA needs Triton."
    return None


def packed_cross_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    query_context: PackedAttentionContext,
    key_context: PackedAttentionContext,
    *,
    causal: bool = False,
    dropout_p: float = 0.0,
    scale: float | None = None,
) -> Tensor:
    """Attend from token-flat queries to the token-flat keys of the same sequence, without a position bias.

    On CUDA this runs variable-length FlashAttention, and variable-length memory-efficient attention
    where FlashAttention does not apply (float32, a head width above 256 or not divisible by 8, a GPU before Ampere).
    On the CPU, and for float64, the sequences are attended one at a time with dense attention,
    which is also the reference of the unit tests.
    Dense attention, memory-efficient attention and the length check of ``causal`` with two context objects
    copy utterance boundaries from the GPU to the CPU, also for bounded contexts (capacity mode),
    so they cannot run inside a CUDA graph capture; FlashAttention copies nothing.

    Args:
        q: queries, shape ``(Q_total, H, d_k)``.
        k: keys, shape ``(K_total, H, d_k)``, packed in the same sequence order as the queries.
        v: values, shape ``(K_total, H, d_k)``.
        query_context: packing metadata of the queries.
        key_context: packing metadata of the keys; the same object as ``query_context`` in self-attention.
        causal: let every query see only the keys at its position or before; needs equal query and key lengths.
        dropout_p: dropout on the attention weights, in ``[0, 1]``; at 1 every weight is dropped
            and the context is zero.
        scale: positive score scale, ``1 / sqrt(d_k)`` by default.

    Returns:
        Context vectors of shape ``(Q_total, H, d_k)``.

    Raises:
        ValueError: for inputs that do not match their contexts and for scalars outside their ranges,
            checked before the dispatch so that every backend rejects the same calls.
    """
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    if not 0.0 <= dropout_p <= 1.0:
        raise ValueError(f"dropout_p must be in [0, 1], got {dropout_p}.")
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError(f"scale must be positive, got {scale}.")
    if query_context.lengths.numel() != key_context.lengths.numel():
        raise ValueError("query_context and key_context must describe the same number of sequences.")
    if q.shape[0] != query_context.total_tokens:
        raise ValueError(f"q has {q.shape[0]} rows, query_context describes {query_context.total_tokens} tokens.")
    if k.shape[0] != key_context.total_tokens or v.shape[0] != key_context.total_tokens:
        raise ValueError(
            f"k and v have {k.shape[0]} and {v.shape[0]} rows, key_context describes {key_context.total_tokens} tokens."
        )
    if causal and query_context is not key_context and not torch.equal(query_context.lengths, key_context.lengths):
        raise ValueError("causal packed attention needs equal query and key lengths per sequence.")
    if query_context.bounded or key_context.bounded:
        q = _zero_slack_rows(q, query_context)
        k, v = _zero_slack_rows(k, key_context), _zero_slack_rows(v, key_context)
    if query_context.total_tokens == 0 or key_context.total_tokens == 0 or dropout_p == 1.0:
        # a zero context without keys, or with every weight dropped as nn.Dropout(1.0) on the attention weights
        # would, the same on every backend (FlashAttention raises for dropout 1.0);
        # empty-slice sums keep the gradient edges to q, k and v without summing the inputs,
        # which overflows in float16 and turns the zero anchor into NaN
        anchor = q[:0].sum() + k[:0].sum() + v[:0].sum()
        return q.new_zeros(q.shape) + anchor.to(q.dtype)
    if q.is_cuda and q.dtype != torch.float64:
        flash = _flash_attention_varlen(q)
        if flash is None:
            return _efficient_packed_attention(
                q, k, v, query_context, key_context, causal=causal, dropout_p=dropout_p, scale=scale
            )
        out = flash(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            query_context.cu_seqlens,
            key_context.cu_seqlens,
            query_context.max_seqlen,
            key_context.max_seqlen,
            dropout_p=dropout_p,
            softmax_scale=scale,
            causal=causal,
        )
        return _zero_slack_rows(out, query_context)
    return _reference_packed_cross_attention(
        q, k, v, query_context, key_context, causal=causal, dropout_p=dropout_p, scale=scale
    )


def _zero_slack_rows(out: Tensor, context: PackedAttentionContext) -> Tensor:
    """Zero the rows beyond the valid tokens of a bounded batch, which the variable-length kernels leave unwritten."""
    return zero_slack_rows(out, context.cu_seqlens) if context.bounded else out


def _efficient_packed_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    query_context: PackedAttentionContext,
    key_context: PackedAttentionContext,
    *,
    causal: bool,
    dropout_p: float,
    scale: float,
) -> Tensor:
    """Variable-length memory-efficient attention over nested jagged tensors, for any dtype and head width on CUDA.

    The kernel takes neither empty sequences nor every head width: the sequences with queries and keys are attended,
    the queries of a sequence without keys get a zero context, and the head axis is zero-padded and sliced back.
    """
    # empty-slice sums keep the gradient edges to q, k and v, like the empty-batch anchor of packed_cross_attention
    anchor = (q[:0].sum() + k[:0].sum() + v[:0].sum()).to(q.dtype) if torch.is_grad_enabled() else None
    if query_context is key_context:
        meta = query_context._efficient_self_meta
        if (
            meta is None
            or (meta[1] is not None and meta[1].device != q.device)
            or (meta[2] is not None and meta[2].device != q.device)
        ):
            query_lengths = [end - start for start, end in query_context.sequence_slices]
            kept = [index for index, length in enumerate(query_lengths) if length > 0]
            if not kept:
                meta = (False, None, None, 0, 0)
            else:
                kept_lengths = [query_lengths[index] for index in kept]
                query_index = (
                    None
                    if query_context.total_tokens == sum(kept_lengths)
                    else _sequence_rows(query_context, kept, q.device)
                )
                totals = [0]
                running = 0
                for length in kept_lengths:
                    running += length
                    totals.append(running)
                offsets = torch.tensor(totals, device=q.device, dtype=torch.int64)
                meta = (True, query_index, offsets, min(kept_lengths), max(kept_lengths))
            query_context._efficient_self_meta = meta
        has_kept, query_index, query_offsets, query_min, query_max = meta
        if not has_kept:
            zeros = q.new_zeros(q.shape)
            return zeros + anchor if anchor is not None else zeros
        if query_index is not None:
            q, k, v = (tensor.index_select(0, query_index) for tensor in (q, k, v))
        key_offsets, key_min, key_max = query_offsets, query_min, query_max
    else:
        query_lengths = [end - start for start, end in query_context.sequence_slices]
        key_lengths = [end - start for start, end in key_context.sequence_slices]
        kept = [index for index, lengths in enumerate(zip(query_lengths, key_lengths)) if min(lengths) > 0]
        if not kept:
            zeros = q.new_zeros(q.shape)
            return zeros + anchor if anchor is not None else zeros
        query_rows = query_context.total_tokens == sum(query_lengths[index] for index in kept)
        key_rows = key_context.total_tokens == sum(key_lengths[index] for index in kept)
        query_index = None
        if not query_rows:
            query_index = _sequence_rows(query_context, kept, q.device)
            q = q.index_select(0, query_index)
        if not key_rows:
            key_index = _sequence_rows(key_context, kept, k.device)
            k, v = k.index_select(0, key_index), v.index_select(0, key_index)

        def jagged_offsets(lengths: list[int]) -> Tensor:
            totals = [0]
            running = 0
            for length in lengths:
                running += length
                totals.append(running)
            return torch.tensor(totals, device=q.device, dtype=torch.int64)

        kept_query_lengths = [query_lengths[index] for index in kept]
        query_offsets = jagged_offsets(kept_query_lengths)
        query_min, query_max = min(kept_query_lengths), max(kept_query_lengths)
        kept_key_lengths = [key_lengths[index] for index in kept]
        key_offsets = jagged_offsets(kept_key_lengths)
        key_min, key_max = min(kept_key_lengths), max(kept_key_lengths)
    head_dim = q.shape[-1]
    width_pad = -head_dim % EFFICIENT_HEAD_DIM_MULTIPLE
    if width_pad:
        q, k, v = (F.pad(tensor, (0, width_pad)) for tensor in (q, k, v))

    def jagged(values: Tensor, offsets: Tensor, min_len: int, max_len: int) -> Tensor:
        nested = torch.nested.nested_tensor_from_jagged(
            values.contiguous(), offsets, min_seqlen=min_len, max_seqlen=max_len
        )
        return nested.transpose(1, 2)

    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        out = F.scaled_dot_product_attention(
            jagged(q, query_offsets, query_min, query_max),
            jagged(k, key_offsets, key_min, key_max),
            jagged(v, key_offsets, key_min, key_max),
            dropout_p=dropout_p,
            is_causal=causal,
            scale=scale,
        )
    out = out.transpose(1, 2).values()[..., :head_dim]
    if query_index is None:
        return out + anchor if anchor is not None else out
    full = out.new_zeros((query_context.total_tokens,) + tuple(out.shape[1:]))
    result = full.index_copy(0, query_index, out)
    return result + anchor if anchor is not None else result


def _sequence_rows(context: PackedAttentionContext, sequences: list[int], device: torch.device) -> Tensor:
    """Token rows of the given sequences of ``context``, in packing order."""
    rows = [torch.arange(*context.sequence_slices[index]) for index in sequences]
    return torch.cat(rows).to(device)


def _flash_attention_varlen(q: Tensor) -> Callable | None:
    """The variable-length FlashAttention provider for bias-free attention, or None when it does not apply."""
    head_dim = q.shape[-1]
    if q.dtype not in (torch.float16, torch.bfloat16) or head_dim > 256 or head_dim % 8 != 0:
        return None
    # a function-level import: the modules package initializes the encoders, which import this module
    from nemo.collections.asr.modules.transformer_encoder_utils import _select_flash_attention_varlen

    return _select_flash_attention_varlen(q, static_eligible=True)


def _reference_packed_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    context: PackedAttentionContext,
    *,
    rel_pos_bias: Tensor | None,
    dropout_p: float,
    scale: float,
) -> Tensor:
    """Dense attention one utterance at a time, with the same position-term convention as the kernels."""
    outputs = []
    center = context.reach[0]
    # scaled before the product like torch's scaled_dot_product_attention:
    # a product beyond the half-precision range whose scaled score is in range stays finite.
    # A scale above one is applied after the product, so that it does not enlarge an operand beyond the range.
    root = math.sqrt(min(scale, 1.0))
    # float16 inputs are computed in float32 and the output is cast back: an intermediate of the forward
    # or of the backward pass beyond the float16 range does not turn a representable result into inf
    compute_dtype = torch.float32 if q.dtype == torch.float16 else q.dtype
    span_starts, span_ends = context.key_spans() if context.key_window is not None else (None, None)
    for start, end in context.sequence_slices:
        if end == start:
            continue
        qi = q[start:end].transpose(0, 1).to(compute_dtype)
        ki = k[start:end].transpose(0, 1).to(compute_dtype)
        vi = v[start:end].transpose(0, 1).to(compute_dtype)
        scores = torch.matmul(qi * root, (ki * root).transpose(-2, -1))
        if scale > 1.0:
            scores = scores * scale
        length = end - start
        rows = torch.arange(length, device=q.device).view(length, 1)
        cols = torch.arange(length, device=q.device).view(1, length)
        if rel_pos_bias is not None:
            # the bias has no row for distances outside the context. The mask below removes them;
            # advanced indices around the head slice move the heads to the last axis
            rel = (center - rows + cols).clamp(0, rel_pos_bias.shape[-1] - 1)
            bias = rel_pos_bias[start:end][rows, :, rel]
            scores = scores + bias.permute(2, 0, 1).to(compute_dtype) * scale
        if span_starts is not None:
            keys = cols + start
            outside = (keys < span_starts[start:end].view(length, 1)) | (keys >= span_ends[start:end].view(length, 1))
            scores = scores.masked_fill(outside, float("-inf"))
        weights = torch.softmax(scores, dim=-1).to(vi.dtype)
        if dropout_p > 0.0:
            weights = torch.nn.functional.dropout(weights, p=dropout_p, training=True)
        outputs.append(torch.matmul(weights, vi).transpose(0, 1).to(q.dtype))
    if not outputs and q.shape[0] > 0:
        # a bounded batch without utterances: zeros that keep the gradient edges (empty-slice sums)
        anchor = q[:0].sum() + k[:0].sum() + v[:0].sum()
        if rel_pos_bias is not None:
            anchor = anchor + rel_pos_bias[:0].sum()
        return torch.zeros_like(v) + anchor.to(v.dtype)
    return _rows_to_buffer(torch.cat(outputs, dim=0) if outputs else q.new_zeros((0,) + q.shape[1:]), context, q)


def _rows_to_buffer(out: Tensor, context: PackedAttentionContext, like: Tensor) -> Tensor:
    """Pad the per-utterance results to the rows of the token buffer (zeros for the slack rows of a bounded batch)."""
    if out.shape[0] == like.shape[0]:
        return out
    if out.shape[0] > like.shape[0]:
        raise ValueError(f"the utterances hold {out.shape[0]} rows, more than the {like.shape[0]} rows of the buffer.")
    return torch.cat([out, like.new_zeros((like.shape[0] - out.shape[0],) + tuple(out.shape[1:]))], dim=0)


def _reference_packed_cross_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    query_context: PackedAttentionContext,
    key_context: PackedAttentionContext,
    *,
    causal: bool,
    dropout_p: float,
    scale: float,
) -> Tensor:
    """Dense attention one sequence at a time from its queries to its keys."""
    outputs = []
    for (q_start, q_end), (k_start, k_end) in zip(query_context.sequence_slices, key_context.sequence_slices):
        if q_end == q_start:
            continue
        if k_end == k_start:
            # a zero context that keeps the gradient edges to q, k and v, like the empty-batch case
            anchor = q[:0].sum() + k[:0].sum() + v[:0].sum()
            outputs.append(q.new_zeros((q_end - q_start,) + tuple(q.shape[1:])) + anchor)
            continue
        qi = q[q_start:q_end].transpose(0, 1)
        ki = k[k_start:k_end].transpose(0, 1)
        vi = v[k_start:k_end].transpose(0, 1)
        # scaled before the product like the padded attention, so that half-precision scores stay finite
        root = math.sqrt(scale)
        scores = torch.matmul(qi * root, (ki * root).transpose(-2, -1))
        if causal:
            visible = torch.ones(q_end - q_start, k_end - k_start, dtype=torch.bool, device=q.device).tril()
            scores = scores.masked_fill(~visible, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        if dropout_p > 0.0:
            weights = torch.nn.functional.dropout(weights, p=dropout_p, training=True)
        outputs.append(torch.matmul(weights, vi).transpose(0, 1))
    if not outputs and q.shape[0] > 0:
        # a bounded batch without utterances: zeros that keep the gradient edges, as in the self-attention reference
        return torch.zeros_like(q) + (q[:0].sum() + k[:0].sum() + v[:0].sum()).to(q.dtype)
    return _rows_to_buffer(torch.cat(outputs, dim=0) if outputs else q.new_zeros((0,) + q.shape[1:]), query_context, q)
