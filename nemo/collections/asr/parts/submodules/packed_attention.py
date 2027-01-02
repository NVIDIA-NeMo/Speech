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

import functools
import math
from collections.abc import Callable

import torch
import torch._dynamo
import torch.nn.functional as F
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from nemo.collections.asr.parts.packed_sequence import (
    PackedEncoderActivations,
    lengths_to_cu_seqlens,
    packed_encoder_position_ids,
    packed_sequence_ids,
    zero_slack_rows,
)
from nemo.core.utils.optional_libs import TRITON_AVAILABLE

if TRITON_AVAILABLE:
    from nemo.collections.asr.parts.triton.rel_pos_attention import (
        PACKED_REL_POS_ATTENTION_DTYPES,
        packed_rel_pos_attention,
    )

__all__ = [
    "PackedAttentionContext",
    "document_block_mask",
    "packed_attention",
    "packed_attention_supports_dropout",
    "packed_cross_attention",
]

# the sparse block size of FlexAttention; the document block mask is built at this granularity
BLOCK_SIZE = 128
# The head width the FlexAttention kernels see is rounded up to a power of two from this floor,
# the smallest width their Triton kernels take (tl.dot); the zero features change nothing and the output is sliced.
# The kernels round the width to the next power of two internally anyway, and torch's tuned kernel configurations
# are keyed by the powers of two 64, 128 and 256: any other width falls to a generic configuration
# whose shared memory exceeds the 101 KB of consumer Blackwell GPUs (torch 2.12, width 44, the FastConformer Small head).
FLEX_MIN_HEAD_DIM = 16
# FlexAttention is the relative-position path without Triton
# (with it, nemo.collections.asr.parts.triton.rel_pos_attention runs; float64 takes the reference path).
# Its kernels are compiled statically per shape
# (a fully dynamic compile cannot trace the computed gather of the relative-position bias;
# only the bias's token axis is marked dynamic, see _flex_packed_attention).
# The token axis and the relative-position width the kernels see are rounded up to powers of two
# from these floors, so the kernels of a run are bounded by the logarithms of the two ranges,
# not by the number of distinct batches, and the recompile limit below leaves room for them.
# Reaching the limit anyway is an error, not a fallback: past its limit Dynamo runs a function eagerly,
# and eager flex_attention materializes the dense scores over the padded token axis.
TOKEN_PADDING = 4096
LENGTH_PADDING = 128
RECOMPILE_LIMIT = 64
# The memory-efficient attention kernel takes head widths that are multiples of 4 in float32 and of 8 in half precision;
# the head axis is zero-padded to a multiple of this, which changes neither the scores nor the context vectors.
EFFICIENT_HEAD_DIM_MULTIPLE = 8


class PackedAttentionContext:
    """Packing metadata of one batch, shared by all attention layers of a packed forward.

    On CUDA with Triton the relative-position attention runs the kernel of
    :mod:`nemo.collections.asr.parts.triton.rel_pos_attention` over the utterance boundaries as they are.
    Without it, with ``rel_pos_kernel`` off, with a limited attention context (``key_window``),
    or with causal attention (``causal``),
    FlexAttention runs with a block mask derived from the boundaries,
    without evaluating a mask over the dense token grid:
    a key block is complete for a query block when both lie inside the same utterance,
    partial when it intersects an utterance that the query block touches,
    and skipped otherwise.
    A limited attention context (``key_window``) narrows the keys of every token inside its utterance,
    causal attention ends them at the token itself,
    and the block mask skips the key blocks outside of them.

    Args:
        packed: the packed activations entering the encoder layers; only their sequence metadata is used.
        key_window: a limited attention context, or None for the whole utterance:
            the first and the last key position that a query at each position of an utterance attends to,
            two integer tensors (not uint64) of shape ``(max_seqlen,)`` indexed by the query position, on any device,
            either of them None for a side without a limit (both None is the whole utterance).
            Positions beyond the utterance are cut off, and a token always attends to itself.
        key_window_per_token: whether the ``key_window`` bounds are given per token, shape ``(T_total,)``,
            still as positions inside the utterance,
            for a window that differs between utterances, such as one that depends on the utterance length.
        key_window_max_reach: optional upper bound on ``max(|q - k|)`` across a two-sided window as a Python int;
            lets ``rel_pos_table_len`` narrow the relative-position table without reading the bound tensors
            (avoids falling back to ``rel_pos_max_seqlen`` under ``torch.compile`` or direct ``aot_function``).
        causal: whether every token attends only to keys at or before its own position, inside the key window.
        rel_pos_kernel: whether relative-position attention runs the Triton kernel where it can (the default),
            or FlexAttention on CUDA whatever the dtype, the backend before the kernel,
            which computes in float32 and has no dropout on the attention weights.
            The kernel knows the utterance boundaries only,
            so a context with a key window or with causal attention never runs it.
    """

    def __init__(
        self,
        packed: PackedEncoderActivations,
        *,
        key_window: tuple[Tensor | None, Tensor | None] | None = None,
        key_window_per_token: bool = False,
        key_window_max_reach: int | None = None,
        causal: bool = False,
        rel_pos_kernel: bool = True,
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
        # the shapes the compiled FlexAttention kernels see, see TOKEN_PADDING and LENGTH_PADDING
        self.padded_total_tokens = _padded_size(self.total_tokens, TOKEN_PADDING)
        self.padded_max_seqlen = _padded_size(self.max_seqlen, LENGTH_PADDING)
        if key_window_per_token and key_window is None:
            raise ValueError("key_window_per_token describes the key_window bounds, so it needs a key_window.")
        if key_window_max_reach is not None:
            if isinstance(key_window_max_reach, bool) or not isinstance(key_window_max_reach, int):
                raise TypeError(
                    f"key_window_max_reach must be a non-negative int, got {type(key_window_max_reach).__name__}."
                )
            if key_window_max_reach < 0:
                raise ValueError(f"key_window_max_reach must be non-negative, got {key_window_max_reach}.")
        if key_window is not None:
            first_key, last_key = key_window
            if key_window_per_token:
                entries, entry = self.total_tokens, "token"
            else:
                entries, entry = self.max_seqlen, "position of the longest utterance"
            for bound in (first_key, last_key):
                if bound is None:
                    continue
                if bound.shape != (entries,):
                    raise ValueError(
                        f"key_window bounds must have shape ({entries},), one entry per {entry}, "
                        f"got {tuple(bound.shape)}."
                    )
                # uint64 is the one integer dtype whose values do not all fit the int64 positions
                if bound.dtype in (torch.bool, torch.uint64) or bound.is_floating_point() or bound.is_complex():
                    raise TypeError(f"key_window bounds must be integer tensors that fit int64, got {bound.dtype}.")
            if first_key is None and last_key is None:
                key_window = None
            else:
                # bounds outside the positions of the longest utterance keep the same keys when clamped to them,
                # and the clamped bounds leave no room for an int64 overflow in the spans or the table length
                last_position = max(self.max_seqlen - 1, 0)
                key_window = tuple(
                    None if bound is None else bound.to(torch.int64).clamp(0, last_position)
                    for bound in (first_key, last_key)
                )
        self.key_window = key_window
        self.key_window_per_token = key_window_per_token
        self.causal = causal
        # whether the keys of a token are fewer than its utterance:
        # the block mask and the reference path need the spans
        self.limits_keys = key_window is not None or causal
        # whether the window limits both sides, so that no key is further from its query than the window reaches
        self.key_window_is_bounded = key_window is not None and key_window[0] is not None and key_window[1] is not None
        if key_window_max_reach is not None and not self.key_window_is_bounded:
            raise ValueError("key_window_max_reach requires a key_window bounded on both sides.")
        # the Triton kernel reads the relative-position table of the longest utterance (at least one row),
        # FlexAttention one of its rounded length; FlexAttention runs a key window or causal attention
        self.rel_pos_kernel = (
            rel_pos_kernel and TRITON_AVAILABLE and self.device.type == "cuda" and not self.limits_keys
        )
        self.rel_pos_max_seqlen = max(self.max_seqlen, 1) if self.rel_pos_kernel else self.padded_max_seqlen
        self._block_mask = None
        self._bias_rows = None
        self._sequence_slices = None
        self._seq_lens = None
        self._key_spans = None
        self._key_window_max_reach = key_window_max_reach
        self._rel_pos_table_len = None
        self._efficient_self_meta = None

    @classmethod
    def from_lengths(
        cls,
        lengths: Tensor,
        *,
        rel_pos_kernel: bool = True,
        total_capacity: int | None = None,
        max_seqlen: int | None = None,
    ) -> "PackedAttentionContext":
        """Metadata for token-flat ids or states whose sequences have these lengths, in packing order.

        With ``total_capacity`` and ``max_seqlen`` the context is bounded and nothing is copied to the CPU,
        so the values of the lengths are not checked: the caller keeps them within the two bounds.

        Args:
            lengths: sequence lengths of shape ``(B,)`` in an integer dtype, none negative,
                with a sum that fits the int32 offsets of the variable-length kernels.
            rel_pos_kernel: as for the constructor.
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
            return cls(packed, rel_pos_kernel=rel_pos_kernel)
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
        return cls(packed, rel_pos_kernel=rel_pos_kernel)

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

    @property
    def rel_pos_table_len(self) -> int:
        """The table length ``L``: ``2 * L - 1`` rows for the relative positions ``-(L - 1)`` to ``L - 1``.

        ``rel_pos_max_seqlen``, or the reach of a key window bounded on both sides plus one,
        rounded up like ``padded_max_seqlen``, so that the compiled FlexAttention kernels see few table shapes;
        bounds on the device cost a device read unless ``key_window_max_reach`` is given.
        """
        if self._rel_pos_table_len is None:
            table_len = self.rel_pos_max_seqlen
            # a bounded batch may have rows but a length bound of zero, and then the bounds have no entry
            if self.key_window_is_bounded and self.total_tokens > 0 and self.max_seqlen > 0:
                if self._key_window_max_reach is not None:
                    table_len = min(table_len, _padded_size(self._key_window_max_reach + 1, LENGTH_PADDING))
                else:
                    first_key, last_key = self.key_window
                    # reading FakeTensors raises DataDependentOutputException during tracing; keep rel_pos_max_seqlen
                    if not (
                        torch.compiler.is_compiling()
                        or is_fake(first_key)
                        or is_fake(last_key)
                        or is_fake(self.position_ids)
                    ):
                        if self.key_window_per_token:
                            positions = self.position_ids.to(first_key.device)
                        else:
                            positions = torch.arange(self.max_seqlen, device=first_key.device)
                        reach = torch.maximum(
                            (positions - first_key).max(), (last_key.to(first_key.device) - positions).max()
                        )
                        table_len = min(table_len, _padded_size(int(reach.clamp(min=0)) + 1, LENGTH_PADDING))
            self._rel_pos_table_len = table_len
        return self._rel_pos_table_len

    def key_spans(self) -> tuple[Tensor, Tensor]:
        """The keys of every token as a span ``[start, end)`` of the token axis, two tensors of shape ``(T_total,)``.

        The utterance of the token, narrowed to the key window when the context has one,
        and ending at the token itself for causal attention.
        """
        if self._key_spans is None:
            offsets = self.cu_seqlens.to(torch.int64)
            sequence_ids = self.sequence_ids
            if self.bounded:
                # the slack rows belong to no utterance: the sentinel gives them an empty span
                sequence_ids = torch.where(sequence_ids < self.lengths.numel(), sequence_ids, -1)
            first = offsets[sequence_ids]
            start, end = first, offsets[sequence_ids + 1]
            # without a position (a bounded batch without tokens) no bound narrows the empty spans
            if self.key_window is not None and self.max_seqlen > 0:
                first_key, last_key = self.key_window
                positions = self.position_ids
                # the bounds of every token: as given, or looked up by the token's position
                rows = slice(None) if self.key_window_per_token else positions
                if first_key is not None:
                    start = first + torch.minimum(first_key.to(self.device)[rows], positions)
                if last_key is not None:
                    end = torch.minimum(first + torch.maximum(last_key.to(self.device)[rows], positions) + 1, end)
            if self.causal:
                end = torch.minimum(end, first + self.position_ids + 1)
            self._key_spans = (start, end)
        return self._key_spans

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

    def block_mask(self) -> BlockMask:
        """The block mask of the utterances and the key window over the padded token axis, built once per batch."""
        if self._block_mask is None:
            self._block_mask = document_block_mask(
                self.sequence_ids,
                self.cu_seqlens,
                self.total_tokens,
                padded_total_tokens=self.padded_total_tokens,
                key_spans=self.key_spans(),
            )
        return self._block_mask

    def bias_rows(self) -> Tensor:
        """The relative-position bias row of every position of the padded token axis.

        Tokens read their own row and the tail beyond the last token reads the last token's row,
        so the kernels gather the bias in bounds without a padded copy of it; the tail is masked.
        """
        if self._bias_rows is None:
            rows = torch.arange(self.padded_total_tokens, device=self.device)
            self._bias_rows = rows.clamp(max=max(self.total_tokens - 1, 0))
        return self._bias_rows


def document_block_mask(
    sequence_ids: Tensor,
    cu_seqlens: Tensor,
    total_tokens: int,
    padded_total_tokens: int | None = None,
    key_spans: tuple[Tensor, Tensor] | None = None,
) -> BlockMask:
    """Build the FlexAttention block mask that confines attention to the utterance of every token, or to its key span.

    Args:
        sequence_ids: utterance index of every token, shape ``(T_total,)``.
        cu_seqlens: cumulative token counts, shape ``(B + 1,)``.
        total_tokens: number of tokens.
        padded_total_tokens: length of the token axis the kernel sees, ``total_tokens`` by default;
            the tail beyond ``total_tokens`` belongs to no utterance and its blocks are skipped.
        key_spans: a narrower attention context than the utterance: the keys of every token
            as a span ``[start, end)`` of the token axis inside its utterance, two tensors of shape ``(T_total,)``
            (see ``PackedAttentionContext.key_spans``, which builds them; they are not checked here);
            the whole utterance by default.

    Returns:
        The block mask over the padded token axis.
    """
    if total_tokens <= 0:
        raise ValueError("document_block_mask needs at least one token.")
    if padded_total_tokens is None:
        padded_total_tokens = total_tokens
    if padded_total_tokens < total_tokens:
        raise ValueError("padded_total_tokens must not be smaller than total_tokens.")
    device = sequence_ids.device
    num_blocks = -(-padded_total_tokens // BLOCK_SIZE)
    if key_spans is None:
        offsets = cu_seqlens.to(torch.int64)
        key_spans = (offsets[sequence_ids], offsets[sequence_ids + 1])
    # FlexAttention evaluates the mask on the block-rounded grid, so the tail beyond the last token
    # must index safely; the tail attends to itself, which no token's span reaches.
    tail = num_blocks * BLOCK_SIZE - total_tokens
    span_starts = torch.nn.functional.pad(key_spans[0], (0, tail), value=total_tokens)
    span_ends = torch.nn.functional.pad(key_spans[1], (0, tail), value=num_blocks * BLOCK_SIZE)
    # per query block the spans of its tokens; the tail has none, so it widens no hull and completes no block
    block_span_starts = torch.nn.functional.pad(key_spans[0], (0, tail), value=num_blocks * BLOCK_SIZE)
    block_span_starts = block_span_starts.view(num_blocks, BLOCK_SIZE)
    block_span_ends = torch.nn.functional.pad(key_spans[1], (0, tail), value=0).view(num_blocks, BLOCK_SIZE)
    block_starts = (torch.arange(num_blocks, device=device) * BLOCK_SIZE).view(1, -1)
    block_ends = block_starts + BLOCK_SIZE
    # a key block is needed when it intersects the hull of the key spans of a query block,
    intersects = (block_starts < block_span_ends.amax(dim=1, keepdim=True)) & (
        block_ends > block_span_starts.amin(dim=1, keepdim=True)
    )
    # and complete when every query of the block attends to all of its keys;
    # no span reaches into the tail, so a partially filled block keeps its mask evaluation, as queries and as keys
    full = (block_span_starts.amax(dim=1, keepdim=True) <= block_starts) & (
        block_span_ends.amin(dim=1, keepdim=True) >= block_ends
    )
    partial = intersects & ~full

    def ordered(blocks: Tensor) -> tuple[Tensor, Tensor]:
        count = blocks.sum(dim=-1, dtype=torch.int32)
        indices = torch.argsort(blocks.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
        return count.view(1, 1, num_blocks), indices.view(1, 1, num_blocks, num_blocks)

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx >= span_starts[q_idx]) & (kv_idx < span_ends[q_idx])

    kv_num_blocks, kv_indices = ordered(partial)
    full_kv_num_blocks, full_kv_indices = ordered(full)
    return BlockMask.from_kv_blocks(
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        BLOCK_SIZE=BLOCK_SIZE,
        mask_mod=mask_mod,
        seq_lengths=(padded_total_tokens, padded_total_tokens),
    )


def packed_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    context: PackedAttentionContext,
    *,
    pos_query: Tensor | None = None,
    pos_emb: Tensor | None = None,
    rel_pos_bias: Tensor | None = None,
    dropout_p: float = 0.0,
    scale: float | None = None,
    prefer_fa3: bool = False,
) -> Tensor:
    """Attend within utterances over token-flat queries, keys and values.

    On CUDA, attention without a position term, over the whole utterance or causal (``context.causal``),
    runs variable-length FlashAttention in half precision when available,
    and otherwise, with dropout, variable-length memory-efficient attention;
    attention over the whole utterance with the Transformer-XL position term given by its factors
    runs the Triton kernel of :mod:`nemo.collections.asr.parts.triton.rel_pos_attention`
    (float32, bfloat16 and float16, with dropout) where the context selects it (``context.rel_pos_kernel``);
    everything else runs FlexAttention with the block mask of the context:
    the materialized ``rel_pos_bias``, a limited attention context (``context.key_window``),
    and causal attention with a position term.
    Elsewhere, and for float64 (FlexAttention's kernels compute in float32 at most),
    the utterances are attended one at a time with dense attention,
    which is also the reference of the unit tests.
    Dense attention and memory-efficient attention copy the utterance boundaries from the GPU to the CPU,
    also for a bounded context (capacity mode), so they cannot run inside a CUDA graph capture;
    the other paths copy nothing.

    Args:
        q: queries, shape ``(T_total, H, d_k)``.
        k: keys, shape ``(T_total, H, d_k)``.
        v: values, shape ``(T_total, H, d_k)``.
        context: packing metadata of the batch.
        pos_query: queries with their position bias added, shape ``(T_total, H, d_k)``;
            with ``pos_emb`` the Transformer-XL position term ``pos_query[i] . pos_emb[c - (i - j)]``
            of query position ``i`` and key position ``j`` is scaled like the content scores and added to them;
            both or neither.
        pos_emb: projected relative position embedding in the dtype of ``q``, as ``pos_query``,
            shape ``(R, H, d_k)`` with odd ``R``,
            whose row ``c = (R - 1) / 2`` is the relative position zero;
            it covers at least ``context.rel_pos_max_seqlen - 1`` positions each way.
            With a key window bounded on both sides a shorter one serves, provided no key is further
            than ``c`` from its query (``context.rel_pos_table_len`` gives that length),
            which is the caller's contract and not checked (it would take a device read).
        rel_pos_bias: the position term materialized over the relative positions instead of its factors,
            shape ``(T_total, H, R)`` with odd ``R`` and the row convention of ``pos_emb``
            (``R = 2 * max_seqlen - 1`` indexes it by ``max_seqlen - 1 - (i - j)``);
            the form of the FlexAttention and reference paths, which it keeps on.
            Any floating-point dtype; the output keeps the dtype of ``q``.
        dropout_p: dropout on the attention weights, in ``[0, 1]``, supported by every path but FlexAttention
            (see ``packed_attention_supports_dropout``);
            ``1.0`` drops every weight, so the result is zero on every path.
        scale: finite score scale, ``1 / sqrt(d_k)`` by default; zero gives uniform weights,
            a negative scale turns the order of the scores around;
            a one-element tensor or NumPy scalar is read as a number, so it must not require a gradient.
        prefer_fa3: prefer FlashAttention 3 on Hopper for bidirectional bfloat16 variable-length FlashAttention.

    Returns:
        Context vectors of shape ``(T_total, H, d_k)``.

    Raises:
        ValueError: for inputs that do not match the context or each other (shape, dtype of ``q``, ``k``,
            ``v``, ``pos_query`` and ``pos_emb``, device) and for scalars outside their ranges,
            checked before the dispatch so that the backends reject these calls alike.
        NotImplementedError: on CUDA for a ``dropout_p`` inside ``(0, 1)`` where FlexAttention would have to apply it.
    """
    if not 0.0 <= dropout_p <= 1.0:
        raise ValueError(f"dropout_p must be in [0, 1], got {dropout_p}.")
    if isinstance(scale, Tensor) and scale.requires_grad:
        raise ValueError("scale is read as a number, so it must not require a gradient.")
    # the compiled FlexAttention kernel takes a Python number
    scale = None if scale is None else float(scale)
    if scale is not None and not math.isfinite(scale):
        raise ValueError(f"scale must be finite, got {scale}.")
    tensors = {"q": q, "k": k, "v": v, "pos_query": pos_query, "pos_emb": pos_emb, "rel_pos_bias": rel_pos_bias}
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
    if rel_pos_bias is not None and pos_query is not None:
        raise ValueError("The position term comes either as rel_pos_bias or as pos_query and pos_emb, not both.")
    if pos_query is not None and (pos_query.dtype != q.dtype or pos_emb.dtype != q.dtype):
        # the kernel and the materialization take the factors in the dtype of the queries
        raise ValueError(
            f"pos_query and pos_emb must have the dtype {q.dtype} of q, got {pos_query.dtype} and {pos_emb.dtype}."
        )
    if rel_pos_bias is not None:
        if not rel_pos_bias.is_floating_point():
            raise ValueError(f"rel_pos_bias must have a floating-point dtype, got {rel_pos_bias.dtype}.")
        if rel_pos_bias.dtype == torch.float64 and q.dtype != torch.float64:
            # FlexAttention compiles no float64; the scores of narrower queries gain nothing from it
            rel_pos_bias = rel_pos_bias.to(torch.float32)
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    if pos_query is not None and (
        pos_query.shape != q.shape
        or pos_emb.ndim != 3
        or pos_emb.shape[1:] != q.shape[1:]
        or pos_emb.shape[0] % 2 == 0
    ):
        raise ValueError(
            f"pos_query must have the shape {tuple(q.shape)} of q "
            f"and pos_emb the shape (R, {q.shape[1]}, {q.shape[2]}) with an odd R, "
            f"got {tuple(pos_query.shape)} and {tuple(pos_emb.shape)}."
        )
    if rel_pos_bias is not None and (
        rel_pos_bias.ndim != 3 or rel_pos_bias.shape[:2] != q.shape[:2] or rel_pos_bias.shape[2] % 2 == 0
    ):
        raise ValueError(
            f"rel_pos_bias must have shape ({q.shape[0]}, {q.shape[1]}, W) with an odd W, "
            f"got {tuple(rel_pos_bias.shape)}."
        )
    rel_positions = pos_emb.shape[0] if pos_emb is not None else None
    if rel_pos_bias is not None:
        rel_positions = rel_pos_bias.shape[-1]
    if rel_positions is not None and not context.key_window_is_bounded and rel_positions < 2 * context.max_seqlen - 1:
        raise ValueError(
            f"The position term covers {rel_positions} relative positions, but the utterances reach "
            f"{2 * context.max_seqlen - 1} (2 * max_seqlen - 1); only a key window bounded on both sides "
            "takes a narrower one."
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
        if rel_pos_bias is not None:
            anchor = anchor + rel_pos_bias.sum()
        return v + 0.0 * anchor.to(v.dtype)
    if dropout_p == 1.0:
        # every weight is dropped, as nn.Dropout(1.0) on the attention weights would:
        # zeros that keep the inputs in the autograd graph, the same on every backend
        # (FlashAttention raises for it, FlexAttention has no dropout).
        # Each input is zeroed on its own, so that no sum of large values overflows on the way.
        out = 0.0 * q + 0.0 * k + 0.0 * v
        for position_input in (pos_query, pos_emb, rel_pos_bias):
            if position_input is not None:
                out = out + (0.0 * position_input).sum().to(out.dtype)
        return out
    if scale <= 0.0:
        # the kernels take a positive scale: the sign of the scale, or its zero, goes into the query side
        # of the content scores and of the position term, which the scale multiplies alike
        factor = -1.0 if scale < 0.0 else 0.0
        q = factor * q
        pos_query = None if pos_query is None else factor * pos_query
        rel_pos_bias = None if rel_pos_bias is None else factor * rel_pos_bias
        scale = -scale if scale < 0.0 else 1.0
    if q.is_cuda and q.dtype != torch.float64:
        # variable-length FlashAttention knows the utterance boundaries only, not a window inside them
        if pos_query is None and rel_pos_bias is None and context.key_window is None:
            if prefer_fa3 and not context.causal and dropout_p == 0.0:
                flash = _flash_attention_varlen(q, prefer_fa3=True)
            else:
                flash = _flash_attention_varlen(q)
            if flash is not None:
                q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
                out = flash(
                    q,
                    k,
                    v,
                    context.cu_seqlens,
                    context.cu_seqlens,
                    context.max_seqlen,
                    context.max_seqlen,
                    dropout_p=dropout_p,
                    softmax_scale=scale,
                    causal=context.causal,
                )
                return _zero_slack_rows(out, context)
            if dropout_p > 0.0:
                # FlexAttention, the path without dropout, keeps the numerics of earlier versions
                return _efficient_packed_attention(
                    q, k, v, context, context, causal=context.causal, dropout_p=dropout_p, scale=scale
                )
        elif pos_query is not None and context.rel_pos_kernel and q.dtype in PACKED_REL_POS_ATTENTION_DTYPES:
            # the context's lengths and max_seqlen agree by construction: no device read for the check
            return packed_rel_pos_attention(
                q,
                k,
                v,
                pos_query,
                pos_emb,
                context.seq_starts,
                context.seq_lens,
                context.max_seqlen,
                dropout_p=dropout_p,
                scale=scale,
                check_lengths=False,
            )
        if dropout_p > 0.0:
            raise NotImplementedError(
                "FlexAttention has no dropout on the attention weights. "
                "rel_pos attention keeps its dropout through its Triton kernel "
                "(Triton installed, float32, bfloat16 or float16, the full attention context only), "
                "abs_pos and rope attention through variable-length FlashAttention or memory-efficient attention "
                "(the full or the causal attention context); "
                "otherwise, as for a limited attention context, "
                "set dropout_att: 0 on the encoder for packed sequences."
            )
        out = _flex_packed_attention(
            q, k, v, context, rel_pos_bias=_materialized(pos_query, pos_emb, rel_pos_bias), scale=scale
        )
        return _zero_slack_rows(out, context)
    return _reference_packed_attention(
        q,
        k,
        v,
        context,
        rel_pos_bias=_materialized(pos_query, pos_emb, rel_pos_bias),
        dropout_p=dropout_p,
        scale=scale,
    )


def packed_attention_supports_dropout(
    device: torch.device,
    dtype: torch.dtype,
    head_dim: int,
    *,
    rel_pos: bool = False,
    rel_pos_kernel: bool = True,
    limited_context: bool = False,
    causal: bool = False,
) -> bool:
    """Whether ``packed_attention`` applies dropout on this device, dtype and head width: the dispatch rule.

    Off CUDA, and on CUDA in float64, it always does (the dense reference path).
    On CUDA without a position term, over the whole utterance or causal (``causal``), it always does:
    variable-length FlashAttention where it runs, variable-length memory-efficient attention otherwise.
    With the Transformer-XL position term (``rel_pos``), only where its Triton kernel runs:
    over the whole utterance, selected (``rel_pos_kernel``, the switch of the ``PackedAttentionContext``),
    Triton installed, in float32, bfloat16 or float16.
    FlexAttention, the path otherwise and the path of every limited attention context (``limited_context``),
    has no dropout.
    """
    if device.type != 'cuda' or dtype == torch.float64:
        return True
    if limited_context:
        return False
    if rel_pos:
        return not causal and rel_pos_kernel and TRITON_AVAILABLE and dtype in PACKED_REL_POS_ATTENTION_DTYPES
    return True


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


def _padded_size(value: int, floor: int) -> int:
    """Round ``value`` up to a power of two, at least ``floor`` (a power of two itself)."""
    return max(floor, 1 << max(value - 1, 0).bit_length())


@functools.cache
def _compiled_flex_attention() -> Callable:
    """FlexAttention compiled statically per shape, at the first call so that importing the encoders stays cheap.

    The compile goes through a function of this module, not through ``flex_attention`` itself:
    Dynamo keeps a compiled function's entries on its code object and counts them against the recompile limit there,
    so the kernels of this module would otherwise share the cache, and the limit, with every other compile
    of ``flex_attention`` in the process (the Transformer encoders compile it with dynamic shapes),
    and the entries of one site would send the other to eager FlexAttention.
    """

    def packed_flex_attention(q, k, v, score_mod, block_mask, scale):
        return flex_attention(q, k, v, score_mod=score_mod, block_mask=block_mask, scale=scale)

    return torch.compile(packed_flex_attention, dynamic=False)


def _recompile_limit_patch():
    """Dynamo settings for the per-shape FlexAttention kernels: room for RECOMPILE_LIMIT shapes, an error beyond."""
    # torch renamed `cache_size_limit` to `recompile_limit`; older versions have only the old name
    name = "recompile_limit" if hasattr(torch._dynamo.config, "recompile_limit") else "cache_size_limit"
    settings = {name: max(getattr(torch._dynamo.config, name), RECOMPILE_LIMIT)}
    if hasattr(torch._dynamo.config, "fail_on_recompile_limit_hit"):
        settings["fail_on_recompile_limit_hit"] = True
    return torch._dynamo.config.patch(**settings)


def _flash_attention_varlen(q: Tensor, *, prefer_fa3: bool = False) -> Callable | None:
    """The variable-length FlashAttention provider for bias-free attention, or None when it does not apply."""
    head_dim = q.shape[-1]
    if q.dtype not in (torch.float16, torch.bfloat16) or head_dim > 256 or head_dim % 8 != 0:
        return None
    # a function-level import: the modules package initializes the encoders, which import this module
    from nemo.collections.asr.modules.transformer_encoder_utils import _select_flash_attention_varlen

    # the same width rule as packed_attention_supports_dropout
    return _select_flash_attention_varlen(q, static_eligible=True, prefer_fa3=prefer_fa3)


def _materialized(pos_query: Tensor | None, pos_emb: Tensor | None, rel_pos_bias: Tensor | None) -> Tensor | None:
    """The unscaled position term over all relative positions, shape ``(T_total, H, R)``, from either form."""
    if pos_query is None:
        return rel_pos_bias
    return torch.einsum("thd,rhd->thr", pos_query, pos_emb)


def _flex_packed_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    context: PackedAttentionContext,
    *,
    rel_pos_bias: Tensor | None,
    scale: float,
) -> Tensor:
    total_tokens = context.total_tokens
    padded_total = context.padded_total_tokens
    tail = padded_total - total_tokens
    head_dim = q.shape[-1]
    # the power-of-two head width the kernels are tuned for, see FLEX_MIN_HEAD_DIM;
    # zero features change neither the scores nor the context vectors, and the output is sliced back
    width_pad = _padded_size(head_dim, FLEX_MIN_HEAD_DIM) - head_dim

    def pad_tokens(tensor: Tensor) -> Tensor:
        return torch.nn.functional.pad(tensor, (0, width_pad, 0, 0, 0, tail)) if tail or width_pad else tensor

    is_traced = torch.compiler.is_compiling() or is_fake(q)
    score_mod = None
    if rel_pos_bias is not None:
        bias = rel_pos_bias
        rows = context.bias_rows()
        if not is_traced:
            # the bias keeps its token axis (no padded copy), which the static compile would otherwise
            # specialize on, one kernel per distinct token total of a run; the mark keeps that axis symbolic
            torch._dynamo.maybe_mark_dynamic(bias, 0)
        # the bias covers the relative positions (W - 1) / 2 down to -(W - 1) / 2;
        # indices outside an utterance are masked, so clamping only keeps the gather in bounds,
        # and the rows map the padded token axis onto the bias, which is not padded
        center = (bias.shape[-1] - 1) // 2
        last_index = bias.shape[-1] - 1

        def score_mod(score, b, h, q_idx, kv_idx):
            rel = (center - q_idx + kv_idx).clamp(0, last_index)
            return score + bias[rows[q_idx], h, rel] * scale

    q_flex = pad_tokens(q).transpose(0, 1).unsqueeze(0)
    k_flex = pad_tokens(k).transpose(0, 1).unsqueeze(0)
    v_flex = pad_tokens(v).transpose(0, 1).unsqueeze(0)
    block_mask = context.block_mask()
    if is_traced:
        # An outer torch.compile or direct AOT trace captures flex_attention itself.
        out = flex_attention(q_flex, k_flex, v_flex, score_mod=score_mod, block_mask=block_mask, scale=scale)
    else:
        compiled = _compiled_flex_attention()
        with _recompile_limit_patch():
            out = compiled(q_flex, k_flex, v_flex, score_mod=score_mod, block_mask=block_mask, scale=scale)
    return out.squeeze(0).transpose(0, 1)[:total_tokens, :, :head_dim]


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
    center = (rel_pos_bias.shape[-1] - 1) // 2 if rel_pos_bias is not None else 0
    # scaled before the product like torch's scaled_dot_product_attention:
    # a product beyond the half-precision range whose scaled score is in range stays finite.
    # A scale above one is applied after the product, so that it does not enlarge an operand beyond the range.
    root = math.sqrt(min(scale, 1.0))
    # float16 inputs are computed in float32 and the output is cast back: an intermediate of the forward
    # or of the backward pass beyond the float16 range does not turn a representable result into inf
    compute_dtype = torch.float32 if q.dtype == torch.float16 else q.dtype
    span_starts, span_ends = context.key_spans() if context.limits_keys else (None, None)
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
            # relative positions beyond a narrow bias lie outside the key window and are masked below;
            # advanced indices around the head slice move the heads to the last axis
            rel = (center - rows + cols).clamp(0, rel_pos_bias.shape[-1] - 1)
            bias = rel_pos_bias[start:end][rows, :, rel]
            # a bias of another floating-point dtype: the sum and the softmax run in the wider of the two,
            # as FlexAttention adds a float32 bias to half-precision scores
            wider = torch.promote_types(scores.dtype, bias.dtype)
            scores = scores.to(wider) + bias.permute(2, 0, 1).to(wider) * scale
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
