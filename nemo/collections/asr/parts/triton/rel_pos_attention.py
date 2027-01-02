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

"""Self-attention over sequence-packed activations, with dropout on the attention weights.

Relative positions are optional. Without them, the kernels do not compute the position term.

The utterances of a batch are concatenated along the token axis;
``seq_starts`` and ``seq_lens`` say where each one lies, so gaps between them are allowed,
and a program of the kernels never reads or writes a row outside its utterance.
Queries, keys and values have shape ``(T_total, H, D)``.
The score of query position ``i`` and key position ``j`` of one utterance is
``scale * q_i . k_j + scale * pos_query_i . pos_emb[c - (i - j)]`` with ``c = lookback``,
the convention of ``RelPositionMultiHeadAttention`` (``rel_shift`` selects the same entries in the padded forward).

The position term has shape ``(T_total, H, R)``, with one column for each distance in ``pos_emb``.
It is computed from ``pos_query`` and ``pos_emb`` inside the custom ops, in the forward and again in the backward,
so it is never saved for the backward and no layer retains one;
the kernels read it through 64-bit offsets,
because ``H * T_total * R`` can exceed 2**31 for large packed batches.
Its buffer is ``(H, T_total, R)`` with ``R`` rounded up to a multiple of eight,
because an odd leading dimension sends the GEMMs to slow unaligned kernels;
the kernels take the strides of the ``(T_total, H, R)`` view.

Dropout on the attention weights is a Philox hash of the global query row and the local key column,
with the head mixed into the seed, so the backward recomputes the mask instead of storing it.
The seed is a one-element device tensor read inside the kernels:
drawn on the device for every call, so a CUDA-graph replay draws a fresh mask,
or given by the caller for a reproducible run.
The gradient of the position term is row-owned (every query row writes its own row), without atomics,
so the backward is deterministic.

Each query attends to one contiguous range of keys. ``spans`` contains these ranges.
Without ``spans``, each query attends to its whole utterance.
Full, causal and chunked contexts differ only in the ranges, so the same kernels support all of them.
The kernels do not compute tiles that are fully outside the ranges.
They mask the keys outside the ranges in the other tiles.

One head dimension serves queries, keys, values and the position embedding, as in RETURNN's kernel
(``returnn/torch/util/rel_pos_att_triton.py`` of https://github.com/rwth-i6/returnn), which this follows.
The backward recomputes ``delta = sum_j p_ij dp_ij`` in a pass of its own
instead of the flash-attention shortcut ``rowsum(out * d_out)``, which holds only for an exactly accumulated ``out``;
with bf16 storage the shortcut's rounding error enters the position-term gradient as a per-row bias.

The tiles of the four kernels are tuned on a GB300 (228 KB of shared memory per block).
A GPU with less shared memory refuses the first configuration at its first launch (Triton's ``OutOfResources``);
the launch then steps down a ladder of smaller tiles, once per kernel, device, dtype and head width,
so the kernels run on workstation and consumer GPUs as well, at a lower speed.
"""

import math
from typing import Callable

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.runtime.errors import OutOfResources

__all__ = ["PACKED_REL_POS_ATTENTION_DTYPES", "attention_spans", "packed_rel_pos_attention"]

# the dtypes the kernels read and write; the softmax and the accumulations run in float32 either way
PACKED_REL_POS_ATTENTION_DTYPES = (torch.float32, torch.bfloat16, torch.float16)

# Tiles (BLOCK_M, BLOCK_N, warps, pipeline stages);
# the first entry of each ladder is the configuration tuned on a GB300, the later ones need less shared memory.
# The forward: 64 x 128 tiles with eight warps and two stages (tuned at D = 128; 148 KB in float32).
FORWARD_TILES = ((64, 128, 8, 2), (64, 64, 8, 2), (64, 64, 4, 1), (32, 64, 4, 1), (32, 32, 4, 1))
# The backward kernels.
BACKWARD_TILES = ((64, 64, 4, 3), (32, 32, 4, 3), (32, 32, 4, 1), (16, 32, 4, 1))
# The tiles for D > 64 and for a limited context.
BACKWARD_TILES_WIDE = BACKWARD_TILES[1:]
# A limited context has few keys for each query. Smaller tiles compute fewer masked keys.
FORWARD_TILES_WINDOW = ((32, 64, 4, 2), (32, 64, 4, 1), (32, 32, 4, 1))
# the head enters the dropout seed through this stride
DROPOUT_HEAD_SEED_STRIDE = tl.constexpr(1000003)


def attention_spans(key_start: Tensor, key_end: Tensor) -> Tensor:
    """Return the attention mask for ``packed_rel_pos_attention`` as ranges of rows.

    The input gives the range of keys for each query.
    The backward pass also needs the range of queries for each key. This function calculates it.

    Args:
        key_start: first key of each query, integer, shape ``(T_total,)``. The values must not decrease.
        key_end: last key of each query plus one, integer, shape ``(T_total,)``. The values must not decrease.
            For rows outside all utterances, ``key_end`` must be equal to ``key_start``.

    Returns:
        ``key_start``, ``key_end``, ``query_start`` and ``query_end`` in one int32 tensor, shape ``(4, T_total)``.
    """
    rows = torch.arange(key_start.numel(), device=key_start.device, dtype=key_start.dtype)
    # key_start and key_end do not decrease, so the queries of each key are also one contiguous range.
    # The first query is the first one with key_end > key. The range stops at the first one with key_start > key.
    query_start = torch.searchsorted(key_end, rows, right=True)
    query_end = torch.searchsorted(key_start, rows, right=True)
    return torch.stack((key_start, key_end, query_start, query_end)).to(torch.int32)


def packed_rel_pos_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    pos_query: Tensor | None,
    pos_emb: Tensor | None,
    seq_starts: Tensor,
    seq_lens: Tensor,
    max_seqlen: int,
    *,
    spans: Tensor | None = None,
    lookback: int | None = None,
    dropout_p: float = 0.0,
    dropout_seed: Tensor | None = None,
    scale: float | None = None,
    check_lengths: bool = True,
) -> Tensor:
    """Self-attention inside each utterance of a packed batch, with optional relative positions.

    Args:
        q: queries with the content bias added, shape ``(T_total, H, D)``; float32, bfloat16 or float16.
        k: keys, shape ``(T_total, H, D)``, dtype of ``q``.
        v: values, shape ``(T_total, H, D)``, dtype of ``q``.
        pos_query: queries with the position bias added, shape ``(T_total, H, D)``, dtype of ``q``.
            For attention without relative positions, set ``pos_query`` and ``pos_emb`` to None.
        pos_emb: projected relative position embeddings, shape ``(R, H, D)``, dtype of ``q``.
            The table has one row for each distance. Row ``lookback`` is distance zero.
            The rows before it are for keys before the query. The rows after it are for keys after the query.
        seq_starts: first row of every utterance, shape ``(B,)``, integer.
        seq_lens: rows of every utterance, shape ``(B,)``, integer; the rows between the utterances are never read.
        max_seqlen: longest utterance, a host integer, which sizes the launch grid;
            a length beyond it is rejected (``check_lengths``).
        spans: the attention mask from ``attention_spans``, or None for the full context.
        lookback: maximum distance from a query to the keys before it.
            For the ``chunked_limited`` context ``[60, 4]``, it is 64.
            If it is None, ``pos_emb`` must have ``2 * max_seqlen - 1`` rows.
        dropout_p: dropout probability on the attention weights, up to one;
            at one every weight is dropped and the output is zero, as ``nn.Dropout(1.0)`` on the weights.
        dropout_seed: one-element integer tensor with the Philox seed for a reproducible mask;
            drawn on the device of ``q`` by default, which gives a fresh mask on every CUDA-graph replay.
        scale: factor of both score terms, ``1 / sqrt(D)`` by default.
        check_lengths: read the lengths from the device once and reject one beyond ``max_seqlen``,
            which would otherwise leave the query rows past the launched tiles zero
            and send the position lookups past the table. The read is impossible in compiled code and under
            CUDA-graph capture, so a compiled or captured call with the check on is refused:
            such a caller validates the lengths against ``max_seqlen`` itself, outside the compiled region,
            and passes ``False``, as the ``PackedAttentionContext`` of the encoders does for metadata whose
            bound holds by construction, which keeps the launch free of device reads.

    Returns:
        Context vectors of shape ``(T_total, H, D)`` and the dtype of ``q``; rows outside every utterance are zero.
    """
    if q.ndim != 3:
        raise ValueError(f"q must have shape (T_total, H, D), got {tuple(q.shape)}.")
    if not q.is_cuda:
        raise RuntimeError("The packed relative-position attention kernel requires CUDA tensors.")
    if q.dtype not in PACKED_REL_POS_ATTENTION_DTYPES:
        raise TypeError(f"q must be float32, bfloat16 or float16, got {q.dtype}.")
    if (pos_query is None) != (pos_emb is None):
        raise ValueError("pos_query and pos_emb come together: give both or neither.")
    rel_pos = pos_query is not None
    for name, tensor in (("k", k), ("v", v), ("pos_query", pos_query if rel_pos else q)):
        if tensor.shape != q.shape:
            raise ValueError(f"{name} must have the shape of q {tuple(q.shape)}, got {tuple(tensor.shape)}.")
    if not rel_pos:
        # the custom op requires tensors, so use empty ones
        pos_query = pos_emb = q.new_empty((0,) + tuple(q.shape[1:]))
    for name, tensor in (("k", k), ("v", v), ("pos_query", pos_query), ("pos_emb", pos_emb)):
        if tensor.dtype != q.dtype or tensor.device != q.device:
            raise TypeError(f"{name} must be {q.dtype} on {q.device}, got {tensor.dtype} on {tensor.device}.")
    total, heads, head_dim = q.shape
    if max_seqlen < 0:
        raise ValueError(f"max_seqlen must not be negative, got {max_seqlen}.")
    rows = pos_emb.shape[0]
    if lookback is None:
        lookback = max(max_seqlen - 1, 0)
        rows = 2 * lookback + 1
    if rel_pos and (pos_emb.shape != (rows, heads, head_dim) or not 0 <= lookback < rows):
        raise ValueError(
            f"pos_emb must have shape ({rows}, {heads}, {head_dim}), and lookback must be one of its rows, "
            f"got shape {tuple(pos_emb.shape)} and lookback {lookback}."
        )
    if seq_starts.shape != seq_lens.shape or seq_starts.ndim != 1:
        raise ValueError(
            f"seq_starts and seq_lens must have shape (B,), got {tuple(seq_starts.shape)} and {tuple(seq_lens.shape)}."
        )
    for name, tensor in (("seq_starts", seq_starts), ("seq_lens", seq_lens)):
        if tensor.dtype not in (torch.int32, torch.int64) or tensor.device != q.device:
            raise TypeError(f"{name} must be int32 or int64 on {q.device}, got {tensor.dtype} on {tensor.device}.")
    if not 0.0 <= dropout_p <= 1.0:
        raise ValueError(f"dropout_p must be in [0, 1], got {dropout_p}.")
    if total * heads * head_dim >= 2**31:
        raise ValueError(
            f"q with {total} x {heads} x {head_dim} elements exceeds the 32-bit row offsets of the kernels."
        )
    if spans is not None and (spans.shape != (4, total) or spans.dtype != torch.int32 or spans.device != q.device):
        raise ValueError(f"spans must be the int32 result of attention_spans for {total} rows on {q.device}.")
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)
    if check_lengths:
        _check_lengths(seq_lens, max_seqlen)
    if total == 0 or max_seqlen == 0 or dropout_p == 1.0:
        # nothing to attend, or every weight dropped: zeros, with a zero gradient edge to every input
        return _zeros_with_gradient_edges(q, k, v, pos_query, pos_emb)
    if dropout_seed is not None and (
        dropout_seed.numel() != 1 or dropout_seed.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            f"dropout_seed must be one integer, got {dropout_seed.dtype} of shape {tuple(dropout_seed.shape)}."
        )
    if dropout_seed is not None:
        dropout_seed = dropout_seed.to(device=q.device, dtype=torch.int32)
    elif dropout_p > 0.0:
        dropout_seed = torch.randint(0, 2**31 - 1, (1,), dtype=torch.int32, device=q.device)
    else:
        dropout_seed = torch.zeros((1,), dtype=torch.int32, device=q.device)
    out, _ = torch.ops.nemo_asr.packed_rel_pos_attention_fwd(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        pos_query.contiguous(),
        pos_emb.contiguous(),
        seq_starts.to(torch.int32),
        seq_lens.to(torch.int32),
        spans,
        max_seqlen,
        lookback,
        dropout_p,
        dropout_seed,
        scale,
    )
    return out


@torch.library.custom_op("nemo_asr::packed_rel_pos_attention_fwd", mutates_args=(), device_types="cuda")
def _attention_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    pos_query: Tensor,
    pos_emb: Tensor,
    seq_starts: Tensor,
    seq_lens: Tensor,
    spans: Tensor | None,
    max_seqlen: int,
    lookback: int,
    dropout_p: float,
    dropout_seed: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor]:
    # the inputs are made contiguous here as well: a compiled graph may feed the op any layout,
    # and the kernels read the starts and lengths with unit stride
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    seq_starts, seq_lens = seq_starts.contiguous(), seq_lens.contiguous()
    spans = None if spans is None else spans.contiguous()
    pos_emb = _padded_rows(pos_emb.contiguous())
    position_term = _position_term(pos_query.contiguous(), pos_emb, scale)
    out, lse = _forward(
        q,
        k,
        v,
        _term_view(position_term),
        seq_starts,
        seq_lens,
        spans,
        max_seqlen,
        lookback,
        dropout_p,
        dropout_seed,
        scale,
    )
    return out, lse


@_attention_fwd.register_fake
def _attention_fwd_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    pos_query: Tensor,
    pos_emb: Tensor,
    seq_starts: Tensor,
    seq_lens: Tensor,
    spans: Tensor | None,
    max_seqlen: int,
    lookback: int,
    dropout_p: float,
    dropout_seed: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor]:
    del (
        k,
        v,
        pos_query,
        pos_emb,
        seq_starts,
        seq_lens,
        spans,
        max_seqlen,
        lookback,
        dropout_p,
        dropout_seed,
        scale,
    )
    # new_empty, not empty_like: the outputs are contiguous whatever the traced input layout
    return q.new_empty(tuple(q.shape)), q.new_empty(tuple(q.shape[:2]), dtype=torch.float32)


@torch.library.custom_op("nemo_asr::packed_rel_pos_attention_bwd", mutates_args=(), device_types="cuda")
def _attention_bwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    pos_query: Tensor,
    pos_emb: Tensor,
    seq_starts: Tensor,
    seq_lens: Tensor,
    spans: Tensor | None,
    max_seqlen: int,
    lookback: int,
    lse: Tensor,
    d_out: Tensor,
    dropout_p: float,
    dropout_seed: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    q, k, v, pos_query = q.contiguous(), k.contiguous(), v.contiguous(), pos_query.contiguous()
    seq_starts, seq_lens = seq_starts.contiguous(), seq_lens.contiguous()
    spans = None if spans is None else spans.contiguous()
    total, heads, head_dim = q.shape
    width = pos_emb.shape[0]
    pos_emb = _padded_rows(pos_emb.contiguous())
    position_term = _position_term(pos_query, pos_emb, scale)
    # the position-term gradient takes the layout of the term; zeroed as a whole, the padding columns stay zero
    d_position_term = torch.zeros_like(position_term, dtype=torch.float32)
    dq, dk, dv = _backward(
        q,
        k,
        v,
        _term_view(position_term),
        seq_starts,
        seq_lens,
        spans,
        max_seqlen,
        lookback,
        lse,
        d_out.contiguous(),
        dropout_p,
        dropout_seed,
        scale,
        _term_view(d_position_term),
    )
    del position_term
    dq, dk, dv = dq.to(q.dtype), dk.to(q.dtype), dv.to(q.dtype)
    if width == 0:
        return dq, dk, dv, torch.zeros_like(pos_query), torch.zeros_like(pos_emb)
    # the chain rule through the position term, GEMMs in the io dtype on the row-padded buffers
    # (the zero padding columns contribute nothing); the scale is applied in float32 before the cast,
    # as the kernels do for the content gradients, since the unscaled term can exceed the float16 range
    d_position_term = d_position_term.mul_(scale).to(q.dtype)
    d_pos_query = torch.empty((heads, total, head_dim), dtype=q.dtype, device=q.device)
    torch.baddbmm(d_pos_query, d_position_term, pos_emb.transpose(0, 1), beta=0.0, out=d_pos_query)
    # rows outside every utterance have a zero gradient row, but their position queries may hold anything,
    # and zero times a non-finite payload is NaN: they are zeroed for this GEMM
    pos_query = torch.where(_utterance_rows(seq_starts, seq_lens, total)[:, None, None], pos_query, 0.0)
    d_pos_emb = torch.empty((heads, pos_emb.shape[0], head_dim), dtype=q.dtype, device=q.device)
    torch.baddbmm(d_pos_emb, d_position_term.transpose(1, 2), pos_query.transpose(0, 1), beta=0.0, out=d_pos_emb)
    return (
        dq,
        dk,
        dv,
        d_pos_query.permute(1, 0, 2).contiguous(),
        d_pos_emb[:, :width].permute(1, 0, 2).contiguous(),
    )


@_attention_bwd.register_fake
def _attention_bwd_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    pos_query: Tensor,
    pos_emb: Tensor,
    seq_starts: Tensor,
    seq_lens: Tensor,
    spans: Tensor | None,
    max_seqlen: int,
    lookback: int,
    lse: Tensor,
    d_out: Tensor,
    dropout_p: float,
    dropout_seed: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    del seq_starts, seq_lens, spans, max_seqlen, lookback, lse, d_out, dropout_p, dropout_seed, scale
    return (
        q.new_empty(tuple(q.shape)),
        k.new_empty(tuple(k.shape)),
        v.new_empty(tuple(v.shape)),
        pos_query.new_empty(tuple(pos_query.shape)),
        pos_emb.new_empty(tuple(pos_emb.shape)),
    )


def _setup_context(ctx, inputs, output):
    q, k, v, pos_query, pos_emb, seq_starts, seq_lens, spans, max_seqlen, lookback, *rest = inputs
    dropout_p, dropout_seed, scale = rest
    _, lse = output
    ctx.save_for_backward(q, k, v, pos_query, pos_emb, seq_starts, seq_lens, spans, lse, dropout_seed)
    ctx.max_seqlen, ctx.lookback = max_seqlen, lookback
    ctx.dropout_p, ctx.scale = dropout_p, scale


def _autograd_backward(ctx, d_out, d_lse):
    del d_lse  # the log-sum-exp is an internal output of the forward
    q, k, v, pos_query, pos_emb, seq_starts, seq_lens, spans, lse, dropout_seed = ctx.saved_tensors
    dq, dk, dv, d_pos_query, d_pos_emb = torch.ops.nemo_asr.packed_rel_pos_attention_bwd(
        q,
        k,
        v,
        pos_query,
        pos_emb,
        seq_starts,
        seq_lens,
        spans,
        ctx.max_seqlen,
        ctx.lookback,
        lse,
        d_out,
        ctx.dropout_p,
        dropout_seed,
        ctx.scale,
    )
    return dq, dk, dv, d_pos_query, d_pos_emb, None, None, None, None, None, None, None, None


torch.library.register_autograd(
    "nemo_asr::packed_rel_pos_attention_fwd", _autograd_backward, setup_context=_setup_context
)


def _padded_rows(pos_emb: Tensor) -> Tensor:
    """``(R, H, D)`` to ``(R rounded up to a multiple of eight, H, D)`` with zero rows appended."""
    width = pos_emb.shape[0]
    padded = pos_emb.new_zeros((-(-width // 8) * 8,) + tuple(pos_emb.shape[1:]))
    padded[:width] = pos_emb
    return padded


def _position_term(pos_query: Tensor, pos_emb: Tensor, scale: float) -> Tensor:
    """The scaled position term as an ``(H, T_total, R)`` buffer from ``(T_total, H, D)`` and ``(R, H, D)`` factors."""
    total, heads, _ = pos_query.shape
    buffer = torch.empty((heads, total, pos_emb.shape[0]), dtype=pos_query.dtype, device=pos_query.device)
    # beta 0: the uninitialized buffer is not read
    torch.baddbmm(buffer, pos_query.transpose(0, 1), pos_emb.permute(1, 2, 0), beta=0.0, alpha=scale, out=buffer)
    return buffer


def _term_view(buffer: Tensor) -> Tensor:
    """The ``(T_total, H, R)`` view the kernels index, of an ``(H, T_total, R)`` buffer."""
    return buffer.permute(1, 0, 2)


def _utterance_rows(seq_starts: Tensor, seq_lens: Tensor, total: int) -> Tensor:
    """Boolean mask of the rows inside an utterance, from the starts and lengths on the device (no host read)."""
    marks = torch.zeros(total + 1, dtype=torch.int32, device=seq_starts.device)
    marks.scatter_add_(0, seq_starts.long(), torch.ones_like(seq_starts))
    marks.scatter_add_(0, (seq_starts + seq_lens).long(), -torch.ones_like(seq_starts))
    return torch.cumsum(marks[:-1], 0) > 0


def _check_lengths(seq_lens: Tensor, max_seqlen: int) -> None:
    """Reject a length beyond ``max_seqlen`` with one device read; refuse the call where no read is possible."""
    if seq_lens.numel() == 0:
        return
    if torch.compiler.is_compiling():
        raise RuntimeError(_NO_DEVICE_READ.format(where="in compiled code"))
    with torch.cuda.device(seq_lens.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(_NO_DEVICE_READ.format(where="during CUDA-graph capture"))
        longest = int(seq_lens.max())
    if longest > max_seqlen:
        raise ValueError(
            f"max_seqlen {max_seqlen} is below the longest utterance of {longest} rows: "
            "its rows past the launched tiles would stay zero and its position lookups would pass the table."
        )


_NO_DEVICE_READ = (
    "packed_rel_pos_attention(check_lengths=True) reads the lengths from the device, which is impossible {where}: "
    "validate the lengths against max_seqlen outside the compiled or captured region and pass check_lengths=False."
)


def _zeros_with_gradient_edges(q: Tensor, *inputs: Tensor) -> Tensor:
    """Zeros of the shape and dtype of ``q`` with a zero gradient edge to ``q`` and every input.

    ``torch.where`` with a false condition selects nothing from a tensor and sends it a zero gradient,
    so a non-finite payload (in a gap row, say) reaches neither the output nor a gradient,
    which ``0.0 * tensor`` would not guarantee.
    """
    nothing = torch.zeros((), dtype=torch.bool, device=q.device)
    out = q.new_zeros(tuple(q.shape))
    for tensor in (q, *inputs):
        out = torch.where(nothing, tensor.sum(), out)
    return out


def _forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    position_term: Tensor,
    seq_starts: Tensor,
    seq_lens: Tensor,
    spans: Tensor | None,
    max_seqlen: int,
    lookback: int,
    dropout_p: float,
    dropout_seed: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor]:
    total, heads, head_dim = q.shape
    # zeros, not empty: the kernels write the rows of the utterances only
    out = torch.zeros_like(q)
    lse = torch.empty((total, heads), dtype=torch.float32, device=q.device)
    n_batch = seq_starts.numel()
    limited = spans is not None
    if n_batch and max_seqlen:
        head_dim_block = _head_dim_block(head_dim)
        _launch(
            _forward_kernel,
            FORWARD_TILES_WINDOW if limited else FORWARD_TILES,
            q.device,
            ("forward_window" if limited else "forward", q.device.index, q.dtype, head_dim_block),
            lambda block_m, block_n: (n_batch * heads, triton.cdiv(max_seqlen, block_m)),
            (
                q,
                k,
                v,
                position_term,
                out,
                lse,
                seq_starts,
                seq_lens,
                *(spans[:2].unbind() if limited else (None, None)),
                dropout_seed,
                dropout_p,
                scale,
                q.stride(0),
                q.stride(1),
                position_term.stride(0),
                position_term.stride(1),
                lookback,
            ),
            dict(
                H=heads,
                D=head_dim,
                D_PAD=head_dim_block,
                DROPOUT=dropout_p > 0.0,
                FP32=q.dtype == torch.float32,
                REL_POS=position_term.shape[2] > 0,
            ),
        )
    return out, lse


def _backward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    position_term: Tensor,
    seq_starts: Tensor,
    seq_lens: Tensor,
    spans: Tensor | None,
    max_seqlen: int,
    lookback: int,
    lse: Tensor,
    d_out: Tensor,
    dropout_p: float,
    dropout_seed: Tensor,
    scale: float,
    d_position_term: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    total, heads, head_dim = q.shape
    delta = torch.zeros((total, heads), dtype=torch.float32, device=q.device)
    dq = torch.zeros_like(q, dtype=torch.float32)
    dk = torch.zeros_like(k, dtype=torch.float32)
    dv = torch.zeros_like(v, dtype=torch.float32)
    n_batch = seq_starts.numel()
    limited = spans is not None
    if n_batch and max_seqlen:
        head_dim_block = _head_dim_block(head_dim)
        ladder = BACKWARD_TILES if head_dim_block <= 64 and not limited else BACKWARD_TILES_WIDE
        common = dict(
            H=heads,
            D=head_dim,
            D_PAD=head_dim_block,
            DROPOUT=dropout_p > 0.0,
            FP32=q.dtype == torch.float32,
            REL_POS=position_term.shape[2] > 0,
        )
        strides = (q.stride(0), q.stride(1), position_term.stride(0), position_term.stride(1))
        inputs = (q, k, v, position_term, d_out, lse)
        key_start, key_end, query_start, query_end = spans.unbind() if limited else (None,) * 4
        keys = (seq_starts, seq_lens, key_start, key_end)
        queries = (seq_starts, seq_lens, query_start, query_end)

        def key(name):
            return (f"{name}_window" if limited else name, q.device.index, q.dtype, head_dim_block)

        def rows(block_m, block_n):
            return n_batch * heads, triton.cdiv(max_seqlen, block_m)

        def columns(block_m, block_n):
            return n_batch * heads, triton.cdiv(max_seqlen, block_n)

        options = (dropout_seed, dropout_p, scale, *strides)
        _launch(
            _delta_kernel, ladder, q.device, key("delta"), rows, (*inputs, delta, *keys, *options, lookback), common
        )
        _launch(
            _dkv_kernel,
            ladder,
            q.device,
            key("dkv"),
            columns,
            (*inputs, delta, dk, dv, *queries, *options, lookback),
            common,
        )
        _launch(
            _dq_kernel,
            ladder,
            q.device,
            key("dq"),
            rows,
            (
                *inputs,
                delta,
                dq,
                d_position_term,
                *keys,
                *options,
                d_position_term.stride(0),
                d_position_term.stride(1),
                lookback,
            ),
            common,
        )
    return dq, dk, dv


def _head_dim_block(head_dim: int) -> int:
    return max(16, triton.next_power_of_2(head_dim))


# the ladder entry in use per (kernel, device, dtype, head width)
_tiles_in_use: dict[tuple[str, int, torch.dtype, int], int] = {}


def _launch(
    kernel: triton.JITFunction,
    ladder: tuple[tuple[int, int, int, int], ...],
    device: torch.device,
    key: tuple[str, int, torch.dtype, int],
    grid: Callable[[int, int], tuple[int, int]],
    args: tuple,
    constexprs: dict[str, object],
) -> None:
    """Launch ``kernel`` on ``device`` with the first entry of ``ladder`` that its shared memory takes.

    Triton launches in the current CUDA context, not on the tensors' device, so the device is pinned for the launch.
    Triton refuses a configuration beyond the device's shared memory at its first launch (``OutOfResources``);
    the next entry is tried, and the one that runs is remembered under ``key``.
    ``grid`` maps the tile sizes (BLOCK_M, BLOCK_N) to the launch grid.
    """
    error = None
    for index in range(_tiles_in_use.get(key, 0), len(ladder)):
        block_m, block_n, num_warps, num_stages = ladder[index]
        try:
            with torch.cuda.device(device):
                kernel[grid(block_m, block_n)](
                    *args, BLOCK_M=block_m, BLOCK_N=block_n, num_warps=num_warps, num_stages=num_stages, **constexprs
                )
        except OutOfResources as exc:
            error = exc
            continue
        _tiles_in_use[key] = index
        return
    raise error


@triton.jit
def _load_rows(ptr, rows, h, stride_t, stride_h, offs_d, row_mask, D: tl.constexpr, D_PAD: tl.constexpr):
    """A ``(rows, D_PAD)`` tile of a ``(T_total, H, D)`` tensor at head ``h``, zero outside the rows and past ``D``."""
    ptrs = ptr + rows[:, None] * stride_t + h * stride_h + offs_d[None, :]
    if D_PAD == D:
        mask = row_mask[:, None]
    else:
        mask = row_mask[:, None] & (offs_d < D)[None, :]
    return tl.load(ptrs, mask=mask, other=0.0)


@triton.jit
def _store_rows(ptr, rows, h, stride_t, stride_h, offs_d, row_mask, tile, D: tl.constexpr, D_PAD: tl.constexpr):
    ptrs = ptr + rows[:, None] * stride_t + h * stride_h + offs_d[None, :]
    if D_PAD == D:
        mask = row_mask[:, None]
    else:
        mask = row_mask[:, None] & (offs_d < D)[None, :]
    tl.store(ptrs, tile, mask=mask)


@triton.jit
def _dot(a, b, FP32: tl.constexpr):
    # float32 dots as three TF32 products: the accuracy of float32 on the tensor cores,
    # where plain float32 dots run on the FMA units at several times the time
    if FP32:
        product = tl.dot(a, b, input_precision="tf32x3")
    else:
        product = tl.dot(a, b)
    return product


@triton.jit
def _term_offsets(q_rows, h, rel, stride_bt, stride_bh):
    """64-bit offsets into the position term, whose extent passes 2**31 at large packed batches."""
    return q_rows[:, None].to(tl.int64) * stride_bt + h.to(tl.int64) * stride_bh + rel


@triton.jit
def _keep(dropout_seed, h, q_rows, offs_n, dropout_p):
    """Which (global query row, local key column) pairs keep their weight: a Philox hash with the head in the seed."""
    # the upper 32 bits contain the query row, so the dropout mask does not depend on the size of the packed batch
    offsets = (q_rows[:, None].to(tl.int64) << 32) + offs_n[None, :]
    return tl.rand(tl.load(dropout_seed) + h * DROPOUT_HEAD_SEED_STRIDE, offsets) >= dropout_p


@triton.jit
def _partners(Start, End, rows, row_mask, seq_start, first, n_rows, seq_len):
    """Load the attention range of each row in a tile, and calculate the one range that contains all of them.

    The kernel loops only over the second range.
    The rows are queries and the ranges are keys. In ``_dkv_kernel``, the rows are keys and the ranges are queries.
    If ``Start`` is None, the second range is the whole utterance and ``_attends`` ignores the first ones.
    """
    if Start is None:
        start = rows
        end = rows
        lower = 0
        upper = seq_len
    else:
        start = tl.load(Start + rows, mask=row_mask, other=0)
        end = tl.load(End + rows, mask=row_mask, other=0)
        # Start and End do not decrease, so the first and last rows of the tile give the bounds
        lower = tl.load(Start + seq_start + first) - seq_start
        upper = tl.load(End + seq_start + tl.minimum(first + n_rows, seq_len) - 1) - seq_start
    return start, end, lower, upper


@triton.jit
def _attends(Start, start, end, row_mask, others, other_mask):
    """Return the attention mask of one tile, shape ``(rows, others)``."""
    if Start is None:
        valid = row_mask[:, None] & other_mask[None, :]
    else:
        valid = (others[None, :] >= start[:, None]) & (others[None, :] < end[:, None])
    return valid


@triton.jit
def _forward_kernel(
    Q,
    K,
    V,
    BD,
    Out,
    Lse,
    SeqStarts,
    SeqLens,
    KeyStart,
    KeyEnd,
    Seed,
    dropout_p,
    scale,
    stride_qt,
    stride_qh,
    stride_bt,
    stride_bh,
    lookback,
    H: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DROPOUT: tl.constexpr,
    FP32: tl.constexpr,
    REL_POS: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_m = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    seq_start = tl.load(SeqStarts + b)
    seq_len = tl.load(SeqLens + b)
    if pid_m * BLOCK_M >= seq_len:
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D_PAD)
    q_rows = seq_start + offs_m
    q_mask = offs_m < seq_len
    q = _load_rows(Q, q_rows, h, stride_qt, stride_qh, offs_d, q_mask, D, D_PAD)
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D_PAD], dtype=tl.float32)
    key_start, key_end, first_n, end_n = _partners(
        KeyStart, KeyEnd, q_rows, q_mask, seq_start, pid_m * BLOCK_M, BLOCK_M, seq_len
    )
    for start_n in range(first_n, end_n, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_mask = offs_n < end_n
        k_rows = seq_start + offs_n
        k = _load_rows(K, k_rows, h, stride_qt, stride_qh, offs_d, n_mask, D, D_PAD)
        s = _dot(q, tl.trans(k), FP32) * scale
        valid = _attends(KeyStart, key_start, key_end, q_mask, k_rows, n_mask)
        if REL_POS:
            rel = lookback + offs_n[None, :] - offs_m[:, None]
            s += tl.load(BD + _term_offsets(q_rows, h, rel, stride_bt, stride_bh), mask=valid, other=0.0)
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        # a row without a valid score yet has m_new = -inf; exp(-inf - -inf) would be NaN
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        if DROPOUT:
            keep = _keep(Seed, h, q_rows, offs_n, dropout_p)
            p_use = tl.where(keep, p / (1.0 - dropout_p), 0.0)
        else:
            p_use = p
        v_tile = _load_rows(V, k_rows, h, stride_qt, stride_qh, offs_d, n_mask, D, D_PAD)
        acc += _dot(p_use.to(v_tile.dtype), v_tile, FP32)
        m_i = m_new
    out = acc / l_i[:, None]
    _store_rows(Out, q_rows, h, stride_qt, stride_qh, offs_d, q_mask, out, D, D_PAD)
    tl.store(Lse + q_rows * H + h, m_i + tl.log(l_i), mask=q_mask)


@triton.jit
def _delta_kernel(
    Q,
    K,
    V,
    BD,
    DO,
    Lse,
    Delta,
    SeqStarts,
    SeqLens,
    KeyStart,
    KeyEnd,
    Seed,
    dropout_p,
    scale,
    stride_qt,
    stride_qh,
    stride_bt,
    stride_bh,
    lookback,
    H: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DROPOUT: tl.constexpr,
    FP32: tl.constexpr,
    REL_POS: tl.constexpr,
):
    # delta_i = sum_j p_ij dp_ij from the recomputed weights, see the module docstring
    pid_bh = tl.program_id(0)
    pid_m = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    seq_start = tl.load(SeqStarts + b)
    seq_len = tl.load(SeqLens + b)
    if pid_m * BLOCK_M >= seq_len:
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D_PAD)
    m_mask = offs_m < seq_len
    q_rows = seq_start + offs_m
    q = _load_rows(Q, q_rows, h, stride_qt, stride_qh, offs_d, m_mask, D, D_PAD)
    do = _load_rows(DO, q_rows, h, stride_qt, stride_qh, offs_d, m_mask, D, D_PAD)
    lse = tl.load(Lse + q_rows * H + h, mask=m_mask, other=0.0)
    delta = tl.zeros([BLOCK_M], dtype=tl.float32)
    key_start, key_end, first_n, end_n = _partners(
        KeyStart, KeyEnd, q_rows, m_mask, seq_start, pid_m * BLOCK_M, BLOCK_M, seq_len
    )
    for start_n in range(first_n, end_n, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_mask = offs_n < end_n
        k_rows = seq_start + offs_n
        k = _load_rows(K, k_rows, h, stride_qt, stride_qh, offs_d, n_mask, D, D_PAD)
        v = _load_rows(V, k_rows, h, stride_qt, stride_qh, offs_d, n_mask, D, D_PAD)
        s = _dot(q, tl.trans(k), FP32) * scale
        dp = _dot(do, tl.trans(v), FP32)
        valid = _attends(KeyStart, key_start, key_end, m_mask, k_rows, n_mask)
        if REL_POS:
            rel = lookback + offs_n[None, :] - offs_m[:, None]
            s += tl.load(BD + _term_offsets(q_rows, h, rel, stride_bt, stride_bh), mask=valid, other=0.0)
        s = tl.where(valid, s, float("-inf"))
        p = tl.exp(s - lse[:, None])
        if DROPOUT:
            keep = _keep(Seed, h, q_rows, offs_n, dropout_p)
            dp = tl.where(keep, dp / (1.0 - dropout_p), 0.0)
        delta += tl.sum(tl.where(valid, p * dp, 0.0), 1)
    tl.store(Delta + q_rows * H + h, delta, mask=m_mask)


@triton.jit
def _dkv_kernel(
    Q,
    K,
    V,
    BD,
    DO,
    Lse,
    Delta,
    DK,
    DV,
    SeqStarts,
    SeqLens,
    QueryStart,
    QueryEnd,
    Seed,
    dropout_p,
    scale,
    stride_qt,
    stride_qh,
    stride_bt,
    stride_bh,
    lookback,
    H: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DROPOUT: tl.constexpr,
    FP32: tl.constexpr,
    REL_POS: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    seq_start = tl.load(SeqStarts + b)
    seq_len = tl.load(SeqLens + b)
    if pid_n * BLOCK_N >= seq_len:
        return
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D_PAD)
    n_mask = offs_n < seq_len
    k_rows = seq_start + offs_n
    k = _load_rows(K, k_rows, h, stride_qt, stride_qh, offs_d, n_mask, D, D_PAD)
    v = _load_rows(V, k_rows, h, stride_qt, stride_qh, offs_d, n_mask, D, D_PAD)
    dk = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
    query_start, query_end, first_m, end_m = _partners(
        QueryStart, QueryEnd, k_rows, n_mask, seq_start, pid_n * BLOCK_N, BLOCK_N, seq_len
    )
    for start_m in range(first_m, end_m, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        m_mask = offs_m < end_m
        q_rows = seq_start + offs_m
        q = _load_rows(Q, q_rows, h, stride_qt, stride_qh, offs_d, m_mask, D, D_PAD)
        do = _load_rows(DO, q_rows, h, stride_qt, stride_qh, offs_d, m_mask, D, D_PAD)
        lse = tl.load(Lse + q_rows * H + h, mask=m_mask, other=0.0)
        delta = tl.load(Delta + q_rows * H + h, mask=m_mask, other=0.0)
        s = _dot(q, tl.trans(k), FP32) * scale
        valid = tl.trans(_attends(QueryStart, query_start, query_end, n_mask, q_rows, m_mask))
        if REL_POS:
            rel = lookback + offs_n[None, :] - offs_m[:, None]
            s += tl.load(BD + _term_offsets(q_rows, h, rel, stride_bt, stride_bh), mask=valid, other=0.0)
        s = tl.where(valid, s, float("-inf"))
        p = tl.exp(s - lse[:, None])
        if DROPOUT:
            keep = _keep(Seed, h, q_rows, offs_n, dropout_p)
            p_use = tl.where(keep, p / (1.0 - dropout_p), 0.0)
        else:
            p_use = p
        dv += _dot(tl.trans(p_use.to(do.dtype)), do, FP32)
        dp = _dot(do, tl.trans(v), FP32)
        if DROPOUT:
            dp = tl.where(keep, dp / (1.0 - dropout_p), 0.0)
        # the scale is folded into ds before the dot, as in the flash-attention backward;
        # the scaled dot (dot(trans(ds), q) * scale) miscompiles on Blackwell in bf16 and fp16 (triton-lang/triton#12757)
        ds = tl.where(valid, p * (dp - delta[:, None]) * scale, 0.0)
        dk += _dot(tl.trans(ds.to(q.dtype)), q, FP32)
    _store_rows(DK, k_rows, h, stride_qt, stride_qh, offs_d, n_mask, dk, D, D_PAD)
    _store_rows(DV, k_rows, h, stride_qt, stride_qh, offs_d, n_mask, dv, D, D_PAD)


@triton.jit
def _dq_kernel(
    Q,
    K,
    V,
    BD,
    DO,
    Lse,
    Delta,
    DQ,
    DBD,
    SeqStarts,
    SeqLens,
    KeyStart,
    KeyEnd,
    Seed,
    dropout_p,
    scale,
    stride_qt,
    stride_qh,
    stride_bt,
    stride_bh,
    stride_dbt,
    stride_dbh,
    lookback,
    H: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DROPOUT: tl.constexpr,
    FP32: tl.constexpr,
    REL_POS: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_m = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    seq_start = tl.load(SeqStarts + b)
    seq_len = tl.load(SeqLens + b)
    if pid_m * BLOCK_M >= seq_len:
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D_PAD)
    m_mask = offs_m < seq_len
    q_rows = seq_start + offs_m
    q = _load_rows(Q, q_rows, h, stride_qt, stride_qh, offs_d, m_mask, D, D_PAD)
    do = _load_rows(DO, q_rows, h, stride_qt, stride_qh, offs_d, m_mask, D, D_PAD)
    lse = tl.load(Lse + q_rows * H + h, mask=m_mask, other=0.0)
    delta = tl.load(Delta + q_rows * H + h, mask=m_mask, other=0.0)
    dq = tl.zeros([BLOCK_M, D_PAD], dtype=tl.float32)
    key_start, key_end, first_n, end_n = _partners(
        KeyStart, KeyEnd, q_rows, m_mask, seq_start, pid_m * BLOCK_M, BLOCK_M, seq_len
    )
    for start_n in range(first_n, end_n, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_mask = offs_n < end_n
        k_rows = seq_start + offs_n
        k = _load_rows(K, k_rows, h, stride_qt, stride_qh, offs_d, n_mask, D, D_PAD)
        v = _load_rows(V, k_rows, h, stride_qt, stride_qh, offs_d, n_mask, D, D_PAD)
        s = _dot(q, tl.trans(k), FP32) * scale
        valid = _attends(KeyStart, key_start, key_end, m_mask, k_rows, n_mask)
        if REL_POS:
            rel = lookback + offs_n[None, :] - offs_m[:, None]
            s += tl.load(BD + _term_offsets(q_rows, h, rel, stride_bt, stride_bh), mask=valid, other=0.0)
        s = tl.where(valid, s, float("-inf"))
        p = tl.exp(s - lse[:, None])
        dp = _dot(do, tl.trans(v), FP32)
        if DROPOUT:
            keep = _keep(Seed, h, q_rows, offs_n, dropout_p)
            dp = tl.where(keep, dp / (1.0 - dropout_p), 0.0)
        ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)
        dq += _dot((ds * scale).to(k.dtype), k, FP32)
        if REL_POS:
            # the position-term gradient is ds itself, row-owned: every (i, j) of a row has its own entry
            tl.store(DBD + _term_offsets(q_rows, h, rel, stride_dbt, stride_dbh), ds, mask=valid)
    _store_rows(DQ, q_rows, h, stride_qt, stride_qh, offs_d, m_mask, dq, D, D_PAD)
