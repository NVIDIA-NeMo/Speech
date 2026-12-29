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

"""Depthwise 1-D convolution over sequence-packed activations with explicit utterance boundaries.

The input ``(T_total, C)`` holds the utterances one after another without padding,
and every utterance is given by its start row and its length.
The kernels read the rows of an utterance only, so no gapped or padded copy of the activations is formed,
and rows outside every utterance are neither read nor written.
They follow the register-window depthwise kernels of rwth-i6/returnn (``returnn/triton/depthwise_conv.py``).

The cost follows the rows of the batch, not the longest utterance.
The filter and bias gradients are deterministic,
and the kernels follow new contents, starts and lengths on a CUDA-graph replay.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl
from torch import Tensor

__all__ = ["PACKED_DEPTHWISE_CONV_DTYPES", "packed_depthwise_conv1d"]

PACKED_DEPTHWISE_CONV_DTYPES = (torch.float32, torch.bfloat16, torch.float16)

# output rows, channels and tap chunks per program: row accumulators and one tap chunk stay in registers
BLOCK_R = 16
BLOCK_C = 256
BLOCK_K = 8
NUM_WARPS = 4
# filter-gradient tile and row splits: its (split, tap, channel) float32 scratch is summed afterwards
FILTER_GRAD_BLOCK_R = 8
FILTER_GRAD_BLOCK_K = 16
FILTER_GRAD_SPLITS = 128


@triton.jit
def _window_row(
    acc,
    taps,
    in_base,
    c_mask,
    t0,
    length,
    pad_eff,
    n_chan,
    j: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Load window row ``j`` once (the utterance's input row ``t0 + j - pad_eff``, zero outside ``[0, length)``)
    and add it to the accumulators of the output rows ``i`` it serves through tap chunk entry ``j - i``."""
    t_in = t0 + j - pad_eff
    x = tl.load(in_base + t_in.to(tl.int64) * n_chan, mask=c_mask & (t_in >= 0) & (t_in < length), other=0.0)
    x = x.to(tl.float32)
    new_acc = ()
    for i in tl.static_range(BLOCK_R):
        if j - i >= 0:
            if j - i < BLOCK_K:
                new_acc = new_acc + (acc[i] + x * taps[j - i],)
            else:
                new_acc = new_acc + (acc[i],)
        else:
            new_acc = new_acc + (acc[i],)
    return new_acc


@triton.jit(do_not_specialize=("n_batch", "n_chan", "pad", "width", "flip", "has_bias"))
def _window_kernel(
    In,
    Taps,
    Bias,
    Starts,
    Lens,
    CuBlocks,
    n_batch,
    n_chan,
    pad,
    width,
    Out,
    flip,
    has_bias,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """out[r, c] = bias[c] + sum_k taps[k, c] * in[r + k - pad, c] over the rows of one utterance
    (with flip: out[r, c] = sum_k taps[k, c] * in[r - k + (width - 1 - pad), c]); ``Taps`` is (tap, channel).

    A program owns one row block of one utterance (``CuBlocks``: the cumulative row-block counts)
    and masks its loads and stores to the rows of that utterance, so nothing crosses a boundary."""
    pid = tl.program_id(0)
    if pid < tl.load(CuBlocks + n_batch - 1):
        lo_b = tl.zeros_like(pid)
        hi_b = lo_b + n_batch - 1
        while lo_b < hi_b:
            mid = (lo_b + hi_b) // 2
            if tl.load(CuBlocks + mid) > pid:
                hi_b = mid
            else:
                lo_b = mid + 1
        b = lo_b
        first_block = tl.where(b > 0, tl.load(CuBlocks + tl.maximum(b - 1, 0)), 0)
        t0 = (pid - first_block) * BLOCK_R
        length = tl.load(Lens + b)
        start = tl.load(Starts + b)
        offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = offs_c < n_chan
        base = start.to(tl.int64) * n_chan + offs_c
        acc = (tl.zeros((BLOCK_C,), dtype=tl.float32),) * BLOCK_R
        for k0 in range(0, width, BLOCK_K):
            taps = ()
            for dk in tl.static_range(BLOCK_K):
                k = k0 + dk
                in_bounds = k < width
                tap_idx = tl.where(in_bounds, tl.where(flip != 0, width - 1 - k, k), 0)
                tap = tl.load(Taps + tap_idx.to(tl.int64) * n_chan + offs_c, mask=c_mask & in_bounds, other=0.0)
                taps = taps + (tap.to(tl.float32),)
            pad_eff = pad - k0
            for j in tl.static_range(BLOCK_R + BLOCK_K - 1):
                acc = _window_row(
                    acc,
                    taps,
                    In + base,
                    c_mask,
                    t0,
                    length,
                    pad_eff,
                    n_chan,
                    j=j,
                    BLOCK_R=BLOCK_R,
                    BLOCK_K=BLOCK_K,
                )
        bias = tl.load(Bias + offs_c, mask=c_mask & (has_bias != 0), other=0.0).to(tl.float32)
        n_valid = length - t0
        for i in tl.static_range(BLOCK_R):
            v = acc[i] + bias if has_bias != 0 else acc[i]
            tl.store(
                Out + base + (t0 + i).to(tl.int64) * n_chan, v.to(Out.dtype.element_ty), mask=c_mask & (i < n_valid)
            )


@triton.jit
def _filter_row(
    acc,
    gs,
    x_base,
    c_mask,
    t0,
    length,
    pad_eff,
    n_chan,
    j: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Load window row ``j`` of a block of :func:`_filter_grad_kernel` once
    (the utterance's input row ``t0 + j - pad_eff``, zero outside ``[0, length)``)
    and add its products with the block's output gradient rows to the accumulators of the tap chunk."""
    t_in = t0 + j - pad_eff
    x = tl.load(x_base + t_in.to(tl.int64) * n_chan, mask=c_mask & (t_in >= 0) & (t_in < length), other=0.0)
    x = x.to(tl.float32)
    new_acc = ()
    for dk in tl.static_range(BLOCK_K):
        if j - dk >= 0:
            if j - dk < BLOCK_R:
                new_acc = new_acc + (acc[dk] + gs[j - dk] * x,)
            else:
                new_acc = new_acc + (acc[dk],)
        else:
            new_acc = new_acc + (acc[dk],)
    return new_acc


@triton.jit(do_not_specialize=("n_rows", "n_batch", "n_chan", "pad_left", "width", "rows_per_prog", "has_bias"))
def _filter_grad_kernel(
    X,
    DOut,
    Starts,
    Lens,
    n_rows,
    n_batch,
    n_chan,
    pad_left,
    width,
    rows_per_prog,
    Partial,
    has_bias,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Partial[s, k, c] = sum over the rows r of split s of d_out[r, c] * x[r + k - pad_left, c],
    the tap row inside the utterance of r, plus the d_out row sum as tap ``width`` for the bias.

    Needs the utterances in row order, an empty one before the utterance that shares its start.
    Rows outside every utterance add nothing, and the fixed row splits make the sums deterministic."""
    pid_s = tl.program_id(0)
    pid_kb = tl.program_id(1)
    k0 = pid_kb * BLOCK_K
    offs_c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = offs_c < n_chan
    acc = (tl.zeros((BLOCK_C,), dtype=tl.float32),) * BLOCK_K
    b_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    row_start = pid_s * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, n_rows)
    lo_b = tl.zeros_like(row_start)
    hi_b = lo_b + n_batch
    while lo_b + 1 < hi_b:
        mid = (lo_b + hi_b) // 2
        if tl.load(Starts + mid) <= row_start:
            lo_b = mid
        else:
            hi_b = mid
    b = lo_b
    start = tl.load(Starts + b)
    end = start + tl.load(Lens + b)
    r0 = row_start
    pad_eff = pad_left - k0
    while r0 < row_end:
        while (r0 >= end) & (b + 1 < n_batch):
            b += 1
            start = tl.load(Starts + b)
            end = start + tl.load(Lens + b)
        # a block past the last utterance's end loads zeros and consumes the rest of the split
        content = r0 < end
        n_valid = tl.where(content, tl.minimum(tl.minimum(BLOCK_R, end - r0), row_end - r0), row_end - r0)
        t0 = r0 - start
        length = end - start
        base = start.to(tl.int64) * n_chan + offs_c
        g_mask = c_mask & content
        gs = ()
        for i in tl.static_range(BLOCK_R):
            # a row before the utterance's start (a gap in front of it) lies outside every utterance
            g_row = g_mask & (i < n_valid) & (t0 + i >= 0)
            g = tl.load(DOut + base + (t0 + i).to(tl.int64) * n_chan, mask=g_row, other=0.0)
            gs = gs + (g.to(tl.float32),)
        for j in tl.static_range(BLOCK_R + BLOCK_K - 1):
            acc = _filter_row(
                acc, gs, X + base, c_mask, t0, length, pad_eff, n_chan, j=j, BLOCK_R=BLOCK_R, BLOCK_K=BLOCK_K
            )
        if has_bias != 0:
            if pid_kb == 0:
                for i in tl.static_range(BLOCK_R):
                    b_acc = b_acc + gs[i]
        r0 += n_valid
    kw_p = width + tl.where(has_bias != 0, 1, 0)
    p_base = Partial + pid_s.to(tl.int64) * kw_p * n_chan + offs_c
    for dk in tl.static_range(BLOCK_K):
        k = k0 + dk
        if k < width:
            tl.store(p_base + k.to(tl.int64) * n_chan, acc[dk], mask=c_mask)
    if has_bias != 0:
        if pid_kb == 0:
            tl.store(p_base + width.to(tl.int64) * n_chan, b_acc, mask=c_mask)


def _row_blocks(seq_lens: Tensor, n_rows: int) -> tuple[Tensor, int]:
    """The cumulative row-block counts of the utterances ``(B,)`` and the number of programs along the blocks:
    at most ``n_rows // BLOCK_R`` full blocks and one partial block per utterance, a bound from the shapes."""
    blocks = torch.div(seq_lens + (BLOCK_R - 1), BLOCK_R, rounding_mode="floor")
    return torch.cumsum(blocks, dim=0, dtype=torch.int32), n_rows // BLOCK_R + seq_lens.shape[0]


def _forward(x, weight, bias, seq_starts, seq_lens, pad_left: int) -> Tensor:
    """Launch the forward window kernel; rows outside every utterance are zero."""
    n_chan = x.shape[1]
    width = weight.shape[1]
    taps = weight.t().contiguous()
    out = torch.zeros_like(x)
    cu_blocks, n_programs = _row_blocks(seq_lens, x.shape[0])
    grid = (n_programs, triton.cdiv(n_chan, BLOCK_C))
    # Triton launches on the current device
    with torch.cuda.device(x.device):
        _window_kernel[grid](
            x,
            taps,
            bias if bias is not None else taps,
            seq_starts,
            seq_lens,
            cu_blocks,
            seq_lens.shape[0],
            n_chan,
            pad_left,
            width,
            out,
            0,
            int(bias is not None),
            BLOCK_R=BLOCK_R,
            BLOCK_C=BLOCK_C,
            BLOCK_K=BLOCK_K,
            num_warps=NUM_WARPS,
        )
    return out


def _backward(x, weight, d_out, seq_starts, seq_lens, pad_left: int, has_bias: bool):
    """Launch the input-gradient window kernel and the filter-gradient kernel.

    Returns:
        the input gradient (rows outside every utterance are zero) and the float32 sums ``(K + has_bias, C)``
        the filter gradient (the first ``K`` rows, as (tap, channel)) and the bias gradient (row ``K``) are read from.
    """
    n_rows, n_chan = x.shape
    width = weight.shape[1]
    taps = weight.t().contiguous()
    dx = torch.zeros_like(x)
    cu_blocks, n_programs = _row_blocks(seq_lens, n_rows)
    grid = (n_programs, triton.cdiv(n_chan, BLOCK_C))
    rows_per_prog = max(triton.cdiv(n_rows, FILTER_GRAD_SPLITS), 1)
    n_splits = max(triton.cdiv(n_rows, rows_per_prog), 1)
    partial = torch.empty((n_splits, width + int(has_bias), n_chan), dtype=torch.float32, device=x.device)
    grad_block_r = min(BLOCK_R, FILTER_GRAD_BLOCK_R)
    grid_k = (n_splits, triton.cdiv(width, FILTER_GRAD_BLOCK_K), triton.cdiv(n_chan, BLOCK_C))
    with torch.cuda.device(x.device):
        _window_kernel[grid](
            d_out,
            taps,
            taps,
            seq_starts,
            seq_lens,
            cu_blocks,
            seq_lens.shape[0],
            n_chan,
            width - 1 - pad_left,
            width,
            dx,
            1,
            0,
            BLOCK_R=BLOCK_R,
            BLOCK_C=BLOCK_C,
            BLOCK_K=BLOCK_K,
            num_warps=NUM_WARPS,
        )
        _filter_grad_kernel[grid_k](
            x,
            d_out,
            seq_starts,
            seq_lens,
            n_rows,
            seq_lens.shape[0],
            n_chan,
            pad_left,
            width,
            rows_per_prog,
            partial,
            int(has_bias),
            BLOCK_R=grad_block_r,
            BLOCK_C=BLOCK_C,
            BLOCK_K=FILTER_GRAD_BLOCK_K,
            num_warps=NUM_WARPS,
        )
    return dx, partial.sum(dim=0)


@torch.library.custom_op("nemo_asr::packed_depthwise_conv1d_fwd", mutates_args=(), device_types="cuda")
def _fwd_op(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor],
    seq_starts: Tensor,
    seq_lens: Tensor,
    pad_left: int,
) -> Tensor:
    # a compiled graph may feed the op any layout
    bias = bias.contiguous() if bias is not None else None
    return _forward(x.contiguous(), weight.contiguous(), bias, seq_starts, seq_lens, pad_left)


@_fwd_op.register_fake
def _fwd_fake(x, weight, bias, seq_starts, seq_lens, pad_left):
    del weight, bias, seq_starts, seq_lens, pad_left
    return x.new_empty(x.shape)


@torch.library.custom_op("nemo_asr::packed_depthwise_conv1d_bwd", mutates_args=(), device_types="cuda")
def _bwd_op(
    x: Tensor,
    weight: Tensor,
    d_out: Tensor,
    seq_starts: Tensor,
    seq_lens: Tensor,
    pad_left: int,
    has_bias: bool,
) -> tuple[Tensor, Tensor]:
    return _backward(x.contiguous(), weight.contiguous(), d_out.contiguous(), seq_starts, seq_lens, pad_left, has_bias)


@_bwd_op.register_fake
def _bwd_fake(x, weight, d_out, seq_starts, seq_lens, pad_left, has_bias):
    del d_out, seq_starts, seq_lens, pad_left
    return x.new_empty(x.shape), x.new_empty((weight.shape[1] + int(has_bias), weight.shape[0]), dtype=torch.float32)


def _setup_context(ctx, inputs, output):
    del output
    x, weight, bias, seq_starts, seq_lens, pad_left = inputs
    ctx.save_for_backward(x, weight, seq_starts, seq_lens)
    ctx.bias_dtype = bias.dtype if bias is not None else None
    ctx.pad_left = pad_left


def _autograd_backward(ctx, d_out):
    x, weight, seq_starts, seq_lens = ctx.saved_tensors
    width = weight.shape[1]
    has_bias = ctx.bias_dtype is not None
    dx, summed = torch.ops.nemo_asr.packed_depthwise_conv1d_bwd(
        x, weight, d_out, seq_starts, seq_lens, ctx.pad_left, has_bias
    )
    d_weight = summed[:width].t().contiguous().to(weight.dtype)
    d_bias = summed[width].to(ctx.bias_dtype) if has_bias else None
    return dx, d_weight, d_bias, None, None, None


torch.library.register_autograd(
    "nemo_asr::packed_depthwise_conv1d_fwd", _autograd_backward, setup_context=_setup_context
)


def _bwd_setup_context(ctx, inputs, output):
    del output
    x, weight, d_out, seq_starts, seq_lens, pad_left, has_bias = inputs
    ctx.save_for_backward(x, weight, d_out, seq_starts, seq_lens)
    ctx.pad_left = pad_left
    ctx.has_bias = has_bias


def _bwd_autograd_backward(ctx, g_dx, g_summed):
    """Higher-order gradients: the backward op is linear in ``d_out`` and in each of ``x`` and ``weight``,
    so its own gradients are the two ops again, with the incoming gradients in the place of an input."""
    x, weight, d_out, seq_starts, seq_lens = ctx.saved_tensors
    width = weight.shape[1]
    bounds = (seq_starts, seq_lens, ctx.pad_left)
    g_taps = g_summed[:width].t()
    g_bias = g_summed[width] if ctx.has_bias else None
    forward_op = torch.ops.nemo_asr.packed_depthwise_conv1d_fwd
    g_x, g_weight = torch.ops.nemo_asr.packed_depthwise_conv1d_bwd(g_dx, g_taps, d_out, *bounds, False)
    g_d_out = forward_op(g_dx, weight, None, *bounds) + forward_op(x, g_taps, g_bias, *bounds)
    return g_x, g_weight.t().to(weight.dtype), g_d_out, None, None, None, None


torch.library.register_autograd(
    "nemo_asr::packed_depthwise_conv1d_bwd", _bwd_autograd_backward, setup_context=_bwd_setup_context
)


def _check_bounds(seq_starts: Tensor, seq_lens: Tensor, n_rows: int) -> None:
    """Reject utterances that are not in row order inside the ``n_rows`` rows, with one device read."""
    if torch.compiler.is_compiling():
        raise RuntimeError(_NO_DEVICE_READ.format(where="in compiled code"))
    with torch.cuda.device(seq_starts.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(_NO_DEVICE_READ.format(where="during CUDA-graph capture"))
        ends = seq_starts.long() + seq_lens
        previous_ends = torch.nn.functional.pad(ends[:-1], (1, 0))
        in_order = bool(((seq_lens >= 0) & (seq_starts >= previous_ends)).all() & (ends[-1] <= n_rows))
    if not in_order:
        raise ValueError(
            "seq_starts and seq_lens must give the utterances in row order, without overlap and inside the rows "
            "of x, an empty utterance before the one that shares its start."
        )


_NO_DEVICE_READ = (
    "packed_depthwise_conv1d(check_bounds=True) reads the starts and lengths from the device, "
    "which is impossible {where}: validate them outside the compiled or captured region and pass check_bounds=False."
)


def packed_depthwise_conv1d(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor],
    seq_starts: Tensor,
    seq_lens: Tensor,
    *,
    pad_left: int,
    check_bounds: bool = True,
) -> Tensor:
    """Depthwise convolution of every utterance of a packed buffer along time, with the output rows of the input.

    Args:
        x: packed activations ``(T_total, C)`` on CUDA, in float32, bfloat16 or float16.
        weight: one filter per channel, ``(C, K)``, in the dtype of ``x``.
        bias: ``(C,)`` in the dtype of ``x``, or None.
        seq_starts: first row of every utterance, ``(B,)``, int32 or int64.
        seq_lens: rows of every utterance, ``(B,)``, int32 or int64.
            The utterances must be in row order without overlap, an empty one before the utterance
            that shares its start; the starts and lengths of a CUDA-graph replay must keep that.
        pad_left: frames of zero padding before the first frame of an utterance, in ``[0, K)``;
            ``K - 1 - pad_left`` frames follow its last one.
        check_bounds: read the starts and lengths from the device once and reject ones that break this order.
            Pass False in compiled code and during CUDA-graph capture, where no read is possible.

    Returns:
        ``(T_total, C)`` in the dtype of ``x``, accumulated in float32; a row outside every utterance is zero.
        The gradients for ``x``, ``weight`` and ``bias`` are those of the per-utterance convolution, of any order;
        rows of the output gradient outside every utterance do not enter them.
    """
    if x.ndim != 2:
        raise ValueError(f"x must have shape (T_total, C), got {tuple(x.shape)}.")
    if not x.is_cuda:
        raise ValueError("packed_depthwise_conv1d runs on CUDA tensors only.")
    if x.dtype not in PACKED_DEPTHWISE_CONV_DTYPES:
        raise ValueError(f"x must be float32, bfloat16 or float16, got {x.dtype}.")
    if weight.ndim != 2 or weight.shape[0] != x.shape[1]:
        raise ValueError(f"weight must have shape (C, K) with C = {x.shape[1]}, got {tuple(weight.shape)}.")
    width = weight.shape[1]
    if weight.dtype != x.dtype or weight.device != x.device:
        raise ValueError("weight must have the dtype and device of x.")
    if bias is not None and (bias.shape != (x.shape[1],) or bias.dtype != x.dtype or bias.device != x.device):
        raise ValueError("bias must have shape (C,) and the dtype and device of x.")
    if seq_starts.ndim != 1 or seq_starts.shape != seq_lens.shape:
        raise ValueError("seq_starts and seq_lens must be 1-D of the same shape.")
    for name, bounds in (("seq_starts", seq_starts), ("seq_lens", seq_lens)):
        if bounds.dtype not in (torch.int32, torch.int64) or bounds.device != x.device:
            raise ValueError(
                f"{name} must be int32 or int64 on the device of x, got {bounds.dtype} on {bounds.device}."
            )
    if not 0 <= pad_left < width:
        raise ValueError(f"pad_left must be in [0, {width}), got {pad_left}.")
    if x.shape[0] == 0 or seq_lens.shape[0] == 0:
        # nothing to convolve: exact zeros, with a zero gradient edge to every input
        out = torch.zeros_like(x) + x[:0].sum() + weight[:0].sum()
        return out if bias is None else out + bias[:0].sum()
    if check_bounds:
        _check_bounds(seq_starts, seq_lens, x.shape[0])
    return torch.ops.nemo_asr.packed_depthwise_conv1d_fwd(
        x.contiguous(),
        weight.contiguous(),
        bias.contiguous() if bias is not None else None,
        seq_starts.to(torch.int32).contiguous(),
        seq_lens.to(torch.int32).contiguous(),
        int(pad_left),
    )
