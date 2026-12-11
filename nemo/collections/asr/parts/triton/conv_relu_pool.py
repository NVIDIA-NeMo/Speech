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

"""A 3x3 convolution from one input channel with its bias, the ReLU and a max-pool over feature pairs, fused.

This is the first stage of a convolutional subsampling over ``(time, feature)`` inputs.
Its convolution output is the largest tensor of the stack, ``channels`` times the input.
The forward kernel reads the input and writes the pooled output ``(time, feature // 2, channels)``,
and the backward kernel computes the convolution values again to route the output gradient,
so the full-size tensor is never stored. The input gets no gradient.

The values are those of ``max_pool2d(relu(conv2d(x)), (1, 2))``.
The convolution and the bias are summed in float32 and rounded once to the dtype of the input,
so in bfloat16 and float16 they can differ from ``conv2d``, which rounds in between.
The first of two equal values gets the gradient, as in ``max_pool2d``.
The filter and bias gradients are deterministic.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

__all__ = ["conv3x3_relu_pool2", "conv3x3_relu_pool2_supported"]

CONV3X3_RELU_POOL2_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
MAX_CHANNELS = 64  # a tile holds all channels, and the kernels are tuned up to here

# a program computes a (time, pooled feature, channel) tile of TILE_ELEMENTS values, the channels a power of two
BLOCK_F = 8
TILE_ELEMENTS = 4096
NUM_WARPS = 8
# row splits of the gradient kernel; its (split, 2, 16, channel) float32 scratch is summed afterwards
GRAD_SPLITS = 4096
NUM_WARPS_GRAD = 4


def conv3x3_relu_pool2(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """``max_pool2d(relu(conv2d(x[None, None], weight[:, None], bias, padding=1)), (1, 2))``, channels last.

    Args:
        x: ``(time, feature)`` on CUDA, in float32, bfloat16 or float16, with at least one row and two columns,
            not requiring a gradient. The element offsets of a kernel are int32, which bounds the size:
            ``(time + 4096 // (8 * c)) * (feature // 2 + 8) * c < 2**31``, with ``c`` the channels rounded up
            to a power of two, at least 16.
        weight: ``(channels, 3, 3)`` with at most 64 channels, in the dtype of ``x``.
        bias: ``(channels,)`` in the dtype of ``x``.

    Returns:
        ``(time, feature // 2, channels)`` in the dtype of ``x``, with first-order gradients for ``weight``
        and ``bias`` and none for ``x``.
    """
    if not conv3x3_relu_pool2_supported(x, weight, bias):
        raise ValueError(
            "conv3x3_relu_pool2 does not support "
            f"x {tuple(x.shape)} {x.dtype} on {x.device} (requires_grad={x.requires_grad}), "
            f"weight {tuple(weight.shape)} {weight.dtype}, bias {tuple(bias.shape)} {bias.dtype}."
        )
    return torch.ops.nemo_asr.conv3x3_relu_pool2_fwd(x, weight, bias)


def conv3x3_relu_pool2_supported(x: Tensor, weight: Tensor, bias: Tensor) -> bool:
    """Whether :func:`conv3x3_relu_pool2` takes these arguments; see there for the conditions."""
    if x.ndim != 2 or weight.ndim != 3 or tuple(weight.shape[1:]) != (3, 3) or tuple(bias.shape) != weight.shape[:1]:
        return False
    if not x.is_cuda or weight.device != x.device or bias.device != x.device:
        return False
    if x.dtype not in CONV3X3_RELU_POOL2_DTYPES or weight.dtype != x.dtype or bias.dtype != x.dtype:
        return False
    n_time, n_feat = x.shape
    n_chan = weight.shape[0]
    if not isinstance(n_time, int) or not isinstance(n_feat, int):  # symbolic sizes of a dynamic-shape trace
        return False
    if n_time < 1 or n_feat < 2 or not 1 <= n_chan <= MAX_CHANNELS or x.requires_grad:
        return False
    block_t, block_f, block_c = _blocks(n_chan)
    # the element offsets are int32, also those of the masked elements of the last tiles
    return (n_time + block_t) * (n_feat // 2 + block_f) * block_c < 2**31


# opaque ops with fake implementations: tracing runs on fake tensors, which a Triton launch cannot take
@torch.library.custom_op("nemo_asr::conv3x3_relu_pool2_fwd", mutates_args=(), device_types="cuda")
def _fwd_op(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    # a compiled graph may feed the op any layout
    return _forward(x.contiguous(), weight.contiguous(), bias.contiguous())


@_fwd_op.register_fake
def _fwd_fake(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    del bias
    return x.new_empty((x.shape[0], x.shape[1] // 2, weight.shape[0]))


@torch.library.custom_op("nemo_asr::conv3x3_relu_pool2_bwd", mutates_args=(), device_types="cuda")
def _bwd_op(x: Tensor, weight: Tensor, bias: Tensor, d_out: Tensor) -> Tensor:
    return _backward(x.contiguous(), weight.contiguous(), bias.contiguous(), d_out.contiguous())


@_bwd_op.register_fake
def _bwd_fake(x: Tensor, weight: Tensor, bias: Tensor, d_out: Tensor) -> Tensor:
    del bias, d_out
    return x.new_empty((10, weight.shape[0]), dtype=torch.float32)


def _setup_context(ctx, inputs, output):
    del output
    ctx.save_for_backward(*inputs)


def _autograd_backward(ctx, d_out: Tensor):
    x, weight, bias = ctx.saved_tensors
    summed = torch.ops.nemo_asr.conv3x3_relu_pool2_bwd(x, weight, bias, d_out)
    return None, summed[:9].t().reshape(weight.shape).to(weight.dtype), summed[9].to(bias.dtype)


torch.library.register_autograd("nemo_asr::conv3x3_relu_pool2_fwd", _autograd_backward, setup_context=_setup_context)


def _forward(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """Launch the forward kernel; returns ``(time, feature // 2, channels)``."""
    n_time, n_feat = x.shape
    n_chan = weight.shape[0]
    n_feat_out = n_feat // 2
    out = x.new_empty((n_time, n_feat_out, n_chan))
    block_t, block_f, block_c = _blocks(n_chan)
    taps = weight.reshape(n_chan, 9).t().contiguous()
    grid = (triton.cdiv(n_time, block_t), triton.cdiv(n_feat_out, block_f))
    # Triton launches on the current device
    with torch.cuda.device(x.device):
        _forward_kernel[grid](
            x,
            taps,
            bias,
            out,
            n_time,
            n_feat,
            n_feat_out,
            n_chan,
            BLOCK_T=block_t,
            BLOCK_F=block_f,
            BLOCK_C=block_c,
            num_warps=NUM_WARPS,
        )
    return out


def _backward(x: Tensor, weight: Tensor, bias: Tensor, d_out: Tensor) -> Tensor:
    """Launch the gradient kernel; returns ``(10, channels)`` float32, the filter taps and then the bias."""
    n_time, n_feat = x.shape
    n_chan = weight.shape[0]
    block_t, block_f, block_c = _blocks(n_chan)
    taps = weight.reshape(n_chan, 9).t().contiguous()
    rows_per_program = block_t * triton.cdiv(triton.cdiv(n_time, block_t), GRAD_SPLITS)
    n_programs = triton.cdiv(n_time, rows_per_program)
    partial = torch.empty((n_programs, 2, 16, n_chan), dtype=torch.float32, device=x.device)
    with torch.cuda.device(x.device):
        _grad_kernel[(n_programs,)](
            x,
            taps,
            bias,
            d_out,
            partial,
            n_time,
            n_feat,
            n_feat // 2,
            n_chan,
            rows_per_program,
            BLOCK_T=block_t,
            BLOCK_F=block_f,
            BLOCK_C=block_c,
            num_warps=NUM_WARPS_GRAD,
        )
    summed = partial.sum(dim=0)
    # tap (dt, j) is row 4 dt + j of the first part plus row 4 dt + j + 1 of the second, see the kernel
    by_row = summed[:, :12].reshape(2, 3, 4, n_chan)
    d_taps = (by_row[0, :, :3] + by_row[1, :, 1:]).reshape(9, n_chan)
    return torch.cat([d_taps, summed[0, 12:13] + summed[1, 12:13]], dim=0)


def _blocks(n_chan: int) -> tuple[int, int, int]:
    """The time, pooled feature and channel block of a tile."""
    block_c = 16  # the smallest matrix dim of a tensor-core product in the gradient kernel
    while block_c < n_chan:
        block_c *= 2
    return TILE_ELEMENTS // (BLOCK_F * block_c), BLOCK_F, block_c


@triton.jit
def _forward_kernel(
    x_ptr,
    taps_ptr,
    bias_ptr,
    out_ptr,
    n_time,
    n_feat,
    n_feat_out,
    n_chan,
    BLOCK_T: tl.constexpr,
    BLOCK_F: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """``out[t, f, c] = max(relu(conv[t, 2 f, c]), relu(conv[t, 2 f + 1, c]))``."""
    offs_t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_f = tl.program_id(1) * BLOCK_F + tl.arange(0, BLOCK_F)
    offs_c = tl.arange(0, BLOCK_C)
    c_mask = offs_c < n_chan
    e0, e1 = _pair_values(
        x_ptr,
        taps_ptr,
        bias_ptr,
        offs_t,
        offs_f,
        offs_c,
        c_mask,
        n_time,
        n_feat,
        n_chan,
        BLOCK_T=BLOCK_T,
        BLOCK_F=BLOCK_F,
        BLOCK_C=BLOCK_C,
    )
    # a NaN stays a NaN in the ReLU and wins the pool, as in torch
    r0 = tl.where(e0 <= 0, 0.0, e0)
    r1 = tl.where(e1 <= 0, 0.0, e1)
    out = tl.where((r1 > r0) | (r1 != r1), r1, r0)
    mask = (offs_t < n_time)[:, None, None] & (offs_f < n_feat_out)[None, :, None] & c_mask[None, None, :]
    offs = (offs_t[:, None, None] * n_feat_out + offs_f[None, :, None]) * n_chan + offs_c[None, None, :]
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _grad_kernel(
    x_ptr,
    taps_ptr,
    bias_ptr,
    d_out_ptr,
    partial_ptr,
    n_time,
    n_feat,
    n_feat_out,
    n_chan,
    rows_per_program,
    BLOCK_T: tl.constexpr,
    BLOCK_F: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """The filter and bias gradient sums of the time rows of one program.

    The output gradient goes to the column of the pair that won the pool, unless that value is zero or negative:
    ``g0`` for the column ``2 f`` and ``g1`` for ``2 f + 1``.
    The filter gradient is the matrix product of ``(input offset, position)`` with ``(position, channel)``.
    The 12 input offsets (3 rows times the columns ``2 f - 1`` to ``2 f + 2``) and a row of ones for the bias
    are 13 of 16 matrix rows, so a tile is two tensor-core products with float32 accumulation::

        partial[program, 0, 4 dt + j, c] = sum of x[t + dt - 1, 2 f + j - 1] * g0[t, f, c]   (tap (dt, j), j < 3)
        partial[program, 1, 4 dt + j, c] = sum of x[t + dt - 1, 2 f + j - 1] * g1[t, f, c]   (tap (dt, j - 1), j > 0)
        partial[program, 0, 12, c] + partial[program, 1, 12, c] = sum of g0[t, f, c] + g1[t, f, c]
    """
    pid = tl.program_id(0)
    row_start = pid * rows_per_program
    row_end = tl.minimum(row_start + rows_per_program, n_time)
    offs_c = tl.arange(0, BLOCK_C)
    c_mask = offs_c < n_chan
    offs_k = tl.arange(0, 16)
    offs_n = tl.arange(0, BLOCK_T * BLOCK_F)
    ones = tl.full((16, BLOCK_T * BLOCK_F), 1.0, dtype=x_ptr.dtype.element_ty)
    sums0 = tl.zeros((16, BLOCK_C), dtype=tl.float32)
    sums1 = tl.zeros((16, BLOCK_C), dtype=tl.float32)
    for t0 in range(row_start, row_end, BLOCK_T):
        offs_t = t0 + tl.arange(0, BLOCK_T)
        t_mask = offs_t < row_end
        # the input rows of all offsets, (offset, position)
        t_in = (t0 + offs_n // BLOCK_F)[None, :] + (offs_k // 4 - 1)[:, None]
        t_ok = (t_in >= 0) & (t_in < n_time) & (offs_k < 12)[:, None]
        for f0 in range(0, n_feat_out, BLOCK_F):
            offs_f = f0 + tl.arange(0, BLOCK_F)
            e0, e1 = _pair_values(
                x_ptr,
                taps_ptr,
                bias_ptr,
                offs_t,
                offs_f,
                offs_c,
                c_mask,
                n_time,
                n_feat,
                n_chan,
                BLOCK_T=BLOCK_T,
                BLOCK_F=BLOCK_F,
                BLOCK_C=BLOCK_C,
            )
            r0 = tl.where(e0 <= 0, 0.0, e0)
            r1 = tl.where(e1 <= 0, 0.0, e1)
            take1 = (r1 > r0) | (r1 != r1)
            mask = t_mask[:, None, None] & (offs_f < n_feat_out)[None, :, None] & c_mask[None, None, :]
            offs = (offs_t[:, None, None] * n_feat_out + offs_f[None, :, None]) * n_chan + offs_c[None, None, :]
            g = tl.load(d_out_ptr + offs, mask=mask, other=0.0).to(x_ptr.dtype.element_ty)
            zero = tl.zeros_like(g)
            # as the ReLU of the forward: a NaN passes the gradient
            g0 = tl.reshape(tl.where(take1, zero, tl.where(e0 <= 0, zero, g)), (BLOCK_T * BLOCK_F, BLOCK_C))
            g1 = tl.reshape(tl.where(take1, tl.where(e1 <= 0, zero, g), zero), (BLOCK_T * BLOCK_F, BLOCK_C))
            col = 2 * (f0 + offs_n % BLOCK_F)[None, :] + (offs_k % 4 - 1)[:, None]
            ok = t_ok & (col >= 0) & (col < n_feat)
            x = tl.load(x_ptr + t_in * n_feat + col, mask=ok, other=0.0)
            x = tl.where((offs_k == 12)[:, None], ones, x)
            sums0 += tl.dot(x, g0, input_precision="ieee")
            sums1 += tl.dot(x, g1, input_precision="ieee")
    offs_p = (pid * 32 + offs_k[:, None]) * n_chan + offs_c[None, :]
    tl.store(partial_ptr + offs_p, sums0, mask=c_mask[None, :])
    tl.store(partial_ptr + offs_p + 16 * n_chan, sums1, mask=c_mask[None, :])


@triton.jit
def _pair_values(
    x_ptr,
    taps_ptr,
    bias_ptr,
    offs_t,
    offs_f,
    offs_c,
    c_mask,
    n_time,
    n_feat,
    n_chan,
    BLOCK_T: tl.constexpr,
    BLOCK_F: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """The convolution with bias at the columns ``2 f`` and ``2 f + 1`` of every pooled column ``f`` of the tile.

    Both columns read the input columns ``2 f - 1`` to ``2 f + 2``, each loaded once per input row.
    ``taps_ptr`` is ``(tap, channel)``. The results are float32 holding values of the input dtype.
    """
    acc0 = tl.zeros((BLOCK_T, BLOCK_F, BLOCK_C), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_T, BLOCK_F, BLOCK_C), dtype=tl.float32)
    for dt in tl.static_range(3):
        t_in = offs_t + (dt - 1)
        t_ok = (t_in >= 0) & (t_in < n_time)
        for j in tl.static_range(4):
            col = 2 * offs_f + (j - 1)
            ok = t_ok[:, None] & ((col >= 0) & (col < n_feat))[None, :]
            x = tl.load(x_ptr + t_in[:, None] * n_feat + col[None, :], mask=ok, other=0.0).to(tl.float32)
            if j < 3:
                w0 = tl.load(taps_ptr + (dt * 3 + j) * n_chan + offs_c, mask=c_mask, other=0.0).to(tl.float32)
                acc0 += x[:, :, None] * w0[None, None, :]
            if j > 0:
                w1 = tl.load(taps_ptr + (dt * 3 + j - 1) * n_chan + offs_c, mask=c_mask, other=0.0).to(tl.float32)
                acc1 += x[:, :, None] * w1[None, None, :]
    b = tl.load(bias_ptr + offs_c, mask=c_mask, other=0.0).to(tl.float32)[None, None, :]
    dtype = x_ptr.dtype.element_ty
    e0 = (acc0 + b).to(dtype).to(tl.float32)
    e1 = (acc1 + b).to(dtype).to(tl.float32)
    return e0, e1
