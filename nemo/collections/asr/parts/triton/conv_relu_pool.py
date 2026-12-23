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

"""A 2D convolution from one input channel with its bias, the ReLU and a max-pool over the feature axis, fused.

This is the first stage of a convolutional subsampling over ``(time, feature)`` inputs.
Its convolution output is the largest tensor of the stack, ``channels`` times the input at stride 1.
The forward kernel reads the input and writes the pooled output ``(time, feature, channels)``,
and the backward kernel computes the convolution values again to route the output gradient,
so the full-size tensor is never stored. The input gets no gradient.
A derivative of the filter and bias gradients, as a gradient penalty takes it, runs as PyTorch layers,
which store the full-size tensor.

The kernel size, the stride, the zero padding and the dilation of both axes and the pool width are free,
and each combination compiles to its own kernels.
The values are those of ``max_pool2d(relu(conv2d(x)), (1, pool))``.
The convolution and the bias are summed in float32 and rounded once to the dtype of the input,
so in bfloat16 and float16 they can differ from ``conv2d``, which rounds in between.
The first of two equal values gets the gradient, as in ``max_pool2d``.
The filter and bias gradients are deterministic.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor

__all__ = ["conv_relu_pool", "conv_relu_pool_supported"]

CONV_RELU_POOL_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
MAX_TAPS = 63  # the filter taps and the bias are the rows of one tensor-core product of the gradient kernel
MAX_POOL = 8  # every pooled value is one more convolution in a kernel
MAX_UNROLLED = 36  # taps times pool columns up to which the tap loops are unrolled; beyond, the compile takes minutes
MAX_GEOMETRY = 2**16  # stride, padding and dilation stay below it, so the int32 row and column arithmetic holds
MIN_DOT_DIM = 16  # the smallest matrix dim of a tensor-core product

# a program computes a (time, pooled feature, channel) tile of TILE_ELEMENTS values, the channels a power of two
BLOCK_F = 8
MAX_BLOCK_C = 64
TILE_ELEMENTS = 4096
NUM_WARPS = 8
# row splits of the gradient kernel; its (split, tap, channel) float32 scratch is summed afterwards
GRAD_SPLITS = 4096
NUM_WARPS_GRAD = 4


def conv_relu_pool(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    stride: Sequence[int] = (1, 1),
    padding: Sequence[int] = (0, 0),
    dilation: Sequence[int] = (1, 1),
    pool: int = 1,
) -> Tensor:
    """``max_pool2d(relu(conv2d(x[None, None], weight[:, None], bias, stride, padding, dilation)), (1, pool))``.

    The output is channels last.

    Args:
        x: ``(time, feature)`` on CUDA, in float32, bfloat16 or float16, not requiring a gradient.
        weight: ``(channels, kernel time, kernel feature)`` with at most 63 taps, in the dtype of ``x``.
        bias: ``(channels,)`` in the dtype of ``x``.
        stride: the stride of the convolution over time and feature.
        padding: the zero padding of the convolution on both sides of time and of feature.
        dilation: the dilation of the convolution over time and feature.
        pool: the width of the max-pool windows over the feature axis, which tile it; 1 for no pool, at most 8.

    Returns:
        ``(time out, feature out, channels)`` in the dtype of ``x``, with gradients of any order for ``weight``
        and ``bias`` and none for ``x``.
    """
    if not conv_relu_pool_supported(x, weight, bias, stride, padding, dilation, pool):
        raise ValueError(
            "conv_relu_pool does not support "
            f"x {tuple(x.shape)} {x.dtype} on {x.device} (requires_grad={x.requires_grad}), "
            f"weight {tuple(weight.shape)} {weight.dtype}, bias {tuple(bias.shape)} {bias.dtype}, "
            f"stride {stride}, padding {padding}, dilation {dilation}, pool {pool}."
        )
    return torch.ops.nemo_asr.conv_relu_pool_fwd(x, weight, bias, list(stride), list(padding), list(dilation), pool)


def conv_relu_pool_supported(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    stride: Sequence[int] = (1, 1),
    padding: Sequence[int] = (0, 0),
    dilation: Sequence[int] = (1, 1),
    pool: int = 1,
) -> bool:
    """Whether :func:`conv_relu_pool` takes these arguments.

    Beyond the conditions named there, the output must have at least one row and one column.
    """
    if x.ndim != 2 or weight.ndim != 3 or tuple(bias.shape) != weight.shape[:1]:
        return False
    if not x.is_cuda or weight.device != x.device or bias.device != x.device:
        return False
    if x.dtype not in CONV_RELU_POOL_DTYPES or weight.dtype != x.dtype or bias.dtype != x.dtype:
        return False
    # exactly int: a bool is an int
    if not all(_is_int_pair(value) for value in (stride, padding, dilation)) or type(pool) is not int:
        return False
    if min(stride) < 1 or min(padding) < 0 or min(dilation) < 1 or not 1 <= pool <= MAX_POOL:
        return False
    if max(*stride, *padding, *dilation) >= MAX_GEOMETRY:
        return False
    n_time, n_feat = x.shape
    n_chan, kernel_t, kernel_f = weight.shape
    if not isinstance(n_time, int) or not isinstance(n_feat, int):  # symbolic sizes of a dynamic-shape trace
        return False
    if max(n_time, n_feat) >= 2**31 - MAX_GEOMETRY * MAX_TAPS:  # the rows and columns are int32, their product is not
        return False
    if n_chan < 1 or not 1 <= kernel_t * kernel_f <= MAX_TAPS or x.requires_grad:
        return False
    n_time_out, n_feat_out = _output_size(n_time, n_feat, kernel_t, kernel_f, stride, padding, dilation, pool)
    return n_time_out >= 1 and n_feat_out >= 1


def _is_int_pair(value: object) -> bool:
    return isinstance(value, (tuple, list)) and len(value) == 2 and all(type(entry) is int for entry in value)


def _output_size(
    n_time: int,
    n_feat: int,
    kernel_t: int,
    kernel_f: int,
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    pool: int,
) -> tuple[int, int]:
    """The output ``(time, feature)`` of the convolution and the pool, as ``conv2d`` and ``max_pool2d`` count them."""
    n_time_out = (n_time + 2 * padding[0] - dilation[0] * (kernel_t - 1) - 1) // stride[0] + 1
    n_feat_conv = (n_feat + 2 * padding[1] - dilation[1] * (kernel_f - 1) - 1) // stride[1] + 1
    return n_time_out, n_feat_conv // pool


# opaque ops with fake implementations: tracing runs on fake tensors, which a Triton launch cannot take
@torch.library.custom_op("nemo_asr::conv_relu_pool_fwd", mutates_args=(), device_types="cuda")
def _fwd_op(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    pool: int,
) -> Tensor:
    # a compiled graph may feed the op any layout
    return _forward(x.contiguous(), weight.contiguous(), bias.contiguous(), stride, padding, dilation, pool)


@_fwd_op.register_fake
def _fwd_fake(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    pool: int,
) -> Tensor:
    del bias
    n_chan, kernel_t, kernel_f = weight.shape
    n_time_out, n_feat_out = _output_size(x.shape[0], x.shape[1], kernel_t, kernel_f, stride, padding, dilation, pool)
    return x.new_empty((n_time_out, n_feat_out, n_chan))


@torch.library.custom_op("nemo_asr::conv_relu_pool_bwd", mutates_args=(), device_types="cuda")
def _bwd_op(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    d_out: Tensor,
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    pool: int,
) -> Tensor:
    return _backward(
        x.contiguous(), weight.contiguous(), bias.contiguous(), d_out.contiguous(), stride, padding, dilation, pool
    )


@_bwd_op.register_fake
def _bwd_fake(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    d_out: Tensor,
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    pool: int,
) -> Tensor:
    del bias, d_out, stride, padding, dilation, pool
    return x.new_empty((weight.shape[1] * weight.shape[2] + 1, weight.shape[0]), dtype=torch.float32)


def _setup_context(ctx, inputs, output):
    del output
    x, weight, bias, *geometry = inputs
    ctx.save_for_backward(x, weight, bias)
    ctx.geometry = geometry


def _autograd_backward(ctx, d_out: Tensor):
    x, weight, bias = ctx.saved_tensors
    summed = torch.ops.nemo_asr.conv_relu_pool_bwd(x, weight, bias, d_out, *ctx.geometry)
    d_weight = summed[:-1].t().reshape(weight.shape).to(weight.dtype)
    return None, d_weight, summed[-1].to(bias.dtype), None, None, None, None


torch.library.register_autograd("nemo_asr::conv_relu_pool_fwd", _autograd_backward, setup_context=_setup_context)


def _setup_context_of_backward(ctx, inputs, output):
    del output
    x, weight, bias, d_out, *geometry = inputs
    ctx.save_for_backward(x, weight, bias, d_out)
    ctx.geometry = geometry


def _autograd_backward_of_backward(ctx, d_summed: Tensor):
    """The gradients for the output gradient, the filter and the bias, from the gradient ``d_summed`` for the result.

    This is PyTorch's derivative of the filter and bias gradients of the PyTorch layers,
    so the derivatives of every order are those of the layers:
    the output gradient gets the convolution of the input with ``d_summed`` as filter and bias,
    at the columns that won the pools and where the ReLU passes,
    and the filter and the bias get zeros that stay in the graph.
    The full-size convolution output is computed and stored.
    """
    x, weight, bias, d_out = ctx.saved_tensors
    stride, padding, dilation, pool = ctx.geometry
    keep_graph = torch.is_grad_enabled()  # this rule runs for a further derivative
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        # Float32 copies in the graph of the filter and the bias, or leaves where one of them takes no gradient.
        # Copies: a gradient for the filter itself would also go through the graph that `d_summed` comes with.
        w, b = (p.float().clone() if p.requires_grad else p.detach().float().requires_grad_() for p in (weight, bias))
        d = d_out.detach().requires_grad_()  # the result is linear in the output gradient
        # summed in float32 and rounded once, as in the kernels
        conv = F.conv2d(x.float()[None, None], w[:, None], b, stride, padding, dilation).to(x.dtype)
        out = F.max_pool2d(F.relu(conv), (1, pool))[0].permute(1, 2, 0)
        d_w, d_b = torch.autograd.grad(out, (w, b), d, create_graph=True)
        paired = (d_w * d_summed[:-1].t().reshape(weight.shape)).sum() + (d_b * d_summed[-1]).sum()
        d_w, d_b, d_d_out = torch.autograd.grad(paired, (w, b, d), create_graph=keep_graph)
    d_w = d_w.to(weight.dtype) if weight.requires_grad else None
    d_b = d_b.to(bias.dtype) if bias.requires_grad else None
    return None, d_w, d_b, d_d_out, None, None, None, None


torch.library.register_autograd(
    "nemo_asr::conv_relu_pool_bwd", _autograd_backward_of_backward, setup_context=_setup_context_of_backward
)


def _forward(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    pool: int,
) -> Tensor:
    """Launch the forward kernel; returns ``(time out, feature out, channels)``."""
    n_time, n_feat = x.shape
    n_chan, kernel_t, kernel_f = weight.shape
    n_time_out, n_feat_out = _output_size(n_time, n_feat, kernel_t, kernel_f, stride, padding, dilation, pool)
    out = x.new_empty((n_time_out, n_feat_out, n_chan))
    block_t, block_f, block_c = _blocks(n_chan)
    taps = weight.reshape(n_chan, kernel_t * kernel_f).t().contiguous()
    grid = (triton.cdiv(n_time_out, block_t), triton.cdiv(n_feat_out, block_f), triton.cdiv(n_chan, block_c))
    # Triton launches on the current device
    with torch.cuda.device(x.device):
        _forward_kernel[grid](
            x,
            taps,
            bias,
            out,
            n_time,
            n_feat,
            n_time_out,
            n_feat_out,
            n_chan,
            BLOCK_T=block_t,
            BLOCK_F=block_f,
            BLOCK_C=block_c,
            **_geometry(kernel_t, kernel_f, stride, padding, dilation, pool),
            num_warps=NUM_WARPS,
        )
    return out


def _backward(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    d_out: Tensor,
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    pool: int,
) -> Tensor:
    """Launch the gradient kernel; returns ``(taps + 1, channels)`` float32, the filter taps and then the bias."""
    n_time, n_feat = x.shape
    n_chan, kernel_t, kernel_f = weight.shape
    n_taps = kernel_t * kernel_f
    n_time_out, n_feat_out = d_out.shape[:2]
    block_t, block_f, block_c = _blocks(n_chan)
    block_k = MIN_DOT_DIM
    while block_k < n_taps + 1:
        block_k *= 2
    # at most 2048 (tap, position) values per product: larger operands exceeded a program's shared memory on a GB300
    block_t = min(block_t, 16) * MIN_DOT_DIM // block_k
    taps = weight.reshape(n_chan, n_taps).t().contiguous()
    limit = _shared_memory_limit(x.device.index)
    constants = dict(
        BLOCK_F=block_f,
        BLOCK_C=block_c,
        BLOCK_K=block_k,
        **_geometry(kernel_t, kernel_f, stride, padding, dilation, pool),
        num_warps=NUM_WARPS_GRAD,
    )
    with torch.cuda.device(x.device):
        while True:
            rows_per_program = block_t * triton.cdiv(triton.cdiv(n_time_out, block_t), GRAD_SPLITS)
            n_programs = triton.cdiv(n_time_out, rows_per_program)
            partial = torch.empty((n_programs, block_k, n_chan), dtype=torch.float32, device=x.device)
            launch = functools.partial(
                _grad_kernel.run,
                x,
                taps,
                bias,
                d_out,
                partial,
                n_time,
                n_feat,
                n_time_out,
                n_feat_out,
                n_chan,
                rows_per_program,
                BLOCK_T=block_t,
                **constants,
                grid=(n_programs, triton.cdiv(n_chan, block_c)),
            )
            # The shared memory of a program grows with the time block, and its limit differs between devices.
            # The kernel is compiled for the arguments of this launch: Triton specializes on some of their values.
            fits = launch(warmup=True).metadata.shared <= limit
            # the product needs MIN_DOT_DIM positions; a program that is still too large raises Triton's error
            if fits or block_t * block_f <= MIN_DOT_DIM:
                break
            block_t //= 2
        launch(warmup=False)
    return partial.sum(dim=0)[: n_taps + 1]


@functools.lru_cache(maxsize=None)
def _shared_memory_limit(device_index: int) -> int:
    """The bytes of shared memory that a program can have on the device, as Triton checks them at a launch."""
    return triton.runtime.driver.active.utils.get_device_properties(device_index)["max_shared_mem"]


def _blocks(n_chan: int) -> tuple[int, int, int]:
    """The time, pooled feature and channel block of a tile."""
    block_c = MIN_DOT_DIM  # for the product of the gradient kernel
    while block_c < min(n_chan, MAX_BLOCK_C):
        block_c *= 2
    return TILE_ELEMENTS // (BLOCK_F * block_c), BLOCK_F, block_c


def _geometry(
    kernel_t: int, kernel_f: int, stride: Sequence[int], padding: Sequence[int], dilation: Sequence[int], pool: int
) -> dict[str, int]:
    """The compile-time constants of a kernel."""
    return dict(
        KERNEL_T=kernel_t,
        KERNEL_F=kernel_f,
        STRIDE_T=stride[0],
        STRIDE_F=stride[1],
        PAD_T=padding[0],
        PAD_F=padding[1],
        DIL_T=dilation[0],
        DIL_F=dilation[1],
        POOL=pool,
        UNROLL=kernel_t * kernel_f * pool <= MAX_UNROLLED,
    )


@triton.jit
def _forward_kernel(
    x_ptr,
    taps_ptr,
    bias_ptr,
    out_ptr,
    n_time,
    n_feat,
    n_time_out,
    n_feat_out,
    n_chan,
    BLOCK_T: tl.constexpr,
    BLOCK_F: tl.constexpr,
    BLOCK_C: tl.constexpr,
    KERNEL_T: tl.constexpr,
    KERNEL_F: tl.constexpr,
    STRIDE_T: tl.constexpr,
    STRIDE_F: tl.constexpr,
    PAD_T: tl.constexpr,
    PAD_F: tl.constexpr,
    DIL_T: tl.constexpr,
    DIL_F: tl.constexpr,
    POOL: tl.constexpr,
    UNROLL: tl.constexpr,
):
    """``out[t, f, c]`` is the largest ``relu(conv[t, POOL f + p, c])`` of the ``p`` below ``POOL``."""
    offs_t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_f = tl.program_id(1) * BLOCK_F + tl.arange(0, BLOCK_F)
    offs_c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = offs_c < n_chan
    out = tl.full((BLOCK_T, BLOCK_F, BLOCK_C), -1.0, dtype=tl.float32)  # below every ReLU value
    for p in tl.static_range(POOL):
        e = _conv_values(
            x_ptr,
            taps_ptr,
            bias_ptr,
            offs_t,
            offs_f * POOL + p,
            offs_c,
            c_mask,
            n_time,
            n_feat,
            n_chan,
            BLOCK_T=BLOCK_T,
            BLOCK_F=BLOCK_F,
            BLOCK_C=BLOCK_C,
            KERNEL_T=KERNEL_T,
            KERNEL_F=KERNEL_F,
            STRIDE_T=STRIDE_T,
            STRIDE_F=STRIDE_F,
            PAD_T=PAD_T,
            PAD_F=PAD_F,
            DIL_T=DIL_T,
            DIL_F=DIL_F,
            UNROLL=UNROLL,
        )
        # a NaN stays a NaN in the ReLU and wins the pool, as in torch;
        # `~(r >= 0)` is the NaN test: every other value of the ReLU is zero or above
        r = tl.where(e <= 0, 0.0, e)
        out = tl.where((r > out) | ~(r >= 0), r, out)
    mask = (offs_t < n_time_out)[:, None, None] & (offs_f < n_feat_out)[None, :, None] & c_mask[None, None, :]
    # int64: an output can hold more than 2**31 elements
    offs = (offs_t.to(tl.int64)[:, None, None] * n_feat_out + offs_f[None, :, None]) * n_chan + offs_c[None, None, :]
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
    n_time_out,
    n_feat_out,
    n_chan,
    rows_per_program,
    BLOCK_T: tl.constexpr,
    BLOCK_F: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
    KERNEL_T: tl.constexpr,
    KERNEL_F: tl.constexpr,
    STRIDE_T: tl.constexpr,
    STRIDE_F: tl.constexpr,
    PAD_T: tl.constexpr,
    PAD_F: tl.constexpr,
    DIL_T: tl.constexpr,
    DIL_F: tl.constexpr,
    POOL: tl.constexpr,
    UNROLL: tl.constexpr,
):
    """The filter and bias gradient sums of the output rows and the channels of one program.

    The output gradient goes to the convolution column that won the pool, unless its value is zero or negative.
    The filter gradient of the columns ``POOL f + p`` of one ``p`` is the matrix product of
    ``(tap, position)``, the input values that the taps read, with ``(position, channel)``, the routed gradient;
    a row of ones after the taps gives the bias gradient.
    A tile is ``POOL`` such tensor-core products with float32 accumulation::

        partial[program, tap, c] = sum of x[input of the tap at (t, POOL f + p)] * g[t, f, c] where p won
        partial[program, taps, c] = sum of g[t, f, c]
    """
    pid = tl.program_id(0)
    row_start = pid * rows_per_program
    row_end = tl.minimum(row_start + rows_per_program, n_time_out)
    offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = offs_c < n_chan
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_T * BLOCK_F)
    ones = tl.full((BLOCK_K, BLOCK_T * BLOCK_F), 1.0, dtype=x_ptr.dtype.element_ty)
    sums = tl.zeros((BLOCK_K, BLOCK_C), dtype=tl.float32)
    for t0 in range(row_start, row_end, BLOCK_T):
        offs_t = t0 + tl.arange(0, BLOCK_T)
        t_mask = offs_t < row_end
        # the input rows of all taps, (tap, position)
        t_in = ((t0 + offs_n // BLOCK_F) * STRIDE_T)[None, :] + ((offs_k // KERNEL_F) * DIL_T - PAD_T)[:, None]
        t_ok = (t_in >= 0) & (t_in < n_time) & (offs_k < KERNEL_T * KERNEL_F)[:, None]
        # positions outside the output are not read: their zero gradient times a NaN input would be a NaN
        t_ok = t_ok & (t0 + offs_n // BLOCK_F < row_end)[None, :]
        for f0 in range(0, n_feat_out, BLOCK_F):
            offs_f = f0 + tl.arange(0, BLOCK_F)
            best = tl.full((BLOCK_T, BLOCK_F, BLOCK_C), -1.0, dtype=tl.float32)  # below every ReLU value
            winner = tl.zeros((BLOCK_T, BLOCK_F, BLOCK_C), dtype=tl.int32)
            for p in tl.static_range(POOL):
                e = _conv_values(
                    x_ptr,
                    taps_ptr,
                    bias_ptr,
                    offs_t,
                    offs_f * POOL + p,
                    offs_c,
                    c_mask,
                    n_time,
                    n_feat,
                    n_chan,
                    BLOCK_T=BLOCK_T,
                    BLOCK_F=BLOCK_F,
                    BLOCK_C=BLOCK_C,
                    KERNEL_T=KERNEL_T,
                    KERNEL_F=KERNEL_F,
                    STRIDE_T=STRIDE_T,
                    STRIDE_F=STRIDE_F,
                    PAD_T=PAD_T,
                    PAD_F=PAD_F,
                    DIL_T=DIL_T,
                    DIL_F=DIL_F,
                    UNROLL=UNROLL,
                )
                r = tl.where(e <= 0, 0.0, e)
                take = (r > best) | ~(r >= 0)  # a NaN wins, as in the forward
                best = tl.where(take, r, best)
                winner = tl.where(take, p, winner)
            mask = t_mask[:, None, None] & (offs_f < n_feat_out)[None, :, None] & c_mask[None, None, :]
            offs = (offs_t.to(tl.int64)[:, None, None] * n_feat_out + offs_f[None, :, None]) * n_chan
            g = tl.load(d_out_ptr + offs + offs_c[None, None, :], mask=mask, other=0.0).to(x_ptr.dtype.element_ty)
            zero = tl.zeros_like(g)
            # as the ReLU of the forward: a NaN passes the gradient
            g = tl.where(best <= 0, zero, g)
            for p in tl.static_range(POOL):
                g_p = tl.reshape(tl.where(winner == p, g, zero), (BLOCK_T * BLOCK_F, BLOCK_C))
                col = (((f0 + offs_n % BLOCK_F) * POOL + p) * STRIDE_F)[None, :]
                col = col + ((offs_k % KERNEL_F) * DIL_F - PAD_F)[:, None]
                ok = t_ok & (col >= 0) & (col < n_feat) & (f0 + offs_n % BLOCK_F < n_feat_out)[None, :]
                x = tl.load(x_ptr + t_in.to(tl.int64) * n_feat + col, mask=ok, other=0.0)
                x = tl.where((offs_k == KERNEL_T * KERNEL_F)[:, None], ones, x)
                sums += tl.dot(x, g_p, input_precision="ieee")
    offs_p = (pid * BLOCK_K + offs_k[:, None]).to(tl.int64) * n_chan + offs_c[None, :]
    tl.store(partial_ptr + offs_p, sums, mask=c_mask[None, :])


@triton.jit
def _conv_values(
    x_ptr,
    taps_ptr,
    bias_ptr,
    offs_t,
    offs_col,
    offs_c,
    c_mask,
    n_time,
    n_feat,
    n_chan,
    BLOCK_T: tl.constexpr,
    BLOCK_F: tl.constexpr,
    BLOCK_C: tl.constexpr,
    KERNEL_T: tl.constexpr,
    KERNEL_F: tl.constexpr,
    STRIDE_T: tl.constexpr,
    STRIDE_F: tl.constexpr,
    PAD_T: tl.constexpr,
    PAD_F: tl.constexpr,
    DIL_T: tl.constexpr,
    DIL_F: tl.constexpr,
    UNROLL: tl.constexpr,
):
    """The convolution with bias at the output rows ``offs_t`` and the convolution columns ``offs_col`` of a tile.

    ``taps_ptr`` is ``(tap, channel)``. The result is float32 holding values of the input dtype.
    """
    acc = tl.zeros((BLOCK_T, BLOCK_F, BLOCK_C), dtype=tl.float32)
    if UNROLL:
        for kt in tl.static_range(KERNEL_T):
            for kf in tl.static_range(KERNEL_F):
                acc += _tap_values(
                    x_ptr,
                    taps_ptr,
                    offs_t * STRIDE_T + (kt * DIL_T - PAD_T),
                    offs_col * STRIDE_F + (kf * DIL_F - PAD_F),
                    (kt * KERNEL_F + kf) * n_chan + offs_c,
                    c_mask,
                    n_time,
                    n_feat,
                )
    else:
        for tap in range(KERNEL_T * KERNEL_F):
            acc += _tap_values(
                x_ptr,
                taps_ptr,
                offs_t * STRIDE_T + ((tap // KERNEL_F) * DIL_T - PAD_T),
                offs_col * STRIDE_F + ((tap % KERNEL_F) * DIL_F - PAD_F),
                tap * n_chan + offs_c,
                c_mask,
                n_time,
                n_feat,
            )
    b = tl.load(bias_ptr + offs_c, mask=c_mask, other=0.0).to(tl.float32)[None, None, :]
    return (acc + b).to(x_ptr.dtype.element_ty).to(tl.float32)


@triton.jit
def _tap_values(x_ptr, taps_ptr, t_in, col, offs_tap, c_mask, n_time, n_feat):
    """The products of one filter tap: the input at the rows ``t_in`` and columns ``col`` times the tap's weights."""
    ok = ((t_in >= 0) & (t_in < n_time))[:, None] & ((col >= 0) & (col < n_feat))[None, :]
    x = tl.load(x_ptr + t_in.to(tl.int64)[:, None] * n_feat + col[None, :], mask=ok, other=0.0).to(tl.float32)
    w = tl.load(taps_ptr + offs_tap, mask=c_mask, other=0.0).to(tl.float32)
    return x[:, :, None] * w[None, None, :]
