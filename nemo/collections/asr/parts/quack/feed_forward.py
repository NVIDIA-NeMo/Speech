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

"""Squared-ReLU feed-forward whose matrix products do the elementwise work before they store their output.

    out = residual + scale * (relu(x @ w1.T) ** 2 @ w2.T)
"""

import cutlass.cute as cute
import torch
from quack.activation import relu_sq
from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.library import identity_epi, scaled_residual
from quack.epilogue.math import F2

__all__ = ["SQUARED_RELU_FEED_FORWARD_DTYPES", "squared_relu_feed_forward"]

SQUARED_RELU_FEED_FORWARD_DTYPES = (torch.bfloat16, torch.float16)


def squared_relu_feed_forward(
    x: torch.Tensor,
    weight1: torch.Tensor,
    weight2: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    scale: float = 1.0,
    autotune: bool = False,
) -> torch.Tensor:
    """``scale * (relu(x @ weight1.T) ** 2 @ weight2.T)``, added to ``residual`` if given.

    Args:
        x: input, CUDA, shape ``(N, d_in)``, not empty, of one of ``SQUARED_RELU_FEED_FORWARD_DTYPES``.
        weight1: weight of the first linear layer, shape ``(d_hidden, d_in)``, of the dtype of ``x``.
        weight2: weight of the second linear layer, shape ``(d_out, d_hidden)``, of the dtype of ``x``.
        residual: added to the scaled output, shape ``(N, d_out)``, float32 or of the dtype of ``x``, or None.
        scale: factor on the output of the second layer.
        autotune: benchmark kernel variants at the first call for an input shape, which takes minutes,
            and use the fastest from then on; the choice is cached on disk.

    Returns:
        The output, shape ``(N, d_out)``, of the dtype of ``residual`` if given, else of ``x``.
    """
    # the kernels abort the process on operands they do not support
    if not x.is_cuda or x.dtype not in SQUARED_RELU_FEED_FORWARD_DTYPES:
        raise ValueError(f"squared_relu_feed_forward: x must be CUDA bfloat16 or float16, got {x.dtype} on {x.device}")
    all_matrices = x.dim() == weight1.dim() == weight2.dim() == 2
    if not all_matrices or weight1.shape != (weight2.shape[1], x.shape[1]) or 0 in x.shape + weight2.shape:
        raise ValueError(
            f"squared_relu_feed_forward: x {tuple(x.shape)}, weight1 {tuple(weight1.shape)}"
            f" and weight2 {tuple(weight2.shape)} must be non-empty matrices with matching shapes"
        )
    for name, weight in (("weight1", weight1), ("weight2", weight2)):
        if weight.dtype != x.dtype or weight.device != x.device:
            raise ValueError(
                f"squared_relu_feed_forward: {name} must be {x.dtype} on {x.device},"
                f" got {weight.dtype} on {weight.device}"
            )
    if residual is not None:
        if (
            residual.shape != (x.shape[0], weight2.shape[0])
            or residual.device != x.device
            or residual.dtype not in (torch.float32, x.dtype)
        ):
            raise ValueError(
                f"squared_relu_feed_forward: residual must be float32 or {x.dtype}"
                f" of shape {(x.shape[0], weight2.shape[0])} on {x.device},"
                f" got {residual.dtype} of shape {tuple(residual.shape)} on {residual.device}"
            )
        residual = residual.contiguous()
    return _SquaredReLUFeedForward.apply(x.contiguous(), weight1, weight2, residual, float(scale), autotune)


class _SquaredReLUFeedForward(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight1: torch.Tensor,
        weight2: torch.Tensor,
        residual: torch.Tensor | None,
        scale: float,
        autotune: bool,
    ) -> torch.Tensor:
        out, activation = torch.ops.nemo_asr.quack_squared_relu_ff_fwd(x, weight1, weight2, residual, scale, autotune)
        ctx.save_for_backward(x, activation, weight1, weight2)
        ctx.scale = scale
        ctx.autotune = autotune
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None]:
        needs_x, needs_weight1, needs_weight2, needs_residual = ctx.needs_input_grad[:4]
        grad_x = grad_weight1 = grad_weight2 = None
        if needs_x or needs_weight1 or needs_weight2:
            x, activation, weight1, weight2 = ctx.saved_tensors
            grad_out = grad_output.to(activation.dtype).contiguous()
            gx, gw1, gw2 = torch.ops.nemo_asr.quack_squared_relu_ff_bwd(
                grad_out,
                x,
                activation,
                weight1,
                weight2,
                ctx.scale,
                ctx.autotune,
                needs_x,
                needs_weight1,
                needs_weight2,
            )
            grad_x = gx if needs_x else None
            grad_weight1 = gw1 if needs_weight1 else None
            grad_weight2 = gw2 if needs_weight2 else None
        return (
            grad_x,
            grad_weight1,
            grad_weight2,
            grad_output if needs_residual else None,
            None,
            None,
        )


@torch.library.custom_op("nemo_asr::quack_squared_relu_ff_fwd", mutates_args=(), device_types="cuda")
def _squared_relu_ff_fwd(
    x: torch.Tensor,
    weight1: torch.Tensor,
    weight2: torch.Tensor,
    residual: torch.Tensor | None,
    scale: float,
    autotune: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    # the inputs are made contiguous here as well: a compiled graph may feed the op any layout
    x = x.contiguous()
    weight1 = weight1.contiguous()
    weight2 = weight2.contiguous()
    if residual is not None:
        residual = residual.contiguous()
    with torch.cuda.device(x.device):
        activation = _relu_sq_epilogue(x, weight1.t(), tuned=autotune)["D"]
        if residual is None:
            out = _scaled_epilogue(activation, weight2.t(), alpha=scale, tuned=autotune)["D"]
        else:
            out = scaled_residual(
                activation, weight2.t(), residual, alpha=scale, out_dtype=residual.dtype, tuned=autotune
            )["D"]
    return out, activation


@_squared_relu_ff_fwd.register_fake
def _squared_relu_ff_fwd_fake(
    x: torch.Tensor,
    weight1: torch.Tensor,
    weight2: torch.Tensor,
    residual: torch.Tensor | None,
    scale: float,
    autotune: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del scale, autotune
    out_dtype = residual.dtype if residual is not None else x.dtype
    out = x.new_empty((x.shape[0], weight2.shape[0]), dtype=out_dtype)
    activation = x.new_empty((x.shape[0], weight1.shape[0]), dtype=x.dtype)
    return out, activation


@torch.library.custom_op("nemo_asr::quack_squared_relu_ff_bwd", mutates_args=(), device_types="cuda")
def _squared_relu_ff_bwd(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    activation: torch.Tensor,
    weight1: torch.Tensor,
    weight2: torch.Tensor,
    scale: float,
    autotune: bool,
    needs_x: bool,
    needs_weight1: bool,
    needs_weight2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    grad_out = grad_out.contiguous()
    x = x.contiguous()
    activation = activation.contiguous()
    weight1 = weight1.contiguous()
    weight2 = weight2.contiguous()
    grad_x = x.new_empty(0)
    grad_weight1 = weight1.new_empty(0)
    grad_weight2 = weight2.new_empty(0)
    with torch.cuda.device(x.device):
        if needs_x or needs_weight1:
            grad_hidden = _squared_relu_grad_epilogue(
                grad_out, weight2, activation, alpha=2.0 * scale, tuned=autotune
            )["D"]
            if needs_x:
                grad_x = identity_epi(grad_hidden, weight1, tuned=autotune)["D"]
            if needs_weight1:
                grad_weight1 = identity_epi(grad_hidden.t(), x, tuned=autotune)["D"]
        if needs_weight2:
            grad_weight2 = _scaled_epilogue(grad_out.t(), activation, alpha=scale, tuned=autotune)["D"]
    return grad_x, grad_weight1, grad_weight2


@_squared_relu_ff_bwd.register_fake
def _squared_relu_ff_bwd_fake(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    activation: torch.Tensor,
    weight1: torch.Tensor,
    weight2: torch.Tensor,
    scale: float,
    autotune: bool,
    needs_x: bool,
    needs_weight1: bool,
    needs_weight2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del grad_out, activation, scale, autotune
    return (
        x.new_empty(tuple(x.shape)) if needs_x else x.new_empty(0),
        weight1.new_empty(tuple(weight1.shape)) if needs_weight1 else weight1.new_empty(0),
        weight2.new_empty(tuple(weight2.shape)) if needs_weight2 else weight2.new_empty(0),
    )


@gemm_epilogue()
def _relu_sq_epilogue(acc):
    return {"D": relu_sq(acc)}


@gemm_epilogue()
def _scaled_epilogue(acc, alpha):
    return {"D": acc * alpha}


@gemm_epilogue()
def _squared_relu_grad_epilogue(acc, c, alpha):
    # d relu(h)^2 / dh = 2 relu(h) = 2 sqrt(a), with the stored activation a as the operand c
    return {"D": _sqrt(c) * acc * alpha}


def _sqrt(value):
    # the kernels of some GPU generations process two values at once, as a tuple
    if isinstance(value, tuple):
        return F2(cute.math.sqrt(value[0], fastmath=True), cute.math.sqrt(value[1], fastmath=True))
    return cute.math.sqrt(value, fastmath=True)
