# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Store a CUDA dropout mask in one bit per activation."""

import torch
import triton
import triton.language as tl


def dropout_with_compact_mask(x: torch.Tensor, p: float) -> torch.Tensor:
    """Apply native training dropout to contiguous CUDA activations and retain a compact mask."""
    output, _ = _DropoutWithCompactMask.apply(x.contiguous(), p)
    return output


class _DropoutWithCompactMask(torch.autograd.Function):
    @staticmethod
    def forward(x, p):
        output, mask = torch.ops.aten.native_dropout(x, p, True)
        return output, _pack(mask)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, p = inputs
        _, packed = output
        ctx.mark_non_differentiable(packed)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(packed)
        ctx.scale = 1.0 / (1.0 - p)

    @staticmethod
    def backward(ctx, grad, _):
        if grad is None:
            return None, None
        (packed,) = ctx.saved_tensors
        return torch.ops.aten.native_dropout_backward(grad, _unpack(packed, grad.shape), ctx.scale), None


@torch.library.custom_op("nemo_asr::pack_dropout_mask", mutates_args=(), device_types="cuda")
def _pack(mask: torch.Tensor) -> torch.Tensor:
    packed = mask.new_empty(((mask.numel() + 7) // 8,), dtype=torch.uint8)
    if packed.numel():
        with torch.cuda.device(mask.device):
            _pack_mask[(triton.cdiv(packed.numel(), 256),)](mask, packed, mask.numel(), BLOCK=256)
    return packed


@_pack.register_fake
def _pack_fake(mask):
    return mask.new_empty(((mask.numel() + 7) // 8,), dtype=torch.uint8)


@torch.library.custom_op("nemo_asr::unpack_dropout_mask", mutates_args=(), device_types="cuda")
def _unpack(packed: torch.Tensor, shape: list[int]) -> torch.Tensor:
    mask = packed.new_empty(shape, dtype=torch.bool)
    if mask.numel():
        with torch.cuda.device(packed.device):
            _unpack_mask[(triton.cdiv(mask.numel(), 1024),)](packed, mask, mask.numel(), BLOCK=1024)
    return mask


@_unpack.register_fake
def _unpack_fake(packed, shape):
    return packed.new_empty(shape, dtype=torch.bool)


@triton.jit
def _pack_mask(mask, packed, size, BLOCK: tl.constexpr):
    byte = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    bit = tl.arange(0, 8)
    offset = byte[:, None] * 8 + bit[None, :]
    value = tl.load(mask + offset, offset < size, other=0).to(tl.int32)
    bits = tl.sum(value << bit[None, :], axis=1)
    tl.store(packed + byte, bits.to(tl.uint8), byte * 8 < size)


@triton.jit
def _unpack_mask(packed, mask, size, BLOCK: tl.constexpr):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    bits = tl.load(packed + offset // 8, offset < size, other=0)
    tl.store(mask + offset, (bits >> (offset % 8)) & 1, offset < size)
