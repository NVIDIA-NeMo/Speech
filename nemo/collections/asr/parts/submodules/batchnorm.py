# SPDX-FileCopyrightText: Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

from __future__ import annotations

from functools import reduce
from typing import Any, List

import torch
import torch.nn as nn

# the torch modules whose state ``masked_batch_norm`` normalizes with, next to ``MaskedBatchNorm1d``
MASKED_BATCH_NORM_TYPES = (nn.BatchNorm1d, nn.SyncBatchNorm)


class FusedBatchNorm1d(nn.Module):
    """
    Fused BatchNorm to use in Conformer to improve accuracy in finetuning with TTS scenario
    Drop-in replacement for BatchNorm1d with simple affine projection
    """

    def __init__(self, num_features: int):
        """
        Args:
            num_features: number of channels, see original BatchNorm1d documentation
        """
        super().__init__()
        self.num_features = num_features
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    @classmethod
    def from_batchnorm(cls, bn: nn.BatchNorm1d) -> FusedBatchNorm1d:
        """
        Construct FusedBatchNorm1d module from BatchNorm1d
        Args:
            bn: original BatchNorm module

        Returns:
            FusedBatchNorm1d module with initialized params; in eval mode result is equivalent to original BatchNorm
        """
        assert isinstance(bn, nn.BatchNorm1d)
        fused_bn = FusedBatchNorm1d(bn.num_features)
        # init projection params from original batch norm
        # so, for inference mode output is the same
        std = torch.sqrt(bn.running_var.data + bn.eps)
        # a batch norm can have neither weight nor bias (affine=False), or a weight and no bias (bias=False)
        fused_bn.weight.data = 1.0 / std if bn.weight is None else bn.weight.data / std
        fused_bn.bias.data = -bn.running_mean.data * fused_bn.weight.data
        if bn.bias is not None:
            fused_bn.bias.data += bn.bias.data
        return fused_bn

    def forward(self, x: torch.Tensor):
        if x.dim() == 3:
            return x * self.weight.unsqueeze(-1) + self.bias.unsqueeze(-1)
        assert x.dim() == 2
        return x * self.weight + self.bias


class MaskedBatchNorm1d(nn.Module):
    """Batch normalization over (B, D, T) features that excludes frames beyond each sequence's length.

    With ``lengths=None`` it behaves as ``torch.nn.BatchNorm1d`` and carries the same state
    (``weight``, ``bias``, ``running_mean``, ``running_var``, ``num_batches_tracked``),
    so checkpoints move between the two.
    Training normalizes with the statistics of the batch's valid frames per feature
    and moves the running statistics towards them;
    evaluation normalizes with the running statistics.
    The batch statistics are those of ``masked_batch_norm``:
    a batch without valid frames leaves the state as it is,
    and so does a batch with one valid frame, unless ``unbiased_running_var=False``.
    The statistics are those of one process; ``SyncBatchNorm`` conversion does not reach this class.

    Args:
        num_features: Size of the feature axis D.
        eps: Added to the variance before the square root; the batch statistics need a positive value.
        momentum: Weight of the current batch in the update of the running statistics;
            None gives the cumulative average over all batches, as in ``torch.nn.BatchNorm1d``.
        affine: Whether to learn a scale and a shift per feature.
        track_running_stats: Whether to keep running statistics and normalize with them in evaluation;
            without them the batch statistics are used in evaluation too.
        unbiased_running_var: Whether the running variance is updated with the unbiased estimate,
            as ``torch.nn.BatchNorm1d`` does;
            False updates it with the biased estimate that also normalizes the batch.
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float | None = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
        unbiased_running_var: bool = True,
    ):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        self.unbiased_running_var = unbiased_running_var
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)
        if track_running_stats:
            self.register_buffer("running_mean", torch.zeros(num_features))
            self.register_buffer("running_var", torch.ones(num_features))
            self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))
        else:
            self.register_buffer("running_mean", None)
            self.register_buffer("running_var", None)
            self.register_buffer("num_batches_tracked", None)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """Normalize padded features.

        Args:
            x: Features with shape (B, D, T), or (N, D) as ``torch.nn.BatchNorm1d`` accepts them.
            lengths: Valid frames per sequence with shape (B,); None counts every frame.

        Returns:
            Normalized features with the shape and dtype of ``x``.
        """
        if lengths is None:
            return self._normalize(x, None)
        if x.dim() != 3:
            raise ValueError(f"{self} needs (B, D, T) features with lengths, got shape {tuple(x.shape)}.")
        return self._normalize(x, torch.arange(x.shape[2], device=x.device)[None, :] < lengths[:, None])

    def forward_packed(self, data: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        """Normalize token-flat features, one row per valid frame of the batch.

        Args:
            data: Features with shape (N, D).
            valid: Boolean mask of the rows that hold valid frames, shape (N,); None takes every row
                (a bounded batch passes the mask of its content rows).

        Returns:
            Normalized features with the shape and dtype of ``data``.
        """
        return self._normalize(data, valid)

    def _normalize(self, x: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
        """``x`` has the features at axis 1; ``valid`` has the shape of ``x`` without axis 1, or is None."""
        if self.training or not self.track_running_stats:
            # features last; the identity for (N, D)
            return masked_batch_norm(self, x.transpose(1, -1), valid=valid).transpose(1, -1)
        shape = [1, -1] + [1] * (x.dim() - 2)
        # Half and bfloat16 values are normalized in float32; wider inputs keep their precision.
        values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        out = (values - self.running_mean.view(shape)) * torch.rsqrt(self.running_var.view(shape) + self.eps)
        if self.affine:
            out = out * self.weight.view(shape) + self.bias.view(shape)
        return out.to(x.dtype)


def masked_batch_norm(
    norm: nn.BatchNorm1d | nn.SyncBatchNorm | MaskedBatchNorm1d,
    x: torch.Tensor,
    *,
    valid: torch.Tensor | None,
) -> torch.Tensor:
    """Batch-statistics normalization of ``x`` over the positions that ``valid`` marks, with ``norm``'s state.

    The result of ``torch.nn.BatchNorm1d`` in training mode on the valid positions alone,
    for the output, the gradients and the running statistics.
    The other positions are normalized with the same statistics.
    With one valid position its output is the bias (zero without one).
    The running statistics and the batch counter move only with a batch that supplies a variance estimate,
    so the cumulative average (``momentum=None``) does not depend on the order of the batches:
    the unbiased estimate needs two valid positions
    (the torch modules, and the default of ``MaskedBatchNorm1d``, whose ``unbiased_running_var`` is read here),
    the biased one needs one.
    Other batches leave the state as it is.
    ``norm.eps`` must be positive, as for the torch modules with batch statistics.
    A ``torch.nn.SyncBatchNorm`` in training mode takes the statistics over the valid positions of all processes.

    Args:
        norm: the module that holds the scale, the shift and the running statistics.
        x: floating-point features with the channels last, shape ``(N, ..., C)``, at least two dimensions.
        valid: boolean mask of the positions to count, shape ``x.shape[:-1]``; None counts every position.

    Returns:
        The normalized features, shape and dtype of ``x``.
    """
    if not isinstance(norm, (*MASKED_BATCH_NORM_TYPES, MaskedBatchNorm1d)):
        raise TypeError(
            "The masked batch statistics exist for torch.nn.BatchNorm1d, torch.nn.SyncBatchNorm "
            f"and MaskedBatchNorm1d, got {type(norm).__name__}."
        )
    if not x.is_floating_point() or x.dim() < 2 or x.shape[-1] != norm.num_features:
        raise ValueError(
            f"x must be floating-point features of shape (N, ..., {norm.num_features}), "
            f"got {x.dtype} with shape {tuple(x.shape)}."
        )
    if valid is not None and (valid.dtype != torch.bool or valid.shape != x.shape[:-1]):
        raise ValueError(
            f"valid must be a boolean mask of shape {tuple(x.shape[:-1])}, "
            f"got {valid.dtype} with shape {tuple(valid.shape)}."
        )
    if norm.eps <= 0:  # as torch's batch norm with batch statistics; a constant channel would give 0 * inf
        raise ValueError(f"The batch statistics need a positive eps, got {norm.eps}.")
    group = None
    synchronized = False
    if (
        isinstance(norm, nn.SyncBatchNorm)
        and norm.training  # as torch.nn.SyncBatchNorm, which reduces in training mode only
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        group = norm.process_group
        synchronized = torch.distributed.get_world_size(group) > 1

    values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    dims = tuple(range(values.dim() - 1))
    if valid is None:
        total = values.sum(dim=dims)
        positions = values.new_full((1,), float(values[..., 0].numel()))
    else:
        mask = valid.unsqueeze(-1)
        total = torch.where(mask, values, 0.0).sum(dim=dims)
        positions = mask.sum().to(values.dtype).reshape(1)
    # one reduction for the sum and the count: (C + 1,)
    moments = torch.cat([total, positions])
    if synchronized:
        moments = _AllReduceSum.apply(moments, group)
    count = moments[-1].detach()
    safe_count = count.clamp_min(1.0)
    mean = moments[:-1] / safe_count
    centered = values - mean
    squares = (centered if valid is None else torch.where(mask, centered, 0.0)).square().sum(dim=dims)
    if synchronized:
        squares = _AllReduceSum.apply(squares, group)
    var = squares / safe_count
    if norm.training and norm.track_running_stats and norm.running_mean is not None:
        with torch.no_grad():
            # the unbiased variance needs two valid positions; the torch modules have no option for the biased one
            if not isinstance(norm, MaskedBatchNorm1d) or norm.unbiased_running_var:
                estimate = var * (count / (count - 1).clamp_min(1.0))
                enough = count > 1
            else:
                estimate = var
                enough = count > 0
            # A batch counts when it supplies a variance estimate, for the mean as well:
            # one counter weights both cumulative averages.
            norm.num_batches_tracked += enough.to(norm.num_batches_tracked.dtype)
            if norm.momentum is None:  # cumulative moving average
                momentum = 1.0 / norm.num_batches_tracked.clamp_min(1).to(values.dtype)
            else:
                momentum = norm.momentum
            norm.running_mean += torch.where(enough, (mean - norm.running_mean) * momentum, 0.0)
            norm.running_var += torch.where(enough, (estimate - norm.running_var) * momentum, 0.0)
    scale = torch.rsqrt(var + norm.eps)
    if norm.affine:
        scale = scale * norm.weight
    if norm.bias is None:  # not affine, or a torch module built with bias=False
        return (centered * scale).to(x.dtype)
    return torch.addcmul(norm.bias, centered, scale).to(x.dtype)


class _AllReduceSum(torch.autograd.Function):
    """Sum of a tensor over the processes of a ``torch.distributed`` group, with its gradient.

    Every process gets the same sum,
    so the gradient of one process's input is the sum of the gradients that the processes hold for their output:
    the backward pass is the same reduction.
    The processes must run the forward and the backward calls in the same order, as they do in DDP training.
    """

    @staticmethod
    def forward(ctx: Any, values: torch.Tensor, group: Any) -> torch.Tensor:
        ctx.group = group
        total = values.clone()
        torch.distributed.all_reduce(total, group=group)
        return total

    @staticmethod
    def backward(ctx: Any, grad_total: torch.Tensor) -> tuple[torch.Tensor, None]:
        grad = grad_total.clone()
        torch.distributed.all_reduce(grad, group=ctx.group)
        return grad, None


def _get_module_by_name(module: nn.Module, full_layer_name: str) -> nn.Module:
    names = full_layer_name.split(sep='.')
    return reduce(getattr, names, module)


def replace_bn_with_fused_bn(module: nn.Module, full_layer_name: str):
    """
    Replace BatchNorm1d named `full_layer_name` in nn.Module with FusedBatchNorm1d
    Args:
        module: nn.Module instance, modified inplace
        full_layer_name: name of BatchNorm1d submodule in module to replace
    """
    bn = _get_module_by_name(module, full_layer_name)
    assert isinstance(bn, nn.BatchNorm1d)
    fused_bn = FusedBatchNorm1d.from_batchnorm(bn)
    try:
        parent_name, norm_name = full_layer_name.rsplit(".", maxsplit=1)
        setattr(_get_module_by_name(module, parent_name), norm_name, fused_bn)
    except ValueError:
        norm_name = full_layer_name
        setattr(module, norm_name, fused_bn)


def replace_bn_with_fused_bn_all(model: nn.Module) -> List[str]:
    """
    Replace BatchNorm1d with FusedBatchNorm1d in model
    Args:
        model: nn.Module instance, modified inplace

    Returns:
        list of replaced module names
    """
    replaced_module_names = []
    for name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm1d):
            replace_bn_with_fused_bn(model, name)
            replaced_module_names.append(name)
    return replaced_module_names
