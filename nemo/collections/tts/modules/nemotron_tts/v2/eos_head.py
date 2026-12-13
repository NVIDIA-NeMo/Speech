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

"""Pointwise acoustic EOS prediction, independent of alignment teachers."""

import math
import numbers
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


class EOSHead(torch.nn.Module):
    """Predict one EOS logit per causal backbone hidden representation.

    This module neither detaches its input nor applies audio delays. The caller
    selects the same hidden positions used to predict acoustic targets and may
    detach that branch without changing ordinary synthesis training.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128, initial_probability: float = 0.00625):
        super().__init__()
        for name, value in (('input_dim', input_dim), ('hidden_dim', hidden_dim)):
            if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value <= 0:
                raise ValueError(f'{name} must be a positive integer, got {value!r}')
        probability = _finite_scalar(initial_probability, 'initial_probability')
        if not 0.0 < probability < 1.0:
            raise ValueError('initial_probability must be strictly between zero and one')
        self.input_dim = int(input_dim)
        self.norm = torch.nn.LayerNorm(self.input_dim)
        self.projection = torch.nn.Sequential(
            torch.nn.Linear(self.input_dim, int(hidden_dim)),
            torch.nn.SiLU(),
            torch.nn.Linear(int(hidden_dim), 1),
        )
        torch.nn.init.constant_(self.projection[-1].bias, math.log(probability / (1.0 - probability)))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Map ``[B, D]`` or ``[B, ..., D]`` to logits with the last axis removed."""
        if hidden.ndim < 2 or hidden.shape[-1] != self.input_dim:
            raise ValueError(f'Expected hidden shape [B, ..., {self.input_dim}], got {tuple(hidden.shape)}')
        return self.projection(self.norm(hidden)).squeeze(-1)


def compute_eos_head_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    pos_weight: float = 20.0,
    threshold: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute FP32 weighted BCE averaged over valid acoustic target frames.

    ``targets`` contains binary EOS labels; all three tensors have equal shape.
    Invalid entries are replaced before BCE, so ignored sentinels or nonfinite
    padded logits cannot contaminate the loss. All-ignored inputs return a zero
    connected to the logits, including every parameter of a computed EOS head.

    Count and sum metrics are detached scalar tensors for distributed reduction.
    ``loss_sum`` includes positive weighting. ``positive_loss_sum`` and
    ``negative_loss_sum`` are unweighted BCE diagnostics, not class averages.
    The caller should divide globally reduced sums by their corresponding
    globally reduced counts. Weighted-BCE sigmoid scores require calibration.
    """
    positive_weight = _finite_scalar(pos_weight, 'pos_weight')
    if positive_weight <= 0.0:
        raise ValueError('pos_weight must be strictly positive')
    probability_threshold = _finite_scalar(threshold, 'threshold')
    if not 0.0 < probability_threshold < 1.0:
        raise ValueError('threshold must be strictly between zero and one')
    if logits.shape != targets.shape or logits.shape != valid_mask.shape:
        raise ValueError(
            f'logits, targets and valid_mask must have equal shapes, got '
            f'{tuple(logits.shape)}, {tuple(targets.shape)}, {tuple(valid_mask.shape)}'
        )
    if not logits.is_floating_point():
        raise ValueError('logits must be floating point')

    valid = valid_mask.to(device=logits.device, dtype=torch.bool)
    logits_fp32 = logits.float()
    targets_fp32 = targets.to(device=logits.device, dtype=torch.float32)
    safe_logits = torch.where(valid, logits_fp32, 0.0)
    safe_targets = torch.where(valid, targets_fp32, 0.0)
    # Explicit FP32 operands also preserve stable BCE under mixed precision.
    unweighted = F.binary_cross_entropy_with_logits(safe_logits, safe_targets, reduction='none')
    positive = valid & safe_targets.eq(1.0)
    negative = valid & ~positive
    positive_loss_sum = torch.where(positive, unweighted, 0.0).sum()
    negative_loss_sum = torch.where(negative, unweighted, 0.0).sum()
    loss_sum = positive_weight * positive_loss_sum + negative_loss_sum
    valid_frames = valid.sum()
    loss = loss_sum / valid_frames.clamp_min(1)

    with torch.no_grad():
        predicted = logits_fp32 >= math.log(probability_threshold / (1.0 - probability_threshold))
        metrics = {
            'loss_sum': loss_sum.detach(),
            'valid_frames': valid_frames,
            'positive_frames': positive.sum(),
            'negative_frames': negative.sum(),
            'true_positives': (predicted & positive).sum(),
            'false_positives': (predicted & negative).sum(),
            'false_negatives': (~predicted & positive).sum(),
            'positive_loss_sum': positive_loss_sum.detach(),
            'negative_loss_sum': negative_loss_sum.detach(),
        }
    return loss, metrics


def _finite_scalar(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
        raise ValueError(f'{name} must be a finite real scalar, got {value!r}')
    return float(value)
