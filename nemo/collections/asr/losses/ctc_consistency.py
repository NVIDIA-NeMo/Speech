# SPDX-FileCopyrightText: Copyright (c) 2027, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

import torch
from torch import Tensor

from nemo.collections.asr.parts.packed_sequence import PackedEncoderActivations
from nemo.core.classes import Loss, typecheck
from nemo.core.neural_types import LengthsType, LogprobsType, LossType, NeuralType

__all__ = ["CTCConsistencyLoss"]

VALID_REDUCTIONS = ("none", "mean", "sum", "mean_batch", "mean_volume")


class CTCConsistencyLoss(Loss):
    """Frame-level symmetric KL consistency loss for CR-CTC (Yao et al., ICLR 2025).

    Reference: https://arxiv.org/abs/2410.05101.
    Expects a two-view batch where the first half and the second half hold the same utterances in the same order,
    each view typically under independent SpecAugment masks.
    Each valid frame contributes ``KL(stop_gradient(p_partner) || p_own)`` in float32;
    summing over both halves yields the symmetric loss of the pairs,
    so normalizing by ``target_lengths.sum()`` (``reduction="mean_volume"``) puts the loss in the same unit
    as ``CTCLoss(reduction="mean_volume")``.
    """

    @property
    def input_types(self):
        """Input type definitions for CTCConsistencyLoss."""
        return {
            "log_probs": NeuralType(("B", "T", "D"), LogprobsType()),
            "input_lengths": NeuralType(tuple("B"), LengthsType()),
            "target_lengths": NeuralType(tuple("B"), LengthsType(), optional=True),
        }

    @property
    def output_types(self):
        """Output type definitions for CTCConsistencyLoss."""
        return {"loss": NeuralType(elements_type=LossType())}

    def __init__(self, reduction: str = "mean_volume", check_lengths: bool = True) -> None:
        """Initialize the CR-CTC consistency loss.

        Args:
            reduction: One of ``"none"``, ``"mean"``, ``"sum"``, ``"mean_batch"``, or ``"mean_volume"``.
                ``"mean_volume"`` divides the total KL by ``target_lengths.sum()`` when ``target_lengths`` is given,
                or by total valid frames otherwise.
            check_lengths: Validate that the two halves have matching utterance lengths.
                Disable when running inside a CUDA graph capture or static trace to avoid host synchronization.
        """
        if reduction not in VALID_REDUCTIONS:
            raise ValueError(f"reduction must be one of {VALID_REDUCTIONS}, got {reduction!r}")
        if not isinstance(check_lengths, bool):
            raise TypeError(f"check_lengths must be a bool, got {type(check_lengths).__name__}")
        super().__init__()
        self.reduction = reduction
        self.check_lengths = check_lengths

    def forward_packed(
        self,
        log_probs: PackedEncoderActivations,
        target_lengths: Tensor | None = None,
        *,
        check_lengths: bool | None = None,
    ) -> Tensor:
        """Compute the consistency loss on token-flat log probabilities without forming a padded tensor.

        The two halves of active utterances must have identical lengths in matching order;
        unused zero-length capacity slots may follow in bounded mode.
        When ``log_probs.bounded`` is True and ``check_lengths`` is None,
        length validation is skipped so no host-device synchronization occurs.

        Args:
            log_probs: Token-flat log probabilities of shape ``(T_total, V)``.
            target_lengths: Optional per-utterance target token counts of shape ``(B,)``,
                used as denominators by ``"mean"`` and ``"mean_volume"``.
            check_lengths: Override ``self.check_lengths`` for this call.

        Returns:
            Consistency loss tensor according to ``self.reduction``.
        """
        if not isinstance(log_probs, PackedEncoderActivations):
            raise TypeError(
                f"forward_packed expects PackedEncoderActivations as log_probs, got {type(log_probs).__name__}; "
                "padded log probabilities go to forward."
            )
        data = log_probs.data.float()
        device = data.device
        lengths = log_probs.lengths.to(device=device, dtype=torch.long)
        if target_lengths is not None:
            target_lengths = target_lengths.to(device=device, dtype=torch.long)
            if target_lengths.shape != lengths.shape:
                raise ValueError(
                    f"target_lengths shape {tuple(target_lengths.shape)} must match "
                    f"lengths shape {tuple(lengths.shape)}"
                )
        should_check = (self.check_lengths and not log_probs.bounded) if check_lengths is None else bool(check_lengths)
        if should_check:
            _validate_packed_view_lengths(lengths, target_lengths=target_lengths)

        cu_seqlens = log_probs.cu_seqlens.to(device=device, dtype=torch.long)
        total_rows = data.shape[0]
        valid_total = cu_seqlens[-1]
        half_total = torch.div(valid_total, 2, rounding_mode="floor")
        rows = torch.arange(total_rows, device=device, dtype=torch.long)
        valid_rows = rows < valid_total
        partner = torch.where(rows < half_total, rows + half_total, rows - half_total)
        target = data.detach().index_select(0, partner)
        safe_target = torch.where(valid_rows.unsqueeze(-1), target, 0.0)
        frame_loss = _kl_frame_loss(data, safe_target)
        frame_loss = torch.where(valid_rows, frame_loss, 0.0)
        return _reduce_packed_frame_loss(
            frame_loss=frame_loss,
            lengths=lengths,
            cu_seqlens=cu_seqlens,
            valid_total=valid_total,
            target_lengths=target_lengths,
            reduction=self.reduction,
        )

    @typecheck()
    def forward(
        self,
        log_probs: Tensor,
        input_lengths: Tensor,
        target_lengths: Tensor | None = None,
    ) -> Tensor:
        """Compute the consistency loss on padded two-view log probabilities.

        Args:
            log_probs: Padded log probabilities of shape ``(B, T, V)`` with even ``B``.
            input_lengths: Valid frame counts per utterance of shape ``(B,)``.
            target_lengths: Optional per-utterance target token counts of shape ``(B,)``,
                used as denominators by ``"mean"`` and ``"mean_volume"``.

        Returns:
            Consistency loss tensor according to ``self.reduction``.
        """
        if log_probs.ndim != 3:
            raise ValueError(f"log_probs must be 3D (B, T, V), got shape {tuple(log_probs.shape)}")
        batch_size, max_frames, _ = log_probs.shape
        device = log_probs.device
        lengths = input_lengths.to(device=device, dtype=torch.long)
        if lengths.ndim != 1 or lengths.shape[0] != batch_size:
            raise ValueError(f"input_lengths must have shape ({batch_size},), got {tuple(lengths.shape)}")
        if target_lengths is not None:
            target_lengths = target_lengths.to(device=device, dtype=torch.long)
            if target_lengths.shape != lengths.shape:
                raise ValueError(
                    f"target_lengths shape {tuple(target_lengths.shape)} must match "
                    f"input_lengths shape {tuple(lengths.shape)}"
                )
        if batch_size == 0:
            if self.reduction == "none":
                return log_probs.new_empty((0,), dtype=torch.float32)
            return log_probs.float().sum() * 0.0
        if batch_size % 2 != 0:
            raise ValueError(f"CTCConsistencyLoss requires an even batch size for two views, got {batch_size}")
        half = batch_size // 2
        if self.check_lengths:
            if bool((lengths < 0).any()) or bool((lengths > max_frames).any()):
                raise ValueError(f"input_lengths must be in [0, {max_frames}], got {lengths.tolist()}")
            if not bool((lengths[:half] == lengths[half:]).all()):
                raise ValueError(
                    f"two views must have matching lengths, got {lengths[:half].tolist()} vs {lengths[half:].tolist()}"
                )
            if target_lengths is not None and bool((target_lengths < 0).any()):
                raise ValueError(f"target_lengths must be non-negative, got {target_lengths.tolist()}")

        data = log_probs.float()
        partner = torch.cat((data[half:], data[:half]), dim=0).detach()
        frame_mask = torch.arange(max_frames, device=device, dtype=torch.long).unsqueeze(0) < lengths.unsqueeze(1)
        safe_partner = torch.where(frame_mask.unsqueeze(-1), partner, 0.0)
        frame_loss = _kl_frame_loss(data, safe_partner)
        frame_loss = torch.where(frame_mask, frame_loss, 0.0)
        return _reduce_padded_frame_loss(
            frame_loss=frame_loss,
            lengths=lengths,
            target_lengths=target_lengths,
            reduction=self.reduction,
        )


def _kl_frame_loss(log_probs: Tensor, target_log_probs: Tensor) -> Tensor:
    """Compute frame-wise ``KL(exp(target_log_probs) || exp(log_probs))`` summed over classes."""
    return (target_log_probs.exp() * (target_log_probs - log_probs)).sum(dim=-1)


def _validate_packed_view_lengths(lengths: Tensor, *, target_lengths: Tensor | None) -> None:
    """Verify that active utterances in a packed batch form two equal-length halves."""
    if bool((lengths < 0).any()):
        raise ValueError(f"lengths must be non-negative, got {lengths.tolist()}")
    used = lengths[lengths > 0]
    half = used.numel() // 2
    if used.numel() % 2 != 0 or not bool((used[:half] == used[half:]).all()):
        raise ValueError(f"packed batch is not two views of the same sequences, lengths {lengths.tolist()}")
    if target_lengths is not None and bool((target_lengths < 0).any()):
        raise ValueError(f"target_lengths must be non-negative, got {target_lengths.tolist()}")


def _reduce_padded_frame_loss(
    *,
    frame_loss: Tensor,
    lengths: Tensor,
    target_lengths: Tensor | None,
    reduction: str,
) -> Tensor:
    """Reduce padded per-frame consistency losses of shape ``(B, T)``."""
    if reduction == "sum":
        return frame_loss.sum()
    if reduction == "mean_volume":
        denom = target_lengths.sum() if target_lengths is not None else lengths.sum()
        return frame_loss.sum() / denom.to(frame_loss.dtype).clamp(min=1)
    if reduction == "mean_batch":
        active = (lengths > 0).sum().clamp(min=1)
        return frame_loss.sum() / active.to(frame_loss.dtype)
    per_seq = frame_loss.sum(dim=1)
    if reduction == "none":
        return per_seq
    denom = target_lengths if target_lengths is not None else lengths
    normalized = per_seq / denom.to(per_seq.dtype).clamp(min=1)
    active = (lengths > 0).sum().clamp(min=1)
    return normalized.sum() / active.to(per_seq.dtype)


def _reduce_packed_frame_loss(
    *,
    frame_loss: Tensor,
    lengths: Tensor,
    cu_seqlens: Tensor,
    valid_total: Tensor,
    target_lengths: Tensor | None,
    reduction: str,
) -> Tensor:
    """Reduce token-flat per-frame consistency losses of shape ``(T_total,)``."""
    if reduction == "sum":
        return frame_loss.sum()
    if reduction == "mean_volume":
        denom = target_lengths.sum() if target_lengths is not None else valid_total
        return frame_loss.sum() / denom.to(frame_loss.dtype).clamp(min=1)
    if reduction == "mean_batch":
        active = (lengths > 0).sum().clamp(min=1)
        return frame_loss.sum() / active.to(frame_loss.dtype)
    batch_size = lengths.numel()
    rows = torch.arange(frame_loss.shape[0], device=frame_loss.device, dtype=torch.long)
    seq_ids = torch.bucketize(rows, cu_seqlens[1:], right=True).clamp(max=batch_size)
    per_seq = frame_loss.new_zeros((batch_size + 1,))
    per_seq.scatter_add_(0, seq_ids, frame_loss)
    per_seq = per_seq[:-1]
    if reduction == "none":
        return per_seq
    denom = target_lengths if target_lengths is not None else lengths
    normalized = per_seq / denom.to(per_seq.dtype).clamp(min=1)
    active = (lengths > 0).sum().clamp(min=1)
    return normalized.sum() / active.to(per_seq.dtype)
