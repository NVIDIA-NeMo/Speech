# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score causal attention heads and compose audio-to-word probabilities."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

Head = tuple[int, int]
QK = Mapping[int, tuple[torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class AlignmentTurn:
    """Text, phoneme, and audio positions on the decoder clock."""

    text: torch.Tensor
    phonemes: torch.Tensor
    audio: torch.Tensor
    text_to_word: torch.Tensor


class CompositionReadout(nn.Module):
    """Correct the selected audio heads and estimate blank log odds."""

    def __init__(self, width: int, rank: int = 16, blank_prior: float = 0.367, audio_heads: int = 1):
        super().__init__()
        if width < 1 or rank < 1 or audio_heads < 1 or not 0 < blank_prior < math.inf:
            raise ValueError("Invalid timestamp readout dimensions or blank prior.")
        self.width = width
        self.rank = rank
        self.blank_prior = blank_prior
        self.head_logits = nn.Parameter(torch.zeros(audio_heads)) if audio_heads > 1 else None
        self.query_projection = nn.Linear(width, rank, bias=False)
        self.key_projection = nn.Linear(width, rank, bias=False)
        self.blank_gate = nn.Sequential(nn.Linear(2 * width + 4, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.query_projection.weight)
        nn.init.zeros_(self.blank_gate[-1].weight)
        nn.init.zeros_(self.blank_gate[-1].bias)

    def forward(self, query, key, turn: AlignmentTurn, reader, *, tuned: bool = True):
        query = query.detach().float()
        key = key.detach().float()
        reader = reader.detach()
        visible = torch.arange(key.shape[-2], device=key.device)[None, :] <= turn.audio[:, None]
        logits = query @ key.transpose(-2, -1) / math.sqrt(self.width)
        penalty = logits.new_zeros(())
        q = F.layer_norm(query, (self.width,))
        if tuned:
            projected_key = self.key_projection(F.layer_norm(key, (self.width,)))
            residual = self.query_projection(q) @ projected_key.transpose(-2, -1)
            residual = residual / math.sqrt(self.rank)
            logits = logits + residual
            penalty = residual.masked_fill(~visible, 0).square().sum(dim=(-2, -1)).mean() / visible.sum()
        attention = logits.masked_fill(~visible, -torch.inf).softmax(-1)[..., turn.phonemes]
        if self.head_logits is not None:
            weights = self.head_logits if tuned else torch.zeros_like(self.head_logits)
            weights = weights.softmax(0)
            attention = torch.einsum("h,htp->tp", weights, attention)
            q = torch.einsum("h,htd->td", weights, q)
        elif attention.ndim == 3:
            attention, q = attention[0], q[0]
        words = attention @ reader
        mass = words.sum(-1, keepdim=True)
        conditional = words / mass.clamp_min(1e-30)
        blank_logits = torch.full_like(mass, math.log(self.blank_prior))
        if tuned:
            previous = torch.cat((q[:1], q[:-1]))
            anchors = attention / attention.sum(-1, keepdim=True).clamp_min(1e-30)
            entropy = -(anchors * anchors.clamp_min(1e-30).log()).sum(-1, keepdim=True)
            stats = torch.cat(
                (
                    mass.clamp_min(1e-5).log() / 5,
                    (1 - mass).clamp_min(1e-5).log() / 5,
                    conditional.amax(-1, keepdim=True),
                    entropy,
                ),
                dim=-1,
            )
            blank_logits = blank_logits + self.blank_gate(torch.cat((q, q - previous, stats), dim=-1))
        blank = torch.where(mass > 0, blank_logits.sigmoid(), 1.0)
        return torch.cat((blank, (1 - blank) * conditional), dim=-1), penalty


def select_qk(qk: QK, head: Head) -> tuple[torch.Tensor, torch.Tensor]:
    layer, index = head
    q, k = qk[layer]
    if q.shape[-2] % k.shape[-2]:
        raise ValueError("Attention Q and KV head counts are not compatible.")
    return q[:, index], k[:, index // (q.shape[-2] // k.shape[-2])]


def head_attention(qk: QK, heads: Sequence[Head], queries: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """Gather key probabilities after softmax over the full causal prefix."""
    pairs = [select_qk(qk, head) for head in heads]
    q = torch.stack([query[queries] for query, _ in pairs]).float()
    k = torch.stack([key for _, key in pairs]).float()
    mask = torch.arange(k.shape[1], device=k.device)[None, :] > queries[:, None]
    return (q @ k.transpose(1, 2) / math.sqrt(q.shape[-1])).masked_fill(mask, -torch.inf).softmax(-1)[..., keys]


def phone_word_reader(qk: QK, turn: AlignmentTurn, heads: Sequence[Head]) -> torch.Tensor:
    text = head_attention(qk, heads, turn.phonemes - 1, turn.text).sum(0) @ turn.text_to_word
    return text / text.sum(-1, keepdim=True).clamp_min(1e-30)


def ctc_head_losses(qk: QK, turn: AlignmentTurn, heads: Sequence[Head], reader=None) -> torch.Tensor | None:
    """Compare each head on the ordered word-occurrence transcript."""
    words = turn.text_to_word.size(1)
    if reader is None:
        if len(turn.phonemes) < words:
            return None
        evidence = head_attention(qk, heads, turn.phonemes - 1, turn.text) @ turn.text_to_word
    else:
        if len(turn.audio) < words:
            return None
        evidence = head_attention(qk, heads, turn.audio, turn.phonemes) @ reader
    # Keep the lexical mass in the score and let the null class absorb other keys.
    probabilities = torch.cat(((1 - evidence.sum(-1, keepdim=True)).clamp_min(0), evidence), -1)
    logp = probabilities.clamp_min(1e-8).log().log_softmax(-1).transpose(0, 1)
    count = len(heads)
    device = logp.device
    targets = torch.arange(1, words + 1, device=device).expand(count, -1).contiguous()
    input_lengths = torch.full((count,), logp.shape[0], dtype=torch.long)
    target_lengths = torch.full((count,), words, dtype=torch.long)
    return F.ctc_loss(logp, targets, input_lengths, target_lengths, reduction="none") / words


def rank_heads(heads: Sequence[Head], scores: torch.Tensor) -> list[Head]:
    """Order candidate heads by mean CTC loss on the discovery data."""
    if scores.ndim != 1 or len(scores) != len(heads) or not torch.isfinite(scores).all():
        raise ValueError("Head discovery requires one finite CTC loss per head.")
    return [heads[index] for index in scores.argsort(stable=True).tolist()]


def frame_targets(
    words: list[dict], audio_centers: torch.Tensor, *, turn_start: float, refined: bool = False
) -> torch.Tensor:
    """Treat gaps as blank and ignore frames covered by more than one word."""
    start_key, end_key = ("start", "end") if refined else ("ctc_start", "ctc_end")
    starts = audio_centers.new_tensor([word[start_key] + turn_start for word in words])
    ends = audio_centers.new_tensor([word[end_key] + turn_start for word in words])
    active = (audio_centers[:, None] >= starts) & (audio_centers[:, None] < ends)
    index = torch.arange(1, len(words) + 1, device=audio_centers.device)
    return (active * index).sum(-1).masked_fill(active.sum(-1) > 1, -100)


def frame_loss(probabilities, labels):
    valid = labels >= 0
    selected = probabilities.gather(1, labels.clamp_min(0)[:, None]).squeeze(1)
    losses = -selected.clamp_min(1e-12).log()
    return losses.masked_fill(~valid, 0).sum(), valid.sum()
