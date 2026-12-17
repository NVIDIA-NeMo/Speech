# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Inference layout of NeMo's checkpoint-trained pointwise EOS head."""
import torch
from torch import nn


class EOSHead(nn.Module):
    """Preserve native parameter names, normalization, and SiLU activation."""

    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.projection = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.projection(self.norm(hidden)).squeeze(-1)
