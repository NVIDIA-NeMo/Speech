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
"""Optional training hooks that a language model can implement for SpeechLM training.

Some LLM architectures need work around the training step that belongs to the architecture rather than to the
SpeechLM model, e.g. a looped (recurrent-depth) model that draws its loop count for each step, or an nGPT model whose
weights are projected back onto the unit sphere after every optimizer step. Such an LLM implements one or both
methods of :class:`LLMTrainingHooks`; :class:`~nemo.collections.speechlm2.models.SALMAutomodel` calls each one that
exists (duck typing: the LLM does not need to inherit from this class), and LLMs without them are unaffected.

Both hooks run on every rank at every step, so they may use collectives on ``dp_group``.

With ``cross_entropy_backend: fused_linear`` the loss is computed from the final hidden states and the LM head's
weight, without the head's forward. A head whose logits are not ``hidden @ weight.T`` (e.g. nGPT heads with a learned
per-token logit scale) defines ``logits_weight()``, returning the matrix ``W`` with ``logits == hidden @ W.T``.
"""
from typing import Optional, Protocol

import torch


class LLMTrainingHooks(Protocol):
    """Optional training hooks of an LLM, called by the SpeechLM model that trains it."""

    def on_train_step_start(
        self, step: int, dp_group: Optional[torch.distributed.ProcessGroup]
    ) -> Optional[dict[str, float]]:
        """Called once per training micro-batch, before the forward pass.

        Args:
            step: The trainer's global (optimizer) step; micro-batches of one step share it, and a resumed run
                continues the sequence.
            dp_group: The data-parallel process group of the LLM, or ``None`` without data parallelism.

        Returns:
            Optional scalar metrics to log for this step (e.g. ``{"num_loops": 3.0}``).
        """

    def on_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        """Called after every optimizer step (the parameters are already updated), with the underlying optimizer."""
