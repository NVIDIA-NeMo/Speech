# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

from typing import Optional

import torch
import torch.nn.functional as F
from omegaconf import DictConfig, ListConfig

from nemo.collections.asr.parts.submodules.ngram_lm import NGramGPULanguageModel
from nemo.collections.asr.parts.submodules.transducer_decoding.label_looping_base import (
    GreedyBatchedLabelLoopingComputerBase,
    LabelLoopingState,
)

__all__ = ["GreedyBatchedTDTLabelLoopingComputer", "LabelLoopingState"]


class GreedyBatchedTDTLabelLoopingComputer(GreedyBatchedLabelLoopingComputerBase):
    """Batched TDT greedy decoder using the Label-Looping algorithm (https://arxiv.org/abs/2406.06220)."""

    CUDA_PROGRAM_NAME = b"while_label_looping_conditional_tdt.cu"

    def __init__(
        self,
        decoder,
        joint,
        blank_index: int,
        durations: list[int] | ListConfig[int],
        max_symbols_per_step: Optional[int] = None,
        preserve_alignments=False,
        preserve_step_confidence=False,
        exclude_blank_from_confidence=False,
        include_duration: bool = False,
        include_duration_confidence: bool = False,
        confidence_method_cfg: Optional[DictConfig] = None,
        allow_cuda_graphs: bool = True,
        fusion_models: Optional[list[NGramGPULanguageModel]] = None,
        fusion_models_alpha: Optional[list[float]] = None,
        enable_per_stream_biasing: bool = False,
    ):
        super().__init__()
        self._init_label_looping(
            decoder=decoder,
            joint=joint,
            blank_index=blank_index,
            max_symbols_per_step=max_symbols_per_step,
            preserve_alignments=preserve_alignments,
            preserve_step_confidence=preserve_step_confidence,
            exclude_blank_from_confidence=exclude_blank_from_confidence,
            confidence_method_cfg=confidence_method_cfg,
            allow_cuda_graphs=allow_cuda_graphs,
            fusion_models=fusion_models,
            fusion_models_alpha=fusion_models_alpha,
            enable_per_stream_biasing=enable_per_stream_biasing,
            durations=durations,
            include_duration=include_duration,
            include_duration_confidence=include_duration_confidence,
        )

    def _get_step_confidence(
        self, logits: torch.Tensor, num_durations: Optional[int] = None
    ) -> Optional[torch.Tensor]:
        if not self.preserve_step_confidence:
            return None
        if num_durations is None:
            num_durations = self._num_durations
        float_dtype = logits.dtype
        token_conf = self._get_confidence_tensor(F.log_softmax(logits[:, :-num_durations], dim=-1)).to(
            dtype=float_dtype
        )
        if self.include_duration_confidence:
            duration_conf = self._get_confidence_tensor(F.log_softmax(logits[:, -num_durations:], dim=-1)).to(
                dtype=float_dtype
            )
            return torch.stack((token_conf, duration_conf), dim=-1)
        return token_conf
