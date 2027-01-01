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

from typing import List, Optional

import torch
from omegaconf import DictConfig

from nemo.collections.asr.parts.submodules.ngram_lm import NGramGPULanguageModel
from nemo.collections.asr.parts.submodules.rnnt_malsd_batched_computer import (
    MALSDState,
    ModifiedALSDBatchedComputerBase,
    SeparateGraphsMALSD,
)
from nemo.collections.asr.parts.utils.batched_beam_decoding_utils import BlankLMScoreMode, PruningMode

__all__ = ["MALSDState", "SeparateGraphsMALSD", "ModifiedALSDBatchedTDTComputer"]


class ModifiedALSDBatchedTDTComputer(ModifiedALSDBatchedComputerBase):
    """Batched Alignment-Length Synchronous Decoding implementation for TDT models."""

    CUDA_PROGRAM_NAME = b"while_malsd_batch_conditional_tdt.cu"

    def __init__(
        self,
        decoder,
        joint,
        durations,
        blank_index: int,
        beam_size: int,
        max_symbols_per_step: Optional[int] = 10,
        preserve_alignments=False,
        fusion_models: Optional[List[NGramGPULanguageModel]] = None,
        fusion_models_alpha: Optional[List[float]] = None,
        blank_lm_score_mode: Optional[str | BlankLMScoreMode] = None,
        pruning_mode: Optional[str | PruningMode] = None,
        allow_cuda_graphs: bool = False,
        enable_per_stream_biasing: bool = False,
        preserve_step_confidence: bool = False,
        include_duration_confidence: bool = False,
        confidence_method_cfg: Optional[DictConfig] = None,
    ):
        super().__init__()
        self._init_malsd(
            decoder=decoder,
            joint=joint,
            blank_index=blank_index,
            beam_size=beam_size,
            max_symbols_per_step=max_symbols_per_step,
            preserve_alignments=preserve_alignments,
            fusion_models=fusion_models,
            fusion_models_alpha=fusion_models_alpha,
            blank_lm_score_mode=blank_lm_score_mode,
            pruning_mode=pruning_mode,
            allow_cuda_graphs=allow_cuda_graphs,
            enable_per_stream_biasing=enable_per_stream_biasing,
            preserve_step_confidence=preserve_step_confidence,
            confidence_method_cfg=confidence_method_cfg,
            durations=durations,
            include_duration_confidence=include_duration_confidence,
        )

    def topk_fusion_model(
        self,
        fusion_scores_list,
        log_probs,
        duration_log_probs,
        eps=1e-2,
        multi_biasing_ids: Optional[torch.Tensor] = None,
    ):
        """Compute top-k log probabilities, labels, and argmax durations with fusion model scores."""
        fusion_scores_alpha_sum = self._fusion_scores_alpha_sum(log_probs.shape[0], multi_biasing_ids)
        log_probs_top_k, labels_top_k = self._topk_fusion_tokens(
            fusion_scores_list, log_probs, fusion_scores_alpha_sum, eps
        )
        return self._attach_argmax_duration_to_token_topk(log_probs_top_k, labels_top_k, duration_log_probs)
