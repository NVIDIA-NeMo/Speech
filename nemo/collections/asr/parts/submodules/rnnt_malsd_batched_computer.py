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

from dataclasses import dataclass, field
from typing import Any, List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from nemo.collections.asr.parts.context_biasing.biasing_multi_model import (
    GPUBiasingMultiModel,
    GPUBiasingMultiModelBase,
)
from nemo.collections.asr.parts.submodules.ngram_lm import NGramGPULanguageModel
from nemo.collections.asr.parts.submodules.transducer_decoding.label_looping_base import BatchedBeamState
from nemo.collections.asr.parts.utils.asr_confidence_utils import ConfidenceMethodMixin
from nemo.collections.asr.parts.utils.batched_beam_decoding_utils import (
    INACTIVE_SCORE,
    NON_EXISTENT_LABEL_VALUE,
    BatchedBeamHyps,
    BlankLMScoreMode,
    PruningMode,
    seed_batched_hyps_from_state,
)
from nemo.collections.common.parts.optional_cuda_graphs import WithOptionalCudaGraphs
from nemo.core.utils.cuda_python_utils import (
    NeMoCUDAPythonException,
    check_cuda_python_cuda_graphs_conditional_nodes_supported,
    create_conditional_node_mempool,
    cu_call,
    run_nvrtc,
    use_conditional_node_mempool,
    with_conditional_node,
)
from nemo.core.utils.optional_libs import CUDA_PYTHON_AVAILABLE, cuda_python_required
from nemo.utils import logging
from nemo.utils.enum import PrettyStrEnum

if CUDA_PYTHON_AVAILABLE:
    from cuda.bindings import runtime as cudart


class MALSDState:
    """Preallocated tensor state for batched ALSD CUDA graph decoding.

    During decoding steps, update buffers in place so captured CUDA graphs reuse the same memory addresses.
    """

    durations: Any
    max_time: int
    batch_size: int
    device: torch.device
    beam_size: int
    blank_index: int

    ONE_TENSOR: Optional[torch.Tensor]
    NON_EXISTENT_LABEL: torch.Tensor
    BLANK_TENSOR: torch.Tensor
    INACTIVE_SCORE: torch.Tensor

    encoder_output_projected: torch.Tensor
    encoder_output_length: torch.Tensor

    next_labels: torch.Tensor
    next_scores: torch.Tensor
    next_idx: torch.Tensor
    next_label_durations: Optional[torch.Tensor]

    batch_indices: torch.Tensor
    beam_indices: torch.Tensor

    time_indices: torch.Tensor
    safe_time_indices: torch.Tensor
    last_timesteps: torch.Tensor
    last_labels_wb: torch.Tensor
    hyp_scores: torch.Tensor

    active_mask: torch.Tensor
    blank_mask: torch.Tensor
    active_mask_any: torch.Tensor

    last_decoder_state: Any
    decoder_state: Any
    decoder_output: torch.Tensor
    prev_decoder_state: Any
    prev_decoder_output: torch.Tensor
    init_decoder_state: Any
    init_decoder_output: torch.Tensor

    batched_hyps: BatchedBeamHyps

    fusion_models: Optional[List[NGramGPULanguageModel]] = None
    fusion_models_alpha: Optional[List[float]] = None
    fusion_states_list: Optional[List[torch.Tensor]] = None
    fusion_states_candidates_list: Optional[List[torch.Tensor]] = None
    fusion_scores_list: Optional[List[torch.Tensor]] = None
    fusion_states_prev_list: Optional[List[torch.Tensor]] = None
    init_fusion_states_list: Optional[List[torch.Tensor]] = None
    init_fusion_states_candidates_list: Optional[List[torch.Tensor]] = None
    init_fusion_scores_list: Optional[List[torch.Tensor]] = None

    multi_biasing_ids: Optional[torch.Tensor] = None

    def __init__(
        self,
        batch_size: int,
        beam_size: int,
        max_time: int,
        encoder_dim: int,
        max_symbols: int,
        device: torch.device,
        float_dtype: torch.dtype,
        blank_index: int,
        with_step_confidence: bool = False,
        durations=None,
    ):
        self.durations = durations
        self.device = device
        self.float_dtype = float_dtype
        self.batch_size = batch_size
        self.beam_size = beam_size
        self.max_time = max_time
        self.blank_index = blank_index

        is_tdt = durations is not None
        self.ONE_TENSOR = torch.tensor(1, device=self.device, dtype=torch.long) if is_tdt else None
        self.NON_EXISTENT_LABEL = torch.tensor(NON_EXISTENT_LABEL_VALUE, device=self.device, dtype=torch.long)
        self.BLANK_TENSOR = torch.tensor(self.blank_index, device=self.device, dtype=torch.long)
        self.INACTIVE_SCORE = torch.tensor(INACTIVE_SCORE, device=self.device, dtype=float_dtype)

        self.encoder_output_projected = torch.zeros(
            (self.batch_size, self.max_time, encoder_dim),
            dtype=float_dtype,
            device=self.device,
        )
        self.encoder_output_length = torch.zeros(
            [self.batch_size, self.beam_size], dtype=torch.long, device=self.device
        )

        self.next_idx = torch.zeros([self.batch_size, self.beam_size], dtype=torch.long, device=self.device)
        self.next_labels = torch.zeros([self.batch_size, self.beam_size], dtype=torch.long, device=self.device)
        self.next_scores = torch.zeros([self.batch_size, self.beam_size], dtype=float_dtype, device=self.device)
        self.next_label_durations = (
            torch.zeros([self.batch_size, self.beam_size], dtype=torch.long, device=self.device) if is_tdt else None
        )

        self.last_labels_wb = torch.full(
            [self.batch_size, self.beam_size], device=self.device, dtype=torch.long, fill_value=self.blank_index
        )
        self.hyp_scores = torch.full(
            [self.batch_size, self.beam_size], fill_value=self.INACTIVE_SCORE, device=self.device, dtype=float_dtype
        )

        self.batch_indices = (
            torch.arange(batch_size, dtype=torch.long, device=device)[:, None]
            .expand(batch_size, self.beam_size)
            .clone()
        )
        self.beam_indices = (
            torch.arange(self.beam_size, dtype=torch.long, device=self.device)[None, :, None]
            .expand(self.batch_size, -1, self.beam_size)
            .clone()
        )

        self.time_indices = torch.zeros_like(self.batch_indices)
        self.safe_time_indices = torch.zeros_like(self.batch_indices)
        self.last_timesteps = torch.zeros_like(self.batch_indices)

        self.active_mask = torch.zeros_like(self.batch_indices, dtype=torch.bool)
        self.blank_mask = torch.zeros_like(self.active_mask, dtype=torch.bool)
        self.active_mask_any = torch.tensor(True, device=self.device, dtype=torch.bool)

        self.batched_hyps = BatchedBeamHyps(
            batch_size=batch_size,
            beam_size=self.beam_size,
            blank_index=self.blank_index,
            init_length=max_time * (max_symbols + 1) if max_symbols is not None else max_time,
            device=device,
            float_dtype=float_dtype,
            model_type='tdt' if is_tdt else 'rnnt',
            with_step_confidence=with_step_confidence,
        )

    @property
    def last_timestamps(self) -> torch.Tensor:
        return self.last_timesteps

    def need_reinit(self, encoder_output_projected: torch.Tensor) -> bool:
        """Return True when batch size, time length, or device outgrows allocated state."""
        return (
            self.batch_size < encoder_output_projected.shape[0]
            or self.max_time < encoder_output_projected.shape[1]
            or self.device.index != encoder_output_projected.device.index
        )


@dataclass
class SeparateGraphsMALSD:
    """CUDA graphs for MALSD decoding when separate graphs are used."""

    before_loop: torch.cuda.CUDAGraph = field(default_factory=torch.cuda.CUDAGraph)
    loop_body: torch.cuda.CUDAGraph = field(default_factory=torch.cuda.CUDAGraph)
    loop_update_decoder: torch.cuda.CUDAGraph = field(default_factory=torch.cuda.CUDAGraph)


@dataclass
class MALSDStateItem:
    """Per-stream MALSD carry for cache-aware streaming (beam-shaped tensors)."""

    predictor_state: Any  # opaque per-stream predictor state of size beam_size
    predictor_output: torch.Tensor  # [beam_size, 1, D]
    label: torch.Tensor  # [beam_size]
    decoded_length: torch.Tensor  # scalar
    score: torch.Tensor  # [beam_size]
    transcript_hash: torch.Tensor  # [beam_size]
    current_lengths_nb: torch.Tensor  # [beam_size]
    last_timestamp_lasts: Optional[torch.Tensor] = None  # [beam_size] or None
    transcript_prefix_hash: Optional[torch.Tensor] = None  # [beam_size] or None
    fusion_state_list: list[torch.Tensor] = field(default_factory=list)  # each [beam_size, ...]


class ModifiedALSDBatchedComputerBase(WithOptionalCudaGraphs, ConfidenceMethodMixin):
    """Shared base for batched Alignment-Length Synchronous Decoding (RNN-T and TDT).

    Based on https://ieeexplore.ieee.org/document/9053040 without prediction network caching
    and using per-frame expansion limits instead of transcript length estimation.
    """

    INITIAL_MAX_TIME = 375
    CUDA_PROGRAM_NAME: bytes = b"while_malsd_batch_conditional.cu"

    class CudaGraphsMode(PrettyStrEnum):
        FULL_GRAPH = "full_graph"  # CUDA graphs with conditional nodes
        NO_WHILE_LOOPS = "no_while_loops"  # PyTorch while loops + partial CUDA graphs
        NO_GRAPHS = "no_graphs"  # Stateful decoding without graphs, for testing

    separate_graphs: Optional[SeparateGraphsMALSD]
    full_graph: Optional[torch.cuda.CUDAGraph]
    full_graph_mempool: Optional[torch.cuda.MemPool]
    cuda_graphs_mode: Optional[CudaGraphsMode]
    state: Optional[MALSDState]
    fusion_models: Optional[List[NGramGPULanguageModel]]
    fusion_models_alpha: Optional[List[float]]
    durations: Any
    _num_durations: int

    def _init_malsd(
        self,
        decoder,
        joint,
        blank_index: int,
        beam_size: int,
        max_symbols_per_step: Optional[int] = 10,
        preserve_alignments: bool = False,
        fusion_models: Optional[List[NGramGPULanguageModel]] = None,
        fusion_models_alpha: Optional[List[float]] = None,
        blank_lm_score_mode: Optional[str | BlankLMScoreMode] = None,
        pruning_mode: Optional[str | PruningMode] = None,
        allow_cuda_graphs: bool = True,
        enable_per_stream_biasing: bool = False,
        preserve_step_confidence: bool = False,
        confidence_method_cfg: Optional[DictConfig] = None,
        durations=None,
        include_duration_confidence: bool = False,
    ):
        self.decoder = decoder
        self.joint = joint
        self._blank_index = blank_index
        self.durations = durations
        self._num_durations = len(durations) if durations is not None else 0

        self.beam_size = beam_size
        self.max_symbols = max_symbols_per_step
        self.preserve_alignments = preserve_alignments
        self.preserve_step_confidence = preserve_step_confidence
        if include_duration_confidence:
            logging.warning(
                "Duration confidence is not supported for malsd_batch TDT decoding. Skipping duration confidence."
            )
        if self.preserve_step_confidence:
            self._init_confidence_method(confidence_method_cfg=confidence_method_cfg)
            logging.info(
                "Batched beam search stores per-step confidences for all decode steps (including blanks) "
                "internally. Exported hypotheses expose non-blank token scores via "
                "`non_blank_step_confidence_precomputed` only; `Hypothesis.frame_confidence` is not populated. "
                "Run `compute_confidence()` for token- and word-level scores."
            )
        self._SOS = self._blank_index
        self.allow_cuda_graphs = allow_cuda_graphs

        if self.preserve_alignments:
            raise NotImplementedError("Preserve alignments is not supported")

        self.state = None
        self.full_graph = None
        self.full_graph_mempool = None
        self.separate_graphs = None

        self.cuda_graphs_mode = None
        self.cuda_graphs_allow_fallback = True
        self.maybe_enable_cuda_graphs()

        self.biasing_multi_model: GPUBiasingMultiModel | None = (
            GPUBiasingMultiModel(vocab_size=self._blank_index, reallocation_callback_fn=self.reset_cuda_graphs_state)
            if enable_per_stream_biasing
            else None
        )

        self.fusion_models: list[NGramGPULanguageModel] = fusion_models if fusion_models is not None else []
        self.fusion_models_alpha: list[float] = fusion_models_alpha if fusion_models_alpha is not None else []

        if self.fusion_models or self.per_stream_biasing_enabled:
            expected_blank_index = self.joint.num_classes_with_blank - self.joint.num_extra_outputs - 1
            if self._blank_index != expected_blank_index:
                raise ValueError(f"Invalid blank index: expected {expected_blank_index}, got {self._blank_index}")

            self.pruning_mode = PruningMode.EARLY if pruning_mode is None else PruningMode(pruning_mode)
            self.blank_lm_score_mode = (
                BlankLMScoreMode.LM_WEIGHTED_FULL
                if blank_lm_score_mode is None
                else BlankLMScoreMode(blank_lm_score_mode)
            )
        else:
            self.blank_lm_score_mode = None

    def _get_step_confidence(self, log_probs: torch.Tensor) -> Optional[torch.Tensor]:
        """Compute per-beam step confidence from token log-probabilities."""
        if not self.preserve_step_confidence:
            return None
        return self._get_confidence_tensor(log_probs).to(dtype=log_probs.dtype)

    @property
    def per_stream_biasing_enabled(self) -> bool:
        return self.biasing_multi_model is not None

    @property
    def has_fusion_models(self) -> bool:
        return bool(self.fusion_models) or self.per_stream_biasing_enabled

    def _all_fusion_models(
        self, with_multi_model: bool = True
    ) -> list[NGramGPULanguageModel | GPUBiasingMultiModelBase]:
        if with_multi_model and self.per_stream_biasing_enabled:
            return self.fusion_models + [self.biasing_multi_model]
        return self.fusion_models

    def _advance_all_fusion_models(
        self,
        fusion_states_list: list[torch.Tensor],
        float_dtype: torch.dtype,
        multi_biasing_ids: Optional[torch.Tensor] = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Advance all fusion models; returned scores have shape `[B, beam, vocab]` with alpha applied."""
        batch_size = fusion_states_list[0].shape[0] // self.beam_size
        all_scores = []
        all_states_candidates = []
        biasing_index = len(self.fusion_models)
        for idx, fusion_model in enumerate(self._all_fusion_models()):
            states = fusion_states_list[idx]
            if idx == biasing_index:
                model_ids = multi_biasing_ids[:batch_size].reshape(-1)
                scores, states_candidates = fusion_model.advance(states=states, model_ids=model_ids)
                scores = scores.to(dtype=float_dtype).view(batch_size, self.beam_size, -1)
            else:
                scores, states_candidates = fusion_model.advance(states=states)
                scores = (
                    scores.to(dtype=float_dtype).view(batch_size, self.beam_size, -1) * self.fusion_models_alpha[idx]
                )
            all_scores.append(scores)
            all_states_candidates.append(states_candidates.view(batch_size, self.beam_size, -1))
        return all_scores, all_states_candidates

    def _fusion_scores_alpha_sum(
        self,
        batch_size: int,
        multi_biasing_ids: Optional[torch.Tensor] = None,
    ) -> Union[float, torch.Tensor]:
        """Return total fusion weight for blank LM scoring; per-stream biasing returns `[batch_size, 1]`."""
        lm_alpha = sum(self.fusion_models_alpha)
        if not self.per_stream_biasing_enabled or multi_biasing_ids is None:
            return lm_alpha
        biasing_alpha = self.biasing_multi_model.get_alphas(multi_biasing_ids[:batch_size, 0])
        return lm_alpha + biasing_alpha.view(batch_size, 1)

    def force_cuda_graphs_mode(self, mode: Optional[Union[str, CudaGraphsMode]]):
        """Force a CUDA graphs mode for testing and disable fallback."""
        self.cuda_graphs_mode = self.CudaGraphsMode(mode) if mode is not None else None
        self.cuda_graphs_allow_fallback = False
        self.state = None

    def maybe_enable_cuda_graphs(self) -> bool:
        """Enable CUDA graphs if allowed and supported by the runtime."""
        if self.cuda_graphs_mode is not None:
            return False

        if not self.allow_cuda_graphs:
            self.cuda_graphs_mode = None
        else:
            if self.max_symbols is None:
                logging.warning("Max symbols per step is None, which is not allowed with Cuda graphs. Setting to `10`")
                self.max_symbols = 10
            try:
                check_cuda_python_cuda_graphs_conditional_nodes_supported()
                self.cuda_graphs_mode = self.CudaGraphsMode.FULL_GRAPH
            except (ImportError, ModuleNotFoundError, EnvironmentError) as e:
                logging.warning(
                    "No conditional node support for Cuda.\n"
                    "Cuda graphs with while loops are disabled, decoding speed will be slower\n"
                    f"Reason: {e}"
                )
                self.cuda_graphs_mode = self.CudaGraphsMode.NO_WHILE_LOOPS
        self.reset_cuda_graphs_state()
        return self.cuda_graphs_mode is not None

    def disable_cuda_graphs(self) -> bool:
        """Disable CUDA graphs and release captured graph state."""
        if self.cuda_graphs_mode is None:
            return False
        self.cuda_graphs_mode = None
        self.reset_cuda_graphs_state()
        return True

    def reset_cuda_graphs_state(self):
        """Release preallocated CUDA graph state and compiled graphs."""
        self.state = None
        self.full_graph = None
        self.full_graph_mempool = None
        self.separate_graphs = None

    def _attach_argmax_duration_to_token_topk(
        self,
        log_probs_top_k: torch.Tensor,
        labels_top_k: torch.Tensor,
        duration_log_probs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Attach per-hypothesis argmax duration score and index to token top-k candidates."""
        duration_log_probs_max = duration_log_probs.max(dim=-1).values
        log_probs_top_k = log_probs_top_k + duration_log_probs_max.unsqueeze(-1)
        durations_top_k = duration_log_probs.argmax(dim=-1, keepdim=True).expand_as(log_probs_top_k).clone()
        return log_probs_top_k, labels_top_k, durations_top_k

    def _topk_fusion_tokens(
        self,
        fusion_scores_list: list[torch.Tensor],
        log_probs: torch.Tensor,
        fusion_scores_alpha_sum: Union[float, torch.Tensor],
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute token top-k log probabilities and labels after applying fusion model scores."""
        fusion_scores_sum = sum(fusion_scores_list)

        match self.pruning_mode, self.blank_lm_score_mode:
            case PruningMode.LATE, BlankLMScoreMode.NO_SCORE:
                log_probs[..., :-1] += fusion_scores_sum
                log_probs_top_k, labels_top_k = torch.topk(
                    log_probs, self.beam_size, dim=-1, largest=True, sorted=True
                )

            case PruningMode.LATE, BlankLMScoreMode.LM_WEIGHTED_FULL:
                blank_logprob = log_probs[..., -1]
                # 1e-2 avoids numerical instability in bf16.
                non_blank_logprob = torch.log1p(-torch.clamp(torch.exp(blank_logprob), max=1.0 - eps))
                log_probs[..., :-1] += (
                    non_blank_logprob.unsqueeze(-1)
                    * (
                        fusion_scores_alpha_sum.unsqueeze(-1)
                        if isinstance(fusion_scores_alpha_sum, torch.Tensor)
                        else fusion_scores_alpha_sum
                    )
                    + fusion_scores_sum
                )
                log_probs[..., -1] = log_probs[..., -1] * (1 + fusion_scores_alpha_sum)
                log_probs_top_k, labels_top_k = torch.topk(
                    log_probs, self.beam_size, dim=-1, largest=True, sorted=True
                )

            case PruningMode.EARLY, BlankLMScoreMode.NO_SCORE:
                log_probs_top_k, labels_top_k = torch.topk(
                    log_probs, self.beam_size, dim=-1, largest=True, sorted=True
                )
                masked_labels = torch.where(labels_top_k == self._blank_index, 0, labels_top_k)
                log_probs_top_k = torch.where(
                    labels_top_k == self._blank_index,
                    log_probs_top_k,
                    log_probs_top_k + torch.gather(fusion_scores_sum, dim=-1, index=masked_labels),
                )

            case PruningMode.EARLY, BlankLMScoreMode.LM_WEIGHTED_FULL:
                log_probs_top_k, labels_top_k = torch.topk(
                    log_probs, self.beam_size, dim=-1, largest=True, sorted=True
                )
                blank_logprob = log_probs[..., -1]
                non_blank_logprob = torch.log1p(-torch.clamp(torch.exp(blank_logprob), max=1.0 - eps))
                masked_labels = torch.where(labels_top_k == self._blank_index, 0, labels_top_k)
                log_probs_top_k = torch.where(
                    labels_top_k == self._blank_index,
                    log_probs_top_k * (1 + fusion_scores_alpha_sum),
                    log_probs_top_k
                    + non_blank_logprob.unsqueeze(-1)
                    * (
                        fusion_scores_alpha_sum.unsqueeze(-1)
                        if isinstance(fusion_scores_alpha_sum, torch.Tensor)
                        else fusion_scores_alpha_sum
                    )
                    + torch.gather(fusion_scores_sum, dim=-1, index=masked_labels),
                )

            case _:
                raise NotImplementedError(
                    f"Unsupported pruning mode {self.pruning_mode} or blank LM score mode {self.blank_lm_score_mode}"
                )

        return log_probs_top_k, labels_top_k

    def modified_alsd_torch(
        self,
        encoder_output: torch.Tensor,
        encoder_output_length: torch.Tensor,
        prev_batched_state: Optional[BatchedBeamState] = None,
        multi_biasing_ids: Optional[torch.Tensor] = None,
    ) -> tuple[BatchedBeamHyps, BatchedBeamState]:
        """Pure PyTorch implementation of batched ALSD beam decoding."""
        batch_size, max_time, _ = encoder_output.shape
        device = encoder_output.device
        num_durations = self._num_durations
        is_tdt = num_durations > 0

        if torch.is_autocast_enabled():
            encoder_output = encoder_output.to(torch.get_autocast_gpu_dtype())

        encoder_output_projected = self.joint.project_encoder(encoder_output)
        float_dtype = encoder_output_projected.dtype

        batched_hyps = BatchedBeamHyps(
            batch_size=batch_size,
            beam_size=self.beam_size,
            blank_index=self._blank_index,
            init_length=max_time * (self.max_symbols + 1) if self.max_symbols is not None else max_time,
            device=device,
            float_dtype=float_dtype,
            model_type='tdt' if is_tdt else 'rnnt',
            with_step_confidence=self.preserve_step_confidence,
        )
        batch_beam_indices = (
            torch.arange(batch_size, dtype=torch.long, device=device)[:, None]
            .expand(batch_size, self.beam_size)
            .clone()
        )
        batch_beam_beam_indices = (
            torch.arange(self.beam_size, dtype=torch.long, device=device)[None, :, None]
            .expand(batch_size, -1, self.beam_size)
            .clone()
        )

        if prev_batched_state is not None and prev_batched_state.scores is not None:
            seed_batched_hyps_from_state(batched_hyps, prev_batched_state)

        if is_tdt:
            if prev_batched_state is not None and prev_batched_state.time_jumps is not None:
                time_indices = prev_batched_state.time_jumps.clone()
                batched_hyps.next_timestamp.copy_(time_indices)
            else:
                time_indices = torch.zeros_like(batch_beam_indices)
            last_timesteps = (encoder_output_length - 1)[:, None].expand_as(batch_beam_indices)
            safe_time_indices = torch.minimum(time_indices, last_timesteps)
            active_mask = time_indices <= last_timesteps
        else:
            time_indices = torch.zeros_like(batch_beam_indices)
            safe_time_indices = torch.zeros_like(time_indices)
            # Some rows in mixed batches may have `encoder_output_length == 0`.
            last_timesteps = torch.clamp_min(encoder_output_length - 1, 0)[:, None].expand_as(batch_beam_indices)
            active_mask = (encoder_output_length > 0)[:, None].expand_as(batch_beam_indices) & (
                time_indices <= last_timesteps
            )

        if self.per_stream_biasing_enabled:
            if multi_biasing_ids is None:
                multi_biasing_ids = torch.full([batch_size], fill_value=-1, dtype=torch.long, device=device)
            multi_biasing_ids = multi_biasing_ids.unsqueeze(1).expand(-1, self.beam_size)

        if self.has_fusion_models:
            for fusion_model in self._all_fusion_models():
                fusion_model.to(device)

            if prev_batched_state is None or not prev_batched_state.fusion_states_list:
                init_fusion_states = [
                    fm.get_init_states(batch_size=batch_size * self.beam_size, bos=True)
                    for fm in self._all_fusion_models()
                ]
            else:
                init_fusion_states = [s.reshape(-1).clone() for s in prev_batched_state.fusion_states_list]

            fusion_scores_list, fusion_states_candidates_list = self._advance_all_fusion_models(
                init_fusion_states, float_dtype, multi_biasing_ids
            )
            fusion_states_list = [
                init_fusion_states[i].view(batch_size, self.beam_size) for i in range(len(init_fusion_states))
            ]
        else:
            fusion_states_list = None
            fusion_states_candidates_list = None
            fusion_scores_list = None

        if prev_batched_state is None:
            last_labels_wb = torch.full(
                [batch_size, self.beam_size], fill_value=self._SOS, device=device, dtype=torch.long
            )
            decoder_state = self.decoder.initialize_state(
                torch.empty([batch_size * self.beam_size], dtype=float_dtype, device=device)
            )
            decoder_output, state, *_ = self.decoder.predict(
                last_labels_wb.view(-1, 1), None, add_sos=False, batch_size=batch_size * self.beam_size
            )
            decoder_output = self.joint.project_prednet(decoder_output)
            self.decoder.batch_replace_states_all(state, dst_states=decoder_state)
        else:
            decoder_output = prev_batched_state.predictor_outputs
            decoder_state = prev_batched_state.predictor_states

        while active_mask.any():
            logits = (
                self.joint.joint_after_projection(
                    encoder_output_projected[batch_beam_indices.view(-1), safe_time_indices.view(-1)].unsqueeze(1),
                    decoder_output,
                )
                .squeeze(1)
                .squeeze(1)
            )

            if is_tdt:
                log_probs = F.log_softmax(logits[..., :-num_durations], dim=-1, dtype=float_dtype).view(
                    batch_size, self.beam_size, -1
                )
                duration_log_probs = F.log_softmax(logits[..., -num_durations:], dim=-1, dtype=float_dtype).view(
                    batch_size, self.beam_size, -1
                )
                if self.has_fusion_models:
                    log_probs_top_k, labels_top_k, durations_top_k = self.topk_fusion_model(
                        fusion_scores_list,
                        log_probs,
                        duration_log_probs,
                        multi_biasing_ids=multi_biasing_ids,
                    )
                else:
                    log_probs_top_k, labels_top_k = torch.topk(
                        log_probs, self.beam_size, dim=-1, largest=True, sorted=True
                    )
                    log_probs_top_k, labels_top_k, durations_top_k = self._attach_argmax_duration_to_token_topk(
                        log_probs_top_k, labels_top_k, duration_log_probs
                    )
                durations_top_k = torch.where(
                    torch.logical_and(labels_top_k == self._blank_index, durations_top_k == 0), 1, durations_top_k
                )
                log_probs_blank = log_probs[..., -1] + duration_log_probs.max(dim=-1).values
            else:
                log_probs = F.log_softmax(logits, dim=-1, dtype=float_dtype).view(batch_size, self.beam_size, -1)
                if self.has_fusion_models:
                    log_probs_top_k, labels_top_k = self.topk_fusion_model(
                        fusion_scores_list,
                        log_probs,
                        multi_biasing_ids=multi_biasing_ids,
                    )
                else:
                    log_probs_top_k, labels_top_k = torch.topk(
                        log_probs, self.beam_size, dim=-1, largest=True, sorted=True
                    )
                durations_top_k = None
                log_probs_blank = log_probs[..., self._blank_index]

            hyps_scores = batched_hyps.scores
            hyps_candidates_prob = hyps_scores.unsqueeze(-1) + log_probs_top_k
            hyps_candidates_prob_forced_blank = hyps_scores + log_probs_blank

            # Preserve completed hypotheses at slot 0 with unchanged score and sentinel label.
            hyps_candidates_prob = torch.where(active_mask.unsqueeze(-1), hyps_candidates_prob, INACTIVE_SCORE)
            hyps_candidates_prob[..., 0] = torch.where(active_mask, hyps_candidates_prob[..., 0], hyps_scores)
            labels_top_k = torch.where(active_mask.unsqueeze(-1), labels_top_k, NON_EXISTENT_LABEL_VALUE)

            if self.max_symbols is not None:
                force_blank = (batched_hyps.last_timestamp_lasts >= self.max_symbols) & active_mask
            else:
                force_blank = torch.full_like(active_mask, fill_value=False)
            hyps_candidates_prob = torch.where(force_blank.unsqueeze(-1), INACTIVE_SCORE, hyps_candidates_prob)
            hyps_candidates_prob[..., 0] = torch.where(
                force_blank, hyps_candidates_prob_forced_blank, hyps_candidates_prob[..., 0]
            )
            labels_top_k = torch.where(force_blank.unsqueeze(-1), self._blank_index, labels_top_k)
            if is_tdt:
                durations_top_k = torch.where(
                    torch.logical_and(force_blank.unsqueeze(-1), durations_top_k == 0), 1, durations_top_k
                )

            next_hyps_prob, hyps_candidates_indices = torch.topk(
                hyps_candidates_prob.view(batch_size, -1), k=self.beam_size, largest=True, sorted=True
            )
            hyps_indices = torch.gather(
                batch_beam_beam_indices.reshape(batch_size, -1), dim=-1, index=hyps_candidates_indices
            )
            next_labels = torch.gather(labels_top_k.reshape(batch_size, -1), dim=-1, index=hyps_candidates_indices)
            next_label_durations = (
                torch.gather(durations_top_k.reshape(batch_size, -1), dim=-1, index=hyps_candidates_indices)
                if is_tdt
                else None
            )

            next_step_confidence = None
            if self.preserve_step_confidence:
                step_confidence = self._get_step_confidence(log_probs)
                next_step_confidence = torch.gather(step_confidence, dim=-1, index=hyps_indices)

            if self.max_symbols is None:
                batched_hyps.add_results_(
                    hyps_indices,
                    next_labels,
                    next_hyps_prob,
                    next_label_durations=next_label_durations,
                    next_step_confidence=next_step_confidence,
                )
            else:
                batched_hyps.add_results_no_checks_(
                    hyps_indices,
                    next_labels,
                    next_hyps_prob,
                    next_label_durations=next_label_durations,
                    next_step_confidence=next_step_confidence,
                )

            batched_hyps.recombine_hyps_()

            last_labels_wb = torch.where(next_labels >= 0, next_labels, self._blank_index)
            preserve_state = last_labels_wb == self._blank_index

            prev_decoder_output = torch.gather(
                decoder_output.view(batch_size, self.beam_size, 1, -1),
                dim=1,
                index=hyps_indices[:, :, None, None].expand(batch_size, self.beam_size, 1, decoder_output.shape[-1]),
            ).view(batch_size * self.beam_size, 1, -1)
            prev_decoder_state = self.decoder.batch_aggregate_states_beam(
                decoder_state, batch_size, self.beam_size, hyps_indices
            )

            decoder_output, decoder_state, *_ = self.decoder.predict(
                last_labels_wb.view(-1).unsqueeze(1),
                prev_decoder_state,
                add_sos=False,
                batch_size=batch_size * self.beam_size,
            )
            decoder_output = self.joint.project_prednet(decoder_output)

            decoder_output = torch.where(preserve_state.view(-1)[:, None, None], prev_decoder_output, decoder_output)
            self.decoder.batch_replace_states_mask(
                src_states=prev_decoder_state, dst_states=decoder_state, mask=preserve_state.view(-1)
            )

            if self.has_fusion_models:
                last_labels_wb_blank_replaced = torch.where(preserve_state, 0, last_labels_wb)
                for fusion_model_idx in range(len(fusion_states_list)):
                    fusion_states_candidates_list[fusion_model_idx] = torch.gather(
                        fusion_states_candidates_list[fusion_model_idx],
                        dim=1,
                        index=hyps_indices[:, :, None].expand(
                            batch_size, self.beam_size, fusion_states_candidates_list[fusion_model_idx].shape[-1]
                        ),
                    )
                    fusion_states_prev = torch.gather(fusion_states_list[fusion_model_idx], dim=1, index=hyps_indices)
                    fusion_states_list[fusion_model_idx] = torch.where(
                        preserve_state,
                        fusion_states_prev,
                        torch.gather(
                            fusion_states_candidates_list[fusion_model_idx],
                            dim=-1,
                            index=last_labels_wb_blank_replaced.unsqueeze(-1),
                        ).squeeze(-1),
                    )
                fusion_scores_list, fusion_states_candidates_list = self._advance_all_fusion_models(
                    [s.reshape(-1) for s in fusion_states_list], float_dtype, multi_biasing_ids
                )

            if is_tdt:
                # Zero durations for inactive beams so their time_indices stay frozen for time_jumps.
                next_label_durations_eff = torch.where(next_labels >= 0, next_label_durations, 0)
                time_indices = torch.gather(time_indices, dim=-1, index=hyps_indices) + next_label_durations_eff
                torch.minimum(time_indices, last_timesteps, out=safe_time_indices)
                torch.less_equal(time_indices, last_timesteps, out=active_mask)
            else:
                time_indices = torch.gather(time_indices, dim=-1, index=hyps_indices) + (
                    next_labels == self._blank_index
                )
                torch.minimum(time_indices, last_timesteps, out=safe_time_indices)
                active_mask = time_indices <= last_timesteps

        last_labels = batched_hyps.get_last_labels(pad_id=self._SOS)
        time_jumps = torch.clamp(time_indices - encoder_output_length.unsqueeze(-1), min=0) if is_tdt else None
        batched_hyps.next_timestamp.fill_(0)

        if prev_batched_state is not None:
            batched_hyps.timestamps += prev_batched_state.decoded_lengths.unsqueeze(1).unsqueeze(2)

        decoding_state = BatchedBeamState(
            predictor_states=decoder_state,
            predictor_outputs=decoder_output,
            labels=(
                torch.where(last_labels == self._SOS, prev_batched_state.labels, last_labels)
                if prev_batched_state is not None
                else last_labels
            ),
            decoded_lengths=(
                encoder_output_length.clone()
                if prev_batched_state is None
                else encoder_output_length + prev_batched_state.decoded_lengths
            ),
            fusion_states_list=(
                [s.clone() for s in fusion_states_list]
                if self.has_fusion_models and fusion_states_list is not None
                else None
            ),
            time_jumps=time_jumps,
            **batched_hyps.export_cross_chunk_state(),
        )
        return batched_hyps, decoding_state

    def modified_alsd_cuda_graphs(
        self,
        encoder_output: torch.Tensor,
        encoder_output_length: torch.Tensor,
        prev_batched_state: Optional[BatchedBeamState] = None,
        multi_biasing_ids: Optional[torch.Tensor] = None,
    ) -> tuple[BatchedBeamHyps, BatchedBeamState]:
        """CUDA graphs implementation of batched ALSD beam decoding."""
        assert self.cuda_graphs_mode is not None

        encoder_output = self.joint.project_encoder(encoder_output)
        current_batch_size = encoder_output.shape[0]
        current_max_time = encoder_output.shape[1]

        if torch.is_autocast_enabled():
            encoder_output = encoder_output.to(torch.get_autocast_gpu_dtype())

        if self.state is None or self.state.need_reinit(encoder_output):
            self._graph_reinitialize(encoder_output, encoder_output_length)

        # Copy biasing model IDs before per-chunk init because continuations refresh fusion scores.
        if self.per_stream_biasing_enabled:
            if multi_biasing_ids is None:
                multi_biasing_ids = torch.full(
                    [current_batch_size], fill_value=-1, dtype=torch.long, device=encoder_output.device
                )
            self.state.multi_biasing_ids[:current_batch_size, :].copy_(
                multi_biasing_ids[:current_batch_size].unsqueeze(1).expand(-1, self.beam_size)
            )
            self.state.multi_biasing_ids[current_batch_size:, :].fill_(-1)

        self._init_decoding_state(prev_batched_state, current_batch_size)

        self.state.encoder_output_length.fill_(0)
        self.state.encoder_output_projected[:current_batch_size, :current_max_time, ...].copy_(encoder_output)
        self.state.encoder_output_length[:current_batch_size].copy_(encoder_output_length.unsqueeze(-1))

        if self.cuda_graphs_mode is self.CudaGraphsMode.FULL_GRAPH:
            self.full_graph.replay()
        elif self.cuda_graphs_mode is self.CudaGraphsMode.NO_WHILE_LOOPS:
            self.separate_graphs.before_loop.replay()
            while self.state.active_mask_any.item():
                self.separate_graphs.loop_body.replay()
                self.separate_graphs.loop_update_decoder.replay()
        elif self.cuda_graphs_mode is self.CudaGraphsMode.NO_GRAPHS:
            self._before_loop()
            while self.state.active_mask_any.item():
                self._loop_body()
                self._loop_update_decoder()
        else:
            raise NotImplementedError(f"Unknown graph mode: {self.cuda_graphs_mode}")

        if self._num_durations:
            # Clone chunk-local hypotheses before `_create_decoding_state` resets `next_timestamp`.
            chunk_hyps = self.state.batched_hyps.clone(batch_size=current_batch_size)
            decoding_state = self._create_decoding_state(encoder_output_length, prev_batched_state)
            return chunk_hyps, decoding_state

        if prev_batched_state is not None:
            self.state.batched_hyps.timestamps[:current_batch_size] += (
                prev_batched_state.decoded_lengths[:current_batch_size].unsqueeze(-1).unsqueeze(-1)
            )
        decoding_state = self._create_decoding_state(encoder_output_length, prev_batched_state)
        return self.state.batched_hyps.clone(batch_size=current_batch_size), decoding_state

    def __call__(
        self,
        x: torch.Tensor,
        out_len: torch.Tensor,
        prev_batched_state: Optional[BatchedBeamState] = None,
        multi_biasing_ids: Optional[torch.Tensor] = None,
    ) -> tuple[BatchedBeamHyps, BatchedBeamState]:
        if self.cuda_graphs_mode is not None and x.device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", enabled=False):
                return self.modified_alsd_cuda_graphs(
                    encoder_output=x,
                    encoder_output_length=out_len,
                    prev_batched_state=prev_batched_state,
                    multi_biasing_ids=multi_biasing_ids,
                )

        return self.modified_alsd_torch(
            encoder_output=x,
            encoder_output_length=out_len,
            prev_batched_state=prev_batched_state,
            multi_biasing_ids=multi_biasing_ids,
        )

    @classmethod
    def _create_loop_body_kernel(cls):
        """Create NVRTC conditional kernel for the main decoding while loop (`active_mask_any`)."""
        kernel_string = r"""\
        typedef __device_builtin__ unsigned long long cudaGraphConditionalHandle;

        extern "C" __device__ __cudart_builtin__ void cudaGraphSetConditional(cudaGraphConditionalHandle handle, unsigned int value);

        extern "C" __global__
        void loop_conditional(cudaGraphConditionalHandle handle, const bool *active_mask_any)
        {
         cudaGraphSetConditional(handle, *active_mask_any);
        }
        """
        return run_nvrtc(kernel_string, b"loop_conditional", cls.CUDA_PROGRAM_NAME)

    def _graph_reinitialize(
        self,
        encoder_output_projected: torch.Tensor,
        encoder_output_length: torch.Tensor,
    ):
        batch_size, max_time, encoder_dim = encoder_output_projected.shape

        self.state = MALSDState(
            batch_size=batch_size,
            beam_size=self.beam_size,
            max_time=max(max_time, self.INITIAL_MAX_TIME),
            encoder_dim=encoder_dim,
            max_symbols=self.max_symbols,
            device=encoder_output_projected.device,
            float_dtype=encoder_output_projected.dtype,
            blank_index=self._blank_index,
            with_step_confidence=self.preserve_step_confidence,
            durations=self.durations,
        )

        self.state.decoder_state = self.decoder.initialize_state(
            torch.empty(
                [batch_size * self.beam_size],
                dtype=encoder_output_projected.dtype,
                device=encoder_output_projected.device,
            )
        )
        self.state.prev_decoder_state = self.decoder.initialize_state(
            torch.empty(
                [batch_size * self.beam_size],
                dtype=encoder_output_projected.dtype,
                device=encoder_output_projected.device,
            )
        )

        init_decoder_output, self.state.init_decoder_state, *_ = self.decoder.predict(
            self.state.last_labels_wb.view(-1, 1), None, add_sos=False, batch_size=batch_size * self.beam_size
        )
        self.state.init_decoder_output = self.joint.project_prednet(init_decoder_output).to(
            dtype=self.state.float_dtype
        )

        self.decoder.batch_replace_states_all(self.state.init_decoder_state, dst_states=self.state.decoder_state)
        self.state.decoder_output = self.state.init_decoder_output.clone()

        self.decoder.batch_replace_states_all(self.state.init_decoder_state, dst_states=self.state.prev_decoder_state)
        self.state.prev_decoder_output = self.state.init_decoder_output.clone()

        device = encoder_output_projected.device
        if self.per_stream_biasing_enabled:
            self.state.multi_biasing_ids = torch.full(
                [self.state.batch_size, self.beam_size], fill_value=-1, dtype=torch.long, device=device
            )

        if self.has_fusion_models:
            self.state.init_fusion_states_list = []
            for fusion_model in self._all_fusion_models():
                fusion_model.to(device)
                self.state.init_fusion_states_list.append(
                    fusion_model.get_init_states(batch_size=self.state.batch_size * self.beam_size, bos=True).view(
                        self.state.batch_size, self.beam_size
                    )
                )
            self.state.init_fusion_scores_list, self.state.init_fusion_states_candidates_list = (
                self._advance_all_fusion_models(
                    [s.view(-1) for s in self.state.init_fusion_states_list],
                    self.state.float_dtype,
                    self.state.multi_biasing_ids,
                )
            )

            self.state.fusion_states_list = [s.clone() for s in self.state.init_fusion_states_list]
            self.state.fusion_states_candidates_list = [
                s.clone() for s in self.state.init_fusion_states_candidates_list
            ]
            self.state.fusion_scores_list = [s.clone() for s in self.state.init_fusion_scores_list]
            self.state.fusion_states_prev_list = [s.clone() for s in self.state.init_fusion_states_list]

        if self.cuda_graphs_mode is not self.CudaGraphsMode.NO_GRAPHS:
            self._warmup_for_cuda_graphs()

        if self.cuda_graphs_mode is self.CudaGraphsMode.FULL_GRAPH:
            try:
                self._full_graph_compile()
            except NeMoCUDAPythonException as e:
                if not self.cuda_graphs_allow_fallback:
                    raise RuntimeError("Full CUDA graph decoding failed. Mode is forced, raising exception") from e
                logging.warning(
                    f"Full CUDA graph compilation failed: {e}. "
                    "Falling back to native PyTorch CUDA graphs. Decoding will be slower."
                )
                self.cuda_graphs_mode = self.CudaGraphsMode.NO_WHILE_LOOPS
                self._partial_graphs_compile()
        elif self.cuda_graphs_mode is self.CudaGraphsMode.NO_WHILE_LOOPS:
            self._partial_graphs_compile()
        elif self.cuda_graphs_mode is self.CudaGraphsMode.NO_GRAPHS:
            pass
        else:
            raise NotImplementedError

    def _warmup_for_cuda_graphs(self):
        """Warm up decoding kernels before CUDA graph capture."""
        is_ddp = torch.distributed.is_available() and torch.distributed.is_initialized()
        # 11 warmup steps required in DDP mode: https://pytorch.org/docs/stable/notes/cuda.html#usage-with-distributeddataparallel
        num_runs = 11 if is_ddp else 3
        self.state.encoder_output_projected.fill_(0.0)
        self.state.encoder_output_length.fill_(1)
        s = torch.cuda.Stream(self.state.device)
        s.wait_stream(torch.cuda.current_stream(device=self.state.device))
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(num_runs):
                self._before_loop()
                self._loop_body()
                self._loop_update_decoder()
        torch.cuda.current_stream(device=self.state.device).wait_stream(s)
        self.state.encoder_output_length.fill_(0)

    def _partial_graphs_compile(self):
        """Capture decoding stages into separate CUDA graphs."""
        stream_for_graph = torch.cuda.Stream(self.state.device)
        stream_for_graph.wait_stream(torch.cuda.default_stream(self.state.device))
        self.separate_graphs = SeparateGraphsMALSD()
        for graph, step_fn in (
            (self.separate_graphs.before_loop, self._before_loop),
            (self.separate_graphs.loop_body, self._loop_body),
            (self.separate_graphs.loop_update_decoder, self._loop_update_decoder),
        ):
            with (
                torch.cuda.stream(stream_for_graph),
                torch.inference_mode(),
                torch.cuda.graph(graph, stream=stream_for_graph, capture_error_mode="thread_local"),
            ):
                step_fn()

    @cuda_python_required
    def _full_graph_compile(self):
        """Capture `_before_loop` and the conditional while loop into a single CUDA graph."""
        stream_for_graph = torch.cuda.Stream(self.state.device)
        stream_for_graph.wait_stream(torch.cuda.default_stream(self.state.device))
        self.full_graph = torch.cuda.CUDAGraph()
        self.full_graph_mempool = create_conditional_node_mempool(self.state.device)

        with (
            torch.cuda.stream(stream_for_graph),
            torch.inference_mode(),
            torch.cuda.graph(self.full_graph, stream=stream_for_graph, capture_error_mode="thread_local"),
            use_conditional_node_mempool(self.full_graph_mempool, self.state.device),
        ):
            self._before_loop()

            cond_kernel = self._create_loop_body_kernel()

            # cudaStreamGetCaptureInfo returns 5 or 6 elements depending on cuda-python version.
            capture_status, _, graph, *_ = cu_call(
                cudart.cudaStreamGetCaptureInfo(torch.cuda.current_stream(device=self.state.device).cuda_stream)
            )
            assert capture_status == cudart.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive

            (loop_conditional_handle,) = cu_call(cudart.cudaGraphConditionalHandleCreate(graph, 0, 0))
            active_mask_any_ptr = np.array([self.state.active_mask_any.data_ptr()], dtype=np.uint64)
            loop_args = np.array(
                [loop_conditional_handle.getPtr(), active_mask_any_ptr.ctypes.data],
                dtype=np.uint64,
            )
            with with_conditional_node(cond_kernel, loop_args, loop_conditional_handle, device=self.state.device):
                self._loop_body()
                self._loop_update_decoder()

    def _before_loop(self):
        """Zero scratch buffers and compute initial time indices and active mask inside the graph."""
        self.state.next_scores.fill_(0.0)
        self.state.next_labels.fill_(0.0)
        self.state.next_idx.fill_(0.0)

        if self._num_durations:
            torch.sub(self.state.encoder_output_length, 1, out=self.state.last_timesteps)
            self.state.time_indices.copy_(self.state.batched_hyps.next_timestamp)
            torch.minimum(self.state.time_indices, self.state.last_timesteps, out=self.state.safe_time_indices)
            torch.greater(self.state.encoder_output_length, 0, out=self.state.active_mask)
            torch.logical_and(
                self.state.active_mask,
                torch.less_equal(self.state.time_indices, self.state.last_timesteps),
                out=self.state.active_mask,
            )
        else:
            self.state.time_indices.fill_(0)
            self.state.safe_time_indices.fill_(0)
            torch.sub(self.state.encoder_output_length, 1, out=self.state.last_timesteps)
            torch.clamp_min_(self.state.last_timesteps, 0)
            torch.greater(self.state.encoder_output_length, 0, out=self.state.active_mask)

        torch.any(self.state.active_mask, out=self.state.active_mask_any)

        self.state.prev_decoder_output.fill_(0)
        self.state.prev_decoder_state[0].fill_(0)
        self.state.prev_decoder_state[1].fill_(0)

    def _loop_body(self):
        """Perform one joint-evaluation, pruning, storage, and recombination iteration."""
        num_durations = self._num_durations
        is_tdt = num_durations > 0

        logits = (
            self.joint.joint_after_projection(
                self.state.encoder_output_projected[
                    self.state.batch_indices.view(-1), self.state.safe_time_indices.view(-1)
                ].unsqueeze(1),
                self.state.decoder_output,
            )
            .squeeze(1)
            .squeeze(1)
        )

        if is_tdt:
            log_probs = F.log_softmax(logits[..., :-num_durations], dim=-1, dtype=self.state.float_dtype).view(
                self.state.batch_size, self.state.beam_size, -1
            )
            duration_log_probs = F.log_softmax(
                logits[..., -num_durations:], dim=-1, dtype=self.state.float_dtype
            ).view(self.state.batch_size, self.state.beam_size, -1)
            if self.has_fusion_models:
                log_probs_top_k, labels_top_k, durations_top_k = self.topk_fusion_model(
                    self.state.fusion_scores_list,
                    log_probs,
                    duration_log_probs,
                    multi_biasing_ids=self.state.multi_biasing_ids,
                )
            else:
                log_probs_top_k, labels_top_k = torch.topk(
                    log_probs, self.beam_size, dim=-1, largest=True, sorted=True
                )
                log_probs_top_k, labels_top_k, durations_top_k = self._attach_argmax_duration_to_token_topk(
                    log_probs_top_k, labels_top_k, duration_log_probs
                )
            torch.where(
                torch.logical_and(labels_top_k == self._blank_index, durations_top_k == 0),
                self.state.ONE_TENSOR,
                durations_top_k,
                out=durations_top_k,
            )
            log_probs_blank = log_probs[..., -1] + duration_log_probs.max(dim=-1).values
        else:
            log_probs = F.log_softmax(logits, dim=-1, dtype=self.state.float_dtype).view(
                self.state.batch_size, self.beam_size, -1
            )
            if self.has_fusion_models:
                log_probs_top_k, labels_top_k = self.topk_fusion_model(
                    self.state.fusion_scores_list,
                    log_probs,
                    multi_biasing_ids=self.state.multi_biasing_ids,
                )
            else:
                log_probs_top_k, labels_top_k = torch.topk(
                    log_probs, self.beam_size, dim=-1, largest=True, sorted=True
                )
            durations_top_k = None
            log_probs_blank = log_probs[..., self._blank_index]

        hyps_scores = self.state.batched_hyps.scores
        hyps_candidates_prob = hyps_scores.unsqueeze(-1) + log_probs_top_k
        hyps_candidates_prob_forced_blank = hyps_scores + log_probs_blank

        torch.where(
            self.state.active_mask.unsqueeze(-1),
            hyps_candidates_prob,
            self.state.INACTIVE_SCORE,
            out=hyps_candidates_prob,
        )
        torch.where(
            self.state.active_mask, hyps_candidates_prob[..., 0], hyps_scores, out=hyps_candidates_prob[..., 0]
        )
        torch.where(
            self.state.active_mask.unsqueeze(-1), labels_top_k, self.state.NON_EXISTENT_LABEL, out=labels_top_k
        )

        if self.max_symbols is not None:
            force_blank = (self.state.batched_hyps.last_timestamp_lasts >= self.max_symbols) & self.state.active_mask
        else:
            force_blank = torch.full_like(self.state.active_mask, fill_value=False)
        torch.where(
            force_blank.unsqueeze(-1), self.state.INACTIVE_SCORE, hyps_candidates_prob, out=hyps_candidates_prob
        )
        torch.where(
            force_blank,
            hyps_candidates_prob_forced_blank,
            hyps_candidates_prob[..., 0],
            out=hyps_candidates_prob[..., 0],
        )
        torch.where(force_blank.unsqueeze(-1), self.state.BLANK_TENSOR, labels_top_k, out=labels_top_k)
        if is_tdt:
            torch.where(
                torch.logical_and(force_blank.unsqueeze(-1), durations_top_k == 0),
                self.state.ONE_TENSOR,
                durations_top_k,
                out=durations_top_k,
            )

        next_hyps_prob, hyps_candidates_indices = torch.topk(
            hyps_candidates_prob.view(self.state.batch_size, -1), k=self.beam_size, largest=True, sorted=True
        )
        torch.gather(
            self.state.beam_indices.reshape(self.state.batch_size, -1),
            dim=-1,
            index=hyps_candidates_indices,
            out=self.state.next_idx,
        )
        torch.gather(
            labels_top_k.reshape(self.state.batch_size, -1),
            dim=-1,
            index=hyps_candidates_indices,
            out=self.state.next_labels,
        )
        if is_tdt:
            torch.gather(
                durations_top_k.reshape(self.state.batch_size, -1),
                dim=-1,
                index=hyps_candidates_indices,
                out=self.state.next_label_durations,
            )
        self.state.next_scores.copy_(next_hyps_prob)

        next_step_confidence = None
        if self.preserve_step_confidence:
            step_confidence = self._get_step_confidence(log_probs)
            next_step_confidence = torch.gather(step_confidence, dim=-1, index=self.state.next_idx)

        if self.max_symbols is None:
            self.state.batched_hyps.add_results_(
                self.state.next_idx,
                self.state.next_labels,
                self.state.next_scores,
                next_label_durations=self.state.next_label_durations,
                next_step_confidence=next_step_confidence,
            )
        else:
            self.state.batched_hyps.add_results_no_checks_(
                self.state.next_idx,
                self.state.next_labels,
                self.state.next_scores,
                next_label_durations=self.state.next_label_durations,
                next_step_confidence=next_step_confidence,
            )

        self.state.batched_hyps.recombine_hyps_()

    def _loop_update_decoder(self):
        """Update predictor, fusion states, time indices, and active mask for the next iteration."""
        torch.where(
            self.state.next_labels >= 0, self.state.next_labels, self.state.BLANK_TENSOR, out=self.state.last_labels_wb
        )
        preserve_state = self.state.last_labels_wb == self._blank_index

        torch.gather(
            self.state.decoder_output.view(self.state.batch_size, self.beam_size, 1, -1),
            dim=1,
            index=self.state.next_idx[:, :, None, None].expand(
                self.state.batch_size, self.beam_size, 1, self.state.decoder_output.shape[-1]
            ),
            out=self.state.prev_decoder_output.view(self.state.batch_size, self.beam_size, 1, -1),
        )
        self.decoder.batch_aggregate_states_beam(
            self.state.decoder_state,
            self.state.batch_size,
            self.beam_size,
            self.state.next_idx,
            self.state.prev_decoder_state,
        )

        decoder_output, decoder_state, *_ = self.decoder.predict(
            self.state.last_labels_wb.view(-1, 1),
            self.state.prev_decoder_state,
            add_sos=False,
            batch_size=self.state.batch_size * self.beam_size,
        )

        torch.where(
            preserve_state.view(-1)[:, None, None],
            self.state.prev_decoder_output,
            self.joint.project_prednet(decoder_output),
            out=self.state.decoder_output,
        )
        self.decoder.batch_replace_states_mask(
            src_states=self.state.prev_decoder_state,
            dst_states=self.state.decoder_state,
            mask=preserve_state.view(-1),
            other_src_states=decoder_state,
        )

        if self.has_fusion_models:
            last_labels_wb_blank_replaced = torch.where(preserve_state, 0, self.state.last_labels_wb)
            for fusion_idx in range(len(self.state.fusion_states_list)):
                self.state.fusion_states_candidates_list[fusion_idx].copy_(
                    torch.gather(
                        self.state.fusion_states_candidates_list[fusion_idx],
                        dim=1,
                        index=self.state.next_idx[:, :, None].expand(
                            self.state.batch_size,
                            self.beam_size,
                            self.state.fusion_states_candidates_list[fusion_idx].shape[-1],
                        ),
                    )
                )
                torch.gather(
                    self.state.fusion_states_list[fusion_idx],
                    dim=1,
                    index=self.state.next_idx,
                    out=self.state.fusion_states_prev_list[fusion_idx],
                )
                torch.gather(
                    self.state.fusion_states_candidates_list[fusion_idx],
                    dim=-1,
                    index=last_labels_wb_blank_replaced.unsqueeze(-1),
                    out=self.state.fusion_states_list[fusion_idx].unsqueeze(-1),
                )
                torch.where(
                    preserve_state,
                    self.state.fusion_states_prev_list[fusion_idx],
                    self.state.fusion_states_list[fusion_idx],
                    out=self.state.fusion_states_list[fusion_idx],
                )
            scores_list, candidates_list = self._advance_all_fusion_models(
                [self.state.fusion_states_list[i].view(-1) for i in range(len(self.state.fusion_states_list))],
                self.state.float_dtype,
                self.state.multi_biasing_ids,
            )
            for fusion_idx in range(len(self.state.fusion_states_list)):
                self.state.fusion_states_candidates_list[fusion_idx].copy_(candidates_list[fusion_idx])
                self.state.fusion_scores_list[fusion_idx].copy_(scores_list[fusion_idx])

        self.state.time_indices.copy_(self.state.batched_hyps.next_timestamp)
        torch.minimum(self.state.time_indices, self.state.last_timesteps, out=self.state.safe_time_indices)
        torch.less_equal(self.state.time_indices, self.state.last_timesteps, out=self.state.active_mask)
        torch.any(self.state.active_mask, out=self.state.active_mask_any)

    def _init_decoding_state(self, prev_batched_state: Optional[BatchedBeamState], current_batch_size: int):
        """Seed per-chunk decoder, fusion, and hypothesis state before graph replay."""
        self.state.batched_hyps.clear_()

        if prev_batched_state is None:
            self.state.decoder_output.copy_(self.state.init_decoder_output)
            self.state.decoder_state[0].copy_(self.state.init_decoder_state[0])
            self.state.decoder_state[1].copy_(self.state.init_decoder_state[1])
            self.state.last_labels_wb.fill_(self._SOS)
            if self.has_fusion_models:
                for fusion_idx in range(len(self.state.fusion_states_list)):
                    self.state.fusion_states_list[fusion_idx].copy_(self.state.init_fusion_states_list[fusion_idx])
                    self.state.fusion_states_prev_list[fusion_idx].copy_(
                        self.state.init_fusion_states_list[fusion_idx]
                    )
                scores_list, candidates_list = self._advance_all_fusion_models(
                    [s.view(-1) for s in self.state.fusion_states_list],
                    self.state.float_dtype,
                    self.state.multi_biasing_ids,
                )
                for fusion_idx in range(len(self.state.fusion_states_list)):
                    self.state.fusion_states_candidates_list[fusion_idx].copy_(candidates_list[fusion_idx])
                    self.state.fusion_scores_list[fusion_idx].copy_(scores_list[fusion_idx])
            return

        if prev_batched_state.scores is not None:
            seed_batched_hyps_from_state(self.state.batched_hyps, prev_batched_state, batch_size=current_batch_size)

        if self._num_durations and prev_batched_state.time_jumps is not None:
            self.state.batched_hyps.next_timestamp[:current_batch_size].copy_(
                prev_batched_state.time_jumps[:current_batch_size]
            )

        if prev_batched_state.predictor_outputs is not None:
            self.state.decoder_output[: current_batch_size * self.beam_size].copy_(
                prev_batched_state.predictor_outputs.view(-1, 1, prev_batched_state.predictor_outputs.shape[-1])
            )

        if prev_batched_state.predictor_states is not None:
            for i, state_tensor in enumerate(prev_batched_state.predictor_states):
                if state_tensor is not None:
                    self.state.decoder_state[i][:, : current_batch_size * self.beam_size].copy_(
                        state_tensor[:, : current_batch_size * self.beam_size]
                    )

        self.state.last_labels_wb[:current_batch_size].copy_(prev_batched_state.labels[:current_batch_size])

        if prev_batched_state.fusion_states_list is not None and self.has_fusion_models:
            for fusion_idx, fusion_state in enumerate(prev_batched_state.fusion_states_list):
                if fusion_state is not None:
                    self.state.fusion_states_list[fusion_idx][:current_batch_size].copy_(
                        fusion_state[:current_batch_size]
                    )
            multi_ids = self.state.multi_biasing_ids if self.per_stream_biasing_enabled else None
            scores_list, candidates_list = self._advance_all_fusion_models(
                [s.view(-1) for s in self.state.fusion_states_list],
                self.state.float_dtype,
                multi_ids,
            )
            for fusion_idx in range(len(self.state.fusion_states_list)):
                self.state.fusion_states_candidates_list[fusion_idx].copy_(candidates_list[fusion_idx])
                self.state.fusion_scores_list[fusion_idx].copy_(scores_list[fusion_idx])
            for fusion_idx in range(len(self.state.fusion_states_list)):
                self.state.fusion_states_prev_list[fusion_idx][:current_batch_size].copy_(
                    self.state.fusion_states_list[fusion_idx][:current_batch_size]
                )

    def _create_decoding_state(
        self,
        encoder_output_length: torch.Tensor,
        prev_batched_state: Optional[BatchedBeamState],
    ) -> BatchedBeamState:
        """Create a `BatchedBeamState` snapshot for the next chunk."""
        current_batch_size = encoder_output_length.shape[0]
        last_labels = self.state.batched_hyps.get_last_labels(pad_id=self._SOS)[:current_batch_size]

        time_jumps = None
        if self._num_durations:
            time_jumps = torch.clamp(
                self.state.batched_hyps.next_timestamp[:current_batch_size] - encoder_output_length.unsqueeze(-1),
                min=0,
            ).clone()

        self.state.batched_hyps.next_timestamp.fill_(0)

        if prev_batched_state is None:
            decoded_lengths = encoder_output_length.clone()
        else:
            decoded_lengths = encoder_output_length + prev_batched_state.decoded_lengths[:current_batch_size]
            last_labels = torch.where(
                last_labels == self._SOS,
                prev_batched_state.labels[:current_batch_size],
                last_labels,
            )

        fusion_states_list = None
        if self.has_fusion_models and self.state.fusion_states_list is not None:
            fusion_states_list = [state[:current_batch_size].clone() for state in self.state.fusion_states_list]

        return BatchedBeamState(
            predictor_states=(
                self.state.decoder_state[0][:, : current_batch_size * self.beam_size].clone(),
                self.state.decoder_state[1][:, : current_batch_size * self.beam_size].clone(),
            ),
            predictor_outputs=self.state.decoder_output[: current_batch_size * self.beam_size].clone(),
            labels=last_labels,
            decoded_lengths=decoded_lengths,
            fusion_states_list=fusion_states_list,
            time_jumps=time_jumps,
            **self.state.batched_hyps.export_cross_chunk_state(batch_size=current_batch_size),
        )


class ModifiedALSDBatchedRNNTComputer(ModifiedALSDBatchedComputerBase):
    """Batched Alignment-Length Synchronous Decoding implementation for RNN-T models."""

    CUDA_PROGRAM_NAME = b"while_malsd_batch_conditional_rnnt.cu"

    def __init__(
        self,
        decoder,
        joint,
        blank_index: int,
        beam_size: int,
        max_symbols_per_step: Optional[int] = 10,
        preserve_alignments=False,
        fusion_models: Optional[List[NGramGPULanguageModel]] = None,
        fusion_models_alpha: Optional[List[float]] = None,
        blank_lm_score_mode: Optional[str | BlankLMScoreMode] = None,
        pruning_mode: Optional[str | PruningMode] = None,
        allow_cuda_graphs: bool = True,
        enable_per_stream_biasing: bool = False,
        preserve_step_confidence: bool = False,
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
        )

    def topk_fusion_model(
        self,
        fusion_scores_list,
        log_probs,
        eps=1e-2,
        multi_biasing_ids: Optional[torch.Tensor] = None,
    ):
        """Compute top-k log probabilities and labels after incorporating fusion model scores."""
        fusion_scores_alpha_sum = self._fusion_scores_alpha_sum(log_probs.shape[0], multi_biasing_ids)
        return self._topk_fusion_tokens(fusion_scores_list, log_probs, fusion_scores_alpha_sum, eps)

    def _get_state_item_after_sos(self, device: torch.device | str) -> MALSDStateItem:
        """After-SOS per-stream state; used to fill `None` entries in merge."""
        batched = self._get_batched_state_after_sos(device=device, batch_size=1)
        return self.split_batched_state(batched)[0]

    def _get_batched_state_after_sos(self, device: torch.device | str, batch_size: int) -> BatchedBeamState:
        """Fresh batched MALSD state after `<SOS>` (slot 0 active, others inactive)."""
        beam_size = self.beam_size
        total = batch_size * beam_size

        sos_labels = torch.full([total], fill_value=self._SOS, dtype=torch.long, device=device)
        decoder_output, predictor_state, *_ = self.decoder.predict(
            sos_labels.unsqueeze(1), None, add_sos=False, batch_size=total
        )
        decoder_output = self.joint.project_prednet(decoder_output)

        scores = torch.full(
            [batch_size, beam_size], fill_value=INACTIVE_SCORE, dtype=decoder_output.dtype, device=device
        )
        scores[:, 0] = 0.0

        fusion_states_list: list[torch.Tensor] = []
        if self.has_fusion_models:
            for fm in self._all_fusion_models():
                fs = fm.get_init_states(batch_size=total, bos=True).to(device)
                fusion_states_list.append(fs.reshape(batch_size, beam_size, *fs.shape[1:]))

        def zeros_bk() -> torch.Tensor:
            return torch.zeros([batch_size, beam_size], dtype=torch.long, device=device)

        return BatchedBeamState(
            predictor_states=predictor_state,
            predictor_outputs=decoder_output,
            labels=sos_labels.view(batch_size, beam_size),
            decoded_lengths=torch.zeros([batch_size], dtype=torch.long, device=device),
            fusion_states_list=fusion_states_list,
            time_jumps=None,
            scores=scores,
            transcript_hash=zeros_bk(),
            current_lengths_nb=zeros_bk(),
            last_timestamp_lasts=zeros_bk(),
            transcript_prefix_hash=None,
        )

    def split_batched_state(self, state: BatchedBeamState) -> list[MALSDStateItem]:
        """Split a batched MALSD state into per-stream items."""
        if state is None:
            return []
        batch_size = state.labels.shape[0]
        beam_size = self.beam_size

        per_row_states = self.decoder.batch_split_states(state.predictor_states)
        if len(per_row_states) != batch_size * beam_size:
            raise AssertionError(
                f"Expected predictor states with batch dim {batch_size * beam_size}, "
                f"got {len(per_row_states)} per-row items"
            )

        items: list[MALSDStateItem] = []
        for i in range(batch_size):
            stream_predictor_state = self.decoder.batch_unsplit_states(
                per_row_states[i * beam_size : (i + 1) * beam_size]
            )
            fusion_state_list = [fs[i].clone() for fs in state.fusion_states_list] if state.fusion_states_list else []
            items.append(
                MALSDStateItem(
                    predictor_state=stream_predictor_state,
                    predictor_output=state.predictor_outputs[i * beam_size : (i + 1) * beam_size].clone(),
                    label=state.labels[i].clone(),
                    decoded_length=state.decoded_lengths[i].clone(),
                    score=state.scores[i].clone() if state.scores is not None else None,
                    transcript_hash=(state.transcript_hash[i].clone() if state.transcript_hash is not None else None),
                    current_lengths_nb=(
                        state.current_lengths_nb[i].clone() if state.current_lengths_nb is not None else None
                    ),
                    last_timestamp_lasts=(
                        state.last_timestamp_lasts[i].clone() if state.last_timestamp_lasts is not None else None
                    ),
                    transcript_prefix_hash=(
                        state.transcript_prefix_hash[i].clone() if state.transcript_prefix_hash is not None else None
                    ),
                    fusion_state_list=fusion_state_list,
                )
            )
        return items

    def merge_to_batched_state(self, state_items: list[Optional[MALSDStateItem]]) -> BatchedBeamState:
        """Merge per-stream items into one batched state; `None` entries get after-SOS fillers."""
        if any(item is None for item in state_items):
            not_none_item = next(item for item in state_items if item is not None)
            device = not_none_item.predictor_output.device
            start_item = self._get_state_item_after_sos(device=device)
            state_items = [item if item is not None else start_item for item in state_items]

        per_row_states: list[Any] = []
        for item in state_items:
            per_row_states.extend(self.decoder.batch_split_states(item.predictor_state))
        batched_predictor_state = self.decoder.batch_unsplit_states(per_row_states)

        predictor_outputs = torch.cat([item.predictor_output for item in state_items], dim=0)
        labels = torch.stack([item.label for item in state_items], dim=0)
        decoded_lengths = torch.stack([item.decoded_length for item in state_items], dim=0)
        scores = torch.stack([item.score for item in state_items], dim=0)
        transcript_hash = torch.stack([item.transcript_hash for item in state_items], dim=0)
        current_lengths_nb = torch.stack([item.current_lengths_nb for item in state_items], dim=0)
        last_timestamp_lasts = (
            torch.stack([item.last_timestamp_lasts for item in state_items], dim=0)
            if state_items[0].last_timestamp_lasts is not None
            else None
        )
        transcript_prefix_hash = (
            torch.stack([item.transcript_prefix_hash for item in state_items], dim=0)
            if state_items[0].transcript_prefix_hash is not None
            else None
        )

        num_fusion = max(len(item.fusion_state_list) for item in state_items)
        if num_fusion > 0:
            sos_fusion_template: list[torch.Tensor] | None = None
            for item in state_items:
                if len(item.fusion_state_list) < num_fusion:
                    if sos_fusion_template is None:
                        sos_fusion_template = self._get_state_item_after_sos(
                            device=item.predictor_output.device
                        ).fusion_state_list
                    for fi in range(len(item.fusion_state_list), num_fusion):
                        item.fusion_state_list.append(sos_fusion_template[fi].clone())

            fusion_states_list = [
                torch.stack([item.fusion_state_list[fi] for item in state_items], dim=0) for fi in range(num_fusion)
            ]
        else:
            fusion_states_list = []

        return BatchedBeamState(
            predictor_states=batched_predictor_state,
            predictor_outputs=predictor_outputs,
            labels=labels,
            decoded_lengths=decoded_lengths,
            fusion_states_list=fusion_states_list,
            time_jumps=None,
            scores=scores,
            transcript_hash=transcript_hash,
            current_lengths_nb=current_lengths_nb,
            last_timestamp_lasts=last_timestamp_lasts,
            transcript_prefix_hash=transcript_prefix_hash,
        )

    def collapse_batched_state_to_beams_(
        self,
        state: BatchedBeamState,
        batched_hyps: BatchedBeamHyps,
        beam_indices: torch.Tensor,
    ) -> None:
        """Collapse each batch row to one beam, replicated across all slots."""
        batch_size = state.labels.shape[0]
        beam_size = self.beam_size
        if beam_indices.shape != (batch_size,):
            raise ValueError(
                f"beam_indices must have shape [batch_size={batch_size}], got {tuple(beam_indices.shape)}"
            )

        device = state.labels.device
        beam_indices = beam_indices.to(dtype=torch.long, device=device)

        row_offsets = torch.arange(batch_size, device=device, dtype=torch.long) * beam_size
        chosen_flat_idx = row_offsets + beam_indices
        flat_perm = chosen_flat_idx.unsqueeze(-1).expand(batch_size, beam_size).reshape(-1)

        per_row = self.decoder.batch_split_states(state.predictor_states)
        if len(per_row) != batch_size * beam_size:
            raise AssertionError(
                f"Expected predictor states with batch dim {batch_size * beam_size}, "
                f"got {len(per_row)} per-row items"
            )
        replicated_per_row = [per_row[int(idx)] for idx in flat_perm.tolist()]
        state.predictor_states = self.decoder.batch_unsplit_states(replicated_per_row)

        state.predictor_outputs = state.predictor_outputs.index_select(0, flat_perm).contiguous()

        beam_perm = beam_indices.unsqueeze(-1).expand(batch_size, beam_size)
        state.labels = torch.gather(state.labels, dim=1, index=beam_perm).contiguous()
        if state.scores is not None:
            state.scores = torch.gather(state.scores, dim=1, index=beam_perm).contiguous()
            state.scores[:, 1:].fill_(INACTIVE_SCORE)
        for attr in ("transcript_hash", "current_lengths_nb", "last_timestamp_lasts", "transcript_prefix_hash"):
            tensor = getattr(state, attr)
            if tensor is not None:
                setattr(state, attr, torch.gather(tensor, dim=1, index=beam_perm).contiguous())

        if state.fusion_states_list:
            for fs in state.fusion_states_list:
                if fs.ndim != 2:
                    raise NotImplementedError(
                        f"collapse_batched_state_to_beams_ only supports rank-2 [B, K] "
                        f"fusion states; got shape {tuple(fs.shape)}"
                    )
            state.fusion_states_list = [
                torch.gather(fs, dim=1, index=beam_perm).contiguous() for fs in state.fusion_states_list
            ]

        batched_hyps.keep_beam_(beam_indices)

    def select_beam_in_state_item_(self, item: MALSDStateItem, beam_index: int) -> None:
        """Select `beam_index` and replicate its state across all beam slots in place."""
        beam_size = self.beam_size
        if not 0 <= beam_index < beam_size:
            raise ValueError(f"beam_index must be in [0, {beam_size}), got {beam_index}")

        with torch.inference_mode():
            per_row = self.decoder.batch_split_states(item.predictor_state)
            if len(per_row) != beam_size:
                raise AssertionError(
                    f"Expected per-stream predictor state with batch dim {beam_size}, got {len(per_row)}"
                )
            item.predictor_state = self.decoder.batch_unsplit_states([per_row[beam_index]] * beam_size)

            item.predictor_output = (
                item.predictor_output[beam_index : beam_index + 1]
                .expand(beam_size, *item.predictor_output.shape[1:])
                .contiguous()
            )

            idx = torch.full([beam_size], fill_value=beam_index, dtype=torch.long, device=item.label.device)
            item.label = item.label.index_select(0, idx).contiguous()
            if item.score is not None:
                item.score = item.score.index_select(0, idx).contiguous()
                item.score[1:].fill_(INACTIVE_SCORE)
            for attr in ("transcript_hash", "current_lengths_nb", "last_timestamp_lasts", "transcript_prefix_hash"):
                tensor = getattr(item, attr)
                if tensor is not None:
                    setattr(item, attr, tensor.index_select(0, idx).contiguous())

            for fi, fs in enumerate(item.fusion_state_list):
                item.fusion_state_list[fi] = fs.index_select(0, idx).contiguous()
