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

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, ListConfig

from nemo.collections.asr.parts.context_biasing.biasing_multi_model import (
    GPUBiasingMultiModel,
    GPUBiasingMultiModelBase,
)
from nemo.collections.asr.parts.submodules.ngram_lm import NGramGPULanguageModel
from nemo.collections.asr.parts.submodules.transducer_decoding.batched_hyps import BatchedHyps
from nemo.collections.asr.parts.utils.asr_confidence_utils import ConfidenceMethodMixin
from nemo.collections.common.parts.optional_cuda_graphs import WithOptionalCudaGraphs
from nemo.core.utils.cuda_python_utils import (
    CUDA_GRAPH_COMPILE_ERROR_TYPES,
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
from nemo.utils.gc_utils import disable_gc

if CUDA_PYTHON_AVAILABLE:
    from cuda.bindings import runtime as cudart


@dataclass
class SeparateGraphsLabelLooping:
    """CUDA graphs for label-looping decoding when separate graphs are used."""

    before_outer_loop: torch.cuda.CUDAGraph = field(default_factory=torch.cuda.CUDAGraph)
    before_inner_loop: torch.cuda.CUDAGraph = field(default_factory=torch.cuda.CUDAGraph)
    inner_loop_code: torch.cuda.CUDAGraph = field(default_factory=torch.cuda.CUDAGraph)
    after_inner_loop: torch.cuda.CUDAGraph = field(default_factory=torch.cuda.CUDAGraph)


@dataclass
class BatchedLabelLoopingState:
    """Decoding state passed between invocations."""

    predictor_states: Any
    predictor_outputs: torch.Tensor
    labels: torch.Tensor
    decoded_lengths: torch.Tensor
    fusion_states_list: list[torch.Tensor] = field(default_factory=list)
    time_jumps: torch.Tensor | None = None


@dataclass
class BatchedBeamState(BatchedLabelLoopingState):
    """Decoding state passed between invocations of batched beam-search decoders.

    Inherits predictor/fusion carry-over from :class:`BatchedLabelLoopingState`.
    For beam search, ``labels`` holds per-beam last labels with shape
    ``[batch_size, beam_size]``. The optional cross-chunk per-beam fields below are
    populated after each chunk and used to seed :class:`~nemo.collections.asr.parts.utils.batched_beam_decoding_utils.BatchedBeamHyps`
    on the next chunk.
    """

    scores: Optional[torch.Tensor] = None
    transcript_hash: Optional[torch.Tensor] = None
    current_lengths_nb: Optional[torch.Tensor] = None
    last_timestamp_lasts: Optional[torch.Tensor] = None
    transcript_prefix_hash: Optional[torch.Tensor] = None


@dataclass
class LabelLoopingStateItem:
    """Per-hypothesis decoding state passed between invocations."""

    predictor_state: Any
    predictor_output: torch.Tensor
    label: torch.Tensor
    decoded_length: torch.Tensor
    fusion_state_list: list[torch.Tensor] = field(default_factory=list)
    time_jump: torch.Tensor | None = None


@dataclass
class FusionModelWithParams:
    model: NGramGPULanguageModel | GPUBiasingMultiModelBase
    alpha: float | None = None
    is_multi_model: bool = False


class LabelLoopingState:
    """Preallocated tensor state for label-looping CUDA graph decoding.

    During decoding steps, update buffers in place so captured CUDA graphs reuse the same memory addresses.
    """

    max_time: int
    batch_size: int
    device: torch.device

    model_durations: Optional[torch.Tensor]

    encoder_output_projected: torch.Tensor
    encoder_output_length: torch.Tensor

    labels: torch.Tensor
    scores: torch.Tensor
    durations: Optional[torch.Tensor]

    batch_indices: torch.Tensor

    time_indices: torch.Tensor
    safe_time_indices: torch.Tensor
    time_indices_current_labels: torch.Tensor
    last_timestamps: torch.Tensor

    active_mask: torch.Tensor
    advance_mask: torch.Tensor
    blank_mask: torch.Tensor
    active_mask_prev: Optional[torch.Tensor]
    found_labels_mask: Optional[torch.Tensor]

    active_mask_any: torch.Tensor
    advance_mask_any: torch.Tensor

    decoder_state: Any
    decoder_output: torch.Tensor

    decoder_state_after_sos: Any
    decoder_output_after_sos: torch.Tensor

    batched_hyps: BatchedHyps

    fusion_states_list: list[torch.Tensor]
    fusion_states_candidates_list: list[torch.Tensor]
    fusion_scores_list: list[torch.Tensor]
    multi_biasing_ids: torch.Tensor

    def __init__(
        self,
        batch_size: int,
        max_time: int,
        encoder_dim: int,
        max_symbols: int,
        device: torch.device,
        float_dtype: torch.dtype,
        logits_dim: int,
        blank_id: int,
        preserve_logits=False,
        preserve_step_confidence=False,
        record_all_steps=False,
        include_duration_confidence: bool = False,
        include_duration: bool = False,
        use_durations: bool = False,
    ):
        self.device = device
        self.float_dtype = float_dtype
        self.batch_size = batch_size
        self.max_time = max_time
        self.include_duration = include_duration
        self.model_durations = None

        self.encoder_output_projected = torch.zeros(
            (self.batch_size, self.max_time, encoder_dim),
            dtype=float_dtype,
            device=self.device,
        )
        self.encoder_output_length = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)

        self.labels = torch.zeros([self.batch_size], dtype=torch.long, device=self.device)
        self.scores = torch.zeros([self.batch_size], dtype=float_dtype, device=self.device)

        self.batch_indices = torch.arange(self.batch_size, dtype=torch.long, device=self.device)

        self.time_indices = torch.zeros_like(self.batch_indices)
        self.safe_time_indices = torch.zeros_like(self.batch_indices)
        self.time_indices_current_labels = torch.zeros_like(self.time_indices)
        self.last_timestamps = torch.zeros_like(self.time_indices)

        self.active_mask = torch.zeros([self.batch_size], dtype=torch.bool, device=self.device)
        self.advance_mask = torch.zeros_like(self.active_mask)
        self.blank_mask = torch.zeros_like(self.active_mask)

        if use_durations or include_duration or include_duration_confidence:
            self.durations = torch.zeros([self.batch_size], dtype=torch.long, device=self.device)
            self.active_mask_prev = torch.zeros_like(self.active_mask)
            self.found_labels_mask = torch.zeros_like(self.active_mask)
        else:
            self.durations = None
            self.active_mask_prev = None
            self.found_labels_mask = None

        self.active_mask_any = torch.tensor(True, device=self.device, dtype=torch.bool)
        self.advance_mask_any = torch.tensor(True, device=self.device, dtype=torch.bool)

        self.multi_biasing_ids = torch.full([self.batch_size], fill_value=-1, dtype=torch.long, device=self.device)
        self.fusion_states_list = []
        self.fusion_states_candidates_list = []
        self.fusion_scores_list = []
        self.batched_hyps = BatchedHyps(
            batch_size=batch_size,
            blank_id=blank_id,
            logits_dim=logits_dim,
            init_length=self.max_time * (max_symbols + 1) if record_all_steps else self.max_time * max_symbols,
            device=device,
            float_dtype=float_dtype,
            with_durations=include_duration,
            with_step_confidence=preserve_step_confidence,
            with_duration_confidence=include_duration_confidence,
            with_logits=preserve_logits,
            with_blank_steps=record_all_steps,
        )
        self.need_nb_logits = preserve_step_confidence and (not record_all_steps)
        self.need_unbiased_logits = preserve_logits or preserve_step_confidence
        self.nb_logits = (
            torch.zeros([batch_size, logits_dim], dtype=float_dtype, device=device) if self.need_nb_logits else None
        )

    def need_reinit(self, encoder_output_projected: torch.Tensor) -> bool:
        """Return True when batch size, time length, or device outgrows allocated state."""
        return (
            self.batch_size < encoder_output_projected.shape[0]
            or self.max_time < encoder_output_projected.shape[1]
            or self.device.index != encoder_output_projected.device.index
        )


class GreedyBatchedLabelLoopingComputerBase(WithOptionalCudaGraphs, ConfidenceMethodMixin, ABC):
    """Base class for batched label-looping greedy decoding (https://arxiv.org/abs/2406.06220).

    Iterates over emitted labels, evaluating the joint network in an inner loop to skip blanks
    while minimizing prediction network calls. Shared by RNN-T and TDT computers.
    """

    INITIAL_MAX_TIME = 375
    CUDA_PROGRAM_NAME: bytes = b"while_label_looping_conditional.cu"

    class CudaGraphsMode(PrettyStrEnum):
        FULL_GRAPH = "full_graph"  # CUDA graphs with conditional nodes
        NO_WHILE_LOOPS = "no_while_loops"  # PyTorch while loops + partial CUDA graphs
        NO_GRAPHS = "no_graphs"  # Stateful decoding without graphs, for testing

    cuda_graphs_mode: Optional[CudaGraphsMode]
    cuda_graphs_allow_fallback: bool
    max_symbols: Optional[int]
    allow_cuda_graphs: bool
    biasing_multi_model: GPUBiasingMultiModelBase | None
    fusion_models: list[NGramGPULanguageModel]
    fusion_models_alpha: list[float]

    separate_graphs: Optional[SeparateGraphsLabelLooping]
    full_graph: Optional[torch.cuda.CUDAGraph]
    full_graph_mempool: Optional[torch.cuda.MemPool]
    state: Optional[LabelLoopingState]

    durations: Optional[torch.Tensor]
    _num_durations: int
    include_duration: bool
    include_duration_confidence: bool

    def _init_label_looping(
        self,
        decoder,
        joint,
        blank_index: int,
        max_symbols_per_step: Optional[int] = None,
        preserve_alignments: bool = False,
        preserve_step_confidence: bool = False,
        exclude_blank_from_confidence: bool = False,
        confidence_method_cfg: Optional[DictConfig] = None,
        allow_cuda_graphs: bool = True,
        fusion_models: Optional[list[NGramGPULanguageModel]] = None,
        fusion_models_alpha: Optional[list[float]] = None,
        enable_per_stream_biasing: bool = False,
        durations: Optional[list[int] | ListConfig[int]] = None,
        include_duration: bool = False,
        include_duration_confidence: bool = False,
    ):
        self.decoder = decoder
        self.joint = joint
        if durations is not None:
            # Keep durations on CPU to avoid side effects in multi-GPU environments.
            self.durations = torch.tensor(list(durations), device="cpu").to(torch.long)
            self._num_durations = int(self.durations.shape[0])
        else:
            self.durations = None
            self._num_durations = 0
        self._blank_index = blank_index
        self.max_symbols = max_symbols_per_step
        self.preserve_step_confidence = preserve_step_confidence
        self.preserve_logits = preserve_alignments
        if self.preserve_logits:
            logging.warning(
                "Preserving logits uses enormous amount of memory. Consider avoiding storing logits during decoding."
            )
        self.record_all_steps = preserve_alignments or (
            self.preserve_step_confidence and not exclude_blank_from_confidence
        )
        if self.record_all_steps:
            logging.warning(
                "All decoding steps will be recorded, including blank steps. Decoding algorithm will be slower."
                " Consider not saving alignments and excluding blank symbols from confidence for efficient decoding."
            )
        self.include_duration = include_duration
        self.include_duration_confidence = include_duration_confidence
        self._SOS = self._blank_index
        self._init_confidence_method(confidence_method_cfg=confidence_method_cfg)
        assert self._SOS == self._blank_index  # "blank as pad" algorithm only

        self.fusion_models = fusion_models or []
        self.fusion_models_alpha = fusion_models_alpha or []

        self.biasing_multi_model = (
            GPUBiasingMultiModel(vocab_size=self._blank_index, reallocation_callback_fn=self.reset_cuda_graphs_state)
            if enable_per_stream_biasing
            else None
        )

        if allow_cuda_graphs:
            for fusion_model in self._all_fusion_models():
                if not fusion_model.compatible_with_cuda_graphs():
                    logging.warning(
                        "Fusion model used that is incompatible with CUDA graphs."
                        " Switching off CUDA graphs, decoding may be slow."
                    )
                    allow_cuda_graphs = False
                    break

        self.allow_cuda_graphs = allow_cuda_graphs

        self.state = None
        self.full_graph = None
        self.full_graph_mempool = None
        self.separate_graphs = None

        self.cuda_graphs_mode = None
        self.cuda_graphs_allow_fallback = True
        self.maybe_enable_cuda_graphs()

    def force_cuda_graphs_mode(self, mode: Optional[str | CudaGraphsMode]):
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

    def _raise_or_warn_no_while_loop_cuda_graphs(self, error: Exception):
        """Raise or warn when full CUDA graph compilation fails."""
        if not self.cuda_graphs_allow_fallback:
            raise RuntimeError("Full CUDA graph decoding failed. Mode is forced, raising exception") from error
        logging.warning(
            f"Full CUDA graph compilation failed: {error}. "
            "Falling back to native PyTorch CUDA graphs. Decoding will be slower."
        )

    @property
    def per_stream_biasing_enabled(self):
        return self.biasing_multi_model is not None

    def _all_fusion_models(
        self, with_multi_model: bool = True
    ) -> list[NGramGPULanguageModel | GPUBiasingMultiModelBase]:
        if with_multi_model and self.per_stream_biasing_enabled:
            return self.fusion_models + [self.biasing_multi_model]
        return self.fusion_models

    def _all_fusion_models_with_params(self, with_multi_model: bool = True) -> list[FusionModelWithParams]:
        models_with_params = [
            FusionModelWithParams(model=model, alpha=alpha, is_multi_model=False)
            for model, alpha in zip(self.fusion_models, self.fusion_models_alpha)
        ]
        if with_multi_model and self.per_stream_biasing_enabled:
            models_with_params.append(
                FusionModelWithParams(model=self.biasing_multi_model, alpha=None, is_multi_model=True)
            )
        return models_with_params

    def has_fusion_models(self, with_multi_model: bool = True) -> bool:
        if len(self.fusion_models) > 0:
            return True
        return with_multi_model and self.per_stream_biasing_enabled

    def _move_fusion_models_to_device(self, device: torch.device):
        """Move owned fusion `nn.Module` instances to `device` outside inference mode."""
        with torch.inference_mode(mode=False):
            # Avoid inference mode so parameters/buffers stay normal tensors for in-place updates (e.g. `remove_model`).
            for fusion_model in self._all_fusion_models():
                fusion_model.to(device)

    def advance_fusion_models(
        self, fusion_states_list: list[torch.Tensor], multi_biasing_ids: torch.Tensor | None, float_dtype: torch.dtype
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        fusion_states_candidates_list = []
        fusion_scores_list = []
        for fusion_idx, fusion_model_with_params in enumerate(self._all_fusion_models_with_params()):
            fusion_scores, fusion_states_candidates = fusion_model_with_params.model.advance(
                states=fusion_states_list[fusion_idx],
                **({"model_ids": multi_biasing_ids} if fusion_model_with_params.is_multi_model else {}),
            )
            fusion_scores = fusion_scores.to(dtype=float_dtype)
            if not fusion_model_with_params.is_multi_model:
                fusion_scores *= fusion_model_with_params.alpha
            fusion_scores_list.append(fusion_scores)
            fusion_states_candidates_list.append(fusion_states_candidates)
        return fusion_scores_list, fusion_states_candidates_list

    @abstractmethod
    def _get_step_confidence(self, logits: torch.Tensor) -> Optional[torch.Tensor]:
        """Compute step confidence tensor from raw joint logits."""
        raise NotImplementedError

    def torch_impl(
        self,
        encoder_output: torch.Tensor,
        encoder_output_length: torch.Tensor,
        prev_batched_state: Optional[BatchedLabelLoopingState] = None,
        multi_biasing_ids: Optional[torch.Tensor] = None,
    ) -> tuple[BatchedHyps, BatchedLabelLoopingState]:
        """Pure PyTorch implementation of batched label-looping greedy decoding."""
        batch_size, max_time, _unused = encoder_output.shape
        device = encoder_output.device
        self._move_fusion_models_to_device(device=device)
        if self.per_stream_biasing_enabled and multi_biasing_ids is None:
            multi_biasing_ids = torch.full([batch_size], fill_value=-1, dtype=torch.long, device=device)

        encoder_output_projected = self.joint.project_encoder(encoder_output)
        float_dtype = encoder_output_projected.dtype

        if self.max_symbols is None:
            max_symbols_for_step = 2 if self.record_all_steps else 1
            hyp_initial_max_length = max_time * max_symbols_for_step
            dynamic_hyp_storage = True
        else:
            max_symbols_for_step = self.max_symbols + 1 if self.record_all_steps else self.max_symbols
            hyp_initial_max_length = max_time * max_symbols_for_step
            dynamic_hyp_storage = False

        batched_hyps = BatchedHyps(
            batch_size=batch_size,
            blank_id=self._blank_index,
            logits_dim=self.joint.num_classes_with_blank,
            init_length=hyp_initial_max_length,
            device=device,
            float_dtype=float_dtype,
            with_durations=self.include_duration,
            with_step_confidence=self.preserve_step_confidence,
            with_duration_confidence=self.include_duration_confidence,
            with_logits=self.preserve_logits,
            with_blank_steps=self.record_all_steps,
        )

        num_durations = self._num_durations
        is_tdt = num_durations > 0
        model_durations = self.durations.to(device, non_blocking=True) if is_tdt else None

        batch_indices = torch.arange(batch_size, dtype=torch.long, device=device)

        last_timestamps = torch.maximum(encoder_output_length - 1, torch.zeros_like(encoder_output_length))
        if is_tdt and prev_batched_state is not None:
            time_indices = prev_batched_state.time_jumps.clone()
        else:
            time_indices = torch.zeros_like(batch_indices)
        safe_time_indices = torch.minimum(time_indices, last_timestamps)
        time_indices_current_labels = torch.zeros_like(time_indices)

        active_mask: torch.Tensor = time_indices < encoder_output_length
        active_mask_prev = active_mask.clone() if is_tdt else None
        advance_mask = torch.empty_like(active_mask)

        if prev_batched_state is None:
            state = self.decoder.initialize_state(encoder_output_projected)
            labels = torch.full_like(batch_indices, fill_value=self._SOS)
            decoder_output, state, *_ = self.decoder.predict(
                labels.unsqueeze(1), state, add_sos=False, batch_size=batch_size
            )
            decoder_output = self.joint.project_prednet(decoder_output)

            fusion_states_list = []
            for fusion_model in self._all_fusion_models():
                fusion_states_list.append(fusion_model.get_init_states(batch_size=batch_size, bos=True))
        else:
            decoder_output = prev_batched_state.predictor_outputs
            state = prev_batched_state.predictor_states
            fusion_states_list = prev_batched_state.fusion_states_list

        fusion_scores_list, fusion_states_candidates_list = [], []

        need_nb_logits = self.preserve_step_confidence and (not self.record_all_steps)
        need_unbiased_logits = self.preserve_logits or self.preserve_step_confidence
        if need_nb_logits:
            assert need_unbiased_logits, "non-blank logits calculated from unbiased logits"

        nb_slice_end = -num_durations - 1

        while active_mask.any():
            unbiased_logits: torch.Tensor | None = None
            nb_logits: torch.Tensor | None = None
            durations: torch.Tensor | None = None
            if is_tdt:
                active_mask_prev.copy_(active_mask)

            logits = (
                self.joint.joint_after_projection(
                    encoder_output_projected[batch_indices, safe_time_indices].unsqueeze(1),
                    decoder_output,
                )
                .squeeze(1)
                .squeeze(1)
            )
            token_logits = logits[:, :-num_durations] if is_tdt else logits
            scores, labels = token_logits.max(dim=-1)

            if self.has_fusion_models():
                if need_unbiased_logits:
                    unbiased_logits = logits.clone()
                fusion_scores_list, fusion_states_candidates_list = self.advance_fusion_models(
                    fusion_states_list=fusion_states_list,
                    multi_biasing_ids=multi_biasing_ids,
                    float_dtype=float_dtype,
                )
                for fusion_scores in fusion_scores_list:
                    logits[:, :nb_slice_end] += fusion_scores

                fusion_scores_max, fusion_labels_max = logits[:, :nb_slice_end].max(dim=-1)
                # Preserve blank vs. non-blank decision from acoustic model.
                torch.where(labels == self._blank_index, labels, fusion_labels_max, out=labels)
                torch.where(labels == self._blank_index, scores, fusion_scores_max, out=scores)
            elif need_unbiased_logits:
                unbiased_logits = logits

            if is_tdt:
                jump_durations_indices = logits[:, -num_durations:].argmax(dim=-1)
                durations = model_durations[jump_durations_indices]

            blank_mask = labels == self._blank_index
            if is_tdt:
                # Force duration >= 1 for blank emissions to guarantee forward progress.
                durations.masked_fill_(torch.logical_and(durations == 0, blank_mask), 1)
            time_indices_current_labels.copy_(time_indices)

            if need_nb_logits:
                nb_logits = unbiased_logits

            if self.record_all_steps:
                batched_hyps.add_results_masked_(
                    active_mask=active_mask,
                    labels=labels,
                    time_indices=time_indices_current_labels,
                    scores=scores,
                    token_durations=durations,
                    confidence=(
                        self._get_step_confidence(logits=unbiased_logits) if self.preserve_step_confidence else None
                    ),
                    logits=unbiased_logits if self.preserve_logits else None,
                    check_lengths=dynamic_hyp_storage,
                )

            if is_tdt:
                time_indices += durations * active_mask
            else:
                time_indices += blank_mask
            torch.minimum(time_indices, last_timestamps, out=safe_time_indices)
            torch.less(time_indices, encoder_output_length, out=active_mask)
            torch.logical_and(active_mask, blank_mask, out=advance_mask)

            while advance_mask.any():
                torch.where(advance_mask, time_indices, time_indices_current_labels, out=time_indices_current_labels)
                logits = (
                    self.joint.joint_after_projection(
                        encoder_output_projected[batch_indices, safe_time_indices].unsqueeze(1),
                        decoder_output,
                    )
                    .squeeze(1)
                    .squeeze(1)
                )
                token_logits = logits[:, :-num_durations] if is_tdt else logits
                more_scores, more_labels = token_logits.max(dim=-1)

                if self.has_fusion_models():
                    if need_unbiased_logits:
                        unbiased_logits = logits.clone()
                    for fusion_scores in fusion_scores_list:
                        logits[:, :nb_slice_end] += fusion_scores
                    more_scores_w_fusion, more_labels_w_fusion = logits[:, :nb_slice_end].max(dim=-1)
                    torch.where(more_labels == self._blank_index, more_labels, more_labels_w_fusion, out=more_labels)
                elif need_unbiased_logits:
                    unbiased_logits = logits

                if need_nb_logits:
                    nb_logits = torch.where(advance_mask[:, None], unbiased_logits, nb_logits)

                torch.where(advance_mask, more_labels, labels, out=labels)
                torch.where(advance_mask, more_scores, scores, out=scores)
                if is_tdt:
                    jump_durations_indices = logits[:, -num_durations:].argmax(dim=-1)
                    more_durations = model_durations[jump_durations_indices]
                    # Elements that already emitted a non-blank token keep their predicted duration.
                    torch.where(advance_mask, more_durations, durations, out=durations)

                if self.record_all_steps:
                    batched_hyps.add_results_masked_(
                        active_mask=advance_mask,
                        labels=labels,
                        time_indices=time_indices_current_labels,
                        scores=scores,
                        token_durations=durations,
                        confidence=(
                            self._get_step_confidence(logits=unbiased_logits)
                            if self.preserve_step_confidence
                            else None
                        ),
                        logits=unbiased_logits if self.preserve_logits else None,
                        check_lengths=dynamic_hyp_storage,
                    )

                blank_mask = labels == self._blank_index
                if is_tdt:
                    durations.masked_fill_(torch.logical_and(durations == 0, blank_mask), 1)
                    torch.where(advance_mask, time_indices + durations, time_indices, out=time_indices)
                else:
                    time_indices += blank_mask
                torch.minimum(time_indices, last_timestamps, out=safe_time_indices)
                torch.less(time_indices, encoder_output_length, out=active_mask)
                torch.logical_and(active_mask, blank_mask, out=advance_mask)

            # For TDT, a non-blank label with a large duration can advance past the end of the utterance
            # on the same step, so check activity before the step rather than after.
            found_labels_mask = (
                torch.logical_and(active_mask_prev, labels != self._blank_index) if is_tdt else active_mask
            )

            if not self.record_all_steps:
                batched_hyps.add_results_masked_(
                    active_mask=found_labels_mask,
                    labels=labels,
                    time_indices=time_indices_current_labels,
                    scores=scores,
                    token_durations=durations if self.include_duration else None,
                    confidence=self._get_step_confidence(logits=nb_logits) if self.preserve_step_confidence else None,
                    logits=nb_logits if self.preserve_logits else None,
                    check_lengths=dynamic_hyp_storage,
                )

            # Avoid host-device sync to skip inactive rows; run prediction network on full batch and mask outputs.
            prev_state = state
            prev_decoder_output = decoder_output
            decoder_output, state, *_ = self.decoder.predict(
                labels.unsqueeze(1), state, add_sos=False, batch_size=batch_size
            )
            decoder_output = self.joint.project_prednet(decoder_output)

            self.decoder.batch_replace_states_mask(
                src_states=prev_state,
                dst_states=state,
                mask=~found_labels_mask,
            )
            torch.where(
                found_labels_mask.unsqueeze(-1).unsqueeze(-1), decoder_output, prev_decoder_output, out=decoder_output
            )

            for fusion_states, fusion_states_candidates in zip(fusion_states_list, fusion_states_candidates_list):
                torch.where(
                    found_labels_mask,
                    fusion_states_candidates[batch_indices, labels * found_labels_mask],
                    fusion_states,
                    out=fusion_states,
                )

            if self.max_symbols is not None:
                force_blank_mask = torch.logical_and(
                    active_mask,
                    torch.logical_and(
                        torch.logical_and(
                            labels != self._blank_index,
                            batched_hyps.last_nb_timestamp_lasts >= self.max_symbols,
                        ),
                        batched_hyps.last_nb_timestamp == time_indices,
                    ),
                )
                time_indices += force_blank_mask
                torch.minimum(time_indices, last_timestamps, out=safe_time_indices)
                torch.less(time_indices, encoder_output_length, out=active_mask)

        if prev_batched_state is not None:
            batched_hyps.timestamps += prev_batched_state.decoded_lengths.unsqueeze(1)
        last_labels = batched_hyps.get_last_labels(pad_id=self._SOS)
        decoding_state = BatchedLabelLoopingState(
            predictor_states=state,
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
            fusion_states_list=fusion_states_list,
            time_jumps=(time_indices - encoder_output_length) if is_tdt else None,
        )
        return batched_hyps, decoding_state

    def _get_decoding_state_item_after_sos(self, device: torch.device | str) -> LabelLoopingStateItem:
        """Return decoding state item initialized after `<SOS>`."""
        batched_state = self._get_batched_decoding_state_after_sos(device=device, batch_size=1)
        return self.split_batched_state(batched_state)[0]

    def _get_batched_decoding_state_after_sos(
        self, device: torch.device | str, batch_size: int
    ) -> BatchedLabelLoopingState:
        """Return batched decoding state initialized after `<SOS>`."""
        labels = torch.full([batch_size], fill_value=self._SOS, dtype=torch.long, device=device)
        decoder_output, state, *_ = self.decoder.predict(
            labels.unsqueeze(1), None, add_sos=False, batch_size=batch_size
        )
        decoder_output = self.joint.project_prednet(decoder_output)
        return BatchedLabelLoopingState(
            predictor_states=state,
            predictor_outputs=decoder_output,
            labels=labels,
            decoded_lengths=torch.zeros([batch_size], dtype=torch.long, device=device),
            fusion_states_list=[
                fusion_model.get_init_states(batch_size=batch_size, bos=True).to(device)
                for fusion_model in self._all_fusion_models()
            ],
            time_jumps=torch.zeros([batch_size], dtype=torch.long, device=device) if self._num_durations else None,
        )

    def reset_state_by_mask(self, state: BatchedLabelLoopingState, mask: torch.Tensor) -> BatchedLabelLoopingState:
        """Reset state entries where `mask` is True to start a new decoding session."""
        state_after_sos = self._get_batched_decoding_state_after_sos(
            device=state.predictor_outputs.device, batch_size=state.labels.shape[0]
        )
        self.decoder.batch_replace_states_mask(
            src_states=state_after_sos.predictor_states, dst_states=state.predictor_states, mask=mask
        )
        torch.where(
            mask[:, None, None],
            state_after_sos.predictor_outputs,
            state.predictor_outputs,
            out=state.predictor_outputs,
        )
        torch.where(mask, state_after_sos.labels, state.labels, out=state.labels)
        torch.where(mask, state_after_sos.decoded_lengths, state.decoded_lengths, out=state.decoded_lengths)
        for fusion_idx, fusion_states in enumerate(state.fusion_states_list):
            torch.where(
                mask,
                state_after_sos.fusion_states_list[fusion_idx],
                fusion_states,
                out=state.fusion_states_list[fusion_idx],
            )
        if state.time_jumps is not None:
            torch.where(mask, state_after_sos.time_jumps, state.time_jumps, out=state.time_jumps)
        return state

    def split_batched_state(self, state: BatchedLabelLoopingState) -> list[LabelLoopingStateItem]:
        """Split a batched decoding state into per-hypothesis items."""
        state_items: list[LabelLoopingStateItem] = []
        for i, predictor_state in enumerate(self.decoder.batch_split_states(state.predictor_states)):
            state_items.append(
                LabelLoopingStateItem(
                    predictor_state=predictor_state,
                    predictor_output=state.predictor_outputs[i],
                    label=state.labels[i],
                    decoded_length=state.decoded_lengths[i],
                    fusion_state_list=[fusion_state[i] for fusion_state in state.fusion_states_list],
                    time_jump=state.time_jumps[i] if state.time_jumps is not None else None,
                )
            )
        return state_items

    def merge_to_batched_state(self, state_items: list[LabelLoopingStateItem | None]) -> BatchedLabelLoopingState:
        """Merge per-hypothesis state items into a batched decoding state."""
        if any(item is None for item in state_items):
            not_none_item = next(item for item in state_items if item is not None)
            assert not_none_item is not None
            device = not_none_item.predictor_output.device
            start_item = self._get_decoding_state_item_after_sos(device=device)
            for i, item in enumerate(state_items):
                if item is None:
                    state_items[i] = start_item

        fusion_states_list = []
        for fusion_idx in range(len(self._all_fusion_models())):
            fusion_states_list.append(torch.stack([item.fusion_state_list[fusion_idx] for item in state_items]))

        return BatchedLabelLoopingState(
            predictor_states=self.decoder.batch_unsplit_states([item.predictor_state for item in state_items]),
            predictor_outputs=torch.stack([item.predictor_output for item in state_items]),
            labels=torch.stack([item.label for item in state_items]),
            decoded_lengths=torch.stack([item.decoded_length for item in state_items]),
            fusion_states_list=fusion_states_list,
            time_jumps=torch.stack([item.time_jump for item in state_items]) if self._num_durations else None,
        )

    def cuda_graphs_impl(
        self,
        encoder_output: torch.Tensor,
        encoder_output_length: torch.Tensor,
        prev_batched_state: Optional[BatchedLabelLoopingState] = None,
        multi_biasing_ids: Optional[torch.Tensor] = None,
    ) -> tuple[BatchedHyps, BatchedLabelLoopingState]:
        """CUDA graphs implementation of batched label-looping greedy decoding."""
        assert self.cuda_graphs_mode is not None
        device = encoder_output.device

        encoder_output = self.joint.project_encoder(encoder_output)
        current_batch_size = encoder_output.shape[0]
        current_max_time = encoder_output.shape[1]

        if torch.is_autocast_enabled():
            encoder_output = encoder_output.to(torch.get_autocast_gpu_dtype())
        else:
            # Cast to parameter dtype because autocast may be active outside and disabled here.
            float_dtype = next(self.joint.parameters()).dtype
            encoder_output = encoder_output.to(float_dtype)

        if self.state is None or self.state.need_reinit(encoder_output):
            # Collecting an unreachable graph or conditional-node pool can invalidate an active capture.
            with disable_gc():
                self._graph_reinitialize(encoder_output)

        self.state.encoder_output_projected[:current_batch_size, :current_max_time, ...].copy_(encoder_output)
        self.state.encoder_output_length[: encoder_output_length.shape[0]].copy_(encoder_output_length)
        self.state.encoder_output_length[current_batch_size:].fill_(0)
        if self.per_stream_biasing_enabled:
            if multi_biasing_ids is None:
                multi_biasing_ids = torch.full(
                    [encoder_output_length.shape[0]], fill_value=-1, dtype=torch.long, device=device
                )
            self.state.multi_biasing_ids[:current_batch_size].copy_(multi_biasing_ids)
            self.state.multi_biasing_ids[current_batch_size:].fill_(-1)

        self._init_decoding_state(current_batch_size=current_batch_size, prev_batched_state=prev_batched_state)

        if self.cuda_graphs_mode is self.CudaGraphsMode.FULL_GRAPH:
            self.full_graph.replay()
        elif self.cuda_graphs_mode is self.CudaGraphsMode.NO_WHILE_LOOPS:
            self.separate_graphs.before_outer_loop.replay()
            while self.state.active_mask_any.item():
                self.separate_graphs.before_inner_loop.replay()
                while self.state.advance_mask_any.item():
                    self.separate_graphs.inner_loop_code.replay()
                self.separate_graphs.after_inner_loop.replay()
        elif self.cuda_graphs_mode is self.CudaGraphsMode.NO_GRAPHS:
            self._before_outer_loop()
            while self.state.active_mask_any.item():
                self._before_inner_loop_get_joint_output()
                while self.state.advance_mask_any.item():
                    self._inner_loop_step_find_next_non_blank()
                self._after_inner_loop_step()
        else:
            raise NotImplementedError(f"Unknown graph mode: {self.cuda_graphs_mode}")

        if prev_batched_state is not None:
            self._fix_timestamps_for_iterative_decoding(
                current_batch_size=current_batch_size, prev_batched_state=prev_batched_state
            )
        last_labels = self.state.batched_hyps.get_last_labels(pad_id=self._SOS)
        pad_batch_size = (
            self.state.batch_size - prev_batched_state.labels.shape[-1] if prev_batched_state is not None else 0
        )

        decoding_state = BatchedLabelLoopingState(
            predictor_states=self.decoder.clone_state(self.state.decoder_state),
            predictor_outputs=self.state.decoder_output.clone(),
            labels=(
                torch.where(
                    last_labels == self._SOS,
                    F.pad(prev_batched_state.labels, (0, pad_batch_size), value=self._SOS),
                    last_labels,
                )
                if prev_batched_state is not None
                else last_labels
            ),
            decoded_lengths=(
                self.state.encoder_output_length.clone()
                if prev_batched_state is None
                else self.state.encoder_output_length
                + F.pad(prev_batched_state.decoded_lengths, (0, pad_batch_size), value=0)
            ),
            fusion_states_list=[fusion_state.clone() for fusion_state in self.state.fusion_states_list],
            time_jumps=(self.state.time_indices - self.state.encoder_output_length) if self._num_durations else None,
        )

        # Return cloned hypotheses so callers cannot mutate preallocated graph buffers.
        return self.state.batched_hyps.clone(), decoding_state

    def __call__(
        self,
        x: torch.Tensor,
        out_len: torch.Tensor,
        prev_batched_state: Optional[BatchedLabelLoopingState] = None,
        multi_biasing_ids: Optional[torch.Tensor] = None,
    ) -> tuple[BatchedHyps, BatchedLabelLoopingState]:
        """Run batched label-looping greedy decoding."""
        if self.cuda_graphs_mode is not None and x.device.type == "cuda":
            # Disable autocast under CUDA graphs due to mixed-precision capture issues.
            with torch.amp.autocast(device_type="cuda", enabled=False):
                # TODO(vbataev): fix issue with mixed precision, remove this restriction
                return self.cuda_graphs_impl(
                    encoder_output=x,
                    encoder_output_length=out_len,
                    prev_batched_state=prev_batched_state,
                    multi_biasing_ids=multi_biasing_ids,
                )

        return self.torch_impl(
            encoder_output=x,
            encoder_output_length=out_len,
            prev_batched_state=prev_batched_state,
            multi_biasing_ids=multi_biasing_ids,
        )

    @classmethod
    def _create_outer_while_loop_kernel(cls):
        """Create NVRTC conditional kernel for the outer while loop (`active_mask_any`)."""
        kernel_string = r"""\
        typedef __device_builtin__ unsigned long long cudaGraphConditionalHandle;

        extern "C" __device__ __cudart_builtin__ void cudaGraphSetConditional(cudaGraphConditionalHandle handle, unsigned int value);

        extern "C" __global__
        void outer_label_looping_conditional(cudaGraphConditionalHandle handle, const bool *active_mask_any)
        {
         cudaGraphSetConditional(handle, *active_mask_any);
        }
        """
        return run_nvrtc(kernel_string, b"outer_label_looping_conditional", cls.CUDA_PROGRAM_NAME)

    @classmethod
    def _create_inner_while_loop_kernel(cls):
        """Create NVRTC conditional kernel for the inner while loop (`advance_mask_any`)."""
        kernel_string = r"""\
        typedef __device_builtin__ unsigned long long cudaGraphConditionalHandle;

        extern "C" __device__ __cudart_builtin__ void cudaGraphSetConditional(cudaGraphConditionalHandle handle, unsigned int value);

        extern "C" __global__
        void inner_find_non_blank_conditional(cudaGraphConditionalHandle handle, const bool *advance_mask_any)
        {
         cudaGraphSetConditional(handle, *advance_mask_any);
        }
        """
        return run_nvrtc(kernel_string, b"inner_find_non_blank_conditional", cls.CUDA_PROGRAM_NAME)

    def _graph_reinitialize(self, encoder_output_projected: torch.Tensor):
        batch_size, max_time, encoder_dim = encoder_output_projected.shape

        assert self.max_symbols is not None
        self.state = LabelLoopingState(
            batch_size=batch_size,
            max_time=max(max_time, self.INITIAL_MAX_TIME),
            encoder_dim=encoder_dim,
            max_symbols=self.max_symbols,
            device=encoder_output_projected.device,
            float_dtype=encoder_output_projected.dtype,
            logits_dim=self.joint.num_classes_with_blank,
            blank_id=self._blank_index,
            preserve_logits=self.preserve_logits,
            preserve_step_confidence=self.preserve_step_confidence,
            record_all_steps=self.record_all_steps,
            include_duration_confidence=self.include_duration_confidence,
            include_duration=self.include_duration,
            use_durations=self._num_durations > 0,
        )
        if self._num_durations:
            self.state.model_durations = self.durations.to(self.state.device, non_blocking=True)

        self.state.labels.fill_(self._SOS)
        decoder_output, new_state, *_ = self.decoder.predict(
            self.state.labels.unsqueeze(1),
            self.decoder.initialize_state(self.state.encoder_output_projected),
            add_sos=False,
            batch_size=self.state.batch_size,
        )
        self.state.decoder_state_after_sos = new_state
        self.state.decoder_state = self.decoder.initialize_state(encoder_output_projected)
        self.decoder.batch_replace_states_all(
            src_states=self.state.decoder_state_after_sos, dst_states=self.state.decoder_state
        )
        self.state.decoder_output_after_sos = self.joint.project_prednet(decoder_output)
        self.state.decoder_output = self.state.decoder_output_after_sos.clone()

        self.state.fusion_states_list = []
        self.state.fusion_states_candidates_list = []
        self.state.fusion_scores_list = []
        device = encoder_output_projected.device
        float_dtype = encoder_output_projected.dtype

        self._move_fusion_models_to_device(device=device)
        for fusion_model in self._all_fusion_models():
            vocab_size = fusion_model.vocab_size
            self.state.fusion_states_list.append(
                fusion_model.get_init_states(batch_size=self.state.batch_size, bos=True)
            )
            self.state.fusion_states_candidates_list.append(
                torch.zeros([batch_size, vocab_size], dtype=torch.long, device=device)
            )
            self.state.fusion_scores_list.append(
                torch.zeros([batch_size, vocab_size], dtype=float_dtype, device=device)
            )

        if self.cuda_graphs_mode is not self.CudaGraphsMode.NO_GRAPHS:
            self._warmup_for_cuda_graphs()

        if self.cuda_graphs_mode is self.CudaGraphsMode.FULL_GRAPH:
            try:
                self._full_graph_compile()
            except CUDA_GRAPH_COMPILE_ERROR_TYPES as e:
                self._raise_or_warn_no_while_loop_cuda_graphs(e)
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
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(num_runs):
                self._before_outer_loop()
                self._before_inner_loop_get_joint_output()
                self._inner_loop_step_find_next_non_blank()
                self._after_inner_loop_step()
        torch.cuda.current_stream().wait_stream(s)
        self.state.encoder_output_length.fill_(0)

    def _partial_graphs_compile(self):
        """Capture decoding stages into separate CUDA graphs."""
        stream_for_graph = torch.cuda.Stream(self.state.device)
        stream_for_graph.wait_stream(torch.cuda.default_stream(self.state.device))
        self.separate_graphs = SeparateGraphsLabelLooping()
        for graph, step_fn in (
            (self.separate_graphs.before_outer_loop, self._before_outer_loop),
            (self.separate_graphs.before_inner_loop, self._before_inner_loop_get_joint_output),
            (self.separate_graphs.inner_loop_code, self._inner_loop_step_find_next_non_blank),
            (self.separate_graphs.after_inner_loop, self._after_inner_loop_step),
        ):
            with (
                torch.cuda.stream(stream_for_graph),
                torch.inference_mode(),
                torch.cuda.graph(graph, stream=stream_for_graph, capture_error_mode="thread_local"),
            ):
                step_fn()

    @cuda_python_required
    def _full_graph_compile(self):
        """Capture full decoding loop with CUDA graph conditional nodes."""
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
            self._before_outer_loop()

            # cudaStreamGetCaptureInfo returns 5 or 6 elements depending on cuda-python version.
            capture_status, _, graph, *_ = cu_call(
                cudart.cudaStreamGetCaptureInfo(torch.cuda.current_stream(device=self.state.device).cuda_stream)
            )
            assert capture_status == cudart.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive

            (outer_loop_conditional_handle,) = cu_call(cudart.cudaGraphConditionalHandleCreate(graph, 0, 0))
            outer_loop_kernel = self._create_outer_while_loop_kernel()
            active_mask_any_ptr = np.array([self.state.active_mask_any.data_ptr()], dtype=np.uint64)
            outer_loop_args = np.array(
                [outer_loop_conditional_handle.getPtr(), active_mask_any_ptr.ctypes.data],
                dtype=np.uint64,
            )

            with with_conditional_node(
                outer_loop_kernel, outer_loop_args, outer_loop_conditional_handle, device=self.state.device
            ):
                self._before_inner_loop_get_joint_output()
                inner_while_loop_kernel = self._create_inner_while_loop_kernel()
                (inner_loop_conditional_handle,) = cu_call(cudart.cudaGraphConditionalHandleCreate(graph, 0, 0))
                advance_mask_any_ptr = np.array([self.state.advance_mask_any.data_ptr()], dtype=np.uint64)
                inner_loop_args = np.array(
                    [inner_loop_conditional_handle.getPtr(), advance_mask_any_ptr.ctypes.data],
                    dtype=np.uint64,
                )
                with with_conditional_node(
                    inner_while_loop_kernel, inner_loop_args, inner_loop_conditional_handle, device=self.state.device
                ):
                    self._inner_loop_step_find_next_non_blank()
                self._after_inner_loop_step()

    def _init_decoding_state(
        self, current_batch_size: int, prev_batched_state: Optional[BatchedLabelLoopingState] = None
    ):
        if prev_batched_state is None:
            self.state.labels.fill_(self._SOS)
            self.decoder.batch_replace_states_all(
                src_states=self.state.decoder_state_after_sos, dst_states=self.state.decoder_state
            )
            self.state.decoder_output.copy_(self.state.decoder_output_after_sos)

            for fusion_model_idx, fusion_model in enumerate(self._all_fusion_models()):
                self.state.fusion_states_list[fusion_model_idx].copy_(
                    fusion_model.get_init_states(batch_size=self.state.batch_size, bos=True)
                )
            if self._num_durations:
                self.state.time_indices.fill_(0)
        else:
            self.state.labels[:current_batch_size].copy_(prev_batched_state.labels[:current_batch_size])
            self.decoder.batch_replace_states_all(
                src_states=prev_batched_state.predictor_states,
                dst_states=self.state.decoder_state,
                batch_size=current_batch_size,
            )
            self.state.decoder_output[:current_batch_size].copy_(
                prev_batched_state.predictor_outputs[:current_batch_size]
            )
            for fusion_model_idx, fusion_model in enumerate(self._all_fusion_models()):
                self.state.fusion_states_list[fusion_model_idx][:current_batch_size].copy_(
                    prev_batched_state.fusion_states_list[fusion_model_idx][:current_batch_size]
                )
            if self._num_durations:
                self.state.time_indices[:current_batch_size].copy_(prev_batched_state.time_jumps[:current_batch_size])

    def _before_outer_loop(self):
        """Clear hypothesis storage and initialize frame indices and active mask."""
        self.state.batched_hyps.clear_()
        self.state.scores.fill_(0.0)

        if self._num_durations:
            self.state.time_indices_current_labels.copy_(self.state.time_indices)
            torch.sub(self.state.encoder_output_length, 1, out=self.state.last_timestamps)
            torch.minimum(self.state.time_indices, self.state.last_timestamps, out=self.state.safe_time_indices)
            torch.less(self.state.time_indices, self.state.encoder_output_length, out=self.state.active_mask)
            torch.any(self.state.active_mask, out=self.state.active_mask_any)
            self.state.durations.fill_(0)
        else:
            self.state.time_indices.fill_(0)
            self.state.safe_time_indices.fill_(0)
            self.state.time_indices_current_labels.fill_(0)
            torch.sub(self.state.encoder_output_length, 1, out=self.state.last_timestamps)
            torch.greater(self.state.encoder_output_length, 0, out=self.state.active_mask)
            torch.any(self.state.active_mask, out=self.state.active_mask_any)

    def _before_inner_loop_get_joint_output(self):
        """Evaluate joint network for the current step and prepare the inner blank-skipping loop."""
        num_durations = self._num_durations
        nb_slice_end = -num_durations - 1
        if num_durations:
            self.state.active_mask_prev.copy_(self.state.active_mask)

        logits = (
            self.joint.joint_after_projection(
                self.state.encoder_output_projected[self.state.batch_indices, self.state.safe_time_indices].unsqueeze(
                    1
                ),
                self.state.decoder_output,
            )
            .squeeze(1)
            .squeeze(1)
        )
        token_logits = logits[:, :-num_durations] if num_durations else logits
        torch.max(token_logits, dim=-1, out=(self.state.scores, self.state.labels))

        unbiased_logits: torch.Tensor | None = None
        if self.has_fusion_models():
            if self.state.need_unbiased_logits:
                unbiased_logits = logits.clone()
            fusion_scores_list, fusion_states_candidates_list = self.advance_fusion_models(
                fusion_states_list=self.state.fusion_states_list,
                multi_biasing_ids=self.state.multi_biasing_ids,
                float_dtype=self.state.float_dtype,
            )
            for fusion_model_idx in range(len(fusion_scores_list)):
                self.state.fusion_states_candidates_list[fusion_model_idx].copy_(
                    fusion_states_candidates_list[fusion_model_idx]
                )
                self.state.fusion_scores_list[fusion_model_idx].copy_(fusion_scores_list[fusion_model_idx])
                logits[:, :nb_slice_end] += fusion_scores_list[fusion_model_idx]
            scores_w_fusion, labels_w_fusion = logits[:, :nb_slice_end].max(dim=-1)
            torch.where(
                self.state.labels == self._blank_index, self.state.labels, labels_w_fusion, out=self.state.labels
            )
            torch.where(
                self.state.labels == self._blank_index, self.state.scores, scores_w_fusion, out=self.state.scores
            )
        elif self.state.need_unbiased_logits:
            unbiased_logits = logits

        if self.state.need_nb_logits:
            self.state.nb_logits.copy_(unbiased_logits)

        if num_durations:
            jump_durations_indices = logits[:, -num_durations:].argmax(dim=-1)
            self.state.durations.copy_(self.state.model_durations[jump_durations_indices])

        torch.eq(self.state.labels, self._blank_index, out=self.state.blank_mask)
        self.state.time_indices_current_labels.copy_(self.state.time_indices)
        if num_durations:
            self.state.durations.masked_fill_(torch.logical_and(self.state.durations == 0, self.state.blank_mask), 1)

        if self.record_all_steps:
            self.state.batched_hyps.add_results_masked_(
                active_mask=self.state.active_mask,
                labels=self.state.labels,
                time_indices=self.state.time_indices_current_labels,
                scores=self.state.scores,
                token_durations=self.state.durations if num_durations else None,
                confidence=(
                    self._get_step_confidence(logits=unbiased_logits) if self.preserve_step_confidence else None
                ),
                logits=unbiased_logits if self.preserve_logits else None,
                check_lengths=False,
            )

        if num_durations:
            self.state.time_indices.add_(self.state.durations * self.state.active_mask)
        else:
            self.state.time_indices.add_(self.state.blank_mask)
        torch.minimum(self.state.time_indices, self.state.last_timestamps, out=self.state.safe_time_indices)
        torch.less(self.state.time_indices, self.state.encoder_output_length, out=self.state.active_mask)
        torch.logical_and(self.state.active_mask, self.state.blank_mask, out=self.state.advance_mask)
        torch.any(self.state.advance_mask, out=self.state.advance_mask_any)

    def _inner_loop_step_find_next_non_blank(self):
        """Advance hypotheses still on blank by one joint evaluation."""
        num_durations = self._num_durations
        nb_slice_end = -num_durations - 1
        torch.where(
            self.state.advance_mask,
            self.state.time_indices,
            self.state.time_indices_current_labels,
            out=self.state.time_indices_current_labels,
        )
        logits = (
            self.joint.joint_after_projection(
                self.state.encoder_output_projected[self.state.batch_indices, self.state.safe_time_indices].unsqueeze(
                    1
                ),
                self.state.decoder_output,
            )
            .squeeze(1)
            .squeeze(1)
        )
        token_logits = logits[:, :-num_durations] if num_durations else logits
        more_scores, more_labels = token_logits.max(-1)

        if self.has_fusion_models():
            if self.state.need_unbiased_logits:
                unbiased_logits = logits.clone()
            for fusion_scores in self.state.fusion_scores_list:
                logits[:, :nb_slice_end] += fusion_scores
            more_scores_w_fusion, more_labels_w_fusion = logits[:, :nb_slice_end].max(dim=-1)
            torch.where(more_labels == self._blank_index, more_labels, more_labels_w_fusion, out=more_labels)
            torch.where(more_labels == self._blank_index, more_scores, more_scores_w_fusion, out=more_scores)
        elif self.state.need_unbiased_logits:
            unbiased_logits = logits

        if self.state.need_nb_logits:
            torch.where(
                self.state.advance_mask[:, None], unbiased_logits, self.state.nb_logits, out=self.state.nb_logits
            )

        if num_durations:
            jump_durations_indices = logits[:, -num_durations:].argmax(dim=-1)
            more_durations = self.state.model_durations[jump_durations_indices]

        torch.where(self.state.advance_mask, more_labels, self.state.labels, out=self.state.labels)
        torch.where(self.state.advance_mask, more_scores, self.state.scores, out=self.state.scores)

        if self.record_all_steps:
            self.state.batched_hyps.add_results_masked_(
                active_mask=self.state.advance_mask,
                labels=self.state.labels,
                time_indices=self.state.time_indices_current_labels,
                scores=self.state.scores,
                token_durations=self.state.durations if num_durations else None,
                confidence=(
                    self._get_step_confidence(logits=unbiased_logits) if self.preserve_step_confidence else None
                ),
                logits=unbiased_logits if self.preserve_logits else None,
                check_lengths=False,
            )

        torch.eq(self.state.labels, self._blank_index, out=self.state.blank_mask)
        if num_durations:
            more_durations.masked_fill_(torch.logical_and(more_durations == 0, self.state.blank_mask), 1)
            torch.where(
                self.state.advance_mask,
                self.state.time_indices + more_durations,
                self.state.time_indices,
                out=self.state.time_indices,
            )
            torch.where(self.state.advance_mask, more_durations, self.state.durations, out=self.state.durations)
        else:
            self.state.time_indices.add_(self.state.blank_mask)

        torch.minimum(self.state.time_indices, self.state.last_timestamps, out=self.state.safe_time_indices)
        torch.less(self.state.time_indices, self.state.encoder_output_length, out=self.state.active_mask)
        torch.logical_and(self.state.active_mask, self.state.blank_mask, out=self.state.advance_mask)
        torch.any(self.state.advance_mask, out=self.state.advance_mask_any)

    def _after_inner_loop_step(self):
        """Store emitted labels, update fusion and decoder states, and enforce max symbols per frame."""
        self._after_inner_loop_store_labels()
        self._after_inner_loop_select_fusion_states()
        self._after_inner_loop_get_decoder_output()
        self._after_inner_loop_force_max_symbols()

    def _after_inner_loop_store_labels(self):
        if self._num_durations:
            self.state.found_labels_mask.copy_(
                torch.logical_and(self.state.active_mask_prev, self.state.labels != self._blank_index)
            )
            found_labels_mask = self.state.found_labels_mask
        else:
            found_labels_mask = self.state.active_mask
        if not self.record_all_steps:
            self.state.batched_hyps.add_results_masked_(
                active_mask=found_labels_mask,
                labels=self.state.labels,
                time_indices=self.state.time_indices_current_labels,
                scores=self.state.scores,
                token_durations=self.state.durations if self.include_duration else None,
                confidence=(
                    self._get_step_confidence(self.state.nb_logits) if self.preserve_step_confidence else None
                ),
                logits=self.state.nb_logits if self.preserve_logits else None,
                check_lengths=False,
            )

    def _after_inner_loop_select_fusion_states(self):
        found_labels_mask = self.state.found_labels_mask if self._num_durations else self.state.active_mask
        for fusion_model_idx, fusion_states_candidates in enumerate(self.state.fusion_states_candidates_list):
            torch.where(
                found_labels_mask,
                fusion_states_candidates[self.state.batch_indices, self.state.labels * found_labels_mask],
                self.state.fusion_states_list[fusion_model_idx],
                out=self.state.fusion_states_list[fusion_model_idx],
            )

    def _after_inner_loop_get_decoder_output(self):
        found_labels_mask = self.state.found_labels_mask if self._num_durations else self.state.active_mask
        decoder_output, new_state, *_ = self.decoder.predict(
            self.state.labels.unsqueeze(1), self.state.decoder_state, add_sos=False, batch_size=self.state.batch_size
        )
        self.decoder.batch_replace_states_mask(
            src_states=new_state, dst_states=self.state.decoder_state, mask=found_labels_mask
        )
        decoder_output_projected = self.joint.project_prednet(decoder_output)
        torch.where(
            found_labels_mask.unsqueeze(-1).unsqueeze(-1),
            decoder_output_projected,
            self.state.decoder_output,
            out=self.state.decoder_output,
        )

    def _after_inner_loop_force_max_symbols(self):
        force_blank_mask = torch.logical_and(
            self.state.active_mask,
            torch.logical_and(
                torch.logical_and(
                    self.state.labels != self._blank_index,
                    self.state.batched_hyps.last_nb_timestamp_lasts >= self.max_symbols,
                ),
                self.state.batched_hyps.last_nb_timestamp == self.state.time_indices,
            ),
        )
        self.state.time_indices.add_(force_blank_mask)
        torch.minimum(self.state.time_indices, self.state.last_timestamps, out=self.state.safe_time_indices)
        torch.less(self.state.time_indices, self.state.encoder_output_length, out=self.state.active_mask)
        torch.any(self.state.active_mask, out=self.state.active_mask_any)

    def _fix_timestamps_for_iterative_decoding(
        self, current_batch_size: int, prev_batched_state: BatchedLabelLoopingState
    ):
        """Offset current chunk timestamps by the cumulative length decoded in previous chunks."""
        self.state.batched_hyps.timestamps[:current_batch_size] += prev_batched_state.decoded_lengths[
            :current_batch_size
        ].unsqueeze(1)
