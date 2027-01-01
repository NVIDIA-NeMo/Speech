# SPDX-FileCopyrightText: Copyright (c) 2020, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

# Copyright 2017 Johns Hopkins University (Shinji Watanabe)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from nemo.collections.asr.modules import rnnt_abstract
from nemo.collections.asr.parts.context_biasing import BoostingTreeModelConfig
from nemo.collections.asr.parts.submodules.ngram_lm import DEFAULT_TOKEN_OFFSET, NGramGPULanguageModel
from nemo.collections.asr.parts.submodules.rnnt_maes_batched_computer import ModifiedAESBatchedRNNTComputer
from nemo.collections.asr.parts.submodules.rnnt_malsd_batched_computer import (
    ModifiedALSDBatchedComputerBase,
    ModifiedALSDBatchedRNNTComputer,
)
from nemo.collections.asr.parts.utils.asr_confidence_utils import ConfidenceMethodConfig, ConfidenceMethodMixin
from nemo.collections.asr.parts.utils.batched_beam_decoding_utils import BlankLMScoreMode, PruningMode
from nemo.collections.asr.parts.utils.rnnt_utils import (
    HATJointOutput,
    Hypothesis,
    NBestHypotheses,
    is_prefix,
    select_k_expansions,
)
from nemo.collections.common.parts.optional_cuda_graphs import WithOptionalCudaGraphs
from nemo.core.classes import Typing, typecheck
from nemo.core.neural_types import AcousticEncodedRepresentation, HypothesisType, LengthsType, NeuralType
from nemo.utils import logging

try:
    import kenlm

    KENLM_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    KENLM_AVAILABLE = False


def pack_hypotheses(hypotheses: List[Hypothesis]) -> List[Hypothesis]:
    """Convert hypothesis token sequences to tensors, move decoder states to CPU, and strip leading ``<sos>``."""
    for hyp in hypotheses:
        hyp.y_sequence = torch.tensor(hyp.y_sequence, dtype=torch.long)

        if hyp.dec_state is not None:
            hyp.dec_state = _states_to_device(hyp.dec_state)

        if hyp.timestamp is not None and len(hyp.timestamp) > 0 and hyp.timestamp[0] == -1:
            hyp.timestamp = hyp.timestamp[1:]
            hyp.y_sequence = hyp.y_sequence[1:]

    return hypotheses


class _BeamTransducerInferBase(Typing):
    """Shared base class for sample-level transducer beam search decoders (RNN-T and TDT)."""

    hat_subtract_ilm: bool = False

    @property
    def input_types(self):
        """Returns definitions of module input ports."""
        return {
            "encoder_output": NeuralType(('B', 'D', 'T'), AcousticEncodedRepresentation()),
            "encoded_lengths": NeuralType(tuple('B'), LengthsType()),
            "partial_hypotheses": [NeuralType(elements_type=HypothesisType(), optional=True)],  # must always be last
        }

    @property
    def output_types(self):
        """Returns definitions of module output ports."""
        return {"predictions": [NeuralType(elements_type=HypothesisType())]}

    def _init_beam_common(
        self,
        decoder_model: rnnt_abstract.AbstractRNNTDecoder,
        joint_model: rnnt_abstract.AbstractRNNTJoint,
        beam_size: int,
        search_type: str,
        score_norm: bool,
        return_best_hypothesis: bool,
        softmax_temperature: float,
        preserve_alignments: bool,
    ):
        self.decoder = decoder_model
        self.joint = joint_model
        self.blank = decoder_model.blank_idx
        self.vocab_size = decoder_model.vocab_size
        self.search_type = search_type
        self.return_best_hypothesis = return_best_hypothesis
        self.beam_size = beam_size
        self.score_norm = score_norm
        self.max_candidates = beam_size
        self.softmax_temperature = softmax_temperature
        self.preserve_alignments = preserve_alignments
        self.token_offset = 0

    def _warn_unsupported_options(
        self,
        max_symbols_per_step: Optional[int],
        allow_cuda_graphs: bool,
        pruning_mode: Optional[str],
        blank_lm_score_mode: Optional[str],
        strategies: List[str],
        strategies_batch: List[str],
        enable_per_stream_biasing: bool = False,
    ):
        if max_symbols_per_step is not None:
            logging.warning(
                f"Not supported parameter `max_symbols_per_step` for decoding strategy {self.search_algorithm}"
            )
        if allow_cuda_graphs:
            logging.warning(
                f"Cuda Graphs are not supported for the decoding strategy {self.search_algorithm}. "
                "Decoding will proceed without Cuda Graphs."
            )
        if enable_per_stream_biasing:
            logging.warning(
                f"Per-stream biasing is not supported for the decoding strategy {self.search_algorithm}. "
                "Use `malsd_batch` beam search instead."
            )
        if (pruning_mode, blank_lm_score_mode) != ("early", "no_score"):
            logging.warning(
                f"Decoding strategies {strategies} support early pruning and the 'no_score' blank scoring mode. "
                f"Please choose a strategy from {strategies_batch} for {pruning_mode} pruning "
                f"and {blank_lm_score_mode} blank scoring mode."
            )

    def _validate_maes_params(
        self,
        maes_num_steps: int,
        maes_prefix_alpha: int,
        maes_expansion_beta: int,
        maes_expansion_gamma: float,
        min_maes_steps: int,
    ):
        self.maes_num_steps = int(maes_num_steps)
        self.maes_prefix_alpha = int(maes_prefix_alpha)
        self.maes_expansion_beta = int(maes_expansion_beta)
        self.maes_expansion_gamma = float(maes_expansion_gamma)
        self.max_candidates += maes_expansion_beta

        if self.maes_prefix_alpha < 0:
            raise ValueError("`maes_prefix_alpha` must be a positive integer.")
        if self.vocab_size < self.beam_size + maes_expansion_beta:
            raise ValueError(
                f"beam_size ({self.beam_size}) + expansion_beta ({maes_expansion_beta}) "
                f"should be smaller or equal to vocabulary size ({self.vocab_size})."
            )
        if self.maes_num_steps < min_maes_steps:
            raise ValueError(f"`maes_num_steps` must be greater than {min_maes_steps - 1}.")

    @typecheck()
    def __call__(
        self,
        encoder_output: torch.Tensor,
        encoded_lengths: torch.Tensor,
        partial_hypotheses: Optional[List[Hypothesis]] = None,
    ) -> Tuple[List[Union[Hypothesis, NBestHypotheses]]]:
        """Run beam search independently over each sample in the batch.

        Args:
            encoder_output: Encoded acoustic features of shape ``(B, D, T)``.
            encoded_lengths: Valid frame lengths of shape ``(B,)``.
            partial_hypotheses: Optional starting hypotheses per sample.

        Returns:
            Single-element tuple containing a list of best ``Hypothesis`` (when
            ``return_best_hypothesis=True``) or ``NBestHypotheses`` (sorted best-first).
        """
        decoder_training_state = self.decoder.training
        joint_training_state = self.joint.training

        return_hat_ilm_default = False
        if self.hat_subtract_ilm:
            assert hasattr(self.joint, "return_hat_ilm")
            return_hat_ilm_default = self.joint.return_hat_ilm
            self.joint.return_hat_ilm = self.hat_subtract_ilm

        with torch.inference_mode():
            encoder_output = encoder_output.transpose(1, 2)  # (B, T, D)

            self.decoder.eval()
            self.joint.eval()

            hypotheses = []
            with tqdm(
                range(encoder_output.size(0)),
                desc='Beam search progress:',
                total=encoder_output.size(0),
                unit='sample',
            ) as idx_gen:
                dtype = next(self.joint.parameters()).dtype

                for batch_idx in idx_gen:
                    inseq = encoder_output[batch_idx : batch_idx + 1, : encoded_lengths[batch_idx], :]  # [1, T, D]
                    logitlen = encoded_lengths[batch_idx]

                    if inseq.dtype != dtype:
                        inseq = inseq.to(dtype=dtype)

                    partial_hypothesis = partial_hypotheses[batch_idx] if partial_hypotheses is not None else None
                    nbest_hyps = self.search_algorithm(inseq, logitlen, partial_hypotheses=partial_hypothesis)
                    nbest_hyps = pack_hypotheses(nbest_hyps)

                    if self.return_best_hypothesis:
                        hypotheses.append(nbest_hyps[0])
                    else:
                        hypotheses.append(NBestHypotheses(nbest_hyps))

        self.decoder.train(decoder_training_state)
        self.joint.train(joint_training_state)
        if self.hat_subtract_ilm:
            self.joint.return_hat_ilm = return_hat_ilm_default

        return (hypotheses,)

    def sort_nbest(self, hyps: List[Hypothesis]) -> List[Hypothesis]:
        """Sort hypotheses descending by length-normalized score (if ``score_norm``) or raw score."""
        if self.score_norm:
            return sorted(hyps, key=lambda x: x.score / len(x.y_sequence), reverse=True)
        return sorted(hyps, key=lambda x: x.score, reverse=True)

    def compute_ngram_score(self, current_lm_state: "kenlm.State", label: int) -> Tuple[float, "kenlm.State"]:
        """Compute natural-log KenLM score and updated LM state for ``label``."""
        token_str = chr(label + self.token_offset) if self.token_offset else str(label)
        next_state = kenlm.State()
        lm_score = self.ngram_lm.BaseScore(current_lm_state, token_str, next_state)
        lm_score *= 1.0 / np.log10(np.e)
        return lm_score, next_state

    def set_decoding_type(self, decoding_type: str):
        """Set token offset for KenLM scoring (uses ``DEFAULT_TOKEN_OFFSET`` for subword models)."""
        if decoding_type == 'subword':
            self.token_offset = DEFAULT_TOKEN_OFFSET


class BeamRNNTInfer(_BeamTransducerInferBase):
    """Sample-level beam search decoder for RNN-T models (ported from ESPNet).

    Supports ``default`` (basic beam search), ``tsd`` (Time Synchronous Decoding), ``alsd``
    (Alignment-Length Synchronous Decoding), and ``maes`` (Modified Adaptive Expansion Search,
    with optional KenLM shallow fusion and HAT ILM subtraction). When ``beam_size == 1``,
    falls back to ``greedy_search``.
    """

    def __init__(
        self,
        decoder_model: rnnt_abstract.AbstractRNNTDecoder,
        joint_model: rnnt_abstract.AbstractRNNTJoint,
        beam_size: int,
        search_type: str = 'default',
        score_norm: bool = True,
        return_best_hypothesis: bool = True,
        tsd_max_sym_exp_per_step: Optional[int] = 50,
        alsd_max_target_len: Union[int, float] = 1.0,
        nsc_max_timesteps_expansion: int = 1,
        nsc_prefix_alpha: int = 1,
        maes_num_steps: int = 2,
        maes_prefix_alpha: int = 1,
        maes_expansion_gamma: float = 2.3,
        maes_expansion_beta: int = 2,
        language_model: Optional[Dict[str, Any]] = None,
        softmax_temperature: float = 1.0,
        preserve_alignments: bool = False,
        ngram_lm_model: Optional[str] = None,
        ngram_lm_alpha: float = 0.0,
        hat_subtract_ilm: bool = False,
        hat_ilm_weight: float = 0.0,
        max_symbols_per_step: Optional[int] = None,
        blank_lm_score_mode: Optional[str] = "no_score",
        pruning_mode: Optional[str] = "early",
        allow_cuda_graphs: bool = False,
        enable_per_stream_biasing: bool = False,
    ):
        if beam_size < 1:
            raise ValueError("Beam search size cannot be less than 1!")

        self._init_beam_common(
            decoder_model=decoder_model,
            joint_model=joint_model,
            beam_size=beam_size,
            search_type=search_type,
            score_norm=score_norm,
            return_best_hypothesis=return_best_hypothesis,
            softmax_temperature=softmax_temperature,
            preserve_alignments=preserve_alignments,
        )

        if self.beam_size == 1:
            logging.info("Beam size of 1 was used, switching to sample level `greedy_search`")
            self.search_algorithm = self.greedy_search
        elif search_type == "default":
            self.search_algorithm = self.default_beam_search
        elif search_type == "tsd":
            self.search_algorithm = self.time_sync_decoding
        elif search_type == "alsd":
            self.search_algorithm = self.align_length_sync_decoding
        elif search_type == "nsc":
            raise NotImplementedError("`nsc` (Constrained Beam Search) has not been implemented.")
        elif search_type == "maes":
            self.search_algorithm = self.modified_adaptive_expansion_search
        else:
            raise NotImplementedError(
                f"The search type ({search_type}) supplied is not supported!\n"
                f"Please use one of : (default, tsd, alsd, nsc)"
            )

        self._warn_unsupported_options(
            max_symbols_per_step=max_symbols_per_step,
            allow_cuda_graphs=allow_cuda_graphs,
            pruning_mode=pruning_mode,
            blank_lm_score_mode=blank_lm_score_mode,
            strategies=["default", "tsd", "alsd", "maes", "nsc"],
            strategies_batch=["maes_batch", "malsd_batch"],
            enable_per_stream_biasing=enable_per_stream_biasing,
        )

        if tsd_max_sym_exp_per_step is None:
            tsd_max_sym_exp_per_step = -1

        if search_type in ['tsd', 'alsd', 'nsc'] and not self.decoder.blank_as_pad:
            raise ValueError(
                f"Search type was chosen as '{search_type}', however the decoder module provided "
                f"does not support the `blank` token as a pad value. {search_type} requires "
                f"the blank token as pad value support in order to perform batched beam search."
                f"Please chose one of the other beam search methods, or re-train your model "
                f"with this support."
            )

        self.tsd_max_symmetric_expansion_per_step = tsd_max_sym_exp_per_step
        self.alsd_max_target_length = alsd_max_target_len
        self.nsc_max_timesteps_expansion = nsc_max_timesteps_expansion
        self.nsc_prefix_alpha = int(nsc_prefix_alpha)
        self.maes_prefix_alpha = int(maes_prefix_alpha)
        self.maes_num_steps = int(maes_num_steps)
        self.maes_expansion_gamma = float(maes_expansion_gamma)
        self.maes_expansion_beta = int(maes_expansion_beta)

        if self.search_type == 'maes':
            self._validate_maes_params(
                maes_num_steps=maes_num_steps,
                maes_prefix_alpha=maes_prefix_alpha,
                maes_expansion_beta=maes_expansion_beta,
                maes_expansion_gamma=maes_expansion_gamma,
                min_maes_steps=2,
            )

        if softmax_temperature != 1.0 and language_model is not None:
            logging.warning(
                "Softmax temperature is not supported with LM decoding.Setting softmax-temperature value to 1.0."
            )
            self.softmax_temperature = 1.0
        self.language_model = language_model

        if ngram_lm_model:
            self.ngram_lm = ngram_lm_model
            self.ngram_lm_alpha = ngram_lm_alpha
        else:
            self.ngram_lm = None

        if hat_subtract_ilm:
            assert hasattr(self.joint, "return_hat_ilm")
            assert search_type == "maes"
        self.hat_subtract_ilm = hat_subtract_ilm
        self.hat_ilm_weight = hat_ilm_weight

    def _advance_alignment_timestep(self, hyps: List[Hypothesis]):
        """Append a new frame alignment buffer for every hypothesis whose last emission was blank."""
        for hyp in hyps:
            _, label = hyp.alignments[-1][-1]
            if int(label) == self.blank:
                hyp.alignments.append([])

    def _strip_trailing_empty_alignments(self, hyps: List[Hypothesis]):
        """Drop trailing empty frame alignment buffers from completed hypotheses."""
        for hyp in hyps:
            if len(hyp.alignments[-1]) == 0:
                del hyp.alignments[-1]

    def greedy_search(
        self, h: torch.Tensor, encoded_lengths: torch.Tensor, partial_hypotheses: Optional[Hypothesis] = None
    ) -> List[Hypothesis]:
        """Stateful 1-best greedy search used when ``beam_size == 1``."""
        alignments = [[]] if self.preserve_alignments else None
        dec_state = self.decoder.initialize_state(h)
        hyp = Hypothesis(
            score=0.0, y_sequence=[self.blank], dec_state=dec_state, timestamp=[-1], length=encoded_lengths
        )

        if partial_hypotheses is not None and len(partial_hypotheses.y_sequence) > 0:
            hyp.y_sequence = [int(partial_hypotheses.y_sequence[-1].cpu().numpy())]
            hyp.dec_state = _states_to_device(partial_hypotheses.dec_state, h.device)

        cache = {}
        y, state, _ = self.decoder.score_hypothesis(hyp, cache)

        for i in range(int(encoded_lengths)):
            hi = h[:, i : i + 1, :]  # [1, 1, D]
            not_blank = True
            symbols_added = 0

            # TODO: Figure out how to remove this hard coding afterwords
            while not_blank and (symbols_added < 5):
                ytu = torch.log_softmax(self.joint.joint(hi, y) / self.softmax_temperature, dim=-1)
                ytu = ytu[0, 0, 0, :]  # [V + 1]

                if ytu.dtype != torch.float32:
                    ytu = ytu.float()

                logp, pred = torch.max(ytu, dim=-1)
                pred = pred.item()

                if self.preserve_alignments:
                    alignments[-1].append((ytu.to('cpu'), torch.tensor(pred, dtype=torch.int32)))

                if pred == self.blank:
                    not_blank = False
                    if self.preserve_alignments:
                        alignments.append([])
                else:
                    hyp.y_sequence.append(int(pred))
                    hyp.score += float(logp)
                    hyp.dec_state = state
                    hyp.timestamp.append(i)
                    y, state, _ = self.decoder.score_hypothesis(hyp, cache)
                symbols_added += 1

        if self.preserve_alignments:
            if len(alignments[-1]) == 0:
                del alignments[-1]
        hyp.alignments = alignments

        if partial_hypotheses is not None:
            hyp.y_sequence = hyp.y_sequence[1:]

        return [hyp]

    def default_beam_search(
        self, h: torch.Tensor, encoded_lengths: torch.Tensor, partial_hypotheses: Optional[Hypothesis] = None
    ) -> List[Hypothesis]:
        """Default sample-level RNN-T beam search."""
        beam = min(self.beam_size, self.vocab_size)
        beam_k = min(beam, (self.vocab_size - 1))
        blank_tensor = torch.tensor([self.blank], device=h.device, dtype=torch.long)

        ids = list(range(self.vocab_size + 1))
        ids.remove(self.blank)
        index_incr = 1 if self.blank == 0 else 0

        dec_state = self.decoder.initialize_state(h)
        kept_hyps = [Hypothesis(score=0.0, y_sequence=[self.blank], dec_state=dec_state, timestamp=[-1], length=0)]
        cache = {}

        if partial_hypotheses is not None and len(partial_hypotheses.y_sequence) > 0:
            kept_hyps[0].y_sequence = [int(partial_hypotheses.y_sequence[-1].cpu().numpy())]
            kept_hyps[0].dec_state = _states_to_device(partial_hypotheses.dec_state, h.device)

        if self.preserve_alignments:
            kept_hyps[0].alignments = [[]]

        for i in range(int(encoded_lengths)):
            hi = h[:, i : i + 1, :]  # [1, 1, D]
            hyps = kept_hyps
            kept_hyps = []

            while True:
                max_hyp = max(hyps, key=lambda x: x.score)
                hyps.remove(max_hyp)

                y, state, _ = self.decoder.score_hypothesis(max_hyp, cache)  # [1, 1, D]
                ytu = torch.log_softmax(self.joint.joint(hi, y) / self.softmax_temperature, dim=-1)[0, 0, 0, :]

                if self.preserve_alignments:
                    logprobs = ytu.cpu().clone()

                top_k = ytu[ids].topk(beam_k, dim=-1)
                ytu = (
                    torch.cat((top_k[0], ytu[self.blank].unsqueeze(0))),
                    torch.cat((top_k[1] + index_incr, blank_tensor)),
                )

                for logp, k in zip(*ytu):
                    new_hyp = Hypothesis(
                        score=(max_hyp.score + float(logp)),
                        y_sequence=max_hyp.y_sequence[:],
                        dec_state=max_hyp.dec_state,
                        lm_state=max_hyp.lm_state,
                        timestamp=max_hyp.timestamp[:],
                        length=encoded_lengths,
                    )
                    if self.preserve_alignments:
                        new_hyp.alignments = copy.deepcopy(max_hyp.alignments)

                    if k == self.blank:
                        kept_hyps.append(new_hyp)
                    else:
                        new_hyp.dec_state = state
                        new_hyp.y_sequence.append(int(k))
                        new_hyp.timestamp.append(i)
                        hyps.append(new_hyp)

                    if self.preserve_alignments:
                        label = self.blank if k == self.blank else new_hyp.y_sequence[-1]
                        new_hyp.alignments[-1].append((logprobs.clone(), torch.tensor(label, dtype=torch.int32)))

                hyps_max = float(max(hyps, key=lambda x: x.score).score)
                kept_most_prob = sorted(
                    [hyp for hyp in kept_hyps if hyp.score > hyps_max],
                    key=lambda x: x.score,
                )

                if len(kept_most_prob) >= beam:
                    if self.preserve_alignments:
                        for kept_h in kept_most_prob:
                            kept_h.alignments.append([])
                    kept_hyps = kept_most_prob
                    break

        if self.preserve_alignments:
            self._strip_trailing_empty_alignments(kept_hyps)

        if partial_hypotheses is not None:
            for hyp in kept_hyps:
                if hyp.y_sequence[0] == partial_hypotheses.y_sequence[-1] and len(hyp.y_sequence) > 1:
                    hyp.y_sequence = hyp.y_sequence[1:]

        return self.sort_nbest(kept_hyps)

    def time_sync_decoding(
        self, h: torch.Tensor, encoded_lengths: torch.Tensor, partial_hypotheses: Optional[Hypothesis] = None
    ) -> List[Hypothesis]:
        """Time synchronous beam search (https://ieeexplore.ieee.org/document/9053040)."""
        if partial_hypotheses is not None:
            raise NotImplementedError("`partial_hypotheses` support is not supported")

        ids = list(range(self.vocab_size + 1))
        ids.remove(self.blank)
        index_incr = 1 if self.blank == 0 else 0

        beam = min(self.beam_size, self.vocab_size)
        beam_state = self.decoder.initialize_state(torch.zeros(beam, device=h.device, dtype=h.dtype))

        B = [
            Hypothesis(
                y_sequence=[self.blank],
                score=0.0,
                dec_state=self.decoder.batch_select_state(beam_state, 0),
                timestamp=[-1],
                length=0,
            )
        ]
        cache = {}
        if self.preserve_alignments:
            B[0].alignments = [[]]

        for i in range(int(encoded_lengths)):
            h_enc = h[:, i : i + 1, :]
            A = []
            C = B

            for v in range(self.tsd_max_symmetric_expansion_per_step):
                D = []
                beam_y, beam_state = self.decoder.batch_score_hypothesis(C, cache)
                beam_logp = torch.log_softmax(
                    self.joint.joint(h_enc, torch.stack(beam_y)) / self.softmax_temperature, dim=-1
                )[:, 0, 0, :]
                beam_topk = beam_logp[:, ids].topk(beam, dim=-1)

                seq_A = [hyp.y_sequence for hyp in A]
                for j, hyp in enumerate(C):
                    if hyp.y_sequence not in seq_A:
                        _temp_hyp = Hypothesis(
                            score=(hyp.score + float(beam_logp[j, self.blank])),
                            y_sequence=hyp.y_sequence[:],
                            dec_state=hyp.dec_state,
                            lm_state=hyp.lm_state,
                            timestamp=hyp.timestamp[:],
                            length=encoded_lengths,
                        )
                        if self.preserve_alignments:
                            _temp_hyp.alignments = copy.deepcopy(hyp.alignments)
                            _temp_hyp.alignments[-1].append(
                                (beam_logp[j].clone(), torch.tensor(self.blank, dtype=torch.int32)),
                            )
                        A.append(_temp_hyp)
                    else:
                        dict_pos = seq_A.index(hyp.y_sequence)
                        A[dict_pos].score = np.logaddexp(
                            A[dict_pos].score, (hyp.score + float(beam_logp[j, self.blank]))
                        )

                if v < self.tsd_max_symmetric_expansion_per_step:
                    for j, hyp in enumerate(C):
                        for logp, k in zip(beam_topk[0][j], beam_topk[1][j] + index_incr):
                            new_hyp = Hypothesis(
                                score=(hyp.score + float(logp)),
                                y_sequence=(hyp.y_sequence + [int(k)]),
                                dec_state=beam_state[j],
                                lm_state=hyp.lm_state,
                                timestamp=hyp.timestamp[:] + [i],
                                length=encoded_lengths,
                            )
                            if self.preserve_alignments:
                                new_hyp.alignments = copy.deepcopy(hyp.alignments)
                                new_hyp.alignments[-1].append(
                                    (beam_topk[0].clone().cpu(), torch.tensor(k, dtype=torch.int32)),
                                )
                            D.append(new_hyp)

                C = sorted(D, key=lambda x: x.score, reverse=True)[:beam]
                if self.preserve_alignments:
                    self._advance_alignment_timestep(C)

            B = sorted(A, key=lambda x: x.score, reverse=True)[:beam]
            if self.preserve_alignments:
                self._advance_alignment_timestep(B)

        if self.preserve_alignments:
            self._strip_trailing_empty_alignments(B)

        return self.sort_nbest(B)

    def align_length_sync_decoding(
        self, h: torch.Tensor, encoded_lengths: torch.Tensor, partial_hypotheses: Optional[Hypothesis] = None
    ) -> List[Hypothesis]:
        """Alignment-length synchronous beam search (https://ieeexplore.ieee.org/document/9053040)."""
        # Local import avoids circular import between rnnt.py and rnnt_beam_decoding.py.
        from nemo.collections.asr.modules.rnnt import RNNTDecoder, StatelessTransducerDecoder

        if partial_hypotheses is not None:
            raise NotImplementedError("`partial_hypotheses` support is not supported")

        ids = list(range(self.vocab_size + 1))
        ids.remove(self.blank)
        index_incr = 1 if self.blank == 0 else 0

        beam = min(self.beam_size, self.vocab_size)
        h = h[0]  # [T, D]
        h_length = int(encoded_lengths)
        beam_state = self.decoder.initialize_state(torch.zeros(beam, device=h.device, dtype=h.dtype))
        beam_state = [self.decoder.batch_select_state(beam_state, 0)]

        if type(self.alsd_max_target_length) == float:
            u_max = int(self.alsd_max_target_length * h_length)
        else:
            u_max = int(self.alsd_max_target_length)

        B = [Hypothesis(y_sequence=[self.blank], score=0.0, dec_state=beam_state[0], timestamp=[-1], length=0)]
        if self.preserve_alignments:
            B[0].alignments = [[]]

        final = []
        cache = {}

        for i in range(h_length + u_max):
            A = []
            B_ = []
            h_states = []
            batch_ids = list(range(len(B)))
            batch_removal_ids = []

            for bid, hyp in enumerate(B):
                t = i - (len(hyp.y_sequence) - 1)
                if t > (h_length - 1):
                    batch_removal_ids.append(bid)
                    continue
                B_.append(hyp)
                h_states.append((t, h[t]))

            if B_:
                sub_batch_ids = None
                if len(B_) != beam:
                    sub_batch_ids = batch_ids
                    for rem_id in batch_removal_ids:
                        sub_batch_ids.remove(rem_id)
                    if not isinstance(self.decoder, (RNNTDecoder, StatelessTransducerDecoder)):
                        raise NotImplementedError("Unknown decoder type.")

                beam_y, beam_state_ = self.decoder.batch_score_hypothesis(B_, cache)

                if sub_batch_ids is not None:
                    if not isinstance(self.decoder, (RNNTDecoder, StatelessTransducerDecoder)):
                        raise NotImplementedError("Unknown decoder type.")
                    for index, sub_batch_id in enumerate(sub_batch_ids):
                        beam_state[sub_batch_id] = beam_state_[index]
                else:
                    beam_state = beam_state_

                h_enc = torch.stack([hs[1] for hs in h_states]).unsqueeze(1)  # [B=beam, T=1, D]
                beam_logp = torch.log_softmax(
                    self.joint.joint(h_enc, torch.stack(beam_y)) / self.softmax_temperature, dim=-1
                )[:, 0, 0, :]
                beam_topk = beam_logp[:, ids].topk(beam, dim=-1)

                for j, hyp in enumerate(B_):
                    new_hyp = Hypothesis(
                        score=(hyp.score + float(beam_logp[j, self.blank])),
                        y_sequence=hyp.y_sequence[:],
                        dec_state=hyp.dec_state,
                        lm_state=hyp.lm_state,
                        timestamp=hyp.timestamp[:],
                        length=i,
                    )
                    if self.preserve_alignments:
                        new_hyp.alignments = copy.deepcopy(hyp.alignments)
                        new_hyp.alignments[-1].append(
                            (beam_logp[j].clone().cpu(), torch.tensor(self.blank, dtype=torch.int32))
                        )
                    A.append(new_hyp)

                    if h_states[j][0] == (h_length - 1):
                        final.append(new_hyp)

                    h_states_idx = sub_batch_ids[j] if sub_batch_ids is not None else j
                    for logp, k in zip(beam_topk[0][j], beam_topk[1][j] + index_incr):
                        new_hyp = Hypothesis(
                            score=(hyp.score + float(logp)),
                            y_sequence=(hyp.y_sequence[:] + [int(k)]),
                            dec_state=beam_state[h_states_idx],
                            lm_state=hyp.lm_state,
                            timestamp=hyp.timestamp[:] + [i],
                            length=i,
                        )
                        if self.preserve_alignments:
                            new_hyp.alignments = copy.deepcopy(hyp.alignments)
                            new_hyp.alignments[-1].append(
                                (beam_logp[j].clone().cpu(), torch.tensor(new_hyp.y_sequence[-1], dtype=torch.int32))
                            )
                        A.append(new_hyp)

                B = sorted(A, key=lambda x: x.score, reverse=True)[:beam]
                B = self.recombine_hypotheses(B)
                if self.preserve_alignments:
                    self._advance_alignment_timestep(B)

            elif len(batch_ids) == len(batch_removal_ids):
                break

        if final:
            if self.preserve_alignments:
                self._strip_trailing_empty_alignments(final)
            return self.sort_nbest(final)

        if self.preserve_alignments:
            self._strip_trailing_empty_alignments(B)
        return B

    def modified_adaptive_expansion_search(
        self, h: torch.Tensor, encoded_lengths: torch.Tensor, partial_hypotheses: Optional[Hypothesis] = None
    ) -> List[Hypothesis]:
        """Modified Adaptive Expansion Search (https://ieeexplore.ieee.org/document/9250505)."""
        if partial_hypotheses is not None:
            raise NotImplementedError("`partial_hypotheses` support is not supported")

        h = h[0]  # [T, D]
        beam = min(self.beam_size, self.vocab_size)
        beam_state = self.decoder.initialize_state(torch.zeros(1, device=h.device, dtype=h.dtype))

        init_tokens = [
            Hypothesis(
                y_sequence=[self.blank],
                score=0.0,
                dec_state=self.decoder.batch_select_state(beam_state, 0),
                timestamp=[-1],
                length=0,
            )
        ]
        cache = {}
        if self.preserve_alignments:
            init_tokens[0].alignments = [[]]

        beam_dec_out, beam_state = self.decoder.batch_score_hypothesis(init_tokens, cache)
        state = beam_state[0]

        if self.ngram_lm:
            init_lm_state = kenlm.State()
            self.ngram_lm.BeginSentenceWrite(init_lm_state)

        if self.language_model is not None:
            raise NotImplementedError()

        kept_hyps = [
            Hypothesis(
                y_sequence=[self.blank],
                score=0.0,
                dec_state=state,
                dec_out=[beam_dec_out[0]],
                lm_state=None,
                lm_scores=None,
                timestamp=[-1],
                length=0,
            )
        ]
        if self.ngram_lm:
            kept_hyps[0].ngram_lm_state = init_lm_state
        if self.preserve_alignments:
            kept_hyps[0].alignments = [[]]

        for t in range(encoded_lengths):
            beam_enc_out = h[t : t + 1].unsqueeze(0)  # [1, 1, D]
            hyps = self.prefix_search(
                sorted(kept_hyps, key=lambda x: len(x.y_sequence), reverse=True),
                beam_enc_out,
                prefix_alpha=self.maes_prefix_alpha,
            )
            kept_hyps = []

            list_b = []
            duplication_check = [hyp.y_sequence for hyp in hyps]

            for n in range(self.maes_num_steps):
                beam_dec_out = torch.stack([hyp.dec_out[-1] for hyp in hyps])  # [H, 1, D]
                ytm, ilm_ytm = self.resolve_joint_output(beam_enc_out, beam_dec_out)
                beam_logp, beam_idx = ytm.topk(self.max_candidates, dim=-1)
                beam_logp = beam_logp[:, 0, 0, :]
                beam_idx = beam_idx[:, 0, 0, :]

                k_expansions = select_k_expansions(
                    hyps, beam_idx, beam_logp, self.maes_expansion_gamma, self.maes_expansion_beta
                )

                list_exp = []
                for i, hyp in enumerate(hyps):
                    for k, new_score in k_expansions[i]:
                        new_hyp = Hypothesis(
                            y_sequence=hyp.y_sequence[:],
                            score=new_score,
                            dec_out=hyp.dec_out[:],
                            dec_state=hyp.dec_state,
                            lm_state=hyp.lm_state,
                            lm_scores=hyp.lm_scores,
                            timestamp=hyp.timestamp[:],
                            length=t,
                        )
                        if self.ngram_lm:
                            new_hyp.ngram_lm_state = hyp.ngram_lm_state

                        if k == self.blank:
                            list_b.append(new_hyp)
                        elif (new_hyp.y_sequence + [int(k)]) not in duplication_check:
                            new_hyp.y_sequence.append(int(k))
                            new_hyp.timestamp.append(t)

                            if self.ngram_lm:
                                lm_score, new_hyp.ngram_lm_state = self.compute_ngram_score(hyp.ngram_lm_state, int(k))
                                new_hyp.score += self.ngram_lm_alpha * lm_score
                                if self.hat_subtract_ilm:
                                    new_hyp.score -= float(self.hat_ilm_weight * ilm_ytm[i, 0, 0, k])

                            list_exp.append(new_hyp)

                        if self.preserve_alignments:
                            new_hyp.alignments = copy.deepcopy(hyp.alignments)
                            label = self.blank if k == self.blank else new_hyp.y_sequence[-1]
                            new_hyp.alignments[-1].append(
                                (beam_logp[i].clone().cpu(), torch.tensor(label, dtype=torch.int32)),
                            )

                if not list_exp:
                    kept_hyps = sorted(list_b, key=lambda x: x.score, reverse=True)[:beam]
                    if self.preserve_alignments:
                        self._advance_alignment_timestep(kept_hyps)
                    break

                beam_dec_out, beam_state = self.decoder.batch_score_hypothesis(list_exp, cache)

                if n < (self.maes_num_steps - 1):
                    for i, hyp in enumerate(list_exp):
                        hyp.dec_out.append(beam_dec_out[i])
                        hyp.dec_state = beam_state[i]
                    hyps = list_exp[:]
                    if self.preserve_alignments:
                        self._advance_alignment_timestep(hyps)
                else:
                    beam_logp, _ = self.resolve_joint_output(beam_enc_out, torch.stack(beam_dec_out))
                    beam_logp = beam_logp[:, 0, 0, :]
                    for i, hyp in enumerate(list_exp):
                        hyp.score += float(beam_logp[i, self.blank])
                        hyp.dec_out.append(beam_dec_out[i])
                        hyp.dec_state = beam_state[i]

                    kept_hyps = sorted(list_b + list_exp, key=lambda x: x.score, reverse=True)[:beam]
                    if self.preserve_alignments:
                        self._advance_alignment_timestep(kept_hyps)

        if self.preserve_alignments:
            self._strip_trailing_empty_alignments(kept_hyps)

        return self.sort_nbest(kept_hyps)

    def recombine_hypotheses(self, hypotheses: List[Hypothesis]) -> List[Hypothesis]:
        """Recombine hypotheses with identical token sequences by log-adding their scores."""
        final = []
        for hyp in hypotheses:
            seq_final = [f.y_sequence for f in final if f.y_sequence]
            if hyp.y_sequence in seq_final:
                seq_pos = seq_final.index(hyp.y_sequence)
                final[seq_pos].score = np.logaddexp(final[seq_pos].score, hyp.score)
            else:
                final.append(hyp)
        return final

    def resolve_joint_output(self, enc_out: torch.Tensor, dec_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(logprobs, ilm_logprobs)`` for standard RNN-T and HAT joint outputs."""
        joint_output = self.joint.joint(enc_out, dec_out)
        if torch.is_tensor(joint_output):
            return torch.log_softmax(joint_output / self.softmax_temperature, dim=-1), None
        if self.hat_subtract_ilm and isinstance(joint_output, HATJointOutput):
            return joint_output.hat_logprobs, joint_output.ilm_logprobs
        raise TypeError(
            f"Joint output ({type(joint_output)}) must be torch.Tensor or HATJointOutput in case of HAT joint"
        )

    def _score_prefix_token(
        self,
        enc_out: torch.Tensor,
        dec_out: torch.Tensor,
        token: int,
        lm_state: Optional["kenlm.State"],
    ) -> Tuple[float, Optional["kenlm.State"]]:
        logp, ilm_logp = self.resolve_joint_output(enc_out, dec_out)
        score = float(logp[0, 0, 0, token])
        next_state = lm_state
        if self.ngram_lm:
            lm_score, next_state = self.compute_ngram_score(lm_state, int(token))
            score += self.ngram_lm_alpha * lm_score
            if self.hat_subtract_ilm:
                score -= self.hat_ilm_weight * float(ilm_logp[0, 0, token])
        return score, next_state

    def prefix_search(
        self, hypotheses: List[Hypothesis], enc_out: torch.Tensor, prefix_alpha: int
    ) -> List[Hypothesis]:
        """Prefix search for NSC and mAES strategies (https://arxiv.org/pdf/1211.3711.pdf)."""
        for j, hyp_j in enumerate(hypotheses[:-1]):
            for hyp_i in hypotheses[(j + 1) :]:
                curr_id = len(hyp_j.y_sequence)
                pref_id = len(hyp_i.y_sequence)

                if is_prefix(hyp_j.y_sequence, hyp_i.y_sequence) and (curr_id - pref_id) <= prefix_alpha:
                    delta, next_state = self._score_prefix_token(
                        enc_out, hyp_i.dec_out[-1], hyp_j.y_sequence[pref_id], hyp_i.ngram_lm_state
                    )
                    curr_score = hyp_i.score + delta

                    for k in range(pref_id, (curr_id - 1)):
                        delta, next_state = self._score_prefix_token(
                            enc_out, hyp_j.dec_out[k], hyp_j.y_sequence[k + 1], next_state
                        )
                        curr_score += delta

                    hyp_j.score = np.logaddexp(hyp_j.score, curr_score)

        return hypotheses


class _BeamBatchedTransducerInferBase(Typing, ConfidenceMethodMixin, WithOptionalCudaGraphs):
    """Shared base class for batched transducer beam search decoders (RNN-T and TDT)."""

    @property
    def input_types(self):
        """Returns definitions of module input ports."""
        return {
            "encoder_output": NeuralType(('B', 'D', 'T'), AcousticEncodedRepresentation()),
            "encoded_lengths": NeuralType(tuple('B'), LengthsType()),
            "multi_biasing_ids": NeuralType(tuple('B'), optional=True),
            "partial_hypotheses": [NeuralType(elements_type=HypothesisType(), optional=True)],  # must always be last
        }

    @property
    def output_types(self):
        """Returns definitions of module output ports."""
        return {"predictions": [NeuralType(elements_type=HypothesisType())]}

    def _init_batched_beam(
        self,
        decoder_model: rnnt_abstract.AbstractRNNTDecoder,
        joint_model: rnnt_abstract.AbstractRNNTJoint,
        blank_index: int,
        beam_size: int,
        score_norm: bool,
        return_best_hypothesis: Optional[str],
        max_symbols_per_step: Optional[int],
        preserve_alignments: bool,
    ):
        self.decoder = decoder_model
        self.joint = joint_model
        self._blank_index = blank_index
        self._SOS = blank_index
        self.beam_size = beam_size
        self.score_norm = score_norm
        self.return_best_hypothesis = return_best_hypothesis

        if max_symbols_per_step is not None and max_symbols_per_step <= 0:
            raise ValueError(f"Expected max_symbols_per_step > 0 (or None), got {max_symbols_per_step}")
        self.max_symbols = max_symbols_per_step
        self.preserve_alignments = preserve_alignments

    def disable_cuda_graphs(self) -> bool:
        """Disable CUDA graphs (e.g., for decoding in training)."""
        if isinstance(self.decoding_computer, WithOptionalCudaGraphs):
            return self.decoding_computer.disable_cuda_graphs()
        return False

    def maybe_enable_cuda_graphs(self) -> bool:
        """Enable CUDA graphs (if allowed)."""
        if isinstance(self.decoding_computer, WithOptionalCudaGraphs):
            return self.decoding_computer.maybe_enable_cuda_graphs()
        return False

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    @typecheck()
    def forward(
        self,
        encoder_output: torch.Tensor,
        encoded_lengths: torch.Tensor,
        partial_hypotheses: Optional[list[Hypothesis]] = None,
        multi_biasing_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[list[Hypothesis] | List[NBestHypotheses]]:
        """Run batched transducer beam search over ``encoder_output`` of shape ``(B, D, T)``."""
        if partial_hypotheses is not None:
            raise NotImplementedError("Partial hypotheses feature is not yet supported in batched beam search.")

        decoder_training_state = self.decoder.training
        joint_training_state = self.joint.training

        with torch.inference_mode():
            inseq = encoder_output.transpose(1, 2)  # (B, T, D)
            self.decoder.eval()
            self.joint.eval()

            if isinstance(self.decoding_computer, ModifiedALSDBatchedComputerBase):
                batched_beam_hyps, _ = self.decoding_computer(
                    x=inseq, out_len=encoded_lengths, multi_biasing_ids=multi_biasing_ids
                )
            else:
                batched_beam_hyps, _ = self.decoding_computer(x=inseq, out_len=encoded_lengths)

            batch_size = inseq.shape[0]
            if self.return_best_hypothesis:
                hyps = batched_beam_hyps.to_hyps_list(score_norm=self.score_norm)[:batch_size]
            else:
                hyps = batched_beam_hyps.to_nbest_hyps_list(score_norm=self.score_norm)[:batch_size]

        self.decoder.train(decoder_training_state)
        self.joint.train(joint_training_state)

        return (hyps,)


class BeamBatchedRNNTInfer(_BeamBatchedTransducerInferBase):
    """Batched RNN-T beam search decoder supporting ``malsd_batch`` and ``maes_batch``."""

    def __init__(
        self,
        decoder_model: rnnt_abstract.AbstractRNNTDecoder,
        joint_model: rnnt_abstract.AbstractRNNTJoint,
        blank_index: int,
        beam_size: int,
        search_type: str = 'malsd_batch',
        score_norm: bool = True,
        maes_num_steps: Optional[int] = 2,
        maes_expansion_gamma: Optional[float] = 2.3,
        maes_expansion_beta: Optional[int] = 2,
        max_symbols_per_step: Optional[int] = 10,
        preserve_alignments: bool = False,
        fusion_models: Optional[List[NGramGPULanguageModel]] = None,
        fusion_models_alpha: Optional[List[float]] = None,
        blank_lm_score_mode: Optional[str | BlankLMScoreMode] = BlankLMScoreMode.LM_WEIGHTED_FULL,
        pruning_mode: Optional[str | PruningMode] = PruningMode.LATE,
        allow_cuda_graphs: Optional[bool] = True,
        return_best_hypothesis: Optional[str] = True,
        enable_per_stream_biasing: bool = False,
        preserve_step_confidence: bool = False,
        confidence_method_cfg: Optional[DictConfig] = None,
    ):
        super().__init__()
        self._init_batched_beam(
            decoder_model=decoder_model,
            joint_model=joint_model,
            blank_index=blank_index,
            beam_size=beam_size,
            score_norm=score_norm,
            return_best_hypothesis=return_best_hypothesis,
            max_symbols_per_step=max_symbols_per_step,
            preserve_alignments=preserve_alignments,
        )

        if enable_per_stream_biasing and search_type == "maes_batch":
            logging.warning(
                "Per-stream biasing is not supported with `maes_batch` decoding; use `malsd_batch` instead. "
                "Ignoring `enable_per_stream_biasing`."
            )

        if search_type == "malsd_batch":
            self.decoding_computer = ModifiedALSDBatchedRNNTComputer(
                decoder=self.decoder,
                joint=self.joint,
                beam_size=self.beam_size,
                blank_index=self._blank_index,
                max_symbols_per_step=self.max_symbols,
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
        elif search_type == "maes_batch":
            self.decoding_computer = ModifiedAESBatchedRNNTComputer(
                decoder=self.decoder,
                joint=self.joint,
                beam_size=self.beam_size,
                blank_index=self._blank_index,
                maes_num_steps=maes_num_steps,
                maes_expansion_beta=maes_expansion_beta,
                maes_expansion_gamma=maes_expansion_gamma,
                preserve_alignments=preserve_alignments,
                ngram_lm_model=fusion_models[0] if fusion_models is not None else None,
                ngram_lm_alpha=fusion_models_alpha[0] if fusion_models_alpha is not None else 0.0,
                blank_lm_score_mode=blank_lm_score_mode,
                pruning_mode=pruning_mode,
                allow_cuda_graphs=allow_cuda_graphs,
            )


@dataclass
class BeamRNNTInferConfig:
    """Beam RNNT Inference config."""

    beam_size: int
    search_type: str = 'default'
    score_norm: bool = True
    # Streaming only: GNMT length-norm exponent for beam ranking at EOU; None = offline-style score / (length + 1).
    length_norm_power: Optional[float] = None
    return_best_hypothesis: bool = True
    tsd_max_sym_exp_per_step: Optional[int] = 50
    alsd_max_target_len: float = 1.0
    nsc_max_timesteps_expansion: int = 1
    nsc_prefix_alpha: int = 1
    maes_num_steps: int = 2
    maes_prefix_alpha: int = 1
    maes_expansion_gamma: float = 2.3
    maes_expansion_beta: int = 2
    language_model: Optional[Dict[str, Any]] = None
    softmax_temperature: float = 1.0
    preserve_alignments: bool = False
    ngram_lm_model: Optional[str] = None
    ngram_lm_alpha: Optional[float] = 0.0
    boosting_tree: BoostingTreeModelConfig = field(default_factory=BoostingTreeModelConfig)
    boosting_tree_alpha: Optional[float] = 0.0
    hat_subtract_ilm: bool = False
    hat_ilm_weight: float = 0.0
    max_symbols_per_step: Optional[int] = 10
    blank_lm_score_mode: Optional[str | BlankLMScoreMode] = BlankLMScoreMode.LM_WEIGHTED_FULL
    pruning_mode: Optional[str | PruningMode] = PruningMode.LATE
    allow_cuda_graphs: Optional[bool] = True
    enable_per_stream_biasing: bool = False
    preserve_frame_confidence: bool = False
    tdt_include_duration_confidence: bool = False
    confidence_method_cfg: Optional[ConfidenceMethodConfig] = field(default_factory=ConfidenceMethodConfig)

    def __post_init__(self):
        # OmegaConf.structured ensures that post_init check is always executed
        self.confidence_method_cfg = OmegaConf.structured(
            self.confidence_method_cfg
            if isinstance(self.confidence_method_cfg, ConfidenceMethodConfig)
            else ConfidenceMethodConfig(**self.confidence_method_cfg)
        )


def _states_to_device(dec_state, device='cpu'):
    """Recursively transfer tensor decoder states to ``device``."""
    if torch.is_tensor(dec_state):
        return dec_state.to(device)
    if isinstance(dec_state, (list, tuple)):
        return tuple(_states_to_device(dec_i, device) for dec_i in dec_state)
    return dec_state
