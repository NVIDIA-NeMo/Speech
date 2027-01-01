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

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from nemo.collections.asr.modules import rnnt_abstract
from nemo.collections.asr.parts.context_biasing import BoostingTreeModelConfig, GPUBoostingTreeModel
from nemo.collections.asr.parts.submodules.ngram_lm import NGramGPULanguageModel
from nemo.collections.asr.parts.submodules.transducer_decoding import (
    GreedyBatchedRNNTLabelLoopingComputer,
    GreedyBatchedTDTLabelLoopingComputer,
)
from nemo.collections.asr.parts.utils import rnnt_utils
from nemo.collections.asr.parts.utils.asr_confidence_utils import ConfidenceMethodConfig, ConfidenceMethodMixin
from nemo.collections.common.parts.optional_cuda_graphs import WithOptionalCudaGraphs
from nemo.collections.common.parts.rnn import label_collate
from nemo.core.classes import Typing, typecheck
from nemo.core.neural_types import AcousticEncodedRepresentation, HypothesisType, LengthsType, NeuralType
from nemo.utils import logging


def pack_hypotheses(
    hypotheses: List[rnnt_utils.Hypothesis],
    logitlen: torch.Tensor,
) -> List[rnnt_utils.Hypothesis]:
    """Pack hypothesis token sequences into long tensors and move decoder states to CPU."""
    logitlen_cpu = logitlen.to('cpu') if hasattr(logitlen, 'cpu') else logitlen

    for idx, hyp in enumerate(hypotheses):
        hyp.y_sequence = (
            hyp.y_sequence.to(torch.long)
            if isinstance(hyp.y_sequence, torch.Tensor)
            else torch.tensor(hyp.y_sequence, dtype=torch.long)
        )
        hyp.length = logitlen_cpu[idx]

        if hyp.dec_state is not None:
            hyp.dec_state = _states_to_device(hyp.dec_state)

    return hypotheses


class _GreedyRNNTInfer(Typing, ConfidenceMethodMixin):
    """Common base for sample-level and batch-level greedy transducer decoders.

    Args:
        decoder_model: `AbstractRNNTDecoder` implementation.
        joint_model: `AbstractRNNTJoint` implementation.
        blank_index: Index of the blank token (`0` or `len(vocabulary)`).
        max_symbols_per_step: Maximum non-blank symbols emitted per frame (`None` for no limit).
        preserve_alignments: Store per-frame `(logits, label)` alignment tuples on each `Hypothesis`.
        preserve_frame_confidence: Store per-frame confidence scores on each `Hypothesis`.
        confidence_method_cfg: Confidence estimation settings (see `ConfidenceMethodConfig`).
    """

    @property
    def input_types(self):
        return {
            "encoder_output": NeuralType(('B', 'D', 'T'), AcousticEncodedRepresentation()),
            "encoded_lengths": NeuralType(tuple('B'), LengthsType()),
            "partial_hypotheses": [NeuralType(elements_type=HypothesisType(), optional=True)],  # must always be last
        }

    @property
    def output_types(self):
        return {"predictions": [NeuralType(elements_type=HypothesisType())]}

    def __init__(
        self,
        decoder_model: rnnt_abstract.AbstractRNNTDecoder,
        joint_model: rnnt_abstract.AbstractRNNTJoint,
        blank_index: int,
        max_symbols_per_step: Optional[int] = None,
        preserve_alignments: bool = False,
        preserve_frame_confidence: bool = False,
        confidence_method_cfg: Optional[DictConfig] = None,
    ):
        super().__init__()
        self.decoder = decoder_model
        self.joint = joint_model

        self._blank_index = blank_index
        self._SOS = blank_index

        if max_symbols_per_step is not None and max_symbols_per_step <= 0:
            raise ValueError(f"Expected max_symbols_per_step > 0 (or None), got {max_symbols_per_step}")
        self.max_symbols = max_symbols_per_step
        self.preserve_alignments = preserve_alignments
        self.preserve_frame_confidence = preserve_frame_confidence
        self._init_confidence_method(confidence_method_cfg)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    @torch.no_grad()
    def _pred_step(
        self,
        label: Union[torch.Tensor, int],
        hidden: Optional[torch.Tensor],
        add_sos: bool = False,
        batch_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run one prediction network step for a label tensor or scalar token id."""
        if isinstance(label, torch.Tensor):
            if label.dtype != torch.long:
                label = label.long()
        else:
            if label == self._SOS:
                return self.decoder.predict(None, hidden, add_sos=add_sos, batch_size=batch_size)
            label = label_collate([[label]])

        return self.decoder.predict(label, hidden, add_sos=add_sos, batch_size=batch_size)

    def _joint_step(self, enc, pred, log_normalize: Optional[bool] = None):
        """Run one joint network step and optionally log-normalize logits."""
        with torch.no_grad():
            logits = self.joint.joint(enc, pred)
            return _apply_log_normalize(logits, log_normalize)

    def _joint_step_after_projection(self, enc, pred, log_normalize: Optional[bool] = None) -> torch.Tensor:
        """Run one post-projection joint step and optionally log-normalize logits."""
        with torch.no_grad():
            logits = self.joint.joint_after_projection(enc, pred)
            return _apply_log_normalize(logits, log_normalize)

    def _init_unbatched_hypothesis(
        self,
        device: torch.device,
        partial_hypotheses: Optional[rnnt_utils.Hypothesis],
        with_token_duration: bool = False,
    ) -> rnnt_utils.Hypothesis:
        kwargs = dict(score=0.0, y_sequence=[], dec_state=None, timestamp=[], last_token=None)
        if with_token_duration:
            kwargs["token_duration"] = []
        hypothesis = rnnt_utils.Hypothesis(**kwargs)

        if partial_hypotheses is not None:
            hypothesis.last_token = partial_hypotheses.last_token
            hypothesis.y_sequence = (
                partial_hypotheses.y_sequence.cpu().tolist()
                if isinstance(partial_hypotheses.y_sequence, torch.Tensor)
                else partial_hypotheses.y_sequence
            )
            if partial_hypotheses.dec_state is not None:
                hypothesis.dec_state = self.decoder.batch_concat_states([partial_hypotheses.dec_state])
                hypothesis.dec_state = _states_to_device(hypothesis.dec_state, device)

        if self.preserve_alignments:
            hypothesis.alignments = [[]]
        if self.preserve_frame_confidence:
            hypothesis.frame_confidence = [[]]
        return hypothesis

    def _finalize_unbatched_hypothesis(self, hypothesis: rnnt_utils.Hypothesis) -> rnnt_utils.Hypothesis:
        if self.preserve_alignments and len(hypothesis.alignments[-1]) == 0:
            del hypothesis.alignments[-1]
        if self.preserve_frame_confidence and len(hypothesis.frame_confidence[-1]) == 0:
            del hypothesis.frame_confidence[-1]
        hypothesis.dec_state = self.decoder.batch_select_state(hypothesis.dec_state, 0)
        return hypothesis


class _GreedyUnbatchedTransducerInfer(_GreedyRNNTInfer):
    """Shared `forward()` driver for sample-level greedy transducer decoders."""

    @typecheck()
    def forward(
        self,
        encoder_output: torch.Tensor,
        encoded_lengths: torch.Tensor,
        partial_hypotheses: Optional[List[rnnt_utils.Hypothesis]] = None,
    ):
        """Decode each sequence in `(B, D, T)` independently and return packed hypotheses."""
        decoder_training_state = self.decoder.training
        joint_training_state = self.joint.training

        with torch.inference_mode():
            encoder_output = encoder_output.transpose(1, 2)  # (B, T, D)
            self.decoder.eval()
            self.joint.eval()

            hypotheses = []
            for batch_idx in range(encoder_output.size(0)):
                inseq = encoder_output[batch_idx, :, :].unsqueeze(1)  # [T, 1, D]
                logitlen = encoded_lengths[batch_idx]
                partial_hypothesis = partial_hypotheses[batch_idx] if partial_hypotheses is not None else None
                hypotheses.append(self._greedy_decode(inseq, logitlen, partial_hypotheses=partial_hypothesis))

            packed_result = pack_hypotheses(hypotheses, encoded_lengths)

        self.decoder.train(decoder_training_state)
        self.joint.train(joint_training_state)

        return (packed_result,)


class _GreedyBatchedTransducerInfer(_GreedyRNNTInfer, WithOptionalCudaGraphs):
    """Shared `forward()`, label-looping wrapper, and batched frame-looping core."""

    @typecheck()
    def forward(
        self,
        encoder_output: torch.Tensor,
        encoded_lengths: torch.Tensor,
        partial_hypotheses: Optional[List[rnnt_utils.Hypothesis]] = None,
    ):
        """Decode a batch of `(B, D, T)` encoder outputs and return packed hypotheses."""
        decoder_training_state = self.decoder.training
        joint_training_state = self.joint.training

        with torch.inference_mode():
            inseq = encoder_output.transpose(1, 2)  # (B, T, D)
            logitlen = encoded_lengths
            self.decoder.eval()
            self.joint.eval()

            hypotheses = self._greedy_decode(
                inseq, logitlen, device=inseq.device, partial_hypotheses=partial_hypotheses
            )
            packed_result = pack_hypotheses(hypotheses, logitlen)

        self.decoder.train(decoder_training_state)
        self.joint.train(joint_training_state)

        return (packed_result,)

    @torch.inference_mode()
    def _greedy_decode_blank_as_pad_loop_labels(
        self,
        x: torch.Tensor,
        out_len: torch.Tensor,
        device: torch.device,
        partial_hypotheses: Optional[list[rnnt_utils.Hypothesis | None]] = None,
    ) -> list[rnnt_utils.Hypothesis]:
        """Run batched label-looping decoding via `self.decoding_computer`."""
        if partial_hypotheses is None or all((hyp is None or hyp.dec_state is None) for hyp in partial_hypotheses):
            batched_state = None
        else:
            batched_state = self.decoding_computer.merge_to_batched_state(
                [hyp.dec_state if hyp is not None else None for hyp in partial_hypotheses]
            )

        if self.decoding_computer.per_stream_biasing_enabled:
            batch_size = out_len.shape[0]
            multi_biasing_ids = np.full([batch_size], fill_value=-1)
            if partial_hypotheses is not None:
                for batch_i, hyp in enumerate(partial_hypotheses):
                    if hyp is None or (not hyp.has_biasing_request()):
                        continue
                    if hyp.biasing_cfg.multi_model_id is None:
                        logging.warning(f"Boosting tree requested in index {batch_i}, not compiled, skipping")
                        continue
                    multi_biasing_ids[batch_i] = hyp.biasing_cfg.multi_model_id
            multi_biasing_ids = torch.from_numpy(multi_biasing_ids).to(device=x.device)
        else:
            multi_biasing_ids = None

        batched_hyps, batched_state = self.decoding_computer(
            x=x,
            out_len=out_len,
            prev_batched_state=batched_state,
            multi_biasing_ids=multi_biasing_ids,
        )
        hyps = rnnt_utils.batched_hyps_to_hypotheses(batched_hyps, batch_size=x.shape[0])
        for hyp, state_item in zip(hyps, self.decoding_computer.split_batched_state(batched_state)):
            hyp.dec_state = state_item

        if partial_hypotheses:
            for i, (hyp, hyp_continuation) in enumerate(zip(partial_hypotheses, hyps)):
                if hyp is not None:
                    hyp.merge_(hyp_continuation)
                else:
                    partial_hypotheses[i] = hyp_continuation
            return partial_hypotheses
        return hyps

    def _greedy_decode_batched_frames(
        self,
        x: torch.Tensor,
        out_len: torch.Tensor,
        device: torch.device,
        partial_hypotheses: Optional[List[rnnt_utils.Hypothesis]] = None,
        *,
        masked: bool = False,
        use_big_blanks: bool = False,
        dedup_blank_alignments: bool = True,
        init_token_duration: bool = False,
        mask_ge_blank: bool = False,
    ) -> List[rnnt_utils.Hypothesis]:
        """Shared batched frame-looping decoder for RNN-T and multi-blank RNN-T."""
        if partial_hypotheses is not None:
            raise NotImplementedError("`partial_hypotheses` support is not supported")

        batchsize = x.shape[0]
        if init_token_duration:
            hypotheses = [
                rnnt_utils.Hypothesis(score=0.0, y_sequence=[], timestamp=[], token_duration=[], dec_state=None)
                for _ in range(batchsize)
            ]
        else:
            hypotheses = [
                rnnt_utils.Hypothesis(score=0.0, y_sequence=[], timestamp=[], dec_state=None) for _ in range(batchsize)
            ]

        hidden = None
        if self.preserve_alignments:
            for hyp in hypotheses:
                hyp.alignments = [[]]
        if self.preserve_frame_confidence:
            for hyp in hypotheses:
                hyp.frame_confidence = [[]]

        init_label_val = self._SOS if use_big_blanks else self._blank_index
        last_label = torch.full([batchsize, 1], fill_value=init_label_val, dtype=torch.long, device=device)
        last_label_without_blank = last_label.clone() if masked else None

        blank_mask = torch.full([batchsize], fill_value=0, dtype=torch.bool, device=device)
        blank_mask_prev = None
        big_blank_masks = (
            [torch.full([batchsize], fill_value=0, dtype=torch.bool, device=device) for _ in self.big_blank_durations]
            if use_big_blanks
            else None
        )
        big_blank_duration = 1
        max_out_len = out_len.max()

        with torch.inference_mode():
            for time_idx in range(max_out_len):
                if use_big_blanks and big_blank_duration > 1:
                    big_blank_duration -= 1
                    continue

                f = x.narrow(dim=1, start=time_idx, length=1)  # [B, 1, D]
                not_blank = True
                symbols_added = 0

                blank_mask = time_idx >= out_len
                if dedup_blank_alignments:
                    blank_mask_prev = blank_mask.clone()
                if use_big_blanks:
                    for i in range(len(big_blank_masks)):
                        big_blank_masks[i] = time_idx >= out_len

                while not_blank and (self.max_symbols is None or symbols_added < self.max_symbols):
                    if time_idx == 0 and symbols_added == 0 and hidden is None:
                        g, hidden_prime = self._pred_step(self._SOS, hidden, batch_size=batchsize)
                    elif masked:
                        # Prediction network vocab excludes blank; temporarily replace blanks with 0.
                        blank_label_mask = (
                            last_label >= self._blank_index if mask_ge_blank else last_label == self._blank_index
                        )
                        last_label_without_blank[blank_label_mask] = 0
                        last_label_without_blank[~blank_label_mask] = last_label[~blank_label_mask]
                        g, hidden_prime = self._pred_step(last_label_without_blank, hidden, batch_size=batchsize)
                    else:
                        g, hidden_prime = self._pred_step(last_label, hidden, batch_size=batchsize)

                    logp = self._joint_step(f, g, log_normalize=True if self.preserve_frame_confidence else None)[
                        :, 0, 0, :
                    ]
                    if logp.dtype != torch.float32:
                        logp = logp.float()

                    v, k = logp.max(1)
                    del g

                    if use_big_blanks:
                        k_is_blank = k >= self._blank_index - len(self.big_blank_durations)
                        blank_mask.bitwise_or_(k_is_blank)
                        for i in range(len(big_blank_masks)):
                            # True when emitted blank duration is >= duration[i].
                            k_is_big_blank = k <= self._blank_index - 1 - i
                            k_is_big_blank.bitwise_and_(k_is_blank)
                            big_blank_masks[i].bitwise_or_(k_is_big_blank)
                    else:
                        k_is_blank = k == self._blank_index
                        blank_mask.bitwise_or_(k_is_blank)
                    del k_is_blank

                    if self.preserve_alignments:
                        logp_vals = logp.to('cpu')
                        logp_ids = logp_vals.max(1)[1]
                        if dedup_blank_alignments:
                            for batch_idx, is_blank in enumerate(blank_mask):
                                if time_idx < out_len[batch_idx] and (not blank_mask_prev[batch_idx] or not is_blank):
                                    hypotheses[batch_idx].alignments[-1].append(
                                        (logp_vals[batch_idx], logp_ids[batch_idx])
                                    )
                        else:
                            for batch_idx in range(batchsize):
                                if time_idx < out_len[batch_idx]:
                                    hypotheses[batch_idx].alignments[-1].append(
                                        (logp_vals[batch_idx], logp_ids[batch_idx])
                                    )
                        del logp_vals

                    if self.preserve_frame_confidence:
                        confidence = self._get_confidence(logp)
                        if dedup_blank_alignments:
                            for batch_idx, is_blank in enumerate(blank_mask):
                                if time_idx < out_len[batch_idx] and (not blank_mask_prev[batch_idx] or not is_blank):
                                    hypotheses[batch_idx].frame_confidence[-1].append(confidence[batch_idx])
                        else:
                            for batch_idx in range(batchsize):
                                if time_idx < out_len[batch_idx]:
                                    hypotheses[batch_idx].frame_confidence[-1].append(confidence[batch_idx])
                    del logp

                    if dedup_blank_alignments:
                        blank_mask_prev.bitwise_or_(blank_mask)

                    if blank_mask.all():
                        not_blank = False
                    else:
                        blank_indices = (blank_mask == 1).nonzero(as_tuple=False)
                        if hidden is not None:
                            hidden_prime = self.decoder.batch_copy_states(hidden_prime, hidden, blank_indices)
                        elif len(blank_indices) > 0:
                            hidden_prime = self.decoder.batch_copy_states(hidden_prime, None, blank_indices, value=0.0)

                        k[blank_indices] = last_label[blank_indices, 0]
                        last_label = k.clone().view(-1, 1)
                        hidden = hidden_prime

                        for kidx, ki in enumerate(k):
                            if blank_mask[kidx] == 0:
                                hypotheses[kidx].y_sequence.append(ki)
                                hypotheses[kidx].timestamp.append(time_idx)
                                hypotheses[kidx].score += float(v[kidx])
                        symbols_added += 1

                if use_big_blanks:
                    # Skip by the shortest big-blank duration shared by all utterances in the batch.
                    for i in range(len(big_blank_masks) + 1):
                        if i == len(big_blank_masks) or not big_blank_masks[i].all():
                            big_blank_duration = self.big_blank_durations[i - 1] if i > 0 else 1
                            break

                if self.preserve_alignments:
                    for batch_idx in range(batchsize):
                        if len(hypotheses[batch_idx].alignments[-1]) > 0:
                            hypotheses[batch_idx].alignments.append([])
                if self.preserve_frame_confidence:
                    for batch_idx in range(batchsize):
                        if len(hypotheses[batch_idx].frame_confidence[-1]) > 0:
                            hypotheses[batch_idx].frame_confidence.append([])

            if self.preserve_alignments:
                for batch_idx in range(batchsize):
                    if len(hypotheses[batch_idx].alignments[-1]) == 0:
                        del hypotheses[batch_idx].alignments[-1]
            if self.preserve_frame_confidence:
                for batch_idx in range(batchsize):
                    if len(hypotheses[batch_idx].frame_confidence[-1]) == 0:
                        del hypotheses[batch_idx].frame_confidence[-1]

        for batch_idx in range(batchsize):
            hypotheses[batch_idx].dec_state = self.decoder.batch_select_state(hidden, batch_idx)

        return hypotheses


class GreedyRNNTInfer(_GreedyUnbatchedTransducerInfer):
    """Sequence-level auto-regressive greedy RNN-T decoder. See `_GreedyRNNTInfer` for arguments."""

    big_blank_durations: Optional[List[int]] = None

    def __init__(
        self,
        decoder_model: rnnt_abstract.AbstractRNNTDecoder,
        joint_model: rnnt_abstract.AbstractRNNTJoint,
        blank_index: int,
        max_symbols_per_step: Optional[int] = None,
        preserve_alignments: bool = False,
        preserve_frame_confidence: bool = False,
        confidence_method_cfg: Optional[DictConfig] = None,
    ):
        super().__init__(
            decoder_model=decoder_model,
            joint_model=joint_model,
            blank_index=blank_index,
            max_symbols_per_step=max_symbols_per_step,
            preserve_alignments=preserve_alignments,
            preserve_frame_confidence=preserve_frame_confidence,
            confidence_method_cfg=confidence_method_cfg,
        )

    @torch.no_grad()
    def _greedy_decode(
        self, x: torch.Tensor, out_len: torch.Tensor, partial_hypotheses: Optional[rnnt_utils.Hypothesis] = None
    ):
        hypothesis = self._init_unbatched_hypothesis(x.device, partial_hypotheses)
        num_big_blanks = len(self.big_blank_durations) if self.big_blank_durations else 0
        blank_start = self._blank_index - num_big_blanks
        big_blank_duration = 1

        for time_idx in range(out_len):
            if big_blank_duration > 1:
                big_blank_duration -= 1
                continue

            f = x.narrow(dim=0, start=time_idx, length=1)
            not_blank = True
            symbols_added = 0

            while not_blank and (self.max_symbols is None or symbols_added < self.max_symbols):
                if hypothesis.last_token is None and hypothesis.dec_state is None:
                    last_label = self._SOS
                else:
                    last_label = label_collate([[hypothesis.last_token]])

                g, hidden_prime = self._pred_step(last_label, hypothesis.dec_state)
                logp = self._joint_step(f, g, log_normalize=True if self.preserve_frame_confidence else None)[
                    0, 0, 0, :
                ]
                del g

                if logp.dtype != torch.float32:
                    logp = logp.float()

                v, k = logp.max(0)
                k = k.item()

                if num_big_blanks and blank_start <= k < self._blank_index:
                    big_blank_duration = self.big_blank_durations[self._blank_index - k - 1]

                if self.preserve_alignments:
                    hypothesis.alignments[-1].append((logp.to('cpu'), torch.tensor(k, dtype=torch.int32)))
                if self.preserve_frame_confidence:
                    hypothesis.frame_confidence[-1].append(self._get_confidence(logp))
                del logp

                is_blank = (k >= blank_start) if num_big_blanks else (k == self._blank_index)
                if is_blank:
                    not_blank = False
                else:
                    hypothesis.y_sequence.append(k)
                    hypothesis.score += float(v)
                    hypothesis.timestamp.append(time_idx)
                    hypothesis.dec_state = hidden_prime
                    hypothesis.last_token = k

                symbols_added += 1

            if self.preserve_alignments:
                hypothesis.alignments.append([])
            if self.preserve_frame_confidence:
                hypothesis.frame_confidence.append([])

        return self._finalize_unbatched_hypothesis(hypothesis)


class GreedyBatchedRNNTInfer(_GreedyBatchedTransducerInfer):
    """Batch-level greedy RNN-T decoder supporting label-looping (default) and frame-looping.

    Args:
        loop_labels: Use label-looping (faster, fewer prediction-network calls) when True,
            or traditional frame-looping when False.
        use_cuda_graph_decoder: Enable CUDA graphs for decoding when supported.
        fusion_models: Optional list of GPU n-gram LM / boosting tree models.
        fusion_models_alpha: Fusion weights matching `fusion_models`.
        enable_per_stream_biasing: Enable multi-biasing model for per-stream customization.
        See `_GreedyRNNTInfer` for common arguments.
    """

    def __init__(
        self,
        decoder_model: rnnt_abstract.AbstractRNNTDecoder,
        joint_model: rnnt_abstract.AbstractRNNTJoint,
        blank_index: int,
        max_symbols_per_step: Optional[int] = None,
        preserve_alignments: bool = False,
        preserve_frame_confidence: bool = False,
        exclude_blank_from_confidence: bool = False,
        confidence_method_cfg: Optional[DictConfig] = None,
        loop_labels: bool = True,
        use_cuda_graph_decoder: bool = True,
        fusion_models: Optional[List[NGramGPULanguageModel | GPUBoostingTreeModel]] = None,
        fusion_models_alpha: Optional[List[float]] = None,
        enable_per_stream_biasing: bool = False,
    ):
        super().__init__(
            decoder_model=decoder_model,
            joint_model=joint_model,
            blank_index=blank_index,
            max_symbols_per_step=max_symbols_per_step,
            preserve_alignments=preserve_alignments,
            preserve_frame_confidence=preserve_frame_confidence,
            confidence_method_cfg=confidence_method_cfg,
        )

        self.use_cuda_graph_decoder = use_cuda_graph_decoder
        self.loop_labels = loop_labels
        self.exclude_blank_from_confidence = exclude_blank_from_confidence

        self.decoding_computer = None
        if self.decoder.blank_as_pad:
            if self.loop_labels:
                self._greedy_decode = self._greedy_decode_blank_as_pad_loop_labels
                self.decoding_computer = GreedyBatchedRNNTLabelLoopingComputer(
                    decoder=self.decoder,
                    joint=self.joint,
                    blank_index=self._blank_index,
                    max_symbols_per_step=self.max_symbols,
                    preserve_alignments=preserve_alignments,
                    preserve_step_confidence=preserve_frame_confidence,
                    exclude_blank_from_confidence=self.exclude_blank_from_confidence,
                    confidence_method_cfg=confidence_method_cfg,
                    allow_cuda_graphs=self.use_cuda_graph_decoder,
                    fusion_models=fusion_models,
                    fusion_models_alpha=fusion_models_alpha,
                    enable_per_stream_biasing=enable_per_stream_biasing,
                )
            else:
                if enable_per_stream_biasing:
                    raise NotImplementedError("Per-stream biasing is not implemented with frame-looping algorithm")
                if fusion_models:
                    raise NotImplementedError(
                        "N-Gram Language Model and Boosting Tree fusion is not implemented with frame-looping algorithm"
                    )
                if not self.use_cuda_graph_decoder:
                    self._greedy_decode = self._greedy_decode_blank_as_pad_loop_frames
                else:
                    if self.preserve_alignments:
                        logging.warning("`preserve_alignments` is not implemented for Frame-Looping + CUDA graphs")
                        self.use_cuda_graph_decoder = False
                    if self.preserve_frame_confidence:
                        logging.warning(
                            "`preserve_frame_confidence` is not implemented for Frame-Looping + CUDA graphs"
                        )
                        self.use_cuda_graph_decoder = False
                    if not torch.cuda.is_available():
                        self.use_cuda_graph_decoder = False

                    if self.use_cuda_graph_decoder:
                        try:
                            from nemo.collections.asr.parts.submodules.cuda_graph_rnnt_greedy_decoding import (
                                RNNTGreedyDecodeCudaGraph,
                            )

                            self._greedy_decode = RNNTGreedyDecodeCudaGraph(max_symbols_per_step, self)
                        except (ImportError, ModuleNotFoundError, ValueError, EnvironmentError) as e:
                            self.use_cuda_graph_decoder = False
                            logging.warning(f"Cannot use decoder with CUDA graphs, reason: {e}")
                            self._greedy_decode = self._greedy_decode_blank_as_pad_loop_frames
                    else:
                        self._greedy_decode = self._greedy_decode_blank_as_pad_loop_frames
        else:
            if fusion_models:
                raise NotImplementedError(
                    "N-Gram Language Model and Boosting Tree fusion is not implemented with `blank_as_pad=False`"
                )
            if enable_per_stream_biasing:
                raise NotImplementedError("Per-stream biasing is not implemented with `blank_as_pad=False`")
            self._greedy_decode = self._greedy_decode_masked

    def disable_cuda_graphs(self) -> bool:
        """Disable CUDA graphs (e.g., for decoding during training)."""
        if not self.use_cuda_graph_decoder or not self.decoder.blank_as_pad:
            return False

        if self.loop_labels:
            return self.decoding_computer.disable_cuda_graphs()
        greedy_decode_prev = self._greedy_decode
        self._greedy_decode = self._greedy_decode_blank_as_pad_loop_frames
        return self._greedy_decode != greedy_decode_prev

    def maybe_enable_cuda_graphs(self) -> bool:
        """Enable CUDA graphs if allowed."""
        if not self.use_cuda_graph_decoder or not self.decoder.blank_as_pad:
            return False

        if self.loop_labels:
            return self.decoding_computer.maybe_enable_cuda_graphs()
        from nemo.collections.asr.parts.submodules.cuda_graph_rnnt_greedy_decoding import RNNTGreedyDecodeCudaGraph

        greedy_decode_prev = self._greedy_decode
        self._greedy_decode = RNNTGreedyDecodeCudaGraph(self.max_symbols, self)
        return self._greedy_decode != greedy_decode_prev

    def _greedy_decode_blank_as_pad_loop_frames(
        self,
        x: torch.Tensor,
        out_len: torch.Tensor,
        device: torch.device,
        partial_hypotheses: Optional[List[rnnt_utils.Hypothesis]] = None,
    ):
        return self._greedy_decode_batched_frames(
            x,
            out_len,
            device,
            partial_hypotheses=partial_hypotheses,
            masked=False,
            use_big_blanks=False,
            dedup_blank_alignments=True,
            init_token_duration=True,
        )

    def _greedy_decode_masked(
        self,
        x: torch.Tensor,
        out_len: torch.Tensor,
        device: torch.device,
        partial_hypotheses: Optional[List[rnnt_utils.Hypothesis]] = None,
    ):
        return self._greedy_decode_batched_frames(
            x,
            out_len,
            device,
            partial_hypotheses=partial_hypotheses,
            masked=True,
            use_big_blanks=False,
            dedup_blank_alignments=True,
        )


class ExportedModelGreedyBatchedRNNTInfer:
    """Base greedy batched RNN-T decoder for exported encoder and decoder-joint graphs."""

    def __init__(self, encoder_model: str, decoder_joint_model: str, max_symbols_per_step: Optional[int] = None):
        self.encoder_model_path = encoder_model
        self.decoder_joint_model_path = decoder_joint_model
        self.max_symbols_per_step = max_symbols_per_step
        self._blank_index = None

    def __call__(self, audio_signal: torch.Tensor, length: torch.Tensor):
        """Run exported encoder and greedy decoder-joint on a batch of audio signals."""
        with torch.no_grad():
            encoder_output, encoded_lengths = self.run_encoder(audio_signal=audio_signal, length=length)

            if torch.is_tensor(encoder_output):
                encoder_output = encoder_output.transpose(1, 2)
            else:
                encoder_output = encoder_output.transpose([0, 2, 1])  # (B, T, D)

            hypotheses, timestamps = self._greedy_decode(encoder_output, encoded_lengths)

            packed_result = [rnnt_utils.Hypothesis(score=-1.0, y_sequence=[]) for _ in range(len(hypotheses))]
            for i in range(len(packed_result)):
                packed_result[i].y_sequence = torch.tensor(hypotheses[i], dtype=torch.long)
                packed_result[i].length = timestamps[i]

            del hypotheses

        return packed_result

    def _greedy_decode(self, x, out_len):
        batchsize = x.shape[0]
        hidden = self._get_initial_states(batchsize)
        target_lengths = torch.ones(batchsize, dtype=torch.int32)

        label = [[] for _ in range(batchsize)]
        timesteps = [[] for _ in range(batchsize)]

        last_label = torch.full([batchsize, 1], fill_value=self._blank_index, dtype=torch.long).numpy()
        if torch.is_tensor(x):
            last_label = torch.from_numpy(last_label).to(self.device)

        blank_mask = torch.full([batchsize], fill_value=0, dtype=torch.bool).numpy()

        max_out_len = out_len.max()
        for time_idx in range(max_out_len):
            f = x[:, time_idx : time_idx + 1, :]  # [B, 1, D]
            if torch.is_tensor(f):
                f = f.transpose(1, 2)
            else:
                f = f.transpose([0, 2, 1])

            not_blank = True
            symbols_added = 0
            blank_mask = time_idx >= out_len

            while not_blank and (self.max_symbols_per_step is None or symbols_added < self.max_symbols_per_step):
                if time_idx == 0 and symbols_added == 0:
                    g = torch.tensor([self._blank_index] * batchsize, dtype=torch.int32).view(-1, 1)
                elif torch.is_tensor(last_label):
                    g = last_label.type(torch.int32)
                else:
                    g = last_label.astype(np.int32)

                joint_out, hidden_prime = self.run_decoder_joint(f, g, target_lengths, *hidden)
                logp, pred_lengths = joint_out
                logp = logp[:, 0, 0, :]

                if torch.is_tensor(logp):
                    v, k = logp.max(1)
                else:
                    k = np.argmax(logp, axis=1).astype(np.int32)

                blank_mask |= k == self._blank_index
                del logp

                if blank_mask.all():
                    not_blank = False
                else:
                    if torch.is_tensor(blank_mask):
                        blank_indices = (blank_mask == 1).nonzero(as_tuple=False)
                    else:
                        blank_indices = blank_mask.astype(np.int32).nonzero()

                    if type(blank_indices) in (list, tuple):
                        blank_indices = blank_indices[0]

                    if hidden is not None:
                        for state_id in range(len(hidden)):
                            hidden_prime[state_id][:, blank_indices, :] = hidden[state_id][:, blank_indices, :]
                    elif len(blank_indices) > 0:
                        for state_id in range(len(hidden_prime)):
                            hidden_prime[state_id][:, blank_indices, :] *= 0.0

                    k[blank_indices] = last_label[blank_indices, 0]
                    last_label = k.clone().reshape(-1, 1) if torch.is_tensor(k) else k.copy().reshape(-1, 1)
                    hidden = hidden_prime

                    for kidx, ki in enumerate(k):
                        if blank_mask[kidx] == 0:
                            label[kidx].append(ki)
                            timesteps[kidx].append(time_idx)

                    symbols_added += 1

        return label, timesteps

    def _setup_blank_index(self):
        raise NotImplementedError()

    def run_encoder(self, audio_signal, length):
        raise NotImplementedError()

    def run_decoder_joint(self, enc_logits, targets, target_length, *states):
        raise NotImplementedError()

    def _get_initial_states(self, batchsize):
        raise NotImplementedError()


class ONNXGreedyBatchedRNNTInfer(ExportedModelGreedyBatchedRNNTInfer):
    """ONNX Runtime greedy batched RNN-T decoder."""

    def __init__(self, encoder_model: str, decoder_joint_model: str, max_symbols_per_step: Optional[int] = 10):
        super().__init__(
            encoder_model=encoder_model,
            decoder_joint_model=decoder_joint_model,
            max_symbols_per_step=max_symbols_per_step,
        )

        try:
            import onnx
            import onnxruntime
        except (ModuleNotFoundError, ImportError):
            raise ImportError("`onnx` or `onnxruntime` could not be imported, please install the libraries.\n")

        providers = ['CPUExecutionProvider']
        if torch.cuda.is_available():
            available = onnxruntime.get_available_providers()
            providers = [
                p for p in ('TensorrtExecutionProvider', 'CUDAExecutionProvider') if p in available
            ] + providers

        def load_graph(path):
            # Keep external weights on disk until the runtime opens the graph.
            onnx.checker.check_model(path, full_check=True)
            model = onnx.load(path, load_external_data=False)
            return model, onnxruntime.InferenceSession(path, providers=providers)

        self.encoder_model, self.encoder = load_graph(self.encoder_model_path)
        self.decoder_joint_model, self.decoder_joint = load_graph(self.decoder_joint_model_path)
        self._setup_encoder_input_output_keys()
        self._setup_decoder_joint_input_output_keys()
        self._setup_blank_index()

    def _setup_encoder_input_output_keys(self):
        self.encoder_inputs = list(self.encoder_model.graph.input)
        self.encoder_outputs = list(self.encoder_model.graph.output)

    def _setup_decoder_joint_input_output_keys(self):
        self.decoder_joint_inputs = list(self.decoder_joint_model.graph.input)
        self.decoder_joint_outputs = list(self.decoder_joint_model.graph.output)

    def _setup_blank_index(self):
        # RNNT reserves the last joint output for the blank token.
        vocab_size = self.decoder_joint.get_outputs()[0].shape[-1]
        if not isinstance(vocab_size, int):
            # Older graphs may leave the vocabulary dimension symbolic. Probe just one decoder step.
            batch, features, _ = self.decoder_joint.get_inputs()[0].shape
            batch = batch if isinstance(batch, int) else 1
            frame = np.zeros((batch, features, 1), dtype=np.float32)
            outputs, _ = self.run_decoder_joint(frame, None, None, *self._get_initial_states(batch))
            vocab_size = outputs[0].shape[-1]
        self._blank_index = vocab_size - 1

    def run_encoder(self, audio_signal, length):
        if hasattr(audio_signal, 'cpu'):
            audio_signal = audio_signal.cpu().numpy()
        if hasattr(length, 'cpu'):
            length = length.cpu().numpy()

        ip = {
            self.encoder_inputs[0].name: audio_signal,
            self.encoder_inputs[1].name: length,
        }
        enc_out, encoded_length = self.encoder.run(None, ip)
        return enc_out, encoded_length

    def run_decoder_joint(self, enc_logits, targets, target_length, *states):
        if targets is None:
            targets = torch.zeros(enc_logits.shape[0], 1, dtype=torch.int32)
            target_length = torch.ones(enc_logits.shape[0], dtype=torch.int32)

        if hasattr(targets, 'cpu'):
            targets = targets.cpu().numpy()
        if hasattr(target_length, 'cpu'):
            target_length = target_length.cpu().numpy()

        ip = {
            self.decoder_joint_inputs[0].name: enc_logits,
            self.decoder_joint_inputs[1].name: targets,
            self.decoder_joint_inputs[2].name: target_length,
        }

        num_states = 0
        if states is not None and len(states) > 0:
            num_states = len(states)
            for state in states:
                if hasattr(state, 'cpu'):
                    state = state.cpu().numpy()
                ip[self.decoder_joint_inputs[len(ip)].name] = state

        dec_out = self.decoder_joint.run(None, ip)
        if num_states > 0:
            return dec_out[:-num_states], dec_out[-num_states:]
        return dec_out, None

    def _get_initial_states(self, batchsize):
        # LSTM states are [layers, batch, hidden]. Symbolic dimension names vary by exporter.
        input_states = []
        for node in self.decoder_joint_inputs:
            if 'state' in node.name:
                layers, _, hidden = node.type.tensor_type.shape.dim
                input_states.append(torch.zeros(layers.dim_value, batchsize, hidden.dim_value))
        return input_states


class GreedyMultiblankRNNTInfer(GreedyRNNTInfer):
    """Sequence-level greedy decoder for multi-blank RNN-T models.

    Args:
        big_blank_durations: Frame durations supported by the model's big-blank outputs.
        See `_GreedyRNNTInfer` for common arguments.
    """

    def __init__(
        self,
        decoder_model: rnnt_abstract.AbstractRNNTDecoder,
        joint_model: rnnt_abstract.AbstractRNNTJoint,
        blank_index: int,
        big_blank_durations: list,
        max_symbols_per_step: Optional[int] = None,
        preserve_alignments: bool = False,
        preserve_frame_confidence: bool = False,
        confidence_method_cfg: Optional[DictConfig] = None,
    ):
        super().__init__(
            decoder_model=decoder_model,
            joint_model=joint_model,
            blank_index=blank_index,
            max_symbols_per_step=max_symbols_per_step,
            preserve_alignments=preserve_alignments,
            preserve_frame_confidence=preserve_frame_confidence,
            confidence_method_cfg=confidence_method_cfg,
        )
        self.big_blank_durations = big_blank_durations
        self._SOS = blank_index - len(big_blank_durations)


class GreedyBatchedMultiblankRNNTInfer(GreedyBatchedRNNTInfer):
    """Batch-level greedy decoder for multi-blank RNN-T models.

    Args:
        big_blank_durations: Frame durations supported by the model's big-blank outputs.
        See `_GreedyRNNTInfer` for common arguments.
    """

    def __init__(
        self,
        decoder_model: rnnt_abstract.AbstractRNNTDecoder,
        joint_model: rnnt_abstract.AbstractRNNTJoint,
        blank_index: int,
        big_blank_durations: List[int],
        max_symbols_per_step: Optional[int] = None,
        preserve_alignments: bool = False,
        preserve_frame_confidence: bool = False,
        confidence_method_cfg: Optional[DictConfig] = None,
    ):
        super().__init__(
            decoder_model=decoder_model,
            joint_model=joint_model,
            blank_index=blank_index,
            max_symbols_per_step=max_symbols_per_step,
            preserve_alignments=preserve_alignments,
            preserve_frame_confidence=preserve_frame_confidence,
            confidence_method_cfg=confidence_method_cfg,
            loop_labels=False,
            use_cuda_graph_decoder=False,
        )
        self.big_blank_durations = big_blank_durations
        self._greedy_decode = (
            self._greedy_decode_blank_as_pad if self.decoder.blank_as_pad else self._greedy_decode_masked
        )
        self._SOS = blank_index - len(big_blank_durations)

    def _greedy_decode_blank_as_pad(
        self,
        x: torch.Tensor,
        out_len: torch.Tensor,
        device: torch.device,
        partial_hypotheses: Optional[List[rnnt_utils.Hypothesis]] = None,
    ):
        return self._greedy_decode_batched_frames(
            x,
            out_len,
            device,
            partial_hypotheses=partial_hypotheses,
            masked=False,
            use_big_blanks=True,
            dedup_blank_alignments=False,
        )

    def _greedy_decode_masked(
        self,
        x: torch.Tensor,
        out_len: torch.Tensor,
        device: torch.device,
        partial_hypotheses: Optional[List[rnnt_utils.Hypothesis]] = None,
    ):
        if partial_hypotheses is not None:
            raise NotImplementedError("`partial_hypotheses` support is not supported")
        if self.big_blank_durations != [1] * len(self.big_blank_durations):
            raise NotImplementedError(
                "Efficient frame-skipping version for multi-blank masked decoding is not supported."
            )
        return self._greedy_decode_batched_frames(
            x,
            out_len,
            device,
            partial_hypotheses=partial_hypotheses,
            masked=True,
            use_big_blanks=False,
            dedup_blank_alignments=False,
            mask_ge_blank=True,
        )


@dataclass
class GreedyRNNTInferConfig:
    """Configuration for sample-level greedy RNN-T / TDT decoding."""

    max_symbols_per_step: Optional[int] = 10
    preserve_alignments: bool = False
    preserve_frame_confidence: bool = False
    tdt_include_token_duration: bool = False
    tdt_include_duration_confidence: bool = False
    confidence_method_cfg: Optional[ConfidenceMethodConfig] = field(default_factory=lambda: ConfidenceMethodConfig())

    def __post_init__(self):
        # OmegaConf.structured ensures that ConfidenceMethodConfig validation always executes.
        self.confidence_method_cfg = OmegaConf.structured(
            self.confidence_method_cfg
            if isinstance(self.confidence_method_cfg, ConfidenceMethodConfig)
            else ConfidenceMethodConfig(**self.confidence_method_cfg)
        )


@dataclass
class GreedyBatchedRNNTInferConfig(GreedyRNNTInferConfig):
    """Configuration for batch-level greedy RNN-T / TDT decoding."""

    loop_labels: bool = True
    use_cuda_graph_decoder: bool = True
    ngram_lm_model: Optional[str] = None
    ngram_lm_alpha: float = 0.0
    boosting_tree: BoostingTreeModelConfig = field(default_factory=BoostingTreeModelConfig)
    boosting_tree_alpha: float = 0.0
    enable_per_stream_biasing: bool = False


class GreedyTDTInfer(_GreedyUnbatchedTransducerInfer):
    """Sequence-level auto-regressive greedy TDT decoder.

    Args:
        durations: Frame jump durations supported by the TDT model.
        include_duration: Include predicted token durations on each `Hypothesis`.
        include_duration_confidence: Pair token confidence with duration confidence in `frame_confidence`.
        See `_GreedyRNNTInfer` for common arguments.
    """

    def __init__(
        self,
        decoder_model: rnnt_abstract.AbstractRNNTDecoder,
        joint_model: rnnt_abstract.AbstractRNNTJoint,
        blank_index: int,
        durations: list,
        max_symbols_per_step: Optional[int] = None,
        preserve_alignments: bool = False,
        preserve_frame_confidence: bool = False,
        include_duration: bool = False,
        include_duration_confidence: bool = False,
        confidence_method_cfg: Optional[DictConfig] = None,
    ):
        super().__init__(
            decoder_model=decoder_model,
            joint_model=joint_model,
            blank_index=blank_index,
            max_symbols_per_step=max_symbols_per_step,
            preserve_alignments=preserve_alignments,
            preserve_frame_confidence=preserve_frame_confidence,
            confidence_method_cfg=confidence_method_cfg,
        )
        self.durations = durations
        self.include_duration = include_duration
        self.include_duration_confidence = include_duration_confidence

    @torch.no_grad()
    def _greedy_decode(
        self, x: torch.Tensor, out_len: torch.Tensor, partial_hypotheses: Optional[rnnt_utils.Hypothesis] = None
    ):
        hypothesis = self._init_unbatched_hypothesis(x.device, partial_hypotheses, with_token_duration=True)

        time_idx = 0
        while time_idx < out_len:
            f = x.narrow(dim=0, start=time_idx, length=1)
            symbols_added = 0
            need_loop = True

            while need_loop and (self.max_symbols is None or symbols_added < self.max_symbols):
                if hypothesis.last_token is None and hypothesis.dec_state is None:
                    last_label = self._SOS
                else:
                    last_label = label_collate([[hypothesis.last_token]])

                g, hidden_prime = self._pred_step(last_label, hypothesis.dec_state)
                logits = self._joint_step(f, g, log_normalize=False)
                logp = logits[0, 0, 0, : -len(self.durations)]
                if self.preserve_frame_confidence:
                    logp = torch.log_softmax(logp, -1)

                duration_logp = torch.log_softmax(logits[0, 0, 0, -len(self.durations) :], dim=-1)
                del g

                if logp.dtype != torch.float32:
                    logp = logp.float()

                v, k = logp.max(0)
                k = k.item()

                _, d_k = duration_logp.max(0)
                skip = self.durations[d_k.item()]

                if self.preserve_alignments:
                    hypothesis.alignments[-1].append((logp.to('cpu'), torch.tensor(k, dtype=torch.int32)))

                if self.preserve_frame_confidence:
                    hypothesis.frame_confidence[-1].append(
                        (self._get_confidence_tensor(logp), self._get_confidence_tensor(duration_logp))
                        if self.include_duration_confidence
                        else self._get_confidence_tensor(logp)
                    )
                del logp

                if k != self._blank_index:
                    hypothesis.y_sequence.append(k)
                    hypothesis.score += float(v)
                    hypothesis.timestamp.append(time_idx)
                    hypothesis.dec_state = hidden_prime
                    hypothesis.last_token = k
                    if self.include_duration:
                        hypothesis.token_duration.append(skip)

                symbols_added += 1
                time_idx += skip
                need_loop = skip == 0

            # Advance manually when the symbol budget expires on a zero-duration prediction.
            if skip == 0:
                skip = 1
                time_idx += 1

            if self.preserve_alignments:
                for _ in range(skip):
                    hypothesis.alignments.append([])
            if self.preserve_frame_confidence:
                for _ in range(skip):
                    hypothesis.frame_confidence.append([])

        return self._finalize_unbatched_hypothesis(hypothesis)


class GreedyBatchedTDTInfer(_GreedyBatchedTransducerInfer):
    """Batch-level greedy TDT decoder using label-looping.

    Args:
        durations: Frame jump durations supported by the TDT model.
        include_duration: Include predicted token durations on each `Hypothesis`.
        include_duration_confidence: Pair token confidence with duration confidence in `frame_confidence`.
        use_cuda_graph_decoder: Enable CUDA graphs for decoding when supported.
        fusion_models: Optional list of GPU n-gram LM / boosting tree models.
        fusion_models_alpha: Fusion weights matching `fusion_models`.
        enable_per_stream_biasing: Enable multi-biasing model for per-stream customization.
        See `_GreedyRNNTInfer` for common arguments.
    """

    def __init__(
        self,
        decoder_model: rnnt_abstract.AbstractRNNTDecoder,
        joint_model: rnnt_abstract.AbstractRNNTJoint,
        blank_index: int,
        durations: List[int],
        max_symbols_per_step: Optional[int] = None,
        preserve_alignments: bool = False,
        preserve_frame_confidence: bool = False,
        exclude_blank_from_confidence: bool = False,
        include_duration: bool = False,
        include_duration_confidence: bool = False,
        confidence_method_cfg: Optional[DictConfig] = None,
        use_cuda_graph_decoder: bool = True,
        fusion_models: Optional[List[NGramGPULanguageModel]] = None,
        fusion_models_alpha: Optional[List[float]] = None,
        enable_per_stream_biasing: bool = False,
    ):
        super().__init__(
            decoder_model=decoder_model,
            joint_model=joint_model,
            blank_index=blank_index,
            max_symbols_per_step=max_symbols_per_step,
            preserve_alignments=preserve_alignments,
            preserve_frame_confidence=preserve_frame_confidence,
            confidence_method_cfg=confidence_method_cfg,
        )
        self.durations = durations
        self.include_duration = include_duration
        self.include_duration_confidence = include_duration_confidence
        self.exclude_blank_from_confidence = exclude_blank_from_confidence
        self.decoding_computer = None

        if self.decoder.blank_as_pad:
            self.decoding_computer = GreedyBatchedTDTLabelLoopingComputer(
                decoder=self.decoder,
                joint=self.joint,
                blank_index=self._blank_index,
                durations=self.durations,
                max_symbols_per_step=self.max_symbols,
                preserve_alignments=preserve_alignments,
                preserve_step_confidence=preserve_frame_confidence,
                exclude_blank_from_confidence=self.exclude_blank_from_confidence,
                include_duration=include_duration,
                include_duration_confidence=include_duration_confidence,
                confidence_method_cfg=confidence_method_cfg,
                allow_cuda_graphs=use_cuda_graph_decoder,
                fusion_models=fusion_models,
                fusion_models_alpha=fusion_models_alpha,
                enable_per_stream_biasing=enable_per_stream_biasing,
            )
            self._greedy_decode = self._greedy_decode_blank_as_pad_loop_labels
        else:
            if fusion_models is not None:
                raise NotImplementedError("Fusion models are not implemented with `blank_as_pad=False`")
            if enable_per_stream_biasing:
                raise NotImplementedError("Per-stream biasing is not implemented with `blank_as_pad=False`")
            self._greedy_decode = self._greedy_decode_masked

    def _greedy_decode_masked(
        self,
        x: torch.Tensor,
        out_len: torch.Tensor,
        device: torch.device,
        partial_hypotheses: Optional[List[rnnt_utils.Hypothesis]] = None,
    ):
        raise NotImplementedError("masked greedy-batched decode is not supported for TDT models.")

    def disable_cuda_graphs(self) -> bool:
        """Disable CUDA graphs (e.g., for decoding during training)."""
        if self.decoding_computer is not None:
            return self.decoding_computer.disable_cuda_graphs()
        return False

    def maybe_enable_cuda_graphs(self) -> bool:
        """Enable CUDA graphs if allowed."""
        if self.decoding_computer is not None:
            return self.decoding_computer.maybe_enable_cuda_graphs()
        return False


def _states_to_device(dec_state, device='cpu'):
    if torch.is_tensor(dec_state):
        return dec_state.to(device)
    if isinstance(dec_state, (list, tuple)):
        return tuple(_states_to_device(dec_i, device) for dec_i in dec_state)
    return dec_state


def _apply_log_normalize(logits: torch.Tensor, log_normalize: Optional[bool]) -> torch.Tensor:
    if (log_normalize is None and not logits.is_cuda) or log_normalize:
        return logits.log_softmax(dim=len(logits.shape) - 1)
    return logits
