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

import copy
import re
from abc import abstractmethod, abstractproperty
from dataclasses import dataclass, field, is_dataclass
from typing import Dict, List, Optional, Set, Union

import torch
from omegaconf import OmegaConf

from nemo.collections.asr.parts.context_biasing import BoostingTreeModelConfig, GPUBoostingTreeModel
from nemo.collections.asr.parts.submodules import rnnt_beam_decoding, rnnt_greedy_decoding, tdt_beam_decoding
from nemo.collections.asr.parts.submodules.ngram_lm import NGramGPULanguageModel
from nemo.collections.asr.parts.utils.asr_confidence_utils import ConfidenceConfig, ConfidenceMixin
from nemo.collections.asr.parts.utils.batched_beam_decoding_utils import BlankLMScoreMode, PruningMode
from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis, NBestHypotheses
from nemo.collections.asr.parts.utils.timestamp_utils import get_segment_offsets, get_words_offsets
from nemo.collections.asr.parts.utils.tokenizer_utils import define_spe_tokenizer_type, extract_punctuation_from_vocab
from nemo.collections.common.tokenizers.aggregate_tokenizer import AggregateTokenizer
from nemo.collections.common.tokenizers.tokenizer_spec import TokenizerSpec
from nemo.utils import logging
from nemo.utils.enum import PrettyStrEnum
from nemo.utils.serialization import register_checkpoint_schema_types

try:
    import kenlm

    KENLM_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    KENLM_AVAILABLE = False


class TransducerModelType(PrettyStrEnum):
    RNNT = "rnnt"
    TDT = "tdt"
    MULTI_BLANK = "multi_blank"


class TransducerDecodingStrategyType(PrettyStrEnum):
    GREEDY = "greedy"
    GREEDY_BATCH = "greedy_batch"
    BEAM = "beam"
    TSD = "tsd"
    MAES = "maes"
    ALSD = "alsd"
    MALSD_BATCH = "malsd_batch"
    MAES_BATCH = "maes_batch"


TRANSDUCER_SUPPORTED_STRATEGIES: dict[TransducerModelType, set[TransducerDecodingStrategyType]] = {
    TransducerModelType.RNNT: {
        TransducerDecodingStrategyType.GREEDY,
        TransducerDecodingStrategyType.GREEDY_BATCH,
        TransducerDecodingStrategyType.BEAM,
        TransducerDecodingStrategyType.MAES,
        TransducerDecodingStrategyType.ALSD,
        TransducerDecodingStrategyType.TSD,
        TransducerDecodingStrategyType.MALSD_BATCH,
        TransducerDecodingStrategyType.MAES_BATCH,
    },
    TransducerModelType.TDT: {
        TransducerDecodingStrategyType.GREEDY,
        TransducerDecodingStrategyType.GREEDY_BATCH,
        TransducerDecodingStrategyType.BEAM,
        TransducerDecodingStrategyType.MAES,
        TransducerDecodingStrategyType.MALSD_BATCH,
    },
    TransducerModelType.MULTI_BLANK: {
        TransducerDecodingStrategyType.GREEDY,
        TransducerDecodingStrategyType.GREEDY_BATCH,
    },
}


class AbstractRNNTDecoding(ConfidenceMixin):
    """Base transducer (RNN-T, TDT, multi-blank) decoding driver with postprocessing.

    Instantiates the configured greedy or beam decoder (see :class:`RNNTDecodingConfig` for all
    config keys, including ``strategy``, ``greedy``, ``beam``, ``confidence_cfg``, timestamp, and
    language-tag options) and decodes raw hypotheses into text, timestamps, and confidence scores.

    Args:
        decoding_cfg: Mapping or :class:`RNNTDecodingConfig` specifying decoding options.
        decoder: Prediction network module.
        joint: Joint network module.
        blank_id: Token index of the transducer blank symbol.
        supported_punctuation: Optional set of punctuation tokens for spacing cleanup and timestamp refinement.
    """

    def __init__(self, decoding_cfg, decoder, joint, blank_id: int, supported_punctuation: Optional[Set] = None):
        super(AbstractRNNTDecoding, self).__init__()

        if is_dataclass(decoding_cfg):
            decoding_cfg = OmegaConf.structured(decoding_cfg)

        self.cfg = decoding_cfg
        self.blank_id = blank_id
        self.supported_punctuation = supported_punctuation
        self.num_extra_outputs = joint.num_extra_outputs
        self.big_blank_durations = self.cfg.get("big_blank_durations", None)
        self.durations = self.cfg.get("durations", None)
        self.compute_hypothesis_token_set = self.cfg.get("compute_hypothesis_token_set", False)
        self.compute_langs = decoding_cfg.get('compute_langs', False)
        self.preserve_alignments = self.cfg.get('preserve_alignments', None)
        self.joint_fused_batch_size = self.cfg.get('fused_batch_size', None)
        self.compute_timestamps = self.cfg.get('compute_timestamps', None)
        self.tdt_include_token_duration = self.cfg.get('tdt_include_token_duration', False)
        self.word_seperator = self.cfg.get('word_seperator', ' ')
        self.segment_seperators = self.cfg.get('segment_seperators', ['.', '?', '!'])
        self.segment_gap_threshold = self.cfg.get('segment_gap_threshold', None)

        self._is_tdt = self.durations is not None and self.durations != []
        self._with_multiple_blanks = self.big_blank_durations is not None and len(self.big_blank_durations) > 0

        if self._is_tdt:
            if blank_id == 0:
                raise ValueError("blank_id must equal len(non_blank_vocabs) for TDT models")
            if self._with_multiple_blanks:
                raise ValueError("duration and big_blank_durations can't both be not None")

        if self._with_multiple_blanks and blank_id == 0:
            raise ValueError("blank_id must equal len(vocabs) for multi-blank RNN-T models")

        strategy = TransducerDecodingStrategyType(self.cfg.strategy)

        if self._is_tdt:
            model_type = TransducerModelType.TDT
        elif self._with_multiple_blanks:
            model_type = TransducerModelType.MULTI_BLANK
        else:
            model_type = TransducerModelType.RNNT

        self._model_type = model_type
        self._decoding_strategy_type = strategy

        if self.preserve_alignments is None:
            if self.cfg.strategy in ['greedy', 'greedy_batch']:
                self.preserve_alignments = self.cfg.greedy.get('preserve_alignments', False)
            elif self.cfg.strategy in ['beam', 'tsd', 'alsd', 'maes']:
                self.preserve_alignments = self.cfg.beam.get('preserve_alignments', False)

        if self.compute_timestamps is None:
            if self.cfg.strategy in ['greedy', 'greedy_batch']:
                self.compute_timestamps = self.cfg.greedy.get('compute_timestamps', False)
            elif self.cfg.strategy in ['beam', 'tsd', 'alsd', 'maes']:
                self.compute_timestamps = self.cfg.beam.get('compute_timestamps', False)

        # Strip only a single space before punctuation (models with space-prefixed punctuation in vocab);
        # multiple spaces are model prediction errors and intentionally left intact.
        if self.supported_punctuation:
            punct_pattern = '|'.join([re.escape(p) for p in self.supported_punctuation])
            self.space_before_punct_pattern = re.compile(r'(\s)(' + punct_pattern + ')')

        self.set_strip_lang_tags(
            self.cfg.get('strip_lang_tags', False),
            lang_tag_pattern=self.cfg.get('lang_tag_pattern', None),
        )

        self._init_confidence(self.cfg.get('confidence_cfg', None))

        if model_type is TransducerModelType.TDT:
            self.tdt_include_token_duration = self.tdt_include_token_duration or self.compute_timestamps
            self._compute_offsets = self._compute_offsets_tdt
            self._refine_timestamps = self._refine_timestamps_tdt

        if (
            not self.preserve_frame_confidence
            and self.cfg.strategy in ['beam', 'tsd', 'alsd', 'maes']
            and self.cfg.beam.get('preserve_frame_confidence', False)
        ):
            raise NotImplementedError(f"Confidence calculation is not supported for strategy `{self.cfg.strategy}`")

        is_greedy = strategy in {TransducerDecodingStrategyType.GREEDY, TransducerDecodingStrategyType.GREEDY_BATCH}
        sub_cfg = self.cfg.greedy if is_greedy else self.cfg.beam
        ngram_lm_model = sub_cfg.get('ngram_lm_model', None)
        ngram_lm_alpha = sub_cfg.get('ngram_lm_alpha', 0)
        boosting_tree = sub_cfg.get('boosting_tree', None)
        boosting_tree_alpha = sub_cfg.get('boosting_tree_alpha', 0)

        fusion_models, fusion_models_alpha = [], []
        if ngram_lm_model is not None:
            if strategy is TransducerDecodingStrategyType.MAES:
                fusion_models.append(self._load_kenlm_model(ngram_lm_model))
            else:
                fusion_models.append(NGramGPULanguageModel.from_file(lm_path=ngram_lm_model, vocab_size=self.blank_id))
            fusion_models_alpha.append(ngram_lm_alpha)
        if boosting_tree and not BoostingTreeModelConfig.is_empty(boosting_tree):
            if strategy is TransducerDecodingStrategyType.MAES:
                raise NotImplementedError(
                    f"Model {model_type} with strategy `{strategy}` does not support boosting tree."
                )
            fusion_models.append(
                GPUBoostingTreeModel.from_config(boosting_tree, tokenizer=getattr(self, 'tokenizer', None))
            )
            fusion_models_alpha.append(boosting_tree_alpha)
        if not fusion_models:
            fusion_models = None
            fusion_models_alpha = None

        self.decoding = self._build_decoder(
            strategy=strategy,
            model_type=model_type,
            decoder=decoder,
            joint=joint,
            fusion_models=fusion_models,
            fusion_models_alpha=fusion_models_alpha,
        )

        self.update_joint_fused_batch_size()
        self.restart_token_ids = self._resolve_restart_token_ids()

    def _build_decoder(self, strategy, model_type, decoder, joint, fusion_models, fusion_models_alpha):
        """Instantiate the concrete greedy or beam inference module for ``(strategy, model_type)``."""
        if strategy in {TransducerDecodingStrategyType.GREEDY, TransducerDecodingStrategyType.GREEDY_BATCH}:
            greedy_kwargs = dict(
                decoder_model=decoder,
                joint_model=joint,
                blank_index=self.blank_id,
                max_symbols_per_step=(
                    self.cfg.greedy.get('max_symbols', None) or self.cfg.greedy.get('max_symbols_per_step', None)
                ),
                preserve_alignments=self.preserve_alignments,
                preserve_frame_confidence=self.preserve_frame_confidence,
                confidence_method_cfg=self.confidence_method_cfg,
            )
            if strategy is TransducerDecodingStrategyType.GREEDY:
                if fusion_models is not None:
                    hint = (
                        ""
                        if model_type is TransducerModelType.MULTI_BLANK
                        else " Recommended greedy strategy with LM is `greedy_batch`."
                    )
                    raise NotImplementedError(
                        f"Model {model_type} with strategy `{strategy}` does not support n-gram LM models and boosting tree.{hint}"
                    )
                if model_type is TransducerModelType.RNNT:
                    return rnnt_greedy_decoding.GreedyRNNTInfer(**greedy_kwargs)
                if model_type is TransducerModelType.TDT:
                    return rnnt_greedy_decoding.GreedyTDTInfer(
                        **greedy_kwargs,
                        durations=self.durations,
                        include_duration=self.tdt_include_token_duration,
                        include_duration_confidence=self.tdt_include_duration_confidence,
                    )
                if model_type is TransducerModelType.MULTI_BLANK:
                    return rnnt_greedy_decoding.GreedyMultiblankRNNTInfer(
                        **greedy_kwargs, big_blank_durations=self.big_blank_durations
                    )
            else:
                if model_type is TransducerModelType.MULTI_BLANK:
                    if fusion_models is not None:
                        raise NotImplementedError(
                            f"Model {model_type} with strategy `{strategy}` does not support n-gram LM models and boosting tree."
                        )
                    return rnnt_greedy_decoding.GreedyBatchedMultiblankRNNTInfer(
                        **greedy_kwargs, big_blank_durations=self.big_blank_durations
                    )
                batch_kwargs = dict(
                    **greedy_kwargs,
                    exclude_blank_from_confidence=self.exclude_blank_from_confidence,
                    use_cuda_graph_decoder=self.cfg.greedy.get('use_cuda_graph_decoder', True),
                    fusion_models=fusion_models,
                    fusion_models_alpha=fusion_models_alpha,
                    enable_per_stream_biasing=self.cfg.greedy.get('enable_per_stream_biasing', False),
                )
                if model_type is TransducerModelType.RNNT:
                    return rnnt_greedy_decoding.GreedyBatchedRNNTInfer(
                        **batch_kwargs, loop_labels=self.cfg.greedy.get('loop_labels', True)
                    )
                if model_type is TransducerModelType.TDT:
                    return rnnt_greedy_decoding.GreedyBatchedTDTInfer(
                        **batch_kwargs,
                        durations=self.durations,
                        include_duration=self.tdt_include_token_duration,
                        include_duration_confidence=self.tdt_include_duration_confidence,
                    )

        if strategy not in TRANSDUCER_SUPPORTED_STRATEGIES[model_type]:
            raise NotImplementedError(
                f"Transducer model of {model_type} type does not support {strategy} strategy. "
                f"Supported strategies: {', '.join(map(str, TRANSDUCER_SUPPORTED_STRATEGIES[model_type]))}"
            )

        if strategy in {
            TransducerDecodingStrategyType.BEAM,
            TransducerDecodingStrategyType.TSD,
            TransducerDecodingStrategyType.ALSD,
            TransducerDecodingStrategyType.MAES,
        }:
            if strategy is not TransducerDecodingStrategyType.MAES and fusion_models is not None:
                raise NotImplementedError(
                    f"Model {model_type} with strategy `{strategy}` does not support n-gram LM models and boosting tree."
                    "Recommended beam decoding strategy with LM is `malsd_batch`."
                )
            logging.warning(
                f"Decoding strategy `{strategy}` is experimental. "
                "Recommended beam decoding strategy is `malsd_batch`."
            )
            beam_kwargs = dict(
                decoder_model=decoder,
                joint_model=joint,
                beam_size=self.cfg.beam.beam_size,
                return_best_hypothesis=self.cfg.beam.get('return_best_hypothesis', True),
                search_type='default' if strategy is TransducerDecodingStrategyType.BEAM else str(strategy),
                score_norm=self.cfg.beam.get('score_norm', True),
                softmax_temperature=self.cfg.beam.get('softmax_temperature', 1.0),
                preserve_alignments=self.preserve_alignments,
            )
            if strategy is TransducerDecodingStrategyType.TSD:
                beam_kwargs['tsd_max_sym_exp_per_step'] = self.cfg.beam.get('tsd_max_sym_exp', 10)
            elif strategy is TransducerDecodingStrategyType.ALSD:
                beam_kwargs['alsd_max_target_len'] = self.cfg.beam.get('alsd_max_target_len', 2)
            elif strategy is TransducerDecodingStrategyType.MAES:
                beam_kwargs.update(
                    maes_num_steps=self.cfg.beam.get('maes_num_steps', 2),
                    maes_prefix_alpha=self.cfg.beam.get('maes_prefix_alpha', 1),
                    maes_expansion_gamma=self.cfg.beam.get('maes_expansion_gamma', 2.3),
                    maes_expansion_beta=self.cfg.beam.get('maes_expansion_beta', 2.0),
                    ngram_lm_model=fusion_models[0] if fusion_models is not None else None,
                    ngram_lm_alpha=fusion_models_alpha[0] if fusion_models_alpha is not None else 0.0,
                )
                if model_type is TransducerModelType.RNNT:
                    beam_kwargs['hat_subtract_ilm'] = self.cfg.beam.get('hat_subtract_ilm', False)
                    beam_kwargs['hat_ilm_weight'] = self.cfg.beam.get('hat_ilm_weight', 0.0)
            if model_type is TransducerModelType.TDT:
                return tdt_beam_decoding.BeamTDTInfer(**beam_kwargs, durations=self.durations)
            return rnnt_beam_decoding.BeamRNNTInfer(**beam_kwargs)

        batched_beam_kwargs = dict(
            decoder_model=decoder,
            joint_model=joint,
            blank_index=self.blank_id,
            beam_size=self.cfg.beam.beam_size,
            search_type=str(strategy),
            preserve_alignments=self.preserve_alignments,
            fusion_models=fusion_models,
            fusion_models_alpha=fusion_models_alpha,
            blank_lm_score_mode=self.cfg.beam.get('blank_lm_score_mode', BlankLMScoreMode.LM_WEIGHTED_FULL),
            pruning_mode=self.cfg.beam.get('pruning_mode', PruningMode.LATE),
            score_norm=self.cfg.beam.get('score_norm', True),
            return_best_hypothesis=self.cfg.beam.get('return_best_hypothesis', True),
            enable_per_stream_biasing=self.cfg.beam.get('enable_per_stream_biasing', False),
        )
        if strategy is TransducerDecodingStrategyType.MALSD_BATCH:
            batched_beam_kwargs.update(
                max_symbols_per_step=self.cfg.beam.get("max_symbols", 10),
                allow_cuda_graphs=self.cfg.beam.get('allow_cuda_graphs', True),
                preserve_step_confidence=self.preserve_frame_confidence,
                confidence_method_cfg=self.confidence_method_cfg,
            )
            if model_type is TransducerModelType.TDT:
                return tdt_beam_decoding.BeamBatchedTDTInfer(
                    **batched_beam_kwargs,
                    durations=self.durations,
                    include_duration_confidence=self.tdt_include_duration_confidence,
                )
            return rnnt_beam_decoding.BeamBatchedRNNTInfer(**batched_beam_kwargs)

        # TransducerDecodingStrategyType.MAES_BATCH, RNNT
        return rnnt_beam_decoding.BeamBatchedRNNTInfer(
            **batched_beam_kwargs,
            maes_num_steps=self.cfg.beam.get('maes_num_steps', 2),
            maes_expansion_beta=self.cfg.beam.get('maes_expansion_beta', 2),
            maes_expansion_gamma=self.cfg.beam.get('maes_expansion_gamma', 2.3),
            allow_cuda_graphs=self.cfg.beam.get('allow_cuda_graphs', False),
        )

    def set_strip_lang_tags(self, strip_lang_tags: bool, lang_tag_pattern: Optional[str] = None):
        """Toggle language-tag stripping on decoded text.

        Args:
            strip_lang_tags: Whether ``decode_tokens_to_str_with_strip_punctuation``
                should remove language tags from its output.
            lang_tag_pattern: Optional regex string describing the tag to strip.
                Defaults to ``\\s*<[a-z]{2}-[A-Z]{2}>``. Ignored when ``strip_lang_tags`` is False.
        """
        self.strip_lang_tags = strip_lang_tags
        if strip_lang_tags:
            pattern = lang_tag_pattern if lang_tag_pattern is not None else r'\s*<[a-z]{2}-[A-Z]{2}>'
            logging.info(f"Setting strip_lang_tags to True with lang_tag_pattern={pattern!r}")
            self.lang_tag_pattern = re.compile(pattern)

    @abstractproperty
    def tokenizer_type(self):
        """Tokenizer type string used for timestamp extraction."""
        raise NotImplementedError()

    def rnnt_decoder_predictions_tensor(
        self,
        encoder_output: torch.Tensor,
        encoded_lengths: torch.Tensor,
        return_hypotheses: bool = False,
        partial_hypotheses: Optional[List[Hypothesis]] = None,
    ) -> Union[List[Hypothesis], List[List[Hypothesis]]]:
        """Autoregressively decode ``encoder_output`` of shape ``[B, D, T]`` and postprocess hypotheses."""
        with torch.inference_mode():
            hypotheses_list = self.decoding(
                encoder_output=encoder_output, encoded_lengths=encoded_lengths, partial_hypotheses=partial_hypotheses
            )[0]

        return self.postprocess_hypotheses(hypotheses_list, return_hypotheses=return_hypotheses)

    def postprocess_hypotheses(
        self, hypotheses_list: List[Union[Hypothesis, NBestHypotheses]], return_hypotheses: bool = False
    ) -> Union[List[Hypothesis], List[List[Hypothesis]]]:
        """Decode text and compute timestamps/confidence for raw hypotheses."""
        if isinstance(hypotheses_list[0], NBestHypotheses):
            all_hypotheses = []
            for nbest_hyp in hypotheses_list:
                decoded_hyps = self.decode_hypothesis(nbest_hyp.n_best_hypotheses)
                if self.compute_timestamps is True:
                    timestamp_type = self.cfg.get('rnnt_timestamp_type', 'all')
                    decoded_hyps = [self.compute_rnnt_timestamps(h, timestamp_type) for h in decoded_hyps]
                all_hypotheses.append(decoded_hyps)

            if return_hypotheses:
                return all_hypotheses
            return [[Hypothesis(h.score, h.y_sequence, h.text) for h in hh] for hh in all_hypotheses]

        hypotheses = self.decode_hypothesis(hypotheses_list)
        if self.compute_timestamps is True:
            timestamp_type = self.cfg.get('rnnt_timestamp_type', 'all')
            hypotheses = [self.compute_rnnt_timestamps(h, timestamp_type) for h in hypotheses]

        if return_hypotheses:
            if self.preserve_frame_confidence and (self.preserve_word_confidence or self.preserve_token_confidence):
                hypotheses = self.compute_confidence(hypotheses)
            return hypotheses

        return [Hypothesis(h.score, h.y_sequence, h.text) for h in hypotheses]

    def decode_hypothesis(self, hypotheses_list: List[Hypothesis]) -> List[Union[Hypothesis, NBestHypotheses]]:
        """Decode token IDs in each hypothesis into ``hyp.text`` (and ``hyp.tokens`` if enabled)."""
        for hyp in hypotheses_list:
            prediction = hyp.y_sequence
            if type(prediction) != list:
                prediction = prediction.tolist()

            if self.big_blank_durations is not None and self.big_blank_durations != []:
                num_extra_outputs = len(self.big_blank_durations)
                prediction = [p for p in prediction if p < self.blank_id - num_extra_outputs]
            elif self._is_tdt:
                prediction = [p for p in prediction if p < self.blank_id]
            else:
                prediction = [p for p in prediction if p != self.blank_id]

            hyp.text = self.decode_tokens_to_str_with_strip_punctuation(prediction)
            if self.compute_hypothesis_token_set:
                hyp.tokens = self.decode_ids_to_tokens(prediction)

        return hypotheses_list

    def compute_confidence(self, hypotheses_list: List[Hypothesis]) -> List[Hypothesis]:
        """Compute token-level and/or word-level confidence scores from ``frame_confidence``."""
        if self._is_tdt:
            if self.exclude_blank_from_confidence and all(
                hyp.non_blank_step_confidence_precomputed is not None for hyp in hypotheses_list
            ):
                for hyp in hypotheses_list:
                    if self.tdt_include_duration_confidence:
                        hyp.token_confidence = [
                            self._aggregate_confidence(c) for c in hyp.non_blank_step_confidence_precomputed
                        ]
                    else:
                        hyp.token_confidence = hyp.non_blank_step_confidence_precomputed
            else:
                maybe_pre_aggregate = (
                    (lambda x: self._aggregate_confidence(x))
                    if self.tdt_include_duration_confidence
                    else (lambda x: x)
                )
                for hyp in hypotheses_list:
                    token_confidence = []
                    subsequent_blank_confidence = []
                    # Walk backwards because trailing <blank> tokens belong to the preceding non-blank token.
                    for fc, fa in zip(hyp.frame_confidence[::-1], hyp.alignments[::-1]):
                        for i, a in reversed(list(enumerate(fa))):
                            if a[-1] == self.blank_id:
                                if not self.exclude_blank_from_confidence:
                                    subsequent_blank_confidence.append(maybe_pre_aggregate(fc[i]))
                            elif not subsequent_blank_confidence:
                                token_confidence.append(maybe_pre_aggregate(fc[i]))
                            else:
                                token_confidence.append(
                                    self._aggregate_confidence(
                                        [maybe_pre_aggregate(fc[i])] + subsequent_blank_confidence
                                    )
                                )
                                subsequent_blank_confidence = []
                    hyp.token_confidence = token_confidence[::-1]
        else:
            if self.exclude_blank_from_confidence:
                for hyp in hypotheses_list:
                    hyp.token_confidence = hyp.non_blank_frame_confidence
            else:
                for hyp in hypotheses_list:
                    timestep = hyp.timestamp.tolist() if isinstance(hyp.timestamp, torch.Tensor) else hyp.timestamp
                    offset = 0
                    token_confidence = []
                    if len(timestep) > 0:
                        for ts, te in zip(timestep, timestep[1:] + [len(hyp.frame_confidence)]):
                            if ts != te:
                                token_confidence.append(
                                    self._aggregate_confidence(
                                        [hyp.frame_confidence[ts][offset]]
                                        + [fc[0] for fc in hyp.frame_confidence[ts + 1 : te]]
                                    )
                                )
                                offset = 0
                            else:
                                token_confidence.append(hyp.frame_confidence[ts][offset])
                                offset += 1
                    hyp.token_confidence = token_confidence

        if self.preserve_word_confidence:
            for hyp in hypotheses_list:
                hyp.word_confidence = self._aggregate_token_confidence(hyp)
        return hypotheses_list

    @abstractmethod
    def decode_tokens_to_str(self, tokens: List[int]) -> str:
        """Decode a list of token strings into a single string."""
        raise NotImplementedError()

    @abstractmethod
    def decode_ids_to_tokens(self, tokens: List[int]) -> List[str]:
        """Decode a list of token IDs into token strings."""
        raise NotImplementedError()

    @abstractmethod
    def decode_tokens_to_lang(self, tokens: List[int]) -> str:
        """Compute the most likely language ID string given token IDs."""
        raise NotImplementedError()

    @abstractmethod
    def decode_ids_to_langs(self, tokens: List[int]) -> List[str]:
        """Decode a list of token IDs into per-token language IDs."""
        raise NotImplementedError()

    def decode_ids_to_str(self, tokens: List[int]) -> str:
        """Decode a list of token IDs into a string."""
        if hasattr(self, 'tokenizer') and isinstance(self.tokenizer, AggregateTokenizer):
            return self.tokenizer.ids_to_text(tokens)
        return self.decode_tokens_to_str(self.decode_ids_to_tokens(tokens))

    def decode_tokens_to_str_with_strip_punctuation(self, tokens: List[int]) -> str:
        """Decode token IDs to text, strip space before supported punctuation, and optionally strip lang tags."""
        text = self.decode_ids_to_str(tokens)
        if self.supported_punctuation:
            text = self.space_before_punct_pattern.sub(r'\2', text)
        if self.strip_lang_tags:
            text = self.lang_tag_pattern.sub('', text).strip()
        return text

    def update_joint_fused_batch_size(self):
        """Update or disable the joint module's fused batch size according to ``joint_fused_batch_size``."""
        if self.joint_fused_batch_size is None:
            return

        if not hasattr(self.decoding.joint, 'set_fused_batch_size'):
            logging.warning(
                "The joint module does not have `set_fused_batch_size(int)` as a setter function.\n"
                "Ignoring update of joint fused batch size."
            )
            return

        if not hasattr(self.decoding.joint, 'set_fuse_loss_wer'):
            logging.warning(
                "The joint module does not have `set_fuse_loss_wer(bool, RNNTLoss, RNNTWER)` "
                "as a setter function.\n"
                "Ignoring update of joint fused batch size."
            )
            return

        if self.joint_fused_batch_size > 0:
            self.decoding.joint.set_fused_batch_size(self.joint_fused_batch_size)
        else:
            logging.info("Joint fused batch size <= 0; Will temporarily disable fused batch step in the Joint.")
            self.decoding.joint.set_fuse_loss_wer(False)

    def compute_rnnt_timestamps(self, hypothesis: Hypothesis, timestamp_type: str = "all"):
        """Compute character/subword, word, and/or segment timestamps and attach them to ``hypothesis.timestamp``."""
        assert timestamp_type in ['char', 'word', 'segment', 'all']

        char_offsets = self._compute_offsets(hypothesis, self.blank_id)
        y_sequence_blank_removed = [t for t in hypothesis.y_sequence if t != self.blank_id]

        if len(char_offsets) != len(y_sequence_blank_removed):
            raise ValueError(
                f"`char_offsets`: {char_offsets} and `processed_tokens`: {y_sequence_blank_removed}"
                " have to be of the same length, but are: "
                f"`len(offsets)`: {len(char_offsets)} and `len(processed_tokens)`:"
                f" {len(y_sequence_blank_removed)}"
            )

        encoded_char_offsets = copy.deepcopy(char_offsets)

        for i, offsets in enumerate(char_offsets):
            chars_text = []
            chars_tokens = []
            for char in offsets['char']:
                assert char != self.blank_id, "Offsets should not contain blank tokens"
                chars_tokens.append(self.decode_ids_to_tokens([int(char)])[0])
                chars_text.append(self.decode_ids_to_str([int(char)]))
            char_offsets[i]["char"] = chars_text
            encoded_char_offsets[i]["char"] = chars_tokens

        encoded_char_offsets, char_offsets = self._refine_timestamps(
            encoded_char_offsets, char_offsets, self.supported_punctuation
        )

        word_offsets = None
        if timestamp_type in ['word', 'segment', 'all']:
            word_offsets = get_words_offsets(
                char_offsets=char_offsets,
                encoded_char_offsets=encoded_char_offsets,
                word_delimiter_char=self.word_seperator,
                supported_punctuation=self.supported_punctuation,
                tokenizer_type=self.tokenizer_type,
                decode_tokens_to_str=self.decode_tokens_to_str,
            )

        segment_offsets = None
        if timestamp_type in ['segment', 'all']:
            segment_offsets = get_segment_offsets(
                word_offsets,
                segment_delimiter_tokens=self.segment_seperators,
                supported_punctuation=self.supported_punctuation,
                segment_gap_threshold=self.segment_gap_threshold,
            )

        timestep_info = hypothesis.timestamp if len(hypothesis.timestamp) > 0 else []
        hypothesis.timestamp = {"timestep": timestep_info}

        if char_offsets is not None and timestamp_type in ['char', 'all']:
            hypothesis.timestamp['char'] = char_offsets
        if word_offsets is not None and timestamp_type in ['word', 'all']:
            hypothesis.timestamp['word'] = word_offsets
        if segment_offsets is not None and timestamp_type in ['segment', 'all']:
            hypothesis.timestamp['segment'] = segment_offsets

        return hypothesis

    @staticmethod
    def _compute_offsets(hypothesis: Hypothesis, blank_id: int) -> List[Dict[str, Union[str, int]]]:
        """Compute non-blank token start/end frame offsets for RNN-T hypotheses."""
        if isinstance(hypothesis.timestamp, torch.Tensor):
            hypothesis.timestamp = hypothesis.timestamp.cpu().tolist()

        return [
            {"char": [t], "start_offset": s, "end_offset": s + 1}
            for t, s in zip(hypothesis.y_sequence, hypothesis.timestamp)
            if t != blank_id
        ]

    @staticmethod
    def _compute_offsets_tdt(hypothesis: Hypothesis, blank_id: int, *args) -> List[Dict[str, Union[str, int]]]:
        """Compute non-blank token start/end frame offsets for TDT hypotheses using predicted durations."""
        if isinstance(hypothesis.timestamp, torch.Tensor):
            hypothesis.token_duration = hypothesis.token_duration.cpu().tolist()
            hypothesis.timestamp = hypothesis.timestamp.cpu().tolist()

        return [
            {"char": [t], "start_offset": s, "end_offset": s + d}
            for t, s, d in zip(hypothesis.y_sequence, hypothesis.timestamp, hypothesis.token_duration)
            if t != blank_id
        ]

    @staticmethod
    def _refine_timestamps(
        encoded_char_offsets: List[Dict[str, Union[str, int]]],
        char_offsets: List[Dict[str, Union[str, int]]],
        supported_punctuation: Optional[Set] = None,
    ) -> List[Dict[str, Union[str, int]]]:
        return encoded_char_offsets, char_offsets

    @staticmethod
    def _refine_timestamps_tdt(
        encoded_char_offsets: List[Dict[str, Union[str, int]]],
        char_offsets: List[Dict[str, Union[str, int]]],
        supported_punctuation: Optional[Set] = None,
    ) -> List[Dict[str, Union[str, int]]]:
        if not supported_punctuation:
            return encoded_char_offsets, char_offsets

        for i, offset in enumerate(char_offsets):
            # Snap punctuation emitted after silence to the end of the preceding token.
            if offset['char'][0] in supported_punctuation and i > 0:
                encoded_char_offsets[i]['start_offset'] = offset['start_offset'] = char_offsets[i - 1]['end_offset']
                encoded_char_offsets[i]['end_offset'] = offset['end_offset'] = offset['start_offset']

        return encoded_char_offsets, char_offsets

    @staticmethod
    def _load_kenlm_model(ngram_lm_model: str):
        """Load a KenLM model from ``ngram_lm_model`` path."""
        if KENLM_AVAILABLE:
            return kenlm.Model(ngram_lm_model)
        raise ImportError("KenLM package (https://github.com/kpu/kenlm) is not installed. Use ngram_lm_model=None.")

    def _resolve_restart_token_ids(self) -> List[int]:
        """Validate ``restart_after_tokens`` against the decoding setup and return their token IDs."""
        tokens = self.cfg.get('restart_after_tokens', None)
        if not tokens:
            return []
        if getattr(self.decoding, 'decoding_computer', None) is None:
            raise NotImplementedError(
                "`restart_after_tokens` is only supported with `greedy_batch` decoding using label looping, "
                f"got strategy={self.cfg.strategy}"
            )
        tokenizer = getattr(self, 'tokenizer', None)
        if tokenizer is None:
            vocabulary = {label: idx for idx, label in self.labels_map.items()}
        token_ids = []
        for token in tokens:
            if tokenizer is not None:
                token_id = tokenizer.token_to_id(token)
                is_token = tokenizer.ids_to_tokens([token_id]) == [token]
            else:
                token_id = vocabulary.get(token)
                is_token = token_id is not None
            if not is_token:
                raise ValueError(f"`restart_after_tokens`: {token} is not a single token in the model vocabulary.")
            token_ids.append(int(token_id))
        return token_ids


class RNNTDecoding(AbstractRNNTDecoding):
    """Character-level transducer decoding (see :class:`AbstractRNNTDecoding` for config options).

    Args:
        decoding_cfg: Mapping or :class:`RNNTDecodingConfig`.
        decoder: Prediction network module.
        joint: Joint network module.
        vocabulary: List of character tokens excluding the blank token.
    """

    def __init__(self, decoding_cfg, decoder, joint, vocabulary):
        # Blank is placed after the vocabulary (and after extra big-blank outputs for multi-blank RNN-T).
        blank_id = len(vocabulary) + joint.num_extra_outputs
        supported_punctuation = extract_punctuation_from_vocab(vocabulary)

        if hasattr(decoding_cfg, 'model_type') and decoding_cfg.model_type == 'tdt':
            blank_id = len(vocabulary)

        self.labels_map = dict(enumerate(vocabulary))

        super(RNNTDecoding, self).__init__(
            decoding_cfg=decoding_cfg,
            decoder=decoder,
            joint=joint,
            blank_id=blank_id,
            supported_punctuation=supported_punctuation,
        )

        if isinstance(self.decoding, (rnnt_beam_decoding.BeamRNNTInfer, tdt_beam_decoding.BeamTDTInfer)):
            self.decoding.set_decoding_type('char')

    @property
    def tokenizer_type(self):
        return "char"

    def _aggregate_token_confidence(self, hypothesis: Hypothesis) -> List[float]:
        """Aggregate character token confidence into word-level confidence scores."""
        return self._aggregate_token_confidence_chars(hypothesis.words, hypothesis.token_confidence)

    def decode_tokens_to_str(self, tokens: List[str]) -> str:
        """Join character tokens into a string."""
        return ''.join(tokens)

    def decode_ids_to_tokens(self, tokens: List[int]) -> List[str]:
        """Map non-blank token IDs to character strings."""
        return [self.labels_map[c] for c in tokens if c < self.blank_id - self.num_extra_outputs]

    def decode_tokens_to_lang(self, tokens: List[int]) -> str:
        """Compute the most likely language ID string given token IDs."""
        return self.tokenizer.ids_to_lang(tokens)

    def decode_ids_to_langs(self, tokens: List[int]) -> List[str]:
        """Decode token IDs into per-token language IDs."""
        return self.tokenizer.ids_to_text_and_langs(tokens)


class RNNTBPEDecoding(AbstractRNNTDecoding):
    """Subword/BPE transducer decoding (see :class:`AbstractRNNTDecoding` for config options).

    Args:
        decoding_cfg: Mapping or :class:`RNNTBPEDecodingConfig`.
        decoder: Prediction network module.
        joint: Joint network module.
        tokenizer: :class:`TokenizerSpec` instance used for subword decoding.
    """

    def __init__(self, decoding_cfg, decoder, joint, tokenizer: TokenizerSpec):
        blank_id = tokenizer.tokenizer.vocab_size

        if hasattr(tokenizer, 'supported_punctuation'):
            supported_punctuation = tokenizer.supported_punctuation
        else:
            supported_punctuation = extract_punctuation_from_vocab(tokenizer.vocab)

        if hasattr(decoding_cfg, 'model_type') and decoding_cfg.model_type == 'multiblank':
            blank_id = tokenizer.tokenizer.vocab_size + joint.num_extra_outputs

        self.tokenizer = tokenizer

        super(RNNTBPEDecoding, self).__init__(
            decoding_cfg=decoding_cfg,
            decoder=decoder,
            joint=joint,
            blank_id=blank_id,
            supported_punctuation=supported_punctuation,
        )

        if isinstance(self.decoding, (rnnt_beam_decoding.BeamRNNTInfer, tdt_beam_decoding.BeamTDTInfer)):
            self.decoding.set_decoding_type('subword')

    @property
    def tokenizer_type(self):
        return define_spe_tokenizer_type(self.tokenizer.vocab)

    def _aggregate_token_confidence(self, hypothesis: Hypothesis) -> List[float]:
        """Aggregate SentencePiece subword token confidence into word-level confidence scores."""
        # ``words`` comes from ``hypothesis.text``, which strips the space before punctuation, so
        # the boundary oracle has to apply the same transform or a token lands on the wrong word.
        return self._aggregate_token_confidence_subwords_sentencepiece(
            hypothesis.words,
            hypothesis.token_confidence,
            hypothesis.y_sequence,
            self.decode_tokens_to_str_with_strip_punctuation,
        )

    def decode_tokens_to_str(self, tokens: List[str]) -> str:
        """Decode subword tokens into a string via the tokenizer."""
        return self.tokenizer.tokens_to_text(tokens)

    def decode_ids_to_tokens(self, tokens: List[int]) -> List[str]:
        """Map token IDs to subword strings via the tokenizer."""
        return self.tokenizer.ids_to_tokens(tokens)

    def decode_tokens_to_lang(self, tokens: List[int]) -> str:
        """Compute the most likely language ID string given token IDs."""
        return self.tokenizer.ids_to_lang(tokens)

    def decode_ids_to_langs(self, tokens: List[int]) -> List[str]:
        """Decode token IDs into per-token language IDs."""
        return self.tokenizer.ids_to_text_and_langs(tokens)

    def decode_hypothesis(self, hypotheses_list: List[Hypothesis]) -> List[Union[Hypothesis, NBestHypotheses]]:
        """Decode hypotheses and optionally populate language ID fields for ``AggregateTokenizer``."""
        hypotheses = super().decode_hypothesis(hypotheses_list)
        if self.compute_langs:
            if isinstance(self.tokenizer, AggregateTokenizer):
                for ind in range(len(hypotheses_list)):
                    prediction = hypotheses_list[ind].y_sequence
                    if type(prediction) != list:
                        prediction = prediction.tolist()
                    prediction = [p for p in prediction if p != self.blank_id]
                    hypotheses[ind].langs = self.decode_tokens_to_lang(prediction)
                    hypotheses[ind].langs_chars = self.decode_ids_to_langs(prediction)
            else:
                logging.warning(
                    "Ignoring request for lang output in hypotheses since the model does not use an aggregate tokenizer"
                )
        return hypotheses


@dataclass
class RNNTDecodingConfig:
    """RNNT Decoding config."""

    model_type: str = "rnnt"  # one of "rnnt", "multiblank" or "tdt"
    strategy: str = "greedy_batch"

    compute_hypothesis_token_set: bool = False
    preserve_alignments: Optional[bool] = None
    tdt_include_token_duration: Optional[bool] = None
    confidence_cfg: ConfidenceConfig = field(default_factory=lambda: ConfidenceConfig())
    fused_batch_size: Optional[int] = None
    compute_timestamps: Optional[bool] = None
    compute_langs: bool = False
    word_seperator: str = " "
    segment_seperators: Optional[List[str]] = field(default_factory=lambda: [".", "!", "?"])
    segment_gap_threshold: Optional[int] = None
    rnnt_timestamp_type: str = "all"  # can be char, word or all for both

    # Tokens (e.g. ['<EOU>', '<EOB>'] for end-of-utterance models) after which `transcribe()` and cache-aware
    # streaming restart the encoder and decoder from a fresh state. Requires `greedy_batch` decoding (label looping).
    restart_after_tokens: Optional[List[str]] = None

    greedy: rnnt_greedy_decoding.GreedyBatchedRNNTInferConfig = field(
        default_factory=rnnt_greedy_decoding.GreedyBatchedRNNTInferConfig
    )
    beam: rnnt_beam_decoding.BeamRNNTInferConfig = field(
        default_factory=lambda: rnnt_beam_decoding.BeamRNNTInferConfig(beam_size=4)
    )
    temperature: float = 1.0
    durations: Optional[List[int]] = field(default_factory=list)
    big_blank_durations: Optional[List[int]] = field(default_factory=list)

    # Strip language-ID tags (e.g. <en-US>) from decoded output.
    # Enable for prompt-conditioned models that emit locale tags after punctuation.
    strip_lang_tags: bool = False

    # Optional regex (as a string) describing the language tag to strip.
    # When None, defaults to ``DEFAULT_LANG_TAG_PATTERN`` (``\s*<[a-z]{2}-[A-Z]{2}>``).
    lang_tag_pattern: Optional[str] = None


@dataclass
class RNNTBPEDecodingConfig(RNNTDecodingConfig):
    """RNNT BPE Decoding Config."""

    pass


register_checkpoint_schema_types(RNNTDecodingConfig, RNNTBPEDecodingConfig)
