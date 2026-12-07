# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Unified streaming and offline RNN-T model: one set of weights for both decoding modes.

This is the Unified ASR Transducer of https://arxiv.org/abs/2604.19079. The encoder, prediction network and joint
are shared; a mode is only a different view of the same network:

=============  ==========================================  ===============================
mode           encoder attention                           input feature normalization
=============  ==========================================  ===============================
``streaming``  ``chunked_limited``, sampled per batch      none
``offline``    full bidirectional                          per utterance (``per_feature``)
=============  ==========================================  ===============================

Both views are derived from one preprocessor pass, so the preprocessor must not normalize (``normalize: NA``) and
the offline view is normalized here instead. Features handed to cache-aware streaming are therefore exactly what the
streaming view was trained on.
"""

import random
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

import torch
from lightning.pytorch import Trainer
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict

from nemo.collections.asr.data.audio_to_text_dali import DALIOutputs
from nemo.collections.asr.models.rnnt_bpe_models import EncDecRNNTBPEModel
from nemo.collections.asr.models.rnnt_bpe_models_prompt import RNNTPromptTranscribeConfig
from nemo.collections.asr.modules.transformer_encoder import StreamingTransformerEncoder
from nemo.collections.asr.parts.mixins.language_conditioned_model import LanguageConditionedModelMixin
from nemo.collections.asr.parts.preprocessing.features import normalize_batch
from nemo.collections.asr.parts.turbo_transducer.rnnt_consistency import ConsistencyRNNTLoss
from nemo.core.classes.common import PretrainedModelInfo, typecheck
from nemo.core.classes.mixins import AccessMixin
from nemo.core.neural_types import LabelsType, NeuralType
from nemo.utils import logging

__all__ = ['EncDecUnifiedRNNTBPEModel']

_MODES = ('streaming', 'offline')
# Configs that enable both modes. 'dual' runs both every step and weights their losses; 'hybrid' runs one, drawn
# per step.
_BOTH_MODE_CONFIGS = ('dual', 'hybrid')
_SUPPORTED_MODES = _MODES + _BOTH_MODE_CONFIGS
_FULL_ATTENTION = [-1, -1]
_NO_OP_NORMALIZATIONS = (None, 'NA')
_CONSISTENCY_TEACHERS = ('symmetric', 'offline', 'streaming')


class EncDecUnifiedRNNTBPEModel(LanguageConditionedModelMixin, EncDecRNNTBPEModel):
    """RNN-T BPE model whose encoder is trained jointly for streaming and offline decoding.

    Configured by a ``model.unified`` block:

    .. code-block:: yaml

        model:
          unified:
            mode: dual                        # streaming | offline | dual | hybrid
            offline_loss_weight: 0.5          # alpha: dual optimizes (1 - alpha) * streaming + alpha * offline
            offline_mode_prob: null           # hybrid only: P(offline view) per step; null uses offline_loss_weight
            consistency_loss_weight: 0.0      # beta (dual only): + beta * KL between the two views' joint outputs
            consistency_teacher: symmetric    # symmetric | offline | streaming
            consistency_reduction: mean_volume
            consistency_backend: null         # null: Triton on CUDA when available
            consistency_after_step: -1        # first optimizer step with the consistency loss is this + 1
            offline_feature_normalize: per_feature
            share_spec_augment: true          # mask both views of a dual step identically
            val_chunk_sizes: []               # extra streaming chunk sizes (encoder frames) to report at validation
            streaming_contexts: null          # e.g. {left: [56, 28], chunk_sizes: [14, 7, 4, 2, 1]}, encoder frames

    The encoder must be a :class:`~nemo.collections.asr.modules.transformer_encoder.StreamingTransformerEncoder`.
    When the streaming mode is enabled it must use ``att_context_style: chunked_limited``; its ``att_context_size``
    pairs are the streaming contexts sampled in training. The offline view runs the same encoder with full attention.
    ``unified.streaming_contexts`` is a shorthand for those pairs: ``left`` is one value or a list, and every left
    context is combined with every chunk size as ``[left, chunk - 1]``. The first combination is the inference default.

    ``hybrid`` costs what a plain RNN-T step costs. Drawing the offline view with probability alpha has the same
    expected gradient as dual's convex combination, so a hybrid run is a drop-in pre-training stage for a dual
    fine-tune with the consistency loss, which needs both views in one step.

    Validation runs every enabled view and logs ``val_wer_<mode>``; ``val_wer``, used for checkpoint monitoring,
    follows the offline view when it is enabled. Each ``val_chunk_sizes`` entry adds ``val_wer_streaming_c<chunk>``.

    Language conditioning is enabled by ``encoder.num_languages`` together with ``model_defaults.language_dictionary``
    (see :class:`~nemo.collections.asr.parts.mixins.language_conditioned_model.LanguageConditionedModelMixin`).
    """

    def __init__(self, cfg: DictConfig, trainer: Trainer = None):
        _expand_streaming_contexts(cfg)
        super().__init__(cfg=cfg, trainer=trainer)

        unified = self.cfg.get('unified') or {}
        self.unified_mode = str(unified.get('mode', 'dual'))
        if self.unified_mode not in _SUPPORTED_MODES:
            raise ValueError(f"unified.mode='{self.unified_mode}' is not supported; use one of {_SUPPORTED_MODES}.")
        self.active_modes = tuple(
            mode for mode in _MODES if self.unified_mode == mode or self.unified_mode in _BOTH_MODE_CONFIGS
        )
        self.primary_mode = 'offline' if 'offline' in self.active_modes else 'streaming'
        self._inference_mode = None

        self._validate_encoder()
        self._validate_preprocessor()
        self.validate_language_conditioning()
        if self.joint.fuse_loss_wer:
            raise ValueError(
                "EncDecUnifiedRNNTBPEModel computes the loss and WER per mode, so the fused Joint-Loss-WER path is not "
                "supported; set model.joint.fuse_loss_wer=false."
            )

        self.offline_feature_normalize = unified.get('offline_feature_normalize', 'per_feature')
        self.share_spec_augment = bool(unified.get('share_spec_augment', True))

        alpha = float(unified.get('offline_loss_weight', 0.5))
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"unified.offline_loss_weight must be in [0, 1], got {alpha}.")
        if self.unified_mode == 'dual':
            self._mode_loss_weights = {'streaming': 1.0 - alpha, 'offline': alpha}
        else:
            # Hybrid spends alpha on how often a view is drawn; weighting the drawn view by it as well would square it.
            self._mode_loss_weights = {'streaming': 1.0, 'offline': 1.0}
        self._offline_mode_prob = self._resolve_offline_mode_prob(unified, alpha)
        self._setup_consistency_loss(unified)
        self._val_chunk_contexts = self._resolve_val_chunk_sizes(unified.get('val_chunk_sizes'))

    @property
    def input_types(self) -> Optional[Dict[str, NeuralType]]:
        return {**super().input_types, "language_ids": NeuralType(tuple('B'), LabelsType(), optional=True)}

    @typecheck()
    def forward(
        self,
        input_signal=None,
        input_signal_length=None,
        processed_signal=None,
        processed_signal_length=None,
        language_ids=None,
    ):
        """Encode with the inference view (see :meth:`set_inference_mode`).

        Args:
            input_signal: Raw audio ``(B, T)``.
            input_signal_length: Audio lengths ``(B,)``.
            processed_signal: Un-normalized features ``(B, D, T)``, mutually exclusive with ``input_signal``.
            processed_signal_length: Feature lengths ``(B,)``.
            language_ids: ``(B,)`` rows of the encoder's language table; ``None`` uses the inference language.

        Returns:
            Encoded states ``(B, D, T')`` and their lengths.
        """
        mode = self.inference_mode
        return self._encode_modes(
            input_signal=input_signal,
            input_signal_length=input_signal_length,
            processed_signal=processed_signal,
            processed_signal_length=processed_signal_length,
            modes=(mode,),
            language_ids=language_ids,
        )[mode]

    @property
    def inference_mode(self) -> str:
        """View used by :meth:`forward`: the one set with :meth:`set_inference_mode`, else the primary mode."""
        return self._inference_mode or self.primary_mode

    def set_inference_mode(self, mode: Optional[str]) -> None:
        """Set the view used by :meth:`forward` and transcription; ``None`` restores the primary mode.

        The streaming view runs at the encoder's pinned context (``encoder.set_default_att_context_size``).
        """
        if mode is not None and mode not in self.active_modes:
            raise ValueError(
                f"mode='{mode}' is not enabled: unified.mode='{self.unified_mode}' enables {list(self.active_modes)}."
            )
        self._inference_mode = mode

    def training_step(self, batch, batch_nb):
        if AccessMixin.is_access_enabled(self.model_guid):
            AccessMixin.reset_registry(self)

        if self._trainer is not None:
            log_every_n_steps = self._trainer.log_every_n_steps
            sample_id = self._trainer.global_step
        else:
            log_every_n_steps = 1
            sample_id = batch_nb
        compute_wer = (sample_id + 1) % log_every_n_steps == 0

        signal, signal_len, transcript, transcript_len, language_ids = _unpack_batch(batch)
        modes = self._training_modes(sample_id)
        if isinstance(batch, DALIOutputs) and batch.has_processed_signal:
            encodings = self._encode_modes(
                processed_signal=signal, processed_signal_length=signal_len, modes=modes, language_ids=language_ids
            )
        else:
            encodings = self._encode_modes(
                input_signal=signal, input_signal_length=signal_len, modes=modes, language_ids=language_ids
            )
        del signal

        loss_value, logs = self._training_losses(encodings, transcript, transcript_len)
        if self.unified_mode == 'hybrid':
            logs['train_offline_step'] = float('offline' in encodings)
        if compute_wer:
            for mode, (encoded, encoded_len) in encodings.items():
                _, scores, words = self._compute_wer(encoded, encoded_len, transcript, transcript_len)
                logs[f'training_batch_wer_{mode}'] = scores.float() / words

        loss_value = self.add_auxiliary_losses(loss_value)
        if AccessMixin.is_access_enabled(self.model_guid):
            AccessMixin.reset_registry(self)

        logs.update(
            {
                'train_loss': loss_value,
                'learning_rate': self._optimizer.param_groups[0]['lr'],
                'global_step': torch.tensor(self.trainer.global_step, dtype=torch.float32),
            }
        )
        self.log_dict(logs)

        if self._optim_normalize_joint_txu:
            # Every view has the same encoded lengths.
            self._optim_normalize_txu = [next(iter(encodings.values()))[1].max(), transcript_len.max()]
        return {'loss': loss_value}

    def validation_pass(self, batch, batch_idx, dataloader_idx=0):
        signal, signal_len, transcript, transcript_len, language_ids = _unpack_batch(batch)
        if isinstance(batch, DALIOutputs) and batch.has_processed_signal:
            features, features_len = signal, signal_len
        else:
            features, features_len = self.preprocessor(input_signal=signal, length=signal_len)
        del signal
        encodings = self._encode_modes(
            processed_signal=features, processed_signal_length=features_len, language_ids=language_ids
        )

        logs = {}
        if self.compute_eval_loss:
            decoder_out, target_length, _ = self.decoder(targets=transcript, target_length=transcript_len)
            mode_losses, _ = self._compute_mode_losses(encodings, decoder_out, transcript, target_length)
            logs['val_loss'] = sum(self._mode_loss_weights[mode] * mode_losses[mode] for mode in encodings)

        for mode, (encoded, encoded_len) in encodings.items():
            self._log_val_wer(mode, encoded, encoded_len, transcript, transcript_len, logs)
        for key, att_context_size in self._val_chunk_contexts:
            encoded, encoded_len = self._encode_modes(
                processed_signal=features,
                processed_signal_length=features_len,
                modes=('streaming',),
                language_ids=language_ids,
                att_context_size=att_context_size,
            )['streaming']
            self._log_val_wer(key, encoded, encoded_len, transcript, transcript_len, logs)

        for suffix in ('num', 'denom'):
            logs[f'val_wer_{suffix}'] = logs[f'{self.primary_mode}_val_wer_{suffix}']
        logs['val_wer'] = logs[f'val_wer_{self.primary_mode}']
        self.log('global_step', torch.tensor(self.trainer.global_step, dtype=torch.float32))
        return logs

    def multi_validation_epoch_end(self, outputs, dataloader_idx: int = 0):
        return self._aggregate_eval_outputs(outputs, 'val')

    def multi_test_epoch_end(self, outputs, dataloader_idx: int = 0):
        return self._aggregate_eval_outputs(outputs, 'test')

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        signal, signal_len, _, _, language_ids = _unpack_batch(batch)
        encoded, encoded_len = self.forward(
            input_signal=signal, input_signal_length=signal_len, language_ids=language_ids
        )
        hypotheses = self.decoding.rnnt_decoder_predictions_tensor(
            encoder_output=encoded, encoded_lengths=encoded_len, return_hypotheses=False
        )
        batch_size = signal_len.shape[0]
        sample_id = torch.arange(batch_idx * batch_size, (batch_idx + 1) * batch_size).cpu().numpy()
        return list(zip(sample_id, hypotheses))

    def _transcribe_forward(self, batch: Any, trcfg):
        language_ids = self._transcribe_language_ids(batch, trcfg)
        if language_ids is None:
            return super()._transcribe_forward(batch, trcfg)
        if getattr(self.decoding, 'restart_token_ids', None):
            raise NotImplementedError("decoding.restart_after_tokens does not support per-utterance languages.")
        encoded, encoded_len = self.forward(
            input_signal=batch[0], input_signal_length=batch[1], language_ids=language_ids
        )
        return dict(encoded=encoded, encoded_len=encoded_len)

    @classmethod
    def get_transcribe_config(cls) -> RNNTPromptTranscribeConfig:
        return RNNTPromptTranscribeConfig()

    @classmethod
    def list_available_models(cls) -> Optional[PretrainedModelInfo]:
        return None

    def _log_full_lattice_loss(self, full_lattice_loss: torch.Tensor, target_length: torch.Tensor):
        # A dual step computes per-sample losses; report this metric with the configured reduction.
        with self._rnnt_loss_reduction(self.cfg.get('rnnt_reduction', 'mean_batch')):
            super()._log_full_lattice_loss(full_lattice_loss, target_length)

    def _validate_encoder(self) -> None:
        if not isinstance(self.encoder, StreamingTransformerEncoder):
            raise TypeError(
                "EncDecUnifiedRNNTBPEModel needs a StreamingTransformerEncoder "
                "(nemo.collections.asr.modules.transformer_encoder.StreamingTransformerEncoder), "
                f"got {type(self.encoder).__name__}."
            )
        if 'streaming' in self.active_modes and self.encoder.att_context_style != 'chunked_limited':
            raise ValueError(
                "The streaming mode is trained with chunk-limited attention: set "
                "encoder.att_context_style=chunked_limited and encoder.att_context_size to the [left, chunk - 1] "
                f"contexts to sample from; got att_context_style='{self.encoder.att_context_style}'."
            )
        if 'streaming' in self.active_modes and _FULL_ATTENTION in self.encoder.att_context_size_all:
            raise ValueError(
                "encoder.att_context_size must list only streaming contexts; the offline view adds full attention "
                f"itself. Got {self.encoder.att_context_size_all}."
            )

    def _validate_preprocessor(self) -> None:
        normalize = self.cfg.preprocessor.get('normalize', 'per_feature')
        if normalize not in _NO_OP_NORMALIZATIONS:
            raise ValueError(
                f"preprocessor.normalize={normalize!r} would normalize the streaming view with whole-utterance "
                "statistics. Set preprocessor.normalize=NA; the offline view is normalized with "
                "unified.offline_feature_normalize."
            )

    def _resolve_offline_mode_prob(self, unified, alpha: float) -> Optional[float]:
        raw = unified.get('offline_mode_prob')
        if self.unified_mode != 'hybrid':
            if raw is not None:
                raise ValueError(
                    f"unified.offline_mode_prob only applies to unified.mode='hybrid', got '{self.unified_mode}'."
                )
            return None
        prob = alpha if raw is None else float(raw)
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"unified.offline_mode_prob must be in [0, 1], got {prob}.")
        return prob

    def _setup_consistency_loss(self, unified) -> None:
        self.consistency_loss_weight = float(unified.get('consistency_loss_weight', 0.0))
        if self.consistency_loss_weight < 0.0:
            raise ValueError(f"unified.consistency_loss_weight must be >= 0, got {self.consistency_loss_weight}.")
        self.consistency_after_step = int(unified.get('consistency_after_step', -1))
        self.consistency_teacher = str(unified.get('consistency_teacher', 'symmetric'))
        if self.consistency_teacher not in _CONSISTENCY_TEACHERS:
            raise ValueError(
                f"unified.consistency_teacher must be one of {_CONSISTENCY_TEACHERS}, got '{self.consistency_teacher}'."
            )
        if self.consistency_loss_weight == 0.0:
            return
        if self.unified_mode != 'dual':
            raise ValueError(
                "unified.consistency_loss_weight > 0 compares both views in one step, which requires "
                f"unified.mode='dual'; got '{self.unified_mode}'."
            )
        self.consistency_loss = ConsistencyRNNTLoss(
            symmetrical=self.consistency_teacher == 'symmetric',
            reduction=str(unified.get('consistency_reduction', 'mean_volume')),
            backend=unified.get('consistency_backend'),
        )

    def _resolve_val_chunk_sizes(self, val_chunk_sizes) -> Tuple[Tuple[str, List[int]], ...]:
        """Map ``unified.val_chunk_sizes`` to ``(metric key, [left, right])`` streaming contexts.

        An entry is a chunk size in encoder frames, completed to the configured context with that chunk and the
        largest left context, or an explicit configured ``[left, right]`` pair.
        """
        if not val_chunk_sizes:
            return ()
        if 'streaming' not in self.active_modes:
            raise ValueError("unified.val_chunk_sizes requires the streaming mode.")
        configured = [list(pair) for pair in self.encoder.att_context_size_all]
        contexts = []
        for entry in val_chunk_sizes:
            if isinstance(entry, (list, tuple, ListConfig)):
                context = [int(value) for value in entry]
                if context not in configured:
                    raise ValueError(f"unified.val_chunk_sizes: {context} is not in encoder.att_context_size.")
            else:
                chunk = int(entry)
                matches = [pair for pair in configured if pair[1] + 1 == chunk]
                if not matches:
                    raise ValueError(
                        f"unified.val_chunk_sizes: no encoder.att_context_size entry has chunk size {chunk} "
                        f"(right context {chunk - 1}); configured: {configured}."
                    )
                context = max(matches, key=lambda pair: pair[0])
            if context == list(self.encoder.att_context_size) or context in [c for _, c in contexts]:
                continue
            contexts.append((f'streaming_c{context[1] + 1}', context))
        keys = [key for key, _ in contexts]
        return tuple(
            (key if keys.count(key) == 1 else f'streaming_l{context[0]}c{context[1] + 1}', context)
            for key, context in contexts
        )

    def _training_modes(self, step: int) -> Tuple[str, ...]:
        """Views a training step runs: every enabled view, or one drawn per step under ``hybrid``.

        The draw is seeded by the step so that it is identical on every rank and after a resume.
        """
        if self._offline_mode_prob is None:
            return self.active_modes
        draw = random.Random(f'unified-mode-sampling:{step}').random()
        return ('offline',) if draw < self._offline_mode_prob else ('streaming',)

    def _encode_modes(
        self,
        input_signal=None,
        input_signal_length=None,
        processed_signal=None,
        processed_signal_length=None,
        modes=None,
        language_ids=None,
        att_context_size=None,
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """Run the preprocessor once and the encoder once per view; returns ``{mode: (encoded, encoded_len)}``.

        ``att_context_size`` overrides the streaming view's context; the offline view always uses full attention.
        """
        has_input_signal = input_signal is not None and input_signal_length is not None
        has_processed_signal = processed_signal is not None and processed_signal_length is not None
        if has_input_signal == has_processed_signal:
            raise ValueError(
                f"{self} Arguments ``input_signal`` and ``input_signal_length`` are mutually exclusive "
                "with ``processed_signal`` and ``processed_signal_length`` arguments."
            )
        if not has_processed_signal:
            processed_signal, processed_signal_length = self.preprocessor(
                input_signal=input_signal, length=input_signal_length
            )
        modes = self.active_modes if modes is None else tuple(modes)
        disabled = [mode for mode in modes if mode not in self.active_modes]
        if disabled:
            raise ValueError(f"Modes {disabled} are not enabled by unified.mode='{self.unified_mode}'.")

        features = self._mode_features(processed_signal, processed_signal_length, modes)
        return {
            mode: self.encoder(
                audio_signal=features[mode],
                length=processed_signal_length,
                att_context_size=_FULL_ATTENTION if mode == 'offline' else att_context_size,
                language_ids=language_ids,
            )
            for mode in modes
        }

    def _mode_features(self, features, length, modes) -> Dict[str, torch.Tensor]:
        """Per-view features from one spectrogram: normalization, then SpecAugment.

        With ``share_spec_augment`` the SpecAugment generators are rewound between views, so both are masked
        identically and the generators end where a single call would have left them.
        """
        augment = self.spec_augmentation is not None and self.training
        share = augment and self.share_spec_augment and len(modes) > 1
        rng_state = _capture_spec_augment_rng(self.spec_augmentation, features.device) if share else None
        mode_features = {}
        for i, mode in enumerate(modes):
            x = features
            if mode == 'offline' and self.offline_feature_normalize not in _NO_OP_NORMALIZATIONS:
                # normalize_batch promotes half precision to float32; the encoder expects the input dtype.
                x = normalize_batch(x, length, normalize_type=self.offline_feature_normalize)[0].to(features.dtype)
            if augment:
                if share and i > 0:
                    _restore_spec_augment_rng(self.spec_augmentation, rng_state)
                x = self.spec_augmentation(input_spec=x, length=length)
            mode_features[mode] = x
        return mode_features

    def _training_losses(self, encodings, transcript, transcript_len) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Training loss of one step: the weighted per-view RNN-T losses plus the consistency loss.

        Args:
            encodings: ``{mode: (encoded, encoded_len)}`` of the views this step runs.
            transcript: Targets ``(B, U)``.
            transcript_len: Target lengths ``(B,)``.

        Returns:
            The loss to optimize, and the logs of its terms.
        """
        decoder_out, target_length, _ = self.decoder(targets=transcript, target_length=transcript_len)
        compute_consistency = (
            self.consistency_loss is not None
            and len(encodings) == 2
            and self.trainer.global_step > self.consistency_after_step
        )
        mode_losses, consistency_loss = self._compute_mode_losses(
            encodings, decoder_out, transcript, target_length, compute_consistency=compute_consistency
        )
        loss = sum(self._mode_loss_weights[mode] * mode_losses[mode] for mode in encodings)
        logs = {f'train_loss_{mode}': mode_loss.detach() for mode, mode_loss in mode_losses.items()}
        if consistency_loss is not None:
            loss = loss + self.consistency_loss_weight * consistency_loss
            logs['train_consistency_loss'] = consistency_loss.detach()
        return loss, logs

    def _compute_mode_losses(self, encodings, decoder_out, transcript, target_length, compute_consistency=False):
        """Per-view RNN-T losses and, optionally, the consistency loss.

        With two views their encoder outputs are stacked into one double batch, teacher first, so the joint and the
        loss run once over ``2B`` rows. The loss is computed per sample and reduced per half, keeping one loss per view.

        Returns:
            ``({mode: loss}, consistency loss or None)``
        """
        if len(encodings) == 1:
            ((mode, (encoded, encoded_len)),) = encodings.items()
            loss, _ = self._compute_losses(
                encoded=encoded,
                decoder=decoder_out,
                transcript=transcript,
                encoded_len=encoded_len,
                target_length=target_length,
                current_step=self.global_step if self.training else None,
            )
            return {mode: loss}, None

        teacher, student = ('streaming', 'offline') if self.consistency_teacher == 'streaming' else _MODES[::-1]
        batch_size = transcript.shape[0]
        with self._rnnt_loss_reduction(None):
            per_sample_loss, consistency_loss = self._compute_losses(
                encoded=torch.cat((encodings[teacher][0], encodings[student][0]), dim=0),
                decoder=torch.cat((decoder_out, decoder_out), dim=0),
                transcript=torch.cat((transcript, transcript), dim=0),
                encoded_len=torch.cat((encodings[teacher][1], encodings[student][1]), dim=0),
                target_length=torch.cat((target_length, target_length), dim=0),
                compute_consistency=compute_consistency,
                current_step=self.global_step if self.training else None,
            )
        mode_losses = {
            teacher: self.loss.reduce(per_sample_loss[:batch_size], target_length),
            student: self.loss.reduce(per_sample_loss[batch_size:], target_length),
        }
        return mode_losses, consistency_loss

    @contextmanager
    def _rnnt_loss_reduction(self, reduction):
        previous = self.loss.reduction
        self.loss.reduction = reduction
        try:
            yield
        finally:
            self.loss.reduction = previous

    def _compute_wer(self, encoded, encoded_len, transcript, transcript_len):
        # One metric serves every view: it is updated, computed and reset in one go.
        self.wer.update(
            predictions=encoded, predictions_lengths=encoded_len, targets=transcript, targets_lengths=transcript_len
        )
        result = self.wer.compute()
        self.wer.reset()
        return result

    def _log_val_wer(self, key, encoded, encoded_len, transcript, transcript_len, logs) -> None:
        wer, wer_num, wer_denom = self._compute_wer(encoded, encoded_len, transcript, transcript_len)
        logs[f'val_wer_{key}'] = wer
        logs[f'{key}_val_wer_num'] = wer_num
        logs[f'{key}_val_wer_denom'] = wer_denom

    def _aggregate_eval_outputs(self, outputs, prefix: str):
        logs = {}
        if self.compute_eval_loss:
            logs[f'{prefix}_loss'] = torch.stack([x[f'{prefix}_loss'] for x in outputs]).mean()
        tensorboard_logs = dict(logs)
        keys = list(self.active_modes) + [key for key, _ in self._val_chunk_contexts]
        for key in keys + [None]:
            name = f'{prefix}_wer' if key is None else f'{key}_{prefix}_wer'
            num = torch.stack([x[f'{name}_num'] for x in outputs]).sum()
            denom = torch.stack([x[f'{name}_denom'] for x in outputs]).sum()
            tensorboard_logs[f'{prefix}_wer' if key is None else f'{prefix}_wer_{key}'] = num.float() / denom
        return {**logs, 'log': tensorboard_logs}


def _expand_streaming_contexts(cfg: DictConfig) -> None:
    """Write ``unified.streaming_contexts`` to ``encoder.att_context_size`` as ``[left, chunk - 1]`` pairs.

    Every left context is combined with every chunk size, left contexts outermost, so the first pair uses the first
    of each. A config may give both forms only if they agree, which is how a saved model's config reads back.
    """
    contexts = (cfg.get('unified') or {}).get('streaming_contexts')
    if contexts is None:
        return
    unknown = set(contexts.keys()) - {'left', 'chunk_sizes'}
    if unknown or contexts.get('left') in (None, []) or not contexts.get('chunk_sizes'):
        raise ValueError(
            "unified.streaming_contexts must be {left: <frames> or [<frames>, ...], chunk_sizes: [<frames>, ...]}, "
            f"got {OmegaConf.to_container(contexts) if isinstance(contexts, DictConfig) else contexts}."
        )
    left = contexts['left']
    lefts = [int(value) for value in left] if isinstance(left, (list, tuple, ListConfig)) else [int(left)]
    chunk_sizes = [int(chunk) for chunk in contexts['chunk_sizes']]
    if any(value < 0 for value in lefts) or any(chunk < 1 for chunk in chunk_sizes):
        raise ValueError(
            f"unified.streaming_contexts needs left contexts >= 0 and chunk sizes >= 1, got left={lefts}, "
            f"chunk_sizes={chunk_sizes}."
        )
    pairs = [[value, chunk - 1] for value in lefts for chunk in chunk_sizes]
    if len({tuple(pair) for pair in pairs}) != len(pairs):
        raise ValueError(f"unified.streaming_contexts repeats a context: left={lefts}, chunk_sizes={chunk_sizes}.")
    configured = cfg.encoder.get('att_context_size')
    if configured is not None:
        configured = OmegaConf.to_container(configured) if isinstance(configured, ListConfig) else configured
        if configured and not isinstance(configured[0], (list, tuple)):
            configured = [configured]
        if [[int(v) for v in pair] for pair in configured] != pairs:
            raise ValueError(
                f"unified.streaming_contexts expands to encoder.att_context_size={pairs}, but the encoder sets "
                f"{configured}. Set only one of them."
            )
    with open_dict(cfg):
        cfg.encoder.att_context_size = pairs


def _unpack_batch(batch):
    """Split a batch into signal, lengths, transcript, lengths and optional ``(B,)`` language IDs."""
    signal, signal_len, transcript, transcript_len = batch[0], batch[1], batch[2], batch[3]
    language_ids = batch[4] if len(batch) > 4 and torch.is_tensor(batch[4]) and batch[4].dim() == 1 else None
    return signal, signal_len, transcript, transcript_len, language_ids


def _spec_augment_generators(spec_augmentation) -> List[random.Random]:
    """The ``random.Random`` instances SpecAugment and SpecCutout draw from."""
    return [m._rng for m in spec_augmentation.modules() if isinstance(getattr(m, '_rng', None), random.Random)]


def _capture_spec_augment_rng(spec_augmentation, device):
    cuda_state = torch.cuda.get_rng_state(device) if device.type == 'cuda' else None
    python_states = [rng.getstate() for rng in _spec_augment_generators(spec_augmentation)]
    return torch.get_rng_state(), cuda_state, device, python_states


def _restore_spec_augment_rng(spec_augmentation, state) -> None:
    cpu_state, cuda_state, device, python_states = state
    torch.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)
    for rng, rng_state in zip(_spec_augment_generators(spec_augmentation), python_states):
        rng.setstate(rng_state)
