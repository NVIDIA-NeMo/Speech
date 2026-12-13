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
import json
import math
import os
import random
from bisect import bisect_right
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import wandb
from lhotse.utils import compute_num_frames
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data.distributed import DistributedSampler

import nemo.collections.asr as nemo_asr
from nemo.collections.asr.metrics.wer import word_error_rate, word_error_rate_detail
from nemo.collections.asr.parts.mixins.transcription import TranscribeConfig
from nemo.collections.common.data.fallback import FallbackDataset
from nemo.collections.common.data.lhotse import get_lhotse_dataloader_from_config
from nemo.collections.tts.data.text_to_speech_dataset_lhotse import MagpieTTSLhotseDataset, setup_tokenizers
from nemo.collections.tts.data.text_to_speech_dataset_lhotse_multiturn import MagpieTTSLhotseMultiturnDataset
from nemo.collections.tts.models.nemotron_tts.v2.base import NemotronTTSBase, TrainingMode
from nemo.collections.tts.modules.aligner import (
    alignment_schedule,
    collect_aligned_text_head_diagnostics,
    init_training_alignment,
    prepare_attention_alignment_training,
    reload_pretrained_aligner,
    resolve_attention_alignment_config,
)
from nemo.collections.tts.modules.attention_alignment import (
    AttentionAlignmentGuidance,
    AttentionAlignmentTurn,
    AttentionReadoutRequest,
    BlankAlignmentTargets,
    attention_readout_loss,
    build_blank_alignment_targets,
    plot_aligned_text_head_alignment,
)
from nemo.collections.tts.modules.magpietts_modules import (
    add_special_tokens,
    remove_eos_token,
    remove_special_tokens,
    worker_init_fn,
)
from nemo.collections.tts.modules.nemotron_tts.v2.eos_head import compute_eos_head_loss
from nemo.collections.tts.modules.nemotron_tts.v2.timestamp_head import (
    IGNORE_INDEX,
    TIMESTAMP_LABELS,
    add_timestamp_markers,
    decode_ctc_tokens,
    map_asr_word_start_anchors,
    map_tts_ctc_word_intervals,
    plot_ctc_timestamp_alignment,
    plot_timestamp_alignment,
    reconcile_timestamp_eos,
    word_intervals_to_frame_labels,
)
from nemo.collections.tts.parts.utils.helpers import (
    get_mask_from_lengths,
    get_speaker_embeddings_from_filepaths,
    process_text_for_cer,
    transcribe_with_whisper,
    transcribe_with_whisper_from_filepaths,
)
from nemo.core.classes.common import safe_instantiate
from nemo.utils import logging
from nemo.utils.cast_utils import fp32_precision

try:
    from nemo.collections.tts.modules.utmosv2 import UTMOSv2Calculator

    HAVE_UTMOSV2 = True
except (ImportError, ModuleNotFoundError):
    HAVE_UTMOSV2 = False

from typing import List

from transformers import WhisperForConditionalGeneration, WhisperProcessor


@dataclass
class ProcessBatchOutput:
    """
    Output dataclass from process_batch containing loss values and model predictions.

    Attributes:
        loss: Total combined loss.
        codebook_loss: Cross-entropy loss for parallel audio codebook prediction
        phoneme_loss: Cross-entropy loss for phoneme prediction (None if no phoneme tokenizer)
        acoustic_codes_predictor_loss: Loss from the acoustic codes predictor.
        acoustic_codes_predictor_logits: Optional teacher-forced policy logits in compact codec vocabulary.
        logits: Predicted logits for audio codes (B, T', num_codebooks * num_tokens_per_codebook)
        phoneme_logits: Predicted logits for phoneme tokens (None if no phoneme tokenizer)
        phoneme_tokens_target: Target phoneme tokens for loss computation
        phoneme_tokens_lens_target: Lengths of target phoneme tokens
        audio_codes_target: Target audio codes for loss computation (B, C, T'-1)
        audio_codes_lens_target: Lengths of target audio codes (B,)
        context_audio_codes: Processed context audio codes (B, C, T')
        context_audio_codes_lens: Length of processed context audio codes (B,)
        selected_training_mode: Name of the training mode used for this batch (e.g., "streaming_4_8")
        aligned_text_loss: Cross-entropy loss for the audio-aligned BPE prediction head.
        aligned_text_targets: BPE supervision on the audio prediction grid.
        aligned_text_mask: Frames included in aligned BPE supervision.
    """

    loss: torch.Tensor
    codebook_loss: torch.Tensor
    phoneme_loss: Optional[torch.Tensor]
    acoustic_codes_predictor_loss: torch.Tensor
    logits: Optional[torch.Tensor]
    phoneme_logits: Optional[torch.Tensor]
    phoneme_tokens_target: Optional[torch.Tensor]
    phoneme_tokens_lens_target: Optional[torch.Tensor]
    audio_codes_target: torch.Tensor
    audio_codes_lens_target: torch.Tensor
    context_audio_codes: torch.Tensor
    context_audio_codes_lens: torch.Tensor
    selected_training_mode: Optional[str]
    aligner_loss: Optional[torch.Tensor] = None
    attention_alignment_loss: Optional[torch.Tensor] = None
    attention_alignment_metrics: Optional[dict] = None
    acoustic_codes_predictor_logits: Optional[torch.Tensor] = None
    aligned_text_loss: Optional[torch.Tensor] = None
    aligned_text_targets: Optional[torch.Tensor] = None
    aligned_text_mask: Optional[torch.Tensor] = None
    aligned_text_diagnostics: Optional[List[dict]] = None
    timestamp_loss: Optional[torch.Tensor] = None
    timestamp_targets: Optional[torch.Tensor] = None
    timestamp_mask: Optional[torch.Tensor] = None
    timestamp_metrics: Optional[dict] = None
    timestamp_diagnostics: Optional[List[dict]] = None
    eos_head_loss: Optional[torch.Tensor] = None
    eos_head_logits: Optional[torch.Tensor] = None
    eos_head_targets: Optional[torch.Tensor] = None
    eos_head_mask: Optional[torch.Tensor] = None
    eos_head_metrics: Optional[dict] = None
    ctc_timestamp_loss: Optional[torch.Tensor] = None
    ctc_timestamp_metrics: Optional[dict] = None
    ctc_timestamp_diagnostics: Optional[List[dict]] = None
    tts_ctc_loss: Optional[torch.Tensor] = None
    tts_ctc_metrics: Optional[dict] = None
    asr_word_start_attention_loss: Optional[torch.Tensor] = None
    asr_word_start_attention_metrics: Optional[dict] = None
    attention_readout_loss: Optional[torch.Tensor] = None
    attention_readout_boundary_loss: Optional[torch.Tensor] = None
    attention_readout_metrics: Optional[dict] = None
    attention_readout_diagnostics: Optional[List[dict]] = None


class NemotronTTSModel(NemotronTTSBase):
    """
    Magpie-TTS Model Decoder Only Model with training support.

    Subclasses NemotronTTSBase to add training_step, validation_step,
    process_batch, data loading, and training-specific configuration (loss weights,
    phoneme corruption, eval models for validation metrics).
    """

    def __init__(self, cfg: DictConfig, trainer: 'Trainer' = None):
        super().__init__(cfg=cfg, trainer=trainer)
        init_training_alignment(self, cfg)
        self._init_asr_word_start_attention(cfg)

        # Training-specific configuration
        self.dropout_text_input_prob = cfg.get('dropout_text_input_prob', 0.0)
        self.phoneme_corruption_batch_prob = cfg.get('phoneme_corruption_batch_prob', 0.0)
        self.phoneme_corruption_timestep_ratio = cfg.get('phoneme_corruption_timestep_ratio', 0.0)
        self.phoneme_corruption_unk_mode_prob = cfg.get('phoneme_corruption_unk_mode_prob', 0.5)
        self.phoneme_corruption_type = cfg.get('phoneme_corruption_type', 'repeat_skip_unk')
        self.phoneme_loss_weight = cfg.get('phoneme_loss_weight', 1.0)
        self.parallel_codebook_loss_scale = cfg.get('parallel_codebook_loss_scale', 1.0)
        self.acoustic_codes_predictor_loss_scale = cfg.get('acoustic_codes_predictor_loss_scale', 1.0)
        self.timestamp_head_loss_weight = float(self.timestamp_head_config.get('loss_weight', 0.1))
        if not math.isfinite(self.timestamp_head_loss_weight) or self.timestamp_head_loss_weight < 0:
            raise ValueError('timestamp_head.loss_weight must be finite and nonnegative')
        self.ctc_timestamp_head_loss_weight = float(self.ctc_timestamp_head_config.get('loss_weight', 0.1))
        if not math.isfinite(self.ctc_timestamp_head_loss_weight) or self.ctc_timestamp_head_loss_weight < 0:
            raise ValueError('ctc_timestamp_head.loss_weight must be finite and nonnegative')
        self.tts_ctc_loss_weight = float(self.tts_ctc_head_config.get('loss_weight', 0.1))
        if not math.isfinite(self.tts_ctc_loss_weight) or self.tts_ctc_loss_weight < 0:
            raise ValueError('tts_ctc_head.loss_weight must be finite and nonnegative')
        self.tts_ctc_word_interval_config = dict(self.tts_ctc_head_config.get('word_interval', {}) or {})
        for key, default in (('weight', 1.0), ('tolerance_seconds', 0.08)):
            value = self.tts_ctc_word_interval_config.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f'tts_ctc_head.word_interval.{key} must be finite and nonnegative')
            self.tts_ctc_word_interval_config[key] = float(value)

        self.label_smoothing = cfg.get('label_smoothing', 0.1)
        self.cross_entropy_loss = nn.CrossEntropyLoss(reduction='none', label_smoothing=self.label_smoothing)

        if 'feature_masking' in cfg:
            self.feature_masking = safe_instantiate(cfg.feature_masking)
        else:
            self.feature_masking = None

        # Validation inference with metrics (optional)
        self.run_val_inference = cfg.get('run_val_inference', False)
        self.use_multilingual_asr = cfg.get('use_multilingual_asr', False)
        self.val_max_decoder_steps = cfg.get('val_max_decoder_steps', 330)
        self.val_temperature = cfg.get('val_temperature', 0.5)
        self.val_topk = cfg.get('val_topk', 10)
        self.use_cfg_in_val = cfg.get('inference_use_cfg_in_val', True)
        self.val_cfg_scale = cfg.get('val_cfg_scale', 2.5)

        if self.run_val_inference:
            logging.info("Loading eval models for validation inference (ASR and speaker verification)...")
            if self.use_multilingual_asr:
                self.whisper_processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3")
                self.whisper_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3")
                self.whisper_model.eval()
                for param in self.whisper_model.parameters():
                    param.requires_grad = False
                self._eval_asr_model = None
            else:
                self._eval_asr_model = nemo_asr.models.EncDecRNNTBPEModel.from_pretrained(
                    model_name="nvidia/parakeet-ctc-0.6b"
                )
                self._eval_asr_model.freeze()
                self.whisper_processor = None
                self.whisper_model = None
            self._eval_speaker_verification_model = nemo_asr.models.EncDecSpeakerLabelModel.from_pretrained(
                model_name='titanet_large'
            )
            self._eval_speaker_verification_model.freeze()
            logging.info("Eval models loaded successfully.")

        # UTMOSv2 naturalness scoring for validation (optional)
        self.use_utmos = cfg.get('use_utmos', False)
        if self.use_utmos:
            assert HAVE_UTMOSV2, (
                "UTMOSv2 is required for UTMOS scoring but is not installed. "
                "Install it with: pip install git+https://github.com/sarulab-speech/UTMOSv2.git@v1.2.1"
            )
            self._utmos_calculator = UTMOSv2Calculator(device='cpu')
            logging.info("UTMOSv2 calculator initialized for validation naturalness scoring")

        self._freeze_tts_for_attention_readout()

    def train(self, mode: bool = True):
        super().train(mode)
        if getattr(self, 'attention_readout_config', {}).get('freeze_tts', False):
            for name, module in self.named_children():
                if name not in ('attention_readout', 'eos_head'):
                    module.eval()
        return self

    def _freeze_tts_for_attention_readout(self):
        """Train the attention readout while preserving the existing TTS parameters and buffers."""
        if not getattr(self, 'attention_readout_config', {}).get('freeze_tts', False):
            return
        self.requires_grad_(False)
        self.attention_readout.requires_grad_(True)
        if getattr(self, 'use_eos_head', False):
            self.eos_head.requires_grad_(True)
        self.train(self.training)
        count = sum(parameter.numel() for parameter in self.attention_readout.parameters())
        logging.info(f'Frozen TTS for attention readout training: {count:,} trainable parameters')

    def restore_from_pretrained_checkpoint(self, checkpoint_path):
        super().restore_from_pretrained_checkpoint(checkpoint_path)
        # An explicitly selected acoustic teacher takes precedence over a
        # teacher that happened to be stored with ordinary TTS pretraining.
        reload_pretrained_aligner(self)

    def restore_text_speech_aligner_from_pretrained_checkpoint(self, checkpoint_path):
        """Load only the training teacher, preserving every generator weight."""
        reload_pretrained_aligner(self, checkpoint_path)

    def _log_alignment_losses(self, output, mode, batch_size):
        if not (self.use_attention_alignment or self.use_aligned_text_head):
            return
        zero = output.loss.detach().new_zeros(())
        metrics = output.attention_alignment_metrics or {}
        turns = metrics.get('turns', zero).clamp_min(1)
        values = {
            f'{mode}/aligner_nll': output.aligner_loss if output.aligner_loss is not None else zero,
            f'{mode}/aligner_one_frame_token_fraction': metrics.get('one_frame_tokens', zero).float()
            / metrics.get('token_count', zero).clamp_min(1),
        }
        if self.use_aligned_text_head:
            values[f'{mode}/aligned_text_loss'] = (
                output.aligned_text_loss if output.aligned_text_loss is not None else zero
            )
            values[f'{mode}/aligned_text_curriculum_active'] = metrics.get('aligned_text_curriculum_active', 0.0)
        if self.use_attention_alignment:
            values.update(
                {
                    f'{mode}/attention_alignment_loss': (
                        output.attention_alignment_loss if output.attention_alignment_loss is not None else zero
                    ),
                    f'{mode}/attention_alignment_valid_turn_fraction': metrics.get('valid_turns', zero).float()
                    / turns,
                    f'{mode}/attention_alignment_causal_frame_fraction': metrics.get('causal_frames', zero).float()
                    / metrics.get('teacher_frames', zero).clamp_min(1),
                    f'{mode}/attention_alignment_loss_scale': metrics.get('loss_scale', 0.0),
                    f'{mode}/attention_alignment_prior_strength': metrics.get('prior_strength', 0.0),
                }
            )
            for name in ('supervised_turns', 'invalid_spans', 'short_turns', 'empty_turns'):
                values[f'{mode}/attention_alignment_{name}'] = metrics.get(name, zero)
        self.log_dict(values, on_step=mode == 'train', on_epoch=mode != 'train', batch_size=batch_size, sync_dist=True)

    def _get_state_dict_keys_to_exclude(self):
        return super()._get_state_dict_keys_to_exclude() + [
            '_speaker_verification_model',
            '_eval_asr_model',
            '_eval_speaker_verification_model',
            'whisper_model',
            'whisper_processor',
            '_utmos_calculator',
        ]

    def _log_timestamp_losses(self, output, mode, batch_size):
        if output.timestamp_loss is None:
            return
        metrics = output.timestamp_metrics
        if mode == 'val':
            totals = torch.stack(
                [metrics[f'{name.lower()}_{key}'] for key in ('count', 'correct') for name in TIMESTAMP_LABELS]
            )
            self._timestamp_validation_totals.add_(totals.view(2, -1))
            metrics = {
                name: value
                for name, value in metrics.items()
                if name not in {'accuracy', 'supervised_frames'}
                and not name.endswith(('_count', '_correct', '_recall'))
            }
        values = {f'{mode}/timestamp_loss': output.timestamp_loss}
        values.update({f'{mode}/timestamp_{name}': value for name, value in metrics.items()})
        if mode == 'train':
            # Reduce training diagnostics together, preserving their per-rank means.
            packed = torch.stack([value.detach().float() for value in values.values()])
            trainer = getattr(self, '_trainer', None)
            if trainer is not None:
                packed = trainer.strategy.reduce(packed, reduce_op='mean')
            values = dict(zip(values, packed.unbind()))
            missing_key = 'train/timestamp_eos_alignment_missing_count'
            if missing_key in values:
                total = values['train/timestamp_eos_alignment_total_count']
                values['train/timestamp_eos_alignment_missing_percent'] = (
                    100 * values[missing_key] / total.clamp_min(torch.finfo(total.dtype).tiny)
                )
        self.log_dict(
            values,
            on_step=mode == 'train',
            on_epoch=mode != 'train',
            batch_size=batch_size,
            sync_dist=mode != 'train',
        )

    def _init_asr_word_start_attention(self, cfg):
        """Resolve supervision against the main backbone attention layers."""
        config = cfg.get('asr_word_start_attention', {}) or {}
        self.asr_word_start_attention_config = (
            OmegaConf.to_container(config, resolve=True) if isinstance(config, DictConfig) else dict(config)
        )
        if getattr(self, 'use_asr_word_start_attention', False):
            settings = self.asr_word_start_attention_config
            weight = settings.get('loss_weight', 0.1)
            if (
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not math.isfinite(weight)
                or weight < 0
            ):
                raise ValueError('asr_word_start_attention.loss_weight must be finite and nonnegative')
            selection = AttentionAlignmentGuidance(
                turns=[],
                layers=settings.get('layers', 'middle'),
                heads=settings.get('heads', (0,)),
                query_chunk_size=settings.get('query_chunk_size', 128),
            )
            blocks = [index for index, kind in enumerate(self.decoder.config.layers_block_type) if kind == 'attention']
            chosen = selection.resolve_layers(len(blocks))
            if selection.heads is not None and any(
                head >= self.decoder.config.num_attention_heads for head in selection.heads
            ):
                raise ValueError('asr_word_start_attention.heads exceeds the backbone head count')
            settings.update(
                loss_weight=float(weight),
                layers=selection.layers,
                heads=selection.heads,
                query_chunk_size=selection.query_chunk_size,
            )
            mask = dict(settings.get('mask') or {})
            enabled = mask.pop('enabled', False)
            if type(enabled) is not bool:
                raise ValueError('asr_word_start_attention.mask.enabled must be a boolean')
            if enabled:
                start_width = mask.pop('start_band_width', 0.5)
                if (
                    isinstance(start_width, bool)
                    or not isinstance(start_width, (int, float))
                    or not math.isfinite(start_width)
                    or start_width <= 0
                ):
                    raise ValueError('asr_word_start_attention.mask.start_band_width must be finite and positive')
                defaults = dict(
                    start_step=0,
                    ramp_steps=1000,
                    prior_anneal_steps=5000,
                    prior_strength=1.0,
                    band_width=1.0,
                    look_back_tokens=1,
                    look_ahead_tokens=1,
                )
                if mask.keys() - defaults.keys():
                    raise ValueError(
                        f'Unknown asr_word_start_attention.mask options: {sorted(mask.keys() - defaults.keys())}'
                    )
                resolved = resolve_attention_alignment_config({**defaults, **mask})
                settings['mask'] = dict(
                    enabled=True, start_band_width=float(start_width), **{name: resolved[name] for name in defaults}
                )
            logging.info(
                f'ASR word starts supervise main-backbone attention blocks {tuple(blocks[i] for i in chosen)}, heads {selection.heads}.'
            )

    def _get_timestamp_teacher(self):
        """Cache the frozen external teacher without registering checkpoint/optimizer weights."""
        teacher = getattr(self, '_timestamp_teacher', None)
        if teacher is None:
            from nemo.collections.tts.modules.nemotron_tts.v2.nemotron_asr_aligner import NemotronASRTimestampAligner

            config = (
                self.ctc_timestamp_head_config
                if (
                    getattr(self, 'use_ctc_timestamp_head', False)
                    or getattr(self, 'use_tts_ctc_word_intervals', False)
                    or getattr(self, 'use_asr_word_start_attention', False)
                    or getattr(self, 'use_attention_readout', False)
                )
                else self.timestamp_head_config
            )
            with torch.random.fork_rng(devices=[]) if getattr(self, 'use_attention_readout', False) else nullcontext():
                teacher = NemotronASRTimestampAligner(config.get('aligner', {}))
            if getattr(self, 'use_ctc_timestamp_head', False):
                source = teacher.tokenizer.tokenizer.serialized_model_proto()
                target = self.ctc_timestamp_tokenizer.tokenizer.serialized_model_proto()
                if source != target:
                    raise ValueError('The CTC timestamp teacher must use the student checkpoint tokenizer')
            object.__setattr__(self, '_timestamp_teacher', teacher)
        return teacher

    def _prepare_timestamp_targets(
        self, batch, text, audio_codes_lens, num_frames, *, diagnostics=None, ctc_targets=None, word_targets=None
    ):
        """Align independent GT waveform turns and restore classes to the audio target grid."""
        if batch is None:
            raise ValueError('Timestamp supervision requires timestamp_batch with ground-truth waveform and text')
        if 'audio' in batch:
            audio, audio_lens, sample_rate = batch['audio'], batch['audio_lens'], self.sample_rate
        else:
            raise ValueError(
                'Timestamp supervision requires ground-truth target audio/audio_lens; '
                'codes and speaker-reference audio_16khz are insufficient'
            )
        is_multiturn = any(key in batch for key in ('timestamp_turns', 'task', 'agent_mask'))
        frame_seconds = self.codec_model_samples_per_frame * self.frame_stacking_factor / self.sample_rate
        # Build CPU metadata in one pass, then transfer the completed targets once.
        labels = torch.full((text.size(0), num_frames), IGNORE_INDEX, dtype=torch.long)
        mask = torch.zeros_like(labels, dtype=torch.bool)
        terminal_mask = torch.zeros_like(mask)
        coverage = torch.zeros_like(labels)
        source_lengths = audio_lens.detach().cpu().tolist()
        plans = []
        if is_multiturn:
            if 'timestamp_turns' not in batch:
                raise ValueError('Multiturn timestamp supervision requires complete timestamp_turns metadata')
            if len(batch['timestamp_turns']) != text.size(0):
                raise ValueError('timestamp_turns must contain one list of GT turns per sample')
            for sample, turns in enumerate(batch['timestamp_turns']):
                for turn in turns:
                    start = turn.get(
                        'start_frame', compute_num_frames(float(turn['start']), frame_seconds, sample_rate)
                    )
                    end = turn.get('end_frame', compute_num_frames(float(turn['end']), frame_seconds, sample_rate))
                    language = turn.get('language') or batch.get('languages', [None] * text.size(0))[sample]
                    plans.append(
                        (
                            sample,
                            start,
                            end,
                            round(turn['start'] * sample_rate),
                            round(turn['end'] * sample_rate),
                            turn['text'],
                            language,
                            turn,
                        )
                    )
        else:
            if 'raw_texts' not in batch or len(batch['raw_texts']) != text.size(0):
                raise ValueError('Single-turn timestamp supervision requires exact raw_texts references')
            for sample, code_length in enumerate(audio_codes_lens.detach().cpu().tolist()):
                end = (code_length + self.frame_stacking_factor - 1) // self.frame_stacking_factor
                language = batch.get('languages', [None] * text.size(0))[sample]
                plans.append((sample, 0, end, 0, source_lengths[sample], batch['raw_texts'][sample], language, None))
        metrics = dict(
            turns=len(plans),
            valid_turns=0,
            invalid_turns=0,
            collision_frames=0,
            collision_words=0,
            missing_end_markers=0,
        )
        waveforms, references, languages, metadata = [], [], [], []
        acoustic_mask = batch.get('acoustic_loss_mask')
        if acoustic_mask is not None:
            acoustic_mask = acoustic_mask.detach().cpu().tolist()
        for sample, start, end, left, right, reference, language, turn in plans:
            complete_turn = end <= num_frames
            end = min(end, num_frames)
            valid_audio = 0 <= left < right <= source_lengths[sample]
            if (
                start < 0
                or end <= start
                or not valid_audio
                or (acoustic_mask is not None and not acoustic_mask[sample])
            ):
                metrics['invalid_turns'] += 1
                continue
            waveforms.append(audio[sample, left:right].detach())
            references.append(reference)
            languages.append(language)
            metadata.append((sample, start, end, left / sample_rate, turn, complete_turn))
        if waveforms:
            lengths = torch.tensor([waveform.numel() for waveform in waveforms], device=audio.device, dtype=torch.long)
            teacher = self._get_timestamp_teacher()
            teacher_options = {}
            if ctc_targets is not None:
                teacher_options = dict(
                    return_ctc=True,
                    align_words=getattr(self, 'use_timestamp_head', False) or word_targets is not None,
                    distillation_topk=self.ctc_timestamp_head_config.get('distillation_topk', 32),
                )
            with torch.no_grad():
                records = teacher(
                    pad_sequence(waveforms, batch_first=True),
                    lengths,
                    sample_rate,
                    references,
                    languages,
                    **teacher_options,
                )
            if len(records) != len(metadata):
                raise ValueError('Timestamp teacher must return one alignment per ground-truth turn')
            for turn_index, ((sample, start, end, offset, turn, complete_turn), record) in enumerate(
                zip(metadata, records)
            ):
                if word_targets is not None:
                    word_targets.append(
                        dict(
                            batch_index=sample,
                            turn_index=batch['timestamp_turns'][sample].index(turn) if turn is not None else 0,
                            words=record.get('words', []),
                            error=record.get('error'),
                            language=languages[turn_index],
                            audio_start_seconds=offset,
                            audio_duration=waveforms[turn_index].numel() / sample_rate,
                        )
                    )
                if ctc_targets is not None and record.get('ctc') is not None:
                    ctc_targets.append(
                        dict(
                            batch_index=sample,
                            start_frame=start,
                            end_frame=end,
                            audio_start_seconds=offset,
                            audio_duration=waveforms[turn_index].numel() / sample_rate,
                            ctc=record['ctc'],
                            complete_turn=complete_turn,
                            reference_text=references[turn_index],
                            turn_index=batch['timestamp_turns'][sample].index(turn) if turn is not None else 0,
                        )
                    )
                if (ctc_targets is not None or word_targets is not None) and not getattr(
                    self, 'use_timestamp_head', False
                ):
                    continue
                if record.get('error') or not record.get('words'):
                    metrics['invalid_turns'] += 1
                    continue
                try:
                    phase = offset - start * frame_seconds
                    words = [
                        dict(word, start=float(word['start']) + phase, end=float(word['end']) + phase)
                        for word in record['words']
                    ]
                except (KeyError, TypeError, ValueError):
                    metrics['invalid_turns'] += 1
                    continue
                result = word_intervals_to_frame_labels(
                    words, end - start, frame_seconds, waveforms[turn_index].numel() / sample_rate + phase
                )
                metrics['collision_frames'] += result.collision_count
                metrics['collision_words'] += result.collision_word_count
                if result.invalid_word_count:
                    metrics['invalid_turns'] += 1
                    continue
                labels[sample, start:end] = result.labels
                mask[sample, start:end] = result.valid_mask
                coverage[sample, start:end] += 1
                aligned_end = float(record['words'][-1]['end'])
                if is_multiturn:
                    # Anchor to the original packing grid, preserving any teacher endpoint error.
                    delta = aligned_end - waveforms[turn_index].numel() / sample_rate
                    frames = compute_num_frames(abs(delta), frame_seconds, sample_rate)
                    end_frame = turn.get(
                        'end_frame', compute_num_frames(float(turn['end']), frame_seconds, sample_rate)
                    )
                    terminal = end_frame + 1 + (-frames if delta < 0 else frames)
                else:
                    aligned_samples = round(aligned_end * sample_rate)
                    codec_frames = (
                        aligned_samples + self.codec_model_samples_per_frame - 1
                    ) // self.codec_model_samples_per_frame
                    terminal = codec_frames // self.frame_stacking_factor
                if is_multiturn and not turn.get('has_end_marker', True):
                    metrics['missing_end_markers'] += 1
                elif 0 <= terminal < num_frames:
                    terminal_mask[sample, terminal] = True
                metrics['valid_turns'] += 1
                if diagnostics is not None and len(diagnostics) < 3:
                    left = round(offset * sample_rate)
                    diagnostics.append(
                        dict(
                            batch_index=sample,
                            turn_index=batch['timestamp_turns'][sample].index(turn) if turn is not None else 0,
                            start_frame=start,
                            end_frame=end,
                            wave_start=left,
                            wave_end=left + waveforms[turn_index].numel(),
                            audio_start_seconds=offset,
                            audio_duration=waveforms[turn_index].numel() / sample_rate,
                            frame_seconds=frame_seconds,
                            reference_text=references[turn_index],
                            words=[
                                dict(
                                    word=str(word.get('word', '')), start=float(word['start']), end=float(word['end'])
                                )
                                for word in record['words']
                            ],
                        )
                    )
        overlapping_turns = coverage > 1
        metrics['collision_frames'] += int(overlapping_turns.sum().item())
        mask &= ~overlapping_turns
        terminal_mask &= ~overlapping_turns
        labels[~mask] = IGNORE_INDEX
        # Teacher forward uses inference_mode; keep targets ordinary detached tensors.
        return (
            labels.clone().to(device=text.device),
            mask.clone().to(device=text.device),
            metrics,
            terminal_mask.to(device=text.device),
        )

    def _prepare_tts_ctc_targets(
        self, batch, text, text_lens, audio_codes_lens, num_frames, *, include_key_positions=False
    ):
        """Recover native BPE occurrences and optional positions from conditioning."""
        batch = {} if batch is None else batch
        if any(key in batch for key in ('task', 'agent_mask')) and 'timestamp_turns' not in batch:
            raise ValueError('Multiturn TTS CTC supervision requires timestamp_turns metadata')
        rows = text.detach().cpu()
        text_lengths = text_lens.detach().cpu().tolist()
        audio_lengths = audio_codes_lens.detach().cpu().tolist()
        waveform_lengths = batch.get('audio_lens')
        if waveform_lengths is not None:
            waveform_lengths = waveform_lengths.detach().cpu().tolist()
        acoustic_mask = batch.get('acoustic_loss_mask')
        if acoustic_mask is not None:
            acoustic_mask = acoustic_mask.detach().cpu().tolist()
        frame_seconds = self.codec_model_samples_per_frame / self.sample_rate
        blank = len(self.tokenizer.tokens)
        controls = {self.pad_id, self.bos_id, self.eos_id, getattr(self, 'interruption_token_id', None)}
        result = []
        for sample in range(text.size(0)):
            if acoustic_mask is not None and not acoustic_mask[sample]:
                continue
            turns = batch.get('timestamp_turns', [None] * text.size(0))[sample]
            if turns is None:
                duration = (
                    waveform_lengths[sample] / self.sample_rate
                    if waveform_lengths is not None
                    else audio_lengths[sample] * frame_seconds
                )
                turns = [
                    dict(
                        start=0.0,
                        end=duration,
                        start_frame=0,
                        end_frame=audio_lengths[sample],
                        text=batch.get('raw_texts', [None] * text.size(0))[sample],
                    )
                ]
            for turn_index, turn in enumerate(turns):
                start = int(
                    turn.get('start_frame', compute_num_frames(turn['start'], frame_seconds, self.sample_rate))
                )
                end = int(turn.get('end_frame', compute_num_frames(turn['end'], frame_seconds, self.sample_rate)))
                if start < 0 or end <= start or float(turn['end']) <= float(turn['start']):
                    continue
                ids = turn.get('input_token_ids')
                left = turn.get('text_token_start', start)
                right = turn.get(
                    'text_token_end',
                    (
                        turns[turn_index + 1].get('start_frame', text_lengths[sample])
                        if turn_index + 1 < len(turns)
                        else text_lengths[sample]
                    ),
                )
                if ids is None:
                    visible = rows[sample, left:right].tolist()
                    ids = visible[: visible.index(self.eos_id)] if self.eos_id in visible else visible
                ids = [int(token) for token in ids if token not in controls]
                if not ids or any(token < 0 or token >= blank for token in ids):
                    continue
                token_ids = torch.tensor(ids, dtype=torch.long)
                reference = turn.get('text')
                if reference is None:
                    reference = self.tts_ctc_tokenizer.ids_to_text(ids)
                result.append(
                    dict(
                        batch_index=sample,
                        turn_index=turn_index,
                        start_frame=start,
                        end_frame=min(end, num_frames),
                        complete_turn=end <= num_frames,
                        audio_start_seconds=float(turn['start']),
                        audio_duration=float(turn['end']) - float(turn['start']),
                        reference_text=reference,
                        token_ids=token_ids,
                        ctc=dict(
                            token_ids=token_ids,
                            num_classes=blank + 1,
                            blank_id=blank,
                            frame_seconds=frame_seconds / 2,
                        ),
                    )
                )
                if include_key_positions:
                    positions = []
                    for position in range(left, min(right, text_lengths[sample], rows.size(1))):
                        token = int(rows[sample, position])
                        if token == self.eos_id:
                            break
                        if token not in controls:
                            positions.append(position)
                    result[-1]['key_positions'] = (
                        torch.tensor(positions, dtype=torch.long) if rows[sample, positions].tolist() == ids else None
                    )
        return result

    def _prepare_asr_word_start_attention(
        self,
        targets,
        word_targets,
        context_lens,
        audio_delay,
        audio_targets,
        audio_lens,
        agent_mask=None,
        dropout_conditioning=False,
        for_readout=False,
        phoneme_positions=None,
        text_context=None,
    ):
        """Anchor selected attention queries to native word spans on the audio clock."""
        settings = self.attention_readout_config if for_readout else self.asr_word_start_attention_config
        detach_inputs = self._attention_readout_inputs_detached() if for_readout else False
        word_mask = (settings.get('word_mask') or {}) if for_readout else {}
        use_readout_mask = for_readout and word_mask.get('enabled', False)
        blank_settings = (settings.get('blank_alignment') or {}) if for_readout else {}
        use_blank_alignment = blank_settings.get('enabled', False)
        if for_readout:
            mask = word_mask if use_readout_mask else dict(look_back_tokens=0, look_ahead_tokens=0)
        else:
            mask = settings.get('mask') or {}
        use_mask = for_readout or mask.get('enabled', False)
        loss_scale, prior_strength = (
            alignment_schedule(mask, self.global_step) if use_mask and not for_readout else (1.0, 0.0)
        )
        metrics = dict(
            turns=len(targets),
            anchors=0,
            teacher_failed_turns=0,
            mapping_failed_turns=0,
            incomplete_turns=0,
            skipped_non_audio_anchors=0,
            skipped_causal_anchors=0,
            overlapping_anchors=0,
            collision_count=0,
            merged_word_groups=0,
            dropped_conditioning_turns=len(targets) if dropout_conditioning else 0,
        )
        if use_mask:
            metrics.update(interior_frames=0, loss_scale=loss_scale, prior_strength=prior_strength)
        if for_readout:
            metrics['candidate_frames'] = 0
            if settings.get('detach_until_step') is not None:
                metrics['detach_inputs'] = int(detach_inputs)
            if settings.get('use_language_conditioning', False):
                metrics['unknown_language_turns'] = 0
        if dropout_conditioning:
            return None, metrics
        records = {(item['batch_index'], item['turn_index']): item for item in word_targets}
        lengths = audio_lens.detach().cpu().tolist()
        contexts = context_lens.detach().cpu().tolist()
        delays = audio_delay.detach().cpu().tolist()
        real_audio = ((audio_targets >= 0) & (audio_targets < self.codebook_size)).all(dim=1)
        if agent_mask is not None:
            real_audio &= agent_mask[:, : real_audio.size(1)].bool()
        real_audio = real_audio.detach().cpu()
        if for_readout:
            metrics['candidate_frames'] = int(real_audio.sum())
        audio_valid = real_audio.tolist()
        interval = self.codec_model_samples_per_frame / self.sample_rate
        candidates, blank_targets = [], {}
        for index, target in enumerate(targets):
            sample = target['batch_index']
            if not target.get('complete_turn', True) or target['end_frame'] > min(lengths[sample], real_audio.size(1)):
                metrics['incomplete_turns'] += 1
                continue
            positions = target.get('key_positions')
            if positions is None:
                metrics['mapping_failed_turns'] += 1
                continue
            record = records.get((sample, target['turn_index']))
            if record is None or record.get('error') or not record.get('words'):
                metrics['teacher_failed_turns'] += 1
                continue
            if use_blank_alignment:
                try:
                    raw_words = [dict(word, start=word['ctc_start'], end=word['ctc_end']) for word in record['words']]
                except (KeyError, TypeError):
                    metrics['mapping_failed_turns'] += 1
                    continue
                mapping = map_tts_ctc_word_intervals(
                    self.tts_ctc_tokenizer,
                    target['reference_text'],
                    target['token_ids'],
                    raw_words,
                    record.get('audio_duration', target['audio_duration']),
                )
                if mapping['error']:
                    metrics['mapping_failed_turns'] += 1
                    continue
                segments = mapping['segments']
                metrics['merged_word_groups'] += mapping['merged_word_groups']
                offset = record.get('audio_start_seconds', target['audio_start_seconds'])
                times = [
                    (
                        (offset + segment['start']) / interval + delays[sample],
                        (offset + segment['end']) / interval + delays[sample],
                    )
                    for segment in segments
                ]
                spans = [(segment['token_start'], segment['token_end']) for segment in segments]
                blank_targets[index] = BlankAlignmentTargets(
                    word_spans=torch.tensor(spans, device=audio_targets.device, dtype=torch.long),
                    word_times=torch.tensor(times, device=audio_targets.device, dtype=torch.float32),
                    **{
                        key: blank_settings[key]
                        for key in ('boundary_tolerance_frames', 'min_silence_frames', 'monotonic_loss_weight')
                    },
                )
                starts = [start for start, _ in times]
                onsets = {math.floor(start + 0.5 + 4 * math.ulp(start + 0.5)) for start in starts}
                keys = (positions + contexts[sample]).tolist()
                for frame in range(target['start_frame'], target['end_frame']):
                    if not audio_valid[sample][frame]:
                        metrics['skipped_non_audio_anchors'] += 1
                        continue
                    query = frame + delays[sample]
                    ordinal = max(0, bisect_right(starts, query) - 1)
                    first, end = spans[ordinal]
                    if times[ordinal][0] <= query < times[ordinal][1] and min(keys[first:end]) > query:
                        metrics['skipped_causal_anchors'] += 1
                        continue
                    candidates.append((index, sample, query, first, end, query in onsets, first, end))
                continue
            mapping = map_asr_word_start_anchors(
                self.tts_ctc_tokenizer,
                target['reference_text'],
                target['token_ids'],
                record['words'],
                record.get('audio_duration', target['audio_duration']),
                interval,
                audio_start_seconds=record.get('audio_start_seconds', target['audio_start_seconds']),
            )
            if mapping['error']:
                metrics['mapping_failed_turns'] += 1
                continue
            metrics['collision_count'] += mapping['collision_count']
            metrics['merged_word_groups'] += mapping['merged_word_groups']
            keys = positions + contexts[sample]
            key_values = keys.tolist()
            anchors = mapping['anchors']
            for ordinal, anchor in enumerate(anchors):
                onset, first, end = (anchor[key] for key in ('frame_index', 'token_start', 'token_end'))
                begin = target['start_frame'] if use_mask and ordinal == 0 else onset
                finish = (
                    (anchors[ordinal + 1]['frame_index'] if ordinal + 1 < len(anchors) else target['end_frame'])
                    if use_mask
                    else onset + 1
                )
                first_visible_key = min(key_values[first:end], default=math.inf)
                for frame in range(max(begin, target['start_frame']), min(finish, target['end_frame'])):
                    if not audio_valid[sample][frame]:
                        metrics['skipped_non_audio_anchors'] += 1
                        continue
                    query = frame + delays[sample]
                    if first_visible_key > query:
                        metrics['skipped_causal_anchors'] += 1
                        continue
                    at_start = frame == onset
                    left = max(0, first - mask.get('look_back_tokens', 1)) if use_mask and not at_start else first
                    right = (
                        min(keys.numel(), end + mask.get('look_ahead_tokens', 1)) if use_mask and not at_start else end
                    )
                    candidates.append((index, sample, query, left, right, at_start, first, end))
                if not use_mask and not target['start_frame'] <= onset < target['end_frame']:
                    metrics['skipped_non_audio_anchors'] += 1
        counts = Counter((sample, query) for _, sample, query, *_ in candidates)
        grouped = {}
        for index, sample, query, left, right, at_start, first, end in candidates:
            if counts[sample, query] > 1:
                metrics['overlapping_anchors'] += 1
                continue
            grouped.setdefault((index, True if for_readout else at_start), []).append(
                (query, first if for_readout else left, end if for_readout else right, at_start, left, right)
            )
            if for_readout:
                metrics['anchors' if at_start else 'interior_frames'] += 1
        turns, word_mask_widths, word_mask_spans, start_labels, blank_alignment = [], [], [], [], []
        for (index, at_start), values in grouped.items():
            target = targets[index]
            sample = target['batch_index']
            queries, starts, ends, onsets, lefts, rights = zip(*sorted(values))
            device = audio_targets.device
            turns.append(
                AttentionAlignmentTurn(
                    batch_index=sample,
                    query_positions=torch.tensor(queries, device=device, dtype=torch.long),
                    key_positions=(target['key_positions'] + contexts[sample]).to(device),
                    token_indices=torch.tensor(starts, device=device, dtype=torch.long),
                    token_end_indices=torch.tensor(ends, device=device, dtype=torch.long),
                    language=records[(sample, target['turn_index'])].get('language') if for_readout else None,
                    intermediate_positions=(
                        (phoneme_positions or {}).get((sample, target['turn_index'])) if for_readout else None
                    ),
                    **(
                        {
                            'observation_positions': torch.arange(
                                (
                                    min(int(target['key_positions'][0]) + contexts[sample], min(queries))
                                    if use_blank_alignment
                                    else int(target['key_positions'][0]) + contexts[sample]
                                ),
                                target['end_frame'] + delays[sample],
                                device=device,
                            )
                        }
                        if for_readout and settings.get('readout_type', 'pointwise') == 'causal_encoder'
                        else {}
                    ),
                    **(
                        {'band_width': mask['start_band_width' if at_start else 'band_width']}
                        if use_mask and not for_readout
                        else {}
                    ),
                )
            )
            if use_readout_mask:
                word_mask_spans.append(torch.tensor(list(zip(lefts, rights)), device=device, dtype=torch.long))
                word_mask_widths.append(
                    torch.tensor(
                        [mask['start_band_width' if onset else 'band_width'] for onset in onsets],
                        device=device,
                        dtype=torch.float32,
                    )
                )
            if for_readout and settings.get('boundary_head', {}).get('enabled', False):
                start_labels.append(torch.tensor(onsets, device=device, dtype=torch.bool))
            if use_blank_alignment:
                blank_alignment.append(blank_targets[index])
            if not for_readout:
                metrics['anchors' if at_start else 'interior_frames'] += len(queries)
        if for_readout:
            request = (
                AttentionReadoutRequest(
                    turns,
                    detach_inputs,
                    settings['query_chunk_size'],
                    text_context=text_context,
                    word_mask_widths=tuple(word_mask_widths),
                    word_mask_spans=tuple(word_mask_spans),
                    start_labels=tuple(start_labels),
                    blank_alignment=tuple(blank_alignment),
                )
                if turns
                else None
            )
            if request is not None:
                request = self.attention_readout.prepare_request(request)
            if settings.get('use_language_conditioning', False):
                metrics['unknown_language_turns'] = sum(
                    self.attention_readout.language_index(turn.language) == 0 for turn in turns
                )
            return request, metrics
        guidance = (
            AttentionAlignmentGuidance(
                turns=turns,
                prior_strength=prior_strength,
                layers=settings.get('layers', 'middle'),
                heads=settings.get('heads', (0,)),
                query_chunk_size=settings.get('query_chunk_size', 128),
            )
            if turns
            else None
        )
        return guidance, metrics

    def _readout_phoneme_positions(self, targets, tokens, lengths, delay, dropped=False):
        """Map consumed phoneme content to each response's physical decoder positions."""
        if dropped or tokens is None or lengths is None or self.phoneme_tokenizer is None:
            return {}
        content = self._phoneme_content_mask(tokens)
        raw_positions = torch.arange(tokens.size(-1), device=tokens.device)
        lengths, offsets = lengths.detach().cpu().tolist(), delay.detach().cpu().tolist()
        stacking = self.phoneme_stacking_factor
        prefix = int(tokens[0, :, 0].eq(self.phoneme_tokenizer.bos_token_id).all()) if tokens.size(-1) else 0
        source_starts = prefix + (raw_positions - prefix) * stacking
        source_ends = source_starts + stacking
        if prefix:
            source_starts[0], source_ends[0] = 0, 1
        result = {}
        for target in targets:
            sample = target['batch_index']
            valid = content[sample] & (raw_positions < lengths[sample])
            valid &= (source_starts >= target['start_frame']) & (source_ends <= target['end_frame'])
            result[sample, target['turn_index']] = raw_positions[valid] + offsets[sample]
        return result

    def _attach_tts_ctc_word_intervals(self, targets, word_targets):
        """Map teacher word times onto the existing target occurrences and audio grid."""
        records = {(item['batch_index'], item['turn_index']): item for item in word_targets}
        metrics = dict(
            word_interval_mapping_turns=0,
            word_interval_mapping_failed_turns=0,
            word_interval_teacher_failed_turns=0,
            word_interval_merged_word_groups=0,
            word_interval_target_tokens=0,
            word_interval_mapped_tokens=0,
        )
        interval = self.codec_model_samples_per_frame / self.sample_rate / 2
        tolerance = self.tts_ctc_word_interval_config['tolerance_seconds']
        for target in targets:
            target['word_intervals'] = []
            metrics['word_interval_target_tokens'] += len(target['token_ids'])
            record = records.get((target['batch_index'], target['turn_index']))
            if record is None or record.get('error') or not record.get('words'):
                metrics['word_interval_teacher_failed_turns'] += 1
                continue
            mapping = map_tts_ctc_word_intervals(
                self.tts_ctc_tokenizer,
                target['reference_text'],
                target['token_ids'],
                record['words'],
                target['audio_duration'],
            )
            if mapping['error'] or not mapping['segments']:
                metrics['word_interval_mapping_failed_turns'] += 1
                continue
            phase = target['audio_start_seconds'] - target['start_frame'] * interval * 2
            target['word_intervals'] = [
                dict(
                    token_start=segment['token_start'],
                    token_end=segment['token_end'],
                    start_frame=math.floor((segment['start'] + phase - tolerance) / interval + 1e-6),
                    end_frame=math.ceil((segment['end'] + phase + tolerance) / interval - 1e-6),
                )
                for segment in mapping['segments']
            ]
            metrics['word_interval_mapping_turns'] += 1
            metrics['word_interval_merged_word_groups'] += mapping['merged_word_groups']
            metrics['word_interval_mapped_tokens'] += sum(
                segment['token_end'] - segment['token_start'] for segment in mapping['segments']
            )
        return metrics

    def _compute_tts_ctc_loss(
        self, hidden, targets, audio_codes_target, audio_codes_lens, agent_mask=None, *, collect_predictions=False
    ):
        return self._compute_ctc_timestamp_loss(
            hidden,
            targets,
            audio_codes_target,
            audio_codes_lens,
            agent_mask,
            collect_predictions=collect_predictions,
            source='tts',
        )

    def _compute_ctc_timestamp_loss(
        self,
        hidden,
        targets,
        audio_codes_target,
        audio_codes_lens,
        agent_mask=None,
        *,
        collect_predictions=False,
        diagnostics=None,
        source='aligner',
    ):
        """Supervise independent GT turns on the already speech-delayed audio grid."""
        head = self.ctc_timestamp_head if source == 'aligner' else self.tts_ctc_head
        zero = head(hidden[0, :0]).float().sum() * 0
        losses, ctc_losses, kd_losses = [], [], []
        word_losses = []
        word_counts = dict(word_ctc_valid_intervals=0, word_ctc_infeasible_intervals=0, word_ctc_skipped_intervals=0)
        use_word_intervals = source == 'tts' and getattr(self, 'use_tts_ctc_word_intervals', False)
        frames = skipped = infeasible = 0
        skipped_empty = skipped_cropped = skipped_non_audio = trimmed_terminal_eos = 0
        captured = []
        interval = self.codec_model_samples_per_frame / self.sample_rate / 2
        lengths = audio_codes_lens.detach().cpu().tolist()
        real_audio = ((audio_codes_target >= 0) & (audio_codes_target < self.codebook_size)).all(dim=1)
        if agent_mask is not None:
            real_audio &= agent_mask[:, : real_audio.size(1)].bool()
        real_audio = real_audio.detach().cpu()
        eos_audio = audio_codes_target.eq(self.audio_eos_id).all(dim=1).detach().cpu()
        for target in targets:
            sample, start = target['batch_index'], target['start_frame']
            end = min(target['end_frame'], hidden.size(1), real_audio.size(1), lengths[sample])
            teacher = target['ctc']
            if teacher['num_classes'] != head.vocab_size or teacher['blank_id'] != head.blank_id:
                raise ValueError('The CTC teacher vocabulary/blank must match the timestamp head')
            # CTC needs a whole transcript: a cropped or non-audio turn cannot be
            # made valid by silently discarding impossible alignment paths.
            if end <= start:
                skipped += 1
                skipped_empty += 1
                continue
            if target['end_frame'] > end or not target.get('complete_turn', True):
                skipped += 1
                skipped_cropped += 1
                continue
            # Packed targets may replace the final codec frame with speech EOS.
            # Exclude that terminal position without discarding the lexical turn.
            has_terminal_eos = bool(eos_audio[sample, end - 1])
            if has_terminal_eos:
                end -= 1
            if end <= start:
                skipped += 1
                skipped_empty += 1
                continue
            if not real_audio[sample, start:end].all():
                skipped += 1
                skipped_non_audio += 1
                continue
            duration = target['audio_duration']
            phase = target['audio_start_seconds'] - start * interval * 2
            student_times = torch.arange(2 * (end - start), dtype=torch.float64) * interval - phase
            valid = (student_times >= -1e-6) & (student_times < duration - 1e-6)
            if source == 'aligner':
                teacher_rows = torch.floor(student_times / teacher['frame_seconds'] + 1e-6).long()
                valid &= (teacher_rows >= 0) & (teacher_rows < teacher['indices'].size(0))
            if not valid.any():
                skipped += 1
                skipped_empty += 1
                continue
            input_length = int(valid.nonzero()[-1]) + 1
            aligned = None
            if source == 'aligner':
                rows = teacher_rows.clamp(0, teacher['indices'].size(0) - 1)[:input_length]
                aligned = {
                    key: teacher[key].index_select(0, rows)
                    for key in ('indices', 'probabilities', 'tail_probabilities')
                }
            result = head.compute_loss(
                hidden[sample, start:end],
                teacher['token_ids'],
                aligned,
                input_length=input_length,
                input_start=int(valid.nonzero()[0]),
                **({'distillation_mask': valid[:input_length]} if aligned is not None else {}),
                **({'return_predictions': True} if collect_predictions else {}),
                **({'word_intervals': target.get('word_intervals', [])} if use_word_intervals else {}),
            )
            value = result['loss']
            if use_word_intervals:
                word_losses.append(result['word_ctc_loss'])
                value = value + self.tts_ctc_word_interval_config['weight'] * result['word_ctc_loss']
                for key in word_counts:
                    word_counts[key] += result[key]
            losses.append(value)
            ctc_losses.append(result['ctc_loss'])
            kd_losses.append(result['distillation_loss'])
            infeasible += int(not result['ctc_valid'])
            frames += int(valid.sum())
            trimmed_terminal_eos += int(has_terminal_eos)
            if collect_predictions:
                captured.append((target, result, aligned, valid[:input_length], student_times[:input_length]))

        def average(values):
            return torch.stack(values).mean() if values else zero

        metrics = dict(
            ctc_loss=average(ctc_losses).detach(),
            distillation_loss=average(kd_losses).detach(),
            supervised_turns=len(losses),
            supervised_frames=frames,
            skipped_turns=skipped,
            infeasible_turns=infeasible,
            trimmed_terminal_eos_turns=trimmed_terminal_eos,
            skipped_empty_turns=skipped_empty,
            skipped_cropped_turns=skipped_cropped,
            skipped_non_audio_turns=skipped_non_audio,
        )
        if collect_predictions:
            metrics.update(self._collect_ctc_timestamp_predictions(captured, diagnostics, source=source))
        if use_word_intervals:
            metrics.update(word_counts, word_ctc_loss=average(word_losses).detach())
        return average(losses), metrics

    def _collect_ctc_timestamp_predictions(self, captured, diagnostics=None, *, source='aligner'):
        """Decode independent turns and sum character errors against their selected TTS input."""
        totals = dict(cer_errors=0, teacher_cer_errors=0, cer_reference_characters=0, cer_turns=0)
        if not captured:
            return totals
        lengths = [result['predicted_ids'].numel() for _, result, *_ in captured]
        predictions = torch.cat([result['predicted_ids'].detach() for _, result, *_ in captured]).cpu().split(lengths)
        confidence = None
        if diagnostics is not None:
            confidence = (
                torch.cat([result['predicted_probabilities'].detach() for _, result, *_ in captured])
                .float()
                .cpu()
                .split(lengths)
            )
        blank_id = (self.ctc_timestamp_head if source == 'aligner' else self.tts_ctc_head).blank_id
        tokenizer = self.ctc_timestamp_tokenizer if source == 'aligner' else self.tts_ctc_tokenizer
        for index, ((target, _, aligned, valid, times), predicted_ids) in enumerate(zip(captured, predictions)):
            student_text = decode_ctc_tokens(predicted_ids, blank_id, tokenizer, valid_mask=valid)
            reference = target['reference_text']
            errors, characters = self._ctc_timestamp_cer_counts(reference, student_text)
            teacher_text, teacher_errors = '', 0
            if aligned is not None:
                teacher_ids = (
                    aligned['indices'].gather(-1, aligned['probabilities'].argmax(-1, keepdim=True)).squeeze(-1)
                )
                teacher_text = decode_ctc_tokens(teacher_ids, blank_id, tokenizer, valid_mask=valid)
                teacher_errors, _ = self._ctc_timestamp_cer_counts(reference, teacher_text)
            totals['cer_errors'] += errors
            totals['teacher_cer_errors'] += teacher_errors
            totals['cer_reference_characters'] += characters
            totals['cer_turns'] += 1
            if diagnostics is not None and aligned is not None and len(diagnostics) < 3:
                duration = target['audio_duration']
                diagnostics.append(
                    dict(
                        batch_index=target['batch_index'],
                        turn_index=target['turn_index'],
                        reference_text=reference,
                        reference_token_ids=target['ctc']['token_ids'].tolist(),
                        teacher_text=teacher_text,
                        student_text=student_text,
                        student_cer=errors / characters if characters else None,
                        teacher_cer=teacher_errors / characters if characters else None,
                        frame_start_seconds=times.clamp(0, duration),
                        frame_end_seconds=(times + target['ctc']['frame_seconds']).clamp(0, duration),
                        teacher_indices=aligned['indices'],
                        teacher_probabilities=aligned['probabilities'],
                        teacher_tail_probabilities=aligned['tail_probabilities'],
                        student_token_ids=predicted_ids,
                        student_probabilities=confidence[index],
                        valid_mask=valid,
                        blank_id=blank_id,
                    )
                )
        return totals

    @staticmethod
    def _ctc_timestamp_cer_counts(reference, hypothesis):
        reference, hypothesis = process_text_for_cer(reference), process_text_for_cer(hypothesis)
        if not reference:
            return len(hypothesis), 0
        rate, characters, *_ = word_error_rate_detail([hypothesis], [reference], use_cer=True)
        return round(rate * characters), characters

    def _update_generated_ctc_timestamp_cer(self, batch, generated, *, source='aligner'):
        """Score the generated CTC stream where one exact input reference is available."""
        prefix = 'ctc_timestamp' if source == 'aligner' else 'tts_ctc'
        predictions = getattr(generated, f'{prefix}_tokens')
        if predictions is None:
            return
        tokens = predictions.detach().cpu()
        lengths = getattr(generated, f'{prefix}_lens').detach().cpu().tolist()
        head = self.ctc_timestamp_head if source == 'aligner' else self.tts_ctc_head
        tokenizer = self.ctc_timestamp_tokenizer if source == 'aligner' else self.tts_ctc_tokenizer
        if 'timestamp_turns' in batch:
            references = [turns[0]['text'] if len(turns) == 1 else None for turns in batch.get('timestamp_turns', [])]
        else:
            references = batch.get('raw_texts', [])
        totals = [0, 0, 0]
        for reference, ids, length in zip(references, tokens, lengths):
            if reference is None:
                continue
            prediction = decode_ctc_tokens(ids[:length], head.blank_id, tokenizer)
            errors, characters = self._ctc_timestamp_cer_counts(reference, prediction)
            totals[0] += errors
            totals[1] += characters
            totals[2] += 1
        counters = self._ctc_timestamp_validation_totals if source == 'aligner' else self._tts_ctc_validation_totals
        counters[4 if source == 'aligner' else 3 :] += torch.tensor(totals, device=self.device)

    def _log_tts_ctc_losses(self, output, mode, batch_size):
        if output.tts_ctc_loss is None:
            return
        metrics = dict(output.tts_ctc_metrics)
        metrics.pop('distillation_loss', None)
        metrics.pop('teacher_cer_errors', None)
        if mode == 'val':
            if not hasattr(self, '_tts_ctc_validation_totals'):
                self._tts_ctc_validation_totals = torch.zeros(6, dtype=torch.long, device=self.device)
            counts = [metrics.pop(key, 0) for key in ('cer_errors', 'cer_reference_characters', 'cer_turns')]
            self._tts_ctc_validation_totals[:3] += torch.tensor(counts, device=self.device)
        values = {f'{mode}/tts_ctc_loss': output.tts_ctc_loss.detach()}
        values.update({f'{mode}/tts_ctc_{key}': value for key, value in metrics.items()})
        packed = torch.stack([torch.as_tensor(value, device=self.device).float() for value in values.values()])
        if mode == 'train' and getattr(self, '_trainer', None) is not None:
            packed = self.trainer.strategy.reduce(packed, reduce_op='mean')
        self.log_dict(
            dict(zip(values, packed.unbind())),
            on_step=mode == 'train',
            on_epoch=mode != 'train',
            batch_size=batch_size,
            sync_dist=mode != 'train',
        )

    def _log_asr_word_start_attention_losses(self, output, mode, batch_size):
        self._log_attention_supervision_losses(
            output.asr_word_start_attention_loss,
            output.asr_word_start_attention_metrics,
            mode,
            batch_size,
            'asr_word_start_attention',
        )

    def _log_attention_supervision_losses(self, loss, metrics, mode, batch_size, prefix):
        if loss is None:
            return
        values = dict(sorted({'loss': loss.detach(), **metrics}.items()))
        packed = torch.stack([torch.as_tensor(value, device=self.device).float() for value in values.values()])
        if mode == 'train' and getattr(self, '_trainer', None) is not None:
            packed = self.trainer.strategy.reduce(packed, reduce_op='mean')
        self.log_dict(
            {f'{mode}/{prefix}_{key}': value for key, value in zip(values, packed.unbind())},
            on_step=mode == 'train',
            on_epoch=mode != 'train',
            batch_size=batch_size,
            sync_dist=mode != 'train',
        )

    def _compute_attention_readout_boundary_loss(self, request, features):
        """Supervise actual word onsets on the readout's already delayed query grid."""
        head = self.attention_readout.boundary_head
        loss = sum(parameter.float().sum() * 0.0 for parameter in self.attention_readout.parameters())
        logits = tuple(head(values.to(head.projection[1].weight.dtype)) for values in features)
        true_positive = predicted_count = target_count = valid_count = loss.detach()
        if logits:
            predictions = torch.cat(logits)
            targets = torch.cat(request.start_labels)
            loss = loss + head.compute_loss(predictions, targets.long())
            selected = predictions.detach() >= 0
            true_positive = (selected & targets).sum()
            predicted_count, target_count, valid_count = selected.sum(), targets.sum(), targets.numel()
        precision = true_positive.float() / torch.as_tensor(predicted_count, device=loss.device).clamp_min(1)
        recall = true_positive.float() / torch.as_tensor(target_count, device=loss.device).clamp_min(1)
        return (
            loss,
            dict(
                boundary_bce_loss=loss.detach(),
                boundary_precision=precision,
                boundary_recall=recall,
                boundary_f1=2 * precision * recall / (precision + recall).clamp_min(torch.finfo(torch.float32).tiny),
                boundary_true_positives=true_positive,
                boundary_predicted_starts=predicted_count,
                boundary_target_starts=target_count,
                boundary_valid_frames=valid_count,
            ),
            logits,
        )

    def _collect_attention_readout_diagnostics(
        self, request, probabilities, targets, context_lens, audio_delay, boundary_logits=()
    ):
        """Keep bounded native occurrence probabilities for teacher-forced validation."""
        records = []
        for index, (turn, values) in enumerate(list(zip(request.turns, probabilities))[:3]):
            sample = turn.batch_index
            target = next(
                item
                for item in targets
                if item['batch_index'] == sample
                and item.get('key_positions') is not None
                and torch.equal(
                    item['key_positions'] + int(context_lens[sample]),
                    turn.key_positions.detach().cpu(),
                )
            )
            frames = turn.query_positions.detach().cpu() - int(audio_delay[sample])
            selected = (frames - target['start_frame']) < 800
            columns = min(256, turn.key_positions.numel())
            rows = selected.nonzero().flatten().to(values.device)
            compact = torch.cat((values.index_select(0, rows)[:, :columns], values.index_select(0, rows)[:, -1:]), -1)
            records.append(
                dict(
                    batch_index=sample,
                    turn_index=target['turn_index'],
                    reference_text=target['reference_text'],
                    start_frame=target['start_frame'],
                    end_frame=min(target['end_frame'], target['start_frame'] + 800),
                    frame_indices=frames[selected].tolist(),
                    frame_seconds=self.codec_model_samples_per_frame / self.sample_rate,
                    token_ids=target['token_ids'][:columns].tolist(),
                    source_token_count=turn.key_positions.numel(),
                    token_starts=turn.token_indices.detach().cpu()[selected].tolist(),
                    token_ends=turn.token_end_indices.detach().cpu()[selected].tolist(),
                    probabilities=compact.detach().float().cpu().tolist(),
                    detach_inputs=request.detach_inputs,
                    language=turn.language,
                )
            )
            if request.blank_alignment:
                blank_target = request.blank_alignment[index]
                labels = build_blank_alignment_targets(turn, blank_target)['frame_targets'].index_select(0, rows)
                spans = blank_target.word_spans.to(labels.device).index_select(0, (labels - 1).clamp_min(0))
                records[-1].update(
                    alignment_targets=labels.detach().cpu().tolist(),
                    token_starts=spans[:, 0].detach().cpu().tolist(),
                    token_ends=spans[:, 1].detach().cpu().tolist(),
                    word_start_seconds=(
                        (blank_target.word_times[:, 0] - int(audio_delay[sample]) - target['start_frame'])
                        * records[-1]['frame_seconds']
                    )
                    .detach()
                    .cpu()
                    .tolist(),
                    word_end_seconds=(
                        (blank_target.word_times[:, 1] - int(audio_delay[sample]) - target['start_frame'])
                        * records[-1]['frame_seconds']
                    )
                    .detach()
                    .cpu()
                    .tolist(),
                )
            if boundary_logits:
                records[-1].update(
                    start_probabilities=boundary_logits[index]
                    .index_select(0, rows)
                    .detach()
                    .float()
                    .sigmoid()
                    .cpu()
                    .tolist(),
                    start_targets=request.start_labels[index].index_select(0, rows).detach().cpu().tolist(),
                )
        return records

    def _log_attention_readout_examples(self, output):
        """Compare ASR word spans and fused all-head evidence on the same audio grid."""
        import matplotlib.pyplot as plt

        directory = os.path.join(self.trainer.log_dir, 'val_audios', f'attention_readout_step_{self.global_step}')
        os.makedirs(directory, exist_ok=True)
        media = {}
        for index, diagnostic in enumerate(output.attention_readout_diagnostics or []):
            tokens = diagnostic['token_ids']
            length = diagnostic['end_frame'] - diagnostic['start_frame']
            teacher = np.full((length, len(tokens) + 1), np.nan)
            predicted = teacher.copy()
            for ordinal, (frame, first, end, values) in enumerate(
                zip(
                    diagnostic['frame_indices'],
                    diagnostic['token_starts'],
                    diagnostic['token_ends'],
                    diagnostic['probabilities'],
                )
            ):
                row = frame - diagnostic['start_frame']
                teacher[row] = 0.0
                label = diagnostic.get('alignment_targets', [1] * len(diagnostic['frame_indices']))[ordinal]
                if label > 0:
                    teacher[row, first : min(end, len(tokens))] = 1.0
                elif label == 0:
                    teacher[row, -1] = 1.0
                else:
                    teacher[row] = np.nan
                predicted[row] = values
            has_boundaries = 'start_probabilities' in diagnostic
            figure, axes = plt.subplots(
                1, 3 if has_boundaries else 2, figsize=(19 if has_boundaries else 14, 6), constrained_layout=True
            )
            for axis, matrix, title in zip(
                axes, (teacher, predicted), ('ASR word spans', 'All-layer attention readout')
            ):
                axis.imshow(
                    np.ma.masked_invalid(matrix),
                    aspect='auto',
                    origin='lower',
                    vmin=0,
                    vmax=1,
                    extent=(-0.5, len(tokens) + 0.5, 0, length * diagnostic['frame_seconds']),
                )
                ticks = sorted(set(range(0, len(tokens), max(1, len(tokens) // 12))) | {len(tokens)})
                axis.set_xticks(
                    ticks,
                    [
                        f'{j}: {self.tts_ctc_tokenizer.ids_to_text([tokens[j]])}' if j < len(tokens) else 'blank'
                        for j in ticks
                    ],
                    rotation=60,
                    ha='right',
                )
                axis.set(title=title, xlabel='Input BPE occurrence', ylabel='Audio time within turn (s)')
            if has_boundaries:
                times = (np.asarray(diagnostic['frame_indices']) - diagnostic['start_frame']) * diagnostic[
                    'frame_seconds'
                ]
                axis = axes[2]
                axis.plot(diagnostic['start_probabilities'], times, label='Predicted START')
                axis.step(diagnostic['start_targets'], times, where='mid', label='ASR START')
                axis.axvline(0.5, color='gray', linestyle='--')
                axis.set(
                    title='Word-start probability',
                    xlabel='Probability',
                    ylabel='Audio time within turn (s)',
                    xlim=(-0.05, 1.05),
                    ylim=(0, length * diagnostic['frame_seconds']),
                )
                axis.legend()
            stem = f"sample_{diagnostic['batch_index']}_turn_{diagnostic['turn_index']}"
            try:
                figure.savefig(os.path.join(directory, f'{stem}.png'), dpi=150)
                media[f'AttentionReadout/Alignment_{index}'] = wandb.Image(
                    figure,
                    caption=f"Teacher-forced; detached={diagnostic['detach_inputs']}; display capped at 800 frames/256 tokens.",
                )
            finally:
                plt.close(figure)
            with open(os.path.join(directory, f'{stem}.json'), 'w', encoding='utf-8') as stream:
                json.dump(diagnostic, stream, ensure_ascii=False, allow_nan=False)
        return media

    def _log_ctc_timestamp_examples(self, output):
        """Save bounded teacher/student CTC emission comparisons and decoded transcripts."""
        if not output.ctc_timestamp_diagnostics:
            return {}
        import matplotlib.pyplot as plt

        directory = os.path.join(self.trainer.log_dir, 'val_audios', f'ctc_timestamps_step_{self.global_step}')
        os.makedirs(directory, exist_ok=True)
        media = {'trainer/global_step': self.global_step}
        rows = []
        for index, diagnostic in enumerate(output.ctc_timestamp_diagnostics[:3]):
            stem = f"sample_{diagnostic['batch_index']}_turn_{diagnostic['turn_index']}"
            figure = plot_ctc_timestamp_alignment(diagnostic, self.ctc_timestamp_tokenizer)
            try:
                figure.savefig(os.path.join(directory, f'{stem}.png'), dpi=150)
                media[f'CTC_Timestamp/Alignment_{index}'] = wandb.Image(
                    figure,
                    caption=(
                        f"Teacher-forced validation: sample {diagnostic['batch_index']}, turn {diagnostic['turn_index']}; "
                        'teacher and student on the same ground-truth speech.'
                    ),
                )
            finally:
                plt.close(figure)
            report = {
                key: value.tolist() if isinstance(value, torch.Tensor) else value for key, value in diagnostic.items()
            }
            with open(os.path.join(directory, f'{stem}.json'), 'w', encoding='utf-8') as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2)
            rows.append(
                [
                    diagnostic[key]
                    for key in (
                        'batch_index',
                        'turn_index',
                        'reference_text',
                        'teacher_text',
                        'student_text',
                        'teacher_cer',
                        'student_cer',
                    )
                ]
            )
        media['CTC_Timestamp/Transcripts'] = wandb.Table(
            columns=['sample', 'turn', 'tts_input', 'teacher', 'student', 'teacher_cer', 'student_cer'], data=rows
        )
        return media

    def _log_ctc_timestamp_losses(self, output, mode, batch_size):
        if output.ctc_timestamp_loss is None:
            return
        values = {f'{mode}/ctc_timestamp_loss': output.ctc_timestamp_loss.detach()}
        metrics = dict(output.ctc_timestamp_metrics)
        if mode == 'val':
            if not hasattr(self, '_ctc_timestamp_validation_totals'):
                self._ctc_timestamp_validation_totals = torch.zeros(7, dtype=torch.long, device=self.device)
            counts = [
                metrics.pop(key, 0)
                for key in ('cer_errors', 'teacher_cer_errors', 'cer_reference_characters', 'cer_turns')
            ]
            self._ctc_timestamp_validation_totals[:4] += torch.tensor(counts, device=self.device)
        values.update({f'{mode}/ctc_timestamp_{key}': value for key, value in metrics.items()})
        packed = torch.stack([torch.as_tensor(value, device=self.device).float() for value in values.values()])
        if mode == 'train' and getattr(self, '_trainer', None) is not None:
            packed = self.trainer.strategy.reduce(packed, reduce_op='mean')
        self.log_dict(
            dict(zip(values, packed.unbind())),
            on_step=mode == 'train',
            on_epoch=mode != 'train',
            batch_size=batch_size,
            sync_dist=mode != 'train',
        )

    def _log_timestamp_head_examples(self, output, batch, generated=None):
        """Log bounded word-end plots and marked audio copies from validation."""
        if not output.timestamp_diagnostics:
            return {}
        import matplotlib.pyplot as plt

        media = {'trainer/global_step': self.global_step}
        directory = os.path.join(self.trainer.log_dir, 'val_audios', f'timestamps_step_{self.global_step}')
        os.makedirs(directory, exist_ok=True)
        seen = set()
        for index, diagnostic in enumerate(output.timestamp_diagnostics):
            sample, turn = diagnostic['batch_index'], diagnostic['turn_index']
            if generated is None:
                stem = f'sample_{sample}_turn_{turn}'
                audio = batch['audio'][sample, diagnostic['wave_start'] : diagnostic['wave_end']]
                audio = audio.detach().float().cpu().numpy()
                sample_rate = self.sample_rate
                ends = diagnostic['frame_end_seconds'][diagnostic['end_probabilities'] >= 0.5].tolist()
                tracks = [
                    ('GT_reference', [word['end'] for word in diagnostic['words']], 'GT speech; ASR reference ends'),
                    ('GT_predicted', ends, 'GT speech; teacher-forced head ends'),
                ]
                figure = plot_timestamp_alignment(diagnostic)
                try:
                    figure.savefig(os.path.join(directory, f'{stem}.png'), dpi=150)
                    media[f'Timestamp/Alignment_{index}'] = wandb.Image(
                        figure, caption=f'Teacher-forced validation: sample {sample}, turn {turn}.'
                    )
                finally:
                    plt.close(figure)
                report = {
                    key: value.tolist() if isinstance(value, torch.Tensor) else value
                    for key, value in diagnostic.items()
                }
            else:
                if sample in seen or generated.predicted_timestamp_classes is None:
                    continue
                seen.add(sample)
                stem = f'generated_sample_{sample}'
                samples = int(generated.predicted_audio_lens[sample])
                audio = generated.predicted_audio[sample, :samples].detach().float().cpu().numpy()
                sample_rate = self.output_sample_rate
                length = int(generated.predicted_timestamp_classes_lens[sample])
                classes = generated.predicted_timestamp_classes[sample, :length].detach().cpu()
                times = ((torch.arange(length, dtype=torch.float64) + 1) * diagnostic['frame_seconds']).clamp_max(
                    samples / sample_rate
                )
                ends = times[classes == 1].tolist()
                tracks = [('Generated_predicted', ends, 'Generated speech; head ends')]
                report = dict(
                    batch_index=sample,
                    audio_duration=samples / sample_rate,
                    frame_seconds=diagnostic['frame_seconds'],
                    frame_end_seconds=times.tolist(),
                    predicted_classes=classes.tolist(),
                )
            report['sample_rate'] = sample_rate
            report['predicted_end_seconds'] = ends
            with open(os.path.join(directory, f'{stem}.json'), 'w', encoding='utf-8') as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2)
            for name, boundaries, caption in tracks:
                marked = add_timestamp_markers(audio, sample_rate, boundaries)
                audio_path = os.path.join(directory, f'{name.lower()}_{stem.removeprefix("generated_")}.wav')
                sf.write(audio_path, marked, sample_rate)
                media[f'Timestamp/{name}_{index if generated is None else sample}'] = wandb.Audio(
                    marked, sample_rate=sample_rate, caption=caption
                )
        return media

    def _log_aligned_text_head_examples(self, output):
        """Build W&B media for the first validation turns without retaining logits."""
        if (
            not self.use_aligned_text_head
            or not output.aligned_text_diagnostics
            or not any(isinstance(logger, WandbLogger) for logger in self.loggers)
        ):
            return {}
        import matplotlib.pyplot as plt

        media = {'trainer/global_step': self.global_step}
        columns = [
            'frame_index',
            'start_seconds',
            'end_seconds',
            'predicted_token_id',
            'predicted_token',
            'predicted_probability',
            'target_token_id',
            'target_token',
            'supervised',
        ]
        for index, diagnostic in enumerate(output.aligned_text_diagnostics):
            figure, rows = plot_aligned_text_head_alignment(diagnostic, self.tokenizer)
            try:
                targets = 'MAS-repeated' if diagnostic['curriculum_active'] else 'right-padded'
                caption = (
                    f"Teacher-forced validation, batch {diagnostic['batch_index']}, "
                    f"turn {diagnostic['turn_index']}; head targets: {targets}."
                )
                media[f'Aligned_Text/Alignment_{index}'] = wandb.Image(figure, caption=caption)
                media[f'Aligned_Text/Tokens_{index}'] = wandb.Table(columns=columns, data=rows)
            finally:
                plt.close(figure)
        return media

    def compute_loss(
        self,
        logits,
        audio_codes,
        audio_codes_lens,
        agent_mask_target=None,
    ):
        """Compute the average cross-entropy loss across audio codebooks.

        This loss is used by both the main Magpie-TTS prediction head and the
        optional local transformer prediction head.

        Args:
            logits: Predicted audio-token logits with shape
                ``(B, T, num_codebooks * num_tokens_per_codebook)``.
            audio_codes: Target audio codes with shape ``(B, C, T)``.
            audio_codes_lens: Valid target lengths with shape ``(B,)``.
            agent_mask_target: Optional frame-level mask with shape ``(B, T)``.
                When provided, loss is computed only at positions where the mask
                is nonzero.

        Returns:
            A tuple containing:

            - The scalar codebook loss averaged over all codebooks.
            - The length-based loss mask with shape ``(B, C, T)``.
        """
        loss_mask = get_mask_from_lengths(audio_codes_lens)
        loss_mask = loss_mask.unsqueeze(1).repeat(1, audio_codes.size(1), 1)

        if agent_mask_target is not None:
            agent_mask_target = agent_mask_target.to(device=audio_codes.device, dtype=loss_mask.dtype)

        total_codebook_loss = None
        for codebook in range(audio_codes.size(1)):
            si = codebook * self.num_all_tokens_per_codebook
            ei = si + self.num_all_tokens_per_codebook
            codebook_logits = logits[:, :, si:ei]
            codebook_targets = audio_codes[:, codebook]
            raw_loss = self.cross_entropy_loss(
                codebook_logits.float().permute(0, 2, 1),
                codebook_targets.long(),
            )  # (B, T')
            effective_mask = loss_mask[:, codebook, :]
            if agent_mask_target is not None:
                effective_mask = effective_mask * agent_mask_target
            codebook_loss = raw_loss * effective_mask
            codebook_loss = codebook_loss.sum() / effective_mask.sum().clamp_min(1)
            total_codebook_loss = codebook_loss if total_codebook_loss is None else total_codebook_loss + codebook_loss

        total_codebook_loss = total_codebook_loss / audio_codes.size(1)
        return total_codebook_loss, loss_mask

    def compute_phoneme_loss(
        self,
        logits,
        phoneme_tokens,
        phoneme_tokens_lens,
        custom_mask=None,
    ):
        """Compute the average cross-entropy loss across stacked phoneme streams.

        Args:
            logits: Predicted phoneme logits with shape
                ``(B, T, phoneme_stacking_factor * phoneme_vocab_size)``.
            phoneme_tokens: Target stacked phoneme tokens with shape ``(B, S, T)``.
            phoneme_tokens_lens: Valid target lengths with shape ``(B,)``.
            custom_mask: Optional frame-level mask with shape ``(B, T)``. When
                provided, loss is computed only at positions where the mask is
                nonzero.

        Returns:
            A tuple containing:

            - The scalar phoneme loss averaged over stacked phoneme streams.
            - The length-based loss mask with shape ``(B, S, T)``.
        """
        loss_mask = get_mask_from_lengths(phoneme_tokens_lens)
        loss_mask = loss_mask.unsqueeze(1).repeat(1, phoneme_tokens.size(1), 1)

        if custom_mask is not None:
            custom_mask = custom_mask.bool()
            target_T = phoneme_tokens.size(2)

            if custom_mask.size(1) < target_T:
                pad = torch.zeros(
                    custom_mask.size(0),
                    target_T - custom_mask.size(1),
                    device=custom_mask.device,
                    dtype=custom_mask.dtype,
                )
                custom_mask = torch.cat([custom_mask, pad], dim=1)
            else:
                custom_mask = custom_mask[:, :target_T]

            custom_mask = custom_mask.to(
                device=phoneme_tokens.device,
                dtype=loss_mask.dtype,
            )

        total_phoneme_loss = None

        for codebook in range(self.phoneme_stacking_factor):
            si = codebook * self.phoneme_vocab_size
            ei = si + self.phoneme_vocab_size

            phoneme_logits = logits[:, :, si:ei]
            phoneme_targets = phoneme_tokens[:, codebook]

            raw_loss = self.cross_entropy_loss(
                phoneme_logits.float().permute(0, 2, 1),
                phoneme_targets.long(),
            )  # (B, T')

            effective_mask = loss_mask[:, codebook, :]

            if custom_mask is not None:
                effective_mask = effective_mask * custom_mask

            phoneme_loss = raw_loss * effective_mask
            phoneme_loss = phoneme_loss.sum() / effective_mask.sum().clamp_min(1)

            total_phoneme_loss = phoneme_loss if total_phoneme_loss is None else total_phoneme_loss + phoneme_loss

        total_phoneme_loss = total_phoneme_loss / self.phoneme_stacking_factor
        return total_phoneme_loss, loss_mask

    def log_val_audio_example(
        self,
        logits,
        target_audio_codes,
        audio_codes_lens_target,
        context_audio_codes=None,
        context_audio_codes_lens=None,
    ):
        wandb_audio_log = {}

        pred_audio_codes = self.logits_to_audio_codes(logits, audio_codes_lens_target)
        pred_audio_codes, _ = remove_eos_token(
            codes=pred_audio_codes,
            codes_len=audio_codes_lens_target,
        )
        pred_audio_codes, pred_audio_codes_lens = self._prepare_codes_for_decode(
            pred_audio_codes, audio_codes_lens_target - 1
        )
        pred_audio, pred_audio_lens, _ = self._codec_helper.codes_to_audio(
            pred_audio_codes,
            pred_audio_codes_lens,
        )
        target_audio_codes, _ = remove_eos_token(
            codes=target_audio_codes,
            codes_len=audio_codes_lens_target,
        )
        target_audio_codes, target_audio_codes_lens = self._prepare_codes_for_decode(
            target_audio_codes, audio_codes_lens_target - 1
        )
        target_audio, target_audio_lens, _ = self._codec_helper.codes_to_audio(
            target_audio_codes,
            target_audio_codes_lens,
        )

        context_audio, context_audio_lens = None, None
        if context_audio_codes is not None and context_audio_codes.shape[2] > 3:
            # > 3 ensures, it is a valid context audio tensor (and not dummy tensor used in text context)
            context_audio_codes, context_audio_codes_lens = remove_special_tokens(
                codes=context_audio_codes,
                codes_len=context_audio_codes_lens,
            )
            context_audio_codes, context_audio_codes_lens = self._prepare_codes_for_decode(
                context_audio_codes, context_audio_codes_lens
            )
            context_audio, context_audio_lens, _ = self._codec_helper.codes_to_audio(
                context_audio_codes,
                context_audio_codes_lens,
            )

        for logger in self.loggers:
            is_wandb = isinstance(logger, WandbLogger)
            is_tb = isinstance(logger, TensorBoardLogger)
            if not is_wandb and not is_tb:
                raise ValueError(
                    f"Invalid logger type for audio logging: {type(logger)}. Only `WandbLogger` and `TensorBoardLogger` are supported."
                )

            for idx in range(min(3, pred_audio.size(0))):
                pred_audio_np = pred_audio[idx].float().detach().cpu().numpy()
                target_audio_np = target_audio[idx].float().detach().cpu().numpy()
                pred_audio_np = pred_audio_np[: pred_audio_lens[idx]]
                target_audio_np = target_audio_np[: target_audio_lens[idx]]
                context_audio_np = None
                if context_audio is not None:
                    context_audio_np = context_audio[idx].float().detach().cpu().numpy()
                    context_audio_np = context_audio_np[: context_audio_lens[idx]]

                if is_wandb:
                    wandb_audio_log[f"Audio/Example_{idx}"] = list()
                    if context_audio_np is not None:
                        wandb_audio_log[f"Audio/Example_{idx}"].append(
                            wandb.Audio(context_audio_np, sample_rate=self.output_sample_rate, caption="context")
                        )
                    wandb_audio_log[f"Audio/Example_{idx}"].append(
                        wandb.Audio(pred_audio_np, sample_rate=self.output_sample_rate, caption="prediction")
                    )
                    wandb_audio_log[f"Audio/Example_{idx}"].append(
                        wandb.Audio(target_audio_np, sample_rate=self.output_sample_rate, caption="target")
                    )

                if is_tb:
                    if context_audio_np is not None:
                        logger.experiment.add_audio(
                            f'Example_{idx}/context',
                            context_audio_np,
                            global_step=self.global_step,
                            sample_rate=self.output_sample_rate,
                        )
                    logger.experiment.add_audio(
                        f'Example_{idx}/prediction',
                        pred_audio_np,
                        global_step=self.global_step,
                        sample_rate=self.output_sample_rate,
                    )
                    logger.experiment.add_audio(
                        f'Example_{idx}/target',
                        target_audio_np,
                        global_step=self.global_step,
                        sample_rate=self.output_sample_rate,
                    )

        return wandb_audio_log

    def prepare_text_channel_embeddings(
        self,
        text: torch.Tensor,
        text_lens: torch.Tensor,
        delay: torch.Tensor,
        dropout_text_input: bool = False,
        is_multiturn: bool = False,
        text_pad_id: int = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Prepare text embeddings as a channel input with delay handling.

        This function embeds text tokens and prepends zero-padding based on the delay
        parameter. The delay represents the number of zero positions to prepend before
        the text embeddings, aligning the text channel with other channels.

        Args:
            text: Input text token IDs (B, L)
            text_lens: Length of text for each batch item (B,)
            delay: Number of zero positions to prepend for each batch item (B,).
                   For text channel, this is typically just context_lens.
            dropout_text_input: If True, zero out all text embeddings for text
                dropout regularization.
            is_multiturn: Whether the input comes from the multi-turn dataset and
                therefore may contain timeline-aligned text padding tokens.
            text_pad_id: Token ID used for timeline padding in multi-turn text.
                Required when ``is_multiturn`` is True.

        Returns:
            Tuple of:
                - text_channel_embedding: Text embeddings with zero-padded delay (B, T_delay + T_text, E)
                - text_channel_lens: Total length of text channel for each batch item (B,)
        """
        batch_size = text.size(0)
        device = text.device

        # Embed text tokens (CAS-only when disable_subword_embedding=True).
        text_embedded = self.embed_text_tokens(text, text_lens=text_lens, is_multiturn=is_multiturn)  # (B, L, E)

        # Handle text dropout - zero out the embeddings
        if dropout_text_input:
            text_embedded = text_embedded * 0.0

        # multiturn dataset returns a special pad text tokens until it matches the audio len, to keep compatible with regular dataset zero-out those values
        if is_multiturn:
            text_embedded[text == text_pad_id] = 0.0

        # Create zero tensor for delay padding
        max_delay = delay.max().item()
        zero_delay_tensor = torch.zeros(batch_size, max_delay, self.cfg.embedding_dim, device=device)

        # Join delay zeros with text embeddings
        text_channel_embedding, text_channel_lens = self.join_embeddings_temporally(
            embeddings=[zero_delay_tensor, text_embedded],
            lengths=[delay, text_lens],
        )

        return text_channel_embedding, text_channel_lens

    def prepare_phoneme_channel_embeddings(
        self,
        phoneme_tokens: torch.Tensor,
        phoneme_tokens_lens: torch.Tensor,
        delay: torch.Tensor,
        apply_corruption: bool = False,
        dropout_complete_phoneme_channel: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[str]]:
        """
        Prepare phoneme embeddings as a channel input with delay handling.

        This function stacks phoneme tokens (if configured), embeds them, and prepends
        zero-padding based on the delay parameter. The delay represents the number of
        zero positions to prepend before the phoneme embeddings.

        Args:
            phoneme_tokens: Phoneme token IDs (B, L)
            phoneme_tokens_lens: Length of phoneme tokens for each batch item (B,)
            delay: Number of zero positions to prepend for each batch item (B,).
                   This is typically context_lens + phoneme_delay.
            apply_corruption: If True, apply phoneme-token corruption before embedding.
            dropout_complete_phoneme_channel: If True, zero-out the whole phoneme channel embedding.

        Returns:
            Tuple of:
                - phoneme_channel_embedding: Phoneme embeddings with zero-padded delay (B, T_delay + T_phoneme, E)
                - phoneme_channel_lens: Total length of phoneme channel for each batch item (B,)
                - phoneme_tokens_stacked: Stacked phoneme tokens (B, S, T')
                - phoneme_tokens_lens_stacked: Length of stacked phoneme tokens (B,)
                - phoneme_tokens_stacked_clean: Clean stacked phoneme tokens before corruption (B, S, T')
                - corruption_mode: None, "unk", or "repeat_skip"
        """
        batch_size = phoneme_tokens.size(0)
        device = phoneme_tokens.device

        # Stack phoneme tokens
        phoneme_tokens_expanded = phoneme_tokens.unsqueeze(1)  # (B, 1, L)
        phoneme_tokens_stacked, phoneme_tokens_lens_stacked = self.stack_codes(
            phoneme_tokens_expanded,
            phoneme_tokens_lens,
            self.phoneme_tokenizer.bos_token_id,
            self.phoneme_tokenizer.eos_token_id,
            self.phoneme_stacking_factor,
            1,
        )
        phoneme_tokens_stacked_clean = phoneme_tokens_stacked.clone()

        phoneme_corruption_mode = None
        if apply_corruption:
            phoneme_tokens_stacked, phoneme_corruption_mode = self.corrupt_stacked_phoneme_tokens(
                phoneme_tokens_stacked=phoneme_tokens_stacked,
                phoneme_tokens_lens_stacked=phoneme_tokens_lens_stacked,
            )

        # Embed phoneme tokens
        phoneme_embedded = self.embed_phoneme_tokens(phoneme_tokens_stacked)  # (B, T', E)

        # Apply mask to zero out padding
        if self.cfg.get("use_multiturn_dataset", False):
            phoneme_pad_id = getattr(self.phoneme_tokenizer, "pad", -1)
            phoneme_mask = phoneme_tokens_stacked[:, 0, :] != phoneme_pad_id  # Check the first layer of the stack
            # Apply mask to zero out padding
            phoneme_embedded = phoneme_embedded * phoneme_mask.unsqueeze(2)  # (B, T', E)
        else:
            phoneme_mask = get_mask_from_lengths(phoneme_tokens_lens_stacked)
            phoneme_embedded = phoneme_embedded * phoneme_mask.unsqueeze(2)  # (B, T', E)

        # Handle phoneme dropout - zero out the embeddings
        if dropout_complete_phoneme_channel:
            phoneme_embedded = phoneme_embedded * 0.0

        # Create zero tensor for delay padding
        max_delay = delay.max().item()
        zero_delay_tensor = torch.zeros(batch_size, max_delay, self.cfg.embedding_dim, device=device)

        # Join delay zeros with phoneme embeddings
        phoneme_channel_embedding, phoneme_channel_lens = self.join_embeddings_temporally(
            embeddings=[zero_delay_tensor, phoneme_embedded],
            lengths=[delay, phoneme_tokens_lens_stacked],
        )

        return (
            phoneme_channel_embedding,
            phoneme_channel_lens,
            phoneme_tokens_stacked,
            phoneme_tokens_lens_stacked,
            phoneme_tokens_stacked_clean,
            phoneme_corruption_mode,
        )

    def corrupt_stacked_phoneme_tokens(
        self,
        phoneme_tokens_stacked: torch.Tensor,
        phoneme_tokens_lens_stacked: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[str]]:
        """
        Corrupt stacked phoneme tokens for robustness to phoneme prediction errors.

        Two corruption modes are supported:
        1. UNK replacement at selected timesteps (all stacked channels replaced).
        2. Repeat/skip corruption via a shared index remapping over the valid prefix.
        """
        if self.phoneme_tokenizer is None:
            return phoneme_tokens_stacked, None
        if self.phoneme_corruption_batch_prob <= 0.0:
            return phoneme_tokens_stacked, None
        if self.phoneme_corruption_timestep_ratio <= 0.0:
            return phoneme_tokens_stacked, None
        if torch.rand(1).item() >= self.phoneme_corruption_batch_prob:
            return phoneme_tokens_stacked, None

        min_len = int(phoneme_tokens_lens_stacked.min().item())
        # Need room for BOS and EOS plus at least one interior timestep.
        if min_len <= 2:
            return phoneme_tokens_stacked, None

        # Corrupt only interior steps, keeping BOS/EOS untouched.
        valid_start = 1
        valid_end = min_len - 1  # exclusive
        num_valid_steps = max(0, valid_end - valid_start)
        if num_valid_steps == 0:
            return phoneme_tokens_stacked, None

        num_corrupt_steps = int(round(num_valid_steps * self.phoneme_corruption_timestep_ratio))
        num_corrupt_steps = max(1, min(num_valid_steps, num_corrupt_steps))

        corrupted = phoneme_tokens_stacked.clone()
        mode = 'unk' if torch.rand(1).item() < self.phoneme_corruption_unk_mode_prob else 'repeat_skip'

        candidate_steps = torch.arange(valid_start, valid_end, device=phoneme_tokens_stacked.device)
        corrupt_steps = candidate_steps[torch.randperm(num_valid_steps, device=phoneme_tokens_stacked.device)][
            :num_corrupt_steps
        ]

        if mode == 'unk':
            if not hasattr(self.phoneme_tokenizer, 'unk_token_id'):
                raise ValueError("Phoneme tokenizer is missing `unk_token_id` required for UNK corruption.")
            corrupted[:, :, corrupt_steps] = self.phoneme_tokenizer.unk_token_id
            return corrupted, mode

        # Repeat/skip corruption with a shared remap over [0, min_len).
        # This keeps batched execution efficient and applies the same corrupted timeline across the batch.
        step_delta = torch.ones(min_len, device=phoneme_tokens_stacked.device, dtype=torch.long)
        op_is_repeat = torch.rand(corrupt_steps.numel(), device=phoneme_tokens_stacked.device) < 0.5
        step_delta[corrupt_steps] = torch.where(
            op_is_repeat, torch.zeros_like(corrupt_steps), torch.full_like(corrupt_steps, 2)
        )
        source_index = torch.cumsum(step_delta, dim=0) - step_delta[0]
        source_index = torch.clamp(source_index, min=0, max=min_len - 1)
        source_index[0] = 0
        source_index[-1] = min_len - 1

        corrupted_prefix = phoneme_tokens_stacked[:, :, :min_len].index_select(dim=2, index=source_index)
        corrupted[:, :, :min_len] = corrupted_prefix
        return corrupted, mode

    def prepare_audio_channel_embeddings(
        self,
        audio_codes: torch.Tensor,
        audio_codes_lens: torch.Tensor,
        delay: torch.Tensor,
        speech_eos_mask: Optional[torch.Tensor] = None,
        agent_mask: Optional[torch.Tensor] = None,
        dropout_audio_conditioning: bool = False,
        audio_codes_are_stacked: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Prepare the delayed autoregressive audio channel and its targets.

        The method optionally converts codec tokens, adds special tokens, stacks
        frames, injects speech-EOS markers, creates shifted input/target sequences,
        applies user/agent masking, embeds the input sequence, and prepends the
        requested per-sample delay.

        Args:
            audio_codes: Raw audio codes without special tokens, with shape
                ``(B, C, T)``.
            audio_codes_lens: Valid audio-code lengths with shape ``(B,)``.
            delay: Number of zero embedding positions to prepend per sample, with
                shape ``(B,)``. In full-text mode this is typically
                ``context_lens + text_lens + speech_delay``; in streaming mode it
                is typically ``context_lens + speech_delay``.
            speech_eos_mask: Optional frame-level mask indicating positions after
                which an audio EOS token should be injected.
            agent_mask: Optional frame-level mask identifying agent speech. It is
                aligned to the autoregressive target timeline and may be used both
                for loss masking and for replacing user regions with dedicated
                user-speech tokens.
            dropout_audio_conditioning: Whether dropout should be applied to input audio embeddings.
                Should only be done during training when text is not masked for CFG.
            audio_codes_are_stacked: Whether codes already contain the sampled, stacked policy actions,
                including their terminal frame. Only a BOS input is added in this case.

        Returns:
            A tuple containing:

            - Delayed audio-channel embeddings with shape ``(B, T_channel, E)``.
            - Per-sample audio-channel lengths with shape ``(B,)``.
            - Shifted target audio codes with shape ``(B, C, T_target)``.
            - Per-sample target lengths with shape ``(B,)``.
            - An optional aligned agent-loss mask with shape ``(B, T_target)``.
        """
        batch_size = audio_codes.size(0)
        device = audio_codes.device

        if audio_codes_are_stacked:
            bos = torch.full_like(audio_codes[:, :, :1], self.audio_bos_id)
            audio_codes = torch.cat([bos, audio_codes], dim=2)
            audio_codes_lens = audio_codes_lens + 1
        else:
            # Apply codec conversion if configured.
            if self._codec_converter is not None:
                with fp32_precision():
                    audio_codes = self._codec_converter.convert_original_to_new(
                        audio_tokens=audio_codes, audio_lens=audio_codes_lens
                    ).long()

            audio_codes, audio_codes_lens = add_special_tokens(
                codes=audio_codes,
                codes_len=audio_codes_lens,
                bos_id=self.audio_bos_id,
                eos_id=self.audio_eos_id,
                num_eos_tokens=1 if speech_eos_mask is None else 0,
            )
            audio_codes, audio_codes_lens = self.stack_codes(
                audio_codes,
                audio_codes_lens,
                self.audio_bos_id,
                self.audio_eos_id,
                self.frame_stacking_factor,
                self.num_audio_codebooks,
            )

        if speech_eos_mask is not None:
            audio_codes_before_speech_eos = audio_codes.clone()
            # Shift +1 for BOS alignment and +1 more so EOS is injected after the marked frame.
            B_mask, T_mask = speech_eos_mask.shape
            shifted_mask = torch.zeros((B_mask, T_mask + 2), dtype=torch.bool, device=device)
            shifted_mask[:, 2:] = speech_eos_mask

            # 2. Find the minimum overlapping time dimension
            t_mask = shifted_mask.size(1)
            t_audio = audio_codes.size(2)
            min_t = min(t_mask, t_audio)

            # 3. Slice both to the valid overlap and broadcast the C dimension
            valid_mask = shifted_mask[:, :min_t]
            expanded_mask = valid_mask.unsqueeze(1).expand(-1, audio_codes.size(1), -1)

            # Inject the EOS token only into the overlapping region
            audio_codes[:, :, :min_t][expanded_mask] = self.audio_eos_id

        # Prepare input and target for autoregressive training
        # Input: all tokens except the last (teacher forcing)
        # Target: all tokens except the first (shifted by one)
        audio_codes_lens_target = audio_codes_lens - 1
        audio_codes_target = audio_codes[:, :, 1:]  # (B, C, T'-1)
        audio_codes_input = audio_codes[:, :, :-1]  # (B, C, T'-1)

        # Drop some EOS frames from audio input so the model learns recovery when inference misses EOS.
        # sample_prob keeps some samples untouched, so the model still learns the normal EOS-input behavior.
        if speech_eos_mask is not None and self.training:
            drop_eos_sample_prob = float(self.cfg.get("drop_eos_from_audio_input_sample_prob", 0.0))
            drop_eos_frame_prob = float(self.cfg.get("drop_eos_from_audio_input_frame_prob", 0.5))

            if drop_eos_sample_prob > 0.0 and drop_eos_frame_prob > 0.0:
                eos_frame_mask = (audio_codes_input == self.audio_eos_id).any(dim=1)  # [B, T]

                sample_drop_mask = torch.rand(batch_size, device=device) < drop_eos_sample_prob  # [B]

                frame_drop_mask = (
                    eos_frame_mask
                    & sample_drop_mask.unsqueeze(1)
                    & (torch.rand_like(eos_frame_mask.float()) < drop_eos_frame_prob)
                )  # [B, T]

                audio_codes_input_backup = audio_codes_before_speech_eos[:, :, :-1]

                audio_codes_input = torch.where(
                    frame_drop_mask.unsqueeze(1),
                    audio_codes_input_backup,
                    audio_codes_input,
                )

        # deal with agent mask
        loss_agent_mask = None
        if agent_mask is not None:
            target_T = audio_codes_target.size(2)

            # Align dataloader agent_mask to audio_codes_target time.
            if agent_mask.size(1) < target_T:
                pad = torch.zeros(
                    agent_mask.size(0),
                    target_T - agent_mask.size(1),
                    device=agent_mask.device,
                    dtype=torch.bool,
                )
                agent_mask = torch.cat([agent_mask.bool(), pad], dim=1)
            else:
                agent_mask = agent_mask[:, :target_T].bool()

            agent_mask = agent_mask.to(audio_codes_target.device)

            valid = get_mask_from_lengths(audio_codes_lens_target).bool().to(audio_codes_target.device)
            agent_mask = agent_mask & valid

            # Keep EOS and the frame before EOS supervised.
            eos_any = (audio_codes_target == self.audio_eos_id).any(dim=1) & valid

            eos_prev1 = torch.zeros_like(eos_any)
            eos_prev1[:, :-1] = eos_any[:, 1:]

            agent_mask = agent_mask | eos_prev1 | eos_any
            target_agent_mask = agent_mask & valid
            loss_agent_mask = target_agent_mask

            # Replace user/non-agent regions with a learned token.
            # Important: audio_codes_input predicts audio_codes_target, so input mask must be shifted.
            if self.cfg.get("use_user_speaking_token", False):
                target_non_agent = (~target_agent_mask) & valid

                # audio_codes_input[:, :, t] is the previous token used to predict target t.
                input_agent_mask = torch.zeros_like(target_agent_mask)
                input_agent_mask[:, 1:] = target_agent_mask[:, :-1]
                input_agent_mask[:, 0] = True  # Keep first/BOS input untouched.

                input_valid = torch.zeros_like(valid)
                input_valid[:, 1:] = valid[:, :-1]
                input_valid[:, 0] = valid[:, 0]

                input_non_agent = (~input_agent_mask) & input_valid

                user_tok_input = torch.full_like(audio_codes_input, self.audio_user_speaking_id)
                audio_codes_input = torch.where(
                    input_non_agent.unsqueeze(1),
                    user_tok_input,
                    audio_codes_input,
                )

                user_tok_target = torch.full_like(audio_codes_target, self.audio_user_speaking_id)
                audio_codes_target = torch.where(
                    target_non_agent.unsqueeze(1),
                    user_tok_target,
                    audio_codes_target,
                )

            # Put audio_user_speaking_end_id in the input slot that predicts the first agent frame
            # after a non-agent region.
            if self.cfg.get("use_user_speaking_end_token", False):
                user_to_agent = torch.zeros_like(target_agent_mask)

                user_to_agent[:, 1:] = (
                    target_agent_mask[:, 1:] & (~target_agent_mask[:, :-1]) & valid[:, 1:] & valid[:, :-1]
                )

                end_tok_input = torch.full_like(audio_codes_input, self.audio_user_speaking_end_id)

                audio_codes_input = torch.where(
                    user_to_agent.unsqueeze(1),
                    end_tok_input,
                    audio_codes_input,
                )

        # Embed audio tokens
        audio_embedded = self.embed_audio_tokens(audio_codes_input)  # (B, T'-1, E)

        if dropout_audio_conditioning:
            # Delay slots carry no audio history and special tokens are always provided at inference.
            # Mask only valid frames whose every channel is a codec token.
            maskable = (audio_codes_input < self.codebook_size).all(dim=1)
            audio_embedded = self.feature_masking(
                inputs=audio_embedded,
                input_len=audio_codes_lens_target,
                maskable=maskable,
            )

        # Create zero tensor for delay padding
        max_delay = delay.max().item()
        zero_delay_tensor = torch.zeros(batch_size, max_delay, self.cfg.embedding_dim, device=device)

        # Join delay zeros with audio embeddings
        audio_channel_embedding, audio_channel_lens = self.join_embeddings_temporally(
            embeddings=[zero_delay_tensor, audio_embedded],
            lengths=[delay, audio_codes_lens_target],
        )

        return (
            audio_channel_embedding,
            audio_channel_lens,
            audio_codes_target,
            audio_codes_lens_target,
            loss_agent_mask,
        )

    def slice_sequence_embeddings(self, sequence_embeddings, context_lens, target_lens):
        """
        Slices sequence embeddings to get the predicted embeddings for the target sequence.
        Args:
            sequence_embeddings: (B, T, E)
            context_lens: (B,) - start index of target per batch
            target_lens: (B,) - length of target per batch

        Returns: (B, T_max, E) tensor where T_max = max(target_lens)
        """
        B, T, E = sequence_embeddings.shape
        device = sequence_embeddings.device

        # Compute max target length in batch for padding
        max_len = target_lens.max().item()

        # Build index tensor for each batch element
        # Shape: (B, max_len)
        range_indices = torch.arange(max_len, device=device).unsqueeze(0).expand(B, -1)
        gather_indices = context_lens.unsqueeze(1) + range_indices  # (B, max_len)
        gather_indices = torch.clamp(gather_indices, max=sequence_embeddings.size(1) - 1)

        # Expand to shape (B, max_len, E) for gather
        gather_indices_exp = gather_indices.unsqueeze(2).expand(-1, -1, E)
        sliced = torch.gather(sequence_embeddings, dim=1, index=gather_indices_exp)
        return sliced

    def _acoustic_codes_predictor_targets(
        self,
        num_positions: int,
        audio_codes_target: torch.Tensor,
        audio_codes_lens_target: torch.Tensor,
        audio_delay: torch.Tensor,
        loss_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Place acoustic-code targets and an optional loss mask on the backbone timeline."""
        targets = audio_codes_target.transpose(1, 2).long()
        batch_size, num_frames, num_codes = targets.shape
        if num_codes != self.acoustic_codes_predictor.num_audio_codebooks:
            raise ValueError(
                f"Target has {num_codes} codes, expected {self.acoustic_codes_predictor.num_audio_codebooks}"
            )

        codes = torch.full(
            (batch_size, num_positions, num_codes),
            self.acoustic_codes_predictor.mask_token_id,
            dtype=torch.long,
            device=targets.device,
        )
        offsets = torch.arange(num_frames, device=targets.device).unsqueeze(0)
        positions = audio_delay.unsqueeze(1) + offsets
        valid = (offsets < audio_codes_lens_target.unsqueeze(1)) & (positions < num_positions)
        rows = torch.arange(batch_size, device=targets.device).unsqueeze(1).expand_as(valid)
        codes[rows[valid], positions[valid]] = targets[valid]

        aligned_loss_mask = None
        if loss_mask is not None:
            expected_shape = (batch_size, num_frames)
            if loss_mask.shape != expected_shape:
                raise ValueError(f"Loss mask has shape {tuple(loss_mask.shape)}, expected {expected_shape}")
            aligned_loss_mask = torch.zeros((batch_size, num_positions), dtype=torch.bool, device=targets.device)
            loss_mask = loss_mask.to(device=targets.device, dtype=torch.bool)
            aligned_loss_mask[rows[valid], positions[valid]] = loss_mask[valid]

        return codes, aligned_loss_mask

    def process_batch(
        self,
        text: torch.Tensor,
        text_lens: torch.Tensor,
        context_text_tokens: torch.Tensor,
        context_text_tokens_lens: torch.Tensor,
        audio_codes: torch.Tensor,
        audio_codes_lens: torch.Tensor,
        context_audio_codes: torch.Tensor,
        context_audio_codes_lens: torch.Tensor,
        phoneme_tokens: Optional[torch.Tensor] = None,
        phoneme_tokens_lens: Optional[torch.Tensor] = None,
        phoneme_turn_dropout: Optional[torch.Tensor] = None,
        mode: str = "train",
        training_mode: Optional[TrainingMode] = None,
        task: Optional[List[str]] = None,
        agent_mask: Optional[torch.Tensor] = None,
        user_audio_embedded: Optional[torch.Tensor] = None,
        return_policy_logits: bool = False,
        audio_codes_are_stacked: bool = False,
        return_aligned_text_diagnostics: bool = False,
        timestamp_batch: Optional[dict] = None,
        return_timestamp_diagnostics: bool = False,
        return_ctc_timestamp_diagnostics: bool = False,
        return_attention_readout_diagnostics: bool = False,
        acoustic_loss_mask: Optional[torch.Tensor] = None,
    ) -> ProcessBatchOutput:
        """
        Simplified batch processing using channel-based embedding architecture.

        This function provides a cleaner implementation of process_batch where:
        1. Context is prepared separately from the current target text
        2. Text, phoneme, and audio are each treated as channels with delay-based alignment
        3. Channels are summed element-wise and joined temporally with context

        The delay handling ensures proper temporal alignment:
        - Text channel delay: context_lens (no additional delay)
        - Phoneme channel delay: context_lens + phoneme_delay
        - Audio channel delay: context_lens + text_lens + speech_delay (full mode)
                              or context_lens + speech_delay (streaming mode)

        Args:
            text: Input text token IDs (B, L)
            text_lens: Length of text for each batch item (B,)
            context_text_tokens: Context text token IDs for conditioning (B, L_ctx)
            context_text_tokens_lens: Length of context text (B,)
            audio_codes: Audio codes (B, C, T) - raw codes without special tokens
            audio_codes_lens: Length of audio codes (B,)
            context_audio_codes: Pre-computed context audio codes (B, C, T')
            context_audio_codes_lens: Length of context audio codes (B,)
            phoneme_tokens: Optional phoneme token IDs with shape
                ``(B, L_phoneme)``.
            phoneme_tokens_lens: Optional phoneme-token lengths with shape ``(B,)``.
            phoneme_turn_dropout: Optional per-turn indicator used to suppress the
                phoneme loss when phoneme conditioning was dropped by the dataset.
            mode: Execution mode, either ``"train"`` or ``"val"``.
            training_mode: Optional explicit :class:`TrainingMode`. When omitted,
                one of the configured modes is selected automatically.
            task: Optional task names for multi-turn training. Interruption tasks
                preserve the interruption token in the text channel.
            agent_mask: Optional frame-level mask identifying agent speech.
            user_audio_embedded: Optional timeline-aligned user-audio conditioning
                embeddings with shape ``(B, T, E)``.
            return_policy_logits: Return teacher-forced acoustic predictor logits for online policy training.
                Policy scoring disables training corruption and acoustic alignment supervision.
            audio_codes_are_stacked: Input audio codes are exact stacked rollout actions, including EOS.
            return_aligned_text_diagnostics: Collect bounded, detached BPE-head validation examples.
            timestamp_batch: Original batch containing GT waveforms and reference texts for the frozen teacher.
            acoustic_loss_mask: Optional per-sample acoustic-supervision flags for the independent EOS head.
            return_timestamp_diagnostics: Collect up to three detached validation word-boundary examples.
            return_ctc_timestamp_diagnostics: Collect up to three teacher/student CTC emission comparisons.
            return_attention_readout_diagnostics: Collect bounded ASR/readout validation comparisons.

        Returns:
            ProcessBatchOutput: Contains loss values and model predictions
        """
        # Preserve acoustic-end markers before the normal text-channel cleanup.
        use_alignment = (
            self.use_attention_alignment or getattr(self, 'use_aligned_text_head', False)
        ) and not return_policy_logits
        alignment_text = text.clone() if use_alignment else None
        timestamp_targets = timestamp_mask = timestamp_metrics = timestamp_terminals = None
        use_timestamp_head = getattr(self, 'use_timestamp_head', False) and not return_policy_logits
        use_ctc_timestamp_head = getattr(self, 'use_ctc_timestamp_head', False) and not return_policy_logits
        use_tts_ctc_head = getattr(self, 'use_tts_ctc_head', False) and not return_policy_logits
        use_word_start_attention = getattr(self, 'use_asr_word_start_attention', False) and not return_policy_logits
        use_readout = getattr(self, 'use_attention_readout', False) and not return_policy_logits
        use_word_intervals = use_tts_ctc_head and getattr(self, 'use_tts_ctc_word_intervals', False)
        word_targets = [] if (use_word_intervals or use_word_start_attention or use_readout) else None
        word_interval_metrics = None
        tts_ctc_targets = None
        if use_tts_ctc_head or use_word_start_attention or use_readout:
            native_frames = (audio_codes.size(-1) + self.frame_stacking_factor - 1) // self.frame_stacking_factor + 1
            tts_ctc_targets = self._prepare_tts_ctc_targets(
                timestamp_batch,
                text,
                text_lens,
                audio_codes_lens,
                native_frames,
                **({'include_key_positions': True} if use_word_start_attention or use_readout else {}),
            )
        ctc_timestamp_targets = [] if use_ctc_timestamp_head else None
        ctc_timestamp_diagnostics = [] if use_ctc_timestamp_head and return_ctc_timestamp_diagnostics else None
        timestamp_diagnostics = [] if use_timestamp_head and return_timestamp_diagnostics else None
        if (
            use_timestamp_head
            or use_ctc_timestamp_head
            or use_word_intervals
            or use_word_start_attention
            or use_readout
        ):
            num_frames = (audio_codes.size(-1) + self.frame_stacking_factor - 1) // self.frame_stacking_factor + 1
            timestamp_targets, timestamp_mask, timestamp_metrics, timestamp_terminals = (
                self._prepare_timestamp_targets(
                    timestamp_batch,
                    text,
                    audio_codes_lens,
                    num_frames,
                    diagnostics=timestamp_diagnostics,
                    ctc_targets=ctc_timestamp_targets,
                    **({'word_targets': word_targets} if word_targets is not None else {}),
                )
            )
        if use_word_intervals:
            word_interval_metrics = self._attach_tts_ctc_word_intervals(tts_ctc_targets, word_targets)

        # Select training mode
        selected_training_mode = training_mode
        if selected_training_mode is None:
            if mode == 'train':
                selected_training_mode = random.choice(self.training_modes)
            else:
                selected_training_mode = self.training_modes[0]

        current_text_input_mode = selected_training_mode.text_input_mode
        current_streaming_speech_delay = selected_training_mode.streaming_speech_delay
        current_streaming_phonemes_delay = selected_training_mode.streaming_phonemes_delay

        # Determine dropout flags
        dropout_text_input = (
            random.random() < self.dropout_text_input_prob if mode == 'train' and not return_policy_logits else False
        )

        # Determine CFG unconditional dropout
        dropout_conditional_input = False
        if mode == 'train' and not return_policy_logits and self.cfg_unconditional_prob > 0.0:
            if torch.rand(1).item() < self.cfg_unconditional_prob:
                dropout_conditional_input = True

        # 1. Prepare context tensors (without text)
        context_embedding, context_lens, context_audio_codes_processed, context_audio_codes_lens_processed = (
            self.prepare_context_tensors(
                context_text_tokens=context_text_tokens,
                context_text_tokens_lens=context_text_tokens_lens,
                context_audio_codes=context_audio_codes,
                context_audio_codes_lens=context_audio_codes_lens,
                training_mode=selected_training_mode,
                dropout_conditional_input=dropout_conditional_input,
            )
        )

        readout_text_context = (
            self._readout_text_context(context_embedding, context_lens, context_text_tokens_lens)
            if use_readout and self.attention_readout_config.get('use_context_conditioning', False)
            else None
        )

        # 2. Compute delays for each channel based on mode
        # Text channel delay: always context_lens
        text_delay = context_lens.clone()

        # Phoneme channel delay: context_lens + phoneme_delay (both modes)
        phoneme_delay = context_lens + current_streaming_phonemes_delay

        # Audio channel delay depends on mode
        if current_text_input_mode == 'full':
            # Full mode: context_lens + text_lens + speech_delay
            audio_delay = context_lens + text_lens + current_streaming_speech_delay
        else:
            # Streaming mode: context_lens + speech_delay
            audio_delay = context_lens + current_streaming_speech_delay

        speech_eos_mask = None
        if self.cfg.get("use_multiturn_dataset", False):
            speech_eos_mask = text == self.interruption_token_id  # (B, T)
            # remove the interruption token for all task, expect for interruption
            if not task or "interruption" not in str(task[0]):
                text[speech_eos_mask] = self.tokenizer.pad  # Clean up the text channel
            # else: # ToDo: move self.interruption_token_id forward by  audio_delay so that soon it saw the interruption token it is forced to stop instead of await audio_delay tokens

        # 3. Prepare text channel embeddings
        text_channel_embedding, text_channel_lens = self.prepare_text_channel_embeddings(
            text=text,
            text_lens=text_lens,
            delay=text_delay,
            dropout_text_input=dropout_text_input or dropout_conditional_input,
            is_multiturn=self.cfg.get("use_multiturn_dataset", False),
            text_pad_id=self.pad_id,
        )

        # 4. Prepare phoneme channel embeddings (if phoneme tokenizer is configured)
        phoneme_channel_embedding = None
        phoneme_tokens_stacked = None
        phoneme_tokens_lens_stacked = None
        phoneme_tokens_stacked_clean = None
        phoneme_corruption_mode = None
        dropout_complete_phoneme_channel = False
        if self.phoneme_tokenizer is not None and phoneme_tokens is not None:
            # Corrupt phonemes only when text input is not dropped.
            apply_phoneme_corruption = (
                mode == 'train'
                and not return_policy_logits
                and (not dropout_text_input)
                and (not dropout_conditional_input)
                and self.phoneme_corruption_type == 'repeat_skip_unk'
            )
            dropout_complete_phoneme_channel = (
                mode == 'train'
                and not return_policy_logits
                and (
                    dropout_conditional_input
                    or (
                        self.phoneme_corruption_type == 'complete_channel'
                        and torch.rand(1).item() < self.phoneme_corruption_batch_prob
                    )
                )
            )
            (
                phoneme_channel_embedding,
                phoneme_channel_lens,
                phoneme_tokens_stacked,
                phoneme_tokens_lens_stacked,
                phoneme_tokens_stacked_clean,
                phoneme_corruption_mode,
            ) = self.prepare_phoneme_channel_embeddings(
                phoneme_tokens=phoneme_tokens,
                phoneme_tokens_lens=phoneme_tokens_lens,
                delay=phoneme_delay,
                apply_corruption=apply_phoneme_corruption,
                dropout_complete_phoneme_channel=dropout_complete_phoneme_channel,
            )

        # 5. Prepare audio channel embeddings
        dropout_audio_conditioning = (
            self.feature_masking is not None and not dropout_conditional_input and not return_policy_logits
        )
        (
            audio_channel_embedding,
            audio_channel_lens,
            audio_codes_target,
            audio_codes_lens_target,
            agent_mask,
        ) = self.prepare_audio_channel_embeddings(
            audio_codes=audio_codes,
            audio_codes_lens=audio_codes_lens,
            delay=audio_delay,
            speech_eos_mask=speech_eos_mask,
            agent_mask=agent_mask,
            dropout_audio_conditioning=dropout_audio_conditioning,
            audio_codes_are_stacked=audio_codes_are_stacked,
        )

        # 6. Sum the channel embeddings element-wise
        # First, align all channels to the same length (max of all channel lengths)
        max_channel_len = max(
            text_channel_embedding.size(1),
            audio_channel_embedding.size(1),
            phoneme_channel_embedding.size(1) if phoneme_channel_embedding is not None else 0,
        )

        # Pad text channel if needed
        if text_channel_embedding.size(1) < max_channel_len:
            padding = torch.zeros(
                text_channel_embedding.size(0),
                max_channel_len - text_channel_embedding.size(1),
                text_channel_embedding.size(2),
                device=text_channel_embedding.device,
            )
            text_channel_embedding = torch.cat([text_channel_embedding, padding], dim=1)

        # Pad audio channel if needed
        if audio_channel_embedding.size(1) < max_channel_len:
            padding = torch.zeros(
                audio_channel_embedding.size(0),
                max_channel_len - audio_channel_embedding.size(1),
                audio_channel_embedding.size(2),
                device=audio_channel_embedding.device,
            )
            audio_channel_embedding = torch.cat([audio_channel_embedding, padding], dim=1)

        # Sum channels
        combined_channel_embedding = text_channel_embedding + audio_channel_embedding

        # Add phoneme channel if available
        if phoneme_channel_embedding is not None:
            if phoneme_channel_embedding.size(1) < max_channel_len:
                padding = torch.zeros(
                    phoneme_channel_embedding.size(0),
                    max_channel_len - phoneme_channel_embedding.size(1),
                    phoneme_channel_embedding.size(2),
                    device=phoneme_channel_embedding.device,
                )
                phoneme_channel_embedding = torch.cat([phoneme_channel_embedding, padding], dim=1)
            combined_channel_embedding = combined_channel_embedding + phoneme_channel_embedding

        if user_audio_embedded is not None and not dropout_conditional_input:
            bos_user_pad = torch.zeros(
                user_audio_embedded.size(0),
                1,
                user_audio_embedded.size(2),
                device=user_audio_embedded.device,
                dtype=user_audio_embedded.dtype,
            )
            user_audio_embedded = torch.cat([bos_user_pad, user_audio_embedded], dim=1)

            # Align user conditioning to audio_codes_target timeline,
            # same as agent_mask from prepare_audio_channel_embeddings().
            target_T = audio_codes_target.size(2)

            if user_audio_embedded.size(1) < target_T:
                pad_len = target_T - user_audio_embedded.size(1)
                user_audio_embedded = torch.cat(
                    [
                        user_audio_embedded,
                        torch.zeros(
                            user_audio_embedded.size(0),
                            pad_len,
                            user_audio_embedded.size(2),
                            device=user_audio_embedded.device,
                            dtype=user_audio_embedded.dtype,
                        ),
                    ],
                    dim=1,
                )
            else:
                user_audio_embedded = user_audio_embedded[:, :target_T]

            batch_size = user_audio_embedded.size(0)
            device = user_audio_embedded.device

            max_delay = audio_delay.max().item()
            zero_delay_tensor = torch.zeros(
                batch_size,
                max_delay,
                self.cfg.embedding_dim,
                device=device,
                dtype=user_audio_embedded.dtype,
            )

            user_audio_lens = audio_codes_lens_target.to(audio_delay.device)

            user_audio_channel_embedding, _ = self.join_embeddings_temporally(
                embeddings=[zero_delay_tensor, user_audio_embedded],
                lengths=[audio_delay, user_audio_lens],
            )

            if user_audio_channel_embedding.size(1) < max_channel_len:
                pad_len = max_channel_len - user_audio_channel_embedding.size(1)
                user_audio_channel_embedding = torch.cat(
                    [
                        user_audio_channel_embedding,
                        torch.zeros(
                            batch_size,
                            pad_len,
                            user_audio_channel_embedding.size(2),
                            device=user_audio_channel_embedding.device,
                            dtype=user_audio_channel_embedding.dtype,
                        ),
                    ],
                    dim=1,
                )
            else:
                user_audio_channel_embedding = user_audio_channel_embedding[:, :max_channel_len]

            combined_channel_embedding = combined_channel_embedding + user_audio_channel_embedding

        # 7. Join context with combined channel embeddings
        # The combined_channel_lens is the max of all channel lens for each batch item
        combined_channel_lens = (
            torch.stack(
                [
                    text_channel_lens,
                    audio_channel_lens,
                    phoneme_channel_lens if phoneme_channel_embedding is not None else audio_channel_lens,
                ],
                dim=0,
            )
            .max(dim=0)
            .values
        )

        # Right pad context embedding
        context_padding = torch.zeros(
            context_embedding.size(0),
            combined_channel_embedding.size(1) - context_embedding.size(1),
            context_embedding.size(2),
            device=context_embedding.device,
        )
        context_embedding_padded = torch.cat([context_embedding, context_padding], dim=1)

        full_embedding = context_embedding_padded + combined_channel_embedding

        # Both auxiliary objectives share the same conditioning BPEs and MAS path.
        alignment = None
        if use_alignment:
            alignment = prepare_attention_alignment_training(
                self,
                audio_codes,
                audio_codes_lens,
                audio_codes_target,
                alignment_text,
                text_lens,
                context_lens,
                audio_delay,
                reference_codes=context_audio_codes,
                reference_lens=context_audio_codes_lens,
                dropout_conditioning=dropout_text_input or dropout_conditional_input,
            )

        word_start_guidance = word_start_metrics = None
        if use_word_start_attention:
            word_start_guidance, word_start_metrics = self._prepare_asr_word_start_attention(
                tts_ctc_targets,
                word_targets,
                context_lens,
                audio_delay,
                audio_codes_target,
                audio_codes_lens_target,
                agent_mask,
                dropout_conditioning=dropout_text_input or dropout_conditional_input,
            )

        # 8. Forward pass through transformer
        readout_request = readout_metrics = readout_loss = readout_diagnostics = readout_boundary_loss = None
        if use_readout:
            phoneme_positions = None
            if self.attention_readout_config.get('use_attention_composition', False):
                phoneme_positions = self._readout_phoneme_positions(
                    tts_ctc_targets,
                    phoneme_tokens_stacked,
                    phoneme_tokens_lens_stacked,
                    phoneme_delay,
                    dropped=dropout_complete_phoneme_channel or phoneme_corruption_mode == 'repeat_skip',
                )
            readout_request, readout_metrics = self._prepare_asr_word_start_attention(
                tts_ctc_targets,
                word_targets,
                context_lens,
                audio_delay,
                audio_codes_target,
                audio_codes_lens_target,
                agent_mask,
                dropout_conditioning=dropout_text_input or dropout_conditional_input,
                for_readout=True,
                phoneme_positions=phoneme_positions,
                text_context=readout_text_context,
            )
        transformer_out = self.forward(
            inputs_embeds=full_embedding,
            attention_mask=get_mask_from_lengths(combined_channel_lens),
            **(
                {'attention_alignment': word_start_guidance if use_word_start_attention else alignment.guidance}
                if use_word_start_attention or (alignment is not None and self.use_attention_alignment)
                else {}
            ),
            **({'attention_readout': readout_request} if readout_request is not None else {}),
        )
        transformer_hidden_states = transformer_out.last_hidden_state  # (B, T_total, E)

        # 9. Extract prediction embeddings and compute losses
        # Audio predictions start at audio_delay
        pred_embeddings = self.slice_sequence_embeddings(
            transformer_hidden_states,
            context_lens=audio_delay,
            target_lens=audio_codes_lens_target,
        )

        logits = None
        if return_policy_logits:
            codebook_loss = transformer_hidden_states.new_zeros((), dtype=torch.float32)
        else:
            pred_embeddings_audio = self.audio_out_projection(pred_embeddings)
            logits = self.final_proj(pred_embeddings_audio)
            codebook_loss, _ = self.compute_loss(
                logits,
                audio_codes_target,
                audio_codes_lens_target,
                agent_mask_target=agent_mask if self.cfg.get("mask_user_on_loss", False) else None,
            )
        loss = self.parallel_codebook_loss_scale * codebook_loss
        eos_head_loss = eos_head_logits = eos_head_targets = eos_head_mask = eos_head_metrics = None
        if use_readout:
            readout_loss = sum(parameter.float().sum() * 0.0 for parameter in self.attention_readout.parameters())
            readout_metrics.update(valid_frames=0, accuracy=0.0, text_mass=0.0)
            if self.attention_readout_config.get('blank_alignment', {}).get('enabled', False):
                readout_metrics.update(
                    dict.fromkeys(
                        (
                            'frame_loss',
                            'monotonic_loss',
                            'monotonic_loss_weighted',
                            'invalid_paths',
                            'blank_precision',
                            'blank_recall',
                            'blank_f1',
                            'blank_true_positives',
                            'blank_predicted_frames',
                            'blank_target_frames',
                            'blank_supervised_frames',
                        ),
                        0.0,
                    )
                )
            boundary_settings = self.attention_readout_config.get('boundary_head', {})
            use_readout_boundaries = boundary_settings.get('enabled', False)
            boundary_logits = ()
            if use_readout_boundaries and readout_request is None:
                readout_boundary_loss, boundary_metrics, _ = self._compute_attention_readout_boundary_loss(None, ())
                readout_metrics.update(boundary_metrics)
            if readout_request is not None:
                if use_readout_boundaries:
                    probabilities, features = self.attention_readout(
                        transformer_out.attention_readout_features, request=readout_request, return_features=True
                    )
                    readout_boundary_loss, boundary_metrics, boundary_logits = (
                        self._compute_attention_readout_boundary_loss(readout_request, features)
                    )
                    readout_metrics.update(boundary_metrics)
                else:
                    probabilities = self.attention_readout(
                        transformer_out.attention_readout_features, request=readout_request
                    )
                observed_loss, observed_metrics = attention_readout_loss(probabilities, readout_request)
                readout_loss = readout_loss + observed_loss
                readout_metrics.update(observed_metrics)
                if return_attention_readout_diagnostics:
                    readout_diagnostics = self._collect_attention_readout_diagnostics(
                        readout_request,
                        probabilities,
                        tts_ctc_targets,
                        context_lens,
                        audio_delay,
                        boundary_logits=boundary_logits,
                    )
            loss = loss + self.attention_readout_config['loss_weight'] * readout_loss
            if use_readout_boundaries:
                loss = loss + boundary_settings['loss_weight'] * readout_boundary_loss
        word_start_loss = None
        if use_word_start_attention:
            word_start_loss = getattr(transformer_out, 'attention_alignment_loss', None)
            if word_start_loss is None:
                word_start_loss = transformer_hidden_states.float().sum() * 0.0
            loss = (
                loss
                + self.asr_word_start_attention_config.get('loss_weight', 0.1)
                * word_start_metrics.get('loss_scale', 1.0)
                * word_start_loss
            )

        predictor_targets, predictor_loss_mask = self._acoustic_codes_predictor_targets(
            num_positions=transformer_hidden_states.size(1),
            audio_codes_target=audio_codes_target,
            audio_codes_lens_target=audio_codes_lens_target,
            audio_delay=audio_delay,
            loss_mask=agent_mask if self.cfg.get("mask_user_on_loss", False) else None,
        )
        predictor_output = self.acoustic_codes_predictor.compute_loss(
            hidden_states=transformer_hidden_states,
            target_codes=predictor_targets,
            lengths=combined_channel_lens,
            loss_mask=predictor_loss_mask,
            feature_masking=self.feature_masking if dropout_audio_conditioning else None,
            label_smoothing=self.label_smoothing,
            **({'return_logits': True} if return_policy_logits else {}),
        )
        acoustic_codes_predictor_logits = None
        if return_policy_logits:
            acoustic_codes_predictor_loss, policy_logits = predictor_output
            acoustic_codes_predictor_logits = self.slice_sequence_embeddings(
                policy_logits.flatten(2), audio_delay, audio_codes_lens_target
            ).reshape(policy_logits.size(0), -1, *policy_logits.shape[2:])
        else:
            acoustic_codes_predictor_loss = predictor_output
        loss = loss + self.acoustic_codes_predictor_loss_scale * acoustic_codes_predictor_loss

        # Compute phoneme loss if applicable
        phoneme_loss = None
        pb_phoneme_logits = None
        pb_phoneme_tokens_target = None
        pb_phoneme_tokens_lens_target = None
        if self.phoneme_tokenizer is not None and phoneme_tokens_stacked is not None:
            # Phoneme predictions start at phoneme_delay
            pred_embeddings_phoneme = self.slice_sequence_embeddings(
                transformer_hidden_states,
                context_lens=phoneme_delay,
                target_lens=phoneme_tokens_lens_stacked - 1,
            )
            pb_phoneme_logits = self.phoneme_final_proj(pred_embeddings_phoneme)
            pb_phoneme_tokens_target = phoneme_tokens_stacked_clean[:, :, 1:].long()
            pb_phoneme_tokens_lens_target = phoneme_tokens_lens_stacked - 1

            if (phoneme_corruption_mode != 'repeat_skip') and not (
                dropout_complete_phoneme_channel
                or (phoneme_turn_dropout is not None and phoneme_turn_dropout.any())
                or dropout_conditional_input
                or dropout_text_input
            ):
                custom_mask = None
                if self.cfg.get("phoneme_loss_mask_padding", False):
                    custom_mask = pb_phoneme_tokens_target[:, 0, :] != self.phoneme_tokenizer.pad  # (B, T')
                elif self.cfg.get("mask_user_on_loss", False):
                    custom_mask = agent_mask

                phoneme_loss, _ = self.compute_phoneme_loss(
                    pb_phoneme_logits, pb_phoneme_tokens_target, pb_phoneme_tokens_lens_target, custom_mask=custom_mask
                )
            else:
                phoneme_loss = torch.tensor(0.0, device=transformer_hidden_states.device)

            loss = loss + self.phoneme_loss_weight * phoneme_loss

        attention_alignment_loss = None
        timestamp_loss = None
        if use_timestamp_head:
            steps = pred_embeddings.size(1)
            timestamp_targets = timestamp_targets[:, :steps]
            timestamp_mask = timestamp_mask[:, :steps]
            timestamp_terminals = timestamp_terminals[:, :steps]
            valid_steps = (
                torch.arange(steps, device=pred_embeddings.device)[None, :] < audio_codes_lens_target[:, None]
            )
            eos_positions = (audio_codes_target[:, :, :steps] == self.audio_eos_id).any(dim=1)
            audio_frames = (
                (audio_codes_target[:, :, :steps] >= 0) & (audio_codes_target[:, :, :steps] < self.codebook_size)
            ).all(dim=1)
            if agent_mask is not None:
                valid_steps &= agent_mask[:, :steps].bool()
            if timestamp_batch.get('acoustic_loss_mask') is not None:
                valid_steps &= torch.as_tensor(
                    timestamp_batch['acoustic_loss_mask'], device=pred_embeddings.device, dtype=torch.bool
                ).view(-1, 1)
            timestamp_targets, timestamp_mask, eos_alignment_metrics = reconcile_timestamp_eos(
                timestamp_targets, timestamp_mask, timestamp_terminals, eos_positions, audio_frames, valid_steps
            )
            timestamp_logits = self.timestamp_head(pred_embeddings)
            timestamp_loss = self.timestamp_head.compute_loss(timestamp_logits, timestamp_targets, timestamp_mask)
            timestamp_metrics = {
                name: torch.tensor(value, device=loss.device) for name, value in timestamp_metrics.items()
            }
            if self.timestamp_head.local_count_loss_enabled or self.timestamp_head.cumulative_count_loss_enabled:
                timestamp_metrics['bce_loss'] = timestamp_loss.detach()
            for name in ('local', 'cumulative'):
                if getattr(self.timestamp_head, f'{name}_count_loss_enabled'):
                    count_loss = getattr(self.timestamp_head, f'compute_{name}_count_loss')(
                        timestamp_logits, timestamp_targets, timestamp_mask, eos_mask=eos_positions
                    )
                    weighted_count_loss = getattr(self.timestamp_head, f'{name}_count_loss_weight') * count_loss
                    timestamp_metrics[f'{name}_count_loss'] = count_loss.detach()
                    timestamp_metrics[f'{name}_count_loss_weighted'] = weighted_count_loss.detach()
                    timestamp_loss = timestamp_loss + weighted_count_loss
            loss = loss + self.timestamp_head_loss_weight * timestamp_loss
            timestamp_metrics.update(eos_alignment_metrics)
            timestamp_metrics['supervised_frames'] = timestamp_mask.sum()
            predicted_ends = (timestamp_logits.detach() >= 0).long()
            correct = (predicted_ends == timestamp_targets) & timestamp_mask
            terminal_frames = eos_positions & timestamp_mask
            timestamp_metrics['eos_count'] = terminal_frames.sum()
            timestamp_metrics['eos_correct'] = (correct & terminal_frames).sum()
            timestamp_metrics['eos_recall'] = timestamp_metrics[
                'eos_correct'
            ].float() / terminal_frames.sum().clamp_min(1)
            timestamp_metrics['accuracy'] = correct.sum().float() / timestamp_mask.sum().clamp_min(1)
            for index, name in enumerate(TIMESTAMP_LABELS):
                selected = timestamp_mask & timestamp_targets.eq(index)
                count = selected.sum()
                class_correct = (correct & selected).sum()
                timestamp_metrics[f'{name.lower()}_count'] = count
                timestamp_metrics[f'{name.lower()}_correct'] = class_correct
                timestamp_metrics[f'{name.lower()}_recall'] = class_correct.float() / count.clamp_min(1)
            for diagnostic in timestamp_diagnostics or []:
                sample, start, end = (diagnostic[key] for key in ('batch_index', 'start_frame', 'end_frame'))
                indices = torch.arange(start, min(end + 2, steps), device=timestamp_logits.device)
                selected = valid_steps[sample, indices] & (
                    ((indices < end) & audio_frames[sample, indices]) | eos_positions[sample, indices]
                )
                indices = indices[selected]
                frame_indices = indices.detach().cpu()
                diagnostic.update(
                    frame_indices=frame_indices,
                    frame_end_seconds=(
                        (frame_indices.double() + 1) * diagnostic['frame_seconds'] - diagnostic['audio_start_seconds']
                    ).clamp(0, diagnostic['audio_duration']),
                    end_probabilities=timestamp_logits[sample, indices].detach().float().sigmoid().cpu(),
                    targets=timestamp_targets[sample, indices].detach().cpu(),
                    valid_mask=timestamp_mask[sample, indices].detach().cpu(),
                    eos_mask=eos_positions[sample, indices].detach().cpu(),
                )
        ctc_timestamp_loss = ctc_timestamp_metrics = None
        if use_ctc_timestamp_head:
            ctc_timestamp_loss, ctc_timestamp_metrics = self._compute_ctc_timestamp_loss(
                pred_embeddings,
                ctc_timestamp_targets,
                audio_codes_target,
                audio_codes_lens_target,
                agent_mask,
                collect_predictions=mode == 'val' or ctc_timestamp_diagnostics is not None,
                diagnostics=ctc_timestamp_diagnostics,
            )
            ctc_timestamp_metrics['teacher_failed_turns'] = timestamp_metrics['turns'] - len(ctc_timestamp_targets)
            loss = loss + self.ctc_timestamp_head_loss_weight * ctc_timestamp_loss

        tts_ctc_loss = tts_ctc_metrics = None
        if use_tts_ctc_head:
            tts_ctc_loss, tts_ctc_metrics = self._compute_tts_ctc_loss(
                pred_embeddings,
                tts_ctc_targets,
                audio_codes_target,
                audio_codes_lens_target,
                agent_mask,
                collect_predictions=mode == 'val',
            )
            loss = loss + self.tts_ctc_loss_weight * tts_ctc_loss
            if word_interval_metrics is not None:
                tts_ctc_metrics.update(word_interval_metrics)

        aligned_text_loss = aligned_text_targets = aligned_text_mask = None
        aligned_text_diagnostics = None
        if alignment is not None:
            loss = loss + self.aligner_loss_weight * alignment.teacher.loss
            if self.use_aligned_text_head:
                steps = pred_embeddings.size(1)
                aligned_text_targets = alignment.aligned_text_targets[:, :steps]
                aligned_text_mask = alignment.aligned_text_mask[:, :steps] & (
                    torch.arange(steps, device=pred_embeddings.device)[None, :] < audio_codes_lens_target[:, None]
                )
                if self.cfg.get('mask_user_on_loss', False) and agent_mask is not None:
                    aligned_text_mask = aligned_text_mask & agent_mask[:, :steps].bool()
                aligned_text_loss = self.aligned_text_head.loss(
                    pred_embeddings,
                    aligned_text_targets,
                    aligned_text_mask,
                    chunk_size=self.aligned_text_head_chunk_size,
                )
                loss = loss + self.aligned_text_loss_weight * aligned_text_loss
                if return_aligned_text_diagnostics:
                    aligned_text_diagnostics = collect_aligned_text_head_diagnostics(
                        self,
                        pred_embeddings,
                        alignment,
                        alignment_text,
                        text_lens,
                        audio_codes_lens,
                        aligned_text_targets,
                        aligned_text_mask,
                    )
            if self.use_attention_alignment:
                attention_alignment_loss = getattr(transformer_out, 'attention_alignment_loss', None)
                if attention_alignment_loss is None:
                    attention_alignment_loss = transformer_hidden_states.float().sum() * 0.0
                loss = (
                    loss
                    + self.attention_alignment_config['loss_weight']
                    * alignment.metrics['loss_scale']
                    * attention_alignment_loss
                )

        if use_readout and self.attention_readout_config.get('freeze_tts', False):
            loss = self.attention_readout_config['loss_weight'] * readout_loss
            if readout_boundary_loss is not None:
                loss = loss + self.attention_readout_config['boundary_head']['loss_weight'] * readout_boundary_loss

        # Preserve the complete synthesis loss graph and its forward order.
        # The optional detached objective is added only after existing losses.
        if getattr(self, 'use_eos_head', False) and not return_policy_logits:
            eos_head_loss, eos_head_logits, eos_head_targets, eos_head_mask, eos_head_metrics = (
                self._compute_eos_head_loss(
                    pred_embeddings,
                    audio_codes_target,
                    audio_codes_lens_target,
                    agent_mask=agent_mask,
                    acoustic_loss_mask=acoustic_loss_mask,
                )
            )
            loss = loss + self.eos_head_config['loss_weight'] * eos_head_loss

        return ProcessBatchOutput(
            loss=loss,
            codebook_loss=codebook_loss,
            phoneme_loss=phoneme_loss,
            acoustic_codes_predictor_loss=acoustic_codes_predictor_loss,
            logits=logits,
            phoneme_logits=pb_phoneme_logits,
            phoneme_tokens_target=pb_phoneme_tokens_target,
            phoneme_tokens_lens_target=pb_phoneme_tokens_lens_target,
            audio_codes_target=audio_codes_target,
            audio_codes_lens_target=audio_codes_lens_target,
            context_audio_codes=context_audio_codes_processed,
            context_audio_codes_lens=context_audio_codes_lens_processed,
            selected_training_mode=selected_training_mode.name if selected_training_mode is not None else None,
            aligner_loss=alignment.teacher.loss if alignment is not None else None,
            attention_alignment_loss=attention_alignment_loss,
            attention_alignment_metrics=alignment.metrics if alignment is not None else None,
            acoustic_codes_predictor_logits=acoustic_codes_predictor_logits,
            aligned_text_loss=aligned_text_loss,
            aligned_text_targets=aligned_text_targets,
            aligned_text_mask=aligned_text_mask,
            aligned_text_diagnostics=aligned_text_diagnostics,
            timestamp_loss=timestamp_loss,
            timestamp_targets=timestamp_targets,
            timestamp_mask=timestamp_mask,
            timestamp_metrics=timestamp_metrics,
            timestamp_diagnostics=timestamp_diagnostics,
            eos_head_loss=eos_head_loss,
            eos_head_logits=eos_head_logits,
            eos_head_targets=eos_head_targets,
            eos_head_mask=eos_head_mask,
            eos_head_metrics=eos_head_metrics,
            ctc_timestamp_loss=ctc_timestamp_loss,
            ctc_timestamp_metrics=ctc_timestamp_metrics,
            ctc_timestamp_diagnostics=ctc_timestamp_diagnostics,
            tts_ctc_loss=tts_ctc_loss,
            tts_ctc_metrics=tts_ctc_metrics,
            asr_word_start_attention_loss=word_start_loss,
            asr_word_start_attention_metrics=word_start_metrics,
            attention_readout_loss=readout_loss,
            attention_readout_boundary_loss=readout_boundary_loss,
            attention_readout_metrics=readout_metrics,
            attention_readout_diagnostics=readout_diagnostics,
        )

    def _compute_eos_head_loss(
        self, pred_embeddings, audio_targets, target_lengths, agent_mask=None, acoustic_loss_mask=None
    ):
        """Supervise turn completion on the native, already-delayed acoustic prediction grid."""
        steps = pred_embeddings.size(1)
        targets = (audio_targets[:, :, :steps] == self.audio_eos_id).any(dim=1)
        valid = torch.arange(steps, device=pred_embeddings.device)[None, :] < target_lengths[:, None]
        real_audio = ((audio_targets[:, :, :steps] >= 0) & (audio_targets[:, :, :steps] < self.codebook_size)).all(
            dim=1
        )
        valid &= real_audio | targets
        if agent_mask is not None:
            valid &= agent_mask[:, :steps].bool()
        if acoustic_loss_mask is not None:
            enabled = torch.as_tensor(acoustic_loss_mask, device=pred_embeddings.device, dtype=torch.bool)
            if enabled.numel() != pred_embeddings.size(0):
                raise ValueError('acoustic_loss_mask must contain one flag per sample')
            valid &= enabled.reshape(-1, 1)
        hidden = pred_embeddings.detach() if self.eos_head_config['detach_inputs'] else pred_embeddings
        logits = self.eos_head(hidden)
        loss, metrics = compute_eos_head_loss(
            logits,
            targets,
            valid,
            pos_weight=self.eos_head_config['pos_weight'],
            threshold=self.eos_head_config['threshold'],
        )
        with torch.no_grad():
            first = targets & (targets.long().cumsum(dim=1) == 1) & valid
            later = targets & ~first & valid
            threshold = self.eos_head_config['threshold']
            predicted = logits.float() >= math.log(threshold / (1.0 - threshold))
            metrics.update(
                first_end_frames=first.sum(),
                first_end_hits=(predicted & first).sum(),
                later_end_frames=later.sum(),
                later_end_hits=(predicted & later).sum(),
            )
        return loss, logits, targets, valid, metrics

    def _log_eos_head_losses(self, output, mode, batch_size):
        """Reduce counts/sums before computing ratios, including empty ranks and batches."""
        metrics = output.eos_head_metrics
        if metrics is None:
            return
        names = (
            'loss_sum',
            'valid_frames',
            'positive_frames',
            'negative_frames',
            'true_positives',
            'false_positives',
            'false_negatives',
            'positive_loss_sum',
            'negative_loss_sum',
            'first_end_frames',
            'first_end_hits',
            'later_end_frames',
            'later_end_hits',
        )
        totals = torch.stack([metrics[name].detach().to(dtype=torch.float64) for name in names])
        if mode == 'val':
            if not hasattr(self, '_eos_head_validation_totals'):
                self._eos_head_validation_totals = torch.zeros_like(totals)
            self._eos_head_validation_totals += totals
            return
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(totals)
        self.log_dict(
            self._eos_head_metric_values(totals, mode),
            on_step=True,
            on_epoch=False,
            batch_size=batch_size,
            sync_dist=False,
        )

    def _eos_head_metric_values(self, totals, mode):
        (
            loss_sum,
            valid,
            positives,
            negatives,
            tp,
            fp,
            fn,
            positive_sum,
            negative_sum,
            first,
            first_hits,
            later,
            later_hits,
        ) = totals
        loss = loss_sum / valid.clamp_min(1)
        return {
            f'{mode}/eos_head_loss': loss,
            f'{mode}/eos_head_loss_weighted': self.eos_head_config['loss_weight'] * loss,
            f'{mode}/eos_head_positive_loss': positive_sum / positives.clamp_min(1),
            f'{mode}/eos_head_negative_loss': negative_sum / negatives.clamp_min(1),
            f'{mode}/eos_head_supervised_frames': valid,
            f'{mode}/eos_head_end_count': positives,
            f'{mode}/eos_head_positive_fraction': positives / valid.clamp_min(1),
            f'{mode}/eos_head_end_precision': tp / (tp + fp).clamp_min(1),
            f'{mode}/eos_head_end_recall': tp / (tp + fn).clamp_min(1),
            f'{mode}/eos_head_end_f1': 2 * tp / (2 * tp + fp + fn).clamp_min(1),
            f'{mode}/eos_head_false_positive_rate': fp / negatives.clamp_min(1),
            f'{mode}/eos_head_false_positive_count': fp,
            f'{mode}/eos_head_first_end_count': first,
            f'{mode}/eos_head_first_end_recall': first_hits / first.clamp_min(1),
            f'{mode}/eos_head_later_end_count': later,
            f'{mode}/eos_head_later_end_recall': later_hits / later.clamp_min(1),
        }

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        """Keep each detached auxiliary branch out of the synthesis clipping norm."""
        isolated_groups = []
        if getattr(self, 'use_attention_readout', False) and self._attention_readout_inputs_detached():
            isolated_groups.append({id(parameter) for parameter in self.attention_readout.parameters()})
        if getattr(self, 'use_eos_head', False) and self.eos_head_config['detach_inputs']:
            isolated_groups.append({id(parameter) for parameter in self.eos_head.parameters()})
        if not isolated_groups:
            return super().configure_gradient_clipping(optimizer, gradient_clip_val, gradient_clip_algorithm)
        isolated_ids = set().union(*isolated_groups)
        parameters = [parameter for group in optimizer.param_groups for parameter in group['params']]
        for active_ids in [None, *isolated_groups]:
            held = [
                (parameter, parameter.grad)
                for parameter in parameters
                if parameter.grad is not None
                and (id(parameter) in isolated_ids if active_ids is None else id(parameter) not in active_ids)
            ]
            try:
                for parameter, _ in held:
                    parameter.grad = None
                super().configure_gradient_clipping(optimizer, gradient_clip_val, gradient_clip_algorithm)
            finally:
                for parameter, gradient in held:
                    parameter.grad = gradient

    def training_step(self, batch, batch_idx):
        if 'context_audio_codes' in batch:
            context_audio_codes = batch['context_audio_codes']
            context_audio_codes_lens = batch['context_audio_codes_lens']
        else:
            context_audio = batch['context_audio']
            context_audio_lens = batch['context_audio_lens']
            context_audio_codes, context_audio_codes_lens = self._codec_helper.audio_to_codes(
                context_audio, context_audio_lens
            )

        if 'audio_codes' in batch:
            audio_codes = batch['audio_codes']
            audio_codes_lens = batch['audio_codes_lens']
        else:
            audio = batch['audio']
            audio_lens = batch['audio_lens']
            audio_codes, audio_codes_lens = self._codec_helper.audio_to_codes(audio, audio_lens)

        if (
            self.cfg.get("use_multiturn_dataset", False)
            and batch["user_audio_turn_splitted"] is not None
            and self.cfg.get("condition_on_user_speech", False)
        ):
            input_samples_per_frame = self.codec_model_samples_per_frame * self.frame_stacking_factor

            user_audio = batch["user_audio_turn_splitted"]
            user_audio_lens = batch["user_audio_turn_splitted_lens"]

            turn_silence_prob = float(self.cfg.get("user_cond_silence_augmentation_prob", 0.0) or 0.0)
            sample_silence_prob = float(self.cfg.get("user_cond_sample_silence_augmentation_prob", 0.0) or 0.0)

            if self.training and (turn_silence_prob > 0.0 or sample_silence_prob > 0.0):
                user_audio = user_audio.clone()

                # randomly drop individual turns.
                if turn_silence_prob > 0.0:
                    turn_silence_mask = (
                        torch.rand(
                            user_audio.size(0),
                            device=user_audio.device,
                        )
                        < turn_silence_prob
                    )
                else:
                    turn_silence_mask = torch.zeros(
                        user_audio.size(0),
                        device=user_audio.device,
                        dtype=torch.bool,
                    )

                # randomly drop all turns for selected samples
                if sample_silence_prob > 0.0:
                    B = batch["text"].shape[0]

                    sample_silence_mask = (
                        torch.rand(
                            B,
                            device=user_audio.device,
                        )
                        < sample_silence_prob
                    )

                    indices = batch["user_audio_turn_splitted_indices"].to(user_audio.device)
                    turn_batch_indices = indices[:, 0].long()

                    valid_turns = turn_batch_indices >= 0
                    sample_drop_turn_mask = torch.zeros(
                        user_audio.size(0),
                        device=user_audio.device,
                        dtype=torch.bool,
                    )

                    sample_drop_turn_mask[valid_turns] = sample_silence_mask[turn_batch_indices[valid_turns]]

                    silence_mask = turn_silence_mask | sample_drop_turn_mask
                else:
                    silence_mask = turn_silence_mask

                if silence_mask.any():
                    user_audio[silence_mask] = 0.0

            user_audio_codes, user_audio_codes_lens = self._codec_helper.audio_to_codes(
                user_audio,
                user_audio_lens,
            )

            if self._codec_converter is not None:
                with fp32_precision():
                    user_audio_codes = self._codec_converter.convert_original_to_new(
                        audio_tokens=user_audio_codes,
                        audio_lens=user_audio_codes_lens,
                    ).long()

            user_audio_codes, user_audio_codes_lens = self.stack_codes(
                user_audio_codes,
                user_audio_codes_lens,
                self.audio_bos_id,
                self.audio_eos_id,
                self.frame_stacking_factor,
                self.num_audio_codebooks,
            )

            user_audio_embedded = self.embed_audio_tokens(user_audio_codes)

            B = batch["text"].shape[0]
            T = batch["text"].shape[1]
            D = user_audio_embedded.shape[-1]

            user_audio_embedded_restored = user_audio_embedded.new_zeros(B, T, D)

            sample_prob = float(self.cfg.get("user_cond_trim_augmentation_sample_prob", 0.0) or 0.0)
            # Probability of applying trim augmentation to each turn for a sample selected by sample_prob.
            turn_prob = float(self.cfg.get("user_cond_trim_augmentation_turn_prob", 0.0) or 0.0)
            # Base number of user-audio embedding frames to remove, before random one-frame jitter.
            base_trim = int(self.cfg.get("user_cond_trim_augmentation_base", 0) or 0)

            if self.training and sample_prob > 0.0 and turn_prob > 0.0 and base_trim > 0:
                sample_trim_aug = torch.rand(B, device=user_audio_embedded.device) < sample_prob
            else:
                sample_trim_aug = torch.zeros(B, device=user_audio_embedded.device, dtype=torch.bool)

            indices = batch["user_audio_turn_splitted_indices"].to(user_audio_embedded.device)
            for turn_idx, (b, start_sample, end_sample) in enumerate(indices):
                b = int(b.item())
                if b < 0:
                    continue

                start_frame = int(torch.ceil(start_sample.float() / input_samples_per_frame).item())
                end_frame = int(end_sample.item()) // input_samples_per_frame

                start_frame = max(0, min(start_frame, T))
                end_frame = max(start_frame, min(end_frame, T))

                seq_len = end_frame - start_frame
                if seq_len <= 0:
                    continue

                turn_len_with_special = int(user_audio_codes_lens[turn_idx].item())
                real_start = 1
                real_end = max(real_start, turn_len_with_special - 1)
                turn_emb = user_audio_embedded[turn_idx, real_start:real_end]

                copy_len = min(seq_len, turn_emb.size(0))
                if copy_len <= 0:
                    continue

                turn_emb = turn_emb[:copy_len].clone()

                if bool(sample_trim_aug[b].item()):
                    do_turn_aug = torch.rand((), device=user_audio_embedded.device).item() < turn_prob

                    if do_turn_aug:
                        trim_delta = int(
                            torch.randint(
                                low=-1,
                                high=2,  # {-1, 0, 1}
                                size=(),
                                device=user_audio_embedded.device,
                            ).item()
                        )

                        trim_amount = max(1, base_trim + trim_delta)
                        trim_amount = min(trim_amount, max(1, copy_len - 1))

                        aug_choice = random.choices(
                            ["left", "right", "both"],
                            weights=[0.3, 0.3, 0.4],
                            k=1,
                        )[0]

                        zero_emb_pad = turn_emb.new_zeros(trim_amount, turn_emb.size(-1))

                        if aug_choice == "left":
                            # Remove tokens from the left, then right-pad zeros.
                            kept_emb = turn_emb[trim_amount:]
                            turn_emb = torch.cat([kept_emb, zero_emb_pad], dim=0)

                        elif aug_choice == "right":
                            # Remove tokens from the right, then right-pad zeros.
                            kept_emb = turn_emb[: copy_len - trim_amount]
                            turn_emb = torch.cat([kept_emb, zero_emb_pad], dim=0)

                        else:  # "both"
                            # Remove trim_amount total tokens split across left and right.
                            left_trim = trim_amount // 2
                            right_trim = trim_amount - left_trim

                            # If trim_amount is odd, randomly decide which side loses the extra token.
                            if trim_amount % 2 == 1 and torch.rand((), device=user_audio_embedded.device).item() < 0.5:
                                left_trim, right_trim = right_trim, left_trim

                            kept_emb = turn_emb[left_trim : copy_len - right_trim]
                            turn_emb = torch.cat([kept_emb, zero_emb_pad], dim=0)

                        # Safety: keep exact same length for restore assignment.
                        turn_emb = turn_emb[:copy_len]

                dst_start = start_frame
                dst_end = start_frame + copy_len

                user_audio_embedded_restored[b, dst_start:dst_end] = turn_emb

            user_audio_embedded = user_audio_embedded_restored
        else:
            user_audio_embedded = None

        batch_output = self.process_batch(
            text=batch['text'],
            text_lens=batch['text_lens'],
            context_text_tokens=batch['context_text_tokens'],
            context_text_tokens_lens=batch['context_text_tokens_lens'],
            audio_codes=audio_codes,
            audio_codes_lens=audio_codes_lens,
            context_audio_codes=context_audio_codes,
            context_audio_codes_lens=context_audio_codes_lens,
            phoneme_tokens=batch.get('phoneme_tokens'),
            phoneme_tokens_lens=batch.get('phoneme_tokens_lens'),
            phoneme_turn_dropout=batch.get('phoneme_turn_dropout'),
            mode="train",
            task=batch["task"] if self.cfg.get("use_multiturn_dataset", False) else None,
            agent_mask=batch["agent_mask"] if self.cfg.get("use_multiturn_dataset", False) else None,
            user_audio_embedded=user_audio_embedded,
            **(
                {'acoustic_loss_mask': batch.get('acoustic_loss_mask')} if getattr(self, 'use_eos_head', False) else {}
            ),
            timestamp_batch=(
                batch
                if (
                    getattr(self, 'use_timestamp_head', False)
                    or getattr(self, 'use_ctc_timestamp_head', False)
                    or getattr(self, 'use_tts_ctc_head', False)
                    or getattr(self, 'use_asr_word_start_attention', False)
                    or getattr(self, 'use_attention_readout', False)
                )
                else None
            ),
        )
        loss = batch_output.loss
        codebook_loss = batch_output.codebook_loss
        self.log('train/codebook_loss', codebook_loss, prog_bar=True, sync_dist=True)
        self.log('train/loss', loss, prog_bar=True, sync_dist=True)
        self._log_alignment_losses(batch_output, 'train', batch['text'].size(0))
        if getattr(self, 'use_eos_head', False):
            self._log_eos_head_losses(batch_output, 'train', batch['text'].size(0))
        if getattr(self, 'use_asr_word_start_attention', False):
            self._log_asr_word_start_attention_losses(batch_output, 'train', batch['text'].size(0))
        if getattr(self, 'use_attention_readout', False):
            self._log_attention_supervision_losses(
                batch_output.attention_readout_loss,
                batch_output.attention_readout_metrics,
                'train',
                batch['text'].size(0),
                'attention_readout',
            )
        if getattr(self, 'use_timestamp_head', False):
            self._log_timestamp_losses(batch_output, 'train', batch['text'].size(0))
        if getattr(self, 'use_ctc_timestamp_head', False):
            self._log_ctc_timestamp_losses(batch_output, 'train', batch['text'].size(0))
        if getattr(self, 'use_tts_ctc_head', False):
            self._log_tts_ctc_losses(batch_output, 'train', batch['text'].size(0))

        if self.phoneme_tokenizer is not None:
            phoneme_loss = batch_output.phoneme_loss
            self.log('train/phoneme_loss', phoneme_loss, prog_bar=True, sync_dist=True)

        self.log(
            'train/acoustic_codes_predictor_loss',
            batch_output.acoustic_codes_predictor_loss,
            sync_dist=True,
        )

        # Log training mode info for multi-mode training
        if batch_output.selected_training_mode is not None:
            # Log which mode was selected for this batch
            # Convert mode name to an index for logging
            mode_idx = self.mode_name_to_mode[batch_output.selected_training_mode].mode_idx
            self.log('train/training_mode_idx', float(mode_idx), on_step=True)

        # Log batch info
        batch_size, text_token_max_len = batch["text"].shape
        text_token_total_num = batch["text_lens"].sum()
        batch_info_dict = {
            "train/batch_size": batch_size,
            "train/text_token_max_len": text_token_max_len,
            "train/text_token_total_num_in_batch": text_token_total_num,
            "train/text_token_pad_ratio_percent_in_batch": 100
            * (1 - text_token_total_num / (batch_size * text_token_max_len)),
        }

        if "audio_codes" in batch:
            audio_codes_max_len = batch["audio_codes"].shape[-1]
            audio_codes_total_num = batch["audio_codes_lens"].sum()
            batch_info_dict.update(
                {
                    "train/audio_codes_max_len": audio_codes_max_len,
                    "train/audio_codes_total_num_in_batch": audio_codes_total_num,
                    "train/audio_codes_pad_ratio_percent_in_batch": 100
                    * (1 - audio_codes_total_num / (batch_size * audio_codes_max_len)),
                }
            )
        else:
            audio_samples_max_len = batch["audio"].shape[-1]
            audio_samples_total_num = batch["audio_lens"].sum()
            batch_info_dict.update(
                {
                    "train/audio_samples_max_len": audio_samples_max_len,
                    "train/audio_samples_total_num_in_batch": audio_samples_total_num,
                    "train/audio_samples_pad_ratio_percent_in_batch": 100
                    * (1 - audio_samples_total_num / (batch_size * audio_samples_max_len)),
                }
            )

        self.log_dict(batch_info_dict, on_step=True)

        return loss

    def validation_step(self, batch, batch_idx):
        # Extract inputs from batch and pass explicitly to process_batch
        print(
            f"[Validation] global_rank: {self.global_rank}, "
            f"local_rank: {self.local_rank}, "
            f"world_size: {self.trainer.world_size}, "
            f"batch_idx: {batch_idx}"
        )
        if 'context_audio_codes' in batch:
            context_audio_codes = batch['context_audio_codes']
            context_audio_codes_lens = batch['context_audio_codes_lens']
        else:
            context_audio = batch['context_audio']
            context_audio_lens = batch['context_audio_lens']
            context_audio_codes, context_audio_codes_lens = self._codec_helper.audio_to_codes(
                context_audio, context_audio_lens
            )

        if 'audio_codes' in batch:
            audio_codes = batch['audio_codes']
            audio_codes_lens = batch['audio_codes_lens']
        else:
            audio = batch['audio']
            audio_lens = batch['audio_lens']
            audio_codes, audio_codes_lens = self._codec_helper.audio_to_codes(audio, audio_lens)

        log_examples = (
            batch_idx == 0
            and self.global_rank == 0
            and any(isinstance(logger, WandbLogger) for logger in self.loggers)
        )
        log_aligned_text = self.use_aligned_text_head and log_examples
        log_timestamps = getattr(self, 'use_timestamp_head', False) and log_examples
        log_ctc_timestamps = getattr(self, 'use_ctc_timestamp_head', False) and log_examples
        log_readout = getattr(self, 'use_attention_readout', False) and log_examples
        batch_output = self.process_batch(
            text=batch['text'],
            text_lens=batch['text_lens'],
            context_text_tokens=batch['context_text_tokens'],
            context_text_tokens_lens=batch['context_text_tokens_lens'],
            audio_codes=audio_codes,
            audio_codes_lens=audio_codes_lens,
            context_audio_codes=context_audio_codes,
            context_audio_codes_lens=context_audio_codes_lens,
            phoneme_tokens=batch.get('phoneme_tokens'),
            phoneme_tokens_lens=batch.get('phoneme_tokens_lens'),
            mode="val",
            task=batch["task"] if "task" in batch else None,
            agent_mask=batch["agent_mask"] if "agent_mask" in batch else None,
            return_aligned_text_diagnostics=log_aligned_text,
            **(
                {'acoustic_loss_mask': batch.get('acoustic_loss_mask')} if getattr(self, 'use_eos_head', False) else {}
            ),
            timestamp_batch=(
                batch
                if (
                    getattr(self, 'use_timestamp_head', False)
                    or getattr(self, 'use_ctc_timestamp_head', False)
                    or getattr(self, 'use_tts_ctc_head', False)
                    or getattr(self, 'use_asr_word_start_attention', False)
                    or getattr(self, 'use_attention_readout', False)
                )
                else None
            ),
            return_timestamp_diagnostics=log_timestamps,
            return_ctc_timestamp_diagnostics=log_ctc_timestamps,
            **({'return_attention_readout_diagnostics': True} if log_readout else {}),
        )
        self._log_alignment_losses(batch_output, 'val', batch['text'].size(0))
        if getattr(self, 'use_eos_head', False):
            self._log_eos_head_losses(batch_output, 'val', batch['text'].size(0))
        if getattr(self, 'use_asr_word_start_attention', False):
            self._log_asr_word_start_attention_losses(batch_output, 'val', batch['text'].size(0))
        if getattr(self, 'use_attention_readout', False):
            self._log_attention_supervision_losses(
                batch_output.attention_readout_loss,
                batch_output.attention_readout_metrics,
                'val',
                batch['text'].size(0),
                'attention_readout',
            )
        if getattr(self, 'use_timestamp_head', False):
            self._log_timestamp_losses(batch_output, 'val', batch['text'].size(0))
        if getattr(self, 'use_ctc_timestamp_head', False):
            self._log_ctc_timestamp_losses(batch_output, 'val', batch['text'].size(0))
        if getattr(self, 'use_tts_ctc_head', False):
            self._log_tts_ctc_losses(batch_output, 'val', batch['text'].size(0))
        # Access ProcessBatchOutput dataclass attributes
        # Logits come from the auxiliary parallel prediction head.
        loss = batch_output.loss
        codebook_loss = batch_output.codebook_loss
        logits = batch_output.logits
        audio_codes_target = batch_output.audio_codes_target
        audio_codes_lens_target = batch_output.audio_codes_lens_target
        context_audio_codes = batch_output.context_audio_codes
        context_audio_codes_lens = batch_output.context_audio_codes_lens

        if batch_idx == 0 and self.global_rank == 0:
            # Prepare dictionary for aggregated wandb logging
            wandb_log_dict = {}

            # Get audio data for logging
            wandb_log_dict.update(
                self.log_val_audio_example(
                    logits, audio_codes_target, audio_codes_lens_target, context_audio_codes, context_audio_codes_lens
                )
            )
            wandb_log_dict.update(self._log_aligned_text_head_examples(batch_output))
            if log_readout:
                wandb_log_dict.update(self._log_attention_readout_examples(batch_output))
            if log_timestamps:
                wandb_log_dict.update(self._log_timestamp_head_examples(batch_output, batch))
            if log_ctc_timestamps:
                wandb_log_dict.update(self._log_ctc_timestamp_examples(batch_output))

            # Perform single wandb log call if wandb is active and there is data
            for logger in self.loggers:
                if isinstance(logger, WandbLogger) and wandb_log_dict:
                    logger.experiment.log(wandb_log_dict)

        val_output = {
            'val_loss': loss,
            'val_codebook_loss': codebook_loss,
            'val_acoustic_codes_predictor_loss': batch_output.acoustic_codes_predictor_loss,
        }

        if self.phoneme_tokenizer is not None:
            phoneme_loss = batch_output.phoneme_loss
            val_output['val_phoneme_loss'] = phoneme_loss

        # Run inference and compute metrics if enabled
        if self.run_val_inference:
            infer_output = self.infer_batch(
                batch,
                max_decoder_steps=self.val_max_decoder_steps,
                temperature=self.val_temperature,
                topk=self.val_topk,
                use_cfg=self.use_cfg_in_val,
                cfg_scale=self.val_cfg_scale,
            )
            if getattr(self, 'use_ctc_timestamp_head', False):
                self._update_generated_ctc_timestamp_cer(batch, infer_output)
            if getattr(self, 'use_tts_ctc_head', False):
                self._update_generated_ctc_timestamp_cer(batch, infer_output, source='tts')
            if log_timestamps:
                media = self._log_timestamp_head_examples(batch_output, batch, generated=infer_output)
                for logger in self.loggers:
                    if isinstance(logger, WandbLogger):
                        logger.experiment.log(media)

            # Get audio output directory
            audio_dir = self.trainer.log_dir
            audio_dir = os.path.join(audio_dir, 'val_audios')
            os.makedirs(audio_dir, exist_ok=True)

            # Save predicted and context audio, collect paths for metrics
            predicted_audio_paths = []
            context_audio_paths = []

            context_audio_codes_cleaned, context_audio_codes_lens_cleaned = remove_special_tokens(
                codes=context_audio_codes,
                codes_len=context_audio_codes_lens,
            )
            context_audio_codes_cleaned, context_audio_codes_lens_cleaned = self._prepare_codes_for_decode(
                context_audio_codes_cleaned,
                context_audio_codes_lens_cleaned,
            )
            context_audio_cleaned, context_audio_lens_cleaned, _ = self._codec_helper.codes_to_audio(
                context_audio_codes_cleaned,
                context_audio_codes_lens_cleaned,
            )

            for idx in range(infer_output.predicted_audio.size(0)):
                audio_np = infer_output.predicted_audio[idx].float().detach().cpu().numpy()
                audio_np = audio_np[: infer_output.predicted_audio_lens[idx]]

                # Log first batch on first device to wandb/tensorboard (first 3 samples)
                if batch_idx == 0 and self.global_rank == 0 and idx < 3:
                    for logger in self.loggers:
                        if isinstance(logger, WandbLogger):
                            logger.experiment.log(
                                {
                                    f"Audio_Generated/Example_{idx}": wandb.Audio(
                                        audio_np, sample_rate=self.output_sample_rate, caption="generated"
                                    )
                                }
                            )
                        elif isinstance(logger, TensorBoardLogger):
                            logger.experiment.add_audio(
                                f'Example_{idx}/generated',
                                audio_np,
                                global_step=self.global_step,
                                sample_rate=self.output_sample_rate,
                            )

                # Save predicted audio to disk
                if audio_dir:
                    audio_path = os.path.join(audio_dir, f'rank{self.global_rank}_batch{batch_idx}_idx{idx}.wav')
                    sf.write(audio_path, audio_np, self.output_sample_rate)
                    predicted_audio_paths.append(audio_path)

                    # Save context audio for SSIM computation
                    ctx_audio_np = (
                        context_audio_cleaned[idx].float().detach().cpu().numpy()[: context_audio_lens_cleaned[idx]]
                    )
                    ctx_path = os.path.join(audio_dir, f'rank{self.global_rank}_batch{batch_idx}_idx{idx}_context.wav')
                    sf.write(ctx_path, ctx_audio_np, self.output_sample_rate)
                    context_audio_paths.append(ctx_path)

            # Compute metrics if we have audio paths
            if predicted_audio_paths and context_audio_paths:
                with torch.no_grad():
                    # ASR transcription for CER/WER
                    if self.use_multilingual_asr:
                        self.whisper_model.to(self.device)
                        languages = batch.get('languages', None)
                        if languages is None:
                            languages = ['en'] * len(predicted_audio_paths)
                        try:
                            transcripts = transcribe_with_whisper_from_filepaths(
                                audio_filepaths=predicted_audio_paths,
                                language=languages,
                                whisper_processor=self.whisper_processor,
                                whisper_model=self.whisper_model,
                                device=self.device,
                                normalizer=None,
                            )
                            pred_transcripts = [process_text_for_cer(transcript) for transcript in transcripts]
                        except Exception as e:
                            logging.warning(
                                f"Val batched ASR transcription failed, falling back to per-file mode: {e}"
                            )
                            pred_transcripts = []
                            for item_idx, audio_path in enumerate(predicted_audio_paths):
                                lang = languages[item_idx] if item_idx < len(languages) else 'en'
                                try:
                                    transcript = transcribe_with_whisper(
                                        audio_path,
                                        lang,
                                        self.whisper_processor,
                                        self.whisper_model,
                                        self.device,
                                        normalizer=None,
                                    )
                                    pred_transcripts.append(process_text_for_cer(transcript))
                                except Exception as inner_e:
                                    logging.warning(f"Val ASR transcription failed for {audio_path}: {inner_e}")
                                    pred_transcripts.append(None)
                    else:
                        pred_transcripts = self._eval_asr_model.transcribe(
                            predicted_audio_paths,
                            batch_size=len(predicted_audio_paths),
                            override_config=TranscribeConfig(
                                use_lhotse=False, batch_size=len(predicted_audio_paths), num_workers=0
                            ),
                        )
                        pred_transcripts = [process_text_for_cer(t.text) for t in pred_transcripts]

                    # Speaker embeddings for SSIM
                    try:
                        pred_embeddings = get_speaker_embeddings_from_filepaths(
                            predicted_audio_paths, self._eval_speaker_verification_model, self.device
                        )
                        ctx_embeddings = get_speaker_embeddings_from_filepaths(
                            context_audio_paths, self._eval_speaker_verification_model, self.device
                        )
                    except Exception as e:
                        logging.warning(f"Val speaker embeddings failed: {e}")
                        pred_embeddings = ctx_embeddings = None

                    utmos_scores = None
                    if getattr(self, 'use_utmos', False) and hasattr(self, '_utmos_calculator'):
                        utmos_batch_size = max(int(self.cfg.get('utmos_batch_size', len(predicted_audio_paths))), 1)
                        utmos_num_workers = max(int(self.cfg.get('utmos_num_workers', 0)), 0)
                        try:
                            val_list = [os.path.basename(p) for p in predicted_audio_paths]
                            batch_results = self._utmos_calculator.process_directory(
                                audio_dir,
                                batch_size=utmos_batch_size,
                                num_workers=utmos_num_workers,
                                val_list=val_list,
                            )
                            utmos_scores = [float(item['predicted_mos']) for item in batch_results]
                        except Exception as e:
                            raise RuntimeError(f"Val UTMOSv2 batched scoring failed: {e}") from e

                    # Compute per-sample metrics for successful cases only
                    batch_cer, batch_wer, batch_ssim, batch_utmos = [], [], [], []
                    for idx in range(len(predicted_audio_paths)):
                        if pred_transcripts[idx] is None:
                            continue
                        references = batch.get('cer_reference_texts', batch['raw_texts'])
                        gt_transcript = process_text_for_cer(references[idx])
                        cer = min(word_error_rate([pred_transcripts[idx]], [gt_transcript], use_cer=True), 1.0)
                        wer = min(word_error_rate([pred_transcripts[idx]], [gt_transcript], use_cer=False), 1.0)
                        batch_cer.append(cer)
                        batch_wer.append(wer)
                        ssim = None
                        if pred_embeddings is not None and ctx_embeddings is not None:
                            pred_emb = pred_embeddings[idx].cpu().float().numpy()
                            ctx_emb = ctx_embeddings[idx].cpu().float().numpy()
                            ssim = float(
                                np.dot(pred_emb, ctx_emb) / (np.linalg.norm(pred_emb) * np.linalg.norm(ctx_emb))
                            )
                            batch_ssim.append(ssim)

                        # UTMOSv2 naturalness score (MOS on 1-5 scale)
                        utmos_score = None if utmos_scores is None else float(utmos_scores[idx])
                        if utmos_score is not None:
                            batch_utmos.append(utmos_score)

                        utmos_str = f", UTMOS={utmos_score:.4f}" if utmos_score is not None else ""
                        logging.info(
                            f"[Val] rank{self.global_rank}_batch{batch_idx}_idx{idx}: "
                            f"CER={cer:.4f}, WER={wer:.4f}{utmos_str} | GT: '{gt_transcript[:50]}...' | Pred: '{pred_transcripts[idx][:50]}...'"
                        )

                        # Save per-audio metrics JSON file alongside the audio file
                        if audio_dir:
                            metrics_dict = {
                                'cer': float(cer),
                                'wer': float(wer),
                                'ssim': ssim,
                                'utmos': utmos_score,
                                'gt_transcript': gt_transcript,
                                'pred_transcript': pred_transcripts[idx],
                                'audio_path': predicted_audio_paths[idx],
                                'epoch': self.trainer.current_epoch,
                                'global_step': self.global_step,
                            }
                            metrics_path = os.path.join(
                                audio_dir, f'rank{self.global_rank}_batch{batch_idx}_idx{idx}_metrics.json'
                            )
                            with open(metrics_path, 'w') as f:
                                json.dump(metrics_dict, f, indent=2)

                    if batch_cer:
                        val_output['val_cer'] = torch.tensor(np.mean(batch_cer), device=self.device)
                        val_output['val_wer'] = torch.tensor(np.mean(batch_wer), device=self.device)
                        if self.use_multilingual_asr:
                            langs = batch.get('languages', ['en'] * len(predicted_audio_paths))
                            val_output['val_languages'] = [
                                langs[i] for i in range(len(pred_transcripts)) if pred_transcripts[i] is not None
                            ]
                            val_output['val_cer_list'] = batch_cer
                            val_output['val_wer_list'] = batch_wer
                    if batch_ssim:
                        val_output['val_ssim'] = torch.tensor(np.mean(batch_ssim), device=self.device)
                    if batch_utmos:
                        val_output['val_utmos'] = torch.tensor(np.mean(batch_utmos), device=self.device)

        self.validation_step_outputs.append(val_output)

        return val_output

    def on_fit_start(self):
        super().on_fit_start()
        if not hasattr(self, "_codec_sil_codes_buffer"):
            self._generate_codec_silence_buffer()

    def on_validation_epoch_start(self) -> None:
        if getattr(self, 'use_eos_head', False):
            self._eos_head_validation_totals = torch.zeros(13, dtype=torch.float64, device=self.device)
        if getattr(self, 'use_tts_ctc_head', False):
            self._tts_ctc_validation_totals = torch.zeros(6, dtype=torch.long, device=self.device)
        if getattr(self, 'use_ctc_timestamp_head', False):
            self._ctc_timestamp_validation_totals = torch.zeros(7, dtype=torch.long, device=self.device)
        if getattr(self, 'use_timestamp_head', False):
            self._timestamp_validation_totals = torch.zeros(
                2, len(TIMESTAMP_LABELS), dtype=torch.long, device=self.device
            )
        if torch.distributed.is_initialized():
            self.trainer.strategy.model.require_backward_grad_sync = False

    def on_validation_epoch_end(self):
        if getattr(self, 'use_eos_head', False):
            totals = self._eos_head_validation_totals
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(totals)
            self.log_dict(self._eos_head_metric_values(totals, 'val'), on_step=False, on_epoch=True, sync_dist=False)
        if getattr(self, 'use_tts_ctc_head', False):
            totals = self._tts_ctc_validation_totals
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(totals)
            errors, characters, turns, generated_errors, generated_characters, generated_turns = totals
            values = {
                'val/tts_ctc_reference_characters': characters,
                'val/tts_ctc_evaluated_turns': turns,
                'val/tts_ctc_generated_reference_characters': generated_characters,
                'val/tts_ctc_generated_evaluated_samples': generated_turns,
            }
            if characters > 0:
                values['val/tts_ctc_cer'] = errors.double() / characters
            if generated_characters > 0:
                values['val/tts_ctc_generated_cer'] = generated_errors.double() / generated_characters
            self.log_dict(values, on_step=False, on_epoch=True, sync_dist=False)
        if getattr(self, 'use_ctc_timestamp_head', False):
            totals = self._ctc_timestamp_validation_totals
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(totals)
            errors, teacher_errors, characters, turns, generated_errors, generated_characters, generated_turns = totals
            values = {
                'val/ctc_timestamp_reference_characters': characters,
                'val/ctc_timestamp_evaluated_turns': turns,
                'val/ctc_timestamp_generated_reference_characters': generated_characters,
                'val/ctc_timestamp_generated_evaluated_samples': generated_turns,
            }
            if characters > 0:
                values['val/ctc_timestamp_cer'] = errors.double() / characters
                values['val/ctc_timestamp_teacher_cer'] = teacher_errors.double() / characters
            if generated_characters > 0:
                values['val/ctc_timestamp_generated_cer'] = generated_errors.double() / generated_characters
            self.log_dict(values, on_step=False, on_epoch=True, sync_dist=False)
        if getattr(self, 'use_timestamp_head', False):
            totals = self._timestamp_validation_totals
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(totals)
            counts, correct = totals
            values = {
                'val/timestamp_accuracy': correct.sum().float() / counts.sum().clamp_min(1),
                'val/timestamp_supervised_frames': counts.sum(),
            }
            for index, name in enumerate(TIMESTAMP_LABELS):
                prefix = f'val/timestamp_{name.lower()}'
                values[f'{prefix}_count'], values[f'{prefix}_correct'] = counts[index], correct[index]
                values[f'{prefix}_recall'] = correct[index].float() / counts[index].clamp_min(1)
            self.log_dict(values, on_step=False, on_epoch=True, sync_dist=False)
        collect = lambda key: torch.stack([x[key] for x in self.validation_step_outputs]).mean()
        val_loss = collect("val_loss")
        val_codebook_loss = collect("val_codebook_loss")

        self.log("val_loss", val_loss, prog_bar=True, sync_dist=True)
        self.log("val/codebook_loss", val_codebook_loss, prog_bar=True, sync_dist=True)

        predictor_loss = collect("val_acoustic_codes_predictor_loss")
        self.log("val/acoustic_codes_predictor_loss", predictor_loss, sync_dist=True)

        if self.phoneme_tokenizer is not None:
            val_phoneme_loss = collect("val_phoneme_loss")
            self.log("val/phoneme_loss", val_phoneme_loss, prog_bar=True, sync_dist=True)

        if self.run_val_inference:
            # Collect metrics only from outputs that have them
            def collect_if_exists(key):
                values = [x[key] for x in self.validation_step_outputs if key in x]
                if values:
                    return torch.stack(values).mean()
                return None

            val_metrics = ["val_cer", "val_wer", "val_ssim", "val_utmos"]
            for val_metric in val_metrics:
                metric_value = collect_if_exists(val_metric)
                if metric_value is not None:
                    self.log(val_metric.replace("val_", "val/", 1), metric_value, prog_bar=True, sync_dist=True)

            if self.use_multilingual_asr:
                lang_cer = {}
                lang_wer = {}
                for x in self.validation_step_outputs:
                    if 'val_languages' not in x or 'val_cer_list' not in x or 'val_wer_list' not in x:
                        continue
                    for lang, cer, wer in zip(x['val_languages'], x['val_cer_list'], x['val_wer_list']):
                        lang_cer.setdefault(lang, []).append(cer)
                        lang_wer.setdefault(lang, []).append(wer)
                for lang in lang_cer:
                    self.log(
                        f"val/cer_lang_{lang}",
                        torch.tensor(np.mean(lang_cer[lang]), device=self.device),
                        prog_bar=True,
                        sync_dist=True,
                    )
                for lang in lang_wer:
                    self.log(
                        f"val/wer_lang_{lang}",
                        torch.tensor(np.mean(lang_wer[lang]), device=self.device),
                        prog_bar=True,
                        sync_dist=True,
                    )

        self.validation_step_outputs.clear()  # free memory

        if torch.distributed.is_initialized():
            self.trainer.strategy.model.require_backward_grad_sync = True

    def get_dataset(self, dataset_cfg, dataset_type):
        dataset = safe_instantiate(
            dataset_cfg.dataset,
            sample_rate=self.sample_rate,
            bos_id=None,
            eos_id=self.eos_id,
            num_audio_codebooks=self.data_num_audio_codebooks,
            codec_model_samples_per_frame=self.codec_model_samples_per_frame,
            prior_scaling_factor=0.0,
            load_cached_codes_if_available=(
                self.cfg.load_cached_codes_if_available
                and not (
                    getattr(self, 'use_timestamp_head', False)
                    or getattr(self, 'use_ctc_timestamp_head', False)
                    or getattr(self, 'use_tts_ctc_word_intervals', False)
                    or getattr(self, 'use_asr_word_start_attention', False)
                    or getattr(self, 'use_attention_readout', False)
                )
            ),
            dataset_type=dataset_type,  # train or test used for setting phone prob to 1.0 in test dataset (worker_init_fn)
            use_text_conditioning_tokenizer=True,
            text_conditioning_tokenizer_name=self.text_conditioning_tokenizer_name,
            pad_context_text_to_max_duration=self.pad_context_text_to_max_duration,
            add_language_to_context_text=self.add_language_to_context_text,
            context_duration_min=self.cfg.context_duration_min,
            context_duration_max=self.cfg.context_duration_max,
            ignore_phoneme_languages=self.cfg.get("ignore_phoneme_languages", []),
            enable_phoneme_text_input=self.enable_phoneme_text_input,
            text_phoneme_token_offset=self.text_phoneme_token_offset,
            phoneme_text_bop_marker=self.phoneme_text_bop_marker,
            phoneme_text_eop_marker=self.phoneme_text_eop_marker,
        )
        dataset.load_16khz_audio = False
        dataset.tokenizer_config = (
            self.cfg.text_tokenizers
        )  # This will be used in worker_init_fn for instantiating tokenizer
        if self.phoneme_tokenizer is not None:
            dataset.phoneme_tokenizer_config = self.cfg.phoneme_tokenizer

        return dataset

    def get_lhotse_dataloader(
        self, dataset_cfg, mode='train', use_multiturn_dataset: Optional[bool] = None
    ) -> torch.utils.data.DataLoader:
        """Build a prompt loader, optionally overriding its turn format while preserving model token IDs."""
        # TODO @xueyang: better to distinguish cfg. self.cfg is the model cfg, while cfg here is train_ds cfg. Also
        #   cfg is a classifier-free guidance.
        load_normalized_text_percent = dataset_cfg.get("load_normalized_text_percent", 1.0)
        if use_multiturn_dataset is None:
            use_multiturn_dataset = self.cfg.get("use_multiturn_dataset", False)
        if use_multiturn_dataset:
            dataset = MagpieTTSLhotseMultiturnDataset(
                sample_rate=self.sample_rate,
                volume_norm=dataset_cfg.volume_norm,
                codec_model_samples_per_frame=self.codec_model_samples_per_frame,
                codec_model_input_sample_rate=self.codec_model_input_sample_rate,
                frame_stacking_factor=self.frame_stacking_factor,
                num_audio_codebooks=self.data_num_audio_codebooks,
                prior_scaling_factor=0.0,
                load_cached_codes_if_available=self.cfg.load_cached_codes_if_available,
                dataset_type=mode,  # train or test used for setting phone prob to 1.0 in test dataset (worker_init_fn)
                load_16khz_audio=False,
                load_normalized_text_percent=load_normalized_text_percent,
                pad_context_text_to_max_duration=self.pad_context_text_to_max_duration,
                context_duration_min=self.cfg.context_duration_min,
                context_duration_max=self.cfg.context_duration_max,
                use_text_conditioning_tokenizer=True,
                text_conditioning_tokenizer_name=self.text_conditioning_tokenizer_name,
                tokenizer_config=self.cfg.text_tokenizers,
                phoneme_tokenizer_config=self.cfg.get("phoneme_tokenizer", None),
                ignore_phoneme_languages=self.cfg.get("ignore_phoneme_languages", []),
                enable_phoneme_text_input=self.enable_phoneme_text_input,
                text_phoneme_token_offset=self.text_phoneme_token_offset,
                partial_phoneme_text_prob=self.partial_phoneme_text_prob if mode == 'train' else 0.0,
                partial_phoneme_portion_min=self.partial_phoneme_portion_min,
                partial_phoneme_portion_max=self.partial_phoneme_portion_max,
                phoneme_text_bop_marker=self.phoneme_text_bop_marker,
                phoneme_text_eop_marker=self.phoneme_text_eop_marker,
                add_language_to_context_text=self.add_language_to_context_text,
                source_sample_rate=self.sample_rate,
                input_roles=["user", "User"],
                output_roles=["assistant", "Assistant", "agent", "Agent"],
                add_text_bos=self.cfg.get("add_text_bos", False),
                return_timestamp_supervision=(
                    getattr(self, 'use_timestamp_head', False)
                    or getattr(self, 'use_ctc_timestamp_head', False)
                    or getattr(self, 'use_tts_ctc_head', False)
                    or getattr(self, 'use_asr_word_start_attention', False)
                    or getattr(self, 'use_attention_readout', False)
                ),
                terminal_audio_padding_sec=dataset_cfg.get('terminal_audio_padding_sec', 0.0),
                phoneme_turn_dropout_batch_prob=self.cfg.get("phoneme_turn_dropout_batch_prob", 0.0),
                phoneme_turn_dropout_turn_prob=self.cfg.get("phoneme_turn_dropout_turn_prob", 0.0),
                phoneme_turn_max_words_to_drop=self.cfg.get("phoneme_turn_max_words_to_drop", 2),
            )
            dataset = FallbackDataset(dataset)
        else:
            dataset = MagpieTTSLhotseDataset(
                sample_rate=self.sample_rate,
                volume_norm=dataset_cfg.volume_norm,
                codec_model_samples_per_frame=self.codec_model_samples_per_frame,
                num_audio_codebooks=self.data_num_audio_codebooks,
                prior_scaling_factor=0.0,
                # The timestamp teacher needs target GT audio; the cached-code path omits it.
                load_cached_codes_if_available=(
                    self.cfg.load_cached_codes_if_available
                    and not (
                        getattr(self, 'use_timestamp_head', False)
                        or getattr(self, 'use_ctc_timestamp_head', False)
                        or getattr(self, 'use_tts_ctc_word_intervals', False)
                        or getattr(self, 'use_asr_word_start_attention', False)
                        or getattr(self, 'use_attention_readout', False)
                    )
                ),
                dataset_type=mode,  # train or test used for setting phone prob to 1.0 in test dataset (worker_init_fn)
                challenging_texts_path=dataset_cfg.dataset.get('challenging_texts_path'),
                challenging_text_replacement_prob=(
                    dataset_cfg.dataset.get('challenging_text_replacement_prob', 0.0) if mode == 'train' else 0.0
                ),
                load_16khz_audio=False,
                load_normalized_text_percent=load_normalized_text_percent,
                pad_context_text_to_max_duration=self.pad_context_text_to_max_duration,
                context_duration_min=self.cfg.context_duration_min,
                context_duration_max=self.cfg.context_duration_max,
                use_text_conditioning_tokenizer=True,
                text_conditioning_tokenizer_name=self.text_conditioning_tokenizer_name,
                tokenizer_config=self.cfg.text_tokenizers,
                phoneme_tokenizer_config=self.cfg.get("phoneme_tokenizer", None),
                ignore_phoneme_languages=self.cfg.get("ignore_phoneme_languages", []),
                enable_phoneme_text_input=self.enable_phoneme_text_input,
                text_phoneme_token_offset=self.text_phoneme_token_offset,
                partial_phoneme_text_prob=self.partial_phoneme_text_prob if mode == 'train' else 0.0,
                partial_phoneme_portion_min=self.partial_phoneme_portion_min,
                partial_phoneme_portion_max=self.partial_phoneme_portion_max,
                phoneme_text_bop_marker=self.phoneme_text_bop_marker,
                phoneme_text_eop_marker=self.phoneme_text_eop_marker,
                add_language_to_context_text=self.add_language_to_context_text,
            )

        data_loader = get_lhotse_dataloader_from_config(
            config=dataset_cfg.dataset,
            global_rank=self.global_rank,
            world_size=self.world_size,
            dataset=dataset,
        )

        return data_loader

    def setup_training_data(self, dataset_cfg):
        if dataset_cfg.get("use_lhotse", False):
            # TODO @xueyang: better to distinguish cfg. self.cfg is the model cfg, while cfg here is train_ds cfg. Also
            #   cfg is a classifier-free guidance.
            self._train_dl = self.get_lhotse_dataloader(dataset_cfg, mode='train')
        else:
            dataset = self.get_dataset(dataset_cfg, dataset_type='train')
            sampler = dataset.get_sampler(dataset_cfg.dataloader_params.batch_size, world_size=self.trainer.world_size)
            persistent_workers = True
            if dataset_cfg.dataloader_params.num_workers == 0:
                persistent_workers = False
                # For num workers > 0 tokenizer will be assigned in worker_init_fn (since it is not picklable)
                dataset.text_tokenizer = setup_tokenizers(
                    all_tokenizers_config=self.cfg.text_tokenizers,
                    mode='train',
                )
                if self.cfg.get("phoneme_tokenizer", None) is not None:
                    dataset.phoneme_tokenizer = safe_instantiate(self.cfg.phoneme_tokenizer)

            self._train_dl = torch.utils.data.DataLoader(
                dataset,
                collate_fn=dataset.collate_fn,
                sampler=sampler,
                **dataset_cfg.dataloader_params,
                worker_init_fn=worker_init_fn,
                persistent_workers=persistent_workers,
            )

    def _setup_test_dataloader(self, dataset_cfg) -> torch.utils.data.DataLoader:
        if dataset_cfg.get("use_lhotse", False):
            data_loader = self.get_lhotse_dataloader(dataset_cfg, mode='test')
        else:
            dataset = self.get_dataset(dataset_cfg, dataset_type='test')
            persistent_workers = True
            if dataset_cfg.dataloader_params.num_workers == 0:
                persistent_workers = False
                # For num workers > 0 tokenizer will be assigned in worker_init_fn (since it is not picklable)
                dataset.text_tokenizer = setup_tokenizers(all_tokenizers_config=self.cfg.text_tokenizers, mode='test')
                if self.cfg.get("phoneme_tokenizer", None) is not None:
                    dataset.phoneme_tokenizer = safe_instantiate(self.cfg.phoneme_tokenizer)

            data_loader = torch.utils.data.DataLoader(
                dataset,
                collate_fn=dataset.collate_fn,
                **dataset_cfg.dataloader_params,
                worker_init_fn=worker_init_fn,
                persistent_workers=persistent_workers,
            )
        return data_loader

    def setup_validation_data(self, cfg):
        self._validation_uses_lhotse = cfg.get("use_lhotse", False)
        self._validation_dl = self._setup_test_dataloader(cfg)

    def setup_test_data(self, cfg):
        self._test_dl = self._setup_test_dataloader(cfg)

    def val_dataloader(self):
        """
        Override val_dataloader to lazily wrap with DistributedSampler for non-lhotse
        validation. This is needed because use_distributed_sampler=False is set for lhotse
        training, which also prevents Lightning from auto-wrapping the non-lhotse validation
        dataloader. We do this lazily (here instead of in setup_validation_data) because
        distributed is not yet initialized when setup_validation_data is called during __init__.
        """
        if self._validation_dl is None:
            self._validation_dl = []

        if getattr(self, '_validation_uses_lhotse', False):
            print(f"[val_dataloader] rank={self.global_rank}: Using lhotse, skipping DistributedSampler wrap")
            return self._validation_dl

        if not torch.distributed.is_initialized():
            print(
                f"[val_dataloader] rank={self.global_rank}: Distributed not initialized, skipping DistributedSampler wrap"
            )
            return self._validation_dl

        if getattr(self, '_val_dl_wrapped_with_dist_sampler', False):
            return self._validation_dl

        # Wrap the validation dataloader(s) with DistributedSampler
        dataloaders = self._validation_dl if isinstance(self._validation_dl, list) else [self._validation_dl]
        wrapped = []
        for i, dl in enumerate(dataloaders):
            if dl is not None and not isinstance(dl.sampler, DistributedSampler):
                print(
                    f"[val_dataloader] rank={self.global_rank}: Wrapping val dataloader {i} with DistributedSampler "
                    f"(dataset_len={len(dl.dataset)}, world_size={torch.distributed.get_world_size()}, "
                    f"batch_size={dl.batch_size}, num_workers={dl.num_workers})"
                )
                sampler = DistributedSampler(dl.dataset, shuffle=False)
                new_dl = torch.utils.data.DataLoader(
                    dl.dataset,
                    sampler=sampler,
                    batch_size=dl.batch_size,
                    num_workers=dl.num_workers,
                    collate_fn=dl.collate_fn,
                    pin_memory=dl.pin_memory,
                    drop_last=dl.drop_last,
                    worker_init_fn=dl.worker_init_fn,
                    persistent_workers=dl.persistent_workers,
                )
                wrapped.append(new_dl)
            else:
                sampler_type = type(dl.sampler).__name__ if dl is not None else "N/A"
                print(
                    f"[val_dataloader] rank={self.global_rank}: Val dataloader {i} already has "
                    f"sampler={sampler_type}, skipping wrap"
                )
                wrapped.append(dl)

        if isinstance(self._validation_dl, list):
            self._validation_dl = wrapped
        else:
            self._validation_dl = wrapped[0]

        self._val_dl_wrapped_with_dist_sampler = True
        return self._validation_dl
