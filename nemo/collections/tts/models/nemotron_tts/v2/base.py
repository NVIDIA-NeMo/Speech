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
import random
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, fields, replace
from functools import partial
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
from lightning.pytorch import Trainer
from omegaconf import DictConfig, ListConfig, open_dict
from torch import nn

from nemo.collections.audio.parts.utils.transforms import resample
from nemo.collections.speechlm2.parts.pretrained import set_model_dict_for_partial_init
from nemo.collections.tts.data.text_to_speech_dataset_lhotse import (
    check_text_embedding_matches_tokenizer,
    setup_tokenizers,
)
from nemo.collections.tts.models import AudioCodecModel
from nemo.collections.tts.modules import transformer_2501
from nemo.collections.tts.modules.aligner import init_aligned_text_head
from nemo.collections.tts.modules.attention_alignment import (
    AttentionReadout,
    StreamingTimestampSession,
    resolve_timestamp_config,
)
from nemo.collections.tts.modules.audio_codec_modules import (
    FiniteScalarQuantizer,
    GroupFiniteScalarQuantizer,
    VectorQuantizerIndexConverter,
)
from nemo.collections.tts.modules.magpietts_modules import (
    CharAwareSubwordEncoder,
    CodecHelper,
    SpecialAudioToken,
    add_special_tokens,
)
from nemo.collections.tts.modules.nemotron_tts.v2 import AcousticCodesPredictor
from nemo.collections.tts.modules.nemotron_tts.v2.eos_head import EOSHead
from nemo.collections.tts.modules.nemotron_tts.v2.timestamp_head import (
    IGNORE_INDEX,
    CTCTimestampHead,
    TimestampHead,
    TTSCtcTokenizer,
)
from nemo.collections.tts.parts.utils.helpers import get_mask_from_lengths
from nemo.collections.tts.parts.utils.tts_dataset_utils import tokenize_text_with_phoneme_spans
from nemo.core.classes import ModelPT
from nemo.core.classes.common import PretrainedModelInfo, safe_instantiate
from nemo.core.connectors.save_restore_connector import SaveRestoreConnector
from nemo.utils import logging
from nemo.utils.cast_utils import fp32_precision
from nemo.utils.exceptions import NeMoBaseException


@dataclass
class TrainingMode:
    """
    Configuration for a training mode in multi-mode training.
    We can configure our model to have different delays for phoneme and speech streams in each mode.
    During training, we choose one of the modes randomly for each batch.
    For inference, we can specify the inference mode to use.

    Attributes:
        text_input_mode: Either "full" or "streaming"
        streaming_phonemes_delay: Delay for phoneme stream (only used in streaming mode)
        streaming_speech_delay: Delay for speech stream (only used in streaming mode)
        mode_idx: Index of this mode in the list of modes (used for task embedding lookup)
    """

    text_input_mode: str
    streaming_phonemes_delay: int
    streaming_speech_delay: int
    mode_idx: int

    @property
    def name(self) -> str:
        """Derived identifier used for inference selection and logging."""
        return f"{self.text_input_mode}_{self.streaming_phonemes_delay}_{self.streaming_speech_delay}"


@dataclass
class StreamingConfig:
    """
    Static configuration for streaming TTS inference, set once during streaming_init.

    Attributes:
        batch_size: Number of items in the batch.
        device: Device tensors are on.
        training_mode: The training mode being used for inference.
        use_cfg: Whether classifier-free guidance is enabled.
        cfg_scale: CFG scale factor.
        temperature: Sampling temperature.
        topk: Top-k sampling parameter.
        phoneme_input_type: 'gt' or 'pred' for phoneme tokens.
        phoneme_sampling_method: 'argmax' or 'sample' for phoneme token selection.
        dummy_context_embedding_unconditional: Unconditional embedding for CFG (if enabled).
    """

    batch_size: int
    device: torch.device
    training_mode: TrainingMode
    use_cfg: bool
    cfg_scale: float
    temperature: float
    topk: int
    phoneme_input_type: str
    phoneme_sampling_method: str
    dummy_context_embedding_unconditional: Optional[torch.Tensor]


@dataclass
class StreamingState:
    """
    Mutable state for streaming TTS inference with batch support.

    This dataclass maintains the dynamically changing state for autoregressive
    streaming generation. Static configuration lives in StreamingConfig (accessed
    via the `config` field).

    The streaming operates in four phases (per batch item):
    1. Context phase (context_position < full_context_lens): Processing remaining context
    2. Prompt phase (text_tokens_seen < phoneme_delay): Only text, no predictions
    3. Phoneme-only phase (phoneme_delay <= text_tokens_seen < speech_delay): Phoneme predictions only
    4. Audio phase (text_tokens_seen >= speech_delay): Both phoneme and audio predictions
    """

    config: StreamingConfig
    past_key_values: Optional[Tuple]
    cache_seq_len: int
    all_predictions: List[torch.Tensor]
    all_phoneme_predictions: List[torch.Tensor]
    context_audio_codes: torch.Tensor
    context_audio_codes_lens: torch.Tensor
    context_lens: torch.Tensor
    full_context_embedding: torch.Tensor
    full_context_lens: torch.Tensor
    context_position: torch.Tensor
    text_tokens_seen: torch.Tensor
    turn_text_tokens_seen: torch.Tensor
    phoneme_steps: torch.Tensor
    audio_steps: torch.Tensor
    phoneme_stream_ended: torch.Tensor
    phoneme_eos_detected: torch.Tensor
    finished: torch.Tensor
    last_hidden: torch.Tensor
    text_finished: torch.Tensor
    last_phoneme_tokens: Optional[torch.Tensor]
    last_audio_codes: Optional[torch.Tensor]
    audio_prediction_start_idx: torch.Tensor
    audio_prediction_end_idx: torch.Tensor
    phoneme_prediction_start_idx: torch.Tensor
    phoneme_prediction_end_idx: torch.Tensor

    gt_phoneme_embeddings: Optional[torch.Tensor] = None  # (B, T', E) pre-computed GT embeddings
    gt_phoneme_lens: Optional[torch.Tensor] = None  # (B,) lengths after stacking
    gt_phoneme_content: Optional[torch.Tensor] = None
    gt_audio_embeddings: Optional[torch.Tensor] = None  # (B, T', E) pre-computed GT audio embeddings
    gt_audio_lens: Optional[torch.Tensor] = None  # (B,) lengths after stacking
    acoustic_codes_predictor_cache: Optional[List] = None
    timestamp_session: Optional[StreamingTimestampSession] = None
    timestamp_turn_counters: Optional[torch.Tensor] = None
    timestamp_languages: Optional[Tuple[Optional[str], ...]] = None
    timestamp_text_context: Optional[torch.Tensor] = None
    timestamp_phoneme_input: Optional[torch.Tensor] = None
    all_aligned_text_predictions: Optional[List[torch.Tensor]] = None
    all_timestamp_predictions: Optional[List[torch.Tensor]] = None
    all_ctc_timestamp_predictions: Optional[List[torch.Tensor]] = None
    all_ctc_timestamp_probabilities: Optional[List[torch.Tensor]] = None
    ctc_timestamp_drain_index: int = 0
    all_tts_ctc_predictions: Optional[List[torch.Tensor]] = None
    all_tts_ctc_probabilities: Optional[List[torch.Tensor]] = None
    tts_ctc_drain_index: int = 0


@dataclass
class StreamingFinalizeOutput:
    """Output from streaming_finalize containing audio and phoneme predictions."""

    audio: torch.Tensor  # (B, max_audio_len) generated audio waveform
    audio_len: torch.Tensor  # (B,) length of audio per batch item
    audio_codes: torch.Tensor  # (B, num_codebooks, T) generated audio codes
    audio_codes_len: torch.Tensor  # (B,) length of codes per batch item
    phoneme_tokens: List[List[int]]  # List of phoneme token sequences per batch item
    phoneme_text: List[str]  # Decoded phoneme strings per batch item
    timestamps: Optional[List[dict]] = None
    aligned_text_tokens: Optional[torch.Tensor] = None  # (B, T_decoder), cropped to generated audio
    aligned_text_tokens_lens: Optional[torch.Tensor] = None
    timestamp_classes: Optional[torch.Tensor] = None  # (B, decoder frames), output only
    timestamp_classes_lens: Optional[torch.Tensor] = None
    ctc_timestamp_tokens: Optional[torch.Tensor] = None
    ctc_timestamp_probabilities: Optional[torch.Tensor] = None
    ctc_timestamp_lens: Optional[torch.Tensor] = None
    tts_ctc_tokens: Optional[torch.Tensor] = None
    tts_ctc_probabilities: Optional[torch.Tensor] = None
    tts_ctc_lens: Optional[torch.Tensor] = None


@dataclass
class InferBatchOutput:
    """Output dataclass for EasyMagpieTTS infer_batch method."""

    predicted_audio: torch.Tensor  # (B, T_audio)
    predicted_audio_lens: torch.Tensor  # (B,)
    predicted_codes: torch.Tensor  # (B, num_codebooks, T_frames)
    predicted_codes_lens: torch.Tensor  # (B,)
    rtf_metrics: Dict[str, Any]
    predicted_phoneme_tokens: Optional[torch.Tensor] = None  # (B, phoneme_stacking_factor, T_phoneme_steps)
    predicted_phoneme_tokens_lens: Optional[torch.Tensor] = None  # (B,) number of valid phoneme steps per item
    phoneme_prediction_start_idx: Optional[torch.Tensor] = None  # (B,) start index into predicted_phoneme_tokens
    timestamps: Optional[List[dict]] = None
    predicted_aligned_text_tokens: Optional[torch.Tensor] = None
    predicted_aligned_text_tokens_lens: Optional[torch.Tensor] = None
    predicted_timestamp_classes: Optional[torch.Tensor] = None
    predicted_timestamp_classes_lens: Optional[torch.Tensor] = None
    ctc_timestamp_tokens: Optional[torch.Tensor] = None
    ctc_timestamp_probabilities: Optional[torch.Tensor] = None
    ctc_timestamp_lens: Optional[torch.Tensor] = None
    tts_ctc_tokens: Optional[torch.Tensor] = None
    tts_ctc_probabilities: Optional[torch.Tensor] = None
    tts_ctc_lens: Optional[torch.Tensor] = None


@dataclass
class EasyModelInferenceParameters:
    """Inference parameters for the decoder-only EasyMagpieTTS model.

    Attributes:
        max_decoder_steps: Maximum number of decoder steps.
        temperature: Sampling temperature.
        topk: Number of top-probability tokens to consider in sampling.
        cfg_scale: Scale factor for classifier-free guidance.
    """

    max_decoder_steps: int = 300
    temperature: float = 0.5
    topk: int = 10
    cfg_scale: float = 2.5

    @classmethod
    def from_dict(cls, data: dict) -> 'EasyModelInferenceParameters':
        """Create inference parameters from matching keys in a dictionary.

        Unknown keys are ignored so that larger configuration dictionaries can be
        passed safely.

        Args:
            data: Dictionary containing inference parameter values.

        Returns:
            EasyModelInferenceParameters populated from recognized fields.
        """
        field_names = {field.name for field in fields(cls)}
        filtered_data = {k: v for k, v in data.items() if k in field_names}
        return cls(**filtered_data)


class NemotronTTSBase(ModelPT):
    """
    Inference-only base class for EasyMagpieTTS decoder-only model.

    Contains the model architecture (codec, embeddings, decoder, local transformer),
    shared building-block methods, and all inference methods (streaming_init,
    streaming_step, streaming_finalize, infer_batch, do_tts).

    NemotronTTSModel subclasses this to add training, validation, and data loading.
    """

    def __init__(self, cfg: DictConfig, trainer: 'Trainer' = None):
        self.world_size = 1
        if trainer is not None:
            self.world_size = trainer.num_nodes * trainer.num_devices

        # load codec
        codec_model_path = cfg.get('codecmodel_path')
        with fp32_precision():
            codec_model_cfg = AudioCodecModel.restore_from(codec_model_path, return_config=True)
            if "use_scl_loss" in codec_model_cfg:
                codec_model_cfg.use_scl_loss = False
            codec_model = AudioCodecModel.restore_from(
                codec_model_path, strict=False, override_config_path=codec_model_cfg
            )
        self.sample_rate = codec_model.sample_rate
        self.output_sample_rate = codec_model.output_sample_rate

        if hasattr(codec_model, "discriminator"):
            # del codec discriminator to free memory
            del codec_model.discriminator

        # Set up codebook configuration
        vector_quantizer = cfg.get('vector_quantizer')
        if vector_quantizer is not None:
            with fp32_precision():
                vector_quantizer = safe_instantiate(vector_quantizer)
            num_audio_codebooks = vector_quantizer.num_codebooks
            codebook_size = vector_quantizer.codebook_size
            with fp32_precision():
                codec_converter = VectorQuantizerIndexConverter(
                    vector_quantizer_original=codec_model.vector_quantizer,
                    vector_quantizer_new=vector_quantizer,
                )
            data_num_audio_codebooks = codec_model.vector_quantizer.num_codebooks
        else:
            num_audio_codebooks = codec_model.num_codebooks
            data_num_audio_codebooks = num_audio_codebooks
            codebook_size = codec_model.codebook_size
            codec_converter = None

        # The dataloader needs to know the number of codebooks that the context codes were stored in
        # In the case where there are no context codes saved, and there is no context audio (in the text context path),
        # We create a dummy context code tensor that is only [context_BOS, context_EOS] that is repeated for
        # data_num_audio_codebooks
        self.data_num_audio_codebooks = data_num_audio_codebooks
        self.num_audio_codebooks = num_audio_codebooks
        self.codebook_size = codebook_size

        self.codec_model_samples_per_frame = codec_model.samples_per_frame
        self.codec_model_input_sample_rate = codec_model.sample_rate
        # Our codebooks start with actual audio codec tokens, followed by special tokens.
        # The `forced_*` options are for backward compatibility for models trained with older code.
        get_token_index = partial(SpecialAudioToken.get_index, base_codebook_size=self.codebook_size)
        self.audio_bos_id = get_token_index(SpecialAudioToken.AUDIO_BOS)
        self.audio_eos_id = get_token_index(SpecialAudioToken.AUDIO_EOS)
        self.context_audio_bos_id = get_token_index(SpecialAudioToken.AUDIO_CONTEXT_BOS)
        self.context_audio_eos_id = get_token_index(SpecialAudioToken.AUDIO_CONTEXT_EOS)
        self.mask_token_id = get_token_index(SpecialAudioToken.MASK_TOKEN)
        self.audio_user_speaking_id = get_token_index(SpecialAudioToken.USER_SPEAKING)
        self.audio_user_speaking_end_id = get_token_index(SpecialAudioToken.USER_SPEAKING_END)
        self.num_all_tokens_per_codebook = self.codebook_size + len(SpecialAudioToken)
        self.use_bpe_char_tokenizer = cfg.get('use_bpe_char_tokenizer', False)
        # If True, text tokens are embedded only with the char-aware subword (CAS) encoder, and the decoder token
        # embedding table is removed. This is useful for CAS-only text modeling.
        self.disable_subword_embedding = cfg.get('disable_subword_embedding', False)
        # If True, remove the decoder LM head over text tokens to save parameters when the model does not train or
        # infer text-token logits from the decoder output.
        self.disable_lm_text_head = cfg.get('disable_lm_text_head', True)
        if self.disable_subword_embedding and not self.use_bpe_char_tokenizer:
            logging.warning(
                "`disable_subword_embedding=True` requires `use_bpe_char_tokenizer=True`; overriding automatically."
            )
            self.use_bpe_char_tokenizer = True

        # If specified, use this as the text conditioning tokenizer. Otherwise, use the first tokenizer.
        self.text_conditioning_tokenizer_name = cfg.get('text_conditioning_tokenizer_name', None)
        if self.text_conditioning_tokenizer_name is None:
            self.text_conditioning_tokenizer_name = list(cfg.text_tokenizers.keys())[0]

        self.cfg_unconditional_prob = cfg.get('cfg_unconditional_prob', 0.0)

        # Multi-mode training configuration
        # The model trains with multiple text input modes (full, streaming with various delays)
        # Each mode has its own task embedding that is prepended to the context
        training_modes_cfg = cfg.get('training_modes', None)
        if training_modes_cfg is None:
            # Create a default training mode for backward compatibility
            self.training_modes = [
                TrainingMode(
                    text_input_mode="streaming",
                    streaming_phonemes_delay=4,
                    streaming_speech_delay=8,
                    mode_idx=0,
                )
            ]

        else:
            self.training_modes = []
            for mode_idx, mode_cfg in enumerate(training_modes_cfg):
                mode = TrainingMode(
                    text_input_mode=mode_cfg.text_input_mode,
                    streaming_phonemes_delay=mode_cfg.get('streaming_phonemes_delay', 0),
                    streaming_speech_delay=mode_cfg.get('streaming_speech_delay', 0),
                    mode_idx=mode_idx,
                )
                self.training_modes.append(mode)

        logging.info(f"Multi-mode training with {len(self.training_modes)} modes:")
        for mode in self.training_modes:
            logging.info(
                f"  - {mode.name}: text_input_mode={mode.text_input_mode}, "
                f"streaming_phonemes_delay={mode.streaming_phonemes_delay}, "
                f"streaming_speech_delay={mode.streaming_speech_delay}"
            )

        # Create a mapping from mode name to mode object for easy lookup during inference
        self.mode_name_to_mode = {mode.name: mode for mode in self.training_modes}
        # Default mode for inference if not specified (first mode in the list)
        self.default_inference_mode = self.training_modes[0].name

        self.frame_stacking_factor = cfg.get('frame_stacking_factor', 1)

        self.tokenizer = setup_tokenizers(
            all_tokenizers_config=cfg.text_tokenizers,
            mode='train',
            # Read before super().__init__, which stamps the *current* version into configs that lack one.
            cfg_nemo_version=cfg.get('nemo_version', None),
        )

        base_num_tokens = len(self.tokenizer.tokens)
        self.pad_id = self.tokenizer.pad
        self.phoneme_tokenizer = None
        if cfg.get('phoneme_tokenizer', None) is not None:
            self.phoneme_tokenizer = safe_instantiate(cfg.phoneme_tokenizer)
            self.phoneme_stacking_factor = cfg.get('phoneme_stacking_factor', 1)
            self.phoneme_vocab_size = self.phoneme_tokenizer.vocab_size
            # If max phoneme probability is below this threshold at inference-time,
            # replace the predicted timestep with UNK to reduce error propagation.
            self.phoneme_confidence_unk_threshold = cfg.get('phoneme_confidence_unk_threshold', 0.0)

        self.enable_phoneme_text_input = cfg.get('enable_phoneme_text_input', False)
        self.partial_phoneme_text_prob = cfg.get('partial_phoneme_text_prob', 0.0)
        self.partial_phoneme_portion_min = cfg.get('partial_phoneme_portion_min', 0.25)
        self.partial_phoneme_portion_max = cfg.get('partial_phoneme_portion_max', 0.75)
        self.phoneme_text_bop_marker = cfg.get('phoneme_text_bop_marker', '<bop>')
        self.phoneme_text_eop_marker = cfg.get('phoneme_text_eop_marker', '<eop>')
        if (
            not self.phoneme_text_bop_marker
            or not self.phoneme_text_eop_marker
            or self.phoneme_text_bop_marker == self.phoneme_text_eop_marker
        ):
            raise ValueError("Pronunciation-control markers must be non-empty and distinct.")
        self.bos_id = base_num_tokens
        self.eos_id = base_num_tokens + 1
        self.cfg_unk_token_id = base_num_tokens + 2
        next_special_token_id = base_num_tokens + 3
        if cfg.get("use_multiturn_dataset", False):
            self.interruption_token_id = next_special_token_id
            next_special_token_id += 1

        self.text_phoneme_token_offset = None
        self.text_phoneme_vocab_size = 0
        if self.enable_phoneme_text_input:
            if self.phoneme_tokenizer is None:
                raise ValueError("`phoneme_tokenizer` is required when `enable_phoneme_text_input=True`.")
            self.text_phoneme_token_offset = next_special_token_id
            self.text_phoneme_vocab_size = self.phoneme_tokenizer.vocab_size

        self.text_vocab_size = next_special_token_id + self.text_phoneme_vocab_size

        self.pad_context_text_to_max_duration = False
        self.add_language_to_context_text = cfg.get('add_language_to_context_text', False)
        self.ignore_phoneme_languages = cfg.get('ignore_phoneme_languages', [])

        # ModelPT constructs the dataloaders during initialization.
        self.use_timestamp_head = bool(cfg.get('use_timestamp_head', False))
        self.use_eos_head = bool(cfg.get('use_eos_head', False))
        self.use_ctc_timestamp_head = bool(cfg.get('use_ctc_timestamp_head', False))
        self.use_tts_ctc_head = bool(cfg.get('use_tts_ctc_head', False))
        self.use_tts_ctc_word_intervals = self.use_tts_ctc_head and bool(
            ((cfg.get('tts_ctc_head') or {}).get('word_interval') or {}).get('enabled', False)
        )
        self.use_asr_word_start_attention = bool(cfg.get('use_asr_word_start_attention', False))
        self.use_attention_readout = bool(cfg.get('use_attention_readout', False))
        if self.use_asr_word_start_attention and cfg.get('use_attention_alignment', False):
            raise ValueError('Choose use_asr_word_start_attention or use_attention_alignment')
        super().__init__(cfg=cfg, trainer=trainer)
        self.timestamp_config = resolve_timestamp_config(cfg.get('timestamp_config', None))

        # This needs to happen after super().__init__()
        self._codec_model = codec_model
        self._codec_model.freeze()  # Lightning does requires_grad = False and self.eval()
        self._codec_converter = codec_converter
        self._codec_helper = CodecHelper(
            self._codec_model,
            self._codec_converter,
            force_fp32=True,
            decode_batch_size=cfg.get('codec_decode_batch_size', 0),
        )

        # Audio embedding dimension - can be smaller than hidden_dim to reduce parameters
        self.audio_embedding_dim = cfg.get('audio_embedding_dim', cfg.hidden_dim)

        # NemotronTTS v2 embeds audio codes through the codec's quantizer latents.
        if not bool(cfg.get('use_codec_latent_audio_embedding', False)):
            raise ValueError("NemotronTTS v2 requires use_codec_latent_audio_embedding=True")
        self._init_codec_latent_audio_embedding(cfg)

        # Speaker/context encoder for context audio embeddings.
        # This enables keeping the zero-shot conditioning module private at release time.

        self.use_speaker_encoder = cfg.get('use_speaker_encoder', False)
        self.train_shuffle_context_embedding_prob = 0.0
        if self.use_speaker_encoder:
            speaker_encoder_cfg = cfg.get('speaker_encoder', None)
            if speaker_encoder_cfg is not None:
                speaker_encoder_cfg = dict(speaker_encoder_cfg)
                if speaker_encoder_cfg.get('use_moe', False):
                    raise NeMoBaseException(
                        "MoE is not recommended for the speaker encoder. "
                        "Please set speaker_encoder.use_moe to False."
                    )
                if 'router_load_balancing_loss_coeff' in speaker_encoder_cfg:
                    logging.warning(
                        "Detected `router_load_balancing_loss_coeff` in speaker encoder config. "
                        "MoE is not recommended for the speaker encoder."
                    )
                if 'router_z_loss_coeff' in speaker_encoder_cfg:
                    logging.warning(
                        "Detected `router_z_loss_coeff` in speaker encoder config. "
                        "MoE is not recommended for the speaker encoder."
                    )
            else:
                speaker_encoder_cfg = {
                    'n_layers': cfg.get('speaker_encoder_n_layers', 1),
                    'd_model': cfg.embedding_dim,
                    'd_ffn': cfg.get('speaker_encoder_d_ffn', cfg.embedding_dim * 2),
                    'sa_n_heads': cfg.get('speaker_encoder_n_heads', 12),
                    'kernel_size': cfg.get('speaker_encoder_kernel_size', 1),
                    'p_dropout': cfg.get('speaker_encoder_p_dropout', 0.0),
                    'is_causal': False,
                    'use_learnable_pos_emb': True,
                }
            self.speaker_encoder = transformer_2501.Transformer(**speaker_encoder_cfg)
            # Train-only probability to bypass speaker encoder and feed batch-shuffled
            # raw context embeddings, matching Magpie behavior.
            self.train_shuffle_context_embedding_prob = cfg.get('train_shuffle_context_embedding_prob', 0.0)

        if self.phoneme_tokenizer is not None:
            phoneme_embeddings = []
            for _ in range(self.phoneme_stacking_factor):
                phoneme_embeddings.append(nn.Embedding(self.phoneme_vocab_size, cfg.embedding_dim))
            self.phoneme_embeddings = nn.ModuleList(phoneme_embeddings)
            self.phoneme_final_proj = nn.Linear(cfg.hidden_dim, self.phoneme_vocab_size * self.phoneme_stacking_factor)

        if cfg.get('decoder_type', 'nemotron_h') != 'nemotron_h':
            raise ValueError("NemotronTTS v2 requires decoder_type='nemotron_h'")
        from nemo.collections.tts.modules.nemotron_h_decoder import NemotronHConfig, NemotronHForCausalLM

        nemotron_h_config_dict = dict(cfg.get('nemotron_h_config', {}))
        if 'hidden_size' not in nemotron_h_config_dict:
            nemotron_h_config_dict['hidden_size'] = cfg.embedding_dim
        nemotron_config = NemotronHConfig(**nemotron_h_config_dict)
        nemotron_model = NemotronHForCausalLM(nemotron_config)
        if self.disable_lm_text_head:
            nemotron_model.lm_head = None
        self.decoder = nemotron_model.backbone
        self.lm_text_head = None if self.disable_lm_text_head else nemotron_model.lm_head
        logging.info(
            f"NemotronH config: {nemotron_config.num_hidden_layers} layers, pattern={nemotron_config.hybrid_override_pattern[:20]}..."
        )

        self.activation_checkpointing = cfg.get("activation_checkpointing", False)
        if self.activation_checkpointing:
            logging.info("Enabling activation checkpointing for decoder")
            self.decoder.gradient_checkpointing = True

        if self.disable_lm_text_head and hasattr(self.decoder, 'lm_head'):
            self.decoder.lm_head = None

        if self.disable_subword_embedding:
            # Keep decoder without token embedding parameters when text is CAS-only.
            self.text_embedding = None
            self.decoder.set_input_embeddings(None)
        else:
            self.text_embedding = nn.Embedding(self.text_vocab_size, cfg.embedding_dim)
            self.decoder.set_input_embeddings(self.text_embedding)

        # Task embedding for multi-mode training
        # Each mode has a unique task embedding that is prepended to the context
        # Only create task embedding if there are multiple modes
        num_modes = len(self.training_modes)
        if num_modes > 1:
            self.task_embedding = nn.Embedding(num_modes, cfg.embedding_dim)
            logging.info(f"Created task embedding with {num_modes} modes, embedding_dim={cfg.embedding_dim}")
        else:
            self.task_embedding = None
            logging.info(f"Single training mode '{self.training_modes[0].name}', skipping task embedding")

        if self.use_bpe_char_tokenizer:
            # BPE char tokenizer
            assert len(self.tokenizer.tokenizers) == 1, "BPE char tokenizer should only be used with one tokenizer"
            tokenizer_name = self.tokenizer.tokenizer_names[0]
            tokenizer = self.tokenizer.tokenizers[tokenizer_name]
            subword_vocab = tokenizer.get_vocab()
            # special tokens will be stored as it is in the char_vocab
            # Each special token will only be mapped to one char id
            special_vocab = {
                '<BOS>': self.bos_id,
                '<EOS>': self.eos_id,
                '<CFG_UNK>': self.cfg_unk_token_id,
            }
            if self.enable_phoneme_text_input:
                for phoneme_token_id in range(self.text_phoneme_vocab_size):
                    special_vocab[f'<TEXT_PHONEME_{phoneme_token_id}>'] = (
                        self.text_phoneme_token_offset + phoneme_token_id
                    )
            if cfg.get("use_multiturn_dataset", False):
                special_vocab["<INTERRUPTION>"] = self.interruption_token_id

            self.cas_encoder = CharAwareSubwordEncoder(
                d_embed=cfg.embedding_dim,
                llm_tokenizer_vocab=subword_vocab,
                subword_padding_idx=self.tokenizer.pad,
                special_vocab=special_vocab,
            )

        if self.disable_subword_embedding and not hasattr(self, 'cas_encoder'):
            raise ValueError("`disable_subword_embedding=True` requires CAS encoder initialization.")

        # Keep the parallel audio head as the backbone auxiliary training objective.
        if self.audio_embedding_dim != cfg.hidden_dim:
            self.audio_out_projection = nn.Linear(cfg.hidden_dim, self.audio_embedding_dim)
        else:
            self.audio_out_projection = nn.Identity()
        self.final_proj = nn.Linear(
            self.audio_embedding_dim,
            self.num_audio_codebooks * self.num_all_tokens_per_codebook * self.frame_stacking_factor,
        )

        prediction_schedule = cfg.get('acoustic_codes_predictor_schedule', None)
        if prediction_schedule is None:
            raise ValueError("NemotronTTS v2 requires acoustic_codes_predictor_schedule")
        total_audio_codes = self.num_audio_codebooks * self.frame_stacking_factor
        if sum(prediction_schedule) != total_audio_codes:
            raise ValueError(
                f"acoustic_codes_predictor_schedule predicts {sum(prediction_schedule)} codes, "
                f"expected {total_audio_codes}"
            )
        self.acoustic_codes_predictor = AcousticCodesPredictor(
            backbone_config=self.decoder.config,
            embed_codes=self.embed_audio_tokens,
            num_audio_codebooks=total_audio_codes,
            audio_eos_id=self.audio_eos_id,
            mask_token_id=self.mask_token_id,
            codebook_size=self.codebook_size,
            prediction_schedule=prediction_schedule,
            n_layers=cfg.get('acoustic_codes_predictor_n_layers', 1),
            intermediate_size=cfg.get('acoustic_codes_predictor_intermediate_size'),
        )
        init_aligned_text_head(self, cfg)
        self.timestamp_head_config = dict(cfg.get('timestamp_head', {}) or {})
        if self.use_timestamp_head:
            self.timestamp_head = TimestampHead(
                hidden_size=self.decoder.config.hidden_size,
                projection_size=self.timestamp_head_config.get('projection_size', 128),
                pos_weight=self.timestamp_head_config.get('pos_weight', 1.0),
                local_count_loss=self.timestamp_head_config.get('local_count_loss'),
                cumulative_count_loss=self.timestamp_head_config.get('cumulative_count_loss'),
            )
        self.ctc_timestamp_head_config = dict(cfg.get('ctc_timestamp_head', {}) or {})
        if self.use_ctc_timestamp_head:
            self._init_ctc_timestamp_head()
        self.tts_ctc_head_config = dict(cfg.get('tts_ctc_head', {}) or {})
        if self.use_asr_word_start_attention or self.use_attention_readout:
            if self.frame_stacking_factor != 1:
                raise ValueError('ASR attention supervision requires frame_stacking_factor=1')
            self.tts_ctc_tokenizer = TTSCtcTokenizer(self.tokenizer, self.text_conditioning_tokenizer_name)
        if self.use_tts_ctc_head:
            if self.frame_stacking_factor != 1:
                raise ValueError('The TTS CTC head requires frame_stacking_factor=1')
            self.tts_ctc_tokenizer = TTSCtcTokenizer(self.tokenizer, self.text_conditioning_tokenizer_name)
            self.tts_ctc_head_config['frame_seconds'] = self.codec_model_samples_per_frame / self.sample_rate / 2
            self.tts_ctc_head = CTCTimestampHead(
                hidden_size=self.decoder.config.hidden_size,
                vocab_size=len(self.tokenizer.tokens) + 1,
                blank_id=len(self.tokenizer.tokens),
                projection_size=self.tts_ctc_head_config.get('projection_size', 256),
                chunk_size=self.tts_ctc_head_config.get('chunk_size', 128),
                distillation_weight=0.0,
            )
        self._init_attention_readout(cfg)
        self._init_eos_head(cfg)

    def _init_eos_head(self, cfg):
        """Add an optional pointwise stop classifier without changing synthesis initialization."""
        self.eos_head_config = dict(cfg.get('eos_head') or {})
        if not self.use_eos_head:
            if self.eos_head_config.get('use_for_stopping', False):
                raise ValueError('eos_head.use_for_stopping requires use_eos_head=true')
            return
        defaults = dict(
            hidden_dim=128,
            initial_probability=0.00625,
            detach_inputs=True,
            loss_weight=1.0,
            pos_weight=20.0,
            use_for_stopping=False,
            threshold=0.5,
        )
        unknown = self.eos_head_config.keys() - defaults.keys()
        if unknown:
            raise ValueError(f'Unknown eos_head options: {sorted(unknown)}')
        settings = {**defaults, **self.eos_head_config}
        for name in ('detach_inputs', 'use_for_stopping'):
            if type(settings[name]) is not bool:
                raise ValueError(f'eos_head.{name} must be a boolean')
        if type(settings['hidden_dim']) is not int or settings['hidden_dim'] < 1:
            raise ValueError('eos_head.hidden_dim must be a positive integer')
        for name in ('initial_probability', 'loss_weight', 'pos_weight', 'threshold'):
            value = settings[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'eos_head.{name} must be finite')
            settings[name] = float(value)
        if settings['loss_weight'] < 0 or settings['pos_weight'] <= 0:
            raise ValueError('eos_head.loss_weight must be nonnegative and pos_weight must be positive')
        for name in ('initial_probability', 'threshold'):
            if not 0.0 < settings[name] < 1.0:
                raise ValueError(f'eos_head.{name} must be strictly between zero and one')
        if self.frame_stacking_factor != 1:
            raise ValueError('The frame-level EOS head requires frame_stacking_factor=1')
        self.eos_head_config = settings
        self._eos_head_weights_restored = False
        # A new auxiliary head must not shift the generator's initialization or
        # the following training/sampling RNG stream when restoring old weights.
        default_device = torch.get_default_device()
        rng_devices = []
        if default_device.type == 'cuda':
            rng_devices = [default_device.index if default_device.index is not None else torch.cuda.current_device()]
        with torch.random.fork_rng(devices=rng_devices):
            self.eos_head = EOSHead(
                self.decoder.config.hidden_size,
                hidden_dim=settings['hidden_dim'],
                initial_probability=settings['initial_probability'],
            )

    def _init_attention_readout(self, cfg):
        """Construct a passive readout over every main-backbone attention head."""
        self.attention_readout_config = dict(cfg.get('attention_readout') or {})
        freeze_tts = self.attention_readout_config.get('freeze_tts', False)
        if type(freeze_tts) is not bool:
            raise ValueError('attention_readout.freeze_tts must be a boolean')
        if not getattr(self, 'use_attention_readout', False):
            if freeze_tts:
                raise ValueError('attention_readout.freeze_tts requires use_attention_readout=true')
            return
        defaults = dict(
            detach_inputs=True,
            detach_until_step=None,
            freeze_tts=False,
            hidden_size=144,
            readout_type='pointwise',
            encoder_layers=2,
            encoder_kernel_size=3,
            loss_weight=0.1,
            query_chunk_size=128,
            use_qk_adapters=False,
            use_attended_values=False,
            use_attention_composition=False,
            composition_num_routes=4,
            use_context_conditioning=False,
            context_hidden_size=32,
            use_language_conditioning=False,
            languages=[],
            query_hidden_size=144,
            key_hidden_size=16,
            word_mask=dict(
                enabled=False, start_band_width=0.5, band_width=1.0, look_back_tokens=1, look_ahead_tokens=1
            ),
            boundary_head=dict(enabled=False, projection_size=128, pos_weight=3.0, loss_weight=0.1),
            blank_alignment=dict(
                enabled=False, boundary_tolerance_frames=1.0, min_silence_frames=3, monotonic_loss_weight=1.0
            ),
        )
        unknown = self.attention_readout_config.keys() - defaults.keys()
        if unknown:
            raise ValueError(f'Unknown attention_readout options: {sorted(unknown)}')
        settings = {**defaults, **self.attention_readout_config}
        word_mask = settings['word_mask']
        if not isinstance(word_mask, (dict, DictConfig)):
            raise ValueError('attention_readout.word_mask must be a mapping')
        unknown = word_mask.keys() - defaults['word_mask'].keys()
        if unknown:
            raise ValueError(f'Unknown attention_readout.word_mask options: {sorted(unknown)}')
        word_mask = {**defaults['word_mask'], **word_mask}
        if type(word_mask['enabled']) is not bool:
            raise ValueError('attention_readout.word_mask.enabled must be a boolean')
        for name in ('start_band_width', 'band_width'):
            value = word_mask[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f'attention_readout.word_mask.{name} must be finite and positive')
        for name in ('look_back_tokens', 'look_ahead_tokens'):
            if type(word_mask[name]) is not int or word_mask[name] < 0:
                raise ValueError(f'attention_readout.word_mask.{name} must be a nonnegative integer')
        settings['word_mask'] = word_mask
        boundary = settings['boundary_head']
        if not isinstance(boundary, (dict, DictConfig)):
            raise ValueError('attention_readout.boundary_head must be a mapping')
        unknown = boundary.keys() - defaults['boundary_head'].keys()
        if unknown:
            raise ValueError(f'Unknown attention_readout.boundary_head options: {sorted(unknown)}')
        boundary = {**defaults['boundary_head'], **boundary}
        if type(boundary['enabled']) is not bool:
            raise ValueError('attention_readout.boundary_head.enabled must be a boolean')
        if type(boundary['projection_size']) is not int or boundary['projection_size'] < 1:
            raise ValueError('attention_readout.boundary_head.projection_size must be a positive integer')
        for name in ('pos_weight', 'loss_weight'):
            value = boundary[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
                or (name == 'pos_weight' and value == 0)
            ):
                raise ValueError(
                    f'attention_readout.boundary_head.{name} must be finite and '
                    f'{"positive" if name == "pos_weight" else "nonnegative"}'
                )
        settings['boundary_head'] = boundary
        blank = settings['blank_alignment']
        if not isinstance(blank, (dict, DictConfig)):
            raise ValueError('attention_readout.blank_alignment must be a mapping')
        unknown = blank.keys() - defaults['blank_alignment'].keys()
        if unknown:
            raise ValueError(f'Unknown attention_readout.blank_alignment options: {sorted(unknown)}')
        blank = {**defaults['blank_alignment'], **blank}
        if type(blank['enabled']) is not bool:
            raise ValueError('attention_readout.blank_alignment.enabled must be a boolean')
        for name in ('boundary_tolerance_frames', 'monotonic_loss_weight'):
            value = blank[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f'attention_readout.blank_alignment.{name} must be finite and nonnegative')
        if type(blank['min_silence_frames']) is not int or blank['min_silence_frames'] < 1:
            raise ValueError('attention_readout.blank_alignment.min_silence_frames must be a positive integer')
        if blank['enabled'] and settings['detach_inputs'] is not True:
            raise ValueError('attention_readout.blank_alignment requires detach_inputs=true')
        if blank['enabled'] and word_mask['enabled']:
            raise ValueError('attention_readout.blank_alignment and word_mask are alternative loss modes')
        settings['blank_alignment'] = blank
        if blank['enabled'] and 'blank_threshold' not in (cfg.get('timestamp_config') or {}):
            self.timestamp_config = resolve_timestamp_config(
                dict(getattr(self, 'timestamp_config', {}), blank_threshold=0.5)
            )
        if settings['readout_type'] not in ('pointwise', 'causal_encoder'):
            raise ValueError('attention_readout.readout_type must be pointwise or causal_encoder')
        for name in (
            'detach_inputs',
            'use_qk_adapters',
            'use_attended_values',
            'use_attention_composition',
            'use_context_conditioning',
            'use_language_conditioning',
        ):
            if type(settings[name]) is not bool:
                raise ValueError(f'attention_readout.{name} must be a boolean')
        detach_until_step = settings['detach_until_step']
        if detach_until_step is not None:
            if type(detach_until_step) is not int or detach_until_step < 0:
                raise ValueError('attention_readout.detach_until_step must be a nonnegative integer or null')
            if not settings['detach_inputs'] or freeze_tts:
                raise ValueError(
                    'attention_readout.detach_until_step requires detach_inputs=true and freeze_tts=false'
                )
            if blank['enabled']:
                raise ValueError('attention_readout.detach_until_step is incompatible with blank_alignment')
        if not isinstance(settings['languages'], (list, tuple, ListConfig)):
            raise ValueError('attention_readout.languages must be a list of language codes')
        for name in (
            'hidden_size',
            'query_chunk_size',
            'query_hidden_size',
            'key_hidden_size',
            'context_hidden_size',
            'composition_num_routes',
            'encoder_layers',
            'encoder_kernel_size',
        ):
            if type(settings[name]) is not int or settings[name] < 1:
                raise ValueError(f'attention_readout.{name} must be a positive integer')
        weight = settings['loss_weight']
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
            raise ValueError('attention_readout.loss_weight must be finite and nonnegative')
        if freeze_tts and weight == 0 and not (boundary['enabled'] and boundary['loss_weight'] > 0):
            raise ValueError('attention_readout.freeze_tts requires a positive readout or boundary loss weight')
        layers = sum(kind == 'attention' for kind in self.decoder.config.layers_block_type)
        self.attention_readout_config = settings
        # Auxiliary initialization must not change the TTS initialization/dropout RNG sequence.
        with torch.random.fork_rng(devices=[]):
            self.attention_readout = AttentionReadout(
                layers,
                self.decoder.config.num_attention_heads,
                settings['hidden_size'],
                query_chunk_size=settings['query_chunk_size'],
                qk_adapters=settings['use_qk_adapters'],
                head_dim=self.decoder.config.head_dim,
                query_hidden_size=settings['query_hidden_size'],
                key_hidden_size=settings['key_hidden_size'],
                use_attended_values=settings['use_attended_values'],
                use_attention_composition=settings['use_attention_composition'],
                composition_num_routes=settings['composition_num_routes'],
                use_context_conditioning=settings['use_context_conditioning'],
                context_dim=self.cfg.embedding_dim if settings['use_context_conditioning'] else None,
                context_hidden_size=settings['context_hidden_size'],
                use_language_conditioning=settings['use_language_conditioning'],
                languages=tuple(settings['languages']),
                readout_type=settings['readout_type'],
                encoder_layers=settings['encoder_layers'],
                encoder_kernel_size=settings['encoder_kernel_size'],
                boundary_head=boundary,
            )

    def _init_ctc_timestamp_head(self):
        """Package the teacher tokenizer and construct a causal, frame-local CTC head."""
        from nemo.collections.tts.modules.nemotron_tts.v2.nemotron_asr_aligner import load_ctc_timestamp_tokenizer

        config = self.ctc_timestamp_head_config
        if self.frame_stacking_factor != 1:
            raise ValueError('The CTC timestamp head requires frame_stacking_factor=1')
        if config.get('tokenizer_model'):
            config['tokenizer_model'] = self.register_artifact(
                'ctc_timestamp_head.tokenizer_model', config['tokenizer_model']
            )
        tokenizer, metadata = load_ctc_timestamp_tokenizer(config)
        frame_seconds = self.codec_model_samples_per_frame / self.sample_rate
        if not np.isclose(frame_seconds, 2 * metadata['frame_seconds']):
            raise ValueError('The CTC timestamp head requires an 80 ms codec frame and 40 ms teacher outputs')
        proto = metadata.pop('model_proto')
        if not config.get('tokenizer_model'):
            self._ctc_tokenizer_directory = tempfile.TemporaryDirectory(prefix='nemo_ctc_tokenizer_')
            path = Path(self._ctc_tokenizer_directory.name) / 'tokenizer.model'
            path.write_bytes(proto)
            with open_dict(self.cfg):
                self.cfg.ctc_timestamp_head = config
            config['tokenizer_model'] = self.register_artifact('ctc_timestamp_head.tokenizer_model', str(path))
        config.update(metadata)
        with open_dict(self.cfg):
            self.cfg.ctc_timestamp_head = config
        self.ctc_timestamp_tokenizer = tokenizer
        self.ctc_timestamp_head = CTCTimestampHead(
            hidden_size=self.decoder.config.hidden_size,
            vocab_size=metadata['num_classes'],
            blank_id=metadata['blank_id'],
            projection_size=config.get('projection_size', 256),
            chunk_size=config.get('chunk_size', 128),
            ctc_weight=config.get('ctc_weight', 1.0),
            distillation_weight=config.get('distillation_weight', 1.0),
        )

    @property
    def codec_sil_codes(self):
        """Return the representative silence codes in the active codec codebook space."""
        return self._codec_sil_codes_buffer

    @property
    def codec_sil_codes_unconverted(self):
        """Return the representative silence codes in the original codec codebook space."""
        return self._codec_sil_codes_buffer_unconverted

    def restore_from_pretrained_checkpoint(self, checkpoint_path):
        """
        Loads model weights a pretrained checkpoint file, supporting partial loading from safetensor and PyTorch formats.

        Args:
            checkpoint_path (str): Path to checkpoint file.

        Returns:
            None. The model is updated in-place.
        """
        if checkpoint_path is not None:
            if '.nemo' in checkpoint_path:
                with tempfile.TemporaryDirectory() as tmpdir:
                    SaveRestoreConnector._unpack_nemo_file(checkpoint_path, tmpdir)
                    checkpoint_path = f"{tmpdir}/model_weights.ckpt"
                    checkpoint_state = torch.load(checkpoint_path, map_location='cpu')
            else:
                checkpoint_state = torch.load(checkpoint_path, map_location='cpu')
            checkpoint_state = set_model_dict_for_partial_init(
                checkpoint_state, self.state_dict(), allow_partial_copy=True
            )

            self.load_state_dict(checkpoint_state, strict=True)
            logging.info(f"Model restored from the checkpoint: {checkpoint_path} !")

    def restore_from_text_pretrained_checkpoint(
        self,
        checkpoint_dir: str,
        *,
        layer_indices: Optional[Sequence[int]] = None,
        expert_indices: Optional[Sequence[int]] = None,
        use_shared_experts: bool = False,
    ) -> Dict[str, Any]:
        """Initialize the complete native backbone from selected HF layers and experts.

        ``layer_indices`` maps target layers to source layers. ``expert_indices``
        selects the same source experts and router rows in every retained MoE.
        ``use_shared_experts`` initializes dense FFNs from source shared FFNs.
        All target tensors must match; source-only tensors are discarded. Only
        selected safetensors shards are read, on CPU, before any weights change.
        """
        from safetensors import safe_open

        checkpoint_dir = Path(checkpoint_dir)
        source_config = json.loads((checkpoint_dir / 'config.json').read_text())
        source_config = source_config.get('llm_config', source_config)
        config = self.decoder.config
        source_types = source_config.get('layers_block_type')
        if source_types is None:
            types = {'M': 'mamba', 'E': 'moe', '-': 'mlp', '*': 'attention'}
            source_types = [types[c] for c in source_config['hybrid_override_pattern']]
        target_types = config.layers_block_type
        layer_indices = list(range(len(target_types))) if layer_indices is None else list(layer_indices)
        if (
            len(layer_indices) != len(target_types)
            or any(type(i) is not int or not 0 <= i < len(source_types) for i in layer_indices)
            or layer_indices != sorted(set(layer_indices))
        ):
            raise ValueError('layer_indices must select one unique, ordered source layer per target layer')
        for target_type, source_index in zip(target_types, layer_indices):
            source_type = source_types[source_index]
            if target_type != source_type and not (
                use_shared_experts and target_type == 'mlp' and source_type == 'moe'
            ):
                raise ValueError(
                    f'Incompatible layer types: source {source_index}={source_type}, target={target_type}'
                )
        semantic_keys = [
            'hidden_size',
            'num_attention_heads',
            'num_key_value_heads',
            'head_dim',
            'mamba_num_heads',
            'mamba_head_dim',
            'ssm_state_size',
            'n_groups',
            'conv_kernel',
            'mamba_hidden_act',
            'use_bias',
            'use_conv_bias',
            'attention_bias',
            'layer_norm_epsilon',
        ]
        if any(t in ('mlp', 'moe') for t in target_types):
            semantic_keys += ['mlp_hidden_act', 'mlp_bias']
        if 'moe' in target_types:
            semantic_keys += ['norm_topk_prob', 'routed_scaling_factor']
        for key in semantic_keys:
            source_value = source_config.get(key, getattr(config, key))
            if key == 'head_dim' and source_value is None:
                source_value = source_config['hidden_size'] // source_config['num_attention_heads']
            if source_value != getattr(config, key):
                raise ValueError(f'Incompatible {key}: source={source_value}, target={getattr(config, key)}')
        if 'moe' in target_types:
            expert_indices = list(range(config.n_routed_experts)) if expert_indices is None else list(expert_indices)
            if (
                len(expert_indices) != config.n_routed_experts
                or len(set(expert_indices)) != len(expert_indices)
                or any(type(i) is not int or not 0 <= i < source_config['n_routed_experts'] for i in expert_indices)
            ):
                raise ValueError('expert_indices must select one unique source expert per target expert')
        elif expert_indices is not None:
            raise ValueError('expert_indices requires target MoE layers')

        index_path = checkpoint_dir / 'model.safetensors.index.json'
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text())['weight_map']
        else:
            with safe_open(checkpoint_dir / 'model.safetensors', framework='pt', device='cpu') as shard:
                weight_map = dict.fromkeys(shard.keys(), 'model.safetensors')
        suffix = 'layers.0.norm.weight'
        prefixes = [key[: -len(suffix)] for key in weight_map if key.endswith(suffix)]
        backbone_prefixes = [prefix for prefix in prefixes if prefix.endswith('backbone.')]
        prefixes = backbone_prefixes or prefixes
        if len(prefixes) != 1:
            raise ValueError(f'Expected one Nemotron backbone prefix, found {prefixes}')
        prefix = prefixes[0]
        target_state = self.decoder.state_dict()
        requests = {}
        selected_source = set()
        for target_key in target_state:
            parts = target_key.split('.')
            rows = None
            if parts[0] == 'layers':
                target_index = int(parts[1])
                parts[1] = str(layer_indices[target_index])
                if target_types[target_index] == 'moe':
                    if parts[2:4] == ['mixer', 'experts']:
                        parts[4] = str(expert_indices[int(parts[4])])
                    elif parts[2:4] == ['mixer', 'gate']:
                        rows = expert_indices
                elif target_types[target_index] == 'mlp' and source_types[layer_indices[target_index]] == 'moe':
                    if parts[2] == 'mixer':
                        parts.insert(3, 'shared_experts')
            source_key = prefix + '.'.join(parts)
            if source_key not in weight_map:
                raise ValueError(f'Missing pretrained backbone tensor for {target_key}: {source_key}')
            requests.setdefault(weight_map[source_key], []).append((target_key, source_key, rows))
            selected_source.add(source_key)

        restored = {}
        inspected_source_parameters = {}
        source_backbone = {
            key
            for key in weight_map
            if key.startswith(prefix + 'layers.') or key.startswith(prefix + 'norm_f.') or key in selected_source
        }
        for shard_name, tensors in requests.items():
            relative_path = Path(shard_name)
            if relative_path.is_absolute() or '..' in relative_path.parts:
                raise ValueError(f'Checkpoint shard is outside checkpoint_dir: {shard_name}')
            shard_path = checkpoint_dir / relative_path
            if not shard_path.is_file():
                raise FileNotFoundError(shard_path)
            with safe_open(shard_path, framework='pt', device='cpu') as shard:
                shard_keys = set(shard.keys())
                for key in source_backbone.intersection(shard_keys):
                    if not key.endswith('e_score_correction_bias'):
                        inspected_source_parameters[key] = math.prod(shard.get_slice(key).get_shape())
                for target_key, source_key, rows in tensors:
                    if source_key not in shard_keys:
                        raise ValueError(f'Indexed tensor {source_key} is absent from {shard_name}')
                    shape = list(shard.get_slice(source_key).get_shape())
                    if rows is not None:
                        if not shape or max(rows, default=-1) >= shape[0]:
                            raise ValueError(f'Invalid router rows for {source_key}')
                        shape[0] = len(rows)
                    if tuple(shape) != tuple(target_state[target_key].shape):
                        raise ValueError(
                            f'Incompatible tensor {target_key}: source={tuple(shape)}, '
                            f'target={tuple(target_state[target_key].shape)}'
                        )
                    tensor = shard.get_tensor(source_key)
                    restored[target_key] = tensor if rows is None else tensor[rows]

        parameters = sum(parameter.numel() for parameter in self.decoder.parameters())
        source_parameter_keys = {key for key in source_backbone if not key.endswith('e_score_correction_bias')}
        dropped_parameters = None
        if source_parameter_keys.issubset(inspected_source_parameters):
            dropped_parameters = sum(inspected_source_parameters.values()) - parameters
        report = dict(
            loaded_parameters=parameters,
            total_parameters=parameters,
            loaded_tensors=len(restored),
            dropped_source_parameters=dropped_parameters,
            dropped_source_tensors=len(source_backbone - selected_source),
            layer_indices=layer_indices,
            expert_indices=expert_indices,
        )
        restored = set_model_dict_for_partial_init(restored, target_state, allow_partial_copy=False)
        self.decoder.load_state_dict(restored, strict=True)
        logging.info(
            f'Text-pretrained backbone restored from {checkpoint_dir}: {parameters:,}/{parameters:,} parameters '
            f'in {len(restored)} tensors; dropped source backbone parameters={dropped_parameters}, '
            f'dropped tensors={report["dropped_source_tensors"]}. '
            f'Source layers={layer_indices}; source experts={expert_indices}; shared FFNs={use_shared_experts}.'
        )
        return report

    def _apply(self, fn, recurse=True):
        """Keep acoustic and evaluation modules in FP32 during precision conversion."""
        protected = set(self._get_state_dict_keys_to_exclude()) | {'_codec_converter', 'text_aligner'}

        def fp32(tensor):
            converted = fn(tensor)
            if converted.is_floating_point() and converted.dtype != torch.float32:
                return tensor.to(device=converted.device, dtype=torch.float32)
            return converted

        if recurse:
            for name, module in self.named_children():
                module._apply(fp32 if name in protected else fn)
        return super()._apply(fn, recurse=False)

    def _generate_codec_silence_buffer(self):
        """Generate and cache representative codec tokens for a silent waveform."""
        codec_device = next(self._codec_model.parameters()).device

        audio = torch.zeros(1, 5 * self.sample_rate, dtype=torch.float32, device=codec_device)
        audio_len = torch.tensor([audio.size(-1)], dtype=torch.long, device=codec_device)

        with torch.no_grad():
            sil_codes_raw, sil_codes_lens = self._codec_helper.audio_to_codes(audio, audio_len)

            frames_raw = sil_codes_raw[0].transpose(0, 1)
            combos_raw = [tuple(frame.tolist()) for frame in frames_raw]
            most_common_raw, _ = Counter(combos_raw).most_common(1)[0]
            sil_tensor_unconverted = torch.tensor(most_common_raw, device=codec_device, dtype=torch.long)

            if self._codec_converter is not None:
                with fp32_precision():
                    sil_codes_conv = self._codec_converter.convert_original_to_new(
                        audio_tokens=sil_codes_raw, audio_lens=sil_codes_lens
                    ).long()
                frames_conv = sil_codes_conv[0].transpose(0, 1)
                combos_conv = [tuple(frame.tolist()) for frame in frames_conv]
                most_common_conv, _ = Counter(combos_conv).most_common(1)[0]
                sil_tensor_converted = torch.tensor(most_common_conv, device=codec_device, dtype=torch.long)
            else:
                sil_tensor_converted = sil_tensor_unconverted.clone()

        if not hasattr(self, "_codec_sil_codes_buffer"):
            self.register_buffer("_codec_sil_codes_buffer", sil_tensor_converted, persistent=False)
            self.register_buffer("_codec_sil_codes_buffer_unconverted", sil_tensor_unconverted, persistent=False)
        else:
            self._codec_sil_codes_buffer.copy_(sil_tensor_converted)
            self._codec_sil_codes_buffer_unconverted.copy_(sil_tensor_unconverted)

    def streaming_prefill(
        self,
        state: StreamingState,
        text_tokens: torch.Tensor,  # (B, T) or (B,)
        user_audio_channel_embedding: torch.Tensor = None,
        use_inference_mode: bool = True,
    ) -> StreamingState:
        """Prefill the streaming cache with text and silent audio profile frames.

        Args:
            state: Mutable streaming state to update.
            text_tokens: Text tokens shaped ``(B, T)`` or ``(B,)``.
            user_audio_channel_embedding: Optional user-speech conditioning embeddings.
            use_inference_mode: Whether to run under ``torch.inference_mode`` instead
                of ``torch.no_grad``.

        Returns:
            The updated streaming state.
        """
        self.reset_timestamp_turn(state)
        grad_ctx = torch.inference_mode if use_inference_mode else torch.no_grad
        with grad_ctx():
            if text_tokens.dim() == 1:
                text_tokens = text_tokens[:, None]

            B, T = text_tokens.shape
            device = state.config.device
            text_tokens = text_tokens.to(device)

            # -----------------------
            # TEXT CHANNEL
            # -----------------------
            text_emb = self.embed_text_tokens(
                text_tokens, text_lens=None, is_multiturn=self.cfg.get("use_multiturn_dataset", False)
            )
            if self.cfg.get("use_multiturn_dataset", False):
                text_emb[text_tokens == self.pad_id] = 0.0

            # -----------------------
            # AUDIO CHANNEL: previous-token input during profile
            # -----------------------
            C = self.num_audio_codebooks
            S = self.frame_stacking_factor

            sil_codes = self.codec_sil_codes.to(device=device, dtype=torch.long)  # (C,)

            # Keep all_predictions as real silence so decoded waveform has silence during profile.
            sil_codes_unstacked = sil_codes.view(1, C, 1).expand(B, C, T * S).contiguous()

            if self.cfg.get("use_user_speaking_token", False):
                # Match training: during non-agent/user-speaking regions, the audio INPUT token
                # is audio_user_speaking_id.
                profile_audio_stacked = torch.full(
                    (B, C * S, T),
                    self.audio_user_speaking_id,
                    dtype=torch.long,
                    device=device,
                )
            else:
                profile_audio_stacked, _ = self.stack_codes(
                    sil_codes_unstacked,
                    torch.full((B,), T * S, dtype=torch.long, device=device),
                    bos_id=self.audio_bos_id,
                    eos_id=self.audio_eos_id,
                    stacking_factor=S,
                    num_codebooks=C,
                )  # (B, C*S, T)

            if T > 0:
                profile_audio_stacked = profile_audio_stacked.clone()
                profile_audio_stacked[:, :, 0] = (
                    self.audio_bos_id if state.last_audio_codes is None else state.last_audio_codes
                )
            audio_emb = self.embed_audio_tokens(profile_audio_stacked)

            # Match training channel sum: text + audio profile-token/silence input.
            combined_emb = text_emb + audio_emb

            user_audio_cond_emb = None
            if self.cfg.get("condition_on_user_speech", False) and user_audio_channel_embedding is not None:
                user_audio_cond_emb = user_audio_channel_embedding.to(
                    device=combined_emb.device,
                    dtype=combined_emb.dtype,
                )
                combined_emb = combined_emb + user_audio_cond_emb

            # -----------------------
            # CFG handling
            # -----------------------
            if state.config.use_cfg:
                inputs_embeds = torch.cat([combined_emb, audio_emb], dim=0)
            else:
                inputs_embeds = combined_emb

            # -----------------------
            # KV CACHE EXTENSION
            # -----------------------
            cache_position = torch.arange(
                state.cache_seq_len,
                state.cache_seq_len + T,
                device=device,
            )

            out = self.forward(
                inputs_embeds=inputs_embeds,
                attention_mask=None,
                use_cache=True,
                past_key_values=state.past_key_values,
                cache_position=cache_position,
            )

            state.past_key_values = out.past_key_values
            state.cache_seq_len += T
            state.last_hidden = out.last_hidden_state
            self._advance_acoustic_codes_predictor(state, frames=T)

            # Advance logical streams consumed by this profile prefill.
            state.text_tokens_seen += T
            state.audio_steps += T

            # Make the next normal streaming_step continue from silence, not AUDIO_BOS.
            state.all_predictions.append(
                sil_codes_unstacked
            )  # keep silence so that in the target audio user will be silence
            if state.all_aligned_text_predictions is not None:
                padding = torch.full((B, T), self.pad_id, dtype=torch.long, device=device)
                state.all_aligned_text_predictions.extend(padding.unbind(dim=1))
            if state.all_timestamp_predictions is not None:
                padding = torch.full((B, T), IGNORE_INDEX, dtype=torch.long, device=device)
                state.all_timestamp_predictions.extend(padding.unbind(dim=1))
            self._record_ctc_timestamp_predictions(state, frames=T)
            if self.cfg.get("use_user_speaking_token", False):
                state.last_audio_codes = torch.full(
                    (B, C * S),
                    self.audio_user_speaking_id,
                    dtype=torch.long,
                    device=device,
                )
            else:
                state.last_audio_codes = profile_audio_stacked[:, :, -1].contiguous()

            return state

    def _get_state_dict_keys_to_exclude(self) -> List[str]:
        """Return state-dict key substrings that should not be serialized."""
        return [
            '_codec_model',
        ]

    def state_dict(self, destination=None, prefix='', keep_vars=False):
        """Return the model state dictionary after removing excluded components.

        Args:
            destination: Optional destination mapping used by ``torch.nn.Module.state_dict``.
            prefix: Prefix applied to parameter and buffer names.
            keep_vars: Whether returned tensors retain autograd variables.

        Returns:
            Filtered model state dictionary.
        """
        if hasattr(self, '_no_state_dict') and self._no_state_dict:
            return {}
        state_dict = super().state_dict(destination, prefix, keep_vars)
        keys_substrings_to_exclude = self._get_state_dict_keys_to_exclude()
        for key in list(state_dict.keys()):
            if any(substring in key for substring in keys_substrings_to_exclude):
                del state_dict[key]
        return state_dict

    def load_state_dict(self, state_dict, strict=True):
        """Load model parameters while skipping excluded child modules.

        Args:
            state_dict: State dictionary containing model parameters.
            strict: Whether to require an exact key match for the top-level load.
        """
        loaded_eos_head = False
        if getattr(self, 'use_eos_head', False):
            self._eos_head_weights_restored = False
        check_text_embedding_matches_tokenizer(
            state_dict,
            text_embedding=getattr(self, 'text_embedding', None),
            tokenizer=self.tokenizer,
            model_cfg=self.cfg,
        )
        if not strict:
            super().load_state_dict(state_dict, strict=False)
        modules_to_skip = self._get_state_dict_keys_to_exclude()
        for name, child in self.named_children():
            if name in modules_to_skip:
                continue
            if any(param.numel() > 0 for param in child.parameters()):
                new_state_dict = {}
                for key in state_dict.keys():
                    name_with_dot = f"{name}."
                    if key.startswith(name_with_dot):
                        new_state_dict[key[len(name_with_dot) :]] = state_dict[key]
                if (
                    name
                    in {
                        'text_aligner',
                        'aligned_text_head',
                        'timestamp_head',
                        'eos_head',
                        'ctc_timestamp_head',
                        'tts_ctc_head',
                        'attention_readout',
                    }
                    and not new_state_dict
                ):
                    # Auxiliary modules can be introduced when fine-tuning a base TTS checkpoint.
                    logging.info(f'Source TTS weights have no {name}; keeping its configured initialization')
                    continue
                child.load_state_dict(new_state_dict)
                if name == 'eos_head':
                    loaded_eos_head = True
        if getattr(self, 'use_eos_head', False):
            self._eos_head_weights_restored = loaded_eos_head

    def setup_optimizer_param_groups(self):
        """Exclude frozen eval/inference-only models from the optimizer."""
        modules_to_exclude = set(self._get_state_dict_keys_to_exclude())

        excluded_param_ids = set()
        for name, module in self.named_children():
            if name in modules_to_exclude:
                for param in module.parameters():
                    excluded_param_ids.add(id(param))

        trainable_params = [p for p in self.parameters() if id(p) not in excluded_param_ids]
        if getattr(self, 'attention_readout_config', {}).get('freeze_tts', False):
            trainable_params = [p for p in trainable_params if p.requires_grad]

        logging.info(
            f"setup_optimizer_param_groups: {len(trainable_params)} params in optimizer, "
            f"{len(excluded_param_ids)} params excluded (eval models)"
        )

        self._optimizer_param_groups = [{"params": trainable_params}]

    def setup_training_data(self, train_data_config=None):
        """No-op training-data hook for the inference-only base model."""
        pass

    def setup_validation_data(self, val_data_config=None):
        """No-op validation-data hook for the inference-only base model."""
        pass

    def _prepare_codes_for_decode(self, codes, codes_len, min_len=4):
        """Unstack frame-stacked codes and pad short sequences before decoding."""
        if self.frame_stacking_factor > 1 and codes.size(1) == self.num_audio_codebooks * self.frame_stacking_factor:
            codes, codes_len = self.unstack_codes(codes, codes_len, self.frame_stacking_factor)
        if min_len > 0 and codes_len.min() < min_len:
            codes = torch.nn.functional.pad(input=codes, pad=(0, min_len - codes_len.min()), value=0)
            codes_len = torch.where(codes_len < min_len, torch.ones_like(codes_len) * min_len, codes_len)
            codes = codes[:, :, : codes_len.max()]
        return codes, codes_len

    def embed_audio_tokens(self, audio_tokens, codebook_indices=None):
        # audio_tokens: (B, C, T')
        # Add and average the embeddings of the audio tokens across the codebooks
        """Embed and average audio-code tokens across codebook channels.

        Args:
            audio_tokens: Audio token IDs shaped ``(B, C, T)``.
            codebook_indices: Global codebook index for each input channel. Defaults to
                the first ``C`` codebooks.

        Returns:
            Audio embeddings shaped ``(B, T, E)``.
        """
        if codebook_indices is None:
            codebook_indices = tuple(range(audio_tokens.size(1)))
        else:
            codebook_indices = tuple(codebook_indices)
            if len(codebook_indices) != audio_tokens.size(1):
                raise ValueError(
                    f"Received {audio_tokens.size(1)} code channels but {len(codebook_indices)} codebook indices"
                )

        all_codebook_indices = tuple(range(self.num_audio_codebooks * self.frame_stacking_factor))
        if codebook_indices == all_codebook_indices:
            return self._embed_audio_tokens_from_codec_latent(audio_tokens)
        return sum(
            self.embed_audio_codebook(codebook_idx, audio_tokens[:, input_idx, :])
            for input_idx, codebook_idx in enumerate(codebook_indices)
        ) / len(codebook_indices)

    def embed_audio_codebook(self, channel_index: int, codes: torch.Tensor) -> torch.Tensor:
        """Embed one stacked codebook channel through the codec latent projection."""
        num_channels = self.num_audio_codebooks * self.frame_stacking_factor
        if not 0 <= channel_index < num_channels:
            raise ValueError(f"Channel {channel_index} is outside the {num_channels} audio channels")
        is_special = (codes >= self.codebook_size).unsqueeze(-1)

        latent = self._decode_codebook_latent(channel_index // self.frame_stacking_factor, codes)
        latent = latent.masked_fill(is_special, 0.0)
        latent_dim = self.codec_latent_dim
        weight = self.audio_code_projection.weight[:, channel_index * latent_dim : (channel_index + 1) * latent_dim]
        embedded = torch.nn.functional.linear(latent, weight, self.audio_code_projection.bias)

        special = self.audio_special_embeddings(self._special_token_rows(channel_index, codes))
        return embedded + special * is_special

    def _embed_audio_tokens_from_codec_latent(self, audio_tokens: torch.Tensor) -> torch.Tensor:
        """Embed stacked audio tokens through the codec's quantizer latents."""
        num_codebooks = self.num_audio_codebooks
        stacking_factor = self.frame_stacking_factor
        if audio_tokens.size(1) != num_codebooks * stacking_factor:
            raise ValueError(
                f"Expected {num_codebooks * stacking_factor} stacked codebook channels, got {audio_tokens.size(1)}"
            )
        batch_size, _, num_steps = audio_tokens.shape
        audio_tokens = audio_tokens.long()

        codes, _ = self.unstack_codes(audio_tokens, audio_tokens.new_zeros(batch_size), stacking_factor)
        latent = self._decode_codec_latent(codes)
        latent = latent.masked_fill((codes >= self.codebook_size).unsqueeze(-1), 0.0)
        latent = latent.reshape(batch_size, num_codebooks, num_steps, stacking_factor, self.codec_latent_dim)
        latent = latent.permute(0, 2, 1, 3, 4).reshape(batch_size, num_steps, -1)
        embedded = self.audio_code_projection(latent)

        is_special = (audio_tokens >= self.codebook_size).unsqueeze(-1)
        special = self.audio_special_embeddings(self._special_token_rows(self.audio_special_channels, audio_tokens))
        return embedded + (special * is_special).sum(dim=1)

    def _init_codec_latent_audio_embedding(self, cfg: DictConfig):
        """Initialize codec-latent projection and the small special-token table."""
        quantizer = self._audio_code_quantizer
        if not isinstance(quantizer, (FiniteScalarQuantizer, GroupFiniteScalarQuantizer)):
            raise ValueError(
                "`use_codec_latent_audio_embedding` requires an FSQ-based codec quantizer, "
                f"but found {type(quantizer).__name__}"
            )
        if quantizer.num_codebooks != self.num_audio_codebooks:
            raise ValueError(
                f"Codec quantizer has {quantizer.num_codebooks} codebooks, but the model expects "
                f"{self.num_audio_codebooks}"
            )

        num_channels = self.num_audio_codebooks * self.frame_stacking_factor
        self.codec_latent_dim = quantizer.codebook_dim // quantizer.num_codebooks
        self.audio_code_projection = nn.Linear(num_channels * self.codec_latent_dim, cfg.embedding_dim)
        self.audio_special_embeddings = nn.Embedding(num_channels * len(SpecialAudioToken), cfg.embedding_dim)
        self.register_buffer(
            'audio_special_channels', torch.arange(num_channels).view(1, num_channels, 1), persistent=False
        )
        logging.info(
            f"Embedding audio codes from {self.codec_latent_dim}-dim codec latents through a single projection "
            f"instead of {num_channels} embedding tables"
        )

    @property
    def _audio_code_quantizer(self):
        """Return the quantizer whose index space the model's audio codes use."""
        if self._codec_converter is not None:
            return self._codec_converter.vector_quantizer_new
        return self._codec_model.vector_quantizer

    def _special_token_rows(self, channel_index, codes: torch.Tensor) -> torch.Tensor:
        """Map channel-specific special-token IDs to embedding rows."""
        num_special_tokens = len(SpecialAudioToken)
        special_ids = (codes.long() - self.codebook_size).clamp(min=0, max=num_special_tokens - 1)
        return channel_index * num_special_tokens + special_ids

    def _decode_codec_latent(self, codes: torch.Tensor) -> torch.Tensor:
        """Decode all codebooks to per-codebook codec latents."""
        batch_size, num_codebooks, num_frames = codes.shape
        codec_codes = codes.clamp(max=self.codebook_size - 1)
        input_len = torch.full((batch_size,), num_frames, dtype=torch.long, device=codes.device)
        with torch.no_grad(), fp32_precision():
            latent = self._audio_code_quantizer.decode(indices=codec_codes.permute(1, 0, 2), input_len=input_len)
        latent = latent.to(self.audio_code_projection.weight.dtype)
        return latent.reshape(batch_size, num_codebooks, self.codec_latent_dim, num_frames).permute(0, 1, 3, 2)

    def _decode_codebook_latent(self, codebook_index: int, codes: torch.Tensor) -> torch.Tensor:
        """Decode one codebook to codec latents."""
        if not 0 <= codebook_index < self.num_audio_codebooks:
            raise ValueError(f"Codebook {codebook_index} is outside the codec's {self.num_audio_codebooks} codebooks")
        quantizer = self._audio_code_quantizer
        if isinstance(quantizer, GroupFiniteScalarQuantizer):
            quantizer = quantizer.fsqs[codebook_index]
        codec_codes = codes.long().clamp(max=self.codebook_size - 1).reshape(1, -1, 1)
        input_len = torch.ones(codec_codes.size(1), dtype=torch.long, device=codes.device)
        with torch.no_grad(), fp32_precision():
            latent = quantizer.decode(indices=codec_codes, input_len=input_len)
        latent = latent.to(self.audio_code_projection.weight.dtype)
        return latent.reshape(tuple(codes.shape) + (self.codec_latent_dim,))

    def embed_text_tokens(
        self,
        text_tokens: torch.Tensor,
        text_lens: Optional[torch.Tensor] = None,
        is_multiturn: bool = False,
    ) -> torch.Tensor:
        """Embed text tokens using decoder embedding + optional CAS, or CAS-only when configured.

        Args:
            text_tokens: Token ids to embed, shaped ``(B, T)``.
            text_lens: Optional valid token lengths for constructing the CAS mask. Defaults to the full sequence length.
            is_multiturn: When True creates the text_mask based on non text pad ids positions, so that it can support multiturn.
        """
        if text_lens is None:
            text_lens = torch.full(
                (text_tokens.size(0),), text_tokens.size(1), dtype=torch.long, device=text_tokens.device
            )

        if is_multiturn:
            text_mask = text_tokens != self.tokenizer.pad
        else:
            text_mask = get_mask_from_lengths(text_lens)

        if self.disable_subword_embedding:
            return self.cas_encoder(text_tokens, subword_mask=text_mask)

        text_embedded = self.decoder.get_input_embeddings()(text_tokens)
        if self.use_bpe_char_tokenizer:
            cas_embedding = self.cas_encoder(text_tokens, subword_mask=text_mask)
            text_embedded = text_embedded + cas_embedding
        return text_embedded

    def encode_context_audio_embeddings(self, context_audio_embedded: torch.Tensor, context_audio_lens: torch.Tensor):
        """Encode context audio embeddings with the speaker encoder."""
        context_mask = get_mask_from_lengths(context_audio_lens)
        return self.speaker_encoder(context_audio_embedded, context_mask, cond=None, cond_mask=None)['output']

    def embed_phoneme_tokens(self, phoneme_tokens):
        # phoneme_tokens: (B, S, T')
        """Embed and average phoneme tokens across stacked channels.

        Args:
            phoneme_tokens: Phoneme token IDs shaped ``(B, S, T)``.

        Returns:
            Phoneme embeddings shaped ``(B, T, E)``.
        """
        phoneme_embedding = None
        for c in range(phoneme_tokens.size(1)):
            embedding = self.phoneme_embeddings[c](phoneme_tokens[:, c, :])
            if phoneme_embedding is None:
                phoneme_embedding = embedding
            else:
                phoneme_embedding = phoneme_embedding + embedding
        phoneme_embedding = phoneme_embedding / phoneme_tokens.size(1)
        return phoneme_embedding

    def forward(
        self,
        inputs_embeds,
        attention_mask,
        use_cache=False,
        past_key_values=None,
        cache_position=None,
        attention_alignment=None,
        attention_observer=None,
        attention_observer_layer: int | str | None = None,
        attention_readout=None,
    ):
        """Run the configured decoder backend.

        Args:
            inputs_embeds: Input embeddings for the decoder.
            attention_mask: Optional decoder attention mask.
            use_cache: Whether to return and update the key-value cache.
            past_key_values: Optional existing key-value cache.
            cache_position: Optional absolute cache positions used by Nemotron-H.
            attention_alignment: Optional training-time attention alignment request.
            attention_readout: Optional passive all-layer attention evidence request.
            attention_observer: Optional callback receiving the selected attention query and keys.
            attention_observer_layer: Main-backbone attention ordinal or ``middle``. When omitted,
                uses the model's current timestamp configuration.

        Returns:
            Decoder backend output.
        """
        if attention_observer_layer is None:
            attention_observer_layer = self.timestamp_config['layer'] if attention_observer is not None else 'middle'
        return self.decoder(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=use_cache,
            past_key_values=past_key_values,
            cache_position=cache_position,
            attention_alignment=attention_alignment,
            **({'attention_readout': attention_readout} if attention_readout is not None else {}),
            attention_observer=attention_observer,
            attention_observer_layer=attention_observer_layer,
        )

    def configure_timestamps(self, enabled: Optional[bool] = None, **options: Any) -> None:
        """Configure read-only timestamp recording for subsequently created streams."""
        values = dict(self.timestamp_config)
        values.update(options)
        if enabled is not None:
            values['enabled'] = enabled
        self.timestamp_config = resolve_timestamp_config(values)

    def drain_ctc_timestamp_frames(self, state: StreamingState, *, source: str = 'aligner') -> List[dict]:
        """Return new token/blank predictions on the 40 ms grid, without collapsing repeats.

        Frame times are relative to each item's retained audio. These are lexical
        CTC observations, not finalized word timestamps. Draining preserves history.
        """
        if source not in ('aligner', 'tts'):
            raise ValueError("CTC source must be 'aligner' or 'tts'")
        prefix = 'ctc_timestamp' if source == 'aligner' else 'tts_ctc'
        history = getattr(state, f'all_{prefix}_predictions')
        if history is None:
            return []
        start = getattr(state, f'{prefix}_drain_index')
        setattr(state, f'{prefix}_drain_index', len(history))
        if start == len(history):
            return []
        tokens = torch.stack(history[start:], dim=1).detach().cpu()
        probabilities = torch.stack(getattr(state, f'all_{prefix}_probabilities')[start:], dim=1).detach().cpu()
        starts = state.audio_prediction_start_idx.detach().cpu().tolist()
        rows = []
        head_name = 'ctc_timestamp_head' if source == 'aligner' else 'tts_ctc_head'
        interval = getattr(self, f'{head_name}_config')['frame_seconds']
        blank_id = getattr(self, head_name).blank_id
        for sample, first in enumerate(starts):
            if first < 0:
                continue
            for offset in range(tokens.size(1)):
                for subframe in range(2):
                    token = int(tokens[sample, offset, subframe])
                    if token == IGNORE_INDEX:
                        continue
                    frame = 2 * (start + offset - first) + subframe
                    rows.append(
                        dict(
                            batch_index=sample,
                            frame_index=frame,
                            start_seconds=frame * interval,
                            end_seconds=(frame + 1) * interval,
                            token_id=token,
                            probability=float(probabilities[sample, offset, subframe]),
                            is_blank=token == blank_id,
                        )
                    )
        return rows

    def _record_ctc_timestamp_predictions(self, state, needs_audio=None, *, frames=1):
        for prefix, head_name in (('ctc_timestamp', 'ctc_timestamp_head'), ('tts_ctc', 'tts_ctc_head')):
            history = getattr(state, f'all_{prefix}_predictions', None)
            if history is None:
                continue
            shape = (state.config.batch_size, 2)
            if needs_audio is None:
                tokens = torch.full(shape, IGNORE_INDEX, dtype=torch.long, device=state.config.device)
                probabilities = torch.zeros(shape, device=state.config.device)
            else:
                hidden = state.last_hidden[: state.config.batch_size, -1, :]
                probabilities, tokens = getattr(self, head_name)(hidden).float().softmax(-1).max(-1)
                tokens = tokens.masked_fill(~needs_audio[:, None], IGNORE_INDEX)
                probabilities = probabilities.masked_fill(~needs_audio[:, None], 0)
            history.extend([tokens] * frames)
            getattr(state, f'all_{prefix}_probabilities').extend([probabilities] * frames)

    def drain_timestamp_events(
        self, state: StreamingState, batch_indices: Optional[Iterable[int]] = None
    ) -> List[Dict[str, Any]]:
        """Consume start/update/end events immediately after each streaming step."""
        if state.timestamp_session is None:
            return []
        return state.timestamp_session.drain_events(batch_indices)

    def drain_timestamp_frames(
        self, state: StreamingState, batch_indices: Optional[Iterable[int]] = None
    ) -> List[Dict[str, Any]]:
        """Consume causal frame decisions produced by preceding streaming steps.

        Each record describes one emitted decoder audio step and its covered
        codec-frame interval, token assignment, instantaneous confidence, and
        forced status. Call after ``streaming_step`` to process the current
        alignment before requesting the next audio step.
        """
        if state.timestamp_session is None:
            return []
        return state.timestamp_session.drain_frames(batch_indices)

    def get_timestamps(
        self, state: StreamingState, finalize: bool = False, audio_lengths: Optional[torch.Tensor] = None
    ) -> Optional[List[Dict[str, Any]]]:
        """Read per-item snapshots; optional waveform lengths are measured in samples."""
        if state.timestamp_session is None:
            return None
        seconds = None if audio_lengths is None else audio_lengths / self.output_sample_rate
        return state.timestamp_session.snapshots(finalize=finalize, audio_lengths=seconds)

    def get_timestamp_turn_indices(self, state: StreamingState) -> Optional[List[int]]:
        """Read current response ordinals without materializing timestamp history."""
        if state.timestamp_session is None:
            return None
        return state.timestamp_session.get_turn_indices()

    def reset_timestamp_turn(self, state: StreamingState, batch_indices: Optional[Iterable[int]] = None) -> None:
        """Close the previous response before registering a new turn's text keys."""
        if state.timestamp_session is None:
            return
        indices = range(state.config.batch_size) if batch_indices is None else batch_indices
        for row in indices:
            state.timestamp_session.reset_turn(row)
            with torch.inference_mode():
                state.timestamp_turn_counters[row] = 0

    @staticmethod
    def _set_timestamp_languages(state, languages):
        """Update per-row readout languages without changing synthesis conditioning."""
        if languages is None:
            return
        if (
            not isinstance(languages, (list, tuple))
            or len(languages) != state.config.batch_size
            or any(language is not None and not isinstance(language, str) for language in languages)
        ):
            raise ValueError('languages must contain one language code or None per batch item')
        state.timestamp_languages = tuple(languages)

    def _phoneme_content_mask(self, tokens):
        """Identify stacked positions containing an actually embedded content phoneme."""
        controls = {getattr(self.phoneme_tokenizer, name, None) for name in ('pad', 'bos_token_id', 'eos_token_id')}
        valid = torch.ones_like(tokens, dtype=torch.bool)
        for control in controls - {None}:
            valid &= tokens.ne(control)
        content = valid.any(dim=1)
        pad = getattr(self.phoneme_tokenizer, 'pad', None)
        if self.cfg.get('use_multiturn_dataset', False) and pad is not None:
            content &= tokens[:, 0].ne(pad)
        return content

    def _attention_readout_inputs_detached(self):
        settings = self.attention_readout_config
        until_step = settings.get('detach_until_step')
        return settings['detach_inputs'] and (until_step is None or self.global_step < until_step)

    @staticmethod
    def _readout_text_context(context, context_lens, text_lens):
        """Pool the known text suffix of the packed speaker/context prefix."""
        positions = torch.arange(context.size(1), device=context.device)[None]
        ends = context_lens.to(context.device)[:, None]
        starts = ends - text_lens.to(context.device)[:, None]
        mask = (positions >= starts) & (positions < ends)
        with torch.autocast(device_type=context.device.type, enabled=False):
            values = context.detach().float().masked_fill(~mask[:, :, None], 0.0)
            return values.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)

    def _prepare_timestamp_step(self, state, text_tokens, needs_context, force_dropout_text):
        session = state.timestamp_session
        if session is None:
            return
        counters = state.turn_text_tokens_seen
        restarted = counters < state.timestamp_turn_counters
        if text_tokens is not None:
            restarted = restarted | (~needs_context & text_tokens.eq(self.bos_id))
        for row in restarted.nonzero(as_tuple=True)[0].tolist():
            session.reset_turn(row)
        if text_tokens is not None and not force_dropout_text:
            content = (text_tokens >= 0) & (text_tokens < self.bos_id) & text_tokens.ne(self.pad_id)
            eligible = content & ~needs_context & ~state.finished & ~state.text_finished
            for row in eligible.nonzero(as_tuple=True)[0].tolist():
                session.register_text(row, state.cache_seq_len, int(text_tokens[row].item()))

    @staticmethod
    def _sync_timestamp_counters(state):
        if state.timestamp_session is not None:
            state.timestamp_turn_counters.copy_(state.turn_text_tokens_seen)

    def logits_to_audio_codes(self, all_code_logits, audio_codes_lens):
        # all_code_logits: (B, T', num_codebooks * num_tokens_per_codebook)
        # audio_codes_lens: (B,)
        """Convert per-codebook logits to masked argmax audio-code predictions.

        Args:
            all_code_logits: Logits shaped ``(B, T, C * V)``.
            audio_codes_lens: Valid output lengths shaped ``(B,)``.

        Returns:
            Predicted audio codes shaped ``(B, C, T)``.
        """
        all_preds = []
        for idx in range(self.num_audio_codebooks * self.frame_stacking_factor):
            si = idx * self.num_all_tokens_per_codebook
            ei = si + self.num_all_tokens_per_codebook
            codebook_logits = all_code_logits[:, :, si:ei]
            codebook_probs = torch.softmax(codebook_logits, dim=-1)  # (B, T', num_tokens_per_codebook)
            # argmax to get the tokens
            codebook_preds = torch.argmax(codebook_probs, dim=-1)  # (B, T')
            all_preds.append(codebook_preds)

        all_preds = torch.stack(all_preds, dim=1)  # (B, C, T')
        audio_mask = get_mask_from_lengths(audio_codes_lens)
        all_preds = all_preds * audio_mask.unsqueeze(1)

        return all_preds

    def sample_codes_from_logits(
        self, all_code_logits_t, temperature=0.7, topk=80, unfinished_items={}, finished_items={}
    ):
        # all_code_logits_t: (B, num_codebooks * num_tokens_per_codebook), logits at a given timestep
        """Sample one token per audio-code channel from filtered logits.

        Args:
            all_code_logits_t: Per-step logits shaped ``(B, C * V)``.
            temperature: Sampling temperature; non-positive values use argmax.
            topk: Number of highest-logit candidates retained per channel.
            unfinished_items: Batch indices for which EOS must be suppressed.
            finished_items: Batch indices forced to emit EOS.

        Returns:
            Sampled stacked audio-code tokens shaped ``(B, C)``.
        """
        all_preds = []
        for idx in range(self.num_audio_codebooks * self.frame_stacking_factor):
            si = idx * self.num_all_tokens_per_codebook
            ei = si + self.num_all_tokens_per_codebook
            codebook_logits = all_code_logits_t[:, si:ei]  # (B, num_tokens_per_codebook)
            # Replace NaN/inf then clamp to prevent extreme values causing NaN in softmax
            codebook_logits = torch.nan_to_num(codebook_logits, nan=0.0, posinf=100.0, neginf=-100.0)
            codebook_logits = codebook_logits.clamp(min=-100.0, max=100.0)
            for item_idx in unfinished_items:
                codebook_logits[item_idx, self.audio_eos_id] = float('-inf')
            for item_idx in finished_items:
                codebook_logits[item_idx, :] = float('-inf')
                codebook_logits[item_idx, self.audio_eos_id] = 0.0
            codebook_logits_topk = torch.topk(codebook_logits, topk, dim=-1)[0]  # (B, topk)
            indices_to_remove = codebook_logits < codebook_logits_topk[:, -1].unsqueeze(
                -1
            )  # (B, num_tokens_per_codebook)
            codebook_logits_rescored = codebook_logits.clone()
            codebook_logits_rescored[indices_to_remove] = float('-inf')

            if temperature <= 0.0:
                # Argmax sampling for deterministic output
                codebook_preds = codebook_logits_rescored.argmax(dim=-1, keepdim=True)  # (B, 1)
            else:
                codebook_probs = torch.softmax(
                    codebook_logits_rescored / temperature, dim=-1
                )  # (B, num_tokens_per_codebook)
                codebook_preds = torch.multinomial(codebook_probs, 1)  # (B, 1)
            all_preds.append(codebook_preds)
        all_preds = torch.cat(all_preds, dim=1).long()  # (B, num_codebooks)
        return all_preds

    def sample_codes_from_logits_phoneme(self, all_code_logits_t, temperature=0.7, topk=80):
        # all_code_logits_t: (B, phoneme_stacking_factor * phoneme_vocab_size), logits at a given timestep
        """Sample one token per stacked phoneme channel from filtered logits.

        Args:
            all_code_logits_t: Per-step phoneme logits shaped ``(B, S * V)``.
            temperature: Sampling temperature; non-positive values use argmax.
            topk: Number of highest-logit candidates retained per channel.

        Returns:
            Sampled phoneme tokens shaped ``(B, S)``.
        """
        all_preds = []
        for idx in range(self.phoneme_stacking_factor):
            si = idx * self.phoneme_vocab_size
            ei = si + self.phoneme_vocab_size
            codebook_logits = all_code_logits_t[:, si:ei]  # (B, num_tokens_per_codebook)
            # Replace NaN/inf then clamp to prevent extreme values causing NaN in softmax
            codebook_logits = torch.nan_to_num(codebook_logits, nan=0.0, posinf=100.0, neginf=-100.0)
            codebook_logits = codebook_logits.clamp(min=-100.0, max=100.0)
            codebook_logits_topk = torch.topk(codebook_logits, topk, dim=-1)[0]  # (B, topk)
            indices_to_remove = codebook_logits < codebook_logits_topk[:, -1].unsqueeze(
                -1
            )  # (B, num_tokens_per_codebook)
            codebook_logits_rescored = codebook_logits.clone()
            codebook_logits_rescored[indices_to_remove] = float('-inf')

            if temperature <= 0.0:
                # Argmax sampling for deterministic output
                codebook_preds = codebook_logits_rescored.argmax(dim=-1, keepdim=True)  # (B, 1)
            else:
                codebook_probs = torch.softmax(
                    codebook_logits_rescored / temperature, dim=-1
                )  # (B, num_tokens_per_codebook)
                codebook_preds = torch.multinomial(codebook_probs, 1)  # (B, 1)
            all_preds.append(codebook_preds)
        all_preds = torch.cat(all_preds, dim=1).long()  # (B, num_codebooks)
        return all_preds

    def join_embeddings_temporally(
        self,
        embeddings: Sequence[torch.Tensor],  # [ (B, Ti, E), … ]
        lengths: Sequence[torch.Tensor],  # [ (B,), … ]  same order/size as `embeddings`
        pad_embed: torch.Tensor | None = None,  # (E,)  defaults to zeros
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Merges Multiple Embedding sequences into a single Embedding Sequence.

        Args:
            embeddings  : Sequence of tensors, each of shape (B, Ti, E) — batch, time, embedding
            lengths     : Sequence of tensors, each of shape (B,)
            pad_embed   : (E,)  — embedding to use for padding, defaults to zeros

        Returns:
            joined      : (B, max_sum_len, E)  — merged & padded
            out_lengths : (B,)  — total lengths of each batch element after merging
        """
        if len(embeddings) == 0:
            raise ValueError("contexts must be non-empty")

        B, _, E = embeddings[0].shape
        device = embeddings[0].device
        dtype = embeddings[0].dtype

        # 1. compute output sizes
        len_stack = torch.stack(tuple(lengths), dim=0)  # (N, B)
        out_lengths = len_stack.sum(0)
        max_len = int(out_lengths.max())

        if pad_embed is None:
            pad_embed = torch.zeros(E, dtype=dtype, device=device)

        joined = pad_embed.expand(B, max_len, E).clone()  # (B,max_len,E)

        # batch row indices
        batch_rows = torch.arange(B, device=device).unsqueeze(1)  # (B,1)

        # running offset keeps "write cursor" for each row
        offset = torch.zeros(B, dtype=torch.long, device=device)  # (B,)

        for i, (embedding_i, len_i) in enumerate(zip(embeddings, lengths)):
            Ti = embedding_i.shape[1]
            t_idx = torch.arange(Ti, device=device)  # (Ti,)
            mask = t_idx.unsqueeze(0) < len_i.unsqueeze(1)  # (B,Ti)

            # destination columns: offset + t
            dest_cols = offset.unsqueeze(1) + t_idx  # (B,Ti)

            # Assign embedding_i to the correct positions in joined
            # Ensure dtype matches to avoid errors during mixed-precision training
            joined[batch_rows.expand_as(mask)[mask], dest_cols[mask]] = embedding_i[mask].to(joined.dtype)

            # move cursor past this segment
            offset += len_i

        return joined, out_lengths

    def prepare_context_tensors(
        self,
        context_text_tokens: torch.Tensor,
        context_text_tokens_lens: torch.Tensor,
        context_audio_codes: Optional[torch.Tensor] = None,
        context_audio_codes_lens: Optional[torch.Tensor] = None,
        context_audio: Optional[torch.Tensor] = None,
        context_audio_lens: Optional[torch.Tensor] = None,
        precomputed_context_audio_embedding: Optional[torch.Tensor] = None,
        precomputed_context_audio_embedding_lens: Optional[torch.Tensor] = None,
        training_mode: Optional[TrainingMode] = None,
        dropout_conditional_input: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Prepare context tensors (without text) for the simplified process_batch.

        This function processes context audio and context text to create the combined
        context embedding.
        Args:
            context_text_tokens: Context text token IDs for speaker/style conditioning (B, L)
            context_text_tokens_lens: Length of context text for each batch item (B,)
            context_audio_codes: Pre-computed audio codes for context audio (B, C, T').
                If None, will be computed from context_audio.
            context_audio_codes_lens: Length of context audio codes (B,).
                Required if context_audio_codes is provided.
            context_audio: Raw context audio waveform (B, T).
                Used to compute context_audio_codes if not provided.
            context_audio_lens: Length of context audio (B,).
                Required if context_audio is provided.
            precomputed_context_audio_embedding: Speaker-encoded context audio embeddings (B, T', E).
                When provided, context audio code embedding and speaker encoding are skipped.
            precomputed_context_audio_embedding_lens: Valid precomputed audio embedding lengths (B,).
            training_mode: Optional TrainingMode object specifying the mode to use.
                If None, uses the first mode from training_modes as default.
            dropout_conditional_input: If True, replace context with CFG unconditional token.

        Returns:
            Tuple of:
                - context_embedding: Combined context embedding (B, T_context, E)
                - context_lens: Total context length per batch item (B,)
                - context_audio_codes: Processed audio codes with special tokens (B, C, T')
                - context_audio_codes_lens: Length of processed context audio codes (B,)
        """
        # Determine the mode parameters to use
        if training_mode is None:
            training_mode = self.training_modes[0]

        current_mode_idx = training_mode.mode_idx
        batch_size = context_text_tokens.size(0)
        device = context_text_tokens.device

        # Context Audio
        has_precomputed_audio = self._validate_precomputed_context_audio(
            precomputed_context_audio_embedding, precomputed_context_audio_embedding_lens, batch_size
        )
        if has_precomputed_audio:
            context_audio_embedded = precomputed_context_audio_embedding.to(
                device=device, dtype=next(self.parameters()).dtype
            )
            context_audio_codes = torch.empty(
                batch_size, self.data_num_audio_codebooks, 0, dtype=torch.long, device=device
            )
            context_audio_codes_lens = torch.zeros(batch_size, dtype=torch.long, device=device)
            context_audio_embedding_lens = precomputed_context_audio_embedding_lens.to(device=device, dtype=torch.long)
        else:
            if context_audio_codes is None:
                if context_audio is None:
                    raise ValueError(
                        "One of context audio codes, raw context audio, or a precomputed context audio embedding "
                        "must be provided."
                    )
                context_audio_codes, context_audio_codes_lens = self._codec_helper.audio_to_codes(
                    context_audio, context_audio_lens
                )

            if self._codec_converter is not None:
                with fp32_precision():
                    context_audio_codes = self._codec_converter.convert_original_to_new(
                        audio_tokens=context_audio_codes, audio_lens=context_audio_codes_lens
                    ).long()

            context_audio_codes, context_audio_codes_lens = add_special_tokens(
                codes=context_audio_codes,
                codes_len=context_audio_codes_lens,
                bos_id=self.context_audio_bos_id,
                eos_id=self.context_audio_eos_id,
            )

            context_audio_codes, context_audio_codes_lens = self.stack_codes(
                context_audio_codes,
                context_audio_codes_lens,
                self.context_audio_bos_id,
                self.context_audio_eos_id,
                self.frame_stacking_factor,
                self.num_audio_codebooks,
            )
            context_audio_embedded = self.embed_audio_tokens(context_audio_codes)  # (B, T', E)
            if self.use_speaker_encoder:
                if (
                    self.training
                    and batch_size > 1
                    and self.train_shuffle_context_embedding_prob > 0
                    and random.random() < self.train_shuffle_context_embedding_prob
                ):
                    # Feed shuffled raw context embeddings (without speaker encoder) so
                    # the decoder cannot rely on direct unencoded speaker identity cues.
                    shift = random.randint(1, batch_size - 1)
                    context_audio_embedded = context_audio_embedded.roll(shift, dims=0)
                else:
                    context_audio_embedded = self.encode_context_audio_embeddings(
                        context_audio_embedded=context_audio_embedded, context_audio_lens=context_audio_codes_lens
                    )
            context_audio_embedding_lens = context_audio_codes_lens

        # Context Text
        context_text_lens = context_text_tokens_lens
        context_text_embedded = self.embed_text_tokens(
            context_text_tokens,
            text_lens=context_text_lens,
        )  # (B, L, E)

        # Prepare task embedding for multi-mode training
        task_embedding = None
        task_embedding_lens = None
        if self.task_embedding is not None and current_mode_idx is not None:
            mode_idx_tensor = torch.full((batch_size,), current_mode_idx, dtype=torch.long, device=device)
            task_embedding = self.task_embedding(mode_idx_tensor).unsqueeze(1)  # (B, 1, E)
            task_embedding_lens = torch.ones(batch_size, dtype=torch.long, device=device)  # (B,)

        # Combine context embeddings: [task_embedding | context_audio | context_text]
        if task_embedding is not None:
            context_embedding, context_lens = self.join_embeddings_temporally(
                embeddings=[task_embedding, context_audio_embedded, context_text_embedded],
                lengths=[task_embedding_lens, context_audio_embedding_lens, context_text_lens],
            )
        else:
            context_embedding, context_lens = self.join_embeddings_temporally(
                embeddings=[context_audio_embedded, context_text_embedded],
                lengths=[context_audio_embedding_lens, context_text_lens],
            )

        # Handle CFG unconditional dropout
        if dropout_conditional_input:
            cfg_token_id = self.cfg_unk_token_id
            cfg_token_embedding = self.embed_text_tokens(
                torch.full((batch_size, 1), cfg_token_id, device=device),
                text_lens=torch.ones(batch_size, dtype=torch.long, device=device),
            )  # (B, 1, E)
            # Expand CFG token to match context embedding size
            context_embedding = cfg_token_embedding.expand(-1, context_embedding.size(1), -1)  # (B, T_context, E)

        return context_embedding, context_lens, context_audio_codes, context_audio_codes_lens

    def stack_codes(self, codes, codes_lens, bos_id, eos_id, stacking_factor, num_codebooks):
        """
        Stack multiple time steps into the channel dimension to reduce sequence length.

        This function reshapes audio/phoneme codes by grouping consecutive time steps together
        and placing them in the channel dimension. This allows the model to process multiple
        frames in parallel while reducing the sequence length.

        Args:
            codes: Input codes tensor of shape (B, C, T) where B is batch size,
                   C is number of codebooks, and T is sequence length.
            codes_lens: Length of valid codes for each batch item, shape (B,).
            bos_id: Beginning-of-sequence token ID used to detect and handle BOS tokens.
            eos_id: End-of-sequence token ID used for padding.
            stacking_factor: Number of time steps to stack together. If 1, no stacking is performed.
            num_codebooks: Number of codebooks in the input.

        Returns:
            Tuple of:
                - stacked_codes: Reshaped codes of shape (B, C * stacking_factor, T // stacking_factor).
                  If input contains BOS tokens, they are preserved at the beginning.
                - new_lens: Updated sequence lengths after stacking, shape (B,).
        """
        if stacking_factor == 1:
            return codes, codes_lens

        contains_bos = codes[0, 0, 0].item() == bos_id
        if contains_bos:
            bos_tensor_repeated = torch.full(
                (codes.size(0), (stacking_factor) * num_codebooks, 1), bos_id, device=codes.device
            )  # (B,stacking_factor*C, 1)
            codes = codes[:, :, 1:]  # Remove the bos token
            codes_lens = codes_lens - 1  # Remove the bos token
        B, C, T = codes.shape
        s = int(stacking_factor)

        # --- Compute max padding needed ---
        pad_t = (-T) % s  # pad so that T' is divisible by s
        pad_tail = torch.full((B, C, pad_t), eos_id, dtype=codes.dtype, device=codes.device)
        codes = torch.cat([codes, pad_tail], dim=-1)

        # --- Stack time into channel dimension ---
        Tp = codes.shape[-1]
        T_out = Tp // s
        codes = codes.view(B, C, T_out, s)
        codes = codes.permute(0, 1, 3, 2).reshape(B, C * s, T_out)

        new_lens = torch.div(codes_lens + s - 1, s, rounding_mode='floor')
        if contains_bos:
            codes = torch.cat([bos_tensor_repeated, codes], dim=2)
            new_lens = new_lens + 1

        return codes, new_lens

    def unstack_codes(self, stacked_codes, stacked_lens, stacking_factor):
        """
        Reverse the stacking operation to recover the original time dimension.

        This is the inverse of `stack_codes`. It takes codes that have been stacked
        in the channel dimension and expands them back into the time dimension.

        Args:
            stacked_codes: Stacked codes tensor of shape (B, C * stacking_factor, T_stacked)
                          where T_stacked = T_original // stacking_factor.
            stacked_lens: Length of valid stacked sequences for each batch item, shape (B,).
            stacking_factor: The stacking factor used in the original `stack_codes` call.
                            If 1, no unstacking is performed.

        Returns:
            Tuple of:
                - unstacked_codes: Codes with restored time dimension, shape (B, C, T_stacked * stacking_factor).
                - orig_lens: Recovered sequence lengths, shape (B,). Note that these are the
                  maximum possible lengths; actual valid lengths may be shorter due to
                  padding applied during stacking.
        """
        if stacking_factor == 1:
            return stacked_codes, stacked_lens

        B, CxS, T_out = stacked_codes.shape
        s = int(stacking_factor)
        assert CxS % s == 0, f"Channel dim ({CxS}) must be divisible by stacking_factor ({s})"

        C = CxS // s
        # Reshape: split channels back into (C, s)
        x = stacked_codes.view(B, C, s, T_out)
        # Bring s back into time dimension
        x = x.permute(0, 1, 3, 2).reshape(B, C, T_out * s)

        # Recover original lengths (before padding)
        orig_lens = stacked_lens * s

        return x, orig_lens

    def streaming_init(
        self,
        context_audio_codes: Optional[torch.Tensor] = None,
        context_audio_codes_lens: Optional[torch.Tensor] = None,
        context_text_tokens: Optional[torch.Tensor] = None,
        context_text_tokens_lens: Optional[torch.Tensor] = None,
        inference_mode: Optional[str] = None,
        use_cfg: bool = False,
        cfg_scale: float = 1.0,
        temperature: float = 0.7,
        topk: int = 80,
        phoneme_input_type: str = 'predicted',
        phoneme_sampling_method: str = 'argmax',
        gt_phoneme_tokens: Optional[torch.Tensor] = None,
        gt_phoneme_tokens_lens: Optional[torch.Tensor] = None,
        gt_audio_codes: Optional[torch.Tensor] = None,
        gt_audio_codes_lens: Optional[torch.Tensor] = None,
        use_inference_mode: bool = True,
        precomputed_context_audio_embedding: Optional[torch.Tensor] = None,
        precomputed_context_audio_embedding_lens: Optional[torch.Tensor] = None,
        languages: Optional[Sequence[Optional[str]]] = None,
    ) -> StreamingState:
        """
        Initialize streaming TTS inference state.

        This prepares the model for streaming inference by processing the context
        (audio + context text) and returning a StreamingState that can be used
        with streaming_step() to incrementally generate audio.

        Note: This function does NOT take the main text input. Text tokens are
        provided incrementally via streaming_step().

        For batched inference, each batch item can have a different context length.
        This function processes only up to the minimum context length across the batch,
        storing the remaining context to be processed in streaming_step's context phase.

        The streaming inference follows phases (per batch item):
        1. Context phase: Processing remaining context (if any) for items with longer context.
        2. Prompt phase: First `streaming_speech_delay` text tokens are processed
           without generating audio (building up context).
        3. Generation phase: Audio BOS is added and audio codes are generated
           autoregressively, with remaining text tokens added to audio embeddings.

        Args:
            context_audio_codes: Pre-computed audio codes for context audio (B, C, T').
            context_audio_codes_lens: Length of context audio codes (B,).
            context_text_tokens: Context text token IDs for speaker/style conditioning (B, L).
            context_text_tokens_lens: Length of context text (B,).
            inference_mode: Name of the inference mode to use (e.g., "streaming_4_8").
                If None, uses the default inference mode.
            use_cfg: Whether to use classifier-free guidance.
            cfg_scale: CFG scale factor (higher = stronger conditioning).
            temperature: Sampling temperature for audio codes.
            topk: Top-k sampling parameter.
            phoneme_input_type: 'gt' or 'predicted' for phoneme tokens (use 'predicted' for streaming).
            phoneme_sampling_method: 'argmax' or 'sample' for phoneme token selection.
            gt_phoneme_tokens: Optional GT phoneme tokens (B, L) with BOS/EOS for teacher forcing.
            gt_phoneme_tokens_lens: Lengths of GT phoneme tokens (B,).
            gt_audio_codes: Optional GT audio codes (B, C*S, T) already stacked with BOS/EOS,
                input portion ([:, :, :-1]) for teacher forcing. Pre-processed by caller.
            gt_audio_codes_lens: Lengths of GT audio codes (B,) after stacking.
            precomputed_context_audio_embedding: Optional speaker-encoded context audio embeddings (B, T', E).
                Context text and task embeddings are still computed normally.
            precomputed_context_audio_embedding_lens: Valid precomputed audio embedding lengths (B,).
            languages: Optional per-item language codes for the alignment readout.

        Returns:
            StreamingState: Initial state for streaming inference.
        """
        grad_ctx = torch.inference_mode if use_inference_mode else torch.no_grad
        with grad_ctx():
            if context_text_tokens is None or context_text_tokens_lens is None:
                raise ValueError("Context text tokens and lengths are required.")
            batch_size = context_text_tokens.size(0)
            device = context_text_tokens.device

            # Resolve inference mode
            mode_name = inference_mode if inference_mode is not None else self.default_inference_mode
            if mode_name not in self.mode_name_to_mode:
                available_modes = list(self.mode_name_to_mode.keys())
                raise ValueError(f"Unknown inference mode '{mode_name}'. Available modes: {available_modes}")

            selected_training_mode = self.mode_name_to_mode[mode_name]

            # Prepare context embedding using shared helper
            context_embedding, context_lens, context_audio_codes, context_audio_codes_lens = (
                self.prepare_context_tensors(
                    context_text_tokens=context_text_tokens,
                    context_text_tokens_lens=context_text_tokens_lens,
                    context_audio_codes=context_audio_codes,
                    context_audio_codes_lens=context_audio_codes_lens,
                    precomputed_context_audio_embedding=precomputed_context_audio_embedding,
                    precomputed_context_audio_embedding_lens=precomputed_context_audio_embedding_lens,
                    training_mode=selected_training_mode,
                    dropout_conditional_input=False,
                )
            )

            # Store full context embedding and lens before any CFG manipulation
            timestamp_text_context = (
                self._readout_text_context(context_embedding, context_lens, context_text_tokens_lens)
                if getattr(self, 'use_attention_readout', False)
                and getattr(self, 'attention_readout_config', {}).get('use_context_conditioning', False)
                else None
            )
            full_context_embedding = context_embedding.clone()  # (B, T_max, E)
            full_context_lens = context_lens.clone()  # (B,)

            # Compute min context length - we only process up to this in init
            min_context_len = context_lens.min().item()

            # Setup classifier-free guidance if enabled
            dummy_context_embedding_unconditional = None
            if use_cfg:
                dummy_context_embedding_unconditional = self.embed_text_tokens(
                    torch.full((1, 1), self.cfg_unk_token_id, device=device),
                    text_lens=torch.ones(1, dtype=torch.long, device=device),
                )
                # Create unconditional context (same length as conditional)
                dummy_context_expanded = dummy_context_embedding_unconditional.expand(
                    batch_size, context_embedding.size(1), -1
                )
                # Concatenate conditional and unconditional: (2*B, T, E)
                context_embedding = torch.cat([context_embedding, dummy_context_expanded], dim=0)

            # First forward pass to process context - only up to min_context_len
            cache_position = torch.arange(min_context_len, device=device)
            transformer_out = self.forward(
                inputs_embeds=context_embedding[:, :min_context_len, :],
                attention_mask=None,
                use_cache=True,
                past_key_values=None,
                cache_position=cache_position,
            )

            last_hidden = transformer_out.last_hidden_state
            past_kv = transformer_out.past_key_values
            current_cache_seq_len = min_context_len

            # Process GT phoneme tokens if provided (for teacher forcing)
            gt_phoneme_embeddings = None
            gt_phoneme_lens = None
            gt_phoneme_content = None
            if gt_phoneme_tokens is not None and gt_phoneme_tokens_lens is not None:
                gt_phoneme_expanded = gt_phoneme_tokens.unsqueeze(1)  # (B, 1, L)
                gt_phoneme_stacked, gt_phoneme_lens = self.stack_codes(
                    gt_phoneme_expanded,
                    gt_phoneme_tokens_lens,
                    self.phoneme_tokenizer.bos_token_id,
                    self.phoneme_tokenizer.eos_token_id,
                    self.phoneme_stacking_factor,
                    1,
                )
                gt_phoneme_embeddings = self.embed_phoneme_tokens(gt_phoneme_stacked)  # (B, T', E)
                if getattr(self, 'use_attention_readout', False) and getattr(self, 'attention_readout_config', {}).get(
                    'use_attention_composition', False
                ):
                    gt_phoneme_content = self._phoneme_content_mask(gt_phoneme_stacked)

                if self.cfg.get("use_multiturn_dataset", False):
                    phoneme_pad_id = getattr(self.phoneme_tokenizer, "pad", -1)
                    phoneme_mask = gt_phoneme_stacked[:, 0, :] != phoneme_pad_id
                    gt_phoneme_embeddings = gt_phoneme_embeddings * phoneme_mask.unsqueeze(2)

            # Process GT audio codes if provided (for teacher forcing)
            gt_audio_embeddings = None
            gt_audio_lens_state = None
            if gt_audio_codes is not None and gt_audio_codes_lens is not None:
                gt_audio_embeddings = self.embed_audio_tokens(gt_audio_codes)  # (B, T', E)
                gt_audio_lens_state = gt_audio_codes_lens

            # Initialize static config and mutable streaming state
            config = StreamingConfig(
                batch_size=batch_size,
                device=device,
                training_mode=selected_training_mode,
                use_cfg=use_cfg,
                cfg_scale=cfg_scale,
                temperature=temperature,
                topk=topk,
                phoneme_input_type=phoneme_input_type,
                phoneme_sampling_method=phoneme_sampling_method,
                dummy_context_embedding_unconditional=dummy_context_embedding_unconditional,
            )

            state = StreamingState(
                config=config,
                past_key_values=past_kv,
                cache_seq_len=current_cache_seq_len,
                all_predictions=[],
                all_phoneme_predictions=[],
                context_audio_codes=context_audio_codes,
                context_audio_codes_lens=context_audio_codes_lens,
                context_lens=context_lens,
                full_context_embedding=full_context_embedding,
                full_context_lens=full_context_lens,
                context_position=torch.full((batch_size,), min_context_len, dtype=torch.long, device=device),
                text_tokens_seen=torch.zeros(batch_size, dtype=torch.long, device=device),
                turn_text_tokens_seen=torch.zeros(batch_size, dtype=torch.long, device=device),
                phoneme_steps=torch.zeros(batch_size, dtype=torch.long, device=device),
                audio_steps=torch.zeros(batch_size, dtype=torch.long, device=device),
                phoneme_stream_ended=torch.zeros(batch_size, dtype=torch.bool, device=device),
                phoneme_eos_detected=torch.zeros(batch_size, dtype=torch.bool, device=device),
                finished=torch.zeros(batch_size, dtype=torch.bool, device=device),
                last_hidden=last_hidden,
                text_finished=torch.zeros(batch_size, dtype=torch.bool, device=device),
                last_phoneme_tokens=None,
                last_audio_codes=None,
                audio_prediction_start_idx=torch.full((batch_size,), -1, dtype=torch.long, device=device),
                audio_prediction_end_idx=torch.full((batch_size,), -1, dtype=torch.long, device=device),
                phoneme_prediction_start_idx=torch.full((batch_size,), -1, dtype=torch.long, device=device),
                phoneme_prediction_end_idx=torch.full((batch_size,), -1, dtype=torch.long, device=device),
                gt_phoneme_embeddings=gt_phoneme_embeddings,
                gt_phoneme_lens=gt_phoneme_lens,
                gt_phoneme_content=gt_phoneme_content,
                timestamp_text_context=timestamp_text_context,
                gt_audio_embeddings=gt_audio_embeddings,
                gt_audio_lens=gt_audio_lens_state,
                all_aligned_text_predictions=[] if getattr(self, 'use_aligned_text_head', False) else None,
                all_timestamp_predictions=[] if getattr(self, 'use_timestamp_head', False) else None,
                all_ctc_timestamp_predictions=[] if getattr(self, 'use_ctc_timestamp_head', False) else None,
                all_ctc_timestamp_probabilities=[] if getattr(self, 'use_ctc_timestamp_head', False) else None,
                all_tts_ctc_predictions=[] if getattr(self, 'use_tts_ctc_head', False) else None,
                all_tts_ctc_probabilities=[] if getattr(self, 'use_tts_ctc_head', False) else None,
            )
            self._set_timestamp_languages(state, languages)
            if self.timestamp_config['enabled']:
                state.timestamp_session = StreamingTimestampSession(
                    batch_size=batch_size,
                    codec_frame_seconds=self.codec_model_samples_per_frame / self.sample_rate,
                    frame_stacking_factor=self.frame_stacking_factor,
                    config=self.timestamp_config,
                )
                state.timestamp_turn_counters = torch.zeros(batch_size, dtype=torch.long, device=device)

            state.acoustic_codes_predictor_cache = self.acoustic_codes_predictor.make_cache(
                batch_size=last_hidden.size(0), device=device, dtype=last_hidden.dtype
            )
            self._advance_acoustic_codes_predictor(state, frames=last_hidden.size(1))

            return state

    def streaming_step(
        self,
        state: StreamingState,
        text_tokens: Optional[torch.Tensor] = None,
        force_dropout_text: bool = False,
        user_audio_channel_embedding: Optional[torch.Tensor] = None,
        prefill_like_step: bool = False,
        use_inference_mode: bool = True,
        prefill_like_is_last_step: bool = False,
        timestamp_text_warmup: bool = False,
        languages: Optional[Sequence[Optional[str]]] = None,
    ) -> Tuple[StreamingState, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Perform one streaming inference step with batch support.

        Orchestrates three phases: (1) prepare the input embedding for this step,
        (2) run the transformer forward pass, and (3) extract predictions and update
        the streaming state.

        Args:
            state: Current StreamingState from streaming_init or a previous
                streaming_step call.
            text_tokens: Next text token for each batch item, shaped (B,), or None
                when text input has finished. For items still in the context phase,
                the token value is ignored. When None is passed, generation continues
                until EOS.
            force_dropout_text: Whether to zero out text embeddings for this step.
            user_audio_channel_embedding: Optional user-audio conditioning embedding
                for the current step, shaped (B, E).
            prefill_like_step: If True, advance the streaming state while keeping the
                generated audio silent and optionally predicting phonemes.
            use_inference_mode: Whether to run under torch.inference_mode instead of
                torch.no_grad.
            prefill_like_is_last_step: Whether this is the final prefill-like step.
                When enabled together with the corresponding model configuration,
                the next audio input uses the user-speaking-end token.
            languages: Optional per-item readout language updates, retained for subsequent steps.

        Returns:
            Tuple of:
                - Updated StreamingState.
                - Predicted audio codes for this step, shaped (B, C, S), or None when
                no batch items are in the audio-generation phase.
                - Predicted phoneme tokens for this step, shaped
                (B, phoneme_stacking_factor), or None.
        """
        if state.finished.all():
            return state, None, None

        grad_ctx = torch.inference_mode if use_inference_mode else torch.no_grad
        with grad_ctx():
            device = state.config.device
            self._set_timestamp_languages(state, languages)

            if state.timestamp_session is not None:
                state.timestamp_session.begin_step()

            # Phase 1: Prepare input embedding and determine per-item phase masks
            next_input, needs_context, needs_phoneme, needs_audio = self._prepare_streaming_input(
                state,
                text_tokens,
                force_dropout_text,
                user_audio_channel_embedding=user_audio_channel_embedding,
                prefill_like_step=prefill_like_step,
            )
            if prefill_like_step and not timestamp_text_warmup:
                self.reset_timestamp_turn(state)
            else:
                self._prepare_timestamp_step(state, text_tokens, needs_context, force_dropout_text)

            # Phase 2: Transformer forward pass
            cache_position = torch.tensor([state.cache_seq_len], device=device)
            use_readout = (
                getattr(self, 'use_attention_readout', False)
                and state.timestamp_session is not None
                and not force_dropout_text
            )
            if (
                use_readout
                and state.timestamp_phoneme_input is not None
                and (not prefill_like_step or timestamp_text_warmup)
            ):
                for row in state.timestamp_phoneme_input.nonzero(as_tuple=True)[0].tolist():
                    state.timestamp_session.register_phoneme(row, state.cache_seq_len)
            readout_request = (
                state.timestamp_session.make_readout_request(state.cache_seq_len, state.timestamp_languages)
                if use_readout
                else None
            )
            if readout_request is not None:
                if state.timestamp_text_context is not None:
                    readout_request = replace(readout_request, text_context=state.timestamp_text_context)
                readout_request = self.attention_readout.prepare_request(readout_request)
            transformer_out = self.forward(
                inputs_embeds=next_input,
                attention_mask=None,
                use_cache=True,
                past_key_values=state.past_key_values,
                cache_position=cache_position,
                attention_observer=(
                    state.timestamp_session.observe_attention
                    if state.timestamp_session is not None and not force_dropout_text and not use_readout
                    else None
                ),
                attention_observer_layer=(
                    state.timestamp_session.config['layer'] if state.timestamp_session is not None else None
                ),
                **({'attention_readout': readout_request} if readout_request is not None else {}),
            )
            if readout_request is not None:
                probabilities = self.attention_readout(
                    transformer_out.attention_readout_features, request=readout_request
                )
                state.timestamp_session.observe_readout(readout_request, probabilities)

            state.last_hidden = transformer_out.last_hidden_state
            state.past_key_values = transformer_out.past_key_values
            state.cache_seq_len += 1

            if prefill_like_step:
                self._advance_acoustic_codes_predictor(state)
                # Advance logical streams, keep audio silent, but predict phonemes if enabled.
                state.context_position += needs_context.long()
                state.text_tokens_seen += (~needs_context).long()

                if hasattr(state, "turn_text_tokens_seen"):
                    state.turn_text_tokens_seen += (~needs_context).long()

                C = self.num_audio_codebooks
                S = self.frame_stacking_factor
                B = state.config.batch_size

                sil = self.codec_sil_codes.to(device=device, dtype=torch.long)
                sil = sil.view(1, C, 1).expand(B, C, S).contiguous()

                # Keep decoded profile/warmup region silent.
                state.all_predictions.append(sil)
                if state.all_aligned_text_predictions is not None:
                    state.all_aligned_text_predictions.append(
                        torch.full((B,), self.pad_id, dtype=torch.long, device=device)
                    )
                if state.all_timestamp_predictions is not None:
                    state.all_timestamp_predictions.append(
                        torch.full((B,), IGNORE_INDEX, dtype=torch.long, device=device)
                    )
                self._record_ctc_timestamp_predictions(state)

                pred_phoneme_tokens = None

                if needs_phoneme.any() and self.phoneme_tokenizer is not None:
                    first_phoneme_step = needs_phoneme & (state.phoneme_prediction_start_idx == -1)
                    if first_phoneme_step.any():
                        current_phoneme_step_idx = len(state.all_phoneme_predictions)
                        state.phoneme_prediction_start_idx = torch.where(
                            first_phoneme_step,
                            torch.full_like(state.phoneme_prediction_start_idx, current_phoneme_step_idx),
                            state.phoneme_prediction_start_idx,
                        )

                    pred_phoneme_tokens = self._predict_phoneme_tokens(state)
                    if state.last_phoneme_tokens is None:
                        state.last_phoneme_tokens = pred_phoneme_tokens
                    else:
                        update_mask = needs_phoneme.view(B, 1).expand_as(pred_phoneme_tokens)
                        state.last_phoneme_tokens = torch.where(
                            update_mask,
                            pred_phoneme_tokens,
                            state.last_phoneme_tokens,
                        )

                    state.all_phoneme_predictions.append(pred_phoneme_tokens)

                    phoneme_eos_detected = needs_phoneme & (
                        pred_phoneme_tokens == self.phoneme_tokenizer.eos_token_id
                    ).any(dim=1)

                    state.phoneme_eos_detected = state.phoneme_eos_detected | phoneme_eos_detected

                    newly_ended_phoneme = phoneme_eos_detected & (state.phoneme_prediction_end_idx == -1)
                    if newly_ended_phoneme.any():
                        current_phoneme_step_idx = len(state.all_phoneme_predictions)
                        state.phoneme_prediction_end_idx = torch.where(
                            newly_ended_phoneme,
                            torch.full_like(state.phoneme_prediction_end_idx, current_phoneme_step_idx),
                            state.phoneme_prediction_end_idx,
                        )

                state.phoneme_steps += needs_phoneme.long()
                state.audio_steps += (~needs_context).long()

                # Match training: the input slot that predicts the first agent frame after
                # a user/non-agent region should receive the learned user-speaking-end token.
                use_end_token = prefill_like_is_last_step and self.cfg.get("use_user_speaking_end_token", False)

                if use_end_token:
                    state.last_audio_codes = torch.full(
                        (B, C * S),
                        self.audio_user_speaking_end_id,
                        dtype=torch.long,
                        device=device,
                    )
                elif self.cfg.get("use_user_speaking_token", False):
                    state.last_audio_codes = torch.full(
                        (B, C * S),
                        self.audio_user_speaking_id,
                        dtype=torch.long,
                        device=device,
                    )
                else:
                    state.last_audio_codes = sil.reshape(B, C * S)
                self._sync_timestamp_counters(state)
                return state, None, pred_phoneme_tokens

            # Phase 3: Update counters and extract predictions
            frame_start = sum(prediction.size(-1) for prediction in state.all_predictions)
            audio_codes_next, pred_phoneme_tokens = self._process_predictions(
                state, needs_context, needs_phoneme, needs_audio
            )
            if state.timestamp_session is not None:
                ends = state.audio_prediction_end_idx
                valid_frames = torch.where(
                    ends >= 0,
                    (ends - frame_start).clamp(0, self.frame_stacking_factor),
                    torch.full_like(ends, self.frame_stacking_factor),
                )
                state.timestamp_session.observe_audio(needs_audio, frame_start, valid_frames)
            self._sync_timestamp_counters(state)
            return state, audio_codes_next, pred_phoneme_tokens

    def _prepare_streaming_input(
        self,
        state: StreamingState,
        text_tokens: Optional[torch.Tensor],
        force_dropout_text: bool,
        user_audio_channel_embedding: Optional[torch.Tensor] = None,
        prefill_like_step: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Build the input embedding for one streaming step.

        Determines per-batch-item phase (context / text / phoneme / audio), composes
        the corresponding embeddings, handles CFG doubling, and updates text_finished
        and phoneme_stream_ended flags on state. Prefill-like steps retain the
        previous audio input during user-speech warmup.

        Returns:
            Tuple of (next_input, needs_context, needs_phoneme, needs_audio) where
            next_input is (B, 1, E) or (2*B, 1, E) with CFG, and the masks are (B,) bool tensors.
        """
        device = state.config.device
        batch_size = state.config.batch_size
        streaming_speech_delay = state.config.training_mode.streaming_speech_delay
        streaming_phonemes_delay = state.config.training_mode.streaming_phonemes_delay
        record_phonemes = (
            state.timestamp_session is not None
            and getattr(self, 'use_attention_readout', False)
            and getattr(self, 'attention_readout_config', {}).get('use_attention_composition', False)
        )
        state.timestamp_phoneme_input = (
            torch.zeros(batch_size, dtype=torch.bool, device=device) if record_phonemes else None
        )

        # Determine phases per batch item
        needs_context = state.context_position < state.full_context_lens  # (B,) bool
        needs_text = (~needs_context) & (~state.text_finished)

        turn_text_tokens_seen = getattr(state, "turn_text_tokens_seen", state.text_tokens_seen)
        needs_phoneme = (
            (~needs_context) & (turn_text_tokens_seen >= streaming_phonemes_delay) & (~state.phoneme_stream_ended)
        )

        needs_audio = (~needs_context) & (turn_text_tokens_seen >= streaming_speech_delay) & (~state.finished)

        next_input = torch.zeros(batch_size, 1, self.cfg.embedding_dim, device=device)

        # --- Context phase items: use next context embedding ---
        if needs_context.any():
            ctx_positions = state.context_position.clone()  # (B,)
            ctx_positions = ctx_positions.clamp(max=state.full_context_embedding.size(1) - 1)
            ctx_emb = state.full_context_embedding[
                torch.arange(batch_size, device=device), ctx_positions, :
            ].unsqueeze(
                1
            )  # (B, 1, E)
            context_mask = needs_context.view(batch_size, 1, 1).float()
            next_input = next_input + ctx_emb * context_mask

        # --- Non-context phase items: handle text embedding ---
        if text_tokens is not None and needs_text.any():
            text_tokens_2d = text_tokens.unsqueeze(1)  # (B, 1)
            text_embedded = self.embed_text_tokens(
                text_tokens_2d,
                text_lens=torch.ones(batch_size, dtype=torch.long, device=device),
                is_multiturn=self.cfg.get("use_multiturn_dataset", False),
            )  # (B, 1, E)

            if force_dropout_text:
                text_embedded = text_embedded * 0

            # Zero out padding tokens exactly like in process_batch
            if self.cfg.get("use_multiturn_dataset", False):
                is_pad = text_tokens_2d == self.tokenizer.pad
                text_embedded[is_pad] = 0.0

            is_eos_token = (text_tokens == self.eos_id) & needs_text  # (B,) bool
            text_add_mask = needs_text.view(batch_size, 1, 1).float()
            next_input = next_input + text_embedded * text_add_mask
            state.text_finished = state.text_finished | is_eos_token

        elif text_tokens is None:
            state.text_finished = state.text_finished | ~needs_context

        # --- Phoneme embedding for phoneme and audio phase items ---
        if self.phoneme_tokenizer is not None:
            if needs_phoneme.any():
                phoneme_emb = torch.zeros(batch_size, 1, self.cfg.embedding_dim, device=device)

                if state.config.phoneme_input_type == 'gt' and state.gt_phoneme_embeddings is not None:
                    within_gt_len = state.phoneme_steps < state.gt_phoneme_lens  # (B,)
                    positions = state.phoneme_steps.clamp(max=state.gt_phoneme_embeddings.size(1) - 1)
                    gt_emb = state.gt_phoneme_embeddings[
                        torch.arange(batch_size, device=device), positions, :
                    ].unsqueeze(
                        1
                    )  # (B, 1, E)
                    phoneme_mask = (needs_phoneme & within_gt_len).view(batch_size, 1, 1).float()
                    phoneme_emb = phoneme_emb + gt_emb * phoneme_mask
                    if record_phonemes and state.gt_phoneme_content is not None:
                        content = state.gt_phoneme_content[torch.arange(batch_size, device=device), positions]
                        state.timestamp_phoneme_input |= needs_phoneme & within_gt_len & content & ~state.finished
                else:
                    first_phoneme_step = needs_phoneme & (state.phoneme_steps == 0)
                    has_last_phoneme = needs_phoneme & (~first_phoneme_step) & (state.last_phoneme_tokens is not None)

                    if first_phoneme_step.any():
                        phoneme_bos = torch.full(
                            (batch_size, self.phoneme_stacking_factor, 1),
                            self.phoneme_tokenizer.bos_token_id,
                            device=device,
                        ).long()
                        phoneme_bos_emb = self.embed_phoneme_tokens(phoneme_bos)  # (B, 1, E)
                        first_mask = first_phoneme_step.view(batch_size, 1, 1).float()
                        phoneme_emb = phoneme_emb + phoneme_bos_emb * first_mask

                    if has_last_phoneme.any() and state.last_phoneme_tokens is not None:
                        last_phoneme_tokens = state.last_phoneme_tokens  # (B, S_ph)

                        last_phoneme_emb = self.embed_phoneme_tokens(last_phoneme_tokens.unsqueeze(2))  # (B, 1, E)

                        # Match training: PAD phoneme inputs contribute zero embedding.
                        if self.cfg.get("use_multiturn_dataset", False):
                            phoneme_pad_id = getattr(self.phoneme_tokenizer, "pad", None)
                            if phoneme_pad_id is not None:
                                # Same convention as training: check first stacked phoneme channel.
                                phoneme_is_pad = last_phoneme_tokens[:, 0] == phoneme_pad_id  # (B,)
                                last_phoneme_emb = last_phoneme_emb * (~phoneme_is_pad).view(batch_size, 1, 1).float()
                            else:
                                raise ValueError(
                                    "self.phoneme_tokenizer.pad is not defined, so it is not possible to zero-out the phoneme on the padding positon, please verify it!"
                                )
                        last_mask = has_last_phoneme.view(batch_size, 1, 1).float()
                        phoneme_emb = phoneme_emb + last_phoneme_emb * last_mask
                        if record_phonemes:
                            content = self._phoneme_content_mask(last_phoneme_tokens.unsqueeze(2)).squeeze(1)
                            state.timestamp_phoneme_input |= has_last_phoneme & content & ~state.finished

                    state.phoneme_stream_ended = state.phoneme_stream_ended | state.phoneme_eos_detected

                next_input = next_input + phoneme_emb

        # Profile warmup consumes the previous audio input without predicting agent speech.
        needs_audio_input = needs_audio | ((~needs_context) if prefill_like_step else False)
        audio_emb = None
        if needs_audio_input.any():
            audio_emb = torch.zeros(batch_size, 1, self.cfg.embedding_dim, device=device)

            if state.gt_audio_embeddings is not None:
                within_gt_len = state.audio_steps < state.gt_audio_lens  # (B,)
                positions = state.audio_steps.clamp(max=state.gt_audio_embeddings.size(1) - 1)
                gt_emb = state.gt_audio_embeddings[torch.arange(batch_size, device=device), positions, :].unsqueeze(
                    1
                )  # (B, 1, E)
                audio_mask = (needs_audio_input & within_gt_len).view(batch_size, 1, 1).float()
                audio_emb = audio_emb + gt_emb * audio_mask
            else:
                first_audio_step = needs_audio & (state.audio_steps == 0)
                if prefill_like_step:
                    first_audio_step = needs_audio_input & (state.last_audio_codes is None)
                has_last_audio = needs_audio_input & ~first_audio_step & (state.last_audio_codes is not None)

                if first_audio_step.any():
                    audio_bos = torch.full(
                        (batch_size, self.num_audio_codebooks * self.frame_stacking_factor, 1),
                        self.audio_bos_id,
                        device=device,
                    ).long()
                    audio_bos_emb = self.embed_audio_tokens(audio_bos)  # (B, 1, E)
                    first_mask = first_audio_step.view(batch_size, 1, 1).float()
                    audio_emb = audio_emb + audio_bos_emb * first_mask

                if has_last_audio.any() and state.last_audio_codes is not None:
                    last_audio_emb = self.embed_audio_tokens(state.last_audio_codes.unsqueeze(2))  # (B, 1, E)
                    last_mask = has_last_audio.view(batch_size, 1, 1).float()
                    audio_emb = audio_emb + last_audio_emb * last_mask

            next_input = next_input + audio_emb

        user_audio_cond_emb = None
        if user_audio_channel_embedding is not None:
            user_audio_cond_emb = user_audio_channel_embedding.unsqueeze(1).to(
                device=next_input.device,
                dtype=next_input.dtype,
            )
            next_input = next_input + user_audio_cond_emb

        # --- Handle CFG ---
        if state.config.use_cfg:
            next_input_unconditional_context = state.config.dummy_context_embedding_unconditional.expand(
                batch_size, 1, -1
            )
            next_input_unconditional_zeros = torch.zeros_like(next_input_unconditional_context)
            context_mask = needs_context.view(batch_size, 1, 1).float()
            next_input_unconditional = (
                context_mask * next_input_unconditional_context + (1 - context_mask) * next_input_unconditional_zeros
            )

            if audio_emb is not None:
                audio_mask = needs_audio_input.view(batch_size, 1, 1).float()
                next_input_unconditional = next_input_unconditional * (1 - audio_mask) + audio_emb * audio_mask

            next_input = torch.cat([next_input, next_input_unconditional], dim=0)

        return next_input, needs_context, needs_phoneme, needs_audio

    def _process_predictions(
        self,
        state: StreamingState,
        needs_context: torch.Tensor,
        needs_phoneme: torch.Tensor,
        needs_audio: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Update state counters and extract phoneme/audio predictions from the transformer output.

        Args:
            state: Current StreamingState (last_hidden must already be set from the forward pass).
            needs_context: (B,) bool mask of items still in context phase.
            needs_phoneme: (B,) bool mask of items in phoneme prediction phase.
            needs_audio: (B,) bool mask of items in audio prediction phase.

        Returns:
            Tuple of (audio_codes_next, pred_phoneme_tokens), either may be None.
        """
        batch_size = state.config.batch_size
        device = state.config.device

        # Update counters
        state.context_position = state.context_position + needs_context.long()
        state.text_tokens_seen = state.text_tokens_seen + (~needs_context).long()
        if hasattr(state, "turn_text_tokens_seen"):
            state.turn_text_tokens_seen = state.turn_text_tokens_seen + (~needs_context).long()

        state.phoneme_steps = state.phoneme_steps + needs_phoneme.long()
        state.audio_steps = state.audio_steps + needs_audio.long()

        pred_phoneme_tokens = None
        audio_codes_next = None

        # --- Phoneme predictions ---
        if needs_phoneme.any() and self.phoneme_tokenizer is not None:
            first_phoneme_step = needs_phoneme & (state.phoneme_prediction_start_idx == -1)
            if first_phoneme_step.any():
                current_phoneme_step_idx = len(state.all_phoneme_predictions)
                state.phoneme_prediction_start_idx = torch.where(
                    first_phoneme_step,
                    torch.full_like(state.phoneme_prediction_start_idx, current_phoneme_step_idx),
                    state.phoneme_prediction_start_idx,
                )

            pred_phoneme_tokens = self._predict_phoneme_tokens(state)  # (B, phoneme_stacking_factor)
            state.last_phoneme_tokens = pred_phoneme_tokens
            state.all_phoneme_predictions.append(pred_phoneme_tokens)

            phoneme_eos_detected = needs_phoneme & (pred_phoneme_tokens == self.phoneme_tokenizer.eos_token_id).any(
                dim=1
            )  # (B,)

            state.phoneme_eos_detected = state.phoneme_eos_detected | phoneme_eos_detected

            newly_ended_phoneme = phoneme_eos_detected & (state.phoneme_prediction_end_idx == -1)
            if newly_ended_phoneme.any():
                current_phoneme_step_idx = len(state.all_phoneme_predictions)
                state.phoneme_prediction_end_idx = torch.where(
                    newly_ended_phoneme,
                    torch.full_like(state.phoneme_prediction_end_idx, current_phoneme_step_idx),
                    state.phoneme_prediction_end_idx,
                )

        # --- Audio predictions ---
        if needs_audio.any():
            first_audio_step = needs_audio & (state.audio_prediction_start_idx == -1)
            if first_audio_step.any():
                current_frame_idx = sum(p.size(-1) for p in state.all_predictions)
                state.audio_prediction_start_idx = torch.where(
                    first_audio_step,
                    torch.full_like(state.audio_prediction_start_idx, current_frame_idx),
                    state.audio_prediction_start_idx,
                )

            audio_codes_next_stacked, all_codes_next_argmax = self._predict_audio_codes(
                state, needs_audio=needs_audio
            )  # (B, C*S)

            S = self.frame_stacking_factor
            C = self.num_audio_codebooks
            audio_codes_unstacked = audio_codes_next_stacked.view(batch_size, C, S)  # (B, C, S)

            if state.last_audio_codes is None:
                state.last_audio_codes = audio_codes_next_stacked
            else:
                update_mask = needs_audio.view(batch_size, 1).expand_as(audio_codes_next_stacked)
                state.last_audio_codes = torch.where(update_mask, audio_codes_next_stacked, state.last_audio_codes)

            # EOS detection (skip in teacher-forced mode)
            if state.gt_audio_embeddings is None:
                all_codes_argmax_unstacked = all_codes_next_argmax.view(batch_size, C, S)

                eos_in_sampled = audio_codes_unstacked == self.audio_eos_id  # (B, C, S)
                eos_in_argmax = all_codes_argmax_unstacked == self.audio_eos_id  # (B, C, S)
                eos_any_codebook = eos_in_sampled.any(dim=1) | eos_in_argmax.any(dim=1)  # (B, S)

                eos_frame_idx = torch.where(
                    eos_any_codebook.any(dim=1),
                    eos_any_codebook.int().argmax(dim=1),
                    torch.full((batch_size,), S, device=device),
                )  # (B,)

                audio_eos_detected = eos_any_codebook.any(dim=1) & needs_audio
                state.finished = state.finished | audio_eos_detected

                newly_ended_audio = audio_eos_detected & (state.audio_prediction_end_idx == -1)
                if newly_ended_audio.any():
                    current_frame_count = len(state.all_predictions) * self.frame_stacking_factor
                    end_frame_idx = current_frame_count + eos_frame_idx
                    state.audio_prediction_end_idx = torch.where(
                        newly_ended_audio, end_frame_idx, state.audio_prediction_end_idx
                    )

            state.all_predictions.append(audio_codes_unstacked)
            if state.all_aligned_text_predictions is not None:
                predicted_text = self._predict_aligned_text_tokens(state)
                state.all_aligned_text_predictions.append(predicted_text.masked_fill(~needs_audio, self.pad_id))
            if state.all_timestamp_predictions is not None:
                hidden = state.last_hidden[: state.config.batch_size, -1, :]
                classes = (self.timestamp_head(hidden) >= 0).long()
                state.all_timestamp_predictions.append(classes.masked_fill(~needs_audio, IGNORE_INDEX))
            if state.all_ctc_timestamp_predictions is not None or state.all_tts_ctc_predictions is not None:
                real_audio = ((audio_codes_unstacked >= 0) & (audio_codes_unstacked < self.codebook_size)).all(
                    dim=(1, 2)
                )
                retained = (state.audio_prediction_end_idx < 0) | (
                    len(state.all_predictions) - 1 < state.audio_prediction_end_idx
                )
                self._record_ctc_timestamp_predictions(state, needs_audio=needs_audio & real_audio & retained)
            audio_codes_next = audio_codes_unstacked
        else:
            self._advance_acoustic_codes_predictor(state)

        # Force-finish items when GT audio is exhausted (teacher forcing)
        if state.gt_audio_embeddings is not None and state.gt_audio_lens is not None:
            gt_exhausted = needs_audio & (state.audio_steps >= state.gt_audio_lens)
            state.finished = state.finished | gt_exhausted

        return audio_codes_next, pred_phoneme_tokens

    def _predict_phoneme_tokens(self, state: StreamingState) -> torch.Tensor:
        """Predict phoneme tokens from the last hidden state."""
        actual_batch_size = state.config.batch_size
        last_hidden = state.last_hidden

        # Get phoneme logits
        all_code_logits_t_phoneme = self.phoneme_final_proj(last_hidden[:, -1, :])
        all_code_logits_t_phoneme = all_code_logits_t_phoneme[:actual_batch_size]
        phoneme_logits = all_code_logits_t_phoneme.view(
            actual_batch_size, self.phoneme_stacking_factor, self.phoneme_vocab_size
        )
        max_probs = torch.softmax(phoneme_logits, dim=-1).max(dim=-1).values  # (B, phoneme_stacking_factor)

        # Sample phonemes
        if state.config.phoneme_sampling_method == 'argmax':
            pred_phoneme_tokens = self.sample_codes_from_logits_phoneme(all_code_logits_t_phoneme, temperature=0.0)
        else:
            pred_phoneme_tokens = self.sample_codes_from_logits_phoneme(
                all_code_logits_t_phoneme, temperature=state.config.temperature, topk=state.config.topk
            )

        # In prediction mode, low-confidence phoneme steps are replaced with UNK across
        # all stacked channels (except steps where EOS is predicted).
        if (
            state.config.phoneme_input_type != 'gt'
            and hasattr(self.phoneme_tokenizer, 'unk_token_id')
            and self.phoneme_confidence_unk_threshold > 0.0
        ):
            underconfident_step = (max_probs < self.phoneme_confidence_unk_threshold).any(
                dim=1, keepdim=True
            )  # (B, 1)
            eos_predicted_step = (pred_phoneme_tokens == self.phoneme_tokenizer.eos_token_id).any(dim=1, keepdim=True)
            replace_with_unk = underconfident_step & (~eos_predicted_step)
            if replace_with_unk.any():
                unk_tokens = torch.full_like(pred_phoneme_tokens, self.phoneme_tokenizer.unk_token_id)
                pred_phoneme_tokens = torch.where(replace_with_unk, unk_tokens, pred_phoneme_tokens)
        # (B, phoneme_stacking_factor)
        return pred_phoneme_tokens

    def _advance_acoustic_codes_predictor(self, state: StreamingState, frames: int = 1) -> None:
        """Populate predictor caches for backbone positions that do not predict audio."""
        if state.acoustic_codes_predictor_cache is None:
            return
        self.acoustic_codes_predictor.advance(
            state.last_hidden[:, -frames:, :],
            cache=state.acoustic_codes_predictor_cache,
        )

    def _predict_audio_codes(
        self, state: StreamingState, needs_audio: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict audio codes from the last hidden state."""
        eos_options = {}
        if (
            getattr(self, 'use_eos_head', False)
            and self.eos_head_config['use_for_stopping']
            and state.gt_audio_embeddings is None
        ):
            # Conditional CFG states occupy the first B rows. Use the causal
            # backbone representation, not projected audio or earlier-bank IDs.
            hidden = state.last_hidden[: state.config.batch_size, -1, :]
            threshold = self.eos_head_config['threshold']
            stop = self.eos_head(hidden).float() >= math.log(threshold / (1.0 - threshold))
            stop &= ~state.finished
            if needs_audio is not None:
                stop &= needs_audio
            eos_options['force_eos'] = stop
        audio_codes_next = self.acoustic_codes_predictor.predict_codes(
            hidden_states=state.last_hidden[:, -1:, :],
            cache=state.acoustic_codes_predictor_cache,
            temperature=state.config.temperature,
            topk=state.config.topk,
            use_cfg=state.config.use_cfg,
            cfg_scale=state.config.cfg_scale,
            sanitize_logits=True,
            predict=needs_audio,
            **eos_options,
        )
        audio_codes_next = audio_codes_next.squeeze(1)
        return audio_codes_next, audio_codes_next

    def streaming_finalize(
        self,
        state: StreamingState,
        use_inference_mode: bool = True,
    ) -> StreamingFinalizeOutput:
        """
        Finalize streaming and return the complete generated audio and phoneme predictions.

        This function should be called after all streaming_step() calls are complete
        (i.e., when state.finished.all() is True or max steps reached).

        Args:
            state: Final StreamingState after streaming is complete.

        Returns:
            StreamingFinalizeOutput containing audio, codes, and phoneme predictions.
        """
        batch_size = state.config.batch_size
        device = state.config.device
        state.acoustic_codes_predictor_cache = None
        aligned_text_tokens, aligned_text_tokens_lens = self._finalize_aligned_text_predictions(state)
        timestamp_classes, timestamp_classes_lens = self._finalize_frame_predictions(
            state, state.all_timestamp_predictions, IGNORE_INDEX, include_eos=True
        )
        ctc_tokens, ctc_probabilities, ctc_lens = self._finalize_ctc_timestamp_predictions(state)
        tts_ctc_tokens, tts_ctc_probabilities, tts_ctc_lens = self._finalize_ctc_timestamp_predictions(
            state, source='tts'
        )

        # Extract and decode phoneme predictions
        phoneme_tokens_list: List[List[int]] = []
        phoneme_text_list: List[str] = []
        if self.phoneme_tokenizer is not None and len(state.all_phoneme_predictions) > 0:
            # Stack phoneme predictions: each is (B, phoneme_stacking_factor)
            all_phonemes = torch.stack(state.all_phoneme_predictions, dim=-1)  # (B, S, T)
            for i in range(batch_size):
                start = max(0, state.phoneme_prediction_start_idx[i].item())
                end = state.phoneme_prediction_end_idx[i].item()
                if end < 0:
                    end = all_phonemes.size(-1)
                # Flatten stacked phonemes back to sequence
                tokens = all_phonemes[i, :, start:end].T.reshape(-1).tolist()
                # Remove special tokens (BOS, EOS, PAD)
                special = {self.phoneme_tokenizer.bos_token_id, self.phoneme_tokenizer.eos_token_id}
                if hasattr(self.phoneme_tokenizer, 'pad_token_id'):
                    special.add(self.phoneme_tokenizer.pad_token_id)
                tokens = [t for t in tokens if t not in special]
                phoneme_tokens_list.append(tokens)
                phoneme_text_list.append(self.phoneme_tokenizer.decode(tokens))
        else:
            phoneme_tokens_list = [[] for _ in range(batch_size)]
            phoneme_text_list = ["" for _ in range(batch_size)]

        if len(state.all_predictions) == 0:
            return StreamingFinalizeOutput(
                audio=torch.zeros(batch_size, 0, device=device),
                audio_len=torch.zeros(batch_size, dtype=torch.long, device=device),
                audio_codes=torch.zeros(batch_size, self.num_audio_codebooks, 0, device=device),
                audio_codes_len=torch.zeros(batch_size, dtype=torch.long, device=device),
                phoneme_tokens=phoneme_tokens_list,
                phoneme_text=phoneme_text_list,
                timestamps=self.get_timestamps(state, finalize=True),
                aligned_text_tokens=aligned_text_tokens,
                aligned_text_tokens_lens=aligned_text_tokens_lens,
                timestamp_classes=timestamp_classes,
                timestamp_classes_lens=timestamp_classes_lens,
                ctc_timestamp_tokens=ctc_tokens,
                ctc_timestamp_probabilities=ctc_probabilities,
                ctc_timestamp_lens=ctc_lens,
                tts_ctc_tokens=tts_ctc_tokens,
                tts_ctc_probabilities=tts_ctc_probabilities,
                tts_ctc_lens=tts_ctc_lens,
            )

        grad_ctx = torch.inference_mode if use_inference_mode else torch.no_grad
        with grad_ctx():
            # Concatenate all predictions - each is (B, C, S), concat gives (B, C, T_total_frames)
            all_codes = torch.cat(state.all_predictions, dim=-1)  # (B, C, T_total_frames)
            total_frames = all_codes.size(-1)
            num_codebooks = all_codes.size(1)

            # Start and end indices are in frames (not steps)
            # If start_idx is -1, item never started audio predictions - use 0
            # If end_idx is -1, item never ended - use total_frames
            start_indices = torch.clamp(state.audio_prediction_start_idx, min=0)
            end_indices = torch.where(
                state.audio_prediction_end_idx >= 0,
                state.audio_prediction_end_idx,
                torch.full_like(state.audio_prediction_end_idx, total_frames),
            )

            # Calculate per-item lengths (in frames)
            predicted_codes_lens = end_indices - start_indices
            max_len = predicted_codes_lens.max().item()

            # Handle case where all items have zero-length predictions
            if max_len == 0:
                return StreamingFinalizeOutput(
                    audio=torch.zeros(batch_size, 0, device=device),
                    audio_len=torch.zeros(batch_size, dtype=torch.long, device=device),
                    audio_codes=torch.zeros(batch_size, num_codebooks, 0, device=device, dtype=all_codes.dtype),
                    audio_codes_len=torch.zeros(batch_size, dtype=torch.long, device=device),
                    phoneme_tokens=phoneme_tokens_list,
                    phoneme_text=phoneme_text_list,
                    timestamps=self.get_timestamps(state, finalize=True),
                    aligned_text_tokens=aligned_text_tokens,
                    aligned_text_tokens_lens=aligned_text_tokens_lens,
                    timestamp_classes=timestamp_classes,
                    timestamp_classes_lens=timestamp_classes_lens,
                    ctc_timestamp_tokens=ctc_tokens,
                    ctc_timestamp_probabilities=ctc_probabilities,
                    ctc_timestamp_lens=ctc_lens,
                    tts_ctc_tokens=tts_ctc_tokens,
                    tts_ctc_probabilities=tts_ctc_probabilities,
                    tts_ctc_lens=tts_ctc_lens,
                )

            # Create padded output tensor and slice each item's valid predictions
            predicted_codes = torch.zeros(batch_size, num_codebooks, max_len, dtype=all_codes.dtype, device=device)
            for i in range(batch_size):
                start = start_indices[i].item()
                end = end_indices[i].item()
                length = end - start
                if length > 0:
                    predicted_codes[i, :, :length] = all_codes[i, :, start:end]

            # No need to remove EOS - end_indices already point to the frame before EOS
            # Decode to audio (codes are already unstacked: B, C, T)
            predicted_codes, predicted_codes_lens = self._prepare_codes_for_decode(
                predicted_codes, predicted_codes_lens
            )
            audio, audio_len, decoded_codes = self._codec_helper.codes_to_audio(
                predicted_codes,
                predicted_codes_lens,
            )

            return StreamingFinalizeOutput(
                audio=audio,
                audio_len=audio_len,
                audio_codes=predicted_codes,
                audio_codes_len=predicted_codes_lens,
                phoneme_tokens=phoneme_tokens_list,
                phoneme_text=phoneme_text_list,
                timestamps=self.get_timestamps(state, finalize=True, audio_lengths=audio_len),
                aligned_text_tokens=aligned_text_tokens,
                aligned_text_tokens_lens=aligned_text_tokens_lens,
                timestamp_classes=timestamp_classes,
                timestamp_classes_lens=timestamp_classes_lens,
                ctc_timestamp_tokens=ctc_tokens,
                ctc_timestamp_probabilities=ctc_probabilities,
                ctc_timestamp_lens=ctc_lens,
                tts_ctc_tokens=tts_ctc_tokens,
                tts_ctc_probabilities=tts_ctc_probabilities,
                tts_ctc_lens=tts_ctc_lens,
            )

    def infer_batch(
        self,
        batch: Dict[str, torch.Tensor],
        max_decoder_steps: int = 500,
        temperature: float = 0.7,
        topk: int = 80,
        use_cfg: bool = False,
        cfg_scale: float = 1.0,
        phoneme_input_type: str = 'pred',
        phoneme_sampling_method: str = 'argmax',
        force_dropout_text: bool = False,
        use_teacher_forced: bool = False,
        use_inference_mode: bool = True,
        **kwargs,
    ) -> InferBatchOutput:
        """
        Batch inference using streaming infrastructure.

        This is a simple wrapper around streaming_init, streaming_step, and streaming_finalize
        that processes a batch dictionary similar to training_step/validation_step.

        Args:
            batch: Dictionary containing:
                - text: Text token IDs (B, L)
                - text_lens: Lengths (B,)
                - context_text_tokens: Context text tokens (B, L')
                - context_text_tokens_lens: Lengths (B,)
                - context_audio_codes: Context audio codes (B, C, T) OR
                - context_audio / context_audio_lens: Raw context audio to encode
                Context audio encoding can be bypassed with:
                - precomputed_context_audio_embedding: Speaker-encoded audio embeddings (B, T_audio, E)
                - precomputed_context_audio_embedding_lens: Valid audio embedding lengths (B,)
                - phoneme_tokens (optional): GT phoneme tokens (B, L'')
                - phoneme_tokens_lens (optional): Lengths (B,)
                For teacher forcing (use_teacher_forced=True), also requires:
                - audio_codes / audio_codes_lens: GT audio codes (B, C, T) OR
                - audio / audio_lens: Raw audio waveforms to encode
            max_decoder_steps: Maximum number of decoder steps.
            temperature: Sampling temperature for audio codes. Use 0.0 for argmax.
            topk: Top-k sampling parameter.
            use_cfg: Whether to use classifier-free guidance.
            cfg_scale: CFG scale factor.
            kwargs: Additional compatibility arguments from shared inference runners; ignored by v2.
            phoneme_input_type: 'gt' or 'pred' for phoneme tokens.
            phoneme_sampling_method: 'argmax' or 'sample' for phoneme token selection.
            force_dropout_text: Whether to dropout text embeddings.
            use_teacher_forced: If True, feed GT audio codes (and force GT phonemes, argmax sampling)
                instead of predicted codes at each streaming step.

        Returns:
            InferBatchOutput containing predicted audio, codes, and RTF metrics.
        """
        grad_ctx = torch.inference_mode if use_inference_mode else torch.no_grad
        with grad_ctx():
            start_time = time.time()

            # Extract tensors from batch
            text = batch['text']
            text_lens = batch['text_lens']
            context_text_tokens = batch['context_text_tokens']
            context_text_tokens_lens = batch['context_text_tokens_lens']
            precomputed_context_audio_embedding = batch.get('precomputed_context_audio_embedding')
            precomputed_context_audio_embedding_lens = batch.get('precomputed_context_audio_embedding_lens')
            if (precomputed_context_audio_embedding is None) != (precomputed_context_audio_embedding_lens is None):
                raise ValueError(
                    "`precomputed_context_audio_embedding` and `precomputed_context_audio_embedding_lens` "
                    "must be provided together."
                )

            if precomputed_context_audio_embedding is not None:
                context_audio_codes = None
                context_audio_codes_lens = None
            else:
                # Handle context audio - either use codes directly or encode from audio
                if 'context_audio_codes' in batch:
                    context_audio_codes = batch['context_audio_codes']
                    context_audio_codes_lens = batch['context_audio_codes_lens']
                else:
                    context_audio = batch['context_audio']
                    context_audio_lens = batch['context_audio_lens']
                    context_audio_codes, context_audio_codes_lens = self._codec_helper.audio_to_codes(
                        context_audio, context_audio_lens
                    )

            # Optional GT phoneme tokens for teacher forcing
            gt_phoneme_tokens = batch.get('phoneme_tokens')
            gt_phoneme_tokens_lens = batch.get('phoneme_tokens_lens')

            # Prepare GT audio codes for teacher forcing if requested
            gt_audio_codes_for_init = None
            gt_audio_codes_lens_for_init = None
            if use_teacher_forced:
                # Force GT phoneme input and argmax sampling
                phoneme_input_type = 'gt'
                temperature = 0.0

                # Get GT audio codes
                if 'audio_codes' in batch:
                    gt_audio_codes = batch['audio_codes']
                    gt_audio_codes_lens = batch['audio_codes_lens']
                elif 'audio' in batch:
                    gt_audio = batch['audio']
                    gt_audio_lens = batch['audio_lens']
                    gt_audio_codes, gt_audio_codes_lens = self._codec_helper.audio_to_codes(gt_audio, gt_audio_lens)
                else:
                    raise ValueError("Teacher forcing requires 'audio_codes' or 'audio' in batch")

                # Convert and add special tokens, then stack
                if self._codec_converter is not None:
                    with fp32_precision():
                        gt_audio_codes = self._codec_converter.convert_original_to_new(
                            audio_tokens=gt_audio_codes, audio_lens=gt_audio_codes_lens
                        ).long()

                gt_audio_codes_processed, gt_audio_codes_lens_processed = add_special_tokens(
                    codes=gt_audio_codes,
                    codes_len=gt_audio_codes_lens,
                    bos_id=self.audio_bos_id,
                    eos_id=self.audio_eos_id,
                )
                gt_audio_codes_processed, gt_audio_codes_lens_processed = self.stack_codes(
                    gt_audio_codes_processed,
                    gt_audio_codes_lens_processed,
                    self.audio_bos_id,
                    self.audio_eos_id,
                    self.frame_stacking_factor,
                    self.num_audio_codebooks,
                )

                # Input portion: all tokens except the last (teacher forcing shift)
                gt_audio_codes_for_init = gt_audio_codes_processed[:, :, :-1]
                gt_audio_codes_lens_for_init = gt_audio_codes_lens_processed - 1

            batch_size = text.size(0)

            # Initialize streaming state
            state = self.streaming_init(
                context_audio_codes=context_audio_codes,
                context_audio_codes_lens=context_audio_codes_lens,
                context_text_tokens=context_text_tokens,
                context_text_tokens_lens=context_text_tokens_lens,
                use_cfg=use_cfg,
                cfg_scale=cfg_scale,
                temperature=temperature,
                topk=topk,
                phoneme_input_type=phoneme_input_type,
                phoneme_sampling_method=phoneme_sampling_method,
                gt_phoneme_tokens=gt_phoneme_tokens,
                gt_phoneme_tokens_lens=gt_phoneme_tokens_lens,
                gt_audio_codes=gt_audio_codes_for_init,
                gt_audio_codes_lens=gt_audio_codes_lens_for_init,
                use_inference_mode=use_inference_mode,
                precomputed_context_audio_embedding=precomputed_context_audio_embedding,
                precomputed_context_audio_embedding_lens=precomputed_context_audio_embedding_lens,
                languages=batch.get('languages'),
            )

            time_to_first_prediction = None
            generation_start_time = time.time()
            device = text.device

            # Generate until all items are finished or max steps reached
            logging.info("Generation started")
            gen_step = 0
            while not state.finished.all() and len(state.all_predictions) < max_decoder_steps:
                gen_step += 1
                if gen_step % 10 == 0:
                    logging.info(f"Generation step {gen_step}")
                # Gather the correct text token for each batch item based on text_tokens_seen
                # Items in context phase will have their token ignored by streaming_step
                positions = state.text_tokens_seen.clamp(max=text.size(1) - 1)
                current_tokens = text[torch.arange(batch_size, device=device), positions]

                # For items that have exhausted their text, provide EOS token
                text_exhausted = state.text_tokens_seen >= text_lens
                current_tokens = torch.where(
                    text_exhausted, torch.full_like(current_tokens, self.eos_id), current_tokens
                )

                state, audio_codes, phoneme_tokens = self.streaming_step(
                    state=state,
                    text_tokens=current_tokens,
                    force_dropout_text=force_dropout_text,
                    use_inference_mode=use_inference_mode,
                )

                # Record time to first audio prediction
                if time_to_first_prediction is None and audio_codes is not None:
                    time_to_first_prediction = time.time() - start_time

            tts_generation_time = time.time() - generation_start_time

            # Finalize and decode audio
            finalize_output = self.streaming_finalize(state, use_inference_mode=use_inference_mode)

            end_time = time.time()
            total_time = end_time - start_time

            # Compute RTF metrics
            total_audio_samples = finalize_output.audio_len.sum().item()
            total_audio_duration = total_audio_samples / self.output_sample_rate
            num_frames = len(state.all_predictions)
            tts_generation_time_per_frame = tts_generation_time / num_frames if num_frames > 0 else 0.0

            rtf_metrics = {
                'rtf': total_audio_duration / total_time if total_time > 0 else 0.0,
                'time_to_first_prediction': time_to_first_prediction,
                'tts_generation_time': tts_generation_time,
                'total_time': total_time,
                'total_audio_duration': total_audio_duration,
                'total_audio_samples': total_audio_samples,
                'num_decoder_steps': num_frames,
                'tts_generation_time_per_frame': tts_generation_time_per_frame,
            }

            # Prepare phoneme token output if available
            predicted_phoneme_tokens = None
            predicted_phoneme_tokens_lens = None
            phoneme_prediction_start_idx_out = None
            if self.phoneme_tokenizer is not None and len(state.all_phoneme_predictions) > 0:
                predicted_phoneme_tokens = torch.stack(state.all_phoneme_predictions, dim=-1)  # (B, S, T)
                # Per-item valid phoneme prediction lengths
                phoneme_start = torch.clamp(state.phoneme_prediction_start_idx, min=0)
                phoneme_end = torch.where(
                    state.phoneme_prediction_end_idx >= 0,
                    state.phoneme_prediction_end_idx,
                    torch.full_like(state.phoneme_prediction_end_idx, predicted_phoneme_tokens.size(-1)),
                )
                predicted_phoneme_tokens_lens = phoneme_end - phoneme_start
                phoneme_prediction_start_idx_out = phoneme_start

            return InferBatchOutput(
                predicted_audio=finalize_output.audio,
                predicted_audio_lens=finalize_output.audio_len,
                predicted_codes=finalize_output.audio_codes,
                predicted_codes_lens=finalize_output.audio_codes_len,
                rtf_metrics=rtf_metrics,
                predicted_phoneme_tokens=predicted_phoneme_tokens,
                predicted_phoneme_tokens_lens=predicted_phoneme_tokens_lens,
                phoneme_prediction_start_idx=phoneme_prediction_start_idx_out,
                timestamps=finalize_output.timestamps,
                predicted_aligned_text_tokens=finalize_output.aligned_text_tokens,
                predicted_aligned_text_tokens_lens=finalize_output.aligned_text_tokens_lens,
                predicted_timestamp_classes=finalize_output.timestamp_classes,
                predicted_timestamp_classes_lens=finalize_output.timestamp_classes_lens,
                ctc_timestamp_tokens=finalize_output.ctc_timestamp_tokens,
                ctc_timestamp_probabilities=finalize_output.ctc_timestamp_probabilities,
                ctc_timestamp_lens=finalize_output.ctc_timestamp_lens,
                tts_ctc_tokens=finalize_output.tts_ctc_tokens,
                tts_ctc_probabilities=finalize_output.tts_ctc_probabilities,
                tts_ctc_lens=finalize_output.tts_ctc_lens,
            )

    @staticmethod
    def _load_audio_for_inference(audio_path: str, target_sample_rate: int) -> torch.Tensor:
        """
        Load context audio and resample if needed.
        Returns tensor of shape (1, num_samples).
        """
        audio, sr = sf.read(audio_path, dtype='float32')
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)
        audio = torch.from_numpy(audio).unsqueeze(0)
        if sr != target_sample_rate:
            with fp32_precision():
                audio = resample(waveform=audio.float(), orig_freq=sr, new_freq=target_sample_rate)
        return audio

    @staticmethod
    def _adjust_audio_to_duration_for_inference(
        audio: torch.Tensor,
        sample_rate: int,
        target_duration: float,
        codec_model_samples_per_frame: int,
    ) -> torch.Tensor:
        """
        Match the same duration-alignment logic used in magpietts_streaming_inference.py.
        """
        num_codec_frames = int(target_duration * sample_rate / codec_model_samples_per_frame)
        target_num_samples = num_codec_frames * codec_model_samples_per_frame
        current_num_samples = audio.size(1)

        if current_num_samples >= target_num_samples:
            audio = audio[:, :target_num_samples]
        else:
            num_repeats = int(np.ceil(target_num_samples / current_num_samples))
            audio_repeated = audio.repeat(1, num_repeats)
            audio = audio_repeated[:, :target_num_samples]
        return audio

    def do_tts(
        self,
        transcript: str,
        context_audio_file_path: Optional[str] = None,
        context_text: str = "[NO TEXT CONTEXT]",
        main_tokenizer_name: Optional[str] = None,
        context_audio_duration: float = 5.0,
        use_cfg: bool = True,
        cfg_scale: float = 2.5,
        temperature: float = 0.7,
        topk: int = 80,
        max_steps: int = 330,
        gt_phoneme_text: Optional[str] = None,
        precomputed_context_audio_embedding: Optional[torch.Tensor] = None,
        precomputed_context_audio_embedding_lens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate speech from transcript using EasyMagpie inference with optional context text/audio.
        Optionally accepts ground-truth phoneme text (IPA string) for decoder-only inference.
        A precomputed context audio embedding may be supplied while context text is embedded normally.
        """
        if transcript is None or transcript.strip() == "":
            raise ValueError("`transcript` must be a non-empty string.")

        device = next(self.parameters()).device
        transcript = transcript.strip()
        context_text = (context_text or "[NO TEXT CONTEXT]").strip()
        if precomputed_context_audio_embedding is None and precomputed_context_audio_embedding_lens is not None:
            raise ValueError(
                "`precomputed_context_audio_embedding_lens` requires `precomputed_context_audio_embedding`."
            )
        if main_tokenizer_name is None:
            # Match model init behavior: default to first configured tokenizer.
            main_tokenizer_name = list(self.cfg.text_tokenizers.keys())[0]
        if main_tokenizer_name not in self.tokenizer.tokenizers:
            raise ValueError(
                f"Unknown main_tokenizer_name='{main_tokenizer_name}'. "
                f"Available tokenizers: {list(self.tokenizer.tokenizers.keys())}"
            )

        text_tokens = tokenize_text_with_phoneme_spans(
            text_tokenizer=self.tokenizer,
            text_str=transcript,
            tokenizer_name=main_tokenizer_name,
            enable_phoneme_text_input=self.enable_phoneme_text_input,
            phoneme_tokenizer=self.phoneme_tokenizer,
            text_phoneme_token_offset=self.text_phoneme_token_offset,
            bop_marker=self.phoneme_text_bop_marker,
            eop_marker=self.phoneme_text_eop_marker,
        ) + [self.eos_id]
        text = torch.tensor([text_tokens], dtype=torch.long, device=device)
        text_lens = torch.tensor([len(text_tokens)], dtype=torch.long, device=device)
        context_text_tokens = self.tokenizer.encode(context_text, tokenizer_name=self.text_conditioning_tokenizer_name)
        context_text_tensor = torch.tensor([context_text_tokens], dtype=torch.long, device=device)
        context_text_lens = torch.tensor([len(context_text_tokens)], dtype=torch.long, device=device)

        batch = {
            'text': text,
            'text_lens': text_lens,
            'context_text_tokens': context_text_tensor,
            'context_text_tokens_lens': context_text_lens,
        }
        if precomputed_context_audio_embedding is not None:
            if context_audio_file_path is not None and context_audio_file_path.strip() != "":
                raise ValueError(
                    "`context_audio_file_path` cannot be combined with `precomputed_context_audio_embedding`."
                )
            if precomputed_context_audio_embedding.ndim == 2:
                precomputed_context_audio_embedding = precomputed_context_audio_embedding.unsqueeze(0)
            if precomputed_context_audio_embedding.ndim != 3 or precomputed_context_audio_embedding.size(0) != 1:
                raise ValueError(
                    "`precomputed_context_audio_embedding` must have shape (time, embedding_dim) "
                    "or (1, time, embedding_dim) for `do_tts`."
                )
            if precomputed_context_audio_embedding_lens is None:
                precomputed_context_audio_embedding_lens = torch.tensor(
                    [precomputed_context_audio_embedding.size(1)], dtype=torch.long
                )
            batch['precomputed_context_audio_embedding'] = precomputed_context_audio_embedding.to(device)
            batch['precomputed_context_audio_embedding_lens'] = precomputed_context_audio_embedding_lens.to(device)
        else:
            if context_audio_file_path is not None and context_audio_file_path.strip() != "":
                context_audio = self._load_audio_for_inference(context_audio_file_path, self.sample_rate)
                context_audio = self._adjust_audio_to_duration_for_inference(
                    context_audio,
                    self.sample_rate,
                    context_audio_duration,
                    self.codec_model_samples_per_frame,
                )
                context_audio = context_audio.to(device)
                context_audio_lens = torch.tensor([context_audio.size(1)], dtype=torch.long, device=device)
                with torch.inference_mode():
                    context_audio_codes, context_audio_codes_lens = self._codec_helper.audio_to_codes(
                        context_audio, context_audio_lens
                    )
            else:
                context_audio_codes = torch.zeros(
                    1,
                    self.data_num_audio_codebooks,
                    0,
                    dtype=torch.long,
                    device=device,
                )
                context_audio_codes_lens = torch.zeros(1, dtype=torch.long, device=device)

            batch.update(
                {
                    'context_audio_codes': context_audio_codes,
                    'context_audio_codes_lens': context_audio_codes_lens,
                }
            )
        phoneme_input_type = 'pred'
        if gt_phoneme_text is not None:
            if self.phoneme_tokenizer is None:
                raise ValueError(
                    "Model does not have a phoneme tokenizer configured, but gt_phoneme_text was provided."
                )
            gt_phoneme_text = gt_phoneme_text.strip()
            if gt_phoneme_text == "":
                raise ValueError("`gt_phoneme_text` must be a non-empty string when provided.")
            gt_phoneme_tokens = self.phoneme_tokenizer.encode(gt_phoneme_text)
            gt_phoneme_tokens = (
                [self.phoneme_tokenizer.bos_token_id] + gt_phoneme_tokens + [self.phoneme_tokenizer.eos_token_id]
            )
            if len(gt_phoneme_tokens) == 0:
                raise ValueError("Failed to encode `gt_phoneme_text` into phoneme tokens.")
            batch['phoneme_tokens'] = torch.tensor([gt_phoneme_tokens], dtype=torch.long, device=device)
            batch['phoneme_tokens_lens'] = torch.tensor([len(gt_phoneme_tokens)], dtype=torch.long, device=device)
            phoneme_input_type = 'gt'

        with torch.inference_mode():
            output = self.infer_batch(
                batch=batch,
                max_decoder_steps=max_steps,
                temperature=temperature,
                topk=topk,
                use_cfg=use_cfg,
                cfg_scale=cfg_scale,
                phoneme_input_type=phoneme_input_type,
                phoneme_sampling_method='argmax',
                use_teacher_forced=False,
                use_inference_mode=True,
            )
        return output.predicted_audio, output.predicted_audio_lens

    @classmethod
    def list_available_models(cls) -> List[PretrainedModelInfo]:
        """Return metadata for pretrained models exposed by this class."""
        return []

    def _validate_precomputed_context_audio(
        self,
        precomputed_context_audio_embedding: Optional[torch.Tensor],
        precomputed_context_audio_embedding_lens: Optional[torch.Tensor],
        batch_size: int,
    ) -> bool:
        """Validate paired precomputed audio tensors and return whether they were supplied.

        Raises:
            ValueError: If only one tensor is supplied, the tensor shapes do not match the expected
                batch size or embedding dimension, or lengths are outside the padded sequence bounds.
        """
        has_precomputed_audio = precomputed_context_audio_embedding is not None
        if has_precomputed_audio != (precomputed_context_audio_embedding_lens is not None):
            raise ValueError(
                "`precomputed_context_audio_embedding` and `precomputed_context_audio_embedding_lens` "
                "must be provided together."
            )
        if not has_precomputed_audio:
            return False
        if precomputed_context_audio_embedding.ndim != 3:
            raise ValueError("`precomputed_context_audio_embedding` must have shape (batch, time, embedding_dim).")
        if precomputed_context_audio_embedding.shape[0] != batch_size:
            raise ValueError("Precomputed context audio batch size must match context text batch size.")
        if precomputed_context_audio_embedding.shape[2] != self.cfg.embedding_dim:
            raise ValueError(
                f"Precomputed context audio embedding dimension is "
                f"{precomputed_context_audio_embedding.shape[2]}, but the model expects {self.cfg.embedding_dim}."
            )
        max_audio_len = precomputed_context_audio_embedding.shape[1]
        if precomputed_context_audio_embedding_lens.shape != (batch_size,):
            raise ValueError("`precomputed_context_audio_embedding_lens` must have shape (batch,).")
        if torch.any(precomputed_context_audio_embedding_lens < 0) or torch.any(
            precomputed_context_audio_embedding_lens > max_audio_len
        ):
            raise ValueError("Precomputed context audio lengths must be between 0 and the padded length.")
        return True

    def _predict_aligned_text_tokens(self, state: StreamingState) -> torch.Tensor:
        """Predict one BPE label from each conditional audio-prediction state."""
        hidden = state.last_hidden[: state.config.batch_size, -1, :]
        logits = self.aligned_text_head(hidden)
        return logits.masked_fill(~self._aligned_text_output_mask, -torch.inf).argmax(dim=-1)

    def _finalize_aligned_text_predictions(
        self, state: StreamingState
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Crop one BPE per decoder step to the retained, unpadded audio interval."""
        return self._finalize_frame_predictions(state, state.all_aligned_text_predictions, self.pad_id)

    def _finalize_frame_predictions(
        self, state: StreamingState, history: Optional[List[torch.Tensor]], pad_id: int, *, include_eos: bool = False
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Crop passive predictions to the audio interval, optionally retaining its EOS step."""
        if history is None:
            return None, None
        batch_size, device = state.config.batch_size, state.config.device
        lengths = torch.zeros(batch_size, dtype=torch.long, device=device)
        total_frames = sum(prediction.size(-1) for prediction in state.all_predictions)
        total_steps = total_frames // self.frame_stacking_factor
        if len(history) != total_steps:
            raise ValueError('Frame prediction history must contain one label per audio decoder step')
        if not total_steps:
            return torch.full((batch_size, 0), pad_id, dtype=torch.long, device=device), lengths
        tokens = torch.stack(history, dim=1)
        starts = torch.div(
            state.audio_prediction_start_idx.clamp_min(0), self.frame_stacking_factor, rounding_mode='floor'
        )
        end_frames = torch.where(
            state.audio_prediction_end_idx >= 0,
            state.audio_prediction_end_idx,
            torch.full_like(state.audio_prediction_end_idx, total_frames),
        )
        ends = torch.div(
            end_frames + self.frame_stacking_factor - 1, self.frame_stacking_factor, rounding_mode='floor'
        )
        if include_eos:
            ends = torch.where(
                state.audio_prediction_end_idx >= 0,
                torch.div(end_frames, self.frame_stacking_factor, rounding_mode='floor') + 1,
                ends,
            )
        starts, ends = starts.clamp(0, total_steps), ends.clamp(0, total_steps)
        lengths = torch.where(
            state.audio_prediction_start_idx >= 0, (ends - starts).clamp_min(0), torch.zeros_like(starts)
        )
        positions = torch.arange(int(lengths.max()) if batch_size else 0, device=device).unsqueeze(0)
        indices = (positions + starts.unsqueeze(1)).clamp(max=total_steps - 1)
        padding = positions >= lengths.unsqueeze(1)
        for _ in tokens.shape[2:]:
            indices, padding = indices.unsqueeze(-1), padding.unsqueeze(-1)
        result = tokens.gather(1, indices.expand(*indices.shape[:2], *tokens.shape[2:]))
        return result.masked_fill(padding, pad_id), lengths

    def _finalize_ctc_timestamp_predictions(self, state, *, source='aligner'):
        """Crop the two CTC subframes per audio frame, excluding speech EOS."""
        prefix = 'ctc_timestamp' if source == 'aligner' else 'tts_ctc'
        history = getattr(state, f'all_{prefix}_predictions', None)
        if history is None:
            return None, None, None
        tokens, lengths = self._finalize_frame_predictions(state, history, IGNORE_INDEX)
        probabilities, _ = self._finalize_frame_predictions(state, getattr(state, f'all_{prefix}_probabilities'), 0)
        return (
            tokens.reshape(tokens.size(0), -1),
            probabilities.reshape(probabilities.size(0), -1).float(),
            2 * lengths,
        )
