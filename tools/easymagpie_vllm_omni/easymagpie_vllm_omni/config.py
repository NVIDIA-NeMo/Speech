# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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
"""EasyMagpieTTS architecture configuration for vLLM-Omni."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from math import prod
from typing import Any

# Each audio codebook appends BOS, EOS, context, mask, and reserved tokens.
NUM_SPECIAL_AUDIO_TOKENS: int = 8

# Stage 0 uses this for prefill/non-audio rows. Every sampled codec token and
# audio control token is non-negative.
NO_AUDIO_FRAME: int = -1


# Offsets within the trailing special-token block.
SPECIAL_AUDIO_BOS: int = 0
SPECIAL_AUDIO_EOS: int = 1
SPECIAL_AUDIO_CONTEXT_BOS: int = 2
SPECIAL_AUDIO_CONTEXT_EOS: int = 3
SPECIAL_AUDIO_MASK: int = 4
SPECIAL_AUDIO_USER_SPEAKING: int = 5
SPECIAL_AUDIO_USER_SPEAKING_END: int = 6


@dataclass
class EasyMagpieOmniArch:
    """Static architecture description for an EasyMagpieTTS checkpoint."""

    hidden_dim: int = 1536
    embedding_dim: int = 1536
    audio_embedding_dim: int = 1536

    num_audio_codebooks: int = 8
    codebook_size: int = 1024
    frame_stacking_factor: int = 2

    # v1 predicts each frame with an intra-frame local transformer. v2 uses a
    # sequence-cached Nemotron-H predictor that must run on every backbone row.
    acoustic_predictor_type: str = "local_transformer"

    # v2 embeds codec indices by dequantizing their FSQ latents and applying one
    # learned projection. v1 keeps one learned embedding table per channel.
    use_codec_latent_audio_embedding: bool = False
    codec_num_levels_per_group: list[int] = field(default_factory=list)

    phoneme_stacking_factor: int = 1
    phoneme_vocab_size: int = 2051

    # Text EOS is normally the second-to-last text-vocabulary row. Multiturn
    # checkpoints append an interruption token after CFG_UNK, so converters pin
    # the actual ID explicitly instead of deriving it from the final table size.
    text_eos_id: int | None = None
    use_multiturn_dataset: bool = False
    condition_on_user_speech: bool = False
    use_user_speaking_token: bool = False
    use_user_speaking_end_token: bool = False

    # A valid dummy-backbone token used as the raw-audio placeholder. vLLM's
    # multimodal processor expands one occurrence to the codec encoder's rows.
    audio_input_token_id: int = 1
    max_audio_seconds: float = 30.0

    # Conversion opt-in. When true, the converted artifact includes both the
    # codec encoder and the reference-speaker Transformer needed for raw audio.
    codec_encoder_bundled: bool = False
    codec_input_sample_rate: int = 16000
    codec_samples_per_frame: int = 640
    reference_speaker_encoder_n_layers: int = 1
    reference_speaker_encoder_d_ffn: int = 3072
    reference_speaker_encoder_n_heads: int = 12
    reference_speaker_encoder_kernel_size: int = 1
    reference_speaker_encoder_max_length: int = 4096

    # The text/phoneme/audio streams are temporally offset: at decode step ``k``
    # the text channel consumes ``text_tokens[k]``, the phoneme channel starts at
    # ``k == streaming_phonemes_delay`` (seeded with phoneme BOS), and the audio
    # channel starts at ``k == streaming_speech_delay`` (seeded with audio BOS).
    # Both default to 0 (lock-step), which reproduces a non-delayed / "full" mode.
    streaming_phonemes_delay: int = 0
    streaming_speech_delay: int = 0

    # Phoneme special-token ids (into the per-stack ``phoneme_embeddings`` table)
    # and the confidence→UNK replacement threshold. ``None`` falls back to the
    # IPABPETokenizer convention (bos/eos/unk = vocab-3/-2/-1).
    phoneme_bos_id: int | None = None
    phoneme_eos_id: int | None = None
    phoneme_unk_id: int | None = None
    phoneme_pad_id: int | None = None
    phoneme_confidence_unk_threshold: float = 0.0

    # Optional checkpoint-trained pointwise acoustic stop head. These defaults
    # preserve artifacts/checkpoints that use only native acoustic EOS tokens.
    use_eos_head: bool = False
    eos_head_hidden_dim: int = 128
    eos_head_use_for_stopping: bool = False
    eos_head_threshold: float = 0.5

    # Number of task embeddings; zero disables task conditioning.
    num_task_embeddings: int = 0

    local_transformer_n_layers: int = 3
    local_transformer_n_heads: int = 12
    local_transformer_hidden_dim: int = 1536

    # Optional checkpoint-specific special-token ids.
    forced_audio_bos_id: int | None = None
    forced_audio_eos_id: int | None = None
    forced_mask_token_id: int | None = None
    forced_audio_user_speaking_id: int | None = None
    forced_audio_user_speaking_end_id: int | None = None

    longform: bool = False
    codec_silence_codes: list[int] = field(default_factory=list)
    user_silence_codes: list[list[int]] = field(default_factory=list)

    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self, *, text_vocab_size: int | None = None) -> None:
        """Reject architecture variants the current vLLM implementation cannot serve."""

        if type(self.use_eos_head) is not bool or type(self.eos_head_use_for_stopping) is not bool:
            raise ValueError("EOS-head enable/stopping options must be booleans")
        if self.eos_head_use_for_stopping and not self.use_eos_head:
            raise ValueError("eos_head_use_for_stopping requires use_eos_head")
        if type(self.eos_head_hidden_dim) is not int or self.eos_head_hidden_dim < 1:
            raise ValueError("eos_head_hidden_dim must be a positive integer")
        if (
            isinstance(self.eos_head_threshold, bool)
            or not isinstance(self.eos_head_threshold, (int, float))
            or not math.isfinite(self.eos_head_threshold)
            or not 0.0 < self.eos_head_threshold < 1.0
        ):
            raise ValueError("eos_head_threshold must be strictly between zero and one")
        if self.use_eos_head and (
            self.acoustic_predictor_type != 'acoustic_codes_predictor' or self.frame_stacking_factor != 1
        ):
            raise ValueError("EOS-head inference requires the v2 acoustic predictor and frame stacking one")
        if self.user_silence_codes and (
            len(self.user_silence_codes) != 5
            or any(len(row) != self.num_stacked_codebooks for row in self.user_silence_codes)
            or any(
                type(code) is not int or not 0 <= code < self.codebook_size
                for row in self.user_silence_codes
                for code in row
            )
        ):
            raise ValueError("user_silence_codes must contain five complete model-domain codec frames")

        positive_fields = (
            "hidden_dim",
            "embedding_dim",
            "audio_embedding_dim",
            "num_audio_codebooks",
            "codebook_size",
            "frame_stacking_factor",
            "codec_input_sample_rate",
            "codec_samples_per_frame",
            "reference_speaker_encoder_n_layers",
            "reference_speaker_encoder_d_ffn",
            "reference_speaker_encoder_n_heads",
            "reference_speaker_encoder_kernel_size",
            "reference_speaker_encoder_max_length",
        )
        for name in positive_fields:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")

        if self.acoustic_predictor_type not in {"local_transformer", "acoustic_codes_predictor"}:
            raise ValueError(
                "acoustic_predictor_type must be 'local_transformer' or 'acoustic_codes_predictor', got "
                f"{self.acoustic_predictor_type!r}"
            )
        if self.acoustic_predictor_type == "local_transformer":
            for name in (
                "local_transformer_n_layers",
                "local_transformer_n_heads",
                "local_transformer_hidden_dim",
            ):
                if getattr(self, name) <= 0:
                    raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
            if self.local_transformer_hidden_dim % self.local_transformer_n_heads != 0:
                raise ValueError(
                    "local_transformer_hidden_dim must be divisible by local_transformer_n_heads for the current "
                    "attention implementation; extend EasyMagpieLocalTransformerPredictor to support other head "
                    "layouts. Got "
                    f"{self.local_transformer_hidden_dim} and {self.local_transformer_n_heads}."
                )
        elif self.acoustic_predictor_type == "acoustic_codes_predictor":
            if not self.use_codec_latent_audio_embedding:
                raise ValueError("v2 serving currently requires use_codec_latent_audio_embedding=True")
            if not self.codec_num_levels_per_group or any(level <= 1 for level in self.codec_num_levels_per_group):
                raise ValueError("codec_num_levels_per_group must contain FSQ levels greater than one")
            if prod(self.codec_num_levels_per_group) != self.codebook_size:
                raise ValueError(
                    "codec_num_levels_per_group must multiply to codebook_size; got "
                    f"{prod(self.codec_num_levels_per_group)} and {self.codebook_size}"
                )

        if self.hidden_dim != self.embedding_dim:
            raise ValueError(
                "hidden_dim must equal embedding_dim because the vLLM backbone currently consumes text/audio "
                "embeddings without an input projection. Add the corresponding projection to support unequal widths; "
                f"got hidden_dim={self.hidden_dim}, embedding_dim={self.embedding_dim}."
            )
        phonemes_enabled = self.phoneme_vocab_size > 0 and self.phoneme_stacking_factor > 0
        if phonemes_enabled != (self.phoneme_vocab_size > 0 or self.phoneme_stacking_factor > 0):
            raise ValueError(
                "phoneme_vocab_size and phoneme_stacking_factor must be both enabled or both disabled; "
                f"got {self.phoneme_vocab_size} and {self.phoneme_stacking_factor}."
            )
        if self.phoneme_vocab_size < 0 or self.phoneme_stacking_factor < 0:
            raise ValueError("phoneme_vocab_size and phoneme_stacking_factor cannot be negative")
        if phonemes_enabled:
            if self.phoneme_vocab_size < 3:
                raise ValueError("phoneme_vocab_size must include at least BOS, EOS, and UNK tokens")
            phoneme_ids = {
                "phoneme_bos_id": self.resolved_phoneme_bos_id,
                "phoneme_eos_id": self.resolved_phoneme_eos_id,
                "phoneme_unk_id": self.resolved_phoneme_unk_id,
            }
            for name, token_id in phoneme_ids.items():
                if not 0 <= token_id < self.phoneme_vocab_size:
                    raise ValueError(f"{name}={token_id} must be in [0, {self.phoneme_vocab_size})")
            if len(set(phoneme_ids.values())) != len(phoneme_ids):
                raise ValueError("phoneme BOS, EOS, and UNK token ids must be distinct")
            if self.phoneme_pad_id is not None and (
                type(self.phoneme_pad_id) is not int or self.phoneme_pad_id >= self.phoneme_vocab_size
            ):
                raise ValueError("phoneme_pad_id must be an integer padding sentinel or phoneme vocabulary index")
        if not 0.0 <= self.phoneme_confidence_unk_threshold <= 1.0:
            raise ValueError("phoneme_confidence_unk_threshold must be in [0, 1]")

        if self.streaming_phonemes_delay < 0 or self.streaming_speech_delay < 0:
            raise ValueError("streaming delays cannot be negative")
        if (self.streaming_phonemes_delay or self.streaming_speech_delay) and (
            self.streaming_speech_delay <= self.streaming_phonemes_delay
        ):
            raise ValueError(
                "streaming_speech_delay must be greater than streaming_phonemes_delay for delayed streaming; "
                "extend the prefill/decode scheduling before using other delay layouts. Got "
                f"{self.streaming_speech_delay} and {self.streaming_phonemes_delay}."
            )

        audio_special_ids = {
            "forced_audio_bos_id" if self.forced_audio_bos_id is not None else "audio_bos_id": self.audio_bos_id,
            "forced_audio_eos_id" if self.forced_audio_eos_id is not None else "audio_eos_id": self.audio_eos_id,
            "forced_mask_token_id" if self.forced_mask_token_id is not None else "mask_token_id": self.mask_token_id,
        }
        if self.use_user_speaking_token:
            name = (
                "forced_audio_user_speaking_id"
                if self.forced_audio_user_speaking_id is not None
                else "audio_user_speaking_id"
            )
            audio_special_ids[name] = self.audio_user_speaking_id
        if self.use_user_speaking_end_token:
            name = (
                "forced_audio_user_speaking_end_id"
                if self.forced_audio_user_speaking_end_id is not None
                else "audio_user_speaking_end_id"
            )
            audio_special_ids[name] = self.audio_user_speaking_end_id
        special_start = self.codebook_size
        special_end = self.num_all_tokens_per_codebook
        for name, token_id in audio_special_ids.items():
            if not special_start <= token_id < special_end:
                raise ValueError(
                    f"{name}={token_id} must be in the special-token range [{special_start}, {special_end})"
                )
        if len(set(audio_special_ids.values())) != len(audio_special_ids):
            raise ValueError("enabled audio special token ids must be distinct")

        if self.num_task_embeddings < 0:
            raise ValueError("num_task_embeddings cannot be negative")
        if self.audio_input_token_id < 0:
            raise ValueError("audio_input_token_id cannot be negative")
        if self.max_audio_seconds <= 0:
            raise ValueError("max_audio_seconds must be positive")
        if self.codec_encoder_bundled:
            if self.reference_speaker_encoder_kernel_size % 2 == 0:
                raise ValueError("reference_speaker_encoder_kernel_size must be odd")
            if self.embedding_dim % self.reference_speaker_encoder_n_heads:
                raise ValueError("embedding_dim must be divisible by reference_speaker_encoder_n_heads")
        if self.condition_on_user_speech and not self.use_multiturn_dataset:
            raise ValueError("condition_on_user_speech requires use_multiturn_dataset=True")
        if self.condition_on_user_speech and not self.use_user_speaking_token:
            raise ValueError("condition_on_user_speech requires use_user_speaking_token=True")
        if self.use_user_speaking_end_token and not self.use_user_speaking_token:
            raise ValueError("use_user_speaking_end_token requires use_user_speaking_token=True")
        if text_vocab_size is not None:
            if text_vocab_size <= 0:
                raise ValueError(f"text_vocab_size must be positive, got {text_vocab_size}")
            if self.audio_input_token_id >= text_vocab_size:
                raise ValueError(f"audio_input_token_id={self.audio_input_token_id} must be in [0, {text_vocab_size})")
            text_eos_id = self.resolved_text_eos_id(text_vocab_size)
            if not 0 <= text_eos_id < text_vocab_size:
                raise ValueError(f"text_eos_id={text_eos_id} must be in [0, {text_vocab_size})")
        if self.longform:
            if (
                self.acoustic_predictor_type != "acoustic_codes_predictor"
                or self.frame_stacking_factor != 1
                or self.streaming_phonemes_delay + 2 != self.streaming_speech_delay
            ):
                raise ValueError("native user-audio prefill requires v2, S=1, and speech_delay=phonemes_delay+2")
            if len(self.codec_silence_codes) != self.num_audio_codebooks or any(
                code < 0 or code >= self.codebook_size for code in self.codec_silence_codes
            ):
                raise ValueError("native user-audio prefill requires one valid silence code per codebook")

    @property
    def num_stacked_codebooks(self) -> int:
        """Number of independent codebooks the model autoregresses over (``C * S``)."""
        return self.num_audio_codebooks * self.frame_stacking_factor

    @property
    def codec_samples_per_row(self) -> int:
        """Input waveform samples represented by one stacked acoustic row."""
        return self.codec_samples_per_frame * self.frame_stacking_factor

    def codec_num_frames(self, num_samples: int) -> int:
        """Number of unstacked codec frames after right-padding the waveform."""
        if num_samples <= 0:
            raise ValueError("audio must contain at least one sample")
        return (num_samples + self.codec_samples_per_frame - 1) // self.codec_samples_per_frame

    def reference_audio_num_rows(self, num_samples: int) -> int:
        """Reference-speaker rows including context BOS and stacked EOS."""
        frames = self.codec_num_frames(num_samples)
        return 1 + (frames + self.frame_stacking_factor) // self.frame_stacking_factor

    def user_audio_num_rows(self, num_samples: int) -> int:
        """User-history rows including the leading user-speaking profile row."""
        frames = self.codec_num_frames(num_samples)
        if self.longform:
            return frames + self.streaming_speech_delay - 1
        return 1 + (frames + self.frame_stacking_factor - 1) // self.frame_stacking_factor

    @property
    def text_prefill_num(self) -> int:
        """Text-led decode positions that can be folded into causal prefill.

        Positions before ``streaming_phonemes_delay`` have no phoneme input.
        The next position is also deterministic because it receives phoneme
        BOS, so it can be prefetched as long as speech starts later.
        """
        if self.phoneme_vocab_size <= 0 or self.phoneme_stacking_factor <= 0:
            return 0
        if self.streaming_speech_delay <= 0:
            return 0
        if self.streaming_speech_delay <= self.streaming_phonemes_delay:
            raise ValueError(
                "streaming_speech_delay must be greater than streaming_phonemes_delay for text-led prefill"
            )
        return self.streaming_phonemes_delay + 1

    @property
    def num_all_tokens_per_codebook(self) -> int:
        """Per-codebook vocabulary size including the trailing special tokens."""
        return self.codebook_size + NUM_SPECIAL_AUDIO_TOKENS

    @property
    def audio_bos_id(self) -> int:
        """Embedding-table id of the audio BOS token."""
        if self.forced_audio_bos_id is not None:
            return self.forced_audio_bos_id
        return self.codebook_size + SPECIAL_AUDIO_BOS

    @property
    def audio_eos_id(self) -> int:
        """Embedding-table id of the audio EOS token."""
        if self.forced_audio_eos_id is not None:
            return self.forced_audio_eos_id
        return self.codebook_size + SPECIAL_AUDIO_EOS

    @property
    def context_audio_bos_id(self) -> int:
        """Embedding-table id of the context-audio BOS token."""
        return self.codebook_size + SPECIAL_AUDIO_CONTEXT_BOS

    @property
    def context_audio_eos_id(self) -> int:
        """Embedding-table id of the context-audio EOS token."""
        return self.codebook_size + SPECIAL_AUDIO_CONTEXT_EOS

    @property
    def supports_reference_audio(self) -> bool:
        """Whether conversion bundled the checkpoint's reference-audio tower."""
        return self.codec_encoder_bundled

    def ensure_reference_audio_available(self) -> None:
        """Raise unless this artifact was converted with both audio encoders."""
        if not self.supports_reference_audio:
            raise RuntimeError(
                "This EasyMagpie artifact was converted without the optional raw-audio encoder tower. "
                "Use speaker_id, or reconvert with --bundle-audio-encoders to enable raw-audio conditioning."
            )

    @property
    def is_multiturn_checkpoint(self) -> bool:
        """Whether the source checkpoint was trained for raw user-speech history."""
        return self.use_multiturn_dataset and self.condition_on_user_speech

    @property
    def supports_user_audio_prefill(self) -> bool:
        """Whether this converted artifact can accept raw user-audio history."""
        return self.is_multiturn_checkpoint and self.codec_encoder_bundled

    def require_user_audio_prefill(self) -> None:
        """Raise unless artifact configuration permits multi-turn user-audio prefill."""
        if not self.use_multiturn_dataset:
            raise RuntimeError(
                "This converted EasyMagpie checkpoint is not multi-turn-capable "
                "(config use_multiturn_dataset is false). Use a multi-turn checkpoint and reconvert it."
            )
        if not self.condition_on_user_speech:
            raise RuntimeError(
                "This multi-turn EasyMagpie checkpoint does not condition on raw user speech "
                "(config condition_on_user_speech is false)."
            )
        if not self.codec_encoder_bundled:
            raise RuntimeError(
                "This checkpoint is multi-turn-capable, but this converted artifact omits the raw-audio encoder tower. "
                "Reconvert with --bundle-audio-encoders to accept user audio history."
            )

    @property
    def mask_token_id(self) -> int:
        """Embedding-table id of the MaskGit MASK token."""
        if self.forced_mask_token_id is not None:
            return self.forced_mask_token_id
        return self.codebook_size + SPECIAL_AUDIO_MASK

    @property
    def audio_user_speaking_id(self) -> int:
        """Embedding-table id used while the user is speaking."""
        if self.forced_audio_user_speaking_id is not None:
            return self.forced_audio_user_speaking_id
        return self.codebook_size + SPECIAL_AUDIO_USER_SPEAKING

    @property
    def audio_user_speaking_end_id(self) -> int:
        """Embedding-table id used at the user-to-agent boundary."""
        if self.forced_audio_user_speaking_end_id is not None:
            return self.forced_audio_user_speaking_end_id
        return self.codebook_size + SPECIAL_AUDIO_USER_SPEAKING_END

    @property
    def resolved_phoneme_bos_id(self) -> int:
        """Phoneme BOS id, falling back to the IPABPETokenizer convention (vocab-3)."""
        return self.phoneme_bos_id if self.phoneme_bos_id is not None else self.phoneme_vocab_size - 3

    @property
    def resolved_phoneme_eos_id(self) -> int:
        """Phoneme EOS id, falling back to the IPABPETokenizer convention (vocab-2)."""
        return self.phoneme_eos_id if self.phoneme_eos_id is not None else self.phoneme_vocab_size - 2

    @property
    def resolved_phoneme_unk_id(self) -> int:
        """Phoneme UNK id, falling back to the IPABPETokenizer convention (vocab-1)."""
        return self.phoneme_unk_id if self.phoneme_unk_id is not None else self.phoneme_vocab_size - 1

    def resolved_text_eos_id(self, text_vocab_size: int) -> int:
        """Text EOS id, preserving the legacy second-to-last-row convention."""
        return self.text_eos_id if self.text_eos_id is not None else text_vocab_size - 2

    @classmethod
    def from_hf_config(cls, hf_config: Any) -> "EasyMagpieOmniArch":
        """Build an arch description from a vLLM ``hf_config``.

        Attributes present on ``hf_config`` override the defaults; unknown
        attributes are ignored.
        """
        defaults = cls()
        kwargs: dict[str, Any] = {}
        for f in (
            "hidden_dim",
            "embedding_dim",
            "audio_embedding_dim",
            "num_audio_codebooks",
            "codebook_size",
            "frame_stacking_factor",
            "acoustic_predictor_type",
            "longform",
            "codec_silence_codes",
            "user_silence_codes",
            "use_codec_latent_audio_embedding",
            "codec_num_levels_per_group",
            "phoneme_stacking_factor",
            "phoneme_vocab_size",
            "text_eos_id",
            "use_multiturn_dataset",
            "condition_on_user_speech",
            "use_user_speaking_token",
            "use_user_speaking_end_token",
            "audio_input_token_id",
            "max_audio_seconds",
            "codec_encoder_bundled",
            "codec_input_sample_rate",
            "codec_samples_per_frame",
            "reference_speaker_encoder_n_layers",
            "reference_speaker_encoder_d_ffn",
            "reference_speaker_encoder_n_heads",
            "reference_speaker_encoder_kernel_size",
            "reference_speaker_encoder_max_length",
            "streaming_phonemes_delay",
            "streaming_speech_delay",
            "phoneme_bos_id",
            "phoneme_eos_id",
            "phoneme_unk_id",
            "phoneme_pad_id",
            "phoneme_confidence_unk_threshold",
            "use_eos_head",
            "eos_head_hidden_dim",
            "eos_head_use_for_stopping",
            "eos_head_threshold",
            "num_task_embeddings",
            "local_transformer_n_layers",
            "local_transformer_n_heads",
            "local_transformer_hidden_dim",
            "forced_audio_bos_id",
            "forced_audio_eos_id",
            "forced_mask_token_id",
            "forced_audio_user_speaking_id",
            "forced_audio_user_speaking_end_id",
        ):
            if hasattr(hf_config, f):
                kwargs[f] = getattr(hf_config, f)
        # ``hidden_size`` is the canonical HF name for the backbone width.
        if "hidden_dim" not in kwargs and hasattr(hf_config, "hidden_size"):
            kwargs["hidden_dim"] = hf_config.hidden_size
            kwargs.setdefault("embedding_dim", hf_config.hidden_size)
        merged = {**defaults.__dict__, **kwargs}
        merged.pop("extra", None)
        arch = cls(**merged)
        arch.validate(text_vocab_size=getattr(hf_config, "text_vocab_size", None))
        return arch

    def previous_audio_num_rows(self, num_samples: int) -> int:
        """Previous assistant speech, preceded by its own audio BOS row."""
        if self.longform:
            return self.codec_num_frames(num_samples) + 2 * self.streaming_speech_delay
        return self.user_audio_num_rows(num_samples)

    @property
    def user_audio_warmup_prefill_steps(self) -> int:
        return self.streaming_speech_delay - int(self.longform)

    def require_previous_audio_prefill(self) -> None:
        """Keep the extra assistant-history role an explicit serving opt-in."""
        self.require_user_audio_prefill()
        if not self.longform:
            raise RuntimeError("previous_audio requires longform=true in Stage-0 hf_overrides")

    def require_native_history_prefill(self) -> None:
        """Validate finalized-token continuation without requiring raw encoders."""
        if not (
            self.longform
            and self.acoustic_predictor_type == 'acoustic_codes_predictor'
            and self.frame_stacking_factor == self.phoneme_stacking_factor == 1
            and self.streaming_speech_delay == 5
            and self.streaming_phonemes_delay == 3
            and self.use_multiturn_dataset
            and self.condition_on_user_speech
            and self.use_user_speaking_token
            and self.use_user_speaking_end_token
        ):
            raise ValueError("Native history requires v2 single-frame multiturn conditioning with 5/3 delays")
        if len(self.user_silence_codes) != 5 or any(
            len(row) != self.num_stacked_codebooks
            or any(type(code) is not int or not 0 <= code < self.codebook_size for code in row)
            for row in self.user_silence_codes
        ):
            raise ValueError("Native history requires the exact five-frame encoding of 0.4s USER silence")


EASYMAGPIE_SMALLMAMBA = EasyMagpieOmniArch()
