# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in continuation architecture; the regular descriptor is unchanged."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
from easymagpie_vllm_omni.config import EasyMagpieOmniArch


@dataclass
class EasyMagpieLongformOmniArch(EasyMagpieOmniArch):
    enable_previous_audio: bool = False
    native_v2_user_audio_prefill: bool = False
    codec_silence_codes: list[int] = field(default_factory=list)

    def validate(self, *, text_vocab_size: int | None = None) -> None:
        super().validate(text_vocab_size=text_vocab_size)
        if self.native_v2_user_audio_prefill:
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

    @classmethod
    def from_hf_config(cls, hf_config):
        arch = super().from_hf_config(hf_config)
        arch.enable_previous_audio = bool(getattr(hf_config, "enable_previous_audio", False))
        arch.native_v2_user_audio_prefill = bool(getattr(hf_config, "native_v2_user_audio_prefill", False))
        arch.codec_silence_codes = list(getattr(hf_config, "codec_silence_codes", []) or [])
        arch.validate()
        return arch

    def user_audio_num_rows(self, num_samples: int) -> int:
        """User-history rows including the leading user-speaking profile row."""
        frames = self.codec_num_frames(num_samples)
        if self.native_v2_user_audio_prefill:
            return frames + self.streaming_speech_delay - 1
        return 1 + (frames + self.frame_stacking_factor - 1) // self.frame_stacking_factor

    def previous_audio_num_rows(self, num_samples: int) -> int:
        """Previous assistant speech, preceded by its own audio BOS row."""
        if self.native_v2_user_audio_prefill:
            return self.codec_num_frames(num_samples) + 2 * self.streaming_speech_delay
        return self.user_audio_num_rows(num_samples)

    @property
    def user_audio_warmup_prefill_steps(self) -> int:
        return self.streaming_speech_delay - int(self.native_v2_user_audio_prefill)

    def require_previous_audio_prefill(self) -> None:
        """Keep the extra assistant-history role an explicit serving opt-in."""
        self.require_user_audio_prefill()
        if not self.enable_previous_audio:
            raise RuntimeError("previous_audio requires enable_previous_audio=true in Stage-0 hf_overrides")
