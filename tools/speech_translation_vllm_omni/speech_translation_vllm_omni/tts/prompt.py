# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from functools import cache, cached_property
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .config import EasyMagpieOmniArch
from .tokenizer import EasyMagpieTextTokenizer

_SPANISH_CONTEXT = "[ES]"


class SynthesisPrompt:
    """Build the EasyMagpie prefill for Spanish speech."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        config = json.loads((model_dir / "config.json").read_text())
        self.arch = EasyMagpieOmniArch.from_hf_config(SimpleNamespace(**config))
        eos = config.get("text_eos_id")
        self.text_eos_id = int(eos) if eos is not None else int(config["text_vocab_size"]) - 2
        self.prefill_size = self.arch.text_prefill_num

    @property
    def reference_sample_rate(self) -> int | None:
        return self.arch.codec_input_sample_rate if self.arch.supports_reference_audio else None

    @cached_property
    def tokenizer(self) -> EasyMagpieTextTokenizer:
        return EasyMagpieTextTokenizer.from_pretrained(str(self.model_dir))

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.base_tokenizer.encode(text, add_special_tokens=False)

    def build(self, reference: tuple[np.ndarray, int] | None, voice: str) -> dict:
        info = {
            "context_text": _SPANISH_CONTEXT,
            "temperature": 0.7,
            "top_k": 80,
            "text_prefill_num": self.prefill_size,
        }
        if reference is None:
            from .easymagpie import EasyMagpieTTSForConditionalGeneration

            prompt_len = EasyMagpieTTSForConditionalGeneration.get_prompt_len(
                voice, str(self.model_dir), tokenize=self.tokenizer.encode_context, context_text=_SPANISH_CONTEXT
            )
            info["speaker_id"] = voice
            return {"prompt_token_ids": [0] * (prompt_len + self.prefill_size), "additional_information": info}

        self.arch.ensure_reference_audio_available()
        waveform, sample_rate = reference
        if sample_rate != self.arch.codec_input_sample_rate:
            raise ValueError(f"EasyMagpie expects {self.arch.codec_input_sample_rate} Hz reference audio")
        context_len = len(self.tokenizer.encode_context(_SPANISH_CONTEXT))
        task_len = int(self.arch.num_task_embeddings > 0)
        return {
            "prompt_token_ids": (
                [0] * task_len + [self.arch.audio_input_token_id] + [0] * (context_len + self.prefill_size)
            ),
            "additional_information": info,
            "multi_modal_data": {"audio": [(waveform, sample_rate)]},
        }


@cache
def load_synthesis_prompt(model_dir: Path) -> SynthesisPrompt:
    return SynthesisPrompt(model_dir)
