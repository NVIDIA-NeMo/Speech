# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Fresh-request continuation using a fixed voice, silent user input, and previous speech."""
from __future__ import annotations

import re
import uuid

import numpy as np

from easymagpie_vllm_omni.config import EasyMagpieOmniArch


def build_longform_prompt(
    text: str,
    *,
    arch: EasyMagpieOmniArch,
    speaker_id: str,
    conditioning_rows: int,
    user_audio: tuple[np.ndarray, int] | None = None,
    previous_audio: tuple[np.ndarray, int] | None = None,
    previous_audio_tokens: list[list[int]] | np.ndarray | None = None,
    previous_text: str | None = None,
    previous_phoneme_tokens: list[int] | np.ndarray | None = None,
    language: str = "en",
    temperature: float = 0.7,
    top_k: int = 80,
    cfg_scale: float = 1.0,
    return_generation_state: bool = False,
    codec_context: str | None = None,
    codec_previous_audio_tokens: list[list[int]] | np.ndarray | None = None,
) -> dict:
    """Build one sentence's request; call ``omni.generate`` with a fresh ID each time.

    Omit ``user_audio`` for the ordinary first turn. Supplying previous text,
    finalized speech codes and actual predicted phonemes selects native
    previous-turn conditioning; its fixed silent USER turn is exported with the
    model. The waveform/audio-only compatibility path still requires exactly
    0.4 seconds of silent user audio. No generated audio is re-encoded by the
    native token path.
    """
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, (int, np.integer)) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if not text.strip() or not speaker_id.strip() or not language.strip() or conditioning_rows <= 0:
        raise ValueError("text, speaker_id, language, and conditioning_rows must be provided")
    if previous_text is not None or previous_phoneme_tokens is not None:
        prompt = _build_native_history_prompt(
            text,
            arch=arch,
            speaker_id=speaker_id,
            conditioning_rows=conditioning_rows,
            previous_audio=previous_audio,
            previous_audio_tokens=previous_audio_tokens,
            previous_text=previous_text,
            previous_phoneme_tokens=previous_phoneme_tokens,
            user_audio=user_audio,
            language=language,
            temperature=temperature,
            top_k=top_k,
            cfg_scale=cfg_scale,
        )
        return _generation_options(
            prompt, arch, return_generation_state, codec_context, codec_previous_audio_tokens, previous_audio_tokens
        )
    if user_audio is None:
        if previous_audio is not None or previous_audio_tokens is not None:
            raise ValueError("Token continuation requires previous_text and previous_phoneme_tokens")
        if cfg_scale != 1.0:
            raise ValueError("The ordinary first-turn token path currently requires CFG off")
        prompt = {
            "cache_salt": uuid.uuid4().hex,
            "prompt_token_ids": [0] * (conditioning_rows + arch.text_prefill_num),
            "additional_information": {
                "speaker_id": speaker_id,
                "context_text": f"[{language.upper()}]",
                "text": text,
                "text_prefill_num": arch.text_prefill_num,
                "temperature": float(temperature),
                "top_k": int(top_k),
                "native_first_turn": True,
            },
        }
        return _generation_options(prompt, arch, return_generation_state, codec_context, codec_previous_audio_tokens)
    arch.require_user_audio_prefill()
    silence = _validate_audio(user_audio, arch)
    if silence[0].size != round(0.4 * arch.codec_input_sample_rate) or np.count_nonzero(silence[0]):
        raise ValueError("longform user_audio must be exactly 0.4 seconds of silence")
    if previous_audio is not None and previous_audio_tokens is not None:
        raise ValueError("Provide either previous_audio or previous_audio_tokens, not both")
    previous_rows = 0
    if previous_audio_tokens is not None:
        arch.require_previous_audio_prefill()
        normalized = _normalize_previous_audio_tokens(previous_audio_tokens, arch)
        previous_rows = normalized.shape[0] + 2 * arch.streaming_speech_delay
    audio, roles = [], []
    if previous_audio is not None:
        arch.require_previous_audio_prefill()
        audio.append(_validate_audio(previous_audio, arch))
        roles.append("previous")
    audio.append(silence)
    roles.append("user")
    from easymagpie_vllm_omni.cfg import validate_cfg_scale

    cfg_scale = validate_cfg_scale(cfg_scale)
    if cfg_scale > 1 and not arch.longform:
        raise ValueError("CFG requires the native v2 user-audio layout")
    prompt = {
        "prompt_token_ids": [0] * (conditioning_rows + previous_rows) + [arch.audio_input_token_id] * len(audio),
        "multi_modal_data": {"audio": audio},
        "mm_processor_kwargs": {"audio_roles": roles},
        "additional_information": {
            "speaker_id": speaker_id,
            "context_text": f"[{language.upper()}]",
            "text": text,
            "text_prefill_num": arch.text_prefill_num,
            "audio_warmup_steps": arch.user_audio_warmup_prefill_steps,
            "temperature": float(temperature),
            "top_k": int(top_k),
            "reset_codec_on_segment": True,
        },
    }
    if previous_audio_tokens is not None:
        prompt["additional_information"]["previous_audio_tokens"] = np.asarray(previous_audio_tokens).tolist()
    if cfg_scale > 1:
        prompt["additional_information"].update(
            cfg_role="cond",
            cfg_scale=cfg_scale,
            cfg_pair_id=uuid.uuid4().hex,
            conditioning_rows=conditioning_rows,
        )
    return _generation_options(prompt, arch, return_generation_state, codec_context, codec_previous_audio_tokens)


# The same optional parameters apply to ordinary first turns and continuation.
build_turn_prompt = build_longform_prompt


def split_sentences(text: str) -> list[str]:
    """Split at sentence endings, preserving commas and arbitrarily long sentences."""
    text = " ".join(text.split())
    titles = {"mr", "mrs", "ms", "dr", "prof", "st", "mt", "jr", "sr", "capt", "col", "gen", "lt", "sgt"}
    endings = re.compile(r'''[.!?]+["'”’»›)\]]*(?=\s|$)''')
    turns, start = [], 0
    for match in endings.finditer(text):
        following = text[match.end() :].lstrip().lstrip("\"'“‘«‹([{¿¡")
        if following and text[match.start()] == ".":
            token_match = re.search(r"([^\s]+)$", text[: match.start()])
            token = token_match.group(1).lstrip("\"'“‘«‹([{") if token_match else ""
            if token.lower() in titles or (len(token) == 1 and token.isalpha()):
                continue
            next_word = re.match(r"[^\W\d_]+", following)
            starters = {
                "The",
                "This",
                "That",
                "These",
                "Those",
                "He",
                "She",
                "It",
                "They",
                "We",
                "I",
                "You",
                "However",
                "Meanwhile",
                "Then",
                "Next",
                "Finally",
            }
            if re.fullmatch(r"(?:[^\W\d_]\.)+[^\W\d_]", token) and (
                not next_word or next_word.group(0) not in starters
            ):
                continue
            if not following[0].isupper() and not following[0].isdigit():
                continue
        sentence = text[start : match.end()].strip()
        if sentence:
            turns.append(sentence)
        start = match.end()
    if text[start:].strip():
        turns.append(text[start:].strip())
    return turns


def _validate_audio(audio, arch):
    if not isinstance(audio, tuple) or len(audio) != 2:
        raise ValueError("audio must be a (mono waveform, sample_rate) tuple")
    waveform, rate = audio
    waveform = np.asarray(waveform, dtype=np.float32)
    if int(rate) != arch.codec_input_sample_rate:
        raise ValueError(f"audio must be {arch.codec_input_sample_rate} Hz; received {rate}")
    if waveform.ndim != 1 or not waveform.size or not np.isfinite(waveform).all():
        raise ValueError("audio must be a non-empty, finite mono waveform")
    if waveform.size > arch.max_audio_seconds * arch.codec_input_sample_rate:
        raise ValueError("audio exceeds the exported max_audio_seconds")
    return np.ascontiguousarray(waveform), int(rate)


def _build_native_history_prompt(
    text,
    *,
    arch,
    speaker_id,
    conditioning_rows,
    previous_audio,
    previous_audio_tokens,
    previous_text,
    previous_phoneme_tokens,
    user_audio,
    language,
    temperature,
    top_k,
    cfg_scale,
):
    if previous_audio is not None:
        raise ValueError("Native continuation requires finalized predicted codes, not a previous waveform")
    if (
        previous_audio_tokens is None
        or previous_phoneme_tokens is None
        or not previous_text
        or not previous_text.strip()
    ):
        raise ValueError("Provide previous_audio_tokens, previous_text and actual previous_phoneme_tokens together")
    if cfg_scale != 1.0:
        raise ValueError("Native previous-turn conditioning currently requires CFG off")
    arch.require_native_history_prefill()
    if user_audio is not None:
        silence = _validate_audio(user_audio, arch)
        if silence[0].size != round(0.4 * arch.codec_input_sample_rate) or np.count_nonzero(silence[0]):
            raise ValueError("longform user_audio must be exactly 0.4 seconds of silence")
    speech = _finalized_speech_codes(previous_audio_tokens, arch)
    phones = np.asarray(previous_phoneme_tokens)
    if phones.ndim != 1 or (phones.size and not np.issubdtype(phones.dtype, np.integer)):
        raise ValueError("previous_phoneme_tokens must be a one-dimensional sequence of actual predicted token IDs")
    if np.any(phones < 0) or np.any(phones >= arch.phoneme_vocab_size):
        raise ValueError("previous_phoneme_tokens contains invalid phoneme IDs")
    # Native layout: previous AGENT, its EOS/neutral boundary, five USER
    # positions, then the current text's deterministic four-row warmup.
    current_text_start = conditioning_rows + speech.shape[0] + 6
    return {
        # All token IDs are layout placeholders. Historical embeddings live in
        # additional_information, so never share a prefix cache entry between
        # requests, even when their placeholder lengths happen to match.
        "cache_salt": uuid.uuid4().hex,
        "prompt_token_ids": [0] * (conditioning_rows + speech.shape[0] + 6 + arch.text_prefill_num),
        "additional_information": {
            "speaker_id": speaker_id,
            "context_text": f"[{language.upper()}]",
            "text": text,
            "text_prefill_num": arch.text_prefill_num,
            "temperature": float(temperature),
            "top_k": int(top_k),
            "previous_audio_tokens": speech.tolist(),
            "previous_text": previous_text,
            "previous_phoneme_tokens": phones.astype(np.int64).tolist(),
            "conditioning_rows": conditioning_rows,
            "continuation_history": "native_previous_turn",
            "timestamp_current_text_start": current_text_start,
            "timestamp_current_text_count": arch.text_prefill_num,
        },
    }


def _finalized_speech_codes(tokens, arch):
    codes = np.asarray(tokens)
    if codes.ndim != 2 or codes.shape[1] != arch.num_stacked_codebooks or not codes.shape[0]:
        raise ValueError("Finalized speech codes must be non-empty [frames, codebooks]")
    if not np.issubdtype(codes.dtype, np.integer) or np.any(codes < 0) or np.any(codes >= arch.codebook_size):
        raise ValueError("Finalized speech codes must contain only speech IDs, with warmup and EOS already excluded")
    return codes.astype(np.int64, copy=False)


def _generation_options(prompt, arch, return_state, codec_context, codec_previous_tokens, previous_tokens=None):
    if not isinstance(return_state, bool):
        raise ValueError("return_generation_state must be a boolean")
    info = prompt["additional_information"]
    if return_state:
        info["return_generation_state"] = True
    if codec_context is None:
        if codec_previous_tokens is not None:
            raise ValueError("codec_previous_audio_tokens requires codec_context='previous_current'")
        return prompt
    if codec_context != "previous_current":
        raise ValueError("codec_context must be 'previous_current'")
    if arch.frame_stacking_factor != 1:
        raise ValueError("The previous/current codec window requires frame_stacking_factor=1")
    if len(arch.codec_silence_codes) != arch.num_stacked_codebooks:
        raise ValueError("The previous/current codec window requires exported codec silence codes")
    info["codec_context"] = codec_context
    info["codec_silence_codes"] = list(arch.codec_silence_codes)
    previous = codec_previous_tokens if codec_previous_tokens is not None else previous_tokens
    if previous is not None:
        info["codec_previous_audio_tokens"] = _finalized_speech_codes(previous, arch).tolist()
    return prompt


def _normalize_previous_audio_tokens(tokens, arch):
    """Validate time-major generated codec frames and materialize their native EOS tail.

    A terminal all-codebook EOS is optional. It represents the silence frame
    decoded at the end of the preceding turn, which is excluded from history.
    """
    codes = np.asarray(tokens)
    if codes.ndim != 2 or codes.shape[1] != arch.num_stacked_codebooks or not codes.shape[0]:
        raise ValueError("previous_audio_tokens must be non-empty [frames, codebooks]")
    if not np.issubdtype(codes.dtype, np.integer):
        raise ValueError("previous_audio_tokens must contain integer codec indices")
    eos = np.all(codes[-1] == arch.audio_eos_id)
    speech = codes[:-1] if eos else codes
    if not speech.shape[0] or np.any(speech < 0) or np.any(speech >= arch.codebook_size):
        raise ValueError("previous_audio_tokens contains invalid/interior control tokens")
    maximum = arch.codec_num_frames(round(arch.max_audio_seconds * arch.codec_input_sample_rate))
    if speech.shape[0] + 1 > maximum:
        raise ValueError("previous_audio_tokens exceeds the exported max_audio_seconds")
    silence = np.asarray(arch.codec_silence_codes, dtype=np.int64)[None]
    if silence.shape != (1, arch.num_stacked_codebooks):
        raise ValueError("previous_audio_tokens requires exported native codec silence codes")
    return np.concatenate((speech.astype(np.int64, copy=False), silence), axis=0)
