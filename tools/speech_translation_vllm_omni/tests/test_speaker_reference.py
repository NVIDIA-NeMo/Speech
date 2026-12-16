# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import wave
from io import BytesIO
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from speech_translation_vllm_omni import serving
from speech_translation_vllm_omni.speaker_reference import (
    REFERENCE_SECONDS,
    NamedSpeakerReference,
    SpeakerReference,
    SpeakerReferenceCache,
)
from speech_translation_vllm_omni.tts.prompt import SynthesisPrompt
from starlette.datastructures import FormData, UploadFile
from vllm.entrypoints.serve.utils.server_utils import http_exception_handler


class TestVoiceDetector:
    def is_speech(self, frame, sample_rate):
        assert len(frame) == 640 and sample_rate == 16000
        return any(frame)


def test_freeze_uses_available_voiced_audio_without_waiting_for_five_seconds(monkeypatch):
    monkeypatch.setattr(
        "speech_translation_vllm_omni.speaker_reference.webrtcvad.Vad", lambda mode: TestVoiceDetector()
    )
    reference = SpeakerReference()
    speech = np.full(320, 5000, dtype="<i2").tobytes()
    reference.add_input(bytes(640) + speech[:100])
    reference.add_input(speech[100:] + speech)

    audio, rate = reference.freeze(32000)

    assert rate == 32000
    assert len(audio) == 1280
    assert audio.mean() > 0.1


def test_reference_is_per_call_and_capped(monkeypatch):
    monkeypatch.setattr(
        "speech_translation_vllm_omni.speaker_reference.webrtcvad.Vad", lambda mode: TestVoiceDetector()
    )
    speech = np.full(320, 5000, dtype="<i2").tobytes()
    first = SpeakerReference()
    second = SpeakerReference()
    first.add_input(speech * 500)
    second.add_input(speech * 10)

    assert len(first.freeze(32000)[0]) == REFERENCE_SECONDS * 32000
    assert len(second.freeze(32000)[0]) == 6400


def test_named_reference_upload_and_lookup():
    async def run():
        cache = SpeakerReferenceCache()
        upload = UploadFile(BytesIO(_wav()), filename="reference.wav")
        reference, uploaded = await serving._resolve_speaker_reference(
            FormData({"speaker_name": " A voice ", "reference_audio": upload}), cache, 32000
        )
        assert uploaded and reference.name == "A voice"
        assert reference.audio[1] == 32000 and len(reference.audio[0]) == 32000
        cache.put(reference)
        cached, uploaded = await serving._resolve_speaker_reference(
            FormData({"speaker_name": "A voice", "speaker_reference_id": reference.id}), cache, 32000
        )
        assert cached is reference and not uploaded
        missing, uploaded = await serving._resolve_speaker_reference(
            FormData({"speaker_name": "Another voice", "speaker_reference_id": reference.id}), cache, 32000
        )
        assert missing is None and not uploaded

    asyncio.run(run())


def test_synthesis_prompt_uses_reference_audio_and_spanish_context(tmp_path, monkeypatch):
    config = {
        "text_vocab_size": 100,
        "codec_encoder_bundled": True,
        "codec_input_sample_rate": 32000,
        "audio_input_token_id": 7,
        "num_task_embeddings": 1,
        "streaming_phonemes_delay": 3,
        "streaming_speech_delay": 5,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    contexts = []

    def encode_context(text):
        contexts.append(text)
        return [20, 21]

    monkeypatch.setattr(
        "speech_translation_vllm_omni.tts.prompt.EasyMagpieTextTokenizer.from_pretrained",
        lambda _: SimpleNamespace(encode_context=encode_context),
    )
    synthesis = SynthesisPrompt(tmp_path)
    waveform = np.ones(32000, dtype=np.float32)
    prompt = synthesis.build((waveform, synthesis.reference_sample_rate), "Voice")
    assert prompt["prompt_token_ids"] == [0, 7, 0, 0, 0, 0, 0, 0]
    assert prompt["multi_modal_data"] == {"audio": [(waveform, 32000)]}
    assert prompt["additional_information"]["context_text"] == "[ES]"
    assert "speaker_id" not in prompt["additional_information"]
    assert synthesis.text_eos_id == 98
    assert contexts == ["[ES]"]


def test_missing_reference_returns_retriable_error_with_vllm_handler(monkeypatch, tmp_path):
    async def run():
        rnnt = tmp_path / serving.RNNT_SUBDIR
        rnnt.mkdir()
        (rnnt / "tokenizer.model").touch()
        monkeypatch.setattr(serving, "load_tokenizer", lambda _: None)
        monkeypatch.setattr(serving, "load_synthesis_prompt", lambda _: SimpleNamespace(reference_sample_rate=32000))

        async def config():
            return SimpleNamespace(model_config=SimpleNamespace(model=tmp_path))

        app = FastAPI()
        app.exception_handler(HTTPException)(http_exception_handler)
        app.state.engine_client = SimpleNamespace(num_stages=3, get_vllm_config=config)
        app.state.openai_serving_speech = object()
        app.add_api_route("/v1/realtime/calls", serving.create_realtime_call, methods=["POST"])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://sidecar") as client:
            response = await client.post(
                "/v1/realtime/calls",
                files={
                    "sdp": (None, "sdp"),
                    "speaker_name": (None, "Voice"),
                    "speaker_reference_id": (None, "expired"),
                },
            )
        assert response.status_code == 404
        assert response.json() == {"detail": {"code": "speaker_reference_not_found"}}

    asyncio.run(run())


def test_cache_expires_and_evicts_lru(monkeypatch):
    now = 0
    monkeypatch.setattr("speech_translation_vllm_omni.speaker_reference.monotonic", lambda: now)
    cache = SpeakerReferenceCache(capacity=2, ttl=20)
    first, second, third = [NamedSpeakerReference.from_wav("Voice", _wav(), 32000) for _ in range(3)]
    cache.put(first)
    now = 1
    cache.put(second)
    now = 5
    assert cache.get(first.id, first.name) is first
    cache.put(third)
    assert cache.get(second.id, second.name) is None
    now = 25
    assert cache.get(first.id, first.name) is None
    assert cache.get(third.id, third.name) is None


def test_malformed_reference_is_rejected():
    for data in (b"", b"bad", _wav()[:-1]):
        with pytest.raises(ValueError):
            NamedSpeakerReference.from_wav("Voice", data, 32000)


def _wav():
    buf = BytesIO()
    with wave.open(buf, "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        file.writeframes(b"\x22\x11" * 16000)
    return buf.getvalue()
