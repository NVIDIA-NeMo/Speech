# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import importlib.util
from pathlib import Path

import httpx
import pytest


@pytest.fixture
def client():
    pytest.importorskip("sounddevice")
    path = Path(__file__).parents[1] / "scripts" / "translate_desktop.py"
    spec = importlib.util.spec_from_file_location("translate_desktop", path)
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)
    return client


@pytest.mark.parametrize(
    ("names", "system_default", "expected"),
    [
        (["Speakers", "BlackHole 16ch", "BlackHole 2ch"], 0, "2 · BlackHole 2ch"),
        (["Speakers", "blackhole 16ch"], 0, "1 · blackhole 16ch"),
        (["Headphones", "Speakers"], 1, "1 · Speakers"),
        (["Speakers"], -1, "0 · Speakers"),
        ([], -1, ""),
    ],
)
def test_default_translation_output(client, names, system_default, expected):
    outputs = {f"{index} · {name}": index for index, name in enumerate(names)}
    assert client._default_translation_output(outputs, system_default) == expected


def test_desktop_vad_queues_one_turn_per_phrase(client):
    class Detector:
        threshold = 0.65

        def probability(self, frame):
            return frame[0] / 100

    async def run() -> None:
        utterances = asyncio.Queue()
        statuses = []
        detector = client.SpeechDetector(
            utterances, lambda key, message: statuses.append(message) if key == "microphone" else None, Detector()
        )
        silence = bytes(client.VAD_BYTES)
        noise = b"\x3c\x00" * client.VAD_SAMPLES
        speech = b"\x64\x00" * client.VAD_SAMPLES
        for _ in range(2):
            detector.feed(speech)
            detector.feed(noise)
            assert utterances.empty()
            detector.feed(silence)
            detector.feed(speech)
            detector.feed(speech)
            assert utterances.empty()
            detector.feed(speech)
            utterance = utterances.get_nowait()
            assert [utterance.frames.get_nowait() for _ in range(2)] == [speech, noise]
            assert utterance.frames.get_nowait() == silence
            assert [utterance.frames.get_nowait() for _ in range(3)] == [speech] * 3
            for _ in range(client.END_SILENCE_FRAMES):
                detector.feed(silence)
                assert utterance.frames.get_nowait() == silence
            assert utterance.frames.get_nowait() is None
        assert sum("End of utterance" in status for status in statuses) == 2

    asyncio.run(run())


def test_desktop_rtp_rechunks_vad_frames_without_losing_audio(client):
    async def run():
        utterance = client.Utterance()
        pcm = b"\x01\x02" * client.VAD_SAMPLES * 2
        utterance.frames.put_nowait(pcm[: client.VAD_BYTES])
        utterance.frames.put_nowait(pcm[client.VAD_BYTES :])
        utterance.frames.put_nowait(None)
        track = client.MicrophoneTrack(utterance)
        track.ready.set()
        assert track.first_sent_at is None
        frames = [(await track.recv()).to_ndarray().tobytes() for _ in range(4)]
        assert b"".join(frames) == pcm.ljust(4 * client.FRAME_BYTES, b"\x00")
        assert track.first_sent_at is not None
        assert not track.sent_end.is_set()
        assert not (await track.recv()).to_ndarray().any()
        assert track.sent_end.is_set()

    asyncio.run(run())


def test_reference_uploads_once_and_retries_after_cache_miss(client):
    async def run():
        calls = []

        async def handler(request):
            body = await request.aread()
            calls.append(body)
            if len(calls) == 3:
                return httpx.Response(404, json={"detail": {"code": "speaker_reference_not_found"}})
            return httpx.Response(201, headers={client.REFERENCE_HEADER: "renewed" if len(calls) == 4 else "initial"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            voice = client.ReferenceVoice(b"\x10\x22" * client.INPUT_RATE)
            for _ in range(3):
                response = await voice.offer(http, "http://sidecar/v1/realtime/calls", "Test voice", "offer", print)
                assert response.is_success
        assert [b'filename="reference.wav"' in body for body in calls] == [True, False, False, True]
        assert all(b"Test voice" in body for body in calls)
        assert voice.cached[-1] == "renewed"

    asyncio.run(run())
