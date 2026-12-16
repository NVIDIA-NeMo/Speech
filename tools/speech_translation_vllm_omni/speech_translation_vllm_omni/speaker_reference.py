# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import wave
from collections import OrderedDict
from dataclasses import dataclass
from io import BytesIO
from time import monotonic
from uuid import uuid4

import numpy as np
import webrtcvad
from av import AudioFrame, AudioResampler
from .rnnt.buffering import SAMPLE_BYTES, SAMPLE_RATE

REFERENCE_SECONDS = 5
REFERENCE_BYTES = REFERENCE_SECONDS * SAMPLE_RATE * SAMPLE_BYTES
MAX_WAV_BYTES = REFERENCE_BYTES + 4096
_FRAME_BYTES = SAMPLE_RATE // 50 * SAMPLE_BYTES


@dataclass(frozen=True)
class NamedSpeakerReference:
    name: str
    audio: tuple[np.ndarray, int]
    id: str

    @classmethod
    def from_wav(cls, name: str, data: bytes, sample_rate: int) -> "NamedSpeakerReference":
        if len(data) > MAX_WAV_BYTES:
            raise ValueError(f"Speaker reference must be at most {REFERENCE_SECONDS} seconds")
        try:
            with wave.open(BytesIO(data), "rb") as wav:
                frames = wav.getnframes()
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, SAMPLE_BYTES, SAMPLE_RATE):
                    raise ValueError("Speaker reference must be a mono 16 kHz PCM16 WAV")
                if not SAMPLE_RATE // 2 <= frames <= REFERENCE_SECONDS * SAMPLE_RATE:
                    raise ValueError(f"Speaker reference must be between 0.5 and {REFERENCE_SECONDS} seconds")
                pcm = wav.readframes(frames)
                if len(pcm) != frames * SAMPLE_BYTES or not any(pcm):
                    raise ValueError("Speaker reference is incomplete or silent")
        except (wave.Error, EOFError) as exc:
            raise ValueError("Speaker reference must be a mono 16 kHz PCM16 WAV") from exc
        return cls(name, _resample(pcm, sample_rate), uuid4().hex)


class SpeakerReferenceCache:
    """Keep a bounded set of recently used waveforms in the API process."""

    def __init__(self, capacity: int = 64, ttl: float = 1800) -> None:
        self.capacity = capacity
        self.ttl = ttl
        self._entries: OrderedDict[str, tuple[float, NamedSpeakerReference]] = OrderedDict()

    def get(self, reference_id: str, name: str) -> NamedSpeakerReference | None:
        now = monotonic()
        self._expire(now)
        entry = self._entries.get(reference_id)
        if entry is None or entry[1].name != name:
            return None
        reference = entry[1]
        self._entries[reference_id] = (now + self.ttl, reference)
        self._entries.move_to_end(reference_id)
        return reference

    def put(self, reference: NamedSpeakerReference) -> None:
        now = monotonic()
        self._expire(now)
        self._entries[reference.id] = (now + self.ttl, reference)
        self._entries.move_to_end(reference.id)
        if len(self._entries) > self.capacity:
            self._entries.popitem(last=False)

    def _expire(self, now: float) -> None:
        while self._entries and next(iter(self._entries.values()))[0] <= now:
            self._entries.popitem(last=False)


class SpeakerReference:
    """Collect the available source speech until synthesis starts."""

    def __init__(self) -> None:
        self._vad = webrtcvad.Vad(2)
        self._voiced = bytearray()
        self._input = bytearray()
        self._pending = bytearray()
        self._finished = False

    def add_input(self, pcm: bytes) -> None:
        if self._finished or len(self._voiced) == REFERENCE_BYTES:
            return
        self._input.extend(pcm[: REFERENCE_BYTES - len(self._input)])
        self._pending.extend(pcm)
        complete = len(self._pending) // _FRAME_BYTES * _FRAME_BYTES
        for start in range(0, complete, _FRAME_BYTES):
            frame = bytes(self._pending[start : start + _FRAME_BYTES])
            if self._vad.is_speech(frame, SAMPLE_RATE):
                self._voiced.extend(frame[: REFERENCE_BYTES - len(self._voiced)])
        del self._pending[:complete]

    def freeze(self, sample_rate: int) -> tuple[np.ndarray, int]:
        self._finished = True
        pcm = bytes(self._voiced or self._input)
        self._voiced.clear()
        self._input.clear()
        self._pending.clear()
        if not pcm:
            raise ValueError("A source-audio sample is required for zero-shot synthesis")
        return _resample(pcm, sample_rate)


def _resample(pcm: bytes, sample_rate: int) -> tuple[np.ndarray, int]:
    frame = AudioFrame.from_ndarray(np.frombuffer(pcm, dtype="<i2")[None, :], format="s16", layout="mono")
    frame.sample_rate = SAMPLE_RATE
    resampler = AudioResampler(format="flt", layout="mono", rate=sample_rate)
    output = [*resampler.resample(frame), *resampler.resample(None)]
    return np.concatenate([frame.to_ndarray().reshape(-1) for frame in output]), sample_rate
