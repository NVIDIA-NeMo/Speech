# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import Callable
from contextlib import suppress
from fractions import Fraction

import numpy as np
from aiortc import AudioStreamTrack
from av import AudioFifo, AudioFrame, AudioResampler

RTP_SAMPLE_RATE = 48_000
_FRAME_SAMPLES = RTP_SAMPLE_RATE // 50
_PLAYOUT_BUFFER_FRAMES = 100
_PLAYOUT_DELAY_SECONDS = _PLAYOUT_BUFFER_FRAMES * _FRAME_SAMPLES / RTP_SAMPLE_RATE
_DRAIN_FRAMES = 6


class TranslatedAudioTrack(AudioStreamTrack):
    """Pace generated audio onto an Opus RTP track in 20 ms frames."""

    def __init__(self, on_playout_start: Callable[[], None] | None = None) -> None:
        super().__init__()
        self._resampler = AudioResampler(format="s16", layout="mono", rate=RTP_SAMPLE_RATE)
        self._fifo = AudioFifo()
        self._frames: asyncio.Queue[AudioFrame | None] = asyncio.Queue(maxsize=_PLAYOUT_BUFFER_FRAMES)
        self._playout_ready = asyncio.Event()
        self._on_playout_start = on_playout_start
        self._drained = asyncio.Event()
        self._has_input = False
        self._clock_start: float | None = None
        self._pts = 0
        self._drain_remaining: int | None = None
        self.samples = 0
        self.underrun_samples = 0

    async def push(self, pcm: bytes, sample_rate: int) -> None:
        self._has_input = True
        frame = AudioFrame.from_ndarray(np.frombuffer(pcm, dtype="<i2")[None, :], format="s16", layout="mono")
        frame.sample_rate = sample_rate
        for resampled in self._resampler.resample(frame):
            await self._append(resampled)

    async def finish(self) -> None:
        if not self._has_input:
            return
        for frame in self._resampler.resample(None):
            await self._append(frame)
        if not self.samples:
            return
        if self._fifo.samples:
            frame = self._fifo.read(_FRAME_SAMPLES, partial=True)
            padding = _FRAME_SAMPLES - frame.samples
            data = np.pad(frame.to_ndarray(), ((0, 0), (0, padding)))
            await self._frames.put(AudioFrame.from_ndarray(data, format="s16", layout="mono"))
        self._playout_ready.set()
        await self._frames.put(None)
        await self._drained.wait()

    async def recv(self) -> AudioFrame:
        clock = asyncio.get_running_loop().time
        if self._clock_start is None:
            frame = await self._frames.get()
            # Synthesis follows translated text in bursts. Build a head start
            # for RTP playout, or start early when enough audio is already queued.
            with suppress(TimeoutError):
                async with asyncio.timeout(_PLAYOUT_DELAY_SECONDS):
                    await self._playout_ready.wait()
            self._clock_start = clock()
            if self._on_playout_start is not None:
                self._on_playout_start()
        else:
            await asyncio.sleep(max(0.0, self._clock_start + self._pts / RTP_SAMPLE_RATE - clock()))
            try:
                frame = self._frames.get_nowait()
            except asyncio.QueueEmpty:
                if self._drain_remaining is None:
                    self.underrun_samples += _FRAME_SAMPLES
                frame = _silence()
        if frame is None:
            self._drain_remaining = _DRAIN_FRAMES
            frame = _silence()
        if self._drain_remaining:
            self._drain_remaining -= 1
            if self._drain_remaining == 0:
                self._drained.set()
        frame.pts = self._pts
        frame.sample_rate = RTP_SAMPLE_RATE
        frame.time_base = Fraction(1, RTP_SAMPLE_RATE)
        self._pts += _FRAME_SAMPLES
        return frame

    async def _append(self, frame: AudioFrame) -> None:
        self.samples += frame.samples
        self._fifo.write(frame)
        while self._fifo.samples >= _FRAME_SAMPLES:
            await self._frames.put(self._fifo.read(_FRAME_SAMPLES))
            if self._frames.full():
                self._playout_ready.set()


def _silence() -> AudioFrame:
    frame = AudioFrame(format="s16", layout="mono", samples=_FRAME_SAMPLES)
    frame.planes[0].update(bytes(frame.planes[0].buffer_size))
    return frame
