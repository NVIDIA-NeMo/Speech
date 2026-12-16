# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio

import numpy as np

from speech_translation_vllm_omni import audio_track
from speech_translation_vllm_omni.audio_track import RTP_SAMPLE_RATE, TranslatedAudioTrack


def test_audio_track_buffers_bursts_before_starting_playout():
    async def run() -> None:
        started = asyncio.Event()
        track = TranslatedAudioTrack(on_playout_start=started.set)
        try:
            first_burst = np.full(960, 5000, dtype="<i2")
            await track.push(first_burst.tobytes(), RTP_SAMPLE_RATE)
            first_frame = asyncio.create_task(track.recv())
            await asyncio.sleep(0)
            assert not first_frame.done()
            assert not started.is_set()

            # A full buffer can start playout while synthesis is still open.
            next_burst = np.full(2 * RTP_SAMPLE_RATE, 2000, dtype="<i2")
            await track.push(next_burst.tobytes(), RTP_SAMPLE_RATE)
            first = await asyncio.wait_for(first_frame, timeout=1)
            second = await track.recv()
            assert started.is_set()
            assert np.all(first.to_ndarray() == 5000)
            assert np.all(second.to_ndarray() == 2000)
            assert (first.pts, second.pts) == (0, 960)
        finally:
            track.stop()

    asyncio.run(run())


def test_audio_track_starts_at_playout_deadline_and_counts_underruns(monkeypatch):
    monkeypatch.setattr(audio_track, "_PLAYOUT_DELAY_SECONDS", 0.02)

    async def run() -> None:
        track = TranslatedAudioTrack()
        try:
            burst = np.full(960, 5000, dtype="<i2")
            await track.push(burst.tobytes(), RTP_SAMPLE_RATE)
            first = await asyncio.wait_for(track.recv(), timeout=1)
            gap = await track.recv()
            assert np.all(first.to_ndarray() == 5000)
            assert not np.any(gap.to_ndarray())
            assert track.underrun_samples == 960
        finally:
            track.stop()

    asyncio.run(run())


def test_audio_track_resamples_pcm_and_drains_with_continuous_rtp_timestamps():
    async def run() -> None:
        track = TranslatedAudioTrack()
        try:
            signal = np.full(3200, 5000, dtype="<i2")
            await track.push(signal.tobytes(), 32_000)
            done = asyncio.create_task(track.finish())
            frames = []
            async with asyncio.timeout(2):
                while not done.done():
                    frames.append(await track.recv())
                await done

            assert track.samples == 4800
            assert track.underrun_samples == 0
            assert all(frame.sample_rate == RTP_SAMPLE_RATE for frame in frames)
            assert [frame.pts for frame in frames] == [960 * i for i in range(len(frames))]
            assert np.max(frames[0].to_ndarray()) > 1000
            assert not np.any(frames[-1].to_ndarray())
        finally:
            track.stop()

    asyncio.run(run())


def test_empty_audio_can_finish_without_starting_rtp():
    async def run() -> None:
        track = TranslatedAudioTrack()
        try:
            await track.finish()
            assert track.samples == 0
        finally:
            track.stop()

    asyncio.run(run())
