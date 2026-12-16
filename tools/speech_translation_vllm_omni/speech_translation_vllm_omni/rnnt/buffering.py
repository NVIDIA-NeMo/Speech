# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

SAMPLE_RATE = 16_000
SAMPLES_PER_FRAME = 1280
LEFT_FRAMES = 125
CHUNK_FRAMES = 5
RIGHT_FRAMES = 25
SAMPLE_BYTES = 2


@dataclass
class AudioWindow:
    pcm: bytearray
    left_frames: int
    body_frames: int  # -1 decodes all remaining frames at end of input.


class BufferedAudio:
    """Keep overlapping left and right context around each new body of PCM audio."""

    def __init__(self) -> None:
        self._pcm = bytearray()
        self._left = 0

    def append(self, pcm: bytes) -> None:
        if len(pcm) % SAMPLE_BYTES:
            raise ValueError("PCM16 audio must contain whole samples")
        self._pcm.extend(pcm)

    def pop(self, final: bool = False) -> AudioWindow | None:
        frame_bytes = SAMPLES_PER_FRAME * SAMPLE_BYTES
        remaining = len(self._pcm) - self._left
        window_body = (CHUNK_FRAMES + RIGHT_FRAMES) * frame_bytes
        if remaining == 0 or (remaining < window_body and not final):
            return None

        left_frames = self._left // frame_bytes
        if final and remaining <= window_body:
            pcm, self._pcm = self._pcm, bytearray()
            self._left = 0
            return AudioWindow(pcm, left_frames, -1)

        pcm = self._pcm[: self._left + window_body]
        self._left += CHUNK_FRAMES * frame_bytes
        discard = max(0, self._left - LEFT_FRAMES * frame_bytes)
        del self._pcm[:discard]
        self._left -= discard
        return AudioWindow(pcm, left_frames, CHUNK_FRAMES)
