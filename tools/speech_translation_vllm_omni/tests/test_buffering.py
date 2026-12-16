# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from array import array

import pytest
from speech_translation_vllm_omni.rnnt.buffering import (
    CHUNK_FRAMES,
    LEFT_FRAMES,
    RIGHT_FRAMES,
    SAMPLES_PER_FRAME,
    BufferedAudio,
)


def test_live_windows_wait_for_right_context_and_commit_flushes_tail():
    buffer = BufferedAudio()
    audio = array("h", range(128)) * 1000
    threshold = (CHUNK_FRAMES + RIGHT_FRAMES) * SAMPLES_PER_FRAME
    buffer.append(audio[: threshold - 1].tobytes())
    assert buffer.pop() is None
    buffer.append(audio[threshold - 1 : threshold].tobytes())
    first = buffer.pop()
    assert first.left_frames == 0
    assert first.body_frames == CHUNK_FRAMES
    assert first.pcm == audio[:threshold].tobytes()
    assert buffer.pop() is None

    tail = buffer.pop(final=True)
    assert tail.left_frames == CHUNK_FRAMES
    assert tail.body_frames == -1
    assert tail.pcm == first.pcm
    assert buffer.pop(final=True) is None


def test_long_audio_retains_only_the_configured_left_context():
    buffer = BufferedAudio()
    n_frames = LEFT_FRAMES + 4 * CHUNK_FRAMES + RIGHT_FRAMES
    signal = b"".join((frame.to_bytes(2, "little") * SAMPLES_PER_FRAME) for frame in range(n_frames))
    buffer.append(signal)
    body_start = 0
    while (window := buffer.pop()) is not None:
        left_start = max(0, body_start - LEFT_FRAMES)
        right_end = body_start + CHUNK_FRAMES + RIGHT_FRAMES
        assert window.left_frames == body_start - left_start
        assert window.pcm == signal[left_start * SAMPLES_PER_FRAME * 2 : right_end * SAMPLES_PER_FRAME * 2]
        body_start += CHUNK_FRAMES
    assert body_start == n_frames - RIGHT_FRAMES
    assert buffer.pop(final=True).left_frames == LEFT_FRAMES


def test_final_short_audio_and_partial_sample():
    buffer = BufferedAudio()
    with pytest.raises(ValueError, match="whole samples"):
        buffer.append(b"\x00")
    buffer.append(b"\x01\x00")
    assert buffer.pop() is None
    assert buffer.pop(final=True).pcm == b"\x01\x00"
    assert buffer.pop(final=True) is None
