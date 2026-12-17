# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Codec warm-up is decoded as context and excluded without trimming speech."""
from types import SimpleNamespace

import torch

from easymagpie_vllm_omni.codec.model import _prefix_skip_samples, _replace_terminal_control


def test_prefix_trimming_spans_streaming_chunks_and_preserves_later_audio():
    config = SimpleNamespace(longform=True, prefix_silence_frames=5, samples_per_frame=6)
    assert _prefix_skip_samples(config, torch.arange(2), [2], [(0, 2)]) == [12]
    assert _prefix_skip_samples(config, torch.arange(2, 8), [6], [(0, 6)]) == [18]
    assert _prefix_skip_samples(config, torch.arange(8, 16), [8], [(0, 8)]) == [0]


def test_prefix_position_is_independent_for_each_request_in_a_batch():
    config = SimpleNamespace(longform=True, prefix_silence_frames=5, samples_per_frame=6)
    positions = torch.tensor([3, 4, 5, 0, 1])
    assert _prefix_skip_samples(config, positions, [3, 2], [(0, 3), (3, 5)]) == [12, 12]


def test_terminal_eos_keeps_the_native_silence_frame_without_touching_speech():
    rows = torch.tensor([[1, 2], [17, 17]])
    config = SimpleNamespace(longform=True, include_terminal_eos_frame=True, codebook_size=16, silence_codes=[3, 4])
    actual = _replace_terminal_control(rows, config)
    assert actual.tolist() == [[1, 2], [3, 4]]
    assert rows.tolist() == [[1, 2], [17, 17]]


def test_codec_behavior_is_unchanged_when_longform_options_are_absent():
    rows = torch.tensor([[17, 17]])
    config = SimpleNamespace()
    assert _replace_terminal_control(rows, config) is rows
    assert _prefix_skip_samples(config, None, [2], None) == [0]


def test_disabled_longform_ignores_continuation_codec_options():
    config = SimpleNamespace(longform=False, prefix_silence_frames=5, include_terminal_eos_frame=True)
    rows = torch.tensor([[17, 17]])
    assert _replace_terminal_control(rows, config) is rows
    assert _prefix_skip_samples(config, None, [2], None) == [0]


def test_previous_sentence_context_is_trimmed_across_chunks_per_request():
    config = SimpleNamespace(longform=True, prefix_silence_frames=5, samples_per_frame=6)
    # Request A has2 prior frames; B has10. Each request keeps its own absolute
    # codec clock, independent of how chunks are batched or scheduled.
    infos = [
        {'meta': {'codec_left_context_frames': 7}},
        {'meta': {'codec_left_context_frames': 15}},
        {'meta': {'codec_left_context_frames': 99}},
    ]
    positions = torch.tensor([5, 6, 7, 13, 14, 15])
    assert _prefix_skip_samples(config, positions, [3, 3], [(0, 3), (3, 6), (6, 6)], infos) == [12, 12]
    assert _prefix_skip_samples(config, torch.tensor([7, 8]), [2], None, infos[:1]) == [0]


def test_previous_current_context_rejects_negative_trim_metadata():
    import pytest

    config = SimpleNamespace(samples_per_frame=6)
    with pytest.raises(ValueError, match='nonnegative integer'):
        _prefix_skip_samples(config, torch.arange(2), [2], None, [{'meta': {'codec_left_context_frames': -1}}])
