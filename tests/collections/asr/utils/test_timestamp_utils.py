# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch

from nemo.collections.asr.parts.utils.chunking_utils import join_timestamp_and_add_word_and_segment_level_timestamps
from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis
from nemo.collections.asr.parts.utils.timestamp_utils import get_segment_offsets, get_words_offsets


def _bpe_decode(tokens):
    return "".join(tokens).replace("▁", " ").strip()


@pytest.mark.unit
def test_get_words_offsets_updates_end_time_for_punctuation_after_delimiter():
    char_offsets = [
        {"char": "hello", "start_offset": 0, "end_offset": 4, "start": 0.00, "end": 0.32},
        {"char": " ", "start_offset": 4, "end_offset": 5, "start": 0.32, "end": 0.40},
        {"char": ".", "start_offset": 8, "end_offset": 9, "start": 0.64, "end": 0.72},
        {"char": "world", "start_offset": 10, "end_offset": 14, "start": 0.80, "end": 1.12},
    ]
    encoded_offsets = [
        {"char": "▁hello", "start_offset": 0, "end_offset": 4, "start": 0.00, "end": 0.32},
        {"char": "▁", "start_offset": 4, "end_offset": 5, "start": 0.32, "end": 0.40},
        {"char": ".", "start_offset": 8, "end_offset": 9, "start": 0.64, "end": 0.72},
        {"char": "▁world", "start_offset": 10, "end_offset": 14, "start": 0.80, "end": 1.12},
    ]

    words = get_words_offsets(
        char_offsets=char_offsets,
        encoded_char_offsets=encoded_offsets,
        decode_tokens_to_str=_bpe_decode,
        supported_punctuation={",", ".", "!", "?"},
    )

    assert len(words) == 2
    assert words[0]["word"] == "hello."
    assert words[0]["start_offset"] == 0
    assert words[0]["end_offset"] == 9
    assert words[0]["start"] == pytest.approx(0.00)
    assert words[0]["end"] == pytest.approx(0.72)

    assert words[1]["word"] == "world"
    assert words[1]["start_offset"] == 10
    assert words[1]["end_offset"] == 14
    assert words[1]["start"] == pytest.approx(0.80)
    assert words[1]["end"] == pytest.approx(1.12)

    segments = get_segment_offsets(words, segment_delimiter_tokens=[".", "!", "?"])
    assert len(segments) == 2
    assert segments[0]["segment"] == "hello."
    assert segments[0]["end_offset"] == 9
    assert segments[0]["end"] == pytest.approx(0.72)
    assert segments[1]["segment"] == "world"
    assert segments[1]["end_offset"] == 14
    assert segments[1]["end"] == pytest.approx(1.12)


@pytest.mark.unit
def test_get_words_offsets_updates_end_time_for_multiple_punctuation_tokens():
    char_offsets = [
        {"char": "wait", "start_offset": 0, "end_offset": 2, "start": 0.00, "end": 0.16},
        {"char": " ", "start_offset": 2, "end_offset": 3, "start": 0.16, "end": 0.24},
        {"char": ".", "start_offset": 4, "end_offset": 5, "start": 0.32, "end": 0.40},
        {"char": "!", "start_offset": 6, "end_offset": 7, "start": 0.48, "end": 0.56},
    ]
    encoded_offsets = [
        {"char": "▁wait", "start_offset": 0, "end_offset": 2, "start": 0.00, "end": 0.16},
        {"char": "▁", "start_offset": 2, "end_offset": 3, "start": 0.16, "end": 0.24},
        {"char": ".", "start_offset": 4, "end_offset": 5, "start": 0.32, "end": 0.40},
        {"char": "!", "start_offset": 6, "end_offset": 7, "start": 0.48, "end": 0.56},
    ]

    words = get_words_offsets(
        char_offsets=char_offsets,
        encoded_char_offsets=encoded_offsets,
        decode_tokens_to_str=_bpe_decode,
        supported_punctuation={",", ".", "!", "?"},
    )

    assert len(words) == 1
    assert words[0]["word"] == "wait.!"
    assert words[0]["end_offset"] == 7
    assert words[0]["end"] == pytest.approx(0.56)


@pytest.mark.unit
def test_get_words_offsets_strips_trailing_space_and_updates_end_time():
    char_offsets = [
        {"char": "hello", "start_offset": 0, "end_offset": 4, "start": 0.00, "end": 0.32},
        {"char": " ", "start_offset": 4, "end_offset": 5, "start": 0.32, "end": 0.40},
        {"char": ".", "start_offset": 8, "end_offset": 9, "start": 0.64, "end": 0.72},
    ]
    encoded_offsets = [
        {"char": "▁hello", "start_offset": 0, "end_offset": 4, "start": 0.00, "end": 0.32},
        {"char": "▁", "start_offset": 4, "end_offset": 5, "start": 0.32, "end": 0.40},
        {"char": ".", "start_offset": 8, "end_offset": 9, "start": 0.64, "end": 0.72},
    ]

    words = get_words_offsets(
        char_offsets=char_offsets,
        encoded_char_offsets=encoded_offsets,
        decode_tokens_to_str=lambda tokens: "".join(tokens).replace("▁", "") + " ",
        supported_punctuation={"."},
    )

    assert len(words) == 1
    assert words[0]["word"] == "hello."
    assert words[0]["end_offset"] == 9
    assert words[0]["end"] == pytest.approx(0.72)


@pytest.mark.unit
def test_get_words_offsets_handles_empty_previous_word_before_punctuation():
    char_offsets = [
        {"char": "", "start_offset": 0, "end_offset": 1, "start": 0.00, "end": 0.08},
        {"char": " ", "start_offset": 1, "end_offset": 2, "start": 0.08, "end": 0.16},
        {"char": ".", "start_offset": 3, "end_offset": 4, "start": 0.24, "end": 0.32},
    ]
    encoded_offsets = [
        {"char": "▁", "start_offset": 0, "end_offset": 1, "start": 0.00, "end": 0.08},
        {"char": "▁", "start_offset": 1, "end_offset": 2, "start": 0.08, "end": 0.16},
        {"char": ".", "start_offset": 3, "end_offset": 4, "start": 0.24, "end": 0.32},
    ]

    words = get_words_offsets(
        char_offsets=char_offsets,
        encoded_char_offsets=encoded_offsets,
        decode_tokens_to_str=_bpe_decode,
        supported_punctuation={"."},
    )

    assert len(words) == 1
    assert words[0]["word"] == "."
    assert words[0]["end_offset"] == 4
    assert words[0]["end"] == pytest.approx(0.32)


@pytest.mark.unit
def test_get_words_offsets_frame_only_does_not_add_end_seconds_key():
    char_offsets = [
        {"char": "hello", "start_offset": 0, "end_offset": 4},
        {"char": " ", "start_offset": 4, "end_offset": 5},
        {"char": ".", "start_offset": 8, "end_offset": 9},
    ]
    encoded_offsets = [
        {"char": "▁hello", "start_offset": 0, "end_offset": 4},
        {"char": "▁", "start_offset": 4, "end_offset": 5},
        {"char": ".", "start_offset": 8, "end_offset": 9},
    ]

    words = get_words_offsets(
        char_offsets=char_offsets,
        encoded_char_offsets=encoded_offsets,
        decode_tokens_to_str=_bpe_decode,
        supported_punctuation={"."},
    )

    assert words == [{"word": "hello.", "start_offset": 0, "end_offset": 9}]


@pytest.mark.unit
def test_get_words_offsets_punctuation_with_active_built_tokens_parity():
    char_offsets = [
        {"char": "hello", "start_offset": 0, "end_offset": 4, "start": 0.00, "end": 0.32},
        {"char": ".", "start_offset": 8, "end_offset": 9, "start": 0.64, "end": 0.72},
        {"char": "world", "start_offset": 10, "end_offset": 14, "start": 0.80, "end": 1.12},
    ]
    encoded_offsets = [
        {"char": "▁hello", "start_offset": 0, "end_offset": 4, "start": 0.00, "end": 0.32},
        {"char": ".", "start_offset": 8, "end_offset": 9, "start": 0.64, "end": 0.72},
        {"char": "▁world", "start_offset": 10, "end_offset": 14, "start": 0.80, "end": 1.12},
    ]

    words = get_words_offsets(
        char_offsets=char_offsets,
        encoded_char_offsets=encoded_offsets,
        decode_tokens_to_str=_bpe_decode,
        supported_punctuation={"."},
    )

    assert len(words) == 2
    assert words[0]["word"] == "hello."
    assert words[0]["end_offset"] == 9
    assert words[0]["end"] == pytest.approx(0.72)


@pytest.mark.unit
def test_chunking_utils_propagates_punctuation_end_time_to_word_and_segment():
    class _StubDecoding:
        @staticmethod
        def decode_tokens_to_str(tokens):
            return _bpe_decode(tokens)

    hyp = Hypothesis(
        score=0.0,
        y_sequence=torch.tensor([1, 2, 3, 4]),
        timestamp={
            "char": [
                {"char": "hello", "token": "▁hello", "token_id": 1, "start_offset": 0, "end_offset": 4},
                {"char": " ", "token": "▁", "token_id": 2, "start_offset": 4, "end_offset": 5},
                {"char": ".", "token": ".", "token_id": 3, "start_offset": 8, "end_offset": 9},
                {"char": "world", "token": "▁world", "token_id": 4, "start_offset": 10, "end_offset": 14},
            ]
        },
    )
    merged = Hypothesis(score=0.0, y_sequence=torch.tensor([]), timestamp={"word": [], "segment": []})
    merged = join_timestamp_and_add_word_and_segment_level_timestamps(
        merged,
        [hyp],
        chunk_offsets=[0],
        subsampling_factor=8,
        window_stride=0.01,
        decoding=_StubDecoding(),
    )

    assert len(merged.timestamp["word"]) == 2
    assert merged.timestamp["word"][0]["word"] == "hello."
    assert merged.timestamp["word"][0]["end_offset"] == 9
    assert merged.timestamp["word"][0]["end"] == pytest.approx(0.72)

    assert len(merged.timestamp["segment"]) == 2
    assert merged.timestamp["segment"][0]["segment"] == "hello."
    assert merged.timestamp["segment"][0]["end_offset"] == 9
    assert merged.timestamp["segment"][0]["end"] == pytest.approx(0.72)
