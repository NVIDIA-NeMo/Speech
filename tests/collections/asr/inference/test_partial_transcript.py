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

from types import SimpleNamespace

import pytest

from nemo.collections.asr.inference.pipelines.base_pipeline import BasePipeline
from nemo.collections.asr.inference.utils.pipeline_utils import TokenTextTable, get_leading_punctuation_regex_pattern

# piece 2 starts with the word marker and has one inside; piece 3 has one inside only
PIECES = {0: "▁he", 1: "llo", 2: "▁▁x▁y", 3: "a▁b", 4: "▁,", 5: "▁yes"}


class CountingTokenizer:
    """Maps IDs to pieces and records every ID it is asked for."""

    def __init__(self, pieces):
        self.pieces = pieces
        self.asked = []

    def ids_to_tokens(self, ids):
        self.asked.extend(ids)
        return [self.pieces[i] for i in ids]


class Pipeline(BasePipeline):
    def __init__(self, states):
        super().__init__()
        self._state_pool = states

    def create_state(self, options):
        return None

    def get_sep(self):
        return " "

    def get_request_generator(self):
        return None

    def transcribe_step_for_frames(self, frames):
        return None


def _state(tokens, incomplete=(), current=()):
    return SimpleNamespace(
        tokens=list(tokens),
        incomplete_segment_tokens=list(incomplete),
        current_step_tokens=list(current),
        partial_transcript="stale",
        current_step_transcript="stale",
    )


@pytest.mark.unit
def test_token_text_table_replaces_the_word_marker_only_in_pieces_that_start_with_it():
    table = TokenTextTable(CountingTokenizer(PIECES), sep="|")
    assert table.ids_to_text([0, 1, 2, 3, 0]) == "|hello||x|ya▁b|he"
    assert table.ids_to_text([]) == ""


@pytest.mark.unit
def test_token_text_table_asks_the_tokenizer_once_per_token_id():
    tokenizer = CountingTokenizer(PIECES)
    table = TokenTextTable(tokenizer, sep=" ")
    assert table.ids_to_text([0, 1, 0]) == " hello he"
    # 3 and 5 are new and come after a known ID; 1 and 0 must not be asked again
    assert table.ids_to_text([1, 3, 0, 5, 3]) == "lloa▁b he yesa▁b"
    assert sorted(tokenizer.asked) == [0, 1, 3, 5]


@pytest.mark.unit
def test_update_partial_transcript_joins_state_and_incomplete_tokens_and_strips_leading_punctuation_space():
    states = {7: _state([0, 1], incomplete=[4, 5], current=[1, 4]), 9: _state([], current=[])}
    pipeline = Pipeline(states)
    requests = [SimpleNamespace(stream_id=7), SimpleNamespace(stream_id=9)]
    pipeline.update_partial_transcript(
        requests, CountingTokenizer(PIECES), get_leading_punctuation_regex_pattern({","})
    )
    assert states[7].partial_transcript == " hello, yes"
    assert states[7].current_step_transcript == "llo ,"
    assert states[9].partial_transcript == ""
    assert states[9].current_step_transcript == ""


@pytest.mark.unit
def test_update_partial_transcript_follows_the_tokenizer_it_is_given():
    states = {7: _state([0, 1], current=[1])}
    pipeline = Pipeline(states)
    requests = [SimpleNamespace(stream_id=7)]
    pipeline.update_partial_transcript(requests, CountingTokenizer(PIECES), "")
    assert states[7].partial_transcript == " hello"
    other = CountingTokenizer({0: "▁good", 1: "bye"})
    pipeline.update_partial_transcript(requests, other, "")
    assert states[7].partial_transcript == " goodbye"
    assert states[7].current_step_transcript == "bye"
    # a repeated call with the same tokenizer reuses its table
    pipeline.update_partial_transcript(requests, other, "")
    assert sorted(other.asked) == [0, 1]
