# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

from nemo.collections.asr.inference.streaming.state.state import StreamingState


def _output(tokens: list[int], timesteps: list[int]) -> dict:
    return {"tokens": tokens, "timesteps": timesteps, "confidences": [0.5] * len(tokens)}


class TestStreamingStateSeam:

    @pytest.mark.unit
    def test_a_word_of_four_subwords_seen_twice_is_kept_once(self):
        """'For example,' is 5 tokens; re-decoding 'example,' (4 tokens) at the next seam must not repeat it."""
        FOR, EX, AM, PLE, COMMA, EACH = 1, 2, 3, 4, 5, 6
        state = StreamingState()
        state.update_state(_output([FOR, EX, AM, PLE, COMMA], [74, 75, 75, 75, 75]), eou_detected=False)

        state.global_offset = 0
        state.update_state(
            _output([EX, AM, PLE, COMMA, EACH], [75, 75, 75, 75, 80]), eou_detected=False, overlap_search_th=8
        )

        assert state.tokens == [FOR, EX, AM, PLE, COMMA, EACH]

    @pytest.mark.unit
    def test_the_default_search_still_stops_at_three_tokens(self):
        """Pipelines that do not pass a limit keep matching at most three tokens."""
        state = StreamingState()
        state.update_state(_output([1, 2, 3, 4, 5], [74, 75, 75, 75, 75]), eou_detected=False)
        state.update_state(_output([2, 3, 4, 5, 6], [75, 75, 75, 75, 80]), eou_detected=False)

        assert state.tokens == [1, 2, 3, 4, 5, 2, 3, 4, 5, 6]

    @pytest.mark.unit
    def test_a_repeated_word_far_in_time_is_not_merged(self):
        """The same four tokens spoken twice, 20 frames apart, are two words."""
        state = StreamingState()
        state.update_state(_output([2, 3, 4, 5], [10, 10, 10, 10]), eou_detected=False)
        state.update_state(_output([2, 3, 4, 5], [30, 30, 30, 30]), eou_detected=False, overlap_search_th=8)

        assert state.tokens == [2, 3, 4, 5, 2, 3, 4, 5]


class TestStreamingStateAfterEou:

    @staticmethod
    def _state_after_eou(last_token: int, last_token_idx: int) -> StreamingState:
        state = StreamingState()
        state.update_state(_output([last_token], [last_token_idx]), eou_detected=True)
        state.set_last_token(last_token, last_token_idx)
        state.cleanup_after_eou()
        return state

    @pytest.mark.unit
    def test_a_word_of_two_subwords_decoded_again_after_an_eou_is_kept_once(self):
        """The window moved one frame back, so the new output starts with 'the' before the committed 'y'."""
        THE, Y, CON = 7, 8, 9
        state = self._state_after_eou(Y, 19)

        state.update_state(_output([THE, Y, CON], [18, 19, 20]), eou_detected=False, overlap_search_th=8)

        assert state.tokens == [CON]

    @pytest.mark.unit
    def test_new_words_after_an_eou_that_end_with_the_last_token_are_kept(self):
        """'the' was committed at frame 59 and the window ended at 60, so 'and the' at 60 and 61 is new text."""
        THE, AND = 7, 10
        state = self._state_after_eou(THE, 59)

        output = _output([AND, THE], [60, 61])
        output["previous_end_idx"] = 60
        state.update_state(output, eou_detected=False, overlap_search_th=8)

        assert state.tokens == [AND, THE]

    @pytest.mark.unit
    def test_a_word_decoded_again_before_the_previous_end_after_an_eou_is_kept_once(self):
        THE, Y, CON = 7, 8, 9
        state = self._state_after_eou(Y, 19)

        output = _output([THE, Y, CON], [19, 19, 20])
        output["previous_end_idx"] = 20
        state.update_state(output, eou_detected=False, overlap_search_th=8)

        assert state.tokens == [CON]

    @pytest.mark.unit
    def test_a_word_decoded_again_one_frame_later_at_the_previous_end_after_an_eou_is_kept_once(self):
        """'the y' ended on frame 59, the last frame of the previous window; it is decoded at frame 60 now."""
        THE, Y, CON = 7, 8, 9
        state = self._state_after_eou(Y, 59)

        output = _output([THE, Y, CON], [60, 60, 61])
        output["previous_end_idx"] = 60
        state.update_state(output, eou_detected=False, overlap_search_th=8)

        assert state.tokens == [CON]

    @pytest.mark.parametrize("timestep, expected_kept", [(60, False), (61, True)])
    @pytest.mark.unit
    def test_the_same_token_right_after_the_previous_end_after_an_eou(self, timestep, expected_kept):
        """'had' was committed at frame 59 and the previous window ended at 60.

        At frame 60 a second 'had' cannot be told apart from the first one decoded again, so it is dropped,
        even if the speaker said it twice. One frame later it can only be new text and is kept.
        """
        HAD, CON = 7, 9
        state = self._state_after_eou(HAD, 59)

        output = _output([HAD, CON], [timestep, timestep + 1])
        output["previous_end_idx"] = 60
        state.update_state(output, eou_detected=False, overlap_search_th=8)

        assert state.tokens == ([HAD, CON] if expected_kept else [CON])

    @pytest.mark.unit
    def test_the_same_token_far_in_time_after_an_eou_is_new_text(self):
        THE, Y, CON = 7, 8, 9
        state = self._state_after_eou(Y, 19)

        state.update_state(_output([THE, Y, CON], [38, 39, 40]), eou_detected=False, overlap_search_th=8)

        assert state.tokens == [THE, Y, CON]

    @pytest.mark.unit
    def test_without_a_limit_only_a_first_token_that_repeats_the_last_one_is_dropped(self):
        """Pipelines that pass no limit keep the original single-token check."""
        THE, Y, CON = 7, 8, 9
        state = self._state_after_eou(Y, 19)
        state.update_state(_output([Y, CON], [19, 20]), eou_detected=False)
        assert state.tokens == [CON]

        state = self._state_after_eou(Y, 19)
        state.update_state(_output([THE, Y, CON], [18, 19, 20]), eou_detected=False)
        assert state.tokens == [THE, Y, CON]
