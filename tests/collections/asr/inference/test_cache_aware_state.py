# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

from nemo.collections.asr.inference.streaming.endpointing.greedy.greedy_rnnt_endpointing import RNNTGreedyEndpointing
from nemo.collections.asr.inference.streaming.state.cache_aware_state import CacheAwareStreamingState

WORD_START, CONT = 0, 1
IS_WORD_START = {WORD_START: True, CONT: False}


def is_token_start_of_word(token_id: int) -> bool:
    return IS_WORD_START[token_id]


class TestCacheAwareStreamingStateBufferIndexing:

    @pytest.mark.unit
    def test_buffer_local_to_global(self):
        state = CacheAwareStreamingState()
        state.setup_label_buffer(label_buffer_size=4, blank_id=9)
        state.update_label_buffer([1, 2, 3, 4, 5])  # shift=5 >= buffer size -> label_buffer_global_end=5

        assert state.buffer_local_to_global(0) == 1  # left edge: 5 - 4 + 0
        assert state.buffer_local_to_global(4) == 5  # right edge (one past the buffer)

    @pytest.mark.unit
    def test_get_local_search_start_clamped_to_buffer_window(self):
        state = CacheAwareStreamingState()
        state.setup_label_buffer(label_buffer_size=4, blank_id=9)
        state.update_label_buffer([1, 2, 3, 4, 5])  # left_edge = 5 - 4 = 1

        state.set_eou_search_start(0)  # before the buffer window
        assert state.get_local_search_start() == 0

        state.set_eou_search_start(3)  # inside the window
        assert state.get_local_search_start() == 2  # 3 - left_edge(1)


class TestPrepareFinalizeAndRestoreCarryover:

    @staticmethod
    def _state_with_tokens(tokens, timesteps):
        state = CacheAwareStreamingState()
        state.tokens = list(tokens)
        state.timesteps = list(timesteps)
        state.confidences = [1.0] * len(tokens)
        return state

    @pytest.mark.unit
    def test_split_at_resume_frame(self):
        state = self._state_with_tokens(tokens=[WORD_START, CONT, WORD_START, CONT], timesteps=[0, 1, 5, 6])
        state.prepare_finalize(resume_global_frame=5, is_token_start_of_word=is_token_start_of_word)

        assert state.tokens == [WORD_START, CONT]
        assert state.timesteps == [0, 1]
        assert state._carryover_tokens == [WORD_START, CONT]
        assert state._carryover_timesteps == [5, 6]

    @pytest.mark.unit
    def test_leading_non_word_start_carryover_moves_back_to_finalized(self):
        # A continuation sub-token lands exactly at the resume frame (e.g. late-emitted trailing
        # punctuation sharing the frame with the next word); it must stay with the finalized side.
        state = self._state_with_tokens(tokens=[WORD_START, CONT, CONT, WORD_START], timesteps=[0, 1, 5, 6])
        state.prepare_finalize(resume_global_frame=5, is_token_start_of_word=is_token_start_of_word)

        assert state.tokens == [WORD_START, CONT, CONT]
        assert state.timesteps == [0, 1, 5]
        assert state._carryover_tokens == [WORD_START]
        assert state._carryover_timesteps == [6]

    @pytest.mark.unit
    def test_no_split_without_is_token_start_of_word_predicate(self):
        state = self._state_with_tokens(tokens=[WORD_START, CONT], timesteps=[0, 5])
        state.prepare_finalize(resume_global_frame=5, is_token_start_of_word=None)

        assert state.tokens == [WORD_START]
        assert state._carryover_tokens == [CONT]

    @pytest.mark.unit
    def test_resume_frame_past_all_tokens_keeps_everything_finalized(self):
        state = self._state_with_tokens(tokens=[WORD_START, CONT], timesteps=[0, 1])
        state.prepare_finalize(resume_global_frame=100, is_token_start_of_word=is_token_start_of_word)

        assert state.tokens == [WORD_START, CONT]
        assert state._carryover_tokens == []

    @pytest.mark.unit
    def test_restore_carryover_after_cleanup(self):
        state = self._state_with_tokens(tokens=[WORD_START, CONT, WORD_START], timesteps=[0, 1, 5])
        state.prepare_finalize(resume_global_frame=5, is_token_start_of_word=is_token_start_of_word)

        # Mirrors pipeline usage: finalize (decode from state.tokens), then cleanup, then restore.
        state.cleanup_after_eou()
        assert state.tokens == []

        state.restore_carryover()
        assert state.tokens == [WORD_START]
        assert state.timesteps == [5]
        assert state.confidences == [1.0]

        # Carryover buffers are cleared after restoring, so a second restore is a no-op.
        state.restore_carryover()
        assert state.tokens == []


class TestOpeningPunctuationAcrossAnEou:

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "mark, finalized, carryover",
        [
            (1, [0], [1, 2]),  # `¿` opens the next utterance
            (3, [0, 3], [2]),  # `.` closes the previous one
        ],
    )
    def test_mark_goes_to_the_utterance_it_belongs_to(self, mark, finalized, carryover):
        """Detection and token split together on: `▁old`, 6 silent frames, the mark, `▁next` (ids 0, 4 = blank, 2)."""
        endpointer = RNNTGreedyEndpointing(
            ["▁old", "¿", "▁next", "."],
            80,
            stop_history_eou=400,
            stop_history_eou_end=1000,
            absorb_token_ids={1, 3},
            opening_token_ids={1},
        )
        emissions = [0] + [4] * 6 + [mark, 2]
        state = CacheAwareStreamingState()
        state.setup_label_buffer(len(emissions), 4)
        state.update_label_buffer(emissions)
        state.tokens, state.timesteps, state.confidences = [0, mark, 2], [0, 7, 8], [0.0] * 3

        detected, _, resume_local = endpointer.detect_eou_in_buffer(state.get_label_buffer())
        state.prepare_finalize(
            state.buffer_local_to_global(resume_local), is_token_start_of_word=endpointer.is_token_utterance_start
        )

        assert detected
        assert state.tokens == finalized
        assert state._carryover_tokens == carryover


class TestPatchLabelBuffer:
    """The buffer holds frames 6..9 after four frames were pushed twice (global end 10, size 4)."""

    @staticmethod
    def _state():
        state = CacheAwareStreamingState()
        state.setup_label_buffer(4, 9)
        state.update_label_buffer([9, 9, 9, 9])
        state.update_label_buffer([9, 9, 9, 9])
        state.update_label_buffer([9, 9])  # frames 8, 9 are new; global end 10
        return state

    @staticmethod
    def _keep_first(held, label):
        return held if held != 9 else label

    @pytest.mark.unit
    def test_label_lands_on_its_own_frame(self):
        state = self._state()
        state.patch_label_buffer([7], [3], self._keep_first)
        assert state.get_label_buffer() == [9, 3, 9, 9]  # frame 7 is index 1 of the window 6..9

    @pytest.mark.unit
    @pytest.mark.parametrize("frame", [5, 10, 40])
    def test_frames_outside_the_window_are_ignored(self, frame):
        state = self._state()
        state.patch_label_buffer([frame], [3], self._keep_first)
        assert state.get_label_buffer() == [9, 9, 9, 9]

    @pytest.mark.unit
    def test_window_edges_are_inside(self):
        state = self._state()
        state.patch_label_buffer([6, 9], [1, 2], self._keep_first)
        assert state.get_label_buffer() == [1, 9, 9, 2]

    @pytest.mark.unit
    def test_held_label_decides_through_the_pick_function(self):
        state = self._state()
        state.patch_label_buffer(
            [7, 7], [3, 4], self._keep_first
        )  # first one fills the blank, the second must not replace it
        assert state.get_label_buffer() == [9, 3, 9, 9]
