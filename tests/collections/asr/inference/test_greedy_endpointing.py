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
import torch

from nemo.collections.asr.inference.streaming.endpointing.greedy.greedy_ctc_endpointing import CTCGreedyEndpointing
from nemo.collections.asr.inference.streaming.endpointing.greedy.greedy_rnnt_endpointing import RNNTGreedyEndpointing
from nemo.collections.asr.inference.streaming.state.cache_aware_state import CacheAwareStreamingState
from nemo.collections.asr.inference.utils.endpointing_utils import (
    derive_cache_aware_eou_buffer_size,
    millisecond_to_frames,
)


class TestGreedyEndpointing:

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "inputs, expected",
        [
            ((100, 80), 2),
            ((100, 100), 1),
            ((100, 40), 3),
        ],
    )
    def test_millisecond_to_frames(self, inputs, expected):
        assert millisecond_to_frames(*inputs) == expected

    @pytest.mark.unit
    def test_endpointing_with_negative_stop_history_eou(self):
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            greedy_endpointing = endpointing_cls(vocabulary=["a", "b", "c"], ms_per_timestep=100, stop_history_eou=-1)
            if isinstance(greedy_endpointing, CTCGreedyEndpointing):
                b = len(greedy_endpointing.greedy_ctc_decoder.vocabulary)
            else:
                b = len(greedy_endpointing.greedy_rnnt_decoder.vocabulary)
            emissions = [0, 1, 2, b, b, b, b, b, b, b, b, b]

            # False case, because stop_history_eou = -1
            assert greedy_endpointing.detect_eou_given_emissions(emissions, 3) == (False, -1)

    @pytest.mark.unit
    def test_endpointing_with_positive_stop_history_eou(self):
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            greedy_endpointing = endpointing_cls(
                vocabulary=["a", "b", "c"], ms_per_timestep=20, stop_history_eou=100, residue_tokens_at_end=0
            )
            if isinstance(greedy_endpointing, CTCGreedyEndpointing):
                b = len(greedy_endpointing.greedy_ctc_decoder.vocabulary)
            else:
                b = len(greedy_endpointing.greedy_rnnt_decoder.vocabulary)
            emissions = [0, 1, 2, b, b, b, b, b, b, b, b, b]

            for pivot_point in range(len(emissions)):
                eou_detected, eou_detected_at = greedy_endpointing.detect_eou_given_emissions(emissions, pivot_point)
                assert eou_detected == True

    @pytest.mark.unit
    def test_detect_eou_given_timestamps_empty_inputs(self):
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            greedy_endpointing = endpointing_cls(
                vocabulary=["a", "b", "c"], ms_per_timestep=80, stop_history_eou=100, residue_tokens_at_end=0
            )

            # Test with empty timesteps and tokens
            timesteps = torch.tensor([])
            tokens = torch.tensor([])
            alignment_length = 10

            eou_detected, eou_detected_at = greedy_endpointing.detect_eou_given_timestamps(
                timesteps, tokens, alignment_length
            )
            assert eou_detected == False
            assert eou_detected_at == -1

    @pytest.mark.unit
    def test_detect_eou_given_timestamps_disabled_stop_history(self):
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            greedy_endpointing = endpointing_cls(
                vocabulary=["a", "b", "c"],
                ms_per_timestep=80,
                stop_history_eou=-1,  # Disabled
                residue_tokens_at_end=0,
            )

            timesteps = torch.tensor([0, 2, 4, 6])
            tokens = torch.tensor([0, 1, 2, 3])
            alignment_length = 10

            eou_detected, eou_detected_at = greedy_endpointing.detect_eou_given_timestamps(
                timesteps, tokens, alignment_length
            )
            assert eou_detected == False
            assert eou_detected_at == -1

    @pytest.mark.unit
    def test_detect_eou_given_timestamps_trailing_silence(self):
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            greedy_endpointing = endpointing_cls(
                vocabulary=["a", "b", "c"], ms_per_timestep=20, stop_history_eou=80, residue_tokens_at_end=0
            )

            # Last token at position 5, alignment_length is 10
            # Trailing silence = 10 - 4 - 1 = 5 frames > stop_history_eou (4)
            timesteps = torch.tensor([0, 1, 2, 3, 4])
            tokens = torch.tensor([0, 1, 2, 3, 4])
            alignment_length = 10

            eou_detected, eou_detected_at = greedy_endpointing.detect_eou_given_timestamps(
                timesteps, tokens, alignment_length
            )
            assert eou_detected == True
            # eou_detected_at = 4 + 1 + 4//2 = 7
            assert eou_detected_at == 7

    @pytest.mark.unit
    def test_detect_eou_given_timestamps_no_trailing_silence(self):
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            greedy_endpointing = endpointing_cls(
                vocabulary=["a", "b", "c"], ms_per_timestep=20, stop_history_eou=80, residue_tokens_at_end=0
            )

            # Last token at position 8, alignment_length is 10
            # Trailing silence = 10 - 8 - 1 = 1 frame < stop_history_eou (4)
            timesteps = torch.tensor([0, 1, 2, 3, 8])
            tokens = torch.tensor([0, 1, 2, 3, 4])
            alignment_length = 10

            eou_detected, eou_detected_at = greedy_endpointing.detect_eou_given_timestamps(
                timesteps, tokens, alignment_length
            )
            assert eou_detected == False
            assert eou_detected_at == -1

    @pytest.mark.unit
    def test_detect_eou_given_timestamps_gap_detection(self):
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            greedy_endpointing = endpointing_cls(
                vocabulary=["a", "b", "c"], ms_per_timestep=20, stop_history_eou=80, residue_tokens_at_end=0
            )

            # Large gap between tokens: 8 - 2 - 1 = 5 frames > stop_history_eou (4)
            timesteps = torch.tensor([0, 2, 8, 9])
            tokens = torch.tensor([0, 1, 2, 3])
            alignment_length = 10

            eou_detected, eou_detected_at = greedy_endpointing.detect_eou_given_timestamps(
                timesteps, tokens, alignment_length
            )
            assert eou_detected == True
            # eou_detected_at = 2 + 1 + 4//2 = 5
            assert eou_detected_at == 5

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "timesteps, expected",
        [
            # two large gaps, 7 - 1 - 1 = 5 and 14 - 8 - 1 = 5: the rightmost one decides, 8 + 1 + 4 // 2 = 11
            ([0, 1, 7, 8, 14, 15], (True, 11)),
            # a gap of exactly stop_history_eou (4) frames is not an end of utterance
            ([9, 14, 15], (False, -1)),
            # trailing silence 16 - 9 - 1 = 6 > 4 wins over the earlier gap: 9 + 1 + 4 // 2 = 12
            ([0, 8, 9], (True, 12)),
            # the only large gap is between the first two tokens, 14 - 3 - 1 = 10: 3 + 1 + 4 // 2 = 6
            ([3, 14, 15], (True, 6)),
        ],
    )
    @pytest.mark.parametrize("as_tensor", [False, True])
    def test_detect_eou_given_timestamps_on_lists_and_tensors(self, timesteps, expected, as_tensor):
        endpointing = RNNTGreedyEndpointing(
            vocabulary=["a", "b", "c"], ms_per_timestep=20, stop_history_eou=80, residue_tokens_at_end=0
        )
        tokens = [0] * len(timesteps)
        if as_tensor:
            timesteps, tokens = torch.tensor(timesteps), torch.tensor(tokens)

        assert endpointing.detect_eou_given_timestamps(timesteps, tokens, alignment_length=16) == expected

    @pytest.mark.unit
    def test_rnnt_vad_endpointing_disabled(self):
        rnnt_endpointing = RNNTGreedyEndpointing(
            vocabulary=["a", "b", "c"],
            ms_per_timestep=100,
            effective_buffer_size_in_secs=None,  # VAD disabled
            stop_history_eou=100,
        )

        # Test with VAD segments - should raise ValueError since VAD is disabled
        vad_segments = torch.tensor([[0.0, 1.0], [1.5, 2.5]])

        with pytest.raises(
            ValueError, match="Effective buffer size in seconds is required for VAD-based EOU detection"
        ):
            rnnt_endpointing.detect_eou_vad(vad_segments)

    @pytest.mark.unit
    def test_rnnt_vad_endpointing_enabled_no_eou(self):
        rnnt_endpointing = RNNTGreedyEndpointing(
            vocabulary=["a", "b", "c"],
            ms_per_timestep=100,
            effective_buffer_size_in_secs=2.0,  # VAD enabled
            stop_history_eou=100,
        )

        # Test with VAD segments that don't trigger EOU
        vad_segments = torch.tensor([[0.0, 1.45], [1.5, 2.0]])
        eou_detected, eou_detected_at = rnnt_endpointing.detect_eou_vad(vad_segments, stop_history_eou=100)

        assert eou_detected == False
        assert eou_detected_at == -1

    @pytest.mark.unit
    def test_rnnt_vad_endpointing_enabled_with_eou(self):
        rnnt_endpointing = RNNTGreedyEndpointing(
            vocabulary=["a", "b", "c"],
            ms_per_timestep=100,
            effective_buffer_size_in_secs=2.0,  # VAD enabled
            stop_history_eou=100,
        )

        # Test with VAD segments that should trigger EOU
        # Create segments with enough silence to trigger EOU
        vad_segments = torch.tensor([[0.0, 0.5], [1.0, 2.0]])  # Gap of 0.5s between segments
        eou_detected, eou_detected_at = rnnt_endpointing.detect_eou_vad(vad_segments, stop_history_eou=100)

        # This should detect EOU if the silence gap is sufficient
        # The exact behavior depends on the VAD logic implementation
        assert eou_detected == True
        assert eou_detected_at == 5

    @pytest.mark.unit
    def test_rnnt_vad_endpointing_enabled_with_eou_at_end(self):
        rnnt_endpointing = RNNTGreedyEndpointing(
            vocabulary=["a", "b", "c"],
            ms_per_timestep=100,
            effective_buffer_size_in_secs=2.0,  # VAD enabled
            stop_history_eou=100,
        )

        # Test with VAD segments that should trigger EOU
        # Create segments with enough silence to trigger EOU
        vad_segments = torch.tensor([[0.0, 0.5], [1.0, 1.8]])  # Gap of 0.5s between segments
        eou_detected, eou_detected_at = rnnt_endpointing.detect_eou_vad(vad_segments, stop_history_eou=100)

        # This should detect EOU if the silence gap is sufficient
        # The exact behavior depends on the VAD logic implementation
        assert eou_detected == True
        assert eou_detected_at == 18


# Test vocabulary shared by TestDetectEouInBuffer: index 0 is a word-start token (SentencePiece
# leading underscore), index 1 is a word-continuation sub-token, index 2 is punctuation (used as an
# absorb token in most cases). blank_id == len(VOCAB) == 3.
VOCAB = ["▁a", "b", "."]
WORD_START, CONT, PUNCT, BLANK = 0, 1, 2, 3


class TestDetectEouInBuffer:
    """Tests for `GreedyEndpointing.detect_eou_in_buffer`, the cache-aware EoU scan."""

    @staticmethod
    def _make_endpointer(endpointing_cls, **kwargs):
        return endpointing_cls(vocabulary=VOCAB, ms_per_timestep=1, **kwargs)

    @pytest.mark.unit
    def test_mid_buffer_eou_confirmed_by_word_start(self):
        emissions = [WORD_START, BLANK, BLANK, BLANK, WORD_START]
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            ep = self._make_endpointer(endpointing_cls, stop_history_eou=2, absorb_token_ids={PUNCT})
            assert ep.detect_eou_in_buffer(emissions) == (True, 2, 4)

    @pytest.mark.unit
    def test_mid_word_run_is_rejected(self):
        emissions = [BLANK, BLANK, BLANK, CONT]
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            ep = self._make_endpointer(endpointing_cls, stop_history_eou=1, absorb_token_ids={PUNCT})
            assert ep.detect_eou_in_buffer(emissions) == (False, -1, -1)

    @pytest.mark.unit
    def test_end_of_buffer_eou_confirmed_by_large_threshold(self):
        emissions = [WORD_START, BLANK, BLANK, BLANK, BLANK]
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            ep = self._make_endpointer(
                endpointing_cls, stop_history_eou=2, stop_history_eou_end=3, absorb_token_ids={PUNCT}
            )
            assert ep.detect_eou_in_buffer(emissions) == (True, 2, 5)

    @pytest.mark.unit
    def test_end_of_buffer_eou_disabled_by_negative_threshold(self):
        emissions = [WORD_START, BLANK, BLANK, BLANK, BLANK]
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            ep = self._make_endpointer(
                endpointing_cls, stop_history_eou=2, stop_history_eou_end=-1, absorb_token_ids={PUNCT}
            )
            assert ep.detect_eou_in_buffer(emissions) == (False, -1, -1)

    @pytest.mark.unit
    def test_trailing_punctuation_confirms_eou_even_with_end_disabled(self):
        emissions = [WORD_START, BLANK, BLANK, PUNCT]
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            ep = self._make_endpointer(
                endpointing_cls, stop_history_eou=1, stop_history_eou_end=-1, absorb_token_ids={PUNCT}
            )
            assert ep.detect_eou_in_buffer(emissions) == (True, 1, 4)

    @pytest.mark.unit
    def test_silence_after_absorbed_punctuation_is_also_absorbed(self):
        emissions = [WORD_START, BLANK, BLANK, PUNCT, BLANK, BLANK]
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            ep = self._make_endpointer(
                endpointing_cls, stop_history_eou=1, stop_history_eou_end=-1, absorb_token_ids={PUNCT}
            )
            assert ep.detect_eou_in_buffer(emissions) == (True, 1, 6)

    @pytest.mark.unit
    def test_rightmost_qualifying_run_wins(self):
        emissions = [WORD_START, BLANK, BLANK, WORD_START, BLANK, BLANK, WORD_START]
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            ep = self._make_endpointer(endpointing_cls, stop_history_eou=1, absorb_token_ids={PUNCT})
            assert ep.detect_eou_in_buffer(emissions) == (True, 4, 6)

    @pytest.mark.unit
    def test_search_start_point_shrinks_run_below_threshold(self):
        emissions = [WORD_START, BLANK, BLANK, WORD_START, BLANK, BLANK, WORD_START]
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            ep = self._make_endpointer(endpointing_cls, stop_history_eou=1, absorb_token_ids={PUNCT})
            assert ep.detect_eou_in_buffer(emissions, search_start_point=5) == (False, -1, -1)

    @pytest.mark.unit
    def test_zero_stop_history_eou_finalizes_whole_buffer(self):
        emissions = [WORD_START, CONT, BLANK]
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            ep = self._make_endpointer(endpointing_cls, stop_history_eou=0)
            assert ep.detect_eou_in_buffer(emissions) == (True, 2, 3)

    @pytest.mark.unit
    def test_disabled_stop_history_eou_never_detects(self):
        emissions = [BLANK, BLANK, BLANK]
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            ep = self._make_endpointer(endpointing_cls, stop_history_eou=-1)
            assert ep.detect_eou_in_buffer(emissions) == (False, -1, -1)

    @pytest.mark.unit
    def test_empty_buffer_never_detects(self):
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            ep = self._make_endpointer(endpointing_cls, stop_history_eou=2)
            assert ep.detect_eou_in_buffer([]) == (False, -1, -1)

    @pytest.mark.unit
    def test_end_threshold_is_clamped_up_to_regular_threshold(self):
        emissions = [WORD_START, BLANK, BLANK]
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            ep = self._make_endpointer(endpointing_cls, absorb_token_ids={PUNCT})
            # A weaker override (1) is clamped up to the regular threshold (3), so a 2-frame trailing
            # run does not qualify even though 2 > 1.
            assert ep.detect_eou_in_buffer(emissions, stop_history_eou=3, stop_history_eou_end=1) == (
                False,
                -1,
                -1,
            )

    @pytest.mark.unit
    def test_end_threshold_falls_back_to_regular_threshold_by_default(self):
        emissions = [WORD_START, BLANK, BLANK, BLANK]
        for endpointing_cls in [CTCGreedyEndpointing, RNNTGreedyEndpointing]:
            # stop_history_eou_end not set at construction -> falls back to stop_history_eou (2).
            ep = self._make_endpointer(endpointing_cls, stop_history_eou=2, absorb_token_ids={PUNCT})
            assert ep.detect_eou_in_buffer(emissions) == (True, 2, 4)

    @pytest.mark.unit
    def test_rnnt_absorbs_trailing_language_tag_like_punctuation(self):
        vocab = ["▁a", "b", ".", "<en-US>"]
        lang_tag, blank = 3, len(vocab)
        emissions = [WORD_START, blank, blank, lang_tag]

        absorbing = RNNTGreedyEndpointing(
            vocabulary=vocab,
            ms_per_timestep=1,
            stop_history_eou=1,
            stop_history_eou_end=-1,
            absorb_token_ids={PUNCT, lang_tag},
        )
        assert absorbing.detect_eou_in_buffer(emissions) == (True, 1, 4)

        # Without the language tag in absorb_token_ids, the same trailing tag is neither a word-start
        # nor absorbable, so it blocks the mid-buffer EoU and (with end-of-buffer disabled) nothing
        # fires.
        not_absorbing = RNNTGreedyEndpointing(
            vocabulary=vocab,
            ms_per_timestep=1,
            stop_history_eou=1,
            stop_history_eou_end=-1,
            absorb_token_ids={PUNCT},
        )
        assert not_absorbing.detect_eou_in_buffer(emissions) == (False, -1, -1)


class TestEouRollingBuffer:
    """The rolling label buffer, sized as the cache-aware pipelines size it, must still hold a qualifying run."""

    @staticmethod
    def _eou_found(tokens_per_frame: int, blank_frames: int) -> bool:
        """Stream `a`, `blank_frames` blanks, then `b` on the first frame of a chunk; True if any chunk reports an EoU."""
        vocabulary, blank, ms_per_frame = ["▁a", "▁b"], 2, 80
        endpointer = RNNTGreedyEndpointing(
            vocabulary, ms_per_frame, stop_history_eou=400, stop_history_eou_end=-1
        )  # 400 ms is 5 frames, so a run needs 6 blanks
        state = CacheAwareStreamingState()
        buffer_size = derive_cache_aware_eou_buffer_size(400, tokens_per_frame, ms_per_frame)
        state.setup_label_buffer(buffer_size, blank)
        state.label_buffer[:] = [0] * buffer_size  # start with speech so the stream start is not a silent run
        b_idx = (blank_frames // tokens_per_frame + 2) * tokens_per_frame
        frames = [0] * (b_idx - blank_frames) + [blank] * blank_frames + [1] * (2 * tokens_per_frame)
        found = False
        for start in range(0, len(frames), tokens_per_frame):
            state.update_label_buffer(frames[start : start + tokens_per_frame])
            found |= endpointer.detect_eou_in_buffer(state.get_label_buffer(), 0, 400, -1)[0]
        return found

    @pytest.mark.unit
    @pytest.mark.parametrize("tokens_per_frame", [1, 2, 14])
    @pytest.mark.parametrize("blank_frames", [6, 7, 13])
    def test_run_before_a_word_on_the_first_frame_of_a_chunk_is_detected(self, tokens_per_frame, blank_frames):
        assert self._eou_found(tokens_per_frame, blank_frames)

    @pytest.mark.unit
    @pytest.mark.parametrize("tokens_per_frame", [1, 14])
    def test_run_at_the_threshold_is_not_detected(self, tokens_per_frame):
        assert not self._eou_found(tokens_per_frame, 5)


class TestEouWithTokensSharingAFrame:

    @pytest.mark.unit
    @pytest.mark.parametrize("word_tokens, expected", [([1], (True, 16, 20)), ([1, 2], (True, 16, 20))])
    def test_word_split_into_sub_tokens_at_one_frame_still_confirms_the_boundary(self, word_tokens, expected):
        """6 blanks (480 ms > 400 ms), then `▁world` (+ `piece`) at one frame; the 28-frame buffer puts the run at 14..19."""
        from nemo.collections.asr.inference.streaming.decoders.greedy.greedy_rnnt_decoder import RNNTGreedyDecoder

        vocabulary, blank, chunk = ["▁hello", "▁world", "piece"], 3, 14
        endpointer = RNNTGreedyEndpointing(vocabulary, 80, stop_history_eou=400, stop_history_eou_end=1000)
        state = CacheAwareStreamingState()
        buffer_size = derive_cache_aware_eou_buffer_size(1000, chunk, 80)
        state.setup_label_buffer(buffer_size, blank)
        state.label_buffer[:] = [0] * buffer_size
        _, labels, _ = RNNTGreedyDecoder(vocabulary)(
            global_timestamps=[20] * len(word_tokens), tokens=word_tokens, length=chunk
        )  # frame 20 is frame 6 of its chunk
        state.update_label_buffer(labels)
        assert endpointer.detect_eou_in_buffer(state.get_label_buffer(), 0, 400, 1000) == expected


class TestEouWithOpeningPunctuation:
    """`¿` opens the next utterance, `.` closes the previous one; both follow the same silent run."""

    OLD, OPEN, NEXT, DOT, BLANK = 0, 1, 2, 3, 4

    def _endpointer(self):
        return RNNTGreedyEndpointing(
            ["▁old", "¿", "▁next", "."],
            80,
            stop_history_eou=400,
            stop_history_eou_end=1000,
            absorb_token_ids={self.OPEN, self.DOT},
            opening_token_ids={self.OPEN},
        )

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "after_the_run, expected_resume",
        [
            ([OPEN, NEXT], 7),  # the next utterance starts at the opening mark
            ([OPEN], 7),  # an opening mark alone already confirms the boundary
            ([DOT, NEXT], 8),  # closing punctuation stays with the previous utterance
        ],
    )
    def test_resume_index(self, after_the_run, expected_resume):
        emissions = [self.OLD] + [self.BLANK] * 6 + after_the_run  # 6 blanks = 480 ms > 400 ms, run at 1..6
        assert self._endpointer().detect_eou_in_buffer(emissions) == (True, 3, expected_resume)

    @pytest.mark.unit
    def test_opening_mark_is_not_absorbed(self):
        endpointer = self._endpointer()
        assert not endpointer.is_token_to_absorb(self.OPEN)
        assert endpointer.is_token_to_absorb(self.DOT)
        assert endpointer.is_token_utterance_start(self.OPEN) and endpointer.is_token_utterance_start(self.NEXT)
        assert not endpointer.is_token_utterance_start(self.DOT)
