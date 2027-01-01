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

from nemo.collections.asr.inference.streaming.decoders.greedy.greedy_ctc_decoder import CTCGreedyDecoder
from nemo.collections.asr.inference.streaming.decoders.greedy.greedy_rnnt_decoder import (
    ClippedRNNTGreedyDecoder,
    RNNTGreedyDecoder,
)


class TestCTCGreedyDecoder:

    @pytest.mark.unit
    def test_ctc_greedy_decoder(self):

        vocab = ["a", "b", "c", "d"]
        decoder = CTCGreedyDecoder(vocabulary=vocab)

        assert decoder.blank_id == len(vocab)
        assert decoder.is_token_silent(len(vocab)) == True

        for i in range(len(vocab)):
            assert decoder.is_token_silent(i) == False

        for i in range(len(vocab)):
            assert decoder.is_token_start_of_word(i) == False

        assert decoder.count_silent_tokens([0, 1, 2, 3, 4], 0, 5) == 1
        assert decoder.count_silent_tokens([0, 1, 2, 3, 4], 0, 3) == 0
        assert decoder.first_non_silent_token([1, 2, 3, 4], 0, 5) == 0

        log_probs = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.05], [0.4, 0.3, 0.2, 0.1, 0.05]])
        assert decoder.get_labels(log_probs) == log_probs.argmax(dim=-1).tolist()

    @pytest.mark.unit
    def test_ctc_greedy_decoder_with_previous_token(self):
        vocab = ["a", "b", "c", "d"]
        decoder = CTCGreedyDecoder(vocabulary=vocab)

        log_probs = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.05], [0.1, 0.2, 0.3, 0.4, 0.05], [0.4, 0.3, 0.2, 0.1, 0.05]])
        last_token_id = 3
        output = decoder(log_probs, compute_confidence=False, previous=last_token_id)
        assert output["tokens"] == [0]
        assert output["timesteps"] == [2]

        output = decoder(log_probs, compute_confidence=False, previous=None)
        assert output["tokens"] == [3, 0]
        assert output["timesteps"] == [0, 2]


class TestRNNTGreedyDecoder:

    @pytest.mark.unit
    def test_rnnt_greedy_decoder(self):

        vocab = ["a", "b", "c", "d"]
        decoder = RNNTGreedyDecoder(vocab)

        blank_id = len(vocab)
        assert decoder.blank_id == blank_id
        assert decoder.is_token_silent(blank_id) == True

        for i in range(len(vocab)):
            assert decoder.is_token_silent(i) == False

        for i in range(len(vocab)):
            assert decoder.is_token_start_of_word(i) == False

        assert decoder.count_silent_tokens([0, 1, 2, 3, 4], 0, 5) == 1
        assert decoder.count_silent_tokens([0, 1, 2, 3, 4], 0, 3) == 0
        assert decoder.first_non_silent_token([1, 2, 3, 4], 0, 5) == 0

    @pytest.mark.unit
    def test_call_confidence_passthrough(self):
        """Per-token confidences are propagated to the output, aligned with the decoded tokens."""
        decoder = RNNTGreedyDecoder(["a", "b", "c", "d"])

        output, _, new_offset = decoder(
            global_timestamps=torch.tensor([0, 1, 2, 3]),
            tokens=torch.tensor([0, 1, 2, 3]),
            length=5,
            offset=0,
            confidences=torch.tensor([0.9, 0.8, 0.7, 0.6]),
        )

        assert output["tokens"] == [0, 1, 2, 3]
        assert output["confidences"] == pytest.approx([0.9, 0.8, 0.7, 0.6])
        assert new_offset == 4

    @pytest.mark.unit
    def test_call_confidence_trimmed_by_offset(self):
        """Confidences are trimmed by `offset` together with tokens/timestamps."""
        decoder = RNNTGreedyDecoder(["a", "b", "c", "d"])

        output, _, _ = decoder(
            global_timestamps=torch.tensor([0, 1, 2, 3]),
            tokens=torch.tensor([0, 1, 2, 3]),
            length=5,
            offset=2,
            confidences=[0.9, 0.8, 0.7, 0.6],
        )

        assert output["tokens"] == [2, 3]
        assert output["confidences"] == pytest.approx([0.7, 0.6])

    @pytest.mark.unit
    def test_call_confidence_defaults_to_zero(self):
        """Without confidences, zeros are returned for each decoded token (backward compatible)."""
        decoder = RNNTGreedyDecoder(["a", "b", "c", "d"])

        output, _, _ = decoder(
            global_timestamps=torch.tensor([0, 1, 2, 3]),
            tokens=torch.tensor([0, 1, 2, 3]),
            length=5,
            offset=0,
            confidences=None,
        )

        assert output["tokens"] == [0, 1, 2, 3]
        assert output["confidences"] == [0.0, 0.0, 0.0, 0.0]


class TestRNNTGreedyDecoderDenseLabels:
    """`cur_labels` keeps one label per frame, so the choice among tokens emitted at one frame matters."""

    VOCAB = ["▁hello", "▁world", "piece"]  # ids 0, 1, 2; blank is 3

    def _labels(self, tokens, frames, length=4):
        _, labels, _ = RNNTGreedyDecoder(self.VOCAB)(global_timestamps=frames, tokens=tokens, length=length)
        return labels

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "tokens, frames, expected",
        [
            ([1, 2], [1, 1], [3, 1, 3, 3]),  # word start then its continuation: the word start stays
            ([2, 1], [1, 1], [3, 1, 3, 3]),  # continuation then a word start: the word start wins
            ([0, 1], [1, 1], [3, 1, 3, 3]),  # two word starts: the later one wins
            ([2], [1], [3, 2, 3, 3]),  # a lone continuation still fills a blank frame
            ([1, 2, 2], [1, 1, 1], [3, 1, 3, 3]),  # several continuations after the word start
        ],
    )
    def test_label_kept_for_tokens_emitted_at_one_frame(self, tokens, frames, expected):
        assert self._labels(tokens, frames) == expected

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "tokens, frames, chunk_start, expected",
        [
            ([1], [5], 6, [3, 3, 3, 3]),  # stamped one frame before the chunk: no label, not slot 5 % 4
            ([1, 2], [3, 9], 8, [3, 2, 3, 3]),  # only the token inside the chunk 8..11 is labeled (frame 9, slot 1)
            ([1], [8], 8, [1, 3, 3, 3]),  # the chunk's first frame is inside
            ([1], [5], None, [3, 1, 3, 3]),  # without a chunk start every token is labeled by modulo, as before
            ([1, 2], [9, 9], 8, [3, 1, 3, 3]),  # in-chunk tokens behave as without chunk_start
        ],
    )
    def test_tokens_stamped_before_the_chunk_get_no_label(self, tokens, frames, chunk_start, expected):
        _, labels, _ = RNNTGreedyDecoder(self.VOCAB)(
            global_timestamps=frames, tokens=tokens, length=4, chunk_start=chunk_start
        )
        assert labels == expected

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "held, token, expected",
        [
            (3, 2, 2),  # blank frame takes any token
            (1, 2, 1),  # a continuation does not hide a word start
            (2, 1, 1),  # a word start replaces a continuation
            (0, 1, 1),  # of two word starts the later one wins
        ],
    )
    def test_pick_label(self, held, token, expected):
        assert RNNTGreedyDecoder(self.VOCAB).pick_label(held, token) == expected

    @pytest.mark.unit
    def test_tokens_stamped_before_the_chunk_are_still_returned(self):
        output, _, _ = RNNTGreedyDecoder(self.VOCAB)(global_timestamps=[5], tokens=[1], length=4, chunk_start=6)
        assert (output["tokens"], output["timesteps"]) == ([1], [5])


class TestClippedRNNTGreedyDecoder:

    @pytest.mark.unit
    def test_seam_overlap_redecodes_a_token_that_shifted_one_frame_earlier(self):
        """A token seen at frame 76 one step ago may be decoded at frame 68 now; one frame of lookback keeps it."""
        decoder = ClippedRNNTGreedyDecoder(vocabulary=["a", "b", "c"], tokens_per_frame=7, seam_overlap_frames=1)
        tokens = torch.tensor([0, 1, 2])
        timesteps = torch.tensor([67, 68, 70])

        clipped_output, _, _, start_idx, end_idx = decoder(
            global_timesteps=timesteps,
            tokens=tokens,
            clip_start=68,
            clip_end=76,
            alignment_length=84,
            is_start=False,
            state_start_idx=69,
            state_end_idx=76,
        )

        assert (start_idx, end_idx) == (68, 76)
        assert clipped_output["tokens"] == [1, 2]
        # The previous window ended at frame 69 of this window, so only the token at 68 was decoded again.
        assert clipped_output["previous_end_idx"] == 69

    @pytest.mark.unit
    def test_without_seam_overlap_the_window_starts_at_the_previous_end(self):
        decoder = ClippedRNNTGreedyDecoder(vocabulary=["a", "b", "c"], tokens_per_frame=7)
        tokens = torch.tensor([0, 1, 2])
        timesteps = torch.tensor([67, 68, 70])

        clipped_output, _, _, start_idx, end_idx = decoder(
            global_timesteps=timesteps,
            tokens=tokens,
            clip_start=69,
            clip_end=76,
            alignment_length=84,
            is_start=False,
            state_start_idx=69,
            state_end_idx=76,
        )

        assert (start_idx, end_idx) == (69, 76)
        assert clipped_output["tokens"] == [2]
        assert clipped_output["previous_end_idx"] is None

    @pytest.mark.unit
    def test_seam_overlap_does_not_accumulate_after_the_end_moved_into_the_right_context(self):
        """
        Contexts of 20 / 2 / 22 frames: the chunk is [18, 21) with one frame of lookback in a 44-frame buffer.
        An end of utterance extends the first window to frame 39, so later windows start in the right context.
        """

        class _Endpointer:
            def __init__(self):
                self.calls = 0

            def detect_eou_given_timestamps(self, timesteps, tokens, alignment_length, stop_history_eou):
                self.calls += 1
                return (True, 39) if self.calls == 1 else (False, -1)

        decoder = ClippedRNNTGreedyDecoder(
            vocabulary=["a", "b", "c"], tokens_per_frame=2, endpointer=_Endpointer(), seam_overlap_frames=1
        )
        emitted, ends = [], []
        start_idx, end_idx = 0, 0
        # The audio moves two frames per step, so the token at local frame 32 is at 30, 28, ..., 18 afterwards.
        for step, token_frame in enumerate(range(32, 16, -2)):
            clipped_output, _, _, start_idx, end_idx = decoder(
                global_timesteps=torch.tensor([token_frame]),
                tokens=torch.tensor([0]),
                clip_start=18,
                clip_end=21,
                alignment_length=44,
                is_start=step == 0,
                state_start_idx=start_idx,
                state_end_idx=end_idx,
            )
            emitted.extend(clipped_output["tokens"])
            ends.append(end_idx)

        assert emitted == [0]
        # The saved end stays at the same audio frame: it moves back by the two frames the audio moved.
        assert ends == [39, 37, 35, 33, 31, 29, 27, 25]

    @pytest.mark.unit
    @pytest.mark.parametrize("seam_overlap_frames", [0, 1])
    def test_end_of_utterance_inside_the_chunk_is_kept_with_a_seam_overlap(self, seam_overlap_frames):
        """
        The pipeline widens the clip by the seam overlap: the chunk is [19, 21), the clip [19 - overlap, 21).
        The previous window ended at the previous clip end, which is frame 19 now. An end of utterance found
        at frame 20 finalizes this step, with or without the overlap.
        """

        class _Endpointer:
            def detect_eou_given_timestamps(self, timesteps, tokens, alignment_length, stop_history_eou):
                return True, 20

        decoder = ClippedRNNTGreedyDecoder(
            vocabulary=["a", "b", "c"],
            tokens_per_frame=2,
            endpointer=_Endpointer(),
            seam_overlap_frames=seam_overlap_frames,
        )
        clip_start = 19 - seam_overlap_frames

        clipped_output, _, is_eou, start_idx, end_idx = decoder(
            global_timesteps=torch.tensor([18, 19]),
            tokens=torch.tensor([0, 1]),
            clip_start=clip_start,
            clip_end=21,
            alignment_length=44,
            is_start=False,
            state_start_idx=clip_start,
            state_end_idx=21,
        )

        assert is_eou
        assert (start_idx, end_idx) == (clip_start, 21)
        assert clipped_output["tokens"] == ([0, 1] if seam_overlap_frames else [1])

    @pytest.mark.unit
    def test_confidence_passthrough(self):
        """Per-token confidences are clipped with the same mask as tokens/timesteps."""
        vocab = ["a", "b", "c", "d"]
        decoder = ClippedRNNTGreedyDecoder(vocabulary=vocab, tokens_per_frame=4, endpointer=None)

        tokens = torch.tensor([0, 1, 2, 3])
        timesteps = torch.tensor([0, 1, 2, 3])
        confidences = torch.tensor([0.9, 0.8, 0.7, 0.6])

        clipped_output, _, is_eou, _, _ = decoder(
            global_timesteps=timesteps,
            tokens=tokens,
            clip_start=0,
            clip_end=4,
            alignment_length=4,
            is_last=True,
            is_start=True,
            confidences=confidences,
        )

        assert is_eou is True
        assert clipped_output["tokens"] == [0, 1, 2, 3]
        assert clipped_output["confidences"] == pytest.approx([0.9, 0.8, 0.7, 0.6])
        assert len(clipped_output["confidences"]) == len(clipped_output["tokens"])

    @pytest.mark.unit
    def test_confidence_clipping_follows_token_mask(self):
        """Confidences outside the clip range are dropped together with their tokens."""
        vocab = ["a", "b", "c", "d"]
        decoder = ClippedRNNTGreedyDecoder(vocabulary=vocab, tokens_per_frame=4, endpointer=None)

        tokens = torch.tensor([0, 1, 2, 3])
        timesteps = torch.tensor([0, 1, 2, 3])
        confidences = torch.tensor([0.9, 0.8, 0.7, 0.6])

        clipped_output, _, _, _, _ = decoder(
            global_timesteps=timesteps,
            tokens=tokens,
            clip_start=1,
            clip_end=4,
            alignment_length=4,
            is_last=True,
            is_start=True,
            confidences=confidences,
        )

        assert clipped_output["tokens"] == [1, 2, 3]
        assert clipped_output["confidences"] == pytest.approx([0.8, 0.7, 0.6])

    @pytest.mark.unit
    def test_confidence_defaults_to_zero(self):
        """Without confidences, zeros are returned for each clipped token (backward compatible)."""
        vocab = ["a", "b", "c", "d"]
        decoder = ClippedRNNTGreedyDecoder(vocabulary=vocab, tokens_per_frame=4, endpointer=None)

        tokens = torch.tensor([0, 1, 2, 3])
        timesteps = torch.tensor([0, 1, 2, 3])

        clipped_output, _, _, _, _ = decoder(
            global_timesteps=timesteps,
            tokens=tokens,
            clip_start=0,
            clip_end=4,
            alignment_length=4,
            is_last=True,
            is_start=True,
            confidences=None,
        )

        assert clipped_output["tokens"] == [0, 1, 2, 3]
        assert clipped_output["confidences"] == [0.0, 0.0, 0.0, 0.0]
