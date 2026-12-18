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

    @pytest.mark.unit
    def test_call_on_lists_returns_the_part_after_the_offset(self):
        """A hypothesis given as lists yields the tokens after `offset`, each placed at its frame of the chunk."""
        decoder = RNNTGreedyDecoder(["a", "b", "c", "d"])
        timestamps, tokens = [0, 3, 6, 9], [1, 2, 3, 0]

        output, cur_labels, new_offset = decoder(
            global_timestamps=timestamps,
            tokens=tokens,
            length=4,
            offset=2,
            confidences=torch.tensor([0.125, 0.25, 0.5, 0.75]),
        )

        assert (output["tokens"], output["timesteps"], output["confidences"]) == ([3, 0], [6, 9], [0.5, 0.75])
        assert (output["last_token"], output["last_token_idx"]) == (0, 9)
        assert cur_labels == [4, 0, 3, 4]
        assert new_offset == 4
        # the output is the caller's to change
        output["timesteps"][0] = -1
        assert timestamps == [0, 3, 6, 9]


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

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "eou, expected_tokens, expected_timesteps, expected_confidences, expected_tail, expected_end",
        [
            # no end of utterance: the clip range [2, 6) of local timesteps keeps the tokens at 2 and 3, not the one at 6
            ((False, -1), [2, 3], [12, 13], [0.25, 0.125], [2, 0, 1], 6),
            # end of utterance at local frame 8 extends the range to [2, 8), which also takes the tokens at 6 and 7
            ((True, 8), [2, 3, 2, 0], [12, 13, 16, 17], [0.25, 0.125, 0.375, 0.75], [1], 8),
        ],
    )
    def test_clip_on_local_timesteps_with_an_endpointer(
        self, eou, expected_tokens, expected_timesteps, expected_confidences, expected_tail, expected_end
    ):
        """Tokens are clipped on timesteps local to the buffer and returned with global timesteps."""
        endpointer = _RecordingEndpointer(eou)
        decoder = ClippedRNNTGreedyDecoder(vocabulary=["a", "b", "c", "d"], tokens_per_frame=4, endpointer=endpointer)

        clipped_output, tail_output, is_eou, start_idx, end_idx = decoder(
            global_timesteps=torch.tensor([10, 12, 13, 16, 17, 19]),
            tokens=torch.tensor([1, 2, 3, 2, 0, 1]),
            clip_start=2,
            clip_end=6,
            alignment_length=10,
            is_start=False,
            return_tail_result=True,
            timestamp_offset=10,
            confidences=[0.5, 0.25, 0.125, 0.375, 0.75, 0.875],
        )

        # the endpointer sees the tokens from the start of the range on, with local timesteps
        assert endpointer.seen == ([2, 3, 6, 7, 9], [2, 3, 2, 0, 1], 10)
        assert clipped_output["tokens"] == expected_tokens
        assert clipped_output["timesteps"] == expected_timesteps
        assert clipped_output["confidences"] == expected_confidences
        assert (clipped_output["last_token"], clipped_output["last_token_idx"]) == (
            expected_tokens[-1],
            expected_timesteps[-1],
        )
        assert tail_output["tokens"] == expected_tail
        assert (is_eou, start_idx, end_idx) == (eou[0], 2, expected_end)


class _RecordingEndpointer:
    """Endpointer stub that returns a fixed decision and records what it was asked about."""

    def __init__(self, decision):
        self.decision = decision
        self.seen = None

    def detect_eou_given_timestamps(self, timesteps, tokens, alignment_length, stop_history_eou=None):
        self.seen = (list(timesteps), list(tokens), alignment_length)
        return self.decision
