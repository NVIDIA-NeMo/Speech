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
import re
from functools import cached_property
from typing import Any

import pytest
import sentencepiece as spm

from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis
from nemo.collections.asr.parts.utils.timestamp_utils import get_segment_offsets, get_words_offsets
from nemo.collections.common.tokenizers.sentencepiece_tokenizer import SentencePieceTokenizer


class BaseTimestampsTest:
    """
    Base class for testing timestamps in decoders (CTC and RNNT).
    This class defines common test methods that can be inherited by both
    test_ctc_decoding.py and test_rnnt_decoding.py.
    """

    @pytest.fixture(scope="class", autouse=True)
    def _setup_bpe_tokenizer(self, request, tmp_path_factory):
        tok_dir = tmp_path_factory.mktemp("timestamps_bpe_tokenizer")
        corpus = tok_dir / "corpus.txt"
        corpus.write_text("discuss absolute' really friend ship friendship\n" * 50, encoding="utf-8")
        prefix = str(tok_dir / "tokenizer")
        spm.SentencePieceTrainer.train(
            input=str(corpus),
            model_prefix=prefix,
            model_type="bpe",
            vocab_size=55,
            minloglevel=2,
        )
        tok = SentencePieceTokenizer(f"{prefix}.model")
        # Match ASRBPEMixin._setup_tokenizer which exposes vocab_size as an int on the underlying processor.
        tok.tokenizer.vocab_size = tok.vocab_size
        request.cls._class_bpe_tokenizer = tok

    @cached_property
    def bpe_tokenizer(self):
        return self._class_bpe_tokenizer

    @property
    def char_offsets_chars(self):
        char_offsets = [
            {"char": "e", "start_offset": 0, "end_offset": 1},
            {"char": " ", "start_offset": 2, "end_offset": 2},
            {"char": "e", "start_offset": 3, "end_offset": 4},
            {"char": " ", "start_offset": 5, "end_offset": 5},
            {"char": ".", "start_offset": 6, "end_offset": 7},
            {"char": " ", "start_offset": 8, "end_offset": 9},
            {"char": "e", "start_offset": 10, "end_offset": 11},
            {"char": " ", "start_offset": 12, "end_offset": 13},
            {"char": "?", "start_offset": 14, "end_offset": 15},
            {"char": " ", "start_offset": 16, "end_offset": 17},
        ]
        return char_offsets

    @property
    def word_offsets_chars_expected_output(self):
        return [
            {'word': 'e', 'start_offset': 0, 'end_offset': 1},
            {'word': 'e.', 'start_offset': 3, 'end_offset': 7},
            {'word': 'e?', 'start_offset': 10, 'end_offset': 15},
        ]

    @property
    def word_offsets_chars_expected_output_other_delimiter(self):
        return [
            {'word': 'e e ', 'start_offset': 0, 'end_offset': 5},
            {'word': ' e? ', 'start_offset': 8, 'end_offset': 17},
        ]

    @property
    def segment_offsets_expected_output(self):
        return [
            {'segment': 'e e.', 'start_offset': 0, 'end_offset': 7},
            {'segment': 'e?', 'start_offset': 10, 'end_offset': 15},
        ]

    @property
    def segment_offsets_expected_output_gap(self):
        return [
            {'segment': 'e e. e?', 'start_offset': 0, 'end_offset': 15},
        ]

    @property
    def char_offsets_wpe(self):
        char_offsets = [
            {"char": "nineteen", "start_offset": 0, "end_offset": 1},
            {"char": "##th", "start_offset": 2, "end_offset": 2},
            {"char": "re", "start_offset": 3, "end_offset": 4},
            {"char": "seven", "start_offset": 5, "end_offset": 6},
            {"char": "##ty", "start_offset": 6, "end_offset": 7},
            {"char": "eighty", "start_offset": 8, "end_offset": 9},
        ]

        return char_offsets

    @property
    def word_offsets_wpe_expected_output(self):
        return [
            {'word': 'nineteenth', 'start_offset': 0, 'end_offset': 2},
            {'word': 're', 'start_offset': 3, 'end_offset': 4},
            {'word': 'seventy', 'start_offset': 5, 'end_offset': 7},
            {'word': 'eighty', 'start_offset': 8, 'end_offset': 9},
        ]

    @property
    def word_offsets_wpe_expected_output_other_delimiter(self):
        return [
            {'word': 'nineteenth', 'start_offset': 0, 'end_offset': 2},
            {'word': 'seventy eighty', 'start_offset': 5, 'end_offset': 9},
        ]

    @property
    def char_offsets_bpe(self):
        char_offsets = [
            {"char": "discuss", "start_offset": 0, "end_offset": 2},
            {"char": "absolute", "start_offset": 2, "end_offset": 4},
            {"char": "'", "start_offset": 5, "end_offset": 5},
            {"char": "really", "start_offset": 5, "end_offset": 6},
            {"char": "friend", "start_offset": 6, "end_offset": 7},
            {"char": "ship", "start_offset": 8, "end_offset": 9},
        ]

        return char_offsets

    @property
    def encoded_char_offsets_bpe(self):
        char_offsets = [
            {"char": "▁discuss", "start_offset": 0, "end_offset": 2},
            {"char": "▁absolute", "start_offset": 2, "end_offset": 4},
            {"char": "'", "start_offset": 5, "end_offset": 5},
            {"char": "▁really", "start_offset": 5, "end_offset": 6},
            {"char": "▁friend", "start_offset": 6, "end_offset": 7},
            {"char": "ship", "start_offset": 8, "end_offset": 9},
        ]

        return char_offsets

    @property
    def word_offsets_bpe_expected_output(self):
        return [
            {'word': "discuss", 'start_offset': 0, 'end_offset': 2},
            {'word': "absolute'", 'start_offset': 2, 'end_offset': 5},
            {'word': "really", 'start_offset': 5, 'end_offset': 6},
            {'word': "friendship", 'start_offset': 6, 'end_offset': 9},
        ]

    @property
    def word_offsets_bpe_expected_output_other_delimiter(self):
        return [
            {'word': "discuss absolute'", 'start_offset': 0, 'end_offset': 5},
            {'word': "friendship", 'start_offset': 6, 'end_offset': 9},
        ]

    @staticmethod
    def check_char_timestamps(hyp: Hypothesis, decoding: Any):
        """Test character-level timestamps for both CTC and RNNT"""
        assert hyp.timestamp is not None
        assert isinstance(hyp.timestamp, dict)
        assert 'timestep' in hyp.timestamp
        assert 'char' in hyp.timestamp
        assert 'word' in hyp.timestamp
        assert 'segment' in hyp.timestamp

        hypothesis_text = re.sub(r'\s+', ' ', hyp.text.strip())

        # A delimiter followed by punctuation does not start a new word: 'b.e .' is one word.
        punctuation = decoding.supported_punctuation or set()
        words = []
        for word in filter(None, hyp.text.split(decoding.word_seperator)):
            if words and word[0] in punctuation:
                words[-1] += decoding.word_seperator + word
            else:
                words.append(word)
        assert len(hyp.timestamp['word']) == len(words)

        words_from_timestamps = [ts['word'] for ts in hyp.timestamp['word']]
        assert hypothesis_text == re.sub(r'\s+', ' ', decoding.word_seperator.join(words_from_timestamps))

        segments = []
        segment = []

        for word in words:
            segment.append(word)
            if word[-1] in decoding.segment_seperators:
                segments.append(' '.join(segment))
                segment = []

        if segment:
            segments.append(' '.join(segment))

        assert len(hyp.timestamp['segment']) == len(segments)

        segments_from_timestamps = [ts['segment'] for ts in hyp.timestamp['segment']]
        assert hypothesis_text == re.sub(r'\s+', ' ', decoding.word_seperator.join(segments_from_timestamps))

    @staticmethod
    def check_subword_timestamps(hyp: Hypothesis, decoding: Any):
        """Test subword-level timestamps for both CTC and RNNT"""
        assert hyp.timestamp is not None
        assert isinstance(hyp.timestamp, dict)
        assert 'timestep' in hyp.timestamp
        assert 'char' in hyp.timestamp
        assert 'word' in hyp.timestamp
        assert 'segment' in hyp.timestamp

        chars = list(hyp.text)
        chars = list(filter(lambda x: x not in ['', ' ', '#'], chars))
        all_chars = [list(decoding.tokenizer.tokens_to_text(data['char'])) for data in hyp.timestamp['char']]
        all_chars = [char for subword in all_chars for char in subword]
        all_chars = list(filter(lambda x: x not in ['', ' ', '#'], all_chars))
        assert len(chars) == len(all_chars)

        hypothesis_text = re.sub(r'\s+', ' ', hyp.text.strip())

        words_from_timestamps = [ts['word'] for ts in hyp.timestamp['word']]
        assert hypothesis_text == decoding.word_seperator.join(words_from_timestamps)

        segments_count = sum([hyp.text.count(seperator) for seperator in decoding.segment_seperators])
        if hyp.text[-1] not in decoding.segment_seperators:
            segments_count += 1

        if hyp.text in decoding.segment_seperators:
            segments_count = 0

        assert len(hyp.timestamp['segment']) == segments_count

        segments_from_timestamps = [ts['segment'] for ts in hyp.timestamp['segment']]
        assert hypothesis_text == decoding.word_seperator.join(segments_from_timestamps)

    def test_word_offsets_chars(self):
        word_offsets = get_words_offsets(
            char_offsets=self.char_offsets_chars,
            encoded_char_offsets=None,
            word_delimiter_char=" ",
            tokenizer_type="char",
            supported_punctuation={'.', '!', '?'},
            decode_tokens_to_str=self.decoding_char.decode_tokens_to_str,
        )

        assert word_offsets == self.word_offsets_chars_expected_output

    def test_word_offsets_char_other_delimiter(self):
        word_offsets = get_words_offsets(
            char_offsets=self.char_offsets_chars,
            encoded_char_offsets=None,
            tokenizer_type="char",
            word_delimiter_char=".",
            supported_punctuation={'.', '!', '?'},
            decode_tokens_to_str=self.decoding_char.decode_tokens_to_str,
        )

        assert word_offsets == self.word_offsets_chars_expected_output_other_delimiter

    def test_word_offsets_subword_wpe(self):

        word_offsets = get_words_offsets(
            char_offsets=self.char_offsets_wpe,
            encoded_char_offsets=None,
            word_delimiter_char=" ",
            tokenizer_type="wpe",
            supported_punctuation={'.', '!', '?'},
            decode_tokens_to_str=self.decoding_subword_wpe.decode_tokens_to_str,
        )

        assert word_offsets == self.word_offsets_wpe_expected_output

    def test_word_offsets_subword_wpe_other_delimiter(self):

        word_offsets = get_words_offsets(
            char_offsets=self.char_offsets_wpe,
            encoded_char_offsets=None,
            word_delimiter_char="re",
            tokenizer_type="wpe",
            supported_punctuation={'.', '!', '?'},
            decode_tokens_to_str=self.decoding_subword_wpe.decode_tokens_to_str,
        )

        assert word_offsets == self.word_offsets_wpe_expected_output_other_delimiter

    def test_word_offsets_subword_bpe(self):

        word_offsets = get_words_offsets(
            char_offsets=self.char_offsets_bpe,
            encoded_char_offsets=self.encoded_char_offsets_bpe,
            word_delimiter_char=" ",
            tokenizer_type="bpe",
            supported_punctuation={'.', '!', '?'},
            decode_tokens_to_str=self.decoding_subword_bpe.decode_tokens_to_str,
        )

        assert word_offsets == self.word_offsets_bpe_expected_output

    def test_word_offsets_subword_bpe_other_delimiter(self):
        word_offsets = get_words_offsets(
            char_offsets=self.char_offsets_bpe,
            encoded_char_offsets=self.encoded_char_offsets_bpe,
            word_delimiter_char="really",
            tokenizer_type="bpe",
            supported_punctuation={'.', '!', '?'},
            decode_tokens_to_str=self.decoding_subword_bpe.decode_tokens_to_str,
        )

        assert word_offsets == self.word_offsets_bpe_expected_output_other_delimiter

    def test_segment_offsets_delimiter(self):
        segment_offsets = get_segment_offsets(
            word_offsets=self.word_offsets_chars_expected_output,
            segment_delimiter_tokens=['.', '!', '?'],
            supported_punctuation={'.', '!', '?'},
        )

        assert segment_offsets == self.segment_offsets_expected_output

    def test_segment_offsets_gap(self):
        segment_offsets = get_segment_offsets(
            word_offsets=self.word_offsets_chars_expected_output,
            segment_delimiter_tokens=[],
            supported_punctuation={},
            segment_gap_threshold=10,
        )

        assert segment_offsets == self.segment_offsets_expected_output_gap


def _timed_words(*words):
    return [{'word': word, 'start_offset': start, 'end_offset': end} for word, start, end in words]


def test_segment_offsets_gap_keeps_delimiter_splits():
    word_offsets = _timed_words(('i', 0, 2), ('agree.', 3, 5), ('thanks', 6, 8), ('a', 30, 32), ('lot', 33, 35))

    segment_offsets = get_segment_offsets(
        word_offsets=word_offsets,
        segment_delimiter_tokens=['.', '!', '?'],
        supported_punctuation={'.', '!', '?'},
        segment_gap_threshold=10,
    )

    assert segment_offsets == [
        {'segment': 'i agree.', 'start_offset': 0, 'end_offset': 5},
        {'segment': 'thanks', 'start_offset': 6, 'end_offset': 8},
        {'segment': 'a lot', 'start_offset': 30, 'end_offset': 35},
    ]


def test_segment_offsets_gap_before_delimiter_word():
    word_offsets = _timed_words(('hello', 0, 2), ('there.', 20, 22), ('bye', 23, 25))

    segment_offsets = get_segment_offsets(
        word_offsets=word_offsets,
        segment_delimiter_tokens=['.', '!', '?'],
        supported_punctuation={'.', '!', '?'},
        segment_gap_threshold=10,
    )

    assert segment_offsets == [
        {'segment': 'hello', 'start_offset': 0, 'end_offset': 2},
        {'segment': 'there.', 'start_offset': 20, 'end_offset': 22},
        {'segment': 'bye', 'start_offset': 23, 'end_offset': 25},
    ]
