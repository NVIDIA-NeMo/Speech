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

import types

import pytest
import torch

from nemo.collections.asr.inference.pipelines.cache_aware_rnnt_pipeline import CacheAwareRNNTPipeline as Pipeline
from nemo.collections.asr.inference.streaming.decoders.greedy.greedy_rnnt_decoder import RNNTGreedyDecoder
from nemo.collections.asr.inference.streaming.endpointing.greedy.greedy_rnnt_endpointing import RNNTGreedyEndpointing
from nemo.collections.asr.inference.streaming.framing.request_options import ASRRequestOptions
from nemo.collections.asr.inference.streaming.state.cache_aware_rnnt_state import CacheAwareRNNTBeamStreamingState
from nemo.collections.asr.inference.utils.endpointing_utils import derive_cache_aware_eou_buffer_size

VOCAB = ["▁the", "▁cat", "▁dog", "▁ran", "<en-US>", "¿", "ing"]
THE, CAT, DOG, RAN, TAG, OPEN, ING = range(7)
BLANK = len(VOCAB)
TOKENS_PER_FRAME, MS_PER_FRAME, EOU_MS, EOU_END_MS = 14, 80, 400, 1000


def _pipeline_stub(strip_lang_tags: bool, tokens_per_frame: int = TOKENS_PER_FRAME):
    """The pipeline pieces the beam update touches; the model is the only thing left out."""
    stub = types.SimpleNamespace(
        tokens_per_frame=tokens_per_frame,
        length_norm_power=None,
        greedy_rnnt_decoder=RNNTGreedyDecoder(VOCAB, conf_func=None),
        endpointer=RNNTGreedyEndpointing(
            VOCAB,
            MS_PER_FRAME,
            stop_history_eou=EOU_MS,
            stop_history_eou_end=EOU_END_MS,
            absorb_token_ids={TAG, OPEN},
            opening_token_ids={OPEN},
        ),
        language_token_ids={TAG},
        language_token_sequences=(),
        beam_decoder_computer=types.SimpleNamespace(select_beam_in_state_item_=lambda *args, **kwargs: None),
    )
    stub._lang_tag_filtering_enabled = lambda: strip_lang_tags
    stub._filter_language_tag_triple = types.MethodType(Pipeline._filter_language_tag_triple, stub)
    return stub


def _stream_chunk(pipeline, state, events):
    """One chunk of scripted beam output (global frame, token), two identical beams. Returns (eou, tokens the decoder saw)."""
    tokens, frames = [t for _, t in events], [f for f, _ in events]
    state.append_chunk_beam_([tokens, tokens], [frames, frames], [0, 1], 2, 0)
    hyp = state.get_hypothesis(0.0)
    seen = hyp.y_sequence[state.offset :]
    eou, resume_local = Pipeline.run_greedy_decoder(pipeline, state, types.SimpleNamespace(is_last=False), hyp)
    Pipeline._apply_beam_update_(pipeline, state, eou, resume_local)
    if eou:
        state.cleanup_after_eou()
        state.restore_carryover()
    return eou, seen


def _beam_state(tokens_per_frame: int = TOKENS_PER_FRAME):
    state = CacheAwareRNNTBeamStreamingState()
    state.set_options(ASRRequestOptions(stop_history_eou=EOU_MS, stop_history_eou_end=EOU_END_MS))
    state.setup_label_buffer(derive_cache_aware_eou_buffer_size(EOU_END_MS, tokens_per_frame, MS_PER_FRAME), BLANK)
    state.label_buffer[:] = [THE] * len(state.label_buffer)
    state.hyp_decoding_state = types.SimpleNamespace(
        score=torch.zeros(2), current_lengths_nb=torch.zeros(2, dtype=torch.long)
    )
    return state


class TestBeamCarryoverWithLanguageTags:

    @pytest.mark.unit
    def test_word_after_a_carried_over_language_tag_is_not_skipped(self):
        """The raw carryover keeps `<en-US>`, so the decoder offset still points at the word that follows it."""
        pipeline, state = _pipeline_stub(strip_lang_tags=True), _beam_state()

        # "the cat", 12 silent frames, then "dog <en-US>" in the next chunk: the word start confirms an EoU
        assert _stream_chunk(pipeline, state, [(0, THE), (2, CAT)]) == (False, [THE, CAT])
        assert _stream_chunk(pipeline, state, [(26, DOG), (27, TAG)]) == (True, [DOG, TAG])
        assert state.tokens == [DOG]  # the published carryover has no tag

        # "ran" arrives 2 frames after the tag: speech continues, so no EoU and the decoder must see the word
        eou, seen = _stream_chunk(pipeline, state, [(30, RAN)])
        assert seen == [RAN]
        assert eou is False
        assert state.tokens == [DOG, RAN]


class TestBeamCarryoverWithOpeningPunctuation:

    @pytest.mark.unit
    def test_opening_mark_after_the_pause_starts_the_next_utterance(self):
        pipeline, state = _pipeline_stub(strip_lang_tags=False), _beam_state()

        assert _stream_chunk(pipeline, state, [(0, THE), (2, CAT)])[0] is False
        eou, _ = _stream_chunk(pipeline, state, [(26, OPEN), (27, DOG)])  # silence, then "¿ dog"

        assert eou is True
        assert state.tokens == [OPEN, DOG]  # the mark is carried over with the word it opens, not left behind


class TestBeamTokenFromBeforeTheChunk:

    @pytest.mark.unit
    def test_late_word_start_cuts_before_the_whole_word_not_inside_it(self):
        """A revised beam returns `▁dog ing` stamped frame 13 in the chunk of frames 14-15; `ing` follows in the next chunk."""
        pipeline, state = _pipeline_stub(strip_lang_tags=False, tokens_per_frame=2), _beam_state(tokens_per_frame=2)

        _stream_chunk(pipeline, state, [(0, THE)])  # frames 0-1
        _stream_chunk(pipeline, state, [(3, CAT)])  # frames 2-3; frames 4-12 are silent
        for _ in range(5):  # frames 4-13 carry no tokens
            _stream_chunk(pipeline, state, [])

        # frames 14-15: `▁dog` follows 9 silent frames, so the boundary is before it, at its own frame 13
        eou, _ = _stream_chunk(pipeline, state, [(13, DOG), (13, ING)])
        assert eou is True
        assert state.tokens == [DOG, ING]  # the word goes to the next utterance whole

        eou, _ = _stream_chunk(pipeline, state, [(16, ING)])  # frames 16-17: the same word continues
        assert eou is False
        assert state.tokens == [DOG, ING, ING]
