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
import torch

from nemo.collections.asr.inference.model_wrappers.cache_aware_rnnt_inference_wrapper import (
    CacheAwareRNNTInferenceWrapper,
)
from nemo.collections.asr.inference.utils.context_manager import CacheAwareContext
from nemo.collections.asr.parts.submodules.transducer_decoding import GreedyBatchedRNNTLabelLoopingComputer
from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis

NUM_FRAMES = 14


class _FakeEncoder:
    """Encoder stub: returns NUM_FRAMES output frames per stream and records the keep_all_outputs it was given."""

    def __init__(self, valid_out_len):
        self.streaming_cfg = SimpleNamespace(valid_out_len=valid_out_len)
        self.keep_all_outputs = None

    def cache_aware_stream_step(self, processed_signal, processed_signal_length, keep_all_outputs, **kwargs):
        self.keep_all_outputs = keep_all_outputs
        batch = processed_signal.shape[0]
        encoded = torch.zeros(batch, 4, NUM_FRAMES)
        return encoded, torch.full((batch,), NUM_FRAMES), None, None, None


def _encoder_step(encoder_valid_out_len, keep, valid_out_len=None):
    wrapper = object.__new__(CacheAwareRNNTInferenceWrapper)
    encoder = _FakeEncoder(encoder_valid_out_len)
    wrapper.asr_model = SimpleNamespace(encoder=encoder)
    _, encoded_len, _ = wrapper.encoder_step(
        processed_signal=torch.zeros(len(keep), 8, 20),
        processed_signal_length=torch.full((len(keep),), 20),
        context=CacheAwareContext(),
        drop_extra_pre_encoded=None,
        keep_all_outputs=False,
        keep_all_outputs_mask=torch.tensor(keep),
        valid_out_len=valid_out_len,
    )
    return encoded_len.tolist(), encoder


@pytest.mark.unit
@pytest.mark.parametrize("valid_out_len", [None, 1])
def test_mixed_batch_trims_the_right_context_of_the_streams_that_are_not_last(valid_out_len):
    """With the cache on, the pipeline passes no valid_out_len: the encoder's own one must still trim the streams."""
    lens, encoder = _encoder_step(encoder_valid_out_len=1, keep=[True, False, False], valid_out_len=valid_out_len)

    assert lens == [NUM_FRAMES, 1, 1]
    assert encoder.keep_all_outputs is True


@pytest.mark.unit
def test_mixed_batch_keeps_everything_when_the_encoder_has_no_right_context_to_drop():
    lens, _ = _encoder_step(encoder_valid_out_len=0, keep=[True, False])

    assert lens == [NUM_FRAMES, NUM_FRAMES]


class _FakeDecoding:
    """Decoding stub: `decoding` appends one token per stream; the text path counts how many hypotheses it detokenizes."""

    def __init__(self):
        self.detokenized = 0
        self.seen = None

    def decoding(self, encoder_output, encoded_lengths, partial_hypotheses=None):
        self.seen = (encoder_output, encoded_lengths)
        hyps = []
        for i, prev in enumerate(partial_hypotheses):
            tokens = ([] if prev is None else list(prev.y_sequence)) + [10 + i]
            hyps.append(SimpleNamespace(y_sequence=tokens, timestamp=list(range(len(tokens))), text=None))
        return (hyps,)

    def rnnt_decoder_predictions_tensor(self, encoder_output, encoded_lengths, return_hypotheses, partial_hypotheses):
        hyps = self.decoding(encoder_output, encoded_lengths, partial_hypotheses)[0]
        for hyp in hyps:
            self.detokenized += 1
            hyp.text = " ".join(map(str, hyp.y_sequence))
        return hyps


@pytest.mark.unit
def test_execute_step_continues_the_previous_hypotheses_without_detokenizing_them():
    wrapper = object.__new__(CacheAwareRNNTInferenceWrapper)
    decoding = _FakeDecoding()
    wrapper.asr_model = SimpleNamespace(encoder=_FakeEncoder(valid_out_len=0), decoding=decoding)
    previous = [SimpleNamespace(y_sequence=[3, 4]), None]

    hyps, _ = wrapper.execute_step(
        processed_signal=torch.zeros(2, 8, 20),
        processed_signal_length=torch.full((2,), 20),
        context=CacheAwareContext(),
        previous_hypotheses=previous,
        drop_extra_pre_encoded=None,
        keep_all_outputs=True,
    )

    assert [hyp.y_sequence for hyp in hyps] == [[3, 4, 10], [11]]
    assert [hyp.timestamp for hyp in hyps] == [[0, 1, 2], [0]]
    assert decoding.seen[0].shape == (2, 4, NUM_FRAMES)
    assert decoding.seen[1].tolist() == [NUM_FRAMES, NUM_FRAMES]
    assert decoding.detokenized == 0
    assert all(hyp.text is None for hyp in hyps)


class _FakeLabelLoopingComputer(GreedyBatchedRNNTLabelLoopingComputer):
    """Label-looping stub: returns fixed padded chunk outputs for a batch of two, with a spare third row."""

    record_all_steps = False
    per_stream_biasing_enabled = False

    def __init__(self):
        super().__init__(decoder=None, joint=None, blank_index=0, allow_cuda_graphs=False)
        self.merged = None
        self.prev_batched_state = "unset"

    def merge_to_batched_state(self, state_items):
        self.merged = list(state_items)
        return "merged"

    def split_batched_state(self, state):
        assert state == "next"
        return ["next0", "next1", "next2"]

    def __call__(self, x, out_len, prev_batched_state=None, multi_biasing_ids=None):
        self.x_shape = tuple(x.shape)
        self.prev_batched_state = prev_batched_state
        # values after each length, and the third row, are padding that must not reach the hypotheses
        data = (
            torch.tensor([2, 0, 3]),
            torch.tensor([[7, 9, 99], [98, 97, 96], [1, 1, 1]]),
            torch.tensor([[5, 6, 95], [94, 93, 92], [1, 1, 1]]),
            None,
            torch.tensor([[0.75, 0.875, 0.125], [0.125, 0.125, 0.125], [0.5, 0.5, 0.5]]),
        )
        batched_hyps = SimpleNamespace(get_data_without_blank=lambda: data, scores=torch.tensor([2.0, 0.5, 9.0]))
        return batched_hyps, "next"


def _label_looping_wrapper(computer):
    wrapper = object.__new__(CacheAwareRNNTInferenceWrapper)
    decoding = SimpleNamespace(decoding=SimpleNamespace(decoding_computer=computer))
    wrapper.asr_model = SimpleNamespace(encoder=_FakeEncoder(valid_out_len=0), decoding=decoding)
    return wrapper


def _execute_step(wrapper, previous_hypotheses):
    return wrapper.execute_step(
        processed_signal=torch.zeros(2, 8, 20),
        processed_signal_length=torch.full((2,), 20),
        context=CacheAwareContext(),
        previous_hypotheses=previous_hypotheses,
        drop_extra_pre_encoded=None,
        keep_all_outputs=True,
    )[0]


@pytest.mark.unit
def test_label_looping_step_extends_the_hypothesis_of_a_stream_with_the_tokens_of_the_chunk():
    computer = _FakeLabelLoopingComputer()
    running = Hypothesis(
        score=1.0,
        y_sequence=[3, 4],
        timestamp=[0, 2],
        dec_state="state0",
        non_blank_step_confidence_precomputed=[0.5, 0.25],
    )

    hyps = _execute_step(_label_looping_wrapper(computer), [running, None])

    assert hyps[0] is running
    assert (running.y_sequence, running.timestamp) == ([3, 4, 7, 9], [0, 2, 5, 6])
    assert running.non_blank_step_confidence_precomputed == [0.5, 0.25, 0.75, 0.875]
    assert (running.score, running.dec_state) == (3.0, "next0")
    # the stream that starts in this chunk decoded nothing yet, but carries its decoder state
    assert (hyps[1].y_sequence, hyps[1].timestamp, hyps[1].non_blank_step_confidence_precomputed) == ([], [], [])
    assert (hyps[1].score, hyps[1].dec_state) == (0.5, "next1")
    assert len(hyps) == 2
    assert computer.merged == ["state0", None]
    assert computer.prev_batched_state == "merged"
    assert computer.x_shape == (2, NUM_FRAMES, 4)


@pytest.mark.unit
def test_label_looping_step_starts_from_no_decoder_state_when_every_stream_is_new():
    computer = _FakeLabelLoopingComputer()

    hyps = _execute_step(_label_looping_wrapper(computer), [None, None])

    assert computer.merged is None
    assert computer.prev_batched_state is None
    assert [hyp.y_sequence for hyp in hyps] == [[7, 9], []]
    assert [hyp.timestamp for hyp in hyps] == [[5, 6], []]


@pytest.mark.unit
def test_recording_every_step_keeps_the_decoding_of_the_model():
    computer = _FakeLabelLoopingComputer()
    computer.record_all_steps = True
    wrapper = _label_looping_wrapper(computer)
    fallback = _FakeDecoding()
    wrapper.asr_model.decoding.decoding = _WithComputer(fallback, computer)

    hyps = _execute_step(wrapper, [None, None])

    assert [hyp.y_sequence for hyp in hyps] == [[10], [11]]
    assert computer.prev_batched_state == "unset"


class _WithComputer:
    """Callable decoding stub that also exposes a decoding computer, as the greedy batched decoding does."""

    def __init__(self, fallback, computer):
        self.fallback = fallback
        self.decoding_computer = computer

    def __call__(self, encoder_output, encoded_lengths, partial_hypotheses=None):
        return self.fallback.decoding(encoder_output, encoded_lengths, partial_hypotheses)
