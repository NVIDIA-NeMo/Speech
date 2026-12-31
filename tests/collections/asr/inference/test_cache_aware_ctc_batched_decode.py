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

from nemo.collections.asr.inference.pipelines.cache_aware_ctc_pipeline import CacheAwareCTCPipeline
from nemo.collections.asr.inference.streaming.decoders.greedy.greedy_ctc_decoder import CTCGreedyDecoder

BLANK = 3


class _State:
    """Stream state stub: keeps what the pipeline hands it."""

    def __init__(self, label_buffer):
        self.label_buffer = list(label_buffer)
        self.options = SimpleNamespace(stop_history_eou=None)
        self.output = None
        self.eou_detected = None
        self.incomplete_tokens = None
        self.global_offset = 0

    def update_label_buffer(self, labels):
        self.label_buffer = (self.label_buffer + list(labels))[-len(self.label_buffer) :]

    def get_label_buffer(self):
        return list(self.label_buffer)

    def update_state(self, output, eou_detected):
        self.output, self.eou_detected = output, eou_detected

    def increment_global_offset(self, shift):
        self.global_offset += shift

    def set_incomplete_segment_tokens(self, tokens):
        self.incomplete_tokens = tokens

    def cleanup_after_eou(self):
        pass


def _log_probs(rows):
    """Log probabilities whose best label at frame t of stream b is rows[b][t][0], with probability rows[b][t][1]."""
    probs = torch.zeros(len(rows), len(rows[0]), BLANK + 1)
    for b, row in enumerate(rows):
        for t, (label, prob) in enumerate(row):
            probs[b, t] = (1.0 - prob) / BLANK
            probs[b, t, label] = prob
    return probs.log()


def _pipeline(states, eou_stream_ids=()):
    pipeline = object.__new__(CacheAwareCTCPipeline)
    pipeline.blank_id = BLANK
    pipeline.tokens_per_frame = 4
    pipeline.greedy_ctc_decoder = CTCGreedyDecoder(
        vocabulary=["a", "b", "c"], conf_func=lambda x, v: x.max(dim=-1).values.exp()
    )
    eou_answers = iter([stream_id in eou_stream_ids for stream_id in states])
    pipeline.endpointer = SimpleNamespace(detect_eou_near_pivot=lambda *args, **kwargs: (next(eou_answers), -1))
    pipeline.bpe_decoder = SimpleNamespace(decode_bpe_tokens=lambda state: None)
    pipeline.get_state = states.__getitem__
    return pipeline


@pytest.mark.unit
def test_decode_log_probs_decodes_every_stream_from_its_own_row(monkeypatch):
    # stream 7 repeats its last label 1 on the first frame, stream 9 starts after a blank
    states = {7: _State([BLANK, 1]), 9: _State([0, BLANK])}
    log_probs = _log_probs(
        [
            [(1, 0.9), (BLANK, 0.8), (1, 0.7), (2, 0.6)],
            [(0, 0.55), (0, 0.65), (BLANK, 0.75), (2, 0.85)],
        ]
    )
    tail_log_probs = _log_probs([[(2, 0.9), (0, 0.9)], [(BLANK, 0.9), (1, 0.9)]])
    requests = [SimpleNamespace(stream_id=7, is_last=False), SimpleNamespace(stream_id=9, is_last=False)]
    ready_state_ids = set()
    # the labels of a stream must come from the one batched read
    monkeypatch.setattr(CTCGreedyDecoder, "get_labels", staticmethod(lambda log_probs: pytest.fail("per-stream read")))

    _pipeline(states, eou_stream_ids={9}).decode_log_probs(requests, log_probs, tail_log_probs, ready_state_ids)

    assert states[7].output["tokens"] == [1, 2]
    assert states[7].output["timesteps"] == [2, 3]
    assert states[7].output["confidences"] == pytest.approx([0.7, 0.6])
    assert states[7].label_buffer == [1, BLANK, 1, 2][-2:]
    assert states[9].output["tokens"] == [0, 2]
    assert states[9].output["timesteps"] == [0, 3]
    assert states[9].output["confidences"] == pytest.approx([0.55, 0.85])
    # the tail continues from the last label of the chunk: stream 7 ended on 2, stream 9 on 2
    assert states[7].incomplete_tokens == [0]
    assert states[9].incomplete_tokens == [1]
    assert (states[7].eou_detected, states[9].eou_detected) == (False, True)
    assert ready_state_ids == {9}
    assert states[7].global_offset == 4


@pytest.mark.unit
def test_decode_log_probs_without_tail_sets_no_incomplete_tokens():
    states = {5: _State([BLANK, BLANK])}
    requests = [SimpleNamespace(stream_id=5, is_last=True)]

    _pipeline(states).decode_log_probs(requests, _log_probs([[(2, 0.9), (2, 0.9), (0, 0.9)]]), None, set())

    assert states[5].output["tokens"] == [2, 0]
    assert states[5].eou_detected is True
    assert states[5].incomplete_tokens is None
