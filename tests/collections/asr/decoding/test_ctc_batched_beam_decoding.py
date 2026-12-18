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

import pytest
import torch

from nemo.collections.asr.parts.submodules.ctc_batched_beam_decoding import BatchedBeamCTCComputer

VOCAB_SIZE = 6  # blank is the last token
SHORT_LENGTH = 8
MAX_LENGTH = 20
BEAM_SIZE = 4


def _decode_short_utterance(seed: int):
    """Decodes the short utterance alone and padded in a batch with a longer one."""
    generator = torch.Generator().manual_seed(seed)
    log_probs = torch.randn(2, MAX_LENGTH, VOCAB_SIZE, generator=generator).log_softmax(dim=-1)
    lengths = torch.tensor([SHORT_LENGTH, MAX_LENGTH])
    decoder = BatchedBeamCTCComputer(blank_index=VOCAB_SIZE - 1, beam_size=BEAM_SIZE, allow_cuda_graphs=False)
    alone = decoder(log_probs[:1, :SHORT_LENGTH].clone(), lengths[:1])
    batched = decoder(log_probs, lengths)
    return alone, batched


@pytest.mark.unit
@pytest.mark.parametrize("seed", range(5))
def test_padding_frames_do_not_change_best_hypothesis_score(seed):
    alone, batched = _decode_short_utterance(seed)
    alone_hyp = alone.to_hyps_list(score_norm=False)[0]
    batched_hyp = batched.to_hyps_list(score_norm=False)[0]

    assert batched_hyp.y_sequence.tolist() == alone_hyp.y_sequence.tolist()
    assert float(batched_hyp.score) == pytest.approx(float(alone_hyp.score), abs=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize("seed", range(5))
def test_padding_frames_do_not_drop_nbest_hypotheses(seed):
    alone, batched = _decode_short_utterance(seed)
    alone_nbest = alone.to_nbest_hyps_list(score_norm=False)[0].n_best_hypotheses
    batched_nbest = batched.to_nbest_hyps_list(score_norm=False)[0].n_best_hypotheses

    assert [h.y_sequence.tolist() for h in batched_nbest] == [h.y_sequence.tolist() for h in alone_nbest]
    assert [float(h.score) for h in batched_nbest] == pytest.approx([float(h.score) for h in alone_nbest], abs=1e-5)
