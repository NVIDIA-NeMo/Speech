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

from nemo.collections.asr.parts.utils.slu_utils import SequenceGenerator, get_seq_length


@pytest.mark.unit
def test_get_seq_length_uses_first_eos():
    eos_id = 2
    seq = torch.tensor(
        [
            [5, 2, 7, 2],  # multiple EOS tokens -> first at 1
            [4, 5, 6, 2],  # single EOS at end -> 3
            [1, 3, 4, 5],  # no EOS -> full length 4
            [2, 2, 9, 8],  # repeated EOS at start -> 0
        ],
        dtype=torch.long,
    )

    lengths = get_seq_length(seq, eos_id)
    assert lengths.dtype == torch.long
    assert lengths.tolist() == [1, 3, 4, 0]

    generator = object.__new__(SequenceGenerator)
    generator.eos_id = eos_id
    assert generator.get_seq_length(seq).tolist() == [1, 3, 4, 0]


@pytest.mark.unit
def test_get_seq_length_empty_shapes():
    empty_seq = torch.empty((3, 0), dtype=torch.long)
    assert get_seq_length(empty_seq, eos_id=2).tolist() == [0, 0, 0]

    empty_batch = torch.empty((0, 4), dtype=torch.long)
    assert get_seq_length(empty_batch, eos_id=2).tolist() == []


@pytest.mark.unit
def test_decode_semantics_stops_at_first_eos():
    class _StubInnerTokenizer:
        def decode_ids(self, ids):
            return [f"t{i}" for i in ids]

    class _StubTokenizer:
        tokenizer = _StubInnerTokenizer()

    generator = object.__new__(SequenceGenerator)
    generator.eos_id = 2
    generator.tokenizer = _StubTokenizer()

    seq = torch.tensor([[5, 2, 7, 2], [4, 5, 2, 9]], dtype=torch.long)
    assert generator.decode_semantics_from_tokens(seq) == ["t5", "t4t5"]
