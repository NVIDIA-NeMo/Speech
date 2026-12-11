# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

from nemo.collections.asr.inference.model_wrappers.asr_inference_wrapper import ASRInferenceWrapper


@pytest.mark.unit
def test_opening_punctuation_ids_are_the_clause_opening_subset_of_the_supported_punctuation():
    ids = {'.': 10, ',': 11, '?': 12, '¿': 13, '(': 14, ')': 15}
    wrapper = SimpleNamespace(
        supported_punctuation=lambda: set(ids), tokenizer=SimpleNamespace(tokens_to_ids=lambda token: [ids[token]])
    )
    assert ASRInferenceWrapper.opening_punctuation_ids.func(wrapper) == {13, 14}


@pytest.mark.unit
def test_opening_punctuation_ids_skip_marks_the_model_does_not_support():
    wrapper = SimpleNamespace(
        supported_punctuation=lambda: {'.', '?'}, tokenizer=SimpleNamespace(tokens_to_ids=lambda token: [0])
    )
    assert ASRInferenceWrapper.opening_punctuation_ids.func(wrapper) == set()
