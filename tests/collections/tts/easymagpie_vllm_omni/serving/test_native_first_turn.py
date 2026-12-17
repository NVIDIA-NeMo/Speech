# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Direct ordinary-first prompts must retain their leading target text rows."""
from types import SimpleNamespace

import pytest
import torch
from easymagpie_vllm_omni.easymagpie import EasyMagpieTTSForConditionalGeneration as Model
from torch import nn

pytestmark = pytest.mark.unit


def _model():
    model = Model.__new__(Model)
    nn.Module.__init__(model)
    model.arch = SimpleNamespace(
        text_prefill_num=4, phoneme_stacking_factor=1, longform=True, condition_on_user_speech=True
    )
    model.embedding_dim = 3
    model.speech_delay = 5
    model.phonemes_delay = 3
    model.has_phoneme = True
    model.phoneme_bos_id = 7
    model.text_embedding = nn.Embedding(32, 3)
    model.phoneme_embeddings = nn.ModuleList([nn.Embedding(16, 3)])
    with torch.no_grad():
        model.text_embedding.weight.zero_()
        model.text_embedding.weight[:, 0] = torch.arange(32)
        model.phoneme_embeddings[0].weight.zero_()
        model.phoneme_embeddings[0].weight[7, 2] = 70
    model._maybe_set_code_sampling_params = lambda info: None
    model._build_prefill_embeds = lambda *args, **kwargs: torch.tensor([[100.0, 0, 0], [200.0, 0, 0]])
    model._encode_text_stream = lambda text: [10, 11, 12, 13, 14, 31]
    return model


def _prefill(model, info, start=0, stop=6):
    return model._preprocess_prefill(
        torch.zeros(stop - start, dtype=torch.long),
        None,
        stop - start,
        torch.device('cpu'),
        dict(
            speaker_id='megan',
            text='Current sentence.',
            text_prefill_num=4,
            _omni_prompt_len=6,
            _omni_num_computed_tokens=start,
            **info,
        ),
    )


@pytest.mark.parametrize('chunks', [[(0, 6)], [(0, 3), (3, 6)]], ids=['single_chunk', 'split_chunk'])
def test_native_first_turn_matches_explicit_ordinary_prefix_and_offsets(chunks):
    model = _model()
    expected = _prefill(model, dict(prefill_text_tokens=[10, 11, 12, 13]))
    outputs = [_prefill(model, dict(native_first_turn=True), start, stop) for start, stop in chunks]
    actual = torch.cat([output[1] for output in outputs])
    torch.testing.assert_close(actual, expected[1], rtol=0, atol=0)
    assert actual[2:, 0].tolist() == [10.0, 11.0, 12.0, 13.0]
    assert actual[-1, 2] == 70  # Current phoneme BOS remains at delay three.
    for output in outputs:
        assert output[2]['decode_offset'] == expected[2]['decode_offset'] == 4
        assert output[2]['text_tokens'] == expected[2]['text_tokens'] == [10, 11, 12, 13, 14, 31]


@pytest.mark.parametrize('prefix', [[], None, [21, 22]], ids=['empty', 'none', 'short_explicit'])
def test_native_first_turn_preserves_an_explicit_legacy_prefix(prefix):
    model = _model()
    explicit = dict(prefill_text_tokens=prefix)
    expected = _prefill(model, explicit)
    actual = _prefill(model, dict(native_first_turn=True, **explicit))
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
    values = (prefix or []) + [0] * (4 - len(prefix or []))
    assert actual[1][2:, 0].tolist() == values


def test_legacy_request_without_native_first_turn_keeps_its_existing_prefix_policy():
    _, rows, update = _prefill(_model(), {})
    assert rows[2:, 0].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert update['decode_offset'] == 4
