# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Readout metadata must describe the inputs consumed by the current backbone query."""
from types import SimpleNamespace

import pytest
import torch
from easymagpie_vllm_omni.easymagpie import EasyMagpieTTSForConditionalGeneration as Model
from torch import nn

pytestmark = pytest.mark.unit


def _model(dtype=torch.float32, stacking=2):
    model = Model.__new__(Model)
    nn.Module.__init__(model)
    model.arch = SimpleNamespace(
        phoneme_stacking_factor=stacking,
        audio_bos_id=19,
        use_user_speaking_end_token=False,
        use_multiturn_dataset=True,
        longform=False,
    )
    model.hf_config = SimpleNamespace(use_multiturn_dataset=True)
    model.embedding_dim = 4
    model.num_codebooks = 2
    model.speech_delay = 3
    model.phonemes_delay = 1
    model.has_phoneme = True
    model.phoneme_bos_id = 6
    model.phoneme_eos_id = 7
    model.phoneme_unk_id = 8
    model._timestamp_phoneme_pad_id = 0
    model.text_embedding = nn.Embedding(16, 4, dtype=dtype)
    with torch.no_grad():
        model.text_embedding.weight.copy_(torch.arange(64).reshape(16, 4).to(dtype))
    model.context_tokenizations = []

    def encode(context, device):
        model.context_tokenizations.append(context)
        return torch.tensor({'[EN]': [2, 3], '[PT]': [4], '[EMPTY]': []}[context], device=device, dtype=torch.long)

    model._encode_context_text = encode
    model._combined_embeddings = torch.zeros(8, 4, dtype=dtype)
    model._dec_text_tokens = torch.zeros(8, dtype=torch.long)
    model._dec_text_mask = torch.zeros(8, dtype=torch.long)
    model._dec_audio_codes = torch.zeros(8, 2, dtype=torch.long)
    model._dec_audio_valid = torch.zeros(8, dtype=torch.long)
    model._dec_phoneme_tokens = torch.zeros(8, stacking, dtype=torch.long)
    model._dec_phoneme_valid = torch.zeros(8, dtype=torch.long)
    model._prepared_decode_updates = {}
    model._cfg_query_info = {}
    model._timestamp_observer = SimpleNamespace(readout=SimpleNamespace(use_context_conditioning=True))
    return model


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('context,ids', [('[EN]', [2, 3]), ('[PT]', [4]), ('[EMPTY]', []), ('', [2, 3])])
def test_readout_context_uses_only_context_text_in_float32(dtype, context, ids):
    model = _model(dtype)
    info = dict(_omni_num_computed_tokens=0, _omni_is_prefill=True, context_text=context)
    actual = model._timestamp_readout_inputs(info, 0, {})['text_context']
    expected = model.text_embedding.weight[ids].detach().float().mean(0) if ids else torch.zeros(4)
    assert actual.shape == (1, 4) and actual.dtype == torch.float32
    assert not actual.requires_grad
    torch.testing.assert_close(actual[0], expected)
    assert model.context_tokenizations == [context or '[EN]']


def test_decode_does_not_retokenize_or_replace_the_initial_context():
    model = _model()
    initial = model._timestamp_readout_inputs(
        dict(_omni_num_computed_tokens=0, _omni_is_prefill=True, context_text='[PT]'), 0, {}
    )
    later = model._timestamp_readout_inputs(dict(_omni_num_computed_tokens=17, _omni_is_prefill=False), 0, {})
    assert initial['text_context'].shape == (1, 4)
    assert later.get('text_context') is None
    assert model.context_tokenizations == ['[PT]']


def test_unconditioned_readout_does_not_embed_context_text():
    model = _model()
    model._timestamp_observer.readout.use_context_conditioning = False
    values = model._timestamp_readout_inputs(dict(_omni_num_computed_tokens=0, _omni_is_prefill=True), 0, {})
    assert values.get('text_context') is None
    assert model.context_tokenizations == []


@pytest.mark.parametrize(
    'tokens,valid,expected',
    [
        ([4, 5], 1, (17,)),
        ([8, 8], 1, (17,)),
        ([4, 7], 1, (17,)),
        ([6, 6], 1, ()),
        ([7, 7], 1, ()),
        ([0, 0], 1, ()),
        ([0, 4], 1, ()),
        ([4, 5], 0, ()),
    ],
)
def test_readout_phoneme_positions_follow_consumed_content_and_multiturn_padding(tokens, valid, expected):
    model = _model()
    model._dec_phoneme_tokens[3] = torch.tensor(tokens)
    model._dec_phoneme_valid[3] = valid
    values = model._timestamp_readout_inputs(dict(_omni_num_computed_tokens=17, _omni_is_prefill=False), 3, {})
    assert values['phoneme_positions'] == expected


def test_singleturn_stacked_content_is_not_dropped_by_the_multiturn_first_pad_rule():
    model = _model()
    model.arch.use_multiturn_dataset = False
    model._dec_phoneme_tokens[0] = torch.tensor([0, 4])
    model._dec_phoneme_valid[0] = 1
    values = model._timestamp_readout_inputs(dict(_omni_num_computed_tokens=17, _omni_is_prefill=False), 0, {})
    assert values['phoneme_positions'] == (17,)


def test_prefill_passes_the_native_content_start_without_inventing_phoneme_history():
    model = _model()
    model._dec_phoneme_tokens.fill_(4)
    model._dec_phoneme_valid.fill_(1)
    info = dict(_omni_num_computed_tokens=0, _omni_is_prefill=True)
    values = model._timestamp_readout_inputs(info, 3, {'_timestamp_text_start_position': 9})
    assert values['text_start_position'] == 9
    assert values['phoneme_positions'] == ()


class _Observer:
    def __init__(self, model, readout=True):
        self.model = model
        self.readout = SimpleNamespace(use_context_conditioning=True) if readout else None
        self.calls = []

    def register_query(self, ids, info, update, start, **features):
        self.calls.append(
            dict(
                info=dict(info),
                update=dict(update),
                start=start,
                features=features,
                consumed=self.model._dec_phoneme_tokens[start].clone(),
                valid=int(self.model._dec_phoneme_valid[start]),
            )
        )


def _decode_info(**overrides):
    return dict(
        request_id='conditional',
        return_timestamps=True,
        _omni_is_prefill=False,
        _omni_num_computed_tokens=17,
        _omni_prompt_len=12,
        decode_offset=4,
        text_tokens=[9, 10, 11, 12, 13, 14],
        last_phoneme_token=torch.tensor([4, 5]),
        last_audio_codes=torch.tensor([2, 3]),
        **overrides,
    )


@pytest.mark.parametrize('user_audio,prompt_len,expected_start', [(False, 5, 3), (True, 7, 4)])
def test_initial_prefill_reports_the_real_target_text_boundary(user_audio, prompt_len, expected_start):
    model = _model()
    model._timestamp_observer = _Observer(model)
    model._maybe_set_code_sampling_params = lambda info: None
    model._build_prefill_embeds = lambda *args, **kwargs: torch.full((3, 4), 1000.0)
    model._build_text_prefill_embeds = lambda *args, **kwargs: torch.zeros(2, 4)
    model._is_user_audio_prefill_chunk = lambda **kwargs: user_audio
    model._build_user_audio_prefill_chunk = lambda **kwargs: torch.zeros(kwargs['span_len'], 4)
    info = dict(
        request_id='prefill',
        return_timestamps=True,
        speaker_id='eng',
        context_text='[PT]',
        _omni_num_computed_tokens=0,
        _omni_is_prefill=True,
        _omni_prompt_len=prompt_len,
        text_prefill_num=2,
        prefill_text_tokens=[9, 10],
        text_tokens=[9, 10, 11],
    )
    model.preprocess(torch.zeros(prompt_len, dtype=torch.long), None, **info)
    (call,) = model._timestamp_observer.calls
    assert call['features']['text_start_position'] == expected_start
    torch.testing.assert_close(call['features']['text_context'], model.text_embedding.weight[[4]].detach().float())
    assert call['features']['phoneme_positions'] == ()


@pytest.mark.parametrize('role', ['cond', 'uncond'])
def test_preprocess_registers_actual_conditional_inputs_before_prediction(role):
    model = _model()
    model._timestamp_observer = _Observer(model)
    info = _decode_info(cfg_role=role, cfg_pair_id='pair', cfg_scale=2.5)
    backing = torch.zeros(8, dtype=torch.long)
    model.preprocess(backing[3:4], None, **info)
    (call,) = model._timestamp_observer.calls
    assert call['start'] == 3
    torch.testing.assert_close(call['consumed'], torch.tensor([4, 5]))
    assert call['valid'] == (role == 'cond')
    assert model._cfg_query_info[3] == ('pair', role, 2.5)
    if role == 'cond':
        assert call['features']['phoneme_positions'] == (17,)
    else:
        assert not call['features']
    model._dec_phoneme_tokens[3].fill_(8)
    torch.testing.assert_close(call['consumed'], torch.tensor([4, 5]))


@pytest.mark.parametrize('nested', [False, True])
def test_resumed_prompt_is_observed_as_the_next_decode_frame(nested):
    model = _model()
    model._timestamp_observer = _Observer(model)
    info = _decode_info()
    info.update(_omni_is_prefill=True, streaming_initial_prompt_len=12)
    kwargs = {'additional_information': info} if nested else info
    model.preprocess(torch.zeros(1, dtype=torch.long), None, **kwargs)
    (call,) = model._timestamp_observer.calls
    assert call['info']['_omni_is_prefill'] is False
    assert call['features']['phoneme_positions'] == (17,)
    assert info['_omni_is_prefill'] is True


def test_disabled_or_legacy_readout_preserves_decode_outputs_and_buffers():
    ordinary, legacy = _model(), _model()
    ordinary._timestamp_observer = None
    legacy._timestamp_observer = _Observer(legacy, readout=False)
    info = _decode_info()
    info['return_timestamps'] = False
    expected = ordinary.preprocess(torch.zeros(1, dtype=torch.long), None, **info)
    actual = legacy.preprocess(torch.zeros(1, dtype=torch.long), None, **info)
    for before, after in zip(expected[:2], actual[:2]):
        torch.testing.assert_close(before, after, atol=0, rtol=0)
    assert expected[2] == actual[2]
    for name in (
        '_dec_text_tokens',
        '_dec_text_mask',
        '_dec_audio_codes',
        '_dec_audio_valid',
        '_dec_phoneme_tokens',
        '_dec_phoneme_valid',
    ):
        torch.testing.assert_close(getattr(ordinary, name), getattr(legacy, name), atol=0, rtol=0)
    assert not ordinary.context_tokenizations and not legacy.context_tokenizations
    assert legacy._timestamp_observer.calls[0]['features'] == {}
