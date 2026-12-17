# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from easymagpie_vllm_omni.config import EasyMagpieOmniArch
from easymagpie_vllm_omni.eos_head import EOSHead
from torch import nn


def test_head_uses_native_parameter_layout_and_numerical_formula():
    head = EOSHead(6, 3)
    hidden = torch.randn(2, 5, 6)
    expected = head.projection[2](nn.functional.silu(head.projection[0](head.norm(hidden)))).squeeze(-1)
    torch.testing.assert_close(head(hidden), expected, rtol=0, atol=0)
    assert set(head.state_dict()) == {
        'norm.weight',
        'norm.bias',
        'projection.0.weight',
        'projection.0.bias',
        'projection.2.weight',
        'projection.2.bias',
    }


@pytest.mark.parametrize('value', [0.0, 1.0, float('nan'), True])
def test_eos_threshold_validation(value):
    with pytest.raises(ValueError, match='threshold'):
        EasyMagpieOmniArch(eos_head_threshold=value).validate()


def test_head_stopping_cannot_be_enabled_without_trained_head():
    with pytest.raises(ValueError, match='requires use_eos_head'):
        EasyMagpieOmniArch(eos_head_use_for_stopping=True).validate()


def test_finalized_token_history_does_not_require_bundled_raw_encoders():
    arch = EasyMagpieOmniArch(
        acoustic_predictor_type='acoustic_codes_predictor',
        frame_stacking_factor=1,
        streaming_phonemes_delay=3,
        streaming_speech_delay=5,
        longform=True,
        use_multiturn_dataset=True,
        condition_on_user_speech=True,
        use_user_speaking_token=True,
        use_user_speaking_end_token=True,
        user_silence_codes=[[0] * 8 for _ in range(5)],
        codec_encoder_bundled=False,
    )
    arch.require_native_history_prefill()
    arch.user_silence_codes.pop()
    with pytest.raises(ValueError, match='five-frame'):
        arch.require_native_history_prefill()


def _loader_model(monkeypatch):
    from easymagpie_vllm_omni import easymagpie as module

    monkeypatch.setattr(
        module.NemotronHForCausalLM, 'hf_to_vllm_mapper', SimpleNamespace(apply=lambda weights: weights)
    )
    model = module.EasyMagpieTTSForConditionalGeneration.__new__(module.EasyMagpieTTSForConditionalGeneration)
    nn.Module.__init__(model)
    model.eos_head = EOSHead(6, 3)
    model.backbone = nn.Module()
    model.backbone.load_weights = lambda weights: set()
    model.code_predictor = nn.Identity()
    return model


def test_serving_loader_requires_every_trained_head_tensor(monkeypatch):
    model = _loader_model(monkeypatch)
    state = {'eos_head.' + name: value.clone() for name, value in model.eos_head.state_dict().items()}
    model.load_weights(state.items())
    missing = dict(state)
    missing.pop('eos_head.projection.2.bias')
    with pytest.raises(RuntimeError, match='Missing trained EOS-head tensors'):
        model.load_weights(missing.items())


def test_serving_loader_cannot_silently_ignore_a_disabled_head(monkeypatch):
    model = _loader_model(monkeypatch)
    model.eos_head = None
    with pytest.raises(RuntimeError, match='use_eos_head is disabled'):
        model.load_weights([('eos_head.norm.weight', torch.ones(6))])
