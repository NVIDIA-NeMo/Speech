# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in prediction payloads belong to one physical forward batch."""
import pytest
import torch
from easymagpie_vllm_omni.easymagpie import EasyMagpieTTSForConditionalGeneration as Model
from torch import nn

pytestmark = pytest.mark.unit


def _model():
    model = Model.__new__(Model)
    nn.Module.__init__(model)
    model._generation_state_ever_requested = False
    model._generation_state_batch_requested = False
    model._generation_state_rows = torch.zeros(4, dtype=torch.bool)
    model._generation_phoneme_valid = torch.zeros(4, dtype=torch.bool)
    model._generation_head_triggered = torch.zeros(4, dtype=torch.bool)
    model._out_codes = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]])
    model._dec_audio_valid = torch.ones(4, dtype=torch.long)
    model._dec_phoneme_tokens = torch.tensor([[11], [12], [13], [14]])
    model.audio_eos_id = 16
    model.has_phoneme = True
    model._timestamp_observer = None
    model._single_stage_audio = False
    return model


def _payload(model, count):
    return model.make_omni_output(torch.zeros(count, 3)).multimodal_outputs


def test_opt_in_does_not_change_later_ordinary_output_or_allocate_phoneme_copy():
    model = _model()
    model._prepare_generation_state_rows(0, 1, True)
    model._generation_phoneme_valid[0] = True
    selected = _payload(model, 1)
    assert selected['generation_audio_valid'].tolist() == [True]
    assert selected['generation_phoneme_valid'].tolist() == [True]
    assert model._generation_state_ever_requested
    assert not model._generation_state_batch_requested

    model._prepare_generation_state_rows(0, 1, False)
    # The ordinary branch must not even touch the optional output tensors.
    model._dec_phoneme_tokens = None
    ordinary = _payload(model, 1)
    assert set(ordinary) == {'audio_codes', 'codes'}
    assert torch.equal(ordinary['audio_codes'], selected['audio_codes'])
    assert not model._generation_state_rows[0]


@pytest.mark.parametrize('opted_first', [True, False])
def test_mixed_batch_preserves_only_opted_validity_and_does_not_leak_to_next_batch(opted_first):
    model = _model()
    model._prepare_generation_state_rows(0, 1, opted_first)
    model._prepare_generation_state_rows(1, 1, not opted_first)
    model._generation_phoneme_valid[:2] = model._generation_state_rows[:2]
    selected = _payload(model, 2)
    assert selected['generation_audio_valid'].tolist() == [opted_first, not opted_first]
    assert selected['generation_phoneme_valid'].tolist() == [opted_first, not opted_first]
    assert not model._generation_state_batch_requested

    model._prepare_generation_state_rows(0, 2, False)
    assert not any(key.startswith('generation_') for key in _payload(model, 2))


def test_already_wrapped_output_also_clears_host_batch_gate():
    model = _model()
    model._prepare_generation_state_rows(0, 1, True)
    output = model.make_omni_output(torch.zeros(1, 3))
    model._prepare_generation_state_rows(0, 1, True)
    assert model.make_omni_output(output) is output
    assert not model._generation_state_batch_requested
