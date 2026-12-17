# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Historical targets and head-forced EOS must condition later acoustic banks."""
from types import SimpleNamespace

import pytest
import torch
from easymagpie_vllm_omni.acoustic_predictor import EasyMagpieAcousticCodesPredictor
from torch import nn


class Block(nn.Module):
    num_codes = 1

    def __init__(self, index):
        super().__init__()
        self.codebook_indices = (index,)
        self.inputs = []

    def forward(self, hidden, positions):
        self.inputs.append(hidden.clone())
        return hidden

    def compute_logits(self, hidden):
        result = hidden.new_full((len(hidden), 1, 4), -100.0)
        result[..., 1] = 100.0
        return result


def predictor():
    model = EasyMagpieAcousticCodesPredictor.__new__(EasyMagpieAcousticCodesPredictor)
    nn.Module.__init__(model)
    model.arch = SimpleNamespace(mask_token_id=5, audio_eos_id=4, codebook_size=3)
    model.blocks = nn.ModuleList([Block(0), Block(1)])
    model.audio_embedder = SimpleNamespace(embed_codebooks=lambda codes, indices: codes.float())
    model.num_codebooks = 2
    model.temperature = 0.7
    model._sample_top_k = 4
    model._gumbel_buf = torch.zeros(2, 2, 4)
    model._fused_sampling = False
    model.audio_eos_policy = 'any'
    return model


def test_teacher_forced_prefill_uses_each_historical_bank_without_sampling():
    model = predictor()
    codes = torch.tensor([[2, 1], [4, 4]])
    model.advance(torch.zeros(2, 1), positions=torch.arange(2), teacher_codes=codes)
    torch.testing.assert_close(model.blocks[1].inputs[0], codes[:, :1].float(), rtol=0, atol=0)
    assert len(model.blocks[0].inputs) == len(model.blocks[1].inputs) == 1


def test_head_forces_eos_before_conditioning_the_next_bank():
    model = predictor()
    codes = model.generate_codes(torch.zeros(2, 1), positions=torch.arange(2), force_eos=torch.tensor([True, False]))
    assert codes.tolist() == [[4, 4], [1, 1]]
    assert model.blocks[1].inputs[0].tolist() == [[4.0], [1.0]]


def test_mixed_prefill_and_decode_keeps_teacher_codes_out_of_generated_output():
    model = predictor()
    codes = model.generate_codes(
        torch.zeros(2, 1),
        positions=torch.arange(2),
        predict=torch.tensor([False, True]),
        teacher_codes=torch.tensor([[2, 1], [5, 5]]),
    )
    assert codes.tolist() == [[5, 5], [1, 1]]
    assert model.blocks[1].inputs[0].tolist() == [[2.0], [1.0]]


def test_default_prefill_still_uses_mask_for_every_bank():
    model = predictor()
    model.advance(torch.zeros(2, 1), positions=torch.arange(2))
    assert model.blocks[1].inputs[0].tolist() == [[5.0], [5.0]]


def test_head_cannot_force_a_non_audio_prefill_position():
    model = predictor()
    codes = model.generate_codes(
        torch.zeros(2, 1),
        positions=torch.arange(2),
        predict=torch.tensor([False, True]),
        force_eos=torch.tensor([True, True]),
    )
    assert codes.tolist() == [[5, 5], [4, 4]]


@pytest.mark.parametrize(
    'name,value', [('force_eos', torch.tensor([True])), ('teacher_codes', torch.tensor([[1, 1]]))]
)
def test_bad_conditioning_batch_shape_is_rejected(name, value):
    with pytest.raises(ValueError):
        predictor().generate_codes(torch.zeros(2, 1), positions=torch.arange(2), **{name: value})
