# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Strict majority EOS must redraw complete minority frames and their cache rows."""
from types import SimpleNamespace

import pytest
import torch
from easymagpie_vllm_omni.longform_acoustic_predictor import EasyMagpieLongformAcousticCodesPredictor
from torch import nn


@pytest.mark.parametrize(
    "native,policy,expected", [(False, "any", "regular"), (True, "any", "regular"), (False, "majority", "regular")]
)
def test_predictor_factory_preserves_regular_class_by_default(monkeypatch, native, policy, expected):
    from easymagpie_vllm_omni import acoustic_predictor as module

    monkeypatch.setattr(
        module.EasyMagpieOmniArch,
        "from_hf_config",
        lambda hf: SimpleNamespace(
            acoustic_predictor_type="acoustic_codes_predictor", native_v2_user_audio_prefill=native
        ),
    )
    monkeypatch.setattr(module, "EasyMagpieAcousticCodesPredictor", lambda **kw: "regular")
    from easymagpie_vllm_omni import longform_acoustic_predictor as longform_module

    monkeypatch.setattr(longform_module, "EasyMagpieLongformAcousticCodesPredictor", lambda **kw: "longform")
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(easymagpie_audio_eos_policy=policy))
    )
    assert module.create_acoustic_predictor(vllm_config=config) == expected


class _Block(nn.Module):
    num_codes = 1

    def __init__(self, index, eos):
        super().__init__()
        self.codebook_indices = (index,)
        self.eos = eos
        self.cache = {(0, 0): torch.full((2,), -3.0)}

    def forward(self, hidden, positions):
        hidden.add_(0.125)
        for row, position in enumerate(positions.tolist()):
            self.cache[row, position] = hidden[row].clone()
        return hidden

    def compute_logits(self, hidden):
        logits = torch.full((hidden.shape[0], 1, 4), -100.0)
        logits[:, :, 1] = -1.0 if self.eos else 100.0
        logits[:, :, 3] = 100.0 if self.eos else -100.0
        return logits


def _predictor(votes, policy="majority", books=4):
    model = EasyMagpieLongformAcousticCodesPredictor.__new__(EasyMagpieLongformAcousticCodesPredictor)
    nn.Module.__init__(model)
    model.arch = SimpleNamespace(codebook_size=3, audio_eos_id=4, mask_token_id=5)
    model.audio_eos_policy = policy
    model.eos_resample_count = 0
    model.num_codebooks = books
    model.temperature = 0.7
    model._sample_top_k = 4
    model._gumbel_buf = torch.zeros(1, books, 4)
    model.blocks = nn.ModuleList([_Block(i, i < votes) for i in range(books)])
    model.audio_embedder = SimpleNamespace(
        embed_codebooks=lambda codes, indices: codes.float().sum(-1, keepdim=True).expand(-1, 2)
    )
    return model


@pytest.mark.parametrize("votes", [0, 1, 2, 3, 4])
def test_strict_majority_normalizes_or_redraws_complete_frames(votes):
    torch.manual_seed(42)
    model = _predictor(votes)
    codes = model.generate_codes(torch.ones(1, 2), positions=torch.tensor([1]))
    assert codes.tolist() == [[4 if votes > 2 else 1] * 4]
    assert model.eos_resample_count == int(votes in (1, 2))


def test_redraw_cache_matches_direct_eos_free_pass_without_duplicate_positions():
    model = _predictor(2)
    direct = _predictor(2)
    model.generate_codes(torch.ones(1, 2), positions=torch.tensor([1]))
    direct._generate_codes_pass(torch.ones(1, 2), positions=torch.tensor([1]), eos_free=True)
    for actual, expected in zip(model.blocks, direct.blocks):
        assert set(actual.cache) == {(0, 0), (0, 1)}
        for position in actual.cache:
            torch.testing.assert_close(actual.cache[position], expected.cache[position], rtol=0, atol=0)


def test_default_any_policy_preserves_legacy_partial_eos_frame():
    model = _predictor(1, policy="any")
    assert model.generate_codes(torch.ones(1, 2), positions=torch.tensor([1])).tolist() == [[4, 1, 1, 1]]
    assert model.eos_resample_count == 0


@pytest.mark.parametrize("votes,stop", [(8, False), (9, True)])
def test_sixteen_codebooks_require_nine_eos_votes(votes, stop):
    model = _predictor(votes, books=16)
    assert model.generate_codes(torch.ones(1, 2), positions=torch.tensor([1])).tolist() == [[4 if stop else 1] * 16]
