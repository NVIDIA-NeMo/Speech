# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from nemo.collections.tts.models.nemotron_tts.v2.base import NemotronTTSBase
from nemo.core.optim.muon import Muon

pytestmark = pytest.mark.unit


class OptimizerModel(nn.Module):
    setup_optimizer_param_groups = NemotronTTSBase.setup_optimizer_param_groups

    def __init__(self, optim=None, patterns=None):
        super().__init__()
        self.cfg = OmegaConf.create({})
        if optim is not None:
            self.cfg.optim = optim
        if patterns is not None:
            self.cfg.muon_exclude_patterns = patterns
        self.embedding = nn.Embedding(8, 4)
        self.hidden = nn.Linear(4, 4)
        self.norm = nn.LayerNorm(4)
        self.head = nn.Linear(4, 8)
        self.wide = nn.Parameter(torch.zeros(8192, 1))
        self.frozen_head = nn.Linear(4, 8).requires_grad_(False)
        self.codec = nn.Linear(4, 4).requires_grad_(False)

    def _get_state_dict_keys_to_exclude(self):
        return ['codec']


@pytest.mark.parametrize('optimizer_cls', [torch.optim.Adam, torch.optim.AdamW])
@pytest.mark.parametrize('selector', ['name', '_target_'])
def test_adam_preserves_groups_updates_and_optimizer_checkpoint(optimizer_cls, selector):
    value = optimizer_cls.__name__.lower() if selector == 'name' else f'torch.optim.{optimizer_cls.__name__}'
    model = OptimizerModel({selector: value}, ['*'])
    expected = [p for name, p in model.named_parameters() if not name.startswith('codec.')]
    model.setup_optimizer_param_groups()
    groups = model._optimizer_param_groups

    assert len(groups) == 1 and set(groups[0]) == {'params'}
    assert [id(p) for p in groups[0]['params']] == [id(p) for p in expected]
    baseline_params = [nn.Parameter(p.detach().clone(), requires_grad=p.requires_grad) for p in expected]
    baseline = optimizer_cls(baseline_params, lr=1e-3)
    optimizer = optimizer_cls(groups, lr=1e-3)
    for p, baseline_p in zip(expected, baseline_params):
        if p.requires_grad:
            p.grad = torch.ones_like(p)
            baseline_p.grad = torch.ones_like(baseline_p)
    baseline.step()
    optimizer.step()
    for p, baseline_p in zip(expected, baseline_params):
        torch.testing.assert_close(p, baseline_p, rtol=0, atol=0)
    optimizer.load_state_dict(baseline.state_dict())


def test_missing_optimizer_config_preserves_single_group():
    model = OptimizerModel()
    model.setup_optimizer_param_groups()
    assert len(model._optimizer_param_groups) == 1
    assert set(model._optimizer_param_groups[0]) == {'params'}


@pytest.mark.parametrize('optim', [{'name': 'muon'}, {'_target_': 'nemo.core.optim.muon.Muon', 'name': 'adam'}])
def test_muon_exclusions_route_updates_and_cover_trainable_parameters(optim):
    model = OptimizerModel(optim, ['head.*'])
    model.setup_optimizer_param_groups()
    groups = model._optimizer_param_groups
    optimizer = Muon(groups, lr=0.01)
    grouped = [p for group in groups for p in group['params']]
    expected = [p for p in model.parameters() if p.requires_grad]
    assert len(grouped) == len({id(p) for p in grouped})
    assert {id(p) for p in grouped} == {id(p) for p in expected}
    for p in grouped:
        p.grad = torch.ones_like(p)
    optimizer.step()

    assert 'momentum_buffer' in optimizer.state[model.hidden.weight]
    for p in (
        model.embedding.weight,
        model.head.weight,
        model.head.bias,
        model.norm.weight,
        model.hidden.bias,
        model.wide,
    ):
        assert 'exp_avg' in optimizer.state[p]


def test_muon_patterns_can_exclude_an_entire_component():
    model = OptimizerModel({'name': 'muon'}, ['hidden.*'])
    model.setup_optimizer_param_groups()
    fallback_ids = {
        id(p) for group in model._optimizer_param_groups if group.get('use_muon') is False for p in group['params']
    }
    assert {id(p) for p in model.hidden.parameters()} <= fallback_ids
    assert id(model.head.weight) not in fallback_ids


def test_muon_excludes_tied_embedding_parameters():
    model = OptimizerModel({'name': 'muon'})
    model.head.weight = model.embedding.weight
    model.setup_optimizer_param_groups()
    fallback = next(group for group in model._optimizer_param_groups if group.get('use_muon') is False)
    assert id(model.head.weight) in {id(p) for p in fallback['params']}


@pytest.mark.parametrize('patterns', ['head.*', [123]])
def test_muon_rejects_invalid_exclusion_patterns(patterns):
    model = OptimizerModel({'name': 'muon'}, patterns)
    with pytest.raises(ValueError, match='muon_exclude_patterns'):
        model.setup_optimizer_param_groups()


@pytest.mark.parametrize('optimizer_cls', [torch.optim.AdamW, Muon])
def test_v2_model_instantiates_configured_optimizer(optimizer_cls):
    from tests.collections.tts.models.test_nemotron_tts_v2 import _make_model

    optim = {'name': 'muon', 'lr': 0.001} if optimizer_cls is Muon else {'_target_': 'torch.optim.AdamW', 'lr': 0.001}
    model = _make_model(
        False,
        {
            'optim': optim,
            'muon_exclude_patterns': ['acoustic_codes_predictor.blocks.*.codebook_projection.*'],
        },
    )
    model.setup_optimization()
    assert isinstance(model._optimizer, optimizer_cls)
    groups = model._optimizer.param_groups
    head = model.acoustic_codes_predictor.blocks[0].codebook_projection.weight
    if optimizer_cls is Muon:
        fallback_ids = {id(p) for group in groups if group['use_muon'] is False for p in group['params']}
        assert id(head) in fallback_ids
        assert all(p.requires_grad for group in groups for p in group['params'])
    else:
        assert len(groups) == 1 and 'use_muon' not in groups[0]
