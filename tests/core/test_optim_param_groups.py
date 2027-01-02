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

import io
from typing import Dict, Union

import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from nemo.core.classes import ModelPT


class PrefixedAttributesModel(ModelPT):
    """An encoder next to an attribute whose name starts with `encoder`, as in the multitask AED models."""

    def __init__(self, cfg: DictConfig, trainer=None):
        super().__init__(cfg=cfg, trainer=trainer)
        self.encoder = torch.nn.Linear(4, 4)
        self.encoder_decoder_proj = torch.nn.Linear(4, 6)
        self.decoder = torch.nn.Linear(6, 6)

    def forward(self, x):
        return self.decoder(self.encoder_decoder_proj(self.encoder(x)))

    def setup_training_data(self, train_data_config: Union[DictConfig, Dict]):
        self._train_dl = None

    def setup_validation_data(self, val_data_config: Union[DictConfig, Dict]):
        self._validation_dl = None

    def setup_test_data(self, test_data_config: Union[DictConfig, Dict]):
        self._test_dl = None

    @classmethod
    def list_available_models(cls):
        return []


def _group_names(model, group):
    names = {id(param): name for name, param in model.named_parameters()}
    return [names[id(param)] for param in group['params']]


class TestModelPTOptimParamGroups:
    @pytest.mark.unit
    def test_attribute_group_does_not_claim_prefixed_siblings(self):
        cfg = OmegaConf.create({'optim': {'name': 'sgd', 'lr': 0.1}, 'optim_param_groups': {'encoder': {'lr': 0.01}}})
        model = PrefixedAttributesModel(cfg)
        model.setup_optimization()
        groups = model._optimizer.param_groups
        assert [(group['lr'], _group_names(model, group)) for group in groups] == [
            (0.1, ['encoder_decoder_proj.weight', 'encoder_decoder_proj.bias', 'decoder.weight', 'decoder.bias']),
            (0.01, ['encoder.weight', 'encoder.bias']),
        ]

    @pytest.mark.unit
    def test_every_parameter_is_optimized_once(self):
        cfg = OmegaConf.create(
            {
                'optim': {'name': 'sgd', 'lr': 0.1},
                'optim_param_groups': {'encoder': {'lr': 0.01}, 'encoder_decoder_proj': {'lr': 0.02}},
            }
        )
        model = PrefixedAttributesModel(cfg)
        model.setup_optimization()
        optimized = [id(param) for group in model._optimizer.param_groups for param in group['params']]
        assert sorted(optimized) == sorted(id(param) for param in model.parameters())
        assert [group['lr'] for group in model._optimizer.param_groups] == [0.1, 0.01, 0.02]

    @pytest.mark.unit
    @pytest.mark.parametrize(
        'groups, affected',
        [
            ({'encoder': {'lr': 0.01}}, True),
            ({'encoder': {'lr': 0.01}, 'encoder_decoder_proj': {'lr': 0.02}}, False),
            ({'decoder': {'lr': 0.03}}, False),
        ],
        ids=['prefixed-sibling-unassigned', 'all-prefixed-siblings-assigned', 'no-prefix-overlap'],
    )
    def test_optimizer_state_from_previous_prefix_grouping(self, groups, affected):
        cfg = OmegaConf.create({'optim': {'name': 'adamw', 'lr': 0.1}, 'optim_param_groups': groups})
        previous = PrefixedAttributesModel(cfg)

        # Reproduce the grouping of earlier versions, which excluded default-group parameters by name prefix.
        previous_groups = []
        other_params = []
        for name, param in previous.named_parameters():
            if not any(name.startswith(group) for group in groups):
                other_params.append(param)
        if other_params:
            previous_groups.append({'params': other_params})
        for group, group_cfg in groups.items():
            previous_groups.append({'params': list(getattr(previous, group).parameters()), **group_cfg})
        previous_optimizer = torch.optim.AdamW(previous_groups, lr=0.1)
        for param in previous.parameters():
            param.grad = torch.ones_like(param)
        previous_optimizer.step()

        buffer = io.BytesIO()
        torch.save({'state_dict': previous.state_dict(), 'optimizer': previous_optimizer.state_dict()}, buffer)
        buffer.seek(0)
        checkpoint = torch.load(buffer, weights_only=True)

        restored = PrefixedAttributesModel(cfg)
        restored.load_state_dict(checkpoint['state_dict'])
        restored.setup_optimization()
        if affected:
            with pytest.raises(ValueError, match="parameter group that doesn't match the size of optimizer's group"):
                restored._optimizer.load_state_dict(checkpoint['optimizer'])

            # Restarting from the model weights keeps the weights and uses a fresh optimizer with every parameter.
            for name, param in restored.named_parameters():
                torch.testing.assert_close(param, previous.state_dict()[name])
            assert not restored._optimizer.state
            optimized = [id(param) for group in restored._optimizer.param_groups for param in group['params']]
            assert sorted(optimized) == sorted(id(param) for param in restored.parameters())
        else:
            restored._optimizer.load_state_dict(checkpoint['optimizer'])
            assert [len(group['params']) for group in restored._optimizer.param_groups] == [
                len(group['params']) for group in previous_optimizer.param_groups
            ]
            assert [group['lr'] for group in restored._optimizer.param_groups] == [0.1] + [
                group_cfg['lr'] for group_cfg in groups.values()
            ]
            assert len(restored._optimizer.state) == len(list(restored.parameters()))
            previous_params = dict(previous.named_parameters())
            for name, param in restored.named_parameters():
                for key in ('exp_avg', 'exp_avg_sq', 'step'):
                    torch.testing.assert_close(
                        restored._optimizer.state[param][key], previous_optimizer.state[previous_params[name]][key]
                    )
