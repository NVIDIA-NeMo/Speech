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

import copy
import pickle
from typing import Dict, List, Union
from unittest import mock

import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from nemo.core import config
from nemo.core.classes import ModelPT
from nemo.core.optim.muon import Muon, _newton_schulz, zeropower_via_newtonschulz5
from nemo.core.optim.param_axes import apply_param_axes, check_param_axes, set_param_axes

DIM = 12
VOCAB = 40
LINEAR_AXES = (('output', None), ('input', None))
FUSED_AXES = (('output', (DIM, DIM, DIM)), ('input', None))


class FusedProjection(torch.nn.Module):
    """Query, key and value projections stored as one ``(3 * dim, dim)`` weight."""

    def __init__(self, dim: int = DIM):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(3 * dim, dim))
        set_param_axes(self, 'weight', [('output', (dim, dim, dim)), ('input', None)])

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight)


class Network(torch.nn.Module):
    """One parameter of each kind the declarations tell apart."""

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(VOCAB, DIM)
        self.conv = torch.nn.Conv1d(DIM, DIM, kernel_size=3, padding=1)
        self.attention = FusedProjection()
        self.hidden = torch.nn.Linear(DIM, 4 * DIM)
        self.norm = torch.nn.LayerNorm(4 * DIM)
        self.output = torch.nn.Linear(4 * DIM, VOCAB)

    def forward(self, x):
        x = self.conv(self.embedding(x).transpose(1, 2)).transpose(1, 2)
        x = self.attention(x)[..., :DIM]
        return self.output(self.norm(self.hidden(x)))


def _names(network: torch.nn.Module, group: Dict) -> List[str]:
    names = {id(param): name for name, param in network.named_parameters()}
    return [names[id(param)] for param in group['params']]


def _set_gradients(params: List[torch.Tensor], seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    for param in params:
        param.grad = torch.randn(param.shape, generator=generator).to(param.device, param.dtype)


def _updates(optimizer: Muon) -> Dict[int, str]:
    return {id(param): 'muon' if 'momentum_buffer' in state else 'adamw' for param, state in optimizer.state.items()}


def _free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def _sharded_worker(rank: int, world_size: int, port: int) -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    dist.init_process_group('gloo', init_method=f'tcp://127.0.0.1:{port}', rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh('cpu', (world_size,))
        generator = torch.Generator().manual_seed(0)
        full = torch.randn(3 * DIM, DIM, generator=generator)
        grad = torch.randn(3 * DIM, DIM, generator=generator)
        for foreach in (True, False):
            sharded = torch.nn.Parameter(distribute_tensor(full.clone(), mesh, [Shard(0)]))
            plain = torch.nn.Parameter(full.clone())
            with pytest.raises(ValueError, match='does not support sharded DTensor parameters'):
                Muon([{'params': [sharded], 'param_axes': FUSED_AXES}], split_blocks=True, foreach=foreach)
            optimizer = Muon([{'params': [plain], 'param_axes': FUSED_AXES}], split_blocks=True, foreach=foreach)
            with pytest.raises(ValueError, match='does not support sharded DTensor parameters'):
                optimizer.add_param_group({'params': [sharded], 'param_axes': FUSED_AXES})
            assert len(optimizer.param_groups) == 1
            # without split_blocks the declared axes select a sharded parameter by role, as one whole matrix
            options = dict(select_by_role=True, foreach=foreach, lr=0.05)
            optimizers = [
                Muon([{'params': [param], 'param_axes': FUSED_AXES}], **options) for param in (sharded, plain)
            ]
            sharded.grad = distribute_tensor(grad.clone(), mesh, [Shard(0)])
            plain.grad = grad.clone()
            for optimizer in optimizers:
                optimizer.step()
            assert torch.allclose(sharded.detach().full_tensor(), plain.detach(), atol=1e-6)
            assert not torch.equal(plain.detach(), full)
            # sharded parameters without blocks step as whole matrices in a split_blocks group,
            # also with the orthogonalization shared across the ranks
            for distribute in (False, True):
                shards = [torch.nn.Parameter(distribute_tensor(full.clone(), mesh, [Shard(0)])) for _ in range(2)]
                plains = [torch.nn.Parameter(full.clone()) for _ in range(2)]
                fused = torch.nn.Parameter(full.clone())
                split = Muon(
                    [{'params': shards, 'param_axes': LINEAR_AXES}, {'params': [fused], 'param_axes': FUSED_AXES}],
                    split_blocks=True,
                    distribute_orthogonalization=distribute,
                    foreach=foreach,
                    lr=0.05,
                )
                whole = Muon(plains, foreach=foreach, lr=0.05)
                for param in shards:
                    param.grad = distribute_tensor(grad.clone(), mesh, [Shard(0)])
                for param in plains + [fused]:
                    param.grad = grad.clone()
                with mock.patch(
                    'nemo.core.optim.muon.zeropower_via_newtonschulz5', wraps=zeropower_via_newtonschulz5
                ) as newton_schulz:
                    split.step()
                if foreach:
                    # with the orthogonalization shared, each rank takes one of the two matrices, else both
                    calls = [call.args[0] for call in newton_schulz.call_args_list]
                    batches = [update.size(0) for update in calls if update.shape[-2:] == (3 * DIM, DIM)]
                    assert batches == [1 if distribute else 2]
                whole.step()
                for shard, plain in zip(shards, plains):
                    assert torch.allclose(shard.detach().full_tensor(), plain.detach(), atol=1e-6)
                assert not torch.equal(plains[0].detach(), full)
    finally:
        dist.destroy_process_group()


class TestParamAxes:
    @pytest.mark.unit
    def test_check_returns_nested_tuples(self):
        assert check_param_axes((3 * DIM, DIM), [['output', [DIM, DIM, DIM]], ['input', None]]) == FUSED_AXES
        assert check_param_axes((), []) == ()

    @pytest.mark.unit
    @pytest.mark.parametrize(
        'axes, message',
        [
            ([('output', None)], '1 axes are declared'),
            ([('output', None), ('hidden', None)], 'Unknown axis role'),
            ([('output', (DIM, DIM)), ('input', None)], 'do not sum'),
            ([('output', (True, 3 * DIM - 1)), ('input', None)], 'positive integers'),
            ([('output', (3 * DIM, 0)), ('input', None)], 'positive integers'),
            ([('output', (1.5 * DIM, 1.5 * DIM)), ('input', None)], 'positive integers'),
            ([('output', 3), ('input', None)], 'sequence of part sizes'),
            (['output', 'input'], 'pair'),
            ('output', 'per axis'),
        ],
    )
    def test_check_rejects(self, axes, message):
        with pytest.raises(ValueError, match=message):
            check_param_axes((3 * DIM, DIM), axes)

    @pytest.mark.unit
    def test_set_needs_a_parameter_of_the_module(self):
        with pytest.raises(ValueError, match="no parameter 'weights'"):
            set_param_axes(torch.nn.Linear(2, 3), 'weights', LINEAR_AXES)

    @pytest.mark.unit
    def test_declaration_survives_module_copies(self):
        module = FusedProjection()
        overwrite = torch.__future__.get_overwrite_module_params_on_conversion()
        torch.__future__.set_overwrite_module_params_on_conversion(True)
        try:
            converted = copy.deepcopy(module).to(torch.float64)
        finally:
            torch.__future__.set_overwrite_module_params_on_conversion(overwrite)
        for copied in (copy.deepcopy(module), pickle.loads(pickle.dumps(module)), converted):
            (group,) = apply_param_axes(copied, copied.parameters())
            assert group['param_axes'] == FUSED_AXES
            assert group['params'][0] is copied.weight

    @pytest.mark.unit
    def test_declared_and_default_axes_split_the_groups(self):
        network = Network()
        groups = apply_param_axes(network, [{'params': list(network.parameters()), 'lr': 0.5}])
        assert [(group.get('param_axes'), _names(network, group)) for group in groups] == [
            ((('vocab', None), ('output', None)), ['embedding.weight']),
            ((('output', None), ('input', None), ('kernel', None)), ['conv.weight']),
            (None, ['conv.bias', 'hidden.bias', 'norm.weight', 'norm.bias', 'output.bias']),
            (FUSED_AXES, ['attention.weight']),
            (LINEAR_AXES, ['hidden.weight', 'output.weight']),
        ]
        assert all(group['lr'] == 0.5 for group in groups)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        'module',
        [
            torch.nn.ConvTranspose1d(4, 6, kernel_size=3),
            torch.nn.Conv1d(4, 4, kernel_size=3, groups=4),
            torch.nn.Conv2d(4, 6, kernel_size=3, groups=2),
            torch.nn.LSTM(4, 6),
        ],
    )
    def test_layers_without_default_axes(self, module):
        groups = apply_param_axes(module, module.parameters())
        assert len(groups) == 1 and 'param_axes' not in groups[0]

    @pytest.mark.unit
    @pytest.mark.parametrize('layer, kernel_axes', [(torch.nn.Conv2d, 2), (torch.nn.Conv3d, 3)])
    def test_convolution_kernel_axes(self, layer, kernel_axes):
        module = layer(4, 6, kernel_size=3)
        groups = apply_param_axes(module, [module.weight])
        assert groups[0]['param_axes'] == (('output', None), ('input', None)) + (('kernel', None),) * kernel_axes

    @pytest.mark.unit
    def test_declaration_overrides_the_default(self):
        network = Network()
        output_axes = (('vocab', None), ('input', None))
        set_param_axes(network.output, 'weight', output_axes)
        groups = apply_param_axes(network, [network.hidden.weight, network.output.weight])
        assert [group['param_axes'] for group in groups] == [LINEAR_AXES, output_axes]

    @pytest.mark.unit
    def test_tied_parameter_has_no_default_but_takes_a_declaration(self):
        network = Network()
        network.output = torch.nn.Linear(DIM, VOCAB)
        network.output.weight = network.embedding.weight
        assert 'param_axes' not in apply_param_axes(network, [network.embedding.weight])[0]

        tied_axes = (('vocab', None), ('input', None))
        set_param_axes(network.output, 'weight', tied_axes)
        assert apply_param_axes(network, [network.embedding.weight])[0]['param_axes'] == tied_axes

        set_param_axes(network.embedding, 'weight', (('vocab', None), ('output', None)))
        with pytest.raises(ValueError, match='different axes'):
            apply_param_axes(network, [network.embedding.weight])

    @pytest.mark.unit
    def test_group_with_axes_is_kept(self):
        network = Network()
        group = {'params': [network.output.weight], 'param_axes': [['vocab', None], ['input', None]]}
        assert apply_param_axes(network, [group]) == [group]

    @pytest.mark.unit
    def test_stale_declaration_raises(self):
        module = FusedProjection()
        module.weight = torch.nn.Parameter(torch.randn(3 * DIM + 3, DIM + 1))
        with pytest.raises(ValueError, match="Parameter 'weight'.*do not sum"):
            apply_param_axes(module, module.parameters())
        del module.weight
        with pytest.raises(ValueError, match='not a parameter of its module'):
            apply_param_axes(module, [])


class TestMuonParamAxes:
    OPTIONS = dict(lr=0.05, weight_decay=0.1)

    def _fused_and_separate(
        self, rows: List[int], columns: List[int], dtype=torch.float32, device='cpu', steps: int = 3, **options
    ):
        """Steps a fused matrix with ``split_blocks`` and the same blocks as separate parameters."""
        torch.manual_seed(0)
        fused = torch.nn.Parameter(torch.randn(sum(rows), sum(columns)).to(device, dtype))
        axes = (('output', tuple(rows)), ('input', tuple(columns)))
        row_blocks = [block.split(columns, dim=1) for block in fused.detach().split(rows, dim=0)]
        separate = [torch.nn.Parameter(block.clone()) for row in row_blocks for block in row]
        options = {**self.OPTIONS, **options}
        fused_optimizer = Muon([{'params': [fused], 'param_axes': axes}], split_blocks=True, **options)
        separate_optimizer = Muon(separate, **options)
        for step in range(steps):
            _set_gradients([fused], seed=step)
            grad_blocks = [block.split(columns, dim=1) for block in fused.grad.split(rows, dim=0)]
            for param, grad in zip(separate, [block for row in grad_blocks for block in row]):
                param.grad = grad.clone()
            fused_optimizer.step()
            separate_optimizer.step()
        expected = torch.cat(
            [torch.cat(separate[i * len(columns) : (i + 1) * len(columns)], dim=1) for i in range(len(rows))], dim=0
        )
        return fused, expected

    @pytest.mark.unit
    @pytest.mark.parametrize(
        'options',
        [
            {},
            {'nesterov': False},
            {'scale_mode': 'fan_out'},
            {'weight_decay': 0.0},
            {'foreach': False},
            {'foreach': False, 'nesterov': False},
            {'lr': torch.tensor(0.05)},
            {'lr': torch.tensor(0.05), 'foreach': False},
        ],
    )
    def test_split_blocks_equals_separate_parameters(self, options):
        fused, expected = self._fused_and_separate([DIM, DIM, DIM], [DIM], **options)
        assert torch.equal(fused, expected)

    @pytest.mark.unit
    @pytest.mark.parametrize('foreach', [True, False])
    @pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
    def test_split_blocks_over_both_axes(self, dtype, foreach):
        fused, expected = self._fused_and_separate([DIM, 2 * DIM], [5, DIM], dtype=dtype, foreach=foreach)
        assert torch.equal(fused, expected)

    @pytest.mark.unit
    def test_split_blocks_in_bounded_batches(self):
        """Batches of two blocks cut through the three blocks of the parameter."""
        with (
            mock.patch('nemo.core.optim.muon.BATCH_ELEMENTS', 2 * DIM * DIM),
            mock.patch('nemo.core.optim.muon._newton_schulz', wraps=_newton_schulz) as newton_schulz,
        ):
            fused, expected = self._fused_and_separate([DIM, DIM, DIM], [DIM])
        # three steps, each of the fused and then of the separate parameters
        assert [call.args[0].size(0) for call in newton_schulz.call_args_list] == [2, 1] * 6
        assert torch.equal(fused, expected)

    @pytest.mark.unit
    def test_split_blocks_foreach_matches_the_loop(self):
        """Both step forms update the blocks; they differ by the bfloat16 rounding of the batched iteration only."""
        results = []
        for foreach in (True, False):
            fused, _ = self._fused_and_separate([DIM, DIM, DIM], [DIM], foreach=foreach)
            results.append(fused)
        assert torch.allclose(results[0], results[1], atol=2e-2)

    @pytest.mark.unit
    @pytest.mark.run_only_on('GPU')
    @pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
    def test_split_blocks_equals_separate_parameters_on_cuda(self, dtype):
        fused, expected = self._fused_and_separate([64, 64, 64], [64], dtype=dtype, device='cuda')
        assert torch.equal(fused, expected)

    @pytest.mark.unit
    def test_blocks_are_coupled_without_split_blocks(self):
        """The default ignores the declared blocks: the whole matrix is one orthogonalization."""
        module = FusedProjection()
        plain = copy.deepcopy(module)
        declared = Muon(apply_param_axes(module, module.parameters()), **self.OPTIONS)
        undeclared = Muon(plain.parameters(), **self.OPTIONS)
        split = copy.deepcopy(module)
        split_optimizer = Muon(apply_param_axes(split, split.parameters()), split_blocks=True, **self.OPTIONS)
        for params, optimizer in ((module, declared), (plain, undeclared), (split, split_optimizer)):
            _set_gradients(list(params.parameters()), seed=0)
            optimizer.step()
        assert torch.equal(module.weight, plain.weight)
        assert not torch.allclose(module.weight, split.weight, atol=1e-3)

    @pytest.mark.unit
    def test_split_blocks_needs_declared_blocks(self):
        module = torch.nn.Linear(DIM, DIM)
        embedding = torch.nn.Embedding(VOCAB, DIM)
        set_param_axes(embedding, 'weight', (('vocab', (VOCAB - 1, 1)), ('output', None)))
        for groups in (
            module.parameters(),
            apply_param_axes(module, module.parameters()),
            [{'params': [module.weight], 'param_axes': (('output', (DIM,)), ('input', None))}],
            apply_param_axes(embedding, [{'params': [embedding.weight], 'use_muon': False}]),
        ):
            with pytest.raises(ValueError, match='no Muon parameter declares blocks'):
                Muon(groups, split_blocks=True)

    @pytest.mark.unit
    def test_axes_must_fit_the_parameter(self):
        weight = torch.nn.Parameter(torch.randn(3 * DIM, DIM))
        bad_axes = (('output', (DIM, DIM)), ('input', None))
        with pytest.raises(ValueError, match='do not sum'):
            Muon([{'params': [weight], 'param_axes': bad_axes}])
        optimizer = Muon([torch.nn.Parameter(torch.zeros(()))])
        with pytest.raises(ValueError, match='do not sum'):
            optimizer.add_param_group({'params': [weight], 'param_axes': bad_axes})
        assert len(optimizer.param_groups) == 1
        optimizer.add_param_group({'params': [weight], 'param_axes': [['output', [DIM, DIM, DIM]], ['input', None]]})
        assert optimizer.param_groups[-1]['param_axes'] == FUSED_AXES

    @pytest.mark.unit
    def test_select_by_role(self):
        network = Network()
        wide = torch.nn.Linear(DIM, 8200)
        network.add_module('wide', wide)
        set_param_axes(network.output, 'weight', (('vocab', None), ('input', None)))
        params = list(network.parameters())

        by_shape = Muon(apply_param_axes(network, params))
        by_role = Muon(apply_param_axes(network, params), select_by_role=True)
        _set_gradients(params, seed=0)
        by_shape.step()
        by_role.step()
        names = {id(param): name for name, param in network.named_parameters()}
        muon_by_shape = sorted(names[key] for key, update in _updates(by_shape).items() if update == 'muon')
        muon_by_role = sorted(names[key] for key, update in _updates(by_role).items() if update == 'muon')
        assert muon_by_shape == ['attention.weight', 'embedding.weight', 'hidden.weight', 'output.weight']
        assert muon_by_role == ['attention.weight', 'conv.weight', 'hidden.weight', 'wide.weight']

    @pytest.mark.unit
    def test_select_by_role_keeps_an_explicit_use_muon(self):
        embedding = torch.nn.Embedding(VOCAB, DIM)
        hidden = torch.nn.Linear(DIM, DIM, bias=False)
        groups = [
            {'params': [embedding.weight], 'param_axes': (('vocab', None), ('output', None)), 'use_muon': True},
            {'params': [hidden.weight], 'param_axes': LINEAR_AXES, 'use_muon': False},
        ]
        optimizer = Muon(groups, select_by_role=True)
        _set_gradients([embedding.weight, hidden.weight], seed=0)
        optimizer.step()
        assert _updates(optimizer) == {id(embedding.weight): 'muon', id(hidden.weight): 'adamw'}

    @pytest.mark.unit
    def test_select_by_role_rejects_an_undeclared_matrix(self):
        bias = torch.nn.Parameter(torch.zeros(DIM))
        position_bias = torch.nn.Parameter(torch.zeros(4, DIM))
        Muon([bias], select_by_role=True)
        with pytest.raises(ValueError, match=r"no declared axes: \[\(4, 12\), \(2, 3\)\]"):
            Muon([bias, position_bias, torch.nn.Parameter(torch.zeros(2, 3))], select_by_role=True)
        Muon([{'params': [bias]}, {'params': [position_bias], 'use_muon': False}], select_by_role=True)

    @pytest.mark.unit
    def test_select_by_role_rejects_an_input_first_layout(self):
        module = torch.nn.ConvTranspose1d(4, 6, kernel_size=3)
        set_param_axes(module, 'weight', (('input', None), ('output', None), ('kernel', None)))
        with pytest.raises(ValueError, match='needs the output axis first'):
            Muon(apply_param_axes(module, [module.weight]), select_by_role=True)
        Muon(apply_param_axes(module, [{'params': [module.weight], 'use_muon': False}]), select_by_role=True)
        optimizer = Muon([torch.nn.Parameter(torch.zeros(DIM))], select_by_role=True)
        with pytest.raises(ValueError, match='needs the output axis first'):
            optimizer.add_param_group(apply_param_axes(module, [module.weight])[0])
        assert len(optimizer.param_groups) == 1

    @pytest.mark.unit
    def test_select_by_role_rejects_a_depthwise_convolution_without_a_choice(self):
        module = torch.nn.Conv1d(DIM, DIM, kernel_size=3, groups=DIM, bias=False)
        with pytest.raises(ValueError, match='no declared axes'):
            Muon(apply_param_axes(module, module.parameters()), select_by_role=True)
        optimizer = Muon([{'params': [module.weight], 'use_muon': False}], select_by_role=True)
        _set_gradients([module.weight], seed=0)
        optimizer.step()
        assert _updates(optimizer) == {id(module.weight): 'adamw'}

    @pytest.mark.unit
    @pytest.mark.parametrize('saved_with_options', [True, False])
    def test_loaded_state_resumes_with_split_blocks(self, saved_with_options):
        """Also a state saved before the options existed keeps the options of the optimizer."""

        def build():
            torch.manual_seed(0)
            module = FusedProjection()
            groups = apply_param_axes(module, module.parameters())
            return module, Muon(groups, split_blocks=True, select_by_role=True, **self.OPTIONS)

        module, optimizer = build()
        _set_gradients([module.weight], seed=0)
        optimizer.step()
        state = pickle.loads(pickle.dumps(optimizer.state_dict()))
        assert state['param_groups'][0]['param_axes'] == FUSED_AXES
        if not saved_with_options:
            for key in ('split_blocks', 'select_by_role', 'param_axes'):
                del state['param_groups'][0][key]

        resumed_module, resumed = build()
        resumed_module.load_state_dict(module.state_dict())
        resumed.load_state_dict(state)
        assert resumed.param_groups[0]['split_blocks'] and resumed.param_groups[0]['select_by_role']
        assert resumed.param_groups[0]['param_axes'] == FUSED_AXES
        for params, stepped in ((module, optimizer), (resumed_module, resumed)):
            _set_gradients([params.weight], seed=1)
            stepped.step()
        assert torch.equal(module.weight, resumed_module.weight)

    @pytest.mark.unit
    def test_loaded_state_sets_the_options_but_not_the_axes(self):
        module = FusedProjection()
        saved = Muon([{'params': [module.weight], 'param_axes': (('output', None), ('input', None))}])
        optimizer = Muon(apply_param_axes(module, module.parameters()), split_blocks=True)
        optimizer.load_state_dict(saved.state_dict())
        (group,) = optimizer.param_groups
        assert (group['split_blocks'], group['param_axes']) == (False, FUSED_AXES)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        'option, axes, message',
        [
            ('select_by_role', None, 'no declared axes'),
            ('select_by_role', (('input', None), ('output', None)), 'needs the output axis first'),
            ('split_blocks', LINEAR_AXES, 'no Muon parameter declares blocks'),
        ],
    )
    def test_loaded_options_must_fit_the_axes(self, option, axes, message):
        weight = torch.nn.Parameter(torch.randn(DIM, DIM))
        halves = (('output', (DIM // 2, DIM // 2)), ('input', None))
        saved = Muon([{'params': [weight], 'param_axes': halves}], **{option: True}, lr=0.5)
        optimizer = Muon([{'params': [weight], 'param_axes': axes}], lr=0.25)
        with pytest.raises(ValueError, match=message):
            optimizer.load_state_dict(saved.state_dict())
        (group,) = optimizer.param_groups
        assert (group['lr'], group[option], group['param_axes']) == (0.25, False, axes)

    @pytest.mark.unit
    def test_pickled_optimizer_from_before_the_options(self):
        weight = torch.nn.Parameter(torch.randn(DIM, DIM))
        optimizer = Muon([weight], **self.OPTIONS)
        state = optimizer.__getstate__()
        for key in ('split_blocks', 'select_by_role', 'param_axes'):
            del state['param_groups'][0][key]
            del state['defaults'][key]
        optimizer.__setstate__(state)
        optimizer.add_param_group({'params': [torch.nn.Parameter(torch.zeros(DIM))]})
        before = weight.detach().clone()
        _set_gradients([weight], seed=0)
        optimizer.step()
        assert not torch.equal(weight, before)

    @pytest.mark.unit
    def test_config_dataclass(self):
        params = config.MuonParams(lr=0.02)
        assert (params.split_blocks, params.select_by_role) == (False, False)

    @pytest.mark.unit
    def test_split_blocks_refuses_sharded_parameters(self):
        # FSDP2-style sharding over two CPU ranks; the declared axes still select a sharded parameter by role
        torch.multiprocessing.spawn(_sharded_worker, args=(2, _free_port()), nprocs=2, join=True)

    @pytest.mark.unit
    def test_loaded_state_keeps_the_execution_options(self):
        module = FusedProjection()
        saved = Muon(apply_param_axes(module, module.parameters()), split_blocks=True, foreach=False)
        _set_gradients([module.weight], seed=0)
        saved.step()
        optimizer = Muon(apply_param_axes(module, module.parameters()), capturable=True)
        optimizer.load_state_dict(saved.state_dict())
        (group,) = optimizer.param_groups
        assert (group['foreach'], group['capturable'], group['split_blocks']) == (True, True, True)


class AxesModel(ModelPT):
    def __init__(self, cfg: DictConfig, trainer=None):
        super().__init__(cfg=cfg, trainer=trainer)
        self.network = Network()

    def forward(self, x):
        return self.network(x)

    def setup_training_data(self, train_data_config: Union[DictConfig, Dict]):
        self._train_dl = None

    def setup_validation_data(self, val_data_config: Union[DictConfig, Dict]):
        self._validation_dl = None

    def setup_test_data(self, test_data_config: Union[DictConfig, Dict]):
        self._test_dl = None

    @classmethod
    def list_available_models(cls):
        return []


class TestModelPTParamAxes:
    @pytest.mark.unit
    def test_declared_axes_reach_muon(self):
        cfg = OmegaConf.create(
            {
                'optim': {'name': 'muon', 'lr': 0.02, 'select_by_role': True, 'split_blocks': True},
                'optim_param_axes': True,
                'optim_param_group_rules': {
                    'output_projection': {
                        'param_names': ['network.output.weight'],
                        'param_axes': [['vocab', None], ['input', None]],
                    }
                },
            }
        )
        model = AxesModel(cfg)
        model.setup_optimization()
        optimizer = model._optimizer
        axes = {name: group['param_axes'] for group in optimizer.param_groups for name in _names(model.network, group)}
        assert axes['output.weight'] == (('vocab', None), ('input', None))
        assert axes['attention.weight'] == FUSED_AXES
        assert axes['hidden.weight'] == LINEAR_AXES
        assert axes['hidden.bias'] is None

        loss = model(torch.randint(VOCAB, (2, 7))).square().mean()
        loss.backward()
        optimizer.step()
        names = {id(param): name for name, param in model.network.named_parameters()}
        assert sorted(names[key] for key, update in _updates(optimizer).items() if update == 'muon') == [
            'attention.weight',
            'conv.weight',
            'hidden.weight',
        ]

    @pytest.mark.unit
    def test_without_the_option_the_groups_are_unchanged(self):
        model = AxesModel(OmegaConf.create({'optim': {'name': 'muon', 'lr': 0.02}}))
        model.setup_optimization()
        (group,) = model._optimizer.param_groups
        assert group['param_axes'] is None
        assert len(group['params']) == len(list(model.parameters()))
