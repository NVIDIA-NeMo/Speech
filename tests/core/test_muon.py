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
import math
from typing import Optional, Sequence, Tuple
from unittest import mock

import pytest
import torch

from nemo.core import config, optim
from nemo.core.optim.muon import SCALE_MODES, Muon, update_scale, zeropower_via_newtonschulz5
from nemo.core.optim.optimizers import AVAILABLE_OPTIMIZERS

LR = 0.02
WEIGHT_DECAY = 0.01


def _parameters(seed: int = 0) -> torch.nn.ParameterDict:
    """Parameters of every kind the optimizer distinguishes, in a fixed order."""
    generator = torch.Generator().manual_seed(seed)

    def param(*shape):
        return torch.nn.Parameter(torch.randn(*shape, generator=generator))

    # assigned one by one: ParameterDict sorts the keys of a plain dict
    parameters = torch.nn.ParameterDict()
    parameters['hidden'] = param(48, 32)  # Muon
    parameters['tall'] = param(64, 16)  # Muon, fan_in scale 2
    parameters['bias'] = param(48)  # AdamW
    parameters['conv'] = param(8, 4, 3, 3)  # AdamW by shape
    parameters['embedding'] = param(8200, 16)  # AdamW, wide
    return parameters


def _set_gradients(parameters: torch.nn.ParameterDict, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    for param in parameters.values():
        param.grad = torch.randn(param.shape, generator=generator)


def _run(optimizer: Muon, parameters: torch.nn.ParameterDict, steps: int, first_seed: int = 100) -> None:
    for step in range(steps):
        _set_gradients(parameters, first_seed + step)
        optimizer.step()


class TestMuon:
    @pytest.mark.unit
    def test_registry(self):
        assert AVAILABLE_OPTIMIZERS['muon'] is Muon
        parameters = _parameters()
        optimizer = optim.get_optimizer('muon')(parameters.parameters(), lr=LR)
        assert isinstance(optimizer, Muon)

        parsed = optim.parse_optimizer_args('muon', {'name': 'auto', 'momentum': 0.9, 'weight_decay': WEIGHT_DECAY})
        assert parsed['momentum'] == 0.9
        assert parsed['weight_decay'] == WEIGHT_DECAY
        assert parsed['adam_lr_ratio'] == config.optimizers.MuonParams().adam_lr_ratio
        assert parsed['scale_mode'] == 'fan_in'
        assert parsed['use_muon'] is None
        assert parsed['distribute_orthogonalization'] is False

    @pytest.mark.unit
    def test_parameter_selection(self):
        parameters = _parameters()
        selected = {
            name: Muon.selects_muon(param, use_muon=None, adam_dim_threshold=8192)
            for name, param in parameters.items()
        }
        assert selected == {'hidden': True, 'tall': True, 'bias': False, 'conv': False, 'embedding': False}
        assert not Muon.selects_muon(parameters['hidden'], use_muon=None, adam_dim_threshold=48)
        assert not Muon.selects_muon(parameters['hidden'], use_muon=False, adam_dim_threshold=8192)
        assert Muon.selects_muon(parameters['conv'], use_muon=True, adam_dim_threshold=8192)
        assert Muon.selects_muon(parameters['embedding'], use_muon=True, adam_dim_threshold=8192)

        with pytest.raises(ValueError, match="at least two dimensions"):
            Muon([{'params': [parameters['bias']], 'use_muon': True}], lr=LR)
        with pytest.raises(ValueError, match="scale_mode"):
            Muon(parameters.parameters(), lr=LR, scale_mode='rows')

    @pytest.mark.unit
    def test_newton_schulz_orthogonalizes(self):
        generator = torch.Generator().manual_seed(1)
        grad = torch.randn(16, 40, generator=generator)
        orthogonal = zeropower_via_newtonschulz5(grad)
        assert orthogonal.shape == grad.shape
        assert orthogonal.dtype == grad.dtype
        singular_values = torch.linalg.svdvals(orthogonal.double())
        assert singular_values.min() > 0.5
        assert singular_values.max() < 1.5
        # the input is far from orthogonal
        normalized = torch.linalg.svdvals(grad.double() / grad.double().norm())
        assert normalized.min() < 0.5

        # a tall matrix is iterated as the transpose of the wide one, so a transposed input gives the transposed result
        assert torch.equal(zeropower_via_newtonschulz5(grad.T), orthogonal.T)
        with pytest.raises(ValueError, match="matrix"):
            zeropower_via_newtonschulz5(torch.zeros(5))

    @pytest.mark.unit
    def test_muon_step_matches_definition(self):
        parameters = _parameters()
        optimizer = Muon(parameters.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        initial = {name: param.detach().clone() for name, param in parameters.items()}
        _run(optimizer, parameters, steps=2)

        expected = initial['hidden'].clone()
        buf = torch.zeros_like(expected)
        for step in range(2):
            generator = torch.Generator().manual_seed(100 + step)
            grad = torch.randn(48, 32, generator=generator)
            buf = buf * 0.95 + grad
            nesterov = grad + 0.95 * buf
            orthogonal = zeropower_via_newtonschulz5(nesterov, steps=5)
            expected = expected * (1 - LR * WEIGHT_DECAY) - LR * max(1.0, 48 / 32) ** 0.5 * orthogonal
        assert torch.allclose(parameters['hidden'], expected, atol=1e-7, rtol=1e-6)
        assert torch.equal(optimizer.state[parameters['hidden']]['momentum_buffer'], buf)

    @pytest.mark.unit
    @pytest.mark.parametrize('scale_mode', ['fan_in', 'rms'])
    def test_adamw_fallback_matches_torch_adamw(self, scale_mode):
        # With adam_lr_ratio=1.0 the fallback parameters train exactly as torch AdamW at the same learning rate,
        # also with the AdamW-matched 'rms' scale of the Muon matrices.
        parameters = _parameters()
        reference = copy.deepcopy(parameters)
        betas, eps = (0.9, 0.95), 1e-8
        optimizer = Muon(
            parameters.parameters(),
            lr=LR,
            weight_decay=WEIGHT_DECAY,
            adam_betas=betas,
            adam_eps=eps,
            adam_lr_ratio=1.0,
            scale_mode=scale_mode,
        )
        adamw_names = ['bias', 'conv', 'embedding']
        adamw = torch.optim.AdamW(
            [reference[name] for name in adamw_names], lr=LR, betas=betas, eps=eps, weight_decay=WEIGHT_DECAY
        )
        for step in range(3):
            _set_gradients(parameters, 200 + step)
            _set_gradients(reference, 200 + step)
            optimizer.step()
            adamw.step()
        for name in adamw_names:
            torch.testing.assert_close(parameters[name], reference[name], atol=1e-7, rtol=1e-6)
            assert optimizer.state[parameters[name]]['step'] == 3

    @pytest.mark.unit
    def test_weight_decay_uses_the_group_learning_rate(self):
        parameters = _parameters()
        initial = {name: param.detach().clone() for name, param in parameters.items()}
        optimizer = Muon(
            [
                {'params': [parameters['hidden'], parameters['bias']]},
                {'params': [parameters['tall'], parameters['conv']], 'weight_decay': 0.0},
            ],
            lr=LR,
            weight_decay=WEIGHT_DECAY,
            adam_lr_ratio=0.1,
        )
        for param in parameters.values():
            param.grad = torch.zeros_like(param)
        optimizer.step()
        # with zero gradients both updates vanish and only the decay acts
        torch.testing.assert_close(parameters['hidden'], initial['hidden'] * (1 - LR * WEIGHT_DECAY))
        torch.testing.assert_close(parameters['bias'], initial['bias'] * (1 - LR * 0.1 * WEIGHT_DECAY))
        assert torch.equal(parameters['tall'], initial['tall'])
        assert torch.equal(parameters['conv'], initial['conv'])

    @pytest.mark.unit
    def test_scale_modes(self):
        assert update_scale((64, 16), 'fan_in') == 2.0
        assert update_scale((64, 16), 'fan_out') == 1.0
        assert update_scale((16, 64), 'fan_in') == 1.0
        assert update_scale((16, 64), 'fan_out') == 2.0
        assert update_scale((64, 16), 'none') == 1.0
        assert update_scale((64, 16), 'rms') == pytest.approx(0.2 * 8.0)

        updates = {}
        for mode in ('fan_in', 'fan_out', 'none'):
            parameters = _parameters()
            initial = parameters['tall'].detach().clone()
            optimizer = Muon([parameters['tall']], lr=LR, scale_mode=mode)
            _run(optimizer, parameters, steps=1)
            updates[mode] = initial - parameters['tall']
        torch.testing.assert_close(updates['fan_in'], 2 * updates['fan_out'])
        assert torch.equal(updates['fan_out'], updates['none'])

        # the same matrix stored transposed receives the transposed update when the modes are paired
        parameters = _parameters()
        transposed = torch.nn.Parameter(parameters['tall'].detach().T.contiguous())
        optimizer = Muon([parameters['tall']], lr=LR, scale_mode='fan_in')
        optimizer_t = Muon([transposed], lr=LR, scale_mode='fan_out')
        for step in range(3):
            _set_gradients(parameters, 300 + step)
            transposed.grad = parameters['tall'].grad.T.contiguous()
            optimizer.step()
            optimizer_t.step()
        assert torch.equal(transposed, parameters['tall'].T)

    @pytest.mark.unit
    def test_forced_muon_flattens_filters(self):
        parameters = _parameters()
        flat = torch.nn.Parameter(parameters['conv'].detach().reshape(8, -1).clone())
        optimizer = Muon([{'params': [parameters['conv']], 'use_muon': True}], lr=LR, weight_decay=WEIGHT_DECAY)
        optimizer_flat = Muon([flat], lr=LR, weight_decay=WEIGHT_DECAY)
        for step in range(2):
            _set_gradients(parameters, 400 + step)
            flat.grad = parameters['conv'].grad.reshape(8, -1).clone()
            optimizer.step()
            optimizer_flat.step()
        assert torch.equal(parameters['conv'].reshape(8, -1), flat)
        assert 'momentum_buffer' in optimizer.state[parameters['conv']]

    @pytest.mark.unit
    def test_state_dict_round_trip(self):
        parameters = _parameters()
        optimizer = Muon(parameters.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        _run(optimizer, parameters, steps=2)
        saved_parameters = copy.deepcopy(parameters)
        saved_state = copy.deepcopy(optimizer.state_dict())
        _run(optimizer, parameters, steps=1, first_seed=102)

        restored = Muon(saved_parameters.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        restored.load_state_dict(saved_state)
        _run(restored, saved_parameters, steps=1, first_seed=102)
        for name in parameters:
            assert torch.equal(saved_parameters[name], parameters[name]), name
        assert restored.state[saved_parameters['bias']]['step'] == 3

    @pytest.mark.unit
    def test_scheduler_drives_both_learning_rates(self):
        parameters = _parameters()
        optimizer = Muon(parameters.parameters(), lr=1.0, adam_lr_ratio=0.1)
        scheduler = optim.lr_scheduler.WarmupPolicy(optimizer, warmup_steps=4, max_steps=10)
        initial = {name: param.detach().clone() for name, param in parameters.items()}
        for param in parameters.values():
            param.grad = torch.zeros_like(param)
        optimizer.param_groups[0]['weight_decay'] = 0.5
        optimizer.step()
        scheduler.step()
        lr = scheduler.get_last_lr()[0]
        assert lr == pytest.approx(2 / 5)
        # the first step ran at the warmup learning rate 1/5
        torch.testing.assert_close(parameters['hidden'], initial['hidden'] * (1 - 0.2 * 0.5))
        torch.testing.assert_close(parameters['bias'], initial['bias'] * (1 - 0.02 * 0.5))

    @pytest.mark.unit
    def test_production_shape_update_rms(self):
        # a width-1024 Conformer FFN shape stays below the AdamW threshold with the 4:1 fan_in scale
        assert Muon.selects_muon(torch.empty(4096, 1024), use_muon=None, adam_dim_threshold=8192)
        assert update_scale((4096, 1024), 'fan_in') == 2.0
        # run the full Newton-Schulz step on a width-256 Conformer FFN matrix (same 4:1 (out, in) layout,
        # 64x fewer bfloat16 CPU matmul FLOPs than (4096, 1024))
        matrix = torch.nn.Parameter(torch.randn(1024, 256, generator=torch.Generator().manual_seed(5)))
        assert Muon.selects_muon(matrix, use_muon=None, adam_dim_threshold=8192)
        initial = matrix.detach().clone()
        optimizer = Muon([matrix], lr=1.0)
        matrix.grad = torch.randn(matrix.shape, generator=torch.Generator().manual_seed(6))
        optimizer.step()
        update = initial - matrix.detach()
        # fan_in: the update of an (out, in) matrix has root mean square 1 / sqrt(fan_in),
        # up to the Newton-Schulz approximation of the singular values
        assert update.pow(2).mean().sqrt().item() == pytest.approx(1 / 256**0.5, rel=0.15)
        assert update.shape == (1024, 256)

    @pytest.mark.unit
    def test_small_vocabulary_embedding_needs_an_explicit_exclusion(self):
        # a 1026 x 512 embedding is below the default threshold, so the shape heuristic selects Muon for it
        embedding = torch.nn.Embedding(1026, 512)
        assert Muon.selects_muon(embedding.weight, use_muon=None, adam_dim_threshold=8192)
        optimizer = Muon([{'params': [embedding.weight], 'use_muon': False, 'weight_decay': 0.0}], lr=LR)
        embedding.weight.grad = torch.ones_like(embedding.weight)
        optimizer.step()
        state = optimizer.state[embedding.weight]
        assert 'exp_avg' in state
        assert 'momentum_buffer' not in state
        # a wide embedding falls back by shape alone
        assert not Muon.selects_muon(torch.empty(8192, 16), use_muon=None, adam_dim_threshold=8192)

    @pytest.mark.unit
    @pytest.mark.parametrize('foreach', [False, True])
    def test_rms_scale_matches_adamw_update_rms(self, foreach):
        # 'rms' (Moonlight): the update root mean square is 0.2 * lr, independent of the shape
        for shape in ((256, 64), (64, 256), (448, 160)):
            matrix = torch.nn.Parameter(torch.zeros(*shape))
            matrix.grad = torch.randn(*shape, generator=torch.Generator().manual_seed(0))
            Muon([matrix], lr=1.0, scale_mode='rms', foreach=foreach).step()
            assert matrix.detach().pow(2).mean().sqrt().item() == pytest.approx(0.2, rel=0.15)

    @pytest.mark.unit
    @pytest.mark.parametrize(('foreach', 'distribute_work'), [(False, False), (True, False), (True, True)])
    @pytest.mark.parametrize('tensor_rate', [False, True])
    def test_sharded_update_equals_unsharded(self, foreach, distribute_work, tensor_rate):
        # FSDP2-style sharding over two CPU ranks: each rank's shard equals the unsharded update up to float32 rounding
        torch.multiprocessing.spawn(
            _sharded_worker, args=(2, _free_port(), foreach, distribute_work, tensor_rate), nprocs=2, join=True
        )

    @pytest.mark.unit
    @pytest.mark.parametrize('foreach', [False, True])
    def test_state_restored_into_another_layout_keeps_accumulating(self, foreach):
        # a state saved with replicated parameters loads into sharded ones (and back); training continues as unsharded
        torch.multiprocessing.spawn(_relayout_worker, args=(2, _free_port(), foreach), nprocs=2, join=True)


def _layered_parameters(seed: int = 0) -> torch.nn.ParameterDict:
    """Parameters in repeated shapes of both orientations, as the layers of one model have them."""
    generator = torch.Generator().manual_seed(seed)

    def param(*shape):
        return torch.nn.Parameter(torch.randn(*shape, generator=generator))

    parameters = torch.nn.ParameterDict()
    for layer in range(3):
        parameters[f'tall_{layer}'] = param(40, 16)  # Muon, fan_in scale sqrt(2.5)
        parameters[f'wide_{layer}'] = param(16, 40)  # Muon
        parameters[f'square_{layer}'] = param(24, 24)  # Muon
        parameters[f'bias_{layer}'] = param(40)  # AdamW
        parameters[f'conv_{layer}'] = param(8, 4, 3)  # AdamW by shape, Muon when forced
    parameters['embedding'] = param(8200, 16)  # AdamW, wide
    return parameters


def _layered_optimizer(parameters: torch.nn.ParameterDict, **options) -> Muon:
    """Two parameter groups: the default options, and the forced filters without weight decay."""
    convs = [param for name, param in parameters.items() if name.startswith('conv_')]
    others = [param for name, param in parameters.items() if not name.startswith('conv_')]
    return Muon(
        [{'params': others}, {'params': convs, 'use_muon': True, 'weight_decay': 0.0}],
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        **options,
    )


def _run_layered(optimizer: Muon, parameters: torch.nn.ParameterDict, steps: int) -> None:
    """Steps with the same gradients per step; two parameters have no gradient in the second step."""
    for step in range(steps):
        _set_gradients(parameters, 500 + step)
        if step == 1:
            parameters['bias_1'].grad = None
            parameters['tall_1'].grad = None
        optimizer.step()


# A batched matrix product may round differently in bfloat16 than the single one,
# so the Muon parameters are compared to within five percent of the update's scale, everything else bitwise.
MUON_FOREACH_ATOL = 0.05 * LR * 2.5**0.5


def _assert_same_result(
    loop: Muon, foreach: Muon, loop_params: torch.nn.ParameterDict, foreach_params: torch.nn.ParameterDict
) -> None:
    for name in loop_params:
        a, b = loop_params[name], foreach_params[name]
        loop_state, foreach_state = loop.state[a], foreach.state[b]
        assert set(loop_state) == set(foreach_state), name
        if 'momentum_buffer' in loop_state:
            assert torch.equal(loop_state['momentum_buffer'], foreach_state['momentum_buffer']), name
            torch.testing.assert_close(b, a, atol=MUON_FOREACH_ATOL, rtol=0.0, msg=name)
        else:
            assert torch.equal(a, b), name
            assert loop_state['step'] == foreach_state['step'], name
            assert torch.equal(loop_state['exp_avg'], foreach_state['exp_avg']), name
            assert torch.equal(loop_state['exp_avg_sq'], foreach_state['exp_avg_sq']), name


class TestMuonForeach:
    @pytest.mark.unit
    def test_option_default_and_parsing(self):
        parameters = _parameters()
        # the multi-tensor form is the default: the same update, as accurate as the loop's and faster
        assert Muon(parameters.parameters(), lr=LR).param_groups[0]['foreach'] is True
        assert Muon(parameters.parameters(), lr=LR, foreach=False).param_groups[0]['foreach'] is False
        assert optim.parse_optimizer_args('muon', {'name': 'auto'})['foreach'] is True
        assert optim.parse_optimizer_args('muon', {'name': 'auto', 'foreach': False})['foreach'] is False
        assert config.optimizers.MuonParams().foreach is True
        mixed = Muon([{'params': [parameters['tall']], 'foreach': False}, {'params': [parameters['hidden']]}], lr=LR)
        assert [group['foreach'] for group in mixed.param_groups] == [False, True]

    @pytest.mark.unit
    @pytest.mark.parametrize('scale_mode', ['fan_in', 'rms'])
    def test_foreach_matches_the_loop_on_mixed_shape_groups(self, scale_mode):
        loop_params = _layered_parameters()
        foreach_params = _layered_parameters()
        loop = _layered_optimizer(loop_params, foreach=False, scale_mode=scale_mode)
        foreach = _layered_optimizer(foreach_params, foreach=True, scale_mode=scale_mode)
        _run_layered(loop, loop_params, steps=3)
        _run_layered(foreach, foreach_params, steps=3)
        _assert_same_result(loop, foreach, loop_params, foreach_params)
        # the parameters without a gradient in the second step kept their step count behind the others
        assert loop.state[loop_params['bias_1']]['step'] == 2
        assert loop.state[loop_params['bias_0']]['step'] == 3
        assert 'momentum_buffer' in foreach.state[foreach_params['conv_0']]
        # the updates moved the parameters
        for name, param in foreach_params.items():
            assert not torch.equal(param, _layered_parameters()[name]), name

    @pytest.mark.unit
    def test_foreach_batches_a_matrix_with_a_filter_of_the_same_flattened_shape(self):
        # a (16, 16) matrix and a pointwise (16, 16, 1) filter are orthogonalized together as (16, 16)
        def run(foreach):
            generator = torch.Generator().manual_seed(0)
            linear = torch.nn.Parameter(torch.randn(16, 16, generator=generator))
            pointwise = torch.nn.Parameter(torch.randn(16, 16, 1, generator=generator))
            for param in (linear, pointwise):
                param.grad = torch.randn(param.shape, generator=generator)
            Muon([{'params': [linear, pointwise], 'use_muon': True}], lr=LR, foreach=foreach).step()
            return linear.detach(), pointwise.detach()

        for loop, batched in zip(run(foreach=False), run(foreach=True)):
            torch.testing.assert_close(batched, loop)

    @pytest.mark.unit
    def test_foreach_without_nesterov_and_without_decay(self):
        loop_params = _layered_parameters()
        foreach_params = _layered_parameters()
        loop = Muon(loop_params.parameters(), lr=LR, nesterov=False, foreach=False)
        foreach = Muon(foreach_params.parameters(), lr=LR, nesterov=False, foreach=True)
        _run_layered(loop, loop_params, steps=2)
        _run_layered(foreach, foreach_params, steps=2)
        _assert_same_result(loop, foreach, loop_params, foreach_params)

    @pytest.mark.unit
    def test_state_dict_moves_between_the_forms(self):
        for first, second in ((False, True), (True, False)):
            parameters = _layered_parameters()
            optimizer = _layered_optimizer(parameters, foreach=first, distribute_orthogonalization=first)
            _run_layered(optimizer, parameters, steps=2)
            continued_params = copy.deepcopy(parameters)
            continued = _layered_optimizer(continued_params, foreach=second, distribute_orthogonalization=second)
            continued.load_state_dict(copy.deepcopy(optimizer.state_dict()))
            assert all(group['distribute_orthogonalization'] is second for group in continued.param_groups)
            _set_gradients(parameters, 600)
            _set_gradients(continued_params, 600)
            optimizer.step()
            continued.step()
            if first:
                _assert_same_result(continued, optimizer, continued_params, parameters)
            else:
                _assert_same_result(optimizer, continued, parameters, continued_params)

    @pytest.mark.unit
    @pytest.mark.parametrize('foreach', [None, False, True])
    @pytest.mark.parametrize('capturable', [False, True])
    def test_state_dict_saved_without_the_options_loads(self, capturable, foreach):
        # Older optimizer checkpoints omit execution options.
        parameters = _layered_parameters()
        optimizer = _layered_optimizer(parameters, foreach=False)
        _run_layered(optimizer, parameters, steps=2)
        saved = copy.deepcopy(optimizer.state_dict())
        for group in saved['param_groups']:
            del group['foreach']
            del group['capturable']
            del group['distribute_orthogonalization']
        restored_params = copy.deepcopy(parameters)
        # the destination's choice is kept, the default is the multi-tensor form
        options = {} if foreach is None else {'foreach': foreach}
        restored = _layered_optimizer(
            restored_params, capturable=capturable, distribute_orthogonalization=True, **options
        )
        restored.load_state_dict(saved)
        assert all(group['foreach'] is (foreach is not False) for group in restored.param_groups)
        assert all(group['capturable'] is capturable for group in restored.param_groups)
        assert all(group['distribute_orthogonalization'] for group in restored.param_groups)
        # an unpickled optimizer of that time gets the default as well
        legacy = copy.deepcopy(optimizer.__getstate__())
        for group in [legacy['defaults'], *legacy['param_groups']]:
            del group['foreach']
            del group['capturable']
            del group['distribute_orthogonalization']
        unpickled = Muon.__new__(Muon)
        unpickled.__setstate__(legacy)
        unpickled.add_param_group({'params': [torch.nn.Parameter(torch.ones(2, 2))]})
        assert all(group['foreach'] is True and group['capturable'] is False for group in unpickled.param_groups)
        assert all(group['distribute_orthogonalization'] is False for group in unpickled.param_groups)
        assert isinstance(restored.state[restored_params['bias_0']]['step'], torch.Tensor) is capturable
        _set_gradients(parameters, 650)
        _set_gradients(restored_params, 650)
        optimizer.step()
        restored.step()
        if capturable:
            _assert_close_result(optimizer, restored, parameters, restored_params)
        else:
            _assert_same_result(optimizer, restored, parameters, restored_params)

    @pytest.mark.unit
    def test_reduced_precision_parameters_differ_at_the_coefficient_rounding(self):
        # the CPU torch._foreach scalar operations round each coefficient to the parameter dtype
        def two_ulps(tensor):
            return 2.0 ** (math.floor(math.log2(tensor.abs().max().item())) - 6)

        loop_params = _layered_parameters().bfloat16()
        foreach_params = _layered_parameters().bfloat16()
        loop = _layered_optimizer(loop_params, foreach=False)
        foreach = _layered_optimizer(foreach_params, foreach=True)
        for step in range(3):
            generator = torch.Generator().manual_seed(800 + step)
            for a, b in zip(loop_params.values(), foreach_params.values()):
                a.grad = torch.randn(a.shape, generator=generator).bfloat16()
                b.grad = a.grad.clone()
            loop.step()
            foreach.step()
        for name in loop_params:
            expected = loop_params[name]
            torch.testing.assert_close(foreach_params[name], expected, rtol=0.0, atol=two_ulps(expected), msg=name)
            for key, value in loop.state[expected].items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(
                        foreach.state[foreach_params[name]][key], value, rtol=0.0, atol=two_ulps(value), msg=name
                    )

    @pytest.mark.unit
    def test_foreach_uses_the_multi_tensor_operations(self):
        parameters = _layered_parameters()
        _set_gradients(parameters, 700)
        with mock.patch.object(torch, '_foreach_mul_', wraps=torch._foreach_mul_) as spy:
            _layered_optimizer(parameters, foreach=False).step()
            spy.assert_not_called()
            _layered_optimizer(parameters).step()
            calls = spy.call_count
            assert calls > 0
            _layered_optimizer(parameters, foreach=True).step()
            assert spy.call_count > calls

    @pytest.mark.unit
    def test_newton_schulz_on_a_batch(self):
        generator = torch.Generator().manual_seed(2)
        matrices = torch.randn(4, 16, 40, generator=generator)
        batched = zeropower_via_newtonschulz5(matrices)
        assert batched.shape == matrices.shape
        assert batched.dtype == matrices.dtype
        for index in range(4):
            single = zeropower_via_newtonschulz5(matrices[index])
            torch.testing.assert_close(batched[index], single, atol=2**-5, rtol=0.0)
            singular_values = torch.linalg.svdvals(batched[index].double())
            assert 0.5 < singular_values.min() and singular_values.max() < 1.5
        # a batch of tall matrices is iterated as the transpose of the wide batch
        assert torch.equal(zeropower_via_newtonschulz5(matrices.mT), batched.mT)
        with pytest.raises(ValueError, match="matrix"):
            zeropower_via_newtonschulz5(torch.zeros(2, 3, 4, 5))


def _newton_schulz_float64(grad: torch.Tensor) -> torch.Tensor:
    """The polynomial of `zeropower_via_newtonschulz5` in float64, on the wide orientation."""
    x = grad.double()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / x.norm(dim=(-2, -1), keepdim=True)
    for _ in range(5):
        aa = x @ x.mT
        x = 3.4445 * x + (-4.7750 * aa + 2.0315 * aa @ aa) @ x
    return x.mT if tall else x


class TestMuonIteration:
    @pytest.mark.unit
    def test_newton_schulz_is_close_to_the_float64_polynomial(self):
        # bfloat16 keeps the result within 2.5 percent of the float64 polynomial
        generator = torch.Generator().manual_seed(3)
        for shape in ((8, 96, 32), (8, 32, 96), (8, 48, 48)):
            grad = torch.randn(*shape, generator=generator)
            exact = _newton_schulz_float64(grad)
            distance = (zeropower_via_newtonschulz5(grad).double() - exact).flatten(1).norm(dim=1)
            assert (distance / exact.flatten(1).norm(dim=1)).mean() < 0.025, shape

    @pytest.mark.unit
    def test_newton_schulz_keeps_its_input_and_shape(self):
        for dtype in (torch.float32, torch.bfloat16):
            grad = torch.randn(16, 40, generator=torch.Generator().manual_seed(4)).to(dtype)
            saved = grad.clone()
            zeropower_via_newtonschulz5(grad)
            zeropower_via_newtonschulz5(grad.T)
            assert torch.equal(grad, saved), dtype
        for shape in ((0, 7), (7, 0), (2, 0, 7)):
            assert zeropower_via_newtonschulz5(torch.zeros(shape)).shape == shape

    @pytest.mark.unit
    def test_newton_schulz_is_differentiable(self):
        # the gradient of a random projection against the float64 polynomial's, up to bfloat16 rounding
        generator = torch.Generator().manual_seed(5)
        for shape in ((16, 40), (40, 16), (2, 24, 24)):
            grad = torch.randn(shape, generator=generator, requires_grad=True)
            projection = torch.randn(shape, generator=generator)
            (zeropower_via_newtonschulz5(grad) * projection).sum().backward()
            exact = grad.detach().double().requires_grad_()
            (_newton_schulz_float64(exact) * projection.double()).sum().backward()
            error = (grad.grad.double() - exact.grad).norm() / exact.grad.norm()
            assert error < 0.15, (shape, error)

    @pytest.mark.unit
    def test_batches_are_bounded(self):
        # with a bound of two (40, 16) matrices, the shape groups of three are iterated in two batches
        bounded_params, unbounded_params = _layered_parameters(), _layered_parameters()
        bounded, unbounded = _layered_optimizer(bounded_params), _layered_optimizer(unbounded_params)
        _run_layered(unbounded, unbounded_params, steps=2)
        iteration = optim.muon._newton_schulz
        with (
            mock.patch.object(optim.muon, 'BATCH_ELEMENTS', 2 * 40 * 16),
            mock.patch.object(optim.muon, '_newton_schulz', wraps=iteration) as spy,
        ):
            _run_layered(bounded, bounded_params, steps=2)
        sizes = [tuple(call.args[0].shape) for call in spy.call_args_list]
        # step 1: tall, wide and square matrices in batches of two and one, the three (8, 12) filters in one;
        # step 2: one tall matrix has no gradient
        assert sizes == [
            *[(2, 40, 16), (1, 40, 16), (2, 16, 40), (1, 16, 40), (2, 24, 24), (1, 24, 24), (3, 8, 12)],
            *[(2, 40, 16), (2, 16, 40), (1, 16, 40), (2, 24, 24), (1, 24, 24), (3, 8, 12)],
        ]
        for name in unbounded_params:
            assert torch.equal(bounded_params[name], unbounded_params[name]), name

    @pytest.mark.unit
    def test_batches_are_bounded_per_rank(self):
        # the bound holds per rank: ranks that share the work take that many times the matrices per batch
        square = 4096 * 4096  # three per bound
        assert optim.muon._batch_sizes(7, square, 1) == [3, 3, 1]
        assert optim.muon._batch_sizes(96, square, 8) == [24] * 4
        # shared batches of even sizes leave no rest for every rank
        assert optim.muon._batch_sizes(29, square, 8) == [15, 14]
        assert optim.muon._batch_sizes(31, square, 16) == [31]
        assert optim.muon._batch_sizes(55, square, 16) == [28, 27]
        # a matrix above the bound: one per rank, or alone
        assert optim.muon._batch_sizes(32, 4096 * 16384, 8) == [8] * 4
        # too few to share: as for one rank
        assert optim.muon._batch_sizes(3, 4096 * 16384, 8) == [1] * 3
        assert optim.muon._batch_sizes(3, 4096 * 16384, 2) == [2, 1]

    @pytest.mark.unit
    @pytest.mark.parametrize('foreach', [False, True])
    @pytest.mark.parametrize('scale_mode', SCALE_MODES)
    def test_step_on_empty_matrices(self, foreach, scale_mode):
        # matrices with zero rows or columns, two (0, 7) matrices in one batch, and a filter with zero rows
        params = [torch.nn.Parameter(torch.empty(*shape)) for shape in ((0, 7), (0, 7), (7, 0), (0, 5, 3))]
        sum(param.sum() for param in params).backward()
        optimizer = Muon(
            [{'params': params[:3]}, {'params': params[3:], 'use_muon': True}], scale_mode=scale_mode, foreach=foreach
        )
        optimizer.step()
        assert all('momentum_buffer' in optimizer.state[param] for param in params)

    @pytest.mark.unit
    @pytest.mark.parametrize('distribute_work', [False, True])
    @pytest.mark.parametrize('tensor_rate', [False, True])
    def test_sharded_update_equals_unsharded_in_bounded_batches(self, distribute_work, tensor_rate):
        # a bound of one (48, 32) matrix per rank splits the batches of three: in two and one when shared, else in ones
        torch.multiprocessing.spawn(
            _sharded_worker,
            args=(2, _free_port(), True, distribute_work, tensor_rate, 48 * 32),
            nprocs=2,
            join=True,
        )


def _run_with_learning_rates(
    optimizer: Muon, parameters: torch.nn.ParameterDict, learning_rates: Sequence[float]
) -> None:
    """Steps at the given learning rates (a tensor learning rate is filled in place); two parameters skip step 1."""
    for step, learning_rate in enumerate(learning_rates):
        for group in optimizer.param_groups:
            if isinstance(group['lr'], torch.Tensor):
                group['lr'].fill_(learning_rate)
            else:
                group['lr'] = learning_rate
        _set_gradients(parameters, 900 + step)
        if step == 1:
            parameters['bias_1'].grad = None
            parameters['tall_1'].grad = None
        optimizer.step()


# A tensor learning rate and the device step count scale the AdamW quotient and the orthogonal factor
# as a separate product, so the updates differ at float32 rounding.
CAPTURABLE_TOLERANCE = dict(rtol=1e-5, atol=1e-6)


def _assert_close_result(
    reference: Muon, other: Muon, reference_params: torch.nn.ParameterDict, other_params: torch.nn.ParameterDict
) -> None:
    for name in reference_params:
        a, b = reference_params[name], other_params[name]
        torch.testing.assert_close(b, a, **CAPTURABLE_TOLERANCE, msg=name)
        reference_state, other_state = reference.state[a], other.state[b]
        assert set(reference_state) == set(other_state), name
        for key, value in reference_state.items():
            if key == 'step':
                assert float(value) == float(other_state[key]), name
            else:
                torch.testing.assert_close(other_state[key], value, **CAPTURABLE_TOLERANCE, msg=name)


def _optimizer_with_tensor_learning_rate(device: str, foreach: bool = True) -> Tuple[torch.nn.ParameterDict, Muon]:
    """A capturable layered optimizer with a tensor learning rate on `device`; the gradients are allocated."""
    parameters = _layered_parameters().to(device)
    for param in parameters.values():
        param.grad = torch.zeros_like(param)
    optimizer = _layered_optimizer(parameters, foreach=foreach, capturable=True)
    for group in optimizer.param_groups:
        group['lr'] = torch.tensor(LR, device=device)
    return parameters, optimizer


def _feed(parameters: torch.nn.ParameterDict, optimizer: Muon, seed: int, learning_rate: float) -> None:
    """Writes new gradients and the learning rate in place, as a captured or compiled step expects."""
    generator = torch.Generator().manual_seed(seed)
    for param in parameters.values():
        param.grad.copy_(torch.randn(param.shape, generator=generator))
    for group in optimizer.param_groups:
        group['lr'].fill_(learning_rate)


class TestMuonCapturable:
    @pytest.mark.unit
    def test_option_default_and_parsing(self):
        parameters = _parameters()
        assert Muon(parameters.parameters(), lr=LR).param_groups[0]['capturable'] is False
        assert optim.parse_optimizer_args('muon', {'name': 'auto', 'capturable': True})['capturable'] is True
        assert config.optimizers.MuonParams().capturable is False
        learning_rate = torch.tensor(LR)
        assert Muon(parameters.parameters(), lr=learning_rate).param_groups[0]['lr'] is learning_rate
        with pytest.raises(ValueError, match="Invalid learning rate"):
            Muon(parameters.parameters(), lr=torch.tensor(-LR))
        with pytest.raises(ValueError, match="one element"):
            Muon(parameters.parameters(), lr=torch.tensor([0.1, 0.2]))
        # a half-precision learning rate would round the decay factor 1 - lr * weight_decay to 1
        for dtype in (torch.bfloat16, torch.float16, torch.int64):
            with pytest.raises(ValueError, match="float32 or float64"):
                Muon(parameters.parameters(), lr=torch.tensor(1, dtype=dtype))

    @pytest.mark.unit
    def test_parameter_group_learning_rates_are_validated(self):
        parameters = _parameters()

        def with_group_rate(learning_rate):
            return Muon([{'params': list(parameters.parameters()), 'lr': learning_rate}], lr=LR)

        for dtype in (torch.bfloat16, torch.float16, torch.int64):
            with pytest.raises(ValueError, match="float32 or float64"):
                with_group_rate(torch.tensor(1, dtype=dtype))
        with pytest.raises(ValueError, match="one element"):
            with_group_rate(torch.tensor([0.1, 0.2]))
        with pytest.raises(ValueError, match="Invalid learning rate"):
            with_group_rate(-LR)
        for learning_rate in (torch.tensor(LR), torch.tensor(LR, dtype=torch.float64), torch.tensor(0.0), 0.0):
            assert with_group_rate(learning_rate).param_groups[0]['lr'] is learning_rate

    @pytest.mark.unit
    @pytest.mark.parametrize('foreach', [False, True])
    @pytest.mark.parametrize('capturable', [False, True])
    def test_zero_tensor_learning_rate_keeps_the_parameters(self, foreach, capturable):
        # an entry without a gradient so far has a zero second moment: no 0 / 0 at a zero learning rate
        def run(learning_rate):
            param = torch.nn.Parameter(torch.ones(2))
            optimizer = Muon([param], lr=learning_rate, foreach=foreach, capturable=capturable)
            param.grad = torch.tensor([0.0, 1.0])
            optimizer.step()
            assert torch.equal(param, torch.ones(2))
            assert float(optimizer.state[param]['step']) == 1.0
            assert torch.equal(optimizer.state[param]['exp_avg'], torch.tensor([0.0, 0.1]))
            # the moments and the count advanced, so the next step at a positive rate is the regular one
            if isinstance(learning_rate, torch.Tensor):
                learning_rate.fill_(LR)
            else:
                optimizer.param_groups[0]['lr'] = LR
            param.grad = torch.tensor([0.5, 1.0])
            optimizer.step()
            return param

        torch.testing.assert_close(run(torch.tensor(0.0)), run(0.0), **CAPTURABLE_TOLERANCE)

    @pytest.mark.unit
    @pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize('foreach', [False, True])
    @pytest.mark.parametrize('capturable', [False, True])
    @pytest.mark.parametrize('tensor_rate', [False, True])
    def test_small_learning_rate_updates_half_precision_parameters(self, dtype, foreach, capturable, tensor_rate):
        # a denominator divided by a small tensor step size overflows float16: the update would be zero
        def run(learning_rate, **options):
            param = torch.nn.Parameter(torch.zeros(8, dtype=dtype))
            optimizer = Muon([param], lr=learning_rate, weight_decay=0.0, **options)
            generator = torch.Generator().manual_seed(7)
            for _ in range(3):
                param.grad = (1.0 + torch.rand(8, generator=generator)).to(dtype)
                optimizer.step()
            return param.detach().float()

        reference = run(5e-5, foreach=False)
        assert reference.abs().min() > 1e-6
        learning_rate = torch.tensor(5e-5) if tensor_rate else 5e-5
        result = run(learning_rate, foreach=foreach, capturable=capturable)
        # the absolute part is two units of the float16 subnormal spacing, well below the update itself
        torch.testing.assert_close(result, reference, rtol=0.02, atol=1.2e-7)

    @pytest.mark.unit
    @pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize('foreach', [False, True])
    @pytest.mark.parametrize('capturable', [False, True])
    @pytest.mark.parametrize('tensor_rate', [False, True])
    def test_large_quotient_stays_finite_for_half_precision_parameters(self, dtype, foreach, capturable, tensor_rate):
        # the quotient of the second step, about 99,000, exceeds the float16 range; the update, about -5, does not
        def run(learning_rate, dtype, **options):
            param = torch.nn.Parameter(torch.zeros(8, dtype=dtype))
            optimizer = Muon(
                [param],
                lr=learning_rate,
                adam_betas=(0.99, 0.0),
                adam_eps=1e-5,
                adam_lr_ratio=1.0,
                weight_decay=0.0,
                **options,
            )
            for gradient in (100.0, 0.0):
                param.grad = torch.full_like(param, gradient)
                optimizer.step()
            assert float(optimizer.state[param]['step']) == 2.0
            return param.detach().float()

        reference = run(1e-6, torch.float32, foreach=False)
        torch.testing.assert_close(reference, torch.full((8,), -4.975), rtol=1e-3, atol=0.0)
        learning_rate = torch.tensor(1e-6) if tensor_rate else 1e-6
        result = run(learning_rate, dtype, foreach=foreach, capturable=capturable)
        assert torch.isfinite(result).all()
        # the float16 epsilon is subnormal, 0.14 percent off
        torch.testing.assert_close(result, reference, rtol=5e-3, atol=0.0)

    @pytest.mark.unit
    @pytest.mark.parametrize('foreach', [False, True])
    def test_device_step_count_is_float32_under_a_reduced_default_dtype(self, foreach):
        # a bfloat16 count would stay at 256 when one is added
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            param = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
            learning_rate = torch.tensor(LR, dtype=torch.float32)
            optimizer = Muon([param], lr=learning_rate, foreach=foreach, capturable=True)
            param.grad = torch.ones(4, dtype=torch.float32)
            optimizer.step()
            step = optimizer.state[param]['step']
            assert step.dtype == torch.float32
            step.fill_(256)
            optimizer.step()
            assert float(optimizer.state[param]['step']) == 257.0
            # a loaded count keeps its value, from a Python integer and from a tensor of another dtype
            state_dict = optimizer.state_dict()
            for count in (257, torch.tensor(257.0, dtype=torch.float64)):
                state_dict['state'][0]['step'] = count
                optimizer.load_state_dict(copy.deepcopy(state_dict))
                loaded = optimizer.state[param]['step']
                assert loaded.dtype == torch.float32 and float(loaded) == 257.0
        finally:
            torch.set_default_dtype(previous)

    @pytest.mark.unit
    @pytest.mark.parametrize('foreach', [False, True])
    def test_one_element_learning_rate_tensor_of_any_shape(self, foreach):
        # a `(1,)` tensor, as a scheduler or a configuration may hand it over, is read as a scalar
        plain_params = _layered_parameters()
        tensor_params = _layered_parameters()
        plain = _layered_optimizer(plain_params, foreach=foreach)
        with_tensor = _layered_optimizer(tensor_params, foreach=foreach, capturable=True)
        for group in with_tensor.param_groups:
            group['lr'] = torch.tensor([LR])
        _run_with_learning_rates(plain, plain_params, [LR, LR / 2])
        _run_with_learning_rates(with_tensor, tensor_params, [LR, LR / 2])
        _assert_close_result(plain, with_tensor, plain_params, tensor_params)

    @pytest.mark.unit
    @pytest.mark.parametrize('foreach', [False, True])
    def test_capturable_step_reads_nothing_on_the_host(self, foreach):
        # a host read (`.item()`, a Python bool of a tensor) inside the step would be a `_local_scalar_dense` call
        from torch.utils._python_dispatch import TorchDispatchMode

        class CountHostReads(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self.host_reads = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func is torch.ops.aten._local_scalar_dense.default:
                    self.host_reads += 1
                return func(*args, **(kwargs or {}))

        parameters = _layered_parameters()
        optimizer = _layered_optimizer(parameters, foreach=foreach, capturable=True)
        for group in optimizer.param_groups:
            group['lr'] = torch.tensor(LR)
        _set_gradients(parameters, 700)
        optimizer.step()  # the state initialization
        _set_gradients(parameters, 701)
        parameters['bias_1'].grad = None
        with CountHostReads() as counter:
            optimizer.step()
        assert counter.host_reads == 0

    @pytest.mark.unit
    @pytest.mark.parametrize('foreach', [False, True])
    def test_capturable_matches_the_plain_step(self, foreach):
        plain_params = _layered_parameters()
        capturable_params = _layered_parameters()
        plain = _layered_optimizer(plain_params, foreach=foreach)
        capturable = _layered_optimizer(capturable_params, foreach=foreach, capturable=True)
        learning_rates = [LR, LR / 2, LR / 4]
        _run_with_learning_rates(plain, plain_params, learning_rates)
        _run_with_learning_rates(capturable, capturable_params, learning_rates)
        _assert_close_result(plain, capturable, plain_params, capturable_params)
        # the Muon update does not depend on the option, the step count lives on the device
        for name in ('tall_0', 'wide_2', 'square_1', 'conv_0'):
            assert torch.equal(plain_params[name], capturable_params[name]), name
        step = capturable.state[capturable_params['bias_0']]['step']
        assert isinstance(step, torch.Tensor) and step.device == capturable_params['bias_0'].device
        assert float(step) == 3.0 and float(capturable.state[capturable_params['bias_1']]['step']) == 2.0
        assert plain.state[plain_params['bias_1']]['step'] == 2

    @pytest.mark.unit
    @pytest.mark.parametrize('foreach', [False, True])
    def test_tensor_learning_rate_is_read_in_place(self, foreach):
        plain_params = _layered_parameters()
        tensor_params = _layered_parameters()
        plain = _layered_optimizer(plain_params, foreach=foreach)
        learning_rate = torch.tensor(LR)
        with_tensor = _layered_optimizer(tensor_params, foreach=foreach, capturable=True)
        for group in with_tensor.param_groups:
            group['lr'] = learning_rate
        learning_rates = [LR, LR / 2, LR / 4]
        _run_with_learning_rates(plain, plain_params, learning_rates)
        _run_with_learning_rates(with_tensor, tensor_params, learning_rates)
        _assert_close_result(plain, with_tensor, plain_params, tensor_params)
        # the same tensor object stays in the groups and holds the last value
        assert all(group['lr'] is learning_rate for group in with_tensor.param_groups)
        assert learning_rate.item() == pytest.approx(LR / 4)
        # a tensor learning rate works without `capturable` as well (the step count stays a Python integer)
        more_params = _layered_parameters()
        more = _layered_optimizer(more_params, foreach=foreach)
        for group in more.param_groups:
            group['lr'] = torch.tensor(LR)
        _run_with_learning_rates(more, more_params, learning_rates)
        _assert_close_result(plain, more, plain_params, more_params)
        assert more.state[more_params['bias_0']]['step'] == 3

    @pytest.mark.unit
    def test_state_dict_moves_between_capturable_settings(self):
        for first, second in ((False, True), (True, False)):
            parameters = _layered_parameters()
            optimizer = _layered_optimizer(parameters, capturable=first)
            _run_with_learning_rates(optimizer, parameters, [LR, LR])
            continued_params = copy.deepcopy(parameters)
            continued = _layered_optimizer(continued_params, capturable=second)
            continued.load_state_dict(copy.deepcopy(optimizer.state_dict()))
            step = continued.state[continued_params['bias_0']]['step']
            assert isinstance(step, torch.Tensor) is second
            assert float(step) == 2.0
            _run_with_learning_rates(optimizer, parameters, [LR / 2])
            _run_with_learning_rates(continued, continued_params, [LR / 2])
            _assert_close_result(optimizer, continued, parameters, continued_params)

    @pytest.mark.unit
    @pytest.mark.parametrize('foreach', [False, True])
    def test_compiled_step_traces_as_one_graph(self, foreach):
        # the capture checks are skipped while Dynamo traces (`torch.cuda.is_current_stream_capturing` has no trace)
        graphs = []

        def record(graph_module, example_inputs):
            graphs.append(graph_module)
            return graph_module.forward

        eager_params, eager = _optimizer_with_tensor_learning_rate('cpu', foreach=foreach)
        compiled_params, compiled = _optimizer_with_tensor_learning_rate('cpu', foreach=foreach)
        schedule = [(1000, LR), (1001, LR), (1002, LR / 2), (1003, LR / 4)]
        # one eager step creates the state, as the warm-up before a capture does; the compiled step runs the rest
        _feed(compiled_params, compiled, *schedule[0])
        compiled.step()
        torch._dynamo.reset()
        step = torch.compile(compiled.step, fullgraph=True, backend=record)
        for seed, learning_rate in schedule[1:]:
            _feed(compiled_params, compiled, seed, learning_rate)
            step()
        for seed, learning_rate in schedule:
            _feed(eager_params, eager, seed, learning_rate)
            eager.step()
        assert len(graphs) == 1
        _assert_close_result(eager, compiled, eager_params, compiled_params)
        assert float(compiled.state[compiled_params['bias_0']]['step']) == len(schedule)

    @pytest.mark.unit
    def test_compiled_multi_tensor_step_needs_device_step_counts(self):
        # Dynamo runs the capturable form: Python step counts from eager steps without `capturable` are rejected
        parameters = _layered_parameters()
        optimizer = _layered_optimizer(parameters, foreach=True)
        _run_with_learning_rates(optimizer, parameters, [LR])
        assert optimizer.state[parameters['bias_0']]['step'] == 1
        torch._dynamo.reset()
        step = torch.compile(optimizer.step, fullgraph=True, backend='eager')
        _set_gradients(parameters, 901)
        with pytest.raises(RuntimeError, match="capturable=True"):
            step()

    @pytest.mark.unit
    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture needs a GPU")
    def test_captured_step_replays_with_new_gradients_and_learning_rate(self):
        eager_params, eager = _optimizer_with_tensor_learning_rate('cuda')
        captured_params, captured = _optimizer_with_tensor_learning_rate('cuda')
        schedule = [(1000, LR), (1001, LR), (1002, LR / 2), (1003, LR / 4), (1004, LR / 8), (1005, LR / 16)]
        # warm-up on a side stream, then the capture, then replays with new gradients and learning rates
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for seed, learning_rate in schedule[:3]:
                _feed(captured_params, captured, seed, learning_rate)
                captured.step()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured.step()
        for seed, learning_rate in schedule[3:]:
            _feed(captured_params, captured, seed, learning_rate)
            graph.replay()
        for seed, learning_rate in schedule:
            _feed(eager_params, eager, seed, learning_rate)
            eager.step()
        torch.cuda.synchronize()
        _assert_close_result(eager, captured, eager_params, captured_params)
        assert float(captured.state[captured_params['bias_0']]['step']) == len(schedule)

    @pytest.mark.unit
    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture needs a GPU")
    @pytest.mark.parametrize('foreach', [False, True])
    def test_capture_needs_capturable_and_a_device_learning_rate(self, foreach):
        parameters = _layered_parameters().to('cuda')
        for param in parameters.values():
            param.grad = torch.zeros_like(param)

        def capture(optimizer):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                optimizer.step()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                optimizer.step()

        with pytest.raises(RuntimeError, match="capturable=True"):
            capture(_layered_optimizer(parameters, foreach=foreach))
        with pytest.raises(RuntimeError, match="tensor on the parameters' device"):
            capture(_layered_optimizer(parameters, foreach=foreach, capturable=True))
        on_the_host = _layered_optimizer(parameters, foreach=foreach, capturable=True)
        for group in on_the_host.param_groups:
            group['lr'] = torch.tensor(LR)
        with pytest.raises(RuntimeError, match="tensor on the parameters' device"):
            capture(on_the_host)


def _free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def _sharded_worker(
    rank: int,
    world_size: int,
    port: int,
    foreach: bool,
    distribute_work: bool,
    tensor_rate: bool,
    batch_elements: Optional[int] = None,
) -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
    from torch.distributed.tensor.placement_types import _StridedShard

    if batch_elements is not None:
        optim.muon.BATCH_ELEMENTS = batch_elements
    dist.init_process_group('gloo', init_method=f'tcp://127.0.0.1:{port}', rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh('cpu', (world_size,))
        generator = torch.Generator().manual_seed(0)
        # odd dimensions split unevenly, as FSDP2 does for dimensions not divisible by the world size
        layouts = {
            'even_0': ((48, 32), [Shard(0)]),  # Muon, evenly row-sharded: the batches the ranks can share
            'even_1': ((48, 32), [Shard(0)]),
            'even_2': ((48, 32), [Shard(0)]),
            'rows_0': ((49, 32), [Shard(0)]),  # Muon, batched with rows_1
            'rows_1': ((49, 32), [Shard(0)]),
            'columns': ((32, 49), [Shard(1)]),  # Muon, sharded along the columns
            'replicated': ((24, 24), [Replicate()]),  # Muon
            'plain': ((16, 16), None),  # Muon, not a DTensor, in the same parameter group
            'bias': ((49,), [Shard(0)]),  # AdamW
            'filter': ((9, 4, 3), [Shard(0)]),  # Muon when forced, orthogonalized as (9, 12)
            'flat': ((9, 12), [Shard(0)]),  # Muon when forced, the filter's (rows, columns) in the same group
        }
        full = {name: torch.randn(*shape, generator=generator) for name, (shape, _) in layouts.items()}
        grads = [
            {name: torch.randn(*shape, generator=generator) for name, (shape, _) in layouts.items()} for _ in range(3)
        ]

        def distribute(name, tensor):
            placements = layouts[name][1]
            return tensor.clone() if placements is None else distribute_tensor(tensor.clone(), mesh, placements)

        def optimizer(params):
            forced = [param for name, param in params.items() if name in ('filter', 'flat')]
            others = [param for name, param in params.items() if name not in ('filter', 'flat')]
            rate = torch.tensor(LR, dtype=torch.float64) if tensor_rate else LR
            return Muon(
                [{'params': others}, {'params': forced, 'use_muon': True}],
                lr=rate,
                scale_mode='rms',
                weight_decay=WEIGHT_DECAY,
                foreach=foreach,
                distribute_orthogonalization=distribute_work,
            )

        reference = {name: torch.nn.Parameter(tensor.clone()) for name, tensor in full.items()}
        sharded = {name: torch.nn.Parameter(distribute(name, tensor)) for name, tensor in full.items()}
        opt_ref, opt_sh = optimizer(reference), optimizer(sharded)
        for step, step_grads in enumerate(grads):
            for name in layouts:
                # Skipping gradients changes the Muon batch size and the AdamW step count.
                missing = step == 1 and name in ('bias', 'rows_1', 'even_2')
                reference[name].grad = None if missing else step_grads[name].clone()
                sharded[name].grad = None if missing else distribute(name, step_grads[name])
            opt_ref.step()
            with mock.patch(
                'nemo.core.optim.muon.zeropower_via_newtonschulz5', wraps=zeropower_via_newtonschulz5
            ) as ns:
                opt_sh.step()
            if foreach:
                batches = [call.args[0].size(0) for call in ns.call_args_list if call.args[0].shape[-2:] == (48, 32)]
                count = 2 if step == 1 else 3
                # the bound holds per rank, so two ranks that share the work take twice the matrices per batch
                per_rank = batch_elements // (48 * 32) if batch_elements is not None else count
                per_batch = per_rank * (2 if distribute_work else 1)
                sizes = [min(per_batch, count - start) for start in range(0, count, per_batch)]
                # a batch of one matrix cannot share work
                expected = [(size + 1 - rank) // 2 if distribute_work and size > 1 else size for size in sizes]
                assert batches == expected
        for name, param in sharded.items():
            state = opt_sh.state[param]
            if isinstance(param, DTensor):
                # the momentum and moment buffers stay sharded as their parameter; the step count is a scalar
                buffers = [value for key, value in state.items() if key != 'step']
                assert buffers and all(isinstance(value, DTensor) for value in buffers), name
                param = param.full_tensor()
            _assert_equal_up_to_float32_rounding(param.detach(), reference[name].detach(), len(grads), name)
        # a strided shard (FSDP2 over tensor parallelism on the same dimension) is not a contiguous slice
        strided = torch.nn.Parameter(
            DTensor.from_local(torch.zeros(8, 16), mesh, [_StridedShard(0, split_factor=2)], run_check=False)
        )
        strided.grad = torch.ones_like(strided)
        with pytest.raises(ValueError, match="Shard and Replicate"):
            optimizer({'filter': strided}).step()
    finally:
        dist.destroy_process_group()


def _assert_equal_up_to_float32_rounding(actual: torch.Tensor, expected: torch.Tensor, steps: int, msg: str) -> None:
    # a CPU kernel may round `x + alpha * y` once or twice, depending on the element's place in the tensor,
    # so a shard and the whole tensor may differ by one float32 rounding per step of the tensor's largest value
    rounding = steps * 2**-23
    atol = rounding * float(torch.as_tensor(expected).abs().max())
    torch.testing.assert_close(actual, expected, rtol=rounding, atol=atol, msg=msg)


def _relayout_worker(rank: int, world_size: int, port: int, foreach: bool) -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

    dist.init_process_group('gloo', init_method=f'tcp://127.0.0.1:{port}', rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh('cpu', (world_size,))
        generator = torch.Generator().manual_seed(0)
        shapes = {
            'even': (48, 32),  # Muon
            'uneven': (49, 32),  # Muon, uneven row shards
            'embedding': (49, 16),  # AdamW by the group option
            'bias': (49,),  # AdamW
        }
        full = {name: torch.randn(*shape, generator=generator) for name, shape in shapes.items()}
        grads = [{name: torch.randn(*shape, generator=generator) for name, shape in shapes.items()} for _ in range(5)]

        def optimizer(params):
            return Muon(
                [
                    {'params': [params[name] for name in ('even', 'uneven', 'bias')]},
                    {'params': [params['embedding']], 'use_muon': False},
                ],
                lr=LR,
                weight_decay=WEIGHT_DECAY,
                foreach=foreach,
            )

        def run(opt, params, step_grads, placements=None):
            for grad in step_grads:
                for name, param in params.items():
                    param.grad = (
                        grad[name].clone() if placements is None else distribute_tensor(grad[name], mesh, placements)
                    )
                opt.step()

        def full_tensor(tensor):
            return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor

        for saved, loaded in (([Replicate()], [Shard(0)]), ([Shard(0)], [Replicate()])):
            reference = {name: torch.nn.Parameter(tensor.clone()) for name, tensor in full.items()}
            opt_ref = optimizer(reference)
            run(opt_ref, reference, grads)

            before = {
                name: torch.nn.Parameter(distribute_tensor(tensor, mesh, saved)) for name, tensor in full.items()
            }
            opt_before = optimizer(before)
            run(opt_before, before, grads[:2], saved)
            after = {
                name: torch.nn.Parameter(distribute_tensor(param.detach().full_tensor(), mesh, loaded))
                for name, param in before.items()
            }
            opt_after = optimizer(after)
            opt_after.load_state_dict(copy.deepcopy(opt_before.state_dict()))
            run(opt_after, after, grads[2:], loaded)

            for name, param in after.items():
                msg = f'{saved} -> {loaded}: {name}'
                _assert_equal_up_to_float32_rounding(
                    param.detach().full_tensor(), reference[name].detach(), len(grads), msg
                )
                state, state_ref = opt_after.state[param], opt_ref.state[reference[name]]
                assert state.keys() == state_ref.keys(), msg
                for key, value in state.items():
                    if key != 'step':
                        # the persisted buffers take the parameter's layout
                        assert value.placements == param.placements, msg
                    _assert_equal_up_to_float32_rounding(
                        full_tensor(value), state_ref[key], len(grads), f'{msg} {key}'
                    )

        # a state on another device mesh is not converted
        other_mesh = init_device_mesh('cpu', (1, world_size))
        params = {
            name: torch.nn.Parameter(distribute_tensor(tensor, mesh, [Shard(0)])) for name, tensor in full.items()
        }
        opt = optimizer(params)
        run(opt, params, grads[:1], [Shard(0)])
        moved = {
            name: torch.nn.Parameter(
                distribute_tensor(param.detach().full_tensor(), other_mesh, [Replicate(), Shard(0)])
            )
            for name, param in params.items()
        }
        opt_moved = optimizer(moved)
        opt_moved.load_state_dict(copy.deepcopy(opt.state_dict()))
        for name, param in moved.items():
            param.grad = distribute_tensor(grads[1][name], other_mesh, [Replicate(), Shard(0)])
        with pytest.raises(ValueError, match="device mesh"):
            opt_moved.step()
    finally:
        dist.destroy_process_group()
