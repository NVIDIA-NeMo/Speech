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

"""Pure torch tests: this module must not require an ASR/NeMo runtime."""

import importlib.util
import io
import math
from pathlib import Path

import pytest
import torch

_PATH = Path(__file__).resolve().parents[6] / 'nemo/collections/tts/modules/nemotron_tts/v2/eos_head.py'
_SPEC = importlib.util.spec_from_file_location('nemotron_tts_eos_head', _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
EOSHead = _MODULE.EOSHead
compute_eos_head_loss = _MODULE.compute_eos_head_loss

pytestmark = pytest.mark.unit


def test_shape_and_constructor_prior():
    head = EOSHead(12, hidden_dim=7, initial_probability=0.02)
    assert head(torch.randn(2, 5, 12)).shape == (2, 5)
    assert head(torch.randn(2, 12)).shape == (2,)
    assert head(torch.randn(2, 3, 5, 12)).shape == (2, 3, 5)
    assert head.projection[-1].bias.item() == pytest.approx(math.log(0.02 / 0.98))


def test_pointwise_causality_and_gradient_support():
    torch.manual_seed(6)
    head = EOSHead(8, hidden_dim=5)
    hidden = torch.randn(2, 6, 8, requires_grad=True)
    baseline = head(hidden)
    perturbed = hidden.detach().clone()
    perturbed[:, 3:] += torch.randn_like(perturbed[:, 3:]) * 20.0
    torch.testing.assert_close(head(perturbed)[:, :3], baseline[:, :3], rtol=0, atol=0)
    baseline[:, 2].sum().backward()
    assert hidden.grad[:, 2].abs().sum() > 0
    assert torch.count_nonzero(hidden.grad[:, :2]) == 0
    assert torch.count_nonzero(hidden.grad[:, 3:]) == 0


def test_masked_bce_and_gradient_match_independent_reference():
    values = [[-1.5, 0.7, 3.2, -0.3], [2.1, -4.0, 0.2, 9.0]]
    actual_logits = torch.tensor(values, requires_grad=True)
    reference_logits = torch.tensor(values, requires_grad=True)
    targets = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1]])
    mask = torch.tensor([[True, False, True, True], [True, True, False, False]])
    loss, metrics = compute_eos_head_loss(actual_logits, targets, mask, pos_weight=3.5)
    # Stable softplus, independently written rather than calling the BCE kernel.
    chosen = reference_logits[mask]
    chosen_targets = targets[mask]
    signed = torch.where(chosen_targets.bool(), -chosen, chosen)
    per_frame = torch.log1p(torch.exp(-signed.abs())) + signed.clamp_min(0)
    weights = torch.where(chosen_targets.bool(), 3.5, 1.0)
    reference = (per_frame * weights).mean()
    actual_grad = torch.autograd.grad(loss, actual_logits)[0]
    reference_grad = torch.autograd.grad(reference, reference_logits)[0]
    torch.testing.assert_close(loss, reference)
    torch.testing.assert_close(actual_grad, reference_grad)
    assert torch.count_nonzero(actual_grad[~mask]) == 0
    assert metrics['valid_frames'].item() == 5
    assert metrics['positive_frames'].item() == 3
    assert metrics['negative_frames'].item() == 2
    torch.testing.assert_close(metrics['loss_sum'], 3.5 * metrics['positive_loss_sum'] + metrics['negative_loss_sum'])
    for metric in metrics.values():
        assert metric.ndim == 0
        assert not metric.requires_grad


def test_ignored_nonfinite_entries_do_not_contaminate_loss_or_gradients():
    logits = torch.tensor([[0.2, float('nan'), float('inf')]], requires_grad=True)
    targets = torch.tensor([[1.0, -100.0, float('nan')]])
    mask = torch.tensor([[True, False, False]])
    loss, metrics = compute_eos_head_loss(logits, targets, mask, pos_weight=2)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 0] < 0
    assert torch.count_nonzero(logits.grad[~mask]) == 0
    assert metrics['valid_frames'].item() == 1


def test_all_ignored_is_connected_zero_for_every_head_parameter():
    head = EOSHead(8, hidden_dim=5)
    logits = head(torch.randn(2, 4, 8))
    targets = torch.full_like(logits, -100)
    loss, metrics = compute_eos_head_loss(logits, targets, torch.zeros_like(logits, dtype=torch.bool))
    assert loss.dtype == torch.float32
    assert loss.item() == 0.0
    loss.backward()
    for parameter in head.parameters():
        assert parameter.grad is not None
        assert torch.count_nonzero(parameter.grad) == 0
    assert all(value.item() == 0 for value in metrics.values())


@pytest.mark.parametrize('target', [0.0, 1.0])
def test_extreme_logits_and_single_class_batches_are_finite(target):
    logits = torch.tensor([[-100.0, 100.0]], requires_grad=True)
    loss, metrics = compute_eos_head_loss(
        logits, torch.full_like(logits, target), torch.ones_like(logits, dtype=torch.bool)
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()
    assert all(torch.isfinite(value) for value in metrics.values())


def test_loss_is_fp32_under_bfloat16_autocast():
    head = EOSHead(8, hidden_dim=5)
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        logits = head(torch.randn(2, 4, 8))
        assert logits.dtype == torch.bfloat16
        loss, _ = compute_eos_head_loss(logits, torch.zeros_like(logits), torch.ones_like(logits, dtype=torch.bool))
    assert loss.dtype == torch.float32
    loss.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in head.parameters())


def test_configured_threshold_counts():
    probabilities = torch.tensor([0.95, 0.9, 0.7, 0.2, 0.99])
    logits = torch.logit(probabilities)
    targets = torch.tensor([1, 0, 1, 0, 0])
    valid = torch.tensor([True, True, True, True, False])
    _, metrics = compute_eos_head_loss(logits, targets, valid, threshold=0.8)
    assert metrics['true_positives'].item() == 1
    assert metrics['false_positives'].item() == 1
    assert metrics['false_negatives'].item() == 1


def test_detachment_is_controlled_by_caller_and_preserves_head_training():
    head = EOSHead(8, hidden_dim=5)
    hidden = torch.randn(2, 4, 8, requires_grad=True)
    head(hidden.detach()).sum().backward()
    assert hidden.grad is None
    assert all(parameter.grad is not None for parameter in head.parameters())
    head.zero_grad(set_to_none=True)
    head(hidden).sum().backward()
    assert hidden.grad is not None and hidden.grad.abs().sum() > 0


def test_bias_can_train_and_checkpoint_restore_preserves_it():
    head = EOSHead(8, hidden_dim=5, initial_probability=0.02)
    optimizer = torch.optim.SGD(head.parameters(), lr=0.05)
    hidden = torch.randn(2, 4, 8)
    bias_before = head.projection[-1].bias.detach().clone()
    logits = head(hidden)
    loss, _ = compute_eos_head_loss(logits, torch.ones_like(logits), torch.ones_like(logits, dtype=torch.bool))
    loss.backward()
    optimizer.step()
    assert head.projection[-1].bias.item() > bias_before.item()
    serialized = io.BytesIO()
    torch.save(head.state_dict(), serialized)
    serialized.seek(0)
    restored = EOSHead(8, hidden_dim=5, initial_probability=0.3)
    restored.load_state_dict(torch.load(serialized, weights_only=True), strict=True)
    torch.testing.assert_close(restored(hidden), head(hidden), rtol=0, atol=0)
    assert restored.projection[-1].bias.item() == head.projection[-1].bias.item()


@pytest.mark.parametrize('kwargs', [{'input_dim': 0}, {'input_dim': 8, 'hidden_dim': -1}, {'input_dim': True}])
def test_invalid_dimensions(kwargs):
    with pytest.raises(ValueError):
        EOSHead(**kwargs)


@pytest.mark.parametrize('value', [0, 1, -0.1, float('nan'), float('inf'), True])
def test_invalid_initial_probability(value):
    with pytest.raises(ValueError):
        EOSHead(8, initial_probability=value)


@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf'), True])
def test_invalid_positive_weight(value):
    with pytest.raises(ValueError):
        compute_eos_head_loss(torch.zeros(2), torch.zeros(2), torch.ones(2, dtype=torch.bool), pos_weight=value)


@pytest.mark.parametrize('value', [0, 1, float('nan'), float('inf')])
def test_invalid_threshold(value):
    with pytest.raises(ValueError):
        compute_eos_head_loss(torch.zeros(2), torch.zeros(2), torch.ones(2, dtype=torch.bool), threshold=value)


def test_shape_validation():
    with pytest.raises(ValueError, match='equal shapes'):
        compute_eos_head_loss(torch.zeros(2, 3), torch.zeros(2), torch.ones(2, 3, dtype=torch.bool))
    with pytest.raises(ValueError, match='hidden shape'):
        EOSHead(8)(torch.zeros(8))
    with pytest.raises(ValueError, match='hidden shape'):
        EOSHead(8)(torch.zeros(2, 7))
