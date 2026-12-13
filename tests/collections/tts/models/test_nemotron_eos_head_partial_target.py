# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep EOS-head targets compatible with native ANY-codebook EOS semantics.

Normal ground-truth EOS injection fills every acoustic bank. That usual invariant
is not a requirement for recognizing an existing public EOS marker: the native
packing/timestamp and inference stopping paths recognize EOS in any bank. This
test executes the actual production loss method and verifies that compatibility,
while keeping USER/padding eligibility and detached inputs independent of it.
"""

import ast
import copy
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[4]
MODEL_PATH = ROOT / 'nemo/collections/tts/models/nemotron_tts/v2/model.py'
HEAD_PATH = ROOT / 'nemo/collections/tts/modules/nemotron_tts/v2/eos_head.py'
SPEC = importlib.util.spec_from_file_location('nemotron_eos_partial_target_head', HEAD_PATH)
HEAD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HEAD)


def _native_compute_loss():
    tree = ast.parse(MODEL_PATH.read_text(encoding='utf-8'))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'NemotronTTSModel')
    method = next(
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == '_compute_eos_head_loss'
    )
    module = ast.Module(body=[copy.deepcopy(method)], type_ignores=[])
    namespace = dict(torch=torch, math=math, compute_eos_head_loss=HEAD.compute_eos_head_loss)
    exec(compile(ast.fix_missing_locations(module), str(MODEL_PATH), 'exec'), namespace)
    return namespace['_compute_eos_head_loss']


def test_native_partial_and_full_bank_eos_targets_keep_masks_and_detachment():
    torch.manual_seed(8)
    head = HEAD.EOSHead(8, hidden_dim=5)
    with torch.no_grad():
        head.projection[-1].bias.fill_(4.0)  # Every eligible frame is predicted positive for clear counts.
    model = SimpleNamespace(
        audio_eos_id=97,
        codebook_size=90,
        eos_head=head,
        eos_head_config=dict(detach_inputs=True, pos_weight=20.0, threshold=0.5),
    )
    hidden = torch.randn(2, 6, 8, requires_grad=True)
    audio_targets = torch.full((2, 16, 6), 7, dtype=torch.long)
    audio_targets[0, 5, 1] = 97  # Partial-bank public EOS is the first valid endpoint.
    audio_targets[0, :, 4] = 97  # All-bank public EOS is a later valid endpoint.
    audio_targets[0, :, 5] = 97  # EOS in padding remains excluded by target length.
    audio_targets[1, 9, 2] = 97  # A marker inside USER remains excluded by the AGENT mask.
    lengths = torch.tensor([5, 6])
    agent_mask = torch.tensor([[True, True, True, True, True, True], [True, True, False, False, True, False]])
    original_targets = audio_targets.clone()
    original_mask = agent_mask.clone()
    loss, logits, targets, valid, metrics = _native_compute_loss()(
        model, hidden, audio_targets, lengths, agent_mask=agent_mask, acoustic_loss_mask=torch.tensor([True, True])
    )

    expected_targets = torch.tensor(
        [[False, True, False, False, True, True], [False, False, True, False, False, False]]
    )
    expected_valid = torch.tensor([[True, True, True, True, True, False], [True, True, False, False, True, False]])
    assert torch.equal(targets, expected_targets)
    assert torch.equal(valid, expected_valid)
    assert targets[0, 1] and targets[0, 4]  # Partial and full banks have the same EOS meaning.
    assert targets[1, 2] and not valid[1, 2]  # Label recognition does not bypass USER masking.
    assert valid[0, 0] and not targets[0, 0]  # The eligible pre-EOS frame remains a negative.
    assert torch.equal(audio_targets, original_targets) and torch.equal(agent_mask, original_mask)
    assert logits.shape == (2, 6) and loss.dtype == torch.float32
    assert metrics['valid_frames'].item() == 8
    assert metrics['positive_frames'].item() == 2
    assert metrics['negative_frames'].item() == 6
    assert metrics['true_positives'].item() == 2
    assert metrics['false_positives'].item() == 6
    assert metrics['false_negatives'].item() == 0
    assert metrics['first_end_frames'].item() == 1 and metrics['first_end_hits'].item() == 1
    assert metrics['later_end_frames'].item() == 1 and metrics['later_end_hits'].item() == 1
    loss.backward()
    assert hidden.grad is None
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in head.parameters())
    assert any(torch.count_nonzero(parameter.grad) > 0 for parameter in head.parameters())
