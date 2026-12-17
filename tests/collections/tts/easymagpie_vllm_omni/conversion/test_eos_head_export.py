# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import convert_to_vllm as converter
import pytest
import torch
from easymagpie_vllm_omni.eos_head import EOSHead


def test_converter_preserves_every_trained_head_tensor():
    state = {'eos_head.' + name: value for name, value in EOSHead(6, 3).state_dict().items()}
    exported = converter.select_weights(state, 6, torch.float32)
    for name, expected in state.items():
        torch.testing.assert_close(exported[name], expected, rtol=0, atol=0)


def test_partial_head_export_fails_instead_of_silently_dropping_stop_weights():
    with pytest.raises(ValueError, match='six native tensors'):
        converter.select_weights({'eos_head.norm.weight': torch.ones(6)}, 6, torch.float32)


def test_older_native_loader_can_recover_only_the_trained_head_from_supplied_checkpoint(tmp_path):
    state = {'eos_head.' + name: value for name, value in EOSHead(6, 3).state_dict().items()}
    path = tmp_path / 'model_only.ckpt'
    torch.save({'state_dict': {**state, 'decoder.unrelated.weight': torch.zeros(2)}}, path)
    restored = converter.restore_checkpoint_eos_head(SimpleNamespace(checkpoint_file=path, nemo_file=None))
    assert restored.keys() == state.keys()
    for name, expected in state.items():
        torch.testing.assert_close(restored[name], expected, rtol=0, atol=0)
