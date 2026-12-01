# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import safetensors
import torch
from safetensors.torch import save_file

from nemo.collections.tts.models.nemotron_tts.v2.base import NemotronTTSBase
from nemo.collections.tts.modules.nemotron_h_decoder import NemotronHConfig, NemotronHModel


pytestmark = pytest.mark.unit


@pytest.mark.parametrize('sharded', [False, True])
def test_restores_complete_backbone_without_loading_text_tables(tmp_path, monkeypatch, sharded):
    source = _decoder('ME*')
    target = _decoder('ME*')
    weights = _checkpoint(tmp_path, source, sharded=sharded)
    reads = _track_tensor_reads(monkeypatch)

    report = _restore(target, tmp_path)

    for key, actual in target.state_dict().items():
        torch.testing.assert_close(actual, weights['backbone.' + key].to(actual.dtype), rtol=0, atol=0)
    expected = sum(parameter.numel() for parameter in target.parameters())
    assert report['loaded_parameters'] == report['total_parameters'] == expected
    assert report['loaded_tensors'] == len(target.state_dict())
    assert report['dropped_source_parameters'] == 0
    assert not any('embeddings.' in key or key.startswith('lm_head.') for key in reads)


def test_prunes_wrapper_experts_and_matching_router_rows(tmp_path, monkeypatch):
    source = _decoder('ME*', experts=4)
    target = _decoder('ME*', experts=2, top_k=1)
    weights = _checkpoint(tmp_path, source, wrapper=True, sharded=True)
    reads = _track_tensor_reads(monkeypatch)
    selected = [3, 1]

    report = _restore(target, tmp_path, expert_indices=selected)

    prefix = 'language_model.backbone.'
    for target_key, actual in target.state_dict().items():
        source_key = target_key
        if '.experts.' in target_key:
            before, after = target_key.split('.experts.', 1)
            target_index, tail = after.split('.', 1)
            source_key = f'{before}.experts.{selected[int(target_index)]}.{tail}'
        expected = weights[prefix + source_key]
        if target_key.endswith(('gate.weight', 'gate.e_score_correction_bias')):
            expected = expected[selected]
        torch.testing.assert_close(actual, expected.to(actual.dtype), rtol=0, atol=0)
    target_parameters = sum(parameter.numel() for parameter in target.parameters())
    source_parameters = sum(parameter.numel() for parameter in source.parameters())
    assert report['loaded_parameters'] == target_parameters
    assert report['dropped_source_parameters'] == source_parameters - target_parameters
    assert not any('.experts.0.' in key or '.experts.2.' in key for key in reads)
    assert not any(key.startswith(('vision_model.', 'sound_model.')) for key in reads)


def test_restores_hf_snapshot_with_shards_linked_to_sibling_blobs(tmp_path):
    source = _decoder('ME*')
    target = _decoder('ME*')
    snapshot = tmp_path / 'snapshot'
    snapshot.mkdir()
    weights = _checkpoint(snapshot, source, sharded=True)
    blobs = tmp_path / 'blobs'
    blobs.mkdir()
    for shard in snapshot.glob('*.safetensors'):
        blob = blobs / shard.name
        shard.rename(blob)
        try:
            shard.symlink_to(blob)
        except OSError as error:
            pytest.skip(f'The filesystem does not support shard symlinks: {error}')

    report = _restore(target, snapshot)

    assert report['loaded_parameters'] == sum(parameter.numel() for parameter in target.parameters())
    for key, actual in target.state_dict().items():
        torch.testing.assert_close(actual, weights['backbone.' + key].to(actual.dtype), rtol=0, atol=0)


@pytest.mark.parametrize('path_kind', ['absolute', 'parent'])
def test_index_rejects_unsafe_shard_paths_without_changing_weights(tmp_path, path_kind):
    source = _decoder('ME*')
    target = _decoder('ME*')
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    _checkpoint(checkpoint, source, sharded=True)
    index_path = checkpoint / 'model.safetensors.index.json'
    index = json.loads(index_path.read_text())
    original_name = next(iter(index['weight_map'].values()))
    outside = tmp_path / 'outside.safetensors'
    (checkpoint / original_name).rename(outside)
    unsafe_name = str(outside) if path_kind == 'absolute' else '../outside.safetensors'
    index['weight_map'] = {
        key: unsafe_name if value == original_name else value for key, value in index['weight_map'].items()
    }
    index_path.write_text(json.dumps(index))
    before = {key: value.clone() for key, value in target.state_dict().items()}

    with pytest.raises(ValueError, match='outside checkpoint_dir'):
        _restore(target, checkpoint)

    for key, actual in target.state_dict().items():
        torch.testing.assert_close(actual, before[key], rtol=0, atol=0)


def test_maps_selected_layers_and_shared_experts_to_dense_ffns(tmp_path):
    source = _decoder('ME*ME*')
    target = _decoder('M-*')
    weights = _checkpoint(tmp_path, source, sharded=True)
    selected = [0, 1, 5]

    _restore(target, tmp_path, layer_indices=selected, use_shared_experts=True)

    for target_key, actual in target.state_dict().items():
        source_key = target_key
        if target_key.startswith('layers.'):
            _, layer, tail = target_key.split('.', 2)
            source_key = f'layers.{selected[int(layer)]}.{tail}'
            if int(layer) == 1 and tail.startswith('mixer.'):
                source_key = source_key.replace('.mixer.', '.mixer.shared_experts.', 1)
        expected = weights['backbone.' + source_key]
        torch.testing.assert_close(actual, expected.to(actual.dtype), rtol=0, atol=0)


@pytest.mark.parametrize('problem', ['missing', 'shape'])
def test_invalid_checkpoint_does_not_partially_update_model(tmp_path, problem):
    source = _decoder('ME*')
    target = _decoder('ME*')
    weights = _checkpoint(tmp_path, source)
    key = 'backbone.norm_f.weight'
    if problem == 'missing':
        del weights[key]
    else:
        weights[key] = weights[key][:-1].clone()
    save_file(weights, tmp_path / 'model.safetensors')
    before = {key: value.clone() for key, value in target.state_dict().items()}

    with pytest.raises(ValueError):
        _restore(target, tmp_path)

    for key, actual in target.state_dict().items():
        torch.testing.assert_close(actual, before[key], rtol=0, atol=0)


@pytest.mark.parametrize('indices', [[0, 0], [4, 1], [-1, 1], [0]])
def test_invalid_expert_selection_is_rejected(tmp_path, indices):
    source = _decoder('ME*', experts=4)
    target = _decoder('ME*', experts=2, top_k=1)
    _checkpoint(tmp_path, source)

    with pytest.raises(ValueError):
        _restore(target, tmp_path, expert_indices=indices)


@pytest.mark.parametrize('indices', [[0, 0, 5], [0, 1, 6], [0, 1], [0, 2, 1]])
def test_invalid_layer_selection_is_rejected(tmp_path, indices):
    source = _decoder('ME*ME*')
    target = _decoder('M-*')
    _checkpoint(tmp_path, source)

    with pytest.raises(ValueError):
        _restore(target, tmp_path, layer_indices=indices, use_shared_experts=True)


@pytest.mark.parametrize('setting,value', [('mlp_hidden_act', 'relu'), ('n_groups', 1), ('head_dim', 4)])
def test_configuration_mismatch_is_rejected_before_weights_change(tmp_path, setting, value):
    source = _decoder('ME*')
    target = _decoder('ME*')
    _checkpoint(tmp_path, source)
    config_path = tmp_path / 'config.json'
    config = json.loads(config_path.read_text())
    config[setting] = value
    config_path.write_text(json.dumps(config))
    before = {key: tensor.clone() for key, tensor in target.state_dict().items()}

    with pytest.raises(ValueError):
        _restore(target, tmp_path)

    for key, actual in target.state_dict().items():
        torch.testing.assert_close(actual, before[key], rtol=0, atol=0)


def test_restored_dense_backbone_can_train(tmp_path):
    source = _decoder('ME*')
    target = _decoder('M-*')
    _checkpoint(tmp_path, source)
    _restore(target, tmp_path, use_shared_experts=True)
    target.train()

    hidden_states = torch.randn(2, 5, target.config.hidden_size, requires_grad=True)
    output = target(inputs_embeds=hidden_states).last_hidden_state
    output.square().mean().backward()

    assert torch.isfinite(output).all()
    assert hidden_states.grad is not None
    assert torch.isfinite(hidden_states.grad).all()
    assert all(parameter.grad is not None for parameter in target.parameters())


def _decoder(pattern, *, experts=4, top_k=2):
    config = NemotronHConfig(
        hidden_size=16,
        vocab_size=8,
        num_hidden_layers=len(pattern),
        hybrid_override_pattern=pattern,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        mamba_num_heads=4,
        mamba_head_dim=4,
        ssm_state_size=4,
        n_groups=2,
        intermediate_size=16,
        n_routed_experts=experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=8,
        moe_shared_expert_intermediate_size=16,
        residual_in_fp32=False,
    )
    decoder = NemotronHModel(config)
    decoder.set_input_embeddings(None)
    return decoder


def _checkpoint(path, decoder, *, wrapper=False, sharded=False):
    config = asdict(decoder.config)
    if wrapper:
        config = {'llm_config': config, 'architectures': ['NemotronH_Nano_VL_V2']}
    (path / 'config.json').write_text(json.dumps(config))
    prefix = 'language_model.backbone.' if wrapper else 'backbone.'
    weights = {}
    for index, (key, value) in enumerate(decoder.state_dict().items()):
        dtype = torch.float32 if key.endswith('e_score_correction_bias') else torch.bfloat16
        weights[prefix + key] = torch.full(value.shape, (index + 1) / 128, dtype=dtype)
    weights[prefix + 'embeddings.weight'] = torch.ones(8, decoder.config.hidden_size, dtype=torch.bfloat16)
    weights['lm_head.weight'] = torch.ones(8, decoder.config.hidden_size, dtype=torch.bfloat16)
    if wrapper:
        weights['vision_model.projection.weight'] = torch.ones(4, 4)
        weights['sound_model.projection.weight'] = torch.ones(4, 4)
    if sharded:
        items = list(weights.items())
        shards = [dict(items[::2]), dict(items[1::2])]
        mapping = {}
        for index, shard in enumerate(shards, 1):
            name = f'model-{index:05d}-of-00002.safetensors'
            save_file(shard, path / name)
            mapping.update({key: name for key in shard})
        (path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': mapping}))
    else:
        save_file(weights, path / 'model.safetensors')
    return weights


def _restore(decoder, path, **options):
    return NemotronTTSBase.restore_from_text_pretrained_checkpoint(SimpleNamespace(decoder=decoder), path, **options)


def _track_tensor_reads(monkeypatch):
    original = safetensors.safe_open
    reads = []

    class Reader:
        def __init__(self, *args, **kwargs):
            self.reader = original(*args, **kwargs)

        def __enter__(self):
            self.reader.__enter__()
            return self

        def __exit__(self, *args):
            return self.reader.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self.reader, name)

        def get_tensor(self, key):
            reads.append(key)
            return self.reader.get_tensor(key)

    monkeypatch.setattr(safetensors, 'safe_open', Reader)
    return reads
