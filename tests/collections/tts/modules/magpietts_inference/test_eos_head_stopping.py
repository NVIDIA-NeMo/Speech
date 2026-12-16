# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the production EOS evaluation controls without loading TTS models.

Only external tokenizer/model construction is substituted. The CLI, inference
configuration, runner constructors, stopping configuration and checkpoint-loading
methods are compiled from their production AST, so tests remain CPU-only and do
not import NeMo's optional ASR or synthesis dependencies.
"""

import abc
import argparse
import ast
import copy
import logging
import math
import numbers
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple, Union

import pytest
import torch

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[5]
INFERENCE = ROOT / 'nemo/collections/tts/modules/magpietts_inference/inference.py'
UTILS = ROOT / 'nemo/collections/tts/modules/magpietts_inference/utils.py'
BASE = ROOT / 'nemo/collections/tts/models/nemotron_tts/v2/base.py'


@dataclass
class _Parameters:
    temperature: float = 0.5
    topk: int = 10
    cfg_scale: float = 2.5

    @classmethod
    def from_dict(cls, values):
        return cls(**values)


def _with_helpers(tree, roots):
    """Include actual helpers, including callbacks passed as CLI argument types."""
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    selected = {}
    pending = list(roots)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.FunctionDef):
            if node.name in selected:
                continue
            selected[node.name] = node
        for reference in ast.walk(node):
            if isinstance(reference, ast.Name) and isinstance(reference.ctx, ast.Load) and reference.id in functions:
                pending.append(functions[reference.id])
    return [copy.deepcopy(node) for node in selected.values()]


def _native_namespace():
    tree = ast.parse(INFERENCE.read_text(encoding='utf8'))
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    configs = [
        copy.deepcopy(classes[name])
        for name in [
            'BaseInferenceConfig',
            'MagpieInferenceConfig',
            'EasyMagpieInferenceConfig',
            'EasyMagpieMultiturnUserAudioInferenceConfig',
        ]
    ]
    roots = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == '_configure_eos_head_stopping'
    ]
    assert len(roots) == 1, 'The production EOS configuration helper disappeared'
    selected = _with_helpers(tree, roots + configs) + configs
    for name in ['BaseInferenceRunner', 'EasyMagpieInferenceRunner', 'EasyMagpieMultiturnUserAudioInferenceRunner']:
        cls = copy.deepcopy(classes[name])
        cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == '__init__']
        assert len(cls.body) == 1, f'Production constructor disappeared: {name}'
        selected.append(cls)
    namespace = dict(
        abc=abc,
        argparse=argparse,
        dataclass=dataclass,
        field=field,
        fields=fields,
        math=math,
        numbers=numbers,
        os=os,
        logging=logging,
        torch=torch,
        Mapping=Mapping,
        Any=Any,
        Dict=Dict,
        List=List,
        Optional=Optional,
        Tuple=Tuple,
        Union=Union,
        EasyModelInferenceParameters=_Parameters,
        ModelInferenceParameters=_Parameters,
    )
    module = ast.Module(
        body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)] + selected,
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(INFERENCE), 'exec'), namespace)
    namespace['BaseInferenceRunner']._configure_tokenizer = lambda self: None

    utility_tree = ast.parse(UTILS.read_text(encoding='utf8'))
    names = {
        '_add_easy_magpie_args',
        '_build_easy_magpie_config',
        '_build_inference_params_from_args',
        '_build_magpie_config',
    }
    utility_roots = [node for node in utility_tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in utility_roots} == names
    namespace.update(
        easymagpie_inference_parameters_v1=_Parameters,
        easymagpie_inference_parameters_v2=_Parameters,
    )
    module = ast.Module(
        body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)]
        + _with_helpers(utility_tree, utility_roots),
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(UTILS), 'exec'), namespace)
    return namespace


@pytest.fixture(scope='module')
def native():
    return _native_namespace()


def _model(version='v2', restored=True):
    return SimpleNamespace(
        cfg={'model_type': version},
        use_eos_head=True,
        eos_head=torch.nn.Linear(4, 1),
        eos_head_config={'use_for_stopping': True, 'threshold': 0.9, 'detach_inputs': True},
        _eos_head_weights_restored=restored,
    )


def _parser(native):
    parser = argparse.ArgumentParser()
    native['_add_easy_magpie_args'](parser)
    parser.set_defaults(batch_size=1, use_cfg=False, use_local_transformer=False, tokenizer_name='nemotron_nano_30b')
    return parser


def test_default_disables_a_checkpoint_that_saved_head_stopping_enabled(native):
    model = _model()
    head = model.eos_head
    state = copy.deepcopy(head.state_dict())
    native['_configure_eos_head_stopping'](model, native['EasyMagpieInferenceConfig']())
    assert model.eos_head_config['use_for_stopping'] is False
    assert model.use_eos_head is True and model.eos_head is head
    for name, value in state.items():
        torch.testing.assert_close(head.state_dict()[name], value, rtol=0, atol=0)


@pytest.mark.parametrize('enabled', [False, True])
def test_runtime_setting_updates_the_actual_cached_dictionary(native, enabled):
    model = _model()
    config = native['EasyMagpieInferenceConfig'](eos_head_stopping=enabled, eos_head_threshold=0.73)
    native['_configure_eos_head_stopping'](model, config)
    assert model.eos_head_config['use_for_stopping'] is enabled
    assert model.eos_head_config['threshold'] == pytest.approx(0.73)
    assert model.eos_head_config['detach_inputs'] is True


@pytest.mark.parametrize(
    'runner_name,config_name',
    [
        ('EasyMagpieInferenceRunner', 'EasyMagpieInferenceConfig'),
        ('EasyMagpieMultiturnUserAudioInferenceRunner', 'EasyMagpieMultiturnUserAudioInferenceConfig'),
    ],
)
@pytest.mark.parametrize('enabled', [False, True])
def test_both_real_runner_constructors_apply_the_switch(native, runner_name, config_name, enabled):
    model = _model()
    config = native[config_name](batch_size=1, eos_head_stopping=enabled, eos_head_threshold=0.68)
    runner = native[runner_name](model, config)
    assert runner.model is model
    assert model.eos_head_config['use_for_stopping'] is enabled
    assert model.eos_head_config['threshold'] == pytest.approx(0.68)


@pytest.mark.parametrize('version', ['v1', 'v3'])
def test_unsupported_model_version_rejects_enabling(native, version):
    with pytest.raises(ValueError, match='EOS|eos|V2|v2'):
        config = native['EasyMagpieInferenceConfig'](eos_head_stopping=True)
        native['_configure_eos_head_stopping'](_model(version), config)


def test_default_off_supports_old_models_without_an_eos_head(native):
    model = SimpleNamespace(cfg={'model_type': 'v1'})
    native['EasyMagpieInferenceRunner'](model, native['EasyMagpieInferenceConfig']())
    assert not hasattr(model, 'eos_head')


@pytest.mark.parametrize('missing', ['use_eos_head', 'eos_head', 'eos_head_config'])
def test_enabled_head_requires_real_native_head_support(native, missing):
    model = _model()
    delattr(model, missing)
    with pytest.raises(ValueError, match='EOS|eos|head|checkpoint'):
        native['_configure_eos_head_stopping'](model, native['EasyMagpieInferenceConfig'](eos_head_stopping=True))


@pytest.mark.parametrize('value', [None, False])
def test_initialized_but_unrestored_head_cannot_enable_stopping(native, value):
    model = _model(restored=value)
    with pytest.raises(ValueError, match='checkpoint|weights|restor'):
        native['_configure_eos_head_stopping'](model, native['EasyMagpieInferenceConfig'](eos_head_stopping=True))


def test_missing_restored_weights_marker_is_rejected_only_when_enabled(native):
    model = _model()
    del model._eos_head_weights_restored
    native['_configure_eos_head_stopping'](model, native['EasyMagpieInferenceConfig']())
    assert model.eos_head_config['use_for_stopping'] is False
    with pytest.raises(ValueError, match='checkpoint|weights|restor'):
        native['_configure_eos_head_stopping'](model, native['EasyMagpieInferenceConfig'](eos_head_stopping=True))


@pytest.mark.parametrize('config_name', ['EasyMagpieInferenceConfig', 'EasyMagpieMultiturnUserAudioInferenceConfig'])
@pytest.mark.parametrize('value', [0.0, 1.0, -0.01, 1.01, math.nan, math.inf, -math.inf, None, '0.5', True])
def test_config_rejects_invalid_eos_thresholds(native, config_name, value):
    with pytest.raises((ValueError, TypeError), match='threshold'):
        native[config_name](eos_head_threshold=value)


@pytest.mark.parametrize('value', [None, 0, 1, 'true'])
def test_config_rejects_non_boolean_stopping_switch(native, value):
    with pytest.raises((ValueError, TypeError), match='eos_head_stopping'):
        native['EasyMagpieInferenceConfig'](eos_head_stopping=value)


def test_disabled_identifier_preserves_baseline_names(native):
    config = native['EasyMagpieInferenceConfig']()
    assert config.eos_head_stopping is False
    assert config.eos_head_threshold == pytest.approx(0.5)
    assert config.build_identifier() == 'Temp0.5_Topk10_Cfg_False_2.5_LT_False_Phoneme_gt_argmax'
    multi = native['EasyMagpieMultiturnUserAudioInferenceConfig']()
    assert multi.build_identifier() == config.build_identifier() + '_MTUserAudio_MaxTurns6'


@pytest.mark.parametrize('config_name', ['EasyMagpieInferenceConfig', 'EasyMagpieMultiturnUserAudioInferenceConfig'])
def test_enabled_identifiers_separate_thresholds_and_baseline_cache(native, config_name):
    off = native[config_name]().build_identifier()
    on = native[config_name](eos_head_stopping=True, eos_head_threshold=0.5).build_identifier()
    nearby = native[config_name](eos_head_stopping=True, eos_head_threshold=0.50000001).build_identifier()
    assert len({off, on, nearby}) == 3
    assert 'EOSHeadTrue_Threshold0.5' in on
    if config_name == 'EasyMagpieMultiturnUserAudioInferenceConfig':
        assert on.endswith('_MTUserAudio_MaxTurns6')


@pytest.mark.parametrize(
    'flags,enabled,threshold',
    [
        ([], False, 0.5),
        (['--eos_head_stopping'], True, 0.5),
        (['--no-eos_head_stopping'], False, 0.5),
        (['--eos_head_stopping', '--eos_head_threshold', '0.73'], True, 0.73),
        (['--eos_head_stopping', '--no-eos_head_stopping', '--eos_head_threshold', '0.25'], False, 0.25),
    ],
)
@pytest.mark.parametrize('mode', ['single_turn', 'multiturn_user_audio'])
def test_cli_switches_reach_version_specific_inference_config(native, flags, enabled, threshold, mode):
    args = _parser(native).parse_args(['--easy_magpie_inference_mode', mode] + flags)
    config = native['_build_easy_magpie_config'](args, model_type='v2')
    assert config.eos_head_stopping is enabled
    assert config.eos_head_threshold == pytest.approx(threshold)
    if mode == 'multiturn_user_audio':
        assert isinstance(config, native['EasyMagpieMultiturnUserAudioInferenceConfig'])


@pytest.mark.parametrize('value', ['0', '1', '-0.2', '1.2', 'nan', 'inf', '-inf', 'nonsense'])
def test_cli_rejects_invalid_threshold_before_model_loading(native, value):
    with pytest.raises(SystemExit):
        _parser(native).parse_args(['--eos_head_threshold=' + value])


def test_encoder_decoder_evaluation_rejects_enabling_native_eos_head(native):
    args = SimpleNamespace(eos_head_stopping=True)
    with pytest.raises(ValueError, match='EOS|eos|easy_magpie|decoder'):
        native['_build_magpie_config'](args)


def _native_restore_class():
    tree = ast.parse(BASE.read_text(encoding='utf8'))
    source = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'NemotronTTSBase')
    methods = [
        copy.deepcopy(node)
        for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name == 'load_state_dict'
    ]
    assert len(methods) == 1
    cls = ast.ClassDef(
        name='NativeRestore',
        bases=[ast.Name(id='_Parent', ctx=ast.Load())],
        keywords=[],
        body=methods,
        decorator_list=[],
    )
    module = ast.Module(
        body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), cls],
        type_ignores=[],
    )
    namespace = dict(
        _Parent=torch.nn.Module,
        torch=torch,
        logging=logging,
        check_text_embedding_matches_tokenizer=lambda *args, **kwargs: None,
    )
    exec(compile(ast.fix_missing_locations(module), str(BASE), 'exec'), namespace)
    return namespace['NativeRestore']


def _restore_model():
    model = _native_restore_class()()
    model.eos_head = torch.nn.Linear(4, 1)
    model.synthesis = torch.nn.Linear(4, 4)
    model.use_eos_head = True
    model._eos_head_weights_restored = False
    model.tokenizer = None
    model.cfg = {'model_type': 'v2'}
    model._get_state_dict_keys_to_exclude = lambda: []
    return model


@pytest.mark.parametrize('strict', [False, True])
def test_restoration_marker_requires_all_actual_eos_weights(strict):
    model = _restore_model()
    state = copy.deepcopy(model.state_dict())
    model.load_state_dict(state, strict=strict)
    assert model._eos_head_weights_restored is True
    assert '_eos_head_weights_restored' not in model.state_dict()


def test_loading_old_checkpoint_clears_a_previous_eos_restoration_marker():
    model = _restore_model()
    state = copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    assert model._eos_head_weights_restored is True
    old = {key: value for key, value in state.items() if not key.startswith('eos_head.')}
    model.load_state_dict(old)
    assert model._eos_head_weights_restored is False


@pytest.mark.parametrize('bad_load', ['missing_bias', 'wrong_shape', 'later_child_failure'])
def test_failed_or_partial_loading_never_marks_eos_weights_restored(bad_load):
    model = _restore_model()
    state = copy.deepcopy(model.state_dict())
    if bad_load == 'missing_bias':
        del state['eos_head.bias']
    elif bad_load == 'wrong_shape':
        state['eos_head.weight'] = torch.zeros(2, 4)
    else:
        del state['synthesis.bias']
    with pytest.raises(RuntimeError):
        model.load_state_dict(state)
    assert model._eos_head_weights_restored is False
