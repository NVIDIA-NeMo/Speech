# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serving defaults must select the tested path before worker imports."""
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

pytestmark = pytest.mark.unit
PACKAGE = Path(os.environ.get('EASYMAGPIE_TEST_PACKAGE', Path(__file__).resolve().parents[1] / 'easymagpie_vllm_omni'))


@pytest.fixture
def defaults(monkeypatch):
    spec = importlib.util.spec_from_file_location('serving_defaults', PACKAGE / 'serving_defaults.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for key in list(os.environ):
        if key.startswith('EASYMAGPIE_') or key in (
            'OMP_NUM_THREADS',
            'OPENBLAS_NUM_THREADS',
            'TOKENIZERS_PARALLELISM',
        ):
            monkeypatch.delenv(key)
    original = module.importlib.metadata.version
    versions = {'vllm': '0.35.0', 'vllm-omni': '0.34.0'}
    monkeypatch.setattr(
        module.importlib.metadata, 'version', lambda key: versions[key] if key in versions else original(key)
    )
    return module


def test_default_is_chunked_fused_readout_with_native_cpu_publication(defaults):
    env = {}
    defaults.configure_serving_defaults(env)
    for key in ('CHUNK_TIMESTAMP_HEAD', 'CHUNK_FUSION_GRAPH', 'NATIVE_LATTICE_RECORDS', 'FAST_LATTICE_PUBLISH'):
        assert env['EASYMAGPIE_' + key] == '1'
    assert env['EASYMAGPIE_GPU_LATTICE'] == '0'
    assert env['EASYMAGPIE_LATTICE_BACKEND'] == 'native'
    assert env['EASYMAGPIE_WS_ZLIB_NG'] == 'auto'
    assert env['EASYMAGPIE_GPU_QUERY_DISPATCH'] == env['EASYMAGPIE_SELECTED_ACOUSTIC_SAMPLING'] == '0'


def test_default_enables_retained_full_inference_optimizations(defaults):
    env = {}
    defaults.configure_serving_defaults(env)
    for key in (
        'FUSED_ACOUSTIC_SAMPLING',
        'SENDER_FASTPATH',
        'VLLM_CODEC_CUDA_GRAPHS',
        'VLLM_CODEC_UNIFORM_GROUPS',
        'VLLM_CODEC_SHARED_METADATA_GUARD',
        'VLLM_CODEC_GRAPH_WARM_DESCENDING',
        'CODEBOOK_EMBEDDING_LOOKUP',
        'COHORT_READOUT_METADATA',
        'READOUT_POINTER_CACHE',
        'FUSED_DECODE_PREPARE',
        'BATCHED_DECODE_PREPARE',
    ):
        assert env['EASYMAGPIE_' + key] == '1'
    assert env['EASYMAGPIE_VLLM_CODEC_GRAPH_MAX_BATCH'] == '32'
    assert env['EASYMAGPIE_READOUT_GRAPH_CACHE'] == '512'
    assert 'EASYMAGPIE_WS_COMPRESSION_LEVEL' not in env


def test_audio_only_uses_fast_dispatch_without_running_timestamp_head(defaults):
    env = {'EASYMAGPIE_FAST_TIMESTAMPS': '0'}
    defaults.configure_serving_defaults(env)
    assert env['EASYMAGPIE_CHUNK_TIMESTAMP_HEAD'] == env['EASYMAGPIE_CHUNK_FUSION_GRAPH'] == '0'
    assert env['EASYMAGPIE_GPU_QUERY_DISPATCH'] == env['EASYMAGPIE_SELECTED_ACOUSTIC_SAMPLING'] == '1'
    assert env['EASYMAGPIE_FUSED_ACOUSTIC_SAMPLING'] == env['EASYMAGPIE_VLLM_CODEC_CUDA_GRAPHS'] == '1'


def test_explicit_fallbacks_are_preserved_and_profile_is_idempotent(defaults):
    env = {'EASYMAGPIE_CHUNK_TIMESTAMP_HEAD': '0', 'EASYMAGPIE_VLLM_CODEC_CUDA_GRAPHS': '0', 'OMP_NUM_THREADS': '2'}
    defaults.configure_serving_defaults(env)
    snapshot = dict(env)
    defaults.configure_serving_defaults(env)
    assert env == snapshot
    assert env['EASYMAGPIE_CHUNK_TIMESTAMP_HEAD'] == env['EASYMAGPIE_VLLM_CODEC_CUDA_GRAPHS'] == '0'
    assert env['OMP_NUM_THREADS'] == '2'


def test_invalid_mode_rejected(defaults):
    with pytest.raises(ValueError, match='must be 0 or 1'):
        defaults.configure_serving_defaults({'EASYMAGPIE_FAST_TIMESTAMPS': 'maybe'})


def test_legacy_runtime_keeps_its_existing_profile(defaults, monkeypatch):
    monkeypatch.setattr(defaults.importlib.metadata, 'version', lambda _: '0.26.0')
    before = dict(os.environ)
    assert not defaults.configure_supported_runtime([])
    assert dict(os.environ) == before


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('joined', [False, True])
def test_explicit_deployment_selects_appropriate_defaults(defaults, tmp_path, enabled, joined):
    config = tmp_path / 'custom.yaml'
    config.write_text(
        yaml.safe_dump({'stages': [{'stage_id': 0, 'hf_overrides': {'easymagpie_timestamps': enabled}}]})
    )
    option = ['--deploy-config=' + str(config)] if joined else ['--deploy-config', str(config)]
    args = ['serve', 'remote/model', *option]
    assert defaults.prepare_serve_arguments(args) == args
    assert os.environ['EASYMAGPIE_FAST_TIMESTAMPS'] == str(int(enabled))
    assert os.environ['EASYMAGPIE_CHUNK_TIMESTAMP_HEAD'] == str(int(enabled))


@pytest.mark.parametrize('enabled', [False, True])
def test_cli_adds_shipped_deployment(defaults, monkeypatch, enabled):
    monkeypatch.setenv('EASYMAGPIE_FAST_TIMESTAMPS', str(int(enabled)))
    args = defaults.prepare_serve_arguments(['serve', 'remote/model', '--port', '8091'])
    assert args[:4] == ['serve', 'remote/model', '--port', '8091']
    path = Path(args[args.index('--deploy-config') + 1])
    config = yaml.safe_load(path.read_text())
    assert config['stages'][0]['hf_overrides']['easymagpie_timestamps'] is enabled
    assert config['connectors']['connector_of_shared_memory']['extra']['codec_startup_chunk_frames'] == [6, 6]
    assert config['connectors']['connector_of_shared_memory']['extra']['codec_chunk_frames'] == 8


def test_non_serving_arguments_are_untouched(defaults):
    assert defaults.prepare_serve_arguments(['--help']) == ['--help']


@pytest.mark.parametrize('enabled', [False, True])
def test_cli_configures_profile_before_runtime_hooks_and_worker_imports(defaults, monkeypatch, enabled):
    package = ModuleType('easymagpie_vllm_omni')
    package.__path__ = [str(PACKAGE)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, package.__name__ + '.serving_defaults', defaults)
    compatibility = ModuleType(package.__name__ + '.compat_latest')
    calls = []

    def install():
        assert os.environ['EASYMAGPIE_CHUNK_TIMESTAMP_HEAD'] == str(int(enabled))
        assert os.environ['EASYMAGPIE_VLLM_CODEC_CUDA_GRAPHS'] == '1'
        calls.append('hooks')

    compatibility.install_protocol_aliases = compatibility.install_omni_runtime_hooks = install
    monkeypatch.setitem(sys.modules, compatibility.__name__, compatibility)
    for name in ['vllm_omni', 'vllm_omni.entrypoints', 'vllm_omni.entrypoints.cli', 'vllm_omni.entrypoints.cli.main']:
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setattr(
        sys.modules['vllm_omni.entrypoints.cli.main'], 'main', lambda: calls.append(list(sys.argv)), raising=False
    )
    monkeypatch.setenv('EASYMAGPIE_FAST_TIMESTAMPS', str(int(enabled)))
    monkeypatch.setattr(sys, 'argv', ['easymagpie', 'serve', 'remote/model'])
    spec = importlib.util.spec_from_file_location('selected_cli', PACKAGE / 'cli.py')
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    cli.main()
    assert calls[:3] == ['hooks', 'hooks', 'hooks']
    assert '--deploy-config' in calls[-1]


def test_wheel_deployment_fallback(defaults, monkeypatch, tmp_path):
    monkeypatch.setattr(defaults, '__file__', str(tmp_path / 'module' / 'package' / 'serving_defaults.py'))
    monkeypatch.setattr(defaults.sysconfig, 'get_path', lambda _: str(tmp_path))
    path = tmp_path / 'share/easymagpie_vllm_omni/deploy/easymagpie_fused_timestamps.yaml'
    path.parent.mkdir(parents=True)
    path.write_text('pipeline: easymagpie\n')
    assert defaults.default_deployment() == str(path)


@pytest.mark.parametrize('startup,regular', [([2, 2], 8), ([6, 6], 2), ([], 8)])
def test_chunk_schedule_mismatch_is_rejected(defaults, tmp_path, startup, regular):
    model = _model(tmp_path)
    deployment = tmp_path / 'wrong.yaml'
    deployment.write_text(
        yaml.safe_dump(
            {
                'connectors': {
                    'codec': {
                        'extra': {
                            'codec_startup_chunk_frames': startup,
                            'codec_chunk_frames': regular,
                        }
                    }
                }
            }
        )
    )
    with pytest.raises(ValueError, match='codec_startup_chunk_frames'):
        defaults.validate_timestamp_deployment(model, deployment)


def test_per_step_override_retains_legacy_readout_compatibility(defaults, monkeypatch, tmp_path):
    model = _model(tmp_path, readout='pointwise')
    monkeypatch.setenv('EASYMAGPIE_CHUNK_TIMESTAMP_HEAD', '0')
    defaults.validate_timestamp_deployment(model, tmp_path / 'not-needed-for-per-step.yaml')


def _model(tmp_path, readout='causal_encoder'):
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text(
        json.dumps(
            {
                'timestamp_decoder': 'lattice_original_scores',
                'attention_readout_config': {'readout_type': readout},
                'timestamp_runtime_file': 'runtime.py',
            }
        )
    )
    return model
