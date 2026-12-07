# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.run_only_on('GPU')
def test_easy_magpie_audio_code_benchmark_with_local_assets(
    tmp_path: Path, easy_magpie_benchmark_assets: dict[str, Path]
) -> None:
    """The CLI restores local assets and records real FP32 CUDA predictions."""
    root = Path(__file__).resolve().parents[4]
    script = root / 'scripts/magpietts/benchmark_easy_magpietts_audio_codes.py'
    output = tmp_path / 'benchmark.json'
    calls_report = tmp_path / 'calls.json'
    assets = easy_magpie_benchmark_assets
    environment = os.environ.copy()
    environment.update(
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1', NEMO_TRUST_REMOTE_CODE='0'
    )
    environment['PYTHONPATH'] = os.pathsep.join(filter(None, (str(root), environment.get('PYTHONPATH'))))
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name('_easy_magpietts_benchmark_observer.py')),
            str(calls_report),
            str(script),
            '--checkpoint',
            str(assets['checkpoint']),
            '--codec',
            str(assets['codec']),
            '--tokenizer',
            str(assets['tokenizer']),
            '--device',
            'cuda:0',
            '--batch-size',
            '2',
            '--seed',
            '152',
            '--warmup',
            '1',
            '--iterations',
            '2',
            '--repeats',
            '1',
            '--output',
            str(output),
        ],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    observed = json.loads(calls_report.read_text())
    assert observed['calls'] == 3
    assert observed['observer'] == {
        'global_events': 0,
        'local_events': 0,
        'callback_removed': True,
        'tool_released': True,
        'argv_restored': True,
        'profile_unchanged': True,
        'trace_unchanged': True,
    }
    report = json.loads(output.read_text())
    _assert_benchmark_report(report, root, script, assets)


@pytest.fixture
def easy_magpie_benchmark_assets() -> dict[str, Path]:
    """Require the same local checkpoint assets as the EasyMagpie inference CI test."""
    root = Path('/home/TestData/tts')
    easy_magpie = root / '2603_EasyMagpieTTS'
    assets = {
        'checkpoint': easy_magpie / 'EMTTS_Pretraining_Qwen_WithCrossLingual_3_5_Delay.nemo',
        'codec': root / '25fps_spectral_codec_with_bandwidth_extension.nemo',
        'tokenizer': easy_magpie / 'bpe_ipa_tokenizer_2048_en_de_es_fr_hi_it_vi_zh.json',
    }
    for path in assets.values():
        assert path.is_file(), f'Missing required EasyMagpie CI asset: {path}'
    return assets


def _assert_benchmark_report(report: dict, root: Path, script: Path, assets: dict[str, Path]) -> None:
    assert report['schema_version'] == 1
    assert report['checkpoint_name'] == assets['checkpoint'].stem
    assert report['model_mode'] == {'training': False, 'parameter_dtypes': ['torch.float32']}
    assert report['arguments']['seed'] == 152
    assert report['arguments']['batch_size'] == 2
    assert report['arguments']['warmup'] == report['timing']['warmup_per_repeat'] == 1
    assert report['arguments']['iterations'] == report['timing']['iterations_per_repeat'] == 2
    assert report['arguments']['repeats'] == 1
    assert report['sampling'] == {
        'local_transformer_type': 'autoregressive',
        'use_cfg': True,
        'cfg_scale': 2.5,
        'temperature': 0.6,
        'topk': 80,
        'use_local_transformer': True,
    }
    dimensions = report['dimensions']
    assert report['input_origin'] == 'seeded_standard_normal'
    assert report['input']['shape'] == [4, 1, dimensions['hidden_dim']]
    assert report['input']['dtype'] == 'torch.float32'
    _assert_sha256(report['input']['sha256'])
    assert report['runtime']['device'] == 'cuda:0'
    assert report['runtime']['cuda_device_count'] >= 1
    for name, path in assets.items():
        metadata = report['assets'][name]
        assert metadata['path'] == str(path.resolve())
        assert metadata['size_bytes'] == path.stat().st_size > 0
        _assert_sha256(metadata['sha256'])
    for name in ('script', 'model', 'predictor', 'loader', 'sampling'):
        metadata = report['source'][name]
        path = Path(metadata['path'])
        assert path.is_relative_to(root)
        assert path.is_file()
        assert metadata['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report['source']['script']['path'] == str(script)
    assert len(report['blocks']) == 1
    block = report['blocks'][0]
    assert block['repeat'] == 0
    assert block['elapsed_ns'] > 0
    assert block['microseconds_per_call'] == block['elapsed_ns'] / 2 / 1000
    assert len(block['outputs']) == 2
    assert block['all_returns_alias'] is True
    expected_shape = [2, dimensions['num_audio_codebooks'] * dimensions['frame_stacking_factor']]
    for record in block['outputs']:
        assert record['alias'] is True
        assert record['codes'] == record['argmax']
        assert record['codes']['shape'] == expected_shape
        assert record['codes']['dtype'] == 'torch.int64'
        _assert_sha256(record['codes']['sha256'])
    records = json.dumps(block['outputs'], sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    assert block['outputs_sha256'] == hashlib.sha256(records).hexdigest()
    for key in ('rng_before', 'rng_after'):
        rng = block[key]
        _assert_sha256(rng['cpu'])
        assert len(rng['cuda']) == report['runtime']['cuda_device_count']
        for digest in rng['cuda']:
            _assert_sha256(digest)
    assert block['rng_before']['cpu'] == block['rng_after']['cpu']
    assert block['rng_before']['cuda'][0] != block['rng_after']['cuda'][0]
    assert report['summary_microseconds_per_call'] == {
        'median': block['microseconds_per_call'],
        'min': block['microseconds_per_call'],
        'max': block['microseconds_per_call'],
    }


def _assert_sha256(digest: str) -> None:
    assert re.fullmatch(r'[0-9a-f]{64}', digest)
