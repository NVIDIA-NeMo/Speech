# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the production turn loop without loading a checkpoint."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[4]


def _turn_loop(eos_head, eos_steps, cap=12):
    source = ROOT / 'nemo/collections/tts/modules/magpietts_inference/inference.py'
    tree = ast.parse(source.read_text())
    method = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_run_multiturn_generation'
    )
    loop = next(
        n for n in ast.walk(method) if isinstance(n, ast.While) and ast.unparse(n.test) == 'steps < max_decoder_steps'
    )
    state = SimpleNamespace(
        finished=torch.zeros(1, dtype=torch.bool), text_tokens_seen=torch.zeros(1, dtype=torch.long)
    )
    calls = []

    def step(state, **kwargs):
        calls.append(int(kwargs['text_tokens'][0]))
        state.text_tokens_seen += 1
        state.finished.fill_(len(calls) in eos_steps)
        return state, None, None

    env = dict(
        torch=torch,
        self=SimpleNamespace(config=SimpleNamespace(eos_head_stopping=eos_head)),
        model=SimpleNamespace(eos_id=99, streaming_step=step),
        state=state,
        steps=0,
        max_decoder_steps=cap,
        stopped_by_eos=False,
        B=1,
        device='cpu',
        turn_offset=torch.zeros(1, dtype=torch.long),
        turn_lens=torch.tensor([6]),
        turn_text=torch.arange(6).reshape(1, 6),
    )
    exec(compile(ast.fix_missing_locations(ast.Module(body=[loop], type_ignores=[])), str(source), 'exec'), env)
    return calls, env['stopped_by_eos']


@pytest.mark.parametrize('enabled,expected', [(True, 1), (False, 1)])
def test_eos_head_honors_stop_before_text_exhaustion(enabled, expected):
    calls, stopped = _turn_loop(enabled, {1, 7})
    assert len(calls) == expected
    assert stopped


def test_eos_after_text_exhaustion_keeps_existing_behavior():
    calls, stopped = _turn_loop(True, {8})
    assert len(calls) == 8 and stopped


def test_missing_eos_still_reaches_cap():
    calls, stopped = _turn_loop(True, set(), cap=4)
    assert len(calls) == 4 and not stopped


@pytest.fixture
def resume_code():
    import json
    import os
    import tempfile

    source = ROOT / 'examples/tts/magpietts_inference.py'
    tree = ast.parse(source.read_text())
    names = {'_load_completed_repeat', '_rewrite_repeat_metrics_csv'}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == 2
    namespace = dict(json=json, os=os, tempfile=tempfile, Path=Path)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace


def _write_repeat(directory, index=0, timestamps=True):
    import json

    metrics = dict(cer_cumulative=index, ssim_pred_context_avg=0.5)
    if timestamps:
        metrics.update(
            timestamp_word_coverage=1.0,
            timestamp_start_mae_ms=80,
            timestamp_end_mae_ms=80,
            timestamp_boundary_mae_ms=80,
        )
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f'dataset_metrics_{index}.json').write_text(json.dumps(metrics))
    (directory / f'dataset_filewise_metrics_{index}.json').write_text(json.dumps([dict(cer=index)]))
    return metrics


def test_resume_requires_both_complete_checkpoint_files(resume_code, tmp_path):
    load = resume_code['_load_completed_repeat']
    assert load(tmp_path, 'dataset', 0) is None
    metrics = _write_repeat(tmp_path)
    assert load(tmp_path, 'dataset', 0, require_timestamps=True)[0] == metrics
    (tmp_path / 'dataset_filewise_metrics_0.json').write_text('[{"unfinished":')
    assert load(tmp_path, 'dataset', 0) is None


def test_resume_does_not_reuse_a_repeat_missing_requested_timestamp_metrics(resume_code, tmp_path):
    _write_repeat(tmp_path, timestamps=False)
    assert resume_code['_load_completed_repeat'](tmp_path, 'dataset', 0, require_timestamps=True) is None


@pytest.mark.parametrize('bad', ['{}', '[]', 'null', '"wrong type"'])
def test_resume_rejects_incomplete_aggregate_metrics(resume_code, tmp_path, bad):
    _write_repeat(tmp_path)
    (tmp_path / 'dataset_metrics_0.json').write_text(bad)
    assert resume_code['_load_completed_repeat'](tmp_path, 'dataset', 0) is None


def test_completed_repeats_bypass_generation_and_rebuild_exactly_three_rows(resume_code, tmp_path):
    import __future__

    import csv
    import json
    import os

    import numpy as np

    source = ROOT / 'examples/tts/magpietts_inference.py'
    node = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == 'run_inference_and_evaluation'
    )

    def header(path, *_):
        if not Path(path).exists():
            Path(path).write_text('checkpoint,dataset,cer\n')

    def append(path, checkpoint, dataset, metrics):
        with Path(path).open('a', newline='') as stream:
            csv.writer(stream).writerow([checkpoint, dataset, metrics['cer_cumulative']])

    def unexpected_generation(*_):
        raise AssertionError('Completed repeats must not run inference again')

    config = SimpleNamespace(
        with_utmosv2=True,
        language='en',
        with_timestamp_metrics=True,
        sv_model='test',
        asr_model_name='test',
        asr_model_type='test',
        strip_text_annotations_for_metrics=False,
    )
    namespace = dict(
        resume_code,
        np=np,
        os=os,
        json=json,
        DEFAULT_VIOLIN_METRICS=[],
        EXPERIMENT_METRICS_CSV_HEADER=[],
        _get_torchrun_rank_info=lambda: (0, 1, 0),
        read_manifest=lambda _: [{}],
        resolve_evaluation_config_for_dataset=lambda *_: config,
        logging=SimpleNamespace(info=lambda *_: None),
        write_csv_header_if_needed=header,
        append_metrics_to_csv=append,
        compute_mean_with_confidence_interval=lambda *_, **kw: dict(cer_cumulative=1),
        create_formatted_metrics_mean_ci=lambda value: value,
    )
    # The helpers execute in the same namespace as the real entry point.
    for name in ['_load_completed_repeat', '_rewrite_repeat_metrics_csv']:
        namespace[name].__globals__.update(namespace)
    exec(
        compile(
            ast.Module(body=[node], type_ignores=[]), str(source), 'exec', flags=__future__.annotations.compiler_flag
        ),
        namespace,
    )
    directory = tmp_path / 'checkpoint_settings_SV_test_en_dataset'
    for repeat in range(3):
        _write_repeat(directory, repeat)
    csv_path = directory / 'all_experiment_metrics.csv'
    csv_path.write_text('checkpoint,dataset,cer\nold,dataset,99\nold,dataset,99\n')
    runner = SimpleNamespace(create_dataset=unexpected_generation)
    result = namespace['run_inference_and_evaluation'](
        runner,
        'checkpoint',
        SimpleNamespace(build_identifier=lambda: 'settings'),
        config,
        {'dataset': dict(manifest_path='unused', audio_dir='unused')},
        ['dataset'],
        str(tmp_path),
        {},
        '',
        num_repeats=3,
        resume=True,
    )
    with csv_path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [float(row['cer']) for row in rows] == [0, 1, 2]
    assert result == (1.0, 0.5)


def test_natural_audio_eos_before_text_exhaustion_stops_the_turn():
    calls, stopped = _turn_loop(False, {2, 7})
    assert len(calls) == 2 and stopped
