# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Concurrent entry-point coverage for pseudo-labeling file locks."""

import json
import multiprocessing
import os
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from filelock import FileLock
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).parents[2]


@pytest.mark.unit
@pytest.mark.parametrize('script', ['update_inference_config', 'write_transcribed_files'])
def test_pseudo_labeling_ranks_leave_lock_lifecycle_to_filelock(tmp_path, script):
    predictions = tmp_path / 'predictions'
    predictions.mkdir()
    entry = {'audio_filepath': 'sample.wav', 'text': 'original', 'pred_text': 'predicted'}
    (predictions / 'predictions_all.json').write_text(json.dumps(entry) + '\n')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(entry) + '\n')
    config_path = tmp_path / 'inference.yaml'
    OmegaConf.save(
        OmegaConf.create({'predict_ds': {'manifest_filepath': str(manifest), 'batch_size': 1}, 'trainer': {}}),
        config_path,
    )
    if script == 'update_inference_config':
        args = ['--inference_configs', str(config_path), '--p_cache', '1', '--num_gpus', '2']
    else:
        args = ['--prediction_filepaths', str(predictions), '--full_pass']

    lock_path = tmp_path / 'my_script.lock'
    context = multiprocessing.get_context('spawn')
    barrier = context.Barrier(2, timeout=30)
    processes = [
        context.Process(target=_run_rank, args=(script, args, rank, str(lock_path), barrier)) for rank in (0, 1)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=60)
        assert [process.exitcode for process in processes] == [0, 0]
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=10)

    assert lock_path.exists()
    if script == 'update_inference_config':
        assert OmegaConf.load(config_path).trainer.limit_predict_batches == 1
    else:
        output = json.loads((predictions / 'transcribed_manifest.json').read_text())
        assert output == {'audio_filepath': 'sample.wav', 'orig_text': 'original', 'text': 'predicted'}


def _run_rank(script, args, rank, lock_path, barrier):
    released = False
    exists = os.path.exists

    class SynchronizedFileLock(FileLock):
        def __exit__(self, *args):
            nonlocal released
            result = super().__exit__(*args)
            released = True
            barrier.wait()
            return result

    def synchronized_exists(path):
        result = exists(path)
        if released and os.fspath(path) == lock_path:
            # Force both ranks to observe the lock before either can unlink it.
            barrier.wait()
        return result

    with (
        patch.dict(os.environ, {'RANK': str(rank)}),
        patch.object(sys, 'argv', [script, *args]),
        patch('filelock.FileLock', SynchronizedFileLock),
        patch('os.path.exists', synchronized_exists),
    ):
        runpy.run_path(str(REPO_ROOT / 'scripts' / 'pseudo_labeling' / f'{script}.py'), run_name='__main__')
