# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU ASR launchers preserve coverage while bounding default thread counts."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.unit
@pytest.mark.parametrize("shard_id", range(6))
@pytest.mark.parametrize(
    "overrides",
    [{}, {"OMP_NUM_THREADS": "3"}, {"MKL_NUM_THREADS": "2"}, {"OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "2"}],
)
def test_cpu_asr_launcher_bounds_threads_without_changing_coverage(tmp_path, shard_id, overrides):
    launcher = Path(__file__).parents[2] / "functional_tests" / f"L0_Unit_Tests_CPU_ASR_{shard_id + 1}.sh"
    coverage = tmp_path / "coverage"
    coverage.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "keys = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'CUDA_VISIBLE_DEVICES', 'NEMO_NUMBA_MINVER')\n"
        "print(json.dumps({'args': sys.argv[1:], 'env': {key: os.environ.get(key) for key in keys}}))\n"
    )
    coverage.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env.pop(name, None)
    env.update(overrides)

    result = subprocess.run(["bash", str(launcher)], env=env, cwd=tmp_path, check=True, capture_output=True, text=True)
    invocation = json.loads(result.stdout)

    assert invocation["args"] == [
        "run",
        "-a",
        "--data-file=/workspace/.coverage",
        "--source=/workspace/",
        "-m",
        "pytest",
        "tests/collections/asr",
        f"--shard-id={shard_id}",
        "--num-shards=6",
        "-m",
        "not pleasefixme",
        "--cpu",
        "--with_downloads",
        "--relax_numba_compat",
    ]
    assert invocation["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert invocation["env"]["NEMO_NUMBA_MINVER"] == "0.53"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        assert invocation["env"][name] == overrides.get(name, "1")
