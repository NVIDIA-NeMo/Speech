# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the EasyMagpie conversion and serving triggers."""

import os
import subprocess
from fnmatch import fnmatchcase
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/_easymagpie-serving.yml"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("version", "changed_file", "serving", "conversion"),
    [
        ("v1", "nemo/collections/tts/modules/audio_codec_modules.py", "false", "true"),
        ("v2", "nemo/collections/tts/modules/audio_codec_modules.py", "false", "true"),
        ("v1", "tools/easymagpie_vllm_omni_v1/requirements.txt", "true", "true"),
        ("v2", "tools/easymagpie_vllm_omni_v1/requirements.txt", "false", "false"),
    ],
)
def test_easymagpie_job_selection(tmp_path, version, changed_file, serving, conversion):
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    steps = {step["id"]: step for step in jobs["easymagpie-vllm-serving-changes"]["steps"] if "id" in step}
    patterns = yaml.safe_load(steps["changed-files"]["with"]["files_yaml"].replace("${{ inputs.version }}", version))
    output = tmp_path / "workflow-output"
    env = dict(os.environ, EVENT_NAME="push", VERSION=version, TESTS_TO_RUN="[]", GITHUB_OUTPUT=str(output))

    # Feed the grouped change signals into the workflow's actual decision step.
    decision = steps["decision"]
    for key, group in (("SERVING_CHANGED", "serving"), ("NEMO_CHANGED", "nemo")):
        assert decision["env"][key] == f"${{{{ steps.changed-files.outputs.{group}_any_changed }}}}"
        env[key] = str(any(fnmatchcase(changed_file, pattern) for pattern in patterns[group])).lower()
    subprocess.run(["bash", "-euo", "pipefail", "-c", decision["run"]], env=env, check=True)

    assert dict(line.split("=", 1) for line in output.read_text().splitlines()) == {
        "run": serving,
        "run_conversion": conversion,
    }
    assert jobs["easymagpie-codec-contract"]["if"] == (
        "needs.easymagpie-vllm-serving-changes.outputs.run_conversion == 'true'"
    )
    assert jobs["easymagpie-vllm-serving-build"]["if"] == (
        "needs.easymagpie-vllm-serving-changes.outputs.run == 'true'"
    )
