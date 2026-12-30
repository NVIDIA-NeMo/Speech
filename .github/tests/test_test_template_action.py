# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# dependencies = ["pyyaml>=6.0,<7"]
# ///
"""Run the test-template container steps against a recording docker, without Docker or GPUs."""

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
ACTION = yaml.safe_load((ROOT / ".github/actions/test-template/action.yml").read_text())
STEPS = {step.get("name"): step for step in ACTION["runs"]["steps"]}
EXPRESSION = re.compile(r"\$\{\{\s*(.*?)\s*\}\}")
COMPOSITE_BASH = ["bash", "--noprofile", "--norc", "-eo", "pipefail"]
RUN_ID = "46543168893"
WORKDIR_ID = "e93f68ed-f545-42e4-af48-fb1567d54516"
RUNNER = "nemo-ci-aws-gpu-x2-zt6cp-runner-ltsdh"
IMAGE = "registry.example.com/nemo-speech:nemo_container-46543168893"
DATA_PATH = "/data/TestData"
BODY = '    bash tests/{0}/{1}.sh &&     echo "Finished successfully." || echo "Did not finish."'

RECORDER = r"""#!/bin/bash
calls="$CALLS"
record="$calls/$(printf '%04d' "$(find "$calls" -type f | wc -l)")"
printf '%s\0' "$RECORD_AS" "$@" > "$record"
if [[ "$RECORD_AS" == docker && "$1" == exec ]]; then
  shift
  while [[ "$1" == -* ]]; do shift; done
  shift
  if [[ "$1" == bash && "$2" == -c ]]; then
    PATH="$INNER_BIN:$PATH" RECORD_AS=inner-bash /bin/bash -c "$3"
  fi
fi
exit 0
"""


def caller(**overrides: str) -> dict[str, str]:
    """Return the expression values a valid CPU unit-test caller passes, with overrides."""
    context = {
        "github.run_id": RUN_ID,
        "github.event_name": "push",
        "steps.uuid.outputs.id": WORKDIR_ID,
        "inputs.runner": RUNNER,
        "inputs.image": IMAGE,
        "inputs.test-data-path": DATA_PATH,
        "inputs.test_dir": "functional_tests",
        "inputs.script": "L0_Unit_Tests_CPU_ASR_1",
        "inputs.timeout": "12",
        "inputs.cpu-only": "true",
        "inputs.is_unit_test": "true",
    }
    context.update(overrides)
    return context


def render(text: str, context: dict[str, str]) -> str:
    """Substitute `${{ }}` expressions the way the runner does before a step starts."""
    return EXPRESSION.sub(lambda match: context[match[1]], text)


def install_recorders(workdir: Path) -> tuple[Path, Path]:
    """Create a recording `docker` and a recording inner `bash` for `docker exec` bodies."""
    outer, inner = workdir / "_bin", workdir / "_inner_bin"
    for directory, name in ((outer, "docker"), (inner, "bash")):
        directory.mkdir()
        (directory / name).write_text(RECORDER)
        (directory / name).chmod(0o755)
    return outer, inner


def read_calls(calls: Path) -> list[list[str]]:
    """Return every recorded command line as its exact argument list."""
    return [path.read_bytes().decode().split("\0")[:-1] for path in sorted(calls.iterdir())]


class TemplateRun:
    """Scratch directory with recording commands for running test-template steps."""

    def __init__(self, extra_env: dict[str, str] | None = None) -> None:
        """Create the scratch directory, the recorders and the step environment."""
        self.workdir = Path(tempfile.mkdtemp())
        self.calls = self.workdir / "_calls"
        self.calls.mkdir()
        outer, inner = install_recorders(self.workdir)
        self.output = self.workdir / "_github_output"
        self.output.touch()
        self.env = {
            "PATH": f"{outer}:{os.environ['PATH']}",
            "HOME": str(self.workdir),
            "GITHUB_OUTPUT": str(self.output),
            "CALLS": str(self.calls),
            "INNER_BIN": str(inner),
            "RECORD_AS": "docker",
            **(extra_env or {}),
        }

    def step(self, name: str, context: dict[str, str]) -> int:
        """Run one composite `run:` step with its rendered `env:` like the runner."""
        step = STEPS[name]
        env = dict(self.env, **{key: render(str(value), context) for key, value in step.get("env", {}).items()})
        script = self.workdir / "_step.sh"
        script.write_text(render(step["run"], context))
        return subprocess.run(
            COMPOSITE_BASH + [str(script)], cwd=self.workdir, env=env, capture_output=True
        ).returncode

    def run_all(self, context: dict[str, str]) -> list[int]:
        """Run Start container, Create run-script and the generated job.sh, stopping at a failure."""
        codes = []
        for name in ("Start container", "Create run-script"):
            codes.append(self.step(name, context))
            if codes[-1]:
                return codes
        job = self.workdir / RUN_ID / "job.sh"
        codes.append(
            subprocess.run(["/bin/bash", str(job)], cwd=self.workdir, env=self.env, capture_output=True).returncode
        )
        return codes

    def docker_calls(self) -> list[list[str]]:
        """Return the recorded command lines in call order."""
        return read_calls(self.calls)

    def cleanup(self) -> None:
        """Remove the scratch directory."""
        shutil.rmtree(self.workdir, ignore_errors=True)


def expected_calls(
    workdir: Path,
    context: dict[str, str],
    hf_offline: str = "0",
    run_production_kernel_tests: str = "",
) -> list[list[str]]:
    """Build the exact command lines a valid caller produces today."""
    container = f"nemo_container_{RUN_ID}_{context['inputs.runner']}"
    gpu = [] if context["inputs.cpu-only"] == "true" else ["--runtime=nvidia", "--gpus", "all"]
    sleep = int(context["inputs.timeout"]) * 60 + 60
    run = ["docker", "run", "--rm", "-d", "--name", container, *gpu, "--shm-size=64g"]
    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        run += ["--env", f"{name}={hf_offline}"]
    run += ["--env", "NEMO_HOME=/home/TestData/nemo_home", "--env", "HYDRA_FULL_ERROR=1"]
    run += ["--env", "HF_HOME=/home/TestData/HF_HOME", "--env", f"RUN_ID={RUN_ID}"]
    run += ["--env", f"CI_EVENT_NAME={context['github.event_name']}"]
    run += ["--env", f"RUN_PRODUCTION_KERNEL_TESTS={run_production_kernel_tests}"]
    run += ["--volume", f"{workdir}/{RUN_ID}/{context['steps.uuid.outputs.id']}/NeMo:/workspace"]
    run += ["--volume", f"{context['inputs.test-data-path']}:/home/TestData", context["inputs.image"]]
    run += ["bash", "-c", f"sleep {sleep}"]
    body = BODY.format(context["inputs.test_dir"], context["inputs.script"])
    return [
        ["docker", "container", "rm", "-f", container],
        run,
        ["docker", "exec", "-t", container, "bash", "-c", body],
        ["inner-bash", f"tests/{context['inputs.test_dir']}/{context['inputs.script']}.sh"],
    ]


class TestTemplateInputs(unittest.TestCase):
    """Pin the generated container commands and keep caller inputs out of shell syntax."""

    def scratch(self, extra_env: dict[str, str] | None = None) -> TemplateRun:
        """Create a scratch run that is removed after the test."""
        run = TemplateRun(extra_env)
        self.addCleanup(run.cleanup)
        return run

    def sentinel(self) -> Path:
        """Return a fresh path that only an injected command would create."""
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, directory, True)
        return directory / "sentinel"

    def test_valid_inputs_keep_docker_arguments(self) -> None:
        """Representative callers produce today's exact docker, exec and test-script arguments."""
        cases = {
            "cpu-unit": (caller(), {}, "0", ""),
            "gpu-unit": (
                caller(**{"inputs.cpu-only": "false", "inputs.script": "L0_Unit_Tests_GPU_ASR_1"}),
                {"RUN_PRODUCTION_KERNEL_TESTS": "0"},
                "0",
                "0",
            ),
            "gpu-unit-production-kernels": (
                caller(**{"inputs.cpu-only": "false", "inputs.script": "L0_Unit_Tests_GPU_ASR_1"}),
                {"RUN_PRODUCTION_KERNEL_TESTS": "1"},
                "0",
                "1",
            ),
            "speech-e2e": (
                caller(
                    **{
                        "inputs.cpu-only": "false",
                        "inputs.is_unit_test": "false",
                        "inputs.script": "ASR_dev_run_Speech_to_Text_WPE_-_Conformer",
                        "inputs.timeout": "20",
                        "github.event_name": "schedule",
                    }
                ),
                {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
                "1",
                "",
            ),
            "nightly-serving": (
                caller(
                    **{
                        "inputs.cpu-only": "false",
                        "inputs.test_dir": "e2e_nightly",
                        "inputs.script": "L2_Model_Support_nvidia__canary_1b",
                        "inputs.image": IMAGE.replace("nemo_container-", "nemo_container_easymagpie_vllm-"),
                        "inputs.timeout": "40",
                    }
                ),
                {},
                "0",
                "",
            ),
        }
        for label, (context, extra_env, hf_offline, run_prod_kernels) in cases.items():
            with self.subTest(case=label):
                result = self.scratch(extra_env)
                self.assertEqual(result.run_all(context), [0, 0, 0])
                self.assertEqual(
                    result.docker_calls(),
                    expected_calls(result.workdir, context, hf_offline, run_prod_kernels),
                )
                outputs = result.output.read_text().splitlines()
                prefix = "unit-test" if context["inputs.is_unit_test"] == "true" else "e2e"
                self.assertIn(f"coverage-prefix={prefix}", outputs)
                self.assertIn(f"timeout_in_seconds={int(context['inputs.timeout']) * 60}", outputs)
                err_log = (result.workdir / RUN_ID / "err.log").read_text().splitlines()
                self.assertEqual(err_log[-1], "Finished successfully.")

    def test_hostile_inputs_reach_commands_literally(self) -> None:
        """Quotes, substitutions and newlines arrive as one literal argument and run nothing.

        The `docker exec` body is shell code, so it carries the escaped form; the inner `bash`
        call receives the literal test path.
        """
        payloads = (
            "it's",
            "x'; touch {0}; '",
            "x$(touch {0})",
            "x`touch {0}`",
            "x\ntouch {0}",
            'x"; touch {0}; "',
            "a b; touch {0}",
        )
        for field in ("inputs.image", "inputs.runner", "inputs.test-data-path", "inputs.test_dir", "inputs.script"):
            for template in payloads:
                sentinel = self.sentinel()
                payload = template.format(sentinel)
                with self.subTest(field=field, payload=template):
                    context = caller(**{field: payload})
                    result = self.scratch()
                    self.assertEqual(result.run_all(context), [0, 0, 0])
                    self.assertFalse(sentinel.exists())
                    calls, expected = result.docker_calls(), expected_calls(result.workdir, context)
                    self.assertEqual(len(calls), len(expected))
                    for index, (call, wanted) in enumerate(zip(calls, expected)):
                        if call[:2] == ["docker", "exec"]:
                            call, wanted = call[:-1], wanted[:-1]
                        self.assertEqual(call, wanted, f"command {index}")

    def test_invalid_timeouts_fail_before_docker(self) -> None:
        """Non-integer timeouts stop both steps before any arithmetic or docker call."""
        for template in ("a[$(touch {0})]", "1.5", "", "10; touch {0}", "1 0"):
            for name in ("Start container", "Create run-script"):
                sentinel = self.sentinel()
                with self.subTest(timeout=template, step=name):
                    run = self.scratch()
                    self.assertNotEqual(run.step(name, caller(**{"inputs.timeout": template.format(sentinel)})), 0)
                    self.assertEqual(run.docker_calls(), [])
                    self.assertFalse(sentinel.exists())
                    self.assertFalse((run.workdir / RUN_ID / "job.sh").exists())
                    self.assertEqual(run.output.read_text(), "")

    def test_invalid_production_kernel_flag_fails_before_docker(self) -> None:
        """Non-boolean RUN_PRODUCTION_KERNEL_TESTS values stop Start container before docker runs."""
        for template in ("true", "2", '0"; touch {0}; "', "$(touch {0})"):
            sentinel = self.sentinel()
            with self.subTest(value=template):
                run = self.scratch({"RUN_PRODUCTION_KERNEL_TESTS": template.format(sentinel)})
                self.assertNotEqual(run.step("Start container", caller()), 0)
                self.assertEqual(run.docker_calls(), [])
                self.assertFalse(sentinel.exists())


if __name__ == "__main__":
    unittest.main()
