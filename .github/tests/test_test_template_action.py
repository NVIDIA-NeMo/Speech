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
PROBE_ID = "sha256:" + "b" * 64
CACHED_ID = "sha256:" + "a" * 64
DATA_PATH = "/data/TestData"
BODY = '    bash tests/{0}/{1}.sh &&     echo "Finished successfully." || echo "Did not finish."'

RECORDER = r"""#!/bin/bash
calls="$CALLS"
record="$calls/$(printf '%04d' "$(find "$calls" -type f | wc -l)")"
printf '%s\0' "$RECORD_AS" "$@" > "$record"
if [[ "$RECORD_AS" == docker && "$1" == info ]]; then
  printf '%s\n' "${DOCKER_ROOT-/var/lib/docker}"
  exit "${DOCKER_INFO_EXIT:-0}"
fi
if [[ "$RECORD_AS" == docker && "$1" == image && "$2" == inspect ]]; then
  [[ "${PROBE_IMAGE_CACHED:-true}" == true ]] || exit 1
  printf '%s\n' "${DOCKER_INSPECT_OUTPUT-sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb}"
  exit "${DOCKER_INSPECT_EXIT:-0}"
fi
if [[ "$RECORD_AS" == docker && "$1" == image && "$2" == ls ]]; then
  printf '%s\n' "${DOCKER_IMAGES_OUTPUT-}"
  exit "${DOCKER_IMAGES_EXIT:-0}"
fi
if [[ "$RECORD_AS" == docker && "$1" == system ]]; then
  exit "${DOCKER_PRUNE_EXIT:-0}"
fi
if [[ "$RECORD_AS" == docker && "$1" == pull ]]; then
  exit "${DOCKER_PULL_EXIT:-0}"
fi
if [[ "$RECORD_AS" == docker && "$1" == run && " $* " == *" --entrypoint df "* ]]; then
  [[ "${DOCKER_ROOT_EXISTS:-true}" == true && "${PROBE_RUN_EXIT:-0}" == 0 ]] || exit 125
  if [[ "${PROBE_IMAGE_CACHED:-true}" != true ]]; then
    [[ -n "${FALLBACK_IMAGE_ID-}" && " $* " == *" $FALLBACK_IMAGE_ID "* ]] || exit 125
  fi
  [[ "${DOCKER_MOUNT_EXIT:-0}" == 0 ]] || exit "$DOCKER_MOUNT_EXIT"
  printf '%s\n' "${DF_OUTPUT-Filesystem 1024-blocks Used Available Capacity Mounted on
/dev/test 209715200 104857600 104857600 50% /docker-data}"
  exit "${DF_EXIT:-0}"
fi
if [[ "$RECORD_AS" == df ]]; then
  printf '%s\n' "${LOCAL_DF_OUTPUT-Filesystem 1024-blocks Used Available Capacity Mounted on
/dev/runner 209715200 104857600 104857600 50% /}"
  exit "${LOCAL_DF_EXIT:-0}"
fi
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
        "github.event.pull_request.number || 0": "0",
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
    (outer / "df").write_text('#!/bin/bash\nRECORD_AS=df exec "$(dirname "$0")/docker" "$@"\n')
    (outer / "df").chmod(0o755)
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


def expected_calls(workdir: Path, context: dict[str, str], hf_offline: str = "0") -> list[list[str]]:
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


def expected_inspect_call(image: str = IMAGE) -> list[str]:
    """Pin local image resolution without allowing an implicit pull."""
    return ["docker", "image", "inspect", "--format", "{{.Id}}", "--", image]


def expected_probe_call(root: str = "/var/lib/docker", image: str = PROBE_ID) -> list[str]:
    """Pin the offline, read-only command that measures the daemon's filesystem."""
    return [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--mount",
        f"type=bind,source={root},target=/docker-data,readonly",
        "--entrypoint",
        "df",
        image,
        "-Pk",
        "--",
        "/docker-data",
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
            "cpu-unit": (caller(), {}, "0"),
            "gpu-unit": (caller(**{"inputs.cpu-only": "false", "inputs.script": "L0_Unit_Tests_GPU_ASR_1"}), {}, "0"),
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
            ),
        }
        for label, (context, extra_env, hf_offline) in cases.items():
            with self.subTest(case=label):
                result = self.scratch(extra_env)
                self.assertEqual(result.run_all(context), [0, 0, 0])
                self.assertEqual(result.docker_calls(), expected_calls(result.workdir, context, hf_offline))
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


class TestTemplateCleanup(unittest.TestCase):
    """Preserve disk-pressure cleanup without evicting a healthy Docker cache."""

    def cleanup_calls(self, **extra_env: str) -> list[list[str]]:
        """Run cleanup with recorded disk measurements and return its commands."""
        run = TemplateRun(extra_env)
        self.addCleanup(run.cleanup)
        self.assertEqual(run.step("Docker system cleanup", caller()), 0)
        return run.docker_calls()

    def test_uncached_requested_image_uses_local_ci_image(self) -> None:
        """A cached CI image can measure space before the requested image is pulled."""
        run = TemplateRun(
            {
                "PROBE_IMAGE_CACHED": "false",
                "FALLBACK_IMAGE_ID": CACHED_ID,
                "DOCKER_IMAGES_OUTPUT": f"registry.example.com/nemo-speech\tnemo_container-123\t{CACHED_ID}",
            }
        )
        self.addCleanup(run.cleanup)
        self.assertEqual(run.step("Docker system cleanup", caller()), 0)
        calls = run.docker_calls()
        self.assertFalse(any(call[1:3] == ["system", "prune"] for call in calls))
        self.assertIn(expected_probe_call(image=CACHED_ID), calls)
        self.assertIn(
            ["docker", "image", "ls", "--no-trunc", "--format", r"{{.Repository}}\t{{.Tag}}\t{{.ID}}"], calls
        )
        self.assertFalse(any(call[1] == "pull" for call in calls))
        self.assertEqual(run.step("Docker pull image", caller()), 0)
        self.assertEqual(run.docker_calls()[-1], ["docker", "pull", IMAGE])

    def test_cached_requested_image_is_preferred_by_full_id(self) -> None:
        """A locally resolved image needs no inventory lookup and cannot change through retagging."""
        calls = self.cleanup_calls(
            DOCKER_IMAGES_OUTPUT=f"registry.example.com/nemo-speech\tnemo_container-1\t{CACHED_ID}"
        )
        self.assertEqual(
            calls,
            [["docker", "info", "--format", "{{.DockerRootDir}}"], expected_inspect_call(), expected_probe_call()],
        )

    def test_fallback_selection_is_deterministic_and_repository_scoped(self) -> None:
        """Inventory ordering, duplicate tags and neighboring repositories cannot redirect the probe."""
        rows = [
            f"registry.example.com/nemo-speech\tnemo_container-123\t{PROBE_ID}",
            f"registry.example.com/nemo-speech\tnemo_container-456\t{CACHED_ID}",
            f"registry.example.com/nemo-speech\tnemo_container-789\t{CACHED_ID}",
            f"registry.example.com/nemo-speech-extra\tnemo_container-1\t{'sha256:' + '0' * 64}",
            f"registry.example.com/other/nemo-speech\tnemo_container-1\t{'sha256:' + '0' * 64}",
            f"other.example.com/nemo-speech\tnemo_container-1\t{'sha256:' + '0' * 64}",
            f"registry.example.com:5000/nemo-speech\tnemo_container-1\t{'sha256:' + '0' * 64}",
            f"registry.example.com/nemo-speech\tlatest\t{'sha256:' + '0' * 64}",
            "registry.example.com/nemo-speech\tnemo_container-1\tsha256:1234",
            f"registry.example.com/nemo-speech\tnemo_container-1\t{CACHED_ID}\textra",
            "<none>\t<none>\tsha256:1234",
        ]
        for inventory in (rows, list(reversed(rows)), rows[3:] + rows[:3]):
            with self.subTest(inventory=inventory):
                calls = self.cleanup_calls(
                    PROBE_IMAGE_CACHED="false",
                    FALLBACK_IMAGE_ID=CACHED_ID,
                    DOCKER_IMAGES_OUTPUT="\n".join(inventory),
                )
                self.assertEqual(calls[-1], expected_probe_call(image=CACHED_ID))
                self.assertEqual(sum(call[1] == "run" for call in calls), 1)
                self.assertFalse(any(call[1:3] == ["system", "prune"] for call in calls))

    def test_fallback_reference_forms_preserve_registry_port(self) -> None:
        """Tag and digest suffixes do not truncate the repository's registry port."""
        repository = "registry.example.com:5000/team/nemo-speech"
        digest = "sha256:" + "c" * 64
        for image in (repository, repository + ":tag", repository + "@" + digest, repository + ":tag@" + digest):
            with self.subTest(image=image):
                run = TemplateRun(
                    {
                        "PROBE_IMAGE_CACHED": "false",
                        "FALLBACK_IMAGE_ID": CACHED_ID,
                        "DOCKER_IMAGES_OUTPUT": f"{repository}\tnemo_container-1\t{CACHED_ID}",
                    }
                )
                self.addCleanup(run.cleanup)
                context = caller(**{"inputs.image": image})
                self.assertEqual(run.step("Docker system cleanup", context), 0)
                self.assertEqual(run.docker_calls()[-1], expected_probe_call(image=CACHED_ID))
                self.assertEqual(run.step("Docker pull image", context), 0)
                self.assertEqual(run.docker_calls()[-1], ["docker", "pull", image])

    def test_invalid_fallback_references_keep_cleanup(self) -> None:
        """Unresolvable IDs and malformed references cannot invent an inventory repository."""
        for image in (
            CACHED_ID,
            IMAGE + "@sha256:bad",
            IMAGE + "@sha256:" + "c" * 64 + "@extra",
            "repo",
            "host//repo:tag",
            "host/repo/:tag",
            "host/repo:bad tag",
        ):
            with self.subTest(image=image):
                run = TemplateRun({"PROBE_IMAGE_CACHED": "false"})
                self.addCleanup(run.cleanup)
                self.assertEqual(run.step("Docker system cleanup", caller(**{"inputs.image": image})), 0)
                self.assertEqual(run.docker_calls()[-1][:3], ["docker", "system", "prune"])
                self.assertFalse(any(call[1:3] == ["image", "ls"] or call[1] == "run" for call in run.docker_calls()))

    def test_unavailable_image_selection_preserves_cleanup(self) -> None:
        """Failed inspection or inventory never supplies a valid probe by accident."""
        inventory = f"registry.example.com/nemo-speech\tnemo_container-1\t{CACHED_ID}"
        for extra_env in (
            {"DOCKER_INSPECT_EXIT": "1"},
            {"DOCKER_INSPECT_OUTPUT": ""},
            {"DOCKER_INSPECT_OUTPUT": "sha256:1234"},
            {"DOCKER_INSPECT_OUTPUT": PROBE_ID + "\n" + CACHED_ID},
            {"PROBE_IMAGE_CACHED": "false", "DOCKER_IMAGES_EXIT": "1", "DOCKER_IMAGES_OUTPUT": inventory},
            {"PROBE_IMAGE_CACHED": "false", "DOCKER_IMAGES_OUTPUT": ""},
            {
                "PROBE_IMAGE_CACHED": "false",
                "DOCKER_IMAGES_OUTPUT": inventory,
                "FALLBACK_IMAGE_ID": CACHED_ID,
                "PROBE_RUN_EXIT": "125",
            },
        ):
            with self.subTest(extra_env=extra_env):
                calls = self.cleanup_calls(**extra_env)
                self.assertEqual(calls[-1][:3], ["docker", "system", "prune"])
                self.assertFalse(any(call[1] == "pull" for call in calls))

    def test_fallback_retains_capacity_boundary_and_prune_filters(self) -> None:
        """Selecting a prior image changes neither the reserve nor either retention filter."""
        for available in (0, 104857599, 104857600, 209715200):
            for pr in ("0", "123"):
                with self.subTest(available=available, pr=pr):
                    run = TemplateRun(
                        {
                            "PROBE_IMAGE_CACHED": "false",
                            "FALLBACK_IMAGE_ID": CACHED_ID,
                            "DOCKER_IMAGES_OUTPUT": f"registry.example.com/nemo-speech\tnemo_container-1\t{CACHED_ID}",
                            "DF_OUTPUT": f"header\n/dev/test 400000000 0 {available} 0% /docker-data",
                        }
                    )
                    self.addCleanup(run.cleanup)
                    context = caller(**{"github.event.pull_request.number || 0": pr})
                    self.assertEqual(run.step("Docker system cleanup", context), 0)
                    calls = run.docker_calls()
                    self.assertIn(expected_probe_call(image=CACHED_ID), calls)
                    if available < 104857600:
                        self.assertEqual(
                            calls[-1],
                            [
                                "docker",
                                "system",
                                "prune",
                                "-af",
                                "--filter",
                                "until=24h",
                                "--filter",
                                f"label!=nemo.pr_number={pr}",
                                "--force",
                            ],
                        )
                    else:
                        self.assertFalse(any(call[1:3] == ["system", "prune"] for call in calls))

    def test_fallback_probe_failure_and_pull_failure_stay_independent(self) -> None:
        """Missing tools, deletion races and numeric error output keep the conservative fallback."""
        for extra_env in (
            {},
            {"DF_EXIT": "1"},
            {"DF_EXIT": "127"},
            {"DOCKER_MOUNT_EXIT": "125"},
            {"DOCKER_ROOT_EXISTS": "false"},
            {"PROBE_RUN_EXIT": "125"},
        ):
            with self.subTest(extra_env=extra_env):
                run = TemplateRun(
                    {
                        "PROBE_IMAGE_CACHED": "false",
                        "FALLBACK_IMAGE_ID": CACHED_ID,
                        "DOCKER_IMAGES_OUTPUT": f"registry.example.com/nemo-speech\tnemo_container-1\t{CACHED_ID}",
                        "DOCKER_PULL_EXIT": "42",
                        "DOCKER_PRUNE_EXIT": "1",
                        **extra_env,
                    }
                )
                self.addCleanup(run.cleanup)
                self.assertEqual(run.step("Docker system cleanup", caller()), 0)
                calls = run.docker_calls()
                self.assertIn(expected_probe_call(image=CACHED_ID), calls)
                self.assertEqual(any(call[1:3] == ["system", "prune"] for call in calls), bool(extra_env))
                self.assertEqual(run.step("Docker pull image", caller()), 42)
                self.assertEqual(run.docker_calls()[-1], ["docker", "pull", IMAGE])

    def test_unavailable_literal_image_does_not_execute_shell(self) -> None:
        """Failed local resolution keeps metacharacters as data and falls back safely."""
        run = TemplateRun({"PROBE_IMAGE_CACHED": "false"})
        self.addCleanup(run.cleanup)
        sentinel = run.workdir / "sentinel"
        image = f"image space;$(touch {sentinel})"
        self.assertEqual(run.step("Docker system cleanup", caller(**{"inputs.image": image})), 0)
        self.assertIn(expected_inspect_call(image), run.docker_calls())
        self.assertEqual(run.docker_calls()[-1][:3], ["docker", "system", "prune"])
        self.assertFalse(sentinel.exists())

    def test_sufficient_space_keeps_cached_images(self) -> None:
        """The 100 GiB boundary and larger filesystems require no pruning."""
        for available in (104857600, 209715200):
            with self.subTest(available=available):
                calls = self.cleanup_calls(DF_OUTPUT=f"header\n/dev/test 400000000 0 {available} 0% /")
                self.assertEqual(
                    calls,
                    [
                        ["docker", "info", "--format", "{{.DockerRootDir}}"],
                        expected_inspect_call(),
                        expected_probe_call(),
                    ],
                )

    def test_low_space_preserves_cleanup_filters(self) -> None:
        """A filesystem below the reserve keeps the existing cleanup policy."""
        for available in (0, 104857599):
            with self.subTest(available=available):
                calls = self.cleanup_calls(DF_OUTPUT=f"header\n/dev/test 400000000 0 {available} 0% /")
                self.assertEqual(
                    calls[-1],
                    [
                        "docker",
                        "system",
                        "prune",
                        "-af",
                        "--filter",
                        "until=24h",
                        "--filter",
                        "label!=nemo.pr_number=0",
                        "--force",
                    ],
                )

    def test_mirror_push_keeps_the_existing_zero_label_exclusion(self) -> None:
        run = TemplateRun({"DF_OUTPUT": "header\n/dev/test 400 0 0 100% /"})
        self.addCleanup(run.cleanup)
        context = caller(**{"github.event.pull_request.number || 0": "0"})
        self.assertEqual(run.step("Docker system cleanup", context), 0)
        self.assertIn("label!=nemo.pr_number=0", run.docker_calls()[-1])

    def test_unavailable_measurements_keep_cleanup(self) -> None:
        """Failed or malformed measurements must never suppress cleanup."""
        for extra_env in (
            {"DOCKER_INFO_EXIT": "1"},
            {"DOCKER_ROOT": ""},
            {"DF_EXIT": "1"},
            {"DF_OUTPUT": ""},
            {"DF_OUTPUT": "header"},
            {"DF_OUTPUT": "header\n/dev/test 400 0 invalid 0% /"},
            {"DF_OUTPUT": "header\n/dev/test 400 0 -104857600 0% /"},
            {"DF_OUTPUT": "header\n/dev/test 400 0 104857600.0 0% /"},
            {"PROBE_IMAGE_CACHED": "false"},
            {"DOCKER_ROOT_EXISTS": "false"},
            {"DOCKER_MOUNT_EXIT": "125"},
            {"DF_EXIT": "127"},
            {"DF_EXIT": "42", "DF_OUTPUT": "header\n/dev/test 400000000 0 209715200 0% /"},
        ):
            with self.subTest(extra_env=extra_env):
                calls = self.cleanup_calls(**extra_env)
                self.assertEqual(calls[-1][:3], ["docker", "system", "prune"])

    def test_docker_root_is_a_literal_argument(self) -> None:
        """Spaces and shell metacharacters in the Docker path stay literal."""
        root = "/data/docker space;$(false)"
        calls = self.cleanup_calls(DOCKER_ROOT=root)
        self.assertEqual(calls[2], expected_probe_call(root))
        self.assertEqual(len(calls), 3)

    def test_daemon_root_need_not_exist_on_runner(self) -> None:
        """An absent runner path must not hide healthy daemon-side free space."""
        run = TemplateRun({"LOCAL_DF_EXIT": "1"})
        self.addCleanup(run.cleanup)
        root = str(run.workdir / "daemon-only-root")
        run.env["DOCKER_ROOT"] = root
        self.assertFalse(Path(root).exists())
        self.assertEqual(run.step("Docker system cleanup", caller()), 0)
        self.assertEqual(
            run.docker_calls(),
            [["docker", "info", "--format", "{{.DockerRootDir}}"], expected_inspect_call(), expected_probe_call(root)],
        )

    def test_same_runner_path_does_not_override_daemon_pressure(self) -> None:
        """A healthy runner filesystem cannot suppress cleanup on a full daemon filesystem."""
        run = TemplateRun({"DF_OUTPUT": "header\n/dev/daemon 400000000 0 104857599 0% /docker-data"})
        self.addCleanup(run.cleanup)
        root = str(run.workdir)
        run.env["DOCKER_ROOT"] = root
        self.assertTrue(Path(root).is_dir())
        self.assertEqual(run.step("Docker system cleanup", caller()), 0)
        calls = run.docker_calls()
        self.assertEqual(calls[2], expected_probe_call(root))
        self.assertEqual(calls[-1][:3], ["docker", "system", "prune"])
        self.assertFalse(any(call[0] == "df" for call in calls))

    def test_selected_image_is_bound_to_cleanup(self) -> None:
        """Cleanup uses the selected cached image with the pinned security arguments."""
        image = IMAGE + "-alternate"
        run = TemplateRun()
        self.addCleanup(run.cleanup)
        self.assertEqual(STEPS["Docker system cleanup"]["env"]["IMAGE"], "${{ inputs.image }}")
        self.assertEqual(run.step("Docker system cleanup", caller(**{"inputs.image": image})), 0)
        self.assertEqual(run.docker_calls()[1], expected_inspect_call(image))
        self.assertEqual(run.docker_calls()[2], expected_probe_call())
        self.assertEqual(len(run.docker_calls()), 3)

    def test_probe_image_is_a_literal_argument(self) -> None:
        """Image input cannot inject a shell command into cleanup."""
        run = TemplateRun()
        self.addCleanup(run.cleanup)
        sentinel = run.workdir / "sentinel"
        image = f"image space;$(touch {sentinel})"
        self.assertEqual(run.step("Docker system cleanup", caller(**{"inputs.image": image})), 0)
        self.assertEqual(run.docker_calls()[1], expected_inspect_call(image))
        self.assertEqual(run.docker_calls()[2], expected_probe_call())
        self.assertFalse(sentinel.exists())

    def test_missing_root_or_image_input_does_not_probe(self) -> None:
        """Unknown roots and empty image inputs go straight to best-effort cleanup."""
        for extra_env, context in (
            ({"DOCKER_INFO_EXIT": "1"}, caller()),
            ({"DOCKER_ROOT": ""}, caller()),
            ({}, caller(**{"inputs.image": ""})),
        ):
            with self.subTest(extra_env=extra_env, image=context["inputs.image"]):
                run = TemplateRun(extra_env)
                self.addCleanup(run.cleanup)
                self.assertEqual(run.step("Docker system cleanup", context), 0)
                calls = run.docker_calls()
                self.assertEqual(calls[0], ["docker", "info", "--format", "{{.DockerRootDir}}"])
                self.assertEqual(calls[-1][:3], ["docker", "system", "prune"])
                self.assertEqual(len(calls), 2)

    def test_low_space_keeps_the_current_pr_exclusion(self) -> None:
        """The disk check must not change which pull request's images are protected."""
        run = TemplateRun({"DF_OUTPUT": "header\n/dev/test 400 0 0 100% /"})
        self.addCleanup(run.cleanup)
        context = caller(**{"github.event.pull_request.number || 0": "123"})
        self.assertEqual(run.step("Docker system cleanup", context), 0)
        self.assertIn("label!=nemo.pr_number=123", run.docker_calls()[-1])

    def test_pull_runs_after_cleanup_or_cache_reuse(self) -> None:
        """Both disk paths still pull the exact requested image."""
        for extra_env in (
            {},
            {"DF_EXIT": "1", "DOCKER_PRUNE_EXIT": "1"},
            {"PROBE_IMAGE_CACHED": "false"},
            {"DOCKER_ROOT_EXISTS": "false"},
            {"DOCKER_MOUNT_EXIT": "125"},
            {"DF_OUTPUT": ""},
            {"DF_OUTPUT": "header\n/dev/test 400 0 invalid 0% /"},
            {"DOCKER_ROOT": ""},
        ):
            with self.subTest(extra_env=extra_env):
                run = TemplateRun(extra_env)
                self.addCleanup(run.cleanup)
                self.assertEqual(run.step("Docker system cleanup", caller()), 0)
                self.assertEqual(run.step("Docker pull image", caller()), 0)
                self.assertEqual(run.docker_calls()[-1], ["docker", "pull", IMAGE])

    def test_failed_pull_is_not_hidden_by_cleanup(self) -> None:
        """Both disk paths propagate the image pull's failure."""
        for extra_env in (
            {},
            {"DF_EXIT": "1", "DOCKER_PRUNE_EXIT": "1"},
            {"PROBE_IMAGE_CACHED": "false"},
            {"DOCKER_ROOT_EXISTS": "false"},
            {"DOCKER_MOUNT_EXIT": "125"},
            {"DF_OUTPUT": ""},
            {"DF_OUTPUT": "header\n/dev/test 400 0 invalid 0% /"},
            {"DOCKER_ROOT": ""},
        ):
            with self.subTest(extra_env=extra_env):
                run = TemplateRun(dict(extra_env, DOCKER_PULL_EXIT="42"))
                self.addCleanup(run.cleanup)
                self.assertEqual(run.step("Docker system cleanup", caller()), 0)
                self.assertEqual(run.step("Docker pull image", caller()), 42)

    def test_pruning_remains_best_effort(self) -> None:
        """A failed cleanup still allows the image pull to report its own result."""
        calls = self.cleanup_calls(DF_EXIT="1", DOCKER_PRUNE_EXIT="1")
        self.assertEqual(calls[-1][:3], ["docker", "system", "prune"])


if __name__ == "__main__":
    unittest.main()
