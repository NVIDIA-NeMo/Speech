# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import urllib.error
from pathlib import Path
from unittest.mock import Mock, call, patch

import pytest
import torch

ROOT_CONFTEST_PATH = Path(__file__).with_name("conftest.py")
ROOT_CONFTEST_SPEC = importlib.util.spec_from_file_location("root_conftest", ROOT_CONFTEST_PATH)
assert ROOT_CONFTEST_SPEC is not None
assert ROOT_CONFTEST_SPEC.loader is not None
root_conftest = importlib.util.module_from_spec(ROOT_CONFTEST_SPEC)
ROOT_CONFTEST_SPEC.loader.exec_module(root_conftest)


class TestRetryUrlOperation:
    @pytest.mark.unit
    def test_retries_with_exponential_backoff(self):
        result = object()
        operation = Mock(side_effect=[urllib.error.URLError("transient"), OSError("transient"), result])

        with patch.object(root_conftest.time, "sleep") as sleep:
            assert root_conftest._retry_url_operation(operation) is result

        assert operation.call_count == 3
        assert sleep.call_args_list == [call(2), call(4)]

    @pytest.mark.unit
    def test_raises_after_five_attempts(self):
        operation = Mock(side_effect=urllib.error.URLError("unavailable"))

        with patch.object(root_conftest.time, "sleep") as sleep, pytest.raises(urllib.error.URLError):
            root_conftest._retry_url_operation(operation)

        assert operation.call_count == 5
        assert sleep.call_args_list == [call(2), call(4), call(8), call(16)]


@pytest.mark.unit
def test_pytest_can_start_without_a_test_data_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(root_conftest, "__file__", str(tmp_path / "conftest.py"))
    monkeypatch.setattr(pytest, "exit", pytest.fail)
    config = Mock()
    config.option.use_local_test_data = True
    config.option.relax_numba_compat = None
    root_conftest.pytest_configure(config)


@pytest.mark.unit
@pytest.mark.parametrize("marker", ["with_downloads", "nightly"])
def test_opt_in_tests_skip_before_model_fixtures(marker):
    item = _fake_item({marker: getattr(pytest.mark, marker).mark})
    option = f"--{marker}"
    item.config.getoption.side_effect = {option: False}.__getitem__
    with pytest.raises(pytest.skip.Exception, match=option):
        root_conftest.pytest_runtest_setup(item)

    item.config.getoption.side_effect = {option: True}.__getitem__
    root_conftest.pytest_runtest_setup(item)


NIGHTLY_CONFTEST_PATH = Path(__file__).parent / "e2e_nightly" / "conftest.py"
NIGHTLY_CONFTEST_SPEC = importlib.util.spec_from_file_location("nightly_conftest", NIGHTLY_CONFTEST_PATH)
nightly_conftest = importlib.util.module_from_spec(NIGHTLY_CONFTEST_SPEC)
NIGHTLY_CONFTEST_SPEC.loader.exec_module(nightly_conftest)


def _item_at(path, timeout=None):
    item = Mock()
    item.path = path
    item.get_closest_marker.side_effect = lambda name: (
        pytest.mark.timeout(timeout).mark if name == "timeout" and timeout is not None else None
    )
    return item


class TestNightlyTimeout:
    @pytest.mark.unit
    def test_only_unmarked_nightly_items_get_the_longer_timeout(self):
        nightly_dir = NIGHTLY_CONFTEST_PATH.parent
        nightly = _item_at(nightly_dir / "test_model_support_x.py")
        nightly_marked = _item_at(nightly_dir / "test_model_support_y.py", timeout=60)
        ordinary = _item_at(nightly_dir.parent / "test_data_dir.py")
        ordinary_marked = _item_at(nightly_dir.parent / "test_data_dir.py", timeout=30)

        nightly_conftest.pytest_collection_modifyitems(None, [nightly, nightly_marked, ordinary, ordinary_marked])

        nightly.add_marker.assert_called_once_with(pytest.mark.timeout(1200))
        nightly_marked.add_marker.assert_not_called()
        ordinary.add_marker.assert_not_called()
        ordinary_marked.add_marker.assert_not_called()


def _fake_item(markers, check_gpu_markers=True, cpu=False):
    item = Mock()
    item.nodeid = "tests/test_fake.py::test_fake"
    item.get_closest_marker.side_effect = lambda name: markers.get(name)
    item.config.getoption.side_effect = {"--check-gpu-markers": check_gpu_markers, "--cpu": cpu}.__getitem__
    item.config.stash = {}
    return item


def _run_protocol(item, allocations):
    with patch.object(root_conftest, "_num_cuda_allocations", side_effect=allocations):
        wrapper = root_conftest.pytest_runtest_protocol(item, None)
        next(wrapper)
        with pytest.raises(StopIteration):
            next(wrapper)


class TestGpuMarker:
    @pytest.mark.unit
    def test_gpu_only_tests_get_gpu_marker(self):
        gpu_only = _fake_item({"run_only_on": pytest.mark.run_only_on("GPU").mark})
        cpu_only = _fake_item({"run_only_on": pytest.mark.run_only_on("CPU").mark})
        unrestricted = _fake_item({})

        root_conftest._add_gpu_marker_to_gpu_only_tests([gpu_only, cpu_only, unrestricted])

        gpu_only.add_marker.assert_called_once_with(pytest.mark.gpu)
        cpu_only.add_marker.assert_not_called()
        unrestricted.add_marker.assert_not_called()

    @pytest.mark.unit
    def test_already_marked_gpu_only_test_is_not_marked_twice(self):
        item = _fake_item({"run_only_on": pytest.mark.run_only_on("GPU").mark, "gpu": pytest.mark.gpu.mark})

        root_conftest._add_gpu_marker_to_gpu_only_tests([item])

        item.add_marker.assert_not_called()

    @pytest.mark.unit
    def test_audit_records_unmarked_test_that_allocates_cuda_memory(self):
        item = _fake_item({})

        # Pin the CPU default device: other test modules may set a CUDA default at import time.
        with patch("torch.get_default_device", return_value=torch.device("cpu")):
            _run_protocol(item, allocations=[10, 12])

        assert item.config.stash[root_conftest._UNMARKED_CUDA_TESTS] == [item.nodeid]

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "markers,allocations",
        [({"gpu": pytest.mark.gpu.mark}, [10, 12]), ({}, [10, 10])],
        ids=["marked", "no-cuda-allocations"],
    )
    def test_audit_ignores_marked_or_cpu_only_tests(self, markers, allocations):
        item = _fake_item(markers)

        _run_protocol(item, allocations=allocations)

        assert root_conftest._UNMARKED_CUDA_TESTS not in item.config.stash

    @pytest.mark.unit
    def test_audit_ignores_tests_run_with_leaked_cuda_default_device(self):
        item = _fake_item({})

        with patch("torch.get_default_device", return_value=torch.device("cuda")):
            _run_protocol(item, allocations=[10, 12])

        assert root_conftest._UNMARKED_CUDA_TESTS not in item.config.stash

    @pytest.mark.unit
    @pytest.mark.parametrize("check_gpu_markers,cpu", [(False, False), (True, True)], ids=["disabled", "cpu-mode"])
    def test_audit_is_inactive_without_option_or_in_cpu_mode(self, check_gpu_markers, cpu):
        item = _fake_item({}, check_gpu_markers=check_gpu_markers, cpu=cpu)

        with patch.object(root_conftest, "_num_cuda_allocations") as num_allocations:
            wrapper = root_conftest.pytest_runtest_protocol(item, None)
            next(wrapper)
            with pytest.raises(StopIteration):
                next(wrapper)

        num_allocations.assert_not_called()

    @pytest.mark.unit
    def test_session_fails_when_unmarked_cuda_tests_were_found(self):
        session = Mock()
        session.config.stash = {root_conftest._UNMARKED_CUDA_TESTS: ["tests/test_fake.py::test_fake"]}
        session.exitstatus = pytest.ExitCode.OK

        root_conftest.pytest_sessionfinish(session, pytest.ExitCode.OK)

        assert session.exitstatus == pytest.ExitCode.TESTS_FAILED

    @pytest.mark.unit
    def test_num_cuda_allocations_is_zero_before_cuda_initialization(self):
        torch = Mock()
        torch.cuda.is_available.return_value = True
        torch.cuda.is_initialized.return_value = False

        assert root_conftest._num_cuda_allocations(torch) == 0
        torch.cuda.memory_stats.assert_not_called()


# Run in a separate pytest session: it replaces checkpoint restoration with a lightweight model that has a reference
# cycle (like ModelPT) and disables automatic garbage collection, so only the fixture's own cleanup can free a model.
_CHECKPOINT_LIFETIME_PLUGIN = textwrap.dedent(
    """
    import gc
    import json
    import os
    import types
    import weakref

    import torch

    _refs = []
    _alive_at_restore = []


    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(2, 2)
            self.cycle = types.MethodType(lambda self: self, self)
            self.joint = types.SimpleNamespace(num_classes_with_blank=5)
            self.decoder = types.SimpleNamespace(vocab_size=4)
            self.tokenizer = types.SimpleNamespace(vocab_size=4)

        def to_config_dict(self):
            return {}

        def training_step(self, batch, batch_idx):
            return self.lin(torch.ones(2)).sum()

        def transcribe(self, audio, batch_size, return_hypotheses=False):
            return [types.SimpleNamespace(text="x")] if return_hypotheses else ["x"]


    def _fake_restore(*args, **kwargs):
        _alive_at_restore.append(sum(ref() is not None for ref in _refs))
        model = _FakeModel()
        _refs.append(weakref.ref(model))
        return model


    def pytest_configure(config):
        gc.disable()
        from nemo.collections.asr.models import ASRModel

        ASRModel.restore_from = staticmethod(_fake_restore)


    def pytest_sessionfinish(session, exitstatus):
        with open(os.environ["LIFETIME_REPORT"], "w") as f:
            json.dump({"alive_at_restore": _alive_at_restore}, f)
    """
)


@pytest.mark.unit
def test_shared_architecture_fixture_frees_previous_checkpoint_before_next_restore(tmp_path):
    (tmp_path / "checkpoint_lifetime_plugin.py").write_text(_CHECKPOINT_LIFETIME_PLUGIN)
    report = tmp_path / "report.json"
    nightly_dir = NIGHTLY_CONFTEST_PATH.parent
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(tmp_path), str(nightly_dir), os.environ.get("PYTHONPATH", "")]),
        "LIFETIME_REPORT": str(report),
        "CUDA_VISIBLE_DEVICES": "",
        # Select two checkpoints so the fixture switches parameters once.
        "NEMO_MODEL_SUPPORT_SHARD": "0",
        "NEMO_MODEL_SUPPORT_NUM_SHARDS": "23",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "checkpoint_lifetime_plugin",
            "-p",
            "no:cacheprovider",
            "--noconftest",
            "-c",
            os.devnull,
            "--rootdir",
            str(tmp_path),
            str(nightly_dir / "test_model_support_asr_shared_architectures.py"),
        ],
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    # One restore per checkpoint, shared by its three tests; no earlier checkpoint is alive at the second restore.
    assert json.loads(report.read_text()) == {"alive_at_restore": [0, 0]}


GPU_SELECTION_SCRIPT = Path(__file__).parent / "functional_tests" / "_gpu_unit_test_selection.sh"


class TestFastTritonTilesAndGpuSelection:
    @pytest.mark.unit
    def test_fast_triton_tiles_patches_and_restores(self, monkeypatch):
        from nemo.core.utils.optional_libs import TRITON_AVAILABLE

        if not TRITON_AVAILABLE:
            pytest.skip("requires Triton")
        from nemo.collections.asr.parts.triton import packed_depthwise_conv, rel_pos_attention

        orig_block_r = packed_depthwise_conv.BLOCK_R
        orig_fwd = rel_pos_attention.FORWARD_TILES
        orig_bwd = rel_pos_attention.BACKWARD_TILES
        orig_wide = rel_pos_attention.BACKWARD_TILES_WIDE
        orig_cache = rel_pos_attention._tiles_in_use

        with monkeypatch.context() as mp:
            root_conftest.fast_triton_tiles.__wrapped__(mp)
            assert packed_depthwise_conv.BLOCK_R == 8
            assert rel_pos_attention.FORWARD_TILES == (orig_fwd[-1],)
            assert rel_pos_attention.BACKWARD_TILES == (orig_bwd[-1],)
            assert rel_pos_attention.BACKWARD_TILES_WIDE == (orig_wide[-1],)
            assert rel_pos_attention._tiles_in_use == {}
            assert rel_pos_attention._tiles_in_use is not orig_cache

        assert packed_depthwise_conv.BLOCK_R == orig_block_r
        assert rel_pos_attention.FORWARD_TILES == orig_fwd
        assert rel_pos_attention.BACKWARD_TILES == orig_bwd
        assert rel_pos_attention.BACKWARD_TILES_WIDE == orig_wide
        assert rel_pos_attention._tiles_in_use is orig_cache

    @pytest.mark.unit
    def test_gpu_selection_schedule_override_and_fail_closed(self, tmp_path):
        assert _eval_gpu_selection(tmp_path, {"CI_EVENT_NAME": "schedule"}) == [
            "-m",
            "not pleasefixme",
            "--check-gpu-markers",
        ]
        # Scheduled nightly runs always execute the full suite even if RUN_PRODUCTION_KERNEL_TESTS=0.
        assert _eval_gpu_selection(tmp_path, {"CI_EVENT_NAME": "schedule", "RUN_PRODUCTION_KERNEL_TESTS": "0"}) == [
            "-m",
            "not pleasefixme",
            "--check-gpu-markers",
        ]
        assert _eval_gpu_selection(
            tmp_path, {"CI_EVENT_NAME": "pull_request", "RUN_PRODUCTION_KERNEL_TESTS": "1"}
        ) == ["-m", "gpu and not pleasefixme"]
        assert _eval_gpu_selection(tmp_path, {"CI_EVENT_NAME": "push", "RUN_PRODUCTION_KERNEL_TESTS": "0"}) == [
            "-m",
            "gpu and not pleasefixme and not production_kernel",
        ]
        # Unrecognized override values and non-git directories fail closed and keep production_kernel enabled.
        assert _eval_gpu_selection(
            tmp_path, {"CI_EVENT_NAME": "pull_request", "RUN_PRODUCTION_KERNEL_TESTS": "unexpected"}
        ) == ["-m", "gpu and not pleasefixme"]
        assert _eval_gpu_selection(tmp_path, {"CI_EVENT_NAME": "pull_request"}) == [
            "-m",
            "gpu and not pleasefixme",
        ]

    @pytest.mark.unit
    def test_gpu_selection_detects_triton_diff_across_git_modes(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        _init_git_repo(repo)

        def git(*args) -> str:
            return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

        base_sha = git("rev-parse", "HEAD")

        # HEAD == origin/main without an explicit base fails closed (cannot determine push range).
        assert _eval_gpu_selection(repo, {"CI_EVENT_NAME": "push"}) == ["-m", "gpu and not pleasefixme"]

        # Regular PR / copy-pr-bot mirror branch touching only non-Triton files excludes production_kernel.
        git("checkout", "-b", "pull-request/123")
        (repo / "README.md").write_text("regular change\n")
        git("commit", "-am", "regular change")
        assert _eval_gpu_selection(repo, {"CI_EVENT_NAME": "pull_request", "GITHUB_BASE_REF": "main"}) == [
            "-m",
            "gpu and not pleasefixme and not production_kernel",
        ]
        assert _eval_gpu_selection(repo, {"CI_EVENT_NAME": "push"}) == [
            "-m",
            "gpu and not pleasefixme and not production_kernel",
        ]
        assert _eval_gpu_selection(repo, {"CI_EVENT_NAME": "push", "CI_BASE_SHA": base_sha}) == [
            "-m",
            "gpu and not pleasefixme and not production_kernel",
        ]
        # Missing remote ref for GITHUB_BASE_REF or unreachable CI_BASE_SHA fails closed.
        assert _eval_gpu_selection(repo, {"CI_EVENT_NAME": "pull_request", "GITHUB_BASE_REF": "missing-base"}) == [
            "-m",
            "gpu and not pleasefixme",
        ]
        assert _eval_gpu_selection(repo, {"CI_EVENT_NAME": "push", "CI_BASE_SHA": "deadbeef" * 5}) == [
            "-m",
            "gpu and not pleasefixme",
        ]

        # Commit touching a Triton kernel file enables production_kernel.
        triton_file = repo / "nemo" / "collections" / "asr" / "parts" / "triton" / "packed_depthwise_conv.py"
        triton_file.parent.mkdir(parents=True)
        triton_file.write_text("# kernel edit\n")
        git("add", str(triton_file))
        git("commit", "-m", "edit triton kernel")
        assert _eval_gpu_selection(repo, {"CI_EVENT_NAME": "pull_request", "GITHUB_BASE_REF": "main"}) == [
            "-m",
            "gpu and not pleasefixme",
        ]
        assert _eval_gpu_selection(repo, {"CI_EVENT_NAME": "push"}) == [
            "-m",
            "gpu and not pleasefixme",
        ]
        assert _eval_gpu_selection(repo, {"CI_EVENT_NAME": "push", "CI_BASE_SHA": base_sha}) == [
            "-m",
            "gpu and not pleasefixme",
        ]

        # Depth-1 clone of the kernel commit has no reachable base ref -> fails closed and keeps production_kernel.
        shallow_kernel = tmp_path / "shallow_kernel"
        subprocess.run(
            ["git", "clone", "--depth=1", "--branch", "pull-request/123", f"file://{repo}", str(shallow_kernel)],
            check=True,
            capture_output=True,
            text=True,
        )
        assert _eval_gpu_selection(shallow_kernel, {"CI_EVENT_NAME": "push"}) == [
            "-m",
            "gpu and not pleasefixme",
        ]
        assert _eval_gpu_selection(shallow_kernel, {"CI_EVENT_NAME": "pull_request", "GITHUB_BASE_REF": "main"}) == [
            "-m",
            "gpu and not pleasefixme",
        ]

        # Multi-commit mirror push: kernel commit followed by a docs commit still compares complete PR vs base.
        (repo / "README.md").write_text("docs followup\n")
        git("commit", "-am", "docs followup")
        assert _eval_gpu_selection(repo, {"CI_EVENT_NAME": "pull_request", "GITHUB_BASE_REF": "main"}) == [
            "-m",
            "gpu and not pleasefixme",
        ]
        assert _eval_gpu_selection(repo, {"CI_EVENT_NAME": "push"}) == [
            "-m",
            "gpu and not pleasefixme",
        ]
        assert _eval_gpu_selection(repo, {"CI_EVENT_NAME": "push", "CI_BASE_SHA": base_sha}) == [
            "-m",
            "gpu and not pleasefixme",
        ]

        # Depth-1 clone of the trailing docs commit also fails closed (no base comparison available).
        shallow_docs = tmp_path / "shallow_docs"
        subprocess.run(
            ["git", "clone", "--depth=1", "--branch", "pull-request/123", f"file://{repo}", str(shallow_docs)],
            check=True,
            capture_output=True,
            text=True,
        )
        assert _eval_gpu_selection(shallow_docs, {"CI_EVENT_NAME": "push"}) == [
            "-m",
            "gpu and not pleasefixme",
        ]
        # Even with a disjoint depth-1 origin/main (no merge-base), selector fails closed.
        subprocess.run(
            ["git", "fetch", "--depth=1", "origin", "main:refs/remotes/origin/main"],
            cwd=shallow_docs,
            check=True,
            capture_output=True,
            text=True,
        )
        assert _eval_gpu_selection(shallow_docs, {"CI_EVENT_NAME": "push"}) == [
            "-m",
            "gpu and not pleasefixme",
        ]
        assert _eval_gpu_selection(shallow_docs, {"CI_EVENT_NAME": "pull_request", "GITHUB_BASE_REF": "main"}) == [
            "-m",
            "gpu and not pleasefixme",
        ]

        # Also detects *_triton.py modules outside a /triton/ directory.
        git("checkout", "-b", "pull-request/124", "main")
        turbo_triton = repo / "nemo" / "collections" / "asr" / "parts" / "turbo_transducer" / "rnnt_loss_triton.py"
        turbo_triton.parent.mkdir(parents=True)
        turbo_triton.write_text("# turbo kernel edit\n")
        git("add", str(turbo_triton))
        git("commit", "-m", "edit turbo triton kernel")
        (repo / "README.md").write_text("docs after turbo edit\n")
        git("commit", "-am", "docs after turbo edit")
        assert _eval_gpu_selection(repo, {"CI_EVENT_NAME": "push"}) == [
            "-m",
            "gpu and not pleasefixme",
        ]


def _eval_gpu_selection(cwd: Path, env: dict[str, str]) -> list[str]:
    """Source `_gpu_unit_test_selection.sh` under strict bash modes and return `GPU_TEST_SELECTION` elements."""
    run_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"CI_EVENT_NAME", "CI_BASE_SHA", "GITHUB_BASE_REF", "RUN_PRODUCTION_KERNEL_TESTS"}
    }
    run_env.update(env)
    script = f'set -euo pipefail; source "{GPU_SELECTION_SCRIPT}"; printf "%s\\0" "${{GPU_TEST_SELECTION[@]}}"'
    result = subprocess.run(["bash", "-c", script], cwd=cwd, env=run_env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout.split("\0")[:-1]


def _init_git_repo(repo: Path) -> None:
    def git(*args):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)

    git("init", "-b", "main")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test User")
    (repo / "README.md").write_text("base\n")
    git("add", "README.md")
    git("commit", "-m", "initial")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
