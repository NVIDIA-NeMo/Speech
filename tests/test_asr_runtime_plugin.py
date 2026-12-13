# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ASR timeout diagnostics must be live and must not change test outcomes."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tests import asr_runtime_plugin


@pytest.mark.unit
@pytest.mark.parametrize(
    "exception,duration,status",
    [
        (None, 1.25, "passed"),
        (RuntimeError("setup failed"), 0.01, "failed"),
        (pytest.skip.Exception("skip"), 0.01, "skipped"),
        (pytest.xfail.Exception("xfail"), 0.01, "skipped"),
    ],
)
def test_fixture_reports_preserve_success_failure_and_skip_outcomes(exception, duration, status):
    reporter = Mock()
    config = SimpleNamespace(
        pluginmanager=SimpleNamespace(getplugin=lambda name: reporter if name == "terminalreporter" else None)
    )
    fixture = SimpleNamespace(argname="checkpoint", scope="session")
    request = SimpleNamespace(config=config)
    outcome = SimpleNamespace(excinfo=(type(exception), exception, None) if exception is not None else None)
    with patch.object(asr_runtime_plugin.time, "perf_counter", side_effect=[10.0, 10.0 + duration]):
        hook = asr_runtime_plugin.pytest_fixture_setup(fixture, request)
        next(hook)
        with pytest.raises(StopIteration):
            hook.send(outcome)
    record = json.loads(reporter.write_line.call_args.args[0].removeprefix("ASR timing: "))
    assert record == {
        "fixture": "checkpoint",
        "scope": "session",
        "seconds": duration,
        "outcome": status,
    }
    reporter.flush.assert_called_once_with()


@pytest.mark.unit
def test_fast_fixture_stays_quiet_and_a_missing_terminal_is_supported():
    reporter = Mock()
    config = SimpleNamespace(
        pluginmanager=SimpleNamespace(getplugin=lambda name: reporter if name == "terminalreporter" else None)
    )
    fixture = SimpleNamespace(argname="fast", scope="function")
    request = SimpleNamespace(config=config)
    with patch.object(asr_runtime_plugin.time, "perf_counter", side_effect=[10.0, 10.01]):
        hook = asr_runtime_plugin.pytest_fixture_setup(fixture, request)
        next(hook)
        with pytest.raises(StopIteration):
            hook.send(SimpleNamespace(excinfo=None))
    reporter.write_line.assert_not_called()
    config.pluginmanager.getplugin = lambda name: None
    asr_runtime_plugin._write_record(config, {"phase": "setup"})


@pytest.mark.unit
@pytest.mark.parametrize("phase", ["setup", "call", "teardown"])
@pytest.mark.parametrize("duration,failed", [(0.01, False), (1.25, False), (0.01, True)])
def test_reports_keep_phase_duration_and_outcome(phase, duration, failed):
    reporter = Mock()
    config = SimpleNamespace(
        pluginmanager=SimpleNamespace(getplugin=lambda name: reporter if name == "terminalreporter" else None)
    )
    report = SimpleNamespace(
        nodeid="tests/example.py::test_example",
        when=phase,
        duration=duration,
        failed=failed,
        outcome="failed" if failed else "passed",
        longreprtext="failure details",
    )
    result = Mock()
    result.get_result.return_value = report
    hook = asr_runtime_plugin.pytest_runtest_makereport(SimpleNamespace(config=config), None)
    next(hook)
    with pytest.raises(StopIteration):
        hook.send(result)
    if duration < 1 and not failed:
        reporter.write_line.assert_not_called()
    else:
        record = json.loads(reporter.write_line.call_args_list[0].args[0].removeprefix("ASR timing: "))
        assert record == {"nodeid": report.nodeid, "phase": phase, "seconds": duration, "outcome": report.outcome}
        if failed:
            assert reporter.write_line.call_args_list[1].args[0] == "failure details"


@pytest.mark.unit
def test_missing_cpu_quota_is_reported_as_unknown():
    with patch.object(asr_runtime_plugin.Path, "read_text", side_effect=OSError("unavailable")):
        assert asr_runtime_plugin._read_cpu_limit("cpu.max") is None


@pytest.mark.unit
@pytest.mark.parametrize("failure_phase", [None, "setup", "call", "teardown", "skip", "xfail"])
def test_records_and_tracebacks_are_written_before_the_session_ends(tmp_path, failure_phase):
    """A later test checks the file while pytest is still running, before its duration/failure summaries."""
    root = Path(__file__).resolve().parents[1]
    (tmp_path / "conftest.py").write_text(
        textwrap.dedent(
            """
            from itertools import count
            from types import SimpleNamespace
            from tests import asr_runtime_plugin

            import pytest

            @pytest.fixture
            def traced_fixture():
                yield

            def pytest_configure(config):
                # Only replace the plugin's clock, not Python's shared time module or pytest's timer.
                asr_runtime_plugin.time = SimpleNamespace(perf_counter=count(step=2.0).__next__)
            """
        )
    )
    source = '''
import os
from pathlib import Path
import pytest

@pytest.fixture
def may_fail():
    if FAILURE_PHASE == "skip":
        pytest.skip("ASR_SKIP_SENTINEL")
    if FAILURE_PHASE == "xfail":
        pytest.xfail("ASR_XFAIL_SENTINEL")
    if FAILURE_PHASE == "setup":
        raise RuntimeError("ASR_SETUP_SENTINEL")
    yield
    if FAILURE_PHASE == "teardown":
        raise RuntimeError("ASR_TEARDOWN_SENTINEL")


def test_01_observed(traced_fixture, may_fail):
    if FAILURE_PHASE == "call":
        raise AssertionError("ASR_CALL_SENTINEL")


def test_02_output_is_already_on_disk():
    text = Path(os.environ["ASR_DIAGNOSTIC_OUTPUT"]).read_text()
    assert '"fixture": "traced_fixture"' in text
    if FAILURE_PHASE in ("skip", "xfail"):
        assert '"outcome": "skipped"' in text
        assert '"outcome": "failed"' not in text
    elif FAILURE_PHASE is not None:
        assert "ASR_" + FAILURE_PHASE.upper() + "_SENTINEL" in text
        assert '"outcome": "failed"' in text
        assert '"phase": "' + FAILURE_PHASE + '"' in text
'''
    (tmp_path / "test_observed.py").write_text("FAILURE_PHASE = " + repr(failure_phase) + "\n" + source)
    output = tmp_path / "output.txt"
    env = {
        **os.environ,
        "PYTHONPATH": str(root),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTEST_ADDOPTS": "",
        "ASR_DIAGNOSTIC_OUTPUT": str(output),
    }
    with output.open("w") as stream:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-c",
                os.devnull,
                "--rootdir",
                str(tmp_path),
                "-p",
                "tests.asr_runtime_plugin",
                "-v",
                str(tmp_path / "test_observed.py"),
            ],
            cwd=tmp_path,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=60,
        )
    text = output.read_text()
    assert result.returncode == (1 if failure_phase in ("setup", "call", "teardown") else 0), text
    assert "test_02_output_is_already_on_disk PASSED" in text, text
    assert "ASR runtime: " in text, text
    assert ('2 passed' if failure_phase in (None, "teardown") else '1 passed') in text, text
