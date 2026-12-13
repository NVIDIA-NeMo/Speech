# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live ASR shard diagnostics, enabled with ``-p tests.asr_runtime_plugin``.

Unlike pytest's final duration table, these records survive a later command timeout.
The plugin observes fixtures and test reports without changing their results or thread settings.
"""

import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import pytest


def pytest_report_header(config):
    import torch

    runtime = {
        "torch": torch.__version__,
        "cuda_initialized": torch.cuda.is_initialized(),
        "intraop_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "cpu_affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "cpu_quota": _read_cpu_limit("cpu.max"),
        "cpu_quota_v1_us": _read_cpu_limit("cpu/cpu.cfs_quota_us"),
        "cpu_period_v1_us": _read_cpu_limit("cpu/cpu.cfs_period_us"),
    }
    return "ASR runtime: " + json.dumps(runtime, sort_keys=True)


@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef, request):
    start = time.perf_counter()
    outcome = yield
    duration = time.perf_counter() - start
    status = "passed"
    if outcome.excinfo is not None:
        status = (
            "skipped" if isinstance(outcome.excinfo[1], (pytest.skip.Exception, pytest.xfail.Exception)) else "failed"
        )
    if duration >= 1.0 or status != "passed":
        _write_record(
            request.config,
            {
                "fixture": fixturedef.argname,
                "scope": fixturedef.scope,
                "seconds": round(duration, 3),
                "outcome": status,
            },
        )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.duration >= 1.0 or report.failed:
        _write_record(
            item.config,
            {
                "nodeid": report.nodeid,
                "phase": report.when,
                "seconds": round(report.duration, 3),
                "outcome": report.outcome,
            },
        )
    if report.failed:
        _write_line(item.config, report.longreprtext)


def _write_record(config, record):
    _write_line(config, "ASR timing: " + json.dumps(record, sort_keys=True))


def _write_line(config, line):
    reporter = config.pluginmanager.getplugin("terminalreporter")
    if reporter is None:
        return
    capture = config.pluginmanager.getplugin("capturemanager")
    # Fixture hooks run inside pytest's capture context. Flushing there alone still hides successful setup.
    with capture.global_and_fixture_disabled() if capture is not None else nullcontext():
        reporter.write_line(line)
        reporter.flush()


def _read_cpu_limit(filename):
    try:
        return (Path("/sys/fs/cgroup") / filename).read_text().strip()
    except OSError:
        return None
