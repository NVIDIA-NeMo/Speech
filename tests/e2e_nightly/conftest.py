# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

"""Shared fixtures for per-model functional tests."""

import importlib.util
from pathlib import Path

import pytest


@pytest.fixture(scope="session", autouse=True)
def disable_triton_autotune_benchmarking_nightly():
    """Select the smallest valid Triton autotune config without benchmarking all candidates.

    Nightly model-support tests still execute real Triton kernels on GPU, but avoid spending
    ~75-85s per model (or ~170-263s per shared-architecture shard) on cold autotune sweeps.
    """
    try:
        import triton.runtime.autotuner as triton_autotuner
    except ImportError:
        yield
        return

    triton_utils = _load_triton_test_utils()
    if triton_utils is None:
        yield
        return

    autotuner_cls = getattr(triton_autotuner, "Autotuner", None)
    already_patched = autotuner_cls is not None and hasattr(autotuner_cls.run, triton_utils.ORIG_RUN_ATTR)
    patched = triton_utils.patch_triton_autotuner(triton_autotuner)
    try:
        yield
    finally:
        if patched and not already_patched and autotuner_cls is not None:
            orig_run = getattr(autotuner_cls.run, triton_utils.ORIG_RUN_ATTR, None)
            if orig_run is not None:
                autotuner_cls.run = orig_run


def pytest_collection_modifyitems(config, items):
    # Model-support tests download and restore released checkpoints of up to a few billion parameters,
    # which can exceed the repository-wide 300-second per-test timeout from pyproject.toml.
    # The hook receives every collected item, so restrict it to the items in this directory.
    nightly_dir = Path(__file__).parent
    for item in items:
        if Path(item.path).is_relative_to(nightly_dir) and item.get_closest_marker("timeout") is None:
            item.add_marker(pytest.mark.timeout(1200))


def _load_triton_test_utils():
    try:
        from tests import triton_test_utils

        return triton_test_utils
    except ImportError:
        helper_path = Path(__file__).resolve().parents[1] / "triton_test_utils.py"
        spec = importlib.util.spec_from_file_location("triton_test_utils", helper_path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
