# SPDX-FileCopyrightText: Copyright (c) 2020, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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
import logging
import os
import os.path
import shutil
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from os import mkdir
from os.path import dirname, exists, getsize, join
from pathlib import Path
from shutil import rmtree
from typing import Tuple

import pytest

from nemo.utils.metaclasses import Singleton
from nemo.utils.tar_utils import safe_extract

# Those variables probably should go to main NeMo configuration file (config.yaml).
__TEST_DATA_FILENAME = "test_data.tar.gz"
__TEST_DATA_URL = "https://github.com/NVIDIA-NeMo/Speech/releases/download/v1.0.0rc1/"
__TEST_DATA_SUBDIR = ".data"
__TEST_DATA_DOWNLOAD_ATTEMPTS = 5
__TEST_DATA_DOWNLOAD_BACKOFF_SECONDS = 2


def _retry_url_operation(operation):
    """Retry a URL operation with exponential backoff."""
    for attempt in range(1, __TEST_DATA_DOWNLOAD_ATTEMPTS + 1):
        try:
            return operation()
        except (OSError, urllib.error.URLError):
            if attempt == __TEST_DATA_DOWNLOAD_ATTEMPTS:
                raise
            time.sleep(__TEST_DATA_DOWNLOAD_BACKOFF_SECONDS * 2 ** (attempt - 1))

    raise RuntimeError("URL retry loop completed without returning or raising")


def pytest_addoption(parser):
    """
    Additional command-line arguments passed to pytest.
    For now:
        --cpu: use CPU during testing (DEFAULT: GPU)
        --use_local_test_data: use local test data/skip downloading from URL/GitHub (DEFAULT: False)
    """
    parser.addoption(
        '--cpu', action='store_true', help="pass that argument to use CPU during testing (DEFAULT: False = GPU)"
    )
    parser.addoption(
        '--use_local_test_data',
        action='store_true',
        help="pass that argument to use local test data/skip downloading from URL/GitHub (DEFAULT: False)",
    )
    parser.addoption(
        '--with_downloads',
        action='store_true',
        help="pass this argument to active tests which download models from the cloud.",
    )
    parser.addoption(
        '--relax_numba_compat',
        action='store_false',
        help="numba compatibility checks will be relaxed to just availability of cuda, "
        "without cuda compatibility matrix check",
    )
    parser.addoption(
        "--nightly",
        action="store_true",
        help="pass this argument to activate tests which have been marked as nightly for nightly quality assurance.",
    )
    parser.addoption(
        "--check-gpu-markers",
        action="store_true",
        help="fail the session if a test without the `gpu` marker allocates CUDA memory (GPU mode only).",
    )


@pytest.fixture
def device(request):
    """Simple fixture returning string denoting the device [CPU | GPU]"""
    if request.config.getoption("--cpu"):
        return "CPU"
    else:
        return "GPU"


def pytest_itemcollected(item):
    # Runs before `-m` filtering, so `-m gpu` also selects `run_only_on('GPU')` tests.
    _add_gpu_marker_to_gpu_only_tests([item])


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    if not item.config.getoption("--check-gpu-markers") or item.config.getoption("--cpu"):
        yield
        return
    import torch

    on_cpu_by_default = torch.get_default_device().type == "cpu"
    before = _num_cuda_allocations(torch)
    yield
    if on_cpu_by_default and item.get_closest_marker("gpu") is None and _num_cuda_allocations(torch) > before:
        item.config.stash.setdefault(_UNMARKED_CUDA_TESTS, []).append(item.nodeid)


def pytest_sessionfinish(session, exitstatus):
    unmarked = session.config.stash.get(_UNMARKED_CUDA_TESTS, [])
    if unmarked:
        print(
            "\nThese tests allocated CUDA memory but lack `@pytest.mark.gpu`, so the GPU unit-test jobs skip them:\n  "
            + "\n  ".join(unmarked)
        )
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_runtest_setup(item):
    # Skip in a hook rather than an autouse fixture: hooks run before any fixture is set up, so a skipped test
    # does not first instantiate expensive session-scoped fixtures such as pretrained models.
    marker = item.get_closest_marker('run_only_on')
    if marker is not None:
        device = "CPU" if item.config.getoption("--cpu") else "GPU"
        if marker.args[0] != device:
            pytest.skip('skipped on this device: {}'.format(device))

    if item.get_closest_marker("with_downloads") and not item.config.getoption("--with_downloads"):
        pytest.skip("Pass --with_downloads to download and cache pretrained models.")
    if item.get_closest_marker("nightly") and not item.config.getoption("--nightly"):
        pytest.skip("Pass --nightly to run nightly QA tests.")


@pytest.fixture(autouse=True)
def cleanup_local_folder():
    # Asserts in fixture are not recommended, but I'd rather stop users from deleting expensive training runs
    assert not Path("./lightning_logs").exists()
    assert not Path("./NeMo_experiments").exists()
    assert not Path("./nemo_experiments").exists()

    yield

    if Path("./lightning_logs").exists():
        rmtree('./lightning_logs', ignore_errors=True)
    if Path("./NeMo_experiments").exists():
        rmtree('./NeMo_experiments', ignore_errors=True)
    if Path("./nemo_experiments").exists():
        rmtree('./nemo_experiments', ignore_errors=True)


@pytest.fixture(autouse=True)
def reset_singletons():
    Singleton._Singleton__instances = {}


@pytest.fixture(autouse=True)
def reset_env_vars():
    # Store the original environment variables before the test
    original_env = dict(os.environ)

    # Run the test
    yield

    # After the test, restore the original environment
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture(scope="session")
def test_data_dir(pytestconfig):
    """Prepare the shared archive once, when the first test or fixture needs it."""
    test_dir = join(dirname(__file__), __TEST_DATA_SUBDIR)
    _prepare_test_data(test_dir, pytestconfig.option.use_local_test_data)
    return test_dir


def extract_data_from_tar(test_dir, test_data_archive, url=None, local_data=False):
    # Remove .data folder.
    if exists(test_dir):
        if not local_data:
            rmtree(test_dir)
        else:
            with tempfile.TemporaryDirectory() as temp_dir:
                print("Copying local tarfile to temporary storage..")
                shutil.copy2(test_data_archive, temp_dir)
                print("Deleting test dir to cleanup old data")
                rmtree(test_dir)
                mkdir(test_dir)
                print("Restoring local tarfile to test dir")
                shutil.copy2(os.path.join(temp_dir, os.path.basename(test_data_archive)), test_data_archive)

    # Create one .data folder.
    if not exists(test_dir):
        mkdir(test_dir)

    # Download (if required)
    if url is not None and not local_data:
        _retry_url_operation(lambda: urllib.request.urlretrieve(url, test_data_archive))

    # Extract tar
    print("Extracting the `{}` test archive, please wait...".format(test_data_archive))
    with tarfile.open(test_data_archive) as tar:
        safe_extract(tar, test_dir)


@pytest.fixture(scope="session")
def k2_is_appropriate() -> Tuple[bool, str]:
    try:
        from nemo.core.utils.k2_guard import k2  # noqa: E402

        return True, "k2 is appropriate."
    except Exception as e:
        logging.exception(e, exc_info=True)
        return False, "k2 is not available or does not meet the requirements."


@pytest.fixture(scope="session")
def k2_cuda_is_enabled(k2_is_appropriate) -> Tuple[bool, str]:
    if not k2_is_appropriate[0]:
        return k2_is_appropriate

    import torch  # noqa: E402

    from nemo.core.utils.k2_guard import k2  # noqa: E402

    if torch.cuda.is_available() and k2.with_cuda:
        return True, "k2 supports CUDA."
    elif torch.cuda.is_available():
        return False, "k2 does not support CUDA. Consider using a k2 build with CUDA support."
    else:
        return False, "k2 needs CUDA to be available in torch."


@pytest.fixture
def fast_triton_tiles(monkeypatch):
    """Pin small single-stage Triton tiles for packed ASR kernels to cut cold JIT compile time."""
    from nemo.core.utils.optional_libs import TRITON_AVAILABLE

    if not TRITON_AVAILABLE:
        return
    from nemo.collections.asr.parts.triton import packed_depthwise_conv, rel_pos_attention

    monkeypatch.setattr(packed_depthwise_conv, "BLOCK_R", 8)
    for name in ("FORWARD_TILES", "FORWARD_TILES_WINDOW", "BACKWARD_TILES", "BACKWARD_TILES_WIDE"):
        monkeypatch.setattr(rel_pos_attention, name, (getattr(rel_pos_attention, name)[-1],))
    monkeypatch.setattr(rel_pos_attention, "_tiles_in_use", {})


@pytest.fixture
def disable_triton_autotune_benchmarking(monkeypatch):
    """Select the smallest valid Triton autotune config without benchmarking all candidates."""
    try:
        from triton.runtime.autotuner import Autotuner
    except ImportError:
        return

    from tests.triton_test_utils import build_fast_autotuner_run, get_triton_fallback_errors

    monkeypatch.setattr(Autotuner, "run", build_fast_autotuner_run(get_triton_fallback_errors()))


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "run_only_on(device): runs the test only on a given device [CPU | GPU]",
    )
    config.addinivalue_line(
        "markers",
        "with_downloads: runs tests that download pretrained models.",
    )
    config.addinivalue_line(
        "markers",
        "nightly: runs the nightly test for QA.",
    )

    if config.option.relax_numba_compat is not None:
        from nemo.core.utils import numba_utils

        print("Setting numba compat :", config.option.relax_numba_compat)
        numba_utils.set_numba_compat_strictness(strict=config.option.relax_numba_compat)


def _prepare_test_data(test_dir, use_local_test_data):
    test_data_archive = join(test_dir, __TEST_DATA_FILENAME)
    try:
        local_size = getsize(test_data_archive)
    except FileNotFoundError:
        local_size = None

    if use_local_test_data:
        if local_size is None:
            pytest.exit(f"Test data `{test_data_archive}` is not present in the system")
        extract_data_from_tar(test_dir, test_data_archive, local_data=True)
        return

    url = __TEST_DATA_URL + __TEST_DATA_FILENAME
    try:
        with _retry_url_operation(lambda: urllib.request.urlopen(url, timeout=300)) as response:
            remote_size = int(response.info()["Content-Length"])
    except OSError:
        if local_size is None:
            pytest.exit(f"Test data not present in the system and cannot access the '{url}' URL")
        print(f"Cannot access '{url}', using the local archive in '{test_dir}'.")
        return

    if local_size != remote_size:
        print(f"Downloading `{__TEST_DATA_FILENAME}` from `{__TEST_DATA_URL}`, please wait...")
        extract_data_from_tar(test_dir, test_data_archive, url=url)


_UNMARKED_CUDA_TESTS = pytest.StashKey[list]()


def _add_gpu_marker_to_gpu_only_tests(items):
    """Tests restricted to GPU need a GPU job, so `run_only_on('GPU')` implies the `gpu` marker."""
    for item in items:
        marker = item.get_closest_marker('run_only_on')
        if marker is not None and marker.args[0] == "GPU" and item.get_closest_marker("gpu") is None:
            item.add_marker(pytest.mark.gpu)


def _num_cuda_allocations(torch) -> int:
    """Cumulative number of CUDA allocations in this process (0 before CUDA is initialized)."""
    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return 0
    return torch.cuda.memory_stats().get("allocation.all.allocated", 0)
