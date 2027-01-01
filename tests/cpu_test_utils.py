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

"""Shared CPU unit-test acceleration utilities (Numba warmup, forkserver preload, thread caps)."""

from __future__ import annotations

import importlib
import multiprocessing.forkserver as mp_forkserver
import os
from contextlib import ExitStack, contextmanager, suppress
from typing import Iterator, Sequence

import torch
import torch.multiprocessing as mp

DEFAULT_MAX_CPU_TEST_THREADS = 4


def warm_librosa_numba_cache(
    modules: Sequence[str] = ("librosa.core.audio", "librosa.filters", "librosa.util.utils"),
) -> None:
    """Compile librosa's lazy Numba ufuncs at OPT=0 so cold CI shards avoid a ~15s spike on the first test."""
    try:
        import numba
    except ImportError:
        return

    prev_opt = numba.config.OPT
    numba.config.OPT = type(prev_opt)(0)
    try:
        for mod_name in modules:
            importlib.import_module(mod_name)
    finally:
        numba.config.OPT = prev_opt


def ensure_cpu_forkserver(preload_modules: Sequence[str]) -> bool:
    """Start one clean single-threaded CPU forkserver with ``preload_modules`` loaded."""
    if "forkserver" not in mp.get_all_start_methods():
        return False
    if mp_forkserver._forkserver._forkserver_pid is not None:
        return all(mod in _PRELOADED_MODULES for mod in preload_modules)

    unique_modules = list(dict.fromkeys([__name__, *preload_modules]))
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload(unique_modules)

    env_overrides = {
        _FORKSERVER_ENV: "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    previous = {key: os.environ.get(key) for key in env_overrides}
    os.environ.update(env_overrides)
    try:
        mp_forkserver.ensure_running()
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    proc = ctx.Process(target=_noop_forkserver_worker)
    proc.start()
    proc.join()
    if proc.exitcode == 0:
        _PRELOADED_MODULES.update(unique_modules)
        return True
    return False


def cpu_mp_start_method(preload_module: str | None = None) -> str:
    """Return ``'forkserver'`` when the shared CPU forkserver is ready for ``preload_module``, else ``'spawn'``."""
    if preload_module is None:
        return "forkserver" if _PRELOADED_MODULES else "spawn"
    if preload_module in _PRELOADED_MODULES:
        return "forkserver"
    if ensure_cpu_forkserver([preload_module]):
        return "forkserver"
    return "spawn"


@contextmanager
def cap_cpu_torch_threads(is_cpu_run: bool, max_threads: int = DEFAULT_MAX_CPU_TEST_THREADS) -> Iterator[None]:
    """Avoid OpenMP/BLAS thread oversubscription on many-core CI hosts when ``OMP_NUM_THREADS`` is unset."""
    if not is_cpu_run or os.environ.get("OMP_NUM_THREADS") is not None:
        yield
        return
    previous = torch.get_num_threads()
    if previous <= max_threads:
        yield
        return
    torch.set_num_threads(max_threads)
    with ExitStack() as stack:
        with suppress(ImportError):
            import threadpoolctl

            stack.enter_context(threadpoolctl.threadpool_limits(limits=max_threads))
        try:
            yield
        finally:
            torch.set_num_threads(previous)


_FORKSERVER_ENV = "_NEMO_CPU_TEST_FORKSERVER"
_PRELOADED_MODULES: set[str] = set()


def _noop_forkserver_worker() -> None:
    return None


if os.environ.get(_FORKSERVER_ENV) == "1":
    # Pre-initialize single-threaded CPU execution and the PyTorch CUDA device guard inside the
    # clean forkserver process before forking distributed CPU workers.
    torch.set_num_threads(1)
    torch._C._ensureCUDADeviceGuardSet()
