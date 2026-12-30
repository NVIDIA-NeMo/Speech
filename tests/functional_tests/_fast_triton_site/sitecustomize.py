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

"""Test-only sitecustomize hook for skipping Triton autotune benchmark sweeps in CI subprocesses.

Always chain-loads any downstream ``sitecustomize.py`` on ``sys.path`` first so container/system hooks
(such as coverage startup) remain intact. When ``NEMO_CI_FAST_TRITON_AUTOTUNE=1`` is set, installs a
lazy ``sys.meta_path`` loader wrapper that patches ``triton.runtime.autotuner.Autotuner.run`` only when
``triton.runtime.autotuner`` is actually imported (zero eager Triton import overhead at startup).
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys
from contextlib import suppress
from pathlib import Path

_ENV_VAR = "NEMO_CI_FAST_TRITON_AUTOTUNE"
_TARGET_MODULE = "triton.runtime.autotuner"
_UTILS_MODULE_NAME = "_nemo_triton_test_utils"


def _safe_resolve(path_entry: str) -> Path | None:
    try:
        return Path(path_entry).resolve()
    except OSError:
        return None


def _chain_load_downstream_sitecustomize() -> None:
    own_file = Path(__file__).resolve()
    own_dir = own_file.parent

    # Only search sys.path entries strictly after our own directory when present so an upstream
    # sitecustomize.py that chained into us cannot trigger infinite recursion.
    own_idx = None
    for idx, entry in enumerate(sys.path):
        if _safe_resolve(entry) == own_dir:
            own_idx = idx
            break

    raw_tail = sys.path[own_idx + 1 :] if own_idx is not None else sys.path
    remaining_paths = [entry for entry in raw_tail if _safe_resolve(entry) != own_dir]
    if not remaining_paths:
        return

    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", remaining_paths)
    if spec is None or spec.loader is None:
        return
    if spec.origin is not None and _safe_resolve(spec.origin) == own_file:
        return

    downstream = importlib.util.module_from_spec(spec)
    if hasattr(spec.loader, "exec_module"):
        spec.loader.exec_module(downstream)
    elif hasattr(spec.loader, "load_module"):
        spec.loader.load_module(spec.name)


def _load_triton_test_utils():
    cached = sys.modules.get(_UTILS_MODULE_NAME)
    if cached is not None:
        return cached

    utils_path = Path(__file__).resolve().parents[2] / "_triton_test_utils.py"
    if not utils_path.is_file():
        return None

    spec = importlib.util.spec_from_file_location(_UTILS_MODULE_NAME, utils_path)
    if spec is None or spec.loader is None:
        return None

    module = importlib.util.module_from_spec(spec)
    sys.modules[_UTILS_MODULE_NAME] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(_UTILS_MODULE_NAME, None)
        raise
    return module


def _patch_autotuner_module(module) -> None:
    utils = _load_triton_test_utils()
    if utils is not None:
        utils.patch_triton_autotuner(module)


class _BasePatchingLoader:
    def __init__(self, loader, finder: "_TritonAutotunerPatchFinder") -> None:
        self._loader = loader
        self._finder = finder

    def __getattr__(self, name: str):
        return getattr(self._loader, name)

    def _restore_module_loader(self, module) -> None:
        if getattr(module, "__loader__", None) is self:
            module.__loader__ = self._loader
        spec = getattr(module, "__spec__", None)
        if spec is not None and getattr(spec, "loader", None) is self:
            spec.loader = self._loader


class _ExecModulePatchingLoader(_BasePatchingLoader):
    def exec_module(self, module) -> None:
        self._loader.exec_module(module)
        self._restore_module_loader(module)
        _patch_autotuner_module(module)
        self._finder.uninstall()


class _LoadModulePatchingLoader(_BasePatchingLoader):
    def load_module(self, fullname: str):
        module = self._loader.load_module(fullname)
        self._restore_module_loader(module)
        _patch_autotuner_module(module)
        self._finder.uninstall()
        return module


class _TritonAutotunerPatchFinder:
    """Lazy ``sys.meta_path`` finder that wraps only ``triton.runtime.autotuner``'s loader."""

    def __init__(self) -> None:
        self._in_find_spec = False

    def uninstall(self) -> None:
        with suppress(ValueError):
            sys.meta_path.remove(self)

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname != _TARGET_MODULE or self._in_find_spec:
            return None

        self._in_find_spec = True
        try:
            spec = None
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if find_spec is None:
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None:
                    break
        finally:
            self._in_find_spec = False

        if spec is None or spec.loader is None:
            return spec

        if hasattr(spec.loader, "exec_module"):
            spec.loader = _ExecModulePatchingLoader(spec.loader, self)
        elif hasattr(spec.loader, "load_module"):
            spec.loader = _LoadModulePatchingLoader(spec.loader, self)
        return spec


def _install_fast_triton_hook() -> None:
    if os.environ.get(_ENV_VAR) != "1":
        return

    existing = sys.modules.get(_TARGET_MODULE)
    if existing is not None:
        _patch_autotuner_module(existing)
        return

    if not any(isinstance(finder, _TritonAutotunerPatchFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _TritonAutotunerPatchFinder())


_chain_load_downstream_sitecustomize()
_install_fast_triton_hook()
