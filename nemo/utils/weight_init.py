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

"""Helpers for skipping redundant CPU random weight initialization during full checkpoint restores."""

from __future__ import annotations

import contextlib
import functools
import sys
import threading
from typing import Any, Iterator

import torch


@contextlib.contextmanager
def skip_redundant_weight_init() -> Iterator[None]:
    """Skip expensive CPU random weight initializers that a full checkpoint load will immediately overwrite.

    Uses a reference-counted, thread-scoped dispatcher so nested or overlapping calls never leave global
    initializers patched and concurrent unrelated threads continue to initialize weights normally.
    Constant/norm initializers (``zeros_``, ``ones_``, ``constant_``, ``eye_``, ``dirac_``),
    ``PreTrainedModel.tie_weights``, and deterministic buffer constructors (e.g. RoPE ``inv_freq``)
    remain active.
    """
    with _STATE_LOCK:
        _install_patches()
        _PATCH_STATE["active"] += 1

    _THREAD_LOCAL.depth = getattr(_THREAD_LOCAL, "depth", 0) + 1
    try:
        yield
    finally:
        _THREAD_LOCAL.depth = max(getattr(_THREAD_LOCAL, "depth", 1) - 1, 0)
        with _STATE_LOCK:
            _PATCH_STATE["active"] -= 1
            if _PATCH_STATE["active"] == 0:
                _restore_patches()


def uses_strict_module_loader(cls: Any) -> bool:
    """Return True if ``cls`` uses PyTorch's default strict ``nn.Module.load_state_dict``."""
    return getattr(cls, "load_state_dict", None) is torch.nn.Module.load_state_dict


_SKIP_RANDOM_INIT_FUNCS = (
    "uniform_",
    "normal_",
    "trunc_normal_",
    "xavier_uniform_",
    "xavier_normal_",
    "kaiming_uniform_",
    "kaiming_normal_",
    "orthogonal_",
    "sparse_",
)

_STATE_LOCK = threading.Lock()
_THREAD_LOCAL = threading.local()
_PATCH_STATE: dict[str, Any] = {
    "active": 0,
    "originals": {},
    "pretrained_cls": None,
    "orig_pretrained_init": None,
}


def _wrap_thread_scoped(orig_fn: Any, *, return_tensor_arg: bool) -> Any:
    """Wrap an initializer so it can be skipped for the current thread.

    When skipping, return the input tensor for in-place PyTorch initializers and ``None`` for other initializers.
    """

    @functools.wraps(orig_fn)
    def _dispatch(*args, **kwargs):
        """Run or skip the initializer according to the calling thread's context."""
        if getattr(_THREAD_LOCAL, "depth", 0) > 0:
            if not return_tensor_arg:
                return None
            if args:
                return args[0]
            if "tensor" in kwargs:
                return kwargs["tensor"]
            return orig_fn(*args, **kwargs)
        return orig_fn(*args, **kwargs)

    return _dispatch


def _install_patches() -> None:
    """Install wrappers for PyTorch and already-loaded Transformers weight initializers."""
    if _PATCH_STATE["active"] == 0:
        originals = _PATCH_STATE["originals"]
        originals.clear()
        for name in _SKIP_RANDOM_INIT_FUNCS:
            orig_fn = getattr(torch.nn.init, name, None)
            if orig_fn is not None:
                originals[name] = orig_fn
                setattr(torch.nn.init, name, _wrap_thread_scoped(orig_fn, return_tensor_arg=True))

    # Avoid importing transformers (~2.5s cold) for pure-PyTorch/ASR restores; patch it only when already loaded.
    if _PATCH_STATE["pretrained_cls"] is None and "transformers" in sys.modules:
        pretrained_cls = getattr(sys.modules["transformers"], "PreTrainedModel", None)
        orig_hf_init = getattr(pretrained_cls, "initialize_weights", None)
        if pretrained_cls is not None and orig_hf_init is not None:
            _PATCH_STATE["pretrained_cls"] = pretrained_cls
            _PATCH_STATE["orig_pretrained_init"] = orig_hf_init
            pretrained_cls.initialize_weights = _wrap_thread_scoped(orig_hf_init, return_tensor_arg=False)


def _restore_patches() -> None:
    """Restore the weight initializers replaced by ``_install_patches()``."""
    for name, fn in _PATCH_STATE["originals"].items():
        setattr(torch.nn.init, name, fn)
    _PATCH_STATE["originals"].clear()

    pretrained_cls = _PATCH_STATE["pretrained_cls"]
    orig_hf_init = _PATCH_STATE["orig_pretrained_init"]
    if pretrained_cls is not None and orig_hf_init is not None:
        pretrained_cls.initialize_weights = orig_hf_init
    _PATCH_STATE["pretrained_cls"] = None
    _PATCH_STATE["orig_pretrained_init"] = None
