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

"""Test-only helpers for skipping Triton ``@triton.autotune`` benchmark sweeps."""

from __future__ import annotations

import copy
from typing import Any, Callable

_ORIG_RUN_ATTR = "_nemo_orig_triton_autotuner_run"


def get_triton_fallback_errors() -> tuple[type[BaseException], ...]:
    """Return Triton compile/launch errors that should trigger fallback to the next config."""
    from triton.compiler.errors import CompileTimeAssertionFailure
    from triton.runtime.errors import OutOfResources, PTXASError

    return (OutOfResources, CompileTimeAssertionFailure, PTXASError)


def _resolve_fallback_errors(
    fallback_errors: tuple[type[BaseException], ...] | None,
    module: Any = None,
) -> tuple[type[BaseException], ...]:
    if fallback_errors is not None:
        return fallback_errors
    try:
        return get_triton_fallback_errors()
    except ImportError:
        if module is None:
            return ()
        return tuple(
            err
            for name in ("OutOfResources", "CompileTimeAssertionFailure", "PTXASError")
            if isinstance((err := getattr(module, name, None)), type) and issubclass(err, BaseException)
        )


def _build_fast_autotuner_run(
    fallback_errors: tuple[type[BaseException], ...] | None = None,
    module: Any = None,
) -> Callable:
    resolved_errors: tuple[type[BaseException], ...] | None = fallback_errors

    def _run_first_valid_config(self, *args, **kwargs):
        nonlocal resolved_errors
        self.nargs = dict(zip(self.arg_names, args))
        try:
            if len(self.configs) > 1:
                all_args = {**self.nargs, **kwargs}
                _args = {k: v for k, v in all_args.items() if k in self.arg_names}
                key = [_args[k] for k in self.keys if k in _args]
                for _, arg in _args.items():
                    if hasattr(arg, "dtype"):
                        key.append(str(arg.dtype))
                key = tuple(key)
                if key not in self.cache:
                    if resolved_errors is None:
                        resolved_errors = _resolve_fallback_errors(None, module=module)
                    pruned = list(self.prune_configs(kwargs))
                    smallest = min(
                        pruned,
                        key=lambda cfg: (
                            cfg.num_stages if cfg.num_stages is not None else 0,
                            cfg.num_warps if cfg.num_warps is not None else 0,
                            sum(v for v in cfg.kwargs.values() if isinstance(v, int)),
                        ),
                    )
                    if smallest.num_stages != 1:
                        fast_cfg = copy.copy(smallest)
                        fast_cfg.num_stages = 1
                        candidates = (fast_cfg, *pruned)
                    else:
                        candidates = (smallest, *(cfg for cfg in pruned if cfg is not smallest))

                    has_restore = bool(getattr(self, "restore_value", None))
                    user_post_hook = bool(getattr(self, "user_defined_post_hook", False))
                    needs_paired_hooks = has_restore or user_post_hook
                    post_hook = getattr(self, "post_hook", None)
                    last_err = None
                    for cfg in candidates:
                        full_nargs = {**self.nargs, **kwargs, **cfg.all_kwargs()}
                        if cfg.pre_hook is not None:
                            cfg.pre_hook(full_nargs)
                        if self.pre_hook is not None:
                            self.pre_hook(full_nargs, reset_only=not needs_paired_hooks)
                        try:
                            ret = self.fn.run(*args, **kwargs, **cfg.all_kwargs())
                        except resolved_errors as err:
                            if needs_paired_hooks and post_hook is not None:
                                post_hook(full_nargs, exception=err)
                            last_err = err
                            continue
                        except Exception as err:
                            if needs_paired_hooks and post_hook is not None:
                                post_hook(full_nargs, exception=err)
                            raise
                        if user_post_hook and post_hook is not None:
                            # A custom post_hook may undo or clean up side effects from pre_hook(reset_only=False);
                            # complete the paired hook, cache the winning config, and execute the real call once below.
                            post_hook(full_nargs, exception=None)
                            self.cache[key] = cfg
                            if self.pre_hook is not None:
                                self.pre_hook(full_nargs, reset_only=True)
                            break
                        if has_restore and hasattr(self, "restore_copies"):
                            self.restore_copies = {}
                        self.cache[key] = cfg
                        self.best_config = cfg
                        return ret
                    else:
                        raise last_err
                config = self.cache[key]
            else:
                config = self.configs[0]
            self.best_config = config
            if config.pre_hook is not None:
                full_nargs = {**self.nargs, **kwargs, **config.all_kwargs()}
                config.pre_hook(full_nargs)
            return self.fn.run(*args, **kwargs, **config.all_kwargs())
        finally:
            self.nargs = None

    return _run_first_valid_config


def build_fast_autotuner_run(
    fallback_errors: tuple[type[BaseException], ...] | None = None,
) -> Callable:
    """Build a drop-in ``Autotuner.run`` that runs the first valid config without benchmarking."""
    return _build_fast_autotuner_run(fallback_errors=fallback_errors)


def patch_triton_autotuner(module: Any = None) -> bool:
    """Idempotently patch ``triton.runtime.autotuner.Autotuner.run`` with the fast single-config runner.

    Stores the original ``Autotuner.run`` on the patched function's ``_nemo_orig_triton_autotuner_run``
    attribute so calling this function multiple times is a no-op. Fallback error classes are resolved
    lazily on first cache miss to avoid importing ``triton.compiler`` while ``triton`` is initializing.

    Returns ``True`` if ``Autotuner.run`` is patched (now or previously), ``False`` otherwise.
    """
    if module is None:
        try:
            import triton.runtime.autotuner as module
        except ImportError:
            return False

    autotuner_cls = getattr(module, "Autotuner", None)
    if autotuner_cls is None:
        return False

    if hasattr(autotuner_cls.run, _ORIG_RUN_ATTR):
        return True

    original_run = autotuner_cls.run
    fast_run = _build_fast_autotuner_run(fallback_errors=None, module=module)
    setattr(fast_run, _ORIG_RUN_ATTR, original_run)
    autotuner_cls.run = fast_run
    return True
