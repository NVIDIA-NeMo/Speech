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
"""Run multiple SpeechLM2 Hydra example scripts sequentially in a single Python process.

Avoids repeated cold Python/PyTorch/NeMo/Transformers/CUDA import overhead across
multi-stage functional tests (train -> to_hf -> generate/eval/infer) while still
executing the exact real ``examples/speechlm2/*.py`` ``@hydra_runner`` entrypoints
and cleaning up Hydra, distributed process groups, and GPU memory between stages.

Usage::

    python tests/functional_tests/_run_speechlm_pipeline.py \\
        --stage examples/speechlm2/salm_train.py trainer.max_steps=4 ... \\
        --stage-no-dist examples/speechlm2/to_hf.py 'ckpt_path=glob:salm_results/checkpoints/*last.ckpt' ... \\
        --stage-no-dist examples/speechlm2/salm_generate.py ...
"""

from __future__ import annotations

import gc
import glob
import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from hydra.core.global_hydra import GlobalHydra
from nemo.constants import NEMO_ENV_VARNAME_VERSION


@dataclass
class StageSpec:
    script: str
    args: list[str]
    clear_dist_env: bool = False


def parse_stages(argv: list[str]) -> list[StageSpec]:
    stages: list[StageSpec] = []
    i = 0
    while i < len(argv):
        token = argv[i]
        if token in ("--stage", "--stage-no-dist"):
            clear_dist_env = token == "--stage-no-dist"
            i += 1
            if i >= len(argv) or argv[i] in ("--stage", "--stage-no-dist"):
                raise ValueError(f"{token} requires a script path")
            script = argv[i]
            i += 1
            args: list[str] = []
            while i < len(argv) and argv[i] not in ("--stage", "--stage-no-dist"):
                args.append(argv[i])
                i += 1
            stages.append(StageSpec(script=script, args=args, clear_dist_env=clear_dist_env))
        else:
            raise ValueError(f"Expected --stage or --stage-no-dist, got: {token!r}")
    if not stages:
        raise ValueError("At least one --stage or --stage-no-dist must be provided")
    return stages


def resolve_arg(arg: str) -> str:
    """Resolve ``key=glob:<pattern>`` or ``glob:<pattern>`` arguments lazily."""
    if "=glob:" in arg:
        key, pattern = arg.split("=glob:", 1)
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"No files matched glob pattern for {key}: {pattern!r}")
        resolved = matches[-1]
        # Hydra treats unquoted '=' inside an override value as syntax error (e.g. step=4-last.ckpt).
        if any(ch in resolved for ch in ("=", " ", ",")):
            return f"{key}='{resolved}'"
        return f"{key}={resolved}"
    if arg.startswith("glob:"):
        pattern = arg[len("glob:") :]
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"No files matched glob pattern: {pattern!r}")
        return matches[-1]
    return arg


def run_stage(stage: StageSpec, stage_index: int) -> None:
    script_path = Path(stage.script)
    resolved_args = [resolve_arg(a) for a in stage.args]

    GlobalHydra.instance().clear()
    os.environ.pop(NEMO_ENV_VARNAME_VERSION, None)

    saved_argv = sys.argv
    saved_dist_env: dict[str, str] = {}
    if stage.clear_dist_env:
        for key in _DIST_ENV_KEYS:
            if key in os.environ:
                saved_dist_env[key] = os.environ.pop(key)

    try:
        sys.argv = [str(script_path), *resolved_args]
        _run_script_as_main(script_path)
    finally:
        sys.argv = saved_argv
        for key, value in saved_dist_env.items():
            os.environ[key] = value
        _cleanup_after_stage()


def main(argv: list[str] | None = None) -> None:
    stages = parse_stages(sys.argv[1:] if argv is None else argv)
    for idx, stage in enumerate(stages):
        run_stage(stage, idx)


_DIST_ENV_KEYS = (
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "NODE_RANK",
)


def _run_script_as_main(script_path: Path) -> None:
    """Execute ``script_path`` with ``__name__ == '__main__'`` and matching ``__file__``.

    Hydra resolves relative ``config_path='conf'`` via filesystem (``file://``) only when
    the task function's ``__module__ == '__main__'`` and ``sys.modules['__main__'].__file__``
    points to the script itself. Swapping ``sys.modules['__main__']`` for the duration of
    each stage preserves exact standalone CLI behavior.
    """
    abs_path = script_path.resolve()
    if not abs_path.is_file():
        raise FileNotFoundError(f"Stage script not found: {abs_path}")

    spec = importlib.util.spec_from_file_location("__main__", abs_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {abs_path}")
    module = importlib.util.module_from_spec(spec)
    saved_main = sys.modules.get("__main__")
    sys.modules["__main__"] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if saved_main is not None:
            sys.modules["__main__"] = saved_main
        else:
            sys.modules.pop("__main__", None)


def _cleanup_after_stage() -> None:
    GlobalHydra.instance().clear()
    os.environ.pop(NEMO_ENV_VARNAME_VERSION, None)
    try:
        import torch

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        gc.collect()


if __name__ == "__main__":
    main()
