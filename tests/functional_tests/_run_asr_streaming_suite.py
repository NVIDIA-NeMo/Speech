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

"""Test-only single-process runner for multi-invocation ASR streaming functional tests.

Consolidates sequential CLI invocations of:
- ``examples/asr/asr_chunked_inference/rnnt/speech_to_text_streaming_infer_rnnt.py`` (``chunked_rnnt``)
- ``examples/asr/asr_streaming_inference/asr_streaming_infer.py`` (``streaming_pipeline``)

Running all cases inside one Python process avoids repeated cold Python/NeMo imports and, for
``chunked_rnnt``, reuses each restored ``.nemo`` checkpoint across consecutive cases that share
the same ``(model_path, pretrained_name, device)`` while resetting decoding strategy and model
config per case.
"""

from __future__ import annotations

import copy
import gc
import importlib.util
import os
import sys
from pathlib import Path
from typing import Sequence

# Match speech_to_text_streaming_infer_rnnt.py: configure allocator before importing torch/nemo.
_alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
if "expandable_segments" not in _alloc_conf:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = (
        f"{_alloc_conf},expandable_segments:True" if _alloc_conf else "expandable_segments:True"
    )

import hydra
import torch
from hydra.core.config_store import ConfigStore
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(rel_path: str, module_name: str):
    script_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load script module from {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _split_cases(tokens: Sequence[str]) -> list[list[str]]:
    cases: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        if token == "--":
            if current:
                cases.append(current)
                current = []
        else:
            current.append(token)
    if current:
        cases.append(current)
    if not cases:
        raise ValueError("Expected at least one test case separated by '--'.")
    return cases


def _clear_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _parse_streaming_pipeline_case(case_tokens: Sequence[str]) -> tuple[str, list[str]]:
    config_name = None
    overrides: list[str] = []
    idx = 0
    while idx < len(case_tokens):
        tok = case_tokens[idx]
        if tok.startswith("--config-name="):
            config_name = tok.split("=", 1)[1]
        elif tok == "--config-name":
            if idx + 1 >= len(case_tokens):
                raise ValueError("--config-name requires a value")
            config_name = case_tokens[idx + 1]
            idx += 1
        else:
            overrides.append(tok)
        idx += 1
    if not config_name:
        raise ValueError(f"Each streaming_pipeline case must specify --config-name (got {case_tokens!r})")
    return config_name, overrides


def run_chunked_rnnt_suite(cases: Sequence[Sequence[str]], *, dry_run_compose: bool = False) -> None:
    mod = _load_script_module(
        "examples/asr/asr_chunked_inference/rnnt/speech_to_text_streaming_infer_rnnt.py",
        "_nemo_func_test_streaming_infer_rnnt",
    )

    cs = ConfigStore.instance()
    cs.store(name="TranscriptionConfig", node=mod.TranscriptionConfig)

    configs = []
    for case_overrides in cases:
        GlobalHydra.instance().clear()
        with hydra.initialize(version_base=None, config_path=None):
            cfg = hydra.compose(config_name="TranscriptionConfig", overrides=list(case_overrides))
        configs.append(cfg)

    if dry_run_compose:
        print(f"Successfully composed {len(configs)} chunked_rnnt configs.")
        return

    orig_setup_model = mod.setup_model
    cached_key = None
    cached_entry = None  # (asr_model, model_name, orig_cfg_copy)

    def _cached_setup_model(cfg, map_location):
        nonlocal cached_key, cached_entry
        key = (cfg.model_path, cfg.pretrained_name, str(map_location))
        if key != cached_key:
            if cached_entry is not None:
                cached_entry = None
                _clear_cuda_cache()
            asr_model, model_name = orig_setup_model(cfg, map_location)
            cached_entry = (asr_model, model_name, copy.deepcopy(asr_model._cfg))
            cached_key = key
        else:
            asr_model, model_name, orig_cfg = cached_entry
            asr_model._cfg = copy.deepcopy(orig_cfg)
        return cached_entry[0], cached_entry[1]

    mod.setup_model = _cached_setup_model
    try:
        for idx, cfg in enumerate(configs, start=1):
            print(f"[chunked_rnnt {idx}/{len(configs)}] model_path={cfg.model_path} output={cfg.output_filename}")
            mod.main(cfg)
    finally:
        mod.setup_model = orig_setup_model
        cached_entry = None
        _clear_cuda_cache()


def run_streaming_pipeline_suite(
    config_dir: str, cases: Sequence[Sequence[str]], *, dry_run_compose: bool = False
) -> None:
    abs_config_dir = Path(config_dir)
    if not abs_config_dir.is_absolute():
        abs_config_dir = (REPO_ROOT / abs_config_dir).resolve()
    if not abs_config_dir.is_dir():
        raise FileNotFoundError(f"Config directory not found: {abs_config_dir}")

    parsed_cases = [_parse_streaming_pipeline_case(case) for case in cases]
    configs = []
    for config_name, overrides in parsed_cases:
        GlobalHydra.instance().clear()
        with hydra.initialize_config_dir(version_base=None, config_dir=str(abs_config_dir)):
            cfg = hydra.compose(config_name=config_name, overrides=overrides)
        configs.append((config_name, cfg))

    if dry_run_compose:
        print(f"Successfully composed {len(configs)} streaming_pipeline configs from {abs_config_dir}.")
        return

    mod = _load_script_module(
        "examples/asr/asr_streaming_inference/asr_streaming_infer.py",
        "_nemo_func_test_asr_streaming_infer",
    )
    run_main = getattr(mod.main, "__wrapped__", mod.main)

    for idx, (config_name, cfg) in enumerate(configs, start=1):
        print(f"[streaming_pipeline {idx}/{len(configs)}] config={config_name} output={cfg.output_filename}")
        run_main(OmegaConf.create(OmegaConf.to_container(cfg, resolve=False)))
        _clear_cuda_cache()


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        raise SystemExit(
            "Usage: _run_asr_streaming_suite.py <chunked_rnnt|streaming_pipeline> [options] -- <case1> -- <case2> ..."
        )

    mode = args[0]
    rest = args[1:]
    dry_run_compose = False
    config_dir = "examples/asr/conf/asr_streaming_inference"

    idx = 0
    while idx < len(rest) and rest[idx] != "--":
        tok = rest[idx]
        if tok == "--dry-run-compose":
            dry_run_compose = True
        elif tok.startswith("--config-dir="):
            config_dir = tok.split("=", 1)[1]
        elif tok == "--config-dir":
            if idx + 1 >= len(rest):
                raise SystemExit("--config-dir requires a value")
            config_dir = rest[idx + 1]
            idx += 1
        else:
            break
        idx += 1

    cases = _split_cases(rest[idx:])
    if mode == "chunked_rnnt":
        run_chunked_rnnt_suite(cases, dry_run_compose=dry_run_compose)
    elif mode == "streaming_pipeline":
        run_streaming_pipeline_suite(config_dir, cases, dry_run_compose=dry_run_compose)
    else:
        raise SystemExit(f"Unsupported suite mode: {mode!r} (expected 'chunked_rnnt' or 'streaming_pipeline')")


if __name__ == "__main__":
    main()
