# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identify compatible native builds for the default Linux x86-64 Speech image."""

import hashlib
import json
import sys
from pathlib import Path

import tomllib


def main() -> None:
    """Fingerprint the build recipe and native dependencies selected for the CI image."""
    recipe = Path("docker/Dockerfile").read_text()
    selected = {p["name"]: p.get("version") for p in json.load(sys.stdin)["sync"]["changes"]}
    native = {"torch", "triton", "numpy", "setuptools", "packaging", "ninja", "apache-tvm-ffi"}
    if not selected.get("torch"):
        raise ValueError("Expected PyTorch in the CUDA 13 installation plan")
    packages = tomllib.loads(Path("uv.lock").read_text())["package"]
    dependencies = [
        (p["name"], p["version"], p["source"])
        for p in packages
        if (p["name"] in native or p["name"].startswith(("cuda-", "nvidia-")))
        and p["name"] in selected
        and selected[p["name"]] in (None, p["version"])
    ]
    settings = tomllib.loads(Path("pyproject.toml").read_text())["tool"]["uv"]
    variables = {k: v for k, v in settings.items() if "build" in k}
    inputs = json.dumps([recipe, dependencies, variables], sort_keys=True)
    print(hashlib.sha256(inputs.encode()).hexdigest())


if __name__ == "__main__":
    main()
