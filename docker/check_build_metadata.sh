#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Check the dependency cache inputs without building CUDA extensions.
# Run docker/check_build_metadata.sh from the repository root with Buildx and Python 3.12+.
set -euo pipefail

workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT

build_metadata() {
    docker buildx build -f docker/Dockerfile --target build-metadata --output type=tar,dest=- "$workdir" |
        tar -xOf - pyproject.toml
}

cp pyproject.toml "$workdir/"
build_metadata > "$workdir/original.toml"
python3 - "$workdir" <<'PY'
import sys
import tomllib
from pathlib import Path

root = Path(sys.argv[1])
project = tomllib.loads((root / "pyproject.toml").read_text())
for name in ("pytest", "black", "isort"):
    project["tool"].pop(name, None)
if tomllib.loads((root / "original.toml").read_text()) != project:
    sys.exit("The dependency metadata must preserve every setting except pytest, Black and isort.")
PY

for tool in pytest black isort; do
    printf '\n[tool.%s.cache_test]\nvalue = 1\n' "$tool" >> "$workdir/pyproject.toml"
done
build_metadata > "$workdir/tooling.toml"
cmp "$workdir/original.toml" "$workdir/tooling.toml"
