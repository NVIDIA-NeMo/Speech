# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import io
import json
import os
import subprocess
import zipfile
from pathlib import Path

import pytest
import tomllib

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("cuda_wheels", ROOT / "docker/cuda_wheels.py")
wheels = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(wheels)
DIGEST = "sha256:" + "a" * 64
pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "bump, invalidated",
    [
        ("filelock", set()),
        ("flash-attn", {"flash-attn"}),
        ("transformer-engine", {"transformer-engine"}),
        ("torch", set(wheels.PACKAGES)),
        ("nvidia-cudnn-cu13", set(wheels.PACKAGES)),
    ],
)
def test_wheel_reuse_after_dependency_bump(bump, invalidated):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    packages = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    keys = {name: wheels.wheel_key(name, packages, project, "recipe", "base") for name in wheels.PACKAGES}
    for package in packages:
        if package["name"] == bump:
            package["version"] = "999.0"
    changed = {name for name in keys if wheels.wheel_key(name, packages, project, "recipe", "base") != keys[name]}
    assert changed == invalidated


def test_native_inputs_invalidate_only_affected_wheels():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    packages = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    dockerfile = (ROOT / "docker/Dockerfile").read_text()

    def keys(recipe=dockerfile, base="base"):
        return {name: wheels.wheel_key(name, packages, project, recipe, base) for name in wheels.PACKAGES}

    initial = keys()
    assert keys(recipe=dockerfile + "\nRUN echo runtime") == initial
    for changed in [keys(base="new digest"), keys(recipe=dockerfile.replace("90;100;120", "90"))]:
        assert all(changed[name] != initial[name] for name in initial)
    project["tool"]["uv"]["extra-build-variables"]["transformer-engine"]["NVTE_WITH_NCCL_EP"] = "1"
    changed = keys()
    assert changed["transformer-engine"] != initial["transformer-engine"]
    assert changed["flash-attn"] == initial["flash-attn"]
    te = next(p for p in packages if p["name"] == "transformer-engine")
    te["source"]["git"] = "https://example.org/te.git#" + "a" * 40
    assert keys()["transformer-engine"] != changed["transformer-engine"]


def test_locked_wheel_sources():
    packages = {p["name"]: p for p in tomllib.loads((ROOT / "uv.lock").read_text())["package"]}
    flash = packages["flash-attn"]["sdist"]
    assert wheels.wheel_source(packages["flash-attn"]) == flash["url"] + "#" + flash["hash"].replace(":", "=")
    repo, revision = packages["transformer-engine"]["source"]["git"].split("#")
    assert wheels.wheel_source(packages["transformer-engine"]) == f"git+{repo.split('?')[0]}@{revision}"


@pytest.mark.parametrize("digest", [DIGEST, "latest"])
def test_only_trusted_publisher_can_supply_digest(monkeypatch, digest):
    run = {"head_branch": "main", "head_repository_id": 1, "repository_id": 1, "id": 5}
    artifact = {"expired": False, "id": 6, "workflow_run": run}
    artifacts = [
        dict(artifact, workflow_run=None),
        dict(artifact, expired=True),
        dict(artifact, workflow_run=dict(run, head_branch="pull-request/1", id=1)),
        dict(artifact, workflow_run=dict(run, head_repository_id=2, id=2)),
        dict(artifact, workflow_run=dict(run, id=3)),
        dict(artifact, workflow_run=dict(run, id=4)),
    ]
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("digest", digest)
    responses = {
        "runs/3": json.dumps({"path": "unrelated.yml", "event": "push"}),
        "runs/4": json.dumps({"path": wheels.PUBLISHER, "event": "pull_request"}),
        "runs/5": json.dumps({"path": wheels.PUBLISHER, "event": "push"}),
        "artifacts/6/zip": archive.getvalue(),
    }
    monkeypatch.setattr(wheels, "_api", responses.__getitem__)
    responses["artifacts?name=test"] = json.dumps({"artifacts": artifacts})
    assert wheels.published_digest("test") == ""
    responses["artifacts?name=test"] = json.dumps({"artifacts": artifacts + [artifact]})
    if digest == DIGEST:
        assert wheels.published_digest("test") == DIGEST
    else:
        with pytest.raises(ValueError, match="Invalid published digest"):
            wheels.published_digest("test")


@pytest.mark.parametrize(
    "error, expected", [("", "registry/nemo-speech@" + DIGEST), ("not found", ""), ("denied", None)]
)
def test_registry_lookup(tmp_path, error, expected):
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/bash\nif [[ -n "$ERROR" ]]; then echo "$ERROR" >&2; exit 1; fi\n')
    docker.chmod(0o755)
    result = subprocess.run(
        ["bash", ROOT / "docker/resolve_cuda_wheel.sh", "registry", DIGEST],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "ERROR": error},
        capture_output=True,
        text=True,
    )
    if expected is None:
        assert result.returncode != 0 and error in result.stderr
    else:
        assert result.returncode == 0 and result.stdout.strip() == expected
