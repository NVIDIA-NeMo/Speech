# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the CUDA 13 CI wheels from the lockfile and trusted main builds."""

import hashlib
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import tomllib

PACKAGES = ("flash-attn", "transformer-engine")
PUBLISHER = ".github/workflows/cuda-wheels.yml"


def wheel_key(name: str, packages: list[dict], project: dict, dockerfile: str, base: str) -> str:
    """Include the native build inputs and only this extension's locked source."""
    dependencies = {name, "torch", "triton", "setuptools", "packaging", "ninja", "numpy", "apache-tvm-ffi"}
    cuda = ("cuda-", "nvidia-cu", "nvidia-nccl", "nvidia-nv")
    inputs = [
        (p["name"], p["version"], p["source"], p.get("sdist", {}).get("hash"))
        for p in packages
        if p["name"] in dependencies or p["name"].startswith(cuda)
    ]
    variables = project["tool"]["uv"].get("extra-build-variables", {}).get(name, {})
    cuda_extra = project["project"]["optional-dependencies"]["cu13"]
    builder = dockerfile.partition("FROM automodel-tools AS automodel-deps")[0]
    recipe = [name, base, builder, inputs, variables, cuda_extra, Path(__file__).read_text()]
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


def published_digest(key: str) -> str:
    """Only accept digests recorded by this repository's publisher on main."""
    artifacts = json.loads(_api(f"artifacts?name={key}"))["artifacts"]
    for artifact in artifacts:
        run = artifact.get("workflow_run")
        if (
            not run
            or artifact["expired"]
            or run["head_branch"] != "main"
            or run["head_repository_id"] != run["repository_id"]
        ):
            continue
        info = json.loads(_api(f"runs/{run['id']}"))
        if info["path"] != PUBLISHER or info["event"] not in {"push", "schedule", "workflow_dispatch"}:
            continue
        with zipfile.ZipFile(io.BytesIO(_api(f"artifacts/{artifact['id']}/zip"))) as archive:
            digest = archive.read("digest").decode().strip()
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid published digest for {key}")
        return digest
    return ""


def wheel_source(package: dict) -> str:
    """Pin a source archive by its locked hash or a repository by its full commit."""
    if "git" in package["source"]:
        url, revision = package["source"]["git"].split("#")
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"Invalid locked revision for {package['name']}")
        return f"git+{url.split('?')[0]}@{revision}"
    archive = package["sdist"]
    return f"{archive['url']}#{archive['hash'].replace(':', '=')}"


def build_wheel(name: str) -> None:
    """Build a single extension from its locked source in the CI toolchain."""
    packages = tomllib.loads(Path("uv.lock").read_text())["package"]
    (package,) = (p for p in packages if p["name"] == name)
    settings = tomllib.loads(Path("pyproject.toml").read_text())["tool"]["uv"]
    env = {
        **os.environ,
        **settings.get("extra-build-variables", {}).get(name, {}),
        "FLASH_ATTENTION_FORCE_BUILD": "TRUE",
    }
    source = wheel_source(package)
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-build-isolation", "--no-deps", "-w", "/wheels", source],
        env=env,
        check=True,
    )
    (wheel,) = Path("/wheels").glob("*.whl")
    expected = name.replace("-", "_")
    version = package["version"].split("+")[0]
    if not wheel.name.startswith((f"{expected}-{version}-", f"{expected}-{version}+")):
        raise ValueError(f"Expected {name} {version}, built {wheel.name}")
    with zipfile.ZipFile(wheel) as archive:
        if not any(member.endswith(".so") for member in archive.namelist()):
            raise ValueError(f"Missing compiled extension in {wheel.name}")
    with wheel.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    Path("/wheels/requirements.txt").write_text(f"/wheels/{name}/{wheel.name} --hash=sha256:{digest}\n")


def main() -> None:
    """Emit the pinned base and the per-package wheel references for GitHub Actions."""
    dockerfile = Path("docker/Dockerfile").read_text()
    base = next(line.split("=", 1)[1] for line in dockerfile.splitlines() if line.startswith("ARG BASE_IMAGE="))
    manifest = subprocess.check_output(
        ["docker", "buildx", "imagetools", "inspect", base, "--format", "{{json .Manifest}}"]
    )
    base = f"{base}@{json.loads(manifest)['digest']}"
    project = tomllib.loads(Path("pyproject.toml").read_text())
    packages = tomllib.loads(Path("uv.lock").read_text())["package"]
    plan = {"base": base}
    for name in PACKAGES:
        key = f"wheels-{name}-{wheel_key(name, packages, project, dockerfile, base)}"
        plan[name] = {"key": key, "digest": published_digest(key)}
    print("plan=" + json.dumps(plan))


def _api(path: str) -> bytes:
    return subprocess.check_output(["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/{path}"])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    elif len(sys.argv) == 3 and sys.argv[1] == "build" and sys.argv[2] in PACKAGES:
        build_wheel(sys.argv[2])
    else:
        sys.exit("Usage: cuda_wheels.py [build {flash-attn,transformer-engine}]")
