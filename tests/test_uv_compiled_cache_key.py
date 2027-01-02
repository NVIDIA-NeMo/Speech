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

"""Unit tests for keying the uv compiled wheel cache by GPU target, CUDA, and PyTorch."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HELPER_PATH = REPO_ROOT / "docker" / "uv_compiled_cache_key.py"

_SPEC = importlib.util.spec_from_file_location("uv_compiled_cache_key", HELPER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
compute_cache_key = _MODULE.compute_cache_key

H100_ENV = {
    "GPU_TARGET": "h100plus",
    "CUDA_FLAVOR": "cu13",
    "DEEPEP_TORCH_CUDA_ARCH_LIST": "9.0+PTX",
    "TORCH_CUDA_ARCH_LIST": "9.0;10.0;12.0",
    "NVTE_CUDA_ARCHS": "90;100;120",
    "FLASH_ATTN_CUDA_ARCHS": "90;100;120",
    "CMAKE_CUDA_ARCHITECTURES": "90;100;120",
}

A100_ENV = {
    "GPU_TARGET": "a100",
    "CUDA_FLAVOR": "cu13",
    "DEEPEP_TORCH_CUDA_ARCH_LIST": "8.0",
    "TORCH_CUDA_ARCH_LIST": "8.0",
    "NVTE_CUDA_ARCHS": "80",
    "FLASH_ATTN_CUDA_ARCHS": "80",
    "CMAKE_CUDA_ARCHITECTURES": "80",
    "DISABLE_SM90_FEATURES": "1",
}


class TestUvCompiledCacheKey(unittest.TestCase):
    """Verify compiled wheel cache isolation across GPU targets, CUDA, and PyTorch."""

    def test_consecutive_h100_and_a100_builds_use_isolated_caches(self) -> None:
        with tempfile.TemporaryDirectory() as shared_mount:
            mount_root = Path(shared_mount)

            def build_with_shared_cache(env: dict[str, str]) -> str:
                key = compute_cache_key(
                    env=env,
                    python_version="3.13",
                    torch_version="2.10.0+cu132",
                    torch_cuda_version="13.2",
                    cuda_version_text='{"cuda": {"version": "13.2.0"}}',
                )
                cache_dir = mount_root / key
                cache_dir.mkdir(parents=True, exist_ok=True)
                artifact = cache_dir / "sdists-v9" / "compiled-ext.txt"
                if artifact.exists():
                    return artifact.read_text(encoding="utf-8")
                artifact.parent.mkdir(parents=True, exist_ok=True)
                recorded = env["TORCH_CUDA_ARCH_LIST"]
                artifact.write_text(recorded, encoding="utf-8")
                return recorded

            h100_result = build_with_shared_cache(H100_ENV)
            a100_result = build_with_shared_cache(A100_ENV)
            h100_repeat = build_with_shared_cache(H100_ENV)

            self.assertEqual(h100_result, "9.0;10.0;12.0")
            self.assertEqual(a100_result, "8.0")
            self.assertEqual(h100_repeat, "9.0;10.0;12.0")
            self.assertEqual(len(list(mount_root.iterdir())), 2)

    def test_cuda_and_pytorch_changes_invalidate_cache_key(self) -> None:
        base_key = compute_cache_key(
            env=H100_ENV,
            python_version="3.13",
            torch_version="2.10.0+cu132",
            torch_cuda_version="13.2",
            cuda_version_text='{"cuda": {"version": "13.2.0"}}',
        )
        same_key = compute_cache_key(
            env=dict(H100_ENV),
            python_version="3.13",
            torch_version="2.10.0+cu132",
            torch_cuda_version="13.2",
            cuda_version_text='{"cuda": {"version": "13.2.0"}}',
        )
        self.assertEqual(base_key, same_key)

        cu12_env = {**H100_ENV, "CUDA_FLAVOR": "cu12"}
        self.assertNotEqual(
            base_key,
            compute_cache_key(
                env=cu12_env,
                python_version="3.13",
                torch_version="2.10.0+cu129",
                torch_cuda_version="12.9",
                cuda_version_text='{"cuda": {"version": "12.9.0"}}',
            ),
        )
        self.assertNotEqual(
            base_key,
            compute_cache_key(
                env=H100_ENV,
                python_version="3.13",
                torch_version="2.11.0+cu132",
                torch_cuda_version="13.2",
                cuda_version_text='{"cuda": {"version": "13.2.0"}}',
            ),
        )
        self.assertNotEqual(
            base_key,
            compute_cache_key(
                env=H100_ENV,
                python_version="3.12",
                torch_version="2.10.0+cu132",
                torch_cuda_version="13.2",
                cuda_version_text='{"cuda": {"version": "13.2.0"}}',
            ),
        )

    def test_dockerfiles_wire_keyed_cache_and_preserve_export_layout(self) -> None:
        dockerfile_text = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("COPY docker/uv_compiled_cache_key.py /tmp/uv_compiled_cache_key.py", dockerfile_text)
        self.assertIn('export UV_CACHE_DIR="/tmp/uv-compiled/${cache_key}"', dockerfile_text)

        uv_cache_dockerfile = (REPO_ROOT / "docker" / "Dockerfile.uv-cache").read_text(encoding="utf-8")
        self.assertIn("for entry in */sdists-*;", uv_cache_dockerfile)
        self.assertIn('cp -a "$entry" "/export/$entry"', uv_cache_dockerfile)


if __name__ == "__main__":
    unittest.main()
