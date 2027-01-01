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

"""Compute a compatibility subdirectory key for the uv compiled wheel cache."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path

ENV_KEY_NAMES = (
    "GPU_TARGET",
    "CUDA_FLAVOR",
    "TORCH_CUDA_ARCH_LIST",
    "DEEPEP_TORCH_CUDA_ARCH_LIST",
    "NVTE_CUDA_ARCHS",
    "FLASH_ATTN_CUDA_ARCHS",
    "CMAKE_CUDA_ARCHITECTURES",
    "DISABLE_SM90_FEATURES",
)


def compute_cache_key(
    env: Mapping[str, str],
    python_version: str,
    torch_version: str,
    torch_cuda_version: str,
    cuda_version_text: str = "",
) -> str:
    """Return a deterministic 16-hex key isolating incompatible compiled uv wheel caches."""
    payload = {
        "env": {name: env.get(name, "") for name in ENV_KEY_NAMES},
        "python": python_version,
        "torch": torch_version,
        "torch_cuda": torch_cuda_version,
        "cuda_version_json": cuda_version_text,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def main() -> int:
    import torch

    cuda_version_path = Path("/usr/local/cuda/version.json")
    cuda_version_text = cuda_version_path.read_text(encoding="utf-8") if cuda_version_path.is_file() else ""
    key = compute_cache_key(
        env=os.environ,
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}",
        torch_version=torch.__version__,
        torch_cuda_version=torch.version.cuda or "",
        cuda_version_text=cuda_version_text,
    )
    print(key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
