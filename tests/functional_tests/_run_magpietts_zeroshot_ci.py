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
"""Run ZeroShot inference+evaluation and the legacy checkpoint smoke in one Python process.

Sharing a single interpreter under ``coverage run`` avoids paying a second ~21s Python/NeMo
startup in ``L2_TTS_InferEvaluate_Magpietts_ZeroShot.sh`` without adding CI-only hooks to
``examples/tts/magpietts_inference.py``.
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
from examples.tts.magpietts_inference import main as magpietts_inference_main

from nemo.collections.tts.metrics.frechet_codec_distance import release_loaded_codecs
from tests.functional_tests.test_magpietts_legacy_checkpoint import run_legacy_checkpoint_smoke


def main(argv=None) -> None:
    magpietts_inference_main(argv)

    # Free the primary ZeroShot model and cached codec before loading the legacy checkpoint on the same GPU.
    release_loaded_codecs()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    run_legacy_checkpoint_smoke()


if __name__ == "__main__":
    main(sys.argv[1:])
