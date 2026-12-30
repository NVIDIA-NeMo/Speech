# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

from __future__ import annotations

import copy
import math
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf
import torch

if TYPE_CHECKING:
    from nemo.collections.asr.models import ASRModel


@contextmanager
def preserve_decoding_cfg_and_cpu_device(model: ASRModel):
    """
    Context manager to preserve the decoding strategy and device of the model.
    This is useful for tests that modify the model's decoding strategy or device
    to avoid side effects or costly model reloading.
    """
    backup_decoding_cfg = copy.deepcopy(model.cfg.decoding)

    try:
        yield
    finally:
        model.to(device="cpu")
        if model.cfg.decoding != backup_decoding_cfg:
            model.change_decoding_strategy(backup_decoding_cfg)


def load_audio(file_path: str | Path, target_sr: int | None = 16000) -> tuple[torch.Tensor, int]:
    """Read mono float32 audio via soundfile, resampling with soxr (librosa's default) when needed."""
    audio, sr = sf.read(file_path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    if target_sr is not None and sr != target_sr:
        try:
            import soxr

            expected_len = int(math.ceil(len(audio) * (float(target_sr) / sr)))
            audio = soxr.resample(audio, sr, target_sr, quality="HQ")
            if len(audio) < expected_len:
                audio = np.pad(audio, (0, expected_len - len(audio)))
            elif len(audio) > expected_len:
                audio = audio[:expected_len]
        except ImportError:
            import librosa

            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    return torch.tensor(audio, dtype=torch.float32), sr


@contextmanager
def avoid_sync_operations(device: torch.device):
    try:
        if device.type == "cuda":
            torch.cuda.set_sync_debug_mode(2)  # fail if a blocking operation
        yield
    finally:
        if device.type == "cuda":
            torch.cuda.set_sync_debug_mode(0)  # default, blocking operations are allowed


def make_preprocessor_deterministic(model: ASRModel):
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
