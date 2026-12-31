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

"""Functional smoke test for legacy MagpieTTS checkpoint conversion and audio generation."""

import tempfile
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import soundfile as sf
import torch
from examples.tts.magpietts_inference import main as magpietts_inference_main

from nemo.collections.tts.modules.magpietts_inference.utils import load_magpie_model

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

LEGACY_CODEC_PATH = "/home/TestData/tts/AudioCodec_21Hz_no_eliz_without_wavlm_disc.nemo"
LEGACY_HPARAMS_PATH = "/home/TestData/tts/2506_ZeroShot/lrhm_short_yt_prioralways_alignement_0.002_priorscale_0.1.yaml"
LEGACY_CHECKPOINT_PATH = "/home/TestData/tts/2506_ZeroShot/dpo-T5TTS--val_loss=0.4513-epoch=3.ckpt"


def run_legacy_checkpoint_smoke(tmp_path=None):
    """Verify legacy codebook conversion, checkpoint restoration, and nonempty audio generation."""
    if not torch.cuda.is_available():
        pytest.skip("Legacy MagpieTTS checkpoint smoke test requires CUDA")

    loaded_models = []

    def _spy_load_magpie_model(config, *args, **kwargs):
        model, checkpoint_name = load_magpie_model(config, *args, **kwargs)
        loaded_models.append((config, model))
        return model, checkpoint_name

    dir_ctx = (
        tempfile.TemporaryDirectory(prefix="magpietts_legacy_") if tmp_path is None else nullcontext(str(tmp_path))
    )
    with dir_ctx as out_dir_str:
        out_dir = Path(out_dir_str)
        args = [
            "--codecmodel_path", LEGACY_CODEC_PATH,
            "--datasets_json_path", "examples/tts/evalset_config.json",
            "--datasets", "an4_val_tiny_ci",
            "--out_dir", str(out_dir),
            "--batch_size", "6",
            "--num_repeats", "1",
            "--temperature", "0.6",
            "--hparams_files", LEGACY_HPARAMS_PATH,
            "--checkpoint_files", LEGACY_CHECKPOINT_PATH,
            "--legacy_codebooks",
            "--legacy_text_conditioning",
            "--apply_attention_prior",
            "--disable_fcd",
        ]  # fmt: skip

        with mock.patch("examples.tts.magpietts_inference.load_magpie_model", _spy_load_magpie_model):
            magpietts_inference_main(args)

        assert len(loaded_models) == 1
        model_config, model = loaded_models[0]
        assert model_config.legacy_codebooks is True
        assert model_config.legacy_text_conditioning is True
        assert model.legacy_text_conditioning is True
        num_tokens = model.cfg.num_audio_tokens_per_codebook
        assert model.num_all_tokens_per_codebook == num_tokens
        assert model.audio_eos_id == num_tokens - 1
        assert model.audio_bos_id == num_tokens - 2

        audio_paths = sorted(out_dir.rglob("predicted_audio_*.wav"))
        assert audio_paths, f"No generated audio files found under {out_dir}"
        for audio_path in audio_paths:
            audio, sr = sf.read(audio_path, dtype="float32")
            assert sr > 0
            assert audio.size > 0
            assert np.isfinite(audio).all()
            assert float(np.abs(audio).max()) > 0.0


def test_legacy_magpietts_checkpoint_loads_and_generates_audio(tmp_path):
    """Verify legacy codebook conversion, checkpoint restoration, and nonempty audio generation."""
    run_legacy_checkpoint_smoke(tmp_path)
