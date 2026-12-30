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

import builtins
import math

import numpy as np
import pytest
import soundfile as sf
import torch

from tests.collections.asr.decoding.utils import load_audio


@pytest.mark.unit
def test_load_audio_mono_matches_input_without_librosa(tmp_path, monkeypatch):
    """Mono audio at target_sr loads cleanly via soundfile without importing librosa."""
    waveform = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
    wav_path = tmp_path / "mono_16k.wav"
    sf.write(wav_path, waveform, 16000, subtype="FLOAT")

    real_import = builtins.__import__

    def _forbid_librosa(name, *args, **kwargs):
        if name == "librosa" or name.startswith("librosa."):
            raise AssertionError("librosa should not be imported when no resampling is needed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _forbid_librosa)

    audio, sr = load_audio(wav_path, target_sr=16000)

    assert sr == 16000
    assert audio.dtype == torch.float32
    assert audio.shape == (1600,)
    torch.testing.assert_close(audio, torch.from_numpy(waveform))


@pytest.mark.unit
def test_load_audio_stereo_downmixes_to_mono_matching_librosa(tmp_path):
    """Stereo audio at target_sr is averaged across channels identically to librosa.load."""
    rng = np.random.default_rng(0)
    stereo = rng.uniform(-0.5, 0.5, size=(1600, 2)).astype(np.float32)
    wav_path = tmp_path / "stereo_16k.wav"
    sf.write(wav_path, stereo, 16000, subtype="FLOAT")

    audio, sr = load_audio(wav_path, target_sr=16000)

    assert sr == 16000
    assert audio.dtype == torch.float32
    assert audio.shape == (1600,)
    torch.testing.assert_close(audio, torch.from_numpy(stereo.mean(axis=-1)))


@pytest.mark.unit
@pytest.mark.parametrize("channels", [1, 2], ids=["mono", "stereo"])
def test_load_audio_resamples_when_sample_rate_differs(tmp_path, monkeypatch, channels):
    """Audio with a different native sample rate is downmixed and resampled via soxr HQ without importing librosa."""
    soxr = pytest.importorskip("soxr")

    orig_sr, target_sr = 8000, 16000
    t = np.arange(800, dtype=np.float32) / orig_sr
    ch0 = 0.5 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    waveform = ch0 if channels == 1 else np.stack([ch0, 0.25 * ch0], axis=-1)
    wav_path = tmp_path / f"audio_{channels}ch_8k.wav"
    sf.write(wav_path, waveform, orig_sr, subtype="FLOAT")

    real_import = builtins.__import__

    def _forbid_librosa(name, *args, **kwargs):
        if name == "librosa" or name.startswith("librosa."):
            raise AssertionError("librosa should not be imported when soxr is available")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _forbid_librosa)

    audio, sr = load_audio(wav_path, target_sr=target_sr)
    mono = waveform if channels == 1 else waveform.mean(axis=-1)
    expected = soxr.resample(mono, orig_sr, target_sr, quality="HQ")

    assert sr == target_sr
    assert audio.dtype == torch.float32
    assert audio.shape == expected.shape == (1600,)
    torch.testing.assert_close(audio, torch.from_numpy(expected))


@pytest.mark.unit
@pytest.mark.parametrize(
    "num_samples,orig_sr,target_sr",
    [
        (1024, 22050, 16000),
        (1000, 44100, 16000),
        (22050, 22050, 24000),
    ],
    ids=["1024@22050->16000", "1000@44100->16000", "22050@22050->24000"],
)
@pytest.mark.parametrize("channels", [1, 2], ids=["mono", "stereo"])
def test_load_audio_non_integer_ratio_matches_librosa_load(tmp_path, num_samples, orig_sr, target_sr, channels):
    """Non-integer-ratio resampling matches librosa.load exact padded length and waveform values."""
    pytest.importorskip("soxr")
    librosa = pytest.importorskip("librosa")

    t = np.arange(num_samples, dtype=np.float32) / orig_sr
    ch0 = 0.5 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    waveform = ch0 if channels == 1 else np.stack([ch0, 0.25 * ch0], axis=-1)
    wav_path = tmp_path / f"audio_{channels}ch_{num_samples}_{orig_sr}.wav"
    sf.write(wav_path, waveform, orig_sr, subtype="FLOAT")

    audio, sr = load_audio(wav_path, target_sr=target_sr)
    expected, expected_sr = librosa.load(wav_path, sr=target_sr, mono=True)
    expected_len = int(math.ceil(num_samples * (float(target_sr) / orig_sr)))

    assert sr == expected_sr == target_sr
    assert audio.dtype == torch.float32
    assert audio.shape == expected.shape == (expected_len,)
    np.testing.assert_allclose(audio.numpy(), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.unit
def test_load_audio_preserves_native_sample_rate_when_target_sr_is_none(tmp_path):
    """Passing target_sr=None preserves the file's native sample rate."""
    waveform = np.linspace(-0.25, 0.25, 800, dtype=np.float32)
    wav_path = tmp_path / "mono_8k.wav"
    sf.write(wav_path, waveform, 8000, subtype="FLOAT")

    audio, sr = load_audio(wav_path, target_sr=None)

    assert sr == 8000
    assert audio.dtype == torch.float32
    torch.testing.assert_close(audio, torch.from_numpy(waveform))
