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

from pathlib import Path

import pytest
import soundfile as sf
import torch

from nemo.collections.tts.metrics.frechet_codec_distance import FrechetCodecDistance


@pytest.mark.gpu
@pytest.mark.with_downloads
class TestFrechetCodecDistance:
    codec_name = "nvidia/low-frame-rate-speech-codec-22khz"

    @pytest.fixture(scope="class")
    def device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @pytest.fixture
    def codec(self, metric):
        return metric.codec

    @pytest.fixture(scope="class")
    def shared_metric(self, device):
        return FrechetCodecDistance(codec_name=self.codec_name).to(device)

    @pytest.fixture
    def metric(self, shared_metric):
        # Load the pretrained codec once, but never reuse accumulated feature statistics.
        yield shared_metric
        shared_metric.reset()

    @pytest.mark.unit
    def test_same_distribution(self, metric, device, codec):
        """Test that FCD is close to zero when comparing identical distributions."""
        B, C, T = 3, codec.num_codebooks, 20
        codes = torch.randint(low=0, high=codec.codebook_size, size=(B, C, T), device=device)
        codes_len = torch.randint(low=1, high=T, size=(B,), device=device)

        # Update with same codes for both real and fake
        metric.update(codes, codes_len, is_real=True)
        metric.update(codes, codes_len, is_real=False)

        eps = 0.01
        fcd = metric.compute()
        assert metric.device.type == device.type
        assert isinstance(fcd, torch.Tensor)
        assert fcd.device == metric.device
        assert fcd < eps and fcd >= 0, f"FCD value is {fcd} but should be close to 0"

    @pytest.mark.unit
    def test_different_distribution(self, metric, device, codec):
        """Test that FCD is positive when comparing different distributions."""
        B, C, T = 3, codec.num_codebooks, 20

        # Generate two different sets of codes
        codes1 = torch.randint(low=0, high=codec.codebook_size, size=(B, C, T), device=device)
        codes2 = torch.randint(low=0, high=codec.codebook_size, size=(B, C, T), device=device)
        codes_len = torch.randint(low=1, high=T, size=(B,), device=device)

        metric.update(codes1, codes_len, is_real=True)
        metric.update(codes2, codes_len, is_real=False)

        fcd = metric.compute()
        assert fcd > 0, f"FCD value is {fcd} but should be positive for different distributions"

    @pytest.mark.filterwarnings("ignore:The.*compute.*method of metric.*was called before the.*update.*method")
    @pytest.mark.unit
    def test_empty_distribution(self, metric):
        """Test that computing the FCD on empty distributions returns 0."""
        fcd = metric.compute()
        assert fcd == 0.0

    @pytest.mark.unit
    def test_update_from_audio_file(self, metric, test_data_dir, tmp_path):
        """Test the update_from_audio_file method."""
        wavs = Path(test_data_dir) / "tts/mini_ljspeech/wavs"
        # Trim the 10s fixtures to 1s clips (~21 codec frames each) to keep single-threaded CPU encoding fast.
        real_clip = _write_short_clip(wavs / "LJ019-0373.wav", tmp_path / "real.wav")
        fake_clip = _write_short_clip(wavs / "LJ050-0234.wav", tmp_path / "fake.wav")
        metric.update_from_audio_file(str(real_clip), is_real=True)
        metric.update_from_audio_file(str(fake_clip), is_real=False)

        fcd = metric.compute()
        assert isinstance(fcd, torch.Tensor)
        assert fcd > 0, f"FCD value is {fcd} but should be positive given that we tested different audio files"

    @pytest.mark.unit
    @pytest.mark.parametrize("empty", [True, False], ids=["empty", "missing_codebook"])
    def test_invalid_codes_are_ignored(self, metric, device, codec, empty):
        codebooks = 0 if empty else codec.num_codebooks - 1
        codes = torch.ones(1, codebooks, 10, device=device, dtype=torch.long)
        metric.update(codes, torch.tensor([10], device=device), is_real=True)
        assert not metric.updated_since_last_reset


def _write_short_clip(source: Path, dest: Path, duration_sec: float = 1.0) -> Path:
    sr = sf.info(source).samplerate
    samples, sr = sf.read(source, stop=int(duration_sec * sr))
    sf.write(dest, samples, sr)
    return dest
