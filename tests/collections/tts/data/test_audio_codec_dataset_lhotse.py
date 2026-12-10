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

import random
from pathlib import Path

import lhotse
import numpy as np
import pytest
import soundfile as sf
import torch
from lhotse import CutSet
from lhotse.dataset import DynamicCutSampler
from torchdata.stateful_dataloader import StatefulDataLoader

from nemo.collections.tts.data.audio_codec_dataset_lhotse import AudioCodecLhotseDataset
from tests.collections.common.lhotse_indexed import as_indexed_cutset


SOURCE_SAMPLE_RATE = 16000
TARGET_SAMPLE_RATE = 24000
DEFAULT_DURATION = 1.0


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write a mono wav file."""
    sf.write(str(path), samples, sample_rate, format="WAV")


def _make_cut(
    tmp_path: Path,
    cut_id: str,
    duration: float,
    sample_rate: int,
    tone_frequency: float,
) -> lhotse.MonoCut:
    """Create a MonoCut whose `target_audio` field points to a wav file on disk."""
    num_samples = int(duration * sample_rate)
    t = np.arange(num_samples, dtype=np.float32) / sample_rate
    # Two sine waves at different frequencies to make sure we're reading the right field.
    f_main = tone_frequency - 100.0
    f_target = tone_frequency
    tone_target = (0.5 * np.sin(2.0 * np.pi * f_target * t)).astype(np.float32)
    tone_main = (0.5 * np.sin(2.0 * np.pi * f_main * t)).astype(np.float32)
    main_path = tmp_path / f"{cut_id}_main.wav"
    target_path = tmp_path / f"{cut_id}_target.wav"
    _write_wav(main_path, tone_main, sample_rate)
    _write_wav(target_path, tone_target, sample_rate)

    cut = lhotse.MonoCut(
        id=cut_id,
        start=0.0,
        duration=duration,
        channel=0,
        recording=lhotse.Recording.from_file(main_path, recording_id=f"{cut_id}_main_rec"),
    )
    cut.custom = {
        "target_audio": lhotse.Recording.from_file(target_path, recording_id=f"{cut_id}_target_rec"),
        "target_tone_frequency": f_target,
    }
    return cut


@pytest.fixture()
def cutset(tmp_path) -> CutSet:
    """A small CutSet of 3 cuts with `target_audio` recordings on disk."""
    cuts = [
        _make_cut(
            tmp_path,
            f"cut_{i}",
            sample_rate=SOURCE_SAMPLE_RATE,
            duration=DEFAULT_DURATION,
            tone_frequency=(i + 1) * 440.0,
        )
        for i in range(3)
    ]
    return CutSet.from_cuts(cuts)


def _checkpointed_dataset() -> AudioCodecLhotseDataset:
    dataset = AudioCodecLhotseDataset(sample_rate=TARGET_SAMPLE_RATE, segment_duration=0.25)
    dataset.enable_checkpointed_rng()
    return dataset


@pytest.fixture()
def dataset() -> AudioCodecLhotseDataset:
    return AudioCodecLhotseDataset(
        sample_rate=TARGET_SAMPLE_RATE,
        segment_duration=DEFAULT_DURATION,
    )


class TestAudioCodecLhotseDataset:
    @pytest.mark.unit
    def test_init(self):
        ds = AudioCodecLhotseDataset(sample_rate=22050, segment_duration=1.0)
        assert ds.sample_rate == 22050
        assert ds.min_samples_for_sanity == 22050 - 5

    @pytest.mark.unit
    def test_getitem_returns_expected_keys_and_shapes(self, dataset, cutset):
        batch = dataset[cutset]

        assert set(batch.keys()) == {"audio", "audio_lens"}
        audio = batch["audio"]
        audio_lens = batch["audio_lens"]

        assert isinstance(audio, torch.Tensor)
        assert isinstance(audio_lens, torch.Tensor)

        batch_size = len(cutset)
        assert audio.shape[0] == batch_size
        assert audio_lens.shape == (batch_size,)
        # Number of samples should match the (resampled) target length, up to a fractional sample
        expected_n_samples = int(round(DEFAULT_DURATION * TARGET_SAMPLE_RATE))
        assert abs(audio_lens.max().item() - expected_n_samples) <= 1
        assert audio.shape[1] == audio_lens.max().item()

    @pytest.mark.unit
    def test_getitem_resampling_preserves_frequency(self, dataset, cutset):
        # Each cut contains a tone at a different frequency. After resampling from
        # SOURCE_SAMPLE_RATE to TARGET_SAMPLE_RATE the dominant FFT bin should still
        # correspond to the original frequency.
        batch = dataset[cutset]
        audio = batch["audio"]
        audio_lens = batch["audio_lens"]

        for i in range(audio.shape[0]):
            print(i)
            n = int(audio_lens[i].item())
            signal = audio[i, :n].numpy()
            magnitude_spectrum = np.abs(np.fft.rfft(signal))
            peak_bin = int(np.argmax(magnitude_spectrum))
            peak_freq_hz = peak_bin * TARGET_SAMPLE_RATE / n
            # FFT bin width is TARGET_SAMPLE_RATE / n; allow ~1 bin of tolerance.
            bin_width_hz = TARGET_SAMPLE_RATE / n
            assert abs(peak_freq_hz - cutset[i].target_tone_frequency) <= bin_width_hz

    @pytest.mark.unit
    def test_getitem_extracts_subset_of_longer_audio(self, tmp_path, dataset, monkeypatch):
        # A cut longer than segment_duration should yield a segment of exactly segment_samples
        # that is a contiguous slice taken from inside the longer source signal.
        # Use the target sample rate as the source rate so no resampling is involved.
        cut = _make_cut(tmp_path, "long", duration=3.0, sample_rate=TARGET_SAMPLE_RATE, tone_frequency=440.0)
        cuts = CutSet.from_cuts([cut])

        # Load the full target audio the same way the dataset does (no resampling needed).
        full = cut.target_audio.load_audio().squeeze(0)
        segment_samples = int(DEFAULT_DURATION * TARGET_SAMPLE_RATE)

        # Pin the random start so we can compare against the exact source slice.
        fixed_start = 7000
        monkeypatch.setattr(dataset.rng, "randint", lambda low, high: fixed_start)

        batch = dataset[cuts]
        segment = batch["audio"][0].numpy()

        assert segment.shape == (segment_samples,)
        assert batch["audio_lens"][0].item() == segment_samples
        # Exact match holds only because source rate == target rate (no resampling) and the
        # dataset currently applies no augmentation. Once we add augmentation it makes
        # sense to remove this assertion.
        assert np.allclose(segment, full[fixed_start : fixed_start + segment_samples])

    @pytest.mark.unit
    def test_crops_use_the_global_rng_unless_checkpointed_rng_is_enabled(self, cutset):
        # Legacy behaviour: without use_stateful_dataloader the crop follows the global ``random`` module.
        dataset = AudioCodecLhotseDataset(sample_rate=TARGET_SAMPLE_RATE, segment_duration=0.25)
        random.seed(0)
        first = dataset[cutset]["audio"]
        random.seed(0)
        second = dataset[cutset]["audio"]

        assert not dataset.checkpointed_rng_enabled
        torch.testing.assert_close(first, second)

    @pytest.mark.unit
    def test_restored_rng_state_reproduces_segments(self, cutset):
        dataset = _checkpointed_dataset()
        dataset.rng.seed(0)
        _ = dataset[cutset]
        state = dataset.state_dict()
        expected = dataset[cutset]["audio"]

        restored = _checkpointed_dataset()
        restored.load_state_dict(state)

        torch.testing.assert_close(restored[cutset]["audio"], expected)

    @pytest.mark.unit
    def test_segments_differ_when_cuts_are_read_again(self, cutset):
        dataset = _checkpointed_dataset()
        dataset.rng.seed(0)
        first = dataset[cutset]["audio"]
        second = dataset[cutset]["audio"]

        assert not torch.equal(first, second)

    @pytest.mark.unit
    def test_stateful_dataloader_resume_reproduces_segments(self, cutset, tmp_path):
        # Lhotse checkpoints samplers only over indexed lazy inputs.
        indexed_cutset = as_indexed_cutset(cutset, tmp_path)

        def make_loader():
            dataset = _checkpointed_dataset()
            sampler = DynamicCutSampler(indexed_cutset, max_cuts=1, shuffle=True, seed=0)
            return StatefulDataLoader(dataset, sampler=sampler, batch_size=None, num_workers=0)

        torch.manual_seed(0)
        uninterrupted = [batch["audio"] for batch in make_loader()]

        torch.manual_seed(0)
        loader = make_loader()
        it = iter(loader)
        next(it)
        state = loader.state_dict()

        torch.manual_seed(1)  # the resumed process does not share the global RNG state
        loader = make_loader()
        loader.load_state_dict(state)
        resumed = [batch["audio"] for batch in loader]

        assert len(resumed) == len(uninterrupted) - 1
        for actual, expected in zip(resumed, uninterrupted[1:]):
            torch.testing.assert_close(actual, expected)
