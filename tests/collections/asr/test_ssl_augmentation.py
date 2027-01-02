# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
from collections import Counter
from unittest.mock import patch

import pytest
import torch

from nemo.collections.asr.data.ssl_dataset import AudioNoiseItem, _audio_noise_collate_fn
from nemo.collections.asr.modules.ssl_modules.augmentation import (
    MultiSpeakerNoiseAugmentation,
    SpeakerNoiseAugmentation,
)


@pytest.mark.unit
@pytest.mark.parametrize("silent", [False, True])
def test_repeated_noise_preserves_requested_snr(silent):
    noise = torch.zeros(16000)
    if not silent:
        noise[0] = 1
    items = [
        AudioNoiseItem(
            audio=torch.ones(32002), audio_len=torch.tensor(32002), noise=noise.clone(), noise_len=torch.tensor(16000)
        )
        for _ in range(2)
    ]
    augmentor = SpeakerNoiseAugmentation(
        prob=1, noise_ratio=1, min_r_noise=0, max_r_noise=0, min_mix_rate=0.5, max_mix_rate=0.5
    )
    batch = _audio_noise_collate_fn(items, augmentor, return_noise=True)
    power = (batch.noisy_audio - batch.audio).square().sum(dim=-1) / 16001
    torch.testing.assert_close(power, torch.full((2,), 0.0 if silent else 1.0), atol=1e-5, rtol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize("augmentor_cls", [SpeakerNoiseAugmentation, MultiSpeakerNoiseAugmentation])
def test_skipped_augmentation_preserves_valid_length(augmentor_cls):
    items = [
        AudioNoiseItem(
            audio=torch.ones(n), audio_len=torch.tensor(n), noise=torch.ones(100), noise_len=torch.tensor(100)
        )
        for n in [200, 150]
    ]
    batch = _audio_noise_collate_fn(items, augmentor_cls(prob=0), return_noise=True)
    torch.testing.assert_close(batch.noisy_audio_len, batch.audio_len)
    assert batch.noisy_audio[1, 150:].count_nonzero() == 0


@pytest.mark.unit
def test_default_segment_sampling_preserves_legacy_distribution():
    augmentor = MultiSpeakerNoiseAugmentation(
        prob=1, noise_ratio=1, min_mix_rate=0.5, max_mix_rate=0.5, min_num_segments=3, max_num_segments=3
    )
    item = AudioNoiseItem(
        audio=torch.ones(32000), audio_len=torch.tensor(32000), noise=torch.ones(32000), noise_len=torch.tensor(32000)
    )
    for seed in range(10):
        random.seed(seed)
        random.random()
        random.randint(3, 3)
        random.randint(1, 4)
        expected = list(Counter(random.choices(range(3), k=16000)).values())
        random.seed(seed)
        with patch.object(augmentor, "get_noise_segments", wraps=augmentor.get_noise_segments) as sample:
            _audio_noise_collate_fn([item], augmentor, return_noise=True)
        assert sample.call_args.args[2] == expected


@pytest.mark.unit
@pytest.mark.parametrize("mix_len,num_segments", [(1, 5), (3, 5), (16000, 3)])
def test_breakpoint_sampling_opt_in(mix_len, num_segments):
    augmentor = MultiSpeakerNoiseAugmentation(
        prob=1,
        noise_ratio=1,
        min_mix_rate=0.5,
        max_mix_rate=0.5,
        min_num_segments=num_segments,
        max_num_segments=num_segments,
        segment_sampling="breakpoints",
    )
    item = AudioNoiseItem(
        audio=torch.ones(2 * mix_len),
        audio_len=torch.tensor(2 * mix_len),
        noise=torch.ones(2 * mix_len),
        noise_len=torch.tensor(2 * mix_len),
    )
    with patch.object(augmentor, "get_noise_segments", wraps=augmentor.get_noise_segments) as sample:
        _audio_noise_collate_fn([item], augmentor)
    lengths = sample.call_args.args[2]
    assert len(lengths) == min(mix_len, num_segments)
    assert min(lengths) > 0
    assert sum(lengths) == mix_len


@pytest.mark.unit
def test_long_noise_keeps_full_source_energy():
    noise = torch.cat([torch.ones(100), torch.ones(100) * 3])
    item = AudioNoiseItem(audio=torch.ones(200), audio_len=torch.tensor(200), noise=noise, noise_len=torch.tensor(200))
    augmentor = SpeakerNoiseAugmentation(
        prob=1, noise_ratio=1, min_r_noise=0, max_r_noise=0, min_mix_rate=0.25, max_mix_rate=0.25
    )
    with patch("random.randint", return_value=0):
        batch = _audio_noise_collate_fn([item], augmentor)
    expected = torch.zeros(200)
    expected[:50] = 1 / (noise.square().mean().sqrt())
    torch.testing.assert_close(batch.noisy_audio[0] - batch.audio[0], expected)
