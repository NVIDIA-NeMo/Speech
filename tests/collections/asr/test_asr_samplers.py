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

import numpy as np
import pytest
import soundfile as sf
import torch

from nemo.collections.asr.data import audio_to_text
from nemo.collections.asr.parts.utils.asr_batching import SemiSortBatchSampler
from nemo.collections.asr.parts.utils.manifest_utils import write_manifest


class TestASRSamplers:
    labels = [
        " ",
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
        "g",
        "h",
        "i",
        "j",
        "k",
        "l",
        "m",
        "n",
        "o",
        "p",
        "q",
        "r",
        "s",
        "t",
        "u",
        "v",
        "w",
        "x",
        "y",
        "z",
        "'",
    ]

    @pytest.mark.unit
    @pytest.mark.parametrize('num_samples', [1, 2, 7, 128, 1000])
    @pytest.mark.parametrize('batch_size', [1, 2, 8, 31, 1001])
    @pytest.mark.parametrize('drop_last', [False, True])
    @pytest.mark.parametrize('batch_shuffle', [False, True])
    def test_ssb_sampler(self, num_samples, batch_size, drop_last, batch_shuffle):
        durations = np.random.default_rng(42).uniform(0.1, 16.7, size=num_samples)
        sampler = SemiSortBatchSampler(
            global_rank=0,
            world_size=1,
            durations=durations,
            batch_size=batch_size,
            batch_shuffle=batch_shuffle,
            drop_last=drop_last,
            randomization_factor=0.1,
            seed=42,
        )
        reference = torch.utils.data.BatchSampler(
            torch.utils.data.SequentialSampler(range(num_samples)), batch_size=batch_size, drop_last=drop_last
        )
        batches = list(sampler)
        reference_batches = list(reference)
        assert len(batches) == len(sampler) == len(reference_batches)
        assert sorted(map(len, batches)) == sorted(map(len, reference_batches))

        indices = [int(index) for batch in batches for index in batch]
        expected_size = num_samples - num_samples % batch_size if drop_last else num_samples
        assert len(indices) == len(set(indices)) == expected_size
        assert all(0 <= index < num_samples for index in indices)
        if not drop_last:
            assert sorted(indices) == list(range(num_samples))

    @pytest.mark.unit
    @pytest.mark.parametrize('num_samples', [7, 128, 1000])
    @pytest.mark.parametrize('world_size', [2, 4])
    @pytest.mark.parametrize('drop_last', [False, True])
    def test_ssb_sampler_ranks_share_order(self, num_samples, world_size, drop_last):
        batch_size = 4
        durations = np.random.default_rng(42).uniform(0.1, 16.7, size=num_samples)
        random_state = np.random.get_state()
        try:
            epochs = []
            for epoch in range(2):
                counts = np.zeros(num_samples, dtype=int)
                rank_batches = []
                for rank in range(world_size):
                    sampler = SemiSortBatchSampler(
                        global_rank=rank,
                        world_size=world_size,
                        durations=durations,
                        batch_size=batch_size,
                        drop_last=drop_last,
                        randomization_factor=0.1,
                        seed=42,
                    )
                    sampler.set_epoch(epoch)
                    # Unseeded processes start from different global states.
                    np.random.seed(rank)
                    batches = [batch.tolist() for batch in sampler]
                    assert len(batches) == len(sampler)
                    np.add.at(counts, sum(batches, []), 1)
                    rank_batches.append(batches)
                epochs.append(rank_batches)

                dropped = num_samples % batch_size if drop_last else 0
                num_batches = -(-(num_samples - dropped) // batch_size)
                padding = (-num_batches % world_size) * batch_size
                assert np.count_nonzero(counts == 0) == dropped
                assert counts.sum() == num_samples - dropped + padding
            if num_samples >= 128:
                assert epochs[0] != epochs[1]
        finally:
            np.random.set_state(random_state)

    @pytest.mark.unit
    @pytest.mark.parametrize('batch_size', [1, 3, 16])
    @pytest.mark.parametrize('drop_last', [False, True])
    def test_ssb_sampler_audio_dataloader(self, tmp_path, batch_size, drop_last):
        sample_rate = 16000
        rng = np.random.default_rng(42)
        metadata = []
        for index, num_frames in enumerate([160, 320, 640, 240, 480, 400, 560]):
            path = tmp_path / f'{index}.wav'
            sf.write(path, rng.uniform(-0.5, 0.5, size=num_frames), sample_rate)
            metadata.append(
                {'audio_filepath': str(path), 'duration': num_frames / sample_rate, 'text': 'a' * (index + 1)}
            )
        manifest = str(tmp_path / 'manifest.json')
        write_manifest(manifest, metadata)
        dataset = audio_to_text.AudioToCharDataset(
            manifest_filepath=manifest, labels=self.labels, sample_rate=sample_rate, return_sample_id=True
        )
        sampler = SemiSortBatchSampler(
            global_rank=0,
            world_size=1,
            durations=[sample.duration for sample in dataset.manifest_processor.collection.data],
            batch_size=batch_size,
            batch_shuffle=True,
            drop_last=drop_last,
            randomization_factor=0.1,
            seed=42,
        )
        dataloaders = [
            torch.utils.data.DataLoader(dataset, batch_size=None, sampler=sampler, collate_fn=dataset.collate_fn),
            torch.utils.data.DataLoader(
                dataset, batch_size=batch_size, drop_last=drop_last, collate_fn=dataset.collate_fn
            ),
        ]
        batch_sizes = []
        for dataloader in dataloaders:
            sample_ids = []
            sizes = []
            for audio, audio_lengths, tokens, token_lengths, ids in dataloader:
                sizes.append(len(ids))
                if len(ids) > 1:
                    assert token_lengths.min() < token_lengths.max()
                for row, sample_id in enumerate(ids.tolist()):
                    expected_audio, expected_length, expected_tokens, expected_token_length, _ = dataset[sample_id]
                    assert audio_lengths[row] == expected_length
                    assert token_lengths[row] == expected_token_length
                    assert torch.equal(audio[row, :expected_length], expected_audio)
                    assert torch.count_nonzero(audio[row, expected_length:]) == 0
                    assert torch.equal(tokens[row, :expected_token_length], expected_tokens)
                    assert torch.count_nonzero(tokens[row, expected_token_length:]) == 0
                    sample_ids.append(sample_id)
            assert len(sizes) == len(dataloader)
            expected_size = len(dataset) - len(dataset) % batch_size if drop_last else len(dataset)
            assert len(sample_ids) == len(set(sample_ids)) == expected_size
            if not drop_last:
                assert sorted(sample_ids) == list(range(len(dataset)))
            batch_sizes.append(sorted(sizes))
        assert batch_sizes[0] == batch_sizes[1]
