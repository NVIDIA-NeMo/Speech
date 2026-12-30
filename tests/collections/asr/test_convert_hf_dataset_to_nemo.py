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

import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile

from scripts.speech_recognition.convert_hf_dataset_to_nemo import (
    HFDatasetConversionConfig,
    build_map_dataset_to_nemo_func,
    process_dataset,
)


class AudioDecoderStub:
    """Access to a decoded sample as with the torchcodec AudioDecoder of datasets >= 4.0."""

    def __init__(self, audio):
        self.audio = audio
        self.metadata = SimpleNamespace(path=audio['path'])

    def __getitem__(self, key):
        if key == 'path':
            raise TypeError("'torchcodec.decoders.AudioDecoder' object is not subscriptable")
        return self.audio[key]


class DatasetStub(list):
    """Iterable dataset with the parts of the API that the conversion uses."""

    features = ('audio', 'text')

    def cast_column(self, column, feature):
        assert (column, feature.sampling_rate) == ('audio', 16000)
        return self


def make_sample(idx, audio_type):
    audio = {'path': f'clip{idx}.flac', 'array': np.zeros(8000 * (idx + 1)), 'sampling_rate': 16000}
    return {'audio': audio_type(audio), 'text': f'text {idx}', 'speaker_id': idx}


@pytest.mark.unit
@pytest.mark.parametrize('audio_type', [dict, AudioDecoderStub])
def test_streaming_conversion_writes_complete_manifest(tmp_path, audio_type):
    cfg = HFDatasetConversionConfig(output_dir=str(tmp_path), path='org/dataset', streaming=True)
    cfg.resolved_output_dir = str(tmp_path)

    process_dataset(DatasetStub(make_sample(i, audio_type) for i in range(2)), cfg)

    entries = [json.loads(line) for line in (tmp_path / 'org_dataset_manifest.json').read_text().splitlines()]
    assert entries == [
        {
            'audio_filepath': str(tmp_path / f'clip{i}.wav'),
            'text': f'text {i}',
            'duration': 0.5 * (i + 1),
            'speaker_id': i,
        }
        for i in range(2)
    ]
    assert [len(soundfile.read(entry['audio_filepath'])[0]) for entry in entries] == [8000, 16000]


@pytest.mark.unit
@pytest.mark.parametrize('audio_type', [dict, AudioDecoderStub])
def test_offline_conversion_of_one_sample(tmp_path, audio_type):
    cfg = HFDatasetConversionConfig(output_dir=str(tmp_path), path='org/dataset')

    sample = build_map_dataset_to_nemo_func(cfg, str(tmp_path))(make_sample(1, audio_type))

    assert sample['audio_filepath'] == str(tmp_path / 'clip1.wav')
    assert sample['duration'] == 1.0
    assert len(soundfile.read(sample['audio_filepath'])[0]) == 16000


@pytest.mark.unit
def test_streaming_conversion_keeps_local_source_files(tmp_path):
    source = tmp_path / 'source' / 'clip0.wav'
    source.parent.mkdir()
    source.write_bytes(b'source')
    output_dir = tmp_path / 'output'
    output_dir.mkdir()
    cfg = HFDatasetConversionConfig(output_dir=str(output_dir), path='dataset', streaming=True)
    cfg.resolved_output_dir = str(output_dir)
    sample = make_sample(0, dict)
    sample['audio']['path'] = str(source)

    process_dataset(DatasetStub([sample]), cfg)

    assert source.read_bytes() == b'source'
    entry = json.loads((output_dir / 'dataset_manifest.json').read_text())
    assert entry['audio_filepath'].startswith(str(output_dir))
