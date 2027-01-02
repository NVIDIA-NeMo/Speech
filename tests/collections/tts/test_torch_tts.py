# SPDX-FileCopyrightText: Copyright (c) 2020, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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
import os
from pathlib import Path

import librosa
import numpy as np
import pytest
import soundfile as sf
import torch

from nemo.collections.common.tokenizers.text_to_speech.tts_tokenizers import EnglishPhonemesTokenizer
from nemo.collections.tts.data.dataset import TTSDataset
from nemo.collections.tts.g2p.models.en_us_arpabet import EnglishG2p
from nemo.collections.tts.parts.utils.tts_dataset_utils import get_base_dir


def _warm_pyin_numba_cache() -> None:
    """Pre-compile librosa.pyin's Numba kernels at default OPT during collection.

    Avoids attributing ~13s of cold Numba JIT compilation to test_dataset on fresh CI
    containers while keeping full optimization (OPT=0 makes pyin's Viterbi loop ~10x slower).
    """
    librosa.pyin(
        np.zeros(2048, dtype=np.float32),
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        frame_length=1024,
        sr=22050,
        fill_na=0.0,
    )


_warm_pyin_numba_cache()


@pytest.fixture(scope="module")
def _english_phonemes_tokenizer():
    return EnglishPhonemesTokenizer(
        punct=True,
        stresses=True,
        chars=True,
        space=' ',
        apostrophe=True,
        pad_with_space=True,
        g2p=EnglishG2p(),
    )


@pytest.fixture(scope="module")
def _short_ljspeech_manifest(tmp_path_factory, test_data_dir):
    """Trim the 5 mini_ljspeech WAVs (34.6s total) to 0.5s each so librosa.pyin runs ~15x faster
    while preserving real voiced/unvoiced speech in every utterance and relative wavs/ paths."""
    src_manifest = os.path.join(test_data_dir, 'tts/mini_ljspeech/manifest.json')
    out_dir = tmp_path_factory.mktemp('short_mini_ljspeech')
    wavs_dir = out_dir / 'wavs'
    wavs_dir.mkdir()
    dst_manifest = out_dir / 'manifest.json'
    clip_seconds = 0.5
    with open(src_manifest, 'r', encoding='utf-8') as f_in, open(dst_manifest, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            entry = json.loads(line)
            src_wav = Path(entry['audio_filepath'])
            audio, sr = sf.read(src_wav)
            clip = audio[: int(clip_seconds * sr)]
            dst_wav = wavs_dir / src_wav.name
            sf.write(dst_wav, clip, sr)
            entry['audio_filepath'] = str(dst_wav)
            entry['duration'] = len(clip) / sr
            f_out.write(json.dumps(entry) + '\n')
    return str(dst_manifest)


class TestTTSDataset:
    @pytest.mark.unit
    @pytest.mark.run_only_on('CPU')
    def test_dataset(self, _short_ljspeech_manifest, _english_phonemes_tokenizer, tmp_path):
        sup_path = tmp_path / "sup"

        dataset = TTSDataset(
            manifest_filepath=_short_ljspeech_manifest,
            sample_rate=22050,
            sup_data_types=["pitch"],
            sup_data_path=sup_path,
            text_tokenizer=_english_phonemes_tokenizer,
        )

        dataloader = torch.utils.data.DataLoader(dataset, 2, collate_fn=dataset._collate_fn)
        data, _, _, _, _, _ = next(iter(dataloader))

    @pytest.mark.unit
    @pytest.mark.run_only_on('CPU')
    def test_raise_exception_on_not_supported_sup_data_types(
        self, test_data_dir, _english_phonemes_tokenizer, tmp_path
    ):
        manifest_path = os.path.join(test_data_dir, 'tts/mini_ljspeech/manifest.json')
        sup_path = tmp_path / "sup"
        with pytest.raises(NotImplementedError):
            dataset = TTSDataset(
                manifest_filepath=manifest_path,
                sample_rate=22050,
                sup_data_types=["not_supported_sup_data_type"],
                sup_data_path=sup_path,
                text_tokenizer=_english_phonemes_tokenizer,
            )

    @pytest.mark.unit
    @pytest.mark.run_only_on('CPU')
    def test_raise_exception_on_not_supported_window(self, test_data_dir, _english_phonemes_tokenizer, tmp_path):
        manifest_path = os.path.join(test_data_dir, 'tts/mini_ljspeech/manifest.json')
        sup_path = tmp_path / "sup"
        with pytest.raises(NotImplementedError):
            dataset = TTSDataset(
                manifest_filepath=manifest_path,
                sample_rate=22050,
                sup_data_types=["pitch"],
                sup_data_path=sup_path,
                window="not_supported_window",
                text_tokenizer=_english_phonemes_tokenizer,
            )

    @pytest.mark.unit
    @pytest.mark.run_only_on('CPU')
    @pytest.mark.parametrize("sup_data_type", ["voiced_mask", "p_voiced"])
    def test_raise_exception_on_missing_pitch_sup_data_type_if_use_voiced(
        self, test_data_dir, _english_phonemes_tokenizer, tmp_path, sup_data_type
    ):
        manifest_path = os.path.join(test_data_dir, 'tts/mini_ljspeech/manifest.json')
        sup_path = tmp_path / "sup"
        with pytest.raises(ValueError):
            dataset = TTSDataset(
                manifest_filepath=manifest_path,
                sample_rate=22050,
                sup_data_types=[sup_data_type],
                sup_data_path=sup_path,
                window="hann",
                text_tokenizer=_english_phonemes_tokenizer,
            )

    @pytest.mark.unit
    @pytest.mark.run_only_on('CPU')
    @pytest.mark.parametrize(
        "sup_data_types, output_indices",
        [
            (["p_voiced", "pitch", "voiced_mask"], [-4, -3, -1]),
            (["voiced_mask", "pitch"], [-3, -2]),
            (["pitch", "p_voiced"], [-3, -1]),
            (["pitch"], [-2]),
        ],
    )
    def test_save_voiced_items_if_pt_file_not_exist(
        self, _short_ljspeech_manifest, _english_phonemes_tokenizer, sup_data_types, output_indices, tmp_path
    ):
        manifest_path = _short_ljspeech_manifest
        sup_path = tmp_path / "sup_data"
        print(f"sup_path={sup_path}")
        dataset = TTSDataset(
            manifest_filepath=manifest_path,
            sample_rate=22050,
            sup_data_types=sup_data_types,
            sup_data_path=sup_path,
            text_tokenizer=_english_phonemes_tokenizer,
        )

        # load manifest
        audio_filepaths = []
        with open(manifest_path, 'r', encoding="utf-8") as fjson:
            for line in fjson:
                audio_filepaths.append(json.loads(line)["audio_filepath"])
        base_data_dir = get_base_dir(audio_filepaths)

        dataloader = torch.utils.data.DataLoader(dataset=dataset, batch_size=1, collate_fn=dataset._collate_fn)
        for batch, audio_filepath in zip(dataloader, audio_filepaths):
            rel_audio_path = Path(audio_filepath).relative_to(base_data_dir).with_suffix("")
            rel_audio_path_as_text_id = str(rel_audio_path).replace("/", "_")

            for sup_data_type, output_index in zip(sup_data_types, output_indices):
                sup_data = batch[output_index]
                sup_data = sup_data.squeeze(0)
                assert sup_data is not None
                assert torch.equal(sup_data, torch.load(f"{sup_path}/{sup_data_type}/{rel_audio_path_as_text_id}.pt"))

                if sup_data_type == "pitch":
                    pitch_lengths = batch[output_index + 1]
                    pitch_lengths = pitch_lengths.squeeze(0)
                    assert pitch_lengths is not None

            # test pitch, voiced_mask, and p_voiced do not have the same values.
            if len(sup_data_types) == 3:
                x = torch.load(f"{sup_path}/{sup_data_types[0]}/{rel_audio_path_as_text_id}.pt")
                y = torch.load(f"{sup_path}/{sup_data_types[1]}/{rel_audio_path_as_text_id}.pt")
                z = torch.load(f"{sup_path}/{sup_data_types[2]}/{rel_audio_path_as_text_id}.pt")
                assert not torch.equal(x, y)
                assert not torch.equal(x, z)
