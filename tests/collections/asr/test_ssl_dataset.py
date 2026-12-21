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

import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
from lhotse.audio import AudioLoadingError
from lhotse.dataset import AudioSamples
from omegaconf import OmegaConf

from nemo.collections.asr.data.ssl_dataset import LhotseAudioNoiseDataset
from nemo.collections.asr.models.ssl_models import EncDecDenoiseMaskedTokenPredModel
from nemo.collections.common.data.lhotse.nemo_adapters import LazyNeMoTarredIterator


@pytest.fixture
def audio_manifest(tmp_path):
    entries = []
    for i in range(2):
        path = tmp_path / f"audio-{i}.wav"
        sf.write(path, np.sin(np.arange(16000) * 0.1).astype(np.float32), 16000)
        entries.append(
            {"audio_filepath": str(path), "duration": 1.0, "text": "", "sampling_rate": 16000, "num_channels": 1}
        )
    manifest = tmp_path / "audio.jsonl"
    manifest.write_text(''.join(json.dumps(entry) + '\n' for entry in entries))
    return manifest


@pytest.fixture
def stereo_audio_manifest(tmp_path):
    entries = []
    for i, length in enumerate((16000, 8000)):
        path = tmp_path / f"stereo-{i}.wav"
        audio = np.tile(np.array([0.125, 0.375], dtype=np.float32), (length, 1))
        sf.write(path, audio, 16000)
        entries.append(
            {
                "audio_filepath": str(path),
                "duration": length / 16000,
                "text": "",
                "sampling_rate": 16000,
                "num_channels": 2,
            }
        )
    manifest = tmp_path / "stereo.jsonl"
    manifest.write_text(''.join(json.dumps(entry) + '\n' for entry in entries))
    return manifest


@pytest.mark.unit
@pytest.mark.parametrize("channel_selector,expected_value", [(None, 0.25), (0, 0.125), (1, 0.375)])
def test_lhotse_ssl_stereo_loading(stereo_audio_manifest, monkeypatch, channel_selector, expected_value):
    from nemo.collections.common.data.lhotse import LazyNeMoIterator, get_lhotse_dataloader_from_config

    monkeypatch.delenv("USE_AIS_GET_BATCH", raising=False)
    cuts = list(LazyNeMoIterator(stereo_audio_manifest))
    assert len(cuts) == 2
    for cut, length in zip(cuts, (16000, 8000)):
        assert cut.channel == [0, 1]
        assert cut.recording.channel_ids == [0, 1]
        assert cut.recording.sources[0].channels == [0, 1]
        assert cut.recording.sampling_rate == 16000
        assert cut.recording.num_samples == length

    config = OmegaConf.create(
        {
            "manifest_filepath": str(stereo_audio_manifest),
            "sample_rate": 16000,
            "batch_size": 2,
            "shuffle": False,
            "use_bucketing": False,
            "num_workers": 0,
            "pin_memory": False,
            "fault_tolerant_audio_loading": False,
            "channel_selector": channel_selector,
        }
    )
    loader = get_lhotse_dataloader_from_config(config, global_rank=0, world_size=1, dataset=LhotseAudioNoiseDataset())
    batch = next(iter(loader))
    expected = torch.full((2, 16000), expected_value)
    expected[1, 8000:] = 0
    assert batch.audio.shape == (2, 16000)
    torch.testing.assert_close(batch.audio, expected, rtol=0, atol=0)
    torch.testing.assert_close(batch.noisy_audio, expected, rtol=0, atol=0)
    torch.testing.assert_close(batch.noise, torch.zeros_like(expected), rtol=0, atol=0)
    for lengths in (batch.audio_len, batch.noisy_audio_len, batch.noise_len):
        assert lengths.tolist() == [16000, 8000]


@pytest.mark.unit
@pytest.mark.parametrize("fault_tolerant", [False, True])
@pytest.mark.parametrize("missing_audio", [False, True])
def test_lhotse_ssl_loading(audio_manifest, fault_tolerant, missing_audio, monkeypatch):
    monkeypatch.delenv("USE_AIS_GET_BATCH", raising=False)
    config = OmegaConf.create(
        {
            "sample_rate": 16000,
            "manifest_filepath": str(audio_manifest),
            "use_lhotse": True,
            "batch_size": 2,
            "shuffle": False,
            "num_workers": 0,
            "fault_tolerant_audio_loading": fault_tolerant,
        }
    )
    model = SimpleNamespace(cfg=config, global_rank=0, world_size=1)
    loader = EncDecDenoiseMaskedTokenPredModel._setup_dataloader_from_config(model, config)
    if missing_audio:
        (audio_manifest.parent / "audio-1.wav").unlink()
    if missing_audio and not fault_tolerant:
        with pytest.raises(AudioLoadingError):
            next(iter(loader))
    else:
        batch = next(iter(loader))
        expected_batch_size = 1 if missing_audio else 2
        assert batch.audio.shape == (expected_batch_size, 16000)
        assert batch.audio_len.tolist() == [16000] * expected_batch_size
        torch.testing.assert_close(batch.noisy_audio, batch.audio)


@pytest.mark.unit
@pytest.mark.parametrize("value,enabled", [(None, False), ("false", False), ("true", True), ("TRUE", True)])
def test_ssl_ais_batch_switch(monkeypatch, audio_manifest, value, enabled):
    if value is None:
        monkeypatch.delenv("USE_AIS_GET_BATCH", raising=False)
    else:
        monkeypatch.setenv("USE_AIS_GET_BATCH", value)
    options = {}

    def capture_options(self, **kwargs):
        options.update(kwargs)

    monkeypatch.setattr(AudioSamples, "__init__", capture_options)
    dataset = LhotseAudioNoiseDataset()
    entries = [json.loads(line) for line in audio_manifest.read_text().splitlines()]
    tar_path = audio_manifest.parent / "audio_0.tar"
    with tarfile.open(tar_path, "w") as archive:
        for entry in entries:
            archive.add(entry["audio_filepath"], arcname=Path(entry["audio_filepath"]).name)
            entry["audio_filepath"] = Path(entry["audio_filepath"]).name
            entry["shard_id"] = 0
    tar_manifest = audio_manifest.parent / "tarred.jsonl"
    tar_manifest.write_text(''.join(json.dumps(entry) + '\n' for entry in entries))
    adapter = LazyNeMoTarredIterator(manifest_path=str(tar_manifest), tar_paths=str(tar_path))
    assert adapter.use_ais_get_batch is enabled
    assert dataset.use_ais_get_batch is enabled
    assert options["use_batch_loader"] is enabled
    assert options["mono_downmix"] is True


@pytest.mark.unit
@pytest.mark.parametrize("recipe", ["nest_fast-conformer-v2-xlarge", "nest_streaming_fast-conformer-v2-xlarge"])
def test_xl_recipe_dataloaders(audio_manifest, recipe):
    config_dir = Path(__file__).resolve().parents[3] / "examples/asr/conf/ssl/nest"
    cfg = OmegaConf.load(config_dir / f"{recipe}.yaml")
    model = SimpleNamespace(cfg=cfg.model, global_rank=0, world_size=1)
    for config in (cfg.model.train_ds, cfg.model.validation_ds):
        config.manifest_filepath = str(audio_manifest)
        config.num_workers = 0
        loader = EncDecDenoiseMaskedTokenPredModel._setup_dataloader_from_config(model, config)
        batch = next(iter(loader))
        assert batch.audio.shape[0] > 0
        assert batch.audio.shape == batch.noisy_audio.shape


@pytest.mark.unit
def test_xl_recipes_have_distinct_experiment_names():
    config_dir = Path(__file__).resolve().parents[3] / "examples/asr/conf/ssl/nest"
    offline = OmegaConf.load(config_dir / "nest_fast-conformer-v2-xlarge.yaml")
    streaming = OmegaConf.load(config_dir / "nest_streaming_fast-conformer-v2-xlarge.yaml")
    assert offline.exp_manager.name != streaming.exp_manager.name


@pytest.mark.unit
@pytest.mark.parametrize("augmentor_name", [None, "SpeakerNoiseAugmentation", "MultiSpeakerNoiseAugmentation"])
@pytest.mark.parametrize("prob", [0.0, 0.5, 1.0])
def test_lhotse_noise_respects_each_cut_length(audio_manifest, augmentor_name, prob):
    from lhotse import CutSet, Recording
    from nemo.collections.asr.modules import AudioToMelSpectrogramPreprocessor

    short_path = audio_manifest.parent / "audio-1.wav"
    sf.write(short_path, np.ones(8000, dtype=np.float32) * 0.1, 16000)
    noise_path = audio_manifest.parent / "noise.wav"
    sf.write(noise_path, np.ones(32000, dtype=np.float32) * 0.1, 16000)
    noise_manifest = audio_manifest.parent / "noise.jsonl"
    noise_manifest.write_text(json.dumps({"audio_filepath": str(noise_path), "duration": 2.0}) + '\n')
    cuts = CutSet.from_cuts([Recording.from_file(audio_manifest.parent / f"audio-{i}.wav").to_cut() for i in range(2)])
    aug_cfg = (
        None
        if augmentor_name is None
        else OmegaConf.create(
            {
                "_target_": f"nemo.collections.asr.modules.ssl_modules.{augmentor_name}",
                "prob": prob,
                "noise_ratio": 1.0,
                "min_mix_rate": 0.5,
                "max_mix_rate": 0.5,
            }
        )
    )
    # The old positional manifest/augmentor arguments remain supported.
    dataset = LhotseAudioNoiseDataset(str(noise_manifest), aug_cfg)
    batch = dataset[cuts]
    assert batch.audio_len.tolist() == [16000, 8000]
    torch.testing.assert_close(batch.noisy_audio_len, batch.audio_len)
    assert batch.noise[1, 8000:].count_nonzero() == 0
    assert batch.noisy_audio[1, 8000:].count_nonzero() == 0
    preprocessor = AudioToMelSpectrogramPreprocessor(dither=0, pad_to=0)
    _, clean_lens = preprocessor(input_signal=batch.audio, length=batch.audio_len)
    _, noisy_lens = preprocessor(input_signal=batch.noisy_audio, length=batch.noisy_audio_len)
    torch.testing.assert_close(noisy_lens, clean_lens)


@pytest.mark.unit
@pytest.mark.parametrize("return_noise", [True, False])
def test_generic_lhotse_ssl_without_sample_rate(audio_manifest, return_noise):
    from nemo.collections.common.data.lhotse import get_lhotse_dataloader_from_config

    cfg = OmegaConf.create({"manifest_filepath": str(audio_manifest), "batch_size": 2, "num_workers": 0})
    dataset = LhotseAudioNoiseDataset() if return_noise else LhotseAudioNoiseDataset(return_noise=False)
    batch = next(iter(get_lhotse_dataloader_from_config(cfg, 0, 1, dataset)))
    assert (batch.noise is not None) == return_noise
    assert (batch.noise_len is not None) == return_noise
    torch.testing.assert_close(batch.noisy_audio, batch.audio)
    torch.testing.assert_close(batch.noisy_audio_len, batch.audio_len)


@pytest.mark.unit
@pytest.mark.parametrize("return_noise", [True, False])
def test_legacy_ssl_noise_output_default(audio_manifest, return_noise):
    from nemo.collections.asr.data.ssl_dataset import get_audio_noise_dataset_from_config

    cfg = OmegaConf.create({"manifest_filepath": str(audio_manifest), "sample_rate": 16000, "shuffle": False})
    kwargs = {} if return_noise else {"return_noise": False}
    dataset = get_audio_noise_dataset_from_config(cfg, global_rank=0, world_size=1, **kwargs)
    batch = dataset.collate_fn([dataset[0], dataset[1]])
    assert (batch.noise is not None) == return_noise
    assert (batch.noise_len is not None) == return_noise
    torch.testing.assert_close(batch.noisy_audio_len, batch.audio_len)


@pytest.mark.unit
@pytest.mark.parametrize("tarred", [False, True])
@pytest.mark.parametrize("concat", [False, True])
@pytest.mark.parametrize("return_noise", [True, False])
def test_noise_outputs_through_dataset_factories(audio_manifest, tarred, concat, return_noise):
    from itertools import islice
    from nemo.collections.asr.data.ssl_dataset import get_audio_noise_dataset_from_config

    manifest = str(audio_manifest)
    tar_path = audio_manifest.parent / "audio.tar"
    if tarred:
        entries = [json.loads(line) for line in audio_manifest.read_text().splitlines()]
        with tarfile.open(tar_path, "w") as archive:
            for entry in entries:
                archive.add(entry["audio_filepath"], arcname=Path(entry["audio_filepath"]).name)
                entry["audio_filepath"] = Path(entry["audio_filepath"]).name
        audio_manifest.write_text(''.join(json.dumps(entry) + '\n' for entry in entries))
    cfg = OmegaConf.create(
        {
            "manifest_filepath": [manifest, manifest] if concat else manifest,
            "sample_rate": 16000,
            "shuffle": False,
            "is_tarred": tarred,
            "is_concat": concat,
            "tarred_audio_filepaths": [str(tar_path), str(tar_path)] if concat else str(tar_path),
            "concat_sampling_technique": "round-robin",
            "concat_shuffle": False,
        }
    )
    kwargs = {} if return_noise else {"return_noise": False}
    dataset = get_audio_noise_dataset_from_config(cfg, global_rank=0, world_size=1, **kwargs)
    collator_dataset = dataset.datasets[0] if concat else dataset
    batch = collator_dataset.collate_fn(list(islice(iter(dataset), 2)))
    assert batch.audio.shape == (2, 16000)
    assert (batch.noise is not None) == return_noise
    assert (batch.noise_len is not None) == return_noise
    torch.testing.assert_close(batch.noisy_audio, batch.audio)
    torch.testing.assert_close(batch.noisy_audio_len, batch.audio_len)


@pytest.mark.unit
@pytest.mark.parametrize("failures,limit,expected_calls", [(0, None, 1), (1, None, 2), (100, 3, 3)])
def test_noise_read_retries(tmp_path, monkeypatch, failures, limit, expected_calls):
    from nemo.collections.asr.data import ssl_dataset

    # Positive samples prevent segment resampling from adding unrelated file reads.
    noise_path = tmp_path / "noise.wav"
    sf.write(noise_path, np.full(16000, 0.25, dtype=np.float32), 16000)
    entries = [{"audio_filepath": str(noise_path), "duration": 1.0}]
    reader = ssl_dataset.AudioSegment.from_file
    calls = 0

    def flaky_reader(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls <= failures:
            raise OSError("transient noise read failure")
        return reader(*args, **kwargs)

    monkeypatch.setattr(ssl_dataset.AudioSegment, "from_file", flaky_reader)
    options = {} if limit is None else {"max_trial": limit}
    noise, length = ssl_dataset.sample_noise(entries, 16000, 8000, **options)
    assert calls == expected_calls
    assert length == 8000
    assert bool(noise.count_nonzero()) == (failures < expected_calls)

    calls = 0
    noise, length = ssl_dataset.sample_noise([], 16000, 8000)
    assert calls == 0
    assert length == 8000
    assert noise.count_nonzero() == 0


@pytest.mark.unit
def test_noise_crop_recovery_through_factory(tmp_path, monkeypatch):
    from nemo.collections.asr.data import ssl_dataset

    sample_rate = 16000
    lengths = [16000, 24000]
    speech_entries = []
    for i, length in enumerate(lengths):
        path = tmp_path / f"speech-{i}.wav"
        sf.write(path, np.full(length, 0.125, dtype=np.float32), sample_rate)
        speech_entries.append({"audio_filepath": str(path), "duration": length / sample_rate})
    speech_manifest = tmp_path / "speech.jsonl"
    speech_manifest.write_text(''.join(json.dumps(entry) + '\n' for entry in speech_entries))

    noise_path = tmp_path / "noise.wav"
    noise = np.concatenate([np.zeros(32000, dtype=np.float32), np.full(32000, 0.25, dtype=np.float32)])
    sf.write(noise_path, noise, sample_rate)
    noise_manifest = tmp_path / "noise.jsonl"
    noise_manifest.write_text(json.dumps({"audio_filepath": str(noise_path), "duration": 4.0}) + '\n')

    # Each item first reads silence, then a crop containing the configured noise.
    offsets = iter([0.0, 1.5, 0.0, 1.5])
    monkeypatch.setattr(ssl_dataset.np.random, "uniform", lambda low, high: next(offsets))
    reader = ssl_dataset.AudioSegment.from_file
    noise_reads = []

    def track_noise_reads(audio_file, *args, **kwargs):
        if str(audio_file) == str(noise_path):
            noise_reads.append((kwargs['offset'], kwargs['duration']))
        return reader(audio_file, *args, **kwargs)

    monkeypatch.setattr(ssl_dataset.AudioSegment, "from_file", track_noise_reads)
    cfg = OmegaConf.create(
        {
            "manifest_filepath": str(speech_manifest),
            "noise_manifest": str(noise_manifest),
            "sample_rate": sample_rate,
            "shuffle": False,
        }
    )
    dataset = ssl_dataset.get_audio_noise_dataset_from_config(cfg, global_rank=0, world_size=1)
    batch = dataset.collate_fn([dataset[0], dataset[1]])

    expected_noise = torch.zeros(2, max(lengths))
    expected_audio = torch.zeros_like(expected_noise)
    for i, length in enumerate(lengths):
        expected_noise[i, 8000:length] = 0.25
        expected_audio[i, :length] = 0.125
    torch.testing.assert_close(batch.noise, expected_noise, rtol=0, atol=0)
    torch.testing.assert_close(batch.audio, expected_audio, rtol=0, atol=0)
    torch.testing.assert_close(batch.noisy_audio, expected_audio + expected_noise, rtol=0, atol=0)
    assert noise_reads == [(0.0, 1.0), (1.5, 1.0), (0.0, 1.5), (1.5, 1.5)]
    for valid_lengths in (batch.audio_len, batch.noise_len, batch.noisy_audio_len):
        assert valid_lengths.tolist() == lengths
    for waveform in (batch.audio, batch.noise, batch.noisy_audio):
        assert waveform[0, lengths[0] :].count_nonzero() == 0
