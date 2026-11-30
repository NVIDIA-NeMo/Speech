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
    dataset = LhotseAudioNoiseDataset(OmegaConf.create({"sample_rate": 16000}))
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
