# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import pickle
import tarfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from lhotse import CutSet, Recording
from lhotse.audio import AudioLoadingError, DurationMismatchError
from omegaconf import OmegaConf

from nemo.collections.common.data.lhotse import get_lhotse_dataloader_from_config
from nemo.collections.common.data.lhotse.cutset import read_cutset_from_config
from nemo.collections.common.data.lhotse.ending_silence import EndingSilenceFilter, frame_energy


def speech(duration=1.0, sr=16000):
    t = np.arange(round(duration * sr)) / sr
    return 0.2 * np.sin(2 * np.pi * 220 * t)


class IdentityDataset(torch.utils.data.Dataset):
    def __getitem__(self, cuts):
        return cuts


def write_source(tmp_path, name, source_type="lhotse"):
    path = tmp_path / name
    path.mkdir()
    cuts = []
    for label, quiet in [("keep", 0.15), ("drop", 0.0)]:
        audio_path = path / f"{name}-{label}.wav"
        sf.write(audio_path, np.r_[speech(), np.zeros(round(quiet * 16000))], 16000)
        cuts.append(Recording.from_file(audio_path, recording_id=f"{name}-{label}").to_cut())
    cuts = CutSet.from_cuts(cuts)
    if source_type in ("nemo", "nemo_tarred"):
        manifest = path / "manifest_0.json"
        manifest.write_text(
            "".join(
                json.dumps(
                    dict(
                        audio_filepath=f"{cut.id}.wav",
                        duration=cut.duration,
                        shard_id=0,
                        sampling_rate=16000,
                        text="Example.",
                    )
                )
                + "\n"
                for cut in cuts
            )
        )
        config = {"type": source_type, "manifest_filepath": str(manifest)}
        if source_type == "nemo_tarred":
            tar_path = path / "audio_0.tar"
            with tarfile.open(tar_path, "w") as archive:
                for cut in cuts:
                    archive.add(path / f"{cut.id}.wav", arcname=f"{cut.id}.wav")
            config["tarred_audio_filepaths"] = str(tar_path)
        return config
    if source_type == "lhotse_shar":
        shar_path = path / "shar"
        shar_path.mkdir()
        cuts.to_shar(shar_path, fields={"recording": "wav"})
        return {"type": source_type, "shar_path": str(shar_path)}
    manifest = path / "cuts.jsonl.gz"
    cuts.to_file(manifest)
    return {"type": source_type, "cuts_path": str(manifest)}


@pytest.mark.parametrize("sr", [8000, 16000, 22050, 24000, 44100, 48000])
@pytest.mark.parametrize("quiet,expected", [(0, False), (0.05, True), (0.08, True), (0.1, True), (1.5, True)])
def test_speech_to_silence(sr, quiet, expected):
    result = EndingSilenceFilter().analyze(np.r_[speech(sr=sr), np.zeros(int(np.ceil(sr * quiet)))], sr)
    assert result.keep == expected
    assert result.trailing_silence <= quiet + 1 / sr
    # The DC blocker and RMS envelope settle after the abrupt synthetic boundary.
    assert result.trailing_silence >= max(0, quiet - 0.03)


def test_gain_scaling_preserves_decision_and_scales_energy_references():
    rng = np.random.default_rng(42)
    audio = np.r_[speech(), np.zeros(4800), speech(), np.zeros(1600)]
    audio += rng.normal(0, 0.00015, audio.shape)
    results = [EndingSilenceFilter().analyze(audio * gain, 16000) for gain in [0.01, 0.1, 1, 2]]
    assert all(r.keep for r in results)
    for gain, result in zip([0.01, 0.1, 1, 2], results):
        assert result.speech_db == pytest.approx(results[2].speech_db + 20 * np.log10(gain))
        assert result.background_db == pytest.approx(results[2].background_db + 20 * np.log10(gain), abs=0.01)
    assert results[2].background_db < results[2].speech_db - 40


@pytest.mark.parametrize("audio", [np.zeros(16000), np.array([]), np.full(16000, np.nan), np.full(16000, np.inf)])
def test_no_speech_or_invalid_audio(audio):
    assert not EndingSilenceFilter().analyze(audio, 16000).keep


def test_only_leading_silence_and_short_internal_pause_do_not_pass():
    for audio in [np.r_[np.zeros(3200), speech()], np.r_[speech(), np.zeros(3200), speech(0.2)]]:
        assert not EndingSilenceFilter().analyze(audio, 16000).keep


def test_global_speech_required_and_single_impulse_rejected():
    audio = np.r_[speech(0.02), np.zeros(2400)]
    result = EndingSilenceFilter().analyze(audio, 16000)
    assert not result.keep
    assert result.reason in ("no_speech", "too_short")
    audio = np.r_[speech(0.3), np.full(16000, 0.02), np.zeros(2400)]
    assert EndingSilenceFilter().analyze(audio, 16000).keep


def test_quiet_phoneme_tail_and_speech_restart():
    audio = np.r_[speech(), speech(0.2) * 0.1]
    assert not EndingSilenceFilter().analyze(audio, 16000).keep
    audio = np.r_[speech(), np.zeros(8000), speech(0.03)]
    assert not EndingSilenceFilter().analyze(audio, 16000).keep


def test_stereo_channels_do_not_cancel_or_hide_active_ending():
    audio = np.r_[speech(), np.zeros(2400)]
    predicate = EndingSilenceFilter()
    assert predicate.analyze(np.stack([audio, -audio]), 16000).keep
    assert not predicate.analyze(np.stack([audio, speech(len(audio) / 16000)]), 16000).keep


def test_final_samples_are_measured_without_zero_padding():
    audio = np.r_[speech(), np.zeros(3200), speech(0.005)]
    ends, energy = frame_energy(audio, 16000)
    assert ends[-1] == len(audio) / 16000
    assert not EndingSilenceFilter().analyze(audio, 16000).keep
    assert not EndingSilenceFilter().analyze(speech(0.005), 16000).keep
    assert len(ends) == len(energy)


@pytest.mark.parametrize(
    "options",
    [
        {"min_silence_duration": 0},
        {"min_speech_duration": -0.1},
        {"background_lookback": float("inf")},
        {"min_speech_drop_db": float("nan")},
        {"min_silence_duration": True},
        {"endpoint_noise_margin_db": -1},
        {"short_silence_duration": 0.1},
        {"background_lookback": 0.01},
        {"frame_length": 0.1},
        {"deep_quiet_drop_db": 10},
        {"quiet_level_db": 1},
        {"quiet_level_db": float("nan")},
        {"recording_field": ""},
    ],
)
def test_config_validation(options):
    with pytest.raises(ValueError, match="ending_silence_filter"):
        EndingSilenceFilter(**options)


def test_passthrough_pickle_and_failure_policy(tmp_path):
    predicate = pickle.loads(pickle.dumps(EndingSilenceFilter()))
    assert predicate("text-only example")
    source = write_source(tmp_path, "audio")
    cut = next(iter(CutSet.from_file(source["cuts_path"])))
    cut.recording.sources[0].source = str(tmp_path / "missing.wav")
    assert not predicate(cut)
    with pytest.raises(AudioLoadingError):
        replace(predicate, fault_tolerant_audio_loading=False)(cut)


@pytest.mark.parametrize("source_type", ["lhotse", "lhotse_shar", "nemo", "nemo_tarred"])
@pytest.mark.parametrize("scope", ["global", "leaf", "group", "external_yaml", "disabled"])
def test_dataset_scope_and_inheritance(tmp_path, source_type, scope):
    filtered = write_source(tmp_path, "filtered", source_type)
    unfiltered = write_source(tmp_path, "unfiltered", source_type)
    unfiltered["ending_silence_filter"] = None
    config = {"input_cfg": [filtered, unfiltered], "force_finite": True, "shard_seed": 0}
    if scope in ("global", "disabled"):
        config["ending_silence_filter"] = {} if scope == "global" else None
    elif scope == "leaf":
        filtered["ending_silence_filter"] = {}
    else:
        nested = [filtered]
        if scope == "external_yaml":
            path = tmp_path / "sources.yaml"
            OmegaConf.save(OmegaConf.create(nested), path)
            nested = str(path)
        config["input_cfg"][0] = {"type": "group", "input_cfg": nested, "ending_silence_filter": {}}
    cuts, _ = read_cutset_from_config(config)
    expected = ["filtered-keep", "unfiltered-drop", "unfiltered-keep"]
    if scope == "disabled":
        expected.append("filtered-drop")
    assert sorted(Path(c.id).name.removesuffix(".wav") for c in cuts) == sorted(expected)


@pytest.mark.parametrize("scope", ["source", "group"])
def test_external_shar_yaml_filters_the_configured_target_audio(tmp_path, scope):
    primary_path = tmp_path / "primary.wav"
    sf.write(primary_path, speech(duration=1.2, sr=24000), 24000)
    primary = Recording.from_file(primary_path)
    cuts = []
    for label, signal in [("keep", np.r_[speech(), np.zeros(3200)]), ("drop", speech(duration=1.2))]:
        target_path = tmp_path / f"{label}.wav"
        sf.write(target_path, signal, 16000)
        cut = primary.to_cut().with_id(label)
        cuts.append(cut.with_custom("target_audio", Recording.from_file(target_path)))
    shar_path = tmp_path / "shar"
    shar_path.mkdir()
    CutSet.from_cuts(cuts).to_shar(shar_path, fields={"target_audio": "flac"})
    primary_path.unlink()

    enabled_source = {"type": "lhotse_shar", "shar_path": str(shar_path)}
    if scope == "group":
        source_yaml = tmp_path / "target.yaml"
        OmegaConf.save(OmegaConf.create([enabled_source]), source_yaml)
        enabled_source = {"type": "group", "input_cfg": str(source_yaml)}
    enabled_source["ending_silence_filter"] = {"recording_field": "target_audio"}
    mix_yaml = tmp_path / "mix.yaml"
    OmegaConf.save(OmegaConf.create([enabled_source, write_source(tmp_path, "unfiltered", "lhotse_shar")]), mix_yaml)
    config = dict(
        input_cfg=str(mix_yaml),
        batch_size=4,
        force_finite=True,
        seed=0,
        shard_seed=0,
    )
    loader = get_lhotse_dataloader_from_config(
        config=OmegaConf.create(config), global_rank=0, world_size=1, dataset=IdentityDataset()
    )
    assert sorted(cut.id for batch in loader for cut in batch) == ["keep", "unfiltered-drop", "unfiltered-keep"]


def test_missing_custom_recording_fails_with_a_config_error(tmp_path):
    source = write_source(tmp_path, "source")
    cut = next(iter(CutSet.from_file(source["cuts_path"])))
    with pytest.raises(ValueError, match="recording_field='target_audio'.*Recording"):
        EndingSilenceFilter(recording_field="target_audio")(cut)


@pytest.mark.parametrize("multi_config", [False, True])
@pytest.mark.parametrize("source_type", ["lhotse", "lhotse_shar", "nemo", "nemo_tarred"])
def test_global_loader_filters_before_padding_and_augmentation(tmp_path, multi_config, source_type):
    source = write_source(tmp_path, "source", source_type)
    config = dict(
        **{k: v for k, v in source.items() if k != "type"},
        ending_silence_filter={},
        batch_size=2,
        force_finite=True,
        seed=0,
        shard_seed=0,
        pad_min_duration=2.0,
        perturb_speed=True,
        sample_rate=24000,
    )
    if multi_config:
        config = {
            "multi_config": True,
            "seed": 0,
            "shard_seed": 0,
            "shuffle": False,
            "force_finite": True,
            "tts_data": config,
        }
    loader = get_lhotse_dataloader_from_config(
        config=OmegaConf.create(config), global_rank=0, world_size=1, dataset=IdentityDataset()
    )
    cuts = [cut for batch in loader for cut in batch]
    assert len(cuts) == 3
    assert all("source-keep" in c.id for c in cuts)


def test_metadata_only_does_not_read_audio(tmp_path):
    source = write_source(tmp_path, "source", "lhotse_shar")
    cuts, _ = read_cutset_from_config(
        dict(source, ending_silence_filter={}, force_finite=True, metadata_only=True, shard_seed=0)
    )
    assert len(list(cuts)) == 2


def test_filter_uses_cut_boundaries(tmp_path):
    source = write_source(tmp_path, "source")
    cut = next(c for c in CutSet.from_file(source["cuts_path"]) if c.id == "source-keep")
    predicate = EndingSilenceFilter()
    assert predicate(cut)
    assert not predicate(cut.truncate(offset=0.1, duration=0.5))


@pytest.mark.parametrize("config", [False, True, 0, "enabled", ["min_silence_duration"]])
def test_invalid_config_mapping(config):
    with pytest.raises(ValueError, match="ending_silence_filter"):
        EndingSilenceFilter.from_config(config)


def test_duration_mismatch_respects_failure_policy(tmp_path, monkeypatch):
    source = write_source(tmp_path, "source")
    cut = next(iter(CutSet.from_file(source["cuts_path"])))

    def fail_loading(self):
        raise DurationMismatchError("Recording duration differs from the payload")

    monkeypatch.setattr(type(cut), "load_audio", fail_loading)
    assert not EndingSilenceFilter()(cut)
    with pytest.raises(DurationMismatchError):
        EndingSilenceFilter(fault_tolerant_audio_loading=False)(cut)


def test_cached_waveform_features_include_endpoint_checks():
    audio = np.r_[speech(), np.zeros(2400)]
    predicate = EndingSilenceFilter()
    features = predicate.extract_features(audio, 16000)
    assert predicate.analyze_features(features) == predicate.analyze(audio, 16000)
    with pytest.raises(ValueError, match="frame_length"):
        replace(predicate, frame_length=0.01).analyze_features(features)


def test_recent_speech_lookback_from_older_config_is_ignored():
    audio = np.r_[speech(0.3), np.zeros(16000 * 10)]
    assert EndingSilenceFilter.from_config({"speech_lookback": 0.01}).analyze(audio, 16000).keep


def test_removed_endpoint_options_are_ignored_by_config_loader():
    assert (
        EndingSilenceFilter.from_config(
            {
                "periodicity_threshold": 0.65,
                "max_transient_duration": 0.01,
                "background_margin_db": 40,
                "max_speech_drop_db": 40,
            }
        )
        == EndingSilenceFilter()
    )
