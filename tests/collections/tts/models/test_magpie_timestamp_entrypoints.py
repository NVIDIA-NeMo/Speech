# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest
from examples.tts import discover_magpie_timestamp_heads, easy_magpietts_composed_timestamps
from omegaconf import OmegaConf

from nemo.collections.tts.parts.utils import magpie_timestamp_checkpoint

CHECKPOINT_ARGS = ["--checkpoint", "input.nemo", "--output", "output.nemo"]


@pytest.mark.unit
def test_discovery_accepts_head_selection_without_a_subcommand():
    args, overrides = discover_magpie_timestamp_heads.parse_args(
        [*CHECKPOINT_ARGS, "--text-heads", "5:0,5:5", "--audio-head-count", "1", "model.train_ds.batch_size=4"]
    )
    assert args.text_heads == [(5, 0), (5, 5)]
    assert args.audio_head_count == 1
    assert overrides.model.train_ds.batch_size == 4


@pytest.mark.unit
def test_training_accepts_teacher_without_a_subcommand():
    args, overrides = easy_magpietts_composed_timestamps.parse_args(
        [*CHECKPOINT_ARGS, "--teacher", "/teacher", "--save-every", "10", "trainer.max_steps=20"]
    )
    assert args.teacher == Path("/teacher")
    assert args.save_every == 10
    assert overrides.trainer.max_steps == 20


@pytest.mark.unit
@pytest.mark.parametrize(
    "selection", [["--audio-head-count", "2"], ["model.composed_timestamps.alignment_heads=null"]]
)
def test_training_rejects_head_selection_overrides(selection):
    with pytest.raises(SystemExit) as error:
        easy_magpietts_composed_timestamps.parse_args([*CHECKPOINT_ARGS, *selection])
    assert error.value.code == 2


@pytest.mark.unit
def test_discovery_checks_both_head_lists_before_publishing(tmp_path):
    output = tmp_path / "selected.nemo"
    callback = discover_magpie_timestamp_heads.SaveDiscoveredHeads(output, None, 1)
    model = SimpleNamespace(alignment_heads={"text_phoneme": [(5, 5)]})
    with pytest.raises(RuntimeError, match="Discovery did not select phoneme_audio"):
        callback.on_predict_end(None, model)
    assert not output.exists()


@pytest.mark.unit
def test_fitting_with_zero_updates_fails_without_saving(tmp_path):
    output = tmp_path / "trained.nemo"
    callback = easy_magpietts_composed_timestamps.SaveTimestampCheckpoint(output, 1000)
    trainer = SimpleNamespace(global_step=0)
    callback.on_train_end(trainer, None)
    with pytest.raises(RuntimeError, match="without a supervised optimizer update"):
        callback.on_fit_end(trainer, None)
    assert not output.exists()


@pytest.mark.unit
def test_explicit_validation_manifest_set_replaces_checkpoint_entries(monkeypatch):
    cfg = OmegaConf.create(
        {
            "phoneme_tokenizer": {"tokenizer_path": "phones.json"},
            "validation_ds": {"dataset": {"dataset_meta": {"absent": {"manifest_path": "/absent.jsonl"}}}},
        }
    )
    monkeypatch.setattr(magpie_timestamp_checkpoint.NemotronTTSModel, "restore_from", lambda *args, **kwargs: cfg)
    overrides = OmegaConf.from_dotlist(["validation_ds.dataset.dataset_meta={heldout:{manifest_path:/heldout.jsonl}}"])
    actual = magpie_timestamp_checkpoint.load_checkpoint_config(Path("base.nemo"), overrides)
    assert list(actual.validation_ds.dataset.dataset_meta) == ["heldout"]
    assert actual.validation_ds.defer_setup
