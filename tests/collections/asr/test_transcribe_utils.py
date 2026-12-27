# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis
from nemo.collections.asr.parts.utils.transcribe_utils import (
    read_and_maybe_sort_manifest,
    restore_transcription_order,
    write_transcription,
)


def test_write_transcription_preserves_unicode_for_audio_dir(tmp_path):
    output = tmp_path / "transcriptions.json"
    cfg = OmegaConf.create(
        {
            "append_pred": False,
            "output_filename": str(output),
            "audio_dir": str(tmp_path),
        }
    )

    write_transcription(
        transcriptions=["Grüße François"],
        cfg=cfg,
        model_name="test-model",
        filepaths=["sample.wav"],
    )

    raw = output.read_text(encoding="utf-8")
    assert "Grüße François" in raw
    assert "\\u" not in raw
    assert json.loads(raw)["pred_text"] == "Grüße François"


def test_write_transcription_preserves_unicode_for_manifest(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"audio_filepath": "sample.wav", "text": "référence"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "transcriptions.json"
    cfg = OmegaConf.create(
        {
            "append_pred": False,
            "output_filename": str(output),
            "audio_dir": None,
            "dataset_manifest": str(manifest),
        }
    )

    write_transcription(
        transcriptions=["Grüße François"],
        cfg=cfg,
        model_name="test-model",
    )

    raw = output.read_text(encoding="utf-8")
    assert "Grüße François" in raw
    assert "référence" in raw
    assert "\\u" not in raw
    record = json.loads(raw)
    assert record["pred_text"] == "Grüße François"
    assert record["text"] == "référence"


@pytest.mark.parametrize("size", [3, 12])
@pytest.mark.parametrize("nbest", [False, True])
@pytest.mark.parametrize("blank", [False, True])
def test_manifest_order_preserves_hypotheses(tmp_path: Path, size: int, nbest: bool, blank: bool) -> None:
    manifest = tmp_path / "input.json"
    output = tmp_path / "output.json"
    rows = [{"audio_filepath": f"{i}.wav", "duration": (i + 1) % 3 + 1} for i in range(size)]
    separator = "\n\n \t\n" if blank else "\n"
    manifest.write_text(separator.join(map(json.dumps, rows)))
    cfg = OmegaConf.create(
        {
            "append_pred": False,
            "audio_dir": None,
            "dataset_manifest": str(manifest),
            "output_filename": str(output),
            "decoding": {"beam": {"return_best_hypothesis": not nbest}},
        }
    )
    predictions = []
    for row in read_and_maybe_sort_manifest(str(manifest), try_sort=True):
        name = row["audio_filepath"]
        beams = [Hypothesis(score=-rank, y_sequence=[], text=f"{name}:{rank}") for rank in range(3)]
        predictions.append(beams if nbest else beams[0])

    restored = restore_transcription_order(str(manifest), predictions)
    write_transcription(restored, cfg, "test-model")

    records = [json.loads(line) for line in output.read_text().splitlines()]
    for row, record in zip(rows, records, strict=True):
        name = row["audio_filepath"]
        assert record["audio_filepath"] == name
        assert record["pred_text"] == f"{name}:0"
        if nbest:
            assert record["beams"] == [[f"{name}:{rank}", -rank] for rank in range(3)]


def test_restore_transcription_order_preserves_best_and_all(tmp_path: Path) -> None:
    manifest = tmp_path / "input.json"
    manifest.write_text('{"duration": 1}\n{"duration": 2}\n')
    predictions = (["long", "short"], [["long", "other"], ["short"]])
    assert restore_transcription_order(str(manifest), predictions) == (
        ["short", "long"],
        [["short"], ["long", "other"]],
    )


@pytest.mark.parametrize("predictions", [[], ["one", "two"]])
def test_restore_transcription_order_rejects_count_mismatch(tmp_path: Path, predictions: list[str]) -> None:
    manifest = tmp_path / "input.json"
    manifest.write_text('{"duration": 1}\n')
    with pytest.raises(ValueError):
        restore_transcription_order(str(manifest), predictions)
