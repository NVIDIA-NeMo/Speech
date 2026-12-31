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
from importlib import import_module
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from nemo.collections.asr.parts.utils.transcribe_utils import write_transcription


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


@pytest.fixture
def evaluation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "examples/asr"))
    with torch.no_grad():
        yield import_module("speech_to_text_eval")


@pytest.mark.parametrize("previous", [None, "old"])
def test_per_sample_scores_keep_current_transcription(evaluation, tmp_path, monkeypatch, previous):
    source, output = tmp_path / "input.jsonl", tmp_path / "predictions.jsonl"
    row = {"text": "hello"}
    if previous is not None:
        row["pred_text"] = previous
    source.write_text(json.dumps(row))
    output.write_text(json.dumps({**row, "pred_text": "hello", "duration": 1.5}))
    monkeypatch.setattr(evaluation.transcribe_speech, "main", lambda cfg: cfg)
    cfg = evaluation.EvaluationConfig(
        dataset_manifest=str(source), output_filename=str(output), scores_per_sample=True
    )

    assert evaluation.main(cfg).metric_value == 0.0
    expected = {"text": "hello", "pred_text": "hello", "duration": 1.5, "wer": 0.0, "cer": 0.0}
    assert json.loads(output.read_text()) == expected
    assert json.loads(source.read_text()) == row


def test_per_sample_scores_use_processed_text(evaluation, tmp_path, monkeypatch):
    source, output = tmp_path / "input.jsonl", tmp_path / "predictions.jsonl"
    row = {"text": "Hello, World.", "pred_text": "hello world"}
    source.write_text(json.dumps(row))
    output.write_text(json.dumps(row))
    monkeypatch.setattr(evaluation.transcribe_speech, "main", lambda cfg: cfg)
    cfg = evaluation.EvaluationConfig(
        dataset_manifest=str(source), output_filename=str(output), scores_per_sample=True
    )
    cfg.text_processing.do_lowercase = True
    cfg.text_processing.rm_punctuation = True

    assert evaluation.main(cfg).metric_value == 0.0
    assert json.loads(output.read_text()) == {**row, "wer": 0.0, "cer": 0.0}


def test_score_only_requires_prediction(evaluation, tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text('{"text": "hello"}')
    cfg = evaluation.EvaluationConfig(dataset_manifest=str(path), only_score_manifest=True, scores_per_sample=True)
    with pytest.raises(ValueError, match="pred_text"):
        evaluation.main(cfg)


@pytest.mark.parametrize("lowercase, expected", [(False, 100.0), (True, 0.0)])
def test_score_only_preserves_predictions(evaluation, tmp_path, lowercase, expected):
    path = tmp_path / "samples.jsonl"
    row = {"text": "YES", "pred_text": "yes"}
    path.write_text(json.dumps(row))
    cfg = evaluation.EvaluationConfig(dataset_manifest=str(path), only_score_manifest=True, scores_per_sample=True)
    cfg.text_processing.do_lowercase = lowercase
    assert evaluation.main(cfg).metric_value == expected / 100
    assert json.loads(path.read_text()) == {**row, "wer": expected, "cer": expected}
