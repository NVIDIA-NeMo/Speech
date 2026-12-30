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

"""
Tests for MagpieTTS inference.
"""

import csv
import json
import os

import numpy as np
import pytest
import soundfile as sf
import torch
from examples.tts.magpietts_inference import main as magpietts_inference_main
from examples.tts.magpietts_inference import run_inference_and_evaluation
from omegaconf import OmegaConf

from nemo.collections.asr.metrics.wer import word_error_rate_detail
from nemo.collections.tts.metrics.eou_classifier import AlignmentFeatures, EoUClassification, EoUType
from nemo.collections.tts.modules.magpietts_inference.evaluate_generated_audio import (
    FILEWISE_METRICS_TO_SAVE,
    _get_record_texts,
    _warn_if_stripped_spans_were_spoken,
    build_metric_reference_texts,
    compute_global_metrics,
    evaluate_dir,
    find_generated_audio_files,
    load_evalset_config,
    strip_text_annotations_from_text,
)
from nemo.collections.tts.modules.magpietts_inference.evaluation import (
    EvaluationConfig,
    evaluate_generated_audio_dir,
    resolve_evaluation_config_for_dataset,
)
from nemo.collections.tts.modules.magpietts_inference.utils import (
    EXPERIMENT_METRICS_CSV_HEADER,
    ModelLoadConfig,
    _group_multiturn_filewise_metrics_by_sample,
    _write_grouped_multiturn_filewise_metrics_csv,
    append_metrics_to_csv,
    load_magpie_model,
    update_checkpoint_state_dict,
    update_config_for_inference,
    write_csv_header_if_needed,
)
from nemo.collections.tts.parts.utils.tts_dataset_utils import DefaultTextProcessor
from nemo.utils import logging as nemo_logging

EVALUATE_MODULE = "nemo.collections.tts.modules.magpietts_inference.evaluate_generated_audio"
EXAMPLE_MODULE = "examples.tts.magpietts_inference"
UTILS_MODULE = "nemo.collections.tts.modules.magpietts_inference.utils"


# Evaluation manifests of emphasis benchmarks mark emphasized *spoken* words with square brackets.
EMPHASIS_TEXT = (
    "[You] want to go to the beach, again? I [want] to ski this winter. How about a [compromise?] "
    "What about traveling to the Alps in Europe next [april]? We can find a ski resort on a [lake]."
)
EMPHASIS_REFERENCE = (
    "you want to go to the beach again i want to ski this winter how about a compromise "
    "what about traveling to the alps in europe next april we can find a ski resort on a lake"
)


@pytest.mark.unit
@pytest.mark.gpu
class TestMagpieTTSInferenceCLI:
    """Tests for MagpieTTS inference command-line interface options."""

    @pytest.mark.parametrize(
        "disable_flag,metric_key,enabled_metric_key",
        [
            ("--disable_fcd", "frechet_codec_distance", "utmosv2_avg"),
            ("--disable_utmosv2", "utmosv2_avg", "frechet_codec_distance"),
            ("--disable_alternate_sv", "ssim_pred_context_avg_alternate", "ssim_pred_context_avg"),
        ],
        ids=["disable_fcd", "disable_utmosv2", "disable_alternate_sv"],
    )
    def test_disable_metric_produces_nan(self, tmp_path, monkeypatch, disable_flag, metric_key, enabled_metric_key):
        """
        Test that disabling a metric via CLI flag:
        1. Does not cause the script to crash
        2. Produces NaN for the corresponding metric while keeping other metrics finite
        """
        datasets_json_path, records = _write_synthetic_cli_evalset(tmp_path)
        out_dir = tmp_path / "out"
        expected_model_config = ModelLoadConfig(
            codecmodel_path=str(tmp_path / "codec.nemo"),
            hparams_file=str(tmp_path / "hparams.yaml"),
            checkpoint_file=str(tmp_path / "model.ckpt"),
            legacy_codebooks=True,
            legacy_text_conditioning=True,
        )
        load_requests, runner_calls, utmosv2_calls, fcd_calls = _patch_cli_heavy_backends(
            monkeypatch, records, expected_model_config
        )

        args = [
            "--codecmodel_path", expected_model_config.codecmodel_path,
            "--datasets_json_path", str(datasets_json_path),
            "--datasets", "an4_val_tiny_ci",
            "--out_dir", str(out_dir),
            "--batch_size", "4",
            "--num_repeats", "1",
            "--temperature", "0.6",
            "--hparams_files", expected_model_config.hparams_file,
            "--checkpoint_files", expected_model_config.checkpoint_file,
            "--legacy_codebooks",
            "--legacy_text_conditioning",
            "--apply_attention_prior",
            "--run_evaluation",
            disable_flag,
        ]  # fmt: skip

        magpietts_inference_main(args)
        assert load_requests == [expected_model_config]

        # Look for the metrics file
        metrics_file = out_dir / "all_experiment_metrics_with_ci.csv"
        assert metrics_file.exists(), f"Metrics file not found at {metrics_file}"

        with metrics_file.open() as f:
            rows = list(csv.DictReader(f))

        assert len(rows) > 0, "No data rows found in metrics CSV"
        metrics = rows[0]

        metric_value = metrics.get(metric_key)
        assert metric_value is not None, f"{metric_key} key not found in metrics"
        assert "nan" in metric_value.lower(), f"{metric_key} should be NaN but got: {metric_value}"

        enabled_value = metrics.get(enabled_metric_key)
        assert enabled_value is not None and "nan" not in enabled_value.lower()

        if disable_flag == "--disable_fcd":
            assert runner_calls == [False]
            assert fcd_calls == []
            assert len(utmosv2_calls) == 1
        elif disable_flag == "--disable_utmosv2":
            assert runner_calls == [True]
            assert utmosv2_calls == []
            assert len(fcd_calls) == 1
        else:
            assert runner_calls == [True]
            assert len(utmosv2_calls) == 1
            assert len(fcd_calls) == 1


@pytest.mark.unit
def test_evaluation_uses_normalized_text_for_metrics():
    record = {
        "text": "July 15th",
        "normalized_text": "july fifteenth",
        "original_text": "legacy original text",
    }

    tts_text_input, dataloader_normalized_text, metric_reference_text = _get_record_texts(record)

    assert tts_text_input == "July 15th"
    assert dataloader_normalized_text == "july fifteenth"
    assert metric_reference_text == "july fifteenth"
    assert "tts_text_input" in FILEWISE_METRICS_TO_SAVE
    assert "dataloader_normalized_text" in FILEWISE_METRICS_TO_SAVE
    assert "strip_text_annotations_for_metrics" in FILEWISE_METRICS_TO_SAVE  # the effective per-row setting
    # Legacy phonemized manifests keep the orthography in original_text; a JSON null counts as absent.
    assert _get_record_texts({"text": "dʒʊˈlaɪ", "original_text": "July"})[2] == "July"
    assert _get_record_texts({"text": "July 15th", "original_text": None})[2] == "July 15th"


@pytest.mark.unit
def test_grouped_multiturn_exports_input_and_normalized_text(tmp_path):
    grouped_rows = _group_multiturn_filewise_metrics_by_sample(
        [
            {
                "source_sample_idx": 0,
                "turn_id": 0,
                "tts_text_input": "July 15th",
                "dataloader_normalized_text": "july fifteenth",
                "gt_text": "july fifteenth",
                "pred_text": "july fifteenth",
                "strip_text_annotations_for_metrics": True,
            }
        ]
    )

    assert grouped_rows[0]["tts_text_input"] == ["July 15th"]
    assert grouped_rows[0]["dataloader_normalized_text"] == ["july fifteenth"]
    assert grouped_rows[0]["strip_text_annotations_for_metrics"] is True

    csv_path = tmp_path / "metrics.csv"
    _write_grouped_multiturn_filewise_metrics_csv(str(csv_path), grouped_rows)
    with csv_path.open(encoding="utf-8") as csv_file:
        csv_row = next(csv.DictReader(csv_file))

    assert json.loads(csv_row["tts_text_input"]) == ["July 15th"]
    assert json.loads(csv_row["dataloader_normalized_text"]) == ["july fifteenth"]
    assert csv_row["strip_text_annotations_for_metrics"] == "True"


@pytest.mark.unit
def test_strip_text_annotations_pins_bracket_semantics():
    # Non-verbal tags and control markers are removed; a '[span]' is deleted together with its content.
    assert strip_text_annotations_from_text("Hello [breath] there -- friend... <laugh> {sigh}") == "Hello there friend"
    # '*word*' emphasis keeps the word. What the same deletion does to a '[word]' emphasis reference is pinned by
    # test_build_metric_reference_texts_bracket_emphasis; that is why the evalset key must stay off for such sets.
    assert strip_text_annotations_from_text("I *want* to ski") == "I want to ski"


@pytest.mark.unit
def test_build_metric_reference_texts_bracket_emphasis():
    processor = DefaultTextProcessor()
    records = [{"text": EMPHASIS_TEXT, "normalized_text": EMPHASIS_TEXT}]
    # A perfect rendition of the text, as ASR transcribes it (no brackets).
    hypothesis = processor.process_text_for_wer(EMPHASIS_TEXT.replace("[", "").replace("]", ""))

    # Default path: brackets are dropped as punctuation and every emphasized word is kept.
    record_texts, kept, spans = build_metric_reference_texts(
        records, processor, strip_text_annotations_for_metrics=False
    )
    assert record_texts == [(EMPHASIS_TEXT, EMPHASIS_TEXT)]
    assert kept == [EMPHASIS_REFERENCE] and spans == [[]]

    # Stripping deletes each whole [span]: the words are gone from the reference and reported as removed spans, and
    # the perfect hypothesis is charged an insertion for every emphasized word.
    _, stripped, spans = build_metric_reference_texts(records, processor, strip_text_annotations_for_metrics=True)
    assert stripped == [
        "want to go to the beach again i to ski this winter how about a "
        "what about traveling to the alps in europe next we can find a ski resort on a"
    ]
    assert spans == [["you", "want", "compromise", "april", "lake"]]
    wer, _, insertions, deletions, substitutions = word_error_rate_detail([hypothesis], stripped, use_cer=False)
    assert wer > 0.0 and insertions > 0.0 and deletions == 0.0 and substitutions == 0.0


@pytest.mark.unit
def test_warns_when_stripped_bracket_spans_were_spoken(monkeypatch):
    warnings_seen = []
    monkeypatch.setattr(nemo_logging, "warning", lambda msg, *args, **kwargs: warnings_seen.append(msg))

    # Only spans that occur as complete words in their own record's hypothesis are counted: two of four here.
    _warn_if_stripped_spans_were_spoken(
        [["you", "compromise"], ["breath"], ["laugh"]], ["you want a compromise", "well okay", "we laughed"]
    )
    assert len(warnings_seen) == 1
    assert "2 square-bracket span(s)" in warnings_seen[0]
    assert "[you]" in warnings_seen[0]
    assert "manifest:" not in warnings_seen[0]

    # Languages written with spaces: the span must appear as complete words, also when the hypothesis is one word.
    warnings_seen.clear()
    _warn_if_stripped_spans_were_spoken([["you"]], ["your car"])
    assert warnings_seen == []
    _warn_if_stripped_spans_were_spoken([["breath"]], ["breath"])
    _warn_if_stripped_spans_were_spoken([["want to"]], ["i want to ski"])
    assert len(warnings_seen) == 2

    # zh and ja have no spaces left after normalization: the span only needs to appear somewhere inside the
    # hypothesis, but only when the caller says so.
    warnings_seen.clear()
    _warn_if_stripped_spans_were_spoken([["你好"]], ["我说你好吗"])
    assert warnings_seen == []
    _warn_if_stripped_spans_were_spoken([["你好"]], ["我说你好吗"], no_space=True)
    assert len(warnings_seen) == 1 and "[你好]" in warnings_seen[0]


@pytest.mark.unit
def test_resolve_evaluation_config_for_dataset_overrides():
    eval_config = EvaluationConfig(language="en", eou_batch_size=7)  # stripping off, as the example script builds it
    meta = {
        "manifest_path": "m.json",
        "audio_dir": "a",
        "language": "de",
        "asr_model": {"name": "some/asr", "type": "whisper"},
        "strip_text_annotations_for_metrics": True,
    }

    resolved = resolve_evaluation_config_for_dataset(eval_config, meta)

    assert resolved.strip_text_annotations_for_metrics is True  # the entry alone enables stripping
    assert resolved.language == "de"
    assert (resolved.asr_model_name, resolved.asr_model_type) == ("some/asr", "whisper")
    assert resolved.eou_batch_size == 7  # fields without an override are inherited
    assert eval_config.language == "en"  # the input is not mutated
    # Absent keys keep the CLI-level values; without the key the dataset is not stripped.
    assert resolve_evaluation_config_for_dataset(eval_config, {"manifest_path": "m.json"}) == eval_config
    # An explicit false, the entry to write for an emphasis set, keeps stripping off as well.
    off = {"manifest_path": "m.json", "strip_text_annotations_for_metrics": False}
    assert resolve_evaluation_config_for_dataset(eval_config, off).strip_text_annotations_for_metrics is False


@pytest.mark.unit
def test_resolve_evaluation_config_for_dataset_rejects_run_level_strip_conflicts():
    # A base config that enables stripping asserts that every dataset strips: entries must say so explicitly, so
    # that a run-level value never silently decides for a dataset (bracket meaning is a property of each dataset).
    strip_all = EvaluationConfig(strip_text_annotations_for_metrics=True)
    agreeing = {"manifest_path": "m.json", "strip_text_annotations_for_metrics": True}
    assert resolve_evaluation_config_for_dataset(strip_all, agreeing).strip_text_annotations_for_metrics is True
    for entry, state in (
        ({"manifest_path": "m.json"}, "does not set it"),
        ({"manifest_path": "m.json", "strip_text_annotations_for_metrics": False}, "sets it to false"),
    ):
        with pytest.raises(ValueError, match=rf"conflict: .* entry for m\.json {state}\."):
            resolve_evaluation_config_for_dataset(strip_all, entry)
    # A hand-built entry without manifest_path is reported without a name.
    with pytest.raises(ValueError, match=r"conflict: .* but the evalset entry does not set it\."):
        resolve_evaluation_config_for_dataset(strip_all, {})
    # Validation runs before the conflict check, so a malformed value is reported as malformed, not as a conflict.
    malformed = {"manifest_path": "m.json", "strip_text_annotations_for_metrics": "false"}
    with pytest.raises(ValueError, match="JSON boolean"):
        resolve_evaluation_config_for_dataset(strip_all, malformed)


def _filewise_row(gt_text, pred_text, cer, wer):
    nan = float("nan")
    return {
        "gt_text": gt_text,
        "pred_text": pred_text,
        "gt_audio_text": None,
        "cer": cer,
        "wer": wer,
        "cer_pred_gt_audio": nan,
        "wer_pred_gt_audio": nan,
        "pred_gt_ssim": 0.5,
        "pred_context_ssim": 0.5,
        "gt_context_ssim": 0.5,
        "pred_gt_ssim_alternate": 0.5,
        "pred_context_ssim_alternate": 0.5,
        "gt_context_ssim_alternate": 0.5,
        "utmosv2": 3.0,
        "total_gen_audio_seconds": 1.0,
    }


@pytest.mark.unit
def test_compute_global_metrics_counts_empty_reference_texts():
    rows = [_filewise_row("you want", "you want", 0.0, 0.0), _filewise_row("", "laugh", 0.2, 0.5)]

    metrics = compute_global_metrics(rows)

    assert metrics["num_empty_reference_texts"] == 1
    assert metrics["cer_filewise_avg"] == pytest.approx(0.1)  # plain mean over all rows, empty reference included
    assert metrics["wer_filewise_avg"] == pytest.approx(0.25)
    assert compute_global_metrics(rows[:1])["num_empty_reference_texts"] == 0


def _write_evalset_config(tmp_path, entry_overrides):
    (tmp_path / "audio").mkdir(exist_ok=True)
    (tmp_path / "m.json").write_text("{}\n")
    entry = {"manifest_path": "m.json", "audio_dir": "audio", **entry_overrides}
    config_path = tmp_path / "evalset.json"
    config_path.write_text(json.dumps({"ds": entry}))
    return config_path


@pytest.mark.unit
def test_evaluate_generated_audio_dir_forwards_the_whole_config(monkeypatch):
    captured = {}

    def fake_evaluate_dir(**kwargs):
        captured.update(kwargs)
        return [_filewise_row("you want", "you want", 0.0, 0.0)]

    def fake_compute_global_metrics(**kwargs):
        captured["global_kwargs"] = kwargs
        return {}

    # Stub below evaluate() so that its real wiring, including the FCD guard, runs.
    monkeypatch.setattr(f"{EVALUATE_MODULE}.evaluate_dir", fake_evaluate_dir)
    monkeypatch.setattr(f"{EVALUATE_MODULE}.compute_global_metrics", fake_compute_global_metrics)
    config = EvaluationConfig(
        sv_model="wavlm",
        asr_model_name="some/asr",
        asr_model_type="whisper",
        language="de",
        with_fcd=False,
        with_prosody_metrics=True,
        asr_batch_size=4,
    )

    evaluate_generated_audio_dir("m.json", "audio", "generated", config)

    assert (captured["manifest_path"], captured["audio_dir"], captured["generated_audio_dir"]) == (
        "m.json",
        "audio",
        "generated",
    )
    assert (captured["language"], captured["sv_model_type"]) == ("de", "wavlm")
    assert (captured["asr_model_name"], captured["asr_model_type"]) == ("some/asr", "whisper")
    assert captured["with_prosody_metrics"] is True and captured["asr_batch_size"] == 4
    # Every field is forwarded, not a hand-picked subset: evaluate()'s own default for eou_model_name is None.
    assert captured["eou_model_name"] == config.eou_model_name
    assert (
        captured["global_kwargs"]["codec_model_path"] is None and captured["global_kwargs"]["gt_audio_paths"] is None
    )

    # FCD needs a codec model; the wrapper does not hide evaluate()'s guard.
    with pytest.raises(ValueError, match="codec_model_path is required"):
        evaluate_generated_audio_dir("m.json", "audio", "generated", EvaluationConfig())


@pytest.mark.unit
@pytest.mark.parametrize(
    "entry_overrides, match",
    [
        ({"strip_text_annotations_for_metrics": "false"}, "JSON boolean"),
        ({"strip_text_annotations_for_metrics": None}, "JSON boolean"),
        ({"language": None}, "'language' must be a non-empty string"),
        ({"language": ""}, "'language' must be a non-empty string"),
        ({"language": " en"}, "'language' must be a non-empty string"),
        ({"asr_model": None}, "'asr_model' must be an object"),
        ({"asr_model": {"name": "some/asr"}}, "'asr_model' must be an object"),
        ({"asr_model": {"name": "some/asr", "type": "hf"}}, "'asr_model' must be an object"),
        ({"asr_model": {"name": " ", "type": "nemo"}}, "'asr_model' must be an object"),
    ],
)
def test_malformed_evalset_overrides_are_rejected(tmp_path, entry_overrides, match):
    # Both entry points reject the same malformed values: the resolver (hand-built meta) and the config loader,
    # which prefixes the dataset name.
    with pytest.raises(ValueError, match=match):
        resolve_evaluation_config_for_dataset(EvaluationConfig(), {"manifest_path": "m.json", **entry_overrides})
    config_path = _write_evalset_config(tmp_path, entry_overrides)
    with pytest.raises(ValueError, match=f"Dataset ds: .*{match}"):
        load_evalset_config(str(config_path), dataset_base_path=tmp_path)


@pytest.mark.unit
def test_load_evalset_config_rejects_unrecognized_keys(tmp_path):
    # Only the keys the inference/evaluation scripts read are accepted (as in examples/tts/evalset_config.json); the
    # accepted entry carries the strip key, so dropping it from EVALSET_ENTRY_KEYS fails here.
    entry = {"tokenizer_names": ["english_phoneme"], "language": "en", "strip_text_annotations_for_metrics": True}
    config_path = _write_evalset_config(tmp_path, entry)
    loaded = load_evalset_config(str(config_path), dataset_base_path=tmp_path)
    assert loaded["ds"]["strip_text_annotations_for_metrics"] is True  # recognized and kept for the resolver

    # A misspelled override would silently leave the default or CLI-level value in force; it is rejected instead,
    # and so are training-only DatasetMeta fields copied from a training config.
    for bad_entry, key in (({"langauge": "de"}, "langauge"), ({"feature_dir": None}, "feature_dir")):
        config_path = _write_evalset_config(tmp_path, bad_entry)
        with pytest.raises(ValueError, match=rf"Dataset ds: unrecognized evalset keys \['{key}'\]; recognized keys"):
            load_evalset_config(str(config_path), dataset_base_path=tmp_path)


@pytest.mark.unit
def test_experiment_metrics_csv_header_and_rows_stay_aligned(tmp_path, monkeypatch):
    warnings_seen = []
    monkeypatch.setattr(nemo_logging, "warning", lambda msg, *args, **kwargs: warnings_seen.append(msg))
    csv_path = tmp_path / "all_experiment_metrics.csv"

    write_csv_header_if_needed(str(csv_path), EXPERIMENT_METRICS_CSV_HEADER)
    write_csv_header_if_needed(str(csv_path), EXPERIMENT_METRICS_CSV_HEADER)  # matching header: nothing to report
    metrics = {"cer_filewise_avg": 0.1, "katakana_cer_cumulative": 0.2, "num_empty_reference_texts": 2}
    append_metrics_to_csv(str(csv_path), "ckpt", "ds", metrics)

    with open(csv_path) as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1 and warnings_seen == []
    assert (rows[0]["checkpoint_name"], rows[0]["dataset"]) == ("ckpt", "ds")
    assert rows[0]["cer_filewise_avg"] == "0.1"
    assert rows[0]["katakana_cer_cumulative"] == "0.2"
    assert rows[0]["num_empty_reference_texts"] == "2"
    assert rows[0]["wer_filewise_avg"] == ""  # absent metrics leave an empty cell
    assert None not in rows[0]  # every value has a header column
    assert len(rows[0]) == len(EXPERIMENT_METRICS_CSV_HEADER.split(","))

    # A CSV written before a column was appended keeps its header; the changed layout is reported.
    old_header, dropped_column = EXPERIMENT_METRICS_CSV_HEADER.rsplit(",", 1)
    csv_path.write_text(old_header + "\n")
    write_csv_header_if_needed(str(csv_path), EXPERIMENT_METRICS_CSV_HEADER)
    assert len(warnings_seen) == 1 and dropped_column in warnings_seen[0]
    assert csv_path.read_text() == old_header + "\n"


def _run_evaluate_dir_with_fakes(tmp_path, monkeypatch, records, transcripts, language, strip_annotations):
    """Run evaluate_dir on CPU with fake models: ASR returns ``transcripts[basename]``, embeddings are constant."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records))
    warnings_seen = []
    monkeypatch.setattr(nemo_logging, "warning", lambda msg, *args, **kwargs: warnings_seen.append(msg))

    class _FakeASR:
        def transcribe(self, audio_paths, language, batch_size):
            return [transcripts[os.path.basename(path)] for path in audio_paths]

    fake_models = {
        "asr_model": _FakeASR(),
        "feature_extractor": None,
        "sv_model": None,
        "sv_model_alternate": None,
        "emotion_model": None,
    }
    monkeypatch.setattr(f"{EVALUATE_MODULE}.load_evaluation_models", lambda **kwargs: fake_models)
    monkeypatch.setattr(
        f"{EVALUATE_MODULE}.find_generated_audio_files",
        lambda audio_dir: [os.path.join(audio_dir, f"pred_{i}.wav") for i in range(len(records))],
    )
    monkeypatch.setattr(f"{EVALUATE_MODULE}.find_generated_codec_files", lambda audio_dir: [])
    monkeypatch.setattr(f"{EVALUATE_MODULE}.extract_embedding", lambda **kwargs: torch.ones(4))
    monkeypatch.setattr(f"{EVALUATE_MODULE}.get_wav_file_duration", lambda audio_path: 1.0)

    rows = evaluate_dir(
        manifest_path=str(manifest),
        audio_dir=str(tmp_path),
        generated_audio_dir=str(tmp_path),
        language=language,
        with_utmosv2=False,
        strip_text_annotations_for_metrics=strip_annotations,
        device="cpu",
    )
    return rows, warnings_seen


@pytest.mark.unit
@pytest.mark.parametrize(
    "language, text, transcript, strip_annotations, expected_gt_text, spoken_span",
    [
        # Bracket-marked emphasis: the word is deleted from the reference, scored as an insertion, and reported.
        ("de", "[You] want to ski", "you want to ski", True, "want to ski", "[you]"),
        ("zh", "[你好]世界", "你好世界", True, "世界", "[你好]"),  # no spaces: the span only needs to appear inside
        # Non-verbal tag: "breath" is not a complete word of the one-word hypothesis "breathing", so no warning.
        ("de", "[breath] Breathing.", "breathing", True, "breathing", None),
        # Without stripping the brackets are dropped as punctuation and the word is kept; nothing to warn about.
        ("de", "[breath] Breathing.", "breathing", False, "breath breathing", None),
    ],
)
def test_evaluate_dir_records_strip_setting_and_warns_when_spans_were_spoken(
    tmp_path, monkeypatch, language, text, transcript, strip_annotations, expected_gt_text, spoken_span
):
    records = [{"audio_filepath": "gt_0.wav", "text": text}]
    transcripts = {"gt_0.wav": transcript, "pred_0.wav": transcript}

    rows, warnings_seen = _run_evaluate_dir_with_fakes(
        tmp_path, monkeypatch, records, transcripts, language, strip_annotations
    )

    assert rows[0]["strip_text_annotations_for_metrics"] is strip_annotations
    assert rows[0]["gt_text"] == expected_gt_text
    if spoken_span is None:
        assert warnings_seen == []
    else:
        assert rows[0]["cer"] > 0.0  # the deleted word is scored as an insertion
        assert len(warnings_seen) == 1 and spoken_span in warnings_seen[0]
        assert str(tmp_path / "manifest.json") in warnings_seen[0]


@pytest.mark.unit
def test_example_script_rejects_removed_strip_flag(capsys):
    with pytest.raises(SystemExit):
        magpietts_inference_main(["--strip_text_annotations_for_metrics"])
    assert '"strip_text_annotations_for_metrics": true or false' in capsys.readouterr().err


class _FakeRunner:
    def create_dataset(self, dataset_meta):
        return [0]

    def run_inference_on_dataset(self, **kwargs):
        return [{"rtf": 1.0}], None, []

    def compute_mean_rtf_metrics(self, rtf_metrics_list):
        return {}


class _FakeInferenceConfig:
    def build_identifier(self):
        return "_id"


@pytest.mark.unit
def test_run_inference_and_evaluation_applies_evalset_override(tmp_path, monkeypatch):
    # The example script resolves each dataset's EvaluationConfig through resolve_evaluation_config_for_dataset, so
    # evalset overrides and inherited CLI-level fields are handled in one place.
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"audio_filepath": "a.wav", "text": "Hello there."}) + "\n")
    configs = []

    def fake_evaluate_generated_audio_dir(manifest_path, audio_dir, generated_audio_dir, config):
        configs.append(config)
        return {"cer_cumulative": 0.0, "ssim_pred_context_avg": 1.0}, [{"cer": 0.0}]

    monkeypatch.setattr(f"{EXAMPLE_MODULE}.evaluate_generated_audio_dir", fake_evaluate_generated_audio_dir)
    for name in ("create_violin_plot", "append_metrics_to_csv", "write_csv_header_if_needed"):
        monkeypatch.setattr(f"{EXAMPLE_MODULE}.{name}", lambda *args, **kwargs: None)

    eval_config = EvaluationConfig(language="en", with_fcd=False, with_utmosv2=False)
    dataset_meta_info = {
        # Brackets mark emphasized spoken words: no strip key, so the reference keeps every word.
        "emphasis": {
            "manifest_path": str(manifest),
            "audio_dir": str(tmp_path),
            "language": "de",
            "asr_model": {"name": "some/asr", "type": "whisper"},
        },
        # Brackets are non-verbal tags: stripping is enabled by this entry alone.
        "tags": {
            "manifest_path": str(manifest),
            "audio_dir": str(tmp_path),
            "strip_text_annotations_for_metrics": True,
        },
    }

    cer, ssim = run_inference_and_evaluation(
        runner=_FakeRunner(),
        checkpoint_name="ckpt",
        inference_config=_FakeInferenceConfig(),
        eval_config=eval_config,
        dataset_meta_info=dataset_meta_info,
        datasets=["emphasis", "tags"],
        out_dir=str(tmp_path / "out"),
        flops_per_component={},
        moe_info="",
    )

    emphasis, tags = configs
    assert emphasis.language == "de"
    assert (emphasis.asr_model_name, emphasis.asr_model_type) == ("some/asr", "whisper")
    assert emphasis.strip_text_annotations_for_metrics is False  # entry without the key inherits eval_config's False
    assert tags.strip_text_annotations_for_metrics is True
    assert tags.language == "en" and tags.with_utmosv2 is False  # CLI-level settings without an override are inherited
    assert (cer, ssim) == (0.0, 1.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    "model_type, expected_ctx_eos, expected_ctx_bos, expect_mask_id",
    [
        ("decoder_context_tts", 2045, 2044, True),
        ("multi_encoder_context_tts", 2047, 2046, False),
    ],
)
def test_update_config_for_inference_legacy_codebooks_and_migrations(
    model_type, expected_ctx_eos, expected_ctx_bos, expect_mask_id
):
    cfg = OmegaConf.create(
        {
            "model_type": model_type,
            "num_audio_tokens_per_codebook": 2048,
            "sample_rate": 22050,
            "downsample_factor": 2,
            "use_local_transformer": True,
            "train_ds": {"manifest": "train.json"},
            "validation_ds": {"manifest": "val.json"},
            "t5_encoder": {"d_model": 16},
            "t5_decoder": {"d_model": 16, "prior_eps": 0.01},
        }
    )

    updated, sample_rate = update_config_for_inference(
        cfg,
        codecmodel_path="/tmp/codec.nemo",
        legacy_codebooks=True,
        legacy_text_conditioning=True,
    )

    assert sample_rate == 22050
    assert "sample_rate" not in updated
    assert updated.codecmodel_path == "/tmp/codec.nemo"
    assert updated.train_ds is None and updated.validation_ds is None
    assert updated.legacy_text_conditioning is True
    assert "t5_encoder" not in updated and updated.encoder.d_model == 16
    assert "t5_decoder" not in updated and updated.decoder.d_model == 16
    assert "prior_eps" not in updated.decoder
    assert updated.local_transformer_type == "autoregressive" and "use_local_transformer" not in updated
    assert updated.frame_stacking_factor == 2 and "downsample_factor" not in updated
    assert updated.forced_num_all_tokens_per_codebook == 2048
    assert updated.forced_audio_eos_id == 2047
    assert updated.forced_audio_bos_id == 2046
    assert updated.forced_context_audio_eos_id == expected_ctx_eos
    assert updated.forced_context_audio_bos_id == expected_ctx_bos
    if expect_mask_id:
        assert updated.forced_mask_token_id == 2043
    else:
        assert "forced_mask_token_id" not in updated


@pytest.mark.unit
def test_load_magpie_model_legacy_checkpoint_restoration(tmp_path, monkeypatch):
    """Checkpoint mode migrates legacy configs/state dicts, validates sample rate, and restores weights."""
    hparams_path = tmp_path / "hparams.yaml"
    ckpt_path = tmp_path / "legacy_magpie.ckpt"
    codec_path = tmp_path / "codec.nemo"
    OmegaConf.save(
        OmegaConf.create(
            {
                "cfg": {
                    "model_type": "decoder_context_tts",
                    "num_audio_tokens_per_codebook": 2048,
                    "sample_rate": 22050,
                    "downsample_factor": 2,
                    "train_ds": {"manifest": "train.json"},
                    "validation_ds": {"manifest": "val.json"},
                    "t5_encoder": {"d_model": 4},
                    "t5_decoder": {"d_model": 4, "prior_eps": 0.01},
                }
            }
        ),
        hparams_path,
    )
    expected_enc = torch.tensor([1.0, 2.0, 3.0, 4.0])
    expected_dec = torch.tensor([5.0, 6.0, 7.0, 8.0])
    expected_head = torch.tensor([9.0, 10.0])
    raw_state_dict = {
        "t5_encoder.weight": expected_enc,
        "t5_decoder.weight": expected_dec,
        "head.weight": expected_head,
    }
    assert sorted(update_checkpoint_state_dict(raw_state_dict)) == [
        "decoder.weight",
        "encoder.weight",
        "head.weight",
    ]
    torch.save({"state_dict": raw_state_dict}, ckpt_path)

    class _StubLegacyMagpieModel(torch.nn.Module):
        model_sample_rate = 22050

        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            self.sample_rate = self.model_sample_rate
            self.encoder = torch.nn.Module()
            self.encoder.weight = torch.nn.Parameter(torch.zeros(4))
            self.decoder = torch.nn.Module()
            self.decoder.weight = torch.nn.Parameter(torch.zeros(4))
            self.head = torch.nn.Module()
            self.head.weight = torch.nn.Parameter(torch.zeros(2))

    monkeypatch.setattr(f"{UTILS_MODULE}.MagpieTTSModel", _StubLegacyMagpieModel)
    load_cfg = ModelLoadConfig(
        hparams_file=str(hparams_path),
        checkpoint_file=str(ckpt_path),
        codecmodel_path=str(codec_path),
        legacy_codebooks=True,
        legacy_text_conditioning=True,
    )

    model, checkpoint_name = load_magpie_model(load_cfg, device="cpu")

    assert checkpoint_name == "legacy_magpie"
    assert model.use_kv_cache_for_inference is True
    assert not model.training
    assert model.cfg.forced_num_all_tokens_per_codebook == 2048
    assert model.cfg.forced_audio_eos_id == 2047
    assert model.cfg.forced_audio_bos_id == 2046
    assert model.cfg.forced_context_audio_eos_id == 2045
    assert model.cfg.forced_context_audio_bos_id == 2044
    assert model.cfg.forced_mask_token_id == 2043
    assert model.cfg.legacy_text_conditioning is True
    assert model.cfg.frame_stacking_factor == 2
    torch.testing.assert_close(model.encoder.weight, expected_enc)
    torch.testing.assert_close(model.decoder.weight, expected_dec)
    torch.testing.assert_close(model.head.weight, expected_head)

    _StubLegacyMagpieModel.model_sample_rate = 16000
    with pytest.raises(ValueError, match="Sample rate mismatch"):
        load_magpie_model(load_cfg, device="cpu")


def _write_synthetic_cli_evalset(tmp_path):
    """Write a two-sample synthetic evalset so CLI tests exercise full evaluation and plotting without TestData."""
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    sample_rate = 16000
    waveform = np.zeros(800, dtype=np.float32)
    records = [
        {"audio_filepath": "gt_0.wav", "context_audio_filepath": "ctx_0.wav", "text": "hello world"},
        {"audio_filepath": "gt_1.wav", "context_audio_filepath": "ctx_1.wav", "text": "good morning"},
    ]
    for record in records:
        sf.write(audio_dir / record["audio_filepath"], waveform, sample_rate)
        sf.write(audio_dir / record["context_audio_filepath"], waveform, sample_rate)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    evalset_path = tmp_path / "evalset_config.json"
    evalset_path.write_text(
        json.dumps({"an4_val_tiny_ci": {"manifest_path": str(manifest_path), "audio_dir": str(audio_dir)}}),
        encoding="utf-8",
    )
    return evalset_path, records


def _patch_cli_heavy_backends(monkeypatch, records, expected_model_config):
    """Stub heavy checkpoint/metric backends while keeping CLI parsing, evaluation wiring, plotting, and CSV intact."""
    load_requests = []
    runner_calls = []
    utmosv2_calls = []
    fcd_calls = []
    embed_device = "cuda" if torch.cuda.is_available() else "cpu"

    def fake_load_magpie_model(config):
        assert config == expected_model_config
        load_requests.append(config)
        return object(), "test_ckpt"

    class _StubCLIInferenceRunner:
        def __init__(self, model, config):
            self.model = model
            self.config = config

        def create_dataset(self, dataset_meta):
            return list(range(len(records)))

        def run_inference_on_dataset(self, output_dir, save_predicted_codes=True, **kwargs):
            runner_calls.append(save_predicted_codes)
            waveform = np.zeros(800, dtype=np.float32)
            audio_paths = []
            codec_paths = []
            for idx in range(len(records)):
                audio_path = os.path.join(output_dir, f"predicted_audio_{idx}.wav")
                sf.write(audio_path, waveform, 16000)
                audio_paths.append(audio_path)
                if save_predicted_codes:
                    code_path = os.path.join(output_dir, f"predicted_codes_{idx}.pt")
                    torch.save(torch.zeros((4, 5), dtype=torch.long), code_path)
                    codec_paths.append(code_path)
            return [{"rtf": 0.1}], audio_paths, codec_paths

        def compute_mean_rtf_metrics(self, rtf_metrics_list):
            return {"rtf": 0.1}

    class _FakeASR:
        def transcribe(self, audio_paths, language, batch_size):
            # Vary the second predicted transcript slightly so violin-plot KDE sees non-zero CER variance.
            return [
                "good evening" if os.path.basename(p) == "predicted_audio_1.wav" else records[i % len(records)]["text"]
                for i, p in enumerate(audio_paths)
            ]

    class _FakeEoUClassifier:
        def __init__(self, **kwargs):
            pass

        def classify_batch(self, items):
            alignment = AlignmentFeatures(
                speech_end=0.05,
                last_token_duration=0.02,
                last_token_confidence=0.9,
                last_token="d",
                last_token_gap=0.0,
                last_two_token_avg_confidence=0.9,
            )
            return [
                EoUClassification(
                    eou_type=EoUType.GOOD,
                    alignment=alignment,
                    audio_duration=0.05,
                    trailing_duration=0.0,
                    trail_rms_ratio=0.0,
                )
                for _ in items
            ]

    def fake_extract_embedding(audio_path, **kwargs):
        if os.path.basename(audio_path) == "predicted_audio_1.wav":
            return torch.tensor([0.8, 0.6, 0.0, 0.0], device=embed_device)
        return torch.tensor([1.0, 0.0, 0.0, 0.0], device=embed_device)

    def fake_compute_utmosv2_scores(audio_dir, device):
        utmosv2_calls.append(audio_dir)
        return {
            os.path.normpath(path): 3.5 + 0.5 * idx for idx, path in enumerate(find_generated_audio_files(audio_dir))
        }

    def fake_compute_fcd(gt_audio_paths, predicted_codes_paths, codec_model_path, device="cuda", codec_model=None):
        fcd_calls.append((gt_audio_paths, predicted_codes_paths, codec_model_path, codec_model))
        return 1.234

    monkeypatch.setattr(f"{EXAMPLE_MODULE}.load_magpie_model", fake_load_magpie_model)
    monkeypatch.setattr(f"{EXAMPLE_MODULE}.log_model_architecture_summary", lambda model: ("", {}))
    monkeypatch.setattr(f"{EXAMPLE_MODULE}._select_runner_cls", lambda args: _StubCLIInferenceRunner)
    monkeypatch.setattr(
        f"{EVALUATE_MODULE}.load_evaluation_models",
        lambda **kwargs: {
            "asr_model": _FakeASR(),
            "feature_extractor": None,
            "sv_model": object(),
            "sv_model_alternate": object() if kwargs.get("with_alternate_sv", True) else None,
            "emotion_model": None,
        },
    )
    monkeypatch.setattr(f"{EVALUATE_MODULE}.EoUClassifier", _FakeEoUClassifier)
    monkeypatch.setattr(f"{EVALUATE_MODULE}.get_text_processor", lambda language: DefaultTextProcessor())
    monkeypatch.setattr(f"{EVALUATE_MODULE}.extract_embedding", fake_extract_embedding)
    monkeypatch.setattr(f"{EVALUATE_MODULE}.UTMOSV2_AVAILABLE", True)
    monkeypatch.setattr(f"{EVALUATE_MODULE}.compute_utmosv2_scores", fake_compute_utmosv2_scores)
    monkeypatch.setattr(f"{EVALUATE_MODULE}.compute_fcd", fake_compute_fcd)
    return load_requests, runner_calls, utmosv2_calls, fcd_calls


@pytest.mark.unit
def test_skip_slow_weight_init_restores_kaiming():
    import torch.nn as nn
    from torch.nn import init as torch_init

    from nemo.collections.tts.parts.utils.tts_dataset_utils import skip_slow_weight_init

    original = torch_init.kaiming_uniform_
    with skip_slow_weight_init():
        assert torch_init.kaiming_uniform_ is not original
        layer = nn.Linear(3, 5)
        assert layer.weight.shape == (5, 3)
        assert torch_init.zeros_ is not None
    assert torch_init.kaiming_uniform_ is original


@pytest.mark.unit
def test_get_text_processor_reuses_the_english_processor():
    from nemo.collections.tts.parts.utils.tts_dataset_utils import get_text_processor

    first = get_text_processor("en")
    second = get_text_processor("en-US")
    assert first is second


@pytest.mark.unit
def test_nemo_transcriber_single_batch_uses_zero_workers():
    from types import SimpleNamespace

    from nemo.collections.tts.parts.utils.tts_dataset_utils import NemoTranscriber

    seen_configs = []

    class _DummyASRModel:
        def transcribe(self, audio_paths, override_config):
            seen_configs.append(override_config)
            return [SimpleNamespace(text=f"txt-{idx}") for idx in range(len(audio_paths))]

    transcriber = object.__new__(NemoTranscriber)
    transcriber.model = _DummyASRModel()

    assert transcriber.transcribe(["a.wav", "b.wav"], batch_size=4, language="en") == ["txt-0", "txt-1"]
    assert seen_configs[-1].num_workers == 0

    assert transcriber.transcribe(["a.wav", "b.wav", "c.wav"], batch_size=2, language="en") == [
        "txt-0",
        "txt-1",
        "txt-2",
    ]
    assert seen_configs[-1].num_workers is None


@pytest.mark.unit
def test_longform_subset_preserves_real_sentences_and_slices_manifest(tmp_path):
    from tests.functional_tests._tts_longform_subset import (
        shorten_to_multi_chunk,
        write_ci_longform_subset,
        write_ci_slice_subset,
    )

    silk_road = (
        "The Silk Road was an ancient network of trade routes connecting East Asia with the Mediterranean world, "
        "facilitating commerce and cultural exchange for over one thousand five hundred years. "
        "The name Silk Road was coined in the nineteenth century, though the routes themselves date back to at least "
        "the Han Dynasty around one hundred thirty BCE. "
        "Chinese silk was the most sought after commodity prized throughout the Roman Empire."
    )
    shortened = shorten_to_multi_chunk(silk_road)
    assert shortened.endswith("BCE.")
    assert "Chinese silk" not in shortened
    assert "Mediterranean world," in shortened
    assert len(shortened.split()) >= 50

    unpunctuated = " ".join(["silk"] * 200)
    chopped = shorten_to_multi_chunk(unpunctuated)
    assert chopped.count(".") == 2
    assert 50 <= len(chopped.split()) <= 60

    src = tmp_path / "long.jsonl"
    src.write_text(
        "\n".join(
            [
                json.dumps({"text": "no", "audio_filepath": "a.wav", "context_audio_filepath": "c.wav"}),
                json.dumps(
                    {
                        "text": silk_road,
                        "normalized_text": silk_road.lower(),
                        "audio_filepath": "b.wav",
                        "context_audio_filepath": "d.wav",
                    }
                ),
                json.dumps(
                    {"text": "enter five six eight", "audio_filepath": "e.wav", "context_audio_filepath": "f.wav"}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    dataset_name = write_ci_longform_subset(
        str(src), str(tmp_path / "long_out.json"), str(tmp_path / "long_eval.json")
    )
    assert dataset_name == "an4_val_ci_longform_ci"
    long_rows = [
        json.loads(line) for line in (tmp_path / "long_out.json").read_text(encoding="utf-8").splitlines() if line
    ]
    assert [row["audio_filepath"] for row in long_rows] == ["a.wav", "b.wav", "e.wav"]
    assert long_rows[0]["text"] == "no"
    assert long_rows[1]["text"] == long_rows[1]["normalized_text"]
    assert long_rows[1]["text"].endswith("BCE.")
    assert long_rows[2]["text"] == "enter five six eight"
    evalset = json.loads((tmp_path / "long_eval.json").read_text(encoding="utf-8"))
    assert evalset[dataset_name]["manifest_path"].endswith("long_out.json")

    slice_name = write_ci_slice_subset(
        str(src),
        str(tmp_path / "slice_out.json"),
        str(tmp_path / "slice_eval.json"),
        start=1,
        count=2,
        dataset_name="custom_slice",
        tokenizer_names=["nemotron_nano_30b"],
    )
    assert slice_name == "custom_slice"
    sliced_rows = [
        json.loads(line) for line in (tmp_path / "slice_out.json").read_text(encoding="utf-8").splitlines() if line
    ]
    assert [row["audio_filepath"] for row in sliced_rows] == ["b.wav", "e.wav"]
    slice_eval = json.loads((tmp_path / "slice_eval.json").read_text(encoding="utf-8"))
    assert slice_eval["custom_slice"]["tokenizer_names"] == ["nemotron_nano_30b"]

    strided_name = write_ci_slice_subset(
        str(src),
        str(tmp_path / "strided_out.json"),
        str(tmp_path / "strided_eval.json"),
        start=0,
        count=2,
        step=2,
        dataset_name="strided_slice",
    )
    assert strided_name == "strided_slice"
    strided_rows = [
        json.loads(line) for line in (tmp_path / "strided_out.json").read_text(encoding="utf-8").splitlines() if line
    ]
    assert [row["audio_filepath"] for row in strided_rows] == ["a.wav", "e.wav"]


@pytest.mark.unit
def test_disable_alternate_sv_is_opt_in():
    from examples.tts.magpietts_inference import create_argument_parser

    parser = create_argument_parser()
    base = [
        "--datasets_json_path",
        "x.json",
        "--out_dir",
        "out",
        "--nemo_files",
        "a.nemo",
        "--codecmodel_path",
        "codec.nemo",
    ]
    assert parser.parse_args(base).disable_alternate_sv is False
    assert parser.parse_args(base + ["--disable_alternate_sv"]).disable_alternate_sv is True


@pytest.mark.unit
def test_evaluation_config_keeps_loaded_codec_and_alternate_sv_default():
    sentinel = object()
    config = EvaluationConfig(codec_model=sentinel, with_fcd=True, codec_model_path="codec.nemo")
    assert config.with_alternate_sv is True
    assert config.codec_model is sentinel
    assert EvaluationConfig().codec_model is None
    assert EvaluationConfig().with_alternate_sv is True


@pytest.mark.unit
def test_compute_global_metrics_forwards_loaded_codec_and_keeps_legacy_signature(monkeypatch):
    from nemo.collections.tts.modules.magpietts_inference.evaluate_generated_audio import compute_global_metrics

    calls = []

    def legacy_four_arg_fcd(gt_audio_paths, predicted_codes_paths, codec_model_path, device="cuda"):
        calls.append(("legacy", codec_model_path, device))
        return 0.5

    sample_row = {
        "pred_text": "hello",
        "gt_text": "hello",
        "gt_audio_text": "hello",
        "cer": 0.0,
        "wer": 0.0,
        "pred_gt_ssim": 0.9,
        "pred_context_ssim": 0.8,
        "gt_context_ssim": 0.85,
        "pred_gt_ssim_alternate": float("nan"),
        "pred_context_ssim_alternate": float("nan"),
        "gt_context_ssim_alternate": float("nan"),
        "utmosv2": float("nan"),
        "total_gen_audio_seconds": 1.0,
    }

    monkeypatch.setattr(f"{EVALUATE_MODULE}.compute_fcd", legacy_four_arg_fcd)
    metrics = compute_global_metrics(
        [sample_row],
        gt_audio_paths=["a.wav"],
        predicted_codes_paths=["a.pt"],
        codec_model_path="codec.nemo",
        device="cpu",
    )
    assert metrics["frechet_codec_distance"] == 0.5
    assert calls == [("legacy", "codec.nemo", "cpu")]

    sentinel_codec = object()

    def codec_aware_fcd(gt_audio_paths, predicted_codes_paths, codec_model_path, device="cuda", codec_model=None):
        calls.append(("reused", codec_model))
        return 0.25

    monkeypatch.setattr(f"{EVALUATE_MODULE}.compute_fcd", codec_aware_fcd)
    metrics = compute_global_metrics(
        [sample_row],
        gt_audio_paths=["a.wav"],
        predicted_codes_paths=["a.pt"],
        codec_model_path="codec.nemo",
        device="cpu",
        codec_model=sentinel_codec,
    )
    assert metrics["frechet_codec_distance"] == 0.25
    assert calls[-1] == ("reused", sentinel_codec)


@pytest.mark.unit
def test_create_violin_plot_handles_single_sample_and_all_nan(tmp_path):
    from nemo.collections.tts.modules.magpietts_inference.visualization import create_violin_plot

    out_png = tmp_path / "single.png"
    create_violin_plot(
        metrics=[{"cer": 0.01, "ssim": 0.75, "utmosv2": float("nan")}],
        metric_keys=["cer", "ssim", "utmosv2"],
        output_path=out_png,
    )
    assert out_png.is_file()
    assert out_png.stat().st_size > 0


@pytest.mark.unit
def test_prewarm_english_text_processor_skips_warm_cache_and_cleans_up_proc(tmp_path, monkeypatch):
    import threading

    from nemo.collections.tts.parts.utils import tts_dataset_utils as utils_mod

    # Ensure the inline subprocess prewarm snippet is valid Python syntax.
    compile(utils_mod._PREWARM_EN_TN_SCRIPT, "<prewarm_en_tn>", "exec")

    monkeypatch.setattr(utils_mod, "PYNINI_AVAILABLE", True)
    monkeypatch.setattr(utils_mod, "_TEXT_PROCESSORS_LOCAL", threading.local())
    monkeypatch.setattr(utils_mod, "resolve_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(utils_mod, "version", lambda _pkg: "1.1.0")
    monkeypatch.delenv("RANK", raising=False)

    cache_dir = tmp_path / "text_normalization" / "1.1.0"
    cache_dir.mkdir(parents=True)
    spawned = []

    class DummyProc:
        def __init__(self):
            self.terminated = False
            self.waited = False

        def poll(self):
            return None if not self.terminated else 0

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            self.waited = True
            return 0

    def fake_popen(cmd, **kwargs):
        proc = DummyProc()
        spawned.append((cmd, proc))
        return proc

    monkeypatch.setattr(utils_mod.subprocess, "Popen", fake_popen)

    # Cold cache spawns subprocess and terminates it on context exit if still running.
    with utils_mod.prewarm_english_text_processor() as proc:
        assert proc is not None
        assert len(spawned) == 1
        assert spawned[0][0][-1] == str(cache_dir)
    assert spawned[0][1].terminated
    assert spawned[0][1].waited

    # Warm cache skips spawning.
    (cache_dir / "en_tn_True_deterministic_cased__tokenize.far").write_bytes(b"far")
    with utils_mod.prewarm_english_text_processor() as proc:
        assert proc is None
    assert len(spawned) == 1


@pytest.mark.unit
def test_skip_slow_weight_init_overlapping_threads_restore_originals():
    import threading
    from torch.nn import init as torch_init

    from nemo.collections.tts.parts.utils.tts_dataset_utils import skip_slow_weight_init

    original = torch_init.kaiming_uniform_
    t1_entered = threading.Event()
    t2_entered = threading.Event()
    t1_exited = threading.Event()
    unrelated_ok = []

    def worker_1():
        with skip_slow_weight_init():
            t1_entered.set()
            t2_entered.wait(timeout=5)
        t1_exited.set()

    def worker_2():
        t1_entered.wait(timeout=5)
        with skip_slow_weight_init():
            t2_entered.set()
            t1_exited.wait(timeout=5)

    def unrelated_worker():
        t2_entered.wait(timeout=5)
        buf = torch.full((4, 4), float("nan"))
        torch_init.kaiming_uniform_(buf)
        unrelated_ok.append(bool(torch.isfinite(buf).all().item()))

    threads = [threading.Thread(target=fn) for fn in (worker_1, worker_2, unrelated_worker)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert unrelated_ok == [True]
    assert torch_init.kaiming_uniform_ is original
    buf = torch.full((4, 4), float("nan"))
    torch_init.kaiming_uniform_(buf)
    assert torch.isfinite(buf).all()


@pytest.mark.unit
def test_get_text_processor_isolates_concurrent_threads(monkeypatch):
    import threading

    from nemo.collections.tts.parts.utils import tts_dataset_utils as utils_mod

    monkeypatch.setattr(utils_mod, "_TEXT_PROCESSORS_LOCAL", threading.local())
    barrier = threading.Barrier(2)

    class _StatefulProcessor(utils_mod.TextProcessor):
        def __init__(self):
            self.current = None

        def normalize_text(self, text: str) -> str:
            self.current = text
            barrier.wait(timeout=5)
            return self.current

        def process_text_for_wer(self, text: str) -> str:
            return self.normalize_text(text)

    monkeypatch.setattr(utils_mod, "EnglishTextProcessor", _StatefulProcessor)

    results = {}

    def run(idx: int, word: str):
        proc = utils_mod.get_text_processor("en")
        assert utils_mod.get_text_processor("en-US") is proc
        results[idx] = proc.process_text_for_wer(word)

    t0 = threading.Thread(target=run, args=(0, "alice"))
    t1 = threading.Thread(target=run, args=(1, "bob"))
    t0.start()
    t1.start()
    t0.join(timeout=5)
    t1.join(timeout=5)
    assert [results[0], results[1]] == ["alice", "bob"]


@pytest.mark.unit
def test_remember_loaded_codec_uses_weak_reference(tmp_path):
    import gc
    import weakref

    from nemo.collections.tts.metrics.frechet_codec_distance import _cached_codec, remember_loaded_codec

    class _DummyCodec:
        pass

    codec_path = str(tmp_path / "weak_codec.nemo")
    codec = _DummyCodec()
    codec_ref = weakref.ref(codec)
    remember_loaded_codec(codec_path, codec)
    assert _cached_codec(codec_path) is codec

    del codec
    gc.collect()
    assert codec_ref() is None
    assert _cached_codec(codec_path) is None


@pytest.mark.unit
def test_evaluation_config_preserves_legacy_positional_arguments():
    cfg = EvaluationConfig(
        "wavlm",
        "asr_model",
        "whisper",
        "eou_model",
        "de",
        False,
        False,
        "codec.nemo",
        True,
        "large",
        True,
        "cpu",
        8,
        16,
    )
    assert cfg.sv_model == "wavlm"
    assert cfg.asr_model_name == "asr_model"
    assert cfg.asr_model_type == "whisper"
    assert cfg.eou_model_name == "eou_model"
    assert cfg.language == "de"
    assert cfg.with_utmosv2 is False
    assert cfg.with_fcd is False
    assert cfg.codec_model_path == "codec.nemo"
    assert cfg.with_prosody_metrics is True
    assert cfg.prosody_model_size == "large"
    assert cfg.strip_text_annotations_for_metrics is True
    assert cfg.device == "cpu"
    assert cfg.asr_batch_size == 8
    assert cfg.eou_batch_size == 16
    assert cfg.codec_model is None
    assert cfg.with_alternate_sv is True
