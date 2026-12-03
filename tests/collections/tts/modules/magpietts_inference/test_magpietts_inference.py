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
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from examples.tts.magpietts_inference import main as magpietts_inference_main
from examples.tts.magpietts_inference import run_inference_and_evaluation
from omegaconf import OmegaConf

from nemo.collections.asr.metrics.wer import word_error_rate_detail
from nemo.collections.tts.data.text_to_speech_dataset import TextToSpeechDataset
from nemo.collections.tts.models import EasyMagpieTTSInferenceModel, NemotronTTSBase
from nemo.collections.tts.models.easy_magpietts_inference import (
    EasyModelInferenceParameters as easymagpie_inference_parameters_v1,
)
from nemo.collections.tts.models.nemotron_tts.v2.base import (
    EasyModelInferenceParameters as easymagpie_inference_parameters_v2,
)
from nemo.collections.tts.modules.magpietts_inference import utils as inference_utils
from nemo.collections.tts.modules.magpietts_inference.evaluate_generated_audio import (
    FILEWISE_METRICS_TO_SAVE,
    _get_record_texts,
    _warn_if_stripped_spans_were_spoken,
    build_metric_reference_texts,
    compute_global_metrics,
    evaluate_dir,
    load_evalset_config,
    strip_text_annotations_from_text,
)
from nemo.collections.tts.modules.magpietts_inference.evaluation import (
    EvaluationConfig,
    evaluate_generated_audio_dir,
    resolve_evaluation_config_for_dataset,
)
from nemo.collections.tts.modules.magpietts_inference.inference import (
    EasyMagpieInferenceConfig,
    EasyMagpieInferenceRunner,
    EasyMagpieMultiturnUserAudioDataset,
    EasyMagpieMultiturnUserAudioInferenceConfig,
    EasyMagpieMultiturnUserAudioInferenceRunner,
)
from nemo.collections.tts.modules.magpietts_inference.utils import (
    EXPERIMENT_METRICS_CSV_HEADER,
    ModelLoadConfig,
    _group_multiturn_filewise_metrics_by_sample,
    _write_grouped_multiturn_filewise_metrics_csv,
    append_metrics_to_csv,
    load_easy_magpie_model,
    select_easy_magpie_model_class,
    write_csv_header_if_needed,
)
from nemo.collections.tts.parts.utils.tts_dataset_utils import DefaultTextProcessor
from nemo.utils import logging as nemo_logging

EVALUATE_MODULE = "nemo.collections.tts.modules.magpietts_inference.evaluate_generated_audio"
EXAMPLE_MODULE = "examples.tts.magpietts_inference"
INFERENCE_MODULE = "nemo.collections.tts.modules.magpietts_inference.inference"
DATASET_UTILS_MODULE = "nemo.collections.tts.parts.utils.tts_dataset_utils"


# Evaluation manifests of emphasis benchmarks mark emphasized *spoken* words with square brackets.
EMPHASIS_TEXT = (
    "[You] want to go to the beach, again? I [want] to ski this winter. How about a [compromise?] "
    "What about traveling to the Alps in Europe next [april]? We can find a ski resort on a [lake]."
)
EMPHASIS_REFERENCE = (
    "you want to go to the beach again i want to ski this winter how about a compromise "
    "what about traveling to the alps in europe next april we can find a ski resort on a lake"
)


class TestMagpieTTSInferenceCLI:
    """Tests for MagpieTTS inference command-line interface options."""

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.parametrize(
        "disable_flag,metric_key",
        [
            # Test both the --disable_fcd and --disable_utmosv2 flags
            ("--disable_fcd", "frechet_codec_distance"),
            ("--disable_utmosv2", "utmosv2_avg"),
        ],
        # Test names
        ids=["disable_fcd", "disable_utmosv2"],
    )
    def test_disable_metric_produces_nan(self, tmp_path, disable_flag, metric_key):
        """
        Test that disabling a metric via CLI flag:
        1. Does not cause the script to crash
        2. Produces NaN for the corresponding metric
        """

        # Test data paths in CI environment
        codec_model_path = "/home/TestData/tts/AudioCodec_21Hz_no_eliz_without_wavlm_disc.nemo"
        hparams_file = (
            "/home/TestData/tts/2506_ZeroShot/lrhm_short_yt_prioralways_alignement_0.002_priorscale_0.1.yaml"
        )
        checkpoint_file = "/home/TestData/tts/2506_ZeroShot/dpo-T5TTS--val_loss=0.4513-epoch=3.ckpt"
        datasets_json_path = "examples/tts/evalset_config.json"

        # Build command-line arguments
        args = [
            "--codecmodel_path", codec_model_path,
            "--datasets_json_path", datasets_json_path,
            "--datasets", "an4_val_tiny_ci",
            "--out_dir", str(tmp_path),
            "--batch_size", "4",
            "--num_repeats", "1",
            "--temperature", "0.6",
            "--hparams_files", hparams_file,
            "--checkpoint_files", checkpoint_file,
            "--legacy_codebooks",
            "--legacy_text_conditioning",
            "--apply_attention_prior",
            "--run_evaluation",
            disable_flag,
        ]  # fmt: skip

        # Run the main function directly with arguments
        magpietts_inference_main(args)

        # Look for the metrics file
        metrics_file = os.path.join(tmp_path, "all_experiment_metrics_with_ci.csv")
        assert os.path.exists(metrics_file), f"Metrics file not found at {metrics_file}"

        # Load and verify the metrics
        with open(metrics_file) as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        assert len(rows) > 0, "No data rows found in metrics CSV"
        metrics = rows[0]  # Get the first data row

        metric_value = metrics.get(metric_key)
        assert metric_value is not None, f"{metric_key} key not found in metrics"
        assert "nan" in metric_value.lower(), f"{metric_key} should be NaN but got: {metric_value}"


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
        *[
            ({"load_normalized_text_percent": value}, "load_normalized_text_percent")
            for value in (-0.1, 1.1, "1.0", True, None, float("nan"), float("inf"))
        ],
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
@pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
def test_evalset_preserves_normalized_text_probability(tmp_path, probability):
    config_path = _write_evalset_config(tmp_path, {"load_normalized_text_percent": probability})
    entry = load_evalset_config(str(config_path), dataset_base_path=tmp_path)["ds"]

    assert entry["load_normalized_text_percent"] == probability
    assert resolve_evaluation_config_for_dataset(EvaluationConfig(), entry) == EvaluationConfig()


@pytest.mark.unit
@pytest.mark.parametrize(
    "probability,expected",
    [
        (0.0, ["July 15th", "$10", "call 12"]),
        (1.0, ["july fifteenth", "ten dollars", "call 12"]),
        (0.5, ["july fifteenth", "$10", "call 12"]),
    ],
)
def test_singleturn_dataset_selects_input_without_changing_references(tmp_path, monkeypatch, probability, expected):
    draws = iter([0.2, 0.8])
    monkeypatch.setattr(f"{DATASET_UTILS_MODULE}.random.random", lambda: next(draws))
    records = [
        {"text": "July 15th", "normalized_text": "july fifteenth"},
        {"text": "$10", "normalized_text": "ten dollars"},
        {"text": "call 12"},
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "".join(json.dumps(dict(record, audio_filepath="target.wav", duration=1.0)) + "\n" for record in records)
    )
    dataset = TextToSpeechDataset(
        dataset_meta={"ds": {"manifest_path": str(manifest), "audio_dir": str(tmp_path)}},
        sample_rate=8000,
        text_tokenizer=None,
        load_normalized_text_percent=probability,
    )

    assert [sample.text for sample in dataset.data_samples] == expected
    assert [sample.manifest_entry["text"] for sample in dataset.data_samples] == [record["text"] for record in records]
    assert dataset.data_samples[0].manifest_entry["normalized_text"] == "july fifteenth"


@pytest.mark.unit
@pytest.mark.parametrize("multiturn", [False, True])
@pytest.mark.parametrize("probability", [None, 0.5])
def test_inference_runner_forwards_normalized_text_probability(tmp_path, monkeypatch, multiturn, probability):
    captured = {}

    def create_dataset(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace()

    dataset_class = "EasyMagpieMultiturnUserAudioDataset" if multiturn else "MagpieTTSDataset"
    monkeypatch.setattr(f"{INFERENCE_MODULE}.{dataset_class}", create_dataset)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({"text": "July 15th"}) + "\n")
    model = SimpleNamespace(
        cfg=OmegaConf.create({}),
        sample_rate=8000,
        codec_model_samples_per_frame=1,
        eos_id=99,
        num_audio_codebooks=1,
        tokenizer=None,
        text_conditioning_tokenizer_name="bpe",
        enable_phoneme_text_input=False,
        text_phoneme_token_offset=0,
        phoneme_text_bop_marker="",
        phoneme_text_eop_marker="",
        add_language_to_context_text=False,
    )
    runner = (
        EasyMagpieMultiturnUserAudioInferenceRunner(model, EasyMagpieMultiturnUserAudioInferenceConfig(batch_size=1))
        if multiturn
        else EasyMagpieInferenceRunner(model, EasyMagpieInferenceConfig())
    )
    meta = {"manifest_path": str(manifest), "audio_dir": str(tmp_path)}
    if probability is not None:
        meta["load_normalized_text_percent"] = probability

    runner.create_dataset({"ds": meta})

    expected = probability if probability is not None else 1.0
    assert captured["load_normalized_text_percent"] == expected
    assert meta.get("load_normalized_text_percent") == probability
    if not multiturn:
        assert "load_normalized_text_percent" not in captured["dataset_meta"]["ds"]


def _multiturn_text_dataset(tmp_path, monkeypatch, record, **kwargs):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(record) + "\n")
    encoded_texts = []

    def encode(text, **kwargs):
        encoded_texts.append(text)
        return [len(text)]

    model = SimpleNamespace(
        cfg=OmegaConf.create({"text_tokenizers": {"bpe": {}}}),
        sample_rate=8000,
        codec_model_samples_per_frame=1,
        eos_id=99,
        tokenizer=SimpleNamespace(encode=encode),
        device=torch.device("cpu"),
    )
    monkeypatch.setattr(EasyMagpieMultiturnUserAudioDataset, "_load_audio_1d", lambda *args: torch.ones(8))
    dataset = EasyMagpieMultiturnUserAudioDataset(str(manifest), str(tmp_path), model, **kwargs)
    return dataset, model, encoded_texts


@pytest.mark.unit
@pytest.mark.parametrize(
    "probability,normalized,expected",
    [
        (0.0, ["july fifteenth", "ten dollars"], ["July 15th", "$10", "call 12"]),
        (1.0, ["july fifteenth", "ten dollars"], ["july fifteenth", "ten dollars", "call 12"]),
        (1.0, ["july fifteenth", None, ""], ["july fifteenth", "$10", "call 12"]),
        (1.0, "july fifteenth", ["july fifteenth", "$10", "call 12"]),
        (1.0, None, ["July 15th", "$10", "call 12"]),
        (0.5, ["july fifteenth", "ten dollars"], ["july fifteenth", "$10", "call 12"]),
    ],
)
def test_multiturn_dataset_selects_each_turn_and_falls_back(tmp_path, monkeypatch, probability, normalized, expected):
    draws = iter([0.2, 0.8])
    monkeypatch.setattr(f"{DATASET_UTILS_MODULE}.random.random", lambda: next(draws))
    record = {"text": ["July 15th", "$10", "call 12"], "normalized_text": normalized}
    dataset, _, encoded_texts = _multiturn_text_dataset(
        tmp_path, monkeypatch, record, load_normalized_text_percent=probability
    )

    batch = dataset.collate_fn([dataset[0]])

    assert encoded_texts == expected
    assert batch["turn_ids"] == [0, 1, 2]
    assert dataset.records[0] == record


@pytest.mark.unit
def test_multiturn_dataset_prefers_normalized_input_when_probability_is_omitted(tmp_path, monkeypatch):
    dataset, _, encoded_texts = _multiturn_text_dataset(
        tmp_path, monkeypatch, {"text": "July 15th", "normalized_text": "july fifteenth"}
    )

    dataset.collate_fn([dataset[0]])

    assert encoded_texts == ["july fifteenth"]


@pytest.mark.unit
@pytest.mark.parametrize("model_type", ["v1", "v2", None], ids=["v1", "v2", "legacy"])
@pytest.mark.parametrize("use_local_transformer", [False, True])
def test_multiturn_streaming_init_matches_model_api(model_type, use_local_transformer):
    class StreamingInitialized(Exception):
        pass

    model_class = NemotronTTSBase if model_type == "v2" else EasyMagpieTTSInferenceModel

    def streaming_init(**kwargs):
        # Validate the runner's arguments against the real model API without initializing GPU state.
        inspect.signature(model_class.streaming_init).bind(None, **kwargs)
        if model_type == "v2":
            assert "use_local_transformer" not in kwargs
            assert kwargs["languages"] == ["en"]
        else:
            assert kwargs["use_local_transformer"] is use_local_transformer
            assert "languages" not in kwargs
        raise StreamingInitialized

    codes = torch.zeros(1, 1, 1, dtype=torch.long)
    code_lens = torch.ones(1, dtype=torch.long)
    model = SimpleNamespace(
        cfg=OmegaConf.create({"model_type": model_type} if model_type is not None else {}),
        device=torch.device("cpu"),
        tokenizer=SimpleNamespace(encode=lambda *args, **kwargs: [1]),
        text_conditioning_tokenizer_name="bpe",
        _codec_sil_codes_buffer=codes,
        _codec_helper=SimpleNamespace(audio_to_codes=lambda *args: (codes, code_lens)),
        streaming_init=streaming_init,
    )
    runner = EasyMagpieMultiturnUserAudioInferenceRunner(
        model,
        EasyMagpieMultiturnUserAudioInferenceConfig(batch_size=1, use_local_transformer=use_local_transformer),
    )
    batch = {
        "context_audio": torch.zeros(1, 8),
        "context_audio_lengths": torch.tensor([8]),
        "languages": ["en"],
    }

    with pytest.raises(StreamingInitialized):
        runner._run_multiturn_generation(batch)


@pytest.mark.unit
@pytest.mark.parametrize("model_type", ["v1", "v2"])
@pytest.mark.parametrize("user_audio_frames", [1, 5], ids=["short_user", "normal_user"])
def test_multiturn_user_conditioning_matches_training_timeline(model_type, user_audio_frames):
    class GenerationStarted(Exception):
        pass

    delay = 2
    samples_per_frame = 4
    bos_id, eos_id = 100, 101
    conditioning = []
    first_text_position = None
    first_agent_position = None
    state = SimpleNamespace(
        config=SimpleNamespace(training_mode=SimpleNamespace(streaming_speech_delay=delay)),
        phoneme_stream_ended=torch.zeros(1, dtype=torch.bool),
        finished=torch.zeros(1, dtype=torch.bool),
        text_finished=torch.zeros(1, dtype=torch.bool),
        audio_prediction_start_idx=torch.full((1,), -1),
        audio_prediction_end_idx=torch.full((1,), -1),
        text_tokens_seen=torch.zeros(1, dtype=torch.long),
        turn_text_tokens_seen=torch.zeros(1, dtype=torch.long),
        cache_seq_len=0,
        all_predictions=[],
        all_phoneme_predictions=[],
    )

    def audio_to_codes(audio, lengths):
        frames = audio.size(-1) // samples_per_frame
        codes = torch.arange(11, 11 + frames).view(1, 1, frames)
        return codes, torch.tensor([frames])

    def streaming_prefill(state, text_tokens, user_audio_channel_embedding, **kwargs):
        conditioning.append(user_audio_channel_embedding.clone())
        state.cache_seq_len += text_tokens.size(1)
        state.text_tokens_seen += text_tokens.size(1)
        return state

    def streaming_step(state, text_tokens, prefill_like_step=False, user_audio_channel_embedding=None, **kwargs):
        nonlocal first_text_position, first_agent_position
        if user_audio_channel_embedding is not None:
            conditioning.append(user_audio_channel_embedding.unsqueeze(1).clone())
        if not prefill_like_step:
            if conditioning:
                first_agent_position = state.cache_seq_len
                raise GenerationStarted
            assert text_tokens.eq(0).all()
        if text_tokens.ne(0).any() and first_text_position is None:
            first_text_position = state.cache_seq_len
        state.cache_seq_len += 1
        state.text_tokens_seen += 1
        state.turn_text_tokens_seen += 1
        return state, None, None

    model = SimpleNamespace(
        cfg=OmegaConf.create({"model_type": model_type, "condition_on_user_speech": True}),
        device=torch.device("cpu"),
        tokenizer=SimpleNamespace(encode=lambda *args, **kwargs: [1]),
        text_conditioning_tokenizer_name="bpe",
        _codec_sil_codes_buffer=torch.zeros(1, 1, 1, dtype=torch.long),
        _codec_helper=SimpleNamespace(audio_to_codes=audio_to_codes),
        _codec_converter=None,
        audio_bos_id=bos_id,
        audio_eos_id=eos_id,
        eos_id=3,
        pad_id=0,
        codec_model_samples_per_frame=samples_per_frame,
        frame_stacking_factor=1,
        num_audio_codebooks=1,
        stack_codes=lambda *args: NemotronTTSBase.stack_codes(None, *args),
        embed_audio_tokens=lambda codes: codes.transpose(1, 2).float(),
        streaming_init=lambda **kwargs: state,
        streaming_prefill=streaming_prefill,
        streaming_step=streaming_step,
    )
    runner = EasyMagpieMultiturnUserAudioInferenceRunner(
        model, EasyMagpieMultiturnUserAudioInferenceConfig(batch_size=1)
    )
    batch = {
        "context_audio": torch.zeros(1, 8),
        "context_audio_lengths": torch.tensor([8]),
        "languages": ["en"],
        "batched_turns": [torch.tensor([[1, 2, 3]])],
        "batched_turn_lens": [torch.tensor([3])],
        "valid_turn_masks": [torch.tensor([True])],
        "user_audio_turns": [torch.zeros(1, user_audio_frames * samples_per_frame)],
        "user_audio_turns_lens": [torch.tensor([user_audio_frames * samples_per_frame])],
    }

    with pytest.raises(GenerationStarted):
        runner._run_multiturn_generation(batch)

    # stack_codes does not add BOS/EOS. Mirror training's edge-frame removal, restoration,
    # and one-frame input shift on the original user-audio timeline.
    real_frames = max(delay, user_audio_frames)
    raw_codes = torch.arange(11, 11 + real_frames).float()
    if model_type == "v2":
        restored = torch.zeros(real_frames)
        restored[: real_frames - 2] = raw_codes[1:-1]
        expected = torch.cat([torch.zeros(1), restored])[:real_frames]
        assert first_text_position == real_frames
        assert first_agent_position == real_frames + delay
    else:
        expected = torch.cat([torch.zeros(1), raw_codes])
        assert first_text_position == real_frames + 1 - delay
        assert first_agent_position == real_frames + 1
    torch.testing.assert_close(torch.cat(conditioning, dim=1), expected.view(1, -1, 1))


@pytest.mark.unit
@pytest.mark.parametrize("probability", [0.0, 1.0])
def test_multiturn_saved_manifest_separates_model_input_from_metric_reference(tmp_path, monkeypatch, probability):
    raw_text = ["July 15th", "$10"]
    normalized_text = ["july fifteenth", "ten dollars"]
    record = {"text": raw_text, "normalized_text": normalized_text}
    dataset, model, _ = _multiturn_text_dataset(
        tmp_path, monkeypatch, record, load_normalized_text_percent=probability
    )
    runner = EasyMagpieMultiturnUserAudioInferenceRunner(
        model, EasyMagpieMultiturnUserAudioInferenceConfig(batch_size=1, save_debug_multiturn_audio=False)
    )
    monkeypatch.setattr(
        runner,
        "_run_multiturn_generation",
        lambda batch: (
            SimpleNamespace(audio=torch.zeros(1, 16), audio_len=torch.tensor([16])),
            [(0, 0, 8), (1, 8, 16)],
            [],
            0,
            None,
        ),
    )

    runner.run_inference_on_dataset(
        dataset,
        str(tmp_path / "generated"),
        manifest_records=[record],
        audio_base_dir=str(tmp_path),
        save_predicted_codes=False,
    )

    expected = normalized_text if probability == 1.0 else raw_text
    saved = [json.loads(line) for line in Path(runner.evaluation_manifest_path).read_text().splitlines()]
    assert [item["text"] for item in saved] == expected
    assert [item["original_text"] for item in saved] == raw_text
    assert [item["normalized_text"] for item in saved] == normalized_text
    assert [_get_record_texts(item)[2] for item in saved] == normalized_text
    assert dataset.records[0] == record


@pytest.mark.unit
@pytest.mark.parametrize("selected_text", ["July 15th", "july fifteenth"])
def test_singleturn_saved_manifest_separates_model_input_from_metric_reference(tmp_path, selected_text):
    class SelectedTextDataset(torch.utils.data.Dataset):
        data_samples = [SimpleNamespace(text=selected_text)]

        def __len__(self):
            return 1

        def __getitem__(self, index):
            return {}

        def collate_fn(self, batch):
            return {}

    source_record = {"text": "July 15th", "normalized_text": "july fifteenth"}
    output = SimpleNamespace(
        predicted_audio=torch.zeros(1, 8),
        predicted_audio_lens=torch.tensor([8]),
        predicted_codes=None,
        predicted_codes_lens=None,
        rtf_metrics={},
    )
    model = SimpleNamespace(tokenizer=None, sample_rate=8000, infer_batch=lambda *args, **kwargs: output)
    runner = EasyMagpieInferenceRunner(model, EasyMagpieInferenceConfig(batch_size=1))

    runner.run_inference_on_dataset(
        SelectedTextDataset(),
        str(tmp_path / "generated"),
        manifest_records=[source_record],
        audio_base_dir=str(tmp_path),
        save_context_audio=False,
        save_predicted_codes=False,
    )

    saved = json.loads(Path(runner.evaluation_manifest_path).read_text())
    assert _get_record_texts(saved) == (selected_text, "july fifteenth", "july fifteenth")
    assert saved["original_text"] == "July 15th"
    assert runner.evaluation_audio_dir == str(tmp_path)
    assert source_record == {"text": "July 15th", "normalized_text": "july fifteenth"}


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


@pytest.mark.unit
@pytest.mark.parametrize(
    "model_cfg,expected_class",
    [
        (OmegaConf.create({}), EasyMagpieTTSInferenceModel),
        (OmegaConf.create({"model_type": "v1"}), EasyMagpieTTSInferenceModel),
        (OmegaConf.create({"model_type": "v2"}), NemotronTTSBase),
    ],
)
def test_select_easy_magpie_model_class(model_cfg, expected_class):
    assert select_easy_magpie_model_class(model_cfg) is expected_class


@pytest.mark.unit
def test_select_easy_magpie_model_class_rejects_unknown_type():
    with pytest.raises(ValueError, match="Unsupported model_type"):
        select_easy_magpie_model_class(OmegaConf.create({"model_type": "v3"}))


@pytest.mark.unit
@pytest.mark.parametrize("load_mode", ["checkpoint", "nemo"])
@pytest.mark.parametrize(
    "overrides,expected_v1,expected_v2",
    [
        ([], (300, 0.7, 80, 2.5, False), (300, 0.5, 10, 2.5, False)),
        (["--use_cfg"], (300, 0.7, 80, 2.5, True), (300, 0.5, 10, 2.5, True)),
        (
            ["--temperature", "0", "--topk", "17"],
            (300, 0.0, 17, 2.5, False),
            (300, 0.0, 17, 2.5, False),
        ),
    ],
)
def test_easy_magpie_cli_selects_defaults_per_model(monkeypatch, load_mode, overrides, expected_v1, expected_v2):
    configs = []

    def load_model(config):
        version = Path(config.nemo_file or config.hparams_file).stem
        model_cfg = {} if version == "legacy" else {"model_type": version}
        return SimpleNamespace(cfg=OmegaConf.create(model_cfg)), version

    def capture_inference(**kwargs):
        configs.append(kwargs["inference_config"])
        return None, None

    monkeypatch.setattr(f"{EXAMPLE_MODULE}.load_evalset_config", lambda **kwargs: {})
    monkeypatch.setattr(f"{EXAMPLE_MODULE}.load_easy_magpie_model", load_model)
    monkeypatch.setattr(f"{EXAMPLE_MODULE}.log_model_architecture_summary", lambda model: ("", {}))
    monkeypatch.setattr(f"{EXAMPLE_MODULE}._select_runner_cls", lambda args: lambda model, config: None)
    monkeypatch.setattr(f"{EXAMPLE_MODULE}.run_inference_and_evaluation", capture_inference)

    versions = ["v2", "v1", "legacy", "v2"]
    if load_mode == "checkpoint":
        model_args = [
            "--hparams_files", ",".join(f"{v}.yaml" for v in versions),
            "--checkpoint_files", ",".join(f"{v}.ckpt" for v in versions),
        ]  # fmt: skip
    else:
        model_args = ["--nemo_files", ",".join(f"{v}.nemo" for v in versions)]

    magpietts_inference_main(
        [
            "--model_type", "easy_magpie",
            "--codecmodel_path", "codec.nemo",
            "--datasets_json_path", "evalsets.json",
            "--out_dir", "unused",
        ] + model_args + overrides
    )  # fmt: skip

    assert len(configs) == len(versions)
    for version, config, expected in zip(versions, configs, [expected_v2, expected_v1, expected_v1, expected_v2]):
        params = config.model_inference_parameters
        expected_cls = easymagpie_inference_parameters_v2 if version == "v2" else easymagpie_inference_parameters_v1
        assert type(params) is expected_cls
        assert (
            params.max_decoder_steps,
            params.temperature,
            params.topk,
            params.cfg_scale,
            config.use_cfg,
        ) == expected


@pytest.mark.unit
def test_load_easy_magpie_model_selects_v2_for_nemo_archive(tmp_path, monkeypatch):
    model_cfg = OmegaConf.create({"model_type": "v2", "target": "training.Model"})
    restored = []

    class FakeModel:
        def to(self, device):
            return self

        def eval(self):
            return self

        def float(self):
            return self

    def read_config(cls, restore_path, return_config=False, **kwargs):
        assert return_config
        return model_cfg

    def restore_v2(cls, restore_path, override_config_path=None, **kwargs):
        restored.append((restore_path, override_config_path))
        return FakeModel()

    monkeypatch.setattr(EasyMagpieTTSInferenceModel, "restore_from", classmethod(read_config))
    monkeypatch.setattr(NemotronTTSBase, "restore_from", classmethod(restore_v2))

    nemo_file = tmp_path / "model.nemo"
    model, checkpoint_name = load_easy_magpie_model(
        ModelLoadConfig(nemo_file=str(nemo_file)),
        device="cpu",
    )

    assert isinstance(model, FakeModel)
    assert checkpoint_name == "model"
    assert len(restored) == 1
    assert restored[0][0] == str(nemo_file)
    expected_target = f'{NemotronTTSBase.__module__}.{NemotronTTSBase.__name__}'
    assert restored[0][1].target == expected_target


@pytest.mark.unit
def test_nemotron_tts_v2_infer_batch_accepts_compatibility_kwargs():
    parameters = inspect.signature(NemotronTTSBase.infer_batch).parameters
    assert 'use_local_transformer_for_inference' not in parameters
    assert parameters['kwargs'].kind is inspect.Parameter.VAR_KEYWORD


class _FakeRunner:
    def __init__(self):
        self.dataset_metadata = []

    def create_dataset(self, dataset_meta):
        self.dataset_metadata.append(dataset_meta)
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
            "load_normalized_text_percent": 0.0,
        },
        # Brackets are non-verbal tags: stripping is enabled by this entry alone.
        "tags": {
            "manifest_path": str(manifest),
            "audio_dir": str(tmp_path),
            "strip_text_annotations_for_metrics": True,
            "load_normalized_text_percent": 1.0,
        },
    }

    runner = _FakeRunner()
    cer, ssim = run_inference_and_evaluation(
        runner=runner,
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
    assert runner.dataset_metadata[0]["emphasis"]["load_normalized_text_percent"] == 0.0
    assert runner.dataset_metadata[1]["tags"]["load_normalized_text_percent"] == 1.0
    assert (cer, ssim) == (0.0, 1.0)


def _singleturn_inference_fixture(tmp_path, monkeypatch, num_samples):
    seen = []
    records = []
    selected_texts = []
    for i in range(num_samples):
        records.append(
            {
                "text": f"raw {i}",
                "normalized_text": f"normalized {i}",
                "audio_filepath": f"target_{i}.wav",
                "context_audio_filepath": f"context_{i}.wav" if i % 2 == 0 else None,
            }
        )
        selected_texts.append(f"normalized {i}" if i % 2 else f"raw {i}")
        (tmp_path / f"target_{i}.wav").write_bytes(f"target {i}".encode())
        (tmp_path / f"context_{i}.wav").write_bytes(f"context {i}".encode())

    class Dataset(torch.utils.data.Dataset):
        data_samples = [SimpleNamespace(text=text) for text in selected_texts]

        def __len__(self):
            return num_samples

        def __getitem__(self, idx):
            return idx

        def collate_fn(self, batch):
            return {"text": torch.tensor(batch).unsqueeze(1), "text_lens": torch.ones(len(batch), dtype=torch.long)}

    def infer(batch, **kwargs):
        indices = batch["text"][:, 0]
        seen.extend(indices.tolist())
        return SimpleNamespace(
            predicted_audio=indices[:, None].float().expand(-1, 8) / 10,
            predicted_audio_lens=torch.full((len(indices),), 8),
            predicted_codes=indices[:, None, None].expand(-1, 1, 2),
            predicted_codes_lens=torch.full((len(indices),), 2),
            rtf_metrics={},
            timestamps=[{} for _ in indices],
        )

    def save_timestamps(audio_path, trace, **kwargs):
        path = Path(audio_path).with_suffix(".timestamps.json")
        path.write_text(json.dumps({"predicted_audio_filepath": audio_path, "text": kwargs["expected_input_text"]}))
        return str(path.resolve())

    monkeypatch.setattr(f"{INFERENCE_MODULE}.save_token_timestamps", save_timestamps)
    monkeypatch.setattr(EasyMagpieInferenceRunner, "_batch_to_cuda", staticmethod(lambda batch: batch))
    model = SimpleNamespace(
        tokenizer=None, sample_rate=8000, bos_id=99, infer_batch=infer, configure_timestamps=lambda **kwargs: None
    )
    return Dataset, model, records, selected_texts, seen


@pytest.mark.unit
@pytest.mark.parametrize("num_samples,world_size", [(5, 3), (2, 4)])
@pytest.mark.parametrize("save_context_audio", [False, True])
def test_singleturn_shards_and_merges_every_sample_once(
    tmp_path, monkeypatch, num_samples, world_size, save_context_audio
):
    Dataset, model, records, selected_texts, seen = _singleturn_inference_fixture(tmp_path, monkeypatch, num_samples)
    output_dir = tmp_path / "generated"
    for rank in range(world_size):
        runner = EasyMagpieInferenceRunner(model, EasyMagpieInferenceConfig(batch_size=2, save_timestamps=True))
        runner.set_distributed_context(rank, world_size)
        rank_dir = output_dir / f"rank_{rank:04d}"
        runner.run_inference_on_dataset(
            Dataset(),
            str(rank_dir),
            manifest_records=records,
            audio_base_dir=str(tmp_path),
            save_context_audio=save_context_audio,
            save_predicted_codes=True,
        )
        saved = [json.loads(line) for line in Path(runner.evaluation_manifest_path).read_text().splitlines()]
        expected_indices = list(range(rank, num_samples, world_size))
        assert [row["source_sample_idx"] for row in saved] == expected_indices
        assert [row["text"] for row in saved] == [selected_texts[i] for i in expected_indices]
        assert len(list(rank_dir.glob("predicted_audio_*.wav"))) == len(expected_indices)
        for local_idx, (source_idx, row) in enumerate(zip(expected_indices, saved)):
            assert _get_record_texts(row) == (
                selected_texts[source_idx],
                f"normalized {source_idx}",
                f"normalized {source_idx}",
            )
            assert row["original_text"] == f"raw {source_idx}"
            assert torch.load(rank_dir / f"predicted_codes_{local_idx}.pt", weights_only=True).eq(source_idx).all()
            timestamp = json.loads(Path(row["timestamps_filepath"]).read_text())
            assert timestamp["text"] == selected_texts[source_idx]
            assert timestamp["predicted_audio_filepath"] == row["predicted_audio_filepath"]

    assert sorted(seen) == list(range(num_samples))
    assert [record["text"] for record in records] == [f"raw {i}" for i in range(num_samples)]

    merged_path = inference_utils._merge_rank_outputs(
        str(output_dir),
        world_size,
        save_predicted_codes=True,
        manifest_name=Path(runner.evaluation_manifest_path).name,
        expected_samples=num_samples,
    )
    merged = [json.loads(line) for line in Path(merged_path).read_text().splitlines()]
    assert [row["source_sample_idx"] for row in merged] == list(range(num_samples))
    assert [row["text"] for row in merged] == selected_texts
    for i, row in enumerate(merged):
        assert torch.load(output_dir / f"predicted_codes_{i}.pt", weights_only=True).eq(i).all()
        assert (output_dir / row["audio_filepath"]).read_bytes() == f"target {i}".encode()
        if i % 2 == 0:
            assert (output_dir / row["context_audio_filepath"]).read_bytes() == f"context {i}".encode()
        else:
            assert row["context_audio_filepath"] is None
        assert row["predicted_audio_filepath"] == str((output_dir / f"predicted_audio_{i}.wav").resolve())
        timestamp = json.loads(Path(row["timestamps_filepath"]).read_text())
        assert timestamp["text"] == selected_texts[i]
        assert timestamp["predicted_audio_filepath"] == str((output_dir / f"predicted_audio_{i}.wav").resolve())


@pytest.mark.unit
@pytest.mark.parametrize("rank", [0, 1])
def test_distributed_singleturn_evaluates_only_on_rank_zero(tmp_path, monkeypatch, rank):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({"text": "Hello.", "audio_filepath": "target.wav"}) + "\n")
    inference_config = EasyMagpieInferenceConfig(batch_size=1, save_timestamps=True)
    runner = EasyMagpieInferenceRunner(
        SimpleNamespace(tokenizer=None, configure_timestamps=lambda **kwargs: None), inference_config
    )
    inference_calls, merge_calls, evaluation_calls = [], [], []
    monkeypatch.setattr(f"{EXAMPLE_MODULE}._get_torchrun_rank_info", lambda: (rank, 2, rank))
    monkeypatch.setattr(runner, "create_dataset", lambda meta: [0])

    def infer(**kwargs):
        inference_calls.append(kwargs)
        runner.evaluation_manifest_path = str(Path(kwargs["output_dir"]) / "evaluation_manifest.jsonl")
        return [], [], []

    def merge(*args, **kwargs):
        merge_calls.append((args, kwargs))
        return str(manifest)

    def evaluate(**kwargs):
        evaluation_calls.append(kwargs)
        return {"cer_cumulative": 0.0, "ssim_pred_context_avg": 1.0}, [{"cer": 0.0}]

    monkeypatch.setattr(runner, "run_inference_on_dataset", infer)
    monkeypatch.setattr(f"{EXAMPLE_MODULE}._wait_for_rank_manifests", lambda *args, **kwargs: None)
    monkeypatch.setattr(f"{EXAMPLE_MODULE}._merge_rank_outputs", merge)
    monkeypatch.setattr(f"{EXAMPLE_MODULE}.evaluate_generated_audio_dir", evaluate)
    for name in ("create_violin_plot", "append_metrics_to_csv", "write_csv_header_if_needed"):
        monkeypatch.setattr(f"{EXAMPLE_MODULE}.{name}", lambda *args, **kwargs: None)

    result = run_inference_and_evaluation(
        runner,
        "test",
        inference_config,
        EvaluationConfig(with_fcd=False, with_utmosv2=False),
        {"ds": {"manifest_path": str(manifest), "audio_dir": str(tmp_path)}},
        ["ds"],
        str(tmp_path / "out"),
        {},
        "",
    )

    assert len(inference_calls) == 1
    assert Path(inference_calls[0]["output_dir"]).name == f"rank_{rank:04d}"
    assert len(merge_calls) == len(evaluation_calls) == (1 if rank == 0 else 0)
    assert result == ((0.0, 1.0) if rank == 0 else (None, None))
    if rank == 0:
        assert runner.timestamp_manifest_path == runner.evaluation_manifest_path


@pytest.mark.unit
@pytest.mark.parametrize("multiturn", [False, True])
@pytest.mark.parametrize("decode_batch_size", [None, 0, 1, -1])
def test_codec_decode_batch_size_cli_and_runner_override(multiturn, decode_batch_size):
    from examples.tts.magpietts_inference import create_argument_parser

    mode = "multiturn_user_audio" if multiturn else "single_turn"
    argv = [
        "--model_type",
        "easy_magpie",
        "--easy_magpie_inference_mode",
        mode,
        "--batch_size",
        "1",
        "--codecmodel_path",
        "codec.nemo",
        "--datasets_json_path",
        "datasets.json",
        "--out_dir",
        "out",
    ]
    if decode_batch_size is not None:
        argv += ["--codec_decode_batch_size", str(decode_batch_size)]
    args = create_argument_parser().parse_args(argv)
    config = inference_utils._build_easy_magpie_config(args)
    model = SimpleNamespace(tokenizer=None, _codec_helper=SimpleNamespace(decode_batch_size=7))
    runner_cls = EasyMagpieMultiturnUserAudioInferenceRunner if multiturn else EasyMagpieInferenceRunner
    assert config.codec_decode_batch_size == decode_batch_size
    if decode_batch_size == -1:
        with pytest.raises(ValueError, match="non-negative"):
            runner_cls(model, config)
    else:
        runner_cls(model, config)
        assert model._codec_helper.decode_batch_size == (7 if decode_batch_size is None else decode_batch_size)


@pytest.mark.unit
@pytest.mark.parametrize(
    "version,load_mode,device",
    [("v1", "nemo", "cpu"), ("v2", "nemo", "cuda"), ("v1", "checkpoint", "cuda:5"), ("v2", "checkpoint", "cpu")],
)
def test_easy_magpie_loader_pins_weight_restoration_to_selected_device(
    tmp_path, monkeypatch, version, load_mode, device
):
    expected_device = torch.device("cuda:3" if device == "cuda" else device)
    mapped_devices, moved_devices, selected_versions = [], [], []
    model_cfg = OmegaConf.create({"model_type": version})
    monkeypatch.setattr(inference_utils.torch.cuda, "current_device", lambda: 3)

    class FakeModel:
        def __init__(self, cfg=None):
            self.cfg = cfg

        def to(self, target):
            moved_devices.append(target)
            return self

        def eval(self):
            return self

        def float(self):
            return self

        def load_state_dict(self, state):
            assert state == {}

        @classmethod
        def restore_from(cls, path, **kwargs):
            mapped_devices.append(kwargs["map_location"])
            return cls()

    def read_config(cls, path, **kwargs):
        assert kwargs["return_config"]
        mapped_devices.append(kwargs["map_location"])
        return model_cfg

    def select_model(cfg):
        selected_versions.append(cfg.model_type)
        return FakeModel

    def load_weights(path, **kwargs):
        mapped_devices.append(kwargs["map_location"])
        return {"state_dict": {}}

    monkeypatch.setattr(EasyMagpieTTSInferenceModel, "restore_from", classmethod(read_config))
    monkeypatch.setattr(inference_utils, "select_easy_magpie_model_class", select_model)
    monkeypatch.setattr(inference_utils.torch, "load", load_weights)
    if load_mode == "checkpoint":
        hparams = tmp_path / "model.yaml"
        OmegaConf.save(model_cfg, hparams)
        config = ModelLoadConfig(hparams_file=str(hparams), checkpoint_file="model.ckpt")
    else:
        config = ModelLoadConfig(nemo_file="model.nemo")

    model, _ = load_easy_magpie_model(config, device=device)

    assert isinstance(model, FakeModel)
    assert selected_versions == [version]
    assert mapped_devices == [expected_device] * (2 if load_mode == "nemo" else 1)
    assert moved_devices == [expected_device]


@pytest.mark.unit
@pytest.mark.parametrize("source_indices", [[0, 0], [0]])
def test_merge_rejects_duplicate_or_missing_samples_before_removing_outputs(tmp_path, source_indices):
    sentinel = tmp_path / "predicted_audio_99.wav"
    sentinel.write_bytes(b"previous successful output")
    for rank in range(2):
        rank_dir = tmp_path / f"rank_{rank:04d}"
        rank_dir.mkdir()
        records = [{"source_sample_idx": source_indices[rank]}] if rank < len(source_indices) else []
        (rank_dir / "evaluation_manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))

    with pytest.raises(ValueError, match="every source sample"):
        inference_utils._merge_rank_outputs(str(tmp_path), 2, save_predicted_codes=False, expected_samples=2)

    assert sentinel.read_bytes() == b"previous successful output"


@pytest.mark.unit
def test_generic_merge_preserves_multiturn_records_and_accepts_empty_ranks(tmp_path):
    template = "multiturn_user_audio_turn_manifest_rank{rank:04d}.jsonl"
    for rank, turns in [(0, [0, 1]), (1, []), (2, [0])]:
        rank_dir = tmp_path / f"rank_{rank:04d}"
        rank_dir.mkdir()
        records = []
        for local_idx, turn in enumerate(turns):
            for prefix in ("predicted_audio", "target_audio", "context_audio"):
                (rank_dir / f"{prefix}_{local_idx}.wav").write_bytes(f"{prefix} {rank} {turn}".encode())
            records.append(
                {
                    "source_sample_idx": rank,
                    "turn_id": turn,
                    "text": f"raw {rank} {turn}",
                    "normalized_text": f"normalized {rank} {turn}",
                    "audio_filepath": f"target_audio_{local_idx}.wav",
                    "context_audio_filepath": f"context_audio_{local_idx}.wav",
                }
            )
        (rank_dir / template.format(rank=rank)).write_text("".join(json.dumps(row) + "\n" for row in records))

    inference_utils._wait_for_rank_manifests(str(tmp_path), 3, template, timeout_sec=1)
    merged_path = inference_utils._merge_rank_outputs(str(tmp_path), 3, False, manifest_name=template)
    rows = [json.loads(line) for line in Path(merged_path).read_text().splitlines()]

    assert [(row["source_sample_idx"], row["turn_id"]) for row in rows] == [(0, 0), (0, 1), (2, 0)]
    for index, row in enumerate(rows):
        rank, turn = row["source_sample_idx"], row["turn_id"]
        assert _get_record_texts(row) == (
            f"raw {rank} {turn}",
            f"normalized {rank} {turn}",
            f"normalized {rank} {turn}",
        )
        for prefix, key in [("target_audio", "audio_filepath"), ("context_audio", "context_audio_filepath")]:
            assert (tmp_path / row[key]).read_bytes() == f"{prefix} {rank} {turn}".encode()
        assert (tmp_path / f"predicted_audio_{index}.wav").read_bytes() == f"predicted_audio {rank} {turn}".encode()
