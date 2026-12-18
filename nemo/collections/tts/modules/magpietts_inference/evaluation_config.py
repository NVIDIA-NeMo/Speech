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
Evaluation configuration for MagpieTTS inference: the ``EvaluationConfig`` dataclass and the helpers that validate and
apply the per-dataset overrides of an evalset config entry.

This module has no heavy dependencies so that both ``evaluation`` and ``evaluate_generated_audio`` can import it
without an import cycle.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

# Supported ASR backends: the values of --asr_model_type and of the "type" field of an evalset "asr_model" entry.
ASR_MODEL_TYPES = ("nemo", "nemo_with_prompt", "whisper")
# Keys of an evalset config entry that the inference/evaluation scripts read. Any other key is rejected, so that a
# misspelled override (e.g. "langauge") cannot silently leave the default or CLI-level value in force;
# training-only DatasetMeta fields such as "feature_dir" or "sample_weight" do not belong in an evaluation config.
EVALSET_ENTRY_KEYS = frozenset(
    {
        "manifest_path",
        "audio_dir",
        "tokenizer_names",
        "language",
        "asr_model",
        "strip_text_annotations_for_metrics",
        "precomputed_context_audio_embedding_key",
        "load_normalized_text_percent",
    }
)


@dataclass
class EvaluationConfig:
    """Configuration for audio quality evaluation.

    Attributes:
        sv_model: Speaker verification model type ("titanet" or "wavlm").
        asr_model_name: ASR model for transcription (e.g., "nvidia/parakeet-tdt-1.1b").
        asr_model_type: ASR backend for ``asr_model_name``; one of ``ASR_MODEL_TYPES`` ("nemo", "nemo_with_prompt"
            or "whisper").
        eou_model_name: Hugging Face model id or local path to the EoU model.
        language: Language code for transcription (e.g., "en").
        with_utmosv2: Whether to compute UTMOSv2 (Mean Opinion Score) metrics.
        with_fcd: Whether to compute Frechet Codec Distance metric.
        codec_model_path: Path to the audio codec model. Required when ``with_fcd`` is True
            (``evaluate_generated_audio_dir`` raises otherwise); set ``with_fcd=False`` to skip the Frechet Codec
            Distance metric.
        with_prosody_metrics: Whether to compute ESIM/EMS plus pitch,
            intensity, and speech-rate distance metrics.
        with_timestamp_metrics: Score original-score word lattice coverage and raw CTC boundary errors.
        timestamp_aligner_path: Local Nemotron 3.5 Transcribe snapshot for forced alignment.
        timestamp_aligner_batch_size: Maximum number of generated waveforms per reference batch.
        prosody_model_size: Emotion encoder size ("small" or "large").
        strip_text_annotations_for_metrics: Whether to strip annotation/control markers (``<tag>``, ``{tag}``,
            ``[tag]``, ``--``, ``...``, ``*``) from reference and ASR hypothesis text before text metrics.
            Square-bracket spans are removed WITH their content, so enable this only for datasets whose brackets
            are non-verbal tags such as ``[breath]`` (``"strip_text_annotations_for_metrics": true`` in the evalset
            entry, see ``resolve_evaluation_config_for_dataset``); datasets that mark emphasized spoken words as
            ``[word]`` must leave it off. When evalset entries are resolved with
            ``resolve_evaluation_config_for_dataset``, leave this ``False`` and set the key per entry; ``True``
            there asserts that every dataset strips, and an entry that omits the key or sets it to ``false``
            raises.
        device: Device to use for running models used during evaluation.
        asr_batch_size: Batch size for ASR transcription.
        eou_batch_size: Batch size for EoU classification.
    """

    sv_model: str = "titanet"
    asr_model_name: str = "nvidia/parakeet-tdt-1.1b"
    asr_model_type: str = "nemo"
    eou_model_name: str = "facebook/wav2vec2-base-960h"
    language: str = "en"
    with_utmosv2: bool = True
    with_fcd: bool = True
    codec_model_path: str = None
    with_timestamp_metrics: bool = False
    timestamp_aligner_path: Optional[str] = None
    timestamp_aligner_batch_size: int = 4
    with_prosody_metrics: bool = False
    prosody_model_size: str = "small"
    strip_text_annotations_for_metrics: bool = False
    device: str = "cuda"
    asr_batch_size: int = 32
    eou_batch_size: int = 32


def validate_evalset_entry(info: dict, dataset_name: Optional[str] = None) -> None:
    """Validate the optional per-dataset evaluation overrides of one evalset config entry.

    Recognized optional keys and their required types:

    - ``load_normalized_text_percent``: probability in ``[0, 1]`` of using normalized text as model input.
    - ``language``: non-empty string without surrounding whitespace (remove the key to use the CLI-level language).
    - ``asr_model``: ``{"name": <model name or .nemo path>, "type": <one of ASR_MODEL_TYPES>}``.
    - ``strip_text_annotations_for_metrics``: JSON boolean.
    - ``precomputed_context_audio_embedding_key``: non-empty embedding-table key; ``__zero__`` selects empty audio context.

    Absent keys are fine. A JSON ``null`` is rejected like any other wrong type, so that a broken override cannot
    silently fall back to the default or CLI-level value. Used by ``load_evalset_config``
    (``evaluate_generated_audio.py``) and by ``resolve_evaluation_config_for_dataset``.

    Args:
        info: One entry of the evalset config.
        dataset_name: Dataset name used to prefix error messages, if known.

    Raises:
        ValueError: If a recognized key has a malformed value.
    """
    prefix = f"Dataset {dataset_name}: " if dataset_name is not None else "Evalset entry: "
    if "load_normalized_text_percent" in info:
        value = info["load_normalized_text_percent"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{prefix}'load_normalized_text_percent' must be a number in [0, 1], got {value!r}.")
    if "precomputed_context_audio_embedding_key" in info:
        value = info["precomputed_context_audio_embedding_key"]
        if not isinstance(value, str) or not value or value != value.strip():
            raise ValueError(f"{prefix}'precomputed_context_audio_embedding_key' must be a non-empty string.")
    if "strip_text_annotations_for_metrics" in info:
        value = info["strip_text_annotations_for_metrics"]
        if not isinstance(value, bool):
            raise ValueError(
                f"{prefix}'strip_text_annotations_for_metrics' must be a JSON boolean (true/false), got {value!r}."
            )
    if "language" in info:
        value = info["language"]
        if not isinstance(value, str) or not value or value != value.strip():
            raise ValueError(
                f"{prefix}'language' must be a non-empty string without surrounding whitespace, such as \"en\" "
                f"(remove the key to use the CLI-level language), got {value!r}."
            )
    if "asr_model" in info:
        value = info["asr_model"]
        if (
            not isinstance(value, dict)
            or not isinstance(value.get("name"), str)
            or not value["name"].strip()
            or value.get("type") not in ASR_MODEL_TYPES
        ):
            types = ", ".join(ASR_MODEL_TYPES)
            raise ValueError(
                f"{prefix}'asr_model' must be an object "
                f"{{\"name\": <model name or .nemo path>, \"type\": <{types}>}}, got {value!r}."
            )


def resolve_evaluation_config_for_dataset(eval_config: EvaluationConfig, dataset_meta: dict) -> EvaluationConfig:
    """Return a copy of ``eval_config`` with the per-dataset overrides of one evalset config entry applied.

    Recognized optional keys of an evalset config entry:

    - ``asr_model``: ``{"name": ..., "type": ...}`` overriding ``asr_model_name`` and ``asr_model_type``.
    - ``language``: overrides ``language``.
    - ``strip_text_annotations_for_metrics``: JSON boolean; the per-dataset switch for stripping annotation markers
      from the CER/WER reference. ``examples/tts/magpietts_inference.py`` leaves
      ``eval_config.strip_text_annotations_for_metrics`` at ``False``, so its entries decide: absent means off.
      A library caller may set it ``True`` only as an assertion that every dataset strips; an entry that omits the
      key or sets it to ``false`` then raises, so a run-level value never silently decides for a dataset. Set the
      key to ``true`` for datasets whose brackets are non-verbal tags such as ``[breath]``; leave it off for
      datasets whose square brackets mark emphasized *spoken* words (e.g. ``"[You] want to ski"``), so those words
      stay in the reference.

    Absent keys keep the value from ``eval_config`` (for the strip key only while that value is ``False``, see
    above). ``eval_config`` itself is not mutated.

    Args:
        eval_config: CLI-level evaluation configuration.
        dataset_meta: One entry of the evalset config (see ``load_evalset_config``).

    Returns:
        A new ``EvaluationConfig`` with the overrides applied.

    Raises:
        ValueError: If a recognized key is malformed (see ``validate_evalset_entry``):
            ``language`` is not a non-empty string, ``asr_model`` lacks a valid
            ``name``/``type``, or ``strip_text_annotations_for_metrics`` is not a boolean. JSON ``null`` counts as
            malformed, so a broken value never silently falls back to the default or CLI-level value. Also if
            ``eval_config`` enables stripping and the entry omits ``strip_text_annotations_for_metrics`` or sets
            it to ``false``.
    """
    validate_evalset_entry(dataset_meta)
    entry_value = dataset_meta.get("strip_text_annotations_for_metrics")  # None, True or False after validation
    if eval_config.strip_text_annotations_for_metrics and entry_value is not True:
        state = "sets it to false" if entry_value is False else "does not set it"
        where = f" for {dataset_meta['manifest_path']}" if dataset_meta.get("manifest_path") else ""
        raise ValueError(
            "strip_text_annotations_for_metrics conflict: eval_config enables stripping for every dataset, but the "
            f"evalset entry{where} {state}. Bracket meaning is a property of each dataset: set "
            '"strip_text_annotations_for_metrics": true in the entry if its brackets are non-verbal tags, or leave '
            "eval_config.strip_text_annotations_for_metrics False and set the key per entry."
        )
    overrides = {}
    if "asr_model" in dataset_meta:
        overrides["asr_model_name"] = dataset_meta["asr_model"]["name"]
        overrides["asr_model_type"] = dataset_meta["asr_model"]["type"]
    if "language" in dataset_meta:
        overrides["language"] = dataset_meta["language"]
    if "strip_text_annotations_for_metrics" in dataset_meta:
        overrides["strip_text_annotations_for_metrics"] = dataset_meta["strip_text_annotations_for_metrics"]
    return replace(eval_config, **overrides)
