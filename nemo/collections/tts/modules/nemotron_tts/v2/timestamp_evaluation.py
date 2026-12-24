# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced word timestamp records and coverage-aware metrics."""

import math
from collections import Counter

import numpy as np

from nemo.collections.tts.modules.nemotron_tts.v2.nemotron_refined_teacher import (
    timestamp_unit_spans,
    validate_teacher_units,
)

VARIANTS = ("tuned", "unadapted")


def evaluate_timestamp_batch(model, teacher, batch):
    """Align the same supplied recording independently with the readout and the teacher."""
    predictions, rejected = model.predict_timestamps(batch, include_unadapted=True)
    records, waveforms, metadata = [], [], []
    reference_indices = []
    audio_lengths = batch["audio_lens"].tolist()
    for row, turns in enumerate(model.timestamp_turn_metadata(batch)):
        for turn_index, info in enumerate(turns):
            units = [word for word, _, _ in timestamp_unit_spans(info["text"], info.get("language"))]
            begin, end = float(info["start"]), float(info["end"])
            first, last = round(begin * model.sample_rate), round(end * model.sample_rate)
            if units and 0 <= first < last <= audio_lengths[row]:
                reference_indices.append(len(records))
                waveforms.append(batch["audio"][row, first:last])
                metadata.append({**info, "timestamp_units": units})
            records.append(
                {
                    "row": row,
                    "turn_index": turn_index,
                    "text": info["text"],
                    "language": info.get("language"),
                    "duration": end - begin,
                    "unit_count": len(units),
                    "predictions": predictions.get((row, turn_index), {}),
                    "reference": [],
                    "reference_error": "invalid_audio_bounds" if units else "no_text_units",
                }
            )

    references = teacher.align_waveforms(waveforms, model.sample_rate, metadata)
    for index, info, reference in zip(reference_indices, metadata, references, strict=True):
        record = records[index]
        words = reference.get("words", [])
        record["reference_error"] = reference.get("error")
        if record["reference_error"]:
            continue
        validate_teacher_units(info, words)
        record["reference"] = [
            {"index": i, "word": word["word"], "start": word["start"], "end": word["end"]}
            for i, word in enumerate(words)
            if _valid_interval(word, record["duration"])
        ]
        if not record["reference"]:
            record["reference_error"] = "no_valid_reference_intervals"
    return records, rejected


def summarize_timestamp_evaluation(records):
    """Score occurrence-matched intervals and account for missing predictions separately."""
    counts, teacher_errors = Counter(), Counter()
    errors = {name: [] for name in VARIANTS}
    for record in records:
        counts["turns"] += 1
        counts["units"] += record["unit_count"]
        if record["reference_error"]:
            teacher_errors[record["reference_error"].split(":", 1)[0]] += 1
        reference = record["reference"]
        counts["reference_turns"] += bool(reference)
        counts["reference_words"] += len(reference)
        for name in VARIANTS:
            predicted = {word["index"]: word for word in record["predictions"].get(name, [])}
            for target in reference:
                actual = predicted.get(target["index"])
                if actual is None:
                    continue
                if actual["word"] != target["word"]:
                    raise RuntimeError(f"Timestamp units disagree at index {target['index']}.")
                errors[name].append(
                    (abs(actual["start"] - target["start"]) * 1000, abs(actual["end"] - target["end"]) * 1000)
                )

    reference_words = counts["reference_words"]
    metrics = {}
    for name in VARIANTS:
        values = np.asarray(errors[name])
        aligned = len(values)
        metrics[name] = {
            "aligned_words": aligned,
            "missing_words": reference_words - aligned,
            "percent_words_aligned": 100 * aligned / reference_words if reference_words else None,
            "start_mae_ms": float(values[:, 0].mean()) if aligned else None,
            "end_mae_ms": float(values[:, 1].mean()) if aligned else None,
            "boundary_mae_ms": float(values.mean()) if aligned else None,
            "boundary_p90_ms": float(np.quantile(values, 0.9)) if aligned else None,
        }
    return {
        "turns": counts["turns"],
        "transcript_units": counts["units"],
        "teacher_turns": counts["reference_turns"],
        "reference_words": reference_words,
        "teacher_unit_coverage_pct": 100 * reference_words / counts["units"] if counts["units"] else None,
        "teacher_errors": dict(teacher_errors),
        **metrics,
    }


def _valid_interval(word, duration):
    start, end = word["start"], word["end"]
    return math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration + 1e-6
