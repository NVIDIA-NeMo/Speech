# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from nemo.collections.tts.modules.nemotron_tts.v2.timestamp_evaluation import summarize_timestamp_evaluation
from nemo.collections.tts.modules.nemotron_tts.v2.timestamp_viterbi import decode_word_timestamps


@pytest.mark.unit
def test_viterbi_preserves_repetitions_turn_origin_and_frame_gaps():
    probabilities = torch.eye(3)[[0, 1, 0, 2]]
    centers = torch.tensor([1.05, 1.15, 1.35, 1.45], dtype=torch.float64)
    words = decode_word_timestamps(probabilities, ["go", "go"], centers, 0.1, start=1.0, end=1.45)
    assert [(word["index"], word["word"]) for word in words] == [(0, "go"), (1, "go")]
    assert (words[0]["start"], words[0]["end"]) == pytest.approx((0.1, 0.2))
    assert (words[1]["start"], words[1]["end"]) == pytest.approx((0.4, 0.45))


@pytest.mark.unit
def test_viterbi_returns_the_reachable_prefix():
    probabilities = torch.eye(3)[[1, 0]]
    centers = torch.tensor([0.05, 0.15], dtype=torch.float64)
    words = decode_word_timestamps(probabilities, ["one", "two"], centers, 0.1, start=0, end=0.2)
    assert [word["index"] for word in words] == [0]


@pytest.mark.unit
def test_boundary_summary_counts_missing_words_and_teacher_coverage():
    first = {"index": 0, "word": "go", "start": 0.1, "end": 0.2}
    second = {"index": 1, "word": "go", "start": 0.3, "end": 0.4}
    records = [
        {
            "unit_count": 2,
            "reference_error": None,
            "reference": [first, second],
            "predictions": {"tuned": [{**second, "start": 0.31, "end": 0.42}], "unadapted": []},
        },
        {"unit_count": 2, "reference_error": "no_legal_ctc_path", "reference": [], "predictions": {}},
    ]
    metrics = summarize_timestamp_evaluation(records)
    assert metrics["teacher_unit_coverage_pct"] == 50
    assert metrics["tuned"]["percent_words_aligned"] == 50
    assert metrics["tuned"]["boundary_mae_ms"] == pytest.approx(15)
    assert metrics["tuned"]["missing_words"] == 1
    assert metrics["unadapted"]["percent_words_aligned"] == 0
    assert metrics["unadapted"]["boundary_mae_ms"] is None
