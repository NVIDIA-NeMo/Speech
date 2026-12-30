# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the 1D and 2D CLI paths in each functional job with one set of NeMo imports."""

import json
import os
import runpy
import sys
from pathlib import Path

import pytest
import yaml

DATA = Path(os.environ.get("NEMO_TEST_DATA", "/home/TestData"))
TOKENIZER = DATA / "asr_tokenizers/canary/en/tokenizer_spe_bpe_v1024_max_4/tokenizer.model"
pytestmark = pytest.mark.integration


@pytest.mark.parametrize("two_dimensional", [False, True], ids=["1d", "2d"])
def test_estimate_duration_bins(two_dimensional, monkeypatch, capsys):
    if two_dimensional:
        script = "scripts/speech_recognition/estimate_duration_bins_2d.py"
        args = [str(DATA / "an4_dataset/an4_train_lang.json"), "--tokenizer", str(TOKENIZER)]
    else:
        script = "scripts/speech_recognition/estimate_duration_bins.py"
        args = [str(DATA / "an4_dataset/an4_train.json")]
    _check_bins(script, args, two_dimensional, monkeypatch, capsys)


@pytest.mark.parametrize("two_dimensional", [False, True], ids=["1d", "2d"])
def test_estimate_token_bins(two_dimensional, monkeypatch, capsys, tmp_path):
    config = tmp_path / "input.yaml"
    manifest = DATA / "an4_dataset/an4_train_lang.json"
    config.write_text(yaml.safe_dump([{"type": "lhotse_as_conversation", "manifest_filepath": str(manifest)}]))
    args = [
        str(config),
        "--tokenizer",
        str(TOKENIZER),
        "--prompt-format",
        "plain",
        "--audio-locator-tag",
        "<|audioplaceholder|>",
    ]
    _check_bins("scripts/speechlm2/estimate_token_bins.py", args, two_dimensional, monkeypatch, capsys)


def _check_bins(script, args, two_dimensional, monkeypatch, capsys):
    argv = [script, *args, "--buckets", "5"]
    if two_dimensional:
        argv.extend(["--sub-buckets", "2"])
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(script, run_name="__main__")

    output = capsys.readouterr().out
    lines = [line.strip() for line in output.splitlines() if line.strip().startswith("bucket_duration_bins=")]
    assert len(lines) == 1, output
    bins = json.loads(lines[0].split("=", 1)[1])
    assert bins and bins == sorted(bins)
    if two_dimensional:
        assert all(len(pair) == 2 and pair[0] > 0 and pair[1] > 0 for pair in bins)
    else:
        assert all(limit > 0 for limit in bins)
