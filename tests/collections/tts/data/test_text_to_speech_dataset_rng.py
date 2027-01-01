# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpointed randomness of the non-Lhotse ``MagpieTTSDataset``: restoring ``state_dict()`` reproduces its draws."""

import json
import random

import numpy as np
import pytest
import soundfile as sf
import torch

from nemo.collections.tts.data.text_to_speech_dataset import MagpieTTSDataset
from tests.collections.tts.data.test_magpietts_dataset_lhotse import (
    G2P_TEXT,
    NUM_AUDIO_CODEBOOKS,
    _cached_codes,
    _g2p_tokenizer,
)

pytestmark = pytest.mark.unit

# Match the 16 kHz SV-audio target rate (same 20 ms codec frame shift) so RNG tests avoid redundant resampling.
SAMPLE_RATE = 16000
CODEC_MODEL_SAMPLES_PER_FRAME = 320
CONTEXT_TEXT = "hello world"


RANDOM_FIELDS = {
    "cached_codes": ["tokens", "context_audio_codes"],
    "audio_file": ["tokens", "context_audio", "audio_16khz", "context_text_tokens"],
}


def _write_manifest(tmp_path, context: str) -> str:
    rng = np.random.default_rng(0)
    sf.write(str(tmp_path / "target.wav"), rng.uniform(-0.5, 0.5, SAMPLE_RATE), SAMPLE_RATE)
    entry = {"audio_filepath": "target.wav", "duration": 1.0, "text": G2P_TEXT, "tokenizer_names": ["english_phoneme"]}
    if context == "cached_codes":
        torch.save(torch.from_numpy(_cached_codes(num_frames=40)), tmp_path / "context_codes.pt")
        entry["context_audio_codes_path"] = str(tmp_path / "context_codes.pt")
    else:
        sf.write(str(tmp_path / "context.wav"), rng.uniform(-0.5, 0.5, SAMPLE_RATE), SAMPLE_RATE)
        entry.update(context_audio_filepath="context.wav", context_audio_duration=1.0, context_text=CONTEXT_TEXT)
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    return str(manifest_path)


def _make_dataset(tmp_path, manifest_path: str, context: str) -> MagpieTTSDataset:
    kwargs = dict(load_16khz_audio=False)
    if context == "audio_file":
        # Context audio file slice, 16 kHz slice for the SV model, and text-context remapping.
        kwargs.update(
            load_16khz_audio=True,
            use_text_conditioning_tokenizer=True,
            text_conditioning_tokenizer_name="english_phoneme",
            text_context_remapping={CONTEXT_TEXT: "nvidia jones airport"},
            text_context_remapping_prob=0.5,
        )
    dataset = MagpieTTSDataset(
        dataset_meta={"test": {"manifest_path": manifest_path, "audio_dir": str(tmp_path)}},
        sample_rate=SAMPLE_RATE,
        codec_model_samples_per_frame=CODEC_MODEL_SAMPLES_PER_FRAME,
        eos_id=1,
        num_audio_codebooks=NUM_AUDIO_CODEBOOKS,
        context_duration_min=0.1,
        context_duration_max=0.6,
        **kwargs,
    )
    dataset.enable_checkpointed_rng()
    dataset.text_tokenizer = _g2p_tokenizer()
    return dataset


# The example fields that come from random draws in each configuration.
@pytest.mark.parametrize("context", ["cached_codes", "audio_file"])
def test_non_lhotse_dataset_restores_random_draws(tmp_path, context):
    manifest_path = _write_manifest(tmp_path, context)
    dataset = _make_dataset(tmp_path, manifest_path, context)
    dataset.rng.seed(0)  # a fixed sequence whose reads differ
    _ = dataset[0]
    state = dataset.state_dict()
    expected = [dataset[0] for _ in range(6)]

    # A resumed process does not share the global RNG states of the original one.
    python_state, torch_state = random.getstate(), torch.get_rng_state()
    try:
        random.seed(1234)
        torch.manual_seed(1234)
        restored = _make_dataset(tmp_path, manifest_path, context)
        restored.load_state_dict(state)
        actual = [restored[0] for _ in range(6)]
    finally:
        random.setstate(python_state)
        torch.set_rng_state(torch_state)

    for field in RANDOM_FIELDS[context]:
        for actual_example, expected_example in zip(actual, expected):
            torch.testing.assert_close(actual_example[field], expected_example[field])
        # Each of these fields is drawn at random, so it differs between reads of the same entry.
        assert len({tuple(example[field].flatten().tolist()) for example in expected}) > 1, field
