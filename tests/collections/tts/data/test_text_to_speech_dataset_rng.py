# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MagpieTTS context slicing and checkpointed dataset randomness."""

import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from nemo.collections.tts.data.text_to_speech_dataset import MagpieTTSDataset
from nemo.collections.tts.modules.magpietts_inference.inference import (
    EasyMagpieInferenceConfig,
    EasyMagpieInferenceRunner,
    MagpieInferenceConfig,
    MagpieInferenceRunner,
)
from nemo.collections.tts.parts.utils.tts_dataset_utils import _read_audio, load_audio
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


@pytest.mark.parametrize("source", ["audio", "cached_codes", "easy_magpie_runner"])
def test_deterministic_context_batch_across_seeds(tmp_path, source):
    cached = source == "cached_codes"
    units_per_second = SAMPLE_RATE // CODEC_MODEL_SAMPLES_PER_FRAME if cached else SAMPLE_RATE
    meta, long_context, short_context = _context_manifest(tmp_path, cached, units_per_second)
    settings = dict(
        sample_rate=SAMPLE_RATE,
        codec_model_samples_per_frame=CODEC_MODEL_SAMPLES_PER_FRAME,
        num_audio_codebooks=NUM_AUDIO_CODEBOOKS,
        eos_id=1,
    )
    durations = dict(context_duration_min=3.0, context_duration_max=10.0)
    if source == "easy_magpie_runner":
        model = SimpleNamespace(
            **settings,
            cfg=durations,
            tokenizer=_g2p_tokenizer(),
            text_conditioning_tokenizer_name="english_phoneme",
            enable_phoneme_text_input=False,
            text_phoneme_token_offset=None,
            phoneme_text_bop_marker="<bop>",
            phoneme_text_eop_marker="<eop>",
            add_language_to_context_text=False,
        )
        dataset = EasyMagpieInferenceRunner(model, EasyMagpieInferenceConfig()).create_dataset(meta)
    else:
        dataset = MagpieTTSDataset(
            dataset_meta=meta, **settings, **durations, load_16khz_audio=False, randomize_context=False
        )
        dataset.text_tokenizer = _g2p_tokenizer()

    dataset.enable_checkpointed_rng()
    field = "context_audio_codes" if cached else "context_audio"
    # The two-second context repeats from the start to reach the three-second minimum.
    short = torch.cat([short_context, short_context[..., :units_per_second]], dim=-1)
    long = long_context[..., : 10 * units_per_second]
    expected = torch.stack([long, torch.nn.functional.pad(short, (0, 7 * units_per_second))])
    batches = []
    for seed in (0, 1234):
        dataset.rng.seed(seed)
        batches.append(dataset.collate_fn([dataset[0], dataset[1]]))

    torch.testing.assert_close(batches[0][field], batches[1][field], rtol=0, atol=0)
    for batch in batches:
        assert batch[f"{field}_lens"].tolist() == [10 * units_per_second, 3 * units_per_second]
        torch.testing.assert_close(batch[field], expected, rtol=0, atol=0)


@pytest.mark.parametrize("minimum,maximum", [(3.0, 10.0), (5.0, 5.0)])
def test_magpie_inference_honors_context_duration_range(tmp_path, minimum, maximum):
    meta, _, _ = _context_manifest(tmp_path, cached=False, units_per_second=SAMPLE_RATE)
    model = SimpleNamespace(
        cfg={"context_duration_min": minimum, "context_duration_max": maximum},
        output_sample_rate=SAMPLE_RATE,
        codec_model_samples_per_frame=CODEC_MODEL_SAMPLES_PER_FRAME,
        eos_id=1,
        num_audio_codebooks=NUM_AUDIO_CODEBOOKS,
        use_text_conditioning_encoder=False,
        text_conditioning_tokenizer_name="english_phoneme",
        pad_context_text_to_max_duration=False,
        model_type="multi_encoder_context_tts",
        tokenizer=_g2p_tokenizer(),
    )
    dataset = MagpieInferenceRunner(model, MagpieInferenceConfig()).create_dataset(meta)

    dataset.enable_checkpointed_rng()
    long_context_lengths = set()
    for seed in (0, 1234):
        dataset.rng.seed(seed)
        length = dataset[0]["context_audio_len"]
        assert minimum * SAMPLE_RATE <= length <= maximum * SAMPLE_RATE
        long_context_lengths.add(length)
        assert dataset[1]["context_audio_len"] == minimum * SAMPLE_RATE

    if minimum < maximum:
        assert len(long_context_lengths) > 1


@pytest.mark.parametrize("context", ["audio_file", "cached_codes"])
def test_deterministic_16khz_context_starts_at_zero(tmp_path, context):
    manifest_path = _write_manifest(tmp_path, context)
    dataset = _make_dataset(tmp_path, manifest_path, context)
    dataset.randomize_context = False
    dataset.load_16khz_audio = True

    if context == "audio_file":
        audio = _read_audio(tmp_path / "context.wav", sample_rate=16000, offset=0, duration=1.0).samples
    else:
        audio, _, _ = load_audio(
            manifest_entry=dataset.data_samples[0].manifest_entry,
            audio_dir=tmp_path,
            sample_rate=16000,
            volume_norm=dataset.volume_norm,
        )
    expected = torch.from_numpy(audio[:9600])

    for seed in (0, 1234):
        dataset.rng.seed(seed)
        example = dataset[0]
        assert example["audio_len_16khz"] == 9600
        torch.testing.assert_close(example["audio_16khz"], expected, rtol=0, atol=0)


def _context_manifest(tmp_path, cached, units_per_second):
    entries, contexts = [], []
    for seconds in (12, 2):
        entry = {"text": G2P_TEXT, "tokenizer_names": ["english_phoneme"], "duration": 1.0}
        length = seconds * units_per_second
        if cached:
            context = torch.from_numpy(_cached_codes(num_frames=length))
            path = tmp_path / f"{seconds}.pt"
            torch.save(context, path)
            entry["context_audio_codes_path"] = str(path)
        else:
            samples = np.linspace(-16000, 16000, length, dtype=np.int16)
            path = tmp_path / f"{seconds}.wav"
            sf.write(path, samples, SAMPLE_RATE, subtype="PCM_16")
            context = torch.from_numpy(samples).float() / 32768
            entry.update(context_audio_filepath=path.name, context_audio_duration=seconds)
        entries.append(entry)
        contexts.append(context)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")
    long_context, short_context = contexts
    return {"test": {"manifest_path": str(manifest), "audio_dir": str(tmp_path)}}, long_context, short_context
