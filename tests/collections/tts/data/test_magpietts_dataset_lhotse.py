# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

import json
import random
from io import BytesIO

import numpy as np
import pytest
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from lhotse import CutSet, SupervisionSegment
from lhotse.array import Array, TemporalArray
from lhotse.testing.dummies import dummy_cut, dummy_recording
from omegaconf import OmegaConf

from nemo.collections.tts.data.text_to_speech_dataset import MagpieTTSDataset
from nemo.collections.tts.data.text_to_speech_dataset_lhotse import MagpieTTSLhotseDataset
from nemo.collections.tts.data.text_to_speech_dataset_lhotse_multiturn import MagpieTTSLhotseMultiturnDataset


pytestmark = pytest.mark.unit

SAMPLE_RATE = 24000
CODEC_MODEL_SAMPLES_PER_FRAME = 480
CODEC_MODEL_INPUT_SAMPLE_RATE = 24000
FRAME_STACKING_FACTOR = 1
NUM_AUDIO_CODEBOOKS = 8

BPE_TOKENIZER_NAME = "nemotron_bpe"
BPE_TOKENIZER_MODEL = "nvidia/NVIDIA-Nemotron-Nano-9B-v2"
try:
    # Attempt to resolve local cache for CI tests
    BPE_TOKENIZER_MODEL = snapshot_download(BPE_TOKENIZER_MODEL, local_files_only=True)
except LocalEntryNotFoundError:
    # For local tests, can call into HF servers to download as needed
    pass


class _FakeIPATokenizer:
    pad = 0
    bos_token_id = 1
    eos_token_id = 2

    def encode(self, text):
        return [7, 8] if text else []


class _FakeTextTokenizer:
    tokens = list(range(100))
    pad = 0

    def __init__(self):
        self.encoded_texts = []

    def encode(self, text, tokenizer_name):
        self.encoded_texts.append(text)
        return [10 + len(text)]


def _seed_everything():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


def _tokenizer_config():
    return OmegaConf.create(
        {
            BPE_TOKENIZER_NAME: {
                "_target_": "AutoTokenizer",
                "pretrained_model": BPE_TOKENIZER_MODEL,
            }
        }
    )


def _memory_temporal_array(values, frame_shift=0.02):
    buffer = BytesIO()
    np.save(buffer, values)
    return TemporalArray(
        array=Array(
            storage_type="memory_npy",
            storage_path="",
            storage_key=buffer.getvalue(),
            shape=list(values.shape),
        ),
        temporal_dim=-1,
        frame_shift=frame_shift,
        start=0,
    )


def _cached_codes(num_codebooks=NUM_AUDIO_CODEBOOKS, num_frames=5, offset=0):
    codes = np.arange(num_codebooks * num_frames, dtype=np.int32).reshape(num_codebooks, num_frames)
    return (codes + offset) % 16


def _single_turn_cutset(text="hello", normalized_text="hello"):
    cut = dummy_cut(
        0,
        duration=0.5,
        recording=dummy_recording(0, duration=0.5, with_data=True, sampling_rate=SAMPLE_RATE),
    )
    cut.target_audio = dummy_recording(10, duration=0.5, with_data=True, sampling_rate=SAMPLE_RATE)
    cut.supervisions = [
        SupervisionSegment(
            id="single-turn",
            recording_id=cut.recording_id,
            start=0.0,
            duration=0.2,
            text=text,
            language="en",
            speaker="| Language:en Dataset:Unit Speaker:spk |",
            custom={"context_text": "speaker prompt", "normalized_text": normalized_text},
        )
    ]
    cut.custom = {
        **(cut.custom or {}),
        "target_codes": _memory_temporal_array(_cached_codes(num_frames=4)),
        "context_codes": _memory_temporal_array(_cached_codes(num_frames=3, offset=3)),
        "tokenizer_names": [BPE_TOKENIZER_NAME],
        "lang": "en",
    }
    return CutSet.from_cuts([cut])


def _multiturn_cutset():
    cut = dummy_cut(
        1,
        duration=0.8,
        recording=dummy_recording(1, duration=0.8, with_data=True, sampling_rate=SAMPLE_RATE),
    )
    cut.target_audio = dummy_recording(11, duration=0.8, with_data=True, sampling_rate=SAMPLE_RATE)
    cut.supervisions = [
        SupervisionSegment(
            id="turn-user-0",
            recording_id=cut.recording_id,
            start=0.0,
            duration=0.2,
            text="hi",
            language="en",
            speaker="user",
            custom={"context_text": "chat prompt"},
        ),
        SupervisionSegment(
            id="turn-agent-0",
            recording_id=cut.recording_id,
            start=0.3,
            duration=0.2,
            text="hello",
            language="en",
            speaker="assistant",
            custom={"ipa": "həloʊ", "ipa_alignment": [[0, 5, "hello", "həloʊ"]]},
        ),
        SupervisionSegment(
            id="turn-user-1",
            recording_id=cut.recording_id,
            start=0.55,
            duration=0.1,
            text="ok",
            language="en",
            speaker="user",
        ),
        SupervisionSegment(
            id="turn-agent-1",
            recording_id=cut.recording_id,
            start=0.68,
            duration=0.1,
            text="okay",
            language="en",
            speaker="assistant",
            custom={"reward": 0.5},
        ),
    ]
    cut.custom = {
        **(cut.custom or {}),
        "task": "dialog",
        "target_codes": _memory_temporal_array(_cached_codes(num_frames=8)),
        "source_codes": _memory_temporal_array(_cached_codes(num_frames=8, offset=1)),
        "context_codes": _memory_temporal_array(_cached_codes(num_frames=4, offset=2)),
        "tokenizer_names": [BPE_TOKENIZER_NAME],
        "lang": "en",
    }
    return CutSet.from_cuts([cut])


def _raw_audio_cutset(target_audio_duration, text="hello"):
    # No "target_codes" custom field, so __getitem__ takes the raw-audio branch regardless of
    # load_cached_codes_if_available.
    cut = dummy_cut(
        2,
        duration=target_audio_duration,
        recording=dummy_recording(2, duration=target_audio_duration, with_data=True, sampling_rate=SAMPLE_RATE),
    )
    cut.target_audio = dummy_recording(20, duration=target_audio_duration, with_data=True, sampling_rate=SAMPLE_RATE)
    cut.supervisions = [
        SupervisionSegment(
            id="raw-audio",
            recording_id=cut.recording_id,
            start=0.0,
            duration=0.2,
            text=text,
            language="en",
            speaker="| Language:en Dataset:Unit Speaker:spk |",
            custom={"normalized_text": text},
        )
    ]
    cut.custom = {
        **(cut.custom or {}),
        "context_codes": _memory_temporal_array(_cached_codes(num_frames=3, offset=3)),
        "tokenizer_names": [BPE_TOKENIZER_NAME],
        "lang": "en",
    }
    return CutSet.from_cuts([cut])


def _multiturn_fallback_cut(with_target_codes: bool):
    cut = dummy_cut(
        2,
        duration=0.8,
        recording=dummy_recording(2, duration=0.8, with_data=True, sampling_rate=SAMPLE_RATE),
    )
    cut.target_audio = dummy_recording(12, duration=0.8, with_data=True, sampling_rate=SAMPLE_RATE)
    cut.supervisions = [
        SupervisionSegment(
            id="fallback-agent-turn",
            recording_id=cut.recording_id,
            start=0.2,
            duration=0.3,
            text="fallback context",
            language="en",
            speaker="assistant",
        )
    ]
    if with_target_codes:
        cut.custom = {
            **(cut.custom or {}),
            "target_codes": _memory_temporal_array(_cached_codes(num_frames=40)),
        }
    return cut


def _dataset_kwargs():
    return {
        "sample_rate": SAMPLE_RATE,
        "volume_norm": False,
        "codec_model_samples_per_frame": CODEC_MODEL_SAMPLES_PER_FRAME,
        "num_audio_codebooks": NUM_AUDIO_CODEBOOKS,
        "prior_scaling_factor": None,
        "load_cached_codes_if_available": True,
        "dataset_type": "train",
        "load_16khz_audio": False,
        "pad_context_text_to_max_duration": False,
        "context_duration_min": 0.04,
        "context_duration_max": 0.04,
        "use_text_conditioning_tokenizer": True,
        "text_conditioning_tokenizer_name": BPE_TOKENIZER_NAME,
        "tokenizer_config": _tokenizer_config(),
    }


class TestMagpieTTSDataset:
    @pytest.mark.parametrize(
        "load_normalized_text_percent,expected_text",
        [(1.0, "july fifteenth"), (0.0, "July 15th")],
    )
    def test_text_selection(self, tmp_path, load_normalized_text_percent, expected_text):
        manifest_path = tmp_path / "manifest.jsonl"
        manifest_path.write_text(
            json.dumps(
                {
                    "audio_filepath": "unused.wav",
                    "duration": 1.0,
                    "text": "July 15th",
                    "normalized_text": "july fifteenth",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        dataset = MagpieTTSDataset(
            dataset_meta={"test": {"manifest_path": str(manifest_path), "audio_dir": str(tmp_path)}},
            sample_rate=22050,
            codec_model_samples_per_frame=1024,
            eos_id=1,
            num_audio_codebooks=8,
            load_normalized_text_percent=load_normalized_text_percent,
        )

        assert dataset.data_samples[0].text == expected_text

    @pytest.mark.parametrize("load_normalized_text_percent", [-0.1, 1.1])
    def test_load_normalized_text_percent_validation(self, load_normalized_text_percent):
        with pytest.raises(ValueError, match="load_normalized_text_percent"):
            MagpieTTSDataset(
                dataset_meta={},
                sample_rate=22050,
                codec_model_samples_per_frame=1024,
                eos_id=1,
                num_audio_codebooks=8,
                load_normalized_text_percent=load_normalized_text_percent,
            )


def _multiturn_dataset_kwargs():
    kwargs = _dataset_kwargs()
    kwargs.update(
        {
            "codec_model_input_sample_rate": CODEC_MODEL_INPUT_SAMPLE_RATE,
            "frame_stacking_factor": FRAME_STACKING_FACTOR,
        }
    )
    return kwargs


class TestMagpieTTSLhotseDatasets:
    @pytest.mark.parametrize('portion,expected', [(0.5, 'ab world'), (1.0, 'ab c')])
    def test_single_turn_unified_input_worker_and_augmentation(self, monkeypatch, portion, expected):
        from nemo.collections.tts.parts.utils.tts_dataset_utils import partially_phonemize_text

        calls = []

        def augment(**kwargs):
            calls.append(kwargs)
            return partially_phonemize_text(**kwargs)

        monkeypatch.setattr(
            'nemo.collections.tts.data.text_to_speech_dataset_lhotse.partially_phonemize_text', augment
        )
        tokenizer = _FakeTextTokenizer()
        monkeypatch.setattr(
            'nemo.collections.tts.data.text_to_speech_dataset_lhotse.setup_tokenizers', lambda **kwargs: tokenizer
        )
        monkeypatch.setattr('nemo.collections.tts.parts.utils.tts_dataset_utils.random.sample', lambda seq, k: [0])
        kwargs = _dataset_kwargs()
        kwargs.update(
            use_text_conditioning_tokenizer=False,
            enable_phoneme_text_input=True,
            text_phoneme_token_offset=0,
            partial_phoneme_text_prob=1.0,
            partial_phoneme_portion_min=portion,
            partial_phoneme_portion_max=portion,
        )
        dataset = MagpieTTSLhotseDataset(**kwargs)
        cuts = _single_turn_cutset('hello world', 'hello world')
        supervision = next(iter(cuts)).supervisions[0]
        supervision.ipa = 'ab c'
        supervision.ipa_alignment = [[0, 5, 'hello', 'ab'], [6, 11, 'world', 'c']]
        batch = dataset[cuts]
        assert expected in tokenizer.encoded_texts
        assert len(calls) == 1 and calls[0]['bop_marker'] == calls[0]['eop_marker'] == ''
        assert all('<bop>' not in text and '<eop>' not in text for text in tokenizer.encoded_texts)
        assert dataset.text_phoneme_token_offset == 0
        assert dataset.phoneme_tokenizer is None
        assert batch['text'][0, :2].tolist() == [10 + len(expected), dataset.eos_id]

    @pytest.mark.parametrize('portion,expected', [(0.5, 'ab world'), (1.0, 'ab c')])
    def test_multiturn_unified_input_augmentation(self, monkeypatch, portion, expected):
        from nemo.collections.tts.parts.utils.tts_dataset_utils import partially_phonemize_text

        calls = []

        def augment(**kwargs):
            calls.append(kwargs)
            return partially_phonemize_text(**kwargs)

        monkeypatch.setattr(
            'nemo.collections.tts.data.text_to_speech_dataset_lhotse_multiturn.partially_phonemize_text', augment
        )
        monkeypatch.setattr('nemo.collections.tts.parts.utils.tts_dataset_utils.random.sample', lambda seq, k: [0])
        kwargs = _dataset_kwargs()
        kwargs.update(
            codec_model_input_sample_rate=CODEC_MODEL_INPUT_SAMPLE_RATE,
            frame_stacking_factor=FRAME_STACKING_FACTOR,
            source_sample_rate=SAMPLE_RATE,
            input_roles=['user'],
            output_roles=['assistant'],
            add_text_bos=False,
            use_text_conditioning_tokenizer=False,
            enable_phoneme_text_input=True,
            text_phoneme_token_offset=0,
            partial_phoneme_text_prob=1.0,
            partial_phoneme_portion_min=portion,
            partial_phoneme_portion_max=portion,
        )
        dataset = MagpieTTSLhotseMultiturnDataset(**kwargs)
        tokenizer = _FakeTextTokenizer()
        dataset.text_tokenizer = tokenizer
        dataset.bos_id, dataset.eos_id, dataset.cfg_unk_token_id, dataset.interruption_token_id = 100, 101, 102, 103
        dataset.pad_id = 0
        cuts = _multiturn_cutset()
        supervision = next(iter(cuts)).supervisions[1]
        supervision.text = 'hello world'
        supervision.ipa = 'ab c'
        supervision.ipa_alignment = [[0, 5, 'hello', 'ab'], [6, 11, 'world', 'c']]
        batch = dataset[cuts]
        assert expected in tokenizer.encoded_texts
        assert len(calls) == 1 and calls[0]['bop_marker'] == calls[0]['eop_marker'] == ''
        assert all('<bop>' not in text and '<eop>' not in text for text in tokenizer.encoded_texts)
        assert batch['text'][0, 15:17].tolist() == [10 + len(expected), 101]

    def test_single_turn_dataset_uses_bpe_and_cached_codes(self):
        _seed_everything()
        dataset = MagpieTTSLhotseDataset(**_dataset_kwargs())

        batch = dataset[_single_turn_cutset()]

        assert batch["dataset_names"] == ["Unit"]
        assert batch["languages"] == ["en"]
        assert batch["raw_texts"] == ["hello"]
        assert "audio" not in batch
        assert "context_audio" not in batch
        assert batch["audio_codes"].shape == (1, NUM_AUDIO_CODEBOOKS, 4)
        assert batch["audio_codes_lens"].tolist() == [4]
        assert batch["context_audio_codes"].shape == (1, NUM_AUDIO_CODEBOOKS, 2)
        assert batch["context_audio_codes_lens"].tolist() == [2]
        assert batch["text"].shape[0] == 1
        assert batch["text_lens"].item() > 0
        assert batch["context_text_tokens"].shape[0] == 1
        assert batch["context_text_tokens_lens"].item() > 0
        assert batch["has_text_context"].tolist() == [True]

    @pytest.mark.parametrize(
        "target_audio_duration,expected_audio_len",
        [(0.5, 12000), (0.51, 12480)],
    )
    def test_raw_audio_target_padding_is_frame_aligned(self, target_audio_duration, expected_audio_len):
        """MagpieTTSLhotseDataset's raw-audio branch must not pad an already frame-aligned target."""
        _seed_everything()
        kwargs = _dataset_kwargs()
        kwargs.update({"load_cached_codes_if_available": False, "use_text_conditioning_tokenizer": False})
        dataset = MagpieTTSLhotseDataset(**kwargs)
        dataset.text_tokenizer = _FakeTextTokenizer()
        dataset.bos_id = len(dataset.text_tokenizer.tokens)
        dataset.eos_id = dataset.bos_id + 1
        dataset.pad_id = dataset.text_tokenizer.pad

        batch = dataset[_raw_audio_cutset(target_audio_duration)]

        assert batch["audio_lens"].tolist() == [expected_audio_len]

    def test_multiturn_pronunciation_control_only_changes_target_turns(self):
        _seed_everything()
        kwargs = _dataset_kwargs()
        kwargs.update(
            {
                "codec_model_input_sample_rate": CODEC_MODEL_INPUT_SAMPLE_RATE,
                "frame_stacking_factor": FRAME_STACKING_FACTOR,
                "source_sample_rate": SAMPLE_RATE,
                "input_roles": ["user"],
                "output_roles": ["assistant"],
                "add_text_bos": False,
                "use_text_conditioning_tokenizer": False,
                "enable_phoneme_text_input": True,
                "partial_phoneme_text_prob": 1.0,
                "partial_phoneme_portion_min": 1.0,
                "partial_phoneme_portion_max": 1.0,
            }
        )
        dataset = MagpieTTSLhotseMultiturnDataset(**kwargs)
        dataset.text_tokenizer = _FakeTextTokenizer()
        dataset.phoneme_tokenizer = _FakeIPATokenizer()
        dataset.bos_id = len(dataset.text_tokenizer.tokens)
        dataset.eos_id = dataset.bos_id + 1
        dataset.cfg_unk_token_id = dataset.bos_id + 2
        dataset.interruption_token_id = dataset.bos_id + 3
        dataset.pad_id = dataset.text_tokenizer.pad
        dataset.text_phoneme_token_offset = dataset.bos_id + 4

        batch = dataset[_multiturn_cutset()]

        target_tokens = batch["text"][0]
        source_tokens = batch["source_tokens"][0]
        assert target_tokens[15:17].tolist() == [
            dataset.text_phoneme_token_offset + 7,
            dataset.text_phoneme_token_offset + 8,
        ]
        assert torch.all(source_tokens < dataset.text_phoneme_token_offset)
        assert target_tokens[25].item() == dataset.interruption_token_id

    def test_multiturn_dataset_uses_bpe_and_cached_codes(self):
        _seed_everything()
        kwargs = _dataset_kwargs()
        kwargs.update(
            {
                "codec_model_input_sample_rate": CODEC_MODEL_INPUT_SAMPLE_RATE,
                "frame_stacking_factor": FRAME_STACKING_FACTOR,
                "source_sample_rate": SAMPLE_RATE,
                "input_roles": ["user"],
                "output_roles": ["assistant"],
                "add_text_bos": False,
            }
        )
        dataset = MagpieTTSLhotseMultiturnDataset(**kwargs)

        batch = dataset[_multiturn_cutset()]

        assert batch["sample_id"] == ["dummy-mono-cut-0001"]
        assert batch["dataset_names"] == ["unknown"]
        assert batch["languages"] == ["en"]
        assert batch["raw_texts"] == ["hello okay"]
        assert batch["task"] == ["dialog"]
        assert batch["audio"].shape[0] == 1
        assert batch["source_audio"].shape[0] == 1
        assert batch["audio_codes"].shape == (1, NUM_AUDIO_CODEBOOKS, 8)
        assert batch["audio_codes_lens"].tolist() == [8]
        assert batch["source_codes"].shape == (1, NUM_AUDIO_CODEBOOKS, 8)
        assert batch["source_codes_lens"].tolist() == [8]
        assert batch["context_audio_codes"].shape == (1, NUM_AUDIO_CODEBOOKS, 2)
        assert batch["context_audio_codes_lens"].tolist() == [2]
        assert batch["source_tokens"].shape[0] == 1
        assert batch["source_token_lens"].item() > 0
        assert batch["text"].shape[0] == 1
        assert batch["text_lens"].item() > 0
        assert batch["agent_mask"].shape == batch["user_mask"].shape
        assert batch["agent_mask_lens"].tolist() == batch["user_mask_lens"].tolist()
        assert batch["agent_mask"].sum().item() > 0
        assert batch["user_mask"].sum().item() > 0
        assert batch["user_audio_turn_splitted"].shape[0] == 2
        assert batch["user_audio_turn_splitted_lens"].tolist() == [4800, 2400]
        assert batch["user_audio_turn_splitted_indices"].shape == (2, 3)
        assert batch["context_text_tokens"].shape[0] == 1
        assert batch["context_text_tokens_lens"].item() > 0
        assert batch["has_text_context"].tolist() == [True]
        torch.testing.assert_close(batch["rewards"], torch.tensor([0.5], device=batch["rewards"].device))

    @pytest.mark.parametrize(
        "load_normalized_text_percent,expected_text",
        [(1.0, "july fifteenth"), (0.0, "July 15th")],
    )
    def test_single_turn_text_selection(self, load_normalized_text_percent, expected_text):
        _seed_everything()
        kwargs = _dataset_kwargs()
        kwargs["load_normalized_text_percent"] = load_normalized_text_percent
        dataset = MagpieTTSLhotseDataset(**kwargs)

        batch = dataset[_single_turn_cutset(text="July 15th", normalized_text="july fifteenth")]

        assert batch["raw_texts"] == [expected_text]

    @pytest.mark.parametrize(
        "load_normalized_text_percent,expected_texts",
        [
            (
                1.0,
                [
                    "normalized assistant greeting",
                    "normalized assistant acknowledgement",
                    "normalized user greeting",
                    "normalized user acknowledgement",
                ],
            ),
            (0.0, ["hello", "okay", "hi", "ok"]),
        ],
    )
    def test_multiturn_text_selection(self, load_normalized_text_percent, expected_texts):
        _seed_everything()
        cuts = _multiturn_cutset()
        normalized_texts = [
            "normalized user greeting",
            "normalized assistant greeting",
            "normalized user acknowledgement",
            "normalized assistant acknowledgement",
        ]
        for supervision, normalized_text in zip(next(iter(cuts)).supervisions, normalized_texts):
            supervision.custom = {**(supervision.custom or {}), "normalized_text": normalized_text}

        kwargs = _dataset_kwargs()
        kwargs.update(
            {
                "codec_model_input_sample_rate": CODEC_MODEL_INPUT_SAMPLE_RATE,
                "frame_stacking_factor": FRAME_STACKING_FACTOR,
                "source_sample_rate": SAMPLE_RATE,
                "input_roles": ["user"],
                "output_roles": ["assistant"],
                "add_text_bos": False,
                "use_text_conditioning_tokenizer": False,
                "load_normalized_text_percent": load_normalized_text_percent,
            }
        )
        dataset = MagpieTTSLhotseMultiturnDataset(**kwargs)
        dataset.text_tokenizer = _FakeTextTokenizer()
        dataset.bos_id = len(dataset.text_tokenizer.tokens)
        dataset.eos_id = dataset.bos_id + 1
        dataset.cfg_unk_token_id = dataset.bos_id + 2
        dataset.interruption_token_id = dataset.bos_id + 3
        dataset.pad_id = dataset.text_tokenizer.pad

        batch = dataset[cuts]

        assert batch["text"].shape[0] == 1
        assert dataset.text_tokenizer.encoded_texts == expected_texts

    @pytest.mark.parametrize("default,override", [(1.0, 0.0), (0.0, 1.0)])
    @pytest.mark.parametrize("dataset_type", ["train", "test"])
    def test_multiturn_yaml_text_selection_override(self, default, override, dataset_type):
        from nemo.collections.common.data.lhotse.cutset import attach_tags

        _seed_everything()
        normal = next(iter(_multiturn_cutset()))
        tagged = next(iter(_multiturn_cutset()))
        tagged.id += "-tagged"
        tags = OmegaConf.create({"task": "duplex", "load_normalized_text_percent": override, "acoustic_loss": False})
        attach_tags(tagged, tags)
        for cut in (normal, tagged):
            for supervision in cut.supervisions:
                supervision.normalized_text = f"normalized {supervision.text}"
                supervision.ipa = "test ipa"

        kwargs = _multiturn_dataset_kwargs()
        kwargs.update(
            input_roles=["user"],
            output_roles=["assistant"],
            add_text_bos=False,
            use_text_conditioning_tokenizer=False,
            load_normalized_text_percent=default,
            dataset_type=dataset_type,
        )
        dataset = MagpieTTSLhotseMultiturnDataset(**kwargs)
        dataset.text_tokenizer = _FakeTextTokenizer()
        dataset.phoneme_tokenizer = _FakeIPATokenizer()
        dataset.bos_id = len(dataset.text_tokenizer.tokens)
        dataset.eos_id = dataset.bos_id + 1
        dataset.cfg_unk_token_id = dataset.bos_id + 2
        dataset.interruption_token_id = dataset.bos_id + 3
        dataset.pad_id = dataset.text_tokenizer.pad
        batch = dataset[CutSet.from_cuts([normal, tagged])]

        raw = ["hello", "okay", "hi", "ok"]
        # Target turns for both cuts are encoded before source turns.
        expected = []
        for role_texts in (raw[:2], raw[2:]):
            for probability in (default, override):
                expected.extend(f"normalized {text}" if probability else text for text in role_texts)
        assert dataset.text_tokenizer.encoded_texts == expected
        assert batch["acoustic_loss_mask"].tolist() == [True, False]

    def test_multiturn_timestamp_metadata_preserves_regular_text_tokens(self):
        from nemo.collections.tts.data.text_to_speech_dataset_lhotse_multiturn import build_token_channel

        cut = next(iter(_multiturn_cutset()))
        args = dict(roles={"assistant"}, pad_id=0, bos_id=100, eos_id=101, interruption_token_id=102)
        regular = build_token_channel(cut, _FakeTextTokenizer(), 0.1, **args)
        turns = []
        timestamped = build_token_channel(cut, _FakeTextTokenizer(), 0.1, timestamp_turns=turns, **args)
        torch.testing.assert_close(regular, timestamped)
        assert [turn["text"] for turn in turns] == ["hello", "okay"]

    @pytest.mark.parametrize("override", [-0.1, 1.1, float("nan"), float("inf"), "0.0", None, True])
    def test_multiturn_invalid_text_selection_override(self, override):
        from nemo.collections.tts.data.text_to_speech_dataset_lhotse_multiturn import build_token_channel

        cut = next(iter(_multiturn_cutset()))
        cut.custom["load_normalized_text_percent"] = override
        with pytest.raises(ValueError, match="load_normalized_text_percent"):
            build_token_channel(cut, _FakeTextTokenizer(), 0.1, roles={"assistant"})

    @pytest.mark.parametrize("draw,expected", [(0.2, "normalized hello"), (0.4, "hello")])
    def test_multiturn_fractional_text_selection_override(self, monkeypatch, draw, expected):
        from nemo.collections.tts.data.text_to_speech_dataset_lhotse_multiturn import build_token_channel

        cut = next(iter(_multiturn_cutset()))
        cut.load_normalized_text_percent = 0.25
        for supervision in cut.supervisions:
            supervision.normalized_text = f"normalized {supervision.text}"
        monkeypatch.setattr("nemo.collections.tts.parts.utils.tts_dataset_utils.random.random", lambda: draw)
        tokenizer = _FakeTextTokenizer()
        build_token_channel(cut, tokenizer, 0.1, roles={"assistant"}, add_text_bos=False)
        assert tokenizer.encoded_texts[0] == expected

    def test_multiturn_missing_normalized_text_falls_back_to_raw(self):
        from nemo.collections.tts.data.text_to_speech_dataset_lhotse_multiturn import build_token_channel

        cut = next(iter(_multiturn_cutset()))
        cut.load_normalized_text_percent = 1.0
        tokenizer = _FakeTextTokenizer()
        build_token_channel(cut, tokenizer, 0.1, roles={"assistant"}, add_text_bos=False)
        assert tokenizer.encoded_texts == ["hello", "okay"]

    @pytest.mark.parametrize("load_normalized_text_percent", [-0.1, 1.1])
    @pytest.mark.parametrize("dataset_class", [MagpieTTSLhotseDataset, MagpieTTSLhotseMultiturnDataset])
    def test_load_normalized_text_percent_validation(self, dataset_class, load_normalized_text_percent):
        kwargs = _dataset_kwargs()
        kwargs["load_normalized_text_percent"] = load_normalized_text_percent

        with pytest.raises(ValueError, match="load_normalized_text_percent"):
            dataset_class(**kwargs)

    def test_multiturn_fallback_uses_cached_target_turn_codes_when_available(self):
        dataset = MagpieTTSLhotseMultiturnDataset(**_multiturn_dataset_kwargs())
        cut = _multiturn_fallback_cut(with_target_codes=True)

        context_audio, context_audio_codes = dataset._load_fallback_context(cut, context_text=None)

        assert context_audio is None
        expected = torch.from_numpy(_cached_codes(num_frames=40))[:, 10:25].T
        torch.testing.assert_close(context_audio_codes, expected)

    def test_multiturn_fallback_uses_target_turn_audio_when_cached_codes_are_unavailable(self):
        dataset = MagpieTTSLhotseMultiturnDataset(**_multiturn_dataset_kwargs())
        cut = _multiturn_fallback_cut(with_target_codes=False)

        context_audio, context_audio_codes = dataset._load_fallback_context(cut, context_text=None)

        expected = (
            cut.resample(SAMPLE_RATE, recording_field="target_audio")
            .truncate(offset=0.2, duration=0.3)
            .load_custom("target_audio")
            .squeeze(0)
        )
        assert context_audio_codes is None
        torch.testing.assert_close(context_audio, torch.from_numpy(expected))
