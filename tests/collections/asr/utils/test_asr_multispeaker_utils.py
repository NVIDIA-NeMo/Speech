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
from pathlib import Path

import pytest
import soundfile as sf
import torch
from lhotse import SupervisionSegment
from lhotse.testing.dummies import dummy_cut

from nemo.collections.asr.parts.utils.asr_multispeaker_utils import (
    MultiSpeakerMixtureGenerator,
    find_first_nonzero,
    get_hidden_length_from_sample_length,
    read_rttm_supervisions_lenient,
    speaker_to_target,
)


def _write_rttm(path, lines):
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.mark.unit
@pytest.mark.parametrize(
    "line",
    [
        "SPEAKER rec1 1 1.25 2.50 <NA> <NA> speaker_A <NA>",
        "SPEAKER rec1 1 1.25 2.50 <NA> <NA> speaker_A <NA> <NA>",
    ],
)
def test_read_rttm_supervisions_lenient_accepts_9_and_10_column_lines(tmp_path, line):
    rttm_path = _write_rttm(tmp_path / "valid.rttm", [line])

    supervisions = read_rttm_supervisions_lenient(rttm_path)

    assert len(supervisions) == 1
    segment = supervisions[0]
    assert segment.id == "rec1-000000"
    assert segment.recording_id == "rec1"
    assert segment.channel == 1
    assert segment.start == pytest.approx(1.25)
    assert segment.duration == pytest.approx(2.50)
    assert segment.speaker == "speaker_A"


@pytest.mark.unit
@pytest.mark.parametrize(
    "line",
    [
        "SPEAKER rec1 1 0.0 1.0 <NA> <NA>",
        "SPEAKER rec1 1 0.0 1.0",
        "too short",
    ],
)
def test_read_rttm_supervisions_lenient_rejects_short_lines(tmp_path, line):
    rttm_path = _write_rttm(tmp_path / "invalid.rttm", [line])

    with pytest.raises(ValueError, match="Invalid RTTM line"):
        read_rttm_supervisions_lenient(rttm_path)


@pytest.mark.unit
def test_read_rttm_supervisions_lenient_skips_blank_and_zero_duration_lines(tmp_path):
    rttm_path = _write_rttm(
        tmp_path / "skip.rttm",
        [
            "",
            "SPEAKER rec1 1 0.00 0.00 <NA> <NA> speaker_A <NA>",
            "SPEAKER rec1 1 3.00 1.25 <NA> <NA> speaker_B <NA>",
        ],
    )

    supervisions = read_rttm_supervisions_lenient(rttm_path)

    assert len(supervisions) == 1
    segment = supervisions[0]
    assert segment.id == "rec1-000002"
    assert segment.start == pytest.approx(3.00)
    assert segment.duration == pytest.approx(1.25)
    assert segment.speaker == "speaker_B"


@pytest.mark.unit
def test_read_rttm_supervisions_lenient_accepts_multiple_files(tmp_path):
    rttm_path_a = _write_rttm(tmp_path / "a.rttm", ["SPEAKER rec_a 1 0.00 1.00 <NA> <NA> speaker_A <NA>"])
    rttm_path_b = _write_rttm(tmp_path / "b.rttm", ["SPEAKER rec_b 2 1.00 2.00 <NA> <NA> speaker_B <NA>"])

    supervisions = read_rttm_supervisions_lenient([rttm_path_a, rttm_path_b])

    assert len(supervisions) == 2
    assert [segment.recording_id for segment in supervisions] == ["rec_a", "rec_b"]
    assert [segment.channel for segment in supervisions] == [1, 2]
    assert [segment.speaker for segment in supervisions] == ["speaker_A", "speaker_B"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("num_samples", "expected_hidden_length"),
    [
        (0, 0),
        (1, 1),
        (1280, 1),
        (1281, 2),
    ],
)
def test_get_hidden_length_rounds_up_to_encoder_frames(num_samples, expected_hidden_length):
    assert get_hidden_length_from_sample_length(num_samples) == expected_hidden_length


@pytest.mark.unit
def test_find_first_nonzero_returns_first_threshold_crossing_or_cap():
    mat = torch.tensor(
        [
            [0.0, 0.2, 0.6],
            [0.0, 0.0, 0.0],
            [0.7, 0.8, 0.0],
        ]
    )

    result = find_first_nonzero(mat, max_cap_val=99, thres=0.5)

    assert torch.equal(result, torch.tensor([2, 99, 0]))


@pytest.mark.unit
@pytest.mark.parametrize("boundary_segments", [False, True])
@pytest.mark.parametrize("offset", [0.0, 0.5, 100.0])
def test_speaker_to_target_uses_cut_relative_supervisions(offset: float, boundary_segments: bool) -> None:
    """A recording offset must not shorten the speaker activity or drop the transcript."""
    cut = dummy_cut(0, start=offset, duration=1.0, recording_duration=101.0)
    cut.supervisions = [SupervisionSegment(id="s", recording_id=cut.recording_id, start=0, duration=1, text="hello")]

    mask, texts = speaker_to_target(cut, num_speakers=4, boundary_segments=boundary_segments, return_text=True)

    assert texts == ["hello"]
    assert mask[:, 0].all()
    assert not mask[:, 1:].any()
    assert cut.supervisions[0].start == 0


@pytest.mark.unit
def test_speaker_to_target_missing_supervisions_at_offset() -> None:
    """The single-speaker fallback remains optional for cuts inside a recording."""
    cut = dummy_cut(0, start=2.0, duration=1.0, recording_duration=3.0)

    assert speaker_to_target(cut, num_speakers=1).all()
    assert not speaker_to_target(cut, num_speakers=1, no_rttm_to_ones=False).any()


@pytest.mark.unit
@pytest.mark.parametrize("boundary_segments", [False, True])
def test_speaker_to_target_uses_recording_time_for_rttm(tmp_path: Path, boundary_segments: bool) -> None:
    """RTTM timestamps refer to the full recording."""
    cut = dummy_cut(0, start=2.0, duration=1.0, recording_duration=3.0)
    cut.rttm_filepath = str(_write_rttm(tmp_path / "sample.rttm", ["SPEAKER rec 1 2.0 1.0 <NA> <NA> A <NA>"]))

    assert speaker_to_target(cut, num_speakers=1, boundary_segments=boundary_segments).all()


@pytest.mark.unit
def test_mixture_loader_attaches_cut_relative_supervisions(tmp_path: Path) -> None:
    """A segment selected from a meeting keeps its transcript and full activity."""
    audio = tmp_path / "meeting.wav"
    sf.write(audio, torch.zeros(48000).numpy(), 16000)
    seglst = tmp_path / "segments.json"
    seglst.write_text(json.dumps([dict(session_id="rec", speaker="A", start_time=2, end_time=3, words="hello")]))
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(dict(audio_filepath=str(audio), seglst_filepath=str(seglst), session_id="rec")))

    cut = next(MultiSpeakerMixtureGenerator(str(manifest), sample_rate=16000, simulator_type="mixture_loader"))
    mask, texts = speaker_to_target(cut, num_speakers=1, return_text=True)

    assert cut.start == 2
    assert cut.supervisions[0].start == 0
    assert texts == ["hello"]
    assert mask.all()


@pytest.mark.unit
@pytest.mark.parametrize("offset", [0.0, 2.0])
@pytest.mark.parametrize(
    "noise_texts", [[], [None], [""], ["-"]], ids=["unsupervised", "missing-text", "empty-text", "placeholder"]
)
def test_speaker_to_target_ignores_noise_tracks(offset: float, noise_texts: list[str | None]) -> None:
    """A noise slice must not add a speaker or shift the speech targets."""
    speech = dummy_cut(0, duration=2.0)
    speech.supervisions = [
        SupervisionSegment(id="a", recording_id=speech.recording_id, start=0, duration=1, speaker="A", text="aa"),
        SupervisionSegment(id="b", recording_id=speech.recording_id, start=1, duration=1, speaker="B", text="bb"),
    ]
    noise = dummy_cut(1, start=offset, duration=0.5, recording_duration=3.0)
    noise.supervisions = [
        SupervisionSegment(id="noise", recording_id=noise.recording_id, start=0, duration=0.5, text=text)
        for text in noise_texts
    ]

    expected, _ = speaker_to_target(speech, num_speakers=4, return_text=True)
    mask, texts = speaker_to_target(speech.mix(noise, offset_other_by=0.5), num_speakers=4, return_text=True)

    assert texts == ["aa", "bb"]
    assert torch.equal(mask, expected)


@pytest.mark.unit
def test_speaker_to_target_ignores_unsupervised_noise_with_rttm(tmp_path: Path) -> None:
    speech = dummy_cut(0, start=2.0, duration=2.0, recording_duration=4.0)
    speech.rttm_filepath = str(
        _write_rttm(
            tmp_path / "speech.rttm",
            ["SPEAKER rec 1 2.0 1.0 <NA> <NA> A <NA>", "SPEAKER rec 1 3.0 1.0 <NA> <NA> B <NA>"],
        )
    )
    noise = dummy_cut(1, start=2.0, duration=2.0, recording_duration=4.0)
    mixed = speech.mix(noise)

    expected = speaker_to_target(speech, num_speakers=2, boundary_segments=True)
    assert torch.equal(speaker_to_target(mixed, num_speakers=2, boundary_segments=True), expected)


@pytest.mark.unit
@pytest.mark.parametrize("offset", [0.0, 2.0])
@pytest.mark.parametrize("noise_texts", [[], [""], ["-"]])
def test_speaker_to_target_preserves_noise_only_mix(offset: float, noise_texts: list[str]) -> None:
    noise = dummy_cut(0, start=offset, duration=1.0, recording_duration=3.0)
    noise.supervisions = [
        SupervisionSegment(id="noise", recording_id=noise.recording_id, start=0, duration=1, text=text)
        for text in noise_texts
    ]
    mixed = noise.mix(noise, offset_other_by=1.0)

    mask = speaker_to_target(mixed, num_speakers=1)
    assert torch.equal(mask, torch.full_like(mask, float(offset == 0)))
    mask = speaker_to_target(mixed, num_speakers=1, no_rttm_to_ones=False)
    assert torch.equal(mask, torch.full_like(mask, float(offset == 0 and bool(noise_texts))))
