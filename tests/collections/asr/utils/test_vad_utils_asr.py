# SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

import numpy as np
import pytest
import torch
from lhotse import SupervisionSegment
from omegaconf import OmegaConf

from nemo.collections.asr.parts.utils.vad_utils import (
    align_labels_to_frames,
    cal_vad_onset_offset,
    convert_labels_to_speech_segments,
    extract_labels,
    frame_vad_construct_supervisions_per_file,
    frame_vad_eval_detection_error,
    frame_vad_infer_load_manifest,
    get_frame_labels,
    get_nonspeech_segments,
    load_speech_overlap_segments_from_rttm,
    load_speech_segments_from_rttm,
    percentile,
    read_rttm_as_supervisions,
    vad_construct_supervisions_per_file,
)


def get_simple_rttm_without_overlap(rttm_file="test1.rttm"):
    line = "SPEAKER <NA> 1 0 2 <NA> <NA> speech <NA> <NA>\n"
    speech_segments = [[0.0, 2.0]]
    with open(rttm_file, "w") as f:
        f.write(line)
    return rttm_file, speech_segments


def get_simple_rttm_with_overlap(rttm_file="test2.rttm"):
    speech_segments = [[0.0, 3.0]]
    overlap_segments = [[1.0, 2.0]]
    with open(rttm_file, "w") as f:
        f.write("SPEAKER <NA> 1 0 2 <NA> <NA> speech <NA> <NA>\n")
        f.write("SPEAKER <NA> 1 1 2 <NA> <NA> speech <NA> <NA>\n")
    return rttm_file, speech_segments, overlap_segments


def get_simple_rttm_with_silence(rttm_file="test3.rttm"):
    line = "SPEAKER <NA> 1 1 2 <NA> <NA> speech <NA> <NA>\n"
    speech_segments = [[1.0, 2.0]]
    silence_segments = [[0.0, 1.0]]
    with open(rttm_file, "w") as f:
        f.write(line)
    return rttm_file, speech_segments, silence_segments


@pytest.fixture
def overlap_rttm(tmp_path: Path) -> Path:
    """Write overlapping speech annotations with distinct speakers."""
    rttm = tmp_path / 'meeting.rttm'
    rttm.write_text(
        'SPEAKER meeting 1 1.000 4.000 <NA> <NA> A <NA> <NA>\n'
        'SPEAKER meeting 1 3.000 4.000 <NA> <NA> B <NA> <NA>\n',
        encoding='utf-8',
    )
    return rttm


class TestVADUtils:
    @pytest.mark.unit
    def test_vad_construct_supervisions_from_rttm(self, overlap_rttm: Path, tmp_path: Path) -> None:
        """Read the reference RTTM and the space-delimited prediction table."""
        prediction = tmp_path / 'meeting.txt'
        prediction.write_text('1.000 6.000 speech\n', encoding='utf-8')

        reference, hypothesis = vad_construct_supervisions_per_file(str(prediction), str(overlap_rttm))

        assert _annotation_equals(reference, [(1.0, 5.0, 'A'), (3.0, 7.0, 'B')])
        assert _annotation_equals(hypothesis, [(1.0, 7.0, 'Speech')])

    @pytest.mark.unit
    @pytest.mark.parametrize('separator', [' ', '\t'])
    def test_extract_labels_from_rttm(self, overlap_rttm: Path, separator: str) -> None:
        """Keep existing whitespace and end-exclusive timestamp handling."""
        overlap_rttm.write_text(overlap_rttm.read_text(encoding='utf-8').replace(' ', separator), encoding='utf-8')

        assert extract_labels(str(overlap_rttm), [0.0, 1.0, 3.0, 5.0, 7.0]) == [0, 1, 1, 1, 0]

    @pytest.mark.unit
    @pytest.mark.parametrize('rttm_key', ['rttm_filepath', 'rttm_file'])
    def test_frame_vad_load_manifest_with_rttm(self, overlap_rttm: Path, tmp_path: Path, rttm_key: str) -> None:
        """Read overlapping RTTM labels through the Frame-VAD manifest loader."""
        audio = tmp_path / 'meeting.wav'
        audio.touch()
        manifest = tmp_path / 'manifest.json'
        entry = {'audio_filepath': str(audio), 'offset': 0, 'duration': 9, rttm_key: str(overlap_rttm)}
        manifest.write_text(json.dumps(entry) + '\n', encoding='utf-8')
        cfg = OmegaConf.create(
            {'input_manifest': str(manifest), 'evaluate': True, 'vad': {'parameters': {'shift_length_in_sec': 1.0}}}
        )

        _, labels, rttms = frame_vad_infer_load_manifest(cfg)

        assert labels == {'meeting': [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]}
        assert rttms == {'meeting': str(overlap_rttm)}

    @pytest.mark.unit
    def test_frame_vad_evaluate_rttm(self, overlap_rttm: Path, tmp_path: Path) -> None:
        """Score speech probabilities and RTTM predictions against RTTM annotations."""
        predicted_rttm = tmp_path / 'predicted.rttm'
        predicted_rttm.write_text('SPEAKER meeting 1 1.000 6.000 <NA> <NA> speech <NA> <NA>\n', encoding='utf-8')
        labels = [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
        (tmp_path / 'meeting.frame').write_text('\n'.join(str(label) for label in labels) + '\n', encoding='utf-8')

        auroc, report = frame_vad_eval_detection_error(
            str(tmp_path), {'meeting': labels}, {'meeting': str(overlap_rttm)}, {'meeting': str(predicted_rttm)}, 1.0
        )

        assert auroc == 1.0
        assert report[('detection error rate', '%')].iloc[-1] == 0.0

    @pytest.mark.unit
    def test_load_speech_segments_rejects_invalid_rttm(self, overlap_rttm: Path) -> None:
        """Reject a nonnumeric start time in an otherwise well-formed RTTM row."""
        overlap_rttm.write_text('SPEAKER meeting 1 invalid 4.000 <NA> <NA> A <NA> <NA>\n', encoding='utf-8')

        with pytest.raises(ValueError, match='could not convert string to float'):
            load_speech_segments_from_rttm(str(overlap_rttm))

    @pytest.mark.parametrize(["logits_len", "labels_len"], [(20, 10), (20, 11), (20, 9), (10, 21), (10, 19)])
    @pytest.mark.unit
    def test_align_label_logits(self, logits_len, labels_len):
        logits = np.arange(logits_len).tolist()
        labels = np.arange(labels_len).tolist()
        labels_new = align_labels_to_frames(probs=logits, labels=labels)

        assert len(labels_new) == len(logits)

    @pytest.mark.unit
    def test_load_speech_segments_from_rttm(self, tmp_path):
        rttm_file, speech_segments = get_simple_rttm_without_overlap(str(tmp_path / "test1.rttm"))
        speech_segments_new = load_speech_segments_from_rttm(rttm_file)
        assert speech_segments_new == speech_segments

    @pytest.mark.unit
    def test_load_speech_overlap_segments_from_rttm(self, tmp_path):
        rttm_file, speech_segments, overlap_segments = get_simple_rttm_with_overlap(str(tmp_path / "test2.rttm"))
        speech_segments_new, overlap_segments_new = load_speech_overlap_segments_from_rttm(rttm_file)
        assert speech_segments_new == speech_segments
        assert overlap_segments_new == overlap_segments

    @pytest.mark.unit
    def test_get_nonspeech_segments(self, tmp_path):
        rttm_file, speech_segments, silence_segments = get_simple_rttm_with_silence(str(tmp_path / "test3.rttm"))
        speech_segments_new = load_speech_segments_from_rttm(rttm_file)
        silence_segments_new = get_nonspeech_segments(speech_segments_new)
        assert silence_segments_new == silence_segments

    @pytest.mark.unit
    def test_get_frame_labels(self, tmp_path):
        rttm_file, speech_segments = get_simple_rttm_without_overlap(str(tmp_path / "test4.rttm"))
        speech_segments_new = load_speech_segments_from_rttm(rttm_file)
        frame_labels = get_frame_labels(speech_segments_new, 0.02, 0.0, 3.0, as_str=False)
        assert frame_labels[0] == 1
        assert len(frame_labels) == 150

    @pytest.mark.unit
    def test_convert_labels_to_speech_segments(self, tmp_path):
        rttm_file, speech_segments = get_simple_rttm_without_overlap(str(tmp_path / "test5.rttm"))
        speech_segments_new = load_speech_segments_from_rttm(rttm_file)
        frame_labels = get_frame_labels(speech_segments_new, 0.02, 0.0, 3.0, as_str=False)
        speech_segments_new = convert_labels_to_speech_segments(frame_labels, 0.02)
        assert speech_segments_new == speech_segments

    @pytest.mark.unit
    def test_read_rttm_as_supervisions(self, tmp_path):
        rttm_file, speech_segments = get_simple_rttm_without_overlap(str(tmp_path / "test6.rttm"))
        annotation = read_rttm_as_supervisions(rttm_file)
        assert _annotation_equals(annotation, [(0.0, 2.0, 'speech')])

    @pytest.mark.unit
    def test_frame_vad_construct_supervisions_per_file(self, tmp_path):
        rttm_file, speech_segments = get_simple_rttm_without_overlap(str(tmp_path / "test7.rttm"))
        # test for rttm input
        ref, hyp = frame_vad_construct_supervisions_per_file(rttm_file, rttm_file)
        expected = [(0.0, 2.0, 'speech')]
        assert _annotation_equals(ref, expected)
        assert _annotation_equals(hyp, expected)

        # test for list input
        speech_segments = load_speech_segments_from_rttm(rttm_file)
        frame_labels = get_frame_labels(speech_segments, 0.02, 0.0, 3.0, as_str=False)
        speech_segments_new = convert_labels_to_speech_segments(frame_labels, 0.02)
        assert speech_segments_new == speech_segments
        ref, hyp = frame_vad_construct_supervisions_per_file(frame_labels, frame_labels, 0.02)
        assert _annotation_equals(ref, expected)
        assert _annotation_equals(hyp, expected)

    @pytest.mark.unit
    def test_percentile_bounds_and_validation(self):
        data = torch.tensor([5.0, 1.0, 3.0, 2.0, 4.0])
        assert percentile(data, 0) == pytest.approx(1.0)
        assert percentile(data, 50) == pytest.approx(3.0)
        assert percentile(data, 100) == pytest.approx(5.0)

        with pytest.raises(ValueError, match="empty"):
            percentile(torch.tensor([]), 50)

        for invalid_perc in (-1, 101):
            with pytest.raises(ValueError, match="between 0 and 100"):
                percentile(data, invalid_perc)

    @pytest.mark.unit
    def test_cal_vad_onset_offset_scales_and_validation(self):
        assert cal_vad_onset_offset("absolute", 0.5, 0.2) == pytest.approx((0.5, 0.2))
        assert cal_vad_onset_offset("relative", 0.5, 0.25, torch.tensor([2.0, 6.0])) == pytest.approx((4.0, 3.0))

        seq = torch.arange(1, 101, dtype=torch.float32)
        onset, offset = cal_vad_onset_offset("percentile", 0.5, 0.0, seq)
        assert onset == pytest.approx(50.0)
        assert offset == pytest.approx(1.0)

        with pytest.raises(ValueError, match="Unsupported scale"):
            cal_vad_onset_offset("unknown", 0.5, 0.2, seq)

        for scale in ("relative", "percentile"):
            with pytest.raises(ValueError, match="sequence"):
                cal_vad_onset_offset(scale, 0.5, 0.2, None)
            with pytest.raises(ValueError, match="sequence"):
                cal_vad_onset_offset(scale, 0.5, 0.2, torch.tensor([]))


def _annotation_equals(annotation, expected_segments, *, atol=1e-6):
    """Compare a list of :class:`lhotse.SupervisionSegment` to expected ``(start, end, speaker)`` tuples."""
    assert isinstance(annotation, list)
    assert all(isinstance(s, SupervisionSegment) for s in annotation)
    if len(annotation) != len(expected_segments):
        return False
    for seg, (exp_start, exp_end, exp_spk) in zip(annotation, expected_segments):
        if abs(float(seg.start) - exp_start) > atol:
            return False
        if abs(float(seg.end) - exp_end) > atol:
            return False
        if seg.speaker != exp_spk:
            return False
    return True
