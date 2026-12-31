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

import builtins
import math

import pytest
import torch

from nemo.collections.asr.parts.utils import vad_utils
from nemo.collections.asr.parts.utils.vad_utils import (
    binarization,
    binarization_vectorized,
    cal_vad_onset_offset,
    filter_short_segments,
    filtering,
    generate_overlap_vad_seq_per_tensor,
    generate_vad_segment_table_per_tensor,
    get_gap_segments,
    merge_overlap_segment,
    percentile,
    predlist_to_timestamps,
    remove_segments,
)


def reference_overlap_vad_seq(
    frame: torch.Tensor,
    per_args: dict[str, float],
    smoothing_method: str,
) -> torch.Tensor:
    overlap = per_args['overlap']
    window_length_in_sec = per_args['window_length_in_sec']
    shift_length_in_sec = per_args['shift_length_in_sec']
    frame_len = per_args.get('frame_len', 0.01)

    shift = int(shift_length_in_sec / frame_len)
    seg = int((window_length_in_sec / frame_len + 1))
    jump_on_target = int(seg * (1 - overlap))
    jump_on_frame = int(jump_on_target / shift)
    target_len = int(len(frame) * shift)

    if smoothing_method == 'mean':
        preds = torch.zeros(target_len)
        pred_count = torch.zeros(target_len)
        for idx, og_pred in enumerate(frame):
            if idx % jump_on_frame != 0:
                continue
            else:
                start = idx * shift
                end = start + seg
                preds[start:end] = preds[start:end] + og_pred
                pred_count[start:end] = pred_count[start:end] + 1
        preds = preds / pred_count
        preds[pred_count == 0] = preds[pred_count != 0][-1]
        return preds
    else:
        buckets = [torch.empty(0) for _ in range(target_len)]
        for idx, og_pred in enumerate(frame):
            if idx % jump_on_frame != 0:
                continue
            else:
                start = idx * shift
                end = start + seg
                for pos in range(start, end):
                    if pos <= target_len - 1:
                        buckets[pos] = torch.cat((buckets[pos], og_pred.unsqueeze(0)), 0)
                    else:
                        break
        preds = torch.stack([torch.nanquantile(per_frame_preds, q=0.5) for per_frame_preds in buckets])
        nan_idx = torch.isnan(preds)
        preds[nan_idx] = preds[~nan_idx][-1]
        return preds


def reference_binarization(sequence: torch.Tensor, per_args: dict[str, float]) -> torch.Tensor:
    frame_length_in_sec = per_args.get('frame_length_in_sec', 0.01)
    onset = per_args.get('onset', 0.5)
    offset = per_args.get('offset', 0.5)
    pad_onset = per_args.get('pad_onset', 0.0)
    pad_offset = per_args.get('pad_offset', 0.0)

    speech = False
    start = 0.0
    speech_segments = torch.empty(0)
    for idx in range(len(sequence)):
        if speech:
            if sequence[idx] < offset:
                seg_start = max(0, start - pad_onset)
                seg_end = idx * frame_length_in_sec + pad_offset
                speech_segments = (
                    torch.cat((speech_segments, torch.tensor([seg_start, seg_end]).unsqueeze(0)), 0)
                    if seg_end > seg_start
                    else speech_segments
                )
                start = idx * frame_length_in_sec
                speech = False
        elif sequence[idx] > onset:
            start = idx * frame_length_in_sec
            speech = True

    if speech:
        seg_end = len(sequence) * frame_length_in_sec + pad_offset
        new_seg = torch.tensor([max(0, start - pad_onset), seg_end]).unsqueeze(0)
        speech_segments = torch.cat((speech_segments, new_seg), 0)

    return merge_overlap_segment(speech_segments)


def reference_remove_segments(
    original_segments: torch.Tensor,
    to_be_removed_segments: torch.Tensor,
) -> torch.Tensor:
    remaining = original_segments
    for row in to_be_removed_segments:
        remaining = remaining[remaining.eq(row).all(dim=1).logical_not()]
    return remaining


def reference_filtering(speech_segments: torch.Tensor, per_args: dict[str, float]) -> torch.Tensor:
    if speech_segments.numel() == 0:
        return speech_segments
    min_duration_on = per_args.get('min_duration_on', 0.0)
    min_duration_off = per_args.get('min_duration_off', 0.0)
    filter_speech_first = per_args.get('filter_speech_first', 1.0)
    segments = speech_segments

    def drop_short_gaps(current: torch.Tensor) -> torch.Tensor:
        non_speech = get_gap_segments(current)
        short_non_speech = reference_remove_segments(non_speech, filter_short_segments(non_speech, min_duration_off))
        return merge_overlap_segment(torch.cat((current, short_non_speech), 0))

    if filter_speech_first == 1.0:
        segments = filter_short_segments(segments, min_duration_on) if min_duration_on > 0.0 else segments
        segments = drop_short_gaps(segments) if min_duration_off > 0.0 else segments
    else:
        segments = drop_short_gaps(segments) if min_duration_off > 0.0 else segments
        segments = filter_short_segments(segments, min_duration_on) if min_duration_on > 0.0 else segments
    return segments


def assert_tensors_equal_with_nans(actual: torch.Tensor, expected: torch.Tensor, message: str) -> None:
    assert actual.shape == expected.shape, f"{message}: shape mismatch"
    assert actual.dtype == expected.dtype, f"{message}: dtype mismatch"
    assert torch.equal(torch.isnan(actual), torch.isnan(expected)), f"{message}: NaN mask mismatch"
    non_nan = ~torch.isnan(expected)
    assert torch.equal(actual[non_nan], expected[non_nan]), f"{message}: value mismatch"


class TestVADUtils:
    @pytest.mark.parametrize(
        ("predictions", "onset", "offset", "frame_length_in_sec", "expected"),
        [
            pytest.param(
                [0.6, 0.5, 0.6, 0.4],
                0.5,
                0.5,
                1.0,
                [[0.0, 3.0]],
                id="equal-threshold-holds-active-state",
            ),
            pytest.param(
                [0.5, 0.5, 0.6, 0.5, 0.4],
                0.5,
                0.5,
                1.0,
                [[2.0, 4.0]],
                id="initial-equality-does-not-start-speech",
            ),
            pytest.param(
                [0.7, 0.5, 0.5, 0.3],
                0.6,
                0.4,
                1.0,
                [[0.0, 3.0]],
                id="conventional-hysteresis-dead-zone",
            ),
            pytest.param(
                [0.5, 0.5, 0.5, 0.7, 0.5, 0.3],
                0.4,
                0.6,
                1.0,
                [[0.0, 1.0], [2.0, 4.0]],
                id="overlap-regime-toggles-state",
            ),
            pytest.param(
                [0.75, 0.25],
                0.25,
                0.75,
                1.0,
                [[0.0, 1.0]],
                id="overlap-regime-exact-boundaries",
            ),
            pytest.param(
                [0.6, 0.6],
                0.5,
                0.5,
                0.08,
                [[0.0, 0.16]],
                id="final-active-frame-uses-full-duration",
            ),
        ],
    )
    @pytest.mark.unit
    def test_binarization_vectorized_hysteresis(self, predictions, onset, offset, frame_length_in_sec, expected):
        segments = binarization_vectorized(
            torch.tensor(predictions),
            {
                'onset': onset,
                'offset': offset,
                'pad_onset': 0.0,
                'pad_offset': 0.0,
                'frame_length_in_sec': frame_length_in_sec,
            },
        )

        torch.testing.assert_close(segments, torch.tensor(expected))

    @pytest.mark.parametrize(
        ("predictions", "expected"),
        [
            pytest.param([0.6, 0.6], [[0.0, 0.16]], id="speech-runs-to-end-of-audio"),
            pytest.param([0.1, 0.1, 0.9], [[0.16, 0.24]], id="lone-active-final-frame"),
            pytest.param([0.9, 0.9, 0.1, 0.9, 0.9], [[0.0, 0.16], [0.24, 0.4]], id="trailing-matches-interior"),
        ],
    )
    @pytest.mark.unit
    def test_binarization_final_active_frame_uses_full_duration(self, predictions, expected):
        per_args = {
            'onset': 0.5,
            'offset': 0.5,
            'pad_onset': 0.0,
            'pad_offset': 0.0,
            'frame_length_in_sec': 0.08,
        }
        sequence = torch.tensor(predictions)

        segments = binarization(sequence, per_args)

        torch.testing.assert_close(segments, torch.tensor(expected))
        torch.testing.assert_close(segments, binarization_vectorized(sequence, per_args))

    @pytest.mark.parametrize(
        "predictions",
        [
            pytest.param([], id="empty-input"),
            pytest.param([0.1, 0.2], id="no-speech"),
        ],
    )
    @pytest.mark.unit
    def test_binarization_vectorized_empty_result_shape(self, predictions):
        segments = binarization_vectorized(
            torch.tensor(predictions),
            {
                'onset': 0.5,
                'offset': 0.5,
                'pad_onset': 0.0,
                'pad_offset': 0.0,
                'frame_length_in_sec': 1.0,
            },
        )

        assert segments.shape == (0, 2)

    @pytest.mark.parametrize(
        ("predictions", "recording_offset", "unit_10ms_frame_count", "expected"),
        [
            pytest.param(
                [
                    [0.6, 0.4],
                    [0.5, 0.6],
                    [0.6, 0.5],
                    [0.4, 0.4],
                    [0.4, 0.6],
                ],
                1.25,
                8,
                [[[[1.25, 1.49]], [[1.33, 1.49], [1.57, 1.65]]]],
                id="two-speakers-with-offset-and-eight-frame-units",
            )
        ],
    )
    @pytest.mark.unit
    def test_predlist_to_timestamps_preserves_speakers_offset_and_frame_length(
        self, predictions, recording_offset, unit_10ms_frame_count, expected
    ):
        timestamps = predlist_to_timestamps(
            batch_preds_list=[torch.tensor([predictions])],
            audio_rttm_map_dict={'session': {'offset': recording_offset}},
            cfg_vad_params={},
            unit_10ms_frame_count=unit_10ms_frame_count,
            bypass_postprocessing=True,
        )

        assert timestamps == expected

    @pytest.mark.parametrize(
        ("num_frames", "overlap", "window_sec", "shift_sec", "dtype"),
        [
            pytest.param(120, 0.875, 0.63, 0.01, torch.float32, id="default-high-overlap-f32"),
            pytest.param(95, 0.5, 0.31, 0.02, torch.float32, id="shift-20ms-overlap-half"),
            pytest.param(73, 0.0, 0.15, 0.03, torch.float64, id="zero-overlap-f64"),
        ],
    )
    @pytest.mark.unit
    def test_generate_overlap_vad_seq_mean_matches_loop_oracle_via_prefix_sum(
        self,
        monkeypatch: pytest.MonkeyPatch,
        num_frames: int,
        overlap: float,
        window_sec: float,
        shift_sec: float,
        dtype: torch.dtype,
    ) -> None:
        generator = torch.Generator().manual_seed(17)
        frame = torch.rand(num_frames, generator=generator, dtype=dtype)
        per_args = {
            'overlap': overlap,
            'window_length_in_sec': window_sec,
            'shift_length_in_sec': shift_sec,
            'frame_len': 0.01,
        }
        expected = reference_overlap_vad_seq(frame, per_args, 'mean')
        cumsum_calls: list[int] = []
        original_cumsum = torch.cumsum

        def counted_cumsum(input_tensor: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            cumsum_calls.append(1)
            return original_cumsum(input_tensor, *args, **kwargs)

        monkeypatch.setattr(torch, 'cumsum', counted_cumsum)

        actual = generate_overlap_vad_seq_per_tensor(frame, per_args, 'mean')

        assert cumsum_calls == [1], "finite mean overlap smoothing must use the prefix-sum fast path"
        assert actual.dtype == expected.dtype, "mean overlap smoothing must preserve float32 output dtype"
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-6)

    @pytest.mark.unit
    def test_generate_overlap_vad_seq_mean_preserves_nonfinite_isolation(self) -> None:
        generator = torch.Generator().manual_seed(23)
        frame = torch.rand(80, generator=generator, dtype=torch.float32)
        frame[0] = float('nan')
        frame[16] = float('inf')
        per_args = {
            'overlap': 0.75,
            'window_length_in_sec': 0.31,
            'shift_length_in_sec': 0.01,
            'frame_len': 0.01,
        }
        expected = reference_overlap_vad_seq(frame, per_args, 'mean')

        actual = generate_overlap_vad_seq_per_tensor(frame, per_args, 'mean')

        assert torch.equal(torch.isnan(actual), torch.isnan(expected)), "NaN positions must match loop oracle"
        assert torch.equal(torch.isinf(actual), torch.isinf(expected)), "Inf positions must match loop oracle"
        finite = torch.isfinite(expected)
        torch.testing.assert_close(actual[finite], expected[finite], rtol=0.0, atol=1e-6)

    @pytest.mark.parametrize(
        ("num_frames", "overlap", "window_sec", "shift_sec", "dtype", "first_value"),
        [
            pytest.param(120, 0.875, 0.63, 0.01, torch.float32, 0.25, id="default-high-overlap-f32"),
            pytest.param(95, 0.5, 0.31, 0.02, torch.float32, float('nan'), id="shift-20ms-with-nan"),
            pytest.param(73, 0.0, 0.15, 0.03, torch.float64, 0.75, id="zero-overlap-f64"),
        ],
    )
    @pytest.mark.unit
    def test_generate_overlap_vad_seq_median_matches_loop_oracle_bit_exact_via_chunked_nanquantile(
        self,
        monkeypatch: pytest.MonkeyPatch,
        num_frames: int,
        overlap: float,
        window_sec: float,
        shift_sec: float,
        dtype: torch.dtype,
        first_value: float,
    ) -> None:
        generator = torch.Generator().manual_seed(29)
        frame = torch.rand(num_frames, generator=generator, dtype=dtype)
        frame[0] = first_value
        per_args = {
            'overlap': overlap,
            'window_length_in_sec': window_sec,
            'shift_length_in_sec': shift_sec,
            'frame_len': 0.01,
        }
        expected = reference_overlap_vad_seq(frame, per_args, 'median')
        nanquantile_calls: list[int] = []
        original_nanquantile = torch.nanquantile

        def counted_nanquantile(input_tensor: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            nanquantile_calls.append(1)
            return original_nanquantile(input_tensor, *args, **kwargs)

        monkeypatch.setattr(torch, 'nanquantile', counted_nanquantile)

        actual = generate_overlap_vad_seq_per_tensor(frame, per_args, 'median')

        assert (
            len(nanquantile_calls) == 1
        ), "chunked median smoothing must call torch.nanquantile per chunk, not per frame"
        assert_tensors_equal_with_nans(actual, expected, "median overlap smoothing must be bit-exact")

    @pytest.mark.unit
    def test_generate_overlap_vad_seq_rejects_invalid_jump_and_method(self) -> None:
        frame = torch.rand(10, dtype=torch.float32)
        invalid_jump_args = {
            'overlap': 0.99,
            'window_length_in_sec': 0.15,
            'shift_length_in_sec': 0.01,
            'frame_len': 0.01,
        }
        valid_args = {
            'overlap': 0.5,
            'window_length_in_sec': 0.15,
            'shift_length_in_sec': 0.01,
            'frame_len': 0.01,
        }

        with pytest.raises(ValueError, match="jump_on_frame=0 < 1"):
            generate_overlap_vad_seq_per_tensor(frame, invalid_jump_args, 'mean')
        with pytest.raises(ValueError, match="smoothing_method should be either mean or median"):
            generate_overlap_vad_seq_per_tensor(frame, valid_args, 'mode')

    @pytest.mark.parametrize(
        ("onset", "offset", "pad_onset", "pad_offset", "frame_length_in_sec"),
        [
            pytest.param(0.7, 0.3, 0.05, 0.05, 0.01, id="conventional-hysteresis-with-padding"),
            pytest.param(0.5, 0.5, 0.0, 0.0, 0.02, id="equal-thresholds-no-padding"),
            pytest.param(0.35, 0.65, 0.02, 0.04, 0.08, id="overlap-regime-with-padding"),
        ],
    )
    @pytest.mark.unit
    def test_binarization_matches_loop_oracle_bit_exact_via_vectorized_path(
        self,
        monkeypatch: pytest.MonkeyPatch,
        onset: float,
        offset: float,
        pad_onset: float,
        pad_offset: float,
        frame_length_in_sec: float,
    ) -> None:
        generator = torch.Generator().manual_seed(31)
        sequence = torch.rand(400, generator=generator, dtype=torch.float32)
        sequence[5] = float('nan')
        per_args = {
            'onset': onset,
            'offset': offset,
            'pad_onset': pad_onset,
            'pad_offset': pad_offset,
            'frame_length_in_sec': frame_length_in_sec,
        }
        expected = reference_binarization(sequence, per_args)
        cummax_calls: list[int] = []
        original_cummax = torch.cummax

        def counted_cummax(input_tensor: torch.Tensor, *args: object, **kwargs: object):
            cummax_calls.append(1)
            return original_cummax(input_tensor, *args, **kwargs)

        monkeypatch.setattr(torch, 'cummax', counted_cummax)

        actual = binarization(sequence, per_args)
        empty_actual = binarization(torch.tensor([0.1, 0.1]), {'onset': 0.5, 'offset': 0.5})
        shrunk_empty = binarization(
            torch.tensor([0.1, 0.9, 0.1]),
            {'onset': 0.5, 'offset': 0.5, 'pad_onset': -0.05, 'pad_offset': -0.05, 'frame_length_in_sec': 0.01},
        )

        assert len(cummax_calls) == 3, "binarization must run the vectorized cummax hysteresis path"
        assert torch.equal(actual, expected), "binarization must match loop oracle bit-for-bit"
        assert empty_actual.shape == torch.Size([0]), "empty binarization result must preserve shape (0,)"
        assert shrunk_empty.shape == torch.Size([0]), "all-filtered binarization result must preserve shape (0,)"

    @pytest.mark.unit
    def test_binarization_preserves_float64_timestamp_precision_at_large_frame_indices(self) -> None:
        sequence = torch.zeros(10_005, dtype=torch.float32)
        sequence[10_000:10_003] = 0.9
        per_args = {
            'onset': 0.5,
            'offset': 0.5,
            'pad_onset': 0.0,
            'pad_offset': 0.0,
            'frame_length_in_sec': 0.01,
        }
        expected = reference_binarization(sequence, per_args)

        actual = binarization(sequence, per_args)

        assert torch.equal(
            actual, expected
        ), "timestamps at large frame indices must match float64-then-float32 oracle"

    @pytest.mark.parametrize("filter_speech_first", [1.0, 0.0], ids=["speech-first", "nonspeech-first"])
    @pytest.mark.unit
    def test_filtering_matches_oracle_bit_exact_without_calling_remove_segments(
        self,
        monkeypatch: pytest.MonkeyPatch,
        filter_speech_first: float,
    ) -> None:
        speech_segments = torch.tensor(
            [[0.0, 0.1], [0.15, 0.6], [1.2, 1.3], [1.35, 2.0], [2.5, 2.55]],
            dtype=torch.float32,
        )
        per_args = {
            'min_duration_on': 0.12,
            'min_duration_off': 0.1,
            'filter_speech_first': filter_speech_first,
        }
        expected = reference_filtering(speech_segments, per_args)
        remove_calls: list[int] = []
        original_remove = vad_utils.remove_segments

        def counted_remove(orig: torch.Tensor, rm: torch.Tensor) -> torch.Tensor:
            remove_calls.append(1)
            return original_remove(orig, rm)

        monkeypatch.setattr(vad_utils, 'remove_segments', counted_remove)

        actual = filtering(speech_segments, per_args)
        empty_1d = filtering(torch.empty(0), per_args)
        empty_2d = filtering(torch.empty((0, 2)), per_args)

        assert remove_calls == [], "filtering must select short gaps directly without calling remove_segments"
        assert torch.equal(actual, expected), "filtering must match reference oracle bit-for-bit"
        assert empty_1d.shape == torch.Size([0]), "filtering must preserve (0,) empty shape"
        assert empty_2d.shape == torch.Size([0, 2]), "filtering must preserve (0, 2) empty shape"

    @pytest.mark.unit
    def test_remove_segments_matches_loop_oracle_via_isin_and_chunked_fallback(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        original_f32 = torch.tensor(
            [
                [-0.0, 1.0],
                [0.0, 1.0],
                [float('nan'), 2.0],
                [float('inf'), float('-inf')],
                [3.0, 4.0],
                [3.0, 4.0],
                [5.0, 6.0],
            ],
            dtype=torch.float32,
        )
        to_remove_f32 = torch.tensor(
            [
                [0.0, 1.0],
                [float('nan'), 2.0],
                [float('inf'), float('-inf')],
                [9.0, 10.0],
            ],
            dtype=torch.float32,
        )
        expected_f32 = reference_remove_segments(original_f32, to_remove_f32)
        original_f64 = original_f32.to(torch.float64)
        to_remove_f64 = to_remove_f32.to(torch.float64)
        expected_f64 = reference_remove_segments(original_f64, to_remove_f64)
        isin_calls: list[int] = []
        original_isin = torch.isin

        def counted_isin(
            elements: torch.Tensor, test_elements: torch.Tensor, *args: object, **kwargs: object
        ) -> torch.Tensor:
            isin_calls.append(1)
            return original_isin(elements, test_elements, *args, **kwargs)

        monkeypatch.setattr(torch, 'isin', counted_isin)

        actual_f32 = remove_segments(original_f32, to_remove_f32)
        actual_f64 = remove_segments(original_f64, to_remove_f64)
        actual_all_nan_rm = remove_segments(original_f32, torch.tensor([[float('nan'), 1.0]], dtype=torch.float32))
        actual_empty = remove_segments(original_f32, torch.empty((0, 2), dtype=torch.float32))

        assert isin_calls == [1], "float32 2-column remove_segments must use the torch.isin fast path"
        assert_tensors_equal_with_nans(actual_f32, expected_f32, "float32 remove_segments must match loop oracle")
        assert_tensors_equal_with_nans(
            actual_f64, expected_f64, "float64 remove_segments fallback must match loop oracle"
        )
        assert_tensors_equal_with_nans(actual_all_nan_rm, original_f32, "all-NaN removal list must keep all segments")
        assert_tensors_equal_with_nans(actual_empty, original_f32, "empty removal list must keep all segments")

    @pytest.mark.parametrize("perc", [0, 1, 50, 99, 100], ids=["p0", "p1", "p50", "p99", "p100"])
    @pytest.mark.unit
    def test_percentile_matches_sorted_oracle_via_kthvalue(
        self,
        monkeypatch: pytest.MonkeyPatch,
        perc: int,
    ) -> None:
        generator = torch.Generator().manual_seed(37)
        data = torch.rand(500, generator=generator, dtype=torch.float32)
        expected_idx = max(0, int(math.ceil((len(data) * perc) / 100)) - 1)
        expected = float(sorted(data)[expected_idx])
        kthvalue_calls: list[int] = []
        sorted_calls: list[int] = []
        original_kthvalue = torch.kthvalue
        original_sorted = builtins.sorted

        def counted_kthvalue(input_tensor: torch.Tensor, k: int, *args: object, **kwargs: object):
            kthvalue_calls.append(k)
            return original_kthvalue(input_tensor, k, *args, **kwargs)

        def counted_sorted(iterable: object, *args: object, **kwargs: object):
            sorted_calls.append(1)
            return original_sorted(iterable, *args, **kwargs)

        monkeypatch.setattr(torch, 'kthvalue', counted_kthvalue)
        monkeypatch.setattr(builtins, 'sorted', counted_sorted)

        actual = percentile(data, perc)
        list_fallback = percentile([3.0, 1.0, 2.0], perc)

        assert len(kthvalue_calls) == 1, "1D tensor percentile must use torch.kthvalue"
        assert len(sorted_calls) == 1, "sorted fallback must run only for non-tensor sequences"
        assert actual == expected, "percentile must match sorted oracle bit-for-bit"
        expected_list_idx = max(0, int(math.ceil((3 * perc) / 100)) - 1)
        assert list_fallback == float([1.0, 2.0, 3.0][expected_list_idx])

    @pytest.mark.unit
    def test_cal_vad_onset_offset_relative_and_table_match_oracle_without_python_min_max(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        generator = torch.Generator().manual_seed(41)
        sequence = torch.rand(300, generator=generator, dtype=torch.float32)
        ref_min = min(sequence)
        ref_max = max(sequence)
        expected_relative = (
            float(ref_min + 0.6 * (ref_max - ref_min)),
            float(ref_min + 0.4 * (ref_max - ref_min)),
        )
        expected_absolute = (0.6, 0.4)
        p1 = float(sorted(sequence)[int(math.ceil((len(sequence) * 1) / 100)) - 1])
        p99 = float(sorted(sequence)[int(math.ceil((len(sequence) * 99) / 100)) - 1])
        expected_percentile = (float(p1 + 0.6 * (p99 - p1)), float(p1 + 0.4 * (p99 - p1)))
        python_min_calls: list[int] = []
        original_min = builtins.min

        def counted_min(*args: object, **kwargs: object):
            python_min_calls.append(1)
            return original_min(*args, **kwargs)

        monkeypatch.setattr(builtins, 'min', counted_min)

        actual_relative = cal_vad_onset_offset('relative', 0.6, 0.4, sequence)
        actual_absolute = cal_vad_onset_offset('absolute', 0.6, 0.4, sequence)
        actual_percentile = cal_vad_onset_offset('percentile', 0.6, 0.4, sequence)
        actual_list_relative = cal_vad_onset_offset('relative', 0.6, 0.4, [0.2, 0.8])
        table = generate_vad_segment_table_per_tensor(
            sequence,
            {
                'onset': 0.7,
                'offset': 0.3,
                'pad_onset': 0.02,
                'pad_offset': 0.02,
                'min_duration_on': 0.05,
                'min_duration_off': 0.05,
                'filter_speech_first': 1.0,
                'frame_length_in_sec': 0.01,
            },
        )
        empty_table = generate_vad_segment_table_per_tensor(torch.tensor([0.1, 0.1]), {'onset': 0.5, 'offset': 0.5})

        assert (
            len(python_min_calls) == 1
        ), "tensor relative scale must avoid Python min(); only list fallback calls min()"
        assert actual_relative == expected_relative, "relative thresholds must match baseline bit-for-bit"
        assert actual_absolute == expected_absolute, "absolute thresholds must match baseline"
        assert actual_percentile == expected_percentile, "percentile thresholds must match baseline bit-for-bit"
        assert actual_list_relative == (
            0.2 + 0.6 * (0.8 - 0.2),
            0.2 + 0.4 * (0.8 - 0.2),
        ), "list fallback must preserve relative scale"
        assert table.ndim == 2 and table.shape[1] == 3, "segment table must return (num_segments, 3) tensor"
        assert empty_table.shape == torch.Size([0]), "empty segment table must preserve shape (0,)"
