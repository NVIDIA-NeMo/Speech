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

import pytest
import torch

from nemo.collections.asr.parts.utils.vad_utils import binarization, binarization_vectorized, predlist_to_timestamps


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
