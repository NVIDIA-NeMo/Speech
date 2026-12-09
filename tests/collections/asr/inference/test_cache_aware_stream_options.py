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

import types

import pytest

from nemo.collections.asr.inference.pipelines.cache_aware_ctc_pipeline import CacheAwareCTCPipeline
from nemo.collections.asr.inference.pipelines.cache_aware_rnnt_pipeline import CacheAwareRNNTPipeline
from nemo.collections.asr.inference.streaming.framing.request_options import ASRRequestOptions


def _pipeline(default_eou_ms: int, default_eou_end_ms: int):
    return types.SimpleNamespace(
        beam_decoder_computer=None,
        text_processor=types.SimpleNamespace(itn_enabled=False),
        nmt_enabled=False,
        asr_output_granularity="word",
        default_language_code=None,
        prompt_enabled=False,
        stop_history_eou_in_milliseconds=default_eou_ms,
        stop_history_eou_end_in_milliseconds=default_eou_end_ms,
        tokens_per_frame=14,
        model_stride_in_milliseconds=80,
        blank_id=7,
    )


@pytest.mark.unit
@pytest.mark.parametrize("pipeline_cls", [CacheAwareRNNTPipeline, CacheAwareCTCPipeline])
class TestPerStreamEouThresholds:

    def test_end_threshold_below_the_regular_one_is_rejected(self, pipeline_cls):
        options = ASRRequestOptions(stop_history_eou=800, stop_history_eou_end=200)
        with pytest.raises(ValueError, match="stop_history_eou_end"):
            pipeline_cls.create_state(_pipeline(400, 1000), options)

    def test_regular_override_above_the_default_end_threshold_is_rejected(self, pipeline_cls):
        with pytest.raises(ValueError, match="stop_history_eou_end"):
            pipeline_cls.create_state(_pipeline(400, 1000), ASRRequestOptions(stop_history_eou=1200))

    @pytest.mark.parametrize(
        "stream_options, expected_buffer_size",
        [
            (ASRRequestOptions(), 28),  # defaults 400/1000 ms: 13 frames + 1 + 14 per chunk
            (ASRRequestOptions(stop_history_eou=800, stop_history_eou_end=-1), 25),  # end disabled: 10 + 1 + 14
            (ASRRequestOptions(stop_history_eou=800, stop_history_eou_end=800), 25),  # equal thresholds are valid
        ],
    )
    def test_valid_pairs_are_accepted(self, pipeline_cls, stream_options, expected_buffer_size):
        state = pipeline_cls.create_state(_pipeline(400, 1000), stream_options)
        assert state.label_buffer_size == expected_buffer_size
