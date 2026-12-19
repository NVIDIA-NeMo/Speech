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

import pytest
from omegaconf import OmegaConf

from nemo.collections.asr.inference.pipelines.buffered_ctc_pipeline import BufferedCTCPipeline
from nemo.collections.asr.inference.pipelines.buffered_rnnt_pipeline import BufferedRNNTPipeline

# 0.01 * 8: the model stride as get_model_stride computes it for 8x subsampling
MODEL_STRIDE_IN_SECS = 0.01 * 8


def make_cfg(chunk_size: float, left_padding_size: float, right_padding_size: float, stateful: bool):
    return OmegaConf.create(
        {
            "asr_output_granularity": "segment",
            "return_tail_result": False,
            "streaming": {
                "sample_rate": 16000,
                "stateful": stateful,
                "batch_size": 1,
                "chunk_size": chunk_size,
                "left_padding_size": left_padding_size,
                "right_padding_size": right_padding_size,
                "padding_mode": "left",
                "word_boundary_tolerance": 4,
            },
            "endpointing": {"stop_history_eou": 800, "residue_tokens_at_end": 2},
        }
    )


def make_pipeline_without_model(pipeline_cls):
    """Pipeline with only the model attributes that init_parameters reads"""
    pipeline = pipeline_cls.__new__(pipeline_cls)
    pipeline.window_stride = 0.01
    pipeline.model_stride_in_secs = MODEL_STRIDE_IN_SECS
    pipeline.punctuation_ids = set()
    pipeline.language_token_ids = set()
    return pipeline


@pytest.mark.unit
@pytest.mark.parametrize("stateful", [True, False])
def test_buffered_rnnt_whole_frame_sizes_are_not_rounded_up(stateful: bool):
    # 0.56 / 0.08 == 7.000000000000001 in floating point
    pipeline = make_pipeline_without_model(BufferedRNNTPipeline)
    pipeline.init_parameters(
        make_cfg(chunk_size=0.56, left_padding_size=5.6, right_padding_size=0.56, stateful=stateful)
    )

    assert pipeline.tokens_per_frame == 7
    assert pipeline.tokens_per_left_padding == 70
    assert pipeline.tokens_per_right_padding == 7
    assert pipeline.mid_delay == 14
    assert pipeline.chunk_size == pytest.approx(0.56)
    assert pipeline.right_padding_size == pytest.approx(0.56)


@pytest.mark.unit
def test_buffered_rnnt_stateful_partial_frames_are_rounded_up():
    pipeline = make_pipeline_without_model(BufferedRNNTPipeline)
    pipeline.init_parameters(make_cfg(chunk_size=0.5, left_padding_size=5.6, right_padding_size=0.1, stateful=True))

    assert pipeline.tokens_per_frame == 7
    assert pipeline.tokens_per_right_padding == 2
    assert pipeline.chunk_size == pytest.approx(0.56)
    assert pipeline.right_padding_size == pytest.approx(0.16)


@pytest.mark.unit
def test_buffered_ctc_whole_frame_sizes_are_not_rounded_up():
    pipeline = make_pipeline_without_model(BufferedCTCPipeline)
    pipeline.init_parameters(make_cfg(chunk_size=0.56, left_padding_size=5.6, right_padding_size=0.56, stateful=False))

    assert pipeline.tokens_per_frame == 7
    assert pipeline.mid_delay == 14
