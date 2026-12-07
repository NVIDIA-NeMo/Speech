# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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


from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from nemo.collections.asr.inference.factory.pipeline_builder import PipelineBuilder
from nemo.collections.asr.inference.pipelines.buffered_ctc_pipeline import BufferedCTCPipeline
from nemo.collections.asr.inference.streaming.framing.request import Frame

CONFIG_DIR = Path(__file__).parents[4] / "examples" / "asr" / "conf" / "asr_streaming_inference"
# A hybrid RNNT/CTC model, so one checkpoint serves both buffered pipelines.
HYBRID_MODEL = "nvidia/parakeet-tdt_ctc-110m"
PIPELINES = [("rnnt", True), ("rnnt", False), ("ctc", None)]


def _buffered_pipeline(
    decoding_type: str,
    left_padding_size: float,
    chunk_size: float,
    right_padding_size: float,
    stateful: bool | None = None,
    exact_frame_counts: bool | None = None,
    sample_rate: int | None = None,
):
    cfg = OmegaConf.load(CONFIG_DIR / f"buffered_{decoding_type}.yaml")
    cfg.asr.model_name = HYBRID_MODEL
    cfg.asr.device = "cpu"
    cfg.asr.compute_dtype = "float32"
    cfg.streaming.left_padding_size = left_padding_size
    cfg.streaming.chunk_size = chunk_size
    cfg.streaming.right_padding_size = right_padding_size
    if stateful is not None:
        cfg.streaming.stateful = stateful
    if sample_rate is not None:
        cfg.streaming.sample_rate = sample_rate
    if exact_frame_counts is None:
        # A configuration written before the option existed.
        del cfg.streaming.exact_frame_counts
    else:
        cfg.streaming.exact_frame_counts = exact_frame_counts
    return PipelineBuilder.build_pipeline(cfg)


@pytest.mark.with_downloads
@pytest.mark.unit
@pytest.mark.parametrize("decoding_type, stateful", PIPELINES)
@pytest.mark.parametrize(
    "exact_frame_counts, expected_frames, expected_mid_delay", [(None, 8, 15), (False, 8, 15), (True, 7, 14)]
)
def test_whole_frame_contexts_are_counted_exactly_only_when_enabled(
    decoding_type, stateful, exact_frame_counts, expected_frames, expected_mid_delay
):
    # 0.56 s is 7 frames of 0.08 s, but 0.56 / 0.08 is 7.000000000000001 in floating point.
    pipeline = _buffered_pipeline(
        decoding_type,
        left_padding_size=5.6,
        chunk_size=0.56,
        right_padding_size=0.56,
        stateful=stateful,
        exact_frame_counts=exact_frame_counts,
    )

    assert pipeline.tokens_per_frame == expected_frames
    assert pipeline.mid_delay == expected_mid_delay
    if stateful:
        assert pipeline.chunk_size == pytest.approx(expected_frames * 0.08)
        assert pipeline.right_padding_size == pytest.approx(expected_frames * 0.08)


@pytest.mark.with_downloads
@pytest.mark.unit
@pytest.mark.parametrize("exact_frame_counts, expected_right_frames", [(False, 8), (True, 7)])
def test_stateful_rnnt_pipeline_rounds_partial_frames_up(exact_frame_counts, expected_right_frames):
    pipeline = _buffered_pipeline(
        "rnnt", left_padding_size=5.6, chunk_size=0.5, right_padding_size=0.56, exact_frame_counts=exact_frame_counts
    )

    frames = (pipeline.tokens_per_left_padding, pipeline.tokens_per_frame, pipeline.tokens_per_right_padding)
    assert frames == (70, 7, expected_right_frames)
    assert pipeline.chunk_size == pytest.approx(0.56)


@pytest.mark.with_downloads
@pytest.mark.unit
@pytest.mark.parametrize("decoding_type, stateful", PIPELINES)
@pytest.mark.parametrize("exact_frame_counts", [False, True])
def test_shipped_contexts_keep_their_frame_counts(decoding_type, stateful, exact_frame_counts):
    cfg = OmegaConf.load(CONFIG_DIR / f"buffered_{decoding_type}.yaml").streaming
    pipeline = _buffered_pipeline(
        decoding_type,
        cfg.left_padding_size,
        cfg.chunk_size,
        cfg.right_padding_size,
        stateful=stateful,
        exact_frame_counts=exact_frame_counts,
    )

    assert cfg.exact_frame_counts is False
    assert (pipeline.tokens_per_frame, pipeline.mid_delay) == (60, 80)
    assert pipeline.expected_feature_buffer_len == 800


@pytest.mark.with_downloads
@pytest.mark.unit
@pytest.mark.parametrize("decoding_type, stateful", PIPELINES)
def test_exact_frame_counts_reject_a_window_stride_of_partial_samples(decoding_type, stateful):
    # A 10 ms window stride is 220.5 samples at 22.05 kHz.
    with pytest.raises(ValueError, match="not a whole number of samples"):
        _buffered_pipeline(
            decoding_type,
            left_padding_size=5.6,
            chunk_size=0.56,
            right_padding_size=0.56,
            stateful=stateful,
            exact_frame_counts=True,
            sample_rate=22050,
        )


@pytest.mark.with_downloads
@pytest.mark.unit
@pytest.mark.parametrize("decoding_type, stateful", [("rnnt", True), ("ctc", None)])
def test_exact_frame_counts_restore_whole_padding_frames_of_right_padded_streams(decoding_type, stateful):
    # 0.08 + 0.56 + 0.72 s is 17 frames of 1280 samples, but 21759.99... samples in floating point.
    pipeline = _buffered_pipeline(
        decoding_type,
        left_padding_size=0.08,
        chunk_size=0.56,
        right_padding_size=0.72,
        stateful=stateful,
        exact_frame_counts=True,
    )
    chunk_samples = 8960
    generator = torch.Generator().manual_seed(0)

    def step(frames: list[Frame]) -> list[int]:
        """Encode one chunk per stream and return the number of leading frames copied from the zero buffer."""
        if isinstance(pipeline, BufferedCTCPipeline):
            output = pipeline.compute_logprobs_from_frames(frames)
            zero_output = pipeline.zero_log_probs
        else:
            output = pipeline.encode_frames(frames)[0].transpose(1, 2)
            zero_output = pipeline.zero_encoded.T
        restored = []
        for stream_output in output:
            num_frames = 0
            while torch.equal(stream_output[num_frames], zero_output[num_frames]):
                num_frames += 1
            restored.append(num_frames)
        return restored

    def chunk(stream_id: int, is_first: bool, is_last: bool = False, length: int = chunk_samples) -> Frame:
        samples = torch.zeros(chunk_samples)
        samples[:length] = 0.1 * torch.randn(length, generator=generator)
        return Frame(samples=samples, stream_id=stream_id, is_first=is_first, is_last=is_last, length=length)

    bufferer = pipeline.bufferer
    assert bufferer.buffer_size == 21760

    def left_padding(stream_id: int) -> int:
        return int(bufferer.left_padding[bufferer.stream_id2slot[stream_id]])

    assert step([chunk(0, is_first=True), chunk(1, is_first=True)]) == [10, 10]
    assert [left_padding(i) for i in (0, 1)] == [12800, 12800]

    # Stream 1 ends with a padded chunk while stream 0 continues.
    assert step([chunk(0, is_first=False), chunk(1, is_first=False, is_last=True, length=4000)]) == [3, 3]
    assert left_padding(0) == 3840
    assert 1 not in bufferer.stream_id2slot
