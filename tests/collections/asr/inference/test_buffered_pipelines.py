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

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from omegaconf import OmegaConf

from nemo.collections.asr.inference.factory.pipeline_builder import PipelineBuilder
from nemo.collections.asr.inference.pipelines import base_pipeline
from nemo.collections.asr.inference.pipelines.buffered_ctc_pipeline import BufferedCTCPipeline
from nemo.collections.asr.inference.streaming.framing.request import Frame
from nemo.collections.asr.inference.streaming.framing.request_options import ASRRequestOptions
from nemo.collections.asr.inference.streaming.state.rnnt_state import RNNTStreamingState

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
    return PipelineBuilder.build_pipeline(cfg)


@pytest.mark.with_downloads
@pytest.mark.unit
@pytest.mark.parametrize("decoding_type, stateful", PIPELINES)
def test_whole_frame_contexts_are_counted_exactly(decoding_type, stateful):
    # 0.56 s is 7 frames of 0.08 s, but 0.56 / 0.08 is 7.000000000000001 in floating point.
    pipeline = _buffered_pipeline(
        decoding_type,
        left_padding_size=5.6,
        chunk_size=0.56,
        right_padding_size=0.56,
        stateful=stateful,
    )

    assert pipeline.context_frames.chunk == 7
    assert pipeline.mid_delay == 14
    if stateful:
        assert pipeline.chunk_size == pytest.approx(0.56)
        assert pipeline.right_padding_size == pytest.approx(0.56)


@pytest.mark.with_downloads
@pytest.mark.unit
def test_stateful_rnnt_pipeline_rounds_partial_frames_up():
    pipeline = _buffered_pipeline("rnnt", left_padding_size=5.6, chunk_size=0.5, right_padding_size=0.56)

    frames = (pipeline.context_frames.left, pipeline.context_frames.chunk, pipeline.context_frames.right)
    assert frames == (70, 7, 7)
    assert pipeline.chunk_size == pytest.approx(0.56)


@pytest.mark.with_downloads
@pytest.mark.unit
@pytest.mark.parametrize("decoding_type, stateful", PIPELINES)
def test_shipped_contexts_keep_their_frame_counts(decoding_type, stateful):
    cfg = OmegaConf.load(CONFIG_DIR / f"buffered_{decoding_type}.yaml").streaming
    pipeline = _buffered_pipeline(
        decoding_type,
        cfg.left_padding_size,
        cfg.chunk_size,
        cfg.right_padding_size,
        stateful=stateful,
    )

    assert (pipeline.context_frames.chunk, pipeline.mid_delay) == (60, 80)
    assert pipeline.expected_feature_buffer_len == 800


@pytest.mark.with_downloads
@pytest.mark.unit
@pytest.mark.parametrize("decoding_type, stateful", PIPELINES)
def test_buffered_pipelines_reject_a_window_stride_of_partial_samples(decoding_type, stateful):
    # A 10 ms window stride is 220.5 samples at 22.05 kHz.
    with pytest.raises(ValueError, match="not a whole number of samples"):
        _buffered_pipeline(
            decoding_type,
            left_padding_size=5.6,
            chunk_size=0.56,
            right_padding_size=0.56,
            stateful=stateful,
            sample_rate=22050,
        )


@pytest.mark.with_downloads
@pytest.mark.unit
@pytest.mark.parametrize(
    "decoding_type, stateful, chunk_size, chunk_samples",
    [
        # 16.04 s rounds up to 201 frames, 257280 samples; int(16.08 * 16000) is 257279.
        ("rnnt", True, 16.04, 257280),
        # int(1.005 * 16000) is 16079.
        ("rnnt", False, 1.005, 16080),
        ("ctc", None, 1.005, 16080),
    ],
)
def test_requests_hold_the_whole_chunk_in_samples(decoding_type, stateful, chunk_size, chunk_samples):
    pipeline = _buffered_pipeline(
        decoding_type, left_padding_size=5.6, chunk_size=chunk_size, right_padding_size=0.56, stateful=stateful
    )
    request_generator = pipeline.get_request_generator()
    request_generator.set_audio_filepaths(
        ["/nonexistent/a.wav"], [ASRRequestOptions()], audio_samples=[torch.zeros(chunk_samples)]
    )

    requests = [request for batch in request_generator for request in batch]

    assert [(request.size, request.valid_size, request.is_last) for request in requests] == [
        (chunk_samples, chunk_samples, True)
    ]


@pytest.mark.with_downloads
@pytest.mark.unit
@pytest.mark.parametrize("decoding_type, stateful", PIPELINES)
@pytest.mark.parametrize("chunk_size", [0.00001, 0.0, -0.08])
def test_a_chunk_of_no_samples_is_rejected(decoding_type, stateful, chunk_size):
    # 0.00001 s is 0.16 samples at 16 kHz, which rounds to zero.
    with pytest.raises(ValueError, match="at least one sample"):
        _buffered_pipeline(
            decoding_type, left_padding_size=5.6, chunk_size=chunk_size, right_padding_size=0.56, stateful=stateful
        )


@pytest.mark.with_downloads
@pytest.mark.unit
@pytest.mark.parametrize("decoding_type, stateful", PIPELINES)
def test_left_and_right_contexts_of_zero_are_accepted(decoding_type, stateful):
    pipeline = _buffered_pipeline(
        decoding_type, left_padding_size=0.0, chunk_size=0.56, right_padding_size=0.0, stateful=stateful
    )

    frames = pipeline.context_frames
    assert (frames.left, frames.chunk, frames.right) == (0, 7, 0)
    assert pipeline.buffer_size_in_samples == 8960


# Contexts that are whole frames of 1280 samples, but whose sum in seconds is just below a whole sample:
# 0.08 + 0.56 + 0.72 s is 21759.99... samples, and 0.0 + 0.08 + 0.48 s is 8959.99... samples.
RIGHT_PADDED_CASES = [
    # decoding_type, stateful, contexts (s), buffer samples, padding samples, restored frames, after a second chunk
    ("rnnt", True, (0.08, 0.56, 0.72), 21760, 12800, 10, (3840, 3)),
    ("ctc", None, (0.08, 0.56, 0.72), 21760, 12800, 10, (3840, 3)),
    ("rnnt", True, (0.0, 0.08, 0.48), 8960, 7680, 6, (6400, 5)),
    ("rnnt", False, (0.0, 0.08, 0.48), 8960, 7680, 6, (6400, 5)),
]


@pytest.mark.with_downloads
@pytest.mark.unit
@pytest.mark.parametrize(
    "decoding_type, stateful, contexts, buffer_samples, padding_samples, restored_frames, after_second_chunk",
    RIGHT_PADDED_CASES,
)
def test_right_padded_streams_restore_whole_padding_frames(
    decoding_type, stateful, contexts, buffer_samples, padding_samples, restored_frames, after_second_chunk
):
    left_padding_size, chunk_size, right_padding_size = contexts
    pipeline = _buffered_pipeline(
        decoding_type,
        left_padding_size=left_padding_size,
        chunk_size=chunk_size,
        right_padding_size=right_padding_size,
        stateful=stateful,
    )
    chunk_samples = buffer_samples - padding_samples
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
    assert bufferer.buffer_size == buffer_samples

    def left_padding(stream_id: int) -> int:
        return int(bufferer.left_padding[bufferer.stream_id2slot[stream_id]])

    assert step([chunk(0, is_first=True), chunk(1, is_first=True)]) == [restored_frames] * 2
    assert [left_padding(i) for i in (0, 1)] == [padding_samples] * 2

    # Stream 1 ends with a padded chunk while stream 0 continues.
    second_padding_samples, second_restored_frames = after_second_chunk
    last_chunk = chunk(1, is_first=False, is_last=True, length=chunk_samples // 2)
    assert step([chunk(0, is_first=False), last_chunk]) == [second_restored_frames] * 2
    assert left_padding(0) == second_padding_samples
    assert 1 not in bufferer.stream_id2slot


@pytest.mark.with_downloads
@pytest.mark.unit
def test_stateless_rnnt_decodes_one_frame_before_the_previous_end_and_stateful_does_not():
    sizes = dict(left_padding_size=5.6, chunk_size=0.56, right_padding_size=0.56)
    stateless = _buffered_pipeline("rnnt", **sizes, stateful=False)
    stateful = _buffered_pipeline("rnnt", **sizes, stateful=True)

    # 70 + 7 + 7 = 84 frames; the chunk ends 14 frames before the buffer end, so it is [69, 76) without the lookback.
    assert stateless.get_cut_off_range(84, is_last=False) == (68, 76)
    assert stateless.greedy_rnnt_decoder.seam_overlap_frames == 1
    # A chunk of whole frames is reported at the same seam that the window moves by.
    assert stateless.greedy_rnnt_decoder.whole_chunk_frames == stateless.greedy_rnnt_decoder.tokens_per_frame == 7
    assert stateful.greedy_rnnt_decoder.seam_overlap_frames == 0
    assert (stateless.overlap_search_th, stateful.overlap_search_th) == (8, None)


@pytest.mark.with_downloads
@pytest.mark.unit
def test_stateless_rnnt_keeps_a_word_decoded_again_at_the_seam_once():
    pipeline = _buffered_pipeline(
        "rnnt", left_padding_size=5.6, chunk_size=0.56, right_padding_size=0.56, stateful=False
    )
    FOR, EX, AM, PLE, COMMA, EACH = 11, 12, 13, 14, 15, 16
    state = RNNTStreamingState()
    state.options = SimpleNamespace(stop_history_eou=800)
    start, end = pipeline.get_cut_off_range(84, is_last=False)

    def decode(is_first: bool, tokens: list[int], timesteps: list[int]) -> None:
        request = Frame(samples=torch.zeros(1), stream_id=0, is_first=is_first, length=1)
        pipeline.run_greedy_decoder(
            state, request, torch.tensor(timesteps), torch.tensor(tokens), start, end, alignment_length=84
        )

    decode(True, [], [])
    decode(False, [FOR, EX, AM, PLE, COMMA], [74, 75, 75, 75, 75])
    # The next step decodes "example," one frame earlier than the 7 frames it moved, and 4 tokens are seen twice.
    decode(False, [EX, AM, PLE, COMMA, EACH], [68, 68, 68, 68, 73])

    assert state.tokens == [FOR, EX, AM, PLE, COMMA, EACH]


@pytest.mark.with_downloads
@pytest.mark.unit
def test_stateless_rnnt_keeps_a_word_decoded_again_after_an_eou_with_a_partial_frame_chunk_once():
    # 0.5 s is 6.25 frames: the window moves back 7 frames, but the previous window ended 6.25 frames back.
    pipeline = _buffered_pipeline(
        "rnnt", left_padding_size=5.6, chunk_size=0.5, right_padding_size=0.56, stateful=False
    )
    Y, CON = 11, 12
    state = RNNTStreamingState()
    state.options = SimpleNamespace(stop_history_eou=800)
    start, end = pipeline.get_cut_off_range(84, is_last=False)
    assert (start, end) == (68, 76)

    # The previous step committed 'y' at frame 75 of a window that ended at 76, then detected an EOU.
    state.update_state({"tokens": [Y], "timesteps": [75], "confidences": [0.5]}, eou_detected=True)
    state.set_last_token(Y, 75)
    state.update_from_decoder_results(68, end)
    state.increment_global_offset(pipeline.tokens_per_frame_float)

    # Frame 69 now spans frames 75.25 to 76.25 of the previous window, so 'y' was decoded again.
    request = Frame(samples=torch.zeros(1), stream_id=0, is_first=False, length=1)
    pipeline.run_greedy_decoder(
        state, request, torch.tensor([69, 72]), torch.tensor([Y, CON]), start, end, alignment_length=84
    )

    assert state.tokens == [Y, CON]


def _frame_warnings(warning: mock.MagicMock) -> list[str]:
    return [call.args[0] for call in warning.call_args_list if "multiple of the model frame" in call.args[0]]


@pytest.mark.with_downloads
@pytest.mark.unit
@pytest.mark.parametrize("decoding_type, stateful", PIPELINES)
def test_a_context_that_is_not_a_multiple_of_the_model_frame_is_warned_about(decoding_type, stateful):
    with mock.patch.object(base_pipeline.logging, "warning") as warning:
        _buffered_pipeline(
            decoding_type, left_padding_size=5.65, chunk_size=0.50, right_padding_size=0.58, stateful=stateful
        )

    messages = _frame_warnings(warning)
    assert len(messages) == 3
    frame = "the model frame (0.080s = 1280 samples"
    assert messages[0].startswith(f"left_padding_size=5.650s (90400 samples) is not a multiple of {frame}")
    assert messages[1].startswith(f"chunk_size=0.500s (8000 samples) is not a multiple of {frame}")
    assert messages[2].startswith(f"right_padding_size=0.580s (9280 samples) is not a multiple of {frame}")


@pytest.mark.with_downloads
@pytest.mark.unit
def test_a_context_one_sample_longer_than_a_whole_frame_is_warned_about():
    with mock.patch.object(base_pipeline.logging, "warning") as warning:
        _buffered_pipeline(
            "rnnt", left_padding_size=5.6, chunk_size=0.5600625, right_padding_size=0.56, stateful=False
        )

    # The seconds alone, 0.560s and 0.080s, would hide the extra sample.
    assert _frame_warnings(warning) == [
        "chunk_size=0.560s (8961 samples) is not a multiple of the model frame "
        "(0.080s = 1280 samples = window_stride * subsampling_factor). Use a multiple of 0.080s."
    ]


@pytest.mark.with_downloads
@pytest.mark.unit
@pytest.mark.parametrize("decoding_type, stateful", PIPELINES)
def test_contexts_that_are_whole_frames_are_not_warned_about(decoding_type, stateful):
    with mock.patch.object(base_pipeline.logging, "warning") as warning:
        _buffered_pipeline(
            decoding_type, left_padding_size=5.6, chunk_size=0.56, right_padding_size=0.56, stateful=stateful
        )

    assert _frame_warnings(warning) == []
