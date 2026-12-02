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

import math
from types import SimpleNamespace

import pytest
import torch

from nemo.collections.asr.models import EncDecCTCModel
from nemo.collections.asr.parts.preprocessing.features import ZERO_LEVEL_SPEC_DB_VAL
from nemo.collections.asr.parts.utils import streaming_utils
from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer, ceil_seconds_to_frames


def _make_streaming_buffer(stream_lengths, pre_encode_cache_size=3):
    buffer_length = max(stream_lengths)
    features = torch.zeros(len(stream_lengths), 1, buffer_length)
    for stream_idx, stream_length in enumerate(stream_lengths):
        features[stream_idx, 0, :stream_length] = (
            torch.arange(1, stream_length + 1, dtype=torch.float32) + 100 * stream_idx
        )

    streaming_buffer = CacheAwareStreamingAudioBuffer.__new__(CacheAwareStreamingAudioBuffer)
    streaming_buffer.buffer = features
    streaming_buffer.buffer_idx = 0
    streaming_buffer.streams_length = torch.tensor(stream_lengths)
    streaming_buffer.step = 0
    streaming_buffer.pad_and_drop_preencoded = False
    streaming_buffer.online_normalization = False
    streaming_buffer.sampling_frames = None
    streaming_buffer.input_features = features.shape[1]
    streaming_buffer.streaming_cfg = SimpleNamespace(
        chunk_size=14,
        shift_size=14,
        pre_encode_cache_size=pre_encode_cache_size,
    )
    return streaming_buffer, features


@pytest.mark.unit
@pytest.mark.parametrize("right_context_size", [None, 8])
@pytest.mark.parametrize("pad_and_drop_preencoded", [False, True])
def test_first_chunk_silence_padding(cache_aware_model_cfg, right_context_size, pad_and_drop_preencoded):
    cache_aware_model_cfg.encoder.att_context_size = [16, 1]
    model = EncDecCTCModel(cfg=cache_aware_model_cfg).cpu()
    streaming_buffer = CacheAwareStreamingAudioBuffer(model, pad_and_drop_preencoded=pad_and_drop_preencoded)
    for stream_idx, length in enumerate((40, 31)):
        features = torch.arange(1, length + 1, dtype=torch.float32) + 100 * stream_idx
        streaming_buffer.append_processed_signal(features.expand(1, cache_aware_model_cfg.encoder.feat_in, -1))
    features, input_lengths = streaming_buffer.get_all_audios()
    streaming_cfg = model.encoder.streaming_cfg
    chunks = (
        list(streaming_buffer)
        if right_context_size is None
        else list(streaming_buffer.iter_with_right_context(right_context_size))
    )

    first = chunks[0]
    audio, lengths = first[:2]
    first_chunk_index = 1 if pad_and_drop_preencoded else 0
    padding = streaming_cfg.pre_encode_cache_size[first_chunk_index]
    chunk_size = streaming_cfg.chunk_size[first_chunk_index]
    assert audio.dtype == features.dtype and audio.device == features.device
    assert lengths.tolist() == [padding + chunk_size] * features.size(0)
    torch.testing.assert_close(
        audio[:, :, :padding], features.new_full((*features.shape[:2], padding), ZERO_LEVEL_SPEC_DB_VAL)
    )
    torch.testing.assert_close(audio[:, :, padding:], features[:, :, :chunk_size])
    if right_context_size is not None:
        torch.testing.assert_close(first[2][:, :, : audio.shape[-1]], audio)

    second_audio, second_lengths = chunks[1][:2]
    shift_size = streaming_cfg.shift_size[first_chunk_index]
    cache_size = streaming_cfg.pre_encode_cache_size[1]
    chunk_size = streaming_cfg.chunk_size[1]
    torch.testing.assert_close(second_audio, features[:, :, shift_size - cache_size : shift_size + chunk_size])
    assert (
        second_lengths.tolist()
        == (input_lengths - shift_size + cache_size).clamp(max=cache_size + chunk_size).tolist()
    )


@pytest.mark.unit
@pytest.mark.parametrize("right_context_size", [0, 8, 24, 40, 104])
@pytest.mark.parametrize("stream_lengths", [(20,), (20, 16)])
def test_iter_with_right_context_preserves_asr_view_and_extends_diar_view(right_context_size, stream_lengths):
    legacy_buffer, _ = _make_streaming_buffer(stream_lengths)
    context_buffer, features = _make_streaming_buffer(stream_lengths)

    legacy_chunks = list(legacy_buffer)
    context_chunks = list(context_buffer.iter_with_right_context(right_context_size))

    assert len(context_chunks) == len(legacy_chunks)
    for step_idx, ((legacy_audio, legacy_lengths), context_chunk) in enumerate(zip(legacy_chunks, context_chunks)):
        asr_audio, asr_lengths, diar_audio, diar_lengths = context_chunk
        torch.testing.assert_close(asr_audio, legacy_audio)
        torch.testing.assert_close(asr_lengths, legacy_lengths)

        if right_context_size == 0:
            assert diar_audio is asr_audio
            assert diar_lengths is asr_lengths
            continue

        cache_size = 3
        chunk_start = step_idx * 14
        expected_width = cache_size + 14 + right_context_size
        assert diar_audio.shape[-1] == expected_width
        expected_lengths = (context_buffer.streams_length - chunk_start + cache_size).clamp(min=0, max=expected_width)
        torch.testing.assert_close(diar_lengths, expected_lengths)

        torch.testing.assert_close(diar_audio[:, :, : asr_audio.shape[-1]], asr_audio)
        future_start = chunk_start + 14
        for stream_idx, stream_length in enumerate(stream_lengths):
            real_future_length = min(right_context_size, max(0, stream_length - future_start))
            torch.testing.assert_close(
                diar_audio[stream_idx, 0, cache_size + 14 : cache_size + 14 + real_future_length],
                features[stream_idx, 0, future_start : future_start + real_future_length],
            )
            assert torch.count_nonzero(diar_audio[stream_idx, 0, cache_size + 14 + real_future_length :]) == 0

    assert legacy_buffer.buffer_idx == context_buffer.buffer_idx
    assert context_buffer.is_buffer_empty()


@pytest.mark.unit
@pytest.mark.parametrize(
    "right_context_size,expected_diar_normalization_lengths",
    [(8, ((20, 16), (9, 5))), (40, ((20, 16), (9, 5)))],
)
def test_diar_view_normalization_uses_real_ragged_lengths(
    monkeypatch, right_context_size, expected_diar_normalization_lengths
):
    streaming_buffer, _ = _make_streaming_buffer((20, 16))
    streaming_buffer.online_normalization = True
    streaming_buffer.model_normalize_type = "per_feature"
    captured_lengths = []

    def capture_normalization(x, seq_len, normalize_type):
        captured_lengths.append(tuple(seq_len.tolist()))
        return x, None, None

    monkeypatch.setattr(streaming_utils, "normalize_batch", capture_normalization)

    list(streaming_buffer.iter_with_right_context(right_context_size))

    diar_normalization_lengths = captured_lengths[1::2]
    assert diar_normalization_lengths == list(expected_diar_normalization_lengths)


class TestCeilSecondsToFrames:
    # The stride of an 8x subsampling model with a 10 ms window stride, computed as get_model_stride() does.
    MODEL_STRIDE_IN_SECS = 0.01 * 8

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "seconds, expected_frames",
        [(0.0, 0), (0.08, 1), (0.56, 7), (1.12, 14), (2.24, 28), (4.48, 56), (5.6, 70), (8.88, 111)],
    )
    def test_whole_frames_give_exactly_that_many_frames(self, seconds, expected_frames):
        assert ceil_seconds_to_frames(seconds, self.MODEL_STRIDE_IN_SECS, exact_frame_counts=True) == expected_frames

    @pytest.mark.unit
    @pytest.mark.parametrize("seconds", [0.0, 0.08, 0.56, 1.12, 2.24, 4.48, 5.6, 8.88])
    def test_without_exact_frame_counts_matches_ceil(self, seconds):
        expected_frames = math.ceil(seconds / self.MODEL_STRIDE_IN_SECS)
        assert ceil_seconds_to_frames(seconds, self.MODEL_STRIDE_IN_SECS, exact_frame_counts=False) == expected_frames

    @pytest.mark.unit
    @pytest.mark.parametrize("exact_frame_counts", [False, True])
    @pytest.mark.parametrize("seconds, expected_frames", [(0.001, 1), (0.081, 2), (0.5, 7), (0.57, 8)])
    def test_partial_frame_rounds_up(self, seconds, expected_frames, exact_frame_counts):
        assert ceil_seconds_to_frames(seconds, self.MODEL_STRIDE_IN_SECS, exact_frame_counts) == expected_frames

    @pytest.mark.unit
    @pytest.mark.parametrize("offset_in_frames, expected_frames", [(1e-9, 7), (-1e-9, 7), (1e-5, 8)])
    def test_only_offsets_within_tolerance_count_as_whole_frames(self, offset_in_frames, expected_frames):
        seconds = (7 + offset_in_frames) * self.MODEL_STRIDE_IN_SECS
        assert ceil_seconds_to_frames(seconds, self.MODEL_STRIDE_IN_SECS, exact_frame_counts=True) == expected_frames
