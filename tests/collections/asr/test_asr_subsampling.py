# SPDX-FileCopyrightText: Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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
import contextlib
import copy
import math
import os
import tempfile
import types
from unittest import mock

import pytest
import torch
from omegaconf import ListConfig, OmegaConf

from nemo.collections.asr.models import ASRModel
from nemo.collections.asr.parts.packed_sequence import pack_encoder_output, packed_slot_layout
from nemo.collections.asr.parts.submodules import subsampling as subsampling_module
from nemo.collections.asr.parts.submodules.subsampling import (
    ConvSubsampling,
    SubsamplingReductionModule,
    _layer_padding,
)
from nemo.core.utils.optional_libs import TRITON_AVAILABLE


@pytest.mark.gpu
class TestASRSubsamplingConvChunking:
    @pytest.mark.with_downloads()
    @pytest.mark.unit
    def test_forward(self):
        asr_model = ASRModel.from_pretrained("stt_en_fastconformer_ctc_large")
        asr_model = asr_model.eval()
        asr_model.preprocessor.featurizer.dither = 0.0
        asr_model.preprocessor.featurizer.pad_to = 0

        len = 512

        input_signal_batch1 = torch.randn(size=(1, len), device=asr_model.device)
        length_batch1 = torch.randint(low=321, high=500, size=[1], device=asr_model.device)

        input_signal_batch4 = torch.randn(size=(4, len), device=asr_model.device)
        length_batch4 = torch.randint(low=321, high=500, size=[4], device=asr_model.device)

        with torch.inference_mode():
            # regular inference
            logprobs_batch1_nosplit, _, _ = asr_model.forward(
                input_signal=input_signal_batch1, input_signal_length=length_batch1
            )
            logprobs_batch4_nosplit, _, _ = asr_model.forward(
                input_signal=input_signal_batch4, input_signal_length=length_batch4
            )

            # force chunking to 2
            asr_model.change_subsampling_conv_chunking_factor(subsampling_conv_chunking_factor=2)

            # chunked inference by channels as batch is 1
            logprobs_batch1_split, _, _ = asr_model.forward(
                input_signal=input_signal_batch1, input_signal_length=length_batch1
            )
            # chunked inference by batch as it is 4 [> 1]
            logprobs_batch4_split, _, _ = asr_model.forward(
                input_signal=input_signal_batch4, input_signal_length=length_batch4
            )

        diff = torch.mean(torch.abs(logprobs_batch1_split - logprobs_batch1_nosplit))
        assert diff <= 0.2
        diff = torch.mean(torch.abs(logprobs_batch4_split - logprobs_batch4_nosplit))
        assert diff <= 0.2


def _streaming_encoder(subsampling="striding", subsampling_factor=8, lookahead=6, cache_size=None):
    """A small cache-aware encoder with causal subsampling, for pre-encode streaming tests.

    ``cache_size`` replaces the subsampling's pre-encode cache of ``subsampling_factor + 1`` frames.
    """
    from nemo.collections.asr.modules.conformer_encoder import ConformerEncoder

    torch.manual_seed(0)
    encoder = ConformerEncoder(
        feat_in=16,
        n_layers=1,
        d_model=16,
        n_heads=4,
        subsampling=subsampling,
        subsampling_factor=subsampling_factor,
        subsampling_conv_channels=8,
        causal_downsampling=True,
        att_context_style="chunked_limited",
        att_context_size=[-1, lookahead],
        conv_context_size="causal",
    )
    if cache_size is not None:
        encoder.pre_encode.get_streaming_cache_size = lambda: [0, cache_size]
        encoder.setup_streaming_params()
    return encoder.eval()


class _StreamingModel(torch.nn.Module):
    """The parts of an ASR model that ``CacheAwareStreamingAudioBuffer`` reads."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self._cfg = OmegaConf.create({"preprocessor": {"normalize": "None", "dither": 0.0, "pad_to": 0}})

    @property
    def device(self):
        return torch.device("cpu")

    @staticmethod
    def from_config_dict(config):
        return torch.nn.Identity()


def _stream_pre_encode(encoder, features, pad_and_drop_preencoded=False):
    """Run ``encoder.pre_encode`` on the chunks of a ``CacheAwareStreamingAudioBuffer``.

    Each chunk drops ``drop_extra_pre_encoded`` frames after subsampling, except the first one without
    ``pad_and_drop_preencoded``, and keeps ``valid_out_len`` frames unless it is the last chunk.
    """
    from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

    buffer = CacheAwareStreamingAudioBuffer(
        model=_StreamingModel(encoder), pad_and_drop_preencoded=pad_and_drop_preencoded
    )
    buffer.append_processed_signal(features.transpose(1, 2))
    cfg = encoder.streaming_cfg
    outputs = []
    for step, (chunk, chunk_lengths) in enumerate(buffer):
        encoded, encoded_len = encoder.pre_encode(x=chunk.transpose(1, 2), lengths=chunk_lengths)
        drop = cfg.drop_extra_pre_encoded if step > 0 or pad_and_drop_preencoded else 0
        encoded = encoded[:, drop : int(encoded_len[0])]
        if not buffer.is_buffer_empty():
            encoded = encoded[:, : cfg.valid_out_len]
        outputs.append(encoded)
    return torch.cat(outputs, dim=1)


def _full_pre_encode(encoder, features, pad_and_drop_preencoded=False):
    """The full-pass frames that streaming should reproduce; padded as ``pad_for_streaming`` pads when asked."""
    from nemo.collections.asr.parts.preprocessing.features import ZERO_LEVEL_SPEC_DB_VAL

    drop = 0
    if pad_and_drop_preencoded:
        cache = encoder.streaming_cfg.pre_encode_cache_size
        cache_size = cache[1] if isinstance(cache, list) else cache
        features = torch.nn.functional.pad(features, (0, 0, cache_size, 0), value=ZERO_LEVEL_SPEC_DB_VAL)
        drop = encoder.streaming_cfg.drop_extra_pre_encoded
    encoded, encoded_len = encoder.pre_encode(x=features, lengths=torch.tensor([features.size(1)]))
    return encoded[:, drop : int(encoded_len[0])]


def _cache_aware_pipeline(**overrides):
    """The attributes ``BasePipeline.init_bufferer_for_cache_aware_streaming`` reads, for a 0.56 s chunk."""
    attributes = dict(
        asr_model=types.SimpleNamespace(check_pre_encode_cache=lambda: None),
        use_cache=True,
        num_slots=1,
        use_feat_cache=False,
        chunk_size_in_secs=0.56,
        buffer_size_in_secs=0.65,
        sample_rate=16000,
        preprocessor_config={},
        device="cpu",
        window_stride=0.01,
        subsampling_factor=8,
        tokens_per_frame=7,
    )
    attributes.update(overrides)
    return types.SimpleNamespace(**attributes)


class TestStreamingDropExtraPreEncoded:
    """``drop_extra_pre_encoded`` must remove exactly the frames of a chunk's pre-encode cache.

    Regression tests for https://github.com/NVIDIA-NeMo/Speech/issues/15482: the cache's frames are the ones that
    start before the chunk on the subsampling grid, not the output length of the cache on its own, and a cache
    that does not start on that grid, or does not hold the history the subsampling reads, cannot match a full pass.
    """

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "cache_size,expected_drop",
        [(11, 1), ([0, 11], 2), (0, 0), ([0, 0], 0)],
        ids=["scalar", "list", "empty_scalar", "empty_list"],
    )
    def test_legacy_pre_encode_drop_size(self, cache_size: int | list[int], expected_drop: int) -> None:
        from nemo.collections.asr.modules.conformer_encoder import ConformerEncoder

        class LegacyPreEncode(torch.nn.Module):
            def get_streaming_cache_size(self) -> int | list[int]:
                return cache_size

        encoder = ConformerEncoder(
            feat_in=80,
            n_layers=1,
            d_model=16,
            subsampling_factor=8,
            n_heads=4,
        )
        encoder.pre_encode = LegacyPreEncode()
        encoder.setup_streaming_params()

        assert encoder.streaming_cfg.pre_encode_cache_size == cache_size
        assert encoder.streaming_cfg.drop_extra_pre_encoded == expected_drop

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "subsampling_factor,cache_size,expected_drop",
        [(8, 9, 2), (8, 17, 3), (8, 33, 5), (4, 5, 2), (4, 13, 4)],
    )
    def test_drop_counts_cache_frames_before_the_chunk(self, subsampling_factor, cache_size, expected_drop):
        encoder = _streaming_encoder(subsampling_factor=subsampling_factor, cache_size=cache_size)

        assert encoder.streaming_cfg.drop_extra_pre_encoded == expected_drop
        encoder.check_pre_encode_cache()

    @pytest.mark.unit
    @pytest.mark.parametrize("subsampling_factor", [4, 8])
    @pytest.mark.parametrize("pad_and_drop_preencoded", [False, True])
    def test_cache_shorter_than_the_history_is_rejected(self, subsampling_factor, pad_and_drop_preencoded):
        # One cached frame starts on the grid, but the first kept frame reads 6 (factor 4) or 14 (factor 8) back.
        encoder = _streaming_encoder(subsampling_factor=subsampling_factor, cache_size=1)

        with pytest.raises(ValueError, match="too short"):
            _stream_pre_encode(encoder, torch.randn(1, 100, 16), pad_and_drop_preencoded)

    @pytest.mark.unit
    def test_default_cache_of_causal_conv1d_subsampling_is_rejected(self, monkeypatch):
        # Kernels of 5 read 28 frames back at factor 8, more than the 16 that the default 9-frame cache covers.
        encoder = _streaming_encoder(subsampling="striding_conv1d", subsampling_factor=8)
        features = torch.randn(1, 203, 16)

        with monkeypatch.context() as patch, torch.no_grad():
            patch.setattr(encoder, "check_pre_encode_cache", lambda pad_and_drop_preencoded=False: None)
            assert not torch.allclose(_stream_pre_encode(encoder, features), _full_pre_encode(encoder, features))
        with pytest.raises(ValueError, match="too short"):
            _stream_pre_encode(encoder, features)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "pad_and_drop_preencoded,message",
        [(False, "does not line up"), (True, "too short")],
        ids=["unpadded", "padded"],
    )
    def test_empty_cache_is_rejected_when_the_subsampling_reads_history(self, pad_and_drop_preencoded, message):
        encoder = _streaming_encoder(subsampling_factor=8, cache_size=0)

        assert encoder.streaming_cfg.drop_extra_pre_encoded == 0
        with pytest.raises(ValueError, match=message):
            _stream_pre_encode(encoder, torch.randn(1, 100, 16), pad_and_drop_preencoded)

    @pytest.mark.unit
    @pytest.mark.parametrize("pad_and_drop_preencoded", [False, True])
    def test_stacking_streams_without_a_cache(self, pad_and_drop_preencoded):
        # Stacking reads no history, so chunks that start on its grid need no cache.
        encoder = _streaming_encoder(subsampling="stacking", subsampling_factor=4)
        features = torch.randn(1, 203, 16)

        with torch.no_grad():
            streamed = _stream_pre_encode(encoder, features, pad_and_drop_preencoded)
            full = _full_pre_encode(encoder, features, pad_and_drop_preencoded)

        assert encoder.streaming_cfg.pre_encode_cache_size == 0
        torch.testing.assert_close(streamed, full)

    @pytest.mark.unit
    def test_inference_wrapper_checks_the_padded_layout(self):
        from nemo.collections.asr.inference.model_wrappers.cache_aware_asr_inference_wrapper import (
            CacheAwareASRInferenceWrapper,
        )

        def wrapper(encoder):
            model = CacheAwareASRInferenceWrapper.__new__(CacheAwareASRInferenceWrapper)
            model.asr_model = types.SimpleNamespace(encoder=encoder)
            return model

        # The pipelines prepend the cache to every chunk, so a 32-frame cache lines up.
        wrapper(_streaming_encoder(subsampling_factor=8, cache_size=32)).check_pre_encode_cache()
        with pytest.raises(ValueError, match="too short"):
            wrapper(_streaming_encoder(subsampling="striding_conv1d", subsampling_factor=8)).check_pre_encode_cache()

    @pytest.mark.unit
    @pytest.mark.parametrize("use_cache", [True, False])
    def test_cache_aware_pipelines_check_the_cache_when_they_use_it(self, monkeypatch, use_cache):
        from nemo.collections.asr.inference.pipelines import base_pipeline

        checks = []
        monkeypatch.setattr(base_pipeline, "BatchedCacheFeatureBufferer", lambda **kwargs: kwargs)
        pipeline = _cache_aware_pipeline(
            asr_model=types.SimpleNamespace(check_pre_encode_cache=lambda: checks.append(True)), use_cache=use_cache
        )

        base_pipeline.BasePipeline.init_bufferer_for_cache_aware_streaming(pipeline)

        assert checks == ([True] if use_cache else [])

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "chunk_size_in_secs,tokens_per_frame,use_feat_cache,match",
        [
            # The pipelines round 55 frames up to 7 encoder frames, which step by 56.
            (0.55, 7, False, "whole number of encoder frames of 0.08 s"),
            (0.55, 7, True, "whole number of encoder frames of 0.08 s"),
            # 2.32 s is 232 frames of samples, but the feature cache keeps int(2.32 / 0.01) = 231 of them.
            (2.32, 29, True, "keeps int"),
        ],
    )
    def test_cache_aware_pipelines_reject_a_chunk_off_the_encoder_step(
        self, monkeypatch, chunk_size_in_secs, tokens_per_frame, use_feat_cache, match
    ):
        from nemo.collections.asr.inference.pipelines import base_pipeline

        monkeypatch.setattr(base_pipeline, "BatchedCacheFeatureBufferer", lambda **kwargs: kwargs)
        pipeline = _cache_aware_pipeline(
            chunk_size_in_secs=chunk_size_in_secs, tokens_per_frame=tokens_per_frame, use_feat_cache=use_feat_cache
        )

        with pytest.raises(ValueError, match=match):
            base_pipeline.BasePipeline.init_bufferer_for_cache_aware_streaming(pipeline)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "chunk_size_in_secs,tokens_per_frame,use_feat_cache", [(0.56, 7, False), (0.56, 7, True), (2.32, 29, False)]
    )
    def test_cache_aware_pipelines_accept_a_chunk_of_whole_encoder_frames(
        self, monkeypatch, chunk_size_in_secs, tokens_per_frame, use_feat_cache
    ):
        from nemo.collections.asr.inference.pipelines import base_pipeline

        monkeypatch.setattr(base_pipeline, "BatchedCacheFeatureBufferer", lambda **kwargs: kwargs)
        pipeline = _cache_aware_pipeline(
            chunk_size_in_secs=chunk_size_in_secs, tokens_per_frame=tokens_per_frame, use_feat_cache=use_feat_cache
        )

        base_pipeline.BasePipeline.init_bufferer_for_cache_aware_streaming(pipeline)

    @pytest.mark.unit
    @pytest.mark.parametrize("cache_size", [8, 11, 16, 32])
    def test_cache_off_the_chunk_grid_is_rejected_without_padding(self, cache_size):
        # Chunks after the first start one frame past the grid, so the cache must too.
        encoder = _streaming_encoder(subsampling_factor=8, cache_size=cache_size)

        with pytest.raises(ValueError, match="does not line up"):
            _stream_pre_encode(encoder, torch.randn(1, 100, 16))

    @pytest.mark.unit
    def test_padded_streaming_accepts_a_cache_off_the_first_chunk_grid(self):
        # With pad_and_drop_preencoded every chunk starts at a multiple of 56, so a 32-frame cache drops 4 frames.
        encoder = _streaming_encoder(subsampling_factor=8, cache_size=32)
        features = torch.randn(1, 150, 16)

        with torch.no_grad():
            streamed = _stream_pre_encode(encoder, features, pad_and_drop_preencoded=True)
            full = _full_pre_encode(encoder, features, pad_and_drop_preencoded=True)

        assert encoder.streaming_cfg.shift_size == [49, 56]
        assert encoder.streaming_cfg.drop_extra_pre_encoded == 4
        torch.testing.assert_close(streamed, full)

    @pytest.mark.unit
    def test_padded_streaming_fills_a_short_cache_with_silence(self):
        # With no lookahead the second chunk starts 8 frames in, so 24 of its 32 cache frames come before the audio.
        encoder = _streaming_encoder(subsampling_factor=8, lookahead=0, cache_size=32)
        features = torch.randn(1, 25 * 8, 16)

        with torch.no_grad():
            streamed = _stream_pre_encode(encoder, features, pad_and_drop_preencoded=True)
            full = _full_pre_encode(encoder, features, pad_and_drop_preencoded=True)

        torch.testing.assert_close(streamed, full)

    @pytest.mark.unit
    def test_right_context_asr_view_matches_the_plain_chunks(self):
        from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

        encoder = _streaming_encoder(subsampling_factor=8, lookahead=0, cache_size=32)
        features = torch.randn(1, 16, 25 * 8)

        def streaming_buffer():
            buffer = CacheAwareStreamingAudioBuffer(model=_StreamingModel(encoder), pad_and_drop_preencoded=True)
            buffer.append_processed_signal(features)
            return buffer

        plain = [chunk for chunk, _ in streaming_buffer()]
        views = [asr_chunk for asr_chunk, _, _, _ in streaming_buffer().iter_with_right_context(right_context_size=4)]

        assert len(views) == len(plain)
        for asr_chunk, chunk in zip(views, plain):
            torch.testing.assert_close(asr_chunk, chunk)

    @pytest.mark.unit
    @pytest.mark.parametrize("conv_strides,cache_size", [([1, 3, 2], 7), ([4, 2], 9)])
    def test_per_stage_strides_drop_matches_forward(self, conv_strides, cache_size):
        from nemo.collections.asr.parts.submodules.subsampling import ConvSubsampling

        factor = math.prod(conv_strides)
        encoder = _streaming_encoder()
        encoder.pre_encode = ConvSubsampling(
            subsampling="striding",
            subsampling_factor=factor,
            feat_in=16,
            feat_out=16,
            conv_channels=8,
            conv_strides=conv_strides,
        ).eval()
        encoder.subsampling_factor = factor
        encoder.setup_streaming_params()

        with torch.no_grad():
            _, lengths = encoder.pre_encode(x=torch.zeros(1, cache_size, 16), lengths=torch.tensor([cache_size]))
        assert encoder.streaming_cfg.pre_encode_cache_size == [0, cache_size]
        assert encoder.streaming_cfg.drop_extra_pre_encoded == int(lengths[0]) == 2

    @pytest.mark.unit
    @pytest.mark.parametrize("subsampling", ["striding", "dw_striding"])
    @pytest.mark.parametrize("subsampling_factor", [4, 8])
    @pytest.mark.parametrize("pad_and_drop_preencoded", [False, True])
    def test_streaming_pre_encode_matches_full_pass(self, subsampling, subsampling_factor, pad_and_drop_preencoded):
        encoder = _streaming_encoder(subsampling=subsampling, subsampling_factor=subsampling_factor)
        features = torch.randn(1, 203, 16)

        with torch.no_grad():
            streamed = _stream_pre_encode(encoder, features, pad_and_drop_preencoded)
            full = _full_pre_encode(encoder, features, pad_and_drop_preencoded)

        # 203 frames leave a partial last chunk.
        torch.testing.assert_close(streamed, full)

    @pytest.mark.unit
    @pytest.mark.parametrize("subsampling", ["striding", "dw_striding"])
    @pytest.mark.parametrize("subsampling_factor", [4, 8])
    @pytest.mark.parametrize("pad_and_drop_preencoded", [False, True])
    def test_streaming_without_lookahead(self, subsampling, subsampling_factor, pad_and_drop_preencoded):
        encoder = _streaming_encoder(subsampling=subsampling, subsampling_factor=subsampling_factor, lookahead=0)
        # End on a chunk boundary; without padding the first chunk is one frame long.
        features = torch.randn(1, 25 * subsampling_factor + (0 if pad_and_drop_preencoded else 1), 16)

        with torch.no_grad():
            streamed = _stream_pre_encode(encoder, features, pad_and_drop_preencoded)
            full = _full_pre_encode(encoder, features, pad_and_drop_preencoded)

        assert streamed.shape == full.shape
        kept = torch.ones(full.size(1), dtype=torch.bool)
        if not pad_and_drop_preencoded:
            # The second chunk's cache is mostly zeros after the one-frame first chunk; see check_pre_encode_cache.
            kept[1] = False
        torch.testing.assert_close(streamed[:, kept], full[:, kept])


def _build_conv_subsampling(feat_in=16, conv_channels=8, factor=4):
    """A tiny dw_striding ConvSubsampling for unit-testing the 32-bit chunking logic."""
    return ConvSubsampling(
        subsampling="dw_striding",
        subsampling_factor=factor,
        feat_in=feat_in,
        feat_out=32,
        conv_channels=conv_channels,
        subsampling_conv_chunking_factor=1,
    ).eval()


def _install_split_spy(monkeypatch, sub):
    """Record the batch size of every conv_split_by_batch call; returns the list."""
    calls = []
    original_split = sub.conv_split_by_batch

    def spy_split(inp, lens):
        calls.append(int(inp.shape[0]))
        return original_split(inp, lens)

    monkeypatch.setattr(sub, "conv_split_by_batch", spy_split)
    return calls


class TestConvSubsampling32BitIndexing:
    """Guard and auto-chunking tests, run on small inputs with the limit lowered via monkeypatch."""

    @pytest.mark.unit
    @pytest.mark.parametrize("shape", [(1, 7, 16), (3, 50, 16), (5, 123, 16)])
    def test_first_conv_output_numel_matches_real_conv(self, shape):
        sub = _build_conv_subsampling()
        x = torch.randn(*shape)
        real_numel = sub.conv[0](x.unsqueeze(1)).numel()  # only the first Conv2d
        assert sub._first_conv_output_numel(x) == real_numel

    @pytest.mark.unit
    @pytest.mark.parametrize("batch_size", [1, 4])
    def test_guard_splits_at_exact_limit(self, monkeypatch, batch_size):
        # '>=' must split at output == limit; the old '>' let an INT_MAX tensor through.
        sub = _build_conv_subsampling()
        x = torch.randn(batch_size, 50, 16)
        lengths = torch.full((batch_size,), 50, dtype=torch.long)

        ref, ref_len = sub(x.clone(), lengths.clone())

        split_calls = _install_split_spy(monkeypatch, sub)
        monkeypatch.setattr(subsampling_module, "_MAX_CONV_NUMEL_32BIT", sub._first_conv_output_numel(x))

        out, out_len = sub(x.clone(), lengths.clone())

        assert split_calls, "the guard did not split when the first-conv output equals the limit"
        assert torch.allclose(out, ref, atol=1e-5)
        assert torch.equal(out_len, ref_len)

    @pytest.mark.unit
    def test_guard_does_not_split_below_limit(self, monkeypatch):
        # One element below the limit must not split.
        sub = _build_conv_subsampling()
        x = torch.randn(4, 50, 16)
        lengths = torch.full((4,), 50, dtype=torch.long)

        split_calls = _install_split_spy(monkeypatch, sub)
        monkeypatch.setattr(subsampling_module, "_MAX_CONV_NUMEL_32BIT", sub._first_conv_output_numel(x) + 1)

        sub(x.clone(), lengths.clone())
        assert not split_calls

    @pytest.mark.unit
    @pytest.mark.parametrize("batch_size", [4, 8, 16])
    def test_auto_chunking_keeps_each_chunk_below_limit(self, monkeypatch, batch_size):
        # Each chunk's first-conv output must end up strictly below the limit.
        sub = _build_conv_subsampling()
        x = torch.randn(batch_size, 40, 16)
        lengths = torch.full((batch_size,), 40, dtype=torch.long)
        limit = sub._first_conv_output_numel(x) // 3 + 1  # forces a multi-way split
        monkeypatch.setattr(subsampling_module, "_MAX_CONV_NUMEL_32BIT", limit)

        chunk_batches = []
        original_forward = sub.conv.forward

        def recording_forward(inp, lens):
            chunk_batches.append(int(inp.shape[0]))
            return original_forward(inp, lens)

        monkeypatch.setattr(sub.conv, "forward", recording_forward)

        sub(x.clone(), lengths.clone())

        assert len(chunk_batches) > 1, "expected the input to be split into multiple chunks"
        for chunk_batch in chunk_batches:
            assert sub._first_conv_output_numel(x[:chunk_batch]) < limit

    @pytest.mark.unit
    def test_split_by_batch_uses_size_one_when_factor_exceeds_batch(self, monkeypatch):
        # b=3 makes cf round up to 4, so b // cf == 0; must use single-sample batches instead
        # of the channel fallback (which misreads the batch as channels and errors out).
        sub = _build_conv_subsampling()
        x = torch.randn(3, 50, 16)
        lengths = torch.full((3,), 50, dtype=torch.long)

        ref, ref_len = sub(x.clone(), lengths.clone())

        # Limit above one sample but below the whole batch, so cf == 4 > b == 3 yet a sample fits.
        limit = sub._first_conv_output_numel(x) // 2
        assert sub._first_conv_output_numel(x[:1]) < limit
        monkeypatch.setattr(subsampling_module, "_MAX_CONV_NUMEL_32BIT", limit)

        channel_calls = []
        original_channel = sub.conv_split_by_channel

        def spy_channel(inp):
            channel_calls.append(int(inp.shape[0]))
            return original_channel(inp)

        monkeypatch.setattr(sub, "conv_split_by_channel", spy_channel)

        chunk_batches = []
        original_forward = sub.conv.forward

        def recording_forward(inp, lens):
            chunk_batches.append(int(inp.shape[0]))
            return original_forward(inp, lens)

        monkeypatch.setattr(sub.conv, "forward", recording_forward)

        out, out_len = sub(x.clone(), lengths.clone())

        assert not channel_calls, "should split by batch (size 1), not fall back to channel splitting"
        assert chunk_batches == [1, 1, 1], f"expected three single-sample chunks, got {chunk_batches}"
        assert torch.allclose(out, ref, atol=1e-5)
        assert torch.equal(out_len, ref_len)


class TestSubsamplingReductionModulePooling:
    @pytest.mark.run_only_on('CPU')
    @pytest.mark.unit
    @pytest.mark.parametrize("reduction_factor", [2, 4, 8])
    def test_pooling_lengths_match_output(self, reduction_factor):
        """Pool-based reduction applies a single MaxPool1d(kernel_size=reduction_factor),
        so the returned lengths must match that one pooling step."""
        module = SubsamplingReductionModule(reduction='pooling', d_model=8, reduction_factor=reduction_factor)

        x = torch.randn(2, 100, 8)
        lengths = torch.tensor([100, 90])

        out, out_lengths = module(x, lengths)

        assert out.shape == (2, out.shape[1], 8)
        assert out_lengths[0].item() == out.shape[1]
        expected = torch.div(lengths - reduction_factor, reduction_factor, rounding_mode='floor') + 1
        assert out_lengths.tolist() == expected.tolist()


class TestPackedSubsamplingReductionModule:
    """forward_packed against forward at the valid frames."""

    LENGTHS = [9, 2, 6, 3, 1, 0, 8]

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction", ["pooling", "striding"])
    @pytest.mark.parametrize("reduction_factor", [2, 4])
    def test_matches_padded_outputs_lengths_and_gradients(self, reduction, reduction_factor):
        torch.manual_seed(0)
        padded_module = SubsamplingReductionModule(reduction=reduction, d_model=8, reduction_factor=reduction_factor)
        padded_module = padded_module.double().eval()
        packed_module = copy.deepcopy(padded_module)
        lengths = torch.tensor(self.LENGTHS)
        valid = torch.arange(9)[None, :] < lengths[:, None]
        padded_in = torch.randn(len(lengths), 9, 8, dtype=torch.float64, requires_grad=True)
        packed_in = padded_in.detach().clone().requires_grad_()
        padded_out, padded_lengths = padded_module(padded_in, lengths)
        packed_out = packed_module.forward_packed(pack_encoder_output(packed_in, lengths))
        assert packed_out.lengths.tolist() == padded_lengths.tolist()
        assert packed_out.lengths.dtype == torch.int64 and packed_out.max_seqlen == int(padded_lengths.max())
        assert packed_out.cu_seqlens.tolist() == [0] + torch.cumsum(padded_lengths, dim=0).tolist()
        out_valid = torch.arange(padded_out.shape[1])[None, :] < padded_lengths[:, None]
        torch.testing.assert_close(packed_out.data, padded_out[out_valid])
        padded_out[out_valid].square().sum().backward()
        packed_out.data.square().sum().backward()
        torch.testing.assert_close(packed_in.grad[valid], padded_in.grad[valid])
        padded_parameters = dict(padded_module.named_parameters())
        for name, parameter in packed_module.named_parameters():
            torch.testing.assert_close(parameter.grad, padded_parameters[name].grad, msg=name)

    @pytest.mark.unit
    def test_pooling_drops_the_incomplete_window_and_routes_ties_as_max_pool(self):
        """Lengths that the factor does not divide lose their last frames; equal values send the gradient to the first."""
        module = SubsamplingReductionModule(reduction='pooling', d_model=2, reduction_factor=3)
        lengths = torch.tensor([7, 2, 3])
        padded_in = torch.zeros(3, 7, 2, requires_grad=True)
        packed_in = torch.zeros(3, 7, 2, requires_grad=True)
        padded_out, padded_lengths = module(padded_in, lengths)
        packed_out = module.forward_packed(pack_encoder_output(packed_in, lengths))
        assert packed_out.lengths.tolist() == padded_lengths.tolist() == [2, 0, 1]
        assert packed_out.data.shape == (3, 2)
        out_valid = torch.arange(padded_out.shape[1])[None, :] < padded_lengths[:, None]
        padded_out[out_valid].sum().backward()
        packed_out.data.sum().backward()
        assert torch.equal(packed_in.grad, padded_in.grad)
        assert packed_in.grad[0, :, 0].tolist() == [1, 0, 0, 1, 0, 0, 0] and not packed_in.grad[1].any()

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction", ["pooling", "striding"])
    def test_empty_batches_and_utterances(self, reduction):
        module = SubsamplingReductionModule(reduction=reduction, d_model=8, reduction_factor=2).double().eval()
        for lengths in ([], [0, 0, 0]):
            module.zero_grad()
            states = torch.randn(3, 9, 8, dtype=torch.float64, requires_grad=True)
            lengths = torch.tensor(lengths, dtype=torch.long)
            out = module.forward_packed(pack_encoder_output(states[: len(lengths)], lengths))
            assert out.data.shape == (0, 8) and out.max_seqlen == 0
            assert out.lengths.tolist() == [0] * len(lengths) and out.cu_seqlens.tolist() == [0] * (len(lengths) + 1)
            out.data.sum().backward()
            assert states.grad is not None and not states.grad.any()
            # the strided convolutions stay in the graph of a batch without frames
            for name, parameter in module.named_parameters():
                assert parameter.grad is not None and not parameter.grad.any(), name
        with pytest.raises(TypeError, match="PackedEncoderActivations"):
            module.forward_packed(states)


def _build_strided_conv_subsampling(**overrides):
    """A tiny striding ConvSubsampling with per-stage time strides and a frequency pool."""
    options = dict(
        subsampling="striding",
        subsampling_factor=6,
        feat_in=8,
        feat_out=16,
        conv_channels=[2, 3, 3],
        conv_strides=[1, 3, 2],
        freq_pools=[2, 1, 1],
        out_bias=False,
    )
    options.update(overrides)
    return ConvSubsampling(**options).eval()


class TestConvSubsamplingStrides:
    @pytest.mark.unit
    def test_lengths_shapes_and_padding_invariance(self):
        torch.manual_seed(0)
        module = _build_strided_conv_subsampling()
        features = torch.randn(2, 50, 8)
        lengths = torch.tensor([50, 31])
        with torch.no_grad():
            out, out_lengths = module(x=features, lengths=lengths)
            alone, alone_lengths = module(x=features[1:, :31], lengths=lengths[1:])
        # time strides 1, 3, 2 with kernel 3 and padding 1: ceil(ceil(T / 3) / 2)
        assert out.shape == (2, 9, 16)
        assert out_lengths.tolist() == [9, 6] and alone_lengths.tolist() == [6]
        assert module.out.bias is None
        # the frequency axis is halved once by the pool, so the projection sees 3 channels x 4 bins
        assert module.out.weight.shape == (16, 12)
        torch.testing.assert_close(out[1, :6], alone[0, :6], atol=1e-5, rtol=1e-5)

    @pytest.mark.unit
    def test_channels_as_omegaconf_list(self):
        module = _build_strided_conv_subsampling(conv_channels=ListConfig([2, 3, 3]), freq_pools=ListConfig([2, 1, 1]))
        assert module.out.weight.shape == (16, 12)

    @pytest.mark.unit
    def test_validation(self):
        with pytest.raises(ValueError, match="product of conv_strides"):
            ConvSubsampling("striding", 4, 8, 16, [2, 2], conv_strides=[1, 3])
        with pytest.raises(ValueError, match="only supported with subsampling='striding'"):
            ConvSubsampling("dw_striding", 6, 8, 16, [2, 2, 2], conv_strides=[1, 3, 2])
        with pytest.raises(ValueError, match="one entry per stride"):
            ConvSubsampling("striding", 6, 8, 16, [2, 2], conv_strides=[1, 3, 2])
        with pytest.raises(ValueError, match="needs conv_strides"):
            ConvSubsampling("striding", 4, 8, 16, [2, 3])
        with pytest.raises(ValueError, match="conv_strides must be positive integers"):
            ConvSubsampling("striding", 6, 8, 16, 4, conv_strides=[-1, -3, 2])
        with pytest.raises(ValueError, match="freq_pools must be positive integers"):
            ConvSubsampling("striding", 6, 8, 16, 4, conv_strides=[1, 3, 2], freq_pools=[0, 1, 1])

    @pytest.mark.unit
    @pytest.mark.parametrize("batch_size", [4, 1])
    def test_batch_chunking_matches_unchunked(self, batch_size):
        torch.manual_seed(0)
        module = _build_strided_conv_subsampling()
        features = torch.randn(batch_size, 50, 8)
        lengths = torch.tensor([50, 31, 50, 12][:batch_size])
        with torch.no_grad():
            reference, reference_lengths = module(x=features, lengths=lengths)
            # a factor above 1 always splits by batch; a batch of one falls back to the unsplit convolution
            module.change_subsampling_conv_chunking_factor(2)
            out, out_lengths = module(x=features, lengths=lengths)
        torch.testing.assert_close(out, reference, atol=1e-5, rtol=1e-5)
        assert out_lengths.tolist() == reference_lengths.tolist()

    @pytest.mark.unit
    def test_export_to_onnx(self):
        onnx = pytest.importorskip("onnx")
        pytest.importorskip("onnxscript")
        torch.manual_seed(0)
        module = _build_strided_conv_subsampling()
        features = torch.randn(2, 50, 8)
        lengths = torch.tensor([50, 31])
        with tempfile.TemporaryDirectory() as tmpdir:
            filename = os.path.join(tmpdir, 'subsampling.onnx')
            torch.onnx.export(
                module,
                (features, lengths),
                filename,
                input_names=['features', 'lengths'],
                output_names=['outputs', 'out_lengths'],
                dynamic_axes={
                    'features': {0: 'batch', 1: 'time'},
                    'lengths': {0: 'batch'},
                    'outputs': {0: 'batch', 1: 'time'},
                    'out_lengths': {0: 'batch'},
                },
                opset_version=17,
                dynamo=True,
            )
            onnx_model = onnx.load(filename)
            onnx.checker.check_model(onnx_model, full_check=True)  # throws when failed
            assert [node.name for node in onnx_model.graph.input] == ['features', 'lengths']
            try:
                import onnxruntime
            except ImportError:
                return
            session = onnxruntime.InferenceSession(filename, providers=['CPUExecutionProvider'])
            outputs, out_lengths = session.run(None, {'features': features.numpy(), 'lengths': lengths.numpy()})
        with torch.no_grad():
            reference, reference_lengths = module(x=features, lengths=lengths)
        torch.testing.assert_close(torch.from_numpy(outputs), reference, atol=1e-5, rtol=1e-5)
        assert out_lengths.tolist() == reference_lengths.tolist()

    @pytest.mark.unit
    def test_production_configuration(self):
        # 80 mel features, channels 32, 64, 64, time strides 1, 3, 2 and one frequency pool of 2
        module = _build_strided_conv_subsampling(feat_in=80, feat_out=256, conv_channels=[32, 64, 64])
        features = torch.randn(3, 101, 80)
        lengths = torch.tensor([101, 67, 13])
        with torch.no_grad():
            out, out_lengths = module(x=features, lengths=lengths)
        assert out.shape == (3, 17, 256) and out_lengths.tolist() == [17, 12, 3]
        assert module.out.weight.shape == (256, 64 * 40)
        # the 32-bit indexing guard counts the first convolution's output elements,
        # which in this configuration is the largest activation of the stack
        first_conv_numel = module.conv[0](features.unsqueeze(1)).numel()
        assert module._first_conv_output_numel(features) == first_conv_numel
        assert module._max_conv_numel(features) == first_conv_numel

    @pytest.mark.unit
    def test_max_conv_numel_counts_every_stage(self):
        # channels 2 then 8 with time strides 2, 1 and no pooling: the second convolution's output
        # is four times the first one's, so the first-conv estimate alone would under-count the stack
        module = _build_strided_conv_subsampling(
            subsampling_factor=2, conv_channels=[2, 8], conv_strides=[2, 1], freq_pools=[1, 1]
        )
        features = torch.randn(4, 50, 8)
        activation_numels = [features.numel()]
        x = features.unsqueeze(1)
        with torch.no_grad():
            for layer in module.conv:
                x = layer(x)
                if isinstance(layer, torch.nn.Conv2d):
                    activation_numels.append(x.numel())
        assert activation_numels == [1600, 1600, 6400]
        assert module._max_conv_numel(features) == max(activation_numels)
        assert module._first_conv_output_numel(features) == 1600
        # a frequency pool after the first stage halves the second convolution's map
        pooled = _build_strided_conv_subsampling(
            subsampling_factor=2, conv_channels=[2, 8], conv_strides=[2, 1], freq_pools=[2, 1]
        )
        assert pooled._max_conv_numel(features) == 3200

    @pytest.mark.unit
    def test_guard_splits_when_a_later_convolution_is_largest(self, monkeypatch):
        torch.manual_seed(0)
        module = _build_strided_conv_subsampling(
            subsampling_factor=2, conv_channels=[2, 8], conv_strides=[2, 1], freq_pools=[1, 1]
        )
        features = torch.randn(4, 50, 8)
        lengths = torch.tensor([50, 31, 50, 12])
        with torch.no_grad():
            reference, reference_lengths = module(x=features, lengths=lengths)
        # the limit sits at the second convolution's output, above the input and the first output
        limit = module._max_conv_numel(features)
        assert limit > max(features.numel(), module._first_conv_output_numel(features))
        monkeypatch.setattr(subsampling_module, "_MAX_CONV_NUMEL_32BIT", limit)
        split_calls = _install_split_spy(monkeypatch, module)
        chunk_batches = []
        original_forward = module.conv.forward

        def recording_forward(inp, lens):
            chunk_batches.append(int(inp.shape[0]))
            return original_forward(inp, lens)

        monkeypatch.setattr(module.conv, "forward", recording_forward)
        with torch.no_grad():
            out, out_lengths = module(x=features, lengths=lengths)
        assert split_calls == [4] and chunk_batches == [2, 2]
        for chunk_batch in chunk_batches:
            assert module._max_conv_numel(features[:chunk_batch]) < limit
        torch.testing.assert_close(out, reference, atol=1e-5, rtol=1e-5)
        assert out_lengths.tolist() == reference_lengths.tolist()
        # with a frequency pool after the first stage the stack stays below the same limit: no split
        pooled = _build_strided_conv_subsampling(
            subsampling_factor=2, conv_channels=[2, 8], conv_strides=[2, 1], freq_pools=[2, 1]
        )
        pooled_split_calls = _install_split_spy(monkeypatch, pooled)
        with torch.no_grad():
            pooled(x=features, lengths=lengths)
        assert not pooled_split_calls

    @pytest.mark.unit
    def test_defaults_unchanged(self):
        module = ConvSubsampling("striding", 4, 8, 16, 4)
        assert module.out.bias is not None and module.out.weight.shape == (16, 8)
        features = torch.randn(1, 20, 8)
        out, out_lengths = module(x=features, lengths=torch.tensor([20]))
        assert out.shape == (1, 5, 16) and out_lengths.tolist() == [5]

    @pytest.mark.unit
    def test_reset_parameters_without_output_bias(self):
        # reset_parameters re-initializes the dw_striding stages and the projection; no bias to draw without out_bias
        module = ConvSubsampling("dw_striding", 4, 8, 16, 4, out_bias=False)
        assert module.out.bias is None
        module.reset_parameters()
        with_bias = ConvSubsampling("dw_striding", 4, 8, 16, 4)
        torch.nn.init.zeros_(with_bias.out.bias)
        with_bias.reset_parameters()
        assert with_bias.out.bias.abs().sum() > 0

    @pytest.mark.unit
    def test_layer_padding_of_pooling_layers(self):
        assert _layer_padding(torch.nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))) == (0, 0)
        assert _layer_padding(torch.nn.Conv2d(1, 1, kernel_size=3, padding=1)) == (1, 1)


def _valid_frames(padded, lengths):
    """Rows of a padded (B, T, D) batch inside the lengths, in packing order."""
    mask = torch.arange(padded.shape[1], device=padded.device)[None, :] < lengths[:, None]
    return padded[mask]


def _strided_subsampling(**kwargs):
    return ConvSubsampling(
        subsampling="striding",
        subsampling_factor=6,
        feat_in=8,
        feat_out=12,
        conv_channels=[2, 3, 3],
        conv_strides=[1, 3, 2],
        freq_pools=[2, 1, 1],
        out_bias=False,
        **kwargs,
    )


def _packed_test_features(lengths, feat_in=8):
    torch.manual_seed(0)
    return torch.randn(len(lengths), int(max(lengths)), feat_in, dtype=torch.float64)


class TestPackedConvSubsampling:
    """forward_packed against forward at the valid frames: outputs, lengths and gradients."""

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "module",
        [
            _strided_subsampling,
            lambda: ConvSubsampling("striding", 4, 8, 12, 4),
            lambda: ConvSubsampling("dw_striding", 8, 8, 12, 4),
        ],
        ids=["strides_1_3_2_pool", "striding_4", "dw_striding_8"],
    )
    def test_matches_padded_outputs_lengths_and_gradients(self, module):
        module = module().double()
        lengths = torch.tensor([37, 1, 12, 36, 6])
        features = _packed_test_features(lengths).requires_grad_()
        padded_out, padded_lengths = module(x=features, lengths=lengths)
        packed_features = features.detach().clone().requires_grad_()
        packed_out = module.forward_packed(pack_encoder_output(packed_features, lengths))

        assert packed_out.lengths.tolist() == padded_lengths.tolist()
        assert packed_out.data.shape == (int(padded_lengths.sum()), 12)
        torch.testing.assert_close(packed_out.data, _valid_frames(padded_out, padded_lengths))

        _valid_frames(padded_out, padded_lengths).square().sum().backward()
        packed_out.data.square().sum().backward()
        torch.testing.assert_close(_valid_frames(packed_features.grad, lengths), _valid_frames(features.grad, lengths))

    @pytest.mark.unit
    def test_sequence_groups_match_one_group(self):
        module = _strided_subsampling().double()
        lengths = torch.tensor([37, 1, 12, 36, 6])
        packed = pack_encoder_output(_packed_test_features(lengths), lengths)
        whole = module.forward_packed(packed)
        module.subsampling_conv_chunking_factor = 2
        grouped = module.forward_packed(packed)
        torch.testing.assert_close(grouped.data, whole.data)
        assert grouped.lengths.tolist() == whole.lengths.tolist()

    @pytest.mark.unit
    def test_rejects_unsupported_stacks(self):
        packed = pack_encoder_output(torch.randn(1, 10, 8), torch.tensor([10]))
        with pytest.raises(NotImplementedError):
            ConvSubsampling("striding_conv1d", 4, 8, 12, 4).forward_packed(packed)
        with pytest.raises(NotImplementedError, match="vggnet"):
            ConvSubsampling("vggnet", 4, 8, 12, 4).forward_packed(packed)

    @pytest.mark.unit
    def test_empty_batch_keeps_gradients(self):
        """A batch without utterances (a rank's share may be empty) gives an empty output with every gradient edge."""
        module = ConvSubsampling("striding", 4, 8, 12, 4).double()
        features = torch.empty(0, 0, 8, dtype=torch.float64, requires_grad=True)
        out = module.forward_packed(pack_encoder_output(features, torch.empty(0, dtype=torch.long)))
        assert out.data.shape == (0, 12)
        assert out.lengths.tolist() == [] and out.cu_seqlens.tolist() == [0] and out.max_seqlen == 0
        out.data.sum().backward()
        assert features.grad is not None
        assert all(parameter.grad is not None for parameter in module.parameters())

    @pytest.mark.unit
    def test_rejects_a_stack_that_reads_across_utterances(self):
        module = ConvSubsampling("striding", 4, 8, 12, 4)
        # the second 3x3 stage has two empty frames after every utterance; a time padding of three would read the next
        module.conv[2].padding = (3, 3)
        packed = pack_encoder_output(torch.randn(1, 10, 8), torch.tensor([10]))
        with pytest.raises(NotImplementedError, match="reads beyond the 2 empty frames"):
            module.forward_packed(packed)


class TestPackedChannelsLastConvSubsampling:
    """packed_channels_last: the packed forward computes what the padded forward does with either setting."""

    @pytest.mark.unit
    def test_on_by_default(self):
        assert ConvSubsampling("striding", 4, 8, 12, 4).packed_channels_last is True
        assert ConvSubsampling("striding", 4, 8, 12, 4, packed_channels_last=False).packed_channels_last is False

    @pytest.mark.unit
    @pytest.mark.parametrize("packed_channels_last", [True, False])
    @pytest.mark.parametrize(
        "module",
        [
            _strided_subsampling,
            lambda **kwargs: ConvSubsampling("striding", 4, 8, 12, 4, **kwargs),
            lambda **kwargs: ConvSubsampling("dw_striding", 8, 8, 12, 4, **kwargs),
        ],
        ids=["strides_1_3_2_pool", "striding_4", "dw_striding_8"],
    )
    def test_matches_padded_outputs_and_gradients(self, module, packed_channels_last):
        module = module(packed_channels_last=packed_channels_last).double()
        lengths = torch.tensor([37, 1, 12, 36, 6])
        features = _packed_test_features(lengths).requires_grad_()
        padded_out, padded_lengths = module(x=features, lengths=lengths)
        _valid_frames(padded_out, padded_lengths).square().sum().backward()
        padded_grads = {name: parameter.grad.clone() for name, parameter in module.named_parameters()}
        module.zero_grad()
        packed_features = features.detach().clone().requires_grad_()
        packed_out = module.forward_packed(pack_encoder_output(packed_features, lengths))

        assert packed_out.lengths.tolist() == padded_lengths.tolist()
        torch.testing.assert_close(packed_out.data, _valid_frames(padded_out, padded_lengths))
        packed_out.data.square().sum().backward()
        torch.testing.assert_close(_valid_frames(packed_features.grad, lengths), _valid_frames(features.grad, lengths))
        for name, parameter in module.named_parameters():
            torch.testing.assert_close(parameter.grad, padded_grads[name], msg=name)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "module",
        [
            _strided_subsampling,
            lambda **kwargs: ConvSubsampling("striding", 4, 8, 12, 4, **kwargs),
            lambda **kwargs: ConvSubsampling("dw_striding", 8, 8, 12, 4, **kwargs),
        ],
        ids=["strides_1_3_2_pool", "striding_4", "dw_striding_8"],
    )
    def test_float32_matches_the_layers_to_rounding(self, module):
        """The option changes the order of the float32 operations: outputs within 1e-5, gradients within 1e-4."""
        torch.manual_seed(0)
        module = module()
        lengths = torch.tensor([37, 1, 12, 36, 6])
        features = _packed_test_features(lengths).float()
        results = {}
        for channels_last in (True, False):
            module.packed_channels_last = channels_last
            module.zero_grad()
            out = module.forward_packed(pack_encoder_output(features, lengths)).data
            out.square().sum().backward()
            results[channels_last] = (out.detach(), [parameter.grad.clone() for parameter in module.parameters()])
        torch.testing.assert_close(results[True][0], results[False][0], rtol=1e-5, atol=1e-5)
        for actual, expected in zip(results[True][1], results[False][1]):
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.unit
    @pytest.mark.parametrize("packed_channels_last", [True, False])
    def test_option_selects_the_path(self, packed_channels_last):
        module = _strided_subsampling(packed_channels_last=packed_channels_last).double()
        packed = pack_encoder_output(_packed_test_features(torch.tensor([9, 5])), torch.tensor([9, 5]))
        with contextlib.ExitStack() as stack:
            used = [
                stack.enter_context(mock.patch.object(owner, name, wraps=getattr(owner, name)))
                for owner, name in [
                    (subsampling_module, "_conv2d_one_channel"),
                    (subsampling_module, "_conv2d_channels_last"),
                    (subsampling_module, "_max_pool2d_tiled"),
                    (torch.utils.checkpoint, "checkpoint"),
                ]
            ]
            module.forward_packed(packed)
        assert [helper.called for helper in used] == [packed_channels_last] * 4

    @pytest.mark.unit
    def test_a_convolution_subclass_keeps_its_forward(self):
        class Doubling(torch.nn.Conv2d):
            def forward(self, x):
                return 2 * super().forward(x)

        module = _strided_subsampling().double()
        conv = module.conv[3]
        module.conv[3] = Doubling(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding)
        module.conv[3].double().load_state_dict(conv.state_dict())
        lengths = torch.tensor([9, 5])
        packed = pack_encoder_output(_packed_test_features(lengths), lengths)
        module.packed_channels_last = False
        expected = module.forward_packed(packed).data
        module.packed_channels_last = True
        torch.testing.assert_close(module.forward_packed(packed).data, expected)

    @pytest.mark.unit
    @pytest.mark.parametrize("kind", ["forward", "forward_pre", "full_backward", "global_forward"])
    def test_layers_with_hooks_are_called(self, kind):
        """The hooks of the convolutions and the pool run as often as with the option off, and the result is equal."""
        torch.manual_seed(0)
        module = _strided_subsampling().double()
        lengths = torch.tensor([9, 5])
        packed = pack_encoder_output(_packed_test_features(lengths), lengths)
        hooked = (torch.nn.Conv2d, torch.nn.MaxPool2d)
        calls = []

        def hook(layer, *arguments):
            if isinstance(layer, hooked):
                calls.append(type(layer).__name__)

        if kind == "global_forward":
            handles = [torch.nn.modules.module.register_module_forward_hook(hook)]
        else:
            register = {
                "forward": torch.nn.Module.register_forward_hook,
                "forward_pre": torch.nn.Module.register_forward_pre_hook,
                "full_backward": torch.nn.Module.register_full_backward_hook,
            }[kind]
            handles = [register(layer, hook) for layer in module.conv if isinstance(layer, hooked)]
        try:
            results = {}
            for channels_last in (True, False):
                module.packed_channels_last = channels_last
                calls.clear()
                out = module.forward_packed(packed).data
                out.square().sum().backward()
                results[channels_last] = (out, list(calls))
        finally:
            for handle in handles:
                handle.remove()
        assert results[True][1] == results[False][1] and results[True][1]
        torch.testing.assert_close(results[True][0], results[False][0])
        with (
            mock.patch.object(
                subsampling_module, "_conv2d_channels_last", wraps=subsampling_module._conv2d_channels_last
            ) as helper,
            mock.patch.object(
                subsampling_module, "_max_pool2d_tiled", wraps=subsampling_module._max_pool2d_tiled
            ) as pool,
        ):
            module.packed_channels_last = True
            module.forward_packed(packed)
        assert helper.called and pool.called  # without the hooks the helpers run again

    @pytest.mark.unit
    def test_convolution_loop_compiles_as_one_graph(self):
        module = _strided_subsampling().double()
        lengths = torch.tensor([37, 1, 12])
        packed = pack_encoder_output(_packed_test_features(lengths), lengths)
        layout = packed_slot_layout(packed, alignment=module.subsampling_factor, gap=module.subsampling_factor)
        arguments = (packed.data, packed.lengths, layout.slot_offsets, layout.token_slots, layout.total_slots)
        with torch._dynamo.config.patch(capture_scalar_outputs=True):
            compiled = torch.compile(module._forward_packed_group, backend="aot_eager", fullgraph=True)
            actual, actual_lengths = compiled(*arguments)
        expected, expected_lengths = module._forward_packed_group(*arguments)
        torch.testing.assert_close(actual, expected)
        assert actual_lengths.tolist() == expected_lengths.tolist()

    @pytest.mark.unit
    @pytest.mark.parametrize("bias", [True, False])
    def test_one_channel_convolution_matches_conv2d(self, bias):
        """The matrix product over the unfolded input is the convolution, with stride, padding and dilation."""
        conv = torch.nn.Conv2d(1, 5, (3, 5), stride=(2, 3), padding=(1, 2), dilation=(2, 1), bias=bias).double()
        x = torch.randn(2, 1, 17, 23, dtype=torch.float64)
        torch.testing.assert_close(subsampling_module._conv2d_one_channel(conv, x), conv(x))

    @pytest.mark.unit
    def test_float64_module_under_autocast_keeps_working(self):
        """Autocast leaves float64 alone, so the activation must not be cast to the autocast dtype."""
        lengths = torch.tensor([9, 5])
        packed = pack_encoder_output(_packed_test_features(lengths), lengths)
        module = _strided_subsampling().double()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = module.forward_packed(packed).data
        module.packed_channels_last = False
        with torch.autocast("cpu", dtype=torch.bfloat16):
            expected = module.forward_packed(packed).data
        torch.testing.assert_close(actual, expected)

    @pytest.mark.unit
    @pytest.mark.parametrize("kernel", [(1, 2), (2, 3)])
    def test_tiled_max_pool_matches_max_pool2d(self, kernel):
        """Windows that tile the input, with a remainder at the end of an axis that the pool drops."""
        pool = torch.nn.MaxPool2d(kernel_size=kernel, stride=kernel)
        x = torch.randn(2, 3, 9, 11, dtype=torch.float64)
        x[0, 1, 2, 3] = float("nan")
        torch.testing.assert_close(subsampling_module._max_pool2d_tiled(pool, x), pool(x), equal_nan=True)

    @pytest.mark.unit
    @pytest.mark.parametrize("kernel", [(1, 2), (2, 3)])
    def test_tiled_max_pool_gradient_matches_max_pool2d_at_equal_maxima(self, kernel):
        """Three distinct values, so most windows hold equal maxima, and a NaN."""
        pool = torch.nn.MaxPool2d(kernel_size=kernel, stride=kernel)
        torch.manual_seed(0)
        x = torch.randint(0, 3, (2, 3, 9, 11)).double()
        x[0, 1, 2, 3] = float("nan")
        x.requires_grad_()
        probe = torch.randn_like(pool(x))
        (expected,) = torch.autograd.grad((pool(x) * probe).sum(), x)
        (actual,) = torch.autograd.grad((subsampling_module._max_pool2d_tiled(pool, x) * probe).sum(), x)
        assert torch.equal(actual, expected)

    @pytest.mark.unit
    def test_forward_packed_gradients_match_the_layers_at_equal_maxima(self):
        """The option's path against the layers on features of three distinct values, through the whole module."""
        torch.manual_seed(0)
        module = _strided_subsampling().double()
        lengths = torch.tensor([9, 5, 12])
        features = torch.randint(0, 3, (3, 12, 8)).double().requires_grad_()
        torch.nn.init.constant_(module.conv[0].weight, 0.25)  # equal filter taps, so equal sums are frequent
        gradients = {}
        for channels_last in (True, False):
            module.packed_channels_last = channels_last
            out = module.forward_packed(pack_encoder_output(features, lengths)).data
            gradients[channels_last] = torch.autograd.grad(out.square().sum(), [features, *module.parameters()])
        for actual, expected in zip(gradients[True], gradients[False]):
            torch.testing.assert_close(actual, expected)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "pool",
        [
            torch.nn.MaxPool2d((3, 3), stride=(2, 2)),
            torch.nn.MaxPool2d((2, 2), padding=1),
            torch.nn.MaxPool2d((2, 2), ceil_mode=True),
        ],
        ids=["overlapping", "padded", "ceil_mode"],
    )
    def test_max_pool_windows_that_do_not_tile_are_refused(self, pool):
        with pytest.raises(NotImplementedError, match="tile the input"):
            subsampling_module._max_pool2d_tiled(pool, torch.randn(1, 2, 8, 8))

    @pytest.mark.unit
    def test_max_pool_window_larger_than_the_input_is_refused(self):
        pool = torch.nn.MaxPool2d((1, 4), stride=(1, 4))
        with pytest.raises(ValueError, match="smaller than the window"):
            subsampling_module._max_pool2d_tiled(pool, torch.randn(1, 2, 8, 3))

    @pytest.mark.unit
    @pytest.mark.run_only_on('GPU')
    def test_bfloat16_autocast_error_equals_the_previous_paths(self):
        lengths = torch.tensor([37, 1, 12, 36, 6])
        packed = pack_encoder_output(_packed_test_features(lengths).float().cuda(), lengths.cuda())

        def run(packed_channels_last, autocast):
            torch.manual_seed(1)
            module = _strided_subsampling(packed_channels_last=packed_channels_last).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                out = module.forward_packed(packed).data
            out.float().square().sum().backward()
            return out.float(), module.conv[0].weight.grad.float()

        reference = run(False, autocast=False)
        errors = {
            flag: [(got - want).norm() / want.norm() for got, want in zip(run(flag, autocast=True), reference)]
            for flag in (False, True)
        }
        for new, previous in zip(errors[True], errors[False]):
            assert new <= 1.5 * previous


class TestPackedFirstStageKernelConvSubsampling:
    """use_triton in forward_packed: the first convolution, its ReLU and its pool as one Triton kernel."""

    @pytest.mark.unit
    @pytest.mark.parametrize("use_triton", [None, True, False])
    def test_option_covers_a_first_stage_with_a_pool(self, use_triton):
        expected = TRITON_AVAILABLE if use_triton is None else use_triton
        assert _strided_subsampling(use_triton=use_triton)._packed_first_stage_triton is expected
        for covered in [
            dict(conv_strides=[2, 3, 1]),
            dict(freq_pools=[4, 1, 1]),
            dict(conv_channels=[65, 3, 3]),
        ]:
            assert (
                _build_strided_conv_subsampling(use_triton=use_triton, **covered)._packed_first_stage_triton
                is expected
            )
        for other in [
            dict(freq_pools=[1, 2, 1]),
            dict(freq_pools=[16, 1, 1], feat_in=32),
            dict(activation=torch.nn.SiLU()),
            dict(activation=type("ReLU", (torch.nn.ReLU,), {})()),
            dict(packed_channels_last=False),
        ]:
            assert _build_strided_conv_subsampling(use_triton=use_triton, **other)._packed_first_stage_triton is False
        assert ConvSubsampling("dw_striding", 4, 8, 12, 4, use_triton=use_triton)._packed_first_stage_triton is False
        # a stack of two layers
        assert ConvSubsampling("striding", 2, 8, 12, 4, use_triton=use_triton)._packed_first_stage_triton is False

    @pytest.mark.unit
    def test_first_stage_detection(self):
        conv, relu, pool = torch.nn.Conv2d(1, 4, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d((1, 3), (1, 3))
        detect = subsampling_module._first_stage_pool_width
        assert detect([conv, relu, pool]) == 3 and detect([conv, relu, pool, conv]) == 3
        assert detect([torch.nn.Conv2d(1, 300, (5, 7), (2, 3), (0, 4), (2, 1)), relu, pool]) == 3
        for other in [
            [conv, relu],
            [conv, relu, conv],
            [conv, pool, relu],
            [torch.nn.Conv2d(2, 4, 3), relu, pool],
            [torch.nn.Conv2d(1, 4, 3, bias=False), relu, pool],
            [torch.nn.Conv2d(1, 4, 3, padding="same"), relu, pool],
            [torch.nn.Conv2d(1, 4, 3, padding=1, padding_mode="reflect"), relu, pool],
            [conv, torch.nn.SiLU(), pool],
            [conv, relu, torch.nn.MaxPool2d(2)],
            [conv, relu, torch.nn.MaxPool2d((1, 1))],
            [conv, relu, torch.nn.MaxPool2d((1, 9), (1, 9))],
            [torch.nn.Conv2d(1, 4, 8), relu, pool],
            [conv, relu, torch.nn.MaxPool2d((2, 2), (2, 2))],
            [conv, relu, torch.nn.MaxPool2d((1, 3), (1, 2))],
            [conv, relu, torch.nn.MaxPool2d((1, 3), (1, 3), padding=(0, 1))],
            [conv, relu, torch.nn.MaxPool2d((1, 3), (1, 3), dilation=(1, 2))],
            [conv, relu, torch.nn.MaxPool2d((1, 3), (1, 3), ceil_mode=True)],
            [conv, relu, torch.nn.AvgPool2d((1, 3), (1, 3))],
        ]:
            assert detect(other) is None, other

    @pytest.mark.unit
    def test_requesting_the_kernels_for_another_stack_warns(self):
        with mock.patch.object(subsampling_module.logging, "warning") as warning:
            _strided_subsampling(use_triton=True)
            ConvSubsampling("dw_striding", 4, 8, 12, 4, use_triton=True)
            assert not warning.called
            for uncovered in [
                lambda: ConvSubsampling("striding", 4, 8, 12, 4, use_triton=True),
                lambda: _strided_subsampling(use_triton=True, packed_channels_last=False),
            ]:
                warning.reset_mock()
                uncovered()
                assert "sequence-packed first stage" in warning.call_args.args[0]

    @pytest.mark.unit
    def test_cpu_features_do_not_reach_the_kernel(self):
        """Also with ``use_triton=True`` and no Triton, where the kernel helper raises."""
        lengths = torch.tensor([9, 5])
        packed = pack_encoder_output(_packed_test_features(lengths).float(), lengths)
        module = _strided_subsampling(use_triton=True)
        with mock.patch.object(subsampling_module, "_first_stage_fused", side_effect=ModuleNotFoundError) as helper:
            actual = module.forward_packed(packed).data
        assert not helper.called
        module._packed_first_stage_triton = False
        assert torch.equal(actual, module.forward_packed(packed).data)

    @pytest.mark.unit
    @pytest.mark.run_only_on('GPU')
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton")
    @pytest.mark.parametrize("autocast", [False, True])
    def test_kernel_matches_the_layers(self, autocast):
        """Outputs and all gradients with and without the kernel, in float32 and under bfloat16 autocast."""
        lengths = torch.tensor([37, 1, 12, 36, 6])
        packed = pack_encoder_output(_packed_test_features(lengths).float().cuda(), lengths.cuda())

        def run(use_triton, autocast):
            torch.manual_seed(1)
            module = _strided_subsampling(use_triton=use_triton).cuda()
            with (
                mock.patch.object(
                    subsampling_module, "conv_relu_pool", wraps=subsampling_module.conv_relu_pool
                ) as kernel,
                torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast),
            ):
                out = module.forward_packed(packed).data
            assert kernel.called is use_triton
            if use_triton:
                assert kernel.call_args.args[0].dtype == (torch.bfloat16 if autocast else torch.float32)
            out.float().square().sum().backward()
            return [out.float()] + [parameter.grad.float() for parameter in module.parameters()]

        if not autocast:
            for got, want in zip(run(True, False), run(False, False)):
                torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
            return
        reference = run(False, autocast=False)
        errors = {
            flag: [(got - want).norm() / want.norm() for got, want in zip(run(flag, autocast=True), reference)]
            for flag in (False, True)
        }
        for new, previous in zip(errors[True], errors[False]):
            assert new <= 1.5 * previous

    @pytest.mark.unit
    @pytest.mark.run_only_on('GPU')
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton")
    def test_second_derivative_matches_the_layers(self):
        """The gradients of a squared loss and of a penalty on these gradients, with and without the kernel."""
        lengths = torch.tensor([37, 1, 12, 36, 6])
        packed = pack_encoder_output(_packed_test_features(lengths).float().cuda(), lengths.cuda())

        def run(use_triton):
            torch.manual_seed(1)
            module = _strided_subsampling(use_triton=use_triton).cuda()
            parameters = list(module.parameters())
            with mock.patch.object(
                subsampling_module, "conv_relu_pool", wraps=subsampling_module.conv_relu_pool
            ) as kernel:
                out = module.forward_packed(packed).data
            assert kernel.called is use_triton
            first = torch.autograd.grad(out.square().sum(), parameters, create_graph=True)
            penalty = sum(gradient.square().sum() for gradient in first)
            return [*first, *torch.autograd.grad(penalty, parameters)]

        for got, want in zip(run(True), run(False)):
            assert want.norm() > 0
            assert (got - want).norm() <= 1e-3 * want.norm()

    @pytest.mark.unit
    @pytest.mark.run_only_on('GPU')
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton")
    def test_kernel_output_is_channels_last(self):
        """The next convolution and its compiled backward take the layout from the strides."""
        conv = torch.nn.Conv2d(1, 4, 3, padding=1).cuda()
        x = torch.randn(1, 1, 10, 8, device="cuda")
        out = subsampling_module._first_stage_fused(conv, 2, x)
        assert out.shape == (1, 4, 10, 4) and out.is_contiguous(memory_format=torch.channels_last)

    @pytest.mark.unit
    @pytest.mark.run_only_on('GPU')
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton")
    @pytest.mark.parametrize(
        "case, geometry",
        [
            ("time_stride_2_pool_3", ((2, 1), (1, 1), (1, 1), 3)),
            ("kernel_3x5_feature_stride_2_dilation_2", ((1, 2), (1, 4), (1, 2), 2)),
        ],
    )
    def test_kernel_matches_the_layers_for_other_first_stages(self, case, geometry):
        """Stacks that the options build and first convolutions put in afterwards, in float32."""
        torch.manual_seed(2)
        if case == "time_stride_2_pool_3":
            module = _build_strided_conv_subsampling(conv_strides=[2, 3, 1], freq_pools=[3, 1, 1])
        else:
            module = _build_strided_conv_subsampling()
            channels = module.conv[0].out_channels
            # half the feature bins before the pool, which the output layer does not expect
            module.conv[0] = torch.nn.Conv2d(1, channels, (3, 5), stride=(1, 2), padding=(1, 4), dilation=(1, 2))
            module.out = torch.nn.Linear(module.out.in_features // 2, module.out.out_features, bias=False)
        module = module.cuda()
        lengths = torch.tensor([37, 1, 12, 36, 6])
        packed = pack_encoder_output(_packed_test_features(lengths).float().cuda(), lengths.cuda())

        def run(use_triton):
            module.zero_grad()
            module._packed_first_stage_triton = use_triton
            with mock.patch.object(
                subsampling_module, "conv_relu_pool", wraps=subsampling_module.conv_relu_pool
            ) as kernel:
                out = module.forward_packed(packed)
            assert kernel.called is use_triton
            if use_triton:
                assert kernel.call_args.args[3:] == geometry
            out.data.square().sum().backward()
            return out.lengths.tolist(), [out.data] + [parameter.grad.clone() for parameter in module.parameters()]

        assert module._packed_first_stage_triton
        (lengths_kernel, kernel_values), (lengths_layers, layer_values) = run(True), run(False)
        assert lengths_kernel == lengths_layers
        for got, want in zip(kernel_values, layer_values):
            torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)

    @pytest.mark.unit
    @pytest.mark.run_only_on('GPU')
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton")
    @pytest.mark.parametrize(
        "case",
        [
            "float64",
            "features_with_gradient",
            "packed_channels_last_off",
            "convolution_subclass",
            "relu_subclass",
            "pool_subclass",
            "convolution_without_bias",
            "convolution_with_reflect_padding",
            "activation_with_hook",
        ],
    )
    def test_cases_without_the_kernel_run_the_layers(self, case):
        class Convolution(torch.nn.Conv2d):
            def forward(self, x):
                return 2 * super().forward(x)

        class ReLU(torch.nn.ReLU):
            def forward(self, x):
                return 2 * super().forward(x)

        class Pool(torch.nn.MaxPool2d):
            def forward(self, x):
                return 2 * super().forward(x)

        lengths = torch.tensor([9, 5])
        features = _packed_test_features(lengths).float().cuda()
        module = _strided_subsampling()
        if case == "convolution_subclass":
            conv = module.conv[0]
            module.conv[0] = Convolution(1, conv.out_channels, conv.kernel_size, conv.stride, conv.padding)
            module.conv[0].load_state_dict(conv.state_dict())
        if case == "relu_subclass":
            module.conv[1] = ReLU()
        if case == "pool_subclass":
            module.conv[2] = Pool(kernel_size=(1, 2), stride=(1, 2))
        if case == "convolution_without_bias":
            module.conv[0] = torch.nn.Conv2d(1, module.conv[0].out_channels, 3, padding=1, bias=False)
        if case == "activation_with_hook":
            # a layer of its own: the default activation is one object for all modules
            module.conv[1] = torch.nn.ReLU()
            module.conv[1].register_forward_hook(lambda *arguments: None)
        if case == "convolution_with_reflect_padding":
            module.conv[0] = torch.nn.Conv2d(1, module.conv[0].out_channels, 3, padding=1, padding_mode="reflect")
        module = module.cuda()
        if case == "packed_channels_last_off":
            module.packed_channels_last = False
        if case == "float64":
            module, features = module.double(), features.double()
        if case == "features_with_gradient":
            features.requires_grad_()
        assert module._packed_first_stage_triton
        with mock.patch.object(
            subsampling_module, "conv_relu_pool", wraps=subsampling_module.conv_relu_pool
        ) as kernel:
            actual = module.forward_packed(pack_encoder_output(features, lengths.cuda())).data
        assert not kernel.called
        module._packed_first_stage_triton = False
        torch.testing.assert_close(actual, module.forward_packed(pack_encoder_output(features, lengths.cuda())).data)

    @pytest.mark.unit
    @pytest.mark.run_only_on('GPU')
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton")
    def test_convolution_loop_with_the_kernel_compiles_as_one_graph(self):
        """Forward and backward under bfloat16 autocast, as a training step runs it."""
        module = _strided_subsampling().cuda()
        lengths = torch.tensor([37, 1, 12]).cuda()
        packed = pack_encoder_output(_packed_test_features(lengths.cpu()).float().cuda(), lengths)
        layout = packed_slot_layout(packed, alignment=module.subsampling_factor, gap=module.subsampling_factor)
        arguments = (packed.data, packed.lengths, layout.slot_offsets, layout.token_slots, layout.total_slots)
        kernel = subsampling_module.conv_relu_pool
        calls = []

        def counted(*arguments):  # a plain function, which the compiler traces, unlike a mock
            calls.append(None)
            return kernel(*arguments)

        def run(function, autocast):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                out, out_lengths = function(*arguments)
            assert out.dtype == (torch.bfloat16 if autocast else torch.float32)
            gradients = torch.autograd.grad(out.float().square().sum(), list(module.parameters()))
            return out_lengths.tolist(), [out.float(), *(gradient.float() for gradient in gradients)]

        with (
            torch._dynamo.config.patch(capture_scalar_outputs=True),
            mock.patch.object(subsampling_module, "conv_relu_pool", counted),
        ):
            compiled_lengths, compiled = run(torch.compile(module._forward_packed_group, fullgraph=True), True)
            assert calls
        eager_lengths, eager = run(module._forward_packed_group, True)
        reference_lengths, reference = run(module._forward_packed_group, False)
        assert compiled_lengths == eager_lengths == reference_lengths
        # the compiled graph may round bfloat16 differently, so both are compared with the float32 run
        for got, same_dtype, want in zip(compiled, eager, reference):
            assert (got - want).norm() <= 1.5 * (same_dtype - want).norm() + 1e-3 * want.norm()


class TestConvSubsamplingForwardModes:
    @pytest.mark.unit
    @pytest.mark.parametrize(
        "subsampling,chunking_factor",
        [
            ("striding", -1),
            ("striding", 1),
            ("dw_striding", -1),
            ("dw_striding", 1),
            ("striding_conv1d", -1),
            ("striding_conv1d", 1),
            ("dw_striding_conv1d", -1),
            ("dw_striding_conv1d", 1),
            ("vggnet", -1),
            ("vggnet", 1),
        ],
    )
    def test_forward_with_lengths(self, subsampling, chunking_factor):
        """Verify forward pass executes and returns valid shapes and lengths across all subsampling types."""
        torch.manual_seed(0)
        sub = ConvSubsampling(
            subsampling=subsampling,
            subsampling_factor=4,
            feat_in=80,
            feat_out=128,
            conv_channels=64,
            subsampling_conv_chunking_factor=chunking_factor,
        ).eval()

        batch_size = 2
        time_len = 100
        x = torch.randn(batch_size, time_len, 80)
        lengths = torch.tensor([100, 77], dtype=torch.long)

        out, out_lengths = sub(x, lengths)

        assert out.ndim == 3
        assert out.shape[0] == batch_size
        assert out.shape[2] == 128
        assert out_lengths.shape == (batch_size,)
        assert out_lengths.tolist() == [25, 20]
        assert out.shape[1] == 25

        # Value check 1: chunking -1 output equals chunking 1 output
        if chunking_factor == -1:
            torch.manual_seed(0)
            sub_chunked = ConvSubsampling(
                subsampling=subsampling,
                subsampling_factor=4,
                feat_in=80,
                feat_out=128,
                conv_channels=64,
                subsampling_conv_chunking_factor=1,
            ).eval()
            sub_chunked.load_state_dict(sub.state_dict())
            out_chunked, lengths_chunked = sub_chunked(x, lengths)
            torch.testing.assert_close(out, out_chunked)
            assert out_lengths.tolist() == lengths_chunked.tolist()

        # Value check 2: shorter utterance alone gives same valid frames as in batch (for 2D stacks)
        if sub.conv2d_subsampling:
            single_x = x[1:2, : lengths[1]]
            single_lengths = lengths[1:2]
            single_out, single_out_lengths = sub(single_x, single_lengths)
            valid_len = single_out_lengths[0].item()
            torch.testing.assert_close(
                out[1, :valid_len],
                single_out[0, :valid_len],
                atol=1e-6,
                rtol=1e-5,
            )

    @pytest.mark.unit
    def test_vggnet_maxpool_padding_invariance_with_negative_activations(self):
        """VGGNet max pooling ignores padded frames even when activations are negative."""
        sub = ConvSubsampling(
            subsampling="vggnet",
            subsampling_factor=2,
            feat_in=4,
            feat_out=2,
            conv_channels=1,
            activation=torch.nn.Identity(),
            out_bias=False,
        ).eval()
        with torch.no_grad():
            for layer in sub.conv:
                if isinstance(layer, torch.nn.Conv2d):
                    layer.weight.zero_()
                    layer.weight[:, :, 1, 1] = 1.0
                    layer.bias.zero_()
            sub.out.weight.copy_(torch.eye(2))

        x = torch.full((2, 4, 4), -1.0)
        lengths = torch.tensor([4, 3], dtype=torch.long)

        with torch.no_grad():
            out, out_lengths = sub(x, lengths)
            alone, alone_lengths = sub(x[1:2, :3], lengths[1:2])

        assert out_lengths.tolist() == [2, 2]
        assert alone_lengths.tolist() == [2]
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out[1, :2], -torch.ones(2, 2))
        torch.testing.assert_close(out[1, :2], alone[0, :2])

    @pytest.mark.unit
    @pytest.mark.parametrize("activation_cls", [torch.nn.Identity, torch.nn.ReLU])
    @pytest.mark.parametrize("subsampling_factor", [4, 8])
    def test_vggnet_multistage_maxpool_padding_invariance(self, activation_cls, subsampling_factor):
        """Multi-stage VGGNet pooling stays padding-invariant and passes only finite values to later convs."""
        torch.manual_seed(0)
        sub = ConvSubsampling(
            subsampling="vggnet",
            subsampling_factor=subsampling_factor,
            feat_in=16,
            feat_out=8,
            conv_channels=4,
            activation=activation_cls(),
        ).eval()

        conv_inputs_finite = []
        handles = [
            layer.register_forward_pre_hook(
                lambda _mod, inputs: conv_inputs_finite.append(bool(torch.isfinite(inputs[0]).all()))
            )
            for layer in sub.conv
            if isinstance(layer, torch.nn.Conv2d)
        ]

        try:
            x = -torch.rand(3, 17, 16) - 0.5
            lengths = torch.tensor([17, 11, 5], dtype=torch.long)
            expected_lengths = [-(-length // subsampling_factor) for length in lengths.tolist()]

            with torch.no_grad():
                out, out_lengths = sub(x, lengths)
                assert out_lengths.tolist() == expected_lengths
                assert torch.isfinite(out).all()
                assert conv_inputs_finite and all(conv_inputs_finite)

                for i, length in enumerate(lengths.tolist()):
                    alone, alone_lengths = sub(x[i : i + 1, :length], torch.tensor([length], dtype=torch.long))
                    valid_len = alone_lengths[0].item()
                    assert valid_len == out_lengths[i].item()
                    torch.testing.assert_close(out[i, :valid_len], alone[0, :valid_len], atol=1e-6, rtol=1e-5)
        finally:
            for handle in handles:
                handle.remove()
