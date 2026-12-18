# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

from types import SimpleNamespace

import pytest
import torch

from nemo.collections.asr.inference.model_wrappers.cache_aware_ctc_inference_wrapper import (
    CacheAwareCTCInferenceWrapper,
)
from nemo.collections.asr.inference.pipelines.cache_aware_ctc_pipeline import CacheAwareCTCPipeline
from nemo.collections.asr.inference.pipelines.cache_aware_rnnt_pipeline import CacheAwareRNNTPipeline
from nemo.collections.asr.inference.streaming.decoders.greedy.greedy_ctc_decoder import CTCGreedyDecoder
from nemo.collections.asr.inference.streaming.endpointing.greedy.greedy_ctc_endpointing import CTCGreedyEndpointing
from nemo.collections.asr.inference.streaming.framing.request import Frame
from nemo.collections.asr.inference.streaming.framing.request_options import ASRRequestOptions
from nemo.collections.asr.inference.streaming.state.cache_aware_ctc_state import CacheAwareCTCStreamingState
from nemo.collections.asr.inference.utils.context_manager import CacheAwareContext, CacheAwareContextManager
from nemo.collections.asr.modules.conformer_encoder import ConformerEncoder

LEFT_CONTEXT = 70


def _wrapper():
    wrapper = object.__new__(CacheAwareCTCInferenceWrapper)
    wrapper.asr_model = SimpleNamespace(encoder=SimpleNamespace(streaming_cfg=SimpleNamespace(valid_out_len=14)))
    return wrapper


@pytest.mark.unit
@pytest.mark.parametrize(
    "use_cache, left_context, frames, expected_head, expected_tail",
    [
        # cached: the encoder caps its output at 14 frames, no left context in the buffer
        (True, 0, 14, 13, (13, 14)),
        # uncached: no cap, 70 left context frames are dropped and the 16 frames that remain are all kept
        (False, LEFT_CONTEXT, 16, 13, (13, 16)),
        # uncached without left context: no cap either
        (False, 0, 16, 13, (13, 16)),
        # cached with left context (not what the pipeline sets up): the 4 left frames are dropped after the cap, so
        # the encoder's 16 frames become 14, then 10, of which valid_out_len 6 are the head
        (True, 4, 12, 6, (6, 10)),
        # cached with more left context than the encoder keeps: nothing is left of a stream that is not last
        (True, 16, 5, 0, (6, 0)),
    ],
)
def test_non_last_requests_of_a_mixed_batch_keep_the_frames_a_step_of_their_own_would(
    use_cache, left_context, frames, expected_head, expected_tail
):
    log_probs = torch.arange(2 * frames).reshape(2, frames, 1).float()
    valid_out_len = expected_tail[0]  # the tail starts where the head ends

    heads, tails = _wrapper().split_mixed_log_probs(
        log_probs, [True, False], left_context or None, valid_out_len, return_tail_result=True, has_cache=use_cache
    )

    assert heads[0].shape[0] == frames  # the last request keeps everything
    assert heads[1].shape[0] == expected_head
    assert torch.equal(heads[1], log_probs[1, :expected_head])
    assert torch.equal(tails[1], log_probs[1, expected_tail[0] : expected_tail[1]])
    assert tails[0] is None


@pytest.mark.unit
def test_a_mixed_batch_has_no_tail_without_valid_out_len():
    log_probs = torch.arange(2 * 16).reshape(2, 16, 1).float()

    heads, tails = _wrapper().split_mixed_log_probs(
        log_probs, [True, False], None, None, return_tail_result=True, has_cache=True
    )

    assert tails is None
    assert [head.shape[0] for head in heads] == [16, 14]  # the encoder caps the stream that is not last at 14


@pytest.mark.unit
@pytest.mark.parametrize("return_tail_result", [True, False])
def test_a_batch_of_non_last_streams_returns_a_tail_only_when_asked(return_tail_result):
    pipeline, _ = _build(use_cache=False)
    signal = torch.stack([_features(stream, seed=2) for stream in range(2)])

    heads, tail, _ = pipeline.asr_model.stream_step(
        signal,
        torch.full((2,), STEP_FRAMES),
        context=CacheAwareContext(),
        drop_extra_pre_encoded=0,
        drop_left_context=UNCACHED_LEFT_CONTEXT,
        valid_out_len=UNCACHED_VALID_OUT_LEN,
        return_tail_result=return_tail_result,
    )

    assert heads.shape[1] == UNCACHED_VALID_OUT_LEN
    # 6 frames, 2 of them left context, 3 of the remaining 4 are the head
    assert (tail is None) if not return_tail_result else tail.shape[1] == 1


@pytest.mark.unit
@pytest.mark.parametrize("pipeline_class", [CacheAwareCTCPipeline, CacheAwareRNNTPipeline])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("right_paddings", [None, [0, 0, 0], [0, 4, 7]])
def test_both_cache_aware_pipelines_stack_buffers_and_subtract_right_padding(pipeline_class, batched, right_paddings):
    pipeline = object.__new__(pipeline_class)
    pipeline.device = torch.device("cpu")
    data = torch.arange(3 * 2 * 10).reshape(3, 2, 10).float()
    buffers = data.clone() if batched else [row.clone() for row in data]

    features, lengths = pipeline.preprocess(buffers, right_paddings)

    assert torch.equal(features, data)
    assert lengths.tolist() == [10 - p for p in (right_paddings or [0, 0, 0])]
    assert lengths.dtype == torch.long


# --- the whole step: encoder call, decoding and cache updates of a batch that mixes last and non-last streams ---

BLANK = 4
FEATURES, STEP_FRAMES, ENCODER_VALID_OUT_LEN = 3, 6, 4
UNCACHED_LEFT_CONTEXT, UNCACHED_VALID_OUT_LEN = 2, 3
PAD = 2  # right padding of the stream on its last chunk
NON_LAST_PAD = 1  # a request that is not last has none to give, whatever the bufferer reports


class _FakeEncoder:
    """Deterministic encoder: its output depends on the stream's own signal, length and cache, so a stream that is
    served another stream's cache, padding or frames gives a different result. Counts its calls."""

    def __init__(self):
        self.streaming_cfg = SimpleNamespace(valid_out_len=ENCODER_VALID_OUT_LEN)
        self.calls = []

    def cache_aware_stream_step(
        self,
        processed_signal,
        processed_signal_length,
        cache_last_channel,
        cache_last_time,
        cache_last_channel_len,
        keep_all_outputs,
        drop_extra_pre_encoded,
    ):
        self.calls.append(keep_all_outputs)
        batch = processed_signal.shape[0]
        phase = torch.arange(5).view(1, 5, 1) * 1.3 + torch.arange(processed_signal.shape[2]).view(1, 1, -1) * 0.7
        encoded = 6 * processed_signal.repeat(1, 2, 1)[:, :5] + 2 * torch.sin(
            processed_signal_length.view(batch, 1, 1) * 0.9 + phase
        )
        if cache_last_time is None:
            return encoded, processed_signal_length, None, None, None  # without caches it does not cap its output
        encoded = encoded + 2 * torch.sin(cache_last_time[0, :, :1, :1] * 0.5 + phase)
        if not keep_all_outputs:
            encoded = encoded[:, :, :ENCODER_VALID_OUT_LEN]
        seen = processed_signal.sum((1, 2)) + processed_signal_length
        channel = cache_last_channel + seen.view(1, batch, 1, 1)
        time = cache_last_time + seen.view(1, batch, 1, 1) * 2
        return encoded, processed_signal_length, channel, time, cache_last_channel_len + 1


class _FakeDecoder:
    def __init__(self, dim=5):
        generator = torch.Generator().manual_seed(7)
        self.weight = torch.randn(dim, BLANK + 1, generator=generator) * 3

    def __call__(self, encoder_output):
        return torch.log_softmax(encoder_output.transpose(1, 2) @ self.weight, dim=-1)


def _build(use_cache, num_streams=3, encoder=None, decoder=None, left_context=None, valid_out_len=None):
    """A CTC pipeline over the real wrapper (step, left context, tail), context manager, decoder and endpointer.

    The encoder is a fake one unless a real one is given, with its decoder, and what the pipeline keeps without caches.
    """
    wrapper = object.__new__(CacheAwareCTCInferenceWrapper)
    real_encoder = encoder is not None
    encoder = encoder or _FakeEncoder()
    left_context = UNCACHED_LEFT_CONTEXT if left_context is None else left_context
    valid_out_len = UNCACHED_VALID_OUT_LEN if valid_out_len is None else valid_out_len
    wrapper.asr_model = SimpleNamespace(encoder=encoder, decoder=decoder or _FakeDecoder())
    wrapper.device = torch.device("cpu")
    wrapper.device_str = "cpu"
    wrapper.use_amp = False
    wrapper.compute_dtype = wrapper.cast_dtype = torch.float32
    wrapper.drop_extra_pre_encoded = encoder.streaming_cfg.drop_extra_pre_encoded if real_encoder else 0
    if real_encoder:
        wrapper.get_initial_cache_state = lambda slots: encoder.get_initial_cache_state(batch_size=slots)
    else:
        wrapper.get_initial_cache_state = lambda slots: (
            torch.zeros(2, slots, 3, 2),
            torch.zeros(2, slots, 2, 2),
            torch.zeros(slots, dtype=torch.long),
        )

    pipeline = object.__new__(CacheAwareCTCPipeline)
    pipeline.asr_model = wrapper
    pipeline.device = wrapper.device
    pipeline.use_cache = use_cache
    pipeline.drop_left_context = None if use_cache else left_context
    pipeline.valid_out_len = None if use_cache else valid_out_len
    pipeline.return_tail_result = True
    pipeline.blank_id = BLANK
    # real setup: the frames a step moves on by equal what it keeps, valid_out_len without caches
    pipeline.tokens_per_frame = encoder.streaming_cfg.valid_out_len if use_cache else valid_out_len
    pipeline.context_manager = CacheAwareContextManager(wrapper, num_slots=num_streams, use_cache=use_cache)
    pipeline.greedy_ctc_decoder = CTCGreedyDecoder(vocabulary=list("abcd"))
    vocabulary = list("abcd")
    pipeline.endpointer = CTCGreedyEndpointing(
        vocabulary=vocabulary, ms_per_timestep=80, stop_history_eou=100000, residue_tokens_at_end=0
    )
    pipeline._state_pool = {}
    for stream_id in range(num_streams):
        state = CacheAwareCTCStreamingState()
        state.set_global_offset(0)
        state.setup_label_buffer(1250, BLANK)
        state.set_options(ASRRequestOptions(stop_history_eou=100000))
        pipeline._state_pool[stream_id] = state
    pipeline.finalized = {}
    pipeline.bpe_decoder = SimpleNamespace(
        decode_bpe_tokens=lambda state: pipeline.finalized.update({id(state): list(state.tokens)})
    )
    pipeline.text_processor = SimpleNamespace(process=lambda states: None)
    pipeline.tokenizer = pipeline.leading_regex_pattern = None
    pipeline.update_partial_transcript = lambda *args: None
    return pipeline, encoder


class _DecoderSpy:
    """Records the number of frames each greedy decode gets."""

    def __init__(self, decoder):
        self.decoder = decoder
        self.frames = []
        self.log_probs = []

    def __call__(self, log_probs, **kwargs):
        self.frames.append(log_probs.shape[0])
        self.log_probs.append(log_probs.clone())
        return self.decoder(log_probs, **kwargs)


def _features(stream_id, seed, shape=(FEATURES, STEP_FRAMES)):
    generator = torch.Generator().manual_seed(100 * seed + stream_id)
    return torch.rand(*shape, generator=generator)


def _step(pipeline, stream_ids, is_last, seed, shape=(FEATURES, STEP_FRAMES)):
    """One transcribe_step_for_frames call; the features of a stream depend on (stream, seed) only."""
    frames, buffers, paddings = [], [], []
    for stream_id, last in zip(stream_ids, is_last):
        buffers.append(_features(stream_id, seed, shape))
        paddings.append(PAD if last else NON_LAST_PAD)
        frames.append(Frame(samples=torch.zeros(1), stream_id=stream_id, is_last=last))
    pipeline.bufferer = SimpleNamespace(update=lambda _: (buffers, paddings))
    pipeline.transcribe_step_for_frames(frames)


def _snapshot(pipeline):
    context = pipeline.context_manager
    states = [pipeline.get_state(stream_id) for stream_id in range(3)]
    return {
        "labels": [state.label_buffer[-10:] for state in states],
        "tokens": [list(state.tokens) for state in states],
        "tail": [list(state.incomplete_segment_tokens) for state in states],
        "offset": [state.global_offset for state in states],
        "finalized": [pipeline.finalized.get(id(state)) for state in states],
        "cache": (
            None
            if not pipeline.use_cache
            else (
                context.cache_last_channel.clone(),
                context.cache_last_time.clone(),
                context.cache_last_channel_len.clone(),
            )
        ),
    }


def _assert_same(got, expected, atol=0.0):
    assert got["labels"] == expected["labels"]
    assert got["tokens"] == expected["tokens"]
    assert got["tail"] == expected["tail"]
    assert got["offset"] == expected["offset"]
    assert got["finalized"] == expected["finalized"]
    if expected["cache"] is not None:
        for got_cache, expected_cache in zip(got["cache"], expected["cache"]):
            assert torch.allclose(got_cache, expected_cache, rtol=0, atol=atol)


@pytest.mark.unit
@pytest.mark.parametrize("use_cache", [True, False])
@pytest.mark.parametrize("is_last", [[True, False, False], [False, True, False], [False, False, True]])
def test_mixed_batch_in_one_encoder_call_gives_what_separate_steps_of_last_and_non_last_streams_give(
    use_cache, is_last
):
    """The reference is the pre-single-pass behaviour: the last streams in one step, the others in another."""
    streams = [0, 1, 2]
    mixed, mixed_encoder = _build(use_cache)
    separate, separate_encoder = _build(use_cache)
    for pipeline in (mixed, separate):
        _step(pipeline, streams, [False] * 3, seed=1)  # fill the caches and the label buffers
    mixed_encoder.calls.clear()
    separate_encoder.calls.clear()
    mixed.greedy_ctc_decoder = spy = _DecoderSpy(mixed.greedy_ctc_decoder)

    _step(mixed, streams, is_last, seed=2)
    for last in (True, False):
        group = [stream for stream, flag in zip(streams, is_last) if flag == last]
        _step(separate, group, [last] * len(group), seed=2)

    assert mixed_encoder.calls == [True]  # one call serves the whole batch
    assert sorted(separate_encoder.calls) == [False, True]
    _assert_same(_snapshot(mixed), _snapshot(separate))
    # two steps of tokens_per_frame frames each, whatever the batch they were in
    assert _snapshot(mixed)["offset"] == [2 * mixed.tokens_per_frame] * 3
    assert any(
        mixed.get_state(stream).tokens or mixed.get_state(stream).incomplete_segment_tokens for stream in streams
    )

    # what each stream was decoded from: a last stream keeps what is left of its buffer, the others the head and tail
    kept = STEP_FRAMES - (0 if use_cache else UNCACHED_LEFT_CONTEXT)
    non_last = [ENCODER_VALID_OUT_LEN] if use_cache else [UNCACHED_VALID_OUT_LEN, kept - UNCACHED_VALID_OUT_LEN]
    assert spy.frames == [n for last in is_last for n in ([kept] if last else non_last)]

    if use_cache:
        # a stream that goes on keeps what the encoder saw of it in its slot, the last one gives its slot back
        for stream, last in zip(streams, is_last):
            seen = sum(
                _features(stream, seed).sum() + STEP_FRAMES - (PAD if last and seed == 2 else 0) for seed in (1, 2)
            )
            expected = 0.0 if last else float(seen)
            assert torch.allclose(mixed.context_manager.cache_last_channel[:, stream], torch.tensor(expected))
        assert sorted(mixed.context_manager.streamidx2slotidx) == [s for s, last in zip(streams, is_last) if not last]


@pytest.mark.unit
@pytest.mark.parametrize("use_cache", [True, False])
@pytest.mark.parametrize("last", [True, False])
def test_batch_of_one_kind_keeps_the_scalar_encoder_call(use_cache, last):
    """A batch that is all last or all non-last lets the encoder trim the right context itself."""
    pipeline, encoder = _build(use_cache)
    _step(pipeline, [0, 1, 2], [False] * 3, seed=1)
    encoder.calls.clear()

    _step(pipeline, [0, 1, 2], [last] * 3, seed=2)

    assert encoder.calls == [last]


# --- the same, with a real cache-aware encoder, whose output sizes nothing here computes ---

REAL_FEATURES, SUBSAMPLING, REAL_LEFT_CONTEXT = 8, 4, 6


def _real_encoder(style):
    torch.manual_seed(0)
    encoder = ConformerEncoder(
        feat_in=REAL_FEATURES,
        n_layers=2,
        d_model=16,
        feat_out=-1,
        subsampling="dw_striding",
        subsampling_factor=SUBSAMPLING,
        subsampling_conv_channels=8,
        ff_expansion_factor=2,
        self_attention_model="rel_pos",
        n_heads=2,
        conv_kernel_size=5,
        att_context_size=[REAL_LEFT_CONTEXT, 1],
        att_context_style=style,
        causal_downsampling=True,
        conv_context_size="causal",
        dropout=0.0,
        dropout_pre_encoder=0.0,
        dropout_emb=0.0,
        dropout_att=0.0,
    ).eval()
    encoder.setup_streaming_params()
    return encoder


def _build_real(style, use_cache):
    """A pipeline over a real encoder, and the shape of the features one step takes.

    With caches a step takes two chunks, so that the encoder has more frames than its valid_out_len for the streams
    whose right context it is asked to drop; without, the pipeline's own sizes.
    """
    encoder = _real_encoder(style)
    cfg = encoder.streaming_cfg
    chunk = cfg.chunk_size[1]
    if use_cache:
        shape = (REAL_FEATURES, cfg.pre_encode_cache_size[1] + 2 * chunk)
    else:
        shape = (REAL_FEATURES, chunk + REAL_LEFT_CONTEXT * SUBSAMPLING)
    pipeline, _ = _build(
        use_cache,
        encoder=encoder,
        decoder=_FakeDecoder(dim=16),
        left_context=REAL_LEFT_CONTEXT,
        valid_out_len=-(-chunk // SUBSAMPLING),
    )
    return pipeline, shape


@pytest.mark.unit
@pytest.mark.parametrize("style", ["chunked_limited", "regular"])
@pytest.mark.parametrize("use_cache", [True, False])
@pytest.mark.parametrize("is_last", [[True, False, False], [False, True, False], [False, False, True]])
def test_mixed_batch_gives_what_separate_steps_give_with_a_real_encoder(style, use_cache, is_last):
    """Whatever the encoder caps, drops or keeps by its own rules, one call for a mixed batch matches two calls."""
    streams = [0, 1, 2]
    mixed, shape = _build_real(style, use_cache)
    separate, _ = _build_real(style, use_cache)
    for pipeline in (mixed, separate):
        _step(pipeline, streams, [False] * 3, seed=1, shape=shape)
    mixed.greedy_ctc_decoder = mixed_spy = _DecoderSpy(mixed.greedy_ctc_decoder)
    separate.greedy_ctc_decoder = separate_spy = _DecoderSpy(separate.greedy_ctc_decoder)

    _step(mixed, streams, is_last, seed=2, shape=shape)
    for last in (True, False):
        group = [stream for stream, flag in zip(streams, is_last) if flag == last]
        _step(separate, group, [last] * len(group), seed=2, shape=shape)

    _assert_same(_snapshot(mixed), _snapshot(separate), atol=1e-5)

    # the same frames were decoded, stream by stream and in the same numbers
    def ordered(log_probs):
        return sorted(log_probs, key=lambda x: (tuple(x.shape), float(x.sum())))

    got, expected = ordered(mixed_spy.log_probs), ordered(separate_spy.log_probs)
    assert [tuple(x.shape) for x in got] == [tuple(x.shape) for x in expected]
    for x, y in zip(got, expected):
        assert torch.allclose(x, y, rtol=0, atol=1e-4)
    # the encoder cap of "regular" holds for every stream, in any other case the streams differ in what they keep
    if style != "regular" or not use_cache:
        assert len(set(mixed_spy.frames)) > 1


@pytest.mark.unit
@pytest.mark.parametrize("use_cache", [True, False])
@pytest.mark.parametrize("is_last", [[True, False, False], [False, True, False], [False, False, True]])
def test_the_mask_of_a_mixed_step_decides_which_streams_are_cut_like_a_step_of_their_own(use_cache, is_last):
    """Every stream gets what it gets in a scalar step of its own: the cut follows the mask, not the batch position."""
    pipeline, encoder = _build(use_cache)
    wrapper = pipeline.asr_model
    signal = torch.stack([_features(stream, seed=2) for stream in range(3)])
    # a left context with caches is not what the pipeline sets up, but the wrapper takes it: the encoder caps its
    # 6 frames at 4 for a stream that is not last, then 2 are dropped on the left
    step = dict(drop_extra_pre_encoded=0, drop_left_context=2, valid_out_len=3, return_tail_result=True)

    def run(streams, **keep):
        context = pipeline.context_manager.get_context(streams)
        return wrapper.stream_step(
            signal[streams], torch.full((len(streams),), STEP_FRAMES), context=context, **step, **keep
        )

    heads, tails, _ = run([0, 1, 2], keep_all_outputs_mask=is_last)
    assert encoder.calls == [True]  # one encoder call served the three streams

    last_frames = STEP_FRAMES - 2
    head_frames, tail_frames = (2, 0) if use_cache else (3, 1)  # worked out from the sizes above
    assert [head.shape[0] for head in heads] == [last_frames if last else head_frames for last in is_last]
    assert [None if tail is None else tail.shape[0] for tail in tails] == [
        None if last else tail_frames for last in is_last
    ]
    for stream, last in enumerate(is_last):
        head, tail, _ = run([stream], keep_all_outputs=last)  # a step of this stream alone
        assert torch.allclose(heads[stream], head[0])
        if not last:
            assert torch.allclose(tails[stream], tail[0])
