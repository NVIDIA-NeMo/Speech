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
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
import torch
from easymagpie_vllm_omni.serving_adapter import _build_adapter_cls
from easymagpie_vllm_omni.serving_stream import EasyMagpieInputStream, EasyMagpieStreamingSpeechHandler
from easymagpie_vllm_omni.tokenizer import EasyMagpieTextTokenizer
from vllm.sampling_params import RequestOutputKind, SamplingParams


def test_input_stream_default_pacing_tolerates_loaded_service_queueing():
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0]},
        sampling_params=SamplingParams(max_tokens=32),
        text_eos_id=99,
        max_new_tokens=32,
    )

    # The configured watchdog includes both admission queueing and execution.
    assert stream.pace_timeout_s == 67.0


@pytest.mark.asyncio
async def test_input_stream_accepts_small_chunks_while_first_segment_is_queued() -> None:
    """Verify input stream accepts small chunks while first segment is queued."""
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0]},
        sampling_params=SamplingParams(max_tokens=128),
        text_eos_id=999,
        max_new_tokens=128,
        pace_timeout_s=0,
    )
    await stream.put_tokens([1, 2, 3, 4, 5])
    inputs = stream.inputs()
    first = await anext(inputs)
    try:
        # No segment completion or engine consumption while the WebSocket
        # sends more than eight chunks. Receiving must keep draining so the
        # transport can process heartbeat control frames during queue wait.
        for start in range(6, 66, 5):
            await asyncio.wait_for(stream.put_tokens(list(range(start, start + 5))), timeout=0.1)
        await asyncio.wait_for(stream.finish(), timeout=0.1)
        chunks = [first] + [chunk async for chunk in inputs]
        tokens = [token for chunk in chunks for token in chunk.prompt["additional_information"]["text_token"]]
        assert tokens == list(range(1, 66)) + [999]
        offset = 0
        for chunk in chunks:
            info = chunk.prompt["additional_information"]
            if info["text_token"]:
                assert info["text_token_start"] == offset
                offset += len(info["text_token"])
    finally:
        await inputs.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("coalesce", [False, True])
async def test_input_stream_finish_with_full_queue_preserves_tokens_eos_and_tail(coalesce: bool) -> None:
    """Verify input stream finish with full queue preserves tokens EOS and tail.

    Args:
        coalesce: Whether queued input chunks may be combined.
    """
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0], "additional_information": {"use_cfg": True}},
        sampling_params=SamplingParams(max_tokens=32),
        text_eos_id=99,
        max_new_tokens=32,
        pace_timeout_s=0,
        queue_depth=2,
        coalesce_queued_tokens=coalesce,
    )
    await stream.put_tokens([10, 11])
    await stream.put_tokens([12, 13])

    # No consumer can free queue space until finish returns.
    await asyncio.wait_for(stream.finish(), timeout=0.2)
    await asyncio.wait_for(stream.finish(), timeout=0.2)
    chunks = [chunk async for chunk in stream.inputs()]
    tokens = [token for chunk in chunks for token in chunk.prompt["additional_information"]["text_token"]]
    assert tokens == [10, 11, 12, 13, 99]
    offset = 0
    for chunk in chunks:
        info = chunk.prompt["additional_information"]
        if info["text_token"]:
            assert info["text_token_start"] == offset
            offset += len(info["text_token"])
    assert chunks[-1].prompt["additional_information"]["text_token"] == []
    assert sum(chunk.sampling_params.max_tokens for chunk in chunks) == 32
    with pytest.raises(RuntimeError, match="after input.done"):
        await stream.put_tokens([14])


@pytest.mark.asyncio
async def test_input_stream_finish_with_full_queue_after_segment_timeout() -> None:
    """Verify input stream finish with full queue after segment timeout."""
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0]},
        sampling_params=SamplingParams(max_tokens=128),
        text_eos_id=99,
        max_new_tokens=128,
        pace_timeout_s=0.02,
    )
    await stream.put_tokens([1] * 5)
    inputs = stream.inputs()
    try:
        await anext(inputs)
        await stream.put_tokens([2] * 5)
        next_segment = asyncio.create_task(anext(inputs))
        # Let the consumer take the second chunk and wait for Stage 0.
        await asyncio.sleep(0)
        for _ in range(8):
            await stream.put_tokens([3] * 5)
        with pytest.raises(TimeoutError, match="stage-0 segment completion"):
            await next_segment
        # The consumer has exited; finish must not depend on it draining input.
        await asyncio.wait_for(stream.finish(), timeout=0.2)
        assert stream.finished
    finally:
        await inputs.aclose()


@pytest.mark.asyncio
async def test_input_stream_finish_wakes_consumer_waiting_on_empty_queue() -> None:
    """Verify input stream finish wakes consumer waiting on empty queue."""
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0]},
        sampling_params=SamplingParams(max_tokens=32),
        text_eos_id=99,
        max_new_tokens=32,
    )
    inputs = stream.inputs()
    next_input = asyncio.create_task(anext(inputs))
    await asyncio.sleep(0)
    try:
        await stream.finish()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(next_input, timeout=0.2)
    finally:
        next_input.cancel()
        await asyncio.gather(next_input, return_exceptions=True)
        await inputs.aclose()


@pytest.mark.asyncio
async def test_input_stream_rejects_pending_token_overflow_without_blocking_receiver() -> None:
    """Verify input stream rejects pending token overflow without blocking receiver."""
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0]},
        sampling_params=SamplingParams(max_tokens=2048),
        text_eos_id=999,
        max_new_tokens=2048,
        queue_depth=2,
    )
    await stream.put_tokens([1] * 256)
    await stream.put_tokens([2] * 256)
    with pytest.raises(ValueError, match="Pending streaming input"):
        await asyncio.wait_for(stream.put_tokens([3]), timeout=0.1)


@pytest.mark.asyncio
async def test_cfg_input_stream_reserves_one_bound_across_text_eos_and_tail() -> None:
    """Verify CFG input stream reserves one bound across text EOS and tail."""
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0] * 6, "additional_information": {"speaker_id": "eng", "use_cfg": True}},
        sampling_params=SamplingParams(max_tokens=20),
        text_eos_id=99,
        max_new_tokens=20,
        text_prefill_num=4,
        pace_timeout_s=0,
    )
    await stream.put_tokens([1, 2])  # Buffer until the known phoneme-BOS warmup fits.
    assert not stream._received_first_update
    await stream.put_tokens([3, 4, 5])
    await stream.put_tokens([6, 7])
    await stream.finish()
    chunks = [chunk async for chunk in stream.inputs()]
    assert chunks[0].prompt["additional_information"]["max_stream_tokens"] == 20
    assert chunks[0].prompt["additional_information"]["prefill_text_tokens"] == [1, 2, 3, 4]
    assert chunks[1].prompt["additional_information"] == {"text_token": [6, 7, 99], "text_token_start": 5}
    assert sum(chunk.sampling_params.max_tokens for chunk in chunks) == 20
    assert [chunk.sampling_params.max_tokens for chunk in chunks] == [2, 3, 15]


@pytest.mark.asyncio
async def test_cfg_input_stream_rejects_text_that_exhausts_the_history_bound() -> None:
    """Verify CFG input stream rejects text that exhausts the history bound."""
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0], "additional_information": {"speaker_id": "eng", "use_cfg": True}},
        sampling_params=SamplingParams(max_tokens=4),
        text_eos_id=99,
        max_new_tokens=4,
        pace_timeout_s=0,
    )
    await stream.put_tokens([1, 2])
    await stream.put_tokens([3])
    await stream.finish()
    with pytest.raises(ValueError, match="max_stream_tokens"):
        _ = [chunk async for chunk in stream.inputs()]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_cfg", [False, True])
async def test_input_stream_ends_right_after_the_acoustic_tail(use_cfg: bool) -> None:
    """Verify the final sentinel follows the acoustic tail without waiting for Stage 0 to finish it.

    Stage 0 then ends the stream on its last step. A sentinel that arrives after the tail has ended loses the last
    audio frames of a stream that stopped at its token limit.

    Args:
        use_cfg: Whether the stream requests CFG.
    """
    info = {"speaker_id": "eng", "use_cfg": True} if use_cfg else {"speaker_id": "eng"}
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0], "additional_information": info},
        sampling_params=SamplingParams(max_tokens=20),
        text_eos_id=99,
        max_new_tokens=20,
    )
    await stream.put_tokens([2, 3])
    await stream.finish()
    inputs = stream.inputs()
    boundary = SimpleNamespace(stage_id=0, outputs=[SimpleNamespace(token_ids=[0], finish_reason="length")])
    try:
        await anext(inputs)  # initial text
        stream.observe_output(boundary)
        await anext(inputs)  # text EOS
        stream.observe_output(boundary)
        tail = await anext(inputs)
        assert tail.prompt["additional_information"] == {"text_token": []}
        # Stage 0 reports nothing for the tail here: the iterator must end without it.
        assert await asyncio.wait_for(anext(inputs, None), timeout=1) is None
    finally:
        await inputs.aclose()


@pytest.mark.parametrize("codec_lags", [False, True])
def test_codec_stream_end_is_a_finished_output_with_its_audio_when_the_final_sentinel_came_first(
    codec_lags: bool,
) -> None:
    """Verify vLLM-Omni delivers the codec's last audio when the final sentinel reached the codec stage first.

    The input stream sends the sentinel right after the acoustic tail for this reason.

    Args:
        codec_lags: Whether the codec reports the end of the previous segment only after the sentinel arrived.
    """
    from vllm.v1.engine import FinishReason
    from vllm_omni.outputs.output_processor import MultimodalOutputProcessor

    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False, engine_core_output_type="audio")
    segment_end = _codec_output([], finish_reason=FinishReason.STOP, segment_finished=True)
    processor.add_request(_codec_input(resumable=True), None)  # first text
    outputs = []
    if not codec_lags:
        outputs += processor.process_outputs([segment_end]).request_outputs
    processor.add_request(_codec_input(resumable=True), None)  # acoustic tail
    processor.add_request(_codec_input(resumable=False), None)  # final sentinel
    if codec_lags:
        outputs += processor.process_outputs([segment_end]).request_outputs
    outputs += processor.process_outputs([_codec_output([0.0, 1.0, 2.0])]).request_outputs
    outputs += processor.process_outputs([_codec_output([3.0, 4.0], finish_reason=FinishReason.STOP)]).request_outputs

    audio = [getattr(output.outputs[0], "multimodal_output", None) for output in outputs]
    samples = torch.cat([payload["audio"].reshape(-1) for payload in audio if payload and "audio" in payload])
    torch.testing.assert_close(samples, torch.arange(5.0))
    assert [output.finished for output in outputs] == [False] * (len(outputs) - 1) + [True]
    assert audio[-1] is not None and audio[-1]["audio"].numel() == 2


@pytest.mark.asyncio
async def test_input_stream_builds_one_resumable_request_from_token_chunks():
    params = SamplingParams(
        temperature=0.0,
        max_tokens=2048,
        detokenize=False,
        ignore_eos=True,
        stop_token_ids=[1],
        output_kind=RequestOutputKind.DELTA,
    )
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0, 0], "additional_information": {"speaker_id": "eng"}},
        sampling_params=params,
        text_eos_id=99,
        max_new_tokens=20,
        pace_timeout_s=0.0,
    )

    await stream.put_tokens([10, 11, 12])
    await stream.put_tokens([13, 14])
    await stream.finish()
    chunks = [chunk async for chunk in stream.inputs()]

    assert chunks[0].prompt["prompt_token_ids"] == [0, 0]
    assert chunks[0].prompt["additional_information"] == {
        "speaker_id": "eng",
        "text_token": [10, 11, 12],
        "text_token_start": 0,
    }
    assert chunks[0].sampling_params.max_tokens == 3
    assert chunks[1].prompt["additional_information"] == {"text_token": [13, 14, 99], "text_token_start": 3}
    assert chunks[1].sampling_params.max_tokens == 3
    assert chunks[2].prompt["additional_information"] == {"text_token": []}
    assert chunks[2].sampling_params.max_tokens == 20


@pytest.mark.asyncio
async def test_input_stream_accumulates_tokens_until_first_prefill_is_complete():
    params = SamplingParams(max_tokens=32, output_kind=RequestOutputKind.DELTA)
    stream = EasyMagpieInputStream(
        prefill_prompt={
            "prompt_token_ids": [0] * 6,
            "additional_information": {"speaker_id": "eng", "text_prefill_num": 4},
        },
        sampling_params=params,
        text_eos_id=99,
        max_new_tokens=32,
        text_prefill_num=4,
        pace_timeout_s=0.0,
    )

    await stream.put_tokens([10, 11, 12])
    await stream.put_tokens([13, 14])
    await stream.finish()
    chunks = [chunk async for chunk in stream.inputs()]

    assert chunks[0].prompt["additional_information"] == {
        "speaker_id": "eng",
        "text_prefill_num": 4,
        "prefill_text_tokens": [10, 11, 12, 13],
        "text_token": [10, 11, 12, 13, 14],
        "text_token_start": 0,
    }
    assert chunks[0].sampling_params.max_tokens == 2


@pytest.mark.parametrize("max_new_tokens", [None, 7])
def test_http_sampling_override_does_not_mutate_stage_defaults(max_new_tokens):
    adapter = _build_adapter_cls()(SimpleNamespace(engine_client=None))
    defaults = [SamplingParams(max_tokens=64), SamplingParams(max_tokens=32)]

    params = adapter.apply_sampling_overrides(defaults, SimpleNamespace(max_new_tokens=max_new_tokens))

    assert params[1] is defaults[1]
    assert [item.max_tokens for item in defaults] == [64, 32]
    if max_new_tokens is None:
        assert params is defaults
    else:
        assert params is not defaults
        assert params[0] is not defaults[0]
        assert params[0].max_tokens == max_new_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize(("extra_params", "prompt_len"), [(None, 6), ({"context_text": "[EN] Station."}, 8)])
async def test_http_adapter_folds_four_text_positions_into_prefill(extra_params, prompt_len):
    adapter = _build_adapter_cls()(SimpleNamespace(engine_client=None))
    adapter._prompt_len = lambda _speaker_id: 2
    adapter._tokenize = lambda: lambda text: [1] if text == "[EN]" else [1, 2, 3]
    adapter._text_stream_metadata = lambda: (99, 4)
    adapter._model_tokenizer = lambda: SimpleNamespace(encode=lambda *_args, **_kwargs: [10, 11, 12, 13, 14])
    request = SimpleNamespace(
        input="hello",
        voice="eng",
        ref_audio=None,
        extra_params=extra_params,
    )

    prepared = await adapter.build(
        request,
        sampling_params_list=[],
        has_inline_ref_audio=False,
    )

    prompt = prepared.prompt
    info = prompt["additional_information"]
    assert len(prompt["prompt_token_ids"]) == prompt_len
    assert info["text_tokens"] == [10, 11, 12, 13, 14, 99]
    assert info["prefill_text_tokens"] == [10, 11, 12, 13]
    assert info["text_prefill_num"] == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["top_k", "topk"])
async def test_v2_http_adapter_rejects_non_default_top_k(key):
    adapter = _build_adapter_cls()(SimpleNamespace(engine_client=None))
    request = SimpleNamespace(input="hello", voice="eng", ref_audio=None, extra_params={key: 1})
    with pytest.raises(ValueError, match="Can't set top_k per request.*fixed at 80"):
        await adapter.build(request, sampling_params_list=[], has_inline_ref_audio=False)


@pytest.mark.asyncio
async def test_http_adapter_builds_zero_shot_prompt_from_reference_audio():
    import numpy as np

    waveform = np.array([0.25, -0.5], dtype=np.float32)

    class FakeServer:
        @staticmethod
        def _validate_ref_audio_format(ref_audio):
            return None

        @staticmethod
        async def _resolve_ref_audio_array(ref_audio):
            assert ref_audio == "data:audio/wav;base64,AAAA"
            return waveform, 16000, "reference-cache-key"

    adapter = _build_adapter_cls()(SimpleNamespace(engine_client=None, server=FakeServer()))
    adapter._arch = lambda: SimpleNamespace(
        num_task_embeddings=1,
        audio_input_token_id=7,
        codec_input_sample_rate=16000,
        ensure_reference_audio_available=lambda: None,
    )
    adapter._text_stream_metadata = lambda: (99, 3)
    adapter._model_tokenizer = lambda: SimpleNamespace(encode=lambda *_args, **_kwargs: [10, 11, 12, 13])
    adapter._tokenize = lambda: lambda _text: [20, 21]
    request = SimpleNamespace(
        input="hello",
        voice=None,
        ref_audio="data:audio/wav;base64,AAAA",
        extra_params={"context_text": "[EN]"},
    )

    assert adapter.validate(request) is None
    prepared = await adapter.build(request, sampling_params_list=[], has_inline_ref_audio=True)

    assert prepared.prompt == {
        "prompt_token_ids": [0, 7, 0, 0, 0, 0, 0],
        "multi_modal_data": {"audio": [(waveform, 16000)]},
        "additional_information": {
            "context_text": "[EN]",
            "text_tokens": [10, 11, 12, 13, 99],
            "prefill_text_tokens": [10, 11, 12],
            "text_prefill_num": 3,
            "temperature": 0.7,
            "top_k": 80,
        },
    }


@pytest.mark.parametrize(
    ("voice", "ref_audio", "error"),
    [
        ("eng", "data:audio/wav;base64,AAAA", "mutually exclusive"),
        (None, ["data:audio/wav;base64,AAAA"], "single reference"),
    ],
)
def test_http_adapter_rejects_ambiguous_or_multiple_reference_audio(voice, ref_audio, error):
    adapter = _build_adapter_cls()(
        SimpleNamespace(
            engine_client=None,
            server=SimpleNamespace(_validate_ref_audio_format=lambda _ref_audio: None),
        )
    )
    request = SimpleNamespace(input="hello", voice=voice, ref_audio=ref_audio, extra_params=None)

    assert error in adapter.validate(request)


def test_adapter_treats_null_text_eos_as_legacy_vocab_offset():
    adapter = _build_adapter_cls()(SimpleNamespace(engine_client=None))
    adapter._model_config_cache = {
        "acoustic_predictor_type": "acoustic_codes_predictor",
        "use_codec_latent_audio_embedding": True,
        "codec_num_levels_per_group": [8, 8, 4, 4],
        "codebook_size": 1024,
        "text_vocab_size": 100,
        "text_eos_id": None,
        "streaming_phonemes_delay": 3,
        "streaming_speech_delay": 5,
    }

    assert adapter._text_stream_metadata() == (98, 4)


@pytest.mark.asyncio
async def test_input_stream_preserves_one_token_chunks_with_absolute_offsets():
    params = SamplingParams(max_tokens=32, output_kind=RequestOutputKind.DELTA)
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0]},
        sampling_params=params,
        text_eos_id=99,
        max_new_tokens=32,
        pace_timeout_s=0.0,
        queue_depth=4,
        coalesce_queued_tokens=False,
    )
    await stream.put_tokens([10])
    await stream.put_tokens([11])
    await stream.put_tokens([12])
    await stream.finish()

    chunks = [chunk async for chunk in stream.inputs()]

    assert [chunk.prompt["additional_information"] for chunk in chunks] == [
        {"text_token": [10], "text_token_start": 0},
        {"text_token": [11], "text_token_start": 1},
        {"text_token": [12], "text_token_start": 2},
        {"text_token": [99], "text_token_start": 3},
        {"text_token": []},
    ]


@pytest.mark.asyncio
async def test_input_stream_counts_stage_zero_delta_tokens():
    params = SamplingParams(max_tokens=32, output_kind=RequestOutputKind.DELTA)
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0]},
        sampling_params=params,
        text_eos_id=99,
        max_new_tokens=32,
        pace_timeout_s=0.01,
    )

    stream.observe_output(SimpleNamespace(stage_id=0, outputs=[SimpleNamespace(token_ids=[1, 1, 1])]))

    assert stream.observed_output_frames == 3


@pytest.mark.asyncio
async def test_input_stream_times_out_before_replacing_segment_conditioning():
    params = SamplingParams(max_tokens=32, output_kind=RequestOutputKind.DELTA)
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0]},
        sampling_params=params,
        text_eos_id=99,
        max_new_tokens=32,
        pace_timeout_s=0.01,
    )
    await stream.put_tokens([10, 11])
    await stream.put_tokens([12])
    inputs = stream.inputs()

    first = await anext(inputs)
    assert first.sampling_params.max_tokens == 2

    stream.observe_output(SimpleNamespace(stage_id=0, outputs=[SimpleNamespace(token_ids=[1])]))
    with pytest.raises(TimeoutError, match="waiting for stage-0 segment completion"):
        await anext(inputs)


@pytest.mark.asyncio
async def test_input_stream_waits_for_segment_completion_after_all_frames():
    params = SamplingParams(max_tokens=32, output_kind=RequestOutputKind.DELTA)
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0]},
        sampling_params=params,
        text_eos_id=99,
        max_new_tokens=32,
        pace_timeout_s=1.0,
    )
    await stream.put_tokens([10, 11])
    await stream.put_tokens([12])
    inputs = stream.inputs()
    await anext(inputs)

    stream.observe_output(SimpleNamespace(stage_id=0, outputs=[SimpleNamespace(token_ids=[1, 1], finish_reason=None)]))
    next_input = asyncio.create_task(anext(inputs))
    await asyncio.sleep(0)
    assert not next_input.done()

    stream.observe_output(SimpleNamespace(stage_id=0, outputs=[SimpleNamespace(token_ids=[], finish_reason="length")]))
    assert (await next_input).prompt["additional_information"] == {"text_token": [12], "text_token_start": 2}


@pytest.mark.asyncio
async def test_input_stream_accepts_segment_completion_with_a_dropped_output_frame():
    params = SamplingParams(max_tokens=32, output_kind=RequestOutputKind.DELTA)
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0]},
        sampling_params=params,
        text_eos_id=99,
        max_new_tokens=32,
        pace_timeout_s=1.0,
    )
    await stream.put_tokens([10, 11])
    await stream.put_tokens([12])
    inputs = stream.inputs()
    await anext(inputs)

    # Async segment lookahead may discard one in-flight frame. The segment's
    # finish event is authoritative and must allow the next text chunk through.
    stream.observe_output(
        SimpleNamespace(stage_id=0, outputs=[SimpleNamespace(token_ids=[1], finish_reason="length")])
    )

    next_input = await anext(inputs)
    assert next_input.prompt["additional_information"] == {"text_token": [12], "text_token_start": 2}


@pytest.mark.asyncio
@pytest.mark.parametrize("waiting_on", ["segment_completion", "client_input"])
async def test_input_stream_close_ends_input_after_the_engine_ends_the_utterance(waiting_on: str) -> None:
    """Acoustic EOS can end Stage 0 before input.done; input must stop instead of waiting for completions.

    Args:
        waiting_on: What the pending input read waits for when the stream closes, a segment completion or
            more client input.
    """
    params = SamplingParams(max_tokens=32, output_kind=RequestOutputKind.DELTA)
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0]},
        sampling_params=params,
        text_eos_id=99,
        max_new_tokens=32,
        pace_timeout_s=30.0,
    )
    await stream.put_tokens([10, 11])
    if waiting_on == "segment_completion":
        await stream.put_tokens([12])
    inputs = stream.inputs()
    await anext(inputs)
    pending = asyncio.create_task(anext(inputs))
    await asyncio.sleep(0)
    assert not pending.done()

    stream.close()

    # Neither the queued text nor text EOS/tail segments reach the engine after its request ended.
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(pending, 1)
    await stream.put_tokens([13])
    await stream.finish()
    assert stream.finished


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["stop", "length"])
@pytest.mark.parametrize("input_done", [False, True])
async def test_input_stream_ends_after_acoustic_eos_in_a_text_segment(finish_reason: str, input_done: bool) -> None:
    """Acoustic EOS inside a text segment ends the utterance; no later segment may reach the engine.

    Stage 0 makes the request terminal at acoustic EOS. A text, EOS or tail update submitted after that is never
    answered by the engine, so pacing must stop at the EOS output instead of waiting for the request to close.

    Args:
        finish_reason: Stop status of the EOS output. vLLM reports a length stop when EOS is the segment's last frame.
        input_done: Whether the client sent input.done before Stage 0 reached EOS.
    """
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0], "additional_information": {"speaker_id": "eng", "use_cfg": True}},
        sampling_params=SamplingParams(max_tokens=32, stop_token_ids=[1], output_kind=RequestOutputKind.DELTA),
        text_eos_id=99,
        max_new_tokens=32,
        pace_timeout_s=30.0,
    )
    await stream.put_tokens([10, 11])
    await stream.put_tokens([12])
    if input_done:
        await stream.finish()
    inputs = stream.inputs()
    await anext(inputs)
    stream.observe_output(
        SimpleNamespace(stage_id=0, outputs=[SimpleNamespace(token_ids=[0, 1], finish_reason=finish_reason)])
    )

    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(anext(inputs), 1)
    assert stream.input_done is input_done


@pytest.mark.asyncio
async def test_input_stream_ends_when_the_eos_output_carries_no_frame() -> None:
    """The stop status may arrive in an output after the delta that carried the EOS frame."""
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0]},
        sampling_params=SamplingParams(max_tokens=32, stop_token_ids=[1], output_kind=RequestOutputKind.DELTA),
        text_eos_id=99,
        max_new_tokens=32,
        pace_timeout_s=30.0,
    )
    await stream.put_tokens([10, 11])
    await stream.put_tokens([12])
    inputs = stream.inputs()
    await anext(inputs)
    stream.observe_output(SimpleNamespace(stage_id=0, outputs=[SimpleNamespace(token_ids=[0, 1], finish_reason=None)]))
    stream.observe_output(SimpleNamespace(stage_id=0, outputs=[SimpleNamespace(token_ids=[], finish_reason="stop")]))

    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(anext(inputs), 1)


@pytest.mark.asyncio
async def test_input_stream_continues_after_a_segment_pause_without_acoustic_eos() -> None:
    """A segment limit without the stop token is a pause; the next text segment follows."""
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0]},
        sampling_params=SamplingParams(max_tokens=32, stop_token_ids=[1], output_kind=RequestOutputKind.DELTA),
        text_eos_id=99,
        max_new_tokens=32,
        pace_timeout_s=30.0,
    )
    await stream.put_tokens([10, 11])
    await stream.put_tokens([12])
    inputs = stream.inputs()
    await anext(inputs)
    stream.observe_output(
        SimpleNamespace(stage_id=0, outputs=[SimpleNamespace(token_ids=[0, 0], finish_reason="length")])
    )

    next_input = await asyncio.wait_for(anext(inputs), 1)
    assert next_input.prompt["additional_information"] == {"text_token": [12], "text_token_start": 2}
    assert not stream.input_done


def test_two_stage_pipeline_exposes_lm_progress_for_stream_pacing():
    from easymagpie_vllm_omni.pipeline import EASYMAGPIE_PIPELINE

    lm_stage = EASYMAGPIE_PIPELINE.stages[0]
    assert lm_stage.final_output is True
    assert lm_stage.final_output_type == "latent"
    assert lm_stage.scheduler_cls == "easymagpie_vllm_omni.scheduler.EasyMagpieARAsyncScheduler"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "error", "model"),
    [
        ({"type": "input.text", "text": "Hello"}, "First message must be session.config", None),
        ({"type": "session.config", "max_new_tokens": 0}, "Invalid session config", None),
        ({"type": "session.config", "model": "bad-model"}, "Unknown speech model", "bad-model"),
    ],
)
async def test_websocket_handshake_rejects_invalid_config_before_generation(message, error, model):
    websocket = SimpleNamespace(
        accept=AsyncMock(),
        receive_text=AsyncMock(return_value=json.dumps(message)),
        send_json=AsyncMock(),
    )
    check_model = AsyncMock(return_value="Unknown speech model")
    handler = EasyMagpieStreamingSpeechHandler(SimpleNamespace(_tts_model_type="easymagpie", _check_model=check_model))

    await handler.handle_session(websocket)

    websocket.accept.assert_awaited_once()
    websocket.send_json.assert_awaited_once()
    payload = websocket.send_json.await_args.args[0]
    assert payload["type"] == "error"
    assert error in payload["message"]
    if model is None:
        check_model.assert_not_awaited()
    else:
        check_model.assert_awaited_once()
        assert check_model.await_args.args[0].model == model


@pytest.mark.asyncio
async def test_handler_tokenizes_ipa_span_split_across_text_events():
    class FakeWebSocket:
        def __init__(self):
            self.received = iter(
                [
                    {"type": "session.config", "voice": "eng", "stream_audio": True, "response_format": "pcm"},
                    {"type": "input.text", "text": "x<bo"},
                    {"type": "input.text", "text": "p>a"},
                    {"type": "input.text", "text": "b<eo"},
                    {"type": "input.text", "text": "p>y"},
                    {"type": "input.done"},
                ]
            )
            self.json_messages = []
            self.audio_chunks = []
            self.accepted = False

        async def accept(self):
            self.accepted = True

        async def receive_text(self):
            return json.dumps(next(self.received))

        async def receive(self) -> dict[str, Any]:
            """Keep the connected client idle while the handler drains final audio."""
            # The connected client stays idle after input.done until audio drains.
            return await asyncio.Future()

        async def send_json(self, payload):
            self.json_messages.append(payload)

        async def send_bytes(self, payload):
            self.audio_chunks.append(payload)

    class FakeEngine:
        default_sampling_params_list = [
            SamplingParams(max_tokens=20, output_kind=RequestOutputKind.DELTA),
            SamplingParams(max_tokens=20, output_kind=RequestOutputKind.DELTA),
        ]

        def generate(self, *, prompt, **_kwargs):
            async def outputs():
                async for chunk in prompt:
                    count = chunk.sampling_params.max_tokens
                    yield SimpleNamespace(
                        stage_id=0,
                        outputs=[SimpleNamespace(token_ids=[1] * count, finish_reason="length")],
                    )

            return outputs()

        async def abort(self, _request_id):
            raise AssertionError("completed streams must not be aborted")

    class FakeAdapter:
        @staticmethod
        def build_streaming_spec(_request):
            class FakeBaseTokenizer:
                @staticmethod
                def encode(text, add_special_tokens=False):
                    return [10] * len(text)

            class FakePhonemeTokenizer:
                @staticmethod
                def get_vocab():
                    return {f"p{i}": i for i in range(5)}

                @staticmethod
                def encode(text):
                    return SimpleNamespace(ids=[ord(char) - ord("a") for char in text])

            tokenizer = EasyMagpieTextTokenizer(
                FakeBaseTokenizer(),
                text_vocab_size=28,
                phoneme_tokenizer=FakePhonemeTokenizer(),
                text_phoneme_token_offset=20,
                text_phoneme_vocab_size=8,
            )
            return SimpleNamespace(
                prefill_prompt={"prompt_token_ids": [0]},
                tokenizer=tokenizer,
                text_eos_id=9,
                sample_rate=22050,
            )

    class FakeSpeechService:
        _tts_model_type = "easymagpie"
        engine_client = FakeEngine()

        @staticmethod
        def _get_tts_adapter():
            return FakeAdapter()

        @staticmethod
        async def _generate_pcm_chunks(generator, _request_id):
            async for _output in generator:
                yield b"\x01\x02"

    websocket = FakeWebSocket()
    handler = EasyMagpieStreamingSpeechHandler(FakeSpeechService())
    await handler.handle_session(websocket)

    assert websocket.accepted
    assert websocket.audio_chunks
    assert websocket.json_messages[0]["type"] == "audio.start"
    assert websocket.json_messages[-2]["sentence_text"] == "x<bop>ab<eop>y"
    assert websocket.json_messages[-2]["text_tokens"] == 4
    assert websocket.json_messages[-2]["type"] == "audio.done"
    assert websocket.json_messages[-1] == {"type": "session.done", "total_sentences": 1}


def _codec_input(*, resumable: bool):
    """Build the request the codec stage receives for a text update, or for the final sentinel.

    Args:
        resumable: False for the final sentinel.

    Returns:
        The engine request.
    """
    from vllm.v1.engine import EngineCoreRequest

    return EngineCoreRequest(
        request_id="stream",
        prompt_token_ids=[0],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=8, output_kind=RequestOutputKind.DELTA, detokenize=False),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        resumable=resumable,
        external_req_id="stream",
    )


def _codec_output(samples: list[float], *, finish_reason: Any = None, segment_finished: bool = False):
    """Build a codec engine output.

    Args:
        samples: Audio samples of the output; empty for an output without audio.
        finish_reason: Finish reason of a segment end or of the stream end.
        segment_finished: Whether the finish ends a segment, not the stream.

    Returns:
        The engine output.
    """
    from vllm_omni.engine import OmniEngineCoreOutput

    output = OmniEngineCoreOutput(request_id="stream", new_token_ids=[], finish_reason=finish_reason)
    if samples:
        output.multimodal_output = {"model_outputs": torch.tensor(samples), "sr": torch.tensor(32000)}
    output.is_segment_finished = segment_finished
    return output
