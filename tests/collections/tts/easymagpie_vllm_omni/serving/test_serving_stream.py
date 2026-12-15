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
from unittest.mock import AsyncMock

import pytest
import torch
from easymagpie_vllm_omni.serving_adapter import _build_adapter_cls
from easymagpie_vllm_omni.serving_stream import EasyMagpieInputStream, EasyMagpieStreamingSpeechHandler
from easymagpie_vllm_omni.tokenizer import EasyMagpieTextTokenizer
from vllm.sampling_params import RequestOutputKind, SamplingParams


@pytest.mark.asyncio
async def test_timestamp_audio_lists_are_independent_deltas():
    from easymagpie_vllm_omni.serving_stream import _streaming_pcm_deltas

    async def outputs():
        for _ in range(3):
            yield SimpleNamespace(multimodal_output={'audio': [torch.ones(2560) * 0.1], 'sr': 32000})

    chunks = [chunk async for chunk in _streaming_pcm_deltas(outputs(), 32000)]
    assert len(chunks) == 3
    assert sum(map(len, chunks)) == 3 * 2560 * 2


def test_input_stream_default_pacing_tolerates_loaded_service_queueing():
    stream = EasyMagpieInputStream(
        prefill_prompt={"prompt_token_ids": [0]},
        sampling_params=SamplingParams(max_tokens=32),
        text_eos_id=99,
        max_new_tokens=32,
    )

    # Segment completions took 2-3 seconds with 32 concurrent service requests.
    # The watchdog must distinguish that normal queueing from a stalled engine.
    assert stream.pace_timeout_s >= 30.0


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
        "streaming_initial_prompt_len": 2,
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
        "streaming_initial_prompt_len": 6,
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
    adapter._arch = lambda: SimpleNamespace(acoustic_predictor_type="acoustic_codes_predictor")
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
        {"streaming_initial_prompt_len": 1, "text_token": [10], "text_token_start": 0},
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

        async def send_json(self, payload):
            self.json_messages.append(payload)

        async def send_bytes(self, payload):
            self.audio_chunks.append(payload)

    class FakeEngine:
        default_sampling_params_list = [
            SamplingParams(max_tokens=20, output_kind=RequestOutputKind.DELTA),
            SamplingParams(max_tokens=20, output_kind=RequestOutputKind.DELTA),
        ]

        emitted_audio_chunks = 0

        def generate(self, *, prompt, **_kwargs):
            assert all(
                actual is not default
                for actual, default in zip(_kwargs["sampling_params_list"], self.default_sampling_params_list)
            )

            async def outputs():
                async for chunk in prompt:
                    count = chunk.sampling_params.max_tokens
                    yield SimpleNamespace(
                        stage_id=0,
                        outputs=[SimpleNamespace(token_ids=[1] * count, finish_reason="length")],
                    )
                    self.emitted_audio_chunks += 1
                    yield SimpleNamespace(stage_id=1, multimodal_output={"audio": [torch.ones(8) * 0.1], "sr": 22050})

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
            pytest.fail("DELTA audio lists must not use the upstream cumulative-list serializer")
            yield b""

    websocket = FakeWebSocket()
    handler = EasyMagpieStreamingSpeechHandler(FakeSpeechService())
    await handler.handle_session(websocket)

    assert websocket.accepted
    assert websocket.audio_chunks
    assert len(websocket.audio_chunks) == FakeSpeechService.engine_client.emitted_audio_chunks
    assert websocket.json_messages[0]["type"] == "audio.start"
    assert websocket.json_messages[-2]["sentence_text"] == "x<bop>ab<eop>y"
    assert websocket.json_messages[-2]["text_tokens"] == 4
    assert websocket.json_messages[-2]["type"] == "audio.done"
    assert websocket.json_messages[-1] == {"type": "session.done", "total_sentences": 1}


@pytest.mark.asyncio
async def test_streaming_audio_lists_are_independent_deltas():
    from easymagpie_vllm_omni.serving_stream import _streaming_pcm_deltas

    async def outputs():
        yield SimpleNamespace(stage_id=0, outputs=[])
        for _ in range(3):
            yield SimpleNamespace(multimodal_output={"audio": [torch.ones(2560) * 0.1], "sr": 32000})

    chunks = [chunk async for chunk in _streaming_pcm_deltas(outputs(), 32000)]
    assert len(chunks) == 3
    assert sum(map(len, chunks)) == 3 * 2560 * 2


@pytest.mark.asyncio
async def test_streaming_audio_rejects_a_sample_rate_change():
    from easymagpie_vllm_omni.serving_stream import _streaming_pcm_deltas

    async def outputs():
        yield SimpleNamespace(multimodal_output={"audio": [torch.ones(16)], "sr": 22050})

    with pytest.raises(ValueError, match="session sample rate"):
        _ = [chunk async for chunk in _streaming_pcm_deltas(outputs(), 32000)]


@pytest.mark.asyncio
@pytest.mark.parametrize("token_count", [1, 2, 3])
async def test_input_stream_finalizes_short_prefill_without_losing_text(token_count):
    prompt = {
        "prompt_token_ids": [0] * 6,
        "additional_information": {"speaker_id": "eng", "text_prefill_num": 4},
    }
    stream = EasyMagpieInputStream(
        prefill_prompt=prompt,
        sampling_params=SamplingParams(max_tokens=32, output_kind=RequestOutputKind.DELTA),
        text_eos_id=99,
        max_new_tokens=32,
        text_prefill_num=4,
        pace_timeout_s=0.0,
    )
    tokens = list(range(10, 10 + token_count))
    await stream.put_tokens(tokens)
    await stream.finish()
    chunks = [chunk async for chunk in stream.inputs()]

    assert len(chunks) == 2
    first = chunks[0].prompt
    assert first["prompt_token_ids"] == [0] * 6
    assert first["additional_information"] == {
        "speaker_id": "eng",
        "text_prefill_num": 4,
        "streaming_initial_prompt_len": 6,
        "text_token": tokens + [99],
        "text_token_start": 0,
        "prefill_text_tokens": tokens + [99],
    }
    assert chunks[0].sampling_params.max_tokens == 1
    assert chunks[1].prompt["additional_information"] == {"text_token": []}
    assert prompt["additional_information"] == {"speaker_id": "eng", "text_prefill_num": 4}
    assert tokens == list(range(10, 10 + token_count))


@pytest.mark.asyncio
async def test_handler_flushes_pending_text_before_raw_tokens():
    class BufferedEncoder:
        clean = True

        def __init__(self):
            self.pending = []

        def push(self, text):
            assert text == "hello"
            self.pending = [10, 11]
            return []

        def finish(self):
            result, self.pending = self.pending, []
            return result

    class WebSocket:
        def __init__(self):
            self.received = iter(
                [
                    {"type": "session.config", "voice": "eng", "stream_audio": True, "response_format": "pcm"},
                    {"type": "input.text", "text": "hello"},
                    {"type": "input.tokens", "tokens": [12, 13]},
                    {"type": "input.done"},
                ]
            )
            self.messages = []

        async def accept(self):
            pass

        async def receive_text(self):
            return json.dumps(next(self.received))

        async def send_json(self, value):
            self.messages.append(value)

        async def send_bytes(self, value):
            assert value

    class Engine:
        default_sampling_params_list = [SamplingParams(max_tokens=20), SamplingParams(max_tokens=20)]

        def __init__(self):
            self.text_ids = []

        def generate(self, *, prompt, **kwargs):
            async def output():
                async for chunk in prompt:
                    self.text_ids.extend(chunk.prompt["additional_information"].get("text_token", []))
                    yield SimpleNamespace(
                        stage_id=0,
                        outputs=[
                            SimpleNamespace(token_ids=[1] * chunk.sampling_params.max_tokens, finish_reason="length")
                        ],
                    )
                    yield SimpleNamespace(stage_id=1, multimodal_output={"audio": [torch.ones(8) * 0.1], "sr": 22050})

            return output()

        async def abort(self, request_id):
            pytest.fail("A completed stream must not be aborted")

    engine = Engine()
    spec = SimpleNamespace(
        prefill_prompt={"prompt_token_ids": [0]},
        tokenizer=SimpleNamespace(incremental_encoder=BufferedEncoder, text_vocab_size=100),
        text_eos_id=99,
        sample_rate=22050,
    )
    adapter = SimpleNamespace(build_streaming_spec=lambda request: spec)
    service = SimpleNamespace(_tts_model_type="easymagpie", engine_client=engine, _get_tts_adapter=lambda: adapter)
    websocket = WebSocket()
    await EasyMagpieStreamingSpeechHandler(service).handle_session(websocket)

    assert engine.text_ids == [10, 11, 12, 13, 99]
    assert websocket.messages[-1]["type"] == "session.done"
