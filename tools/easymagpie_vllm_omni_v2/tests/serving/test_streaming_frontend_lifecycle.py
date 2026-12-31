# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ASGI WebSocket/frontend lifetimes with a recording engine, without a model."""
from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from collections.abc import AsyncGenerator
from contextlib import aclosing
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from easymagpie_vllm_omni.serving_stream import EasyMagpieStreamingSpeechHandler
from starlette.websockets import WebSocket
from vllm import SamplingParams
from vllm.sampling_params import RequestOutputKind

if TYPE_CHECKING:
    from vllm.engine.protocol import StreamingInput


_ACOUSTIC_EOS = 9
# Samples of one 80 ms codec frame at 32 kHz.
_FRAME_SAMPLES = 2560


@pytest.mark.asyncio
@pytest.mark.parametrize(("capacity", "accepted"), [(31, False), (32, True), (None, True)])
async def test_stream_bound_past_the_stage_capacity_is_rejected_before_the_engine(
    capacity: int | None, accepted: bool
) -> None:
    """Verify a session whose bound cannot fit Stage 0 gets an error and never reaches the engine.

    Args:
        capacity: Longest bound the adapter reports for the stream, or None when it is unknown.
        accepted: Whether the 32-token session is expected to start.
    """
    engine = _RecordingEngine()
    session = _Session(engine)
    session.spec.stream_capacity = capacity
    await session.configure()
    await session.message({"type": "input.tokens", "tokens": [2, 3, 4]})
    await session.message({"type": "input.done"})
    await session.handler.handle_session(session.websocket)

    errors = [event["message"] for event in session.json_messages if event.get("type") == "error"]
    assert bool(engine.segments) is accepted
    if accepted:
        assert not errors
    else:
        assert len(errors) == 1 and "max_new_tokens" in errors[0] and "31" in errors[0]


@pytest.mark.asyncio
async def test_invalid_session_settings_are_refused_without_a_logged_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify settings the adapter rejects reach the client as an error and are not logged as a server failure.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
    """
    import easymagpie_vllm_omni.serving_stream as serving_stream

    logged = []
    monkeypatch.setattr(serving_stream.logger, "exception", lambda *args, **kwargs: logged.append(args))
    engine = _RecordingEngine()
    session = _Session(engine)

    def refuse(request: Any) -> None:
        """Reject the session settings as the adapter does for an unsupported option.

        Args:
            request: Speech request built from the session configuration.

        Raises:
            ValueError: Always.
        """
        raise ValueError("Can't set top_k per request")

    session.handler._speech_service._get_tts_adapter().build_streaming_spec = refuse
    await session.configure()
    await session.handler.handle_session(session.websocket)

    errors = [event["message"] for event in session.json_messages if event.get("type") == "error"]
    assert errors == ["Can't set top_k per request"]
    assert not logged and not engine.segments and not engine.aborted


@pytest.mark.asyncio
async def test_engine_failure_is_reported_while_websocket_input_is_idle() -> None:
    """Verify an engine failure is reported and cleaned up without waiting for further client input."""
    engine = _RecordingEngine(fail=True)
    session = _Session(engine)
    task = asyncio.create_task(session.handler.handle_session(session.websocket))
    try:
        await session.configure()
        await session.message({"type": "input.tokens", "tokens": [2, 3, 4]})
        await asyncio.wait_for(engine.started.wait(), 1)
        # The client need not send another input message to learn of failure.
        await asyncio.wait_for(asyncio.shield(task), 0.2)
        assert any(event.get("type") == "error" for event in session.json_messages)
        assert engine.aborted and not engine.active
        assert all(task.done() for task in engine.producers)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [1, 2, 8, 32])
async def test_concurrent_asgi_sessions_preserve_text_eos_tail_and_terminal_order(count: int) -> None:
    """Verify concurrent sessions each submit their full text with the EOS tail and end in terminal order.

    Args:
        count: Number of concurrent WebSocket sessions sharing one engine.
    """
    engine = _RecordingEngine()
    sessions = [_Session(engine) for _ in range(count)]

    async def run(session: _Session) -> None:
        """Drive one session through configuration, text input, and completion, then check its events.

        Args:
            session: Session to drive.
        """
        await session.configure()
        await session.message({"type": "input.tokens", "tokens": [2, 3, 4]})
        await session.message({"type": "input.tokens", "tokens": [5, 6]})
        await session.message({"type": "input.done"})
        await session.handler.handle_session(session.websocket)
        assert session.audio
        types = [event["type"] for event in session.json_messages]
        assert types == ["audio.start", "audio.done", "session.done"]
        assert session.json_messages[-2]["total_bytes"] == sum(map(len, session.audio))
        assert session.json_messages[-2]["talker_frames"] == 32

    await asyncio.wait_for(asyncio.gather(*(run(session) for session in sessions)), 3)
    assert len(engine.segments) == count and not engine.active and not engine.aborted
    assert all(task.done() for task in engine.producers)
    for segments in engine.segments.values():
        text = [token for segment in segments for token in segment.prompt["additional_information"]["text_token"]]
        assert text == [2, 3, 4, 5, 6, 9]
        assert sum(segment.sampling_params.max_tokens for segment in segments) == 32
        assert segments[-1].prompt["additional_information"]["text_token"] == []
        assert segments[0].prompt["additional_information"]["max_stream_tokens"] == 32


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["disconnect", "timeout", "cancel", "slow_output_disconnect"])
async def test_asgi_interruption_joins_audio_and_input_producer(action: str) -> None:
    """Verify disconnect, idle timeout, or cancellation aborts the request once and joins all producers.

    Args:
        action: Interruption applied to the running session.
    """
    engine = _RecordingEngine()
    session = _Session(engine)
    if action == "slow_output_disconnect":
        session.audio_release.clear()
    else:
        engine.output_release.clear()
    if action == "timeout":
        session.handler._idle_timeout = 0.05
    task = asyncio.create_task(session.handler.handle_session(session.websocket))
    try:
        await session.configure()
        await session.message({"type": "input.tokens", "tokens": [2, 3, 4]})
        await asyncio.wait_for(engine.started.wait(), 1)
        if action == "slow_output_disconnect":
            await asyncio.wait_for(session.audio_started.wait(), 1)
        if action in ("disconnect", "slow_output_disconnect"):
            session.incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})
        elif action == "cancel":
            task.cancel()
        result = await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 1)
        if action != "cancel":
            assert result == [None]
        assert len(engine.aborted) == 1
        assert not engine.active
        assert all(task.done() for task in engine.producers)
        assert not any(event["type"] == "session.done" for event in session.json_messages)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("after_audio", [False, True])
async def test_disconnect_after_input_done_joins_pending_audio_and_input_producer(after_audio: bool) -> None:
    """Verify a disconnect after ``input.done`` aborts the request once and joins pending audio and input.

    Args:
        after_audio: Whether the disconnect happens while an audio send is blocked rather than engine output.
    """
    engine = _RecordingEngine()
    session = _Session(engine)
    if after_audio:
        session.audio_release.clear()
    else:
        engine.output_release.clear()
    task = asyncio.create_task(session.handler.handle_session(session.websocket))
    try:
        await session.configure()
        await session.message({"type": "input.tokens", "tokens": [2, 3, 4]})
        await session.message({"type": "input.done"})
        await asyncio.wait_for(engine.started.wait(), 1)
        if after_audio:
            await asyncio.wait_for(session.audio_started.wait(), 1)
        session.incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})
        # Shield leaves cancellation/cleanup to finally if the regression hangs.
        await asyncio.wait_for(asyncio.shield(task), 0.2)
        assert len(engine.aborted) == 1
        assert not engine.active
        assert all(task.done() for task in engine.producers)
        assert not any(event["type"] == "session.done" for event in session.json_messages)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_engine_ending_the_utterance_before_input_done_stops_input_and_completes_session() -> None:
    """Acoustic EOS ends the utterance; later text is ignored and the session still completes normally."""
    engine = _RecordingEngine(end_after_segments=1)
    session = _Session(engine)
    task = asyncio.create_task(session.handler.handle_session(session.websocket))
    try:
        await session.configure()
        await session.message({"type": "input.tokens", "tokens": [2, 3, 4]})
        await asyncio.wait_for(engine.ended.wait(), 1)
        # AsyncOmni does not cancel the input task after normal completion: input must end by itself.
        await asyncio.wait_for(asyncio.gather(*engine.producers), 1)
        await session.message({"type": "input.tokens", "tokens": [5, 6]})
        await session.message({"type": "input.done"})
        await asyncio.wait_for(asyncio.shield(task), 1)
        assert [event["type"] for event in session.json_messages] == ["audio.start", "audio.done", "session.done"]
        assert session.audio
        (segments,) = engine.segments.values()
        assert len(segments) == 1
        assert not engine.aborted and not engine.active
    finally:
        task.cancel()
        for producer in engine.producers:
            producer.cancel()
        await asyncio.gather(task, *engine.producers, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["disconnect", "cancel"])
async def test_disconnect_during_pcm_cleanup_joins_iterator_before_aborting_engine(action: str) -> None:
    """Verify an interruption during PCM iterator cleanup waits for that cleanup before aborting the engine.

    Args:
        action: Interruption applied while the PCM iterator is closing, ``"disconnect"`` or ``"cancel"``.
    """
    engine = _RecordingEngine()
    session = _Session(engine)
    cleanup_started = asyncio.Event()
    cleanup_release = asyncio.Event()
    cleanup_finished = asyncio.Event()
    original_pcm = session.handler._speech_service._generate_pcm_chunks

    async def pcm(
        generator: AsyncGenerator[SimpleNamespace, None],
        request_id: str,
    ) -> AsyncGenerator[bytes, None]:
        """Forward PCM chunks and block in cleanup until the test releases it.

        Args:
            generator: Engine output stream.
            request_id: Request identifier forwarded to the original PCM generator.

        Yields:
            PCM chunks from the original generator.
        """
        async with aclosing(original_pcm(generator, request_id)) as chunks:
            try:
                async for chunk in chunks:
                    yield chunk
            finally:
                cleanup_started.set()
                await cleanup_release.wait()
                cleanup_finished.set()

    async def send(event: dict[str, Any]) -> None:
        """Fail binary audio sends and forward other ASGI messages to the session.

        Args:
            event: Outgoing ASGI WebSocket message.

        Raises:
            OSError: If the message carries audio bytes.
        """
        if event.get("bytes") is not None:
            raise OSError("controlled connection loss during audio send")
        await session.send(event)

    session.handler._speech_service._generate_pcm_chunks = pcm
    session.websocket._send = send
    task = asyncio.create_task(session.handler.handle_session(session.websocket))
    try:
        await session.configure()
        await session.message({"type": "input.tokens", "tokens": [2, 3, 4]})
        await session.message({"type": "input.done"})
        await asyncio.wait_for(cleanup_started.wait(), 1)
        if action == "disconnect":
            session.incoming.put_nowait({"type": "websocket.disconnect", "code": 1006})
        else:
            task.cancel()
        # Interruption occurs while the failed send is closing its iterator.
        await asyncio.sleep(0.02)
        assert not task.done()
        assert not engine.aborted
        cleanup_release.set()
        if action == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(task), 1)
        else:
            await asyncio.wait_for(asyncio.shield(task), 1)
        assert cleanup_finished.is_set()
        assert not engine.active
        assert all(producer.done() for producer in engine.producers)
        assert len(engine.aborted) == 1
    finally:
        cleanup_release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("last_frame", "stream_end", "completes"),
    [
        (_ACOUSTIC_EOS, "final_output", True),
        (_ACOUSTIC_EOS, "empty_24khz", True),
        (5, "final_output", True),
        (5, "empty_24khz", False),
    ],
)
async def test_stream_end_without_audio_completes_after_acoustic_eos_and_fails_otherwise(
    last_frame: int,
    stream_end: str,
    completes: bool,
) -> None:
    """Complete a stream that vLLM-Omni ends with an empty 24 kHz output only after acoustic EOS.

    After acoustic EOS the codec's audio is whole; after any other last frame it can be missing, so the rate change
    stays an error. A codec's own final output completes the stream either way.

    Args:
        last_frame: Stage 0's last frame before the stream ends.
        stream_end: ``final_output``: the codec's own final output, without audio; ``empty_24khz``: vLLM-Omni's
            empty output at 24 kHz, sent when the codec's last audio came before the final input sentinel.
        completes: Whether the session must complete instead of reporting the sample-rate change.
    """
    engine = _StreamEndEngine(last_frame, stream_end)
    session = _Session(engine)
    session.handler._speech_service._generate_pcm_chunks = _omni_speech_service()._generate_pcm_chunks
    task = asyncio.create_task(session.handler.handle_session(session.websocket))
    try:
        await session.configure()
        await session.message({"type": "input.tokens", "tokens": [2, 3, 4]})
        await session.message({"type": "input.done"})
        await asyncio.wait_for(asyncio.shield(task), 2)
        messages = session.json_messages
        if completes:
            assert [event["type"] for event in messages] == ["audio.start", "audio.done", "session.done"]
            assert len(b"".join(session.audio)) == 2 * _FRAME_SAMPLES
            assert not engine.aborted
        else:
            assert [event["type"] for event in messages] == ["audio.start", "error"]
            assert "Audio sample rate changed during streaming: 32000 Hz to 24000 Hz" in messages[-1]["message"]
            assert engine.aborted
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


class _RecordingEngine:
    """Engine double that records streamed input segments and emits synthetic stage outputs."""

    default_sampling_params_list = [
        SamplingParams(max_tokens=32, output_kind=RequestOutputKind.DELTA),
        SamplingParams(max_tokens=32, output_kind=RequestOutputKind.DELTA),
    ]

    def __init__(
        self,
        *,
        fail: bool = False,
        end_after_segments: int | None = None,
    ) -> None:
        """Initialize the recording state.

        Args:
            fail: Whether ``generate`` fails after receiving its first segment.
            end_after_segments: Number of input segments after which the utterance ends, or None to never end
                it early.
        """
        self.fail = fail
        # Simulates Stage 0 ending the utterance at acoustic EOS after this many input segments.
        self.end_after_segments = end_after_segments
        self.ended = asyncio.Event()
        self.started = asyncio.Event()
        self.active = set()
        self.aborted = []
        self.segments = defaultdict(list)
        self.producers = []
        self.output_release = asyncio.Event()
        self.output_release.set()

    async def abort(self, request_id: str) -> None:
        """Record an aborted request.

        Args:
            request_id: Identifier of the aborted request.
        """
        self.aborted.append(request_id)

    async def generate(
        self,
        *,
        prompt: AsyncGenerator[StreamingInput, None],
        request_id: str,
        **kwargs: Any,
    ) -> AsyncGenerator[SimpleNamespace, None]:
        """Consume streamed input segments and emit one stage-0 and one stage-1 output per segment.

        Args:
            prompt: Streaming input segments for the request.
            request_id: Identifier of the request.
            **kwargs: Remaining ``generate`` arguments; ``output_modalities`` must be ``["audio"]``.

        Yields:
            A stage-0 output with the segment's token budget, then a stage-1 output with PCM bytes.

        Raises:
            RuntimeError: If the engine is configured to fail.
            Exception: Any error raised while consuming the input segments.
        """
        assert kwargs["output_modalities"] == ["audio"]
        self.active.add(request_id)
        queue = asyncio.Queue()
        done = object()

        async def produce() -> None:
            """Record input segments and forward them, an error, and a completion marker to the queue."""
            try:
                async with aclosing(prompt):
                    async for segment in prompt:
                        self.segments[request_id].append(segment)
                        queue.put_nowait(segment)
            except Exception as error:
                queue.put_nowait(error)
            finally:
                queue.put_nowait(done)

        producer = asyncio.create_task(produce())
        self.producers.append(producer)
        utterance_ended = False
        try:
            while True:
                segment = await queue.get()
                if segment is done:
                    break
                if isinstance(segment, Exception):
                    raise segment
                self.started.set()
                if self.fail:
                    raise RuntimeError("controlled CPU engine failure")
                await self.output_release.wait()
                utterance_ended = len(self.segments[request_id]) == self.end_after_segments
                yield SimpleNamespace(
                    stage_id=0,
                    outputs=[
                        SimpleNamespace(
                            token_ids=[0] * segment.sampling_params.max_tokens,
                            finish_reason="stop" if utterance_ended else "length",
                        )
                    ],
                )
                yield SimpleNamespace(stage_id=1, pcm=b"\x01\x00\x02\x00")
                await asyncio.sleep(0)
                if utterance_ended:
                    break
        finally:
            if not utterance_ended:
                # A normally completed AsyncOmni request leaves its input task running.
                producer.cancel()
                await asyncio.gather(producer, return_exceptions=True)
            self.active.discard(request_id)
            self.ended.set()


class _Session:
    """In-memory ASGI WebSocket session wired to a streaming handler and an engine double."""

    def __init__(self, engine: _RecordingEngine) -> None:
        """Build the WebSocket, synthetic streaming spec, and speech service around the engine.

        Args:
            engine: Engine double serving the session.
        """
        self.incoming = asyncio.Queue()
        self.incoming.put_nowait({"type": "websocket.connect"})
        self.json_messages = []
        self.audio = []
        self.audio_release = asyncio.Event()
        self.audio_release.set()
        self.audio_started = asyncio.Event()
        self.websocket = WebSocket({"type": "websocket", "path": "/speech"}, self.incoming.get, self.send)
        encoder = SimpleNamespace(clean=True, finish=lambda: [], push=lambda text: [2] * len(text))
        spec = SimpleNamespace(
            prefill_prompt={"prompt_token_ids": [0], "additional_information": {"use_cfg": True}},
            tokenizer=SimpleNamespace(text_vocab_size=128, incremental_encoder=lambda: encoder),
            text_eos_id=9,
            text_prefill_num=2,
            sample_rate=32000,
        )
        self.spec = spec
        adapter = SimpleNamespace(build_streaming_spec=lambda request: spec)

        async def pcm(
            generator: AsyncGenerator[SimpleNamespace, None],
            request_id: str,
        ) -> AsyncGenerator[bytes, None]:
            """Yield the PCM bytes of stage-1 outputs.

            Args:
                generator: Engine output stream.
                request_id: Unused request identifier.

            Yields:
                PCM bytes of each stage-1 output.
            """
            async with aclosing(generator):
                async for output in generator:
                    if output.stage_id == 1:
                        yield output.pcm

        service = SimpleNamespace(
            _tts_model_type="easymagpie",
            engine_client=engine,
            _get_tts_adapter=lambda: adapter,
            _generate_pcm_chunks=pcm,
        )
        self.handler = EasyMagpieStreamingSpeechHandler(service)

    async def send(self, event: dict[str, Any]) -> None:
        """Record outgoing JSON messages and audio, waiting for audio release before storing bytes.

        Args:
            event: Outgoing ASGI WebSocket message.
        """
        if event["type"] == "websocket.send":
            if "text" in event:
                self.json_messages.append(json.loads(event["text"]))
            elif "bytes" in event:
                self.audio_started.set()
                await self.audio_release.wait()
                self.audio.append(event["bytes"])

    async def message(self, value: dict[str, Any]) -> None:
        """Queue a client text message.

        Args:
            value: JSON-serializable message payload.
        """
        self.incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(value)})

    async def configure(self) -> None:
        """Queue a streaming PCM session configuration with a 32-token limit."""
        await self.message(
            {
                "type": "session.config",
                "voice": "eng",
                "stream_audio": True,
                "response_format": "pcm",
                "max_new_tokens": 32,
            }
        )


class _StreamEndEngine:
    """Engine double whose Stage-1 outputs come from vLLM-Omni's own output processor, as on a live server."""

    def __init__(self, last_frame: int, stream_end: str) -> None:
        """Initialize the engine double.

        Args:
            last_frame: Stage 0's last frame before the stream ends.
            stream_end: ``final_output`` or ``empty_24khz``, as in the test using this double.
        """
        self.last_frame = last_frame
        self.stream_end = stream_end
        self.default_sampling_params_list = [
            SamplingParams(max_tokens=32, stop_token_ids=[_ACOUSTIC_EOS], output_kind=RequestOutputKind.DELTA),
            SamplingParams(max_tokens=32, output_kind=RequestOutputKind.DELTA),
        ]
        self.aborted = []

    async def abort(self, request_id: str) -> None:
        """Record an aborted request.

        Args:
            request_id: Identifier of the aborted request.
        """
        self.aborted.append(request_id)

    async def generate(
        self,
        *,
        prompt: AsyncGenerator[StreamingInput, None],
        request_id: str,
        **kwargs: Any,
    ) -> AsyncGenerator[Any, None]:
        """Read the first input segment, then emit Stage 0's frames, one frame of codec audio and the stream end.

        Args:
            prompt: Streaming input segments for the request.
            request_id: Identifier of the request.
            **kwargs: Remaining ``generate`` arguments.

        Yields:
            A Stage-0 output, then the Stage-1 outputs of the configured stream end.
        """
        import torch
        from vllm.v1.engine import EngineCoreRequest, FinishReason
        from vllm_omni.engine import OmniEngineCoreOutput
        from vllm_omni.engine.orchestrator import _build_terminal_empty_output
        from vllm_omni.outputs import OmniRequestOutput
        from vllm_omni.outputs.output_processor import MultimodalOutputProcessor

        def update(resumable: bool) -> EngineCoreRequest:
            params = SamplingParams(max_tokens=8, output_kind=RequestOutputKind.DELTA, detokenize=False)
            return EngineCoreRequest(
                request_id=request_id,
                prompt_token_ids=[0],
                mm_features=None,
                sampling_params=params,
                pooling_params=None,
                arrival_time=0.0,
                lora_request=None,
                cache_salt=None,
                data_parallel_rank=None,
                resumable=resumable,
                external_req_id=request_id,
            )

        def codec(samples: int, finish: FinishReason | None) -> OmniEngineCoreOutput:
            output = OmniEngineCoreOutput(request_id=request_id, new_token_ids=[], finish_reason=finish)
            output.multimodal_output = {"model_outputs": torch.full((samples,), 0.5), "sr": torch.tensor(32000)}
            output.is_segment_finished = False
            return output

        async with aclosing(prompt):
            await anext(prompt)
        yield SimpleNamespace(
            stage_id=0, outputs=[SimpleNamespace(token_ids=[1, 1, self.last_frame], finish_reason="stop")]
        )
        processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False, engine_core_output_type="audio")
        processor.add_request(update(resumable=True), None)
        if self.stream_end == "final_output":
            # The final input sentinel arrives first: the codec's last output finishes the stream.
            processor.add_request(update(resumable=False), None)
            codec_outputs = [codec(_FRAME_SAMPLES, None), codec(0, FinishReason.STOP)]
        else:
            codec_outputs = [codec(_FRAME_SAMPLES, None)]
        for codec_output in codec_outputs:
            for output in processor.process_outputs([codec_output]).request_outputs:
                yield OmniRequestOutput.from_stage_output(
                    output, request_id=request_id, stage_id=1, finished=output.finished
                )
        if self.stream_end == "empty_24khz":
            end = _build_terminal_empty_output(request_id, final_output_type="audio")
            yield OmniRequestOutput.from_stage_output(end, request_id=request_id, stage_id=1, finished=True)


def _omni_speech_service() -> Any:
    """Return vLLM-Omni's speech service with only the state its PCM streaming reads."""
    from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech

    service = object.__new__(OmniOpenAIServingSpeech)
    service._tts_model_type = "easymagpie"
    service._get_tts_adapter = lambda: None
    return service
