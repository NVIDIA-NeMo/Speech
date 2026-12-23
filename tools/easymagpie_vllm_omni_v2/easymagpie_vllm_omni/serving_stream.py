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
"""Incremental text-input WebSocket serving for EasyMagpieTTS."""
from __future__ import annotations

import asyncio
import copy
import json
from contextlib import aclosing
from typing import Any, cast

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError
from vllm.engine.protocol import StreamingInput
from vllm.logger import init_logger
from vllm.utils import random_uuid
from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest, StreamingSpeechSessionConfig
from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech
from vllm_omni.entrypoints.openai.serving_speech_stream import OmniStreamingSpeechHandler
from vllm_omni.entrypoints.utils import coerce_param_message_types

logger = init_logger(__name__)

_MODEL_TYPE = "easymagpie"
# Segment completion includes time spent queued behind other requests: the limit
# must exceed queue waits under full load while still bounding a stalled engine request.
_DEFAULT_PACE_TIMEOUT_S = 67.0
_MAX_TOKEN_CHUNK_SIZE = 256
_MAX_INPUT_MESSAGE_SIZE = 128 * 1024
_QUEUE_DEPTH = 8
_DONE = object()


def _sampling_params_with_max_tokens(params: Any, max_tokens: int) -> Any:
    cloned = copy.deepcopy(params)
    cloned.max_tokens = max(1, int(max_tokens))
    return cloned


class EasyMagpieInputStream:
    """Turn queued text-token chunks into one resumable engine input stream."""

    def __init__(
        self,
        *,
        prefill_prompt: dict[str, Any],
        sampling_params: Any,
        text_eos_id: int,
        max_new_tokens: int,
        pace_timeout_s: float = _DEFAULT_PACE_TIMEOUT_S,
        text_prefill_num: int = 0,
        queue_depth: int = _QUEUE_DEPTH,
        coalesce_queued_tokens: bool = True,
    ) -> None:
        self.prefill_prompt = prefill_prompt
        self.sampling_params = sampling_params
        self.text_eos_id = int(text_eos_id)
        self.max_new_tokens = max(1, int(max_new_tokens))
        self.text_prefill_num = max(0, int(text_prefill_num))
        self.pace_timeout_s = max(0.0, float(pace_timeout_s))
        self.coalesce_queued_tokens = coalesce_queued_tokens
        self._input_queue: asyncio.Queue[list[int] | object] = asyncio.Queue(maxsize=max(1, queue_depth))
        self._segment_completions: asyncio.Queue[None] = asyncio.Queue()
        self._finished = False
        self._input_done = False
        self._closed = False
        self._received_first_update = False
        self._pending_first_tokens: list[int] = []
        self.observed_output_frames = 0
        self._stop_token_ids = frozenset(getattr(sampling_params, "stop_token_ids", None) or ())
        self._last_output_token: int | None = None

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def ended_at_acoustic_eos(self) -> bool:
        """Whether Stage 0's last frame so far is acoustic EOS, which ends the utterance with its audio whole."""
        return self._last_output_token in self._stop_token_ids

    @property
    def input_done(self) -> bool:
        """Whether the client sent input.done, as opposed to the engine ending the utterance first."""
        return self._input_done

    async def put_tokens(self, token_ids: list[int]) -> None:
        if self._closed:
            # The engine already ended this utterance; text racing that end is not synthesized.
            return
        if self._finished:
            raise RuntimeError("Cannot append tokens after input.done")
        if not token_ids:
            return
        normalized = [int(token_id) for token_id in token_ids]
        if not self._received_first_update:
            self._pending_first_tokens.extend(normalized)
            if len(self._pending_first_tokens) < self.text_prefill_num:
                return
            normalized = self._pending_first_tokens
            self._pending_first_tokens = []
        if self.coalesce_queued_tokens and self._input_queue.full():
            # A queued engine segment may take longer than the WebSocket
            # heartbeat budget. Compact small pending chunks instead of
            # blocking receive_text(), which also stalls transport control
            # frames with Uvicorn's SansIO backend. Preserve the token capacity
            # of queue_depth full-size input messages; reject excess input.
            pending, _ = self._accumulate_queued_tokens([])
            pending.extend(normalized)
            capacity = self._input_queue.maxsize * _MAX_TOKEN_CHUNK_SIZE
            if len(pending) > capacity:
                raise ValueError(f"Pending streaming input exceeds {capacity} tokens")
            for start in range(0, len(pending), _MAX_TOKEN_CHUNK_SIZE):
                self._input_queue.put_nowait(pending[start : start + _MAX_TOKEN_CHUNK_SIZE])
        else:
            await self._input_queue.put(normalized)
        self._received_first_update = True

    async def finish(self) -> None:
        if not self._finished:
            if self._pending_first_tokens:
                raise ValueError(
                    f"first input update must contain at least {self.text_prefill_num} text tokens; "
                    f"received {len(self._pending_first_tokens)}"
                )
            # Completion must not wait for free queue space: the Stage-0
            # consumer may have timed out or exited with an engine error while
            # pending text still fills the queue. Awaiting put() in that case
            # would strand the WebSocket handler before error/abort cleanup.
            # Keep completion in _finished so _next_input() can return _DONE
            # after queued tokens drain, even if no marker fits right now.
            # When space exists, enqueue the marker without yielding; this
            # also wakes a consumer already blocked on an empty queue. Both
            # paths preserve pending tokens and let inputs() emit EOS/tail.
            self._finished = True
            self._input_done = True
            if not self._input_queue.full():
                self._input_queue.put_nowait(_DONE)

    def close(self) -> None:
        """Stop producing engine input because the engine request has ended.

        An acoustic EOS can end the utterance before the client sends input.done. Pending and later text is then
        dropped, and ``inputs()`` returns without submitting further segments. It does not wait for a segment
        completion that will never arrive: AsyncOmni does not cancel the input task of a completed request.
        """
        if self._closed:
            return
        self._closed = True
        self._finished = True
        self._pending_first_tokens = []
        while not self._input_queue.empty():
            self._input_queue.get_nowait()
        # Wake a consumer blocked on input or on a segment completion.
        self._input_queue.put_nowait(_DONE)
        self._segment_completions.put_nowait(None)

    def observe_output(self, output: Any) -> None:
        """Track generated frames, and release the next text update at segment completion.

        A stop whose last frame is acoustic EOS ends the utterance instead (see ``stream_policy``): Stage 0 has made
        the request terminal, and no later segment would be answered. The stream closes so that ``inputs()`` returns
        and the iterator's final sentinel ends the request, as for EOS in the acoustic tail. Inspect the token, not the
        finish reason: vLLM reports a length stop when EOS is the segment's last frame.
        """
        if getattr(output, "stage_id", None) != 0:
            return
        outputs = getattr(output, "outputs", None) or []
        if not outputs:
            return
        token_ids = getattr(outputs[0], "token_ids", None) or []
        finish_reason = getattr(outputs[0], "finish_reason", None)
        self.observed_output_frames += len(token_ids)
        if token_ids:
            self._last_output_token = int(token_ids[-1])
        if finish_reason is None:
            return
        if self._last_output_token in self._stop_token_ids:
            self.close()
            return
        self._segment_completions.put_nowait(None)

    async def _wait_for_segment_completion(self) -> None:
        if self.pace_timeout_s <= 0 or self._closed:
            return
        try:
            await asyncio.wait_for(self._segment_completions.get(), timeout=self.pace_timeout_s)
        except asyncio.TimeoutError as error:
            raise TimeoutError("Timed out waiting for stage-0 segment completion") from error

    def _accumulate_queued_tokens(self, token_ids: list[int]) -> tuple[list[int], bool]:
        """Coalesce text received while stage 0 was producing prior frames."""
        if not self.coalesce_queued_tokens:
            return token_ids, False
        done = False
        while not self._input_queue.empty():
            item = self._input_queue.get_nowait()
            if item is _DONE:
                done = True
                break
            token_ids.extend(cast(list[int], item))
        return token_ids, done

    async def inputs(self):
        """Yield token-bearing prefill, updates, EOS, then the acoustic tail."""
        first_item = await self._next_input()
        if first_item is _DONE or self._closed:
            return
        # Cumulative index of the next text id in the model's buffer. Each segment
        # is tagged with the absolute ``text_token_start`` of its first id so the
        # model absorbs it exactly once regardless of async segment lookahead (see
        # EasyMagpieTTSForConditionalGeneration._preprocess_decode).
        text_token_start = 0

        first_token_ids = cast(list[int], first_item)
        first_prompt = copy.deepcopy(self.prefill_prompt)
        first_info = first_prompt.setdefault("additional_information", {})
        first_info["text_token"] = first_token_ids
        first_info["text_token_start"] = text_token_start
        bounded = first_info.get("use_cfg") is True or "max_stream_tokens" in first_info
        if bounded:
            first_info["max_stream_tokens"] = self.max_new_tokens
        if self.text_prefill_num:
            first_info["text_prefill_num"] = self.text_prefill_num
            first_info["prefill_text_tokens"] = first_token_ids[: self.text_prefill_num]
            first_required_frames = 1 + len(first_token_ids) - self.text_prefill_num
        else:
            first_required_frames = len(first_token_ids)
        submitted_frames = first_required_frames
        if bounded and submitted_frames >= self.max_new_tokens:
            raise ValueError("Streaming text must leave capacity for EOS and the acoustic tail")
        yield StreamingInput(
            prompt=first_prompt,
            sampling_params=_sampling_params_with_max_tokens(self.sampling_params, first_required_frames),
        )
        text_token_start += len(first_token_ids)

        input_done = False
        while True:
            item = await self._next_input()
            if item is _DONE:
                break
            token_ids = cast(list[int], item)
            await self._wait_for_segment_completion()
            if self._closed:
                return
            token_ids, input_done = self._accumulate_queued_tokens(token_ids)
            if input_done:
                token_ids.append(self.text_eos_id)
            submitted_frames += len(token_ids)
            if bounded and submitted_frames >= self.max_new_tokens:
                raise ValueError("Streaming text exceeds max_stream_tokens acoustic-tail capacity")
            yield StreamingInput(
                prompt={
                    "prompt_token_ids": [0],
                    "additional_information": {"text_token": token_ids, "text_token_start": text_token_start},
                },
                sampling_params=_sampling_params_with_max_tokens(self.sampling_params, len(token_ids)),
            )
            text_token_start += len(token_ids)
            if input_done:
                break

        await self._wait_for_segment_completion()
        if self._closed:
            return
        if not input_done:
            submitted_frames += 1
            if bounded and submitted_frames >= self.max_new_tokens:
                raise ValueError("Streaming EOS exceeds max_stream_tokens acoustic-tail capacity")
            yield StreamingInput(
                prompt={
                    "prompt_token_ids": [0],
                    "additional_information": {
                        "text_token": [self.text_eos_id],
                        "text_token_start": text_token_start,
                    },
                },
                sampling_params=_sampling_params_with_max_tokens(self.sampling_params, 1),
            )
            text_token_start += 1
            await self._wait_for_segment_completion()
            if self._closed:
                return

        tail_max_tokens = self.max_new_tokens - (submitted_frames if bounded else self.observed_output_frames)
        yield StreamingInput(
            prompt={
                "prompt_token_ids": [0],
                "additional_information": {"text_token": []},
            },
            sampling_params=_sampling_params_with_max_tokens(
                self.sampling_params,
                tail_max_tokens,
            ),
        )
        # Exhausting the iterator sends the final sentinel. It must reach the stages while Stage 0 still generates
        # the tail: a sentinel for a stream that already stopped at its limit loses the last audio frames.

    async def _next_input(self) -> list[int] | object:
        """Read queued tokens or return completion after pending input drains.

        Returns:
            The next queued token chunk or the completion sentinel.
        """
        if self._finished and self._input_queue.empty():
            return _DONE
        return await self._input_queue.get()


class EasyMagpieStreamingSessionConfig(StreamingSpeechSessionConfig):
    """EasyMagpie acoustic settings carried unchanged to backend validation.

    Attributes:
        extra_params: Extra params.
    """

    extra_params: dict[str, Any] | None = None


class EasyMagpieStreamingSpeechHandler(OmniStreamingSpeechHandler):
    """Use resumable EasyMagpie requests while preserving the generic handler."""

    async def handle_session(self, websocket: WebSocket) -> None:
        if getattr(self._speech_service, "_tts_model_type", None) != _MODEL_TYPE:
            await super().handle_session(websocket)
            return

        await websocket.accept()
        request_id: str | None = None
        audio_task: asyncio.Task[int] | None = None
        input_stream: EasyMagpieInputStream | None = None
        completed = False
        try:
            try:
                raw = await asyncio.wait_for(websocket.receive_text(), timeout=self._config_timeout)
            except asyncio.TimeoutError:
                await self._send_error(websocket, "Timeout waiting for session.config")
                return
            message = await self._parse_message(websocket, raw)
            if message is None:
                return
            if message.get("type") != "session.config":
                await self._send_error(websocket, "First message must be session.config")
                return
            config = await self._build_config(websocket, message)
            if config is None:
                return
            if not config.stream_audio or config.response_format != "pcm":
                await self._send_error(
                    websocket,
                    "Incremental EasyMagpie input requires stream_audio=true and response_format='pcm'.",
                )
                return
            if config.word_timestamps:
                await self._send_error(
                    websocket, "word_timestamps is not supported with incremental EasyMagpie input."
                )
                return
            adapter = self._speech_service._get_tts_adapter()
            if adapter is None or not hasattr(adapter, "build_streaming_spec"):
                await self._send_error(websocket, "EasyMagpie incremental serving adapter is unavailable.")
                return

            request = OpenAICreateSpeechRequest(
                input="",
                model=config.model,
                voice=config.voice,
                response_format="pcm",
                max_new_tokens=config.max_new_tokens,
                stream=True,
                ref_audio=config.ref_audio,
                extra_params=config.extra_params,
            )
            try:
                spec = adapter.build_streaming_spec(request)
            except ValueError as error:
                # Unsupported session settings are the client's error, not a server failure.
                await self._send_error(websocket, str(error))
                return
            text_encoder = spec.tokenizer.incremental_encoder()
            sampling_params_list = list(self._speech_service.engine_client.default_sampling_params_list)
            sampling_params_list = coerce_param_message_types(sampling_params_list, is_streaming=True)
            stage0_params = sampling_params_list[0]
            max_new_tokens = config.max_new_tokens or getattr(stage0_params, "max_tokens", 2048)
            # Refuse a bound Stage 0 cannot hold here: its scheduler rejects it inside the engine, which is fatal.
            capacity = getattr(spec, "stream_capacity", None)
            if capacity is not None and max_new_tokens > capacity:
                await self._send_error(
                    websocket, f"max_new_tokens={max_new_tokens} exceeds the stream capacity of {capacity} tokens."
                )
                return
            input_stream = EasyMagpieInputStream(
                prefill_prompt=spec.prefill_prompt,
                sampling_params=stage0_params,
                text_eos_id=spec.text_eos_id,
                max_new_tokens=max_new_tokens,
                text_prefill_num=getattr(spec, "text_prefill_num", 0),
            )
            request_id = f"speech-stream-{random_uuid()}"
            generator = self._speech_service.engine_client.generate(
                prompt=input_stream.inputs(),
                request_id=request_id,
                sampling_params_list=sampling_params_list,
                # Stage 0 is marked final_output only to expose pacing deltas;
                # completion must still be governed solely by stage-1 audio.
                output_modalities=["audio"],
            )

            async def observed_generator():
                async with aclosing(generator):
                    async for output in generator:
                        input_stream.observe_output(output)
                        if input_stream.ended_at_acoustic_eos and _is_empty_end_at_another_rate(
                            output, spec.sample_rate
                        ):
                            continue
                        yield output

            await websocket.send_json(
                {
                    "type": "audio.start",
                    "sentence_index": 0,
                    "sentence_text": "",
                    "format": "pcm",
                    "sample_rate": spec.sample_rate,
                }
            )

            async def send_audio() -> int:
                total_bytes = 0
                chunks = self._speech_service._generate_pcm_chunks(observed_generator(), request_id)
                try:
                    async for chunk in chunks:
                        total_bytes += len(chunk)
                        await websocket.send_bytes(chunk)
                    if not input_stream.input_done:
                        logger.warning(
                            "Incremental EasyMagpie request %s ended at acoustic EOS before input.done; "
                            "later text is ignored",
                            request_id,
                        )
                finally:
                    await _close_stream_iterator(chunks)
                    # The engine request has ended: stop feeding it input.
                    input_stream.close()
                return total_bytes

            audio_task = asyncio.create_task(send_audio())
            text_parts: list[str] = []
            input_token_count = 0
            while True:
                raw = await _receive_stream_message(websocket, audio_task, self._idle_timeout)
                if len(raw) > _MAX_INPUT_MESSAGE_SIZE:
                    await self._send_error(websocket, "Input message too large")
                    continue

                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    await self._send_error(websocket, "Invalid JSON message")
                    continue
                if not isinstance(msg, dict):
                    await self._send_error(websocket, "WebSocket messages must be JSON objects")
                    continue

                msg_type = msg.get("type")
                if msg_type == "input.tokens":
                    tokens = msg.get("tokens")
                    text_vocab_size = int(spec.tokenizer.text_vocab_size)
                    if (
                        not isinstance(tokens, list)
                        or not tokens
                        or len(tokens) > _MAX_TOKEN_CHUNK_SIZE
                        or any(
                            isinstance(token, bool)
                            or not isinstance(token, int)
                            or token < 0
                            or token >= text_vocab_size
                            for token in tokens
                        )
                    ):
                        await self._send_error(
                            websocket,
                            f"input.tokens requires 1-{_MAX_TOKEN_CHUNK_SIZE} integer token IDs in "
                            f"[0, {text_vocab_size}).",
                        )
                        continue
                    if not text_encoder.clean:
                        await self._send_error(
                            websocket,
                            "input.tokens cannot be used while an input.text marker or IPA span is incomplete.",
                        )
                        continue
                    await input_stream.put_tokens(tokens)
                    input_token_count += len(tokens)
                elif msg_type == "input.text":
                    text = msg.get("text")
                    if not isinstance(text, str):
                        await self._send_error(websocket, "input.text requires a string value")
                        continue
                    tokens = text_encoder.push(text)
                    text_parts.append(text)
                    if tokens:
                        await input_stream.put_tokens(tokens)
                        input_token_count += len(tokens)
                elif msg_type == "input.done":
                    tokens = text_encoder.finish()
                    if tokens:
                        await input_stream.put_tokens(tokens)
                        input_token_count += len(tokens)
                    if input_token_count == 0:
                        await self._send_error(websocket, "No text or token input was provided.")
                        return
                    await input_stream.finish()
                    break
                else:
                    await self._send_error(websocket, f"Unknown message type: {msg_type}")

            total_bytes = await _wait_for_stream_audio(websocket, audio_task)
            await websocket.send_json(
                {
                    "type": "audio.done",
                    "sentence_index": 0,
                    "sentence_text": "".join(text_parts),
                    "total_bytes": total_bytes,
                    "talker_frames": input_stream.observed_output_frames,
                    "text_tokens": input_token_count,
                    "error": False,
                }
            )
            await websocket.send_json({"type": "session.done", "total_sentences": 1})
            completed = True
        except (WebSocketDisconnect, asyncio.TimeoutError):
            # Client disconnects and input timeouts are expected terminal conditions.
            pass
        except Exception as error:
            logger.exception("Incremental EasyMagpie generation failed for %s", request_id)
            await self._send_error(websocket, f"Incremental EasyMagpie generation failed: {error}")
        finally:
            if audio_task is not None:
                if not audio_task.done():
                    audio_task.cancel()
                await asyncio.gather(audio_task, return_exceptions=True)
            if request_id is not None and not completed:
                try:
                    await self._speech_service.engine_client.abort(request_id)
                except Exception:
                    logger.debug("Failed to abort incremental request %s", request_id, exc_info=True)

    async def _build_config(self, websocket: WebSocket, msg: dict) -> StreamingSpeechSessionConfig | None:
        """Validate a session.config message and keep its EasyMagpie ``extra_params``.

        Args:
            websocket: Client WebSocket that receives a configuration error.
            msg: Parsed ``session.config`` message.

        Returns:
            Validated session configuration, or None after a configuration error.
        """
        config = await super()._build_config(websocket, msg)
        if config is None or getattr(self._speech_service, "_tts_model_type", None) != _MODEL_TYPE:
            return config
        try:
            return EasyMagpieStreamingSessionConfig(**{key: value for key, value in msg.items() if key != "type"})
        except ValidationError as error:
            await self._send_error(websocket, f"Invalid session config: {error}")
            return None


async def _receive_stream_message(
    websocket: WebSocket,
    audio_task: asyncio.Task[int],
    timeout: float,
) -> str:
    """Surface output failures even while the client sends no further text.

    Args:
        websocket: Client WebSocket to read the next text message from.
        audio_task: Task sending audio to the client; its failure is raised as soon as it completes.
        timeout: Maximum number of seconds to wait for a client message.

    Returns:
        Next text message from the client.

    Raises:
        asyncio.TimeoutError: If no message arrives within ``timeout``.
    """
    receive = asyncio.create_task(asyncio.wait_for(websocket.receive_text(), timeout=timeout))
    try:
        done, _ = await asyncio.wait((receive, audio_task), return_when=asyncio.FIRST_COMPLETED)
        if audio_task in done:
            audio_task.result()
        return await receive
    finally:
        if not receive.done():
            receive.cancel()
        await asyncio.gather(receive, return_exceptions=True)


async def _wait_for_stream_audio(
    websocket: WebSocket,
    audio_task: asyncio.Task[int],
) -> int:
    """Keep observing disconnects after input.done while the acoustic tail drains.

    Args:
        websocket: Client WebSocket observed for disconnects.
        audio_task: Task sending the remaining audio to the client.

    Returns:
        Result of the audio task: the number of audio bytes sent.

    Raises:
        WebSocketDisconnect: If the client disconnects before the audio task finishes.
    """

    async def receive_until_disconnect() -> None:
        """Read client messages until a disconnect arrives.

        Raises:
            WebSocketDisconnect: When the client disconnects.
        """
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(code=message.get("code", 1000))

    receive = asyncio.create_task(receive_until_disconnect())
    try:
        done, _ = await asyncio.wait((receive, audio_task), return_when=asyncio.FIRST_COMPLETED)
        if receive in done:
            receive.result()
        return audio_task.result()
    finally:
        if not receive.done():
            receive.cancel()
        await asyncio.gather(receive, return_exceptions=True)


async def _close_stream_iterator(iterator: Any) -> None:
    """Join iterator teardown even if disconnect cancellation races a failed send.

    Args:
        iterator: Async output iterator to close.

    Raises:
        asyncio.CancelledError: If the caller was cancelled; raised after the close completes.
    """
    close = asyncio.ensure_future(iterator.aclose())
    try:
        await asyncio.shield(close)
    except asyncio.CancelledError:
        await close
        raise


def _is_empty_end_at_another_rate(output: Any, sample_rate: int) -> bool:
    """Whether an output is a final output without audio at a rate other than the stream's.

    When the codec's last audio reaches the client before the final input sentinel, vLLM-Omni ends the stream with
    such an output at its 24 kHz default, and the speech service fails the stream on the rate change. After acoustic
    EOS no audio is missing, so the output has nothing to deliver. After any other stream end audio can be lost, and
    the error must stay.
    """
    if not getattr(output, "finished", False):
        return False
    audio_output, audio_key = OmniOpenAIServingSpeech._extract_audio_output(output)
    if audio_key is None:
        return False
    audio = audio_output[audio_key]
    if any(getattr(chunk, "numel", lambda: 1)() for chunk in (audio if isinstance(audio, list) else [audio])):
        return False
    rate = audio_output.get("sr")
    if isinstance(rate, list):
        rate = rate[-1] if rate else None
    if rate is None:
        return False
    return int(rate.item() if hasattr(rate, "item") else rate) != sample_rate
