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

from easymagpie_vllm_omni.compat_latest import install_protocol_aliases

install_protocol_aliases()

import asyncio
import copy
import json
from contextlib import aclosing
from typing import Any, cast

from easymagpie_vllm_omni.alignment_json import send_alignment
from fastapi import WebSocket, WebSocketDisconnect
from vllm.engine.protocol import StreamingInput
from vllm.logger import init_logger
from vllm.sampling_params import RequestOutputKind
from vllm.utils import random_uuid
from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.serving_speech_stream import OmniStreamingSpeechHandler
from vllm_omni.entrypoints.utils import coerce_param_message_types

logger = init_logger(__name__)

_MODEL_TYPE = "easymagpie"
# Segment completion includes time spent queued behind other requests. Keep
# this comfortably above the multi-second queueing observed at concurrency 32,
# while still bounding a genuinely stalled engine request.
_DEFAULT_PACE_TIMEOUT_S = 30.0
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
        self._received_first_update = False
        self._pending_first_tokens: list[int] = []
        self.observed_output_frames = 0
        self.alignment_mapping = None

    def set_alignment_mapping(self, mapping):
        self.alignment_mapping = copy.deepcopy(mapping)

    def _alignment_metadata(self):
        return (
            {} if self.alignment_mapping is None else {'_gpu_lattice_mapping': copy.deepcopy(self.alignment_mapping)}
        )

    @property
    def finished(self) -> bool:
        return self._finished

    async def put_tokens(self, token_ids: list[int]) -> None:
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
        await self._input_queue.put(normalized)
        self._received_first_update = True

    async def finish(self) -> None:
        if not self._finished:
            if self._pending_first_tokens:
                # input.done can finalize text shorter than the configured
                # prefill. The model pads those fixed prefill rows just as it
                # does for a short complete-text request.
                await self._input_queue.put(self._pending_first_tokens)
                self._pending_first_tokens = []
                self._received_first_update = True
            self._finished = True
            await self._input_queue.put(_DONE)

    def observe_output(self, output: Any) -> None:
        """Track generated frames and release the next text update at segment completion."""
        if getattr(output, "stage_id", None) != 0:
            return
        outputs = getattr(output, "outputs", None) or []
        if not outputs:
            return
        token_ids = getattr(outputs[0], "token_ids", None) or []
        finish_reason = getattr(outputs[0], "finish_reason", None)
        self.observed_output_frames += len(token_ids)
        if finish_reason is not None:
            self._segment_completions.put_nowait(None)

    async def _wait_for_segment_completion(self) -> None:
        if self.pace_timeout_s <= 0:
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
        first_item = await self._input_queue.get()
        if first_item is _DONE:
            return
        # Cumulative index of the next text id in the model's buffer. Each segment
        # is tagged with the absolute ``text_token_start`` of its first id so the
        # model absorbs it exactly once regardless of async segment lookahead (see
        # EasyMagpieTTSForConditionalGeneration._preprocess_decode).
        text_token_start = 0

        first_token_ids = list(cast(list[int], first_item))
        # Only finish() can flush fewer tokens than the prefill threshold.
        # Include EOS in that final prefix without changing the architecture's
        # fixed prefill length or waiting for text that will never arrive.
        first_is_final = len(first_token_ids) < self.text_prefill_num
        if first_is_final and first_token_ids[-1] != self.text_eos_id:
            first_token_ids.append(self.text_eos_id)
        first_prompt = copy.deepcopy(self.prefill_prompt)
        first_info = first_prompt.setdefault("additional_information", {})
        first_info["streaming_initial_prompt_len"] = len(first_prompt["prompt_token_ids"])
        first_info["text_token"] = first_token_ids
        first_info["text_token_start"] = text_token_start
        first_info.update(self._alignment_metadata())
        if self.text_prefill_num:
            first_info["text_prefill_num"] = self.text_prefill_num
            first_info["prefill_text_tokens"] = first_token_ids[: self.text_prefill_num]
            first_required_frames = 1 + len(first_token_ids) - self.text_prefill_num
        else:
            first_required_frames = len(first_token_ids)
        yield StreamingInput(
            prompt=first_prompt,
            sampling_params=_sampling_params_with_max_tokens(self.sampling_params, first_required_frames),
        )
        text_token_start += len(first_token_ids)

        input_done = first_is_final
        while True:
            item = await self._input_queue.get()
            if item is _DONE:
                break
            token_ids = cast(list[int], item)
            await self._wait_for_segment_completion()
            token_ids, input_done = self._accumulate_queued_tokens(token_ids)
            if input_done:
                token_ids.append(self.text_eos_id)
            yield StreamingInput(
                prompt={
                    "prompt_token_ids": [0],
                    "additional_information": {
                        "text_token": token_ids,
                        "text_token_start": text_token_start,
                        **self._alignment_metadata(),
                    },
                },
                sampling_params=_sampling_params_with_max_tokens(self.sampling_params, len(token_ids)),
            )
            text_token_start += len(token_ids)
            if input_done:
                break

        await self._wait_for_segment_completion()
        if not input_done:
            yield StreamingInput(
                prompt={
                    "prompt_token_ids": [0],
                    "additional_information": {
                        "text_token": [self.text_eos_id],
                        "text_token_start": text_token_start,
                        **self._alignment_metadata(),
                    },
                },
                sampling_params=_sampling_params_with_max_tokens(self.sampling_params, 1),
            )
            text_token_start += 1
            await self._wait_for_segment_completion()

        tail_max_tokens = self.max_new_tokens - self.observed_output_frames
        yield StreamingInput(
            prompt={
                "prompt_token_ids": [0],
                "additional_information": {"text_token": [], **self._alignment_metadata()},
            },
            sampling_params=_sampling_params_with_max_tokens(
                self.sampling_params,
                tail_max_tokens,
            ),
        )


class EasyMagpieStreamingSpeechHandler(OmniStreamingSpeechHandler):
    """Use resumable EasyMagpie requests while preserving the generic handler."""

    async def _receive_session_config(self, websocket: WebSocket):
        """Read and validate the first ``session.config`` message.

        Older vLLM-Omni handlers expose ``_receive_config``; newer ones split it
        into ``_parse_message`` and ``_build_config``.
        """
        receive = getattr(super(), "_receive_config", None)
        if receive is not None:
            return await receive(websocket)
        try:
            raw = await asyncio.wait_for(websocket.receive_text(), timeout=self._config_timeout)
        except asyncio.TimeoutError:
            await self._send_error(websocket, "Timeout waiting for session.config")
            return None
        message = await self._parse_message(websocket, raw)
        if message is None:
            return None
        if message.get("type") != "session.config":
            await self._send_error(websocket, "The first message must be session.config")
            return None
        return await self._build_config(websocket, message)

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
            config = await self._receive_session_config(websocket)
            if config is None:
                return
            if not config.stream_audio or config.response_format != "pcm":
                await self._send_error(
                    websocket,
                    "Incremental EasyMagpie input requires stream_audio=true and response_format='pcm'.",
                )
                return
            if config.model and hasattr(self._speech_service, "_check_model"):
                error = await self._speech_service._check_model(
                    OpenAICreateSpeechRequest(input="ping", model=config.model)
                )
                if error is not None:
                    await self._send_error(websocket, str(error))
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
            )
            spec = adapter.build_streaming_spec(request)
            alignment = None
            shadow_alignment = None
            mapping_version = 0
            import os

            gpu_incremental = os.environ.get('EASYMAGPIE_GPU_LATTICE') == '1'
            audit_incremental = os.environ.get('EASYMAGPIE_INCREMENTAL_PARITY_AUDIT') == '1'
            if config.word_timestamps:
                if not adapter.timestamps_enabled():
                    await self._send_error(
                        websocket, 'Start the V2 server with hf_overrides.easymagpie_timestamps=true'
                    )
                    return
                from easymagpie_vllm_omni.timestamps import StreamingAlignmentDecoder

                alignment = StreamingAlignmentDecoder(adapter._model_path(), tokenizer=spec.tokenizer)
                spec.prefill_prompt['additional_information']['return_timestamps'] = True
                if gpu_incremental:
                    spec.prefill_prompt['additional_information']['_gpu_lattice_mapping'] = dict(
                        word_count=0, owners=[], token_ids=[], version=0
                    )
                    spec.prefill_prompt['additional_information']['_gpu_timestamp_debug'] = audit_incremental
                if gpu_incremental and audit_incremental:
                    shadow_alignment = StreamingAlignmentDecoder(adapter._model_path(), tokenizer=spec.tokenizer)

            text_encoder = spec.tokenizer.incremental_encoder()
            sampling_params_list = copy.deepcopy(self._speech_service.engine_client.default_sampling_params_list)
            sampling_params_list = coerce_param_message_types(sampling_params_list, is_streaming=True)
            for params in sampling_params_list:
                params.output_kind = RequestOutputKind.DELTA
            stage0_params = sampling_params_list[0]
            max_new_tokens = config.max_new_tokens or getattr(stage0_params, "max_tokens", 2048)
            input_stream = EasyMagpieInputStream(
                prefill_prompt=spec.prefill_prompt,
                sampling_params=stage0_params,
                text_eos_id=spec.text_eos_id,
                max_new_tokens=max_new_tokens,
                text_prefill_num=getattr(spec, "text_prefill_num", 0),
            )

            def update_alignment_mapping():
                nonlocal mapping_version
                if alignment is not None and gpu_incremental:
                    from easymagpie_vllm_omni.gpu_lattice_publication import incremental_lattice_mapping

                    mapping_version += 1
                    input_stream.set_alignment_mapping(incremental_lattice_mapping(alignment, mapping_version))

            request_id = f"speech-stream-{random_uuid()}"
            generator = self._speech_service.engine_client.generate(
                prompt=input_stream.inputs(),
                request_id=request_id,
                sampling_params_list=sampling_params_list,
                # Require both terminal streams before retiring AR state.
                # Direct codec delivery may finish first; audio-only requests
                # must also keep in-flight AR work alive until its terminal.
                # Resumable text-segment stops aren't terminal stages in Omni.
                # Audio remains the E2E stage and is delivered immediately.
                output_modalities=["audio", "latent"],
            )

            async def observed_generator():
                async for output in generator:
                    input_stream.observe_output(output)
                    if alignment is not None:
                        from easymagpie_vllm_omni.timestamps import unpack_alignment_packets

                        for packet in unpack_alignment_packets(output):
                            if shadow_alignment is not None:
                                reference = {
                                    k: v
                                    for k, v in packet.items()
                                    if k not in ('gpu_lattice_snapshot', '_gpu_mapping_version')
                                }
                                expected = shadow_alignment.update(reference)
                            delta = alignment.update(packet)
                            if shadow_alignment is not None:
                                if expected != delta:
                                    differences = [key for key in expected if expected[key] != delta[key]]
                                    raise AssertionError(
                                        ('Incremental GPU/CPU timestamp mismatch', packet['sequence'], differences)
                                    )
                            if delta is not None:
                                await send_alignment(websocket, delta)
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
                # The pinned Omni runtime emits DELTA audio lists. The generic
                # serializer treats lists as cumulative and drops later chunks.
                async with aclosing(_streaming_pcm_deltas(observed_generator(), spec.sample_rate)) as chunks:
                    async for chunk in chunks:
                        total_bytes += len(chunk)
                        await websocket.send_bytes(chunk)
                return total_bytes

            audio_task = asyncio.create_task(send_audio())
            text_parts: list[str] = []
            input_token_count = 0
            while True:
                raw = await asyncio.wait_for(websocket.receive_text(), timeout=self._idle_timeout)
                if audio_task.done():
                    audio_task.result()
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
                    # Raw ids establish an explicit tokenization boundary.
                    # Flush any buffered ordinary text first to preserve order.
                    buffered_tokens = text_encoder.finish()
                    if alignment is not None:
                        alignment.append_stream_text("", buffered_tokens, closes_segment=True)
                        if shadow_alignment is not None:
                            shadow_alignment.append_stream_text("", buffered_tokens, closes_segment=True)
                        alignment.append_token_ids(tokens)
                        if shadow_alignment is not None:
                            shadow_alignment.append_token_ids(tokens)
                    update_alignment_mapping()
                    if buffered_tokens:
                        await input_stream.put_tokens(buffered_tokens)
                        input_token_count += len(buffered_tokens)
                    await input_stream.put_tokens(tokens)
                    input_token_count += len(tokens)
                elif msg_type == "input.text":
                    text = msg.get("text")
                    if not isinstance(text, str):
                        await self._send_error(websocket, "input.text requires a string value")
                        continue
                    tokens = text_encoder.push(text)
                    if alignment is not None:
                        # The incremental encoder may hold a word or marker back across
                        # chunks, so offsets are derived from the whole open segment.
                        alignment.append_stream_text(text, tokens, deferred=not text_encoder.clean)
                        if shadow_alignment is not None:
                            shadow_alignment.append_stream_text(text, tokens, deferred=not text_encoder.clean)
                    update_alignment_mapping()
                    text_parts.append(text)
                    if tokens:
                        await input_stream.put_tokens(tokens)
                        input_token_count += len(tokens)
                elif msg_type == "input.done":
                    tokens = text_encoder.finish()
                    if alignment is not None:
                        alignment.append_stream_text("", tokens, closes_segment=True)
                        if shadow_alignment is not None:
                            shadow_alignment.append_stream_text("", tokens, closes_segment=True)
                    update_alignment_mapping()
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

            total_bytes = await audio_task
            if alignment is not None:
                final = alignment.finalize(total_bytes / (2 * spec.sample_rate))
                if shadow_alignment is not None:
                    assert final == shadow_alignment.finalize(
                        total_bytes / (2 * spec.sample_rate)
                    ), 'Incremental final GPU/CPU mismatch'
                    final['gpu_incremental_audit_passed'] = True
                await send_alignment(websocket, final)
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
            if audio_task is not None and not audio_task.done():
                audio_task.cancel()
                await asyncio.gather(audio_task, return_exceptions=True)
            if request_id is not None and not completed:
                try:
                    await self._speech_service.engine_client.abort(request_id)
                except Exception:
                    logger.debug("Failed to abort incremental request %s", request_id, exc_info=True)


async def _streaming_pcm_deltas(generator, expected_sample_rate):
    """Serialize every DELTA audio list without applying a cumulative cursor."""
    import numpy as np
    from easymagpie_vllm_omni.audio_output import extract_audio_from_stage_output

    async for output in generator:
        extracted = extract_audio_from_stage_output(output)
        if extracted is None:
            continue
        waveform, rate = extracted
        if rate != expected_sample_rate:
            raise ValueError("The incremental audio sample rate differs from the session sample rate")
        yield (np.clip(waveform, -1.0, 1.0) * 32767.0).astype('<i2').tobytes()
