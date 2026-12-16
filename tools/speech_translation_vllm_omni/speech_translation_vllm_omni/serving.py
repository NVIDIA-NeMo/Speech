# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import os
from contextlib import aclosing
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException, Request, Response
from fastapi.responses import JSONResponse
from safetensors.torch import load, save
from starlette.datastructures import UploadFile
from vllm_omni.entrypoints.utils import coerce_param_message_types

from . import RNNT_STAGE_ID, RNNT_SUBDIR
from .audio_track import RTP_SAMPLE_RATE, TranslatedAudioTrack
from .rnnt.buffering import AudioWindow
from .rnnt.serving import RealtimeCall, accept_realtime_call, load_tokenizer, split_window_result, window_payload
from .speaker_reference import MAX_WAV_BYTES, NamedSpeakerReference, SpeakerReference, SpeakerReferenceCache
from .tts.omni_compat import CONTINUOUS_CODEC_STREAM
from .tts.prompt import SynthesisPrompt, load_synthesis_prompt
from .tts.serving_stream import EasyMagpieInputStream

REFERENCE_HEADER = "X-Speaker-Reference-Id"


async def create_realtime_call(request: Request) -> Response:
    state = request.app.state
    speech = state.openai_serving_speech
    engine = state.engine_client
    config = await engine.get_vllm_config()
    if config is None or speech is None or engine.num_stages <= RNNT_STAGE_ID:
        raise HTTPException(404, "No speech translation pipeline is configured")
    model_dir = Path(config.model_config.model)
    rnnt_dir = model_dir / RNNT_SUBDIR
    if not (rnnt_dir / "tokenizer.model").is_file():
        raise HTTPException(503, "The speech translation model is missing its RNNT tokenizer")

    synthesis = load_synthesis_prompt(model_dir)
    tokenizer = load_tokenizer(rnnt_dir)
    sdp = None
    reference = None
    uploaded = False
    if request.headers.get("content-type", "").partition(";")[0] == "multipart/form-data":
        if not hasattr(state, "speaker_references"):
            state.speaker_references = SpeakerReferenceCache()
        async with request.form(max_files=1, max_fields=3, max_part_size=65536) as form:
            sdp = form.get("sdp", "")
            reference, uploaded = await _resolve_speaker_reference(
                form, state.speaker_references, synthesis.reference_sample_rate
            )
            if reference is None and "speaker_reference_id" in form:
                # vLLM's HTTP exception handler expects string details.
                return JSONResponse({"detail": {"code": "speaker_reference_not_found"}}, status_code=404)

    response = await accept_realtime_call(
        request, lambda peers: SpeechTranslationCall(engine, tokenizer, peers, speech, synthesis, reference), sdp=sdp
    )
    if reference is not None:
        if uploaded:
            state.speaker_references.put(reference)
        response.headers[REFERENCE_HEADER] = reference.id
    return response


class SpeechTranslationCall(RealtimeCall):
    """Stream committed RNNT text into EasyMagpie and return its audio over RTP."""

    session_type = "realtime"

    def __init__(
        self, engine, tokenizer, peers: set, speech, synthesis: SynthesisPrompt, named_reference=None
    ) -> None:
        super().__init__(engine, tokenizer, peers)
        self.speech = speech
        self.synthesis = synthesis
        self.reference_rate = synthesis.reference_sample_rate
        self.named_reference = named_reference
        self.reference = SpeakerReference() if self.reference_rate is not None and named_reference is None else None
        self.outgoing = TranslatedAudioTrack(on_playout_start=self._audio_started)
        self.pending_text = ""
        self.text_updates: asyncio.Queue[str | None] = asyncio.Queue()
        self.request_id = f"speech-translation-{uuid4().hex}"

    def configure_media(self) -> None:
        self.peer.addTrack(self.outgoing)

    def _audio_started(self) -> None:
        self._send("response.audio.started", item_id=self.item_id, sample_rate=RTP_SAMPLE_RATE)

    def _on_input_audio(self, pcm: bytes) -> None:
        if self.reference is not None:
            self.reference.add_input(pcm)

    async def _decode_window(self, window: AudioWindow, predictor: dict) -> tuple[list[int], dict]:
        payload = save(window_payload(window, predictor))
        (workers,) = await self.engine.collective_rpc(
            "decode_rnnt_window", timeout=30, args=(payload,), stage_ids=[RNNT_STAGE_ID]
        )
        if isinstance(workers, dict):
            raise RuntimeError(f"RNNT stage failed: {workers.get('error', workers)}")
        (result,) = workers
        return split_window_result(load(result))

    async def _translate(self, queue: asyncio.Queue) -> str:
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(self._synthesize())
            transcript = await super()._translate(queue)
            if self.pending_text:
                self.text_updates.put_nowait(self.pending_text)
            self.text_updates.put_nowait(None)
        await self.outgoing.finish()
        self._send(
            "response.audio.done",
            item_id=self.item_id,
            samples=self.outgoing.samples,
            sample_rate=RTP_SAMPLE_RATE,
            underrun_samples=self.outgoing.underrun_samples,
        )
        return transcript

    async def _emit_delta(self, delta: str, tokens: list[int]) -> None:
        await super()._emit_delta(delta, tokens)
        self.pending_text += delta
        # A SentencePiece delta can end halfway through a word. Keep the
        # unfinished word, including its leading space, for the TTS tokenizer.
        split_at = self.pending_text.rfind(" ")
        if split_at > 0:
            text, self.pending_text = self.pending_text[:split_at], self.pending_text[split_at:]
            self.text_updates.put_nowait(text)

    async def _synthesize(self) -> None:
        first_text = await self.text_updates.get()
        if first_text is None:
            return
        prefill_size = self.synthesis.prefill_size
        encode = self.synthesis.encode
        prefix = encode(first_text)
        input_finished = False
        while len(prefix) < max(1, prefill_size):
            text = await self.text_updates.get()
            if text is None:
                input_finished = True
                break
            prefix.extend(encode(text))

        reference = None
        if self.named_reference is not None:
            reference = self.named_reference.audio
        elif self.reference is not None:
            reference = self.reference.freeze(self.reference_rate)
        if reference is not None:
            audio, rate = reference
            self._send(
                "speaker_reference.ready",
                item_id=self.item_id,
                samples=len(audio),
                sample_rate=rate,
                **({"speaker_name": self.named_reference.name} if self.named_reference is not None else {}),
            )
        prefill_prompt = self.synthesis.build(reference, os.environ.get("SPEECH_TRANSLATION_VOICE", "reference"))
        prefill_info = prefill_prompt["additional_information"]
        prefill_info[CONTINUOUS_CODEC_STREAM] = True
        if self.named_reference is not None:
            prefill_info["speaker_name"] = self.named_reference.name
            prefill_prompt["multi_modal_uuids"] = {"audio": [self.named_reference.id]}

        if input_finished:
            ids = [*prefix, self.synthesis.text_eos_id]
            prefill_info.update(text_tokens=ids, prefill_text_tokens=ids[:prefill_size])
            await self._render(prefill_prompt, None)
            return

        params = coerce_param_message_types(list(self.engine.default_sampling_params_list), is_streaming=True)
        stream = EasyMagpieInputStream(
            prefill_prompt=prefill_prompt,
            sampling_params=params[0],
            text_eos_id=self.synthesis.text_eos_id,
            max_new_tokens=params[0].max_tokens,
            text_prefill_num=prefill_size,
        )
        await stream.put_tokens(prefix)
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(self._render(self._streaming_inputs(stream), params, stream))
            while (text := await self.text_updates.get()) is not None:
                await stream.put_tokens(encode(text))
            await stream.finish()

    async def _streaming_inputs(self, stream: EasyMagpieInputStream):
        async for chunk in stream.inputs():
            chunk.prompt["additional_information"][CONTINUOUS_CODEC_STREAM] = True
            yield chunk

    async def _render(self, prompt, params, stream: EasyMagpieInputStream | None = None) -> None:
        async def observed(generator):
            async for output in generator:
                if stream is not None:
                    stream.observe_output(output)
                yield output

        generator = self.engine.generate(
            prompt=prompt, request_id=self.request_id, sampling_params_list=params, output_modalities=["audio"]
        )
        has_pcm = False
        async with (
            aclosing(generator),
            aclosing(
                self.speech._generate_pcm_chunks(observed(generator), self.request_id, include_sample_rate=True)
            ) as chunks,
        ):
            async for pcm, sample_rate in chunks:
                if pcm:
                    has_pcm = True
                    await self.outgoing.push(pcm, sample_rate)
        if not has_pcm or (stream is not None and not stream.finished):
            raise RuntimeError("EasyMagpie finished before the translation audio was complete")


async def _resolve_speaker_reference(
    form, cache, sample_rate: int | None
) -> tuple[NamedSpeakerReference | None, bool]:
    name = form.get("speaker_name")
    reference_id = form.get("speaker_reference_id")
    wav = form.get("reference_audio")
    if name is None and reference_id is None and wav is None:
        return None, False
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80:
        raise HTTPException(400, "A speaker name of 1–80 characters is required")
    name = name.strip()
    if (reference_id is None) == (wav is None):
        raise HTTPException(400, "Send either reference_audio or speaker_reference_id")
    if sample_rate is None:
        raise HTTPException(422, "This EasyMagpie model does not have a reference audio encoder")
    if reference_id is not None:
        reference = cache.get(reference_id, name) if isinstance(reference_id, str) else None
        return reference, False
    if not isinstance(wav, UploadFile):
        raise HTTPException(400, "reference_audio must be a WAV file")
    try:
        return NamedSpeakerReference.from_wav(name, await wav.read(MAX_WAV_BYTES + 1), sample_rate), True
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
