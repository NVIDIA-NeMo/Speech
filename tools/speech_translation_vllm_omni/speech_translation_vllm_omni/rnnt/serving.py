# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import logging
from collections.abc import Callable
from contextlib import suppress
from functools import cache
from pathlib import Path
from uuid import uuid4

import torch
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from av import AudioResampler
from fastapi import HTTPException, Request, Response
from sentencepiece import SentencePieceProcessor

from .buffering import SAMPLE_RATE, AudioWindow, BufferedAudio

_TRANSCRIPT = "conversation.item.input_audio_transcription"
_COMMIT_GRACE_SECONDS = 0.2
_SESSION_SECONDS = 300
_MAX_PEERS = 32
_LOGGER = logging.getLogger(__name__)


@cache
def load_tokenizer(model_dir: Path) -> SentencePieceProcessor:
    return SentencePieceProcessor(model_file=str(model_dir / "tokenizer.model"))


async def accept_realtime_call(
    request: Request, create_call: Callable[[set], "RealtimeCall"], *, sdp=None
) -> Response:
    """Negotiate a WebRTC call with the given audio handler."""
    if sdp is None:
        content_type = request.headers.get("content-type", "").partition(";")[0]
        if content_type == "application/sdp":
            sdp = (await request.body()).decode("utf-8", errors="replace")
        elif content_type == "multipart/form-data":
            async with request.form() as form:
                sdp = form.get("sdp")
        else:
            raise HTTPException(415, "Send an application/sdp or multipart/form-data offer")
    if not isinstance(sdp, str) or not sdp or len(sdp) > 65536:
        raise HTTPException(400, "A WebRTC SDP offer is required")

    state = request.app.state
    if not hasattr(state, "rnnt_peers"):
        state.rnnt_peers = set()
    if len(state.rnnt_peers) >= _MAX_PEERS:
        raise HTTPException(503, "RNNT WebRTC session limit reached")

    session = create_call(state.rnnt_peers)
    try:
        async with asyncio.timeout(10):
            await session.peer.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="offer"))
            if not session.peer.getTransceivers() or session.peer.sctp is None or session.track is None:
                raise ValueError("An incoming audio track and a data channel are required")
            session.configure_media()
            await session.peer.setLocalDescription(await session.peer.createAnswer())
    except (ValueError, AssertionError, TimeoutError) as exc:
        await session.close()
        raise HTTPException(400, str(exc) or "Invalid WebRTC offer") from exc
    except BaseException:
        await session.close()
        raise
    return Response(content=session.peer.localDescription.sdp, status_code=201, media_type="application/sdp")


class RealtimeCall:
    """One audio turn with a bounded lifetime and session-local predictor state."""

    session_type = "transcription"

    def __init__(self, engine, tokenizer: SentencePieceProcessor, peers: set) -> None:
        self.engine = engine
        self.tokenizer = tokenizer
        self.peers = peers
        self.peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.item_id = f"item_{uuid4().hex}"
        self.track = None
        self.channel = None
        self.task = None
        self.commit = asyncio.Event()
        self.peers.add(self)
        loop = asyncio.get_running_loop()
        self.expiry = loop.call_later(_SESSION_SECONDS, lambda: asyncio.create_task(self.close()))
        self.peer.on("track", self._accept_track)
        self.peer.on("datachannel", self._accept_channel)
        self.peer.on("connectionstatechange", self._connection_changed)

    async def close(self) -> None:
        if self not in self.peers:
            return
        self.peers.discard(self)
        self.expiry.cancel()
        if self.task is not None and self.task is not asyncio.current_task():
            self.task.cancel()
            with suppress(asyncio.CancelledError):
                await self.task
        await self.peer.close()

    def _accept_track(self, track) -> None:
        if track.kind == "audio" and self.track is None:
            self.track = track

    def configure_media(self) -> None:
        """Attach any outgoing media after the incoming transceivers are available."""

    def _accept_channel(self, channel) -> None:
        if channel.label != "oai-events" or self.channel is not None:
            channel.close()
            return
        self.channel = channel
        channel.on("message", self._receive_event)
        channel.on("close", lambda: asyncio.create_task(self.close()))
        self.task = asyncio.create_task(self._run())

    async def _connection_changed(self) -> None:
        if self.peer.connectionState in {"failed", "closed"}:
            await self.close()

    def _receive_event(self, message: str | bytes) -> None:
        try:
            event = json.loads(message)
        except (ValueError, UnicodeError):
            event = None
        if isinstance(event, dict) and event.get("type") == "input_audio_buffer.commit" and not self.commit.is_set():
            self.commit.set()
            self._send("input_audio_buffer.committed", item_id=self.item_id, previous_item_id=None)
        else:
            self._send("error", error={"type": "invalid_request_error", "message": "Expected one audio commit"})

    def _send(self, event_type: str, **fields) -> None:
        if self.channel.readyState == "open":
            self.channel.send(json.dumps({"type": event_type, "event_id": f"event_{uuid4().hex}", **fields}))

    async def _run(self) -> None:
        self._send("session.created", session={"id": self.item_id, "type": self.session_type})
        queue = asyncio.Queue(maxsize=256)
        try:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(self._receive_audio(queue))
                tasks.create_task(self._translate(queue))
        except Exception:
            _LOGGER.exception("RNNT WebRTC session failed")
            self._send(f"{_TRANSCRIPT}.failed", item_id=self.item_id, error={"message": "Speech processing failed"})

    async def _receive_audio(self, queue: asyncio.Queue) -> None:
        resampler = AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)

        async def end_after_commit() -> None:
            await self.commit.wait()
            # RTP media and SCTP events are ordered independently. Drain frames already in flight.
            await asyncio.sleep(_COMMIT_GRACE_SECONDS)

        end = asyncio.create_task(end_after_commit())
        frame = asyncio.create_task(self.track.recv())
        try:
            while True:
                ready, _ = await asyncio.wait((frame, end), return_when=asyncio.FIRST_COMPLETED)
                if frame in ready:
                    for pcm in resampler.resample(frame.result()):
                        queue.put_nowait(pcm.to_ndarray().tobytes())
                    frame = asyncio.create_task(self.track.recv())
                if end in ready:
                    break
        except MediaStreamError:
            pass
        finally:
            end.cancel()
            frame.cancel()
            await asyncio.gather(end, frame, return_exceptions=True)
        for pcm in resampler.resample(None):
            await queue.put(pcm.to_ndarray().tobytes())
        await queue.put(None)

    async def _translate(self, queue: asyncio.Queue) -> str:
        buffer = BufferedAudio()
        token_ids = []
        transcript = ""
        predictor = {}
        while True:
            pcm = await queue.get()
            if pcm is not None:
                self._on_input_audio(pcm)
                buffer.append(pcm)
            while (window := buffer.pop(final=pcm is None)) is not None:
                tokens, predictor = await self._decode_window(window, predictor)
                if tokens:
                    token_ids.extend(tokens)
                    text = self.tokenizer.decode(token_ids)
                    if not text.startswith(transcript):
                        raise RuntimeError("RNNT tokenizer changed an emitted prefix")
                    delta = text[len(transcript) :]
                    transcript = text
                    await self._emit_delta(delta, tokens)
            if pcm is None:
                self._send(f"{_TRANSCRIPT}.completed", item_id=self.item_id, content_index=0, transcript=transcript)
                return transcript

    def _on_input_audio(self, pcm: bytes) -> None:
        """Observe an inbound PCM frame before it is added to the decode buffer."""

    async def _emit_delta(self, delta: str, tokens: list[int]) -> None:
        self._send(f"{_TRANSCRIPT}.delta", item_id=self.item_id, content_index=0, delta=delta, token_ids=tokens)

    async def _decode_window(self, window: AudioWindow, predictor: dict) -> tuple[list[int], dict]:
        raise NotImplementedError


def window_payload(window: AudioWindow, predictor: dict) -> dict:
    return {
        "rnnt_pcm": torch.frombuffer(window.pcm, dtype=torch.int16),
        "rnnt_crop": torch.tensor([window.left_frames, window.body_frames]),
        **predictor,
    }


def split_window_result(payload) -> tuple[list[int], dict]:
    state_keys = ("rnnt_h", "rnnt_c", "rnnt_projection", "rnnt_label", "rnnt_length")
    return payload["rnnt_token_ids"].tolist(), {key: payload[key] for key in state_keys if key in payload}
