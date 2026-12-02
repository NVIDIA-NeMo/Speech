# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in native-delay and codec-prefix sender; regular sender stays unchanged."""
from __future__ import annotations

import torch
from easymagpie_vllm_omni.stage_processors import (
    _SENDER_FASTPATH,
    Any,
    CodesStruct,
    Mapping,
    MetaStruct,
    OmniPayload,
    OmniPayloadStruct,
    _extract_last_frame,
    _is_true_request_finish,
    _persistent_list_state,
    _persistent_state,
    _resolve_speech_delay,
    deserialize_additional_information,
)


def talker2code2wav_async_chunk(
    transfer_manager: Any,
    multimodal_output: OmniPayload | dict[str, Any] | None,
    request: Any,
    is_finished: bool = False,
) -> OmniPayloadStruct | None:
    """Emit newly generated time-major codec rows to the stateful native codec.

    ``multimodal_output`` must retain this name because the transfer adapter
    passes it by keyword.
    """
    request_id = request.external_req_id
    finished = bool(is_finished or request.is_finished())
    if _SENDER_FASTPATH:
        info = None  # read lazily: only a finish and a request's first frame need it
        reset_codec = finished and bool(
            deserialize_additional_information(getattr(request, "additional_information", None)).get(
                "reset_codec_on_segment", False
            )
        )
    else:
        info = deserialize_additional_information(getattr(request, "additional_information", None))
        reset_codec = finished and bool(info.get("reset_codec_on_segment", False))

    if isinstance(multimodal_output, Mapping):
        frame = _extract_last_frame(multimodal_output)
        # Keep the terminal control row so the codec can retain any valid subframe before it.
        delay_state = _persistent_state(transfer_manager, "_emp_request_speech_delay")
        if request_id not in delay_state:
            base_speech_delay = _resolve_speech_delay(transfer_manager)
            if info is None:
                info = deserialize_additional_information(getattr(request, "additional_information", None))
            text_prefill_num = int(info.get("text_prefill_num", 0) or 0)
            if not 0 <= text_prefill_num <= base_speech_delay:
                raise ValueError(
                    f"Invalid EasyMagpie text_prefill_num={text_prefill_num} for speech delay {base_speech_delay}"
                )
            # User-audio prefill can consume all five speech-delay steps even
            # when the ordinary text-only prefix contains only four rows.
            # Subtract the completed warmup, not just the text prefix, so the
            # first real speech frame is retained.
            audio_warmup_steps = int(info.get("audio_warmup_steps", text_prefill_num))
            if not text_prefill_num <= audio_warmup_steps <= base_speech_delay:
                raise ValueError("audio_warmup_steps must lie between text_prefill_num and streaming_speech_delay")
            delay_state[request_id] = base_speech_delay - audio_warmup_steps
        speech_delay = delay_state[request_id]

        # Count actual predicted code frames across segment stops. The prefill
        # callback has no frame and must not consume one of the remaining warm-up
        # positions.
        seen_state = _persistent_state(transfer_manager, "_emp_seen_frames")
        _ = seen_state[request_id]
        is_warmup = False
        if frame is not None:
            seen_state[request_id] += 1
            frame_index = seen_state[request_id]
            is_warmup = speech_delay > 0 and frame_index <= speech_delay
        # Accumulate real frames into a request-persistent buffer. The framework's
        # per-segment buffer can reset; this one keeps the acoustic stream
        # continuous regardless of how the text was chunked.
        frame_buffer = _persistent_list_state(transfer_manager, "_emp_frame_buffer")
        if frame is not None and not is_warmup:
            # ``multimodal_output`` is already a CPU snapshot. Keep it as a
            # tensor so codec chunks can be assembled with a single stack
            # instead of a Python list round-trip.
            if (
                _SENDER_FASTPATH
                and frame.ndim == 1
                and frame.dtype == torch.long
                and not frame.is_cuda
                and frame.is_contiguous()
            ):
                frame_row = frame
            else:
                frame_row = frame.detach().to(device="cpu", dtype=torch.long).reshape(-1).contiguous()
            prefix_frames, silence = _codec_prefix_config(transfer_manager)
            if prefix_frames:
                prefix_done = _persistent_state(transfer_manager, "_emp_codec_prefix_done")
                if not prefix_done[request_id]:
                    if silence.numel() != frame_row.numel():
                        raise ValueError("codec silence codes do not match the generated codebook count")
                    for _ in range(prefix_frames):
                        frame_buffer[request_id].append(silence)
                        transfer_manager.code_prompt_token_ids[request_id].append(silence)
                    prefix_done[request_id] = 1
            frame_buffer[request_id].append(frame_row)
            # Keep the framework buffer populated too (some connector bookkeeping
            # counts active requests by its non-empty per-request lists).
            transfer_manager.code_prompt_token_ids[request_id].append(frame_row)
    elif not finished:
        return None

    cached_cfg = getattr(transfer_manager, "_emp_chunk_cfg", None) if _SENDER_FASTPATH else None
    if cached_cfg is not None:
        chunk_size, startup_chunk_sizes = cached_cfg
    else:
        connector = getattr(transfer_manager, "connector", None)
        raw_cfg = getattr(connector, "config", {}) or {}
        cfg = raw_cfg.get("extra", raw_cfg) if isinstance(raw_cfg, dict) else {}
        chunk_size = int(cfg.get("codec_chunk_frames", 25))
        raw_startup_chunks = cfg.get("codec_startup_chunk_frames", [])
        if not isinstance(raw_startup_chunks, (list, tuple)):
            raise ValueError(
                "Invalid EasyMagpie codec chunk config: codec_startup_chunk_frames "
                f"must be a list, got {type(raw_startup_chunks).__name__}"
            )
        startup_chunk_sizes = [int(value) for value in raw_startup_chunks]
        if chunk_size <= 0 or any(value <= 0 for value in startup_chunk_sizes):
            raise ValueError(
                f"Invalid EasyMagpie codec chunk config: codec_chunk_frames={chunk_size}, "
                f"codec_startup_chunk_frames={startup_chunk_sizes}"
            )
        if _SENDER_FASTPATH:
            transfer_manager._emp_chunk_cfg = (chunk_size, startup_chunk_sizes)

    # Track one absolute emission high-water mark across resumable text
    # segments so repeated segment-finish notifications cannot duplicate frames.
    frame_buffer = _persistent_list_state(transfer_manager, "_emp_frame_buffer")
    buffer = frame_buffer[request_id]
    base_state = _persistent_state(transfer_manager, "_emp_frame_buffer_base")
    base_index = base_state[request_id]
    length = base_index + len(buffer)

    emitted_state = _persistent_state(transfer_manager, "_emp_emitted_frames")
    emitted = emitted_state[request_id]
    emitted_chunks_state = _persistent_state(transfer_manager, "_emp_emitted_chunks")
    emitted_chunks = emitted_chunks_state[request_id]

    true_finished = _is_true_request_finish(request) or reset_codec

    def _cleanup() -> None:
        emitted_state.pop(request_id, None)
        emitted_chunks_state.pop(request_id, None)
        _persistent_state(transfer_manager, "_emp_seen_frames").pop(request_id, None)
        _persistent_state(transfer_manager, "_emp_request_speech_delay").pop(request_id, None)
        base_state.pop(request_id, None)
        frame_buffer.pop(request_id, None)
        prefix_done = getattr(transfer_manager, "_emp_codec_prefix_done", None)
        if prefix_done is not None:
            prefix_done.pop(request_id, None)

    if length <= 0:
        if finished:
            if true_finished:
                _cleanup()
            return OmniPayloadStruct(
                codes=CodesStruct(audio=torch.empty(0, dtype=torch.long)),
                meta=MetaStruct(
                    finished=torch.tensor(True, dtype=torch.bool),
                    codec_streaming=not reset_codec,
                ),
            )
        return None

    pending = length - emitted
    if pending <= 0:
        # Nothing new to emit. Never re-emit already-sent frames. Dialogue
        # boundaries still carry a reset marker to the codec scheduler.
        if true_finished:
            _cleanup()
        if reset_codec:
            return OmniPayloadStruct(meta=MetaStruct(codec_streaming=False))
        return None

    # Startup targets ramp independently from the steady codec chunk size.
    target = startup_chunk_sizes[emitted_chunks] if emitted_chunks < len(startup_chunk_sizes) else chunk_size
    # A resumable segment stop is not an audio flush: retain a partial body
    # across text-input segments so steady codec chunks keep one logical size.
    # Only the terminal request finish may emit a short final tail.
    if not true_finished and pending < target:
        return None
    context_length = pending if true_finished else min(pending, target)

    new_end = emitted + context_length
    relative_start = emitted - base_index
    relative_end = new_end - base_index
    code_predictor_codes = torch.stack(buffer[relative_start:relative_end], dim=0).contiguous()

    emitted_state[request_id] = new_end
    emitted_chunks_state[request_id] += 1
    drop = new_end - base_index
    if drop > 0:
        del buffer[:drop]
        base_state[request_id] = new_end
    if true_finished:
        _cleanup()

    return OmniPayloadStruct(
        codes=CodesStruct(audio=code_predictor_codes),
        meta=MetaStruct(
            left_context_size=0,
            finished=torch.tensor(finished, dtype=torch.bool),
            codec_streaming=not reset_codec,
        ),
    )


def _codec_prefix_config(transfer_manager):
    cached = getattr(transfer_manager, "_emp_codec_prefix_cfg", None)
    if cached is not None:
        return cached
    connector = getattr(transfer_manager, "connector", None)
    raw = getattr(connector, "config", {}) or {}
    config = raw.get("extra", raw) if isinstance(raw, dict) else {}
    frames = int(config.get("codec_warmup_frames", 0))
    if not 0 <= frames <= 64:
        raise ValueError("codec_warmup_frames must be between 0 and 64")
    silence = None
    if frames:
        silence = torch.as_tensor(config.get("codec_silence_codes", []), dtype=torch.long).contiguous()
        if silence.ndim != 1 or not silence.numel() or bool(silence.lt(0).any()):
            raise ValueError("codec warm-up requires a vector of valid silence codes")
    transfer_manager._emp_codec_prefix_cfg = (frames, silence)
    return frames, silence
