# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sender fast path must return exactly what the reference path returns, call for call."""
from __future__ import annotations

import random
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
from easymagpie_vllm_omni import stage_processors
from easymagpie_vllm_omni.config import NO_AUDIO_FRAME
from easymagpie_vllm_omni.stage_processors import talker2code2wav_async_chunk


class _Request:
    def __init__(self, name: str):
        self.external_req_id = name
        self.finished = False
        self.resumable = True

    def is_finished(self):
        return self.finished


def _manager(chunk: int, startup: list[int], delay: int):
    return SimpleNamespace(
        config=SimpleNamespace(hf_config=SimpleNamespace(streaming_speech_delay=delay)),
        connector=SimpleNamespace(
            config={"extra": {"codec_chunk_frames": chunk, "codec_startup_chunk_frames": startup}}
        ),
        code_prompt_token_ids=defaultdict(list),
    )


def _output(kind: str, value: int):
    if kind == "sentinel":
        return {"audio_codes": torch.full((1, 3), NO_AUDIO_FRAME, dtype=torch.long)}
    if kind == "int32":
        return {"audio_codes": torch.tensor([[value, value + 1, value + 2]], dtype=torch.int32)}
    if kind == "flat":
        return {"audio_codes": torch.tensor([value, value + 1, value + 2], dtype=torch.long)}
    if kind == "nested":
        return {"codes": {"audio": torch.tensor([[7, 7, 7], [value, value + 1, value + 2]], dtype=torch.long)}}
    if kind == "none":
        return None
    return {"audio_codes": torch.tensor([[value, value + 1, value + 2]], dtype=torch.long)}


def _script(seed: int, steps: int = 260):
    rng = random.Random(seed)
    calls = []
    for step in range(steps):
        request = rng.choice(["a", "b", "c"])
        kind = rng.choices(["frame", "sentinel", "int32", "flat", "nested", "none"], [60, 14, 6, 6, 6, 8])[0]
        segment_flush = rng.random() < 0.18
        calls.append((request, kind, step * 3, segment_flush))
    calls += [(name, "none", 0, "terminal") for name in ("a", "b", "c")]
    return calls


def _run(fastpath: bool, calls, chunk: int, startup: list[int], delay: int, monkeypatch):
    monkeypatch.setattr(stage_processors, "_SENDER_FASTPATH", fastpath)
    manager = _manager(chunk, startup, delay)
    requests = {name: _Request(name) for name in ("a", "b", "c")}
    results = []
    for name, kind, value, flush in calls:
        request = requests[name]
        if flush == "terminal":
            request.resumable, request.finished = False, True
            payload = talker2code2wav_async_chunk(manager, None, request, is_finished=True)
        else:
            request.finished = bool(flush)
            payload = talker2code2wav_async_chunk(manager, _output(kind, value), request, is_finished=bool(flush))
        if payload is None:
            results.append(None)
        else:
            codes = payload.codes.audio if payload.codes is not None and payload.codes.audio is not None else None
            results.append(
                (
                    None if codes is None else codes.tolist(),
                    (
                        None
                        if payload.meta is None
                        else bool(payload.meta.finished) if payload.meta.finished is not None else None
                    ),
                    None if payload.meta is None else payload.meta.codec_streaming,
                    None if payload.meta is None else payload.meta.left_context_size,
                )
            )
    state = {
        key: dict(getattr(manager, key))
        for key in (
            "_emp_seen_frames",
            "_emp_request_speech_delay",
            "_emp_emitted_frames",
            "_emp_emitted_chunks",
            "_emp_frame_buffer_base",
        )
        if hasattr(manager, key)
    }
    state["buffer"] = {k: [row.tolist() for row in v] for k, v in getattr(manager, "_emp_frame_buffer", {}).items()}
    state["framework"] = {k: [row.tolist() for row in v] for k, v in manager.code_prompt_token_ids.items()}
    return results, state


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize(("chunk", "startup", "delay"), [(3, [2, 2], 2), (8, [6, 6], 5), (2, [], 0)])
def test_fastpath_matches_the_reference_path(seed, chunk, startup, delay, monkeypatch):
    calls = _script(seed)
    reference = _run(False, calls, chunk, startup, delay, monkeypatch)
    fast = _run(True, calls, chunk, startup, delay, monkeypatch)
    assert fast[0] == reference[0]
    assert fast[1] == reference[1]
    assert any(item is not None for item in reference[0])  # the script really emits chunks


def test_fastpath_parses_the_connector_config_once(monkeypatch):
    monkeypatch.setattr(stage_processors, "_SENDER_FASTPATH", True)
    manager = _manager(3, [2], 0)
    request = _Request("a")
    talker2code2wav_async_chunk(manager, _output("frame", 1), request)
    assert manager._emp_chunk_cfg == (3, [2])
    manager.connector = None  # a second parse would now see no config and fall back to the 25-frame default
    talker2code2wav_async_chunk(manager, _output("frame", 2), request)
    assert manager._emp_chunk_cfg == (3, [2])
