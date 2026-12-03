# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numerical and streaming contracts for EasyMagpie v2 alignment."""

import asyncio
import base64
import json
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from easymagpie_vllm_omni.serving_stream import EasyMagpieStreamingSpeechHandler
from easymagpie_vllm_omni.timestamp_weights import ADAPTER_FILE, export_timestamp_adapter
from easymagpie_vllm_omni.timestamps import (
    TIMESTAMP_OUTPUT_KEY,
    TIMESTAMP_ROW_WIDTH,
    TimestampReadout,
    TimestampRecorder,
    WordTimestampLattice,
    timestamp_text,
)
from easymagpie_vllm_omni.tokenizer import EasyMagpieTextTokenizer
from torch import nn
from vllm.sampling_params import RequestOutputKind, SamplingParams


@pytest.mark.unit
@torch.inference_mode()
def test_composed_timestamps_match_full_attention_and_feedback_clock(tmp_path):
    torch.manual_seed(42)
    prior = 0.367
    config = dict(
        acoustic_predictor_type="acoustic_codes_predictor",
        num_attention_heads=12,
        num_key_value_heads=4,
        head_dim=128,
        hybrid_override_pattern="-----*------*",
    )
    readout = TimestampReadout(prior)
    source = tmp_path / "test.timestamps.pt"
    torch.save(dict(state_dict=readout.state_dict(), mode="joint", rank=16, blank_prior=prior), source)
    export_timestamp_adapter(source, tmp_path, config)
    assert config["enable_word_timestamps"]
    assert (tmp_path / ADAPTER_FILE).is_file()
    layers = [
        SimpleNamespace(
            mixer=SimpleNamespace(q_size=1536, kv_size=512, qkv_proj=nn.Identity(), attn=SimpleNamespace())
        )
        for _ in range(13)
    ]
    recorder = TimestampRecorder(
        SimpleNamespace(layers=layers),
        str(tmp_path),
        prior,
        8,
        8,
        SimpleNamespace(frame_stacking_factor=2, codebook_size=100),
    )
    qkv5, qkv12 = torch.randn(7, 20, 128), torch.randn(7, 20, 128)
    metadata = dict(
        easy_timestamps=True,
        request_id="example",
        timestamp_token_map=[0, 0, 1, 1, 1, 1, 2, 1, 1],
        timestamp_words=2,
        _omni_prompt_len=3,
    )
    codes = torch.tensor([[2, 4], [3, 5], [4, 6], [7, 100]])
    active = {"example": {}}
    starts = [0, 3, 4, 5, 6]
    emitted = []
    for offset in starts:
        num = 3 if offset == 0 else 1
        recorder.begin_step(active)
        recorder.plan(
            1,
            num,
            dict(metadata, _omni_num_computed_tokens=offset),
            2 if offset == 0 else offset - 1,
            prefill=offset == 0,
            audio=offset >= 4,
        )
        for layer, source_qkv in ((5, qkv5), (12, qkv12)):
            padded = torch.cat((torch.zeros(1, 20, 128), source_qkv[offset : offset + num]))
            layers[layer].mixer.qkv_proj((padded.reshape(num + 1, 2560), None))
        recorder.lexical[1] = offset in {3, 4}
        step_codes = torch.zeros(num + 1, 2, dtype=torch.long)
        if offset >= 4:
            step_codes[1] = codes[offset - 3]
        row = recorder.outputs(step_codes, speech_delay=3)[1]
        if offset >= 4:
            emitted.append(row)
        else:
            assert row[0] == -1

    q5 = qkv5[:, [3, 4, 5, 10, 11]].transpose(0, 1)
    k5 = qkv5[:, [13, 13, 13, 15, 15]].transpose(0, 1)
    positions = torch.arange(len(q5[0]))
    full5 = (
        ((q5 @ k5.transpose(1, 2)) / math.sqrt(128))
        .masked_fill(positions[None] > positions[:, None], -torch.inf)
        .softmax(-1)
    )
    ownership = torch.zeros(7, 2)
    ownership[1:4] = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    reader = full5.sum(0)[[2, 3]] @ ownership
    reader = reader / reader.sum(-1, keepdim=True)
    q12 = qkv12[4:, 0]
    k12 = qkv12[:, 12]
    normalized = F.layer_norm(q12, (128,))
    logits = q12 @ k12.T / math.sqrt(128)
    logits += readout.query_projection(normalized) @ readout.project_key(k12).T / 4
    b = logits.masked_fill(positions[None] > positions[4:, None], -torch.inf).softmax(-1)[:, [3, 4]]
    evidence = b @ reader
    mass = evidence.sum(-1, keepdim=True)
    p_words = evidence / mass
    p_phone = b / b.sum(-1, keepdim=True)
    entropy = -(p_phone * p_phone.log()).sum(-1, keepdim=True)
    stats = torch.cat((mass.log() / 5, (1 - mass).log() / 5, p_words.amax(-1, keepdim=True), entropy), -1)
    difference = normalized - torch.cat((normalized[:1], normalized[:-1]))
    blank = (math.log(prior) + readout.blank_gate(torch.cat((normalized, difference, stats), -1))).sigmoid()
    expected = torch.cat((blank, (1 - blank) * p_words), -1)
    emitted = torch.stack(emitted)
    torch.testing.assert_close(emitted[:, :2], torch.tensor([[0.0, 2.0], [1.0, 2.0], [2.0, 1.0]]))
    torch.testing.assert_close(emitted[:, 2:5], expected)
    recorder.begin_step({})
    assert not recorder.requests
    assert recorder.outputs(codes, speech_delay=3) is None


@pytest.mark.unit
def test_text_mapping_preserves_word_occurrences_and_cross_word_tokens():
    class Tokenizer:
        enabled = False

        @staticmethod
        def base_tokenizer(*_, **__):
            return dict(input_ids=[5, 6], offset_mapping=[(0, 5), (5, 7)])

    tokens, words, mapping = timestamp_text(Tokenizer(), "run run")
    assert tokens == [5, 6]
    assert words == ["run", "run"]
    assert mapping == [0, 0, 0.75, 0, 1, 0.25, 1, 1, 1.0]


@pytest.mark.unit
def test_lattice_tracks_prefixes_and_ignores_duplicate_and_control_only_frames():
    lattice = WordTimestampLattice(["one", "two"], 80.0, 2)
    rows = torch.zeros(4, TIMESTAMP_ROW_WIDTH)
    rows[:, :5] = torch.tensor(
        [[-1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.1, 0.9, 0.0], [1.0, 1.0, 0.1, 0.1, 0.8], [2.0, 0.0, 0.9, 0.1, 0.0]]
    )
    lattice.observe(rows[:2])
    assert lattice.snapshot(final=False) == [{"word": "one", "start_ms": 0, "end_ms": 80}]
    lattice.observe(rows)
    assert lattice.snapshot(final=True) == [
        {"word": "one", "start_ms": 0, "end_ms": 80},
        {"word": "two", "start_ms": 80, "end_ms": 120},
    ]
    assert len(lattice.back) == 2


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("drop_emission", [False, True])
async def test_word_timestamps_websocket_preserves_pcm_and_serves_a_live_snapshot(drop_emission):
    first_audio = asyncio.Event()
    snapshot_sent = asyncio.Event()
    pcm = bytes(range(160))  # 80 ms at 1000 Hz, mono s16le.

    class Socket:
        def __init__(self):
            self.input = iter(
                [
                    {
                        "type": "session.config",
                        "stream_audio": True,
                        "response_format": "pcm",
                        "word_timestamps": True,
                    },
                    {"type": "input.text", "text": "one two"},
                    {"type": "input.done"},
                ]
            )
            self.messages = []
            self.requested = False

        async def accept(self):
            pass

        async def receive_text(self):
            event = next(self.input, None)
            if event is not None:
                return json.dumps(event)
            if not self.requested:
                await first_audio.wait()
                self.requested = True
                return '{"type":"timestamps.request"}'
            await asyncio.Future()

        async def send_json(self, payload):
            self.messages.append(payload)
            if payload["type"] == "audio.chunk" and payload["audio_b64"]:
                first_audio.set()
            elif payload["type"] == "audio.timestamps":
                snapshot_sent.set()

    class Engine:
        default_sampling_params_list = [
            SamplingParams(max_tokens=12, output_kind=RequestOutputKind.DELTA),
            SamplingParams(max_tokens=12, output_kind=RequestOutputKind.DELTA),
        ]

        def generate(self, *, prompt, output_modalities, **_):
            assert output_modalities == ["latent", "audio"]

            async def outputs():
                async for index, chunk in _enumerate_async(prompt):
                    if index == 0:
                        info = chunk.prompt["additional_information"]
                        assert info["easy_timestamps"] and info["timestamp_words"] == 2
                    payload = {}
                    if index in {0, 1} and not (drop_emission and index == 1):
                        row = torch.zeros(1, TIMESTAMP_ROW_WIDTH)
                        row[0, :3] = torch.tensor([index, 1, 0.1])
                        row[0, 3 + index] = 0.9
                        payload[TIMESTAMP_OUTPUT_KEY] = row
                    yield SimpleNamespace(
                        stage_id=0,
                        outputs=[SimpleNamespace(token_ids=[0], finish_reason="length", multimodal_output=payload)],
                    )
                    if index < 2:
                        yield SimpleNamespace(stage_id=1)
                    if index == 0:
                        await snapshot_sent.wait()

            return outputs()

        async def abort(self, _request_id):
            raise AssertionError("completed timestamp stream must not abort")

    class BaseTokenizer:
        def __call__(self, _text, **_):
            return {"input_ids": [1, 2], "offset_mapping": [(0, 3), (4, 7)]}

    class Service:
        _tts_model_type = "easymagpie"
        engine_client = Engine()

        @staticmethod
        def _get_tts_adapter():
            return SimpleNamespace(
                build_streaming_spec=lambda _: SimpleNamespace(
                    prefill_prompt={"prompt_token_ids": [0], "additional_information": {}},
                    tokenizer=EasyMagpieTextTokenizer(BaseTokenizer(), text_vocab_size=10),
                    word_timestamps=True,
                    text_prefill_num=0,
                    text_eos_id=9,
                    sample_rate=1000,
                    frame_ms=80.0,
                    frame_stacking=1,
                )
            )

        @staticmethod
        async def _generate_pcm_chunks(generator, _request_id):
            async for row in generator:
                assert row.stage_id == 1
                yield pcm

    socket = Socket()
    await asyncio.wait_for(EasyMagpieStreamingSpeechHandler(Service()).handle_session(socket), 5)
    snapshot = next(event for event in socket.messages if event["type"] == "audio.timestamps")
    assert snapshot["version"] == 1 and snapshot["generated_ms"] == snapshot["delivered_ms"] == 80
    assert snapshot["timestamps"] == [{"word": "one", "start_ms": 0, "end_ms": 80}]
    chunks = [event for event in socket.messages if event["type"] == "audio.chunk"]
    assert b"".join(base64.b64decode(chunk["audio_b64"]) for chunk in chunks) == pcm * 2
    assert chunks[-1]["audio_b64"] == ""
    assert chunks[-1]["timestamp_status"] == ("incomplete" if drop_emission else "complete")
    if drop_emission:
        assert chunks[-1]["timestamps"] is None
    else:
        assert chunks[-1]["timestamps"][-1] == {"word": "two", "start_ms": 80, "end_ms": 160}
    assert socket.messages[-2]["type"] == "audio.done"
    assert socket.messages[-1]["type"] == "session.done"


async def _enumerate_async(iterable):
    index = 0
    async for value in iterable:
        yield index, value
        index += 1
