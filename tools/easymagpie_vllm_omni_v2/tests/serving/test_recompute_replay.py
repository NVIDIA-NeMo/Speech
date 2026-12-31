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
"""Recompute of a preempted request: replay rebuilds exactly the inputs each decode row consumed.

vLLM recomputes a preempted request from position 0 as one prefill over prompt + generated tokens. These tests
drive the real ``preprocess`` with a runner-like state merge: a request is prefilled and decoded step by step
(recording what every row consumed), then recomputed in one span or in chunks, and every replayed row must equal its
original decode row bit for bit, the predictor must be fed the codes each row sampled, and the next real decode row
must equal the one an unpreempted request would build.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from easymagpie_vllm_omni.config import NO_AUDIO_FRAME
from easymagpie_vllm_omni.easymagpie import EasyMagpieTTSForConditionalGeneration as Model
from easymagpie_vllm_omni.runner import EasyMagpieGPUARModelRunner
from test_cfg_synthesis import _predictor
from torch import nn
from vllm.config import CUDAGraphMode
from vllm_omni.worker.gpu_ar_model_runner import GPUARModelRunner

ROWS = 40
PROMPT = 3
MASK = 15
# Phoneme opens at decode step 1 (BOS), audio at step 2 (BOS); phoneme EOS is predicted at step 4.
PHONEMES_DELAY, SPEECH_DELAY, PHONEME_EOS_STEP = 1, 2, 4


@pytest.mark.parametrize("decoded", [0, 1, 2, 3, 5, 8])
def test_recompute_replays_every_decode_row_and_builds_the_next_row_like_an_unpreempted_step(decoded: int) -> None:
    """Verify one recompute span equals the original rows and continues exactly like decode.

    Preemption points cover: right after prefill, before and at the phoneme and audio delays, and after phoneme EOS.

    Args:
        decoded: Decode rows processed before preemption.
    """
    model, info = _model(), _request()
    trace = _decode(model, info, decoded)
    reference = _next_decode_row(model, copy.deepcopy(info))

    replay = _recompute(model, info, [PROMPT + decoded + 1], start=5)

    _assert_replay(model, replay, trace, reference)
    assert info["_replay_until"] is None and info["_replay_skip_postprocess"] is None
    assert info["_processed_end"] == PROMPT + decoded + 1


@pytest.mark.parametrize(
    "chunks", [[1] * 12, [2, 2, 3, 5], [PROMPT, 1, 8], [PROMPT + 1, 7, 1], [5, 6, 1], [11, 1], [1, 11]]
)
def test_chunked_recompute_equals_one_span_and_keeps_feedback_until_the_next_row(chunks: list[int]) -> None:
    """Verify recompute is chunk-invariant, including one-row chunks that run as decode-shaped batches.

    Args:
        chunks: Span sizes of the recompute, summing to prompt + decoded rows + 1.
    """
    model, info = _model(), _request()
    trace = _decode(model, info, 8)
    reference = _next_decode_row(model, copy.deepcopy(info))
    feedback = (info["gpu_state"]["last_audio_codes"], info["gpu_state"]["last_phoneme_token"])

    replay = _recompute(model, info, chunks, start=3, feedback=feedback)

    _assert_replay(model, replay, trace, reference)


def test_one_row_recompute_chunks_through_the_batched_decode_hook_equal_the_original_rows() -> None:
    """Verify one-row recompute chunks past the prompt replay through ``preprocess_decode_batch``.

    The runner sends every one-token row past the prompt to the batched decode hook, next to ordinary decode rows of
    other requests; those rows must stay exactly as a lone decode step builds them.
    """
    model, info, other = _model(), _request(), _request()
    trace = _decode(model, info, 5)
    _decode(model, other, 2)
    reference = _next_decode_row(model, copy.deepcopy(info))
    other_reference = _next_decode_row(model, copy.deepcopy(other))
    target = info["_processed_end"]
    _run(model, info, 0, PROMPT, start=0)

    for position in range(PROMPT, target + 1):
        model.preprocess_batch()
        infos = [
            dict(info, _omni_num_computed_tokens=position, _omni_prompt_len=PROMPT, _omni_is_prefill=False),
            dict(
                other,
                _omni_num_computed_tokens=other["_processed_end"],
                _omni_prompt_len=PROMPT,
                _omni_is_prefill=False,
            ),
        ]
        _, embeds, updates = model.preprocess_decode_batch(
            input_ids=torch.zeros(ROWS, dtype=torch.long)[10:12], req_infos=infos
        )
        _merge(info, updates[0])
        assert embeds.shape == (2, 4) and len(updates) == 2
        assert _live(_fields(model, 11)) == _live(other_reference["fields"])
        assert torch.equal(_embedding(model, 11), other_reference["embedding"])
        assert _decode_state(updates[1]) == other_reference["state"]
        assert not bool(model._dec_forced[11])
        if position < target:
            original = trace[position - PROMPT]
            assert bool(model._dec_forced[10]) and model._replay_final_rows == []
            assert _fields(model, 10) == original["fields"]
            assert torch.equal(_embedding(model, 10), original["embedding"])
            assert torch.equal(model._dec_forced_codes[10], original["sampled"])
            assert info["_replay_skip_postprocess"] is True
        else:
            assert not bool(model._dec_forced[10]) and model._replay_final_rows == [10]
            assert _live(_fields(model, 10)) == _live(reference["fields"])
            assert torch.equal(_embedding(model, 10), reference["embedding"])
            assert _decode_state(updates[0]) == reference["state"]
            assert info["_replay_until"] is None and info["_replay_skip_postprocess"] is None


def test_second_preemption_replays_rows_decoded_after_the_first_recompute() -> None:
    """Verify history keeps growing after a recompute, so a later preemption replays everything again."""
    model, info = _model(), _request()
    trace = _decode(model, info, 4)
    first = _recompute(model, info, [PROMPT + 5], start=0)
    final = first["final"]
    final["sampled"] = _feedback(info, model, final["row"], step=4)
    trace.append(final)
    trace += _decode(model, info, 3, step=5)
    reference = _next_decode_row(model, copy.deepcopy(info))

    replay = _recompute(model, info, [2, PROMPT + 7], start=7)

    _assert_replay(model, replay, trace, reference)


def test_streaming_session_rows_after_the_initial_prompt_replay_from_history() -> None:
    """Verify session rows that vLLM labels as prefill (grown prompt) are recorded and replayed."""
    model, info = _model(), _request(text_token=[])
    trace = _decode(model, info, 6, prompt_len=PROMPT + 6)
    reference = _next_decode_row(model, copy.deepcopy(info), prompt_len=PROMPT + 7)

    replay = _recompute(model, info, [4, PROMPT + 3], start=2, prompt_len=PROMPT + 7)

    _assert_replay(model, replay, trace, reference)


def test_reprocessing_without_preemption_keeps_the_normal_decode_path() -> None:
    """Verify a re-processed position (async rollback) is not mistaken for a recompute."""
    model, info = _model(), _request()
    _decode(model, info, 5)
    reference = _next_decode_row(model, copy.deepcopy(info), position=PROMPT + 3)

    _run(model, info, PROMPT + 3, 1, start=9)

    assert _live(_fields(model, 9)) == _live(reference["fields"])
    assert not model._dec_forced.any() and model._replay_final_rows == []
    assert info.get("_replay_until") is None


def test_recompute_postprocess_keeps_feedback_until_the_span_reaches_the_next_row() -> None:
    """Verify a recompute chunk ending on a replayed row returns the request's unchanged feedback."""
    model, info = _model(), _request()
    _decode(model, info, 4)
    before = (info["gpu_state"]["last_audio_codes"], info["gpu_state"]["last_phoneme_token"])
    _run(model, info, 0, 5, start=0)
    kept = model.postprocess(torch.zeros(ROWS, 4)[0:5], multimodal_outputs=None, **info)
    assert kept["gpu_state"]["last_audio_codes"] is before[0] and kept["gpu_state"]["last_phoneme_token"] is before[1]
    _run(model, info, 5, PROMPT + 5 - 5, start=0)
    assert info["_replay_skip_postprocess"] is None


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda info: info["gpu_state"].pop("decode_history"), "recorded"),
        (lambda info: info.update(decode_history_rows=1), "recorded"),
        (lambda info: info.pop("decode_history_base"), "not recorded"),
        (lambda info: info.update(decode_history_replayable=False), "not recorded"),
    ],
)
def test_recompute_without_a_complete_history_fails_loudly(damage: Any, message: str) -> None:
    """Verify a recompute that cannot rebuild the state raises instead of producing embeddings.

    Args:
        damage: Mutation removing part of the recorded state.
        message: Expected error fragment.
    """
    model, info = _model(), _request()
    _decode(model, info, 3)
    damage(info)
    with pytest.raises(ValueError, match=message):
        _run(model, info, 0, PROMPT + 4)


@pytest.mark.parametrize("chunks", [[PROMPT], [1, PROMPT - 1]])
def test_request_preempted_inside_its_prompt_restarts_the_prefill(chunks: list[int]) -> None:
    """Verify a request preempted before its prompt completed is prefilled again instead of replayed.

    Args:
        chunks: Span sizes of the restarted prefill.
    """
    model, info = _model(), _request()
    _run(model, info, 0, PROMPT - 1)  # chunked prefill: the prompt is incomplete when the request is preempted

    position, rows = 0, []
    for size in chunks:
        embeds, _ = _run(model, info, position, size)
        rows.append(embeds.clone())
        position += size

    assert torch.equal(torch.cat(rows), model._build_prefill_embeds(None, {}))
    assert info["decode_history_base"] == PROMPT and info["_processed_end"] == PROMPT
    assert info.get("_replay_until") is None


def test_later_prefill_turn_marks_the_request_as_not_replayable() -> None:
    """Verify a prefill turn after decode rows (not recorded) disables recompute for the request."""
    model, info = _model(), _request()
    _decode(model, info, 2)
    model._is_user_audio_prefill_chunk = lambda **kwargs: True
    model._build_user_audio_prefill_chunk = lambda **kwargs: torch.zeros(kwargs["span_len"], 4)
    _run(model, info, PROMPT + 2, 2, prompt_len=PROMPT + 4, prefill=True)
    assert info["decode_history_replayable"] is False


def test_history_is_written_in_place_and_reallocated_only_when_full() -> None:
    """Verify recording does not copy the history every step and grows it when the model length is exceeded."""
    model, info = _model(), _request()
    model.max_model_len = PROMPT + 2
    _decode(model, info, 1)
    history = info["gpu_state"]["decode_history"]
    update = _decode_step(model, info, 1)
    assert "decode_history" not in update.get("gpu_state", {}) and info["gpu_state"]["decode_history"] is history
    update = _decode_step(model, info, 2)
    assert "decode_history" in update["gpu_state"] and info["gpu_state"]["decode_history"].shape[0] == 3
    assert torch.equal(info["gpu_state"]["decode_history"][:2], history[:2])


def test_v2_predictor_feeds_recorded_codes_for_replayed_rows() -> None:
    """Verify replayed rows feed their recorded codes to the next block while other rows keep sampling."""
    logits = torch.zeros(3, 1, 4)
    logits[:, 0, 1] = 10.0
    predictor, _, embedder = _predictor([logits, logits])
    forced = torch.tensor([False, True, False])
    forced_codes = torch.tensor([[0, 0], [2, 3], [0, 0]])
    codes = predictor.generate_codes(
        torch.zeros(3, 2),
        positions=torch.zeros(3, dtype=torch.long),
        predict=torch.tensor([True, False, False]),
        temperature=0.0,
        forced=forced,
        forced_codes=forced_codes,
    )
    assert embedder.inputs[0].flatten().tolist() == [1, 2, 8]
    assert codes.tolist() == [[1, 1], [2, 3], [8, 8]]


def test_v2_predictor_advance_feeds_recorded_codes_instead_of_mask() -> None:
    """Verify a pure-prefill advance rebuilds replayed rows' caches with their recorded codes."""
    predictor, _, embedder = _predictor([torch.zeros(3, 1, 4)] * 2)
    predictor.advance(
        torch.zeros(3, 2),
        positions=torch.zeros(3, dtype=torch.long),
        forced=torch.tensor([True, False, True]),
        forced_codes=torch.tensor([[5, 6], [0, 0], [1, 2]]),
    )
    assert embedder.inputs[0].flatten().tolist() == [5, 8, 1]


def test_forward_predicts_the_next_row_and_silences_replayed_rows() -> None:
    """Verify forward assembles replayed rows, predicts the recompute's next row, and masks replayed outputs.

    Rows: 0 prompt, 1-3 replayed (row 3 predicted when first decoded), 4 the next real row, 5 another request's decode.
    """
    model = _forward_model()
    model.begin_preprocess_step(6)
    model._dec_forced[1:4] = True
    model._dec_forced_codes[1:4] = torch.tensor([[8, 8], [8, 8], [2, 2]])
    model._replay_forced_rows, model._replay_final_rows = [1, 2, 3], [4]
    model._dec_audio_valid[3:6] = 1
    model._dec_audio_codes[:, 0] = torch.tensor([0, 1, 2, 1, 2, 1])  # embeds as the code sum
    model._get_query_dispatch = lambda: (torch.tensor([5]), 1, torch.tensor([4]))
    with torch.inference_mode():
        model.forward(torch.zeros(6, dtype=torch.long), positions=torch.arange(6), inputs_embeds=torch.zeros(6, 2))
    assert model.backbone.inputs[:, 0].tolist() == [0.0, 0.0, 0.0, 1.0, 2.0, 1.0]
    assert model.code_predictor.audio_embedder.inputs[0].flatten().tolist() == [8, 8, 8, 2, 7, 7]
    silent = [NO_AUDIO_FRAME, NO_AUDIO_FRAME]
    assert model._out_codes.tolist() == [silent, silent, silent, silent, [7, 7], [7, 7]]
    assert model._sample_stop.tolist() == [False, False, False, False, True, True]


def test_decode_shaped_batch_silences_a_one_row_recompute_chunk() -> None:
    """Verify a one-row recompute chunk in a decode-shaped (graph) batch emits no frame and no stop.

    Every row of a decode-shaped batch is assembled and predicted; only the graph-safe forced flags tell
    the replayed row 0 apart from the real decode row 1.
    """
    model = _forward_model()
    model.begin_preprocess_step(6)
    model._dec_forced[0] = True
    model._dec_forced_codes[0] = torch.tensor([2, 2])
    model._dec_audio_valid[:2] = 1
    model._get_query_dispatch = lambda: (None, 0, None)
    with torch.inference_mode():
        model.forward(torch.zeros(6, dtype=torch.long), positions=torch.arange(6))
    assert model.code_predictor.audio_embedder.inputs[0].flatten().tolist()[:2] == [2, 7]
    assert model._out_codes[:2].tolist() == [[NO_AUDIO_FRAME, NO_AUDIO_FRAME], [7, 7]]
    assert model._sample_stop[:2].tolist() == [False, True]


@pytest.mark.parametrize("runner_cls", [GPUARModelRunner, EasyMagpieGPUARModelRunner])
def test_runner_resets_recompute_rows_before_requests_preprocess(runner_cls: type) -> None:
    """Verify the batch preprocess hook of both runners clears last step's recompute rows.

    The non-CFG profiles run the stock runner, so the reset rides on its per-step model hook.

    Args:
        runner_cls: Runner of the non-CFG (stock) or the CFG profiles.
    """
    model, info = _model(), _request()
    _decode(model, info, 3)
    _run(model, info, 0, PROMPT + 2, start=0)  # A recompute chunk that ends on a replayed row.
    assert model._dec_forced.any() and model._replay_forced_rows
    model._replay_final_rows = [2]
    runner = object.__new__(runner_cls)
    runner.model, runner.model_intermediate_buffer = model, {}
    runner._maybe_run_batch_preprocess(["ordinary"], torch.device("cpu"), torch.zeros(4, dtype=torch.long), None, [1])
    assert not model._dec_forced.any()
    assert model._replay_forced_rows == [] and model._replay_final_rows == []


# ---------------------------------------------------------------- helpers


def _model() -> Model:
    """Build a phoneme-enabled model with real preprocess/replay code and stubbed embedding sources.

    Returns:
        A minimal model with decode buffers, embedding tables and a fixed known-speaker prompt.
    """
    torch.manual_seed(0)
    model = object.__new__(Model)
    nn.Module.__init__(model)
    model.has_phoneme = True
    model.phonemes_delay, model.speech_delay = PHONEMES_DELAY, SPEECH_DELAY
    model.phoneme_bos_id, model.phoneme_eos_id = 8, 9
    model.arch = SimpleNamespace(
        phoneme_stacking_factor=2, audio_bos_id=7, use_user_speaking_end_token=False, mask_token_id=MASK
    )
    model.num_codebooks, model.embedding_dim, model.max_model_len = 2, 4, 64
    model._combined_embeddings = torch.zeros(ROWS, 4)
    for name, shape in [
        ("text_tokens", (ROWS,)),
        ("text_mask", (ROWS,)),
        ("phoneme_state", (ROWS, 3)),
        ("phoneme_valid", (ROWS,)),
        ("audio_codes", (ROWS, 2)),
        ("audio_valid", (ROWS,)),
    ]:
        # Stale values from earlier batches must be replayed exactly like any other input.
        setattr(model, "_dec_" + name, torch.randint(0, 7, shape))
    model._out_codes = torch.full((ROWS, 2), NO_AUDIO_FRAME)
    model._init_replay_state(ROWS)
    model.text_embedding = nn.Embedding(16, 4)
    model.phoneme_embeddings = nn.ModuleList([nn.Embedding(16, 4), nn.Embedding(16, 4)])
    audio = nn.Embedding(16, 4)
    model.code_predictor = SimpleNamespace(embed_audio_frame=lambda codes: audio(codes.clamp(0, 15)).sum(1))
    conditioning = torch.arange(PROMPT * 4, dtype=torch.float32).reshape(PROMPT, 4)
    model._build_prefill_embeds = lambda device, info, include_text_prefill=False: conditioning
    model._build_text_prefill_embeds = lambda device, dtype, info: None
    model._is_user_audio_prefill_chunk = lambda **kwargs: False
    model._maybe_set_code_sampling_params = lambda info: None
    return model


def _request(**extra: Any) -> dict[str, Any]:
    """Build a known-speaker complete-text request state.

    Args:
        **extra: Additional request state.

    Returns:
        The request state as the runner stores it.
    """
    return dict(speaker_id="eng", text_tokens=[3, 4, 5, 6, 10, 11, 12], text_prefill_num=0, **extra)


def _merge(info: dict[str, Any], update: dict[str, Any]) -> None:
    """Merge a model update into request state with the 0.32 runner's own merge.

    Declared GPU-resident ``gpu_state`` tensors are cloned; other values are stored as the runner stores them.

    Args:
        info: Request state.
        update: Model update.
    """
    runner = object.__new__(GPUARModelRunner)
    runner.model = Model
    runner.requests = {"request": SimpleNamespace()}
    runner.model_intermediate_buffer = {"request": info}
    runner._update_intermediate_buffer("request", update)


def _run(
    model: Model,
    info: dict[str, Any],
    position: int,
    span: int,
    *,
    start: int = 0,
    prompt_len: int = PROMPT,
    prefill: bool | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Preprocess one scheduled span of the request, as the runner does, and merge its update.

    Args:
        model: Model under test.
        info: Request state.
        position: First absolute position of the span.
        span: Number of scheduled tokens.
        start: Batch row of the span.
        prompt_len: Prompt length the runner reports.
        prefill: Prefill flag the runner reports; derived from ``prompt_len`` when ``None``.

    Returns:
        The span's input embeddings and the merged update.
    """
    model.begin_preprocess_step(ROWS)
    ids = torch.zeros(ROWS, dtype=torch.long)[start : start + span]
    call = dict(
        info,
        _omni_num_computed_tokens=position,
        _omni_prompt_len=prompt_len,
        _omni_is_prefill=position < prompt_len if prefill is None else prefill,
    )
    _, embeds, update = model.preprocess(ids, None, start=start, **call)
    _merge(info, update)
    return embeds, update


def _fields(model: Model, row: int) -> dict[str, list[int]]:
    """Read every decode input of one batch row, including stale values behind closed gates.

    Args:
        model: Model under test.
        row: Batch row.

    Returns:
        The row's text, phoneme and audio inputs with their gates.
    """
    return dict(
        text=[int(model._dec_text_tokens[row]), int(model._dec_text_mask[row])],
        phoneme=model._dec_phoneme_state[row].tolist() + [int(model._dec_phoneme_valid[row])],
        audio=model._dec_audio_codes[row].tolist() + [int(model._dec_audio_valid[row])],
    )


def _live(fields: dict[str, list[int]]) -> dict[str, list[int] | None]:
    """Keep only inputs behind open gates; a closed gate makes the stale batch-row value irrelevant.

    Args:
        fields: Result of :func:`_fields`.

    Returns:
        Each channel's values, or ``None`` when its gate is closed.
    """
    return {channel: values if values[-1] else None for channel, values in fields.items()}


def _embedding(model: Model, row: int) -> torch.Tensor:
    """Assemble the decode embedding forward adds for one row.

    Args:
        model: Model under test.
        row: Batch row.

    Returns:
        The row's decode embedding.
    """
    combined = torch.zeros(ROWS, 4)
    model._assemble_decode_embeddings(combined, torch.tensor([row]))
    return combined[row].clone()


def _feedback(info: dict[str, Any], model: Model, row: int, step: int) -> torch.Tensor:
    """Apply the feedback postprocess would store after a decode row, and return its sampled frame.

    Args:
        info: Request state.
        model: Model under test.
        row: Batch row of the decode token.
        step: Decode step index, which makes frames and phonemes distinct.

    Returns:
        The codes the predictor fed forward: the sampled frame, or MASK when audio was not predicted.
    """
    predicted = bool(model._dec_audio_valid[row])
    frame = torch.tensor([[step % 5, (step + 2) % 5]]) if predicted else torch.full((1, 2), MASK)
    phoneme = [9, 1] if step == PHONEME_EOS_STEP else [step % 7, (step + 3) % 7]
    # The phoneme snapshot carries the row's sticky EOS flag in its last column.
    phoneme.append(int(model._dec_phoneme_state[row, -1]))
    _merge(info, dict(gpu_state=dict(last_audio_codes=frame, last_phoneme_token=torch.tensor([phoneme]))))
    return frame[0]


def _decode_step(model: Model, info: dict[str, Any], step: int, prompt_len: int = PROMPT) -> dict[str, Any]:
    """Run one decode step at the request's next position.

    Args:
        model: Model under test.
        info: Request state.
        step: Decode step index.
        prompt_len: Prompt length the runner reports.

    Returns:
        The merged update.
    """
    row = 20 + step % 7
    _, update = _run(model, info, PROMPT + step, 1, start=row, prompt_len=prompt_len)
    _feedback(info, model, row, step)
    return update


def _decode(
    model: Model, info: dict[str, Any], count: int, *, step: int = 0, prompt_len: int = PROMPT
) -> list[dict[str, Any]]:
    """Prefill the request (when ``step`` is 0) and decode ``count`` rows, recording what each row consumed.

    Args:
        model: Model under test.
        info: Request state.
        count: Decode rows to run.
        step: First decode step index.
        prompt_len: Prompt length the runner reports for decode rows.

    Returns:
        Per decode row: its inputs, decode embedding and the frame it fed forward.
    """
    if step == 0:
        _run(model, info, 0, PROMPT, start=30)
        _merge(
            info,
            dict(
                gpu_state=dict(
                    last_audio_codes=torch.full((1, 2), NO_AUDIO_FRAME), last_phoneme_token=torch.tensor([[1, 2, 0]])
                )
            ),
        )
    trace = []
    for index in range(step, step + count):
        row = 20 + index % 7
        _run(model, info, PROMPT + index, 1, start=row, prompt_len=prompt_len)
        entry = dict(row=row, fields=_fields(model, row), embedding=_embedding(model, row))
        entry["sampled"] = _feedback(info, model, row, index)
        trace.append(entry)
    return trace


def _next_decode_row(
    model: Model, info: dict[str, Any], *, position: int | None = None, prompt_len: int = PROMPT
) -> dict[str, Any]:
    """Build the next decode row an unpreempted request would run (on a copy of its state).

    Args:
        model: Model under test.
        info: Copy of the request state.
        position: Absolute position of the row; the next unprocessed position by default.
        prompt_len: Prompt length the runner reports.

    Returns:
        The row's inputs, decode embedding and the state update (without recompute bookkeeping).
    """
    position = info["_processed_end"] if position is None else position
    _, update = _run(model, info, position, 1, start=35, prompt_len=prompt_len)
    return dict(fields=_fields(model, 35), embedding=_embedding(model, 35), state=_decode_state(update))


def _recompute(
    model: Model,
    info: dict[str, Any],
    chunks: list[int],
    *,
    start: int,
    prompt_len: int = PROMPT,
    feedback: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Recompute the preempted request from position 0 in the given chunks, snapshotting every row.

    Args:
        model: Model under test.
        info: Request state (kept by the worker across preemption).
        chunks: Span sizes; their sum must reach the next unprocessed position + 1.
        start: Batch row of each chunk's first token.
        prompt_len: Prompt length the runner reports.
        feedback: Request feedback that must stay unchanged until the last chunk.

    Returns:
        Prompt embeddings, per replayed position its inputs, embedding and forced codes, and the final row.
    """
    target = info["_processed_end"]
    assert sum(chunks) == target + 1
    replay: dict[str, Any] = dict(prompt=[], rows={}, final=None)
    position = 0
    for index, size in enumerate(chunks):
        embeds, update = _run(model, info, position, size, start=start, prompt_len=prompt_len)
        for offset in range(size):
            absolute, row = position + offset, start + offset
            if absolute < PROMPT:
                replay["prompt"].append(embeds[offset].clone())
                assert not bool(model._dec_forced[row])
            elif absolute < target:
                assert bool(model._dec_forced[row])
                replay["rows"][absolute] = dict(
                    fields=_fields(model, row),
                    embedding=_embedding(model, row),
                    forced=model._dec_forced_codes[row].clone(),
                )
            else:
                assert not bool(model._dec_forced[row]) and model._replay_final_rows == [row]
                replay["final"] = dict(
                    row=row, fields=_fields(model, row), embedding=_embedding(model, row), state=_decode_state(update)
                )
        last = index == len(chunks) - 1
        assert bool(info["_replay_skip_postprocess"]) is not last
        if feedback is not None and not last:
            kept = model.postprocess(torch.zeros(ROWS, 4)[start : start + size], multimodal_outputs=None, **info)
            assert kept["gpu_state"]["last_audio_codes"] is feedback[0]
            assert kept["gpu_state"]["last_phoneme_token"] is feedback[1]
        position += size
    return replay


def _decode_state(update: dict[str, Any]) -> dict[str, Any]:
    """Return a decode row's state update without the recompute bookkeeping.

    Args:
        update: Model update of the row.

    Returns:
        The update without the recorded history, the processed position and the replay markers.
    """
    state = {k: v for k, v in update.items() if not k.startswith(("decode_history", "_processed", "_replay"))}
    feedback = {k: v for k, v in state.pop("gpu_state", {}).items() if k != "decode_history"}
    return dict(state, gpu_state=feedback) if feedback else state


def _assert_replay(
    model: Model, replay: dict[str, Any], trace: list[dict[str, Any]], reference: dict[str, Any]
) -> None:
    """Assert a recompute rebuilt the prompt, every decode row and the next row exactly.

    Args:
        model: Model under test.
        replay: Result of :func:`_recompute`.
        trace: Original decode rows, in order.
        reference: The next row an unpreempted request would build.
    """
    conditioning = model._build_prefill_embeds(None, {})
    assert torch.equal(torch.stack(replay["prompt"]), conditioning)
    assert sorted(replay["rows"]) == list(range(PROMPT, PROMPT + len(trace)))
    for index, original in enumerate(trace):
        row = replay["rows"][PROMPT + index]
        assert row["fields"] == original["fields"], index
        assert torch.equal(row["embedding"], original["embedding"]), index
        assert torch.equal(row["forced"], original["sampled"]), index
    final = replay["final"]
    assert _live(final["fields"]) == _live(reference["fields"])
    assert torch.equal(final["embedding"], reference["embedding"])
    assert final["state"].keys() == reference["state"].keys()
    for key, value in reference["state"].items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(final["state"][key], value), key
        else:
            assert final["state"][key] == value, key


def _forward_model() -> Model:
    """Build a two-codebook model whose forward runs with test doubles for the backbone and predictor.

    Returns:
        A minimal model wired for one mixed recompute batch of six rows.
    """
    model = object.__new__(Model)
    nn.Module.__init__(model)
    model.has_phoneme = False
    model.num_codebooks, model.embedding_dim = 2, 2
    model.arch = SimpleNamespace(mask_token_id=8)
    model.audio_eos_id = 7
    model.cfg_graph_buffers = model.cfg_guidance_layout = None
    model.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE))
    model._combined_embeddings = torch.zeros(6, 2)
    model._dec_text_tokens = torch.zeros(6, dtype=torch.long)
    model._dec_text_mask = torch.zeros(6, dtype=torch.long)
    model._dec_audio_codes = torch.zeros(6, 2, dtype=torch.long)
    model._dec_audio_valid = torch.zeros(6, dtype=torch.long)
    model._out_codes = torch.zeros(6, 2, dtype=torch.long)
    model._token_stop = torch.zeros(6, dtype=torch.bool)
    model._sample_stop = torch.zeros(6, dtype=torch.bool)
    model._acoustic_temperature = torch.zeros(6)
    model._acoustic_top_k = torch.full((6,), 4, dtype=torch.long)
    model._cfg_scale = torch.ones(6)
    model.use_fixed_acoustic_sampling = False  # Per-row settings, as the runner stages for custom sampling.
    model._init_replay_state(6)
    model.text_embedding = nn.Embedding(4, 2)
    logits = torch.zeros(6, 1, 4)
    logits[:, 0, 3] = 10.0  # every sampled frame is EOS
    model.code_predictor, _, _ = _predictor([logits, logits])
    model.code_predictor.embed_audio_frame = lambda codes: codes.float().sum(-1, keepdim=True).expand(-1, 2)

    class Backbone(nn.Module):
        """Identity backbone that records its input embeddings."""

        def forward(self, **kwargs: Any) -> torch.Tensor:
            """Record and return the input embeddings.

            Args:
                **kwargs: Backbone inputs.

            Returns:
                The input embeddings.
            """
            self.inputs = kwargs["inputs_embeds"].clone()
            return kwargs["inputs_embeds"]

    model.backbone = Backbone()
    return model
