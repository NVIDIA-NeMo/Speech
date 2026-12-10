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
"""Recompute of a preempted CFG pair: the unconditional branch replays with the conditional's audio and feedback.

The unconditional branch has the CFG context as its prompt, masked text and phoneme inputs, and no audio history of
its own: at every row it takes the conditional branch's previous frame as audio input, and the predictor is fed the
codes the conditional row sampled. These tests drive the real ``preprocess`` for both branches (the pair resumes in one
step, rows aligned) and the row pairing that ``forward`` applies, and compare every replayed row with the original.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from easymagpie_vllm_omni.cfg_pairing import CFGPair, CFGPairingLayout
from test_recompute_replay import PROMPT, ROWS, _embedding, _feedback, _fields, _live, _merge, _model, _request, _run

_COND_ROW, _UNCOND_ROW = 0, 20
_DECODED = 6


@pytest.mark.parametrize("decoded", [0, 1, 2, 3, _DECODED])
def test_pair_recompute_replays_both_branches_like_the_original_decode(decoded: int) -> None:
    """Verify one recompute span of each branch equals the original rows and continues like an unpreempted step.

    Args:
        decoded: Decode rows processed before preemption.
    """
    model, pair, cond, uncond = _pair_model()
    original = _decode_pair(model, pair, cond, uncond, decoded)
    reference = _next_pair_row(model, pair, copy.deepcopy(cond), copy.deepcopy(uncond), position=PROMPT + decoded)

    replay = _recompute_pair(model, pair, cond, uncond, PROMPT + decoded + 1)

    for branch in ("cond", "uncond"):
        for index, row in enumerate(original[branch]):
            replayed = replay[branch]["rows"][PROMPT + index]
            assert replayed["fields"] == row["fields"], (branch, index)
            assert torch.equal(replayed["embedding"], row["embedding"]), (branch, index)
            assert replayed["forced"], (branch, index)
        final = replay[branch]["final"]
        assert _live(final["fields"]) == _live(reference[branch]["fields"]), branch
        assert torch.equal(final["embedding"], reference[branch]["embedding"]), branch
    # Feedback of every replayed row is the conditional's sampled frame, on both branches.
    for index in range(decoded):
        sampled = original["cond"][index]["sampled"]
        assert torch.equal(replay["cond"]["rows"][PROMPT + index]["forced_codes"], sampled)
        assert torch.equal(replay["uncond"]["rows"][PROMPT + index]["forced_codes"], sampled)


def test_unconditional_branch_keeps_text_and_phoneme_masked_in_replayed_and_final_rows() -> None:
    """Verify no replayed or final row of the unconditional branch carries text or phoneme input."""
    model, pair, cond, uncond = _pair_model()
    _decode_pair(model, pair, cond, uncond, _DECODED)

    replay = _recompute_pair(model, pair, cond, uncond, PROMPT + _DECODED + 1)

    rows = [*replay["uncond"]["rows"].values(), replay["uncond"]["final"]]
    assert all(row["fields"]["text"][1] == 0 and row["fields"]["phoneme"][-1] == 0 for row in rows)
    assert any(row["fields"]["text"][1] == 1 for row in [*replay["cond"]["rows"].values()]), "the conditional has text"


def test_unconditional_replay_does_not_use_its_own_stale_audio_history() -> None:
    """Verify the unconditional branch's recorded audio is irrelevant: the conditional's frame is what it replays."""
    model, pair, cond, uncond = _pair_model()
    original = _decode_pair(model, pair, cond, uncond, _DECODED)
    uncond["gpu_state"]["decode_history"][:, 3:5] = 13  # corrupt the audio columns of the private history

    replay = _recompute_pair(model, pair, cond, uncond, PROMPT + _DECODED + 1)

    for index, row in enumerate(original["uncond"]):
        replayed = replay["uncond"]["rows"][PROMPT + index]
        assert torch.equal(replayed["embedding"], row["embedding"]), index
        assert torch.equal(replayed["forced_codes"], original["cond"][index]["sampled"]), index


def test_pairing_shares_forced_feedback_and_audio_in_the_eager_layout() -> None:
    """Verify every unconditional row of a replay span takes the conditional row's audio, flags and forced codes."""
    model = _model()
    cond_rows, uncond_rows = (0, 1, 2), (20, 21, 22)
    model._dec_forced[list(cond_rows)] = torch.tensor([True, False, True])
    model._dec_forced_codes[list(cond_rows)] = torch.tensor([[1, 2], [3, 4], [5, 6]])
    model._dec_audio_codes[list(cond_rows)] = torch.tensor([[7, 8], [9, 10], [11, 12]])
    model._dec_audio_valid[list(cond_rows)] = torch.tensor([1, 0, 1])
    layout = CFGPairingLayout(("pair",), (cond_rows,), (uncond_rows,))

    model._share_conditional_inputs(ROWS, torch.device("cpu"), None, layout)

    for source, target in zip(cond_rows, uncond_rows):
        assert bool(model._dec_forced[target]) == bool(model._dec_forced[source])
        assert torch.equal(model._dec_forced_codes[target], model._dec_forced_codes[source])
        assert torch.equal(model._dec_audio_codes[target], model._dec_audio_codes[source])
        assert int(model._dec_audio_valid[target]) == int(model._dec_audio_valid[source])


def test_pairing_shares_forced_feedback_through_the_graph_buffers() -> None:
    """Verify the compiled path gathers forced flags and codes from each row's owner, like the audio input."""
    model = _model()
    owners = torch.arange(ROWS)
    owners[20:23] = torch.tensor([0, 1, 2])
    model._dec_forced[:3] = torch.tensor([True, False, True])
    model._dec_forced_codes[:3] = torch.tensor([[1, 2], [3, 4], [5, 6]])
    model._dec_audio_valid[:3] = torch.tensor([1, 1, 1])
    graph = SimpleNamespace(owners=owners, active=torch.ones(ROWS, dtype=torch.long))

    model._share_conditional_inputs(ROWS, torch.device("cpu"), graph, None)

    assert model._dec_forced[20:23].tolist() == [True, False, True]
    assert model._dec_forced_codes[20:23].tolist() == [[1, 2], [3, 4], [5, 6]]


# ---------------------------------------------------------------- helpers


def _pair_model() -> tuple[Any, CFGPair, dict[str, Any], dict[str, Any]]:
    """Build a CFG-capable model and the request states of one pair.

    Returns:
        The model, the pair, and the conditional and unconditional request states.
    """
    model = _model()
    model.arch.cfg_capability = {"version": 1}
    model.cfg_context_embedding = torch.full((1, 4), 0.5)
    # The CFG profiles stage acoustic sampling settings per token row; only they accept ``use_cfg``.
    model.use_fixed_acoustic_sampling = True
    model._acoustic_temperature = torch.full((ROWS,), 0.7)
    model._acoustic_top_k = torch.full((ROWS,), 80, dtype=torch.long)
    model._cfg_scale = torch.ones(ROWS)
    pair = CFGPair.create("speech")
    states = [
        _request(use_cfg=True, cfg_scale=2.5, **pair.metadata(rid))
        for rid in (pair.conditional_id, pair.unconditional_id)
    ]
    return model, pair, states[0], states[1]


def _layout(span: int) -> CFGPairingLayout:
    """Pair the rows of a span: the conditional's rows with the unconditional's, in order."""
    return CFGPairingLayout(
        ("speech",),
        (tuple(range(_COND_ROW, _COND_ROW + span)),),
        (tuple(range(_UNCOND_ROW, _UNCOND_ROW + span)),),
    )


def _step(model: Any, cond: dict[str, Any], uncond: dict[str, Any], position: int, span: int) -> tuple[Any, Any]:
    """Preprocess one aligned span of both branches and apply the forward-time row pairing.

    Args:
        model: Model under test.
        cond: Conditional request state.
        uncond: Unconditional request state.
        position: First absolute position.
        span: Number of rows.

    Returns:
        The two branches' input embeddings.
    """
    model.begin_preprocess_step(ROWS)
    results = []
    for info, start in ((cond, _COND_ROW), (uncond, _UNCOND_ROW)):
        ids = torch.zeros(ROWS, dtype=torch.long)[start : start + span]
        call = dict(
            info,
            _omni_num_computed_tokens=position,
            _omni_prompt_len=PROMPT,
            _omni_is_prefill=position < PROMPT,
        )
        _, embeds, update = model.preprocess(ids, None, start=start, **call)
        _merge(info, update)
        results.append(embeds)
    model._share_conditional_inputs(ROWS, torch.device("cpu"), None, _layout(span))
    return results[0], results[1]


def _decode_pair(
    model: Any, pair: CFGPair, cond: dict[str, Any], uncond: dict[str, Any], count: int
) -> dict[str, list[dict[str, Any]]]:
    """Prefill both branches and decode ``count`` rows, recording what each branch's row consumed.

    Args:
        model: Model under test.
        pair: Pair identities.
        cond: Conditional request state.
        uncond: Unconditional request state.
        count: Decode rows.

    Returns:
        Per branch and decode row: inputs, decode embedding and the frame fed forward.
    """
    _step(model, cond, uncond, 0, PROMPT)
    for info in (cond, uncond):
        feedback = dict(last_audio_codes=torch.full((1, 2), -1), last_phoneme_token=torch.tensor([[1, 2, 0]]))
        _merge(info, dict(gpu_state=feedback))
    trace: dict[str, list[dict[str, Any]]] = {"cond": [], "uncond": []}
    for index in range(count):
        _step(model, cond, uncond, PROMPT + index, 1)
        sampled = None
        for name, info, row in (("cond", cond, _COND_ROW), ("uncond", uncond, _UNCOND_ROW)):
            entry = dict(fields=_fields(model, row), embedding=_embedding(model, row))
            frame = _feedback(info, model, row, index)
            sampled = frame if name == "cond" else sampled
            entry["sampled"] = sampled
            trace[name].append(entry)
    return trace


def _next_pair_row(
    model: Any, pair: CFGPair, cond: dict[str, Any], uncond: dict[str, Any], position: int
) -> dict[str, dict[str, Any]]:
    """Build the next decode row an unpreempted pair would run (on copies of the states).

    Args:
        model: Model under test.
        pair: Pair identities.
        cond: Copy of the conditional state.
        uncond: Copy of the unconditional state.
        position: Absolute position of the row.

    Returns:
        Per branch: the row's inputs and decode embedding.
    """
    _step(model, cond, uncond, position, 1)
    return {
        name: dict(fields=_fields(model, row), embedding=_embedding(model, row))
        for name, row in (("cond", _COND_ROW), ("uncond", _UNCOND_ROW))
    }


def _recompute_pair(
    model: Any, pair: CFGPair, cond: dict[str, Any], uncond: dict[str, Any], total: int
) -> dict[str, dict[str, Any]]:
    """Recompute both branches from position 0 in one aligned span, snapshotting every row.

    Args:
        model: Model under test.
        pair: Pair identities.
        cond: Conditional request state.
        uncond: Unconditional request state.
        total: Span length: prompt, replayed rows and the next real row.

    Returns:
        Per branch: replayed rows (inputs, embedding, forced flag and codes) and the final row.
    """
    assert total == cond["_processed_end"] + 1 == uncond["_processed_end"] + 1
    _step(model, cond, uncond, 0, total)
    result: dict[str, dict[str, Any]] = {"cond": dict(rows={}), "uncond": dict(rows={})}
    for name, start in (("cond", _COND_ROW), ("uncond", _UNCOND_ROW)):
        for position in range(PROMPT, total):
            row = start + position
            entry = dict(fields=_fields(model, row), embedding=_embedding(model, row))
            if position < total - 1:
                entry.update(forced=bool(model._dec_forced[row]), forced_codes=model._dec_forced_codes[row].clone())
                result[name]["rows"][position] = entry
            else:
                assert not bool(model._dec_forced[row]) and row in model._replay_final_rows
                result[name]["final"] = entry
    return result
