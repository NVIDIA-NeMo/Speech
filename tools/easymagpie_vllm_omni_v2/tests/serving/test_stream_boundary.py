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
"""Regression tests for the prompt boundary of an incremental text stream."""
from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch
from easymagpie_vllm_omni.easymagpie import EasyMagpieTTSForConditionalGeneration
from torch import nn

_PROMPT_LEN = 71


@pytest.mark.parametrize(
    ("offset", "span", "text_stream", "recorded"),
    [(0, 71, True, True), (0, 40, True, True), (40, 31, True, False), (0, 71, False, False)],
)
def test_initial_prefill_records_the_boundary_only_for_a_text_stream(
    monkeypatch: pytest.MonkeyPatch,
    offset: int,
    span: int,
    text_stream: bool,
    recorded: bool,
) -> None:
    """Record the conditioning boundary in the first prefill chunk of an incremental text stream.

    Args:
        monkeypatch: Fixture replacing speaker conditioning.
        offset: Number of prompt rows already computed by the runtime.
        span: Number of rows in the scheduled chunk.
        text_stream: Whether the request streams its text incrementally.
        recorded: Whether this chunk must record the boundary.
    """
    model = _stream_model(monkeypatch)
    info = _chunk_info(offset, _PROMPT_LEN, text_stream=text_stream)

    _, embeds, update = model.preprocess(torch.zeros(span, dtype=torch.long), None, **info)

    assert embeds.shape == (span, 2)
    assert update.get("text_stream_context_len") == (_PROMPT_LEN if recorded else None)


@pytest.mark.parametrize(("offset", "span"), [(0, 71), (70, 1), (71, 1), (72, 1)])
def test_admitted_stream_uses_decode_after_initial_prefill(
    monkeypatch: pytest.MonkeyPatch,
    offset: int,
    span: int,
) -> None:
    """Exercise real prefill slicing using the boundary the model recorded itself.

    Args:
        monkeypatch: Fixture replacing speaker conditioning and acoustic decode.
        offset: Number of prompt rows already computed by the runtime.
        span: Number of rows in the scheduled chunk.
    """
    model = _stream_model(monkeypatch)
    first = _chunk_info(0, _PROMPT_LEN, text_stream=True)
    boundary = model.preprocess(torch.zeros(1, dtype=torch.long), None, **first)[2]["text_stream_context_len"]
    # The engine reports a grown prompt as prefill; only the recorded boundary separates the two.
    info = _chunk_info(offset, max(_PROMPT_LEN, offset + span), text_stream=True)
    info["text_stream_context_len"] = boundary
    decode = Mock(return_value=("decoded", ({"decode_offset": 1},)))
    monkeypatch.setattr(model, "_preprocess_decode_rows", decode)
    model._dec_text_mask.fill_(1)
    model._dec_audio_valid.fill_(1)

    result = model.preprocess(torch.zeros(span, dtype=torch.long), None, **info)

    if offset < _PROMPT_LEN:
        assert result[1].shape == (span, 2)
        decode.assert_not_called()
        assert model._dec_text_mask[:span].tolist() == [0] * span
        assert model._dec_audio_valid[:span].tolist() == [-1] * span
    else:
        assert result[1:] == ("decoded", {"decode_offset": 1})
        decode.assert_called_once()
        assert model._dec_audio_valid[0].item() == 1


def _stream_model(monkeypatch: pytest.MonkeyPatch) -> EasyMagpieTTSForConditionalGeneration:
    """Build a model shell with a 71-row speaker prefix and no text warm-up.

    Args:
        monkeypatch: Fixture replacing speaker conditioning.

    Returns:
        A minimally initialized model without a phoneme channel.
    """
    model = EasyMagpieTTSForConditionalGeneration.__new__(EasyMagpieTTSForConditionalGeneration)
    nn.Module.__init__(model)
    model.has_phoneme = False
    model._dec_text_mask = torch.ones(80, dtype=torch.long)
    model._dec_audio_valid = torch.ones(80, dtype=torch.long)
    monkeypatch.setattr(model, "_maybe_set_code_sampling_params", Mock())
    monkeypatch.setattr(model, "_build_prefill_embeds", Mock(return_value=torch.zeros(_PROMPT_LEN, 2)))
    monkeypatch.setattr(model, "_build_text_prefill_embeds", Mock(return_value=None))
    monkeypatch.setattr(model, "_is_user_audio_prefill_chunk", Mock(return_value=False))
    return model


def _chunk_info(offset: int, prompt_len: int, *, text_stream: bool) -> dict:
    """Build the request info of one scheduled chunk.

    Args:
        offset: Number of prompt rows already computed by the runtime.
        prompt_len: Prompt length the runtime reports for the request.
        text_stream: Whether the request streams its text incrementally.

    Returns:
        Request info as the runner passes it to ``preprocess``.
    """
    info = {
        "speaker_id": "demon",
        "text_prefill_num": 0,
        "_omni_is_prefill": True,
        "_omni_num_computed_tokens": offset,
        "_omni_prompt_len": prompt_len,
    }
    if text_stream:
        info.update(text_token=[42], text_token_start=0)
    else:
        info["text_tokens"] = [42, 43]
    return info
