# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The batched decode preparation must leave the buffers and request updates exactly as the per-request loop does."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import torch
from easymagpie_vllm_omni.easymagpie import EasyMagpieTTSForConditionalGeneration as Model

CODEBOOKS, STACK, ROWS = 4, 1, 16


def _fake(enabled: bool = True):
    arch = SimpleNamespace(
        phoneme_stacking_factor=STACK,
        audio_bos_id=1001,
        audio_user_speaking_end_id=1002,
        use_user_speaking_end_token=False,
    )
    fake = SimpleNamespace(
        arch=arch,
        num_codebooks=CODEBOOKS,
        has_phoneme=True,
        speech_delay=3,
        phonemes_delay=1,
        phoneme_bos_id=2001,
        phoneme_eos_id=2002,
        embedding_dim=8,
        _combined_embeddings=torch.zeros(ROWS, 8),
        _dec_text_tokens=torch.zeros(ROWS, dtype=torch.long),
        _dec_text_mask=torch.zeros(ROWS, dtype=torch.long),
        _dec_audio_codes=torch.zeros(ROWS, CODEBOOKS, dtype=torch.long),
        _dec_audio_valid=torch.zeros(ROWS, dtype=torch.long),
        _dec_phoneme_tokens=torch.zeros(ROWS, STACK, dtype=torch.long),
        _dec_phoneme_valid=torch.zeros(ROWS, dtype=torch.long),
        _batched_decode_prepare_enabled=enabled,
        _prepared_decode_updates={},
    )
    fake.clear_decode_batch = lambda: Model.clear_decode_batch(fake)
    return fake


def _infos():
    """One decode request per row, covering the delay transitions, streamed text and phoneme end."""
    g = torch.Generator().manual_seed(3)

    def codes(n):
        return torch.randint(0, 900, (n,), generator=g)

    infos = []
    # (decode_offset, has text, last codes?, last phoneme token, phoneme_ended)
    cases = [
        (0, True, False, None, False),  # before every delay
        (1, True, False, None, False),  # phoneme BOS step
        (2, True, False, 5, False),  # between phoneme and speech delay
        (3, True, False, 6, False),  # audio BOS step
        (4, True, True, 7, False),  # steady state
        (5, True, True, 2002, False),  # phoneme EOS fed back -> ends
        (6, True, True, 9, True),  # already ended
        (7, False, True, 8, False),  # text exhausted
        (4, True, True, None, False),  # no phoneme feedback
        (9, True, True, 3, False),
    ]
    for offset, has_text, has_codes, phoneme, ended in cases:
        info = {"decode_offset": offset}
        if has_text:
            info["text_tokens"] = list(range(10, 10 + 12))
        if has_codes:
            info["last_audio_codes"] = codes(CODEBOOKS)
        if phoneme is not None:
            info["last_phoneme_token"] = torch.tensor([phoneme])
        if ended:
            info["phoneme_ended"] = torch.tensor(True)
        infos.append(info)
    return infos


def _run_single(fake, infos):
    outs = []
    for row, info in enumerate(infos):
        ids = torch.zeros(1, dtype=torch.long)
        _, emb, update = Model._preprocess_decode(fake, ids, row, torch.device("cpu"), copy.copy(info))
        outs.append((emb, update))
    return outs


def _run_batched(fake, infos):
    rows = [(row, copy.copy(info)) for row, info in enumerate(infos)]
    Model.prepare_decode_batch(fake, rows, torch.device("cpu"))
    outs = []
    for row, info in rows:
        ids = torch.zeros(1, dtype=torch.long)
        _, emb, update = Model._preprocess_decode(fake, ids, row, torch.device("cpu"), info)
        outs.append((emb, update))
    return outs


def test_batched_preparation_matches_the_per_request_loop():
    infos = _infos()
    single, batched = _fake(), _fake()
    expected = _run_single(single, infos)
    actual = _run_batched(batched, infos)

    for name in ("_dec_text_tokens", "_dec_text_mask", "_dec_audio_codes", "_dec_audio_valid", "_dec_phoneme_valid"):
        assert torch.equal(getattr(single, name), getattr(batched, name)), name
    # A phoneme token is only read where its validity flag is set; an ended stream may keep a different, masked value.
    valid = single._dec_phoneme_valid.bool()[:, None]
    assert torch.equal(
        single._dec_phoneme_tokens.masked_fill(~valid, 0), batched._dec_phoneme_tokens.masked_fill(~valid, 0)
    )
    for (emb_a, upd_a), (emb_b, upd_b) in zip(expected, actual, strict=True):
        assert torch.equal(emb_a, emb_b)
        assert upd_a.get("decode_offset") == upd_b.get("decode_offset")
        assert bool(upd_a.get("phoneme_ended", False)) == bool(upd_b.get("phoneme_ended", False))
    assert not batched._prepared_decode_updates  # every prepared row was consumed


def test_disabled_flag_and_single_rows_use_the_existing_path():
    infos = _infos()
    off = _fake(enabled=False)
    Model.prepare_decode_batch(off, [(r, dict(i)) for r, i in enumerate(infos)], torch.device("cpu"))
    assert off._prepared_decode_updates == {}

    one = _fake()
    Model.prepare_decode_batch(one, [(0, dict(infos[4]))], torch.device("cpu"))
    assert one._prepared_decode_updates == {}  # fewer than two eligible rows: nothing prepared


def test_rows_with_special_metadata_are_left_to_the_single_request_path():
    infos = _infos()
    special = dict(infos[4], return_timestamps=True)
    streamed = dict(infos[5], additional_information={"text_token": [1]})
    fake = _fake()
    Model.prepare_decode_batch(
        fake, [(0, special), (1, streamed), (2, dict(infos[6])), (3, dict(infos[7]))], torch.device("cpu")
    )
    assert sorted(fake._prepared_decode_updates) == [2, 3]
