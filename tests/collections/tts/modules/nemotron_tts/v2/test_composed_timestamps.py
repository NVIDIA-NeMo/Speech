# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from nemo.collections.tts.modules.nemotron_tts.v2.composed_timestamps import (
    AlignmentTurn,
    CompositionReadout,
    ctc_head_losses,
    frame_loss,
    frame_targets,
    phone_word_reader,
    rank_heads,
    select_qk,
)


def test_ctc_finds_reader_and_audio_heads_without_layer_numbers():
    chars = torch.tensor([0, 1, 2])
    phonemes = torch.tensor([4, 5, 6, 7, 8, 9])
    audio = torch.arange(10, 16)
    labels = torch.tensor([1, 1, 2, 2, 3, 0])
    turn = AlignmentTurn(chars, phonemes, audio, torch.eye(3))
    positions = phonemes - 1
    reader_q = torch.zeros(16, 2, 12)
    reader_k = torch.zeros_like(reader_q)
    for word in chars:
        reader_q[positions[word * 2 : word * 2 + 2], 1, word] = 8.0
        reader_k[word, 1, word] = 8.0
    audio_q = torch.zeros_like(reader_q)
    audio_k = torch.zeros_like(reader_k)
    for index, position in enumerate(phonemes):
        audio_q[audio[index], 0, index] = 8.0
        audio_k[position, 0, index] = 8.0
    qk = {2: (reader_q, reader_k), 7: (audio_q, audio_k)}
    heads = [(2, 0), (2, 1), (7, 0), (7, 1)]
    reader_losses = ctc_head_losses(qk, turn, heads)
    assert heads[reader_losses.argmin()] == (2, 1)
    ranked = rank_heads(heads, reader_losses)
    assert ranked[0] == (2, 1)
    assert set(ranked) == set(heads)
    assert [reader_losses[heads.index(head)] for head in ranked] == sorted(reader_losses.tolist())
    reader = phone_word_reader(qk, turn, [(2, 1)])
    audio_losses = ctc_head_losses(qk, turn, heads, reader)
    assert heads[audio_losses.argmin()] == (7, 0)

    readout = CompositionReadout(12, rank=4)
    q, k = select_qk(qk, (7, 0))
    tuned, penalty = readout(q[audio], k, turn, reader)
    vanilla, _ = readout(q[audio], k, turn, reader, tuned=False)
    torch.testing.assert_close(tuned, vanilla)
    loss, count = frame_loss(tuned, labels)
    (loss / count + 0.001 * penalty).backward()
    assert readout.blank_gate[-1].weight.grad.norm() > 0
    assert readout.query_projection.weight.grad.norm() > 0

    combined = CompositionReadout(12, rank=4, audio_heads=2)
    second_q, second_k = select_qk(qk, (7, 1))
    queries = torch.stack([q[audio], second_q[audio]])
    keys = torch.stack([k, second_k])
    tuned, _ = combined(queries, keys, turn, reader)
    unadapted, _ = combined(queries, keys, turn, reader, tuned=False)
    torch.testing.assert_close(tuned, unadapted)
    frame_loss(tuned, labels)[0].backward()
    assert combined.head_logits.grad.norm() > 0
    with torch.no_grad():
        combined.head_logits.copy_(torch.tensor([20.0, -20.0]))
    torch.testing.assert_close(combined(queries, keys, turn, reader)[0], vanilla)
    torch.testing.assert_close(combined(queries, keys, turn, reader, tuned=False)[0], unadapted)


def test_native_ctc_gaps_supervise_blank_and_overlaps_are_ignored():
    spans = [{"ctc_start": 0.08, "ctc_end": 0.20}, {"ctc_start": 0.28, "ctc_end": 0.41}]
    centers = torch.tensor([0.04, 0.12, 0.24, 0.32, 0.44]) + 3
    assert frame_targets(spans, centers, turn_start=3).tolist() == [0, 1, 0, 2, 0]
    spans[0]["ctc_end"] = 0.34
    assert frame_targets(spans, centers, turn_start=3).tolist() == [0, 1, 1, -100, 0]


def test_refined_targets_use_speaker_refined_boundaries():
    words = [
        dict(start=0.08, end=0.28, ctc_start=0.08, ctc_end=0.20),
        dict(start=0.28, end=0.41, ctc_start=0.28, ctc_end=0.41),
    ]
    centers = torch.tensor([0.04, 0.12, 0.24, 0.32, 0.44])
    assert frame_targets(words, centers, turn_start=0).tolist() == [0, 1, 0, 2, 0]
    assert frame_targets(words, centers, turn_start=0, refined=True).tolist() == [0, 1, 1, 2, 0]
