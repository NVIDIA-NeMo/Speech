# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""The appended EOS must preserve the final historical speech frame."""
from types import SimpleNamespace

import pytest
import torch
from easymagpie_vllm_omni.native_history import build_native_history_prefill


def model():
    def channel(values, axis):
        result = torch.zeros((len(values), 3))
        result[:, axis] = values.float()
        return result

    arch = SimpleNamespace(
        phoneme_stacking_factor=1,
        codebook_size=100,
        phoneme_vocab_size=100,
        require_native_history_prefill=lambda: None,
        audio_bos_id=100,
        audio_eos_id=101,
        audio_user_speaking_id=105,
        mask_token_id=104,
        user_silence_codes=[[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]],
    )
    return SimpleNamespace(
        arch=arch,
        speech_delay=5,
        phonemes_delay=3,
        num_codebooks=2,
        embedding_dim=3,
        phoneme_bos_id=90,
        phoneme_eos_id=91,
        _encode_text_stream=lambda text: {'previous': [7, 8, 92], 'current': [21, 22, 23, 24, 92]}[text],
        text_embedding=lambda values: channel(values, 0),
        phoneme_embeddings=[lambda values: channel(values, 2)],
        code_predictor=SimpleNamespace(embed_audio_frame=lambda values: channel(values.sum(-1), 1)),
    )


@pytest.mark.parametrize('frames', [1, 4, 17])
def test_all_speech_frames_precede_eos_and_teacher_targets_match_native_shift(frames):
    m = model()
    speech = torch.arange(frames)[:, None].expand(-1, 2)
    original = speech.clone()
    info = dict(
        previous_audio_tokens=speech, previous_text='previous', previous_phoneme_tokens=[11, 12], text='current'
    )
    inputs, targets, current, tokens = build_native_history_prefill(m, torch.zeros(2, 3), info)
    assert current == 2 + frames + 6 and len(inputs) == 2 + frames + 10
    torch.testing.assert_close(targets[7 : 7 + frames], original, rtol=0, atol=0)
    assert targets[7 + frames].tolist() == [101, 101]
    assert inputs[7, 1] == 200  # audio BOS at conditioning + speech delay
    torch.testing.assert_close(inputs[8 : 8 + frames, 1], original.sum(-1).float(), rtol=0, atol=0)
    assert inputs[8 + frames, 1] == 202  # EOS AFTER every historical speech frame
    assert targets[:7].eq(104).all() and targets[8 + frames :].eq(104).all()
    torch.testing.assert_close(speech, original, rtol=0, atol=0)
    assert tokens == [21, 22, 23, 24, 92]
    assert inputs[current : current + 4, 0].tolist() == [21.0, 22.0, 23.0, 24.0]
    assert inputs[current + 3, 2] == 90  # current PH BOS, not historical phones
    # Exact-zero USER encoding is a five-frame sequence, not a repeated generic
    # silence code: only its middle three frames survive the native edge crop.
    assert inputs[2 + frames + 7 : 2 + frames + 10, 1].tolist() == [217.0, 221.0, 225.0]


def test_historical_control_tokens_are_rejected_instead_of_decoded_or_reencoded():
    with pytest.raises(ValueError, match='control tokens'):
        build_native_history_prefill(
            model(),
            torch.zeros(2, 3),
            dict(
                previous_audio_tokens=[[1, 101]], previous_text='previous', previous_phoneme_tokens=[], text='current'
            ),
        )
