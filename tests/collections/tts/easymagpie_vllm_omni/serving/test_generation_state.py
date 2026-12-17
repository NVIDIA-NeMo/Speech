# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Frontend prediction-state contracts do not require a model or CUDA."""
from types import SimpleNamespace

import pytest
from easymagpie_vllm_omni.generation_state import GenerationStateCollector

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('head,reason', [(False, 'native_eos'), (True, 'eos_head')])
def test_finalized_state_preserves_speech_and_actual_phonemes(head, reason):
    state = GenerationStateCollector(codebook_size=16, phoneme_eos_id=31, phoneme_bos_id=29, phoneme_pad_id=30)
    state.update(
        SimpleNamespace(
            multimodal_output={
                'generation_audio_codes': [[-1, -1], [1, 2], [3, 4], [17, 4]],
                'generation_audio_valid': [False, True, True, True],
                'generation_audio_eos': [False, False, False, True],
                'generation_phoneme_tokens': [[29], [10], [30], [28], [31]],
                'generation_phoneme_valid': [True] * 5,
                'generation_head_triggered': [False, False, False, head],
            }
        )
    )
    result = state.finalize('Current.')
    assert result['audio_codes'] == [[1, 2], [3, 4]]
    assert result['phoneme_tokens'] == [10, 28]
    assert result['stop_reason'] == reason
    assert result['audio_eos']
    assert not result['history_codec_reencoding_performed']


def test_frame_axis_survives_list_wrapped_drained_chunks():
    state = GenerationStateCollector(codebook_size=16)
    state.update(
        SimpleNamespace(
            multimodal_output={
                'generation_audio_codes': [[[1, 2]], [[3, 4], [5, 6]]],
                'generation_audio_valid': [[True], [True, True]],
                'generation_audio_eos': [[False], [False, False]],
            }
        )
    )
    result = state.finalize('Current.')
    assert result['audio_codes'] == [[1, 2], [3, 4], [5, 6]]
    assert result['stop_reason'] == 'limit'


def test_missing_mask_is_an_error_instead_of_guessing_warmup():
    state = GenerationStateCollector(codebook_size=16)
    with pytest.raises(ValueError, match='explicit validity mask'):
        state.update(SimpleNamespace(multimodal_output={'generation_audio_codes': [[1, 2]]}))


def test_explicit_eos_mask_does_not_treat_other_controls_as_eos():
    state = GenerationStateCollector(codebook_size=16)
    with pytest.raises(ValueError, match='invalid speech code'):
        state.update(
            SimpleNamespace(
                multimodal_output={
                    'generation_audio_codes': [[18, 18]],
                    'generation_audio_valid': [True],
                    'generation_audio_eos': [False],
                }
            )
        )


def test_a_fresh_request_does_not_reuse_previous_prediction_state():
    previous = GenerationStateCollector(codebook_size=16)
    previous.update(
        SimpleNamespace(
            multimodal_output={
                'generation_audio_codes': [[1, 2]],
                'generation_audio_valid': [True],
            }
        )
    )
    current = GenerationStateCollector(codebook_size=16)
    current.update(
        SimpleNamespace(
            multimodal_output={
                'generation_audio_codes': [[3, 4]],
                'generation_audio_valid': [True],
            }
        )
    )
    assert current.finalize('Current.')['audio_codes'] == [[3, 4]]
