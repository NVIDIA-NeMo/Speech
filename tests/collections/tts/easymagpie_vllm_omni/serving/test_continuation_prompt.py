# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""The opt-in continuation API carries finalized predictions without re-encoding."""
import numpy as np
import pytest
from easymagpie_vllm_omni.config import EasyMagpieOmniArch
from easymagpie_vllm_omni.longform import build_longform_prompt, build_turn_prompt


def _arch():
    arch = EasyMagpieOmniArch(
        num_audio_codebooks=2,
        codebook_size=32,
        frame_stacking_factor=1,
        phoneme_vocab_size=32,
        phoneme_bos_id=29,
        phoneme_eos_id=30,
        acoustic_predictor_type='acoustic_codes_predictor',
        streaming_speech_delay=5,
        streaming_phonemes_delay=3,
        longform=True,
        use_multiturn_dataset=True,
        condition_on_user_speech=True,
        use_user_speaking_token=True,
        use_user_speaking_end_token=True,
        codec_encoder_bundled=False,
        codec_silence_codes=[0, 1],
        codec_input_sample_rate=16000,
        codec_samples_per_frame=1280,
    )
    arch.user_silence_codes = [[index, index + 1] for index in range(5)]
    return arch


def _request(**overrides):
    args = dict(
        arch=_arch(),
        speaker_id='megan',
        conditioning_rows=7,
        previous_audio_tokens=[[2, 3], [4, 5], [6, 7]],
        previous_text='The previous sentence.',
        previous_phoneme_tokens=[1, 2, 3],
        return_generation_state=True,
        codec_context='previous_current',
    )
    args.update(overrides)
    return build_turn_prompt('The current sentence.', **args)


def test_first_turn_is_ordinary_without_user_audio_or_previous_history():
    arch = _arch()
    prompt = build_turn_prompt(
        'The first sentence.',
        arch=arch,
        speaker_id='megan',
        conditioning_rows=7,
        return_generation_state=True,
        codec_context='previous_current',
    )
    assert prompt['prompt_token_ids'] == [0] * (7 + arch.text_prefill_num)
    assert 'multi_modal_data' not in prompt
    info = prompt['additional_information']
    assert info['native_first_turn'] is True
    assert info['context_text'] == '[EN]' and info['speaker_id'] == 'megan'
    assert info['return_generation_state'] is True
    assert 'previous_audio_tokens' not in info and 'codec_previous_audio_tokens' not in info
    assert 'continuation_history' not in info


def test_history_keeps_every_speech_frame_and_actual_phoneme_id_without_encoder():
    prompt = _request()
    info = prompt['additional_information']
    assert prompt['prompt_token_ids'] == [0] * (7 + 3 + 10)
    assert 'multi_modal_data' not in prompt and 'mm_processor_kwargs' not in prompt
    assert info['continuation_history'] == 'native_previous_turn'
    assert info['previous_audio_tokens'] == [[2, 3], [4, 5], [6, 7]]
    assert info['previous_text'] == 'The previous sentence.'
    assert info['previous_phoneme_tokens'] == [1, 2, 3]
    assert info['timestamp_current_text_start'] == 7 + 3 + 6
    assert info['timestamp_current_text_count'] == 4
    assert info['codec_previous_audio_tokens'] == info['previous_audio_tokens']
    assert info['codec_silence_codes'] == [0, 1]


@pytest.mark.parametrize('missing', ['previous_text', 'previous_phoneme_tokens', 'previous_audio_tokens'])
def test_native_history_requires_all_three_previous_turn_components(missing):
    with pytest.raises(ValueError, match='together|requires previous_text'):
        _request(**{missing: None})


def test_empty_predicted_phoneme_sequence_is_not_replaced_with_regenerated_ipa():
    assert _request(previous_phoneme_tokens=[])['additional_information']['previous_phoneme_tokens'] == []


@pytest.mark.parametrize('codes', [[[2, 3], [33, 33]], [[2, 3], [32, 4]], [[2.5, 3.0]]])
def test_finalized_history_rejects_control_or_noninteger_codes_instead_of_trimming_speech(codes):
    with pytest.raises(ValueError, match='Finalized speech codes'):
        _request(previous_audio_tokens=codes)


def test_model_and_codec_history_windows_are_independent_and_inputs_remain_unmodified():
    tokens = np.array([[2, 3], [4, 5], [6, 7]], dtype=np.int64)
    before = tokens.copy()
    info = _request(previous_audio_tokens=tokens, codec_previous_audio_tokens=[[8, 9]])['additional_information']
    np.testing.assert_array_equal(tokens, before)
    assert info['previous_audio_tokens'] == before.tolist()
    assert info['codec_previous_audio_tokens'] == [[8, 9]]


def test_layout_only_prompt_tokens_cannot_reuse_another_turns_kv_prefix():
    first = _request()
    second = _request(previous_text='Different historical text.')
    assert first['prompt_token_ids'] == second['prompt_token_ids']
    assert first['cache_salt'] and second['cache_salt']
    assert first['cache_salt'] != second['cache_salt']


def test_native_history_rejects_cfg_and_previous_waveform_roundtrip():
    with pytest.raises(ValueError, match='CFG off'):
        _request(cfg_scale=2.5)
    with pytest.raises(ValueError, match='not a previous waveform'):
        _request(previous_audio=(np.ones(6400, dtype=np.float32), 16000))


def test_history_preserves_language_and_explicit_sampling_parameters():
    info = _request(language='en', temperature=0.5, top_k=10)['additional_information']
    assert info['temperature'] == 0.5 and info['top_k'] == 10 and info['context_text'] == '[EN]'


def test_legacy_user_audio_prompt_still_has_its_original_layout_and_no_new_metadata():
    arch = _arch()
    arch.codec_encoder_bundled = True
    silence = np.zeros(6400, dtype=np.float32)
    prompt = build_longform_prompt(
        'Legacy user input.', arch=arch, speaker_id='megan', conditioning_rows=7, user_audio=(silence, 16000)
    )
    assert prompt['prompt_token_ids'] == [0] * 7 + [arch.audio_input_token_id]
    assert prompt['multi_modal_data']['audio'][0][0] is silence
    assert prompt['mm_processor_kwargs'] == {'audio_roles': ['user']}
    assert 'cache_salt' not in prompt
    info = prompt['additional_information']
    assert info['top_k'] == 80 and info['reset_codec_on_segment'] is True
    assert not {'continuation_history', 'native_first_turn', 'return_generation_state', 'codec_context'} & info.keys()
