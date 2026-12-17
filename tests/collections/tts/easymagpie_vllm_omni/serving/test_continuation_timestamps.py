# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Continuation context is causal evidence, not part of the current alignment."""
import json
from types import SimpleNamespace

import pytest
import torch
from easymagpie_vllm_omni.generation_state import GenerationStateCollector
from easymagpie_vllm_omni.timestamp_observer import V2TimestampObserver, _RequestState

pytestmark = pytest.mark.unit


def _observer():
    observer = V2TimestampObserver.__new__(V2TimestampObserver)
    observer.readout = None
    observer.text_bos_id = 1000
    observer.text_pad_id = 1002
    observer._queries = []
    state = _RequestState(keys=torch.empty(32, 1), prompt_end=14)
    state.alignment_input_indices = []
    observer._states = {'current': state}
    return observer, state


@pytest.mark.parametrize('chunks', [[14], [3, 6, 2, 3]])
def test_history_and_neutral_tail_are_not_current_text_occurrences(chunks):
    observer, state = _observer()
    # Prior text could contain the same IDs. Only current rows 9..11 count;
    # rows12..13 are native neutral USER-tail positions, not extra target text.
    info = {
        'request_id': 'current',
        'return_timestamps': True,
        'speaker_id': 'megan',
        '_omni_is_prefill': True,
        '_omni_prompt_len': 14,
        'text_prefill_num': 3,
        'timestamp_current_text_start': 9,
        'timestamp_current_text_count': 3,
        'text_tokens': [97, 97, 98, 99, 100],
    }
    offset = 0
    for length in chunks:
        info['_omni_num_computed_tokens'] = offset
        observer.register_query(torch.zeros(length, dtype=torch.long), info, {}, 0)
        offset += length
        state.key_length = offset
    assert state.positions == [9, 10, 11]
    assert [item['input_token_index'] for item in state.pending_registrations] == [0, 1, 2]
    assert [item['token_id'] for item in state.pending_registrations] == [97, 97, 98]
    assert state.codec_frames == 0


def test_invalid_current_timestamp_span_is_rejected():
    observer, _ = _observer()
    info = dict(
        request_id='current',
        return_timestamps=True,
        speaker_id='megan',
        _omni_is_prefill=True,
        _omni_num_computed_tokens=0,
        _omni_prompt_len=14,
        timestamp_current_text_start=13,
        timestamp_current_text_count=2,
    )
    with pytest.raises(ValueError, match='inside the request prefill'):
        observer.register_query(torch.zeros(14, dtype=torch.long), info, {}, 0)


def test_state_keeps_actual_warmup_phonemes_and_finalized_speech_only():
    collector = GenerationStateCollector(codebook_size=16, phoneme_eos_id=31)
    collector.update(
        SimpleNamespace(
            multimodal_output={
                'generation_audio_codes': torch.tensor([[-1, -1], [1, 2], [3, 4], [17, 17]]),
                'generation_audio_valid': torch.tensor([False, True, True, True]),
                'generation_phoneme_tokens': torch.tensor([[10], [11], [31], [12]]),
                'generation_phoneme_valid': torch.tensor([True, True, True, True]),
            }
        )
    )
    # Queued work after EOS cannot become context or create an extra frame.
    collector.update(
        SimpleNamespace(
            multimodal_output={
                'generation_audio_codes': [[5, 6]],
                'generation_audio_valid': [True],
                'generation_phoneme_tokens': [[13]],
                'generation_phoneme_valid': [True],
            }
        )
    )
    result = collector.finalize('Current sentence.')
    assert result['audio_codes'] == [[1, 2], [3, 4]]
    assert result['phoneme_tokens'] == [10, 11]
    assert result['audio_eos']
    assert not result['history_codec_reencoding_performed']


def test_state_does_not_guess_valid_predictions_from_control_values():
    collector = GenerationStateCollector(codebook_size=16)
    with pytest.raises(ValueError, match='explicit validity mask'):
        collector.update(SimpleNamespace(multimodal_output={'generation_audio_codes': [[1, 2]]}))


@pytest.mark.asyncio
async def test_opt_in_generation_state_needs_no_timestamp_model_and_starts_audio_at_zero():
    from easymagpie_vllm_omni.serving_timestamps import create_generation_stream
    from vllm.sampling_params import SamplingParams
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest

    class Adapter:
        def validate(self, request):
            assert request.extra_params == {'return_generation_state': True}

        def _model_config(self):
            return {'codebook_size': 16, 'phoneme_eos_id': 31}

        async def build(self, request, *_args):
            return SimpleNamespace(prompt={'additional_information': request.extra_params})

    class Engine:
        default_sampling_params_list = [SamplingParams(max_tokens=32)]

        async def generate(self, **_kwargs):
            yield SimpleNamespace(
                multimodal_output={
                    'audio': torch.zeros(1280),
                    'sr': 32000,
                    'generation_audio_codes': torch.tensor([[1, 2], [17, 17]]),
                    'generation_audio_valid': torch.tensor([True, True]),
                    'generation_phoneme_tokens': torch.tensor([[10], [31]]),
                    'generation_phoneme_valid': torch.tensor([True, True]),
                }
            )

    async def connected():
        return False

    service = SimpleNamespace(_tts_model_type='easymagpie', _get_tts_adapter=Adapter, engine_client=Engine())
    raw = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(openai_serving_speech=service)), is_disconnected=connected
    )
    request = OpenAICreateSpeechRequest(
        input='Current.', voice='megan', extra_params={'return_generation_state': True}
    )
    response = await create_generation_stream(request, raw)
    events = [json.loads(line) async for line in response.body_iterator]
    assert [event['type'] for event in events] == ['speech.start', 'audio.chunk', 'generation.state', 'speech.done']
    assert events[1]['sample_offset'] == 0
    assert events[2]['audio_codes'] == [[1, 2]]
    assert events[2]['phoneme_tokens'] == [10]
    assert events[3]['audio_samples'] == 1280


def test_finalized_history_phonemes_drop_bos_pad_eos_but_retain_unknown():
    collector = GenerationStateCollector(codebook_size=16, phoneme_eos_id=31, phoneme_bos_id=29, phoneme_pad_id=30)
    collector.update(
        SimpleNamespace(
            multimodal_output={
                'generation_phoneme_tokens': [[29], [10], [30], [28], [31], [12]],
                'generation_phoneme_valid': [True] * 6,
            }
        )
    )
    assert collector.finalize('Current.')['phoneme_tokens'] == [10, 28]


@pytest.mark.asyncio
async def test_http_history_uses_native_prompt_and_keeps_current_target_separate(monkeypatch):
    from easymagpie_vllm_omni import longform
    from easymagpie_vllm_omni.serving_adapter import _build_adapter_cls

    seen = {}

    def build(text, **kwargs):
        seen.update(text=text, **kwargs)
        return {
            'prompt_token_ids': [0] * 20,
            'additional_information': {'continuation_history': 'native_previous_turn'},
        }

    monkeypatch.setattr(longform, 'build_turn_prompt', build)
    adapter = _build_adapter_cls()(SimpleNamespace(engine_client=None))
    adapter._arch = lambda: SimpleNamespace(require_native_history_prefill=lambda: None, frame_stacking_factor=1)
    adapter._prompt_len = lambda _voice: 2
    adapter._text_stream_metadata = lambda: (99, 4)
    adapter._model_tokenizer = lambda: SimpleNamespace(encode=lambda *_args, **_kwargs: [10, 11])
    extra = {
        'previous_text': 'Prior sentence.',
        'previous_audio_tokens': [[1, 2], [3, 4]],
        'previous_phoneme_tokens': [7, 8],
        'return_generation_state': True,
        'codec_context': 'previous_current',
    }
    request = SimpleNamespace(input='Current sentence.', voice='megan', ref_audio=None, extra_params=extra)
    assert adapter.validate(request) is None
    prepared = await adapter.build(request, [], False)
    assert 'user_audio' not in seen
    assert seen['previous_text'] == extra['previous_text']
    assert seen['previous_audio_tokens'] == extra['previous_audio_tokens']
    assert seen['previous_phoneme_tokens'] == extra['previous_phoneme_tokens']
    assert seen['return_generation_state']
    assert prepared.prompt['additional_information']['text_tokens'] == [10, 11, 99]
    assert prepared.prompt['additional_information']['codec_previous_audio_tokens'] == extra['previous_audio_tokens']
    assert 'multi_modal_data' not in prepared.prompt


@pytest.mark.parametrize(
    'extra',
    [
        {'previous_audio_tokens': [[1, 2]]},
        {'previous_text': 'Prior.', 'previous_audio_tokens': [[1, 2]]},
        {'return_generation_state': 'yes'},
        {'codec_previous_audio_tokens': [[1, 2]]},
    ],
)
def test_http_rejects_partial_or_ambiguous_optional_history(extra):
    from easymagpie_vllm_omni.serving_adapter import _validate_continuation_options

    assert _validate_continuation_options(extra)


def test_http_accepts_empty_actual_phonemes_after_an_immediate_phoneme_eos():
    from easymagpie_vllm_omni.serving_adapter import _validate_continuation_options

    assert (
        _validate_continuation_options(
            {'previous_text': 'Prior.', 'previous_audio_tokens': [[1, 2]], 'previous_phoneme_tokens': []}
        )
        is None
    )


def test_prediction_state_transport_drains_frames_along_the_frame_axis():
    from easymagpie_vllm_omni.timestamp_observer import patch_alignment_transport
    from vllm_omni.outputs import output_modality
    from vllm_omni.utils.mm_outputs import partition_flat_payload, to_payload_element

    patch_alignment_transport()
    values = {
        'generation_audio_codes': torch.tensor([[1, 2], [3, 4]]),
        'generation_audio_valid': torch.tensor([True, True]),
        'generation_audio_eos': torch.tensor([False, False]),
        'generation_phoneme_tokens': torch.tensor([[7], [8]]),
        'generation_phoneme_valid': torch.tensor([True, True]),
        'generation_head_triggered': torch.tensor([False, False]),
    }
    inter_stage, client = partition_flat_payload(values)
    assert not inter_stage and client.keys() == values.keys()
    for key, value in values.items():
        assert key in output_modality.DRAINABLE_MODALITIES
        strategy = output_modality.get_accumulation_strategy(output_modality.OutputModality.AUDIO, key)
        assert strategy == output_modality.TensorAccumulationStrategy.CONCAT_DIM0
        sliced = to_payload_element(value, idx=1, start=1, end=2, seq_len=2)
        assert torch.equal(sliced, value[1:2])


def test_codec_window_capability_is_explicit_for_stacked_codecs():
    from easymagpie_vllm_omni.serving_adapter import _build_adapter_cls

    adapter = _build_adapter_cls()(SimpleNamespace(engine_client=None))
    adapter._arch = lambda: SimpleNamespace(frame_stacking_factor=2)
    request = SimpleNamespace(input='Current.', ref_audio=None, extra_params={'codec_context': 'previous_current'})
    assert 'frame_stacking_factor=1' in adapter.validate(request)


def test_http_capabilities_honor_only_talker_deployment_overrides(monkeypatch):
    from easymagpie_vllm_omni import serving_adapter

    adapter = serving_adapter._build_adapter_cls()(
        SimpleNamespace(
            engine_client=SimpleNamespace(
                stage_configs=[
                    {'engine_args': {'hf_overrides': {'longform': True}}},
                    {'engine_args': {'hf_overrides': {'longform': False, 'codebook_size': 1}}},
                ]
            )
        )
    )
    adapter._model_config = lambda: {'longform': False, 'codebook_size': 1024}
    monkeypatch.setattr(serving_adapter, 'EasyMagpieOmniArch', SimpleNamespace(from_hf_config=lambda config: config))
    assert adapter._arch().longform is True
    assert adapter._arch().codebook_size == 1024


@pytest.mark.parametrize('prefill', [True, False])
def test_selected_head_needs_no_trained_readout_context_or_phoneme_classification(prefill):
    from easymagpie_vllm_omni.easymagpie import EasyMagpieTTSForConditionalGeneration

    model = SimpleNamespace(_timestamp_observer=SimpleNamespace(readout=None))
    result = EasyMagpieTTSForConditionalGeneration._timestamp_readout_inputs(
        model,
        {'_omni_num_computed_tokens': 0, '_omni_is_prefill': prefill},
        0,
        {'_timestamp_text_start_position': 9},
    )
    assert result == {'phoneme_positions': (), 'text_start_position': 9}
