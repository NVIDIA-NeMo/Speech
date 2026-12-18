# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure CPU checks for coverage, reference policy and existing lattice parity."""
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def metrics():
    return _load('word_timestamp_metrics_test', ROOT / 'nemo/collections/tts/modules/attention_timestamp_metrics.py')


def test_raw_ctc_bounds_are_used_instead_of_training_partition(metrics):
    pred = dict(audio_duration_seconds=1, word_alignment=dict(words=[dict(word='first', start=0.1, end=0.5)]))
    ref = dict(words=[dict(word='first', start=0, end=1, ctc_start=0.2, ctc_end=0.6)], error=None)
    result = metrics.score_word_alignment(pred, ref)
    assert result['timestamp_word_coverage'] == 1
    assert result['timestamp_start_mae_ms'] == pytest.approx(100)
    assert result['timestamp_end_mae_ms'] == pytest.approx(100)
    assert result['timestamp_start_bias_ms'] == pytest.approx(-100)
    assert result['timestamp_end_bias_ms'] == pytest.approx(-100)


def test_missing_and_invalid_words_remain_in_coverage_denominator(metrics):
    words = [
        dict(word='one', start=0, end=0.2),
        dict(word='two', start=None, end=None),
        dict(word='three', start=0.4, end=2),
    ]
    refs = [dict(word=word['word'], ctc_start=i * 0.2, ctc_end=(i + 1) * 0.2) for i, word in enumerate(words)]
    result = metrics.score_word_alignment(
        dict(audio_duration_seconds=1, word_alignment=dict(words=words)), dict(words=refs)
    )
    assert result['timestamp_total_words'] == 3
    assert result['timestamp_covered_words'] == result['timestamp_compared_words'] == 1
    assert result['timestamp_word_coverage'] == pytest.approx(1 / 3)
    assert result['timestamp_invalid_intervals'] == 1


def test_reference_failure_is_visible_and_does_not_erase_model_coverage(metrics):
    pred = dict(audio_duration_seconds=1, word_alignment=dict(words=[dict(word='one', start=0, end=0.2)]))
    result = metrics.score_word_alignment(pred, dict(words=[], error='no_legal_ctc_path'))
    assert result['timestamp_word_coverage'] == 1
    assert result['timestamp_reference_failures'] == 1
    assert result['timestamp_compared_words'] == result['timestamp_reference_words'] == 0
    assert math.isnan(result['timestamp_boundary_mae_ms'])


def test_aggregation_is_word_weighted_not_utterance_weighted(metrics):
    values = []
    for count, shift in [(1, 1.0), (9, 0.0)]:
        words = [dict(word=str(i), start=i + shift, end=i + shift + 0.5) for i in range(count)]
        refs = [dict(word=str(i), ctc_start=i, ctc_end=i + 0.5) for i in range(count)]
        values.append(
            metrics.score_word_alignment(
                dict(audio_duration_seconds=20, word_alignment=dict(words=words)), dict(words=refs)
            )
        )
    result = metrics.aggregate_timestamp_metrics(values)
    assert set(result) == set(metrics.TIMESTAMP_METRIC_COLUMNS)
    assert len(result) == 4
    assert result['timestamp_word_coverage'] == 1.0
    assert result['timestamp_start_mae_ms'] == pytest.approx(100)
    assert result['timestamp_end_mae_ms'] == pytest.approx(100)
    assert result['timestamp_boundary_mae_ms'] == pytest.approx(100)
    assert metrics.aggregate_timestamp_metrics([{}]) == {}


def test_repeated_occurrences_and_missing_tail_are_preserved(metrics, monkeypatch):
    text = 'go go kiwi'
    monkeypatch.setattr(metrics, '_alignment_units', lambda *_: [dict(word=word) for word in text.split()])
    record = _record(text, [(0, 2), (3, 5), (6, 10)], [[0.98, 0, 0], [0, 0.98, 0], [0, 0.98, 0]])
    metrics.prepare_word_alignment(record, _tokenizer(text, [(0, 2), (3, 5), (6, 10)]), 'en')
    first, second, tail = record['word_alignment']['words']
    assert (first['word'], first['start'], first['end']) == ('go', 0, 1)
    assert (second['word'], second['start'], second['end']) == ('go', 1, 3)
    assert tail['start'] is None and tail['end'] is None
    assert all('posterior_probabilities' not in frame for frame in record['frames'])
    # Physical decoder queries may have the five-step delay; saved audio begins at zero.
    assert record['frames'][0]['query_position'] == 5 and first['start'] == 0


def test_multiturn_eos_only_audio_reports_missing_words_instead_of_crashing(metrics, monkeypatch):
    monkeypatch.setattr(metrics, '_alignment_units', lambda *_: [dict(word='one')])
    record = _record('one', [(0, 3)], [])
    record.update(source_turn_index=0, frame_step_seconds=0.08, audio_duration_seconds=0.08)
    metrics.prepare_word_alignment(record, _tokenizer('one', [(0, 3)]), 'en')
    word = record['word_alignment']['words'][0]
    assert word['start'] is None and word['end'] is None
    assert record['word_alignment']['unobserved_audio_tail_seconds'] == 0.08
    scored = metrics.score_word_alignment(record, dict(words=[], error='too_short'))
    assert scored['timestamp_word_coverage'] == 0.0
    assert math.isnan(scored['timestamp_boundary_mae_ms'])


@pytest.mark.parametrize('multiturn,duration', [(True, 0.16), (False, 0.08)])
def test_empty_trace_does_not_hide_unexplained_missing_audio(metrics, monkeypatch, multiturn, duration):
    monkeypatch.setattr(metrics, '_alignment_units', lambda *_: [dict(word='one')])
    record = _record('one', [(0, 3)], [])
    record.update(frame_step_seconds=0.08, audio_duration_seconds=duration)
    if multiturn:
        record['source_turn_index'] = 0
    with pytest.raises(ValueError, match='frame clock.*observed_end='):
        metrics.prepare_word_alignment(record, _tokenizer('one', [(0, 3)]), 'en')


def test_multiturn_terminal_silence_does_not_extend_the_last_word(metrics, monkeypatch):
    monkeypatch.setattr(metrics, '_alignment_units', lambda *_: [dict(word='one')])
    record = _record('one', [(0, 3)], [[0.99]])
    record.update(source_turn_index=0, frame_step_seconds=1.0, audio_duration_seconds=2.0)
    metrics.prepare_word_alignment(record, _tokenizer('one', [(0, 3)]), 'en')
    alignment = record['word_alignment']
    assert alignment['words'][0]['end'] == 1.0
    assert alignment['unobserved_audio_tail_seconds'] == 1.0
    assert alignment['tail_policy'] == 'native_multiturn_terminal_codec_step_without_attention'
    too_long = _record('one', [(0, 3)], [[0.99]])
    too_long.update(source_turn_index=0, frame_step_seconds=1.0, audio_duration_seconds=2.1)
    with pytest.raises(ValueError, match='frame clock'):
        metrics.prepare_word_alignment(too_long, _tokenizer('one', [(0, 3)]), 'en')


def test_aggregated_tokenizer_offsets_are_resolved_before_roundtrip(metrics):
    text, offsets = 'go kiwi', [(0, 2), (3, 7)]
    tokenizer = SimpleNamespace(
        tokenizers={'phoneme': object(), 'text': _tokenizer(text, offsets)},
        tokenizer_offsets={'phoneme': 0, 'text': 100},
        num_tokens_per_tokenizer={'phoneme': 100, 'text': 200},
    )
    record = dict(expected_input_token_ids=[100, 101], expected_input_text=text)
    assert metrics._input_encoding(record, tokenizer) == (text, offsets)
    record['expected_input_token_ids'] = [99, 100]
    with pytest.raises(ValueError, match='one unambiguous text tokenizer'):
        metrics._input_encoding(record, tokenizer)


@pytest.mark.parametrize('seed', range(8))
def test_lattice_matches_existing_serving_decoder(metrics, monkeypatch, seed):
    path = Path(
        os.environ.get(
            'TIMESTAMP_LATTICE_REFERENCE',
            ROOT / 'tools/easymagpie_vllm_omni/easymagpie_vllm_omni/streaming_lattice.py',
        )
    )
    if not path.exists():
        pytest.skip('Existing serving lattice reference not present in this source snapshot')
    monkeypatch.delenv('EASYMAGPIE_LATTICE_BACKEND', raising=False)
    reference = _load('existing_serving_lattice_test', path).WordLattice()
    text = 'amber amber silver'
    offsets = [(0, 5), (6, 11), (12, 18)]
    monkeypatch.setattr(metrics, '_alignment_units', lambda *_: [dict(word=word) for word in text.split()])
    probabilities = np.random.default_rng(seed).dirichlet([1, 1, 1, 1], size=20)
    if seed == 0:
        probabilities[:] = [0.25, 0.25, 0.25, 0.25]  # Explicit tie-breaking case.
    record = _record(text, offsets, probabilities[:, :3].tolist())
    for frame, values in zip(record['frames'], probabilities):
        frame['posterior_blank_probability'] = float(values[-1])
    reference.grow(3)
    for index, values in enumerate(probabilities):
        # Same full-cache normalization and residual blank as production pooling.
        mass = values[:3] / values.sum()
        with np.errstate(divide='ignore'):
            row = np.log(np.r_[max(0.0, 1 - mass.sum()), mass])
        reference.push(row, index, index + 1)
    reference.closed = True
    expected, _ = reference.snapshot()
    metrics.prepare_word_alignment(record, _tokenizer(text, offsets), 'en')
    assert [(word['start'], word['end']) for word in record['word_alignment']['words']] == [
        (word['start'], word['end']) for word in expected
    ]


def test_cjk_and_decomposed_unicode_offsets_preserve_first_character(metrics):
    words = metrics._unit_spans('猫猫', [dict(word='猫'), dict(word='猫')])
    assert [(word['char_start'], word['char_end']) for word in words] == [(0, 1), (1, 2)]
    word = metrics._unit_spans('cafe\u0301!', [dict(word='café!')])[0]
    assert word['char_start'] == 0 and word['char_end'] == 5


def test_actual_tokenized_text_wins_over_different_manifest_text(metrics, monkeypatch):
    text = 'one'
    record = _record(text, [(0, 3)], [[0.98]])
    record['expected_input_text'] = '1'
    monkeypatch.setattr(metrics, '_alignment_units', lambda *_: [dict(word='one')])
    metrics.prepare_word_alignment(record, _tokenizer(text, [(0, 3)]), 'en')
    assert record['word_alignment']['input_text'] == text


def test_text_only_normalized_posteriors_cannot_hide_missing_blank(metrics, monkeypatch):
    text = 'one'
    monkeypatch.setattr(metrics, '_alignment_units', lambda *_: [dict(word='one')])
    record = _record(text, [(0, 3)], [[1.0]])
    record['frames'][0]['posterior_blank_probability'] = 0.3
    with pytest.raises(ValueError, match='text-only normalization'):
        metrics.prepare_word_alignment(record, _tokenizer(text, [(0, 3)]), 'en')


def test_dataset_overrides_retain_opt_in_metric_settings():
    module = _load(
        'evaluation_config_for_timestamp_test',
        ROOT / 'nemo/collections/tts/modules/magpietts_inference/evaluation_config.py',
    )
    assert module.EvaluationConfig().with_timestamp_metrics is False
    config = module.EvaluationConfig(with_timestamp_metrics=True, timestamp_aligner_path='/reference')
    resolved = module.resolve_evaluation_config_for_dataset(config, dict(language='ja'))
    assert resolved.language == 'ja' and resolved.with_timestamp_metrics
    assert resolved.timestamp_aligner_path == '/reference'


@pytest.mark.parametrize('retain', [False, True])
def test_posterior_capture_is_opt_in_and_keeps_explicit_blank(retain):
    torch = pytest.importorskip('torch')
    alignment = _load(
        'attention_alignment_for_metrics_test', ROOT / 'nemo/collections/tts/modules/attention_alignment.py'
    )
    session = alignment.StreamingTimestampSession(1, 0.08, 1, dict(enabled=True, retain_posteriors=retain))
    session.register_text(0, 0, 10)
    session.register_text(0, 1, 11)
    request = session.make_readout_request(5)
    session.observe_readout(request, [torch.tensor([[0.1, 0.7, 0.2]])])
    session.observe_row(0, 5, 1)
    frame = session.snapshots(finalize=True, audio_lengths=[0.08])[0]['frames'][0]
    assert frame['start'] == 0 and frame['end'] == 0.08
    assert ('posterior_probabilities' in frame) == retain
    if retain:
        assert frame['posterior_token_indices'] == [0, 1]
        assert frame['posterior_probabilities'] == pytest.approx([0.1, 0.7])
        assert frame['posterior_blank_probability'] == pytest.approx(0.2)
    assert alignment.resolve_timestamp_config()['retain_posteriors'] is False


def test_reference_pass_uses_actual_input_and_restores_sampling_rng(metrics, monkeypatch, tmp_path):
    torch = pytest.importorskip('torch')
    sf = pytest.importorskip('soundfile')
    module_name = 'nemo.collections.tts.modules.nemotron_tts.v2.nemotron_asr_aligner'
    fake = ModuleType(module_name)

    class Teacher(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            torch.rand(3)

        def forward(self, audio, lengths, rate, texts, languages):
            torch.rand(3)
            assert texts == ['one'] and languages == ['en']
            assert lengths.tolist() == [4800] and rate == 16000
            return [dict(words=[dict(word='one', ctc_start=0.01, ctc_end=0.21)], error=None)]

    fake.NemotronASRTimestampAligner = Teacher
    monkeypatch.setitem(sys.modules, module_name, fake)
    audio = tmp_path / 'predicted_audio_0.wav'
    sf.write(audio, np.zeros(4800, dtype=np.float32), 16000)
    trace = dict(
        predicted_audio_filepath=str(audio),
        audio_duration_seconds=0.3,
        word_alignment=dict(
            decoder='lattice_original_scores',
            input_text='one',
            language='en',
            words=[dict(word='one', start=0.02, end=0.2)],
        ),
    )
    audio.with_suffix('.timestamps.json').write_text(json.dumps(trace))
    before = torch.random.get_rng_state().clone()
    values = metrics.evaluate_timestamp_metrics(
        [str(audio)], [dict(text='1')], snapshot_path='/fake', language='en', device='cpu', batch_size=1
    )
    assert torch.equal(before, torch.random.get_rng_state())
    assert values[0]['timestamp_start_mae_ms'] == pytest.approx(10)
    assert values[0]['timestamp_compared_words'] == 1


def test_reference_resampling_trims_padding_without_torchaudio():
    torch = pytest.importorskip('torch')
    module = _load(
        'nemotron_resampler_for_metrics_test',
        ROOT / 'nemo/collections/tts/modules/nemotron_tts/v2/nemotron_asr_aligner.py',
    )
    source = torch.arange(128, dtype=torch.float32).reshape(2, 64) / 128
    padded = source.clone()
    padded[0, 32:] = float('nan')
    padded[1, 24:] = float('nan')
    expected, lengths = module._resample_turns(source, [32, 24], [0, 1], 32000)
    observed, actual_lengths = module._resample_turns(padded, [32, 24], [0, 1], 32000)
    assert actual_lengths.tolist() == lengths.tolist() == [16, 12]
    torch.testing.assert_close(observed, expected, atol=0, rtol=0)
    assert torch.isfinite(observed).all()


@pytest.mark.parametrize('enabled', [False, True])
def test_public_evaluation_wrapper_forwards_timestamp_controls(monkeypatch, enabled):
    pytest.importorskip('torch')
    from nemo.collections.tts.modules.magpietts_inference import evaluate_generated_audio
    from nemo.collections.tts.modules.magpietts_inference.evaluation_config import EvaluationConfig

    captured = {}

    def collect(**kwargs):
        captured.update(kwargs)
        if not enabled:
            return []
        return [
            dict(
                cer=0.0,
                timestamp_total_words=2,
                timestamp_start_absolute_error_sum_ms=30.0,
                timestamp_word_errors=[dict(word='one', start_error_ms=30.0)],
                timestamp_metrics_filepath='/generated/result.timestamp_metrics.json',
                internal_field='not exported',
            )
        ]

    monkeypatch.setattr(evaluate_generated_audio, 'evaluate_dir', collect)
    monkeypatch.setattr(evaluate_generated_audio, 'compute_global_metrics', lambda **_: {})
    config = EvaluationConfig(
        with_fcd=False,
        with_timestamp_metrics=enabled,
        timestamp_aligner_path='/reference',
        timestamp_aligner_batch_size=2,
    )
    _, filewise = evaluate_generated_audio.evaluate_with_config('manifest', 'reference', 'generated', config)
    assert captured['with_timestamp_metrics'] is enabled
    assert captured['timestamp_aligner_path'] == '/reference'
    assert captured['timestamp_aligner_batch_size'] == 2
    if enabled:
        assert filewise[0]['timestamp_total_words'] == 2
        assert filewise[0]['timestamp_start_absolute_error_sum_ms'] == 30.0
        assert filewise[0]['timestamp_word_errors'][0]['word'] == 'one'
        assert filewise[0]['timestamp_metrics_filepath'].endswith('.timestamp_metrics.json')
        assert 'internal_field' not in filewise[0]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _tokenizer(text, offsets):
    return SimpleNamespace(
        ids_to_text=lambda _: text,
        tokenizer=lambda value, **_: dict(
            input_ids=list(range(len(offsets))) if value == text else [999], offset_mapping=offsets
        ),
    )


def _record(text, offsets, probabilities):
    return dict(
        expected_input_text=text,
        expected_input_token_ids=list(range(len(offsets))),
        audio_duration_seconds=len(probabilities),
        frames=[
            dict(
                start=index,
                end=index + 1,
                query_position=index + 5,
                posterior_token_indices=list(range(len(offsets))),
                posterior_probabilities=values,
                posterior_blank_probability=max(0.0, 1 - sum(values)),
            )
            for index, values in enumerate(probabilities)
        ],
    )


@pytest.mark.parametrize('frame_count', [0, 1, 3])
def test_explicit_decoder_padding_is_unassigned(metrics, monkeypatch, frame_count):
    monkeypatch.setattr(metrics, '_alignment_units', lambda *_: [dict(word='up')])
    record = _record('up', [(0, 2)], [[0.98]] * frame_count)
    for index, frame in enumerate(record['frames']):
        frame.update(start=index * 0.08, end=(index + 1) * 0.08)
    record.update(
        audio_duration_seconds=0.32,
        frame_step_seconds=0.08,
        decoder_padding_interval=dict(start=frame_count * 0.08, end=0.32),
    )
    metrics.prepare_word_alignment(record, _tokenizer('up', [(0, 2)]), 'en')
    alignment = record['word_alignment']
    assert alignment['tail_policy'] == 'codec_decoder_padding_without_attention'
    assert alignment['words'][0]['end'] == (frame_count * 0.08 if frame_count else None)


@pytest.mark.parametrize('start,end', [(0.1, 0.32), (0.24, 0.4), (float('nan'), 0.32)])
def test_inconsistent_decoder_padding_does_not_hide_clock_errors(metrics, monkeypatch, start, end):
    monkeypatch.setattr(metrics, '_alignment_units', lambda *_: [dict(word='up')])
    record = _record('up', [(0, 2)], [[0.98]])
    record['frames'][0].update(start=0.0, end=0.24)
    record.update(audio_duration_seconds=0.32, decoder_padding_interval=dict(start=start, end=end))
    with pytest.raises(ValueError, match='frame clock'):
        metrics.prepare_word_alignment(record, _tokenizer('up', [(0, 2)]), 'en')
