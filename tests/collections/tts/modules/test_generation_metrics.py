# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""EOS/step-limit percentages and native mixed-batch stopping integration."""
import math
from types import SimpleNamespace

import pytest

from nemo.collections.tts.modules.generation_metrics import (
    aggregate_generation_metrics,
    generation_filewise_metrics,
    generation_stop_status,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('eos,steps,reason', [(True, 2, 'eos'), (True, 10, 'eos'), (False, 10, 'max_decoder_steps')])
def test_actual_stop_state_and_eos_on_last_allowed_step(eos, steps, reason):
    status = generation_stop_status(eos, steps, 10)
    assert status['stop_reason'] == reason
    assert status['hit_max_decoder_steps'] == (reason == 'max_decoder_steps')


@pytest.mark.parametrize('eos,steps,limit', [(None, 1, 2), (True, True, 2), (False, -1, 2), (False, 1, 0)])
def test_invalid_stop_metadata_is_rejected(eos, steps, limit):
    with pytest.raises(ValueError):
        generation_stop_status(eos, steps, limit)


def test_percentage_is_over_turns_and_not_average_of_conversation_percentages():
    first = [generation_filewise_metrics(dict(generation_stop=generation_stop_status(False, 10, 10)))]
    second = [generation_filewise_metrics(dict(generation_stop=generation_stop_status(True, 10, 10)))] * 3
    metrics = aggregate_generation_metrics(first + second)
    assert metrics == {'eou_stop_fail_rate': 25.0}


def test_missing_or_early_unexplained_stop_is_not_assumed_success():
    rows = [
        generation_filewise_metrics({}),
        generation_filewise_metrics(dict(generation_stop=generation_stop_status(False, 2, 10))),
        generation_filewise_metrics(dict(generation_stop=generation_stop_status(False, 10, 10))),
    ]
    metrics = aggregate_generation_metrics(rows)
    assert set(metrics) == {'eou_stop_fail_rate'}
    assert math.isnan(metrics['eou_stop_fail_rate'])
    assert math.isnan(aggregate_generation_metrics([])['eou_stop_fail_rate'])


def test_inconsistent_metadata_is_not_silently_accepted():
    status = generation_stop_status(False, 10, 10)
    status['stop_reason'] = 'eos'
    with pytest.raises(ValueError, match='Inconsistent'):
        generation_filewise_metrics(dict(generation_stop=status))


@pytest.mark.parametrize('finish_steps', [(1, None), (1, 3), (3, 3)])
def test_native_infer_batch_preserves_per_item_eos_at_shared_step_cap(finish_steps):
    import torch

    from nemo.collections.tts.models.nemotron_tts.v2.base import NemotronTTSBase

    state = SimpleNamespace(
        finished=torch.zeros(2, dtype=torch.bool),
        text_tokens_seen=torch.zeros(2, dtype=torch.long),
        all_predictions=[],
        all_phoneme_predictions=[],
    )

    def step(**kwargs):
        current = len(state.all_predictions) + 1
        state.finished |= torch.tensor([limit is not None and current >= limit for limit in finish_steps])
        state.text_tokens_seen += 1
        codes = torch.zeros(2, 1, 1, dtype=torch.long)
        state.all_predictions.append(codes)
        return state, codes, None

    names = (
        'timestamps',
        'aligned_text_tokens',
        'aligned_text_tokens_lens',
        'timestamp_classes',
        'timestamp_classes_lens',
        'ctc_timestamp_tokens',
        'ctc_timestamp_probabilities',
        'ctc_timestamp_lens',
        'tts_ctc_tokens',
        'tts_ctc_probabilities',
        'tts_ctc_lens',
    )
    finalized = SimpleNamespace(
        audio=torch.zeros(2, 10),
        audio_len=torch.tensor([10, 10]),
        audio_codes=torch.zeros(2, 1, 1),
        audio_codes_len=torch.tensor([1, 1]),
        **dict.fromkeys(names),
    )
    model = SimpleNamespace(
        eos_id=2,
        output_sample_rate=16000,
        phoneme_tokenizer=None,
        streaming_init=lambda **_: state,
        streaming_step=step,
        streaming_finalize=lambda *_, **__: finalized,
    )
    batch = dict(
        text=torch.ones(2, 4, dtype=torch.long),
        text_lens=torch.tensor([4, 4]),
        context_text_tokens=torch.zeros(2, 1, dtype=torch.long),
        context_text_tokens_lens=torch.tensor([1, 1]),
        context_audio_codes=torch.zeros(2, 1, 1, dtype=torch.long),
        context_audio_codes_lens=torch.tensor([1, 1]),
    )
    output = NemotronTTSBase.infer_batch(model, batch, max_decoder_steps=3)
    assert [status['stop_reason'] for status in output.generation_status] == [
        'max_decoder_steps' if limit is None else 'eos' for limit in finish_steps
    ]
    assert all(status['decoder_steps'] == 3 for status in output.generation_status)


def test_regular_evaluation_exports_stop_metrics_without_timestamps(monkeypatch):
    from nemo.collections.tts.modules.magpietts_inference import evaluate_generated_audio as evaluation

    row = dict(cer=0.0, **generation_filewise_metrics(dict(generation_stop=generation_stop_status(False, 10, 10))))
    monkeypatch.setattr(evaluation, 'evaluate_dir', lambda **_: [row])
    monkeypatch.setattr(
        evaluation, 'compute_global_metrics', lambda **kw: aggregate_generation_metrics(kw['filewise_metrics'])
    )
    metrics, filewise = evaluation.evaluate('manifest', 'audio', 'generated', with_fcd=False)
    assert metrics['eou_stop_fail_rate'] == 100.0
    assert filewise[0]['generation_hit_max_decoder_steps'] is True
    assert filewise[0]['generation_stop_reason'] == 'max_decoder_steps'


def test_grouped_multiturn_csv_and_experiment_header_keep_regular_percentage(tmp_path):
    import csv

    from nemo.collections.tts.modules.magpietts_inference import utils

    rows = [
        dict(
            source_sample_idx=0,
            turn_id=1,
            **generation_filewise_metrics(dict(generation_stop=generation_stop_status(False, 10, 10))),
        ),
        dict(
            source_sample_idx=0,
            turn_id=0,
            **generation_filewise_metrics(dict(generation_stop=generation_stop_status(True, 8, 10))),
        ),
    ]
    grouped = utils._group_multiturn_filewise_metrics_by_sample(rows)
    assert grouped[0]['eou_stop_fail_rate'] == 50.0
    assert grouped[0]['generation_stop_reason_turns'] == ['eos', 'max_decoder_steps']
    path = tmp_path / 'grouped.csv'
    utils._write_grouped_multiturn_filewise_metrics_csv(str(path), grouped)
    with path.open() as stream:
        saved = list(csv.DictReader(stream))
    assert float(saved[0]['eou_stop_fail_rate']) == 50.0
    assert 'eou_stop_fail_rate' in utils.EXPERIMENT_METRICS_CSV_COLUMNS
    assert utils.GENERATION_METRIC_COLUMNS == ('eou_stop_fail_rate',)
    assert [key for key in utils.EXPERIMENT_METRICS_CSV_COLUMNS if key.startswith('timestamp_')] == [
        'timestamp_word_coverage',
        'timestamp_start_mae_ms',
        'timestamp_end_mae_ms',
        'timestamp_boundary_mae_ms',
    ]
    assert not any(key.startswith('generation_') for key in utils.EXPERIMENT_METRICS_CSV_COLUMNS)
    assert not any(key.startswith('generation_') and key.endswith('_count') for key in saved[0])
