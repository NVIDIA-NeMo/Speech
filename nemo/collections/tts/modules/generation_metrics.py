# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regular generation-stop metrics, independent of ASR and timestamp extraction."""
import math

GENERATION_METRIC_COLUMNS = (
    'eou_stop_fail_rate',
    'generation_max_steps_count',
    'generation_turn_count',
    'generation_status_count',
    'generation_unknown_stop_count',
)


def generation_stop_status(eos_predicted, decoder_steps, max_decoder_steps):
    """Classify the actual loop exit; accepted EOS takes precedence at the cap.

    For batched inference ``decoder_steps`` is the loop's shared limit counter;
    an item that finished earlier still counts as EOS, never as a truncation.
    Multiturn callers pass the current response's counter and accepted terminal
    EOS condition before resetting the reusable streaming state.
    """
    if not isinstance(eos_predicted, bool):
        raise ValueError('eos_predicted must be a boolean from the decoder stop state')
    if isinstance(decoder_steps, bool) or not isinstance(decoder_steps, int) or decoder_steps < 0:
        raise ValueError('decoder_steps must be a nonnegative integer')
    if isinstance(max_decoder_steps, bool) or not isinstance(max_decoder_steps, int) or max_decoder_steps <= 0:
        raise ValueError('max_decoder_steps must be a positive integer')
    hit_limit = not eos_predicted and decoder_steps >= max_decoder_steps
    return dict(
        eos_predicted=eos_predicted,
        hit_max_decoder_steps=hit_limit,
        decoder_steps=decoder_steps,
        max_decoder_steps=max_decoder_steps,
        stop_reason='eos' if eos_predicted else 'max_decoder_steps' if hit_limit else 'unknown',
    )


def generation_filewise_metrics(record):
    """Flatten native stop metadata; old/missing metadata stays explicitly unknown."""
    status = record.get('generation_stop')
    if status is None:
        return dict(generation_stop_reason='unknown')
    expected = generation_stop_status(status['eos_predicted'], status['decoder_steps'], status['max_decoder_steps'])
    if status != expected:
        raise ValueError('Inconsistent generation-stop metadata')
    return {'generation_' + key: value for key, value in status.items()}


def aggregate_generation_metrics(filewise):
    """Percentage over all generated turns; incomplete legacy data gives NaN.

    Counts remain available when some statuses are unknown. Missing records are
    never treated as successful EOS stops or removed from the turn denominator.
    """
    total = len(filewise)
    eos = sum(row.get('generation_stop_reason') == 'eos' for row in filewise)
    capped = sum(row.get('generation_stop_reason') == 'max_decoder_steps' for row in filewise)
    known = eos + capped
    return dict(
        eou_stop_fail_rate=100.0 * capped / total if total and known == total else math.nan,
        generation_max_steps_count=capped,
        generation_turn_count=total,
        generation_status_count=known,
        generation_unknown_stop_count=total - known,
    )
