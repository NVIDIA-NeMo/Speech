# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Word coverage and raw-CTC boundary errors for generated, turn-local audio.

No ASR hypothesis or WER filter enters these metrics. The optional lattice uses
the same float64 recurrence and first-index ties as the serving implementation.
Its final causal prefix may revise earlier boundaries; it is not an irrevocable
streaming timestamp or a measurement of timestamp publication latency.
"""
from __future__ import annotations

import gc
import json
import math
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

TIMESTAMP_METRIC_COLUMNS = (
    'timestamp_word_coverage',
    'timestamp_start_mae_ms',
    'timestamp_end_mae_ms',
    'timestamp_boundary_mae_ms',
)

_TIMESTAMP_COUNT_COLUMNS = (
    'timestamp_total_words',
    'timestamp_covered_words',
    'timestamp_compared_words',
    'timestamp_reference_words',
    'timestamp_reference_failures',
    'timestamp_invalid_intervals',
)


def prepare_word_alignment(record, tokenizer, language=None):
    """Pool full-cache posteriors and save compact original-score word intervals.

    Token offsets must reproduce the actual input IDs losslessly. Word units
    follow the teacher policy (lexical characters for zh/ja). The existing audio
    origin/crop already removes speech warmup; no fitted token/time shift is used.
    Full posterior rows are discarded after decoding to keep sidecars compact.
    """
    text, offsets = _input_encoding(record, tokenizer)
    units = _alignment_units(text, language)
    words = _unit_spans(text, units)
    owners = [
        [i for i, word in enumerate(words) if max(left, word['char_start']) < min(right, word['char_end'])]
        for left, right in offsets
    ]
    frames = record.get('frames', [])
    count = len(words)
    states = np.arange(2 * count + 1)
    skipped = np.maximum(0, states[None] // 2 - (states[:, None] + 1) // 2)
    transition = -2.0 * skipped.astype(np.float64)
    transition[states[None] < states[:, None]] = -np.inf
    scores, backs = None, []
    previous_end = 0.0
    for frame in frames:
        start, end = float(frame['start']), float(frame['end'])
        if not math.isfinite(start + end) or abs(start - previous_end) > 1e-7 or end <= start:
            raise ValueError('Timestamp metric frames must be contiguous on the saved-audio clock')
        indices = frame.get('posterior_token_indices')
        values = frame.get('posterior_probabilities')
        blank = frame.get('posterior_blank_probability')
        if indices is None or values is None or blank is None or len(indices) != len(values):
            raise ValueError('Timestamp metrics require retained full-cache posterior rows')
        values = np.asarray(values, dtype=np.float64)
        total = float(values.sum() + blank)
        if not np.isfinite(values).all() or (values < 0).any() or not math.isfinite(blank) or blank < 0:
            raise ValueError('Timestamp posterior probabilities must be nonnegative and finite')
        if not math.isclose(total, 1.0, abs_tol=2e-5):
            raise ValueError('Expected text plus blank probabilities, without text-only normalization')
        mass = np.zeros(count, dtype=np.float64)
        for index, probability in zip(indices, values / total):
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(owners):
                raise ValueError('Timestamp posterior token index is outside the requested input')
            for owner in owners[index]:
                mass[owner] += probability / len(owners[index])
        with np.errstate(divide='ignore'):
            log_probabilities = np.log(np.r_[max(0.0, 1.0 - mass.sum()), mass])
        emission = np.empty(len(states), dtype=np.float64)
        emission[::2], emission[1::2] = log_probabilities[0], log_probabilities[1:]
        if scores is None:
            scores = emission - 2.0 * (states // 2)
            back = np.zeros(len(states), dtype=np.int32)
        else:
            candidates = scores[:, None] + transition
            back = candidates.argmax(0).astype(np.int32)
            scores = candidates[back, states] + emission
        if not np.isfinite(scores).any():
            raise ValueError('No legal original-score word lattice path')
        backs.append(back)
        previous_end = end
    duration = float(record['audio_duration_seconds'])
    unobserved_tail = duration - previous_end
    # The native multiturn runner retains the terminal EOS codec step as
    # silence, while observe_audio deliberately records zero frames for EOS.
    # An immediate EOS can therefore leave a one-step waveform and no frames.
    # Keep that audio on its original clock without extending any word into it.
    terminal_silence = (
        'source_turn_index' in record and 0 <= unobserved_tail <= float(record.get('frame_step_seconds', 0)) + 1e-6
    )
    # Codec decoding pads short sequences to its minimum input length. Only
    # accept an explicitly recorded interval adjoining the observed frames;
    # never stretch the final word into this unobserved decoder padding.
    padding = record.get('decoder_padding_interval')
    decoder_padding = (
        isinstance(padding, dict)
        and math.isfinite(float(padding.get('start', math.nan)))
        and math.isfinite(float(padding.get('end', math.nan)))
        and abs(float(padding['start']) - previous_end) <= 1e-6
        and abs(float(padding['end']) - duration) <= 1e-6
        and float(padding['end']) > float(padding['start']) >= 0
    )
    if (
        not math.isfinite(duration)
        or duration < 0
        or (abs(unobserved_tail) > 1e-6 and not terminal_silence and not decoder_padding)
    ):
        raise ValueError(
            'Timestamp posterior frame clock differs from the saved waveform: '
            f'audio={duration:.9f}s, observed_end={previous_end:.9f}s, '
            f'unobserved_tail={unobserved_tail:.9f}s, frames={len(frames)}, '
            f'turn={record.get("source_turn_index")}'
        )
    path = np.empty(len(backs), dtype=np.int32)
    if backs:
        path[-1] = scores.argmax()
        for time in range(len(backs) - 1, 0, -1):
            path[time - 1] = backs[time][path[time]]
    for index, word in enumerate(words):
        selected = np.flatnonzero(path == 2 * index + 1)
        word.update(
            start=float(frames[int(selected[0])]['start']) if selected.size else None,
            end=float(frames[int(selected[-1])]['end']) if selected.size else None,
        )
    record['word_alignment'] = dict(
        decoder='lattice_original_scores',
        skip_penalty=2.0,
        endpoint='free',
        policy='final_causal_prefix_revisions_allowed',
        input_text=text,
        language=language,
        unit_policy='Nemotron3.5 timestamp units; punctuation-only units excluded',
        unobserved_audio_tail_seconds=max(0.0, unobserved_tail),
        tail_policy=(
            'codec_decoder_padding_without_attention'
            if decoder_padding
            else 'native_multiturn_terminal_codec_step_without_attention' if terminal_silence else None
        ),
        words=words,
    )
    for frame in frames:
        for key in ('posterior_token_indices', 'posterior_probabilities', 'posterior_blank_probability'):
            frame.pop(key, None)
    return record


def score_word_alignment(prediction, reference):
    """Score all predicted lexical units; MAE is conditional on valid reference pairs."""
    words = prediction['word_alignment']['words']
    duration = float(prediction['audio_duration_seconds'])
    covered = [_valid_interval(word, duration) for word in words]
    invalid = sum(word.get('start') is not None and not valid for word, valid in zip(words, covered))
    refs = [word for word in reference.get('words', []) if _lexical(word['word'])]
    error = reference.get('error')
    if not error and [word['word'] for word in words] != [word['word'] for word in refs]:
        error = 'reference_word_units_mismatch'
    raw_refs = []
    if not error:
        for word in refs:
            raw = dict(word=word['word'], start=word.get('ctc_start'), end=word.get('ctc_end'))
            if not _valid_interval(raw, duration):
                error = 'invalid_raw_ctc_reference'
                break
            raw_refs.append(raw)
    starts, ends, details = [], [], []
    for index, (word, valid) in enumerate(zip(words, covered)):
        ref = raw_refs[index] if not error else None
        start = 1000 * (word['start'] - ref['start']) if valid and ref else None
        end = 1000 * (word['end'] - ref['end']) if valid and ref else None
        if start is not None:
            starts.append(start)
            ends.append(end)
        details.append(
            dict(
                word=word['word'],
                covered=valid,
                predicted_start=word.get('start'),
                predicted_end=word.get('end'),
                reference_start=ref['start'] if ref else None,
                reference_end=ref['end'] if ref else None,
                start_error_ms=start,
                end_error_ms=end,
            )
        )
    result = dict(
        timestamp_total_words=len(words),
        timestamp_covered_words=sum(covered),
        timestamp_compared_words=len(starts),
        timestamp_reference_words=0 if error else len(raw_refs),
        timestamp_reference_failures=int(bool(error)),
        timestamp_invalid_intervals=invalid,
        timestamp_start_absolute_error_sum_ms=math.fsum(abs(value) for value in starts),
        timestamp_end_absolute_error_sum_ms=math.fsum(abs(value) for value in ends),
        timestamp_start_error_sum_ms=math.fsum(starts),
        timestamp_end_error_sum_ms=math.fsum(ends),
        timestamp_reference_error=error,
        timestamp_word_errors=details,
    )
    result.update(_derived_metrics(result))
    return result


def aggregate_timestamp_metrics(filewise_metrics):
    """Micro-average counts and boundary errors, rather than averaging utterance MAEs."""
    rows = [row for row in filewise_metrics if 'timestamp_total_words' in row]
    if not rows:
        return {}
    keys = [key for key in rows[0] if key.endswith('_sum_ms') or key in _TIMESTAMP_COUNT_COLUMNS]
    result = {
        key: (math.fsum(row[key] for row in rows) if key.endswith('_sum_ms') else sum(row[key] for row in rows))
        for key in keys
    }
    result.update(_derived_metrics(result))
    return {key: result[key] for key in TIMESTAMP_METRIC_COLUMNS}


def evaluate_timestamp_metrics(audio_paths, records, *, snapshot_path, language='en', device='cuda', batch_size=4):
    """Force-align generated audio against its actual TTS input, without ASR decoding.

    The teacher is released before ordinary evaluation models load. A per-turn
    CTC failure is reported, while missing/malformed model artifacts fail loudly.
    """
    import soundfile as sf
    import torch
    from torch.nn.utils.rnn import pad_sequence

    from nemo.collections.tts.modules.nemotron_tts.v2.nemotron_asr_aligner import NemotronASRTimestampAligner

    if not snapshot_path or batch_size < 1:
        raise ValueError('Timestamp metrics require an aligner snapshot and a positive batch size')
    if len(audio_paths) != len(records):
        raise ValueError('Timestamp metric audio and manifest counts differ')
    target = torch.device(device)
    devices = (
        [target.index if target.index is not None else torch.cuda.current_device()] if target.type == 'cuda' else []
    )
    # The additional teacher must not perturb the next repeat's TTS sampling.
    with torch.random.fork_rng(devices=devices):
        teacher = NemotronASRTimestampAligner(
            dict(
                snapshot_path=snapshot_path,
                max_batch_size=batch_size,
                max_batch_duration=120.0,
                encoder_dtype='checkpoint',
                use_cuda_alignment=True,
            )
        ).to(device)
        results = []
        try:
            for first in range(0, len(audio_paths), batch_size):
                paths = audio_paths[first : first + batch_size]
                predictions, waveforms, groups = [], [], defaultdict(list)
                for index, path in enumerate(paths):
                    sidecar = records[first + index].get('timestamps_filepath') or str(
                        Path(path).with_suffix('.timestamps.json')
                    )
                    prediction = json.loads(Path(sidecar).read_text(encoding='utf-8'))
                    if Path(prediction['predicted_audio_filepath']).resolve() != Path(path).resolve():
                        raise ValueError('Timestamp sidecar belongs to a different generated waveform')
                    if prediction.get('word_alignment', {}).get('decoder') != 'lattice_original_scores':
                        raise ValueError('Regenerate with --with_timestamp_metrics to capture word lattice intervals')
                    audio, rate = sf.read(path, dtype='float32')
                    if audio.ndim == 2:
                        audio = audio.mean(axis=1)
                    if abs(len(audio) / rate - prediction['audio_duration_seconds']) > 1.0 / rate + 1e-7:
                        raise ValueError('Saved waveform and timestamp durations differ')
                    predictions.append(prediction)
                    waveforms.append(torch.from_numpy(audio))
                    groups[rate].append(index)
                references = [None] * len(paths)
                for rate, indices in groups.items():
                    lengths = torch.tensor([waveforms[index].numel() for index in indices], device=device)
                    audio = pad_sequence([waveforms[index] for index in indices], batch_first=True).to(device)
                    with torch.inference_mode():
                        aligned = teacher(
                            audio,
                            lengths,
                            rate,
                            [predictions[index]['word_alignment']['input_text'] for index in indices],
                            [predictions[index]['word_alignment'].get('language') or language for index in indices],
                        )
                    for index, reference in zip(indices, aligned):
                        references[index] = reference
                for path, prediction, reference in zip(paths, predictions, references):
                    scored = score_word_alignment(prediction, reference)
                    details = dict(
                        scored,
                        input_text=prediction['word_alignment']['input_text'],
                        decoder='lattice_original_scores',
                        boundary_policy='raw_ctc_start_and_end',
                        reference_resampler='nemo_resample_sinc_interp_hann_fp32',
                        aligner_snapshot=str(snapshot_path),
                        language=prediction['word_alignment'].get('language') or language,
                        attention_source=prediction.get('source'),
                        attention_layer=prediction.get('attention_layer'),
                        attention_head=prediction.get('attention_head'),
                    )
                    destination = Path(path).with_suffix('.timestamp_metrics.json')
                    temporary = destination.with_suffix('.json.tmp')
                    temporary.write_text(json.dumps(details, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
                    temporary.replace(destination)
                    scored['timestamp_metrics_filepath'] = str(destination.resolve())
                    results.append(scored)
        finally:
            del teacher
            gc.collect()
            if str(device).startswith('cuda'):
                torch.cuda.empty_cache()
        return results


def _input_encoding(record, tokenizer):
    ids = record.get('expected_input_token_ids')
    if ids is None:
        raise ValueError('Word metrics require the complete requested TTS input IDs')
    components = getattr(tokenizer, 'tokenizers', None)
    if components is not None:
        matches = [
            (component, tokenizer.tokenizer_offsets[name])
            for name, component in components.items()
            if all(
                tokenizer.tokenizer_offsets[name]
                <= token_id
                < tokenizer.tokenizer_offsets[name] + tokenizer.num_tokens_per_tokenizer[name]
                for token_id in ids
            )
        ]
        if len(matches) != 1:
            raise ValueError('Word metrics require input IDs from one unambiguous text tokenizer')
        tokenizer, offset = matches[0]
        ids = [token_id - offset for token_id in ids]
    hf = getattr(tokenizer, 'tokenizer', tokenizer)
    candidates = [record.get('expected_input_text')]
    decode = getattr(tokenizer, 'ids_to_text', None) or getattr(hf, 'decode', None)
    if decode is not None:
        candidates.append(decode(ids))
    for text in candidates:
        if not isinstance(text, str):
            continue
        encoded = hf(text, add_special_tokens=False, return_offsets_mapping=True)
        if list(encoded['input_ids']) == list(ids):
            return text, list(encoded['offset_mapping'])
    raise ValueError('Cannot reproduce actual TTS input IDs with lossless character offsets')


def _alignment_units(text, language):
    from nemo.collections.speechlm2.parts.ctc_timestamp_utils import (
        MultiSpeakerSOTWordTimestampAligner,
        _timestamp_units,
    )
    from nemo.collections.tts.modules.nemotron_tts.v2.nemotron_asr_aligner import _timestamp_language

    return _timestamp_units(
        MultiSpeakerSOTWordTimestampAligner.parse_sot_words(text), _timestamp_language(language) or 'auto'
    )


def _lexical(text):
    return ''.join(
        character
        for character in unicodedata.normalize('NFKC', text).casefold()
        if unicodedata.category(character)[0] in 'LMN'
    )


def _unit_spans(text, units):
    positions, normalized = [], []
    clusters = []
    for index, character in enumerate(text):
        if clusters and (
            unicodedata.combining(character)
            or unicodedata.normalize('NFKC', clusters[-1][2] + character)
            != unicodedata.normalize('NFKC', clusters[-1][2]) + unicodedata.normalize('NFKC', character)
        ):
            clusters[-1][1] = index + 1
            clusters[-1][2] += character
        else:
            clusters.append([index, index + 1, character])
    for start, end, cluster in clusters:
        part = _lexical(cluster)
        normalized.extend(part)
        positions.extend([(start, end)] * len(part))
    normalized = ''.join(normalized)
    units = [unit for unit in units if _lexical(unit['word'])]
    if normalized != ''.join(_lexical(unit['word']) for unit in units):
        raise ValueError('Teacher units cannot be mapped losslessly to the TTS input characters')
    cursor, result = 0, []
    for unit in units:
        length = len(_lexical(unit['word']))
        result.append(
            dict(word=unit['word'], char_start=positions[cursor][0], char_end=positions[cursor + length - 1][1])
        )
        cursor += length
    return result


def _valid_interval(word, duration):
    start, end = word.get('start'), word.get('end')
    return (
        not isinstance(start, bool)
        and not isinstance(end, bool)
        and isinstance(start, (int, float))
        and isinstance(end, (int, float))
        and math.isfinite(start)
        and math.isfinite(end)
        and 0 <= start < end <= duration + 1e-6
    )


def _derived_metrics(values):
    words, compared = values['timestamp_total_words'], values['timestamp_compared_words']
    divide = lambda value, count: value / count if count else float('nan')
    return dict(
        timestamp_word_coverage=divide(values['timestamp_covered_words'], words),
        timestamp_start_mae_ms=divide(values['timestamp_start_absolute_error_sum_ms'], compared),
        timestamp_end_mae_ms=divide(values['timestamp_end_absolute_error_sum_ms'], compared),
        timestamp_boundary_mae_ms=divide(
            values['timestamp_start_absolute_error_sum_ms'] + values['timestamp_end_absolute_error_sum_ms'],
            2 * compared,
        ),
        timestamp_start_bias_ms=divide(values['timestamp_start_error_sum_ms'], compared),
        timestamp_end_bias_ms=divide(values['timestamp_end_error_sum_ms'], compared),
    )
