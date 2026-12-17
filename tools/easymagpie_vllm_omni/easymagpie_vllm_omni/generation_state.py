# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collect opt-in model predictions without decoding or re-encoding history."""
from __future__ import annotations

from collections.abc import Mapping


class GenerationStateCollector:
    """Consume drained prediction deltas and retain only this request's speech.

    The worker supplies explicit validity masks: current phoneme predictions
    begin before speech, while prefill and audio-delay rows are not speech.
    Control rows terminate history and are never returned as codec frames.
    """

    def __init__(self, *, codebook_size, phoneme_eos_id=None, phoneme_bos_id=None, phoneme_pad_id=None):
        self.codebook_size = int(codebook_size)
        self.phoneme_eos_id = phoneme_eos_id
        self.phoneme_controls = {
            value for value in (phoneme_eos_id, phoneme_bos_id, phoneme_pad_id) if value is not None
        }
        self.audio_codes = []
        self.phoneme_tokens = []
        self.audio_eos = False
        self.phoneme_eos = False
        self.head_triggered = False
        self.observed = False

    def update(self, output):
        for payload in _payloads(output):
            audio = payload.get('generation_audio_codes')
            audio_valid = payload.get('generation_audio_valid')
            audio_eos = payload.get('generation_audio_eos')
            phonemes = payload.get('generation_phoneme_tokens')
            phoneme_valid = payload.get('generation_phoneme_valid')
            triggered = payload.get('generation_head_triggered')
            if triggered is not None:
                self.head_triggered = self.head_triggered or any(_scalars(_tolist(triggered)))
            if audio is not None or phonemes is not None:
                self.observed = True
            audio_rows = list(_valid_rows(audio, audio_valid, 'audio'))
            eos_rows = None
            if audio_eos is not None:
                flags = list(_scalars(_tolist(audio_eos)))
                valid = list(_scalars(_tolist(audio_valid)))
                if len(flags) != len(valid):
                    raise ValueError('Generation audio EOS and validity masks differ')
                eos_rows = [bool(flag) for flag, keep in zip(flags, valid, strict=True) if keep]
                if len(eos_rows) != len(audio_rows):
                    raise ValueError('Generation audio EOS mask and speech rows differ')
            for index, row in enumerate(audio_rows):
                if self.audio_eos:
                    continue
                terminal = eos_rows[index] if eos_rows is not None else any(v >= self.codebook_size for v in row)
                if terminal:
                    self.audio_eos = True
                elif any(not 0 <= value < self.codebook_size for value in row):
                    raise ValueError('Generation state contains an invalid speech code')
                else:
                    self.audio_codes.append(row)
            for row in _valid_rows(phonemes, phoneme_valid, 'phoneme'):
                for value in row:
                    if self.phoneme_eos:
                        break
                    if value < 0:
                        raise ValueError('Generation state contains a negative phoneme token')
                    self.phoneme_eos = value == self.phoneme_eos_id
                    if value not in self.phoneme_controls:
                        self.phoneme_tokens.append(value)

    def finalize(self, text):
        if not self.observed:
            raise RuntimeError('The worker returned no generation-state predictions')
        return {
            'type': 'generation.state',
            'schema_version': 1,
            'text': text,
            'audio_codes': self.audio_codes,
            'phoneme_tokens': self.phoneme_tokens,
            'audio_eos': self.audio_eos,
            'eos_head_triggered': self.head_triggered,
            'stop_reason': 'eos_head' if self.head_triggered else ('native_eos' if self.audio_eos else 'limit'),
            'history_audio_token_source': 'predicted',
            'history_codec_reencoding_performed': False,
        }


def _payloads(output):
    if isinstance(output, (tuple, list)):
        for item in output:
            yield from _payloads(item)
        return
    payload = getattr(output, 'multimodal_output', None)
    if not isinstance(payload, Mapping):
        outputs = getattr(getattr(output, 'request_output', output), 'outputs', None) or []
        payload = getattr(outputs[0], 'multimodal_output', None) if outputs else None
    if isinstance(payload, Mapping):
        yield payload


def _valid_rows(values, validity, name):
    if values is None:
        return
    if validity is None:
        raise ValueError(f'Generation {name} state requires an explicit validity mask')
    values = list(_rows(_tolist(values)))
    validity = list(_scalars(_tolist(validity)))
    if len(values) != len(validity):
        raise ValueError(f'Generation {name} rows and validity mask differ')
    for row, valid in zip(values, validity, strict=True):
        if valid:
            yield [int(value) for value in row]


def _tolist(value):
    # Also accept lists in frontend tests; only the opt-in client path copies
    # prediction tensors to the host, never the ordinary sampling path.
    if hasattr(value, 'detach'):
        value = value.detach().cpu()
    if isinstance(value, (list, tuple)):
        return [_tolist(item) for item in value]
    return value.tolist() if hasattr(value, 'tolist') else value


def _rows(values):
    if not values:
        return
    if not isinstance(values[0], list):
        yield values
    else:
        for item in values:
            yield from _rows(item)


def _scalars(values):
    if isinstance(values, list):
        for item in values:
            yield from _scalars(item)
    else:
        yield values
