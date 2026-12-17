# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact original-score word/gap lattice for the existing timestamp wire API.

The frontend already owns CPU posteriors. Keep this small DP there rather than
adding a GPU round trip. Every prefix has a free endpoint and may revise earlier
spans; an active word has no end. No future frames, terminal-word constraint,
text-only normalization, fitted offset, or confidence threshold is used.
"""
from __future__ import annotations

import math
import os
import re

import numpy as np


class WordLattice:
    def __init__(self, skip_penalty=2.0):
        if not math.isfinite(skip_penalty) or skip_penalty < 0:
            raise ValueError('skip_penalty must be finite and nonnegative')
        self.penalty = float(skip_penalty)
        self.count = 0
        self.dp = None
        self.back, self.starts, self.ends = [], [], []
        self.closed = False
        self.native = None
        if os.environ.get('EASYMAGPIE_LATTICE_BACKEND') == 'native':
            from easymagpie_vllm_omni.native_lattice import NativeLatticeOps

            self.native = NativeLatticeOps()

    def grow(self, count):
        if count < self.count:
            raise ValueError('Word occurrences cannot be removed')
        if count == self.count and hasattr(self, 'transition'):
            return
        size = 2 * count + 1
        state = np.arange(size)
        skipped = np.maximum(0, state[None] // 2 - (state[:, None] + 1) // 2)
        self.transition = -self.penalty * skipped.astype(np.float64)
        self.transition[state[None] < state[:, None]] = -np.inf
        if self.dp is not None:
            self.dp = np.pad(self.dp, (0, size - len(self.dp)), constant_values=-np.inf)
        self.count = count
        self.state = state

    def push(self, log_probabilities, start, end):
        values = np.asarray(log_probabilities, dtype=np.float64)
        if self.closed or values.shape != (self.count + 1,) or np.isnan(values).any() or np.isposinf(values).any():
            raise ValueError('Invalid lattice row or closed stream')
        if not np.isfinite(values).any() or (values > 1e-5).any():
            raise ValueError('Expected usable blank + word log probabilities')
        expected = self.ends[-1] if self.ends else 0.0
        if not math.isfinite(start + end) or abs(start - expected) > 1e-7 or end <= start:
            raise ValueError('Lattice frames must be contiguous on the generated-audio clock')
        emission = np.empty(len(self.state))
        emission[::2], emission[1::2] = values[0], values[1:]
        if self.native is not None:
            self.dp, back = self.native.advance(self.dp, emission, self.transition, self.penalty)
        elif self.dp is None:
            self.dp = emission - self.penalty * (self.state // 2)
            back = np.zeros(len(self.state), dtype=np.int32)
        else:
            scores = self.dp[:, None] + self.transition
            back = scores.argmax(0).astype(np.int32)  # First-index tie breaking is part of the contract.
            self.dp = scores[back, self.state] + emission
        if not np.isfinite(self.dp).any():
            raise ValueError('No valid monotonic lattice path remains')
        self.back.append(back)
        self.starts.append(float(start))
        self.ends.append(float(end))

    def snapshot(self):
        frames = len(self.back)
        if self.native is not None:
            path, first, stop = self.native.snapshot(self.dp, self.count, frames)
            records = self.native.module.word_spans(first, stop, self.starts, self.ends, self.closed)
            return records, path
        path = np.empty(frames, dtype=np.int32)
        if frames:
            path[-1] = self.dp.argmax()
            for t in range(frames - 1, 0, -1):
                path[t - 1] = self.back[t][path[t]]
        records = [dict(start=None, end=None, observed_until=None, status='unaligned') for _ in range(self.count)]
        if frames:
            # A monotonic path visits each state in one contiguous run.
            beginnings = np.r_[0, np.flatnonzero(path[1:] != path[:-1]) + 1]
            endings = np.r_[beginnings[1:], frames]
            for first, stop in zip(beginnings, endings):
                state = int(path[first])
                if state % 2:
                    active = stop == frames and not self.closed
                    records[state // 2] = dict(
                        start=self.starts[int(first)],
                        end=None if active else self.ends[int(stop) - 1],
                        observed_until=self.ends[int(stop) - 1],
                        status='active' if active else 'final' if self.closed else 'provisional',
                    )
        return records, path


class OriginalScoreLattice:
    """Adapter used by StreamingAlignmentDecoder for HTTP, WebSocket and offline."""

    def __init__(self, skip_penalty=2.0):
        self.lattice = WordLattice(skip_penalty)
        self.previous_tokens = {}
        self.previous_words = []
        self.fast_publish = os.environ.get('EASYMAGPIE_FAST_LATTICE_PUBLISH') == '1'
        self.native_records = (
            os.environ.get('EASYMAGPIE_NATIVE_LATTICE_RECORDS', '0') == '1'
            and self.lattice.native is not None
            and self.fast_publish
        )
        self.record_signatures = {}
        self.force_token_refresh = True
        self.mapping_key = None
        self.mapping_words = self.mapping_owners = self.word_tokens = None

    def _mapping(self, decoder):
        key = (len(decoder.text), len(decoder.offsets))
        if key == self.mapping_key:
            return [dict(word) for word in self.mapping_words], self.mapping_owners
        words = []
        for match in re.finditer(r'\S+', decoder.text):
            lexical = [i for i in range(match.start(), match.end()) if decoder.text[i].isalnum()]
            if lexical:
                words.append(dict(text=match.group(), character_start=lexical[0], character_end=lexical[-1] + 1))
        owners = {}
        for index, (left, right) in enumerate(decoder.offsets):
            found = [i for i, w in enumerate(words) if w['character_start'] < right and w['character_end'] > left]
            if not found and words:
                found = [
                    min(
                        range(len(words)),
                        key=lambda i: min(
                            abs(left - words[i]['character_end']), abs(right - words[i]['character_start'])
                        ),
                    )
                ]
            owners[index] = found
        self.lattice.grow(len(words))
        self.mapping_key = key
        self.force_token_refresh = True
        self.mapping_words, self.mapping_owners = [dict(word) for word in words], owners
        self.word_tokens = [tuple(j for j, found in owners.items() if i in found) for i in range(len(words))]
        return words, owners

    def update(self, decoder, packet, count):
        if 'gpu_lattice_snapshot' in packet:
            from easymagpie_vllm_omni.gpu_lattice_publication import publish_gpu_lattice

            return publish_gpu_lattice(self, decoder, packet, count)
        words, owners = self._mapping(decoder)
        probabilities = np.asarray(packet['probabilities'], dtype=np.float64)
        indices = packet['token_indices']
        if probabilities.shape != (len(indices),) or not np.isfinite(probabilities).all() or (probabilities < 0).any():
            raise ValueError('Invalid native text probabilities')
        mass = np.zeros(len(words), dtype=np.float64)
        blank = packet.get('blank_probability')
        # Normalize the FULL readout row, matching the evaluated original-score path.
        if blank is None or not math.isfinite(blank) or blank < 0:
            raise ValueError('Original-score lattice requires the full readout blank probability')
        total = float(probabilities.sum() + blank)
        if not math.isclose(total, 1.0, abs_tol=2e-5):
            raise ValueError('Expected full-cache readout probabilities, not text-renormalized scores')
        if self.native_records:
            from easymagpie_vllm_omni.lattice_native_records import pool_words

            mass = pool_words(self, decoder, probabilities, indices, total, owners)
        else:
            for probability, index in zip(probabilities / total, indices):
                registration = decoder.registrations[int(index)]
                token_index = int(registration['input_token_index'])
                if token_index >= len(decoder.offsets) or token_index in decoder._unknown_offsets:
                    raise ValueError('Original-score lattice requires lossless offsets for every consumed text token')
                found = owners[token_index]
                for owner in found:
                    mass[owner] += probability / len(found)
        seconds = decoder._codec_frame_seconds
        if count:
            with np.errstate(divide='ignore'):
                values = np.log(np.r_[max(0.0, 1.0 - mass.sum()), mass])
            self.lattice.push(values, decoder._codec_frames * seconds, (decoder._codec_frames + count) * seconds)
            decoder._codec_frames += count
        if packet.get('audio_eos'):
            self.lattice.closed = True
        return self._publish(decoder, words, owners, packet)

    def _publish(self, decoder, words, owners, packet):
        spans, path = self.lattice.snapshot()
        for i, span in enumerate(spans):
            words[i].update(span, word_index=i, token_indices=list(self.word_tokens[i]))
        now = decoder._codec_frames * decoder._codec_frame_seconds
        if self.fast_publish:
            changed = self._publish_tokens_incremental(decoder, spans, owners, now)
            self.previous_words = words
        else:
            for alignment_index, registration in decoder.registrations.items():
                found = [
                    spans[i] for i in owners[int(registration['input_token_index'])] if spans[i]['start'] is not None
                ]
                active = any(w['status'] == 'active' for w in found)
                decoder.token_records[alignment_index] = dict(
                    start=min((w['start'] for w in found), default=None),
                    end=max((w['end'] for w in found), default=None) if not active else None,
                    status=(
                        ('active' if active else 'final' if self.lattice.closed else 'provisional')
                        if found
                        else 'unaligned'
                    ),
                    forced=False,
                    confidence=None,
                    emitted_at=now,
                )
            tokens = {str(r['input_token_index']): decoder._token_record(i) for i, r in decoder.registrations.items()}
            changed = {}
            for key, value in tokens.items():
                previous = self.previous_tokens.get(key)
                if previous is not None and {k: v for k, v in previous.items() if k != 'emitted_at'} == {
                    k: v for k, v in value.items() if k != 'emitted_at'
                }:
                    value['emitted_at'] = previous['emitted_at']
                    decoder.token_records[int(value['alignment_token_index'])]['emitted_at'] = previous['emitted_at']
                else:
                    changed[key] = value
            self.previous_tokens, self.previous_words = tokens, words
        frames = []
        if packet['valid_codec_frames']:
            state = int(path[-1])
            frame = dict(
                frame_step=len(path) - 1,
                word_index=(state // 2 if state % 2 else None),
                start=self.lattice.starts[-1],
                end=self.lattice.ends[-1],
                codec_frame_start=packet['codec_frame_start'],
                codec_frame_end=decoder._codec_frames,
                valid_codec_frames=packet['valid_codec_frames'],
                provisional=not self.lattice.closed,
            )
            frames.append(frame)
            if decoder.settings['retain_frame_history']:
                decoder.frames.append(frame)
        changed_inputs = {int(i) for i in changed}
        if self.native_records:
            from easymagpie_vllm_omni.lattice_native_records import characters

            character_times = characters(decoder, changed_inputs)
        else:
            character_times = decoder._characters(changed_inputs)
        return dict(
            type='alignment.delta',
            schema_version=1,
            sequence=packet['sequence'],
            frame_step_seconds=decoder._frame_step_seconds,
            frames=frames,
            events=[],
            token_timestamps=changed,
            character_timestamps=character_times,
            words=words,
            decoder='lattice_original_scores',
            version=len(path),
            generated_until=now,
            revisions_possible=not self.lattice.closed,
            lookahead_frames=0,
            source='attention_readout',
            attention_blocks=list(decoder._attention_blocks or ()),
            attention_heads_per_layer=decoder._attention_heads_per_layer,
            readout_type=decoder._readout_config.get('readout_type', 'pointwise'),
            token_times_inherit_word_intervals=True,
        )

    def _publish_tokens_incremental(self, decoder, spans, owners, now):
        if self.native_records:
            from easymagpie_vllm_omni.lattice_native_records import publish_tokens

            return publish_tokens(self, decoder, spans, owners, now)
        # Only interval/status changes affect a token record. In particular,
        # observed_until is carried in the word row, never the token schema.
        tokens = dict(self.previous_tokens)
        changed = {}
        for alignment_index, registration in decoder.registrations.items():
            key = str(registration['input_token_index'])
            found = [spans[i] for i in owners[int(key)] if spans[i]['start'] is not None]
            active = any(w['status'] == 'active' for w in found)
            start = min((w['start'] for w in found), default=None)
            end = max((w['end'] for w in found), default=None) if not active else None
            status = (
                ('active' if active else 'final' if self.lattice.closed else 'provisional') if found else 'unaligned'
            )
            signature = (start, end, status)
            if not self.force_token_refresh and self.record_signatures.get(alignment_index) == signature:
                continue
            decoder.token_records[alignment_index] = dict(
                start=start, end=end, status=status, forced=False, confidence=None, emitted_at=now
            )
            value = decoder._token_record(alignment_index)
            previous = self.previous_tokens.get(key)
            if previous is not None and {k: v for k, v in previous.items() if k != 'emitted_at'} == {
                k: v for k, v in value.items() if k != 'emitted_at'
            }:
                value['emitted_at'] = previous['emitted_at']
                decoder.token_records[alignment_index]['emitted_at'] = previous['emitted_at']
            else:
                changed[key] = value
            tokens[key] = value
            self.record_signatures[alignment_index] = signature
        self.previous_tokens = tokens
        self.force_token_refresh = False
        return changed
