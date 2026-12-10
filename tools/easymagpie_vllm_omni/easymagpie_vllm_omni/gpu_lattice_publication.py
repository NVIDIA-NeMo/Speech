# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU schema formatting only; original-score recurrence/path state lives on GPU."""
from __future__ import annotations
import re


def lattice_mapping(text, tokenizer):
    ids, offsets = tokenizer.encode_with_offsets(text)
    words = []
    for match in re.finditer(r'\S+', text):
        lexical = [i for i in range(match.start(), match.end()) if text[i].isalnum()]
        if lexical:
            words.append((lexical[0], lexical[-1] + 1))
    owners = []
    for left, right in offsets:
        found = [i for i, (a, b) in enumerate(words) if a < right and b > left]
        if not found and words:
            found = [min(range(len(words)), key=lambda i: min(abs(left - words[i][1]), abs(right - words[i][0])))]
        owners.append(found)
    return dict(word_count=len(words), owners=owners, token_ids=ids)


class _Path:
    def __init__(self, length, last):
        self.length, self.last = length, last

    def __len__(self):
        return self.length

    def __getitem__(self, key):
        if key != -1:
            raise IndexError('GPU publication exposes only the current path endpoint')
        return self.last


class DeviceSnapshot:
    def __init__(self, count, penalty):
        self.count = count
        self.penalty = penalty
        self.closed = False
        self.back = []
        self.starts = []
        self.ends = []
        self.spans = []
        self.path = _Path(0, 0)

    def grow(self, count):
        if count < self.count:
            raise ValueError('Input word occurrences cannot be removed')
        self.count = count

    def load(self, values, seconds):
        n = self.count
        source_words = (len(values) - 7) // 2
        if len(values) != 7 + 2 * source_words or source_words > n or values[0]:
            raise ValueError('Invalid or post-EOS GPU snapshot')
        _, valid, eos, start, end, steps, last = values[:7]
        self.closed = bool(eos)
        self.back = range(steps)
        self.path = _Path(steps, last)
        if valid:
            self.starts.append(start * seconds)
            self.ends.append(end * seconds)
        spans = []
        for i in range(n):
            first, stop = (values[7 + i], values[7 + source_words + i]) if i < source_words else (-1, -1)
            active = stop == end and not self.closed
            spans.append(
                dict(
                    start=first * seconds if first >= 0 else None,
                    end=None if first < 0 or active else stop * seconds,
                    observed_until=stop * seconds if stop >= 0 else None,
                    status=(
                        'unaligned' if first < 0 else 'active' if active else 'final' if self.closed else 'provisional'
                    ),
                )
            )
        self.spans = spans

    def snapshot(self):
        return self.spans, self.path


def publish_gpu_lattice(adapter, decoder, packet, count):
    words, owners = adapter._mapping(decoder)
    if not isinstance(adapter.lattice, DeviceSnapshot):
        adapter.lattice = DeviceSnapshot(len(words), adapter.lattice.penalty)
    values = packet['gpu_lattice_snapshot']
    adapter.lattice.load(values, decoder._codec_frame_seconds)
    if values[3] != decoder._codec_frames or values[1] != count:
        raise ValueError('GPU and audio frame clocks diverged')
    decoder._codec_frames = values[4]
    return adapter._publish(decoder, words, owners, packet)


def incremental_lattice_mapping(decoder, version):
    # Use actual emitted-token offsets. Retokenizing an unfinished word would
    # introduce token IDs that the incremental encoder has deliberately held.
    if decoder._unknown_offsets:
        raise ValueError('Original-score lattice requires lossless offsets for every consumed text token')
    words = []
    for match in re.finditer(r'\S+', decoder.text):
        lexical = [i for i in range(match.start(), match.end()) if decoder.text[i].isalnum()]
        if lexical:
            words.append((lexical[0], lexical[-1] + 1))
    owners = []
    for left, right in decoder.offsets:
        found = [i for i, (a, b) in enumerate(words) if a < right and b > left]
        if not found and words:
            found = [min(range(len(words)), key=lambda i: min(abs(left - words[i][1]), abs(right - words[i][0])))]
        owners.append(found)
    return dict(word_count=len(words), owners=owners, token_ids=list(decoder.input_ids), version=version)
