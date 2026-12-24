# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode EasyMagpie word-occurrence emissions with the serving Viterbi transitions."""

import numpy as np


def decode_word_timestamps(probabilities, units, centers, frame_seconds, *, start, end):
    """Return turn-relative word intervals indexed by occurrence in the transcript."""
    scores = probabilities.detach().float().cpu().numpy()
    times = centers.detach().double().cpu().numpy()
    if scores.shape != (len(times), len(units) + 1):
        raise ValueError("Timestamp emissions must contain one blank and one class per unit for each frame.")
    if not len(times) or not units:
        return []
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Timestamp emissions must be finite and nonnegative.")

    labels = np.zeros(2 * len(units) + 1, dtype=np.int64)
    labels[1::2] = np.arange(1, len(units) + 1)
    states = np.arange(len(labels))
    best = np.full(len(labels), -np.inf)
    best[0] = 0.0
    back = np.empty((len(times), len(labels)), dtype=np.int64)
    with np.errstate(divide="ignore"):
        emissions = np.log(scores[:, labels])
    for frame, emission in enumerate(emissions):
        advance = np.r_[-np.inf, best[:-1]]
        skip = np.r_[-np.inf, -np.inf, best[:-2]]
        skip[::2] = -np.inf
        transitions = np.stack((best, advance, skip))
        choices = transitions.argmax(axis=0)
        best = transitions[choices, states] + emission
        back[frame] = states - choices

    if not np.isfinite(best).any():
        return []
    # The serving lattice prefers a complete path and returns the best prefix when it cannot finish.
    state = len(labels) - 2 + best[-2:].argmax() if np.isfinite(best[-2:]).any() else best.argmax()
    ranges = {}
    for frame in reversed(range(len(times))):
        label = int(labels[state])
        if label:
            _, last = ranges.get(label, (frame, frame))
            ranges[label] = (frame, last)
        state = back[frame, state]

    duration = end - start
    intervals = []
    for label, (first, last) in sorted(ranges.items()):
        left = float(np.clip(times[first] - frame_seconds / 2 - start, 0, duration))
        right = float(np.clip(times[last] + frame_seconds / 2 - start, 0, duration))
        if right > left:
            intervals.append({"index": label - 1, "word": units[label - 1], "start": left, "end": right})
    return intervals
