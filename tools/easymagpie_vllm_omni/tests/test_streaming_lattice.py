# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefix-by-prefix CPU lattice equivalence, including growth and ties."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

PACKAGE = Path(__file__).resolve().parents[1] / 'easymagpie_vllm_omni'


def load_source(name, filename):
    spec = importlib.util.spec_from_file_location(name, PACKAGE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('seed', [0, 1, 19])
@pytest.mark.parametrize('ties', [False, True])
def test_native_matches_numpy_each_prefix(monkeypatch, tmp_path, seed, ties):
    native = load_source('native_test_lattice', 'native_lattice.py')
    monkeypatch.setitem(sys.modules, 'easymagpie_vllm_omni.native_lattice', native)
    module = load_source('streaming_test_lattice', 'streaming_lattice.py')
    monkeypatch.delenv('EASYMAGPIE_LATTICE_BACKEND', raising=False)
    reference = module.WordLattice()
    monkeypatch.setenv('EASYMAGPIE_LATTICE_BACKEND', 'native')
    monkeypatch.setenv('EASYMAGPIE_NATIVE_CACHE', str(tmp_path))
    candidate = module.WordLattice()
    rng = np.random.default_rng(seed)
    for frame in range(48):
        count = min(9, 1 + frame // 5)
        reference.grow(count)
        candidate.grow(count)
        probabilities = np.ones(count + 1) if ties else rng.random(count + 1)
        probabilities /= probabilities.sum()
        values = np.log(probabilities)
        for lattice in (reference, candidate):
            lattice.push(values, frame * 0.08, (frame + 1) * 0.08)
        np.testing.assert_array_equal(reference.dp, candidate.dp)
        expected, path = reference.snapshot()
        actual, other_path = candidate.snapshot()
        assert actual == expected
        np.testing.assert_array_equal(path, other_path)
    reference.closed = candidate.closed = True
    expected, path = reference.snapshot()
    actual, other_path = candidate.snapshot()
    assert actual == expected
    np.testing.assert_array_equal(path, other_path)


def test_audio_clock_rejects_gaps(monkeypatch):
    monkeypatch.delenv('EASYMAGPIE_LATTICE_BACKEND', raising=False)
    lattice = load_source('clock_test_lattice', 'streaming_lattice.py').WordLattice()
    lattice.grow(1)
    lattice.push(np.log([0.5, 0.5]), 0.0, 0.08)
    with pytest.raises(ValueError, match='contiguous'):
        lattice.push(np.log([0.5, 0.5]), 0.16, 0.24)
