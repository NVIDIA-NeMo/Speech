# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native CPU publication preserves ordered pooling, revisions and wire records."""
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.skipif(sys.platform != 'linux', reason='Native lattice uses Linux builds')]
PACKAGE = Path(os.environ.get('EASYMAGPIE_TEST_PACKAGE', Path(__file__).resolve().parents[1] / 'easymagpie_vllm_omni'))


@pytest.mark.parametrize('tokens', [0, 1, 7, 32, 257])
@pytest.mark.parametrize('words', [0, 1, 3, 17])
@pytest.mark.parametrize('contiguous', [False, True])
def test_word_pooling_preserves_float64_occurrence_order(native_sources, tokens, words, contiguous):
    _, records, _, _ = native_sources
    rng = np.random.default_rng(91371 + tokens + words)
    for _ in range(8):
        probabilities = rng.random(tokens * 2)[::2]
        probabilities[::5] = -0.0
        if contiguous:
            probabilities = probabilities.copy()
        indices = list(map(int, rng.permutation(tokens)))
        owners = {
            i: list(map(int, rng.choice(words, size=int(rng.integers(0, min(3, words) + 1)), replace=False)))
            for i in range(tokens)
        }
        total = float(probabilities.sum() + 0.037)
        decoder = NS(
            registrations={i: dict(input_token_index=i) for i in range(tokens)},
            offsets=[None] * tokens,
            _unknown_offsets=set(),
        )
        adapter = NS(lattice=NS(count=words))
        expected = np.zeros(words, dtype=np.float64)
        for probability, index in zip(probabilities / total, indices):
            for owner in owners[index]:
                expected[owner] += probability / len(owners[index])
        actual = records.pool_words(adapter, decoder, probabilities, indices, total, owners)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
        if tokens:
            decoder._unknown_offsets.add(indices[-1])
            with pytest.raises(ValueError, match='lossless offsets'):
                records.pool_words(adapter, decoder, probabilities, indices, total, owners)


def test_native_publication_preserves_revisions_duplicate_order_and_emission_times(native_sources):
    _, records, lattice, timestamps = native_sources
    decoders = [_decoder(timestamps), _decoder(timestamps)]
    adapters = [
        NS(
            native_records=False,
            lattice=NS(closed=False),
            previous_tokens={},
            record_signatures={},
            force_token_refresh=True,
        )
        for _ in range(2)
    ]
    owners = {0: [0], 1: [0, 1], 2: []}
    histories = [[], []]
    cases = [
        [dict(start=None, end=None, status='unaligned')] * 2,
        [dict(start=-0.0, end=None, status='active'), dict(start=None, end=None, status='unaligned')],
        [dict(start=-0.0, end=None, status='active'), dict(start=None, end=None, status='unaligned')],
        [dict(start=0.0, end=0.16, status='provisional'), dict(start=0.16, end=None, status='active')],
        [dict(start=0.0, end=0.16, status='provisional'), dict(start=0.16, end=None, status='active')],
        [dict(start=0.0, end=0.16, status='final'), dict(start=0.16, end=0.24, status='final')],
    ]
    for step, spans in enumerate(cases):
        for adapter in adapters:
            adapter.lattice.closed = step == 5
            if step == 4:
                adapter.force_token_refresh = True
        expected = lattice.OriginalScoreLattice._publish_tokens_incremental(
            adapters[0], decoders[0], spans, owners, step * 0.08
        )
        actual = records.publish_tokens(adapters[1], decoders[1], spans, owners, step * 0.08)
        assert json.dumps(actual, ensure_ascii=False) == json.dumps(expected, ensure_ascii=False)
        assert adapters[0].previous_tokens == adapters[1].previous_tokens
        assert adapters[0].record_signatures == adapters[1].record_signatures
        assert decoders[0].token_records == decoders[1].token_records
        if step == 2:
            assert not actual
        histories[0].append(expected)
        histories[1].append(actual)
    assert histories[0] == histories[1]


@pytest.mark.parametrize('changed', [None, set(), {0}, {1}, {0, 2}])
def test_character_records_preserve_unicode_overlap_and_missing_evidence(native_sources, changed):
    _, records, _, timestamps = native_sources
    decoder = _decoder(timestamps)
    decoder.token_records = {
        0: dict(start=-0.0, end=0.16, forced=False, status='provisional'),
        5: dict(start=0.08, end=None, forced=True, status='active'),
        2: dict(start=None, end=None, forced=False, status='unaligned'),
    }
    expected = decoder._characters(changed)
    actual = records.characters(decoder, changed)
    assert json.dumps(actual, ensure_ascii=False) == json.dumps(expected, ensure_ascii=False)


@pytest.fixture
def native_sources(monkeypatch, tmp_path):
    monkeypatch.setenv('EASYMAGPIE_NATIVE_CACHE', str(tmp_path))
    native = _source('native_records_ops', 'native_lattice.py')
    monkeypatch.setitem(sys.modules, 'easymagpie_vllm_omni.native_lattice', native)
    records = _source('native_record_helpers', 'lattice_native_records.py')
    lattice = _source('native_record_adapter', 'streaming_lattice.py')
    timestamps = _source('native_record_timestamp_schema', 'timestamps.py')
    return native, records, lattice, timestamps


def _source(name, filename):
    spec = importlib.util.spec_from_file_location(name, PACKAGE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _decoder(module):
    decoder = module.StreamingAlignmentDecoder.__new__(module.StreamingAlignmentDecoder)
    decoder.text = 'café'
    decoder.input_ids = [41, 42, 43]
    decoder.offsets = [(0, 2), (1, 3), (3, 4)]
    decoder.registrations = {
        0: dict(input_token_index=0, token_id=41, text_key_position=71),
        5: dict(input_token_index=1, token_id=42, text_key_position=72),
        2: dict(input_token_index=0, token_id=41, text_key_position=73),
        8: dict(input_token_index=2, token_id=43, text_key_position=74),
    }
    decoder.token_records = {}
    decoder._frame_step_seconds = 0.08
    decoder._label = lambda registration: str(registration['token_id'])
    decoder._input_to_alignment = {0: 2, 1: 5, 2: 8}
    decoder._character_tokens = [[0], [0, 1], [1], [2]]
    decoder._token_characters = {0: [0, 1], 1: [1, 2], 2: [3]}
    return decoder
