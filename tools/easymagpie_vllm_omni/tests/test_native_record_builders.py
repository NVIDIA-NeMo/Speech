# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native metadata builders retain prefix records, Unicode, overlaps and float signs."""
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PACKAGE = Path(os.environ.get('EASYMAGPIE_TEST_PACKAGE', Path(__file__).resolve().parents[1] / 'easymagpie_vllm_omni'))
pytestmark = [pytest.mark.unit, pytest.mark.skipif(sys.platform != 'linux', reason='Native lattice uses Linux builds')]


@pytest.mark.parametrize('closed', [False, True])
def test_word_span_records_match_original_dictionary_order(native, closed):
    rng = np.random.default_rng(61215)
    for words in [0, 1, 7, 31]:
        for frames in [0, 1, 3, 17, 65]:
            path = np.sort(rng.integers(0, 2 * words + 1, size=frames))
            first = np.full(words, -1, np.int32)
            stop = np.full(words, -1, np.int32)
            starts = [-0.0] + [i * 0.08 for i in range(1, frames)] if frames else []
            ends = [(i + 1) * 0.08 for i in range(frames)]
            expected = [dict(start=None, end=None, observed_until=None, status='unaligned') for _ in range(words)]
            for word in range(words):
                indices = np.flatnonzero(path == 2 * word + 1)
                if len(indices):
                    begin, end = int(indices[0]), int(indices[-1]) + 1
                    first[word] = begin
                    stop[word] = end
                    active = end == frames and not closed
                    expected[word] = dict(
                        start=starts[begin],
                        end=None if active else ends[end - 1],
                        observed_until=ends[end - 1],
                        status='active' if active else 'final' if closed else 'provisional',
                    )
            actual = native.word_spans(first, stop, starts, ends, closed)
            assert json.dumps(actual) == json.dumps(expected)


@pytest.mark.parametrize('begin,end', [(0, 0), (0, 2), (2, 3)])
def test_native_span_builder_rejects_invalid_bounds(native, begin, end):
    with pytest.raises(ValueError, match='outside generated'):
        native.word_spans(np.array([begin], np.int32), np.array([end], np.int32), [0.0], [0.08], False)


def test_native_character_records_keep_order_unicode_overlap_and_missing_tokens(native):
    rng = np.random.default_rng(81053)
    text = 'café 水🙂 repeated repeated!'
    for _ in range(100):
        ids = list(map(int, rng.integers(0, 500, size=19)))
        covered = [list(map(int, rng.choice(len(ids), size=int(rng.integers(0, 5)), replace=False))) for _ in text]
        mapping = {i: 2 * i for i in range(len(ids)) if rng.random() > 0.2}
        records = {
            i: dict(
                start=[None, -0.0, 0.0, 0.08, 0.24][int(rng.integers(0, 5))],
                end=[None, 0.16, 0.24][int(rng.integers(0, 3))],
                forced=bool(rng.integers(0, 2)),
            )
            for i in mapping.values()
            if rng.random() > 0.2
        }
        d = SimpleNamespace(
            text=text, input_ids=ids, _character_tokens=covered, _input_to_alignment=mapping, token_records=records
        )
        indices = sorted(map(int, rng.choice(len(text), size=int(rng.integers(0, len(text) + 1)), replace=False)))
        expected = {}
        for index in indices:
            tokens = covered[index]
            r = [records.get(mapping[i], {}) for i in tokens if i in mapping]
            starts = [x.get('start') for x in r if x.get('start') is not None]
            ends = [x.get('end') for x in r if x.get('end') is not None]
            expected[str(index)] = dict(
                character_index=index,
                character=text[index],
                token_indices=tokens,
                token_ids=[ids[i] for i in tokens],
                time_seconds=min(starts) if starts else None,
                start=min(starts) if starts else None,
                end=max(ends) if ends else None,
                forced=any(x.get('forced', False) for x in r),
                status='aligned' if starts else 'unaligned',
            )
        assert json.dumps(native.character_records(d, indices), ensure_ascii=False) == json.dumps(
            expected, ensure_ascii=False
        )


@pytest.fixture
def native(monkeypatch, tmp_path):
    monkeypatch.setenv('EASYMAGPIE_NATIVE_CACHE', str(tmp_path))
    spec = importlib.util.spec_from_file_location('native_record_builder_ops', PACKAGE / 'native_lattice.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_native_lattice()
