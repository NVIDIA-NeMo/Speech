# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import inspect
import itertools
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nemo.collections.speechlm2.parts.ctc_timestamp_utils import (
    MultiSpeakerSOTWordTimestampAligner,
    _banded_ctc_search,
    _boundary_profiles,
    _character_token_ids,
    _interpolate_word_boundaries,
    _refine_word_timestamps,
    _timestamp_units,
    align_prepared_batch,
)
from tests.collections.asr.ctc_timestamp_test_utils import search_streams

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    'ignored,added,expected',
    [
        (None, None, ['hello', '<ev:laughter>', 'bye']),
        (None, [], ['hello', 'bye']),
        (['<ev:laughter>'], ['<ev:*>'], ['hello', 'bye']),
        ([], ['<sty:*>'], ['<sty:stt:flat>', 'hello', '<sty:end:flat>', 'bye']),
    ],
)
def test_special_token_policy_prepared_roundtrip(ignored, added, expected):
    vocabulary = ['hello', '<ev:laughter>', '<sty:stt:flat>', '<sty:end:flat>', 'bye']

    class Tokenizer:
        def text_to_ids(self, text):
            return [vocabulary.index(word) for word in text.split()]

    aligner = MultiSpeakerSOTWordTimestampAligner(
        tokenizer=Tokenizer(), blank_id=5, special_token_ignored=ignored, special_token_added=added
    )
    text = '<spk:1><sty:stt:flat>hello<ev:laughter><sty:end:flat> <spk:2>bye'
    words = aligner.parse_sot_words(text, special_token_ignored=ignored, special_token_added=added)
    assert [w['word'] for w in words] == expected
    assert [w['speaker_tag'] for w in words] == [1] * (len(expected) - 1) + [2]
    assert [w['word_index'] for w in words] == list(range(len(expected)))
    prepared = aligner.prepare_alignment(torch.zeros(1, 32, 6), None, [text], audio_durations=[1.28])
    assert [w['word'] for w in prepared['records'][0]['words']] == expected
    assert prepared['config']['special_token_ignored'] == aligner.special_token_ignored
    assert prepared['config']['special_token_added'] == aligner.special_token_added
    assert align_prepared_batch(prepared) == aligner.align_prepared(prepared)


def test_special_token_policy_cleanup_and_custom_allowlist():
    text = '<s><spk:1><sty:stt:flat>hello<ev:laughter><sty:end:flat><noise></s>'
    tokens = ['<s>', '</s>', '<spk:1>', '<sty:stt:flat>', '<ev:laughter>', '<sty:end:flat>', '<noise>']
    kwargs = dict(special_token_ignored=[], special_token_added=['<sty:*>', '<noise>'])
    cleaned = MultiSpeakerSOTWordTimestampAligner.clean_sot_transcript(text, tokens, **kwargs)
    words = MultiSpeakerSOTWordTimestampAligner.parse_sot_words(cleaned, **kwargs)
    assert [w['word'] for w in words] == ['<sty:stt:flat>', 'hello', '<sty:end:flat>', '<noise>']
    assert all(w['speaker_tag'] == 1 for w in words)


def test_special_token_policy_lists_are_instance_local():
    first = MultiSpeakerSOTWordTimestampAligner()
    second = MultiSpeakerSOTWordTimestampAligner()
    first.special_token_added.append('<noise>')
    assert second.special_token_added == ['<ev:*>']
    assert second.special_token_ignored == ['<spk:*>', '<sty:stt:*>', '<sty:end:*>']


@pytest.mark.parametrize('value', ['<ev:*>', [None], [''], 42])
@pytest.mark.parametrize('key', ['special_token_added', 'special_token_ignored'])
def test_special_token_policy_requires_lists_of_patterns(key, value):
    with pytest.raises(ValueError, match=key):
        MultiSpeakerSOTWordTimestampAligner(**{key: value})


@pytest.mark.parametrize(
    'text,expected',
    [
        ('你好。', ['你', '好']),
        ('こんにちは', list('こんにちは')),
        ('한국어 단어', ['한국어', '단어']),
        ('हिन्दी भाषा', ['हिन्दी', 'भाषा']),
        ('أَهْلًا بالعالم', ['أَهْلًا', 'بالعالم']),
    ],
)
def test_auto_timestamp_units_without_dataset_language(text, expected):
    words = MultiSpeakerSOTWordTimestampAligner.parse_sot_words(text)
    assert [w['word'] for w in _timestamp_units(words, 'auto')] == expected


def test_inference_cleanup_keeps_acoustic_tags():
    text = '<s> <spk:0> <sty:flat> 你好 <ev:laughter> </s>'
    assert (
        MultiSpeakerSOTWordTimestampAligner.clean_sot_transcript(
            text, ['<s>', '</s>', '<spk:0>', '<sty:flat>', '<ev:laughter>']
        )
        == '<spk:0> 你好 <ev:laughter>'
    )


def test_normal_deferred_generation_automatically_selects_units_per_record(monkeypatch):
    import inspect

    from nemo.collections.asr.modules.parallel_expert_encoder import CTCTimestampInputs, ParallelExpertEncoder
    from nemo.collections.speechlm2.parts import ctc_timestamp_utils

    class Tokenizer:
        tokenizer = SimpleNamespace(
            piece_to_id=lambda text: {'你': 1, '好': 2}[text],
            unk_id=lambda: 0,
            decode=lambda ids: ''.join({1: '你', 2: '好'}[i] for i in ids),
        )

        def text_to_ids(self, text):
            return [1]

    class Head(torch.nn.Module):
        num_classes_with_blank = 4

        def forward(self, encoder_output, encoded_lengths):
            logits = torch.full((encoder_output.shape[0], encoder_output.shape[-1], 4), -10.0)
            logits[:, :, 3] = 0
            logits[:, 2, 1] = 10
            logits[:, 4, 2] = 10
            return torch.log_softmax(logits, -1)

    aligner = MultiSpeakerSOTWordTimestampAligner(tokenizer=Tokenizer(), ctc_decoder=Head(), blank_id=3)
    monkeypatch.setattr(ctc_timestamp_utils, 'get_ctc_timestamp_aligner', lambda *args: aligner)
    inputs = CTCTimestampInputs(torch.zeros(3, 1, 8), torch.full((3,), 8), torch.ones(3, 8, 1), torch.full((3,), 8))
    result = inspect.unwrap(ParallelExpertEncoder).generate_ctc_timestamps(
        SimpleNamespace(ctc_timestamp_model_path='unused'), inputs, ['你好', 'hello', '한국어'], [0.64] * 3
    )
    assert [[w['word'] for w in r['speaker_word_timestamps'][0]] for r in result] == [
        ['你', '好'],
        ['hello'],
        ['한국어'],
    ]
    assert all(r['word_timestamp_refinement']['method'] == 'diarization_boundary_refinement' for r in result)
    assert aligner.timestamp_language is None


@pytest.mark.parametrize('language', ['zh', 'ja'])
def test_timestamp_character_units_are_instance_local(language):
    class Processor:
        def piece_to_id(self, text):
            return {'你': 1, '好': 2}[text]

        def unk_id(self):
            return 0

        def decode(self, ids):
            return ''.join({1: '你', 2: '好'}[i] for i in ids)

    aligner = MultiSpeakerSOTWordTimestampAligner(
        tokenizer=SimpleNamespace(tokenizer=Processor()), blank_id=3, timestamp_language=language
    )
    prepared = aligner.prepare_alignment(
        torch.log_softmax(torch.zeros(1, 8, 4), -1), None, ['<spk:0> 你好。'], audio_durations=[0.64]
    )
    assert [w['word'] for w in prepared['records'][0]['words']] == ['你', '好']
    assert [w['token_ids'] for w in prepared['records'][0]['words']] == [[1], [2]]
    assert prepared['config']['timestamp_language'] == language
    assert MultiSpeakerSOTWordTimestampAligner.parse_sot_words('你好。')[0]['word'] == '你好。'
    assert align_prepared_batch(prepared) == aligner.align_prepared(prepared)


@pytest.mark.parametrize('language,text', [('hi', 'हिन्दी भाषा'), ('ko', '한국어 단어'), ('ar', 'أَهْلًا بالعالم')])
def test_timestamp_word_languages_preserve_acoustic_spelling(language, text):
    class Tokenizer:
        def text_to_ids(self, text):
            return [1] * len(text.split())

    aligner = MultiSpeakerSOTWordTimestampAligner(tokenizer=Tokenizer(), blank_id=2, timestamp_language=language)
    prepared = aligner.prepare_alignment(torch.zeros(1, 8, 3), None, [text], audio_durations=[0.64])
    assert [w['word'] for w in prepared['records'][0]['words']] == text.split()


def test_timestamp_units_preserve_tags_and_turns():
    words = MultiSpeakerSOTWordTimestampAligner.parse_sot_words('<spk:0> 你好 <ev:laughter> <sty:flat> <spk:1> 好')
    units = _timestamp_units(words, 'zh')
    assert [w['word'] for w in units] == ['你', '好', '<ev:laughter>', '好']
    assert [w['word_index'] for w in units] == list(range(4))
    assert [w['speaker_tag'] for w in units] == [0, 0, 0, 1]
    assert units[-1]['turn_index'] != units[0]['turn_index']


@pytest.mark.parametrize('language', ['th', 'auto'])
def test_thai_units_use_newmm_without_crossing_turns(language):
    pytest.importorskip('pythainlp')
    words = MultiSpeakerSOTWordTimestampAligner.parse_sot_words('<spk:0> ฉัน รักคุณ <ev:laughter> <spk:1> ฉันรักคุณ')
    units = _timestamp_units(words, language)
    assert [w['word'] for w in units] == ['ฉัน', 'รัก', 'คุณ', '<ev:laughter>', 'ฉัน', 'รัก', 'คุณ']
    assert [w['speaker_tag'] for w in units] == [0, 0, 0, 0, 1, 1, 1]


def test_character_timestamp_alignment_preserves_unknown_character():
    processor = SimpleNamespace(
        piece_to_id=lambda _: 0, unk_id=lambda: 0, encode=lambda _: [0], id_to_piece=lambda _: '<unk>'
    )
    aligner = MultiSpeakerSOTWordTimestampAligner(
        tokenizer=SimpleNamespace(tokenizer=processor), blank_id=3, timestamp_language='ja'
    )
    log_probs = torch.log_softmax(torch.tensor([[[-8.0, -8.0, -8.0, 0.0], [0.0, -8.0, -8.0, -8.0]]]), dim=-1)
    prepared = aligner.prepare_alignment(log_probs, None, ['怯'], audio_durations=[0.08])
    assert prepared['records'][0]['words'][0]['token_ids'] == [0]
    (result,) = align_prepared_batch(prepared)
    assert [word['word'] for word in result['speaker_word_timestamps'][0]] == ['怯']


@pytest.mark.parametrize('encoded', [[], [-1], [3]])
def test_character_tokenization_rejects_invalid_ids(encoded):
    processor = SimpleNamespace(
        piece_to_id=lambda _: 0, unk_id=lambda: 0, encode=lambda _: encoded, id_to_piece=lambda _: '<unk>'
    )
    with pytest.raises(ValueError, match='Unrepresentable character'):
        _character_token_ids(processor, '怯', 3)


@pytest.mark.parametrize("target", [[1, 2], [1, 1]])
@pytest.mark.parametrize("use_prior", [False, True])
@pytest.mark.parametrize("frames", range(3, 7))
def test_banded_ctc_full_band_matches_exhaustive_paths(target, use_prior, frames):
    rng = np.random.default_rng(71)
    labels = np.array([0, target[0], 0, target[1], 0])
    logp = rng.normal(size=(frames, 3)).astype(np.float32)
    prior = rng.uniform(-2, 0, frames).astype(np.float32) if use_prior else None
    path, score, _ = _banded_ctc_search(logp, labels, np.arange(frames), prior)
    best = -np.inf
    for states in itertools.product(range(5), repeat=frames):
        if states[0] not in (0, 1) or states[-1] not in (3, 4):
            continue
        if any(
            b - a not in (0, 1, 2) or (b - a == 2 and (labels[b] == 0 or labels[a] == labels[b]))
            for a, b in zip(states, states[1:])
        ):
            continue
        value = sum(
            float(logp[t, labels[s]]) + (float(prior[t]) if prior is not None and labels[s] else 0)
            for t, s in enumerate(states)
        )
        best = max(best, value)
    assert score == pytest.approx(best, abs=1e-5)
    assert path[0] in (0, 1) and path[-1] in (3, 4)


def test_banded_ctc_refinement_caps_words_without_mutating_input():
    result = {
        "ctc_frame_seconds": 0.08,
        "speaker_tag_to_sortformer_column": {"0": 2},
        "speaker_word_timestamps": {
            "0": [{"word": str(i), "speaker": 0, "start": s, "end": s + 0.08} for i, s in enumerate([0.4, 0.8, 1.8])]
        },
        "diarization_timestamps": [{"speaker": 2, "start": 0.2, "end": 2.5}],
    }
    saved = copy.deepcopy(result)
    output = _refine_word_timestamps(result)
    assert result == saved
    assert [(w['start'], w['end']) for w in output['speaker_word_timestamps']['0']] == [
        (0.2, 0.8),
        (0.8, 1.76),
        (1.8, 2.5),
    ]
    assert output['word_timestamp_refinement']['onsets_moved'] == 1
    result['speaker_tag_to_sortformer_column'] = {}
    assert _refine_word_timestamps(result)['word_timestamp_refinement']['unmatched_words'] == 3


def test_untagged_alignment_uses_all_speakers_and_preserves_diarization(monkeypatch):
    from nemo.collections.speechlm2.parts import ctc_timestamp_utils as utils

    class Tokenizer:
        def text_to_ids(self, text):
            return [{'first': 0, 'second': 1}[word] for word in text.split()]

    aligner = MultiSpeakerSOTWordTimestampAligner(tokenizer=Tokenizer(), blank_id=2, refinement_end_blend=1.0)
    # Each word's acoustic peak belongs to a different diarization speaker.
    logp = torch.full((1, 12, 3), -20.0)
    logp[..., 2] = 0
    logp[0, 2, 0] = logp[0, 9, 1] = 20
    speaker_probs = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 1.0]]])
    diarization = torch.zeros(1, 2, 120, dtype=torch.bool)
    diarization[0, 0, :40] = True
    diarization[0, 1, 80:] = True
    common = dict(audio_durations=[1.2], diarization_labels=diarization)
    priors = []
    search = utils._banded_ctc_search

    def capture(logp, labels, positions, prior, *args, **kwargs):
        priors.append(prior)
        return search(logp, labels, positions, prior, *args, **kwargs)

    monkeypatch.setattr(utils, '_banded_ctc_search', capture)
    (plain,) = align_prepared_batch(aligner.prepare_alignment(logp, speaker_probs, ['first second'], **common))
    (tagged,) = align_prepared_batch(
        aligner.prepare_alignment(logp, speaker_probs, ['<SPK:0> first <spk:1> second'], **common)
    )

    words = plain['speaker_word_timestamps'][0]
    assert [word['word'] for word in words] == ['first', 'second']
    assert words[0]['start'] < 0.4 < 0.8 <= words[1]['start']
    assert plain['speaker_tag_to_sortformer_column'] == {0: None}
    assert plain['alignment_diagnostics']['banded'][0]['retained_frames'] == 12
    assert plain['word_timestamp_refinement']['unmatched_words'] == 0
    assert [word['end'] for word in words] == pytest.approx([0.4, 1.2])
    assert priors[0][2] == priors[0][9] == 0
    assert priors[0][5] < 0
    assert {segment['speaker'] for segment in plain['diarization_timestamps']} == {0, 1}
    assert plain['diarization_timestamps'] == tagged['diarization_timestamps']
    assert tagged['speaker_tag_to_sortformer_column'][0] in (0, 1)
    assert tagged['alignment_diagnostics']['banded'][0]['retained_frames'] < 12


@pytest.mark.parametrize(
    ('text', 'extra_speech', 'mode'),
    [
        ('<spk:4> first <spk:7> second <spk:4> third', 0, 'serialized'),
        ('<spk:4> first second third', 11, 'serialized'),
        ('<spk:4> first second third', 10, 'banded'),
        ('<spk:4> first second third', 9, 'banded'),
        ('<spk:4> first second third', (8, 8), 'banded'),
        ('<spk:4> first <spk:7> second <spk:4> third', 11, 'banded'),
        ('first second third', 11, 'banded'),
        ('<spk:4> first <spk:7> second <spk:4> third', None, 'banded'),
    ],
)
def test_serialized_fallback_depends_on_text_and_native_speaker_counts(text, extra_speech, mode):
    class Tokenizer:
        def text_to_ids(self, text):
            return [{'first': 0, 'second': 1, 'third': 2}[word] for word in text.split()]

    aligner = MultiSpeakerSOTWordTimestampAligner(tokenizer=Tokenizer(), blank_id=3)
    logp = torch.full((1, 25, 4), -20.0)
    logp[..., 3] = 0
    logp[0, 4, 0] = logp[0, 12, 1] = logp[0, 20, 2] = 20
    # Unmatched speaker overlaps the main speaker, so the denominator is 100
    # speech frames in all cases. The third column is padding, not a speaker.
    native = torch.zeros(1, 3, 100, dtype=torch.bool)
    native[0, 0] = True
    if isinstance(extra_speech, tuple):
        for column, frames in enumerate(extra_speech, start=1):
            native[0, column, -frames:] = True
    elif extra_speech:
        native[0, 1, -extra_speech:] = True
    probs = native.transpose(1, 2).float()
    prepared = aligner.prepare_alignment(
        logp, probs, [text], audio_durations=[1.0], diarization_labels=None if extra_speech is None else native
    )
    (result,) = align_prepared_batch(prepared)
    assert result['alignment_mode'] == mode
    if mode == 'serialized':
        rows = sorted((w for ws in result['speaker_word_timestamps'].values() for w in ws), key=lambda w: w['start'])
        assert [w['word'] for w in rows] == ['first', 'second', 'third']
        assert [w['speaker'] for w in rows] == ([4, 7, 4] if extra_speech == 0 else [4, 4, 4])
        assert [w['start'] for w in rows] == pytest.approx([0.16, 0.48, 0.80])
        assert set(result['speaker_tag_to_sortformer_column'].values()) == {None}
        assert result['diarization_timestamps'] == aligner.diarization_segments(
            native[0], frame_seconds=0.01, time_offset=0.0, audio_duration=1.0
        )


def test_failed_serialized_candidate_keeps_tagged_alignment():
    class Tokenizer:
        def text_to_ids(self, text):
            return [{'first': 0, 'second': 1}[word] for word in text.split()]

    aligner = MultiSpeakerSOTWordTimestampAligner(tokenizer=Tokenizer(), blank_id=2)
    batch = aligner.prepare_alignment(
        torch.tensor([[[0.0, -20.0, -20.0]]]),
        torch.ones(1, 1, 1),
        ['<spk:0> first <spk:1> second'],
        audio_durations=[0.04],
        diarization_labels=torch.ones(1, 1, 4, dtype=torch.bool),
    )
    (result,) = align_prepared_batch(batch)
    assert result['alignment_mode'] == 'banded'
    assert result['alignment_diagnostics']['serialized_fallback'] == {
        'text_speakers': 2,
        'diarization_speakers': 1,
        'reason': 'more_text_speakers',
        'applied': False,
    }
    assert [w['word'] for w in result['speaker_word_timestamps'][0]] == ['first']


def test_banded_ctc_serialized_worker_config_and_empty_support():
    class Tokenizer:
        def text_to_ids(self, text):
            return [1]

    aligner = MultiSpeakerSOTWordTimestampAligner(tokenizer=Tokenizer(), blank_id=2, max_word_frames=6)
    prepared = aligner.prepare_alignment(
        torch.log_softmax(torch.zeros(1, 8, 3), -1), None, ["hello"], ctc_lengths=[8], audio_durations=[0.64]
    )
    saved = copy.deepcopy(prepared)
    expected = aligner.align_prepared(prepared)
    assert align_prepared_batch(prepared) == expected
    assert expected[0]['word_timestamp_refinement']['max_frames'] == 6
    assert torch.equal(saved['records'][0]['ctc_log_probs'], prepared['records'][0]['ctc_log_probs'])
    path, score, starts = _banded_ctc_search(np.zeros((0, 3)), np.array([0, 1, 0]), np.array([], int), None)
    assert not len(path) and not len(starts) and score == -np.inf


def test_banded_ctc_anchor_band_and_greedy_cache_agree():
    # Enough states/frames to exercise a real band, not the short-clip full-width path.
    labels = np.zeros(1201, dtype=np.int64)
    labels[1::2] = np.arange(1, 601)
    positions = np.arange(1201)
    logp = np.full((1201, 601), -20, dtype=np.float32)
    logp[positions, labels] = 0
    uncached = _banded_ctc_search(logp, labels, positions, None)
    cached = _banded_ctc_search(logp, labels, positions, None, logp.argmax(axis=1))
    assert np.array_equal(uncached[0], cached[0])
    assert uncached[1] == cached[1] == 0
    assert np.array_equal(uncached[2], cached[2])
    assert uncached[2][-1] > 0
    assert np.all(np.isin(np.diff(uncached[2]), [0, 1, 2]))


@pytest.mark.unit
@pytest.mark.parametrize("prior_dtype", [None, np.float32, np.float64])
@pytest.mark.parametrize("frames,tokens", [(40, 6), (1500, 600)])  # full band; a band narrower than the target
def test_compiled_banded_forward_matches_the_numpy_loop(prior_dtype, frames, tokens):
    from nemo.collections.speechlm2.parts import ctc_timestamp_utils as utils

    if not utils.NUMBA_AVAILABLE:
        pytest.skip("Numba is not installed")
    rng = np.random.default_rng(frames + tokens)
    columns = 12
    logp = np.log(rng.dirichlet(np.ones(columns), size=frames)).astype(np.float32)
    # Ties between predecessors exercise the stay, step, skip preference; repeated tokens disable skips.
    logp[rng.random(logp.shape) < 0.2] = -2.0
    target = rng.integers(1, columns, size=tokens)
    target[1::7] = target[::7][: len(target[1::7])]
    labels = np.zeros(2 * tokens + 1, dtype=np.int64)
    labels[1::2] = target
    positions = np.sort(rng.choice(frames + 50, size=frames, replace=False))
    logp = np.concatenate([logp, np.log(rng.dirichlet(np.ones(columns), size=50)).astype(np.float32)])
    prior = None if prior_dtype is None else np.log(rng.uniform(0.01, 1.0, size=len(logp))).astype(prior_dtype)
    states = len(labels)
    half = states if frames < 1000 else min(states, int(np.ceil(0.10 * states + 100)))
    width = min(states, 2 * half + 1)
    starts = utils._ctc_anchor_band_starts(logp[positions].argmax(axis=1), target, states, half, width)

    compiled = utils._ctc_banded_forward(logp, labels, positions, prior, starts, width)
    loop = utils._ctc_banded_forward_numpy(logp, labels, positions, prior, starts, width)

    assert compiled[0].dtype == loop[0].dtype == np.float32
    assert np.array_equal(compiled[0], loop[0])
    assert np.array_equal(compiled[1], loop[1])


@pytest.mark.unit
def test_compiling_the_banded_search_covers_the_arrays_alignment_passes(monkeypatch):
    # The search worker compiles at start-up, so a request never waits for a compile.
    from nemo.collections.speechlm2.parts import ctc_timestamp_utils as utils

    if not utils.NUMBA_AVAILABLE:
        pytest.skip("Numba is not installed")
    import numba

    compiled, calls = utils._ctc_banded_forward_compiled, []

    def record(*args):
        calls.append(tuple(numba.typeof(arg) for arg in args))
        return compiled(*args)

    monkeypatch.setattr(utils, "_ctc_banded_forward_compiled", record)
    utils.compile_banded_ctc_search()
    warmed = set(calls)
    calls.clear()

    class Tokenizer:
        def text_to_ids(self, text):
            return [{"a": 0, "b": 2}[word] for word in text.split()]

    aligner = MultiSpeakerSOTWordTimestampAligner(tokenizer=Tokenizer(), blank_id=3)
    torch.manual_seed(0)
    log_probs = torch.log_softmax(torch.randn(2, 12, 4), dim=-1)
    for speaker_probs in (torch.rand(2, 12, 2), None):
        transcripts = ["<spk:0> a b <spk:1> b", "a"]
        prepared = aligner.prepare_alignment(log_probs, speaker_probs, transcripts, audio_durations=[0.96, 0.96])
        aligner.align_prepared(prepared)

    assert calls and set(calls) <= warmed


@pytest.mark.unit
def test_deferred_columns_stay_float32_while_another_thread_changes_the_default_dtype():
    # A vLLM server prepares on a thread of its own while the speech encoder, on the engine thread, sets the
    # process-wide default dtype to bfloat16 around its streaming steps.
    from nemo.collections.speechlm2.parts.ctc_timestamp_utils import _read_deferred_ctc_columns

    class Decoder(torch.nn.Module):
        num_classes_with_blank = 8
        upsampling_factor = 1

        def forward(self, states, encoded_lengths):
            return states.transpose(1, 2).log_softmax(dim=-1)

    class Tokenizer:
        def text_to_ids(self, text):
            return []

    aligner = MultiSpeakerSOTWordTimestampAligner(ctc_decoder=Decoder(), tokenizer=Tokenizer(), blank_id=7)
    inputs = SimpleNamespace(asr_encoded=torch.randn(2, 8, 5), asr_encoded_lengths=torch.tensor([5, 3]))
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        kept = _read_deferred_ctc_columns(aligner, inputs, 8, [[7, 1, 2], [7, 3]], [5, 3])
    finally:
        torch.set_default_dtype(previous)

    assert [record.dtype for record in kept] == [torch.float32, torch.float32]
    assert [tuple(record.shape) for record in kept] == [(5, 3), (3, 2)]


@pytest.mark.unit
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.gpu
def test_deferred_head_never_decodes_a_batch_of_one_on_the_gpu():
    # torch.compile specializes the decoder's attention for a batch of one; a lone record is decoded twice instead, so
    # the CTC head never adds that variant to the compiled function it shares with the speech encoder.
    from nemo.collections.speechlm2.parts.ctc_timestamp_utils import _read_deferred_ctc_columns

    class Decoder(torch.nn.Module):
        num_classes_with_blank = 8
        upsampling_factor = 1

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.batch_sizes = []

        def forward(self, states, encoded_lengths):
            self.batch_sizes.append(states.shape[0])
            return states.transpose(1, 2).log_softmax(dim=-1)

    class Tokenizer:
        def text_to_ids(self, text):
            return []

    decoder = Decoder().cuda()
    aligner = MultiSpeakerSOTWordTimestampAligner(ctc_decoder=decoder, tokenizer=Tokenizer(), blank_id=7)
    states = torch.randn(1, 8, 5, device="cuda")
    inputs = SimpleNamespace(asr_encoded=states, asr_encoded_lengths=torch.tensor([5], device="cuda"))

    (kept,) = _read_deferred_ctc_columns(aligner, inputs, 8, [[7, 1, 2]], [5])

    assert decoder.batch_sizes == [2]
    expected = states.transpose(1, 2).log_softmax(dim=-1)[0][:, [7, 1, 2]].cpu()
    assert torch.equal(kept, expected)


@pytest.mark.unit
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.gpu
def test_deferred_columns_reach_the_host_under_a_cuda_default_device():
    from nemo.collections.speechlm2.parts.ctc_timestamp_utils import _read_deferred_ctc_columns

    class Decoder(torch.nn.Module):
        num_classes_with_blank = 8
        upsampling_factor = 1

        def forward(self, states, encoded_lengths):
            return states.transpose(1, 2).log_softmax(dim=-1)

    class Tokenizer:
        def text_to_ids(self, text):
            return []

    aligner = MultiSpeakerSOTWordTimestampAligner(ctc_decoder=Decoder(), tokenizer=Tokenizer(), blank_id=7)
    states = torch.randn(2, 8, 5, device="cuda")
    inputs = SimpleNamespace(asr_encoded=states, asr_encoded_lengths=torch.tensor([5, 3], device="cuda"))
    with torch.device("cuda"):
        kept = _read_deferred_ctc_columns(aligner, inputs, 8, [[7, 1, 2], [7, 3]], [5, 3])

    assert [record.device.type for record in kept] == ["cpu", "cpu"]
    expected = states.transpose(1, 2).log_softmax(dim=-1).cpu()
    assert torch.equal(kept[0], expected[0][:, [7, 1, 2]]) and torch.equal(kept[1], expected[1][:3, [7, 3]])


@pytest.mark.unit
@pytest.mark.parametrize("use_transformer", [True, False])
@pytest.mark.parametrize("upsampling_factor", [1, 2])
@pytest.mark.parametrize("calibrated", [False, True])
def test_split_transformer_ctc_head_matches_its_whole_forward(use_transformer, upsampling_factor, calibrated):
    # The deferred head runs TransformerCTCDecoder.trunk on each window and classify on slices of its frames.
    from nemo.collections.speechlm2.parts.ctc_timestamp_utils import TransformerCTCDecoder

    class Tokenizer:
        def text_to_ids(self, text):
            return [{"a": 2, "b": 7}[word] for word in text.split()]

    torch.manual_seed(5)
    decoder = TransformerCTCDecoder(
        feat_in=32,
        num_classes=39,
        use_transformer=use_transformer,
        n_heads=2,
        n_layers=1,
        drop_rate=0.0,
        sync_max_audio_length=False,
        upsampling_factor=upsampling_factor,
    ).eval()
    # In float64, the two paths' rounding differences vanish when the kept columns are cast to float32.
    decoder.double()
    aligner = MultiSpeakerSOTWordTimestampAligner(
        ctc_decoder=decoder,
        tokenizer=Tokenizer(),
        blank_id=20,  # A blank other than the last column.
        boundary_interpolation=_boundary_calibration() if calibrated else None,
        online_inference_length=3,
        chunk_left_context=1,
        chunk_right_context=2,
    )
    inputs = SimpleNamespace(
        asr_encoded=torch.randn(3, 32, 7, dtype=torch.float64),
        asr_encoded_lengths=torch.tensor([7, 5, 2]),
        sortformer_sigmoids=torch.rand(3, 7, 2),
        sortformer_lengths=torch.tensor([7, 5, 2]),
        diarization_labels=None,
        diarization_lengths=None,
        diarization_frame_seconds=0.01,
    )
    transcripts = ["<spk:0> a a <spk:1> b", "b a", ""]
    durations = [0.7, 0.5, 0.2]
    with torch.no_grad():
        chunks = []
        for start in range(0, 7, 3):
            end = min(start + 3, 7)
            left, right = max(start - 1, 0), min(end + 2, 7)
            lengths = (inputs.asr_encoded_lengths - left).clamp(min=0, max=right - left)
            output = decoder(inputs.asr_encoded[:, :, left:right], lengths)
            chunks.append(output[:, (start - left) * upsampling_factor : (end - left) * upsampling_factor])
        expected = aligner.prepare_alignment(
            torch.cat(chunks, dim=1),
            inputs.sortformer_sigmoids,
            transcripts,
            ctc_lengths=inputs.asr_encoded_lengths * upsampling_factor,
            sortformer_lengths=inputs.sortformer_lengths,
            audio_durations=durations,
        )
        # Small enough that each window's frames reach classify in slices of two frames.
        aligner._CTC_WINDOW_MAX_ELEMENTS = 80
        actual = aligner.prepare_from_inputs(inputs, transcripts, durations)

    for record, reference in zip(actual["records"], expected["records"]):
        assert record.keys() == reference.keys()
        for key in record:
            if isinstance(record[key], torch.Tensor):
                torch.testing.assert_close(record[key], reference[key], rtol=0, atol=1e-6)
            else:
                assert record[key] == reference[key]
        assert record["ctc_log_probs"].dtype == torch.float32 and record["ctc_log_probs"].device.type == "cpu"
    results = aligner.align_prepared(actual)
    assert results == aligner.align_prepared(expected)
    assert all(('boundary_interpolation' in result) == calibrated for result in results)


@pytest.mark.unit
def test_windows_of_equal_context_share_decoder_calls():
    # A long record's windows go through the decoder together, so its head takes a few calls rather than one each.
    class Decoder(torch.nn.Module):
        num_classes_with_blank = 4
        upsampling_factor = 1

        def __init__(self):
            super().__init__()
            self.shapes = []

        def forward(self, states, encoded_lengths):
            self.shapes.append(tuple(states.shape))
            # Depends on the whole window, so a wrongly sliced window changes the output.
            return (states.transpose(1, 2) + states.mean(dim=-1).unsqueeze(1)).log_softmax(dim=-1)

    class Tokenizer:
        def text_to_ids(self, text):
            return []

    decoder = Decoder()
    aligner = MultiSpeakerSOTWordTimestampAligner(
        ctc_decoder=decoder,
        tokenizer=Tokenizer(),
        blank_id=3,
        online_inference_length=2,
        chunk_left_context=1,
        chunk_right_context=1,
    )
    torch.manual_seed(3)
    inputs = SimpleNamespace(asr_encoded=torch.randn(2, 4, 10), asr_encoded_lengths=torch.tensor([10, 7]))

    actual = aligner.ctc_log_probs_from_inputs(inputs)

    # Cores start at 0, 2, 4, 6 and 8; the first and last have 3 frames of context, the others 4.
    assert sorted(decoder.shapes) == [(4, 4, 3), (6, 4, 4)]
    expected = torch.empty_like(actual)
    for start in range(0, 10, 2):
        left, right = max(start - 1, 0), min(start + 3, 10)
        window = decoder(inputs.asr_encoded[:, :, left:right], None)
        expected[:, start : start + 2] = window[:, start - left : start - left + 2]
    assert torch.equal(actual, expected)


@pytest.mark.unit
def test_banded_ctc_cannot_start_inside_an_infeasible_long_target():
    labels = np.zeros(10001, dtype=np.int64)
    labels[1::2] = 1
    path, score, _ = _banded_ctc_search(np.zeros((1000, 2), np.float32), labels, np.arange(1000), None)
    assert score == -np.inf
    assert np.all(path == -1)


@pytest.mark.parametrize("cap", [0, -1, True, 1.5])
def test_banded_ctc_rejects_invalid_word_cap(cap):
    with pytest.raises(ValueError, match="max_word_frames"):
        MultiSpeakerSOTWordTimestampAligner(max_word_frames=cap)


@pytest.mark.parametrize("text", ["piece—just", "piece — just", "—piece——just—"])
def test_em_dash_separates_alignment_words(text):
    transcript = f"<spk:1> <sty:stt:flat> {text} <ev:laughter> <sty:end:flat>"
    words = MultiSpeakerSOTWordTimestampAligner.parse_sot_words(transcript)
    assert [w["word"] for w in words] == [
        "piece",
        "just",
        "<ev:laughter>",
    ]
    assert all(w["speaker_tag"] == 1 for w in words)
    assert [w["word_index"] for w in words] == list(range(3))
    assert [w["word"] for w in MultiSpeakerSOTWordTimestampAligner.parse_sot_words("don't well-known")] == [
        "don't",
        "well-known",
    ]


@pytest.mark.parametrize("core_length", [0, 3, 7])
@pytest.mark.parametrize("speaker_weight", [0.0, 0.25])
@pytest.mark.parametrize("window_budget", [16 * 1024 * 1024, 768])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("upsampling_factor", [1, 2])
def test_deferred_windows_release_full_vocabulary_and_preserve_alignment(
    core_length, speaker_weight, window_budget, dtype, upsampling_factor
):
    class Decoder(torch.nn.Module):
        num_classes_with_blank = 128

        def __init__(self):
            super().__init__()
            self.outputs = []
            self.check_lifetime = False
            self.shapes = []
            self.upsampling_factor = upsampling_factor

        def forward(self, states, encoded_lengths):
            if self.check_lifetime:
                assert all(ref() is None for ref in self.outputs), "Previous full-vocabulary window is still live"
            self.shapes.append(states.shape)
            # Depend on context as well as the frame, so incorrect window slicing changes the oracle.
            logits = states.transpose(1, 2) + states.mean(dim=-1).unsqueeze(1)
            output = logits.repeat_interleave(upsampling_factor, dim=1).log_softmax(dim=-1)
            self.outputs.append(weakref.ref(output))
            return output

    class Tokenizer:
        def text_to_ids(self, text):
            return [{"a": 2, "b": 7}[word] for word in text.split()]

    torch.manual_seed(23)
    decoder = Decoder()
    aligner = MultiSpeakerSOTWordTimestampAligner(
        ctc_decoder=decoder,
        tokenizer=Tokenizer(),
        blank_id=126,  # Also exercise a blank other than the last vocabulary column.
        online_inference_length=core_length,
        chunk_left_context=1,
        chunk_right_context=2,
        speaker_logprob_weight=speaker_weight,
    )
    inputs = SimpleNamespace(
        asr_encoded=torch.randn(3, 128, 7).to(dtype),
        asr_encoded_lengths=torch.tensor([7, 5, 2]),
        sortformer_sigmoids=torch.rand(3, 7, 2),
        sortformer_lengths=torch.tensor([7, 5, 2]),
        diarization_labels=None,
        diarization_lengths=None,
        diarization_frame_seconds=0.01,
    )
    transcripts = ["<spk:0> a a <spk:1> b", "b a", ""]
    durations = [0.7, 0.5, 0.2]
    # Former full-vocabulary window/cat implementation, independent of the new iterator.
    chunks = []
    for start in range(0, 7, core_length or 7):
        end = min(start + (core_length or 7), 7)
        left, right = max(start - 1, 0), min(end + 2, 7)
        lengths = (inputs.asr_encoded_lengths - left).clamp(min=0, max=right - left)
        output = decoder(inputs.asr_encoded[:, :, left:right], lengths)
        chunks.append(output[:, (start - left) * upsampling_factor : (end - left) * upsampling_factor])
    dense = torch.cat(chunks, dim=1)
    del chunks, output
    expected = aligner.prepare_alignment(
        dense,
        inputs.sortformer_sigmoids,
        transcripts,
        ctc_lengths=inputs.asr_encoded_lengths * upsampling_factor,
        sortformer_lengths=inputs.sortformer_lengths,
        audio_durations=durations,
    )
    del dense
    decoder.outputs.clear()
    decoder.shapes.clear()
    decoder.check_lifetime = True
    aligner._CTC_WINDOW_MAX_ELEMENTS = window_budget
    actual = aligner.prepare_from_inputs(inputs, transcripts, durations)
    assert all(ref() is None for ref in decoder.outputs)
    assert all(
        batch * frames * upsampling_factor * classes <= window_budget or batch == 1
        for batch, classes, frames in decoder.shapes
    )
    assert actual["config"]["max_word_frames"] == aligner.max_word_frames * upsampling_factor
    for record, reference in zip(actual["records"], expected["records"]):
        assert record.keys() == reference.keys()
        for key in record:
            if isinstance(record[key], torch.Tensor):
                torch.testing.assert_close(record[key], reference[key], rtol=0, atol=0)
            else:
                assert record[key] == reference[key]
        assert record["ctc_log_probs"].device.type == "cpu"
        assert record["ctc_log_probs"].shape[1] <= 3
    assert aligner.align_prepared(actual) == aligner.align_prepared(expected)


def test_word_timestamp_alignment_defaults_to_speaker_prior():
    assert MultiSpeakerSOTWordTimestampAligner().speaker_logprob_weight == 0.6057


def test_legacy_alignment_backend_is_not_selectable():
    assert "alignment_backend" not in inspect.signature(MultiSpeakerSOTWordTimestampAligner).parameters


@pytest.mark.parametrize("weight", [None, 0.0, 0.25, 1.0])
def test_default_pipeline_applies_configured_prior_and_always_refines(monkeypatch, weight):
    from nemo.collections.speechlm2.parts import ctc_timestamp_utils as utils

    class Tokenizer:
        def text_to_ids(self, text):
            return [1]

    aligner = MultiSpeakerSOTWordTimestampAligner(tokenizer=Tokenizer(), blank_id=2)
    logp = torch.log_softmax(torch.zeros(1, 8, 3), -1)
    prepared = aligner.prepare_alignment(
        logp,
        torch.full((1, 8, 1), 0.8),
        ["hello"],
        audio_durations=[0.64],
        speaker_logprob_weight=weight,
        diarization_labels=torch.ones(1, 1, 64, dtype=torch.bool),
    )
    priors = []
    search = utils._banded_ctc_search

    def capture(*args, **kwargs):
        priors.append(args[3].copy())
        return search(*args, **kwargs)

    monkeypatch.setattr(utils, '_banded_ctc_search', capture)
    result = aligner.align_prepared(prepared)[0]
    assert len(priors) == 1
    np.testing.assert_allclose(
        priors[0], (aligner.speaker_logprob_weight if weight is None else weight) * np.log(0.8), atol=1e-7
    )
    assert result['alignment_mode'] == 'banded'
    assert result['alignment_diagnostics']['one_pass'] is True
    assert result['word_timestamp_refinement']['method'] == 'diarization_boundary_refinement'
    assert result['word_timestamp_refinement']['max_frames'] == 19
    assert 'alignment_backend' not in prepared['config']


def _dense_reference(
    log_probs,
    labels,
    state_lengths,
    blank_id,
    state_speaker_columns,
    speaker_probs,
    speaker_logprob_weight,
    epsilon=1.0e-6,
):
    """Former dense implementation retained only as an exactness oracle."""
    num_streams, max_states = labels.shape
    num_frames = log_probs.shape[0]
    state_mask = torch.arange(max_states).unsqueeze(0) < state_lengths.unsqueeze(1)
    emissions = log_probs[:, labels].permute(1, 0, 2).contiguous()
    emissions.masked_fill_(~state_mask.unsqueeze(1), -float("inf"))
    token_states = state_mask & (state_speaker_columns >= 0)
    if speaker_probs is not None and speaker_logprob_weight > 0 and token_states.any():
        columns = state_speaker_columns.clamp_min(0)
        activity = speaker_probs[:, columns].permute(1, 0, 2)
        emissions += torch.where(
            token_states.unsqueeze(1),
            speaker_logprob_weight * torch.log(activity.clamp_min(epsilon)),
            torch.zeros_like(activity),
        )

    previous = torch.full((num_streams, max_states), -float("inf"))
    previous[:, 0] = emissions[:, 0, 0]
    previous[:, 1] = emissions[:, 0, 1]
    backpointers = torch.full((num_frames, num_streams, max_states), -1, dtype=torch.long)
    states = torch.arange(max_states).unsqueeze(0).expand(num_streams, -1)
    for frame in range(1, num_frames):
        best = previous
        previous_states = states
        advance = torch.full_like(previous, -float("inf"))
        advance[:, 1:] = previous[:, :-1]
        take = advance > best
        best = torch.where(take, advance, best)
        previous_states = torch.where(take, states - 1, previous_states)
        skip = torch.full_like(previous, -float("inf"))
        can_skip = state_mask[:, 2:] & (labels[:, 2:] != blank_id) & (labels[:, 2:] != labels[:, :-2])
        skip[:, 2:] = torch.where(can_skip, previous[:, :-2], skip[:, 2:])
        take = skip > best
        best = torch.where(take, skip, best)
        previous_states = torch.where(take, states - 2, previous_states)
        previous = best + emissions[:, frame]
        previous.masked_fill_(~state_mask, -float("inf"))
        backpointers[frame] = previous_states

    last_blank = state_lengths - 1
    last_token = state_lengths - 2
    blank_scores = previous.gather(1, last_blank[:, None]).squeeze(1)
    token_scores = previous.gather(1, last_token[:, None]).squeeze(1)
    final_states = torch.where(token_scores > blank_scores, last_token, last_blank)
    final_scores = torch.maximum(token_scores, blank_scores)
    paths = torch.empty((num_streams, num_frames), dtype=torch.long)
    current = final_states
    stream_indices = torch.arange(num_streams)
    for frame in range(num_frames - 1, -1, -1):
        paths[:, frame] = current
        if frame:
            current = backpointers[frame, stream_indices, current]
    return list(paths), [float(score) for score in final_scores]


@pytest.mark.parametrize("seed", [0, 7, 19])
@pytest.mark.parametrize("speaker_weight", [0.0, 0.25])
def test_full_band_dp_matches_dense_reference(seed, speaker_weight):
    torch.manual_seed(seed)
    blank_id = 5
    labels = torch.tensor([[5, 0, 5, 1, 5, 1, 5], [5, 2, 5, 3, 5, 5, 5]])
    state_lengths = torch.tensor([7, 5])
    columns = torch.tensor([[-1, 0, -1, 0, -1, 0, -1], [-1, 1, -1, 1, -1, -1, -1]])
    log_probs = torch.log_softmax(torch.randn(15, blank_id + 1), dim=-1)
    speaker_probs = torch.sigmoid(torch.randn(15, 2))
    args = (
        log_probs,
        labels,
        state_lengths,
        blank_id,
        columns,
        speaker_probs,
        speaker_weight,
    )

    expected_paths, expected_scores = _dense_reference(*args)
    actual_paths, actual_scores = search_streams(*args)

    assert all(torch.equal(actual, expected) for actual, expected in zip(actual_paths, expected_paths))
    # NumPy adds the prior after the previous score; the oracle combines emissions first.
    assert actual_scores == pytest.approx(expected_scores, abs=1.0e-5)


def test_banded_backpointers_use_one_byte_per_visited_cell():
    from nemo.collections.speechlm2.parts.ctc_timestamp_utils import _ctc_banded_forward

    _, pointers = _ctc_banded_forward(
        np.zeros((20, 2), np.float32),
        np.array([0, 1, 0]),
        np.arange(20),
        None,
        np.zeros(20, dtype=np.int64),
        3,
    )
    assert pointers.dtype == np.uint8
    assert pointers.nbytes == 20 * 3


def test_padded_record_batch_matches_independent_dp_and_backtraces():
    torch.manual_seed(23)
    blank_id = 4
    labels = torch.tensor([[4, 0, 4, 1, 4], [4, 2, 4, 3, 4]])
    state_lengths = torch.tensor([5, 5])
    columns = torch.tensor([[-1, 0, -1, 0, -1], [-1, 1, -1, 1, -1]])
    log_probs = torch.log_softmax(torch.randn(2, 9, blank_id + 1), dim=-1)
    speaker_probs = torch.sigmoid(torch.randn(2, 9, 2))
    frame_lengths = torch.tensor([9, 7])

    batched_paths, batched_scores = search_streams(
        log_probs,
        labels,
        state_lengths,
        blank_id,
        columns,
        speaker_probs,
        0.25,
        frame_lengths=frame_lengths,
    )

    for index, frame_length in enumerate(frame_lengths.tolist()):
        paths, scores = search_streams(
            log_probs[index, :frame_length],
            labels[index : index + 1],
            state_lengths[index : index + 1],
            blank_id,
            columns[index : index + 1],
            speaker_probs[index, :frame_length],
            0.25,
        )
        assert torch.equal(batched_paths[index], paths[0])
        assert batched_scores[index] == pytest.approx(scores[0], abs=1.0e-6)


def test_diarization_timestamps_are_contiguous_10ms_activity_segments():
    labels = torch.tensor(
        [
            [True, True, False, False, True, False],
            [False, True, True, True, False, False],
            [False, False, False, False, False, False],
        ]
    )

    segments = MultiSpeakerSOTWordTimestampAligner.diarization_segments(
        labels,
        frame_seconds=0.01,
        time_offset=1.0,
        audio_duration=0.055,
    )

    assert segments == [
        {"speaker": 0, "start": 1.0, "end": 1.02},
        {"speaker": 1, "start": 1.01, "end": 1.04},
        {"speaker": 0, "start": 1.04, "end": 1.05},
    ]


def test_public_word_timestamps_only_expose_word_speaker_start_and_end():
    # A row as alignment builds it: the parsed, tokenized word with its start and end.
    rows = [
        {
            "word": "hello",
            "speaker_tag": 2,
            "word_index": 7,
            "turn_index": 3,
            "token_ids": [5, 9],
            "start": 0.16,
            "end": 0.32,
        }
    ]

    timestamps = MultiSpeakerSOTWordTimestampAligner._public_word_timestamps(rows)

    assert timestamps == {2: [{"word": "hello", "speaker": 2, "start": 0.16, "end": 0.32}]}


class TestBoundaryInterpolation:
    @pytest.mark.parametrize('offset', [0.0, 10.0])
    def test_vad_snap_keeps_calibrated_transcript_order(self, offset):
        aligner = MultiSpeakerSOTWordTimestampAligner(boundary_max_correction_seconds=0.24)
        rows = [_boundary_word(offset + 0.40, offset + 0.44), _boundary_word(offset + 0.56, offset + 0.60)]
        rows[0]['word'], rows[1]['word'] = 'first', 'second'
        segments = [dict(speaker=0, start=offset + 0.5, end=offset + 1.0)]
        _interpolate_word_boundaries(
            rows,
            np.zeros((50, 2)),
            0.04,
            offset,
            2.0,
            segments,
            {0: 0},
            _boundary_calibration((0.2, 0.0)),
            aligner=aligner,
        )
        outside_end = rows[0]['end']
        words = _refined_boundary_words(rows, segments)
        assert [word['word'] for word in words] == ['first', 'second']
        assert words[0]['start'] == pytest.approx(offset + 0.6)
        assert words[1]['start'] >= words[0]['start'] + 0.01 - 1e-9
        assert words[0]['end'] == outside_end
        assert all('_outside_diarization' not in word for word in words)

    @pytest.mark.parametrize('offset', [0.0, 10.0])
    @pytest.mark.parametrize('spacing,duration', [(0.03, 1.0), (0.0, 1.0), (0.03, 0.02)])
    def test_recording_end_reserves_word_duration_before_spacing(self, offset, spacing, duration):
        aligner = MultiSpeakerSOTWordTimestampAligner(
            boundary_max_correction_seconds=0.24,
            boundary_min_onset_spacing_seconds=spacing,
            boundary_min_word_duration_seconds=0.04,
        )
        spans = [(0.88, 0.92), (0.92, 0.96)] if duration == 1.0 else [(0.0, 0.01), (0.01, 0.02)]
        rows = [_boundary_word(offset + start, offset + end) for start, end in spans]
        segments = [dict(speaker=0, start=offset, end=offset + duration)]
        _interpolate_word_boundaries(
            rows,
            np.zeros((25, 2)),
            0.04,
            offset,
            duration,
            segments,
            {0: 0},
            _boundary_calibration((0.2, 0.0)),
            aligner=aligner,
        )
        assert all(offset <= word['start'] <= word['end'] <= offset + duration for word in rows)
        if duration == 1.0:
            assert [word['start'] for word in rows] == pytest.approx([offset + 0.96 - spacing, offset + 0.96])
            assert all(word['end'] - word['start'] >= 0.04 - 1e-9 for word in rows)

    @pytest.mark.parametrize(
        'start,corrections,cap,seed,grid,expected',
        [
            pytest.param(0.4, [-1, 1], 0.04, 0.24, 0.01, (0.36, 0.64), id='clamped-outward'),
            pytest.param(0.4, [1, -1], 0.04, 0.24, 0.01, (0.44, 0.64), id='clamped-inward'),
            pytest.param(0.4, [-0.02, 0.03], 0.04, 0.24, 0.01, (0.38, 0.66), id='outside-word'),
            pytest.param(1.0, [-0.02, 0.03], 0.04, 0.24, 0.01, (0.98, 1.26), id='later-word'),
            pytest.param(0.412, [-1, 1], 0.06, 0.40, 0.02, (0.36, 0.82), id='custom-grid'),
            pytest.param(0.412, [-1, 1], 0.04, 0.24, 0.01, (0.372, 0.652), id='cap-before-rounding'),
        ],
    )
    def test_outside_word_seed_correction_and_grid(self, start, corrections, cap, seed, grid, expected):
        aligner = MultiSpeakerSOTWordTimestampAligner(
            boundary_max_correction_seconds=cap,
            boundary_outside_word_duration_seconds=seed,
            boundary_grid_seconds=grid,
        )
        rows = [_boundary_word(start, start + 0.04)]
        _interpolate_word_boundaries(
            rows, np.zeros((50, 2)), 0.04, 0, 2.0, [], {0: 0}, _boundary_calibration(corrections), aligner=aligner
        )
        assert len(rows) == 1 and rows[0]['_outside_diarization']
        assert (rows[0]['start'], rows[0]['end']) == pytest.approx(expected)
        assert seed - cap - 1e-9 <= rows[0]['end'] - rows[0]['start'] <= seed + cap + 1e-9
        word = _refined_boundary_words(rows, [])[0]
        assert (word['start'], word['end']) == pytest.approx(expected)
        assert '_outside_diarization' not in word

    def test_rounding_and_onset_ordering_do_not_exceed_correction_cap(self):
        spans = [(0.403, 0.443), (0.404, 0.444)]
        rows = [_boundary_word(*span) for span in spans]
        segments = [dict(speaker=0, start=0.0, end=2.0)]
        _interpolate_word_boundaries(
            rows, np.zeros((50, 2)), 0.04, 0, 2.0, segments, {0: 0}, _boundary_calibration((1.0, 1.0))
        )
        corrected = np.array([[word['start'], word['end']] for word in rows])
        assert (np.abs(corrected - spans) <= 0.04 + 1e-9).all()
        assert rows[0]['start'] <= rows[1]['start']

    @pytest.mark.parametrize(
        'segment_start,segment_end,expected',
        [(0.42, 1.0, (0.38, 0.47)), (0.3, 0.5, (0.3, 0.5)), (0.3, 0.9, (0.3, 0.9))],
    )
    def test_overlapping_word_uses_vad_not_outside_fallback(self, segment_start, segment_end, expected):
        rows = [_boundary_word()]
        segments = [dict(speaker=0, start=segment_start, end=segment_end)]
        _interpolate_word_boundaries(rows, np.zeros((50, 2)), 0.04, 0, 2.0, segments, {0: 0}, _boundary_calibration())
        assert rows[0]['end'] == pytest.approx(0.47)
        assert not rows[0]['_outside_diarization']
        word = _refined_boundary_words(rows, segments)[0]
        # Refinement uses onset membership: overlap alone must not snap a preceding onset forward.
        assert (word['start'], word['end']) == pytest.approx(expected)

    @pytest.mark.parametrize(
        'settings',
        [
            None,
            {},
            dict(
                boundary_profile_radius_frames=2,
                boundary_profile_points=9,
                boundary_logprob_floor=-5.0,
                boundary_logprob_ceiling=-0.5,
            ),
        ],
        ids=['standalone-defaults', 'aligner-defaults', 'custom-geometry'],
    )
    @pytest.mark.parametrize('word_index', [0, 1])
    @pytest.mark.parametrize('edge', [0, 1], ids=['start', 'end'])
    def test_batched_profiles_match_scalar_interpolation(self, settings, word_index, edge):
        aligner = None if settings is None else MultiSpeakerSOTWordTimestampAligner(**settings)
        radius, points = (2, 9) if settings else (4, 33)
        floor, ceiling = (-5.0, -0.5) if settings else (-20.0, 0.0)
        logp = -np.random.default_rng(0).uniform(0, 30, size=(25, 3))
        edges, labels = np.array([[10.003, 10.116], [10.83, 10.999]]), np.array([[1, 2], [2, 1]])
        profiles = _boundary_profiles(logp, edges, labels, 0.04, 10.0, aligner=aligner)
        assert profiles.shape == (2, 2, 2 * points)
        positions = (edges[word_index, edge] - 10.0) / 0.04 + np.linspace(-radius, radius, points)
        expected = np.concatenate(
            [
                np.interp(positions, np.arange(25), np.clip(logp[:, col], floor, ceiling))
                for col in (labels[word_index, edge], 0)
            ]
        )
        np.testing.assert_allclose(profiles[edge, word_index], expected, atol=1e-10)

    @pytest.mark.parametrize('calibration_points', [9, 33], ids=['matching', 'mismatched'])
    def test_profile_geometry_requires_matching_calibration(self, calibration_points):
        calibration = _boundary_calibration((0, 0), points=calibration_points)
        if calibration_points != 9:
            with pytest.raises(ValueError, match='boundary_interpolation weights'):
                MultiSpeakerSOTWordTimestampAligner(boundary_profile_points=9, boundary_interpolation=calibration)
        else:
            aligner = MultiSpeakerSOTWordTimestampAligner(
                boundary_profile_points=9, boundary_interpolation=calibration
            )
            assert aligner.boundary_interpolation == calibration

    @pytest.mark.parametrize('spacing,minimum_duration', [(0.03, 0.04), (0.02, 0.03)])
    def test_configurable_onset_spacing_and_minimum_duration(self, spacing, minimum_duration):
        aligner = MultiSpeakerSOTWordTimestampAligner(
            boundary_max_correction_seconds=0.1,
            boundary_min_onset_spacing_seconds=spacing,
            boundary_min_word_duration_seconds=minimum_duration,
        )
        rows = [_boundary_word(0.4, 0.401), _boundary_word(0.4, 0.401)]
        segments = [dict(speaker=0, start=0.0, end=2.0)]
        _interpolate_word_boundaries(
            rows, np.zeros((50, 2)), 0.04, 0, 2.0, segments, {0: 0}, _boundary_calibration((0, 0)), aligner=aligner
        )
        np.testing.assert_allclose(
            [[w['start'], w['end']] for w in rows],
            [[0.4, 0.4 + minimum_duration], [0.4 + spacing, 0.4 + spacing + minimum_duration]],
        )

    @pytest.mark.parametrize(
        'name,value',
        [
            ('boundary_profile_radius_frames', 0),
            ('boundary_profile_radius_frames', True),
            ('boundary_profile_points', 1),
            ('boundary_profile_points', 3.5),
            ('boundary_logprob_floor', 0.0),
            ('boundary_logprob_ceiling', -21.0),
            ('boundary_logprob_floor', float('-inf')),
            ('boundary_max_correction_seconds', -0.1),
            ('boundary_max_correction_seconds', float('nan')),
            ('boundary_outside_word_duration_seconds', 0.0),
            ('boundary_grid_seconds', 0.0),
            ('boundary_grid_seconds', float('inf')),
            ('boundary_min_onset_spacing_seconds', -0.1),
            ('boundary_min_word_duration_seconds', 0.0),
        ],
    )
    def test_invalid_interpolation_settings_are_rejected(self, name, value):
        with pytest.raises(ValueError, match='boundary_'):
            MultiSpeakerSOTWordTimestampAligner(**{name: value})

    @pytest.mark.parametrize('edges', [[[0.4, 0.44], [0.6, 0.64]], [[0.2, 0.28], [0.5, 0.6]]])
    def test_interpolation_is_batched_and_preserves_linear_profiles(self, edges):
        logp = np.stack([-np.arange(30) * slope for slope in (0.1, 0.2)], axis=1)
        edges = np.array(edges)
        features = _boundary_profiles(logp, edges, np.ones(edges.shape, dtype=int), 0.04, 0.0)
        assert features.shape == (2, len(edges), 66)
        positions = edges[0, 0] / 0.04 + np.linspace(-4, 4, 33)
        np.testing.assert_allclose(features[0, 0, :33], -positions * 0.2, atol=1e-6)

    @pytest.mark.parametrize('word_spans', [[(10.0, 10.04), (10.98, 11.0)], []], ids=['edges', 'empty'])
    def test_edges_and_nonzero_time_offset_are_clipped(self, word_spans):
        rows = [_boundary_word(start, end) for start, end in word_spans]
        _interpolate_word_boundaries(
            rows, np.zeros((25, 2)), 0.04, 10, 1.0, [], {0: None} if rows else {}, _boundary_calibration()
        )
        assert all(10 <= w['start'] <= w['end'] <= 11 for w in rows)

    @pytest.mark.parametrize(
        'field,value',
        [
            ('weights', [[float('nan')]]),
            ('weights', np.zeros((2, 65)).tolist()),
            ('mean', np.zeros((2, 65)).tolist()),
            ('offset', [0.0, float('inf')]),
        ],
    )
    def test_invalid_calibration_is_rejected(self, field, value):
        with pytest.raises(ValueError, match='boundary_interpolation'):
            MultiSpeakerSOTWordTimestampAligner(boundary_interpolation={**_boundary_calibration(), field: value})

    @pytest.mark.parametrize(
        'options,expected_end',
        [
            ({'boundary_outside_word_duration_seconds': 0.24}, 0.58),
            (
                dict(
                    boundary_profile_radius_frames=2,
                    boundary_profile_points=9,
                    boundary_logprob_floor=-8.0,
                    boundary_logprob_ceiling=-0.1,
                    boundary_max_correction_seconds=0.04,
                    boundary_outside_word_duration_seconds=0.41,
                    boundary_grid_seconds=0.02,
                    boundary_min_onset_spacing_seconds=0.02,
                    boundary_min_word_duration_seconds=0.02,
                ),
                0.75,
            ),
        ],
        ids=['default-grid', 'custom-grid'],
    )
    def test_prepared_batch_preserves_calibration_for_cpu_worker(self, options, expected_end):
        aligner = MultiSpeakerSOTWordTimestampAligner(
            tokenizer=SimpleNamespace(text_to_ids=lambda _: [1]),
            blank_id=2,
            ctc_frame_seconds=0.04,
            boundary_interpolation=_boundary_calibration(points=options.get('boundary_profile_points', 33)),
            **options,
        )
        logits = torch.full((1, 20, 3), -10.0)
        logits[:, :, 2] = 0
        logits[:, 8, 1] = 10
        prepared = aligner.prepare_alignment(logits.log_softmax(-1), None, ['hello'], audio_durations=[0.8])
        assert all(prepared['config'][name] == value for name, value in options.items())
        result = align_prepared_batch(prepared)
        assert result == aligner.align_prepared(prepared)
        word = result[0]['speaker_word_timestamps'][0][0]
        assert (word['start'], word['end']) == pytest.approx((0.30, expected_end))
        assert set(word) == {'word', 'speaker', 'start', 'end'}
        assert result[0]['boundary_interpolation']['outside_words'] == 1
        assert result[0]['boundary_interpolation']['estimated_grid_seconds'] == options.get(
            'boundary_grid_seconds', 0.01
        )

    def test_independent_corrections_cannot_reorder_same_speaker_words(self):
        rows = [_boundary_word(0.4, 0.44), _boundary_word(0.44, 0.48)]
        # A token-dependent correction delays the first word, but advances the second.
        rows[1]['_boundary_labels'] = [2, 2]
        config = _boundary_calibration((0.2, 0.03))
        config['weights'][0][16] = 0.4
        _interpolate_word_boundaries(rows, np.tile([0.0, 0.0, -1.0], (40, 1)), 0.04, 0, 1.6, [], {0: 0}, config)
        assert rows[0]['start'] <= rows[1]['start']
        assert all(w['end'] > w['start'] for w in rows)


def _boundary_calibration(offset=(-0.02, 0.03), *, points=33):
    return dict(
        weights=np.zeros((2, 2 * points)).tolist(), mean=np.zeros((2, 2 * points)).tolist(), offset=list(offset)
    )


def _boundary_word(start=0.4, end=0.44):
    return dict(word='hello', speaker_tag=0, start=start, end=end, _boundary_labels=[1, 1])


def _refined_boundary_words(rows, segments):
    result = dict(
        ctc_frame_seconds=0.04,
        speaker_word_timestamps={0: rows},
        diarization_timestamps=copy.deepcopy(segments),
        speaker_tag_to_sortformer_column={0: 0},
    )
    refined = _refine_word_timestamps(result, 24)
    assert result['diarization_timestamps'] == segments
    return refined['speaker_word_timestamps'][0]
