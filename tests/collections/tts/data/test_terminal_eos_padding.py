# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Terminal padding preserves speech while making a full stacked EOS target valid."""

import math
import random
from types import MethodType, SimpleNamespace

import pytest
import torch
from lhotse import CutSet, SupervisionSegment, compute_num_frames
from lhotse.testing.dummies import dummy_cut, dummy_recording
from omegaconf import OmegaConf

from nemo.collections.tts.data import text_to_speech_dataset_lhotse_multiturn as data
from nemo.collections.tts.models.nemotron_tts.v2.base import NemotronTTSBase
from nemo.collections.tts.models.nemotron_tts.v2.model import NemotronTTSModel
from tests.collections.tts.data.test_magpietts_dataset_lhotse import (
    BPE_TOKENIZER_NAME,
    _cached_codes,
    _FakeIPATokenizer,
    _FakeTextTokenizer,
    _memory_temporal_array,
    _multiturn_dataset_kwargs,
)

pytestmark = pytest.mark.unit
RATE, SOURCE_RATE, HOP, FRAME = 32000, 16000, 1280, 0.08
EOS = 18


def _dataset(padding=0.0, *, cached=False, omit_padding_argument=False):
    kwargs = _multiturn_dataset_kwargs()
    kwargs.update(
        sample_rate=RATE,
        source_sample_rate=SOURCE_RATE,
        codec_model_samples_per_frame=HOP,
        codec_model_input_sample_rate=RATE,
        frame_stacking_factor=2,
        num_audio_codebooks=2,
        load_cached_codes_if_available=cached,
        dataset_type='test',
        input_roles=['user'],
        output_roles=['agent'],
        return_timestamp_supervision=True,
    )
    if not omit_padding_argument:
        kwargs['terminal_audio_padding_sec'] = padding
    dataset = data.MagpieTTSLhotseMultiturnDataset(**kwargs)
    dataset.text_tokenizer = _FakeTextTokenizer()
    dataset.phoneme_tokenizer = _FakeIPATokenizer()
    dataset.bos_id, dataset.eos_id = 100, 101
    dataset.cfg_unk_token_id, dataset.interruption_token_id, dataset.pad_id = 102, 103, 0
    return dataset


def _cut(*, speech_end=0.8, tail=0.0, single_turn=False, cached=False, index=1):
    duration = speech_end + tail
    cut = dummy_cut(
        index,
        duration=duration,
        recording=dummy_recording(index, duration=duration, sampling_rate=RATE, with_data=True),
    )
    cut.target_audio = dummy_recording(index + 10, duration=duration, sampling_rate=RATE, with_data=True)
    cut.context_audio = dummy_recording(index + 20, duration=0.16, sampling_rate=RATE, with_data=True)
    last_start = 0.0 if single_turn else 0.48
    turns = (
        []
        if single_turn
        else [
            SupervisionSegment(
                id=f'{index}-first',
                recording_id=cut.recording_id,
                start=0.0,
                duration=0.32,
                text='the first short sentence',
                language='en',
                speaker='agent',
                custom={'ipa': 'first'},
            ),
            SupervisionSegment(
                id=f'{index}-gap',
                recording_id=cut.recording_id,
                start=0.32,
                duration=0.16,
                text='',
                language='en',
                speaker='user',
            ),
        ]
    )
    turns.append(
        SupervisionSegment(
            id=f'{index}-last',
            recording_id=cut.recording_id,
            start=last_start,
            duration=speech_end - last_start,
            text='the final short sentence',
            language='en',
            speaker='agent',
            custom={'ipa': 'final', 'context_text': '[EN]'},
        )
    )
    cut.supervisions = turns
    cut.custom.update(task='duplex', lang='en', tokenizer_names=[BPE_TOKENIZER_NAME], context_audio_unaligned=True)
    if cached:
        count = math.ceil(round(duration * RATE) / HOP)
        cut.target_codes = _memory_temporal_array(_cached_codes(2, count), frame_shift=0.04)
        cut.source_codes = _memory_temporal_array(_cached_codes(2, count, offset=1), frame_shift=0.04)
        cut.context_codes = _memory_temporal_array(_cached_codes(2, 4, offset=2), frame_shift=0.04)
    return cut


def _batch(dataset, cuts):
    random.seed(17)
    torch.manual_seed(17)
    return dataset[CutSet.from_cuts(cuts)]


def _audio_targets(batch):
    model = SimpleNamespace(
        _codec_converter=None,
        training=False,
        feature_masking=None,
        audio_bos_id=17,
        audio_eos_id=EOS,
        audio_user_speaking_id=19,
        audio_user_speaking_end_id=20,
        frame_stacking_factor=2,
        num_audio_codebooks=2,
        cfg=OmegaConf.create(
            dict(
                embedding_dim=4,
                use_user_speaking_token=True,
                use_user_speaking_end_token=False,
            )
        ),
    )
    model.stack_codes = MethodType(NemotronTTSBase.stack_codes, model)
    model.join_embeddings_temporally = MethodType(NemotronTTSBase.join_embeddings_temporally, model)
    model.embed_audio_tokens = lambda codes: codes.transpose(1, 2).float()
    lengths = torch.div(batch['audio_lens'] + HOP - 1, HOP, rounding_mode='floor')
    codes = torch.full((len(lengths), 2, int(lengths.max())), 7, dtype=torch.long)
    delay = torch.full_like(lengths, 3)
    result = NemotronTTSModel.prepare_audio_channel_embeddings(
        model,
        audio_codes=codes,
        audio_codes_lens=lengths,
        delay=delay,
        speech_eos_mask=batch['text'].eq(103),
        agent_mask=batch['agent_mask'],
    )
    return result, delay


def test_default_and_explicit_zero_preserve_the_existing_batch():
    cut = _cut(cached=True)
    default = _batch(_dataset(cached=True, omit_padding_argument=True), [cut])
    disabled = _batch(_dataset(0.0, cached=True), [cut])
    assert default.keys() == disabled.keys()
    for key, value in default.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, disabled[key], rtol=0, atol=0)
        else:
            assert value == disabled[key]
    assert int(default['audio_lens'][0]) == round(cut.duration * RATE)
    assert 'audio_codes' in default and 'source_codes' in default


def test_cut_tag_enables_terminal_eos_with_the_default_dataset():
    cut = _cut()
    cut.terminal_audio_padding_sec = 0.16
    batch = _batch(_dataset(omit_padding_argument=True), [cut])
    # This is a behavioral regression on the old loader, rather than a failure
    # caused only by passing its constructor an unsupported new keyword.
    assert batch['timestamp_turns'][0][-1]['has_end_marker']
    assert int(batch['audio_lens'][0]) == round((cut.duration + 0.16) * RATE)


@pytest.mark.parametrize('tail,expected_added', [(0.0, 0.16), (0.08, 0.08), (0.16, 0.0), (0.4, 0.0)])
def test_padding_is_a_minimum_after_speech_and_the_cut_tag_overrides_the_default(tail, expected_added):
    dataset = _dataset(0.16)
    cut = _cut(tail=tail)
    assert dataset._terminal_padding_durations([cut]) == pytest.approx([expected_added])
    cut.terminal_audio_padding_sec = 0.0
    assert dataset._terminal_padding_durations([cut]) == [0.0]
    cut.terminal_audio_padding_sec = 0.24
    assert dataset._terminal_padding_durations([cut]) == pytest.approx([max(0.0, 0.24 - tail)])


@pytest.mark.parametrize('padding', [-0.1, 0.08, float('nan'), float('inf')])
def test_invalid_or_insufficient_positive_padding_is_rejected(padding):
    with pytest.raises(ValueError):
        _dataset(padding)


def test_insufficient_cut_level_padding_is_rejected():
    dataset = _dataset()
    cut = _cut()
    cut.terminal_audio_padding_sec = 0.08
    with pytest.raises(ValueError):
        dataset._terminal_padding_durations([cut])


@pytest.mark.parametrize('single_turn', [False, True])
@pytest.mark.parametrize('speech_end', [0.8, 0.803, 0.839, 0.841])
def test_padding_preserves_speech_and_context_and_extends_all_channel_lengths(single_turn, speech_end):
    cut = _cut(speech_end=speech_end, single_turn=single_turn)
    original = cut.to_dict()
    before = _batch(_dataset(), [cut])
    after = _batch(_dataset(0.16), [cut])
    assert cut.to_dict() == original
    for name, rate in [('audio', RATE), ('source_audio', SOURCE_RATE)]:
        lens = 'audio_lens' if name == 'audio' else 'source_audio_lens'
        old_length, new_length = int(before[lens][0]), int(after[lens][0])
        assert new_length == old_length + round(0.16 * rate)
        torch.testing.assert_close(after[name][0, :old_length], before[name][0, :old_length], rtol=0, atol=0)
        assert not after[name][0, old_length:new_length].any()
    torch.testing.assert_close(after['context_audio'], before['context_audio'], rtol=0, atol=0)
    torch.testing.assert_close(after['context_audio_lens'], before['context_audio_lens'], rtol=0, atol=0)
    frames = compute_num_frames(cut.duration + 0.16, FRAME, RATE)
    for key in ('text_lens', 'source_token_lens', 'phoneme_tokens_lens', 'agent_mask_lens', 'user_mask_lens'):
        assert int(after[key][0]) == frames
    last = after['timestamp_turns'][0][-1]
    assert last['end'] == pytest.approx(speech_end)
    assert last['has_end_marker']
    assert after['text'][0, last['end_frame']] == 103


def test_unneeded_padding_keeps_target_source_and_context_caches():
    cut = _cut(tail=0.24, cached=True)
    before = _batch(_dataset(cached=True), [cut])
    after = _batch(_dataset(0.16, cached=True), [cut])
    for key in ('audio_codes', 'audio_codes_lens', 'source_codes', 'source_codes_lens', 'context_audio_codes'):
        torch.testing.assert_close(after[key], before[key], rtol=0, atol=0)


@pytest.mark.parametrize('align_prior', [False, True])
def test_any_padded_example_bypasses_target_and_source_caches_for_the_whole_batch(align_prior):
    first, second = _cut(cached=True), _cut(tail=0.24, cached=True, index=2)
    first.terminal_audio_padding_sec = 0.16
    before = _batch(_dataset(cached=True), [second])
    dataset = _dataset(cached=True)
    if align_prior:
        dataset.include_align_prior = True
        dataset.prior_scaling_factor = 1.0
    after = _batch(dataset, [first, second])
    assert 'audio_codes' not in after and 'source_codes' not in after
    assert 'context_audio_codes' in after
    assert int(after['audio_lens'][0]) == round(0.96 * RATE)
    assert int(after['audio_lens'][1]) == round(second.duration * RATE)
    assert int(before['context_audio_codes_lens'][0]) == int(after['context_audio_codes_lens'][1])
    if align_prior:
        assert after['align_prior_matrix'].size(0) == 2


def test_text_marker_space_alone_does_not_make_the_explicit_acoustic_eos_target_valid():
    cut = _cut()
    baseline = _batch(_dataset(), [cut])
    one_frame = _batch(_dataset(), [_cut(tail=0.08)])
    two_frames = _batch(_dataset(0.16), [cut])
    last_end = compute_num_frames(0.8, FRAME, RATE)
    assert not baseline['timestamp_turns'][0][-1]['has_end_marker']
    assert one_frame['text'][0, last_end] == 103
    for batch in (baseline, one_frame):
        (_, _, target, lengths, loss_mask), _ = _audio_targets(batch)
        # The legacy helper still writes EOS into the last raw codec frame.
        # This native ANY-channel EOS must not be mistaken for the explicit full stack.
        assert target[0, :, int(lengths[0]) - 1].eq(EOS).any()
        assert int(lengths[0]) <= last_end + 1
    (_, _, target, lengths, loss_mask), _ = _audio_targets(two_frames)
    assert last_end + 1 < int(lengths[0])
    assert target[0, :, last_end + 1].eq(EOS).all()
    assert loss_mask[0, last_end + 1]


def test_full_stacked_eos_is_valid_and_supervised_per_row_after_speech_delay():
    cuts = [_cut(speech_end=end, index=i + 1) for i, end in enumerate((0.8, 0.841, 1.28))]
    batch = _batch(_dataset(0.16), cuts)
    (embedding, embedding_lens, target, target_lens, loss_mask), delay = _audio_targets(batch)
    for index, cut in enumerate(cuts):
        end_frame = compute_num_frames(cut.supervisions[-1].end, FRAME, RATE)
        target_index = end_frame + 1
        assert target_index < int(target_lens[index])
        assert target[index, :, target_index].eq(EOS).all()
        assert loss_mask[index, target_index]
        assert not loss_mask[index, int(target_lens[index]) :].any()
        assert int(embedding_lens[index]) == int(target_lens[index] + delay[index])
        assert target_index + int(delay[index]) < int(embedding_lens[index])
        assert not embedding[index, : int(delay[index])].any()
