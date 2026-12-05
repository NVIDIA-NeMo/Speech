# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from nemo.collections.tts.modules.attention_alignment import (
    AttentionAlignmentTurn,
    AttentionReadout,
    AttentionReadoutRequest,
    BlankAlignmentTargets,
    StreamingTimestampSession,
    _alignment_chunk,
    attention_readout_loss,
    build_blank_alignment_targets,
    build_token_timestamps,
    collect_attention_readout,
)

pytestmark = pytest.mark.unit


def _blank_request(queries=range(20), spans=((0, 2), (2, 4)), times=((3.0, 7.0), (13.0, 17.0)), **settings):
    queries = torch.tensor(list(queries), dtype=torch.long)
    count = max((end for _, end in spans), default=0)
    turn = AttentionAlignmentTurn(0, queries, torch.arange(count), torch.zeros_like(queries))
    targets = BlankAlignmentTargets(
        torch.tensor(spans, dtype=torch.long).reshape(-1, 2),
        torch.tensor(times, dtype=torch.float64).reshape(-1, 2),
        **settings,
    )
    return AttentionReadoutRequest([turn], blank_alignment=(targets,))


def test_blank_targets_preserve_raw_speech_bounds_and_guard_long_pauses():
    request = _blank_request()
    masks = build_blank_alignment_targets(request.turns[0], request.blank_alignment[0])
    assert masks['confident_blank'].nonzero().flatten().tolist() == [0, 1, 8, 9, 10, 11, 18, 19]
    assert (masks['frame_targets'] == 1).nonzero().flatten().tolist() == [4, 5]
    assert (masks['frame_targets'] == 2).nonzero().flatten().tolist() == [14, 15]
    assert not masks['word_mask'][8:12].any()
    assert not masks['blank_mask'][[4, 5, 14, 15]].any()
    assert masks['frame_targets'][[2, 3, 6, 7, 12, 13, 16, 17]].eq(-100).all()


def test_blank_targets_keep_short_gaps_ambiguous_and_respect_the_delayed_grid():
    request = _blank_request(queries=range(10), times=((1.0, 4.0), (6.0, 9.0)))
    turn, targets = request.turns[0], request.blank_alignment[0]
    expected = build_blank_alignment_targets(turn, targets)
    assert not expected['confident_blank'].any()
    assert expected['word_mask'][4:6, 0].all() and expected['blank_mask'][4:6].all()
    shifted_turn = replace(turn, query_positions=turn.query_positions + 100)
    shifted_targets = replace(targets, word_times=targets.word_times + 100)
    actual = build_blank_alignment_targets(shifted_turn, shifted_targets)
    for name, values in expected.items():
        torch.testing.assert_close(actual[name], values, rtol=0, atol=0)


def test_blank_and_monotonic_losses_penalize_advancing_during_a_long_silence():
    request = _blank_request()
    masks = build_blank_alignment_targets(request.turns[0], request.blank_alignment[0])
    probabilities = torch.full((20, 5), 0.01)
    probabilities[torch.arange(20), torch.where(torch.arange(20) < 10, 0, 2)] = 0.96
    probabilities[masks['confident_blank']] = torch.tensor([0.01, 0.01, 0.01, 0.01, 0.96])
    good_loss, metrics = attention_readout_loss((probabilities,), request)
    assert metrics['blank_precision'] == metrics['blank_recall'] == metrics['blank_f1'] == 1
    assert metrics['blank_target_frames'] == 8 and metrics['invalid_paths'] == 0
    wrong = probabilities.clone()
    wrong[8:12] = torch.tensor([0.01, 0.01, 0.96, 0.01, 0.01])
    logits = wrong.log().requires_grad_()
    bad_loss, bad_metrics = attention_readout_loss((logits.softmax(-1),), request)
    assert bad_loss > good_loss and bad_metrics['monotonic_loss'] > metrics['monotonic_loss']
    bad_loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[8:12, -1].lt(0).all()
    assert logits.grad[8:12, 2].gt(0).all()


def test_blank_loss_retains_other_mass_in_the_monotonic_normalization():
    request = _blank_request(queries=[0], spans=((0, 1),), times=((0.0, 1.0),), boundary_tolerance_frames=0)
    request.turns[0].key_positions = torch.tensor([0, 1])
    values = torch.tensor([[0.25, 0.5, 0.25]], requires_grad=True)
    loss, metrics = attention_readout_loss((values,), request)
    expected = -values[0, 0].log()
    torch.testing.assert_close(metrics['frame_loss'], expected.detach())
    torch.testing.assert_close(metrics['monotonic_loss'], expected.detach())
    torch.testing.assert_close(loss, 2 * expected)
    loss.backward()
    assert torch.isfinite(values.grad).all()


def test_monotonic_classes_distinguish_repeated_word_occurrences_without_extra_blank_frames():
    request = _blank_request(
        queries=[0, 1], spans=((0, 1), (1, 2)), times=((0.0, 1.0), (1.0, 2.0)), boundary_tolerance_frames=0
    )
    values = torch.tensor([[0.98, 0.01, 0.01], [0.01, 0.98, 0.01]], requires_grad=True)
    loss, metrics = attention_readout_loss((values,), request)
    assert metrics['invalid_paths'] == 0 and loss < 0.1
    loss.backward()
    assert torch.isfinite(values.grad).all()


def test_blank_word_groups_leave_the_distribution_inside_each_bpe_span_flexible():
    request = _blank_request(queries=[0, 1], times=((0.0, 1.0), (1.0, 2.0)), boundary_tolerance_frames=0)
    request.turns[0].query_positions += 5
    request.blank_alignment[0].word_times += 5
    first = torch.tensor([[0.95, 0.02, 0.01, 0.01, 0.01], [0.01, 0.01, 0.95, 0.02, 0.01]])
    second = first[:, [1, 0, 3, 2, 4]]
    expected, _ = attention_readout_loss((first,), request)
    actual, _ = attention_readout_loss((second,), request)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_long_blank_intervals_have_finite_loss_and_gradients():
    request = _blank_request(queries=range(412), times=((0.0, 4.0), (404.0, 408.0)))
    values = torch.full((412, 5), 0.01)
    values[:, -1] = 0.96
    values[:4] = torch.tensor([0.96, 0.01, 0.01, 0.01, 0.01])
    values[404:408] = torch.tensor([0.01, 0.01, 0.96, 0.01, 0.01])
    values.requires_grad_()
    loss, metrics = attention_readout_loss((values,), request)
    assert torch.isfinite(loss) and metrics['blank_target_frames'] > 390 and metrics['invalid_paths'] == 0
    loss.backward()
    assert torch.isfinite(values.grad).all()


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_blank_alignment_trains_the_readout_with_detached_backbone_inputs(dtype):
    torch.manual_seed(226)
    head = _causal_head().to(dtype)
    inputs = [
        (
            torch.randn(1, 2, 12, 4, dtype=dtype, requires_grad=True),
            torch.randn(1, 2, 12, 4, dtype=dtype, requires_grad=True),
        )
        for _ in range(2)
    ]
    request = _encoder_request(range(4, 12), observations=range(12))
    targets = BlankAlignmentTargets(
        torch.tensor([[0, 1], [1, 2]]), torch.tensor([[4.0, 5.0], [10.0, 12.0]]), boundary_tolerance_frames=0
    )
    request = replace(request, blank_alignment=(targets,))
    evidence = torch.cat([collect_attention_readout(q, k, request)[0] for q, k in inputs])
    probabilities = head((evidence,), request)
    loss, metrics = attention_readout_loss(probabilities, request)
    assert loss.dtype == torch.float32 and torch.isfinite(loss) and metrics['invalid_paths'] == 0
    loss.backward()
    assert all(value.grad is None for pair in inputs for value in pair)
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in head.parameters())
    assert head.up.weight.grad.abs().sum() > 0
    assert head.blank_bias.grad.abs() > 0


@pytest.mark.parametrize('kind', ['outside_window', 'too_few_frames', 'unobserved'])
def test_impossible_blank_alignment_paths_are_reported_with_finite_gradients(kind):
    request = _blank_request(queries=[0] if kind == 'too_few_frames' else range(5))
    if kind == 'outside_window':
        request.blank_alignment[0].word_times += 100
    values = (
        torch.zeros(len(request.turns[0].query_positions), 5)
        if kind == 'unobserved'
        else torch.full((len(request.turns[0].query_positions), 5), 0.2)
    )
    values.requires_grad_()
    loss, metrics = attention_readout_loss((values,), request)
    assert torch.isfinite(loss) and metrics['invalid_paths'] == 1
    assert metrics['monotonic_loss'] == 0
    loss.backward()
    assert torch.isfinite(values.grad).all()


def test_blank_alignment_handles_empty_words_empty_observations_and_exact_zero_emissions():
    empty_words = _blank_request(queries=range(4), spans=(), times=())
    values = torch.ones(4, 1, requires_grad=True)
    loss, metrics = attention_readout_loss((values,), empty_words)
    assert loss == 0 and metrics['blank_recall'] == 1 and metrics['invalid_paths'] == 0
    loss.backward()
    assert torch.isfinite(values.grad).all()
    empty_rows = _blank_request(queries=[])
    empty = torch.zeros(0, 5, requires_grad=True)
    loss, metrics = attention_readout_loss((empty,), empty_rows)
    assert loss == 0 and metrics['valid_frames'] == 0 and metrics['invalid_paths'] == 1
    loss.backward()
    assert empty.grad is not None


def test_disabled_blank_alignment_preserves_original_span_loss_and_gradients_exactly():
    turn = AttentionAlignmentTurn(0, torch.tensor([5, 6]), torch.arange(4), torch.tensor([0, 2]), torch.tensor([2, 4]))
    request = AttentionReadoutRequest([turn])
    first = torch.tensor([[0.2, 0.3, 0.1, 0.1, 0.3], [0.1, 0.1, 0.2, 0.3, 0.3]], requires_grad=True)
    second = first.detach().clone().requires_grad_()
    expected = -(first[0, :2].sum().log() + first[1, 2:4].sum().log()) / 2
    actual, _ = attention_readout_loss((second,), replace(request, blank_alignment=()))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    expected.backward()
    actual.backward()
    torch.testing.assert_close(first.grad, second.grad, rtol=0, atol=0)


@pytest.mark.parametrize(
    'setting,value',
    [
        ('boundary_tolerance_frames', -1),
        ('boundary_tolerance_frames', True),
        ('min_silence_frames', 0),
        ('min_silence_frames', 1.5),
        ('monotonic_loss_weight', float('nan')),
        ('monotonic_loss_weight', -1),
    ],
)
def test_blank_alignment_target_settings_are_validated(setting, value):
    with pytest.raises(ValueError, match='Blank-alignment'):
        _blank_request(**{setting: value})


def _causal_head(chunk=128, **kwargs):
    head = AttentionReadout(2, 2, 8, query_chunk_size=chunk, readout_type='causal_encoder', **kwargs)
    with torch.no_grad():
        head.up.weight.normal_(std=0.3)
    return head


def _encoder_request(rows, keys=(0, 1), observations=None, cache=None, context=None, detach=True):
    turn = AttentionAlignmentTurn(
        0,
        torch.tensor(rows),
        torch.tensor(keys),
        torch.zeros(len(rows), dtype=torch.long),
        observation_positions=None if observations is None else torch.tensor(observations),
    )
    return AttentionReadoutRequest([turn], encoder_cache=cache, text_context=context, detach_inputs=detach)


def _encoder_evidence(positions, keys=(0, 1)):
    values = torch.randn(4, len(positions), len(keys) + 1).softmax(-1)
    visible = torch.cat(
        (torch.tensor(keys)[None] <= torch.tensor(positions)[:, None], torch.ones(len(positions), 1).bool()), dim=1
    )
    values = values * visible
    return values / values.sum(-1, keepdim=True)


def test_boundary_head_is_optional_and_does_not_change_existing_readout_parameters_or_rng():
    torch.manual_seed(221)
    head = _causal_head()
    expected_state = torch.random.get_rng_state()
    torch.manual_seed(221)
    disabled = _causal_head(boundary_head=dict(enabled=False))
    assert torch.equal(torch.random.get_rng_state(), expected_state)
    assert not hasattr(disabled, 'boundary_head')
    assert head.state_dict().keys() == disabled.state_dict().keys()
    for name, value in head.state_dict().items():
        torch.testing.assert_close(disabled.state_dict()[name], value, rtol=0, atol=0)
    torch.manual_seed(221)
    enabled = AttentionReadout(2, 2, 8, readout_type='causal_encoder', boundary_head=dict(enabled=True))
    for name, value in enabled.state_dict().items():
        if not name.startswith('boundary_head.') and name != 'up.weight':
            torch.testing.assert_close(value, head.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize('readout_type', ['pointwise', 'causal_encoder'])
def test_optional_boundary_features_preserve_probabilities_and_have_finite_empty_outputs(readout_type):
    head = AttentionReadout(2, 2, 8, readout_type=readout_type)
    evidence = _encoder_evidence(range(4, 11))
    request = _encoder_request((4, 7, 10), observations=range(4, 11))
    expected = head((evidence,), request)[0]
    probabilities, pooled = head((evidence,), request, return_features=True)
    torch.testing.assert_close(probabilities[0], expected, rtol=0, atol=0)
    assert pooled[0].shape == (3, 8) and torch.isfinite(pooled[0]).all()
    assert head((), return_features=True) == ((), ())
    empty = evidence[:, :0]
    probabilities, pooled = head((empty,), return_features=True)
    assert probabilities[0].shape == (0, 3) and pooled[0].shape == (0, 8)


@pytest.mark.parametrize('chunk', [1, 3, 128])
def test_boundary_features_match_sparse_full_and_streaming_queries_without_future_leakage(chunk):
    torch.manual_seed(222)
    head = _causal_head(chunk=chunk, boundary_head=dict(enabled=True))
    evidence = _encoder_evidence(range(4, 13))
    request = _encoder_request((4, 8, 12), observations=range(4, 13))
    expected, expected_features = head((evidence,), request, return_features=True)
    changed = evidence.clone()
    changed[:, 5:] = _encoder_evidence(range(9, 13))
    probabilities, features = head((changed,), request, return_features=True)
    torch.testing.assert_close(probabilities[0][:2], expected[0][:2], rtol=0, atol=0)
    torch.testing.assert_close(features[0][:2], expected_features[0][:2], rtol=0, atol=0)
    cache, rows, pooled = {}, [], []
    with torch.no_grad():
        for index, position in enumerate(range(4, 13)):
            values, hidden = head(
                (evidence[:, index : index + 1],),
                _encoder_request((position,), cache=cache),
                return_features=True,
            )
            if position in (4, 8, 12):
                rows.append(values[0])
                pooled.append(hidden[0])
        torch.testing.assert_close(torch.cat(rows), expected[0], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(torch.cat(pooled), expected_features[0], rtol=1e-5, atol=1e-6)
        expected_logits = head.boundary_head(expected_features[0])
        actual_logits = head.boundary_head(torch.cat(pooled))
        torch.testing.assert_close(actual_logits, expected_logits, rtol=1e-5, atol=1e-6)


def test_boundary_streaming_features_preserve_future_key_visibility_and_context():
    torch.manual_seed(224)
    head = _causal_head(
        use_context_conditioning=True, context_dim=5, boundary_head=dict(enabled=True, projection_size=5)
    )
    with torch.no_grad():
        head.context_up.weight.normal_(std=0.2)
    context, keys = torch.randn(1, 5), (0, 3, 6)
    evidence = _encoder_evidence(range(9), keys)
    cache = {}
    with torch.no_grad():
        request = head.prepare_request(_encoder_request(range(9), keys, context=context))
        expected, hidden = head((evidence,), request, return_features=True)
        for position in range(9):
            available = tuple(key for key in keys if key <= position)
            columns = list(range(len(available))) + [-1]
            request = head.prepare_request(_encoder_request((position,), available, cache=cache, context=context))
            actual, pooled = head((evidence[:, position : position + 1, columns],), request, return_features=True)
            torch.testing.assert_close(actual[0][0], expected[0][position, columns], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(pooled[0][0], hidden[0][position], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_boundary_bce_trains_readout_and_projection_without_backbone_gradients(dtype):
    torch.manual_seed(223)
    head = _causal_head(boundary_head=dict(enabled=True, projection_size=5)).to(dtype)
    qks = [
        (
            torch.randn(1, 2, 8, 4, dtype=dtype, requires_grad=True),
            torch.randn(1, 2, 8, 4, dtype=dtype, requires_grad=True),
        )
        for _ in range(2)
    ]
    request = _encoder_request((4, 5, 6, 7), observations=range(8))
    request = replace(request, start_labels=(torch.tensor([True, False, False, True]),))
    evidence = torch.cat([collect_attention_readout(q, k, request)[0] for q, k in qks])
    probabilities, features = head((evidence,), request, return_features=True)
    logits = head.boundary_head(features[0].to(dtype))
    loss = head.boundary_head.compute_loss(logits, request.start_labels[0])
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert all(value.grad is None for pair in qks for value in pair)
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in head.parameters())
    assert head.down.weight.grad.abs().sum() > 0
    assert head.encoder[0]['temporal'].weight.grad.abs().sum() > 0
    assert head.boundary_head.projection[1].weight.grad.abs().sum() > 0
    torch.testing.assert_close(probabilities[0].sum(-1), torch.ones(4), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    'labels',
    [[], (torch.ones(2),), (torch.tensor([True]),), (torch.ones(2, 1, dtype=torch.bool),), (True,)],
)
def test_boundary_start_labels_must_match_supervised_queries(labels):
    request = _encoder_request((4, 5))
    with pytest.raises(ValueError, match='START labels'):
        replace(request, start_labels=labels)


@pytest.mark.parametrize(
    'options',
    [
        'enabled',
        dict(enabled=1),
        dict(enabled=True, projection_size=True),
        dict(enabled=True, pos_weight=0),
        dict(enabled=True, loss_weight=float('nan')),
        dict(enabled=True, extra=True),
    ],
)
def test_boundary_projection_configuration_is_validated(options):
    with pytest.raises(ValueError, match='boundary_head'):
        _causal_head(boundary_head=options)


def test_pointwise_default_keeps_the_original_parameters_and_outputs():
    head = AttentionReadout(2, 2, 8)
    explicit = AttentionReadout(2, 2, 8, readout_type='pointwise')
    explicit.load_state_dict(head.state_dict(), strict=True)
    values = _encoder_evidence(range(4, 10))
    torch.testing.assert_close(head((values,))[0], explicit((values,))[0], rtol=0, atol=0)
    assert not any(key.startswith('encoder.') for key in head.state_dict())


@pytest.mark.parametrize('options', [dict(readout_type='future'), dict(encoder_layers=0), dict(encoder_kernel_size=0)])
def test_causal_encoder_configuration_is_validated(options):
    with pytest.raises(ValueError):
        AttentionReadout(2, 2, 8, **options)


def test_causal_encoder_uses_history_without_future_frames_or_teacher_targets():
    torch.manual_seed(101)
    head = _causal_head()
    evidence = _encoder_evidence(range(4, 13))
    request = _encoder_request(range(4, 13))
    expected = head((evidence,), request)[0]
    changed = evidence.clone()
    changed[:, 5:] = _encoder_evidence(range(9, 13))
    observed = head((changed,), request)[0]
    torch.testing.assert_close(observed[:5], expected[:5], rtol=0, atol=0)
    assert not torch.allclose(observed[5:], expected[5:])
    changed = evidence.clone()
    changed[:, 0] = changed[:, 0].flip(-1)
    observed = head((changed,), request)[0]
    assert not torch.allclose(observed[1:3], expected[1:3])
    torch.testing.assert_close(observed[head.encoder_receptive_field + 1 :], expected[5:], rtol=0, atol=0)
    request.turns[0].token_indices.fill_(1)
    torch.testing.assert_close(head((evidence,), request)[0], expected, rtol=0, atol=0)


@pytest.mark.parametrize('chunk', [1, 3, 128])
def test_causal_encoder_keeps_dense_unsupervised_history_and_chunk_gradients(chunk):
    torch.manual_seed(102)
    reference = _causal_head()
    head = _causal_head(chunk)
    head.load_state_dict(reference.state_dict())
    evidence = _encoder_evidence(range(4, 16)).requires_grad_()
    copy = evidence.detach().clone().requires_grad_()
    full_request = _encoder_request(range(4, 16))
    sparse_request = _encoder_request((7, 15), observations=range(4, 16))
    expected = reference((evidence,), full_request)[0][[3, 11]]
    actual = head((copy,), sparse_request)[0]
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    expected[:, 0].sum().backward()
    actual[:, 0].sum().backward()
    torch.testing.assert_close(copy.grad, evidence.grad, rtol=1e-4, atol=1e-6)
    assert copy.grad[:, 2].abs().sum() > 0
    for (_, first), (_, second) in zip(reference.named_parameters(), head.named_parameters()):
        if first.grad is not None:
            torch.testing.assert_close(second.grad, first.grad, rtol=1e-4, atol=1e-6)


def test_causal_encoder_preserves_absolute_gaps_and_bounds_streaming_history():
    torch.manual_seed(103)
    head = _causal_head(chunk=2)
    full = _encoder_evidence(range(10, 17))
    full[:, 2:5] = 0
    rows = (10, 11, 15, 16)
    indices = [0, 1, 5, 6]
    expected = head((full,), _encoder_request(range(10, 17)))[0][indices]
    actual = head((full[:, indices],), _encoder_request(rows))[0]
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    cache = {}
    with torch.no_grad():
        observed = torch.cat(
            [
                head((full[:, index : index + 1],), _encoder_request((row,), cache=cache))[0]
                for row, index in zip(rows, indices)
            ]
        )
        torch.testing.assert_close(observed, expected, rtol=1e-5, atol=1e-6)
        late = _encoder_evidence((10**9,))
        actual = head((late,), _encoder_request((10**9,), cache=cache))[0]
        expected = head((late,), _encoder_request((10**9,)))[0]
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert next(iter(cache.values()))['values'].size(1) <= head.encoder_receptive_field


def test_causal_streaming_matches_full_with_new_text_keys_context_and_blank_history():
    torch.manual_seed(104)
    head = _causal_head(use_context_conditioning=True, context_dim=5)
    with torch.no_grad():
        head.context_up.weight.normal_(std=0.2)
    context = torch.randn(1, 5)
    keys = (0, 3, 6)
    evidence = _encoder_evidence(range(9), keys)
    cache = {}
    with torch.no_grad():
        request = head.prepare_request(_encoder_request(range(9), keys, context=context))
        expected = head((evidence,), request)[0]
        for position in range(9):
            available = tuple(key for key in keys if key <= position)
            columns = list(range(len(available))) + [-1]
            request = head.prepare_request(_encoder_request((position,), available, cache=cache, context=context))
            actual = head((evidence[:, position : position + 1, columns],), request)[0]
            torch.testing.assert_close(actual[0], expected[position, columns], rtol=1e-5, atol=1e-6)
            assert expected[position, len(available) : -1].sum() == 0


def test_causal_encoder_can_recover_native_zero_text_mass_but_cannot_see_future_keys():
    head = _causal_head()
    evidence = torch.zeros(4, 3, 4)
    evidence[..., -1] = 1
    request = _encoder_request((2, 3, 4), keys=(0, 3, 5))
    values = head((evidence,), request)[0]
    assert torch.all(values[:, 0] > 0)
    assert values[0, 1] == 0 and values[1, 1] > 0
    assert torch.all(values[:, 2] == 0)
    torch.testing.assert_close(values.sum(-1), torch.ones(3))


@pytest.mark.parametrize('detach', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('word_mask', [False, True])
def test_causal_encoder_and_context_train_while_respecting_backbone_detachment(detach, dtype, word_mask):
    torch.manual_seed(105)
    head = _causal_head(use_context_conditioning=True, context_dim=5).to(dtype)
    context = torch.randn(1, 5, dtype=dtype, requires_grad=True)
    request = _encoder_request((5, 7), observations=range(8), context=context, detach=detach)
    if word_mask:
        request = replace(
            request,
            word_mask_widths=(torch.tensor([0.5, 1.0]),),
            word_mask_spans=(torch.tensor([[0, 1], [0, 2]]),),
        )
    request = head.prepare_request(request)
    qks = [
        (
            torch.randn(1, 2, 8, 4, dtype=dtype, requires_grad=True),
            torch.randn(1, 2, 8, 4, dtype=dtype, requires_grad=True),
        )
        for _ in range(2)
    ]
    features = torch.cat([collect_attention_readout(q, k, request)[0] for q, k in qks])
    loss, _ = attention_readout_loss(head((features,), request), request)
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in head.parameters())
    assert (context.grad is None) is detach
    assert all((tensor.grad is None) is detach for pair in qks for tensor in pair)


def test_causal_encoder_streaming_cache_is_inference_only_and_resets_between_responses():
    head = _causal_head()
    session = StreamingTimestampSession(1, 0.08, 1)
    session.register_text(0, 0, 10)
    request = session.make_readout_request(0)
    evidence = torch.full((4, 1, 2), 0.5)
    with pytest.raises(ValueError, match='without gradients'):
        head((evidence,), request)
    with torch.no_grad():
        head((evidence,), request)
    assert session._encoder_cache
    session.reset_turn(0)
    assert not session._encoder_cache


def _composed_head(layers=2, chunk=128):
    head = AttentionReadout(
        layers, 2, 8, query_chunk_size=chunk, use_attention_composition=True, composition_num_routes=1
    )
    with torch.no_grad():
        head.composition_head_logits[:, 0] = torch.tensor([30.0, -30.0])
        head.composition_head_logits[:, 1] = torch.tensor([-30.0, 30.0])
        head.mixture_logits.fill_(-30)
        head.mixture_logits[-1] = 30
    return head


def _routing_qk(routes, length=6):
    key = torch.eye(length)[None, None].expand(1, 2, -1, -1).clone() * (80 * length**0.5)
    query = torch.zeros_like(key)
    for head in range(2):
        for row in range(length):
            query[0, head, row, routes.get((head, row), row)] = 1
    return query, key


def _composition_request(head, rows, phones, keys=(0, 1), cache=None, detach=True, context=None):
    turn = AttentionAlignmentTurn(
        0,
        torch.tensor(rows),
        torch.tensor(keys),
        torch.zeros(len(rows), dtype=torch.long),
        intermediate_positions=torch.tensor(phones, dtype=torch.long),
    )
    return head.prepare_request(
        AttentionReadoutRequest(
            [turn],
            detach_inputs=detach,
            query_chunk_size=head.query_chunk_size,
            composition_cache=cache,
            text_context=context,
        )
    )


def _collect_composed(qks, request, positions=None):
    layers = [
        collect_attention_readout(q, k, request, layer_index=index, cache_position=positions)[0]
        for index, (q, k) in enumerate(qks)
    ]
    return (tuple(layers),)


@pytest.mark.parametrize('chunk', [1, 128])
def test_composition_recovers_alignment_with_no_direct_speech_to_text_attention(chunk):
    head = _composed_head(chunk=chunk)
    qks = [_routing_qk({(0, 2): 0, (0, 3): 1}), _routing_qk({(1, 4): 2, (1, 5): 3})]
    request = _composition_request(head, (4, 5), (2, 3))
    features = _collect_composed(qks, request)
    assert all(packet.direct[..., :-1].max() < 1e-20 for packet in features[0])
    values = head(features, request)[0]
    torch.testing.assert_close(values[:, :-1], torch.eye(2), atol=1e-6, rtol=0)
    assert values[:, -1].max() < 1e-6


def test_composition_recovers_three_hops_and_keeps_unexplained_mass_as_blank():
    head = _composed_head(layers=3)
    with torch.no_grad():
        head.composition_path_logits.fill_(30)
    qks = [
        _routing_qk({(0, 2): 0, (0, 3): 1}, 8),
        _routing_qk({(1, 4): 2, (1, 5): 3}, 8),
        _routing_qk({(1, 6): 4, (1, 7): 5}, 8),
    ]
    request = _composition_request(head, (6, 7), (2, 3, 4, 5))
    features = _collect_composed(qks, request)
    channels = head._compose_turn(features[0], request, 0)
    assert channels[:-1, :, :-1].max() < 1e-20
    torch.testing.assert_close(channels[-1, :, :-1], 0.5 * torch.eye(2), atol=1e-6, rtol=0)
    torch.testing.assert_close(channels[-1, :, -1], torch.full((2,), 0.5), atol=1e-6, rtol=0)
    with torch.no_grad():
        head.composition_layer_logits[0] = torch.tensor([-30.0, 30.0])
    request = head.prepare_request(request)
    selected = head._compose_turn(features[0], request, 0)
    torch.testing.assert_close(selected[-1, :, :-1], torch.eye(2), atol=1e-6, rtol=0)
    assert selected[-1, :, -1].max() < 1e-6


def test_composed_streaming_matches_full_sequence_and_resets_its_intermediate_cache():
    head = _composed_head()
    qks = [_routing_qk({(0, 2): 0, (0, 3): 1}), _routing_qk({(1, 4): 2, (1, 5): 3})]
    full_request = _composition_request(head, (4, 5), (2, 3))
    session = StreamingTimestampSession(1, 0.08, 1)
    with torch.no_grad():
        expected = head(_collect_composed(qks, full_request), full_request)[0]
        observed = []
        for position in range(6):
            if position < 2:
                session.register_text(0, position, 10 + position)
            if position in (2, 3):
                session.register_phoneme(0, position)
            request = head.prepare_request(session.make_readout_request(position))
            step = [(q[:, :, position : position + 1], k[:, :, : position + 1]) for q, k in qks]
            values = head(_collect_composed(step, request, torch.tensor([position])), request)[0]
            if position >= 4:
                observed.append(values)
        torch.testing.assert_close(torch.cat(observed), expected, atol=1e-6, rtol=0)
    assert session._composition_cache
    session.reset_turn(0)
    assert not session._composition_cache
    request = session.make_readout_request(6)
    assert request is None


def test_streaming_composition_does_not_assign_future_text_to_a_cached_phoneme_row():
    head = _composed_head()
    qks = [_routing_qk({(0, 1): 0}), _routing_qk({(1, 4): 1})]
    session = StreamingTimestampSession(1, 0.08, 1)
    with torch.no_grad():
        for position in range(5):
            if position in (0, 3):
                session.register_text(0, position, 10 + position)
            if position == 1:
                session.register_phoneme(0, position)
            request = head.prepare_request(session.make_readout_request(position))
            step = [(q[:, :, position : position + 1], k[:, :, : position + 1]) for q, k in qks]
            values = head(_collect_composed(step, request, torch.tensor([position])), request)[0]
    assert values[0, 0] > 0.99 and values[0, 1] < 1e-20


@pytest.mark.parametrize('detach', [False, True])
def test_composed_maps_train_head_mixtures_while_respecting_detachment(detach):
    torch.manual_seed(83)
    head = AttentionReadout(3, 2, 8, use_attention_composition=True)
    qks = [
        (torch.randn(1, 2, 6, 4, requires_grad=True), torch.randn(1, 2, 6, 4, requires_grad=True)) for _ in range(3)
    ]
    request = _composition_request(head, (4, 5), (2, 3), detach=detach)
    loss, _ = attention_readout_loss(head(_collect_composed(qks, request), request), request)
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in head.parameters())
    for q, k in qks:
        assert (q.grad is None) is detach and (k.grad is None) is detach


def test_composition_collects_native_maps_even_when_qk_adapters_are_enabled():
    torch.manual_seed(84)
    head = AttentionReadout(
        2, 2, 8, use_attention_composition=True, qk_adapters=True, head_dim=4, query_hidden_size=4, key_hidden_size=4
    )
    q, k = torch.randn(1, 2, 6, 4), torch.randn(1, 2, 6, 4)
    request = _composition_request(head, (4, 5), (2, 3))
    before = collect_attention_readout(q, k, request, layer_index=0)[0]
    with torch.no_grad():
        head.qk_adapters[0].query_up.normal_(std=3)
        head.qk_adapters[0].key_up.normal_(std=3)
    after = collect_attention_readout(q, k, request, layer_index=0)[0]
    assert not torch.allclose(before.direct, after.direct)
    torch.testing.assert_close(
        head._composition_routes(before, None, None)[0], head._composition_routes(after, None, None)[0], rtol=0, atol=0
    )


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('detach', [False, True])
def test_context_prefix_routes_composition_without_a_language_registry(dtype, detach):
    torch.manual_seed(85)
    head = AttentionReadout(
        3, 2, 8, use_attention_composition=True, use_context_conditioning=True, context_dim=5, context_hidden_size=4
    ).to(dtype)
    with torch.no_grad():
        head.context_up.weight.normal_(std=0.2)
    context = torch.randn(1, 5, dtype=dtype, requires_grad=True)
    qks = [
        (
            torch.randn(1, 2, 6, 4, dtype=dtype, requires_grad=True),
            torch.randn(1, 2, 6, 4, dtype=dtype, requires_grad=True),
        )
        for _ in range(3)
    ]
    request = _composition_request(head, (4, 5), (2, 3), detach=detach, context=context)
    other = _composition_request(head, (4, 5), (2, 3), detach=detach, context=-context)
    assert head.languages == () and not head.language_to_id
    assert not torch.allclose(request.composition_head_weights[0], other.composition_head_weights[0])
    assert not torch.allclose(request.composition_layer_weights[0][0], other.composition_layer_weights[0][0])
    probabilities = head(_collect_composed(qks, request), request)
    loss, _ = attention_readout_loss(probabilities, request)
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in head.parameters())
    assert (context.grad is None) is detach
    for query, key in qks:
        assert (query.grad is None) is detach and (key.grad is None) is detach


def test_context_conditioning_starts_neutral_and_requires_the_actual_prefix_embedding():
    torch.manual_seed(86)
    baseline = AttentionReadout(2, 2, 8, use_attention_composition=True)
    conditioned = AttentionReadout(
        2, 2, 8, use_attention_composition=True, use_context_conditioning=True, context_dim=5
    )
    conditioned.load_state_dict(baseline.state_dict(), strict=False)
    qks = [(torch.randn(1, 2, 6, 4), torch.randn(1, 2, 6, 4)) for _ in range(2)]
    base_request = _composition_request(baseline, (4, 5), (2, 3))
    request = _composition_request(conditioned, (4, 5), (2, 3), context=torch.randn(1, 5))
    torch.testing.assert_close(
        conditioned(_collect_composed(qks, request), request)[0],
        baseline(_collect_composed(qks, base_request), base_request)[0],
        rtol=0,
        atol=0,
    )
    with pytest.raises(ValueError, match='context text embeddings'):
        _composition_request(conditioned, (4, 5), (2, 3))


@pytest.mark.parametrize('window,expected', [(None, [7 / 60, 7 / 60, 23 / 30]), (3, [1 / 9, 2 / 9, 2 / 3])])
def test_composition_preserves_full_key_mass_and_sliding_visibility(window, expected):
    head = _composed_head()
    query = torch.zeros(1, 2, 5, 4)
    request = _composition_request(head, (4,), (2, 3))
    packets = [
        collect_attention_readout(query, query, request, layer_index=index, sliding_window=window)[0]
        for index in range(2)
    ]
    values = head((tuple(packets),), request)[0]
    torch.testing.assert_close(values, torch.tensor([expected]), atol=1e-6, rtol=0)


def test_composed_paths_cannot_retrieve_future_keys_through_a_future_phoneme():
    torch.manual_seed(87)
    head = _composed_head()
    qks = [(torch.randn(1, 2, 6, 4), torch.randn(1, 2, 6, 4)) for _ in range(2)]
    request = _composition_request(head, (4,), (2, 3, 5), keys=(0, 1, 5))
    before = head(_collect_composed(qks, request), request)[0]
    for query, key in qks:
        query[:, :, 5] = 100 * torch.randn_like(query[:, :, 5])
        key[:, :, 5] = 100 * torch.randn_like(key[:, :, 5])
    after = head(_collect_composed(qks, request), request)[0]
    torch.testing.assert_close(after, before, atol=0, rtol=0)
    assert after[0, 2] == 0


def test_independent_composition_routes_recover_simultaneous_head_pairs_lost_by_a_single_mixture():
    qks = [
        _routing_qk({(0, 2): 0, (1, 2): 1}),
        _routing_qk({(0, 4): 2, (0, 5): 3, (1, 4): 3, (1, 5): 2}),
    ]
    single = AttentionReadout(2, 2, 8, use_attention_composition=True, composition_num_routes=1)
    bank = AttentionReadout(2, 2, 8, use_attention_composition=True, composition_num_routes=2)
    with torch.no_grad():
        single.composition_head_logits.zero_()
        bank.composition_head_logits.fill_(-30)
        for route in range(2):
            bank.composition_head_logits[0, 0, route, route] = 30
            bank.composition_head_logits[1, 1, route, route] = 30
        for head in (single, bank):
            head.mixture_logits.fill_(-30)
            head.mixture_logits[-head.composition_num_routes :] = 0
            head.blank_bias.fill_(-20)
    one_request = _composition_request(single, (4, 5), (2, 3))
    bank_request = _composition_request(bank, (4, 5), (2, 3))
    one_features = _collect_composed(qks, one_request)
    bank_features = _collect_composed(qks, bank_request)
    one = single(one_features, one_request)[0]
    many = bank(bank_features, bank_request)[0]
    torch.testing.assert_close(one[0], one[1], atol=0, rtol=0)
    torch.testing.assert_close(one[:, :-1], torch.full((2, 2), 0.5), atol=1e-6, rtol=0)
    assert many.argmax(-1).tolist() == [0, 1]
    assert many[torch.arange(2), torch.arange(2)].min() > 0.99
    routes = bank._compose_turn(bank_features[0], bank_request, 0)[-2:]
    torch.testing.assert_close(routes[0, :, :-1], torch.tensor([[1.0, 0.0], [0.0, 0.0]]), atol=1e-6, rtol=0)
    torch.testing.assert_close(routes[1, :, :-1], torch.tensor([[0.0, 0.0], [0.0, 1.0]]), atol=1e-6, rtol=0)


@pytest.mark.parametrize('routes', [0, -1, True, 1.5])
def test_composition_route_count_requires_a_positive_integer(routes):
    with pytest.raises(ValueError, match='composition_num_routes'):
        AttentionReadout(2, 2, 8, use_attention_composition=True, composition_num_routes=routes)


def test_multiple_routes_start_with_distinct_head_mixtures_and_disabled_layout_is_unchanged():
    torch.manual_seed(88)
    head = AttentionReadout(3, 2, 8, use_attention_composition=True)
    assert head.composition_num_routes == 4
    assert not torch.equal(head.composition_head_logits[:, :, 0], head.composition_head_logits[:, :, 1])
    first = AttentionReadout(3, 2, 8, composition_num_routes=1)
    second = AttentionReadout(3, 2, 8, composition_num_routes=4)
    second.load_state_dict(first.state_dict(), strict=True)
    assert first.state_dict().keys() == second.state_dict().keys()


def _request(rows=(1, 3), keys=(0, 2), starts=(0, 1), ends=(1, 2), detach=True, chunk=128, language=None):
    turn = AttentionAlignmentTurn(
        0, torch.tensor(rows), torch.tensor(keys), torch.tensor(starts), torch.tensor(ends), language=language
    )
    return AttentionReadoutRequest([turn], detach_inputs=detach, query_chunk_size=chunk)


def test_collector_keeps_all_physical_keys_in_the_denominator_and_blank_last():
    q = torch.zeros(1, 2, 4, 3)
    result = collect_attention_readout(q, q, _request())[0]
    expected = torch.tensor([[0.5, 0.0, 0.5], [0.25, 0.25, 0.5]])
    torch.testing.assert_close(result, expected[None].expand(2, -1, -1))


@pytest.mark.parametrize('chunk', [1, 2, 128])
def test_cached_queries_use_physical_positions_and_match_full_key_reference(chunk):
    torch.manual_seed(1)
    q, k = torch.randn(1, 3, 2, 4), torch.randn(1, 3, 10, 4)
    request = _request((8, 9), (0, 8, 9), (0, 1), (1, 2), chunk=chunk)
    observed = collect_attention_readout(q, k, request, cache_position=torch.tensor([8, 9]))[0]
    scores = q[0] @ k[0].transpose(-1, -2) / 2
    scores[:, 0, 9] = -torch.inf
    probabilities = scores.softmax(-1)
    native = probabilities[:, :, [0, 8, 9]]
    expected = torch.cat((native, 1 - native.sum(-1, keepdim=True)), -1)
    torch.testing.assert_close(observed, expected)


def test_future_keys_and_unrequested_queries_cannot_change_earlier_readout():
    torch.manual_seed(2)
    q, k = torch.randn(1, 2, 6, 4), torch.randn(1, 2, 6, 4)
    request = _request((1, 3), (0, 2, 5))
    before = collect_attention_readout(q, k, request)[0]
    q[:, :, 4:] = 1000
    k[:, :, 4:] = -1000
    after = collect_attention_readout(q, k, request)[0]
    torch.testing.assert_close(before, after, atol=0, rtol=0)
    assert after[:, :, 2].eq(0).all()
    head = AttentionReadout(1, 2, 8)
    with torch.no_grad():
        head.blank_bias.fill_(100)
        head.up.weight.normal_()
    fused = head((after,))[0]
    assert fused[:, 2].eq(0).all()


def test_padding_head_specific_masks_and_all_masked_rows_remain_finite():
    q = torch.zeros(1, 2, 4, 3, requires_grad=True)
    mask = torch.ones(1, 2, 4, 4, dtype=torch.bool)
    mask[:, 0, 1] = False
    mask[:, :, 3] = False
    evidence = collect_attention_readout(q, q, _request(detach=False), mask)[0]
    assert evidence[0, 0].eq(0).all() and evidence[:, 1].eq(0).all()
    head = AttentionReadout(1, 2, 8)
    probabilities = head((evidence,))
    assert probabilities[0][1].eq(0).all() and torch.isfinite(probabilities[0]).all()
    loss, metrics = attention_readout_loss(probabilities, _request())
    loss.backward()
    assert metrics['valid_frames'] == 1 and torch.isfinite(q.grad).all()
    padding = torch.tensor([[True, False, True, True]])
    padded = collect_attention_readout(q, q, _request(), padding)[0]
    assert padded[:, 0].eq(0).all()


def test_sliding_window_excludes_old_context_while_preserving_blank_mass():
    q, k = torch.zeros(1, 1, 1, 2), torch.zeros(1, 1, 6, 2)
    request = _request((5,), (0, 4), (1,), (2,))
    evidence = collect_attention_readout(q, k, request, cache_position=torch.tensor([5]), sliding_window=2)[0]
    torch.testing.assert_close(evidence[0, 0], torch.tensor([0.0, 0.5, 0.5]))


@pytest.mark.parametrize('detach', [True, False])
def test_detachment_isolates_backbone_features_but_trains_new_readout(detach):
    torch.manual_seed(3)
    q = [torch.randn(1, 2, 4, 3, requires_grad=True) for _ in range(2)]
    k = [torch.randn(1, 2, 4, 3, requires_grad=True) for _ in range(2)]
    request = _request(detach=detach, chunk=1)
    channels = torch.cat([collect_attention_readout(a, b, request)[0] for a, b in zip(q, k)])
    head = AttentionReadout(2, 2, 8)
    loss, metrics = attention_readout_loss(head((channels,)), request)
    loss.backward()
    assert metrics['valid_frames'] == 2 and head.up.weight.grad.abs().sum() > 0
    assert head.mixture_logits.grad.abs().sum() > 0
    for value in (*q, *k):
        assert (value.grad is None) is detach
        if not detach:
            assert torch.isfinite(value.grad).all() and value.grad.abs().sum() > 0


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_readout_initializes_to_arithmetic_mixture_and_has_finite_precision_gradients(dtype):
    torch.manual_seed(4)
    evidence = torch.rand(4, 3, 5).softmax(-1).to(dtype).requires_grad_()
    head = AttentionReadout(2, 2, 8).to(dtype)
    output = head((evidence,))[0]
    torch.testing.assert_close(
        output, evidence.float().mean(0) / evidence.float().mean(0).sum(-1, keepdim=True), atol=1e-6, rtol=1e-6
    )
    assert output.dtype == torch.float32
    (-output[:, 0].log().mean()).backward()
    assert torch.isfinite(evidence.grad).all() and torch.isfinite(head.up.weight.grad).all()


def test_fuser_query_chunks_preserve_values_and_all_parameter_gradients():
    torch.manual_seed(9)
    full = AttentionReadout(2, 2, 8, query_chunk_size=128)
    with torch.no_grad():
        full.up.weight.normal_(std=0.02)
    chunked = deepcopy(full)
    chunked.query_chunk_size = 2
    first = torch.rand(4, 7, 5).softmax(-1).requires_grad_()
    second = first.detach().clone().requires_grad_()
    expected = full((first,))[0]
    with patch.object(chunked, '_fuse_chunk', wraps=chunked._fuse_chunk) as fuse:
        observed = chunked((second,))[0]
        (-observed[:, 0].log().mean()).backward()
    (-expected[:, 0].log().mean()).backward()
    assert len(fuse.call_args_list) >= 4 and all(call.args[0].size(1) <= 2 for call in fuse.call_args_list)
    torch.testing.assert_close(observed, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(second.grad, first.grad, atol=1e-6, rtol=1e-5)
    for actual, reference in zip(chunked.parameters(), full.parameters()):
        assert actual.grad is not None and torch.isfinite(actual.grad).all()
        torch.testing.assert_close(actual.grad, reference.grad, atol=1e-6, rtol=1e-5)


def test_complementary_heads_can_support_different_words_without_agreement():
    evidence = torch.tensor([[[0.9, 0.0, 0.1], [0.0, 0.1, 0.9]], [[0.1, 0.0, 0.9], [0.0, 0.9, 0.1]]])
    head = AttentionReadout(1, 2, 8)
    with torch.no_grad():
        head.blank_bias.fill_(-1)
    result = head((evidence,))[0]
    assert result.argmax(-1).tolist() == [0, 1]
    assert result[0, 1] == result[1, 0] == 0


def test_zero_target_mass_is_penalized_and_unseen_targets_are_excluded():
    values = torch.tensor([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5]], requires_grad=True)
    loss, metrics = attention_readout_loss((values,), _request())
    assert metrics['valid_frames'] == 2 and loss > 80
    loss.backward()
    assert torch.isfinite(values.grad).all()
    future = _request((1,), (0, 2), (1,), (2,))
    loss, metrics = attention_readout_loss((values[:1],), future)
    assert metrics['valid_frames'] == 0 and loss == 0


def test_disabled_word_mask_keeps_hard_span_loss_and_gradients_exact():
    torch.manual_seed(106)
    values = torch.randn(2, 3).softmax(-1).requires_grad_()
    reference = values.detach().clone().requires_grad_()
    loss, _ = attention_readout_loss((values,), replace(_request(), word_mask_widths=()))
    mass = (reference[:, :-1] * torch.eye(2, dtype=torch.bool)).sum(-1)
    expected = (reference.sum() * 0.0 - mass.log().sum()) / 2
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    loss.backward()
    expected.backward()
    torch.testing.assert_close(values.grad, reference.grad, rtol=0, atol=0)


@pytest.mark.parametrize('starts,ends,width', [((1, 1), (3, 3), 0.5), ((0, 0), (4, 4), 1.0)])
def test_readout_word_mask_matches_legacy_zero_prior_loss_and_qk_gradients(starts, ends, width):
    torch.manual_seed(107)
    q = torch.randn(1, 1, 2, 4, requires_grad=True)
    k = torch.randn(1, 1, 8, 4, requires_grad=True)
    reference_q, reference_k = q.detach().clone().requires_grad_(), k.detach().clone().requires_grad_()
    request = replace(
        _request((5, 7), (0, 2, 4, 6), starts, ends, detach=False),
        word_mask_widths=(torch.full((2,), width),),
        word_mask_spans=(torch.tensor(list(zip(starts, ends))),),
    )
    turn = request.turns[0]
    evidence = collect_attention_readout(q, k, request, cache_position=turn.query_positions)[0][0]
    actual, _ = attention_readout_loss((evidence,), request)
    total, _, count = _alignment_chunk(
        reference_q[0],
        reference_k[0],
        reference_k[0],
        turn.query_positions,
        turn.key_positions,
        turn.token_indices,
        torch.ones(1, 2, 8, dtype=torch.bool),
        prior_strength=0.0,
        band_width=1.0,
        dropout_p=0.0,
        look_back_tokens=0,
        look_ahead_tokens=0,
        token_ends=turn.token_end_indices,
        token_band_width=width,
    )
    expected = total / count
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    actual.backward()
    expected.backward()
    torch.testing.assert_close(q.grad, reference_q.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(k.grad, reference_k.grad, atol=1e-6, rtol=1e-5)


def test_mixed_word_mask_widths_use_unnormalized_bands_without_changing_readout_probabilities():
    request = _request((5, 6, 7), tuple(range(5)), (1, 1, 2), (3, 3, 4))
    widths = torch.tensor([0.5, 1.0, 0.5], requires_grad=True)
    masked = replace(
        request,
        word_mask_widths=(widths,),
        word_mask_spans=(torch.tensor([[1, 3], [0, 4], [2, 4]]),),
    )
    evidence = torch.full((1, 3, 6), 1 / 6)
    head = AttentionReadout(1, 1, 8)
    probabilities = head((evidence,), request)
    observed = head((evidence,), masked)
    torch.testing.assert_close(observed[0], probabilities[0], rtol=0, atol=0)
    loss, metrics = attention_readout_loss(observed, masked)
    distances = torch.tensor([[1.0, 0, 0, 1, 2], [0, 0, 0, 0, 1], [2, 1, 0, 0, 1]])
    weights = torch.exp(-0.5 * (distances / widths.detach()[:, None]).square())
    expected = -((probabilities[0][:, :-1] * weights).sum(-1)).log().mean()
    torch.testing.assert_close(loss, expected)
    strict_loss, strict_metrics = attention_readout_loss(probabilities, request)
    assert loss < strict_loss
    for key in metrics:
        torch.testing.assert_close(metrics[key], strict_metrics[key], rtol=0, atol=0)
    loss.backward()
    assert widths.grad is None
    assert head.up.weight.grad is not None


def test_word_mask_keeps_blank_penalized_and_skips_future_or_empty_rows_with_finite_gradients():
    values = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.2, 0.0, 0.8]], requires_grad=True)
    request = replace(
        _request((1, 3, 5), (0, 6), (0, 0, 1), (1, 1, 2)),
        word_mask_widths=(torch.tensor([0.5, 1.0, 0.5]),),
        word_mask_spans=(torch.tensor([[0, 1], [0, 1], [0, 2]]),),
    )
    loss, metrics = attention_readout_loss((values,), request)
    assert metrics['valid_frames'] == 1 and loss > 80
    loss.backward()
    assert torch.isfinite(values.grad).all() and values.grad[1:].eq(0).all()
    skipped = replace(
        _request((3, 5), (0, 6), (0, 1), (1, 2)),
        word_mask_widths=(torch.tensor([1.0, 0.5]),),
        word_mask_spans=(torch.tensor([[0, 1], [0, 2]]),),
    )
    loss, metrics = attention_readout_loss((values[1:],), skipped)
    assert metrics['valid_frames'] == 0 and loss == 0 and torch.isfinite(loss)


@pytest.mark.parametrize(
    'widths',
    [
        None,
        [torch.ones(2)],
        (torch.ones(2), torch.ones(2)),
        (1.0,),
        (torch.ones(1),),
        (torch.ones(2, 1),),
        (torch.tensor([True, True]),),
        (torch.ones(2, dtype=torch.complex64),),
        (torch.tensor([1.0, 0.0]),),
        (torch.tensor([1.0, -1.0]),),
        (torch.tensor([1.0, float('nan')]),),
        (torch.tensor([1.0, float('inf')]),),
    ],
)
def test_word_mask_widths_require_one_finite_positive_value_per_supervised_row(widths):
    with pytest.raises(ValueError, match='[Ww]ord.mask'):
        replace(_request(), word_mask_widths=widths, word_mask_spans=(torch.tensor([[0, 1], [1, 2]]),))


@pytest.mark.parametrize(
    'spans',
    [
        (),
        [torch.tensor([[0, 1], [1, 2]])],
        (torch.tensor([[0, 1]]),),
        (torch.tensor([[0.0, 1.0], [1.0, 2.0]]),),
        (torch.tensor([[-1, 1], [1, 2]]),),
        (torch.tensor([[1, 1], [1, 2]]),),
        (torch.tensor([[0, 1], [1, 3]]),),
    ],
)
def test_word_mask_spans_require_paired_valid_native_text_ranges(spans):
    with pytest.raises(ValueError, match='Word.mask'):
        replace(_request(), word_mask_widths=(torch.ones(2),), word_mask_spans=spans)


def test_streaming_session_reuses_existing_frame_events_and_preserves_readout_source():
    session = StreamingTimestampSession(2, 0.08, 1, dict(enabled=True, confirmation_frames=1))
    assert session.make_readout_request(5) is None
    session.register_text(0, 3, 7, 'first')
    session.register_text(1, 4, 8, 'second')
    request = session.make_readout_request(5)
    session.observe_readout(request, (torch.tensor([[0.9, 0.1]]), torch.tensor([[0.8, 0.2]])))
    session.observe_audio([True, True], frame_start=20)
    frames = session.drain_frames()
    assert len(frames) == 2 and [frame['text_key_position'] for frame in frames] == [3, 4]
    trace = session.snapshots(finalize=True)[0]
    assert trace['source'] == 'attention_readout' and trace['attention_layer'] == trace['attention_head'] == 'all'
    exported = build_token_timestamps(trace, expected_input_token_ids=[7])
    assert exported['source'] == exported['timestamps'][0]['source'] == 'attention_readout'
    assert exported['confidence_kind'] == 'mean_attention_readout_probability'
    assert exported['frame_confidence_kind'] == 'instantaneous_attention_readout_probability'
    assert exported['confidence_is_calibrated'] is False


@pytest.mark.parametrize('kwargs', [dict(detach_inputs=1), dict(query_chunk_size=0)])
def test_request_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        AttentionReadoutRequest([], **kwargs)


def test_collector_rejects_unavailable_physical_query_positions():
    with pytest.raises(ValueError, match='unavailable'):
        collect_attention_readout(
            torch.zeros(1, 1, 1, 2),
            torch.zeros(1, 1, 6, 2),
            _request((3,), (0,), (0,), (1,)),
            cache_position=torch.tensor([5]),
        )


def test_qk_adapters_are_opt_in_and_preserve_existing_readout_checkpoint_keys():
    original = AttentionReadout(3, 12)
    assert set(original.state_dict()) == {
        'mixture_logits',
        'down.weight',
        'up.weight',
        'log_temperature',
        'blank_bias',
    }
    assert sum(parameter.numel() for parameter in original.parameters()) == 5366
    request = _request()
    assert original.prepare_request(request) is request
    adapted = AttentionReadout(3, 12, qk_adapters=True, head_dim=128)
    assert sum(parameter.numel() for parameter in adapted.parameters()) == 1479926
    bound = adapted.prepare_request(request)
    assert bound is not request and bound.turns is request.turns and request.qk_adapters == ()
    assert bound.qk_adapters == tuple(adapted.qk_adapters)
    restored = AttentionReadout(3, 12)
    restored.load_state_dict(original.state_dict(), strict=True)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('chunk', [1, 2, 128])
def test_zero_initialized_adapters_preserve_native_attention_and_input_tensors(dtype, chunk):
    torch.manual_seed(14)
    q, k = torch.randn(1, 2, 4, 4).to(dtype), torch.randn(1, 2, 4, 4).to(dtype)
    original_q, original_k = q.clone(), k.clone()
    request = _request(chunk=chunk)
    head = AttentionReadout(1, 2, 8, qk_adapters=True, head_dim=4, query_hidden_size=8, key_hidden_size=3).to(dtype)
    expected = collect_attention_readout(q, k, request)[0]
    observed = collect_attention_readout(q, k, head.prepare_request(request))[0]
    torch.testing.assert_close(observed, expected, atol=0, rtol=0)
    torch.testing.assert_close(q, original_q, atol=0, rtol=0)
    torch.testing.assert_close(k, original_k, atol=0, rtol=0)


@pytest.mark.parametrize('detach', [True, False])
def test_qk_adapters_train_every_layer_and_head_with_independent_backbone_detachment(detach):
    torch.manual_seed(15)
    head = AttentionReadout(2, 2, 8, qk_adapters=True, head_dim=4, query_hidden_size=8, key_hidden_size=3)
    with torch.no_grad():
        for adapter in head.qk_adapters:
            adapter.query_up.normal_(std=0.03)
            adapter.key_up.normal_(std=0.03)
    q = [torch.randn(1, 2, 4, 4, requires_grad=True) for _ in range(2)]
    k = [torch.randn(1, 2, 4, 4, requires_grad=True) for _ in range(2)]
    request = head.prepare_request(_request(detach=detach, chunk=1))
    evidence = torch.cat(
        [
            collect_attention_readout(query, key, request, layer_index=index)[0]
            for index, (query, key) in enumerate(zip(q, k))
        ]
    )
    loss, metrics = attention_readout_loss(head((evidence,)), request)
    loss.backward()
    assert metrics['valid_frames'] == 2
    for value in (*q, *k):
        assert (value.grad is None) is detach
        if not detach:
            assert torch.isfinite(value.grad).all() and value.grad.abs().sum() > 0
    for adapter in head.qk_adapters:
        for parameter in adapter.parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert parameter.grad.flatten(1).abs().sum(1).gt(0).all()


def test_adapter_projects_all_physical_keys_once_for_multiple_turns():
    torch.manual_seed(16)
    head = AttentionReadout(1, 2, 8, qk_adapters=True, head_dim=4, query_hidden_size=8, key_hidden_size=3)
    adapter = head.qk_adapters[0]
    with torch.no_grad():
        adapter.query_up.normal_(std=0.03)
        adapter.key_up.normal_(std=0.03)
    q, k = torch.randn(1, 2, 5, 4), torch.randn(1, 2, 5, 4)
    request = _request((3,), (0, 2, 4), (0,), (1,))
    request.turns.append(deepcopy(request.turns[0]))
    request = head.prepare_request(request)
    mask = torch.ones(1, 2, 5, 5, dtype=torch.bool)
    mask[:, 0, :, 1] = False
    with patch.object(adapter, 'project_key', wraps=adapter.project_key) as project:
        observed = collect_attention_readout(q, k, request, attention_mask=mask)
    assert project.call_count == 1 and project.call_args.args[0].size(1) == 5
    with torch.no_grad():
        adapted_q, adapted_k = adapter.project_query(q[0, :, [3]]), adapter.project_key(k[0])
        scores = adapted_q @ adapted_k.transpose(-1, -2) / 2
        scores[:, :, 4] = -torch.inf
        scores[0, :, 1] = -torch.inf
        probabilities = scores.softmax(-1)
        native = probabilities[:, :, [0, 2, 4]]
        expected = torch.cat((native, 1 - native.sum(-1, keepdim=True)), dim=-1)
    torch.testing.assert_close(observed[0], expected)
    torch.testing.assert_close(observed[1], expected)
    assert observed[0][:, :, 2].eq(0).all()


def test_adapted_readout_keeps_future_and_padding_masked_and_supports_cached_queries():
    torch.manual_seed(17)
    head = AttentionReadout(1, 2, 8, qk_adapters=True, head_dim=4, query_hidden_size=8, key_hidden_size=3)
    with torch.no_grad():
        head.qk_adapters[0].query_up.normal_(std=0.03)
        head.qk_adapters[0].key_up.normal_(std=0.03)
    q, k = torch.randn(1, 2, 6, 4), torch.randn(1, 2, 6, 4)
    request = head.prepare_request(_request((1, 3), (0, 2, 5)))
    padding = torch.tensor([[True, True, False, True, True, True]])
    full = collect_attention_readout(q, k, request, attention_mask=padding)[0]
    cached = collect_attention_readout(
        q[:, :, [1, 3]], k, request, attention_mask=padding, cache_position=torch.tensor([1, 3])
    )[0]
    torch.testing.assert_close(cached, full)
    q[:, :, 4:] = 1000
    k[:, :, 4:] = -1000
    changed = collect_attention_readout(q, k, request, attention_mask=padding)[0]
    torch.testing.assert_close(changed, full, atol=0, rtol=0)
    assert changed[:, :, 1:3].eq(0).all()


def test_qk_adapter_query_chunks_preserve_alignment_and_all_gradients():
    torch.manual_seed(18)
    first = AttentionReadout(1, 2, 8, qk_adapters=True, head_dim=4, query_hidden_size=8, key_hidden_size=3)
    with torch.no_grad():
        first.qk_adapters[0].query_up.normal_(std=0.03)
        first.qk_adapters[0].key_up.normal_(std=0.03)
    second = deepcopy(first)
    q, k = torch.randn(1, 2, 4, 4), torch.randn(1, 2, 4, 4)
    outputs = []
    for head, chunk in ((first, 128), (second, 1)):
        request = head.prepare_request(_request(chunk=chunk))
        features = collect_attention_readout(q, k, request)
        values = head(features)
        attention_readout_loss(values, request)[0].backward()
        outputs.append(values[0])
    torch.testing.assert_close(*outputs, atol=1e-6, rtol=1e-6)
    for actual, expected in zip(second.parameters(), first.parameters()):
        assert actual.grad is not None and expected.grad is not None
        torch.testing.assert_close(actual.grad, expected.grad, atol=1e-6, rtol=1e-5)


def test_detached_adapters_can_learn_alignment_while_fusion_is_frozen():
    torch.manual_seed(19)
    head = AttentionReadout(1, 1, 8, qk_adapters=True, head_dim=4, query_hidden_size=8, key_hidden_size=3)
    for name, parameter in head.named_parameters():
        parameter.requires_grad_(name.startswith('qk_adapters.'))
    optimizer = torch.optim.Adam(head.qk_adapters.parameters(), lr=0.05)
    q, k = torch.randn(1, 1, 4, 4, requires_grad=True), torch.randn(1, 1, 4, 4, requires_grad=True)
    request = head.prepare_request(_request())
    losses = []
    for _ in range(20):
        optimizer.zero_grad()
        loss, _ = attention_readout_loss(head(collect_attention_readout(q, k, request)), request)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
    assert losses[-1] < losses[0] * 0.5
    assert q.grad is None and k.grad is None


@pytest.mark.parametrize(
    'kwargs',
    [
        dict(qk_adapters=1),
        dict(qk_adapters=True),
        dict(qk_adapters=True, head_dim=0),
        dict(qk_adapters=True, head_dim=4, query_hidden_size=0),
        dict(qk_adapters=True, head_dim=4, key_hidden_size=False),
    ],
)
def test_qk_adapter_configuration_requires_valid_dimensions(kwargs):
    with pytest.raises(ValueError):
        AttentionReadout(1, 2, **kwargs)


def test_qk_adapter_layer_selection_is_checked():
    head = AttentionReadout(1, 2, 8, qk_adapters=True, head_dim=4)
    with pytest.raises(ValueError, match='adapter index'):
        collect_attention_readout(
            torch.zeros(1, 2, 4, 4), torch.zeros(1, 2, 4, 4), head.prepare_request(_request()), layer_index=1
        )


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('qk_adapters', [False, True])
def test_attended_value_adapters_initialize_to_native_attention_without_changing_inputs(dtype, qk_adapters):
    torch.manual_seed(20)
    q, k, context = [torch.randn(1, 2, 4, 4).to(dtype) for _ in range(3)]
    originals = [value.clone() for value in (q, k, context)]
    head = AttentionReadout(
        1,
        2,
        8,
        qk_adapters=qk_adapters,
        use_attended_values=True,
        head_dim=4,
        query_hidden_size=8,
        key_hidden_size=3,
    ).to(dtype)
    request = _request(chunk=1)
    expected = collect_attention_readout(q, k, request)[0]
    observed = collect_attention_readout(q, k, head.prepare_request(request), attended_values=context)[0]
    torch.testing.assert_close(observed, expected, atol=0, rtol=0)
    assert len(head.qk_adapters) == 1 and observed.requires_grad
    for actual, original in zip((q, k, context), originals):
        torch.testing.assert_close(actual, original, atol=0, rtol=0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('detach', [False, True])
def test_attended_value_adapters_isolate_all_backbone_inputs_and_train_in_true_precision(dtype, detach):
    torch.manual_seed(21)
    head = AttentionReadout(1, 2, 8, use_attended_values=True, head_dim=4, query_hidden_size=8, key_hidden_size=3).to(
        dtype
    )
    with torch.no_grad():
        head.qk_adapters[0].query_up.normal_(std=0.03)
        head.qk_adapters[0].key_up.normal_(std=0.03)
    q, k, context = [torch.randn(1, 2, 4, 4).to(dtype).requires_grad_() for _ in range(3)]
    request = head.prepare_request(_request(detach=detach, chunk=1))
    features = collect_attention_readout(q, k, request, attended_values=context)
    loss, metrics = attention_readout_loss(head(features), request)
    assert loss.dtype == torch.float32 and torch.isfinite(loss) and metrics['valid_frames'] == 2
    loss.backward()
    for value in (q, k, context):
        assert (value.grad is None) is detach
        if not detach:
            assert torch.isfinite(value.grad).all() and value.grad.abs().sum() > 0
    for parameter in head.qk_adapters.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_attended_value_adapter_query_can_use_a_different_native_attention_head():
    torch.manual_seed(22)
    head = AttentionReadout(1, 2, 8, use_attended_values=True, head_dim=4, query_hidden_size=8, key_hidden_size=3)
    with torch.no_grad():
        head.qk_adapters[0].query_up.normal_(std=0.03)
    q, k, context = [torch.randn(1, 2, 4, 4).requires_grad_() for _ in range(3)]
    request = head.prepare_request(_request(detach=False))
    evidence = collect_attention_readout(q, k, request, attended_values=context)[0]
    evidence[0].square().sum().backward()
    assert context.grad[:, 1].abs().sum() > 0
    assert torch.isfinite(context.grad).all()


def test_attended_value_adapters_can_learn_an_indirect_path_with_uninformative_direct_queries():
    torch.manual_seed(23)
    q = torch.zeros(1, 1, 4, 2, requires_grad=True)
    k = torch.tensor([[[[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]]], requires_grad=True)
    values = torch.tensor([[[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [-7.0, 0.0]]]], requires_grad=True)
    causal = torch.ones(4, 4, dtype=torch.bool).tril()
    context = (q @ k.transpose(-1, -2)).masked_fill(~causal, -torch.inf).softmax(-1) @ values
    head = AttentionReadout(1, 1, 8, use_attended_values=True, head_dim=2, query_hidden_size=8, key_hidden_size=4)
    for name, parameter in head.named_parameters():
        parameter.requires_grad_(name.startswith('qk_adapters.'))
    request = head.prepare_request(_request((2, 3), (0, 1)))
    optimizer = torch.optim.Adam(head.qk_adapters.parameters(), lr=0.08)
    losses = []
    for _ in range(25):
        optimizer.zero_grad()
        output = head(collect_attention_readout(q, k, request, attended_values=context))
        loss, _ = attention_readout_loss(output, request)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
    assert losses[-1] < losses[0] * 0.5
    assert output[0].argmax(-1).tolist() == [0, 1]
    assert all(value.grad is None for value in (q, k, values))
    native = collect_attention_readout(q, k, _request((2, 3), (0, 1)))[0]
    torch.testing.assert_close(native[0, :, 0], native[0, :, 1], atol=0, rtol=0)


def test_attended_value_query_chunks_preserve_probabilities_and_all_gradients():
    torch.manual_seed(24)
    first = AttentionReadout(1, 2, 8, use_attended_values=True, head_dim=4, query_hidden_size=8, key_hidden_size=3)
    with torch.no_grad():
        first.qk_adapters[0].query_up.normal_(std=0.03)
        first.qk_adapters[0].key_up.normal_(std=0.03)
    second = deepcopy(first)
    inputs = [torch.randn(1, 2, 4, 4) for _ in range(3)]
    outputs, input_gradients = [], []
    for head, chunk in ((first, 128), (second, 1)):
        head.query_chunk_size = chunk
        q, k, context = [value.clone().requires_grad_() for value in inputs]
        request = head.prepare_request(_request(detach=False, chunk=chunk))
        probabilities = head(collect_attention_readout(q, k, request, attended_values=context))
        attention_readout_loss(probabilities, request)[0].backward()
        outputs.append(probabilities[0])
        input_gradients.append([value.grad for value in (q, k, context)])
    torch.testing.assert_close(*outputs, atol=1e-6, rtol=1e-6)
    for actual, expected in zip(second.parameters(), first.parameters()):
        assert actual.grad is not None and expected.grad is not None
        torch.testing.assert_close(actual.grad, expected.grad, atol=1e-6, rtol=1e-5)
    for actual, expected in zip(*input_gradients):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize('shape', [None, (1, 2, 4, 3), (1, 2, 3, 4), (2, 2, 4, 4)])
def test_attended_value_collector_requires_matching_query_context(shape):
    head = AttentionReadout(1, 2, 8, use_attended_values=True, head_dim=4)
    q, k = torch.zeros(1, 2, 4, 4), torch.zeros(1, 2, 4, 4)
    context = None if shape is None else torch.zeros(shape)
    with pytest.raises(ValueError):
        collect_attention_readout(q, k, head.prepare_request(_request()), attended_values=context)


def test_disabled_language_conditioning_preserves_checkpoint_and_ignores_turn_language():
    torch.manual_seed(25)
    original = AttentionReadout(1, 2, 8, use_attended_values=True, head_dim=4)
    restored = AttentionReadout(
        1, 2, 8, use_attended_values=True, head_dim=4, use_language_conditioning=False, languages=('en', 'pt')
    )
    restored.load_state_dict(original.state_dict(), strict=True)
    assert set(restored.state_dict()) == set(original.state_dict())
    q, k, context = [torch.randn(1, 2, 4, 4) for _ in range(3)]
    with torch.no_grad():
        original.qk_adapters[0].query_up.normal_(std=0.03)
        original.qk_adapters[0].key_up.normal_(std=0.03)
    restored.load_state_dict(original.state_dict(), strict=True)
    expected = original(
        collect_attention_readout(q, k, original.prepare_request(_request()), attended_values=context)
    )[0]
    for language in ('en', 'pt', None, 'unknown'):
        observed = restored(
            collect_attention_readout(
                q, k, restored.prepare_request(_request(language=language)), attended_values=context
            )
        )[0]
        torch.testing.assert_close(observed, expected, atol=0, rtol=0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_language_head_initialization_preserves_native_attention(dtype):
    torch.manual_seed(26)
    head = _language_head().to(dtype)
    q, k, context = [torch.randn(1, 2, 4, 4).to(dtype) for _ in range(3)]
    expected = collect_attention_readout(q, k, _request())[0]
    for language in ('en', 'pt', None, 'unknown'):
        result = collect_attention_readout(
            q, k, head.prepare_request(_request(language=language)), attended_values=context
        )[0]
        torch.testing.assert_close(result, expected, atol=0, rtol=0)


def test_language_specific_source_gate_blocks_a_head_before_cross_head_mixing():
    torch.manual_seed(27)
    head = _language_head()
    adapter = head.qk_adapters[0]
    with torch.no_grad():
        adapter.source_up.normal_(std=0.2)
        adapter.query_up.normal_(std=0.2)
        adapter.key_up.normal_(std=0.2)
        adapter.language_gates.weight[adapter.language_index('en')] = torch.tensor([0.0, -1000.0])
    inputs = [torch.randn(1, 2, 4, 4) for _ in range(3)]
    changed = [value.clone() for value in inputs]
    for value in changed:
        value[:, 1] = torch.randn_like(value[:, 1]) * 50
    outputs = {}
    for language in ('en', 'pt'):
        request = head.prepare_request(_request(language=language))
        outputs[language] = [
            collect_attention_readout(q, k, request, attended_values=context)[0] for q, k, context in (inputs, changed)
        ]
    torch.testing.assert_close(*outputs['en'], atol=0, rtol=0)
    assert not torch.allclose(*outputs['pt'])


def test_language_key_cache_is_separate_for_different_turn_languages():
    torch.manual_seed(28)
    head = _language_head()
    adapter = head.qk_adapters[0]
    with torch.no_grad():
        for parameter in adapter.parameters():
            parameter.normal_(std=0.3)
    q, k, context = [torch.randn(1, 2, 4, 4) for _ in range(3)]
    turns = [deepcopy(_request(language=language).turns[0]) for language in ('en', 'pt', 'en')]
    request = head.prepare_request(AttentionReadoutRequest(turns, query_chunk_size=1))
    with patch.object(adapter, 'project_key', wraps=adapter.project_key) as project:
        together = collect_attention_readout(q, k, request, attended_values=context)
    assert project.call_count == 2
    for turn, actual in zip(turns, together):
        single = head.prepare_request(AttentionReadoutRequest([turn], query_chunk_size=1))
        expected = collect_attention_readout(q, k, single, attended_values=context)[0]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert not torch.allclose(together[0], together[1])
    torch.testing.assert_close(together[0], together[2], atol=0, rtol=0)


def test_language_aliases_and_unknown_languages_use_stable_shared_routes_after_restore():
    torch.manual_seed(29)
    head = _language_head()
    with torch.no_grad():
        for parameter in head.qk_adapters.parameters():
            parameter.normal_(std=0.3)
    restored = _language_head(languages=('pt', 'en'))
    restored.load_state_dict(head.state_dict(), strict=True)
    q, k, context = [torch.randn(1, 2, 4, 4) for _ in range(3)]
    for first, second in (('en', 'EN-us'), ('pt', 'pt_BR'), (None, 'unknown')):
        expected = collect_attention_readout(
            q, k, head.prepare_request(_request(language=first)), attended_values=context
        )[0]
        actual = collect_attention_readout(
            q, k, restored.prepare_request(_request(language=second)), attended_values=context
        )[0]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize('detach', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_language_conditioning_trains_shared_projections_and_gates_with_optional_detachment(detach, dtype):
    torch.manual_seed(30)
    head = _language_head().to(dtype)
    with torch.no_grad():
        for adapter in head.qk_adapters:
            adapter.source_up.normal_(std=0.03)
            adapter.query_up.normal_(std=0.03)
            adapter.key_up.normal_(std=0.03)
    inputs = [torch.randn(1, 2, 4, 4).to(dtype).requires_grad_() for _ in range(3)]
    request = head.prepare_request(_request(detach=detach, language='pt', chunk=1))
    probabilities = head(collect_attention_readout(inputs[0], inputs[1], request, attended_values=inputs[2]), request)
    loss, _ = attention_readout_loss(probabilities, request)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    for value in inputs:
        assert (value.grad is None) is detach
        if not detach:
            assert torch.isfinite(value.grad).all() and value.grad.abs().sum() > 0
    adapter = head.qk_adapters[0]
    for parameter in adapter.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    assert adapter.source_up.grad.abs().sum() > 0
    assert adapter.source_down.grad.abs().sum() > 0
    gate_gradient = adapter.language_gates.weight.grad
    assert gate_gradient[adapter.language_index('pt')].abs().sum() > 0
    assert gate_gradient[adapter.language_index('en')].eq(0).all()
    assert gate_gradient[adapter.language_index(None)].eq(0).all()
    mixture_gradient = head.language_mixture_logits.weight.grad
    assert mixture_gradient[adapter.language_index('pt')].abs().sum() > 0
    assert mixture_gradient[adapter.language_index('en')].eq(0).all()


def test_language_conditioned_query_chunks_preserve_probabilities_and_gradients():
    torch.manual_seed(31)
    first = _language_head()
    with torch.no_grad():
        for parameter in first.qk_adapters.parameters():
            parameter.normal_(std=0.1)
    second = deepcopy(first)
    inputs = [torch.randn(1, 2, 4, 4) for _ in range(3)]
    outputs, gradients = [], []
    for head, chunk in ((first, 128), (second, 1)):
        head.query_chunk_size = chunk
        q, k, context = [value.clone().requires_grad_() for value in inputs]
        request = head.prepare_request(_request(detach=False, language='pt', chunk=chunk))
        probabilities = head(collect_attention_readout(q, k, request, attended_values=context), request)
        attention_readout_loss(probabilities, request)[0].backward()
        outputs.append(probabilities[0])
        gradients.append([value.grad for value in (q, k, context)])
    torch.testing.assert_close(*outputs, atol=1e-6, rtol=1e-6)
    for actual, expected in zip(second.parameters(), first.parameters()):
        assert actual.grad is not None and expected.grad is not None
        torch.testing.assert_close(actual.grad, expected.grad, atol=1e-6, rtol=1e-5)
    for actual, expected in zip(*gradients):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_language_conditioned_readout_preserves_padding_causality_and_nontext_mass():
    torch.manual_seed(32)
    head = _language_head()
    with torch.no_grad():
        for parameter in head.qk_adapters.parameters():
            parameter.normal_(std=0.1)
    q, k, context = [torch.randn(1, 2, 6, 4) for _ in range(3)]
    request = head.prepare_request(_request((1, 3), (0, 2, 5), language='pt'))
    mask = torch.tensor([[True, True, False, True, True, True]])
    full = collect_attention_readout(q, k, request, attention_mask=mask, attended_values=context)[0]
    cached = collect_attention_readout(
        q[:, :, [1, 3]],
        k,
        request,
        attention_mask=mask,
        cache_position=torch.tensor([1, 3]),
        attended_values=context[:, :, [1, 3]],
    )[0]
    torch.testing.assert_close(cached, full, atol=1e-6, rtol=1e-6)
    assert full[:, :, 1:3].eq(0).all()
    assert full[:, :, -1].gt(0).all()
    for value in (q, k, context):
        value[:, :, 4:] = torch.randn_like(value[:, :, 4:]) * 100
    changed = collect_attention_readout(q, k, request, attention_mask=mask, attended_values=context)[0]
    torch.testing.assert_close(changed, full, atol=0, rtol=0)


def test_language_specific_fusion_selects_complementary_heads_for_each_turn():
    head = _language_head()
    adapter = head.qk_adapters[0]
    with torch.no_grad():
        head.language_mixture_logits.weight[adapter.language_index('en')] = torch.tensor([20.0, -20.0])
        head.language_mixture_logits.weight[adapter.language_index('pt')] = torch.tensor([-20.0, 20.0])
    evidence = torch.tensor([[[0.9, 0.05, 0.05]], [[0.05, 0.9, 0.05]]])
    turns = [_request((3,), (0, 1), (0,), (1,), language=language).turns[0] for language in ('en', 'pt')]
    request = head.prepare_request(AttentionReadoutRequest(turns))
    result = head((evidence, evidence), request)
    assert [values.argmax(-1).item() for values in result] == [0, 1]
    torch.testing.assert_close(result[0][:, 0], result[1][:, 1], atol=0, rtol=0)


@pytest.mark.parametrize('languages', ['en', (None,), ('',), ('pt_BR', 'pt-br')])
def test_language_configuration_requires_unambiguous_nonempty_codes(languages):
    with pytest.raises(ValueError, match='language'):
        _language_head(languages)


def test_language_conditioning_requires_attended_values():
    with pytest.raises(ValueError, match='use_attended_values'):
        AttentionReadout(1, 2, use_language_conditioning=True, languages=('en',))


def test_language_conditioning_requires_at_least_one_configured_language():
    with pytest.raises(ValueError, match='configured language'):
        AttentionReadout(1, 2, head_dim=4, use_attended_values=True, use_language_conditioning=True)


def _language_head(languages=('en', 'pt')):
    return AttentionReadout(
        1,
        2,
        8,
        use_attended_values=True,
        use_language_conditioning=True,
        languages=languages,
        head_dim=4,
        query_hidden_size=8,
        key_hidden_size=3,
    )
