# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Detached readout capture must not be repeated by backbone checkpoint replay."""

import gc
import weakref
from contextlib import nullcontext
from copy import deepcopy
from threading import Thread
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from nemo.collections.tts.modules import attention_alignment as alignment
from nemo.collections.tts.modules import nemotron_h_decoder as decoder
from nemo.collections.tts.modules.attention_alignment import (
    AttentionAlignmentGuidance,
    AttentionAlignmentTurn,
    AttentionReadout,
    AttentionReadoutRequest,
    attention_readout_loss,
)

pytestmark = pytest.mark.unit


def _bundle(dtype, dropout=0.0, adapters=False, attended=False, implementation='sdpa', layers=2):
    config = decoder.NemotronHConfig(
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=16,
        vocab_size=17,
        num_hidden_layers=2 * layers - 1,
        hybrid_override_pattern='*-' * (layers - 1) + '*',
        residual_in_fp32=False,
        use_cache=False,
        attention_dropout=dropout,
        _attn_implementation=implementation,
    )
    backbone = decoder.NemotronHModel(config).train()
    backbone.gradient_checkpointing = True
    head = AttentionReadout(
        layers,
        2,
        12,
        readout_type='causal_encoder',
        encoder_layers=2,
        encoder_kernel_size=3,
        query_chunk_size=128,
        qk_adapters=adapters,
        use_attended_values=attended,
        head_dim=4,
        query_hidden_size=8,
        key_hidden_size=4,
        use_attention_composition=True,
        composition_num_routes=2,
        use_context_conditioning=True,
        context_dim=8,
        context_hidden_size=4,
    )
    with torch.no_grad():
        head.up.weight.normal_(std=0.08)
        head.context_up.weight.normal_(std=0.04)
    return nn.ModuleDict(dict(backbone=backbone, readout=head, native=nn.Linear(8, 17, bias=False))).to(dtype)


def _request(head, context, detached):
    turn = AttentionAlignmentTurn(
        0,
        torch.tensor([7, 9, 11]),
        torch.tensor([0, 2, 5]),
        torch.tensor([0, 1, 2]),
        torch.tensor([1, 2, 3]),
        band_width=0.75,
        intermediate_positions=torch.tensor([3, 4, 6]),
        observation_positions=torch.arange(12),
    )
    return head.prepare_request(
        AttentionReadoutRequest([turn], detach_inputs=detached, query_chunk_size=128, text_context=context)
    )


def _snapshot(bundle, inputs, context, mask):
    result = {
        name: None if parameter.grad is None else parameter.grad.detach().clone()
        for name, parameter in bundle.named_parameters()
    }
    result['inputs'] = None if inputs.grad is None else inputs.grad.detach().clone()
    result['context'] = None if context.grad is None else context.grad.detach().clone()
    if mask is not None:
        result['mask'] = None if mask.grad is None else mask.grad.detach().clone()
    return result


def _evaluate(bundle, source, text_context, detached, legacy, guidance, mask_gradient=False, backwards=1):
    inputs = source.detach().clone().requires_grad_()
    context = text_context.detach().clone().requires_grad_()
    request = _request(bundle['readout'], context, detached)
    alignment = (
        AttentionAlignmentGuidance(request.turns, heads=(0,), layers=None, prior_strength=0.25) if guidance else None
    )
    mask = None
    if mask_gradient:
        mask = torch.zeros(1, 1, 12, 12)
        mask = mask.masked_fill(torch.ones(12, 12, dtype=torch.bool).triu(1), -torch.inf).requires_grad_()
    contexts = patch.object(
        decoder, '_readout_checkpoint_contexts', side_effect=lambda **kwargs: (nullcontext(), nullcontext())
    )
    causal = patch.object(bundle['backbone'], '_create_causal_mask', return_value=mask)
    torch.manual_seed(701)
    with contexts if legacy else nullcontext(), causal if mask_gradient else nullcontext():
        with patch.object(decoder, 'collect_attention_readout', wraps=decoder.collect_attention_readout) as collect:
            output = bundle['backbone'](
                inputs_embeds=inputs,
                attention_readout=request,
                attention_alignment=alignment,
            )
            forward_calls = collect.call_count
            probabilities = bundle['readout'](output.attention_readout_features, request)
            auxiliary = attention_readout_loss(probabilities, request)[0]
            logits = bundle['native'](output.last_hidden_state)
            labels = torch.arange(12) % 17
            native = F.cross_entropy(logits.float().reshape(-1, 17), labels)
            loss = native + auxiliary * 0.1
            if alignment is not None:
                loss = loss + output.attention_alignment_loss * 0.2
            rng_after_forward = torch.random.get_rng_state().clone()
            gradients, rng_after_backward = [], []
            for index in range(backwards):
                bundle.zero_grad(set_to_none=True)
                inputs.grad = context.grad = None
                if mask is not None:
                    mask.grad = None
                loss.backward(retain_graph=index + 1 < backwards)
                gradients.append(_snapshot(bundle, inputs, context, mask))
                rng_after_backward.append(torch.random.get_rng_state().clone())
            return dict(
                hidden=output.last_hidden_state.detach(),
                probabilities=tuple(value.detach() for value in probabilities),
                loss=loss.detach(),
                alignment_loss=None if alignment is None else output.attention_alignment_loss.detach(),
                gradients=gradients,
                rng_forward=rng_after_forward,
                rng_backward=rng_after_backward,
                forward_calls=forward_calls,
                total_calls=collect.call_count,
            )


def _assert_equal(expected, observed):
    for key in ('hidden', 'loss', 'rng_forward'):
        torch.testing.assert_close(observed[key], expected[key], atol=0, rtol=0)
    assert (observed['alignment_loss'] is None) == (expected['alignment_loss'] is None)
    if expected['alignment_loss'] is not None:
        torch.testing.assert_close(observed['alignment_loss'], expected['alignment_loss'], atol=0, rtol=0)
    for actual, original in zip(observed['probabilities'], expected['probabilities']):
        torch.testing.assert_close(actual, original, atol=0, rtol=0)
    for actual, original in zip(observed['rng_backward'], expected['rng_backward']):
        torch.testing.assert_close(actual, original, atol=0, rtol=0)
    for actual, original in zip(observed['gradients'], expected['gradients']):
        assert actual.keys() == original.keys()
        for name, gradient in original.items():
            assert (actual[name] is None) == (gradient is None), name
            if gradient is not None:
                try:
                    torch.testing.assert_close(actual[name], gradient, atol=0, rtol=0)
                except AssertionError as error:
                    raise AssertionError(f'{name}: {error}') from error


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('detached', [True, False])
@pytest.mark.parametrize('dropout', [0.0, 0.2])
@pytest.mark.parametrize('guidance', [False, True])
def test_checkpoint_capture_bypass_preserves_training_and_rng(dtype, detached, dropout, guidance):
    torch.manual_seed(702)
    baseline = _bundle(dtype, dropout=dropout)
    candidate = deepcopy(baseline)
    source, context = torch.randn(1, 12, 8).to(dtype), torch.randn(1, 8).to(dtype)
    expected = _evaluate(baseline, source, context, detached, True, guidance)
    observed = _evaluate(candidate, source, context, detached, False, guidance)
    _assert_equal(expected, observed)
    assert expected['forward_calls'] == observed['forward_calls'] == 2
    assert expected['total_calls'] > expected['forward_calls']
    if detached:
        assert observed['total_calls'] == observed['forward_calls']
    else:
        assert observed['total_calls'] == expected['total_calls']
    assert decoder._READOUT_RECOMPUTING.get() is False


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('detached', [True, False])
def test_checkpoint_capture_context_can_replay_retained_graph_twice(dtype, detached):
    torch.manual_seed(703)
    baseline = _bundle(dtype, dropout=0.2)
    candidate = deepcopy(baseline)
    source, context = torch.randn(1, 12, 8).to(dtype), torch.randn(1, 8).to(dtype)
    expected = _evaluate(baseline, source, context, detached, True, True, backwards=2)
    observed = _evaluate(candidate, source, context, detached, False, True, backwards=2)
    _assert_equal(expected, observed)
    assert decoder._READOUT_RECOMPUTING.get() is False


@pytest.mark.parametrize(
    'adapters,attended,mask_gradient', [(True, False, False), (False, True, False), (False, False, True)]
)
def test_gradient_bearing_collectors_keep_the_original_checkpoint_replay(adapters, attended, mask_gradient):
    torch.manual_seed(704)
    baseline = _bundle(torch.float32, adapters=adapters, attended=attended)
    candidate = deepcopy(baseline)
    source, context = torch.randn(1, 12, 8), torch.randn(1, 8)
    expected = _evaluate(baseline, source, context, True, True, False, mask_gradient=mask_gradient)
    observed = _evaluate(candidate, source, context, True, False, False, mask_gradient=mask_gradient)
    _assert_equal(expected, observed)
    assert expected['total_calls'] == observed['total_calls'] > observed['forward_calls']


def test_recompute_context_is_nested_reusable_and_exception_safe():
    context = decoder._ReadoutRecomputeContext()
    assert decoder._READOUT_RECOMPUTING.get() is False
    with context:
        assert decoder._READOUT_RECOMPUTING.get() is True
        with context:
            assert decoder._READOUT_RECOMPUTING.get() is True
        assert decoder._READOUT_RECOMPUTING.get() is True
    assert decoder._READOUT_RECOMPUTING.get() is False
    with pytest.raises(RuntimeError, match='intentional replay error'):
        with context:
            raise RuntimeError('intentional replay error')
    assert decoder._READOUT_RECOMPUTING.get() is False
    with context:
        assert decoder._READOUT_RECOMPUTING.get() is True
    assert decoder._READOUT_RECOMPUTING.get() is False


def test_recompute_context_is_isolated_between_threads():
    context = decoder._ReadoutRecomputeContext()
    values = []

    def worker():
        values.append(decoder._READOUT_RECOMPUTING.get())
        with context:
            values.append(decoder._READOUT_RECOMPUTING.get())
        values.append(decoder._READOUT_RECOMPUTING.get())

    with context:
        thread = Thread(target=worker)
        thread.start()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert decoder._READOUT_RECOMPUTING.get() is True
    assert values == [False, True, False]
    assert decoder._READOUT_RECOMPUTING.get() is False


def test_compiled_checkpoint_keeps_the_original_context_path():
    head = _bundle(torch.float32)['readout']
    request = _request(head, torch.randn(1, 8), True)
    assert decoder._can_skip_readout_recompute(request, None)
    with patch.object(torch.compiler, 'is_compiling', return_value=True):
        assert not decoder._can_skip_readout_recompute(request, None)
        with decoder._ReadoutRecomputeContext():
            assert not decoder._skip_readout_capture(request, None)


@pytest.mark.parametrize('detached', [True, False])
@pytest.mark.parametrize('guidance', [False, True])
def test_flash_capture_bypass_preserves_native_helper_calls_and_training(detached, guidance):
    def flash(query, key, value, mask, query_length, **kwargs):
        assert mask is None
        return F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            dropout_p=kwargs.get('dropout', 0.0),
            is_causal=query_length > 1,
        ).transpose(1, 2)

    torch.manual_seed(705)
    with (
        patch.object(decoder, 'FLASH_ATTN_AVAILABLE', True),
        patch.object(decoder, '_flash_attention_forward', side_effect=flash) as native_flash,
    ):
        baseline = _bundle(torch.float32, dropout=0.2, implementation='flash_attention_2')
        candidate = deepcopy(baseline)
        source, context = torch.randn(1, 12, 8), torch.randn(1, 8)
        expected = _evaluate(baseline, source, context, detached, True, guidance)
        reference_native_calls = native_flash.call_count
        native_flash.reset_mock()
        observed = _evaluate(candidate, source, context, detached, False, guidance)
        assert native_flash.call_count == reference_native_calls
    _assert_equal(expected, observed)
    if detached:
        assert observed['total_calls'] == observed['forward_calls'] == 2
    else:
        assert observed['total_calls'] == expected['total_calls']


def _probability_arguments(requires_grad=False):
    return [
        torch.randn(2, 4, 4, dtype=torch.float32).requires_grad_(requires_grad),
        torch.randn(2, 8, 4, dtype=torch.float32).requires_grad_(requires_grad),
        torch.tensor([4, 5, 6, 7]),
        torch.tensor([0, 2]),
        torch.ones(1, 1, 8, dtype=torch.bool),
        None,
        torch.tensor([1, 3]),
    ]


def _assert_probabilities_equal(first, second):
    for original, observed in zip(first, second):
        torch.testing.assert_close(observed, original, atol=0, rtol=0)


def test_checkpoint_probability_cache_replays_without_qk_or_mutating_entries():
    torch.manual_seed(707)
    arguments = _probability_arguments()
    forward, replay = alignment._readout_checkpoint_contexts(cache_probabilities=True, max_cache_bytes=164)
    with patch.object(
        alignment, '_compute_shared_readout_probabilities', wraps=alignment._compute_shared_readout_probabilities
    ) as compute:
        with forward, torch.no_grad():
            first = alignment._shared_readout_probabilities(*arguments)
            second = alignment._shared_readout_probabilities(*arguments)
        assert compute.call_count == 2
        assert forward.cache.bytes_used == 164
        entries = tuple(forward.cache.entries)
        assert entries[0] is not None and entries[1] is None
        for iteration in range(2):
            with replay, torch.no_grad():
                _assert_probabilities_equal(first, alignment._shared_readout_probabilities(*arguments))
                _assert_probabilities_equal(second, alignment._shared_readout_probabilities(*arguments))
            assert compute.call_count == 3 + iteration
            assert len(forward.cache.entries) == 2
            assert forward.cache.entries[0] is entries[0] and forward.cache.entries[1] is None
            assert forward.cache.bytes_used == 164
    assert alignment._READOUT_PROBABILITY_CONTEXT.get() is None


@pytest.mark.parametrize('budget', [0, 1, 163])
def test_checkpoint_probability_budget_misses_recompute_without_growing_cache(budget):
    arguments = _probability_arguments()
    forward, replay = alignment._readout_checkpoint_contexts(cache_probabilities=True, max_cache_bytes=budget)
    with patch.object(
        alignment, '_compute_shared_readout_probabilities', wraps=alignment._compute_shared_readout_probabilities
    ) as compute:
        with forward, torch.no_grad():
            first = alignment._shared_readout_probabilities(*arguments)
        with replay, torch.no_grad():
            _assert_probabilities_equal(first, alignment._shared_readout_probabilities(*arguments))
    assert compute.call_count == 2
    assert forward.cache.entries == [None] and forward.cache.bytes_used == 0


@pytest.mark.parametrize('changed', ['query_version', 'row_version', 'mask_version', 'window'])
def test_checkpoint_probability_signature_misses_do_not_replace_original_cache(changed):
    arguments = _probability_arguments()
    forward, replay = alignment._readout_checkpoint_contexts(cache_probabilities=True)
    compute_original = alignment._compute_shared_readout_probabilities
    with patch.object(alignment, '_compute_shared_readout_probabilities', wraps=compute_original) as compute:
        with forward, torch.no_grad():
            alignment._shared_readout_probabilities(*arguments)
        entry = forward.cache.entries[0]
        original_bytes = forward.cache.bytes_used
        with torch.no_grad():
            if changed == 'query_version':
                arguments[0].add_(0.05)
            elif changed == 'row_version':
                arguments[2][0].sub_(1)
            elif changed == 'mask_version':
                arguments[4][..., 0] = False
            else:
                arguments[5] = 2
            expected = compute_original(*arguments)
            with replay:
                observed = alignment._shared_readout_probabilities(*arguments)
        _assert_probabilities_equal(expected, observed)
        assert compute.call_count == 2
        assert len(forward.cache.entries) == 1 and forward.cache.entries[0] is entry
        assert forward.cache.bytes_used == original_bytes


def test_checkpoint_probability_cache_never_reuses_or_retains_differentiable_outputs():
    arguments = _probability_arguments(requires_grad=True)
    forward, replay = alignment._readout_checkpoint_contexts(cache_probabilities=True)
    with patch.object(
        alignment, '_compute_shared_readout_probabilities', wraps=alignment._compute_shared_readout_probabilities
    ) as compute:
        with forward:
            first = alignment._shared_readout_probabilities(*arguments)
        with replay:
            second = alignment._shared_readout_probabilities(*arguments)
        assert first.direct.requires_grad and second.direct.requires_grad
        assert compute.call_count == 2
    assert forward.cache.entries == [None] and forward.cache.bytes_used == 0


def test_checkpoint_probability_cache_does_not_retain_query_or_key_tensors():
    arguments = _probability_arguments(requires_grad=True)
    query, key = weakref.ref(arguments[0]), weakref.ref(arguments[1])
    forward, _ = alignment._readout_checkpoint_contexts(cache_probabilities=True)
    with forward, torch.no_grad():
        alignment._shared_readout_probabilities(*arguments)
    assert forward.cache.bytes_used > 0
    del arguments
    gc.collect()
    assert query() is None and key() is None


def test_nested_checkpoint_probability_contexts_restore_the_outer_cursor():
    first, second = _probability_arguments(), _probability_arguments()
    outer_forward, outer_replay = alignment._readout_checkpoint_contexts(cache_probabilities=True)
    inner_forward, inner_replay = alignment._readout_checkpoint_contexts(cache_probabilities=True)
    with (
        patch.object(
            alignment, '_compute_shared_readout_probabilities', wraps=alignment._compute_shared_readout_probabilities
        ) as compute,
        torch.no_grad(),
    ):
        with outer_forward:
            expected_outer = alignment._shared_readout_probabilities(*first)
            with inner_forward:
                expected_inner = alignment._shared_readout_probabilities(*second)
            alignment._shared_readout_probabilities(*first)
        assert compute.call_count == 3
        with outer_replay:
            _assert_probabilities_equal(expected_outer, alignment._shared_readout_probabilities(*first))
            with inner_replay:
                _assert_probabilities_equal(expected_inner, alignment._shared_readout_probabilities(*second))
            _assert_probabilities_equal(expected_outer, alignment._shared_readout_probabilities(*first))
        assert compute.call_count == 3
    assert alignment._READOUT_PROBABILITY_CONTEXT.get() is None


def test_parallel_checkpoint_replays_have_independent_read_only_cursors():
    arguments = _probability_arguments()
    forward, replay = alignment._readout_checkpoint_contexts(cache_probabilities=True)
    with forward, torch.no_grad():
        expected = alignment._shared_readout_probabilities(*arguments)
    entries = tuple(forward.cache.entries)
    errors = []

    def worker():
        try:
            for _ in range(3):
                with replay, torch.no_grad():
                    _assert_probabilities_equal(expected, alignment._shared_readout_probabilities(*arguments))
                assert alignment._READOUT_PROBABILITY_CONTEXT.get() is None
        except Exception as error:
            errors.append(error)

    with patch.object(
        alignment, '_compute_shared_readout_probabilities', side_effect=AssertionError('cached replay recomputed Q/K')
    ):
        threads = [Thread(target=worker) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
            assert not thread.is_alive()
    assert not errors
    assert len(forward.cache.entries) == len(entries)
    assert all(first is second for first, second in zip(forward.cache.entries, entries))


def test_passive_detached_collection_saves_no_autograd_tensors_or_rng():
    bundle = _bundle(torch.float32, layers=3)
    request = _request(bundle['readout'], torch.randn(1, 8, requires_grad=True), True)
    query = torch.randn(1, 2, 12, 4, requires_grad=True)
    key = torch.randn_like(query, requires_grad=True)
    saved = []

    def pack(value):
        saved.append(tuple(value.shape))
        return value

    rng = torch.random.get_rng_state()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
        alignment.collect_attention_readout(query, key, request, layer_index=0)
    assert saved == []
    torch.testing.assert_close(torch.random.get_rng_state(), rng, atol=0, rtol=0)


@pytest.mark.parametrize('detached', [True, False])
def test_real_decoder_replay_avoids_repeated_shared_qk_in_both_phases(detached):
    torch.manual_seed(708)
    baseline = _bundle(torch.bfloat16, dropout=0.2, layers=3)
    candidate = deepcopy(baseline)
    source, context = torch.randn(1, 12, 8).bfloat16(), torch.randn(1, 8).bfloat16()
    with patch.object(
        alignment, '_compute_shared_readout_probabilities', wraps=alignment._compute_shared_readout_probabilities
    ) as compute:
        expected = _evaluate(baseline, source, context, detached, True, True)
        original_computes = compute.call_count
        compute.reset_mock()
        observed = _evaluate(candidate, source, context, detached, False, True)
        assert compute.call_count == observed['forward_calls'] == 3
    assert original_computes > 3
    _assert_equal(expected, observed)


def test_probability_cache_budget_remains_bounded_for_300_second_geometry():
    budget = 32 * 1024 * 1024
    cache = alignment._ReadoutProbabilityCache(budget)
    for start in range(0, 5000, 128):
        rows = min(128, 5000 - start)
        compact = alignment._ReadoutProbabilities(
            torch.empty(12, rows, 1201, dtype=torch.float32),
            torch.empty(12, rows, 2400, dtype=torch.float32),
            torch.empty(rows, dtype=torch.bool),
        )
        cache.append((start, rows), compact)
    assert len(cache.entries) == 40
    retained = [entry[1] for entry in cache.entries if entry is not None]
    actual_bytes = sum(value.numel() * value.element_size() for entry in retained for value in entry)
    assert actual_bytes == cache.bytes_used <= budget
    assert cache.entries[0] is not None and cache.entries[1] is None
    assert cache.entries[-1] is not None  # The late eight-row chunk still fits.


def test_compiled_probability_capture_does_not_read_python_cache_context():
    arguments = _probability_arguments()
    with torch.no_grad():
        expected = alignment._compute_shared_readout_probabilities(*arguments)
    _, replay = alignment._readout_checkpoint_contexts(cache_probabilities=True)
    with replay:
        with (
            patch.object(torch.compiler, 'is_compiling', return_value=True),
            patch.object(alignment, '_READOUT_PROBABILITY_CONTEXT') as probability_context,
            patch.object(alignment, '_compute_shared_readout_probabilities', return_value=expected) as compute,
        ):
            probability_context.get.side_effect = AssertionError('compiled capture read a Python context')
            assert alignment._shared_readout_probabilities(*arguments) is expected
            assert compute.call_count == 1
