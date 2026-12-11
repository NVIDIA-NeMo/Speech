# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for sharing native readout attention without changing training."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import nemo.collections.tts.modules.attention_alignment as alignment

pytestmark = pytest.mark.unit


def _head(dtype):
    head = alignment.AttentionReadout(
        3,
        2,
        16,
        readout_type='causal_encoder',
        query_chunk_size=128,
        use_attention_composition=True,
        composition_num_routes=4,
        use_context_conditioning=True,
        context_dim=5,
        context_hidden_size=4,
    ).to(dtype)
    with torch.no_grad():
        head.up.weight.normal_(std=0.08)
        head.context_up.weight.normal_(std=0.05)
    return head


def _request(head, detach, context, observations=None, phonemes=(12, 18, 25)):
    turn = alignment.AttentionAlignmentTurn(
        0,
        torch.tensor([30, 127, 128, 259]),
        torch.tensor([0, 2, 5, 8]),
        torch.tensor([0, 1, 2, 3]),
        torch.tensor([1, 2, 3, 4]),
        intermediate_positions=torch.tensor(phonemes, dtype=torch.long),
        observation_positions=torch.arange(260) if observations is None else observations,
    )
    return head.prepare_request(
        alignment.AttentionReadoutRequest([turn], detach_inputs=detach, query_chunk_size=128, text_context=context)
    )


def _legacy_collection(query, key, request, attention_mask=None, sliding_window=None, layer_index=0):
    """Build the old lazy packet, retaining its independent direct/composed graph.

    The scalar attention kernels remain the fallback for irregular query unions
    and adapters. Using those kernels here compares optimized extraction with
    the original calculation and original checkpoint boundaries.
    """
    if request.detach_inputs:
        query, key = query.detach(), key.detach()
    positions = torch.arange(key.size(2) - query.size(2), key.size(2), device=query.device)
    heads = torch.arange(query.size(1), device=query.device)
    outputs = []
    for turn_index, turn in enumerate(request.turns):
        rows = turn.query_positions if turn.observation_positions is None else turn.observation_positions
        rows, keys = rows.to(query.device), turn.key_positions.to(query.device)
        indices = torch.searchsorted(positions, rows)
        chunks = []
        for start in range(0, rows.numel(), request.query_chunk_size):
            selected = indices[start : start + request.query_chunk_size]
            absolute = rows[start : start + request.query_chunk_size]
            mask = (
                torch.ones(1, 1, key.size(2), dtype=torch.bool, device=query.device)
                if attention_mask is None
                else alignment._select_attention_mask(attention_mask, turn.batch_index, heads, selected, key.size(2))
            )
            q, k = query[turn.batch_index].index_select(1, selected), key[turn.batch_index]
            args = (q, k, absolute, keys, mask, sliding_window)
            evidence = (
                checkpoint(alignment._attention_readout_chunk, *args, use_reentrant=False)
                if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad)
                else alignment._attention_readout_chunk(*args)
            )
            if attention_mask is not None and attention_mask.ndim == 2:
                evidence = evidence * attention_mask[turn.batch_index, absolute].bool()[None, :, None]
            chunks.append(evidence)
        direct = torch.cat(chunks, dim=1)
        outputs.append(
            alignment._collect_attention_composition(
                query[turn.batch_index],
                key[turn.batch_index],
                positions,
                rows,
                keys,
                turn.intermediate_positions,
                request,
                turn_index,
                layer_index,
                attention_mask,
                sliding_window,
                direct,
            )
        )
    return tuple(outputs)


def _evaluate(
    head, inputs, context, detach, collector, mask=None, window=None, outer_checkpoint=False, phonemes=(12, 18, 25)
):
    inputs = [tuple(value.detach().clone().requires_grad_() for value in pair) for pair in inputs]
    context = context.detach().clone().requires_grad_()
    if mask is not None and mask.requires_grad:
        mask = mask.detach().clone().requires_grad_()
    request = _request(head, detach, context, phonemes=phonemes)
    head.zero_grad(set_to_none=True)

    def forward(*values):
        packets = [
            collector(
                values[index * 2],
                values[index * 2 + 1],
                request,
                attention_mask=mask,
                sliding_window=window,
                layer_index=index,
            )[0]
            for index in range(3)
        ]
        probabilities = head((tuple(packets),), request)[0]
        native = sum(
            F.scaled_dot_product_attention(q, k, k, is_causal=True).float().square().mean() for q, k in inputs
        )
        return probabilities, native

    flat = tuple(value for pair in inputs for value in pair)
    probabilities, native = checkpoint(forward, *flat, use_reentrant=False) if outer_checkpoint else forward(*flat)
    loss = alignment.attention_readout_loss((probabilities,), request)[0] + native * 0.03
    loss.backward()
    gradients = {name: value.grad for name, value in head.named_parameters()}
    gradients['context'] = context.grad
    if mask is not None and mask.requires_grad:
        gradients['mask'] = mask.grad
    gradients.update({f'input_{index}': value.grad for index, value in enumerate(flat)})
    return probabilities, loss, gradients


@pytest.mark.parametrize('detach', [True, False])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('mask_kind', [None, 'padding', 'additive'])
def test_attention_reuse_preserves_loss_and_all_gradients(detach, dtype, mask_kind):
    torch.manual_seed(611)
    reference = _head(dtype)
    candidate = deepcopy(reference)
    inputs = [tuple(torch.randn(1, 2, 260, 8).to(dtype) for _ in range(2)) for _ in range(3)]
    context = torch.randn(1, 5).to(dtype)
    mask = None
    if mask_kind == 'padding':
        mask = torch.ones(1, 260, dtype=torch.bool)
        mask[:, 7] = False
        mask[:, -1] = False
    elif mask_kind == 'additive':
        mask = torch.zeros(1, 2, 260, 260)
        mask[:, 0, :, 2] = -torch.inf
        mask[:, :, 49, :] = -torch.inf
        mask[..., 5] -= 0.125
    expected = _evaluate(reference, inputs, context, detach, _legacy_collection, mask=mask)
    observed = _evaluate(candidate, inputs, context, detach, alignment.collect_attention_readout, mask=mask)
    assert reference.state_dict().keys() == candidate.state_dict().keys()
    torch.testing.assert_close(observed[0], expected[0], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(observed[1], expected[1], atol=1e-4, rtol=1e-4)
    assert observed[2].keys() == expected[2].keys()
    for name, value in expected[2].items():
        assert (value is None) == (observed[2][name] is None), name
        if value is not None:
            try:
                torch.testing.assert_close(observed[2][name], value, atol=1e-6, rtol=1e-4)
            except AssertionError as error:
                raise AssertionError(f'{name}: {error}') from error


@pytest.mark.parametrize('detach', [True, False])
def test_attention_reuse_preserves_outer_checkpoint_gradients(detach):
    torch.manual_seed(612)
    reference = _head(torch.float32)
    candidate = deepcopy(reference)
    inputs = [tuple(torch.randn(1, 2, 260, 8) for _ in range(2)) for _ in range(3)]
    context = torch.randn(1, 5)
    expected = _evaluate(reference, inputs, context, detach, _legacy_collection, outer_checkpoint=True)
    observed = _evaluate(
        candidate, inputs, context, detach, alignment.collect_attention_readout, outer_checkpoint=True
    )
    torch.testing.assert_close(observed[0], expected[0], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(observed[1], expected[1], atol=1e-6, rtol=1e-5)
    for name, value in expected[2].items():
        assert (value is None) == (observed[2][name] is None), name
        if value is not None:
            try:
                torch.testing.assert_close(observed[2][name], value, atol=1e-6, rtol=1e-4)
            except AssertionError as error:
                raise AssertionError(f'{name}: {error}') from error


def test_detached_attention_reuse_avoids_original_attention_replay():
    torch.manual_seed(613)
    head = _head(torch.float32)
    context = torch.randn(1, 5)
    inputs = [tuple(torch.randn(1, 2, 260, 8) for _ in range(2)) for _ in range(3)]
    with (
        patch.object(alignment, '_attention_readout_chunk', wraps=alignment._attention_readout_chunk) as direct,
        patch.object(
            alignment, '_attention_composition_chunk', wraps=alignment._attention_composition_chunk
        ) as composed,
    ):
        _evaluate(head, inputs, context, True, alignment.collect_attention_readout)
    assert direct.call_count == 0
    assert composed.call_count == 0


def test_irregular_phoneme_query_union_keeps_legacy_fallback():
    head = _head(torch.float32)
    # The first phoneme precedes the observations; the composition query chunks
    # therefore differ from the direct chunks and must retain the original path.
    request = _request(head, True, torch.randn(1, 5), observations=torch.arange(24, 260))
    query, key = torch.randn(1, 2, 260, 8), torch.randn(1, 2, 260, 8)
    with patch.object(alignment, '_attention_readout_chunk', wraps=alignment._attention_readout_chunk) as direct:
        packet = alignment.collect_attention_readout(query, key, request)[0]
    assert direct.call_count > 0
    assert not packet.cached_probabilities


@pytest.mark.parametrize('detach', [True, False])
def test_trainable_additive_mask_keeps_its_original_gradient(detach):
    torch.manual_seed(614)
    reference = _head(torch.float32)
    candidate = deepcopy(reference)
    inputs = [tuple(torch.randn(1, 2, 260, 8) for _ in range(2)) for _ in range(3)]
    context = torch.randn(1, 5)
    mask = torch.zeros(1, 2, 260, 260)
    mask[..., 2] = -0.125
    mask.requires_grad_()
    expected = _evaluate(reference, inputs, context, detach, _legacy_collection, mask=mask)
    with patch.object(
        alignment, '_shared_readout_probabilities', wraps=alignment._shared_readout_probabilities
    ) as shared:
        observed = _evaluate(candidate, inputs, context, detach, alignment.collect_attention_readout, mask=mask)
    assert shared.call_count == 0
    assert observed[2]['mask'].abs().sum() > 0
    torch.testing.assert_close(observed[0], expected[0], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(observed[1], expected[1], atol=1e-6, rtol=1e-5)
    for name, value in expected[2].items():
        assert (value is None) == (observed[2][name] is None), name
        if value is not None:
            torch.testing.assert_close(observed[2][name], value, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize('detach', [True, False])
def test_mismatched_request_and_head_chunks_keep_legacy_composition(detach):
    torch.manual_seed(615)
    reference = _head(torch.float32)
    candidate = deepcopy(reference)
    # Both chunk sizes produce three chunks for260rows, so a count-only cache
    # check is insufficient: every cached query grouping must also match.
    reference.query_chunk_size = candidate.query_chunk_size = 129
    inputs = [tuple(torch.randn(1, 2, 260, 8) for _ in range(2)) for _ in range(3)]
    context = torch.randn(1, 5)
    expected = _evaluate(reference, inputs, context, detach, _legacy_collection)
    with patch.object(
        alignment, '_attention_composition_chunk', wraps=alignment._attention_composition_chunk
    ) as composed:
        observed = _evaluate(candidate, inputs, context, detach, alignment.collect_attention_readout)
    assert composed.call_count > 0
    torch.testing.assert_close(observed[0], expected[0], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(observed[1], expected[1], atol=1e-6, rtol=1e-5)
    for name, value in expected[2].items():
        assert (value is None) == (observed[2][name] is None), name
        if value is not None:
            torch.testing.assert_close(observed[2][name], value, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize('detach', [True, False])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_absent_phonemes_preserve_unused_route_gradient_semantics(detach, dtype):
    torch.manual_seed(616)
    reference = _head(dtype)
    candidate = deepcopy(reference)
    inputs = [tuple(torch.randn(1, 2, 260, 8).to(dtype) for _ in range(2)) for _ in range(3)]
    context = torch.randn(1, 5).to(dtype)
    expected = _evaluate(reference, inputs, context, detach, _legacy_collection, phonemes=())
    observed = _evaluate(candidate, inputs, context, detach, alignment.collect_attention_readout, phonemes=())
    # An unused route must retain grad=None. Materializing a zero gradient would
    # change AdamW's weight-decay/momentum behavior and DDP unused-parameter semantics.
    assert expected[2]['composition_path_logits'] is None
    assert observed[2]['composition_path_logits'] is None
    torch.testing.assert_close(observed[0], expected[0], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(observed[1], expected[1], atol=1e-4, rtol=1e-4)
    for name, value in expected[2].items():
        assert (value is None) == (observed[2][name] is None), name
        if value is not None:
            torch.testing.assert_close(observed[2][name], value, atol=1e-6, rtol=1e-4)
