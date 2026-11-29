# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from nemo.collections.tts.modules.attention_alignment import (
    AttentionAlignmentTurn,
    AttentionReadout,
    AttentionReadoutRequest,
    StreamingTimestampSession,
    attention_readout_loss,
    build_token_timestamps,
    collect_attention_readout,
)

pytestmark = pytest.mark.unit


def _request(rows=(1, 3), keys=(0, 2), starts=(0, 1), ends=(1, 2), detach=True, chunk=128):
    turn = AttentionAlignmentTurn(0, torch.tensor(rows), torch.tensor(keys), torch.tensor(starts), torch.tensor(ends))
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
