# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from nemo.collections.tts.modules.attention_alignment import (
    AttentionAlignmentTurn,
    AttentionReadout,
    AttentionReadoutRequest,
    attention_readout_loss,
    collect_attention_readout,
)
from nemo.collections.tts.modules.nemotron_h_decoder import (
    NemotronHConfig,
    NemotronHFlashAttention2,
    NemotronHForCausalLM,
    NemotronHModel,
)

pytestmark = pytest.mark.unit


def _config():
    return NemotronHConfig(
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=16,
        vocab_size=16,
        num_hidden_layers=3,
        hybrid_override_pattern='*-*',
        residual_in_fp32=False,
        use_cache=False,
    )


def _request(detach=True):
    return AttentionReadoutRequest(
        [
            AttentionAlignmentTurn(
                0, torch.tensor([2, 3]), torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([1, 2])
            ),
        ],
        detach_inputs=detach,
        query_chunk_size=1,
    )


@pytest.mark.parametrize('checkpointing', [False, True])
@pytest.mark.parametrize('detach', [False, True])
@pytest.mark.parametrize('qk_adapters', [False, True])
def test_backbone_returns_all_layers_and_heads_without_changing_hidden_states(checkpointing, detach, qk_adapters):
    torch.manual_seed(5)
    model = NemotronHModel(_config()).train()
    model.gradient_checkpointing = checkpointing
    inputs = torch.randn(1, 4, 8)
    ordinary = model(inputs_embeds=inputs).last_hidden_state
    head = _head(model.config, qk_adapters=qk_adapters)
    request = head.prepare_request(_request(detach))
    observed = model(inputs_embeds=inputs, attention_readout=request)
    torch.testing.assert_close(observed.last_hidden_state, ordinary, rtol=0, atol=0)
    assert observed.attention_readout_features[0].shape == (4, 2, 3)
    assert observed.attention_readout_features[0].requires_grad is (qk_adapters or not detach)
    loss, metrics = attention_readout_loss(head(observed.attention_readout_features), request)
    loss.backward()
    assert metrics['valid_frames'] == 2 and head.up.weight.grad.abs().sum() > 0
    for block in (model.layers[0], model.layers[2]):
        gradient = block.mixer.q_proj.weight.grad
        assert (gradient is None) is detach
        if not detach:
            assert gradient.abs().sum() > 0 and torch.isfinite(gradient).all()


@pytest.mark.parametrize('checkpointing', [False, True])
def test_qk_adapters_route_by_attention_ordinal_and_train_every_layer_and_query_head(checkpointing):
    torch.manual_seed(16)
    model = NemotronHModel(_config()).train()
    model.gradient_checkpointing = checkpointing
    head = _head(model.config, qk_adapters=True)
    with torch.no_grad():
        for adapter in head.qk_adapters:
            adapter.query_up.normal_(std=0.02)
            adapter.key_up.normal_(std=0.02)
    request = head.prepare_request(_request())
    path = 'nemo.collections.tts.modules.nemotron_h_decoder.collect_attention_readout'
    with patch(path, wraps=collect_attention_readout) as collect:
        output = model(inputs_embeds=torch.randn(1, 4, 8), attention_readout=request)
    assert [call.kwargs['layer_index'] for call in collect.call_args_list] == [0, 1]
    loss, _ = attention_readout_loss(head(output.attention_readout_features), request)
    loss.backward()
    for adapter in head.qk_adapters:
        for parameter in adapter.parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert parameter.grad.reshape(2, -1).abs().sum(-1).gt(0).all()
    assert all(parameter.grad is None for parameter in model.parameters())


def test_passive_detached_collection_preserves_original_tts_gradients_exactly():
    torch.manual_seed(6)
    baseline = NemotronHModel(_config())
    observed = deepcopy(baseline)
    inputs = torch.randn(1, 4, 8)
    baseline(inputs_embeds=inputs).last_hidden_state.square().sum().backward()
    observed(inputs_embeds=inputs, attention_readout=_request()).last_hidden_state.square().sum().backward()
    for expected, actual in zip(baseline.parameters(), observed.parameters()):
        if expected.grad is None:
            assert actual.grad is None
        else:
            torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)


@pytest.mark.parametrize('qk_adapters', [False, True])
def test_cached_gqa_readout_matches_full_sequence_and_does_not_change_cache(qk_adapters):
    torch.manual_seed(7)
    model = NemotronHModel(_config()).eval()
    inputs = torch.randn(1, 4, 8)
    head = _head(model.config, qk_adapters=qk_adapters)
    with torch.no_grad():
        for adapter in head.qk_adapters:
            adapter.query_up.normal_(std=0.02)
            adapter.key_up.normal_(std=0.02)
    request = head.prepare_request(
        AttentionReadoutRequest(
            [
                AttentionAlignmentTurn(
                    0, torch.tensor([3]), torch.tensor([0, 1]), torch.tensor([1]), torch.tensor([2])
                ),
            ]
        )
    )
    with torch.no_grad():
        full = model(inputs_embeds=inputs, attention_readout=request)
        prefill = model(inputs_embeds=inputs[:, :3], use_cache=True)
        cached = model(
            inputs_embeds=inputs[:, 3:],
            cache_params=prefill.past_key_values,
            cache_position=torch.tensor([3]),
            use_cache=True,
            attention_readout=request,
        )
        baseline_prefill = model(inputs_embeds=inputs[:, :3], use_cache=True)
        ordinary = model(
            inputs_embeds=inputs[:, 3:],
            cache_params=baseline_prefill.past_key_values,
            cache_position=torch.tensor([3]),
            use_cache=True,
        )
    torch.testing.assert_close(
        cached.attention_readout_features[0], full.attention_readout_features[0], atol=1e-6, rtol=1e-5
    )
    torch.testing.assert_close(cached.last_hidden_state, full.last_hidden_state[:, -1:], atol=1e-6, rtol=1e-5)
    assert cached.past_key_values.get_seq_length() == 4
    torch.testing.assert_close(cached.last_hidden_state, ordinary.last_hidden_state, atol=0, rtol=0)
    for expected, actual in zip(ordinary.past_key_values.key_cache, cached.past_key_values.key_cache):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for expected, actual in zip(ordinary.past_key_values.value_cache, cached.past_key_values.value_cache):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize('flash_available', [False, True])
@pytest.mark.parametrize('qk_adapters', [False, True])
def test_flash_and_fallback_capture_actual_qk_without_modifying_the_attention_output(flash_available, qk_adapters):
    torch.manual_seed(8)
    config = _config()
    mixer = NemotronHFlashAttention2(config, 0).eval()
    inputs = torch.randn(1, 4, 8)
    head = AttentionReadout(
        1, 2, 8, qk_adapters=qk_adapters, head_dim=config.head_dim, query_hidden_size=8, key_hidden_size=4
    )
    request = head.prepare_request(_request())

    def flash(q, k, v, mask, q_len, **kwargs):
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=q_len > 1
        ).transpose(1, 2)

    path = 'nemo.collections.tts.modules.nemotron_h_decoder'
    with patch(f'{path}.FLASH_ATTN_AVAILABLE', flash_available), patch(f'{path}._flash_attention_forward', flash):
        ordinary = mixer(inputs)
        observed = mixer(inputs, attention_readout=request)
    assert len(ordinary) == 3 and len(observed) == 4
    torch.testing.assert_close(observed[0], ordinary[0], atol=0, rtol=0)
    assert observed[3][0].shape == (2, 2, 3)


def test_causal_lm_exposes_features_and_preserves_disabled_return_contract():
    torch.manual_seed(9)
    model = NemotronHForCausalLM(_config())
    inputs = torch.tensor([[1, 2, 3, 4]])
    ordinary = model(input_ids=inputs)
    observed = model(input_ids=inputs, attention_readout=_request())
    torch.testing.assert_close(observed.logits, ordinary.logits, atol=0, rtol=0)
    assert ordinary.attention_readout_features is None
    assert observed.attention_readout_features[0].shape == (4, 2, 3)
    assert len(model.backbone(input_ids=inputs, return_dict=False)) == 1
    assert len(model.backbone(input_ids=inputs, attention_readout=_request(), return_dict=False)) == 2


def _head(config, *, qk_adapters):
    return AttentionReadout(
        2,
        config.num_attention_heads,
        8,
        query_chunk_size=1,
        qk_adapters=qk_adapters,
        head_dim=config.head_dim,
        query_hidden_size=8,
        key_hidden_size=4,
    )
