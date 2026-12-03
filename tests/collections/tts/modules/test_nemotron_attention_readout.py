# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from nemo.collections.tts.modules.attention_alignment import (
    AttentionAlignmentTurn,
    AttentionReadout,
    AttentionReadoutRequest,
    StreamingTimestampSession,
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


@pytest.mark.parametrize('checkpointing', [False, True])
@pytest.mark.parametrize('frozen', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_native_composition_and_context_routing_train_without_changing_the_backbone(checkpointing, frozen, dtype):
    torch.manual_seed(94)
    model = NemotronHModel(_config()).to(dtype).train().requires_grad_(not frozen)
    model.gradient_checkpointing = checkpointing
    head = AttentionReadout(
        2, 2, 8, use_attention_composition=True, use_context_conditioning=True, context_dim=8, context_hidden_size=4
    ).to(dtype)
    with torch.no_grad():
        head.context_up.weight.normal_(std=0.1)
    context = torch.randn(1, 8, dtype=dtype, requires_grad=True)
    request = head.prepare_request(
        AttentionReadoutRequest(
            [
                AttentionAlignmentTurn(
                    0,
                    torch.tensor([2, 3]),
                    torch.tensor([0, 1]),
                    torch.tensor([0, 1]),
                    intermediate_positions=torch.tensor([1, 2]),
                )
            ],
            text_context=context,
            query_chunk_size=1,
        )
    )
    inputs = torch.randn(1, 4, 8, dtype=dtype)
    ordinary = model(inputs_embeds=inputs)
    output = model(inputs_embeds=inputs, attention_readout=request)
    torch.testing.assert_close(output.last_hidden_state, ordinary.last_hidden_state, atol=0, rtol=0)
    assert len(output.attention_readout_features[0]) == 2
    assert output.attention_readout_features[0][0].direct.shape == (2, 2, 3)
    loss, _ = attention_readout_loss(head(output.attention_readout_features, request), request)
    loss.backward()
    assert context.grad is None and all(parameter.grad is None for parameter in model.parameters())
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in head.parameters())


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_composed_native_cached_inference_matches_full_sequence_and_preserves_tts_kv(dtype):
    torch.manual_seed(95)
    model = NemotronHModel(_config()).to(dtype).eval()
    head = AttentionReadout(
        2, 2, 8, use_attention_composition=True, use_context_conditioning=True, context_dim=8, context_hidden_size=4
    ).to(dtype)
    with torch.no_grad():
        head.context_up.weight.normal_(std=0.1)
    context, inputs = torch.randn(1, 8, dtype=dtype), torch.randn(1, 6, 8, dtype=dtype)
    full_request = head.prepare_request(
        AttentionReadoutRequest(
            [
                AttentionAlignmentTurn(
                    0,
                    torch.tensor([4, 5]),
                    torch.tensor([0, 1]),
                    torch.tensor([0, 1]),
                    intermediate_positions=torch.tensor([2, 3]),
                )
            ],
            text_context=context,
        )
    )
    session = StreamingTimestampSession(1, 0.08, 1)
    observed, cache, baseline_cache = [], None, None
    with torch.no_grad():
        full = model(inputs_embeds=inputs, attention_readout=full_request)
        expected = head(full.attention_readout_features, full_request)[0]
        for position in range(inputs.size(1)):
            if position < 2:
                session.register_text(0, position, position + 7)
            if position in (2, 3):
                session.register_phoneme(0, position)
            request = head.prepare_request(replace(session.make_readout_request(position), text_context=context))
            kwargs = dict(
                inputs_embeds=inputs[:, position : position + 1],
                use_cache=True,
                cache_position=torch.tensor([position]),
            )
            output = model(**kwargs, past_key_values=cache, attention_readout=request)
            baseline = model(**kwargs, past_key_values=baseline_cache)
            cache, baseline_cache = output.past_key_values, baseline.past_key_values
            torch.testing.assert_close(output.last_hidden_state, baseline.last_hidden_state, atol=0, rtol=0)
            for actual, original in zip(cache.key_cache, baseline_cache.key_cache):
                torch.testing.assert_close(actual, original, atol=0, rtol=0)
            for actual, original in zip(cache.value_cache, baseline_cache.value_cache):
                torch.testing.assert_close(actual, original, atol=0, rtol=0)
            values = head(output.attention_readout_features, request)[0]
            if position >= 4:
                observed.append(values)
        torch.testing.assert_close(torch.cat(observed), expected, atol=3e-3, rtol=3e-3)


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


def _request(detach=True, language=None):
    return AttentionReadoutRequest(
        [
            AttentionAlignmentTurn(
                0,
                torch.tensor([2, 3]),
                torch.tensor([0, 1]),
                torch.tensor([0, 1]),
                torch.tensor([1, 2]),
                language=language,
            ),
        ],
        detach_inputs=detach,
        query_chunk_size=1,
    )


@pytest.mark.parametrize('checkpointing', [False, True])
@pytest.mark.parametrize('detach', [False, True])
@pytest.mark.parametrize(
    'qk_adapters,use_attended_values,use_language_conditioning',
    [(False, False, False), (True, False, False), (False, True, False), (False, True, True)],
)
def test_backbone_returns_all_layers_and_heads_without_changing_hidden_states(
    checkpointing, detach, qk_adapters, use_attended_values, use_language_conditioning
):
    torch.manual_seed(5)
    model = NemotronHModel(_config()).train()
    model.gradient_checkpointing = checkpointing
    inputs = torch.randn(1, 4, 8)
    ordinary = model(inputs_embeds=inputs).last_hidden_state
    head = _head(
        model.config,
        qk_adapters=qk_adapters,
        use_attended_values=use_attended_values,
        use_language_conditioning=use_language_conditioning,
    )
    request = head.prepare_request(_request(detach, language='pt'))
    observed = model(inputs_embeds=inputs, attention_readout=request)
    torch.testing.assert_close(observed.last_hidden_state, ordinary, rtol=0, atol=0)
    assert observed.attention_readout_features[0].shape == (4, 2, 3)
    assert observed.attention_readout_features[0].requires_grad is (qk_adapters or use_attended_values or not detach)
    loss, metrics = attention_readout_loss(head(observed.attention_readout_features, request), request)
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


@pytest.mark.parametrize(
    'qk_adapters,use_attended_values,use_language_conditioning',
    [(False, False, False), (True, False, False), (False, True, False), (False, True, True)],
)
def test_cached_gqa_readout_matches_full_sequence_and_does_not_change_cache(
    qk_adapters, use_attended_values, use_language_conditioning
):
    torch.manual_seed(7)
    model = NemotronHModel(_config()).eval()
    inputs = torch.randn(1, 4, 8)
    head = _head(
        model.config,
        qk_adapters=qk_adapters,
        use_attended_values=use_attended_values,
        use_language_conditioning=use_language_conditioning,
    )
    with torch.no_grad():
        for adapter in head.qk_adapters:
            adapter.query_up.normal_(std=0.02)
            adapter.key_up.normal_(std=0.02)
            if use_language_conditioning:
                adapter.source_up.normal_(std=0.02)
                adapter.language_gates.weight[adapter.language_index('pt')] = torch.tensor([1.0, -1.0])
    request = head.prepare_request(
        AttentionReadoutRequest(
            [
                AttentionAlignmentTurn(
                    0,
                    torch.tensor([3]),
                    torch.tensor([0, 1]),
                    torch.tensor([1]),
                    torch.tensor([2]),
                    language='pt',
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
@pytest.mark.parametrize(
    'qk_adapters,use_attended_values,use_language_conditioning',
    [(False, False, False), (True, False, False), (False, True, False), (False, True, True)],
)
def test_flash_and_fallback_capture_actual_qk_without_modifying_the_attention_output(
    flash_available, qk_adapters, use_attended_values, use_language_conditioning
):
    torch.manual_seed(8)
    config = _config()
    mixer = NemotronHFlashAttention2(config, 0).eval()
    inputs = torch.randn(1, 4, 8)
    head = AttentionReadout(
        1,
        2,
        8,
        qk_adapters=qk_adapters,
        head_dim=config.head_dim,
        query_hidden_size=8,
        key_hidden_size=4,
        use_attended_values=use_attended_values,
        use_language_conditioning=use_language_conditioning,
        languages=('en', 'pt') if use_language_conditioning else (),
    )
    request = head.prepare_request(_request(language='pt'))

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


def test_attended_value_readout_cannot_observe_future_inputs():
    torch.manual_seed(23)
    model = NemotronHModel(_config()).eval()
    head = _head(model.config, qk_adapters=False, use_attended_values=True)
    with torch.no_grad():
        for adapter in head.qk_adapters:
            adapter.query_up.normal_(std=0.1)
            adapter.key_up.normal_(std=0.1)
    request = head.prepare_request(_request())
    inputs = torch.randn(1, 6, 8)
    before = model(inputs_embeds=inputs, attention_readout=request).attention_readout_features
    inputs[:, 4:] = torch.randn_like(inputs[:, 4:]) * 100
    after = model(inputs_embeds=inputs, attention_readout=request).attention_readout_features
    torch.testing.assert_close(before[0], after[0], rtol=0, atol=0)


@pytest.mark.parametrize('checkpointing', [False, True])
def test_language_conditioned_readout_trains_when_the_entire_backbone_is_frozen(checkpointing):
    torch.manual_seed(33)
    model = NemotronHModel(_config()).train().requires_grad_(False)
    model.gradient_checkpointing = checkpointing
    head = _head(model.config, qk_adapters=False, use_attended_values=True, use_language_conditioning=True)
    request = head.prepare_request(_request(language='pt'))
    inputs = torch.randn(1, 4, 8)
    ordinary = model(inputs_embeds=inputs)
    output = model(inputs_embeds=inputs, attention_readout=request)
    torch.testing.assert_close(output.last_hidden_state, ordinary.last_hidden_state, atol=0, rtol=0)
    attention_readout_loss(head(output.attention_readout_features, request), request)[0].backward()
    assert all(parameter.grad is None for parameter in model.parameters())
    for adapter in head.qk_adapters:
        assert adapter.source_up.grad is not None and adapter.source_up.grad.abs().sum() > 0
        gradient = adapter.language_gates.weight.grad
        assert gradient is not None and gradient[adapter.language_index('pt')].abs().sum() > 0


def _head(config, *, qk_adapters, use_attended_values=False, use_language_conditioning=False):
    return AttentionReadout(
        2,
        config.num_attention_heads,
        8,
        query_chunk_size=1,
        qk_adapters=qk_adapters,
        head_dim=config.head_dim,
        query_hidden_size=8,
        key_hidden_size=4,
        use_attended_values=use_attended_values,
        use_language_conditioning=use_language_conditioning,
        languages=('en', 'pt') if use_language_conditioning else (),
    )
