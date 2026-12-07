# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf

from nemo.collections.tts.models.nemotron_tts.v2.base import NemotronTTSBase, TrainingMode
from nemo.collections.tts.models.nemotron_tts.v2.model import NemotronTTSModel
from nemo.collections.tts.modules.attention_alignment import AttentionAlignmentTurn, AttentionReadoutRequest
from nemo.core.classes import ModelPT
from tests.collections.tts.models.test_nemotron_asr_word_start_attention import MAPPING, _anchor_model, _anchors
from tests.collections.tts.models.test_nemotron_ctc_timestamp_head import _batch
from tests.collections.tts.models.test_nemotron_timestamp_head import _packed_text
from tests.collections.tts.modules.nemotron_tts.v2.test_streaming_timestamps_model import _init_stream
from tests.collections.tts.modules.nemotron_tts.v2.test_training_model import _inputs

pytestmark = pytest.mark.unit


def test_readout_defaults_preserve_the_tts_random_generator_state():
    model = _anchor_model(enabled=False)
    model.use_attention_readout = True
    before = torch.random.get_rng_state()
    model._init_attention_readout(OmegaConf.create({}))
    assert torch.equal(torch.random.get_rng_state(), before)
    assert model.attention_readout_config == dict(
        detach_inputs=True,
        detach_until_step=None,
        freeze_tts=False,
        hidden_size=144,
        readout_type='pointwise',
        encoder_layers=2,
        encoder_kernel_size=3,
        loss_weight=0.1,
        query_chunk_size=128,
        use_qk_adapters=False,
        use_attended_values=False,
        use_attention_composition=False,
        composition_num_routes=4,
        use_context_conditioning=False,
        context_hidden_size=32,
        use_language_conditioning=False,
        languages=[],
        query_hidden_size=144,
        key_hidden_size=16,
        word_mask=dict(enabled=False, start_band_width=0.5, band_width=1.0, look_back_tokens=1, look_ahead_tokens=1),
        boundary_head=dict(enabled=False, projection_size=128, pos_weight=3.0, loss_weight=0.1),
        blank_alignment=dict(
            enabled=False, boundary_tolerance_frames=1.0, min_silence_frames=3, monotonic_loss_weight=1.0
        ),
    )
    assert any(parameter.requires_grad for parameter in model.attention_readout.parameters())


def test_loading_frozen_readout_teacher_preserves_tts_random_generator_and_caches_once():
    model = _readout_model()
    teacher = model._timestamp_teacher
    delattr(model, '_timestamp_teacher')

    def construct(config):
        torch.rand(19)
        return teacher

    factory = 'nemo.collections.tts.modules.nemotron_tts.v2.nemotron_asr_aligner.NemotronASRTimestampAligner'
    with patch(factory, side_effect=construct) as load:
        before = torch.random.get_rng_state()
        assert model._get_timestamp_teacher() is teacher
        assert torch.equal(torch.random.get_rng_state(), before)
        assert model._get_timestamp_teacher() is teacher
    assert load.call_count == 1
    assert not teacher.calls


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_readout_text_context_pools_only_actual_context_text_and_detaches_it(dtype):
    context = torch.arange(42, dtype=torch.float32).reshape(2, 7, 3).to(dtype).requires_grad_()
    lengths, text_lengths = torch.tensor([5, 7]), torch.tensor([2, 0])
    pooled = NemotronTTSBase._readout_text_context(context, lengths, text_lengths)
    expected = torch.stack((context[0, 3:5].detach().float().mean(0), torch.zeros(3)))
    torch.testing.assert_close(pooled, expected)
    assert pooled.dtype == torch.float32 and not pooled.requires_grad
    changed = context.detach().clone()
    changed[0, :3] = -1000
    changed[0, 5:] = 1000
    changed[1] = 1000
    torch.testing.assert_close(NemotronTTSBase._readout_text_context(changed, lengths, text_lengths), pooled)


@pytest.mark.parametrize('readout_type', ['pointwise', 'causal_encoder'])
def test_composed_readout_uses_detached_context_text_without_a_language_registry(readout_type):
    model = _readout_model(use_attention_composition=True, use_context_conditioning=True, readout_type=readout_type)
    with (
        patch(MAPPING, side_effect=_anchors),
        patch.object(
            model.attention_readout, 'prepare_request', wraps=model.attention_readout.prepare_request
        ) as prepare,
    ):
        output = model.process_batch(**_inputs(model), timestamp_batch=_batch(), mode='val')
    request = prepare.call_args.args[0]
    assert request.text_context.shape == (1, model.cfg.embedding_dim)
    assert not request.text_context.requires_grad
    assert model.attention_readout.languages == ()
    output.attention_readout_loss.backward()
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for name, parameter in model.attention_readout.named_parameters()
        if 'context_' in name
    )
    assert all(
        parameter.grad is None
        for name, parameter in model.named_parameters()
        if not name.startswith('attention_readout.')
    )


def test_composed_readout_phoneme_positions_use_consumed_inputs_delays_and_response_bounds():
    model = _readout_model(use_attention_composition=True)
    model.phoneme_tokenizer = SimpleNamespace(pad=0, bos_token_id=1, eos_token_id=2)
    model.phoneme_stacking_factor = 1
    tokens = torch.tensor([[[1, 4, 0, 2, 1, 5, 6, 2]]])
    targets = [
        dict(batch_index=0, turn_index=i, start_frame=start, end_frame=end)
        for i, (start, end) in enumerate(((0, 4), (4, 8)))
    ]
    positions = model._readout_phoneme_positions(targets, tokens, torch.tensor([7]), torch.tensor([9]))
    assert positions[0, 0].tolist() == [10]
    assert positions[0, 1].tolist() == [14, 15]
    assert model._readout_phoneme_positions(targets, tokens, torch.tensor([8]), torch.tensor([9]), dropped=True) == {}


def test_composed_readout_maps_two_stacked_phoneme_turns_from_the_original_loader_clock():
    model = _readout_model(use_attention_composition=True)
    _enable_test_phonemes(model)
    model.phoneme_stacking_factor = 2
    raw = torch.tensor([[[1, 4, 5, 2, 0, 0, 1, 6, 7, 2, 0, 0]]])
    tokens, lengths = model.stack_codes(raw, torch.tensor([12]), 1, 2, 2, 1)
    targets = [
        dict(batch_index=0, turn_index=i, start_frame=start, end_frame=end)
        for i, (start, end) in enumerate(((0, 6), (6, 12)))
    ]
    assert model._phoneme_content_mask(tokens).nonzero()[:, 1].tolist() == [1, 4]
    positions = model._readout_phoneme_positions(targets, tokens, lengths, torch.tensor([9]))
    assert positions[0, 0].tolist() == [10]
    assert positions[0, 1].tolist() == [13]


def test_composed_readout_excludes_phoneme_stacks_crossing_a_response_boundary():
    model = _readout_model(use_attention_composition=True)
    _enable_test_phonemes(model)
    model.phoneme_stacking_factor = 2
    raw = torch.tensor([[[1, 4, 5, 6, 7, 2]]])
    tokens, lengths = model.stack_codes(raw, torch.tensor([6]), 1, 2, 2, 1)
    targets = [
        dict(batch_index=0, turn_index=i, start_frame=start, end_frame=end)
        for i, (start, end) in enumerate(((0, 2), (2, 6)))
    ]
    positions = model._readout_phoneme_positions(targets, tokens, lengths, torch.tensor([9]))
    assert positions[0, 0].numel() == 0
    assert positions[0, 1].tolist() == [11]


@pytest.mark.parametrize('corruption_mode', [None, 'repeat_skip'])
@pytest.mark.parametrize('readout_type', ['pointwise', 'causal_encoder'])
def test_composed_readout_training_passes_actual_phoneme_inputs_to_the_attention_request(
    corruption_mode, readout_type
):
    model = _readout_model(use_attention_composition=True, readout_type=readout_type)
    _enable_test_phonemes(model)
    inputs = _inputs(model)
    inputs.update(phoneme_tokens=torch.tensor([[1, 4, 5, 0, 2]]), phoneme_tokens_lens=torch.tensor([5]))
    original = model.prepare_phoneme_channel_embeddings

    def prepare(*args, **kwargs):
        result = list(original(*args, **kwargs))
        result[-1] = corruption_mode
        return tuple(result)

    with (
        patch(MAPPING, side_effect=_anchors),
        patch.object(model, 'prepare_phoneme_channel_embeddings', side_effect=prepare),
        patch.object(model, 'forward', wraps=model.forward) as forward,
        patch.object(model, '_readout_phoneme_positions', wraps=model._readout_phoneme_positions) as positions,
    ):
        output = model.process_batch(**inputs, timestamp_batch=_batch(), mode='val')
    request = forward.call_args.kwargs['attention_readout']
    delay = int(positions.call_args.args[3][0])
    assert len(request.turns) == 1
    if corruption_mode == 'repeat_skip':
        assert request.turns[0].intermediate_positions is None
    else:
        assert request.turns[0].intermediate_positions.tolist() == [delay + 1, delay + 2]
    layers = sum(layer.block_type == 'attention' for layer in model.decoder.layers)
    assert model.attention_readout.num_channels == layers * model.decoder.config.num_attention_heads + 4 * (layers - 1)
    output.attention_readout_loss.backward()
    assert all(parameter.grad is not None for parameter in model.attention_readout.parameters())


@pytest.mark.parametrize('input_token,expected', [(0, False), (1, False), (2, False), (4, True)])
def test_streaming_composition_marks_the_phoneme_actually_consumed_before_predictions(input_token, expected):
    model = _readout_model(use_attention_composition=True)
    _enable_test_phonemes(model)
    model.configure_timestamps(enabled=True)
    state = _init_stream(model)
    with torch.inference_mode():
        state.context_position.copy_(state.full_context_lens)
        state.turn_text_tokens_seen.fill_(20)
        state.text_tokens_seen.fill_(20)
        state.phoneme_steps.fill_(1)
        state.phoneme_stream_ended.zero_()
        state.phoneme_eos_detected.zero_()
        state.finished.zero_()
        state.last_phoneme_tokens = torch.full((2, 1), input_token)
        _, _, needs_phoneme, _ = model._prepare_streaming_input(state, None, False)
    assert needs_phoneme.all()
    assert state.timestamp_phoneme_input.tolist() == [expected, expected]
    assert state.last_phoneme_tokens.eq(input_token).all()


def test_four_route_streaming_composition_warms_its_cache_before_audio_and_resets_only_alignment_state():
    model = _readout_model(use_attention_composition=True, use_context_conditioning=True)
    _enable_test_phonemes(model)
    model.configure_timestamps(enabled=True)
    state = _init_stream(model)
    state.config.training_mode = TrainingMode('streaming', 0, 4, 0)
    codes = torch.zeros(2, model.num_audio_codebooks * model.frame_stacking_factor, dtype=torch.long)
    warmed_before_audio = False
    with (
        patch.object(model, '_predict_phoneme_tokens', return_value=torch.full((2, 1), 4)),
        patch.object(model, '_predict_audio_codes', return_value=(codes, codes)),
    ):
        for token in range(7, 13):
            previous_length = state.cache_seq_len
            state, audio_codes, _ = model.streaming_step(state, torch.full((2,), token))
            assert state.cache_seq_len == previous_length + 1
            warmed_before_audio |= bool(state.timestamp_session._composition_cache) and audio_codes is None
    assert warmed_before_audio and state.timestamp_session._composition_cache
    layers = sum(layer.block_type == 'attention' for layer in model.decoder.layers)
    assert model.attention_readout.num_channels == layers * model.decoder.config.num_attention_heads + 4 * (layers - 1)
    cache, length = state.past_key_values, state.cache_seq_len
    model.reset_timestamp_turn(state)
    assert not state.timestamp_session._composition_cache
    assert state.past_key_values is cache and state.cache_seq_len == length
    assert not model._timestamp_teacher.calls


@pytest.mark.parametrize('detach_inputs', [True, False])
@pytest.mark.parametrize('qk_adapters', [False, True])
def test_readout_loss_gradient_isolation_is_configurable_for_all_backbone_attention_layers(detach_inputs, qk_adapters):
    model = _readout_model(detach_inputs=detach_inputs, qk_adapters=qk_adapters)
    with patch(MAPPING, side_effect=_anchors):
        output = model.process_batch(**_inputs(model), timestamp_batch=_batch(), mode='val')
    output.attention_readout_loss.backward()
    assert any(_nonzero(parameter.grad) for parameter in model.attention_readout.parameters())
    for layer in model.decoder.layers:
        if layer.block_type == 'attention':
            q_grad = layer.mixer.q_proj.weight.grad
            k_grad = layer.mixer.k_proj.weight.grad
            if detach_inputs:
                assert q_grad is None and k_grad is None
            else:
                assert q_grad is not None and k_grad is not None
                head_grads = q_grad.reshape(model.decoder.config.num_attention_heads, -1)
                assert head_grads.abs().sum(dim=1).gt(0).all()
                assert _nonzero(k_grad)
    if detach_inputs:
        assert all(
            parameter.grad is None
            for name, parameter in model.named_parameters()
            if not name.startswith('attention_readout.')
        )
    assert all(parameter.grad is None for parameter in model.acoustic_codes_predictor.parameters())
    assert all(parameter.grad is None for parameter in model._timestamp_teacher.parameters())
    for adapter in model.attention_readout.qk_adapters:
        for parameter in (adapter.query_up, adapter.key_up):
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert parameter.grad.flatten(1).abs().sum(-1).gt(0).all()


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('checkpointed', [False, True])
@pytest.mark.parametrize('detach_until_step', [0, 10000])
def test_readout_detachment_schedule_switches_gradients_and_clipping_without_rebuilding_parameters(
    dtype, checkpointed, detach_until_step
):
    model = _readout_model(
        readout_type='causal_encoder',
        use_attention_composition=True,
        use_context_conditioning=True,
        detach_until_step=detach_until_step,
    ).to(dtype=dtype)
    model.decoder.gradient_checkpointing = checkpointed
    model._trainer = SimpleNamespace(global_step=0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    parameters = tuple((id(p), p.requires_grad) for group in optimizer.param_groups for p in group['params'])
    metric_keys = None
    for step in (0, 9999, 10000, 10001):
        model.zero_grad(set_to_none=True)
        model._trainer.global_step = step
        detached = step < detach_until_step
        with patch(MAPPING, side_effect=_anchors), patch.object(model, 'forward', wraps=model.forward) as forward:
            output = model.process_batch(**_inputs(model), timestamp_batch=_batch(), mode='val')
        request = forward.call_args.kwargs['attention_readout']
        assert request.detach_inputs is detached
        assert output.attention_readout_metrics['detach_inputs'] == int(detached)
        assert model.attention_readout_config['detach_inputs'] is True
        keys = tuple(output.attention_readout_metrics)
        if metric_keys is not None:
            assert keys == metric_keys
        metric_keys = keys
        assert output.attention_readout_loss.dtype == torch.float32
        assert torch.isfinite(output.attention_readout_loss)
        output.attention_readout_loss.backward()
        assert any(_nonzero(p.grad) for p in model.attention_readout.parameters())
        for layer in model.decoder.layers:
            if layer.block_type == 'attention':
                for parameter in (layer.mixer.q_proj.weight, layer.mixer.k_proj.weight):
                    if detached:
                        assert parameter.grad is None
                    else:
                        assert _nonzero(parameter.grad) and torch.isfinite(parameter.grad).all()
        assert all(p.grad is None for p in model.acoustic_codes_predictor.parameters())
        assert all(p.grad is None for p in model._timestamp_teacher.parameters())
        with patch.object(ModelPT, 'configure_gradient_clipping', autospec=True) as clip:
            model.configure_gradient_clipping(optimizer, 1.0, 'norm')
        assert clip.call_count == (2 if detached else 1)
        assert (
            tuple((id(p), p.requires_grad) for group in optimizer.param_groups for p in group['params']) == parameters
        )


@pytest.mark.parametrize('step', [9999, 10000, 15000])
def test_readout_detachment_schedule_uses_restored_optimizer_step_without_callback_state(step):
    previous = _readout_model(detach_until_step=10000)
    restored = _readout_model(detach_until_step=10000)
    restored.load_state_dict(previous.state_dict())
    restored._trainer = SimpleNamespace(global_step=step)
    with patch(MAPPING, side_effect=_anchors), patch.object(restored, 'forward', wraps=restored.forward) as forward:
        restored.process_batch(**_inputs(restored), timestamp_batch=_batch(), mode='val')
    assert forward.call_args.kwargs['attention_readout'].detach_inputs is (step < 10000)


@pytest.mark.parametrize('detach_inputs', [False, True])
def test_unset_readout_detachment_schedule_preserves_fixed_mode_after_10k_steps(detach_inputs):
    model = _readout_model(detach_inputs=detach_inputs)
    model._trainer = SimpleNamespace(global_step=15000)
    with patch(MAPPING, side_effect=_anchors), patch.object(model, 'forward', wraps=model.forward) as forward:
        output = model.process_batch(**_inputs(model), timestamp_batch=_batch(), mode='val')
    assert forward.call_args.kwargs['attention_readout'].detach_inputs is detach_inputs
    assert 'detach_inputs' not in output.attention_readout_metrics


@pytest.mark.parametrize(
    'options',
    [dict(detach_inputs=False), dict(freeze_tts=True), dict(blank_alignment=dict(enabled=True))],
)
def test_readout_detachment_schedule_rejects_incompatible_modes(options):
    with pytest.raises(ValueError, match='detach_until_step'):
        _readout_model(detach_until_step=10000, **options)


@pytest.mark.parametrize('qk_adapters,use_attended_values', [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize('freeze_tts', [False, True])
def test_bf16_true_readout_retains_finite_fp32_loss_and_detached_backbone(
    qk_adapters, use_attended_values, freeze_tts
):
    model = _readout_model(qk_adapters=qk_adapters, use_attended_values=use_attended_values, freeze_tts=freeze_tts).to(
        dtype=torch.bfloat16
    )
    with patch(MAPPING, side_effect=_anchors):
        output = model.process_batch(**_inputs(model), timestamp_batch=_batch(), mode='val')
    assert output.attention_readout_loss.dtype == torch.float32 and torch.isfinite(output.attention_readout_loss)
    (output.loss if freeze_tts else output.attention_readout_loss).backward()
    assert any(_nonzero(parameter.grad) for parameter in model.attention_readout.parameters())
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.attention_readout.parameters()
    )
    assert all(
        parameter.grad is None
        for name, parameter in model.named_parameters()
        if not name.startswith('attention_readout.')
    )


@pytest.mark.parametrize('qk_adapters', [False, True])
@pytest.mark.parametrize('detach_inputs', [False, True])
def test_frozen_tts_keeps_only_readout_in_optimizer_and_preserves_all_other_state(qk_adapters, detach_inputs):
    model = _readout_model(qk_adapters=qk_adapters, detach_inputs=detach_inputs)
    model.frozen_probe = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Dropout(0.75))
    model.attention_readout_config['freeze_tts'] = True
    model._freeze_tts_for_attention_readout()
    model.setup_optimizer_param_groups()
    parameters = model._optimizer_param_groups[0]['params']
    assert {id(parameter) for parameter in parameters} == {
        id(parameter) for parameter in model.attention_readout.parameters()
    }
    assert all(
        parameter.requires_grad is name.startswith('attention_readout.')
        for name, parameter in model.named_parameters()
    )
    frozen = {
        name: value.detach().clone()
        for name, value in (dict(model.named_parameters()) | dict(model.named_buffers())).items()
        if not name.startswith('attention_readout.')
    }
    before = {name: value.detach().clone() for name, value in model.attention_readout.named_parameters()}
    optimizer = torch.optim.AdamW(model._optimizer_param_groups, lr=1e-3, weight_decay=0.1)
    for _ in range(3):
        assert model.eval() is model and not model.attention_readout.training
        assert model.train() is model and model.training and model.attention_readout.training
        assert all(not child.training for name, child in model.named_children() if name != 'attention_readout')
        model.frozen_probe(torch.randn(4, 2))
        optimizer.zero_grad(set_to_none=True)
        with patch(MAPPING, side_effect=_anchors):
            output = model.process_batch(**_inputs(model), timestamp_batch=_batch(), mode='train')
        torch.testing.assert_close(
            output.loss, model.attention_readout_config['loss_weight'] * output.attention_readout_loss
        )
        assert output.codebook_loss is not None and output.acoustic_codes_predictor_loss is not None
        output.loss.backward()
        assert all(
            parameter.grad is None
            for name, parameter in model.named_parameters()
            if not name.startswith('attention_readout.')
        )
        optimizer.step()
    current = dict(model.named_parameters()) | dict(model.named_buffers())
    for name, expected in frozen.items():
        torch.testing.assert_close(current[name], expected, atol=0, rtol=0, msg=name)
    assert any(
        not torch.equal(parameter, before[name]) for name, parameter in model.attention_readout.named_parameters()
    )


def test_default_optimizer_groups_keep_their_membership_when_other_parameters_are_frozen():
    model = _readout_model(qk_adapters=True)
    model.setup_optimizer_param_groups()
    expected = [id(parameter) for parameter in model._optimizer_param_groups[0]['params']]
    parameter = next(model.decoder.parameters())
    parameter.requires_grad_(False)
    model.setup_optimizer_param_groups()
    assert [id(value) for value in model._optimizer_param_groups[0]['params']] == expected
    assert id(parameter) in expected


def test_constructor_freezes_training_modules_created_after_the_base_model():
    cfg = OmegaConf.create(dict(feature_masking=dict(_target_='torch.nn.BatchNorm1d', num_features=2)))

    def base_init(model, cfg, trainer=None):
        torch.nn.Module.__init__(model)
        model._cfg = cfg
        model.use_attention_readout = True
        model.attention_readout_config = dict(freeze_tts=True)
        model.attention_readout = torch.nn.Linear(2, 2)
        model.decoder = torch.nn.Linear(2, 2)
        model.timestamp_head_config = model.ctc_timestamp_head_config = model.tts_ctc_head_config = {}

    with (
        patch.object(NemotronTTSBase, '__init__', base_init),
        patch('nemo.collections.tts.models.nemotron_tts.v2.model.init_training_alignment'),
        patch.object(NemotronTTSModel, '_init_asr_word_start_attention'),
    ):
        model = NemotronTTSModel(cfg)
    assert isinstance(model.feature_masking, torch.nn.BatchNorm1d)
    assert not model.feature_masking.training
    assert all(not parameter.requires_grad for parameter in model.feature_masking.parameters())
    assert all(not parameter.requires_grad for parameter in model.decoder.parameters())
    assert model.training and model.attention_readout.training
    assert all(parameter.requires_grad for parameter in model.attention_readout.parameters())


@pytest.mark.parametrize('qk_adapters', [False, True])
@pytest.mark.parametrize('boundary_enabled', [False, True])
def test_detached_readout_preserves_tts_predictions_and_normal_training_gradients_exactly(
    qk_adapters, boundary_enabled
):
    baseline, observed = _readout_model(enabled=False), _readout_model(
        qk_adapters=qk_adapters, boundary_head=dict(enabled=boundary_enabled)
    )
    torch.manual_seed(31)
    expected = baseline.process_batch(**_inputs(baseline), mode='val')
    torch.manual_seed(31)
    with patch(MAPPING, side_effect=_anchors):
        actual = observed.process_batch(**_inputs(observed), timestamp_batch=_batch(), mode='val')
    torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)
    torch.testing.assert_close(actual.codebook_loss, expected.codebook_loss, atol=0, rtol=0)
    torch.testing.assert_close(
        actual.acoustic_codes_predictor_loss, expected.acoustic_codes_predictor_loss, atol=0, rtol=0
    )
    expected.loss.backward()
    actual.loss.backward()
    observed_parameters = dict(observed.named_parameters())
    for name, parameter in baseline.named_parameters():
        other = observed_parameters[name]
        if parameter.grad is None:
            assert other.grad is None, name
        else:
            torch.testing.assert_close(other.grad, parameter.grad, atol=0, rtol=0, msg=name)
    assert any(_nonzero(parameter.grad) for parameter in observed.attention_readout.parameters())


@pytest.mark.parametrize('qk_adapters', [False, True])
def test_detached_readout_gradient_clipping_preserves_synthesis_updates_and_ddp_gradient_views(qk_adapters):
    baseline, observed = _readout_model(enabled=False), _readout_model(qk_adapters=qk_adapters)
    observed_parameters = dict(observed.named_parameters())
    for index, (name, parameter) in enumerate(baseline.named_parameters()):
        parameter.grad = torch.full_like(parameter, 0.125 * (1 + index % 3))
        observed_parameters[name].grad = parameter.grad.clone()
    head_parameters = list(observed.attention_readout.parameters())
    buffer = torch.full((sum(parameter.numel() for parameter in head_parameters),), 10000.0)
    offset = 0
    for parameter in head_parameters:
        parameter.grad = buffer[offset : offset + parameter.numel()].view_as(parameter)
        offset += parameter.numel()
    head_views = [parameter.grad for parameter in head_parameters]
    expected_optimizer = torch.optim.SGD(baseline.parameters(), lr=0.1)
    observed_optimizer = torch.optim.SGD(observed.parameters(), lr=0.1)

    def clip(model, optimizer, gradient_clip_val, gradient_clip_algorithm):
        assert gradient_clip_algorithm == 'norm'
        parameters = [parameter for group in optimizer.param_groups for parameter in group['params']]
        torch.nn.utils.clip_grad_norm_(parameters, gradient_clip_val)

    with patch.object(ModelPT, 'configure_gradient_clipping', autospec=True, side_effect=clip) as parent:
        baseline.configure_gradient_clipping(expected_optimizer, 1.0, 'norm')
        observed.configure_gradient_clipping(observed_optimizer, 1.0, 'norm')
    assert parent.call_count == 3
    assert all(parameter.grad is view for parameter, view in zip(head_parameters, head_views))
    head_norm = torch.stack([parameter.grad.float().norm() for parameter in head_parameters]).norm()
    assert head_norm <= 1.000001
    expected_optimizer.step()
    observed_optimizer.step()
    for name, parameter in baseline.named_parameters():
        torch.testing.assert_close(observed_parameters[name], parameter, atol=0, rtol=0, msg=name)


@pytest.mark.parametrize('failure_call', [1, 2])
def test_detached_readout_clipping_restores_all_gradient_references_when_lightning_raises(failure_call):
    model = _readout_model()
    parameters = [next(model.decoder.parameters()), next(model.attention_readout.parameters())]
    for parameter in parameters:
        parameter.grad = torch.ones_like(parameter)
    references = [parameter.grad for parameter in parameters]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    calls = 0

    def clip(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == failure_call:
            raise RuntimeError('clip failed')

    with (
        patch.object(ModelPT, 'configure_gradient_clipping', autospec=True, side_effect=clip),
        pytest.raises(RuntimeError, match='clip failed'),
    ):
        model.configure_gradient_clipping(optimizer, 1.0, 'norm')
    assert calls == failure_call
    assert all(parameter.grad is reference for parameter, reference in zip(parameters, references))


@pytest.mark.parametrize('enabled,detach_inputs', [(False, True), (True, False)])
def test_disabled_or_attached_readout_keeps_the_single_lightning_clipping_call(enabled, detach_inputs):
    model = _readout_model(enabled=enabled, detach_inputs=detach_inputs)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    sentinel = object()
    with patch.object(ModelPT, 'configure_gradient_clipping', autospec=True, return_value=sentinel) as parent:
        assert model.configure_gradient_clipping(optimizer, 1.0, 'norm') is sentinel
    parent.assert_called_once_with(model, optimizer, 1.0, 'norm')


@pytest.mark.parametrize('qk_adapters', [False, True])
def test_readout_uses_all_main_heads_dense_word_spans_and_one_frozen_teacher_without_feedback(qk_adapters):
    model = _readout_model(qk_adapters=qk_adapters)
    with (
        patch(MAPPING, side_effect=_anchors) as mapping,
        patch.object(model, 'forward', wraps=model.forward) as forward,
        patch.object(model.attention_readout, 'forward', wraps=model.attention_readout.forward) as readout,
        patch(
            'nemo.collections.tts.models.nemotron_tts.v2.model.prepare_attention_alignment_training',
            side_effect=AssertionError('Passive readout constructed the flow aligner'),
        ),
    ):
        output = model.process_batch(**_inputs(model), timestamp_batch=_batch(), mode='val')
    assert len(model._timestamp_teacher.calls) == mapping.call_count == readout.call_count == 1
    assert not model._timestamp_teacher.calls[0]['options'].get('return_ctc', False)
    assert 'attention_alignment' not in forward.call_args.kwargs
    request = forward.call_args.kwargs['attention_readout']
    assert request.detach_inputs and request.query_chunk_size == 2
    assert _target_rows(request.turns) == {
        **{frame: (0, 1) for frame in range(7, 11)},
        **{frame: (1, 2) for frame in range(11, 15)},
    }
    assert all(turn.key_positions.tolist() == [3, 4] for turn in request.turns)
    assert all(turn.band_width is None for turn in request.turns)
    assert request.word_mask_widths == request.word_mask_spans == ()
    channels = sum(layer.block_type == 'attention' for layer in model.decoder.layers)
    channels *= model.decoder.config.num_attention_heads
    features = readout.call_args.args[0]
    assert len(features) == len(request.turns)
    assert all(feature.size(0) == channels and feature.requires_grad is qk_adapters for feature in features)
    assert len(request.qk_adapters) == (channels // model.decoder.config.num_attention_heads if qk_adapters else 0)
    assert all(feature.size(-1) == turn.key_positions.numel() + 1 for feature, turn in zip(features, request.turns))
    assert output.attention_readout_loss.requires_grad and torch.isfinite(output.attention_readout_loss)
    expected = (
        model.parallel_codebook_loss_scale * output.codebook_loss
        + model.acoustic_codes_predictor_loss_scale * output.acoustic_codes_predictor_loss
        + model.attention_readout_config['loss_weight'] * output.attention_readout_loss
    )
    torch.testing.assert_close(output.loss, expected)
    assert output.attention_readout_metrics is not None
    assert output.attention_readout_diagnostics is None
    assert output.asr_word_start_attention_loss is None
    assert not any(
        hasattr(model, name)
        for name in ('text_aligner', 'ctc_timestamp_head', 'tts_ctc_head', 'timestamp_head', 'aligned_text_head')
    )


@pytest.mark.parametrize('enabled', [False, True])
def test_readout_word_mask_preserves_teacher_spans_and_reuses_legacy_expansion_after_filters(enabled):
    model = _readout_model(readout_type='causal_encoder', word_mask=dict(enabled=enabled))
    mask = dict(
        enabled=True,
        start_band_width=0.5,
        band_width=1.0,
        look_back_tokens=int(enabled),
        look_ahead_tokens=int(enabled),
    )
    model.use_asr_word_start_attention = True
    model._init_asr_word_start_attention(OmegaConf.create(dict(asr_word_start_attention=dict(mask=mask))))
    target = dict(
        batch_index=0,
        turn_index=0,
        start_frame=2,
        end_frame=12,
        key_positions=torch.arange(5),
        token_ids=torch.arange(7, 12),
        reference_text='alpha beta',
        audio_start_seconds=0.16,
        audio_duration=0.8,
    )
    records = [dict(batch_index=0, turn_index=0, words=['alpha', 'beta'])]
    mapping = dict(
        error=None,
        collision_count=0,
        merged_word_groups=0,
        anchors=[
            dict(frame_index=4, token_start=0, token_end=2),
            dict(frame_index=8, token_start=2, token_end=5),
        ],
    )
    codes = torch.zeros(1, 2, 14, dtype=torch.long)
    codes[:, :, 10] = model.audio_eos_id
    agent_mask = torch.ones(1, 14, dtype=torch.bool)
    agent_mask[:, 6] = False
    arguments = ([target], records, torch.tensor([6]), torch.tensor([3]), codes, torch.tensor([14]))
    with patch(MAPPING, return_value=mapping):
        request, metrics = model._prepare_asr_word_start_attention(*arguments, agent_mask=agent_mask, for_readout=True)
        legacy, _ = model._prepare_asr_word_start_attention(*arguments, agent_mask=agent_mask)
    assert len(request.turns) == 1
    turn = request.turns[0]
    queries = [6, 7, 8, 10, 11, 12, 14]
    strict = [(0, 2)] * 4 + [(2, 5)] * 3
    assert turn.query_positions.tolist() == queries
    assert _target_rows(request.turns) == dict(zip(queries, strict))
    assert turn.key_positions.tolist() == [6, 7, 8, 9, 10]
    assert turn.observation_positions.tolist() == list(range(6, 15))
    assert turn.band_width is None and request.detach_inputs
    assert metrics['skipped_causal_anchors'] == 1
    assert metrics['skipped_non_audio_anchors'] == 2
    assert metrics['anchors'] == 2 and metrics['interior_frames'] == 5
    if enabled:
        spans = [(0, 3), (0, 2), (0, 3), (0, 3), (2, 5), (1, 5), (1, 5)]
        assert request.word_mask_spans[0].tolist() == [list(span) for span in spans]
        torch.testing.assert_close(request.word_mask_widths[0], torch.tensor([1.0, 0.5, 1.0, 1.0, 0.5, 1.0, 1.0]))
        assert request.word_mask_widths[0].dtype == torch.float32
        assert _target_rows(legacy.turns) == dict(zip(queries, spans))
        legacy_widths = {int(query): item.band_width for item in legacy.turns for query in item.query_positions}
        assert request.word_mask_widths[0].tolist() == [legacy_widths[query] for query in queries]
    else:
        assert request.word_mask_widths == request.word_mask_spans == ()
        assert _target_rows(legacy.turns) == dict(zip(queries, strict))


@pytest.mark.parametrize('readout_type', ['pointwise', 'causal_encoder'])
def test_readout_word_mask_only_supervises_the_detached_auxiliary_head(readout_type):
    model = _readout_model(qk_adapters=True, readout_type=readout_type, word_mask=dict(enabled=True))
    with (
        patch(MAPPING, side_effect=_anchors),
        patch.object(model, 'forward', wraps=model.forward) as forward,
    ):
        output = model.process_batch(**_inputs(model), timestamp_batch=_batch(), mode='val')
    assert 'attention_alignment' not in forward.call_args.kwargs
    request = forward.call_args.kwargs['attention_readout']
    assert len(request.turns) == len(request.word_mask_widths) == len(request.word_mask_spans) == 1
    assert request.turns[0].token_indices.tolist() == [0] * 4 + [1] * 4
    assert request.turns[0].token_end_indices.tolist() == [1] * 4 + [2] * 4
    assert request.word_mask_spans[0].tolist() == [[0, 1]] + [[0, 2]] * 3 + [[1, 2]] + [[0, 2]] * 3
    assert request.word_mask_widths[0].tolist() == [0.5, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0]
    output.attention_readout_loss.backward()
    assert any(_nonzero(parameter.grad) for parameter in model.attention_readout.parameters())
    assert all(
        parameter.grad is None
        for name, parameter in model.named_parameters()
        if not name.startswith('attention_readout.')
    )


def test_validation_readout_probabilities_and_asr_word_spans_share_the_audio_clock():
    model = _readout_model()
    captured = []
    handle = model.attention_readout.register_forward_hook(lambda module, args, values: captured.append(values))
    try:
        with patch(MAPPING, side_effect=_anchors):
            output = model.process_batch(
                **_inputs(model), timestamp_batch=_batch(), mode='val', return_attention_readout_diagnostics=True
            )
    finally:
        handle.remove()
    assert len(model._timestamp_teacher.calls) == len(captured) == len(output.attention_readout_diagnostics) == 1
    diagnostic = output.attention_readout_diagnostics[0]
    assert diagnostic['frame_indices'] == list(range(8))
    assert diagnostic['frame_seconds'] == pytest.approx(0.08)
    assert diagnostic['token_ids'] == [7, 8] and diagnostic['source_token_count'] == 2
    assert diagnostic['token_starts'] == [0] * 4 + [1] * 4
    assert diagnostic['token_ends'] == [1] * 4 + [2] * 4
    assert diagnostic['detach_inputs'] is True
    torch.testing.assert_close(torch.tensor(diagnostic['probabilities']), captured[0][0].detach(), atol=0, rtol=0)


def test_readout_diagnostics_skip_unmapped_targets_and_bound_rows_columns_without_moving_blank():
    model = _readout_model()
    original_keys = torch.arange(300)
    target = dict(
        batch_index=0,
        turn_index=1,
        reference_text='later valid turn',
        token_ids=original_keys,
        key_positions=original_keys,
        start_frame=10,
        end_frame=815,
    )
    skipped = dict(target, turn_index=0, key_positions=None)
    turn = AttentionAlignmentTurn(
        batch_index=0,
        query_positions=torch.arange(17, 822),
        key_positions=original_keys + 2,
        token_indices=torch.zeros(805, dtype=torch.long),
        token_end_indices=torch.ones(805, dtype=torch.long),
    )
    request = AttentionReadoutRequest([turn], detach_inputs=True)
    probabilities = torch.full((805, 301), 0.1 / 300)
    probabilities[:, -1] = 0.9
    records = model._collect_attention_readout_diagnostics(
        request, (probabilities,), [skipped, target], torch.tensor([2]), torch.tensor([7])
    )
    assert len(records) == 1 and records[0]['turn_index'] == 1
    diagnostic = records[0]
    assert diagnostic['frame_indices'] == list(range(10, 810))
    assert diagnostic['start_frame'] == 10 and diagnostic['end_frame'] == 810
    assert diagnostic['token_ids'] == list(range(256)) and diagnostic['source_token_count'] == 300
    compact = torch.tensor(diagnostic['probabilities'])
    assert compact.shape == (800, 257)
    torch.testing.assert_close(compact[:, :-1], probabilities[:800, :256], atol=0, rtol=0)
    torch.testing.assert_close(compact[:, -1], probabilities[:800, -1], atol=0, rtol=0)


@pytest.mark.parametrize('detach_inputs', [True, False])
@pytest.mark.parametrize('qk_adapters', [False, True])
def test_activation_checkpointing_keeps_explicit_readout_features_and_gradients(detach_inputs, qk_adapters):
    plain = _readout_model(detach_inputs=detach_inputs, qk_adapters=qk_adapters)
    checkpointed = _readout_model(detach_inputs=detach_inputs, qk_adapters=qk_adapters)
    checkpointed.decoder.gradient_checkpointing = True
    with patch(MAPPING, side_effect=_anchors):
        expected = plain.process_batch(**_inputs(plain), timestamp_batch=_batch(), mode='val')
    with patch(MAPPING, side_effect=_anchors):
        actual = checkpointed.process_batch(**_inputs(checkpointed), timestamp_batch=_batch(), mode='val')
    torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)
    torch.testing.assert_close(actual.attention_readout_loss, expected.attention_readout_loss, atol=0, rtol=0)
    expected.attention_readout_loss.backward()
    actual.attention_readout_loss.backward()
    actual_parameters = dict(checkpointed.named_parameters())
    for name, parameter in plain.named_parameters():
        other = actual_parameters[name]
        if parameter.grad is None:
            assert other.grad is None, name
        else:
            torch.testing.assert_close(other.grad, parameter.grad, atol=1e-7, rtol=1e-5, msg=name)


@pytest.mark.parametrize('text_mode,delay', [('streaming', 1), ('full', 16)])
@pytest.mark.parametrize('readout_type', ['pointwise', 'causal_encoder'])
@pytest.mark.parametrize('boundary_enabled', [False, True])
def test_dense_readout_targets_recover_packed_turns_and_apply_context_and_speech_delay_once(
    text_mode, delay, readout_type, boundary_enabled
):
    model = _readout_model(multiturn=True, readout_type=readout_type, boundary_head=dict(enabled=boundary_enabled))
    turns = []
    inputs = _inputs(model)
    inputs.update(
        text=_packed_text(model, timestamp_turns=turns, fractional=True),
        text_lens=torch.tensor([15]),
        audio_codes=torch.zeros(1, 2, 15, dtype=torch.long),
        audio_codes_lens=torch.tensor([15]),
        context_text_tokens=torch.empty(1, 0, dtype=torch.long),
        context_text_tokens_lens=torch.tensor([0]),
    )
    batch = dict(audio=torch.zeros(1, 120), audio_lens=torch.tensor([120]), timestamp_turns=[turns], languages=['pt'])
    with (
        patch(MAPPING, side_effect=_anchors) as mapping,
        patch.object(model, 'forward', wraps=model.forward) as forward,
    ):
        model.process_batch(
            **inputs, timestamp_batch=batch, mode='val', training_mode=TrainingMode(text_mode, 0, 1, 0)
        )
    assert mapping.call_count == 2 and len(model._timestamp_teacher.calls) == 1
    request = forward.call_args.kwargs['attention_readout']
    expected = {delay + frame for frame in (*range(2, 7), *range(9, 14))}
    assert set(_target_rows(request.turns)) == expected
    assert {tuple(turn.key_positions.tolist()) for turn in request.turns} == {(3, 4), (10, 11)}
    assert all(turn.band_width is None for turn in request.turns)
    if boundary_enabled:
        expected_onsets = {
            anchor['frame_index'] + delay
            for call in mapping.call_args_list
            for anchor in _anchors(*call.args, **call.kwargs)['anchors']
        }
        assert {
            int(query)
            for turn, labels in zip(request.turns, request.start_labels)
            for query in turn.query_positions[labels]
        } == expected_onsets & expected
    else:
        assert request.start_labels == ()
    for turn in request.turns:
        if readout_type == 'causal_encoder':
            assert turn.observation_positions.tolist() == list(
                range(int(turn.key_positions[0]), int(turn.query_positions[-1]) + 1)
            )
        else:
            assert turn.observation_positions is None


def test_causal_readout_observation_grid_does_not_depend_on_teacher_spans_or_loss_masks():
    model = _readout_model(readout_type='causal_encoder')
    target = dict(
        batch_index=0,
        turn_index=0,
        start_frame=3,
        end_frame=12,
        key_positions=torch.tensor([1, 2, 4, 5]),
        reference_text='alpha beta',
        token_ids=torch.tensor([7, 8, 9, 10]),
        audio_start_seconds=0.24,
        audio_duration=0.72,
    )
    records = [dict(batch_index=0, turn_index=0, words=['alpha', 'beta'])]
    masks = [torch.ones(1, 16, dtype=torch.bool) for _ in range(3)]
    masks[1][:, 5:7] = False
    requests = []
    for mask, boundary in zip(masks, (8, 8, 10)):
        mapping = dict(
            error=None,
            collision_count=0,
            merged_word_groups=0,
            anchors=[
                dict(frame_index=3, token_start=0, token_end=2),
                dict(frame_index=boundary, token_start=2, token_end=4),
            ],
        )
        with patch(MAPPING, return_value=mapping):
            request, _ = model._prepare_asr_word_start_attention(
                [target],
                records,
                torch.tensor([5]),
                torch.tensor([9]),
                torch.zeros(1, 2, 16, dtype=torch.long),
                torch.tensor([16]),
                mask,
                for_readout=True,
            )
        requests.append(request.turns[0])
    for turn in requests:
        assert turn.observation_positions.tolist() == list(range(6, 21))
    assert requests[0].query_positions.tolist() == list(range(12, 21))
    assert requests[1].query_positions.tolist() == [12, 13, 16, 17, 18, 19, 20]
    assert not torch.equal(requests[0].token_indices, requests[2].token_indices)


@pytest.mark.parametrize('freeze_tts', [False, True])
def test_language_conditioned_readout_keeps_singleturn_language_and_detached_tts_gradients(freeze_tts):
    model = _readout_model(
        use_attended_values=True,
        use_language_conditioning=True,
        languages=['en', 'pt'],
        freeze_tts=freeze_tts,
    ).to(dtype=torch.bfloat16)
    batch = _batch()
    batch['languages'] = ['pt-BR']
    with (
        patch(MAPPING, side_effect=_anchors),
        patch.object(model, 'forward', wraps=model.forward) as forward,
        patch.object(model.attention_readout, 'forward', wraps=model.attention_readout.forward) as readout,
    ):
        output = model.process_batch(**_inputs(model), timestamp_batch=batch, mode='val')
    request = forward.call_args.kwargs['attention_readout']
    assert all(turn.language == 'pt-BR' for turn in request.turns)
    assert readout.call_args.kwargs['request'] is request
    assert output.attention_readout_loss.dtype == torch.float32
    assert torch.isfinite(output.attention_readout_loss)
    (output.loss if freeze_tts else output.attention_readout_loss).backward()
    assert any(_nonzero(parameter.grad) for parameter in model.attention_readout.parameters())
    assert all(
        parameter.grad is None
        for name, parameter in model.named_parameters()
        if not name.startswith('attention_readout.')
    )


def test_packed_readout_languages_use_turn_metadata_then_sample_fallback():
    model = _readout_model(
        multiturn=True, use_attended_values=True, use_language_conditioning=True, languages=['en', 'pt']
    )
    turns = []
    inputs = _inputs(model)
    inputs.update(
        text=_packed_text(model, timestamp_turns=turns, fractional=True),
        text_lens=torch.tensor([15]),
        audio_codes=torch.zeros(1, 2, 15, dtype=torch.long),
        audio_codes_lens=torch.tensor([15]),
        context_text_tokens=torch.empty(1, 0, dtype=torch.long),
        context_text_tokens_lens=torch.tensor([0]),
    )
    turns[0]['language'] = 'en'
    turns[1].pop('language', None)
    batch = dict(audio=torch.zeros(1, 120), audio_lens=torch.tensor([120]), timestamp_turns=[turns], languages=['pt'])
    with patch(MAPPING, side_effect=_anchors), patch.object(model, 'forward', wraps=model.forward) as forward:
        model.process_batch(**inputs, timestamp_batch=batch, mode='val')
    request = forward.call_args.kwargs['attention_readout']
    assert [turn.language for turn in request.turns] == ['en', 'pt']
    assert model._timestamp_teacher.calls[0]['languages'] == ['en', 'pt']


@pytest.mark.parametrize('reason', ['teacher', 'mapping', 'cropped', 'dropout'])
@pytest.mark.parametrize('qk_adapters', [False, True])
@pytest.mark.parametrize('freeze_tts', [False, True])
def test_missing_readout_supervision_is_a_finite_head_connected_zero_without_backbone_gradients(
    reason, qk_adapters, freeze_tts
):
    model = _readout_model(qk_adapters=qk_adapters, freeze_tts=freeze_tts)
    prepare = model._prepare_asr_word_start_attention
    batch = _batch()
    if reason == 'teacher':
        model._timestamp_teacher.forward = lambda *args, **kwargs: [dict(words=[], error='teacher_failed')]

    def targets(*args, **kwargs):
        if reason == 'cropped':
            args[0][0]['complete_turn'] = False
        if reason == 'dropout':
            kwargs['dropout_conditioning'] = True
        return prepare(*args, **kwargs)

    mapping = dict(error='input_token_mismatch', anchors=[], collision_count=0, merged_word_groups=0)
    with (
        patch(MAPPING, side_effect=None if reason == 'mapping' else _anchors, return_value=mapping),
        patch.object(model, '_prepare_asr_word_start_attention', side_effect=targets),
    ):
        output = model.process_batch(**_inputs(model), timestamp_batch=batch, mode='val')
    assert torch.isfinite(output.attention_readout_loss) and output.attention_readout_loss == 0
    if freeze_tts:
        assert output.loss == 0 and output.loss.requires_grad
    (output.loss if freeze_tts else output.attention_readout_loss).backward()
    assert all(
        parameter.grad is not None and parameter.grad.eq(0).all() for parameter in model.attention_readout.parameters()
    )
    assert all(
        parameter.grad is None
        for name, parameter in model.named_parameters()
        if not name.startswith('attention_readout.')
    )


def test_disabled_readout_invokes_neither_teacher_nor_readout_capture():
    model = _readout_model(enabled=False)
    with (
        patch.object(model, '_get_timestamp_teacher', side_effect=AssertionError('Disabled readout loaded ASR')),
        patch.object(
            model, '_prepare_asr_word_start_attention', side_effect=AssertionError('Disabled readout mapped words')
        ),
        patch.object(model, 'forward', wraps=model.forward) as forward,
    ):
        output = model.process_batch(**_inputs(model), mode='val')
    assert output.attention_readout_loss is None and not hasattr(model, 'attention_readout')
    assert 'attention_readout' not in forward.call_args.kwargs
    assert not model._timestamp_teacher.calls


@pytest.mark.parametrize('use_cfg', [False, True])
@pytest.mark.parametrize('qk_adapters,use_attended_values', [(False, False), (True, False), (False, True)])
def test_passive_streaming_readout_returns_incremental_frames_without_asr_or_audio_changes(
    use_cfg, qk_adapters, use_attended_values
):
    baseline = _readout_model(enabled=False).eval()
    observed = _readout_model(qk_adapters=qk_adapters, use_attended_values=use_attended_values).eval()
    with torch.no_grad():
        for adapter in observed.attention_readout.qk_adapters:
            adapter.query_up.normal_(std=0.02)
            adapter.key_up.normal_(std=0.02)
    observed.configure_timestamps(enabled=True, retain_frame_history=True, min_confidence=0.0, min_text_mass=0.0)
    states = [_init_stream(model, use_cfg=use_cfg, ragged=True) for model in (baseline, observed)]
    tokens = [torch.tensor([7, 10]), torch.tensor([8, 11]), torch.tensor([9, 12])]
    tokens += [torch.full((2,), baseline.eos_id)] * 3 + [None] * 4
    with (
        patch.object(observed, '_get_timestamp_teacher', side_effect=AssertionError('Streaming loaded ASR')),
        patch.object(
            observed, '_prepare_asr_word_start_attention', side_effect=AssertionError('Streaming mapped teacher words')
        ),
        patch.object(observed.attention_readout, 'forward', wraps=observed.attention_readout.forward) as readout,
        patch.object(
            observed.attention_readout, 'prepare_request', wraps=observed.attention_readout.prepare_request
        ) as prepare,
    ):
        for token in tokens:
            results = [model.streaming_step(state, token) for model, state in zip((baseline, observed), states)]
            states = [result[0] for result in results]
            torch.testing.assert_close(states[1].last_hidden, states[0].last_hidden, atol=0, rtol=0)
            if results[0][1] is not None:
                torch.testing.assert_close(results[1][1], results[0][1], atol=0, rtol=0)
    assert readout.call_count > 0
    assert prepare.call_count > 0
    frames = observed.drain_timestamp_frames(states[1])
    assert frames and all(frame['batch_index'] < 2 for frame in frames)
    assert observed.drain_timestamp_frames(states[1]) == []
    assert all(frame['end'] >= frame['start'] for frame in frames)
    assert not observed._timestamp_teacher.calls


def test_streaming_readout_languages_are_retained_and_can_change_without_resetting_the_cache():
    model = _readout_model(use_attended_values=True, use_language_conditioning=True, languages=['en', 'pt']).eval()
    model.configure_timestamps(enabled=True)
    state = model.streaming_init(
        context_text_tokens=torch.tensor([[3, 4], [5, 6]]),
        context_text_tokens_lens=torch.tensor([2, 2]),
        context_audio_codes=torch.zeros(2, 2, 2, dtype=torch.long),
        context_audio_codes_lens=torch.tensor([2, 2]),
        languages=['en', 'pt'],
    )
    with patch.object(model.attention_readout, 'forward', wraps=model.attention_readout.forward) as readout:
        for token in (7, 8, 9):
            state, *_ = model.streaming_step(state, torch.full((2,), token))
        request = readout.call_args.kwargs['request']
        assert {turn.batch_index: turn.language for turn in request.turns} == {0: 'en', 1: 'pt'}
        cache = state.past_key_values
        length = state.cache_seq_len
        state, *_ = model.streaming_step(state, torch.full((2,), 10), languages=['pt', 'en'])
        request = readout.call_args.kwargs['request']
        assert {turn.batch_index: turn.language for turn in request.turns} == {0: 'pt', 1: 'en'}
        assert state.past_key_values is cache and state.cache_seq_len == length + 1
        state, *_ = model.streaming_step(state, torch.full((2,), 11))
        assert state.timestamp_languages == ('pt', 'en')
    assert not model._timestamp_teacher.calls


@pytest.mark.parametrize('languages', ['en', [], ['en'], ['en', 1]])
def test_streaming_readout_language_updates_require_one_optional_code_per_batch_row(languages):
    state = SimpleNamespace(config=SimpleNamespace(batch_size=2), timestamp_languages=('en', 'pt'))
    with pytest.raises(ValueError, match='one language code'):
        NemotronTTSBase._set_timestamp_languages(state, languages)
    assert state.timestamp_languages == ('en', 'pt')
    NemotronTTSBase._set_timestamp_languages(state, None)
    assert state.timestamp_languages == ('en', 'pt')


@pytest.mark.parametrize('freeze_tts', [False, True])
def test_policy_scoring_and_unrecorded_streaming_do_not_capture_readout_features_or_load_asr(freeze_tts):
    model = _readout_model(freeze_tts=freeze_tts).eval()
    with (
        patch.object(model, '_get_timestamp_teacher', side_effect=AssertionError('Inference loaded ASR')),
        patch.object(model.attention_readout, 'forward', side_effect=AssertionError('Unrequested readout ran')),
        patch.object(model, 'forward', wraps=model.forward) as forward,
    ):
        output = model.process_batch(**_inputs(model), mode='val', return_policy_logits=True)
        assert 'attention_readout' not in forward.call_args.kwargs
        state = _init_stream(model)
        for token in [7, 8, model.eos_id, None, None, None]:
            state, *_ = model.streaming_step(state, None if token is None else torch.full((2,), token))
    assert output.attention_readout_loss is None


@pytest.mark.parametrize(
    'option,value',
    [
        ('detach_inputs', 'true'),
        ('detach_inputs', 1),
        ('detach_until_step', -1),
        ('detach_until_step', True),
        ('detach_until_step', False),
        ('detach_until_step', 10000.0),
        ('detach_until_step', '10000'),
        ('freeze_tts', 'true'),
        ('freeze_tts', 1),
        ('hidden_size', 0),
        ('hidden_size', True),
        ('readout_type', 'unknown'),
        ('readout_type', True),
        ('encoder_layers', 0),
        ('encoder_layers', True),
        ('encoder_kernel_size', 0),
        ('encoder_kernel_size', True),
        ('query_chunk_size', -1),
        ('use_qk_adapters', 'true'),
        ('use_qk_adapters', 1),
        ('use_attended_values', 'true'),
        ('use_attended_values', 1),
        ('use_attention_composition', 'true'),
        ('use_attention_composition', 1),
        ('composition_num_routes', 0),
        ('composition_num_routes', True),
        ('use_context_conditioning', 'true'),
        ('use_context_conditioning', 1),
        ('context_hidden_size', 0),
        ('context_hidden_size', True),
        ('use_language_conditioning', 'true'),
        ('use_language_conditioning', 1),
        ('languages', 'en'),
        ('languages', 1),
        ('query_hidden_size', 0),
        ('query_hidden_size', True),
        ('key_hidden_size', -1),
        ('key_hidden_size', True),
        ('loss_weight', -0.1),
        ('loss_weight', float('nan')),
        ('loss_weight', True),
        ('word_mask', None),
        ('word_mask', False),
        ('word_mask', []),
        ('word_mask', {'enabled': 1}),
        ('word_mask', {'enabled': 'true'}),
        ('word_mask', {'start_band_width': 0}),
        ('word_mask', {'start_band_width': True}),
        ('word_mask', {'start_band_width': float('nan')}),
        ('word_mask', {'start_band_width': float('inf')}),
        ('word_mask', {'band_width': -1.0}),
        ('word_mask', {'band_width': False}),
        ('word_mask', {'band_width': '1.0'}),
        ('word_mask', {'look_back_tokens': -1}),
        ('word_mask', {'look_back_tokens': 1.0}),
        ('word_mask', {'look_back_tokens': True}),
        ('word_mask', {'look_ahead_tokens': -1}),
        ('word_mask', {'look_ahead_tokens': False}),
        ('word_mask', {'look_ahead_tokens': '1'}),
        ('word_mask', {'enabled': False, 'prior_strength': 0.0}),
        ('word_mask', {'prior_anneal_steps': 1000}),
        ('word_mask', {'start_step': 10000}),
        ('word_mask', {'ramp_steps': 1000}),
        ('unknown', 1),
    ],
)
def test_enabled_readout_rejects_invalid_configuration(option, value):
    model = _anchor_model(enabled=False)
    model.use_attention_readout = True
    with pytest.raises(ValueError):
        model._init_attention_readout(OmegaConf.create(dict(attention_readout={option: value})))


@pytest.mark.parametrize('enabled,loss_weight', [(False, 0.1), (True, 0.0)])
def test_frozen_tts_requires_enabled_readout_with_nonzero_training_loss(enabled, loss_weight):
    model = _anchor_model(enabled=False)
    model.use_attention_readout = enabled
    with pytest.raises(ValueError):
        model._init_attention_readout(
            OmegaConf.create(dict(attention_readout=dict(freeze_tts=True, loss_weight=loss_weight)))
        )


@pytest.mark.parametrize('qk_adapters', [False, True])
@pytest.mark.parametrize('freeze_tts', [False, True])
def test_readout_weights_are_checkpointed_and_restored_without_loading_teacher(tmp_path, qk_adapters, freeze_tts):
    model = _readout_model(qk_adapters=qk_adapters, freeze_tts=freeze_tts)
    with torch.no_grad():
        for parameter in model.attention_readout.parameters():
            parameter.add_(0.125)
    path = tmp_path / 'readout.pt'
    torch.save(model.state_dict(), path)
    restored = _readout_model(qk_adapters=qk_adapters, freeze_tts=freeze_tts)
    with (
        patch('nemo.collections.tts.models.nemotron_tts.v2.base.check_text_embedding_matches_tokenizer'),
        patch.object(restored, '_get_timestamp_teacher', side_effect=AssertionError('Restore loaded ASR')),
    ):
        restored.load_state_dict(torch.load(path, weights_only=True))
    assert any(name.startswith('attention_readout.') for name in restored.state_dict())
    for name, value in model.attention_readout.state_dict().items():
        torch.testing.assert_close(restored.attention_readout.state_dict()[name], value, atol=0, rtol=0)
    if freeze_tts:
        restored.train()
        assert all(
            parameter.requires_grad is name.startswith('attention_readout.')
            for name, parameter in restored.named_parameters()
        )
        assert all(not child.training for name, child in restored.named_children() if name != 'attention_readout')
    assert not restored._timestamp_teacher.calls


@pytest.mark.parametrize('multiturn', [False, True])
def test_readout_waveform_requirements_are_available_before_modelpt_constructs_dataloaders(multiturn):
    class LoaderConstructed(Exception):
        pass

    cfg = OmegaConf.create(
        dict(
            codecmodel_path='unused.nemo',
            text_tokenizers={'bpe': {}},
            use_multiturn_dataset=multiturn,
            load_cached_codes_if_available=True,
            context_duration_min=3.0,
            context_duration_max=3.0,
            use_attention_readout=True,
            train_ds=dict(
                use_lhotse=True, volume_norm=True, dataset={}, dataloader_params=dict(batch_size=2, num_workers=2)
            ),
        )
    )
    codec = SimpleNamespace(
        sample_rate=100, output_sample_rate=100, num_codebooks=2, codebook_size=16, samples_per_frame=8
    )
    observed = {}
    original = NemotronTTSModel.get_lhotse_dataloader

    def loader(model, *args, **kwargs):
        observed.update(enabled=model.use_attention_readout, head_constructed=hasattr(model, 'attention_readout'))
        return original(model, *args, **kwargs)

    def restore(*args, **kwargs):
        return OmegaConf.create({}) if kwargs.get('return_config') else codec

    prefix = 'nemo.collections.tts.models.nemotron_tts.v2'
    with (
        patch(f'{prefix}.base.AudioCodecModel.restore_from', side_effect=restore),
        patch(f'{prefix}.base.setup_tokenizers', return_value=SimpleNamespace(tokens=list(range(60)), pad=0)),
        patch(f'{prefix}.model.MagpieTTSLhotseMultiturnDataset') as mt,
        patch(f'{prefix}.model.MagpieTTSLhotseDataset') as st,
        patch(f'{prefix}.model.FallbackDataset', side_effect=lambda dataset: dataset),
        patch(f'{prefix}.model.get_lhotse_dataloader_from_config', side_effect=LoaderConstructed),
        patch.object(NemotronTTSModel, 'get_lhotse_dataloader', loader),
        pytest.raises(LoaderConstructed),
    ):
        NemotronTTSModel(cfg)
    assert observed == dict(enabled=True, head_constructed=False)
    dataset = mt if multiturn else st
    if multiturn:
        assert dataset.call_args.kwargs['return_timestamp_supervision']
    else:
        assert dataset.call_args.kwargs['load_cached_codes_if_available'] is False


@pytest.mark.parametrize('word_mask', [False, True])
def test_readout_boundary_head_reuses_teacher_onsets_without_eos_or_tts_feedback(word_mask):
    baseline = _readout_model(readout_type='causal_encoder', word_mask=dict(enabled=word_mask))
    model = _readout_model(
        readout_type='causal_encoder', word_mask=dict(enabled=word_mask), boundary_head=dict(enabled=True)
    )
    with patch(MAPPING, side_effect=_anchors):
        expected = baseline.process_batch(**_inputs(baseline), timestamp_batch=_batch(), mode='val')
    with patch(MAPPING, side_effect=_anchors), patch.object(model, 'forward', wraps=model.forward) as forward:
        actual = model.process_batch(
            **_inputs(model), timestamp_batch=_batch(), mode='val', return_attention_readout_diagnostics=True
        )
    request = forward.call_args.kwargs['attention_readout']
    assert request.start_labels[0].tolist() == [True, False, False, False, True, False, False, False]
    assert len(model._timestamp_teacher.calls) == 1
    assert not model.use_timestamp_head
    assert 'attention_alignment' not in forward.call_args.kwargs
    torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)
    torch.testing.assert_close(actual.attention_readout_loss, expected.attention_readout_loss, atol=0, rtol=0)
    torch.testing.assert_close(actual.loss, expected.loss + 0.1 * actual.attention_readout_boundary_loss)
    diagnostic = actual.attention_readout_diagnostics[0]
    assert diagnostic['start_targets'] == request.start_labels[0].tolist()
    assert len(diagnostic['start_probabilities']) == len(diagnostic['frame_indices']) == 8
    assert all(0 <= value <= 1 for value in diagnostic['start_probabilities'])
    assert actual.attention_readout_metrics['boundary_target_starts'] == 2
    assert actual.attention_readout_metrics['boundary_valid_frames'] == 8


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('freeze_tts', [False, True])
def test_boundary_bce_trains_readout_and_head_with_detached_tts_in_true_precision(dtype, freeze_tts):
    model = _readout_model(
        readout_type='causal_encoder',
        use_attention_composition=True,
        use_context_conditioning=True,
        freeze_tts=freeze_tts,
        boundary_head=dict(enabled=True, loss_weight=0.4),
    ).to(dtype=dtype)
    with patch(MAPPING, side_effect=_anchors):
        output = model.process_batch(**_inputs(model), timestamp_batch=_batch(), mode='val')
    boundary = output.attention_readout_boundary_loss
    assert boundary.dtype == torch.float32 and torch.isfinite(boundary)
    if freeze_tts:
        torch.testing.assert_close(output.loss, 0.2 * output.attention_readout_loss + 0.4 * boundary)
    boundary.backward()
    assert _nonzero(model.attention_readout.down.weight.grad)
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.attention_readout.parameters()
    )
    assert any(_nonzero(parameter.grad) for parameter in model.attention_readout.boundary_head.parameters())
    assert all(
        parameter.grad is None
        for name, parameter in model.named_parameters()
        if not name.startswith('attention_readout.')
    )


def test_boundary_labels_preserve_leading_silence_and_do_not_shift_filtered_onsets():
    model = _readout_model(readout_type='causal_encoder', boundary_head=dict(enabled=True))
    target = dict(
        batch_index=0,
        turn_index=0,
        start_frame=3,
        end_frame=12,
        key_positions=torch.tensor([1, 2]),
        reference_text='alpha beta',
        token_ids=torch.tensor([7, 8]),
        audio_start_seconds=0.24,
        audio_duration=0.72,
    )
    record = dict(batch_index=0, turn_index=0, words=['alpha', 'beta'])
    mapping = dict(
        error=None,
        collision_count=0,
        merged_word_groups=0,
        anchors=[
            dict(frame_index=5, token_start=0, token_end=1),
            dict(frame_index=8, token_start=1, token_end=2),
        ],
    )
    for invalid_frame in (None, 5):
        eligible = torch.ones(1, 16, dtype=torch.bool)
        if invalid_frame is not None:
            eligible[0, invalid_frame] = False
        with patch(MAPPING, return_value=mapping):
            request, _ = model._prepare_asr_word_start_attention(
                [target],
                [record],
                torch.tensor([5]),
                torch.tensor([9]),
                torch.zeros(1, 2, 16, dtype=torch.long),
                torch.tensor([16]),
                eligible,
                for_readout=True,
            )
        turn, labels = request.turns[0], request.start_labels[0]
        physical = turn.query_positions - 9
        assert physical[labels].tolist() == ([5, 8] if invalid_frame is None else [8])
        assert not labels[physical < 5].any()
        assert 12 not in physical.tolist()


@pytest.mark.parametrize('freeze_tts', [False, True])
def test_boundary_head_without_teacher_supervision_has_finite_ddp_connected_zero(freeze_tts):
    model = _readout_model(freeze_tts=freeze_tts, boundary_head=dict(enabled=True))
    model._timestamp_teacher.forward = lambda *args, **kwargs: [dict(words=[], error='teacher_failed')]
    output = model.process_batch(**_inputs(model), timestamp_batch=_batch(), mode='val')
    assert output.attention_readout_boundary_loss == 0
    assert output.attention_readout_boundary_loss.requires_grad
    assert output.attention_readout_metrics['boundary_valid_frames'] == 0
    assert output.attention_readout_metrics['boundary_f1'] == 0
    if freeze_tts:
        assert output.loss == 0
    output.attention_readout_boundary_loss.backward()
    assert all(
        parameter.grad is not None and not parameter.grad.any() for parameter in model.attention_readout.parameters()
    )
    assert all(
        parameter.grad is None
        for name, parameter in model.named_parameters()
        if not name.startswith('attention_readout.')
    )


def test_boundary_bce_and_metrics_use_start_events_without_changing_word_position():
    model = _readout_model(boundary_head=dict(enabled=True))
    turn = AttentionAlignmentTurn(0, torch.arange(4), torch.arange(2), torch.tensor([0, 0, 1, 1]))
    labels = torch.tensor([False, True, False, True])
    request = AttentionReadoutRequest([turn], start_labels=(labels,))
    logits = torch.tensor([-1.0, 1.0, 1.0, -1.0], requires_grad=True)
    with patch.object(model.attention_readout.boundary_head, 'forward', return_value=logits):
        loss, metrics, captured = model._compute_attention_readout_boundary_loss(request, (torch.zeros(4, 8),))
    torch.testing.assert_close(loss, model.attention_readout.boundary_head.compute_loss(logits, labels.long()))
    assert metrics['boundary_precision'] == metrics['boundary_recall'] == metrics['boundary_f1'] == 0.5
    assert metrics['boundary_true_positives'] == 1
    assert metrics['boundary_predicted_starts'] == metrics['boundary_target_starts'] == 2
    assert captured == (logits,)
    assert turn.token_indices.tolist() == [0, 0, 1, 1]


def test_boundary_validation_figure_uses_start_frame_times_and_saves_the_probabilities(tmp_path):
    import json

    model = _readout_model(readout_type='causal_encoder', boundary_head=dict(enabled=True))
    with patch(MAPPING, side_effect=_anchors):
        output = model.process_batch(
            **_inputs(model), timestamp_batch=_batch(), mode='val', return_attention_readout_diagnostics=True
        )
    model._trainer = SimpleNamespace(log_dir=str(tmp_path), global_step=0)
    figures = []
    with patch(
        'nemo.collections.tts.models.nemotron_tts.v2.model.wandb.Image',
        side_effect=lambda figure, **kwargs: figures.append(figure) or 'boundary_image',
    ):
        assert model._log_attention_readout_examples(output)['AttentionReadout/Alignment_0'] == 'boundary_image'
    assert len(figures[0].axes) == 3
    target_line = figures[0].axes[2].lines[1]
    assert target_line.get_xdata().tolist() == [True, False, False, False, True, False, False, False]
    torch.testing.assert_close(torch.as_tensor(target_line.get_ydata()), torch.arange(8, dtype=torch.float64) * 0.08)
    artifact = json.loads(next(tmp_path.rglob('sample_0_turn_0.json')).read_text())
    assert artifact['start_targets'] == output.attention_readout_diagnostics[0]['start_targets']
    assert artifact['start_probabilities'] == output.attention_readout_diagnostics[0]['start_probabilities']


@pytest.mark.parametrize(
    'options',
    [
        None,
        [],
        False,
        {'enabled': 1},
        {'projection_size': 0},
        {'projection_size': True},
        {'pos_weight': 0},
        {'pos_weight': float('nan')},
        {'pos_weight': '3.0'},
        {'loss_weight': -1},
        {'loss_weight': float('inf')},
        {'loss_weight': True},
        {'unknown': True},
    ],
)
def test_readout_rejects_invalid_boundary_configuration(options):
    model = _anchor_model(enabled=False)
    model.use_attention_readout = True
    with pytest.raises(ValueError, match='boundary_head'):
        model._init_attention_readout(OmegaConf.create(dict(attention_readout=dict(boundary_head=options))))


def test_frozen_tts_can_train_only_the_auxiliary_boundary_objective():
    model = _anchor_model(enabled=False)
    model.use_attention_readout = True
    model._init_attention_readout(
        OmegaConf.create(
            dict(
                attention_readout=dict(
                    freeze_tts=True,
                    loss_weight=0.0,
                    boundary_head=dict(enabled=True, loss_weight=0.1),
                )
            )
        )
    )
    assert model.attention_readout_config['loss_weight'] == 0
    assert model.attention_readout_config['boundary_head']['enabled']


def test_blank_readout_reuses_raw_ctc_ends_and_keeps_leading_internal_and_trailing_silence():
    model = _readout_model(blank_alignment=dict(enabled=True, boundary_tolerance_frames=0, min_silence_frames=1))
    target = dict(
        batch_index=0,
        turn_index=0,
        start_frame=3,
        end_frame=12,
        key_positions=torch.tensor([1, 2]),
        reference_text='alpha beta',
        token_ids=torch.tensor([7, 8]),
        audio_start_seconds=0.24,
        audio_duration=0.72,
    )
    words = [
        dict(word='alpha', start=0.0, end=0.48, ctc_start=0.16, ctc_end=0.32),
        dict(word='beta', start=0.48, end=0.72, ctc_start=0.48, ctc_end=0.64),
    ]
    record = dict(batch_index=0, turn_index=0, words=words)
    mapping = dict(
        error=None,
        merged_word_groups=0,
        segments=[
            dict(token_start=0, token_end=1, start=0.16, end=0.32),
            dict(token_start=1, token_end=2, start=0.48, end=0.64),
        ],
    )
    with patch(
        'nemo.collections.tts.models.nemotron_tts.v2.model.map_tts_ctc_word_intervals', return_value=mapping
    ) as mapped:
        request, metrics = model._prepare_asr_word_start_attention(
            [target],
            [record],
            torch.tensor([5]),
            torch.tensor([9]),
            torch.zeros(1, 2, 16, dtype=torch.long),
            torch.tensor([16]),
            for_readout=True,
        )
    turn = request.turns[0]
    assert turn.query_positions.tolist() == list(range(12, 21))
    torch.testing.assert_close(request.blank_alignment[0].word_times, torch.tensor([[14.0, 16.0], [18.0, 20.0]]))
    assert request.blank_alignment[0].word_spans.tolist() == [[0, 1], [1, 2]]
    raw = mapped.call_args.args[3]
    assert [(word['start'], word['end']) for word in raw] == [(0.16, 0.32), (0.48, 0.64)]
    assert [(word['start'], word['end']) for word in words] == [(0.0, 0.48), (0.48, 0.72)]
    assert metrics['mapping_failed_turns'] == 0
    from nemo.collections.tts.modules.attention_alignment import build_blank_alignment_targets

    labels = build_blank_alignment_targets(turn, request.blank_alignment[0])['frame_targets']
    assert labels.tolist() == [0, 0, 1, 1, 0, 0, 2, 2, 0]


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('freeze_tts', [False, True])
def test_blank_readout_loss_is_finite_and_isolated_from_synthesis_in_true_precision(dtype, freeze_tts):
    model = _readout_model(
        readout_type='causal_encoder',
        use_attention_composition=True,
        use_context_conditioning=True,
        freeze_tts=freeze_tts,
        blank_alignment=dict(enabled=True, boundary_tolerance_frames=0, min_silence_frames=1),
    ).to(dtype=dtype)
    _add_raw_word_bounds(model)
    with patch(
        'nemo.collections.tts.models.nemotron_tts.v2.model.map_tts_ctc_word_intervals', side_effect=_raw_word_mapping
    ):
        output = model.process_batch(
            **_inputs(model), timestamp_batch=_batch(), mode='val', return_attention_readout_diagnostics=True
        )
    assert output.attention_readout_loss.dtype == torch.float32
    assert torch.isfinite(output.attention_readout_loss)
    assert len(model._timestamp_teacher.calls) == 1
    assert output.attention_readout_diagnostics[0]['alignment_targets'] == [0, 1, 1, 0, 0, 2, 2, 0]
    if freeze_tts:
        torch.testing.assert_close(output.loss, 0.2 * output.attention_readout_loss)
    output.attention_readout_loss.backward()
    assert any(_nonzero(parameter.grad) for parameter in model.attention_readout.parameters())
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.attention_readout.parameters()
    )
    assert all(
        parameter.grad is None
        for name, parameter in model.named_parameters()
        if not name.startswith('attention_readout.')
    )


def test_blank_readout_preserves_audio_predictions_and_synthesis_gradients_exactly():
    baseline = _readout_model(enabled=False)
    model = _readout_model(
        readout_type='causal_encoder',
        blank_alignment=dict(enabled=True, boundary_tolerance_frames=0, min_silence_frames=1),
    )
    _add_raw_word_bounds(model)
    expected = baseline.process_batch(**_inputs(baseline), mode='val')
    with patch(
        'nemo.collections.tts.models.nemotron_tts.v2.model.map_tts_ctc_word_intervals', side_effect=_raw_word_mapping
    ):
        actual = model.process_batch(**_inputs(model), timestamp_batch=_batch(), mode='val')
    torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)
    expected.loss.backward()
    actual.loss.backward()
    observed = dict(model.named_parameters())
    for name, parameter in baseline.named_parameters():
        if parameter.grad is None:
            assert observed[name].grad is None
        else:
            torch.testing.assert_close(observed[name].grad, parameter.grad, atol=0, rtol=0, msg=name)


def test_blank_readout_validation_plot_and_json_identify_blank_and_uncertain_frames(tmp_path):
    import json

    model = _readout_model(
        readout_type='causal_encoder',
        blank_alignment=dict(enabled=True, boundary_tolerance_frames=0, min_silence_frames=1),
    )
    _add_raw_word_bounds(model)
    with patch(
        'nemo.collections.tts.models.nemotron_tts.v2.model.map_tts_ctc_word_intervals', side_effect=_raw_word_mapping
    ):
        output = model.process_batch(
            **_inputs(model), timestamp_batch=_batch(), mode='val', return_attention_readout_diagnostics=True
        )
    model._trainer = SimpleNamespace(log_dir=str(tmp_path), global_step=0)
    figures = []
    with patch(
        'nemo.collections.tts.models.nemotron_tts.v2.model.wandb.Image',
        side_effect=lambda figure, **kwargs: figures.append(figure) or 'blank_image',
    ):
        assert model._log_attention_readout_examples(output)['AttentionReadout/Alignment_0'] == 'blank_image'
    matrix = figures[0].axes[0].images[0].get_array()
    assert matrix[:, -1].tolist() == [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    artifact = json.loads(next(tmp_path.rglob('sample_0_turn_0.json')).read_text())
    assert artifact['alignment_targets'] == [0, 1, 1, 0, 0, 2, 2, 0]
    assert artifact['word_end_seconds'] == pytest.approx([0.24, 0.56])


def test_blank_readout_skips_missing_raw_boundaries_and_keeps_ddp_connected_zero():
    model = _readout_model(blank_alignment=dict(enabled=True))
    model._timestamp_teacher.forward = lambda *args, **kwargs: [
        dict(error=None, words=[dict(word='ground truth transcript', start=0.0, end=0.64)])
    ]
    output = model.process_batch(**_inputs(model), timestamp_batch=_batch(), mode='val')
    assert output.attention_readout_loss == 0 and output.attention_readout_loss.requires_grad
    assert output.attention_readout_metrics['mapping_failed_turns'] == 1
    output.attention_readout_loss.backward()
    assert all(
        parameter.grad is not None and not parameter.grad.any() for parameter in model.attention_readout.parameters()
    )


@pytest.mark.parametrize('objective', ['span', 'word_mask', 'boundary', 'blank', 'blank_boundary'])
@pytest.mark.parametrize('reason', ['teacher', 'mapping', 'cropped', 'dropout'])
@pytest.mark.parametrize('language_conditioning', [False, True])
def test_readout_logging_has_the_same_metric_schema_with_and_without_targets(objective, reason, language_conditioning):
    blank = objective.startswith('blank')
    model = _readout_model(
        use_attention_composition=language_conditioning,
        word_mask=dict(enabled=objective == 'word_mask'),
        boundary_head=dict(enabled='boundary' in objective),
        blank_alignment=dict(enabled=blank),
        use_language_conditioning=language_conditioning,
        languages=['en', 'pt'],
    )
    _add_raw_word_bounds(model)
    batch = _batch()
    batch['languages'] = ['en']
    mapping_path = 'nemo.collections.tts.models.nemotron_tts.v2.model.map_tts_ctc_word_intervals' if blank else MAPPING
    mapping = _raw_word_mapping if blank else _anchors
    with patch(mapping_path, side_effect=mapping):
        supervised = model.process_batch(**_inputs(model), timestamp_batch=batch, mode='val')
    assert supervised.attention_readout_metrics['valid_frames'] > 0
    prepare = model._prepare_asr_word_start_attention
    if reason == 'teacher':
        model._timestamp_teacher.forward = lambda *args, **kwargs: [dict(words=[], error='teacher_failed')]

    def targets(*args, **kwargs):
        if reason == 'cropped':
            args[0][0]['complete_turn'] = False
        if reason == 'dropout':
            kwargs['dropout_conditioning'] = True
        return prepare(*args, **kwargs)

    failed_mapping = dict(
        error='input_token_mismatch', anchors=[], segments=[], collision_count=0, merged_word_groups=0
    )
    with (
        patch(mapping_path, side_effect=None if reason == 'mapping' else mapping, return_value=failed_mapping),
        patch.object(model, '_prepare_asr_word_start_attention', side_effect=targets),
    ):
        missing = model.process_batch(**_inputs(model), timestamp_batch=batch, mode='val')
    assert missing.attention_readout_metrics['valid_frames'] == 0
    assert tuple(supervised.attention_readout_metrics) == tuple(missing.attention_readout_metrics)
    missing.attention_readout_metrics = dict(reversed(list(missing.attention_readout_metrics.items())))
    reduced = []

    def reduce(values, reduce_op):
        assert reduce_op == 'mean'
        reduced.append(values)
        return values

    model._trainer = SimpleNamespace(strategy=SimpleNamespace(reduce=reduce))
    with patch.object(model, 'log_dict') as log:
        for output in (supervised, missing):
            model._log_attention_supervision_losses(
                output.attention_readout_loss, output.attention_readout_metrics, 'train', 1, 'attention_readout'
            )
    assert reduced[0].shape == reduced[1].shape
    assert tuple(log.call_args_list[0].args[0]) == tuple(log.call_args_list[1].args[0])
    for output, packed, call in zip((supervised, missing), reduced, log.call_args_list):
        expected = {'loss': output.attention_readout_loss.detach(), **output.attention_readout_metrics}
        for key, value in zip(call.args[0], packed):
            torch.testing.assert_close(
                value, torch.as_tensor(expected[key.removeprefix('train/attention_readout_')]).float()
            )


@pytest.mark.parametrize(
    'options',
    [
        None,
        [],
        False,
        {'enabled': 1},
        {'min_silence_frames': 0},
        {'min_silence_frames': True},
        {'boundary_tolerance_frames': -1},
        {'boundary_tolerance_frames': float('nan')},
        {'monotonic_loss_weight': float('inf')},
        {'monotonic_loss_weight': True},
        {'unknown': 1},
    ],
)
def test_blank_readout_validates_configuration(options):
    model = _anchor_model(enabled=False)
    model.use_attention_readout = True
    with pytest.raises(ValueError, match='blank_alignment'):
        model._init_attention_readout(OmegaConf.create(dict(attention_readout=dict(blank_alignment=options))))


@pytest.mark.parametrize('options', [dict(detach_inputs=False), dict(word_mask=dict(enabled=True))])
def test_blank_readout_requires_detachment_and_an_unambiguous_loss_mode(options):
    with pytest.raises(ValueError, match='blank_alignment'):
        _readout_model(blank_alignment=dict(enabled=True), **options)


@pytest.mark.parametrize('explicit,expected', [('unset', 0.5), (None, None), (0.7, 0.7)])
def test_blank_readout_defaults_the_streaming_blank_threshold_without_overwriting_an_explicit_value(
    explicit, expected
):
    model = _anchor_model(enabled=False)
    model.use_attention_readout = True
    cfg = dict(attention_readout=dict(blank_alignment=dict(enabled=True)))
    if explicit != 'unset':
        cfg['timestamp_config'] = dict(blank_threshold=explicit)
        model.timestamp_config['blank_threshold'] = explicit
    model._init_attention_readout(OmegaConf.create(cfg))
    assert model.timestamp_config['blank_threshold'] == expected


def _add_raw_word_bounds(model):
    original = model._timestamp_teacher.forward

    def forward(*args, **kwargs):
        records = original(*args, **kwargs)
        for record in records:
            record['words'] = [
                dict(word='first', start=0.0, end=0.4, ctc_start=0.08, ctc_end=0.24),
                dict(word='turn', start=0.4, end=0.64, ctc_start=0.4, ctc_end=0.56),
            ]
        return records

    model._timestamp_teacher.forward = forward


def _raw_word_mapping(tokenizer, text, ids, words, duration):
    return dict(
        error=None,
        token_coverage=1.0,
        merged_word_groups=0,
        segments=[
            dict(token_start=index, token_end=index + 1, start=word['start'], end=word['end'])
            for index, word in enumerate(words)
        ],
    )


def _readout_model(
    *,
    enabled=True,
    detach_inputs=True,
    detach_until_step=None,
    multiturn=False,
    qk_adapters=False,
    freeze_tts=False,
    readout_type='pointwise',
    encoder_layers=2,
    encoder_kernel_size=3,
    use_attended_values=False,
    use_attention_composition=False,
    composition_num_routes=4,
    use_context_conditioning=False,
    use_language_conditioning=False,
    languages=None,
    word_mask=None,
    boundary_head=None,
    blank_alignment=None,
):
    model = _anchor_model(enabled=False, multiturn=multiturn)
    model.use_attention_readout = enabled
    model._init_attention_readout(
        OmegaConf.create(
            dict(
                attention_readout=dict(
                    detach_inputs=detach_inputs,
                    detach_until_step=detach_until_step,
                    freeze_tts=freeze_tts,
                    readout_type=readout_type,
                    encoder_layers=encoder_layers,
                    encoder_kernel_size=encoder_kernel_size,
                    hidden_size=8,
                    loss_weight=0.2,
                    query_chunk_size=2,
                    use_qk_adapters=qk_adapters,
                    use_attended_values=use_attended_values,
                    use_attention_composition=use_attention_composition,
                    composition_num_routes=composition_num_routes,
                    use_context_conditioning=use_context_conditioning,
                    use_language_conditioning=use_language_conditioning,
                    languages=[] if languages is None else languages,
                    query_hidden_size=8,
                    key_hidden_size=4,
                    word_mask={} if word_mask is None else word_mask,
                    boundary_head={} if boundary_head is None else boundary_head,
                    blank_alignment={} if blank_alignment is None else blank_alignment,
                )
            )
        )
    )
    model._freeze_tts_for_attention_readout()
    return model


def _target_rows(turns):
    rows = {}
    for turn in turns:
        for query, start, end in zip(
            turn.query_positions.tolist(), turn.token_indices.tolist(), turn.token_end_indices.tolist()
        ):
            assert query not in rows
            rows[query] = (start, end)
    return rows


def _enable_test_phonemes(model):
    model.phoneme_tokenizer = SimpleNamespace(pad=0, bos_token_id=1, eos_token_id=2, vocab_size=16)
    model.phoneme_stacking_factor = 1
    model.phoneme_vocab_size = 16
    model.phoneme_loss_weight = 0.1
    model.phoneme_embeddings = torch.nn.ModuleList([torch.nn.Embedding(16, model.cfg.embedding_dim)])
    model.phoneme_final_proj = torch.nn.Linear(model.cfg.hidden_dim, 16)


def _nonzero(value):
    return value is not None and bool(value.abs().sum() > 0)
