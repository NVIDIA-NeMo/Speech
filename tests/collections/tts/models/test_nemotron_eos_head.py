# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native EOS integration contracts without constructing a decoder or ASR teacher.

Execute the actual production methods from their AST, with lightweight runtime
adapters for embeddings, ACP sampling, and Lightning clipping/logging. The EOS
packing, delay slicing, stopping, loss, and reduction logic are never duplicated
in this test harness. Full-model restoration is covered by the GPU smoke test.
"""

import ast
import copy
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[4]
BASE_PATH = ROOT / 'nemo/collections/tts/models/nemotron_tts/v2/base.py'
MODEL_PATH = ROOT / 'nemo/collections/tts/models/nemotron_tts/v2/model.py'
HEAD_PATH = ROOT / 'nemo/collections/tts/modules/nemotron_tts/v2/eos_head.py'
SPEC = importlib.util.spec_from_file_location('nemotron_eos_integration_head', HEAD_PATH)
HEAD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HEAD)


class _Runtime(torch.nn.Module):
    """Only Lightning's external clipping/logging behavior is substituted."""

    def __init__(self):
        super().__init__()
        self.clipped_groups = []
        self.logged = []

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        active = [p for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
        self.clipped_groups.append({id(p) for p in active})
        if active:
            torch.nn.utils.clip_grad_norm_(active, gradient_clip_val)

    def log_dict(self, values, **kwargs):
        self.logged.append((values, kwargs))


def _native_class(path, name, parent, methods):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    source = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    selected = [copy.deepcopy(n) for n in source.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    assert {n.name for n in selected} == set(methods), 'A production method disappeared or was renamed'
    cls = ast.ClassDef(
        name=name, bases=[ast.Name(id='_Parent', ctx=ast.Load())], keywords=[], body=selected, decorator_list=[]
    )
    module = ast.Module(
        body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), cls],
        type_ignores=[],
    )
    namespace = dict(
        _Parent=parent,
        torch=torch,
        math=math,
        EOSHead=HEAD.EOSHead,
        compute_eos_head_loss=HEAD.compute_eos_head_loss,
        IGNORE_INDEX=-100,
        # Standard runtime mask utility; target construction remains production code.
        get_mask_from_lengths=lambda lengths: torch.arange(int(lengths.max()), device=lengths.device)[None, :]
        < lengths[:, None],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    return namespace[name]


NativeBase = _native_class(
    BASE_PATH,
    'NemotronTTSBase',
    _Runtime,
    ['_init_eos_head', '_predict_audio_codes', '_process_predictions', 'join_embeddings_temporally'],
)
NativeModel = _native_class(
    MODEL_PATH,
    'NemotronTTSModel',
    NativeBase,
    [
        'prepare_audio_channel_embeddings',
        'slice_sequence_embeddings',
        '_compute_eos_head_loss',
        '_eos_head_metric_values',
        '_log_eos_head_losses',
        'configure_gradient_clipping',
    ],
)


class _Config(dict):
    __getattr__ = dict.__getitem__


def _model(enabled=True, **settings):
    model = NativeModel()
    model.use_eos_head = enabled
    model.frame_stacking_factor = 1
    model.num_audio_codebooks = 3
    model.audio_eos_id = 97  # Deliberately distinct from compact ACP and public codec examples.
    model.audio_bos_id = 96
    model.codebook_size = 90
    model.decoder = SimpleNamespace(config=SimpleNamespace(hidden_size=8))
    model.cfg = _Config(embedding_dim=8)
    model.phoneme_tokenizer = None
    model._init_eos_head({'eos_head': settings} if settings else {})
    return model


class _Sampler:
    def __init__(self, output=None):
        self.output = output
        self.calls = []

    def predict_codes(self, **kwargs):
        self.calls.append(kwargs)
        b = kwargs['predict'].numel() if kwargs['predict'] is not None else kwargs['hidden_states'].size(0)
        drawn = torch.randint(3, 70, (b, 1, 3))
        result = drawn if self.output is None else self.output.clone()
        if kwargs.get('force_eos') is not None:
            result = torch.where(kwargs['force_eos'][:, None, None], torch.full_like(result, 97), result)
        return result


class _ControlledHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, hidden):
        self.seen.append(hidden.detach().clone())
        return hidden[..., 0]


def _state(batch=3, cfg=False):
    hidden = torch.randn(batch * (2 if cfg else 1), 2, 8)
    return SimpleNamespace(
        config=SimpleNamespace(
            batch_size=batch, device=torch.device('cpu'), temperature=0.7, topk=80, use_cfg=cfg, cfg_scale=2.5
        ),
        last_hidden=hidden,
        acoustic_codes_predictor_cache=object(),
        gt_audio_embeddings=None,
        gt_audio_lens=None,
        finished=torch.zeros(batch, dtype=torch.bool),
        context_position=torch.zeros(batch, dtype=torch.long),
        text_tokens_seen=torch.zeros(batch, dtype=torch.long),
        turn_text_tokens_seen=torch.zeros(batch, dtype=torch.long),
        phoneme_steps=torch.zeros(batch, dtype=torch.long),
        audio_steps=torch.zeros(batch, dtype=torch.long),
        audio_prediction_start_idx=torch.full((batch,), -1),
        audio_prediction_end_idx=torch.full((batch,), -1),
        last_audio_codes=None,
        all_predictions=[],
        all_aligned_text_predictions=None,
        all_timestamp_predictions=None,
        all_ctc_timestamp_predictions=None,
        all_tts_ctc_predictions=None,
    )


def test_disabled_init_adds_no_parameters_and_preserves_rng():
    model = NativeModel()
    model.use_eos_head = False
    before = torch.random.get_rng_state()
    model._init_eos_head({})
    assert not hasattr(model, 'eos_head')
    assert not model.state_dict()
    assert torch.equal(torch.random.get_rng_state(), before)


def test_enabled_init_forks_rng_and_old_checkpoint_can_add_only_the_new_head():
    old = _model(enabled=False)
    old.synthesis = torch.nn.Linear(8, 8)
    old_state = copy.deepcopy(old.state_dict())
    torch.manual_seed(76)
    before = torch.random.get_rng_state()
    restored = _model()
    assert torch.equal(torch.random.get_rng_state(), before)
    restored.synthesis = torch.nn.Linear(8, 8)
    result = restored.load_state_dict(old_state, strict=False)
    assert result.missing_keys and all(k.startswith('eos_head.') for k in result.missing_keys)
    assert result.unexpected_keys == []
    torch.testing.assert_close(restored.synthesis.weight, old.synthesis.weight, rtol=0, atol=0)
    checkpoint = copy.deepcopy(restored.state_dict())
    loaded = _model(initial_probability=0.2)
    loaded.synthesis = torch.nn.Linear(8, 8)
    loaded.load_state_dict(checkpoint, strict=True)
    hidden = torch.randn(2, 8)
    torch.testing.assert_close(loaded.eos_head(hidden), restored.eos_head(hidden), rtol=0, atol=0)


@pytest.mark.parametrize('enabled,stopping', [(False, False), (True, False)])
def test_disabled_stopping_preserves_sampler_draws_cache_and_state(enabled, stopping):
    model = _model(enabled=enabled, use_for_stopping=stopping) if enabled else _model(enabled=False)
    model.acoustic_codes_predictor = _Sampler()
    if enabled:
        model.eos_head = _ControlledHead()
    state = _state()
    active = torch.tensor([True, False, True])
    hidden_before = state.last_hidden.clone()
    before = torch.random.get_rng_state()
    expected = torch.randint(3, 70, (3, 1, 3)).squeeze(1)
    expected_rng = torch.random.get_rng_state()
    torch.random.set_rng_state(before)
    codes, argmax = model._predict_audio_codes(state, active)
    assert torch.equal(codes, expected) and torch.equal(argmax, expected)
    assert torch.equal(torch.random.get_rng_state(), expected_rng)
    assert torch.equal(state.last_hidden, hidden_before)
    assert not state.finished.any() and not state.all_predictions
    call = model.acoustic_codes_predictor.calls[0]
    assert call['cache'] is state.acoustic_codes_predictor_cache
    assert call['predict'] is active
    if enabled:
        assert not model.eos_head.seen


def test_native_packing_multiturn_final_eos_and_already_delayed_hidden_slice():
    model = _model()
    model.eval()
    model.embed_audio_tokens = lambda codes: codes.float().mean(1)[..., None].expand(-1, -1, 8)
    codes = torch.full((2, 3, 12), 7, dtype=torch.long)
    marker = torch.zeros(2, 12, dtype=torch.bool)
    marker[0, [3, 10]] = True
    marker[1, 7] = True
    agent = torch.zeros(2, 12, dtype=torch.bool)
    agent[0, :3] = True
    agent[0, 8:10] = True
    agent[1, :7] = True
    delay = torch.tensor([4, 7])
    _, _, targets, lengths, prepared_mask = model.prepare_audio_channel_embeddings(
        codes, torch.tensor([12, 9]), delay, speech_eos_mask=marker, agent_mask=agent, audio_codes_are_stacked=True
    )
    # Assert the native constructed labels, not a second boundary-shifting algorithm.
    assert targets[0, 0].eq(model.audio_eos_id).nonzero().flatten().tolist() == [4, 11]
    assert targets[1, 0, :9].eq(model.audio_eos_id).nonzero().flatten().tolist() == [8]
    assert prepared_mask[0, [3, 4, 10, 11]].all()
    assert prepared_mask[1, 8] and lengths.tolist() == [12, 9]
    whole_hidden = torch.randn(2, 22, 8, requires_grad=True)
    prediction_hidden = model.slice_sequence_embeddings(whole_hidden, delay, lengths)
    seen = []
    hook = model.eos_head.register_forward_pre_hook(lambda _, args: seen.append(args[0].detach().clone()))
    loss, _, labels, valid, metrics = model._compute_eos_head_loss(
        prediction_hidden, targets, lengths, prepared_mask, acoustic_loss_mask=[True, False]
    )
    hook.remove()
    torch.testing.assert_close(seen[0][0, 4], whole_hidden.detach()[0, 8], rtol=0, atol=0)
    torch.testing.assert_close(seen[0][0, 11], whole_hidden.detach()[0, 15], rtol=0, atol=0)
    assert labels[0].nonzero().flatten().tolist() == [4, 11]
    assert valid[0, 11] and not valid[1].any()
    assert metrics['positive_frames'].item() == 2
    assert metrics['first_end_frames'].item() == 1 and metrics['later_end_frames'].item() == 1
    assert torch.isfinite(loss)


@pytest.mark.parametrize('detach', [True, False])
def test_actual_loss_detachment_only_controls_backbone_gradients(detach):
    model = _model(detach_inputs=detach)
    backbone = torch.nn.Linear(8, 8)
    hidden = backbone(torch.randn(2, 6, 8))
    targets = torch.full((2, 3, 6), 7, dtype=torch.long)
    targets[:, :, -1] = model.audio_eos_id
    loss, *_ = model._compute_eos_head_loss(hidden, targets, torch.tensor([6, 6]))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.eos_head.parameters())
    if detach:
        assert all(p.grad is None for p in backbone.parameters())
    else:
        assert all(p.grad is not None for p in backbone.parameters())
        assert backbone.weight.grad.abs().sum() > 0


def test_user_special_padding_and_non_acoustic_samples_do_not_supervise_head():
    model = _model()
    hidden = torch.randn(2, 7, 8)
    targets = torch.full((2, 3, 7), 7, dtype=torch.long)
    targets[0, :, 3] = model.audio_eos_id
    targets[0, :, 4] = 99  # USER/special token, never a negative acoustic frame.
    targets[0, :, 6] = model.audio_eos_id  # Padding must not become a positive.
    mask = torch.ones(2, 7, dtype=torch.bool)
    mask[0, 2] = False
    _, _, _, valid, metrics = model._compute_eos_head_loss(
        hidden, targets, torch.tensor([6, 7]), mask, acoustic_loss_mask=[True, False]
    )
    assert valid[0].tolist() == [True, True, False, True, False, True, False]
    assert not valid[1].any() and metrics['positive_frames'].item() == 1


def test_all_ignored_loss_remains_connected_to_every_head_parameter():
    model = _model()
    loss, *_ = model._compute_eos_head_loss(
        torch.randn(2, 4, 8), torch.full((2, 3, 4), 7), torch.tensor([4, 4]), acoustic_loss_mask=[False, False]
    )
    assert loss.item() == 0
    loss.backward()
    assert all(p.grad is not None and not p.grad.any() for p in model.eos_head.parameters())


def test_val_reduces_sums_before_ratios_and_train_reduction_includes_empty_rank():
    model = _model(loss_weight=2.0)
    # One small perfect batch and a larger batch with many misses: do not average recalls.
    first = torch.tensor([2, 10, 1, 9, 1, 0, 0, 1, 1, 1, 1, 0, 0], dtype=torch.float64)
    second = torch.tensor([18, 100, 9, 91, 0, 2, 9, 9, 9, 4, 0, 5, 0], dtype=torch.float64)
    names = (
        'loss_sum',
        'valid_frames',
        'positive_frames',
        'negative_frames',
        'true_positives',
        'false_positives',
        'false_negatives',
        'positive_loss_sum',
        'negative_loss_sum',
        'first_end_frames',
        'first_end_hits',
        'later_end_frames',
        'later_end_hits',
    )
    for totals in [first, second]:
        model._log_eos_head_losses(SimpleNamespace(eos_head_metrics=dict(zip(names, totals))), 'val', 1)
    assert not model.logged
    torch.testing.assert_close(model._eos_head_validation_totals, first + second)
    values = model._eos_head_metric_values(model._eos_head_validation_totals, 'val')
    assert values['val/eos_head_end_recall'].item() == pytest.approx(0.1)
    assert values['val/eos_head_end_precision'].item() == pytest.approx(1 / 3)
    assert values['val/eos_head_loss'].item() == pytest.approx(20 / 110)
    assert values['val/eos_head_loss_weighted'].item() == pytest.approx(40 / 110)
    empty = {name: torch.tensor(0.0) for name in names}
    with (
        patch.object(torch.distributed, 'is_initialized', return_value=True),
        patch.object(
            torch.distributed, 'all_reduce', side_effect=lambda totals: totals.add_(first + second)
        ) as reduce,
    ):
        model._log_eos_head_losses(SimpleNamespace(eos_head_metrics=empty), 'train', 1)
    assert reduce.call_count == 1
    assert model.logged[-1][0]['train/eos_head_end_recall'].item() == pytest.approx(0.1)
    assert model.logged[-1][1]['sync_dist'] is False


@pytest.mark.parametrize('readout_detached', [True, False])
def test_detached_eos_clipping_stays_isolated_after_readout_undetaches(readout_detached):
    model = _model(detach_inputs=True)
    model.use_attention_readout = True
    model.attention_readout = torch.nn.Linear(8, 8)
    model.synthesis = torch.nn.Linear(8, 8)
    model._attention_readout_inputs_detached = lambda: readout_detached
    parameters = list(model.parameters())
    for p in parameters:
        p.grad = torch.ones_like(p) * (100 if any(p is q for q in model.eos_head.parameters()) else 1)
    optimizer = SimpleNamespace(param_groups=[{'params': parameters}])
    eos_ids = {id(p) for p in model.eos_head.parameters()}
    readout_ids = {id(p) for p in model.attention_readout.parameters()}
    synthesis_ids = {id(p) for p in model.synthesis.parameters()}
    model.configure_gradient_clipping(optimizer, gradient_clip_val=1.0)
    expected = [synthesis_ids, readout_ids, eos_ids] if readout_detached else [synthesis_ids | readout_ids, eos_ids]
    assert model.clipped_groups == expected
    assert all(p.grad is not None for p in parameters)
    assert torch.nn.utils.clip_grad_norm_(list(model.eos_head.parameters()), float('inf')) <= 1.00001


def test_cfg_stop_uses_conditional_raw_hidden_and_preserves_sampler_rng():
    model = _model(use_for_stopping=True)
    model.eos_head = _ControlledHead()
    model.audio_out_projection = torch.nn.Linear(8, 3)
    model.acoustic_codes_predictor = _Sampler(torch.tensor([[[7, 8, 9]], [[10, 11, 12]], [[13, 14, 15]]]))
    state = _state(cfg=True)
    state.last_hidden[:3, -1, 0] = torch.tensor([9.0, -9.0, 9.0])
    state.last_hidden[3:, -1, 0] = torch.tensor([-9.0, 9.0, -9.0])
    state.finished[2] = True
    active = torch.tensor([True, True, False])
    before = torch.random.get_rng_state()
    torch.randint(3, 70, (3, 1, 3))
    after_sampling = torch.random.get_rng_state()
    torch.random.set_rng_state(before)
    with patch.object(model.audio_out_projection, 'forward', side_effect=AssertionError('No audio projection')):
        codes, _ = model._predict_audio_codes(state, active)
    torch.testing.assert_close(model.eos_head.seen[0], state.last_hidden[:3, -1], rtol=0, atol=0)
    assert codes.tolist() == [[97, 97, 97], [10, 11, 12], [13, 14, 15]]
    assert torch.equal(torch.random.get_rng_state(), after_sampling)


def test_actual_shared_prediction_updates_native_stop_indices_and_retains_codec_fallback():
    model = _model(use_for_stopping=True)
    model.eos_head = _ControlledHead()
    model.acoustic_codes_predictor = _Sampler(torch.tensor([[[7, 8, 9]], [[7, 97, 9]], [[7, 8, 9]]]))
    state = _state()
    state.last_hidden[:, -1, 0] = torch.tensor([9.0, -9.0, 9.0])
    state.all_predictions = [torch.full((3, 3, 1), 5)]
    active = torch.tensor([True, True, False])  # Third item is still context/preroll.
    audio, _ = model._process_predictions(state, ~active, torch.zeros(3, dtype=torch.bool), active)
    assert state.finished.tolist() == [True, True, False]
    assert state.audio_prediction_end_idx.tolist() == [1, 1, -1]
    assert state.audio_prediction_start_idx.tolist() == [1, 1, -1]
    assert state.audio_steps.tolist() == [1, 1, 0]
    assert audio[0, :, 0].tolist() == [97, 97, 97]
    assert audio[1, :, 0].tolist() == [7, 97, 9]  # Head does not replace native fallback.
    assert audio[2, :, 0].tolist() == [7, 8, 9]
    assert torch.equal(state.last_audio_codes[:2], audio[:2, :, 0])


def test_teacher_forced_predictions_do_not_call_or_obey_stop_head():
    model = _model(use_for_stopping=True)
    model.eos_head = _ControlledHead()
    model.acoustic_codes_predictor = _Sampler(torch.full((3, 1, 3), 7))
    state = _state()
    state.gt_audio_embeddings = torch.zeros(3, 5, 8)
    state.last_hidden[:, -1, 0] = 100
    codes, _ = model._predict_audio_codes(state, torch.ones(3, dtype=torch.bool))
    assert codes.eq(7).all() and not model.eos_head.seen


def test_ordinary_and_streaming_entrypoints_share_the_tested_prediction_path():
    tree = ast.parse(BASE_PATH.read_text(encoding='utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'NemotronTTSBase')
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    calls = lambda node, name: any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == name for n in ast.walk(node)
    )
    assert calls(methods['infer_batch'], 'streaming_step')
    assert calls(methods['streaming_step'], '_process_predictions')
    assert calls(methods['_process_predictions'], '_predict_audio_codes')
    # A prefill-like warmup returns before normal prediction, preventing premature head stops.
    step = methods['streaming_step']
    prefill = next(
        n
        for n in ast.walk(step)
        if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == 'prefill_like_step'
    )
    assert not calls(prefill, '_predict_audio_codes')
    assert any(isinstance(n, ast.Return) for n in ast.walk(prefill))


@pytest.mark.parametrize('settings', [{'use_for_stopping': 1}, {'threshold': 1}, {'pos_weight': 0}, {'typo': True}])
def test_native_initializer_rejects_unsafe_or_misspelled_options(settings):
    with pytest.raises(ValueError):
        _model(**settings)


def test_native_initializer_rejects_stopping_without_head_and_subframe_ambiguity():
    with pytest.raises(ValueError, match='requires use_eos_head'):
        _model(enabled=False, use_for_stopping=True)
    model = NativeModel()
    model.use_eos_head = True
    model.frame_stacking_factor = 2
    with pytest.raises(ValueError, match='frame_stacking_factor=1'):
        model._init_eos_head({})
