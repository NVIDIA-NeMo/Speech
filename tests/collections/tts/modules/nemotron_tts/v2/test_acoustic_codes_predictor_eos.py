# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute native ACP sampling against observable causal cache boundaries.

The production predictor methods are executed unchanged. Small deterministic
blocks record their cache inputs and depend on prior frames, allowing these CPU
tests to distinguish canonical EOS conditioning from a post-sampling override
without constructing the full Nemotron decoder or its CUDA kernels.
"""

import ast
import copy
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.unit
PATH = Path(__file__).resolve().parents[6] / 'nemo/collections/tts/modules/nemotron_tts/v2/acoustic_codes_predictor.py'


def _load_native_predictor():
    tree = ast.parse(PATH.read_text(encoding='utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'AcousticCodesPredictor')
    names = {'predict_codes', '_embed', '_sample_codes'}
    selected = [copy.deepcopy(n) for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in selected} == names
    result = ast.ClassDef(
        name='NativePredictor',
        bases=[ast.Name(id='_Module', ctx=ast.Load())],
        keywords=[],
        body=selected,
        decorator_list=[],
    )
    # Build the class against nn.Module; all sampling/conditioning methods remain native.
    module = ast.Module(
        body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), result],
        type_ignores=[],
    )
    namespace = {'torch': torch, '_Module': torch.nn.Module}
    exec(compile(ast.fix_missing_locations(module), str(PATH), 'exec'), namespace)
    return namespace['NativePredictor']


NativePredictor = _load_native_predictor()


class _CausalCacheBlock(torch.nn.Module):
    """Runtime adapter exposing exactly what native ACP puts into each cache."""

    def __init__(self, first, count, classes):
        super().__init__()
        self.codebook_indices = tuple(range(first, first + count))
        self.num_codes = count
        self.projection = torch.nn.Linear(3, count * classes)
        self.classes = classes

    def forward(self, hidden, cache=None):
        previous = hidden.new_zeros(hidden.size(0), 1, hidden.size(2))
        if cache:
            previous = torch.cat(cache, dim=1).mean(dim=1, keepdim=True)
        if cache is not None:
            cache.append(hidden.detach().clone())
        return hidden + previous * 0.2

    def compute_logits(self, hidden):
        return self.projection(hidden).reshape(*hidden.shape[:2], self.num_codes, self.classes)


class _Predictor(NativePredictor):
    def __init__(self):
        super().__init__()
        self.codebook_size = 7
        self.audio_eos_id = 19  # Public EOS differs from compact EOS class 7.
        self.mask_token_id = 20
        self.num_output_tokens = 8
        self.num_audio_codebooks = 4
        self.sampling_in_fp32 = True
        self.blocks = torch.nn.ModuleList(
            [_CausalCacheBlock(0, 1, 8), _CausalCacheBlock(1, 2, 8), _CausalCacheBlock(3, 1, 8)]
        )
        self.embedding = torch.nn.Embedding(21, 3)
        self.embedded_codes = []
        self.sampling_calls = 0

    def embed_codes(self, codes, codebook_indices=None):
        self.embedded_codes.append((tuple(codebook_indices), codes.detach().clone()))
        return self.embedding(codes).sum(dim=1)

    def _sample_codes(self, *args, **kwargs):
        self.sampling_calls += 1
        return super()._sample_codes(*args, **kwargs)


def _equal_cache(actual, expected):
    assert len(actual) == len(expected)
    for actual_block, expected_block in zip(actual, expected):
        assert len(actual_block) == len(expected_block)
        for actual_frame, expected_frame in zip(actual_block, expected_block):
            torch.testing.assert_close(actual_frame, expected_frame, rtol=0, atol=0)


@pytest.mark.parametrize('cfg', [False, True])
def test_none_and_all_false_keep_outputs_draws_and_caches_identical(cfg):
    torch.manual_seed(22)
    baseline = _Predictor()
    optional = copy.deepcopy(baseline)
    hidden = torch.randn(3 * (2 if cfg else 1), 1, 3)
    active = torch.tensor([True, False, True])
    cache_a, cache_b = [[], [], []], [[], [], []]
    initial_rng = torch.random.get_rng_state()
    expected = baseline.predict_codes(hidden, cache=cache_a, predict=active, use_cfg=cfg, temperature=0.7, topk=5)
    expected_rng = torch.random.get_rng_state()
    torch.random.set_rng_state(initial_rng)
    actual = optional.predict_codes(
        hidden,
        cache=cache_b,
        predict=active,
        use_cfg=cfg,
        temperature=0.7,
        topk=5,
        force_eos=torch.zeros(3, dtype=torch.bool),
    )
    assert torch.equal(actual, expected)
    assert torch.equal(torch.random.get_rng_state(), expected_rng)
    assert baseline.sampling_calls == optional.sampling_calls == 3
    assert actual[1].eq(optional.mask_token_id).all()
    _equal_cache(cache_a, cache_b)


@pytest.mark.parametrize('cfg', [False, True])
def test_forced_eos_matches_native_eos_conditioning_in_every_cache_and_next_turn(cfg):
    torch.manual_seed(57)
    forced = _Predictor()
    reference = copy.deepcopy(forced)
    hidden = torch.randn(3 * (2 if cfg else 1), 1, 3)
    active = torch.tensor([True, True, False])
    stop = torch.tensor([True, False, True])  # Inactive forced row must remain MASK.
    cache_f, cache_r = [[], [], []], [[], [], []]
    native_sample = reference._sample_codes

    def natural_eos(*args, **kwargs):
        sampled = native_sample(*args, **kwargs)
        # Reference emits EOS through the original compact-code mapping, not force_eos.
        sampled[stop] = reference.codebook_size
        return sampled

    reference._sample_codes = natural_eos
    initial_rng = torch.random.get_rng_state()
    actual = forced.predict_codes(
        hidden, cache=cache_f, predict=active, force_eos=stop, use_cfg=cfg, cfg_scale=2.5, temperature=0.8, topk=6
    )
    forced_rng = torch.random.get_rng_state()
    torch.random.set_rng_state(initial_rng)
    expected = reference.predict_codes(
        hidden, cache=cache_r, predict=active, use_cfg=cfg, cfg_scale=2.5, temperature=0.8, topk=6
    )
    assert actual[0].eq(forced.audio_eos_id).all()
    assert actual[2].eq(forced.mask_token_id).all()
    assert torch.equal(actual, expected)
    assert torch.equal(torch.random.get_rng_state(), forced_rng)
    assert forced.sampling_calls == reference.sampling_calls == 3
    _equal_cache(cache_f, cache_r)
    for _, embedded in forced.embedded_codes:
        assert embedded[0].eq(forced.audio_eos_id).all()
        assert embedded[2].eq(forced.mask_token_id).all()
    # Reuse caches for a later frame/turn: output/cache parity must persist.
    reference._sample_codes = native_sample
    next_hidden = hidden * -0.3
    next_rng = torch.random.get_rng_state()
    actual_next = forced.predict_codes(next_hidden, cache=cache_f, predict=active, use_cfg=cfg, temperature=0.6)
    after_next = torch.random.get_rng_state()
    torch.random.set_rng_state(next_rng)
    expected_next = reference.predict_codes(next_hidden, cache=cache_r, predict=active, use_cfg=cfg, temperature=0.6)
    assert torch.equal(actual_next, expected_next)
    assert torch.equal(torch.random.get_rng_state(), after_next)
    _equal_cache(cache_f, cache_r)
    assert all(len(block) == 2 for block in cache_f), 'Forced EOS must not advance any block twice'


@pytest.mark.parametrize('cfg', [False, True])
def test_force_eos_does_not_change_unselected_streams_or_number_of_sampling_calls(cfg):
    torch.manual_seed(13)
    baseline = _Predictor()
    forced = copy.deepcopy(baseline)
    hidden = torch.randn(3 * (2 if cfg else 1), 1, 3)
    initial_rng = torch.random.get_rng_state()
    ordinary = baseline.predict_codes(hidden, use_cfg=cfg, temperature=0.8)
    ordinary_rng = torch.random.get_rng_state()
    torch.random.set_rng_state(initial_rng)
    actual = forced.predict_codes(hidden, use_cfg=cfg, force_eos=torch.tensor([False, True, False]), temperature=0.8)
    assert torch.equal(actual[[0, 2]], ordinary[[0, 2]])
    assert actual[1].eq(forced.audio_eos_id).all()
    assert torch.equal(torch.random.get_rng_state(), ordinary_rng)
    assert forced.sampling_calls == baseline.sampling_calls == len(forced.blocks)


@pytest.mark.parametrize(
    'mask',
    [torch.zeros(6, dtype=torch.bool), torch.zeros(3, 1, dtype=torch.bool), torch.zeros(3), [True, False, False]],
)
def test_invalid_force_mask_fails_before_sampling_or_cache_writes(mask):
    predictor = _Predictor()
    cache = [[], [], []]
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match='force_eos'):
        predictor.predict_codes(torch.zeros(6, 1, 3), cache=cache, use_cfg=True, force_eos=mask)
    assert predictor.sampling_calls == 0
    assert torch.equal(torch.random.get_rng_state(), before)
    assert not any(cache)


def test_greedy_force_path_still_uses_normal_sampling_and_public_eos_mapping():
    predictor = _Predictor()
    hidden = torch.randn(2, 1, 3)
    before = torch.random.get_rng_state()
    result = predictor.predict_codes(hidden, force_eos=torch.tensor([True, False]), temperature=0)
    assert result[0].eq(predictor.audio_eos_id).all()
    assert predictor.sampling_calls == len(predictor.blocks)
    assert ((result[1] < predictor.codebook_size) | result[1].eq(predictor.audio_eos_id)).all()
    assert torch.equal(torch.random.get_rng_state(), before)
