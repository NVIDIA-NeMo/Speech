# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from nemo.collections.asr.modules.transformer_encoder import StreamingTransformerEncoder
from nemo.collections.asr.parts.mixins.language_conditioned_model import (
    LanguageConditionedModelMixin,
    _language_prompt_dataset_options,
    _LanguagePromptIndexDataset,
)
from nemo.collections.asr.parts.mixins.language_conditioning import LanguageConditioningMixin


class _Encoder(LanguageConditioningMixin, nn.Module):
    def __init__(self, d_model=8, **kwargs):
        super().__init__()
        self.init_language_conditioning(d_model=d_model, **kwargs)
        self.projection = self.make_language_projection(4)


class TestLanguageConditioningMixin:
    @pytest.mark.unit
    def test_disabled_builds_nothing(self):
        enc = _Encoder()
        assert not enc.use_language_conditioning
        assert enc.projection is None
        assert len(enc.state_dict()) == 0
        assert enc.resolve_language_ids(None, 3, "cpu") is None
        assert enc.language_bias(enc.projection, None) is None

    @pytest.mark.unit
    def test_table_and_zero_initialized_projection(self):
        enc = _Encoder(num_languages=5, auto_language_id=4, language_embed_init_std=0.5)
        assert enc.language_embedding.weight.shape == (5, 8)
        assert enc.projection.in_features == 8 and enc.projection.out_features == 4
        assert torch.count_nonzero(enc.projection.weight) == 0 and torch.count_nonzero(enc.projection.bias) == 0
        assert enc.language_embedding.weight.std() > 0.1

    @pytest.mark.unit
    def test_language_embed_dim_sets_table_width(self):
        enc = _Encoder(num_languages=5, auto_language_id=0, language_embed_dim=3)
        assert enc.language_embedding.weight.shape == (5, 3)
        assert enc.projection.in_features == 3

    @pytest.mark.unit
    def test_resolve_fills_inference_language_then_auto(self):
        enc = _Encoder(num_languages=5, auto_language_id=4)
        assert enc.resolve_language_ids(None, 2, "cpu").tolist() == [4, 4]
        enc.set_inference_language(1)
        assert enc.inference_language_id == 1
        assert enc.resolve_language_ids(None, 2, "cpu").tolist() == [1, 1]
        assert enc.resolve_language_ids([2, 3], 2, "cpu").tolist() == [2, 3]
        enc.set_inference_language(None)
        assert enc.resolve_language_ids(None, 1, "cpu").tolist() == [4]

    @pytest.mark.unit
    def test_language_bias_shape(self):
        enc = _Encoder(num_languages=5, auto_language_id=4)
        bias = enc.language_bias(enc.projection, torch.tensor([0, 2, 4]))
        assert bias.shape == (3, 4)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"num_languages": -1}, "non-negative integer"),
            ({"num_languages": True, "auto_language_id": 0}, "non-negative integer"),
            ({"num_languages": 2.5}, "non-negative integer"),
            ({"num_languages": 5}, "auto_language_id is required"),
            ({"auto_language_id": 0}, "num_languages=0"),
            ({"num_languages": 5, "auto_language_id": 5}, "auto_language_id must be in"),
            ({"num_languages": 5, "auto_language_id": True}, "auto_language_id must be an integer"),
        ],
    )
    def test_invalid_configuration_raises(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            _Encoder(**kwargs)

    @pytest.mark.unit
    def test_invalid_language_ids_raise(self):
        enc = _Encoder(num_languages=5, auto_language_id=4)
        with pytest.raises(ValueError, match="must be in"):
            enc.resolve_language_ids([0, 5], 2, "cpu")
        with pytest.raises(ValueError, match="one entry per batch element"):
            enc.resolve_language_ids([0], 2, "cpu")
        with pytest.raises(ValueError, match="must be in"):
            enc.set_inference_language(7)
        with pytest.raises(ValueError, match="no language conditioning"):
            _Encoder().resolve_language_ids([0], 1, "cpu")


class _Model(LanguageConditionedModelMixin):
    def __init__(self, language_dictionary=None, num_languages=6, auto_language_id=5):
        encoder = {'num_languages': num_languages, 'auto_language_id': auto_language_id}
        model_defaults = {} if language_dictionary is None else {'language_dictionary': language_dictionary}
        self.cfg = OmegaConf.create({'encoder': encoder, 'model_defaults': model_defaults})
        self.encoder = StreamingTransformerEncoder(
            feat_in=16,
            d_model=32,
            n_heads=2,
            n_layers=1,
            num_languages=num_languages,
            auto_language_id=auto_language_id,
        )


class TestLanguageConditionedModelMixin:
    DICTIONARY = {'en-US': 0, 'en': 0, 'de-DE': 2, 'de': 2, 'auto': 5}

    @pytest.mark.unit
    def test_language_to_id(self):
        model = _Model(self.DICTIONARY)
        assert model.language_dictionary == self.DICTIONARY
        assert model.language_to_id('de-DE') == 2
        assert model.language_to_id(None) == 5
        with pytest.raises(ValueError, match="not supported"):
            model.language_to_id('fr')

    @pytest.mark.unit
    def test_set_inference_language_prompt_sets_encoder_language(self):
        model = _Model(self.DICTIONARY)
        model.set_inference_language_prompt('de')
        assert model.encoder.inference_language_id == 2
        model.set_inference_language_prompt(None)
        assert model.encoder.inference_language_id is None

    @pytest.mark.unit
    def test_unquoted_yaml_boolean_key_raises(self):
        model = _Model(OmegaConf.create("{'auto': 5, no: 1}"))
        with pytest.raises(ValueError, match="booleans"):
            model.language_dictionary

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "language_dictionary, num_languages, auto_language_id, match",
        [
            (None, 6, 5, "language_dictionary is required"),
            ({'auto': 5}, 0, None, "no language conditioning"),
            ({'en': 6, 'auto': 5}, 6, 5, "out of range"),
            ({'en': 0}, 6, 5, "must equal encoder.auto_language_id"),
            ({'en': 0, 'auto': 4}, 6, 5, "must equal encoder.auto_language_id"),
        ],
    )
    def test_invalid_dictionary_raises(self, language_dictionary, num_languages, auto_language_id, match):
        model = _Model(language_dictionary, num_languages, auto_language_id)
        with pytest.raises(ValueError, match=match):
            model.language_dictionary

    @pytest.mark.unit
    def test_no_conditioning_has_empty_dictionary(self):
        model = _Model(num_languages=0, auto_language_id=None)
        assert model.language_dictionary == {}
        model.set_inference_language_prompt(None)
        with pytest.raises(ValueError, match="no language conditioning"):
            model.set_inference_language_prompt('en')


class TestLanguagePromptOptions:
    @pytest.mark.unit
    def test_defaults_use_the_utterance_language(self):
        assert _language_prompt_dataset_options({}) == {
            'default_prompt_mode': 'langID',
            'unified_auto_ratio': 0.5,
            'prompt_mode_field': 'language_prompt_mode',
        }

    @pytest.mark.unit
    @pytest.mark.parametrize("mode, dataset_mode", [('language', 'langID'), ('auto', 'auto'), ('mixed', 'unified')])
    def test_modes_translate_to_the_dataset(self, mode, dataset_mode):
        options = _language_prompt_dataset_options(
            {'language_prompt_mode': mode, 'auto_language_prompt_prob': 0.15, 'language_prompt_mode_field': 'tag'}
        )
        assert options == {'default_prompt_mode': dataset_mode, 'unified_auto_ratio': 0.15, 'prompt_mode_field': 'tag'}

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "config, match",
        [
            ({'default_prompt_mode': 'langID'}, "default_prompt_mode -> language_prompt_mode"),
            ({'unified_auto_ratio': 0.1}, "unified_auto_ratio -> auto_language_prompt_prob"),
            ({'prompt_mode_field': 'x'}, "prompt_mode_field -> language_prompt_mode_field"),
            ({'language_prompt_mode': 'langID'}, "must be one of"),
            ({'auto_language_prompt_prob': 1.5}, r"must be in \[0, 1\]"),
        ],
    )
    def test_invalid_options_raise(self, config, match):
        with pytest.raises(ValueError, match=match):
            _language_prompt_dataset_options(config)

    @pytest.mark.unit
    @pytest.mark.parametrize("tag, dataset_mode", [(None, 'unified'), ('language', 'langID'), ('auto', 'auto')])
    def test_cut_tag_overrides_the_mode(self, tag, dataset_mode):
        dataset = _LanguagePromptIndexDataset.__new__(_LanguagePromptIndexDataset)
        dataset.prompt_mode_field = 'language_prompt_mode'
        dataset.default_prompt_mode = 'unified'
        cut = SimpleNamespace(id='cut', custom=None if tag is None else {'language_prompt_mode': tag})
        assert dataset._get_prompt_mode(cut) == dataset_mode

    @pytest.mark.unit
    def test_unknown_cut_tag_raises(self):
        dataset = _LanguagePromptIndexDataset.__new__(_LanguagePromptIndexDataset)
        dataset.prompt_mode_field = 'language_prompt_mode'
        dataset.default_prompt_mode = 'unified'
        with pytest.raises(ValueError, match="cut tag 'language_prompt_mode' of 'cut'"):
            dataset._get_prompt_mode(SimpleNamespace(id='cut', custom={'language_prompt_mode': 'langID'}))
