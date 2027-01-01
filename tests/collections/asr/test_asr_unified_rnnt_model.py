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

import copy
import json
import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from nemo.collections.asr.models import EncDecUnifiedRNNTBPEModel
from nemo.collections.asr.parts.preprocessing.features import normalize_batch
from nemo.collections.asr.parts.turbo_transducer.rnnt_consistency import ConsistencyRNNTLoss

LANGUAGE_DICTIONARY = {'en-US': 0, 'en': 0, 'de-DE': 2, 'de': 2, 'auto': 5}


def _config(test_data_dir, mode='dual', language=False, **unified):
    encoder = {
        '_target_': 'nemo.collections.asr.modules.StreamingTransformerEncoder',
        'feat_in': 64,
        'd_model': 64,
        'n_heads': 4,
        'n_layers': 2,
        'drop_rate': 0.0,
        'dropout_pre_encoder': 0.0,
        'self_attention_model': 'rope',
        'subsampling_factor': 4,
        'att_context_style': 'chunked_limited',
        'att_context_size': [[8, 3], [8, 1]],
    }
    model_defaults = {'enc_hidden': 64, 'pred_hidden': 32}
    if language:
        encoder.update({'num_languages': 6, 'auto_language_id': 5, 'language_embed_dim': 16})
        model_defaults['language_dictionary'] = dict(LANGUAGE_DICTIONARY)
    return DictConfig(
        {
            'sample_rate': 16000,
            'preprocessor': {
                '_target_': 'nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor',
                'normalize': 'NA',
                'dither': 0.0,
            },
            'spec_augment': {
                '_target_': 'nemo.collections.asr.modules.SpectrogramAugmentation',
                'freq_masks': 2,
                'time_masks': 2,
                'freq_width': 8,
                'time_width': 0.1,
            },
            'model_defaults': model_defaults,
            'encoder': encoder,
            'decoder': {
                '_target_': 'nemo.collections.asr.modules.RNNTDecoder',
                'prednet': {'pred_hidden': 32, 'pred_rnn_layers': 1},
            },
            'joint': {
                '_target_': 'nemo.collections.asr.modules.RNNTJoint',
                'jointnet': {'joint_hidden': 32, 'activation': 'relu'},
            },
            'decoding': {'strategy': 'greedy_batch', 'greedy': {'max_symbols': 5}},
            'tokenizer': {'dir': os.path.join(test_data_dir, "asr", "tokenizers", "an4_wpe_128"), 'type': 'wpe'},
            'unified': {'mode': mode, **unified},
        }
    )


def _batch(model, batch_size=2, num_samples=16000):
    torch.manual_seed(0)
    audio = torch.randn(batch_size, num_samples)
    audio_len = torch.tensor([num_samples, num_samples * 3 // 4])[:batch_size]
    transcript = torch.randint(1, model.tokenizer.vocab_size, (batch_size, 4))
    transcript_len = torch.tensor([4, 3])[:batch_size]
    return audio, audio_len, transcript, transcript_len


class TestEncDecUnifiedRNNTBPEModel:
    @pytest.mark.unit
    @pytest.mark.parametrize("mode", ['streaming', 'offline', 'dual', 'hybrid'])
    def test_constructor(self, test_data_dir, mode):
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, mode))
        assert model.active_modes == {'streaming': ('streaming',), 'offline': ('offline',)}.get(
            mode, ('streaming', 'offline')
        )
        assert model.inference_mode == ('streaming' if mode == 'streaming' else 'offline')

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "update, match",
        [
            ({'unified': {'mode': 'bogus'}}, "not supported"),
            ({'preprocessor': {'normalize': 'per_feature'}}, "preprocessor.normalize"),
            ({'encoder': {'att_context_style': 'sliding_window'}}, "chunked_limited"),
            ({'encoder': {'att_context_size': [[8, 3], [-1, -1]]}}, "only streaming contexts"),
            ({'encoder': {'att_context_size': [[8, 3], [8, -1]]}}, "right >= 0"),
            ({'encoder': {'att_context_size': [8, -1]}}, "right >= 0"),
            ({'unified': {'mode': 'hybrid', 'consistency_loss_weight': 0.1}}, "requires unified.mode='dual'"),
            ({'unified': {'mode': 'dual', 'offline_mode_prob': 0.3}}, "only applies"),
            ({'unified': {'offline_loss_weight': 1.5}}, r"must be in \[0, 1\]"),
            ({'unified': {'val_chunk_sizes': [3]}}, "no encoder.att_context_size entry"),
            ({'unified': {'consistency_teacher': 'nobody'}}, "consistency_teacher"),
            ({'unified': {'offline_feature_normalize': 'per_featur'}}, "offline_feature_normalize"),
        ],
    )
    def test_invalid_config_raises(self, test_data_dir, update, match):
        cfg = OmegaConf.merge(_config(test_data_dir), update)
        with pytest.raises((ValueError, TypeError), match=match):
            EncDecUnifiedRNNTBPEModel(cfg=cfg)

    @pytest.mark.unit
    def test_chunked_context_config_builds_the_same_model_as_pairs(self, test_data_dir):
        cfg = _config(test_data_dir)
        cfg.encoder.att_context_size = {'left': 8, 'chunk_sizes': [4, 2]}
        model = EncDecUnifiedRNNTBPEModel(cfg=cfg)
        assert model.encoder.att_context_size_all == [[8, 3], [8, 1]]
        assert model._resolve_val_chunk_sizes([2]) == (('streaming_c2', [8, 1]),)
        restored = EncDecUnifiedRNNTBPEModel(cfg=copy.deepcopy(model.cfg))
        assert restored.encoder.att_context_size_all == [[8, 3], [8, 1]]

    @pytest.mark.unit
    def test_views_differ_only_in_attention_and_normalization(self, test_data_dir):
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir)).eval()
        audio, audio_len, _, _ = _batch(model)
        with torch.no_grad():
            encodings = model._encode_modes(input_signal=audio, input_signal_length=audio_len)
            features, features_len = model.preprocessor(input_signal=audio, length=audio_len)
            normalized = normalize_batch(features, features_len, normalize_type='per_feature')[0]
            offline, _ = model.encoder(audio_signal=normalized, length=features_len, att_context_size=[-1, -1])
            streaming, _ = model.encoder(audio_signal=features, length=features_len)
        torch.testing.assert_close(encodings['offline'][0], offline)
        torch.testing.assert_close(encodings['streaming'][0], streaming)

    @pytest.mark.unit
    def test_forward_follows_inference_mode(self, test_data_dir):
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir)).eval()
        audio, audio_len, _, _ = _batch(model)
        with torch.no_grad():
            encodings = model._encode_modes(input_signal=audio, input_signal_length=audio_len)
            torch.testing.assert_close(
                model.forward(input_signal=audio, input_signal_length=audio_len)[0], encodings['offline'][0]
            )
            model.set_inference_mode('streaming')
            torch.testing.assert_close(
                model.forward(input_signal=audio, input_signal_length=audio_len)[0], encodings['streaming'][0]
            )
        streaming_only = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, 'streaming'))
        with pytest.raises(ValueError, match="not enabled"):
            streaming_only.set_inference_mode('offline')

    @pytest.mark.unit
    def test_dual_losses_match_per_view_losses(self, test_data_dir):
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir)).eval()
        audio, audio_len, transcript, transcript_len = _batch(model)
        with torch.no_grad():
            encodings = model._encode_modes(input_signal=audio, input_signal_length=audio_len)
            decoder_out, target_length, _ = model.decoder(targets=transcript, target_length=transcript_len)
            mode_losses, consistency = model._compute_mode_losses(encodings, decoder_out, transcript, target_length)
            for mode, (encoded, encoded_len) in encodings.items():
                expected, _ = model._compute_losses(encoded, decoder_out, transcript, encoded_len, target_length)
                torch.testing.assert_close(mode_losses[mode], expected)
        assert consistency is None
        assert model.loss.reduction == 'mean_batch'

    @pytest.mark.unit
    def test_training_losses_weight_the_views(self, test_data_dir):
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, offline_loss_weight=0.25)).eval()
        audio, audio_len, transcript, transcript_len = _batch(model)
        with torch.no_grad():
            encodings = model._encode_modes(input_signal=audio, input_signal_length=audio_len)
            loss, logs = model._training_losses(encodings, transcript, transcript_len)
        assert set(logs) == {'train_loss_streaming', 'train_loss_offline'}
        torch.testing.assert_close(loss, 0.75 * logs['train_loss_streaming'] + 0.25 * logs['train_loss_offline'])

    @pytest.mark.unit
    @pytest.mark.parametrize("teacher", ['symmetric', 'streaming'])
    def test_consistency_loss_compares_views(self, test_data_dir, teacher):
        cfg = _config(test_data_dir, consistency_loss_weight=0.5, consistency_teacher=teacher)
        model = EncDecUnifiedRNNTBPEModel(cfg=cfg).eval()
        assert isinstance(model.consistency_loss, ConsistencyRNNTLoss)
        audio, audio_len, transcript, transcript_len = _batch(model)
        with torch.no_grad():
            encodings = model._encode_modes(input_signal=audio, input_signal_length=audio_len)
            decoder_out, target_length, _ = model.decoder(targets=transcript, target_length=transcript_len)
            _, consistency = model._compute_mode_losses(
                encodings, decoder_out, transcript, target_length, compute_consistency=True
            )
            first, second = ('streaming', 'offline') if teacher == 'streaming' else ('offline', 'streaming')
            expected = model.consistency_loss(
                teacher_logits=model.joint(encoder_outputs=encodings[first][0], decoder_outputs=decoder_out),
                student_logits=model.joint(encoder_outputs=encodings[second][0], decoder_outputs=decoder_out),
                src_lengths=encodings[first][1],
                tgt_lengths=target_length,
            )
        torch.testing.assert_close(consistency, expected)
        assert consistency > 0

    @pytest.mark.unit
    def test_shared_spec_augment_masks_both_views_identically(self, test_data_dir, monkeypatch):
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir)).train()
        audio, audio_len, _, _ = _batch(model)
        features, features_len = model.preprocessor(input_signal=audio, length=audio_len)
        features = features + 1.0  # no exact zeros before masking
        for module, name in ((torch, 'set_rng_state'), (torch.cuda, 'set_rng_state')):
            monkeypatch.setattr(module, name, lambda *args, **kwargs: pytest.fail("generator state was reset"))
        torch.manual_seed(1)
        views = model._mode_features(features, features_len, ('streaming', 'offline'))
        after_shared = torch.rand(1)
        torch.manual_seed(1)
        model._mode_features(features, features_len, ('streaming',))
        after_single = torch.rand(1)
        # Per-utterance normalization zeroes the offline view's padding, so compare the valid frames.
        valid = (torch.arange(features.shape[-1]) < features_len[:, None])[:, None, :]
        assert torch.equal((views['streaming'] == 0) & valid, (views['offline'] == 0) & valid)
        assert ((views['streaming'] == 0) & valid).any()
        torch.testing.assert_close(after_shared, after_single)

    @pytest.mark.unit
    def test_half_precision_offline_normalization_matches_float32(self, test_data_dir):
        """Long, loud half-precision input whose statistics would overflow when computed in half precision."""
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir)).eval()
        generator = torch.Generator().manual_seed(0)
        features = torch.randn(1, 64, 4000, generator=generator) * 40.0
        features[..., 2000:] *= 0.05
        length = torch.tensor([4000])
        offline = model._mode_features(features.half(), length, ('offline',))['offline']
        expected = normalize_batch(features.half().float(), length, normalize_type='per_feature')[0]
        assert offline.dtype == torch.float16
        torch.testing.assert_close(offline.float(), expected, atol=1e-2, rtol=1e-2)

    @pytest.mark.unit
    def test_unshared_spec_augment_masks_views_independently(self, test_data_dir):
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, share_spec_augment=False)).train()
        audio, audio_len, _, _ = _batch(model)
        features, features_len = model.preprocessor(input_signal=audio, length=audio_len)
        views = model._mode_features(features + 1.0, features_len, ('streaming', 'offline'))
        valid = (torch.arange(features.shape[-1]) < features_len[:, None])[:, None, :]
        assert not torch.equal((views['streaming'] == 0) & valid, (views['offline'] == 0) & valid)

    @pytest.mark.unit
    @pytest.mark.parametrize("mode", ['dual', 'hybrid'])
    def test_val_loss_weights_the_views_like_training(self, test_data_dir, monkeypatch, mode):
        """Hybrid weights each view by how often it is drawn, so its val_loss compares with dual's."""
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, mode, offline_loss_weight=0.25)).eval()
        model.compute_eval_loss = True
        model._trainer = SimpleNamespace(global_step=0, log_every_n_steps=1)
        monkeypatch.setattr(model, 'log', lambda *args, **kwargs: None)
        monkeypatch.setattr(model, 'log_dict', lambda *args, **kwargs: None)
        losses = {'streaming': torch.tensor(2.0), 'offline': torch.tensor(4.0)}
        monkeypatch.setattr(model, '_compute_mode_losses', lambda *args, **kwargs: (losses, None))
        with torch.no_grad():
            logs = model.validation_pass(_batch(model), 0)
        assert logs['val_loss'].item() == pytest.approx(0.75 * 2.0 + 0.25 * 4.0)

    @pytest.mark.unit
    @pytest.mark.parametrize("after_step, global_step, expected", [(-1, 0, True), (5, 5, False), (5, 6, True)])
    def test_consistency_loss_starts_after_the_configured_step(self, test_data_dir, after_step, global_step, expected):
        cfg = _config(test_data_dir, consistency_loss_weight=0.5, consistency_after_step=after_step)
        model = EncDecUnifiedRNNTBPEModel(cfg=cfg).eval()
        model._trainer = SimpleNamespace(global_step=global_step)
        audio, audio_len, transcript, transcript_len = _batch(model)
        with torch.no_grad():
            encodings = model._encode_modes(input_signal=audio, input_signal_length=audio_len)
            _, logs = model._training_losses(encodings, transcript, transcript_len)
        assert ('train_consistency_loss' in logs) == expected

    @pytest.mark.unit
    @pytest.mark.run_only_on('GPU')  # FlexAttention has no CPU backward
    @pytest.mark.parametrize(
        "mode, unified, expected_train_keys",
        [
            ('streaming', {}, {'train_loss_streaming'}),
            ('offline', {}, {'train_loss_offline'}),
            ('hybrid', {}, {'train_offline_step'}),
            ('dual', {'consistency_loss_weight': 0.1}, {'train_loss_streaming', 'train_loss_offline'}),
        ],
    )
    def test_training_and_validation_steps(self, test_data_dir, monkeypatch, mode, unified, expected_train_keys):
        from torch.nn.attention.flex_attention import flex_attention

        from nemo.collections.asr.modules import transformer_encoder_utils

        # Use eager CUDA FlexAttention + PyTorch RNNT loss + non-CUDAGraph greedy decoding to test
        # unified training/validation orchestration without paying cold Inductor/Numba-CUDA JIT compile overhead.
        monkeypatch.setattr(transformer_encoder_utils, "_get_flex_attention", lambda _: flex_attention)
        cfg = _config(test_data_dir, mode, language=True, **unified)
        cfg.encoder.n_layers = 1
        cfg.encoder.d_model = 32
        cfg.encoder.n_heads = 2
        cfg.model_defaults.enc_hidden = 32
        cfg.loss = DictConfig({'loss_name': 'pytorch'})
        cfg.decoding.greedy.use_cuda_graph_decoder = False
        model = EncDecUnifiedRNNTBPEModel(cfg=cfg).cuda()
        model._trainer = SimpleNamespace(global_step=0, log_every_n_steps=1)
        model._optimizer = SimpleNamespace(param_groups=[{'lr': 1e-3}])
        logged = {}
        monkeypatch.setattr(model, 'log_dict', lambda logs, **kwargs: logged.update(logs))
        monkeypatch.setattr(model, 'log', lambda *args, **kwargs: None)
        batch = tuple(tensor.cuda() for tensor in (*_batch(model, num_samples=6400), torch.tensor([0, 5])))

        model.train()
        loss = model.training_step(batch, 0)['loss']
        loss.backward()
        assert torch.isfinite(loss)
        assert expected_train_keys <= set(logged)
        if mode == 'dual':
            assert logged['train_consistency_loss'] > 0
        assert model.encoder.language_embedding.weight.grad is not None

        model.eval()
        with torch.no_grad():
            logs = model.validation_pass(batch, 0)
        for active in model.active_modes:
            assert f'val_wer_{active}' in logs
        assert logs['val_wer'] == logs[f'val_wer_{model.primary_mode}']
        assert torch.isfinite(logs['val_loss'])

    @pytest.mark.unit
    def test_hybrid_draws_one_view_per_step_deterministically(self, test_data_dir):
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, 'hybrid', offline_mode_prob=0.5))
        draws = [model._training_modes(step) for step in range(200)]
        assert draws == [model._training_modes(step) for step in range(200)]
        assert all(len(modes) == 1 for modes in draws)
        assert 50 < sum(modes == ('offline',) for modes in draws) < 150
        dual = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, 'dual'))
        assert dual._training_modes(0) == ('streaming', 'offline')

    @pytest.mark.unit
    def test_val_chunk_sizes(self, test_data_dir):
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, val_chunk_sizes=[2, 4, [8, 1]]))
        # Chunk 4 is the default context [8, 3], already reported as val_wer_streaming.
        assert model._val_chunk_contexts == (('streaming_c2', [8, 1]),)

    @pytest.mark.unit
    def test_aggregate_eval_outputs(self, test_data_dir):
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, val_chunk_sizes=[2]))
        output = {'val_loss': torch.tensor(1.0)}
        for key, (num, denom) in {'offline': (1, 10), 'streaming': (2, 10), 'streaming_c2': (3, 10)}.items():
            output[f'{key}_val_wer_num'] = torch.tensor(num)
            output[f'{key}_val_wer_denom'] = torch.tensor(denom)
        output['val_wer_num'], output['val_wer_denom'] = output['offline_val_wer_num'], output['offline_val_wer_denom']
        logs = model.multi_validation_epoch_end([output, copy.deepcopy(output)])['log']
        assert logs['val_wer'] == pytest.approx(0.1)
        assert logs['val_wer_streaming'] == pytest.approx(0.2)
        assert logs['val_wer_streaming_c2'] == pytest.approx(0.3)

    @pytest.mark.unit
    def test_language_conditioning(self, test_data_dir):
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, language=True)).eval()
        with torch.no_grad():
            model.encoder.output_language_proj.weight.normal_()
        audio, audio_len, _, _ = _batch(model)
        with torch.no_grad():
            german, _ = model.forward(
                input_signal=audio, input_signal_length=audio_len, language_ids=torch.tensor([2, 2])
            )
            auto, _ = model.forward(input_signal=audio, input_signal_length=audio_len)
            model.set_inference_language_prompt('de')
            torch.testing.assert_close(model.forward(input_signal=audio, input_signal_length=audio_len)[0], german)
        assert not torch.allclose(german, auto)

    @pytest.mark.unit
    def test_language_conditioning_requires_lhotse_data(self, test_data_dir):
        cfg = _config(test_data_dir, language=True)
        cfg.train_ds = {'manifest_filepath': 'train.json', 'use_lhotse': False, 'batch_size': 2, 'shuffle': False}
        with pytest.raises(ValueError, match="use_lhotse=true"):
            EncDecUnifiedRNNTBPEModel(cfg=cfg)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "options, expected_ids",
        [
            ({'language_prompt_mode': 'language'}, [0, 2, 0, 2]),
            ({'language_prompt_mode': 'auto'}, [5, 5, 5, 5]),
            ({'language_prompt_mode': 'mixed', 'auto_language_prompt_prob': 1.0}, [5, 5, 5, 5]),
            ({'language_prompt_mode': 'mixed', 'auto_language_prompt_prob': 0.0}, [0, 2, 0, 2]),
        ],
    )
    def test_language_prompt_mode_in_lhotse_batches(self, test_data_dir, tmp_path, options, expected_ids):
        manifest = _an4_manifest(test_data_dir, tmp_path, ['en-US', 'de', 'en-US', 'de'], 'target_lang')
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, language=True))
        dataloader = model._setup_dataloader_from_config(
            DictConfig({'manifest_filepath': manifest, **_LHOTSE_TEST_LOADER, **options})
        )
        assert next(iter(dataloader))[4].tolist() == expected_ids

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "tag, expected_ids",
        [
            ('auto', [5, 5, 5, 5]),
            ('language', [0, 2, 0, 2]),
            ('langID', [0, 2, 0, 2]),
            ('unified', [5, 5, 5, 5]),
        ],
    )
    def test_prompt_mode_tag_of_a_data_source(self, test_data_dir, tmp_path, tag, expected_ids):
        """The tag accepts the language prompt mode names and the prompt models' names, as old data blends use."""
        manifest = _an4_manifest(test_data_dir, tmp_path, ['en-US', 'de', 'en-US', 'de'], 'target_lang')
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, language=True))
        input_cfg = [{'type': 'nemo', 'manifest_filepath': manifest, 'tags': {'prompt_mode': tag}}]
        config = {'input_cfg': input_cfg, **_LHOTSE_TEST_LOADER}
        config.update(language_prompt_mode='language', auto_language_prompt_prob=1.0)
        dataloader = model._setup_dataloader_from_config(DictConfig(config))
        assert next(iter(dataloader))[4].tolist() == expected_ids

    @pytest.mark.unit
    def test_unknown_prompt_mode_tag_raises(self, test_data_dir, tmp_path):
        manifest = _an4_manifest(test_data_dir, tmp_path, ['en-US', 'de'], 'target_lang')
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, language=True))
        input_cfg = [{'type': 'nemo', 'manifest_filepath': manifest, 'tags': {'prompt_mode': 'bogus'}}]
        dataloader = model._setup_dataloader_from_config(DictConfig({'input_cfg': input_cfg, **_LHOTSE_TEST_LOADER}))
        with pytest.raises(ValueError, match="cut tag 'prompt_mode'"):
            next(iter(dataloader))

    @pytest.mark.unit
    def test_lhotse_split_without_data_has_no_dataloader(self, test_data_dir):
        """A ``test_ds`` with ``use_lhotse`` but no manifest, as in the example config, builds no dataloader."""
        cfg = _config(test_data_dir, language=True)
        cfg.test_ds = {
            'manifest_filepath': None,
            'use_lhotse': True,
            'batch_size': 2,
            'shuffle': False,
            'lang_field': 'target_lang',
        }
        model = EncDecUnifiedRNNTBPEModel(cfg=cfg)
        assert model._test_dl is None

    @pytest.mark.unit
    def test_save_restore_keeps_language_conditioning(self, test_data_dir):
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, language=True)).eval()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'model.nemo')
            model.save_to(path)
            restored = EncDecUnifiedRNNTBPEModel.restore_from(path, map_location='cpu')
        assert isinstance(restored, EncDecUnifiedRNNTBPEModel)
        assert restored.language_dictionary == LANGUAGE_DICTIONARY
        for name, value in model.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[name], value)

    @pytest.mark.unit
    def test_transcribe_waveforms(self, test_data_dir):
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, language=True)).eval()
        audio = [np.random.RandomState(0).randn(16000).astype(np.float32)] * 2
        assert len(model.transcribe(audio, batch_size=2, verbose=False)) == 2

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "inference_language, kwargs, expected_ids",
        [
            (None, {}, [0, 2, 5]),
            ('de', {}, [0, 2, 2]),
            (None, {'target_lang': 'en'}, [0, 0, 0]),
            (None, {'lang_field': 'missing'}, [5, 5, 5]),
        ],
    )
    def test_transcribe_conditions_each_utterance(
        self, test_data_dir, tmp_path, monkeypatch, inference_language, kwargs, expected_ids
    ):
        """``target_lang``, then the manifest language, then the inference language, then ``auto``."""
        manifest = _an4_manifest(test_data_dir, tmp_path, ['en-US', 'de', None], 'lang')
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, language=True)).eval()
        model.set_inference_language_prompt(inference_language)
        resolved = _spy_language_ids(model, monkeypatch)
        model.transcribe(manifest, batch_size=3, verbose=False, **kwargs)
        assert resolved == [expected_ids]

    @pytest.mark.unit
    @pytest.mark.parametrize("kwargs, expected_ids", [({}, [0, 2]), ({'target_lang': 'de'}, [2, 2])])
    def test_transcribe_ignores_training_prompt_tags(self, test_data_dir, tmp_path, monkeypatch, kwargs, expected_ids):
        manifest = _an4_manifest(
            test_data_dir, tmp_path, ['en-US', 'de'], 'lang', edit_row=lambda i, row: row.update(prompt_mode='auto')
        )
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, language=True)).eval()
        resolved = _spy_language_ids(model, monkeypatch)
        model.transcribe(manifest, batch_size=2, verbose=False, **kwargs)
        assert resolved == [expected_ids]

    @pytest.mark.unit
    def test_transcribe_without_reference_text(self, test_data_dir, tmp_path):
        def drop_text(index, row):
            if index == 0:
                del row['text']
            else:
                row['text'] = None

        manifest = _an4_manifest(test_data_dir, tmp_path, ['en-US', 'de'], 'lang', edit_row=drop_text)
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, language=True)).eval()
        assert len(model.transcribe(manifest, batch_size=2, verbose=False)) == 2

    @pytest.mark.unit
    def test_training_data_without_reference_text_raises(self, test_data_dir, tmp_path):
        manifest = _an4_manifest(
            test_data_dir, tmp_path, ['en-US', 'de'], 'target_lang', edit_row=lambda i, row: row.update(text=None)
        )
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, language=True))
        dataloader = model._setup_dataloader_from_config(
            DictConfig({'manifest_filepath': manifest, **_LHOTSE_TEST_LOADER})
        )
        with pytest.raises(ValueError, match="has no transcript"):
            next(iter(dataloader))

    @pytest.mark.unit
    @pytest.mark.parametrize("language", [False, True])
    def test_prediction_writer_gets_each_cut(self, test_data_dir, tmp_path, language):
        """A partial last batch keeps its own cuts, and the prediction writer records every utterance."""
        from nemo.collections.asr.data.audio_to_text_dataset import ASRPredictionWriter

        manifest = _an4_manifest(test_data_dir, tmp_path, ['en-US', 'de', 'de'], 'target_lang')
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, language=language)).eval()
        loader_config = {**_LHOTSE_TEST_LOADER, 'manifest_filepath': manifest, 'batch_size': 2}
        loader_config.update(do_transcribe=True, global_rank=0, world_size=1, force_finite=True)
        dataloader = model._setup_dataloader_from_config(DictConfig(loader_config))
        output = os.path.join(tmp_path, "predictions.json")
        writer = ASRPredictionWriter(dataset=dataloader.dataset, output_file=output)
        cut_ids = []
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                prediction = model.predict_step(batch, batch_idx)
                cut_ids.extend(cut.id for cut, _ in prediction)
                writer.write_on_batch_end(None, model, prediction, None, batch, batch_idx, 0)
        writer.close_output_file()
        with open(manifest) as f:
            expected_audio = [json.loads(line)['audio_filepath'] for line in f]
        with open(output) as f:
            assert [json.loads(line)['audio_filepath'] for line in f] == expected_audio
        assert len(set(cut_ids)) == 3

    @pytest.mark.unit
    def test_multi_config_split_is_loaded(self, test_data_dir, tmp_path):
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, language=True))
        sources = {}
        for name, language in (('english', 'en-US'), ('german', 'de')):
            manifest = _an4_manifest(test_data_dir, tmp_path, [language], 'target_lang', name=f"{name}.json")
            sources[name] = {'manifest_filepath': manifest, **_LHOTSE_TEST_LOADER, 'batch_size': 1}
        loader_config = {'multi_config': True, 'sampler_fusion': 'zip', 'seed': 0, 'shard_seed': 0, 'shuffle': False}
        dataloader = model._setup_dataloader_from_config(DictConfig({**loader_config, 'use_lhotse': True, **sources}))
        assert sorted(next(iter(dataloader))[4].tolist()) == [0, 2]

    @pytest.mark.unit
    def test_transcribe_rejects_target_lang_without_language_conditioning(self, test_data_dir):
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir)).eval()
        audio = [np.random.RandomState(0).randn(16000).astype(np.float32)]
        with pytest.raises(ValueError, match="no language conditioning"):
            model.transcribe(audio, verbose=False, target_lang='de')

    @pytest.mark.unit
    def test_cache_aware_script_compares_against_the_offline_view(self, test_data_dir):
        from examples.asr.asr_cache_aware_streaming import speech_to_text_cache_aware_streaming_infer as infer
        from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, language=True)).eval()
        with torch.no_grad():
            model.encoder.output_language_proj.weight.normal_()
        model.set_inference_language_prompt('de')
        model.set_inference_mode('streaming')
        buffer = CacheAwareStreamingAudioBuffer(model=model)
        rng = np.random.RandomState(0)
        for num_samples in (16000, 12000):
            buffer.append_audio(rng.randn(num_samples).astype(np.float32))
        features, lengths = buffer.get_all_audios()

        _, offline = infer.perform_streaming(model, buffer, torch.float32, compare_vs_offline=True)

        assert model.inference_mode == 'streaming'
        with torch.no_grad():
            encoded, encoded_len = model._encode_modes(
                processed_signal=features, processed_signal_length=lengths, modes=('offline',)
            )['offline']
            expected = model.decoding.rnnt_decoder_predictions_tensor(
                encoder_output=encoded, encoded_lengths=encoded_len, return_hypotheses=True
            )
        assert offline == [hyp.text for hyp in expected]


_LHOTSE_TEST_LOADER = {
    'use_lhotse': True,
    'lang_field': 'target_lang',
    'sample_rate': 16000,
    'batch_size': 4,
    'shuffle': False,
    'num_workers': 0,
}


def _an4_manifest(test_data_dir, directory, languages, lang_field, edit_row=None, name="manifest.json") -> str:
    """Write AN4 utterances, one per language, with ``lang_field`` set unless the language is None.

    ``edit_row(index, row)`` may change each row before it is written.
    """
    with open(os.path.join(test_data_dir, "asr", "an4_val.json")) as f:
        entries = [json.loads(line) for line in f][: len(languages)]
    path = os.path.join(directory, name)
    with open(path, "w") as f:
        for index, (entry, language) in enumerate(zip(entries, languages)):
            entry['audio_filepath'] = os.path.join(test_data_dir, entry['audio_filepath'].removeprefix('tests/data/'))
            if language is not None:
                entry[lang_field] = language
            if edit_row is not None:
                edit_row(index, entry)
            f.write(json.dumps(entry) + "\n")
    return path


def _spy_language_ids(model, monkeypatch) -> list:
    """Record the language rows the encoder resolves on each call."""
    resolved = []
    resolve = model.encoder.resolve_language_ids
    monkeypatch.setattr(
        model.encoder, 'resolve_language_ids', lambda *args: resolved.append(resolve(*args).tolist()) or resolve(*args)
    )
    return resolved
