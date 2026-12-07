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
            ({'unified': {'mode': 'hybrid', 'consistency_loss_weight': 0.1}}, "requires unified.mode='dual'"),
            ({'unified': {'mode': 'dual', 'offline_mode_prob': 0.3}}, "only applies"),
            ({'unified': {'offline_loss_weight': 1.5}}, r"must be in \[0, 1\]"),
            ({'unified': {'val_chunk_sizes': [3]}}, "no encoder.att_context_size entry"),
            ({'unified': {'consistency_teacher': 'nobody'}}, "consistency_teacher"),
        ],
    )
    def test_invalid_config_raises(self, test_data_dir, update, match):
        cfg = OmegaConf.merge(_config(test_data_dir), update)
        with pytest.raises((ValueError, TypeError), match=match):
            EncDecUnifiedRNNTBPEModel(cfg=cfg)

    @pytest.mark.unit
    def test_streaming_contexts_expand_to_encoder_pairs(self, test_data_dir):
        cfg = _config(test_data_dir, streaming_contexts={'left': 8, 'chunk_sizes': [4, 2, 1]})
        del cfg.encoder['att_context_size']
        model = EncDecUnifiedRNNTBPEModel(cfg=cfg)
        assert model.encoder.att_context_size_all == [[8, 3], [8, 1], [8, 0]]
        assert model.encoder.att_context_size == [8, 3]
        # A saved config holds both forms; they agree, so it builds the same model.
        restored = EncDecUnifiedRNNTBPEModel(cfg=copy.deepcopy(model.cfg))
        assert restored.encoder.att_context_size_all == model.encoder.att_context_size_all

    @pytest.mark.unit
    def test_streaming_contexts_combine_every_left_context_with_every_chunk(self, test_data_dir):
        cfg = _config(test_data_dir, streaming_contexts={'left': [8, 4], 'chunk_sizes': [4, 2]})
        del cfg.encoder['att_context_size']
        model = EncDecUnifiedRNNTBPEModel(cfg=cfg)
        assert model.encoder.att_context_size_all == [[8, 3], [8, 1], [4, 3], [4, 1]]
        assert model.encoder.att_context_size == [8, 3]

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "streaming_contexts, keep_encoder_pairs, match",
        [
            ({'left': 8, 'chunk_sizes': [2, 4]}, True, "Set only one of them"),
            ({'left': 8, 'chunk_sizes': [4, 0]}, False, "chunk sizes >= 1"),
            ({'left': [8, -1], 'chunk_sizes': [4]}, False, "left contexts >= 0"),
            ({'left': [8, 8], 'chunk_sizes': [4]}, False, "repeats a context"),
            ({'left': [], 'chunk_sizes': [4]}, False, "must be"),
            ({'left': 8}, False, "must be"),
            ({'left': 8, 'chunk_sizes': [4], 'right': 2}, False, "must be"),
        ],
    )
    def test_invalid_streaming_contexts_raise(self, test_data_dir, streaming_contexts, keep_encoder_pairs, match):
        cfg = _config(test_data_dir, streaming_contexts=streaming_contexts)
        if not keep_encoder_pairs:
            del cfg.encoder['att_context_size']
        with pytest.raises(ValueError, match=match):
            EncDecUnifiedRNNTBPEModel(cfg=cfg)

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
    def test_shared_spec_augment_masks_both_views_identically(self, test_data_dir):
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir)).train()
        audio, audio_len, _, _ = _batch(model)
        features, features_len = model.preprocessor(input_signal=audio, length=audio_len)
        features = features + 1.0  # no exact zeros before masking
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
        model = EncDecUnifiedRNNTBPEModel(cfg=_config(test_data_dir, mode, language=True, **unified)).cuda()
        model._trainer = SimpleNamespace(global_step=0, log_every_n_steps=1)
        model._optimizer = SimpleNamespace(param_groups=[{'lr': 1e-3}])
        logged = {}
        monkeypatch.setattr(model, 'log_dict', lambda logs, **kwargs: logged.update(logs))
        monkeypatch.setattr(model, 'log', lambda *args, **kwargs: None)
        batch = tuple(tensor.cuda() for tensor in (*_batch(model), torch.tensor([0, 5])))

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
        with open(os.path.join(test_data_dir, "asr", "an4_val.json")) as f:
            entries = [json.loads(line) for line in f][:4]
        manifest = tmp_path / "manifest.json"
        with open(manifest, "w") as f:
            for i, entry in enumerate(entries):
                entry['audio_filepath'] = os.path.join(
                    test_data_dir, entry['audio_filepath'].removeprefix('tests/data/')
                )
                entry['target_lang'] = ['en-US', 'de'][i % 2]
                f.write(json.dumps(entry) + "\n")
        cfg = _config(test_data_dir, language=True)
        model = EncDecUnifiedRNNTBPEModel(cfg=cfg)
        dataloader = model._setup_dataloader_from_config(
            DictConfig(
                {
                    'manifest_filepath': str(manifest),
                    'use_lhotse': True,
                    'lang_field': 'target_lang',
                    'sample_rate': 16000,
                    'batch_size': 4,
                    'shuffle': False,
                    'num_workers': 0,
                    **options,
                }
            )
        )
        batch = next(iter(dataloader))
        assert batch[4].tolist() == expected_ids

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
        hypotheses = model.transcribe(audio, batch_size=2, verbose=False)
        assert len(hypotheses) == 2
        config = model.get_transcribe_config()
        config.target_lang = 'de'
        assert len(model.transcribe(audio, override_config=config)) == 2
