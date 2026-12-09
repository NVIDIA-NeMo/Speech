# SPDX-FileCopyrightText: Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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
from unittest.mock import Mock

import pytest
import torch
from omegaconf import DictConfig

from nemo.collections.asr.data.ssl_dataset import AudioNoiseBatch
from nemo.collections.asr.losses import ContrastiveLoss, MultiMLMLoss
from nemo.collections.asr.models import EncDecDenoiseMaskedTokenPredModel, SpeechEncDecSelfSupervisedModel
from nemo.collections.asr.models.ssl_models import EncDecMaskedTokenPredModel
from nemo.core.classes.common import typecheck


@pytest.fixture()
def ssl_model():
    preprocessor = {
        'cls': 'nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor',
        'params': dict({'pad_to': 16, 'dither': 0}),
    }

    model_defaults = {'enc_hidden': 32, 'dec_out': 128}

    encoder = {
        'cls': 'nemo.collections.asr.modules.ConvASREncoder',
        'params': {
            'feat_in': 64,
            'activation': 'relu',
            'conv_mask': True,
            'jasper': [
                {
                    'filters': model_defaults['enc_hidden'],
                    'repeat': 1,
                    'kernel': [1],
                    'stride': [1],
                    'dilation': [1],
                    'dropout': 0.0,
                    'residual': False,
                    'separable': True,
                    'se': True,
                    'se_context_size': -1,
                },
                {
                    'filters': model_defaults['enc_hidden'],
                    'repeat': 1,
                    'kernel': [1],
                    'stride': [1],
                    'dilation': [1],
                    'dropout': 0.0,
                    'residual': False,
                    'separable': True,
                    'se': True,
                    'se_context_size': -1,
                },
                {
                    'filters': model_defaults['enc_hidden'],
                    'repeat': 1,
                    'kernel': [1],
                    'stride': [1],
                    'dilation': [1],
                    'dropout': 0.0,
                    'residual': False,
                    'separable': True,
                    'se': True,
                    'se_context_size': -1,
                },
            ],
        },
    }

    spec_augment = {
        '_target_': 'nemo.collections.asr.modules.MaskedPatchAugmentation',
        'freq_masks': 3,
        'freq_width': 20,
        'patch_size': 16,
        'mask_patches': 0.5,
    }

    loss_list_contr_mlm = {
        'contr': {
            'decoder': {
                '_target_': 'nemo.collections.asr.modules.ConvASRDecoderReconstruction',
                'feat_in': model_defaults['enc_hidden'],
                'feat_hidden': 128,
                'feat_out': model_defaults['dec_out'],
                'stride_layers': 0,
                'non_stride_layers': 0,
                'stride_transpose': False,
            },
            'loss': {
                '_target_': 'nemo.collections.asr.losses.ContrastiveLoss',
                'in_dim': 64,
                'proj_dim': model_defaults['dec_out'],
                'combine_time_steps': 1,
                'quantized_targets': True,
                'codebook_size': 64,
                'sample_from_same_utterance_only': True,
                'sample_from_non_masked': False,
                'num_negatives': 3,
            },
        },
        'mlm': {
            'decoder': {
                '_target_': 'nemo.collections.asr.modules.ConvASRDecoder',
                'feat_in': model_defaults['enc_hidden'],
                'num_classes': 4096,
            },
            'loss': {'_target_': 'nemo.collections.asr.losses.MLMLoss', 'combine_time_steps': 1},
            'targets_from_loss': "contr",
        },
    }

    modelConfig_contr_mlm = DictConfig(
        {
            'preprocessor': DictConfig(preprocessor),
            'spec_augment': DictConfig(spec_augment),
            'model_defaults': DictConfig(model_defaults),
            'encoder': DictConfig(encoder),
            'loss_list': DictConfig(loss_list_contr_mlm),
        }
    )
    ssl_model = SpeechEncDecSelfSupervisedModel(cfg=modelConfig_contr_mlm)
    return ssl_model


@pytest.fixture()
def denoise_mlm_ssl_model():

    model_defaults = {
        "subsampling_factor": 1,
        'enc_hidden': 32,
        'dec_out': 128,
        "sample_rate": 16000,
        "num_classes": 32,
        "num_books": 1,
        "code_dim": 16,
        "squeeze_single": False,
        "mask_position": "pre_conv",  # position to apply masking, before or after conv subsampling, choices in ['pre_conv', 'post_conv']
    }

    preprocessor = {
        "_target_": "nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
        "sample_rate": model_defaults["sample_rate"],
        "normalize": "per_feature",
        "window_size": 0.025,
        "window_stride": 0.01,
        "window": "hann",
        "features": 80,
        "n_fft": 512,
        "log": True,
        "frame_splicing": 1,
        "dither": 0.00001,
        "pad_to": 16,
        "pad_value": 0.0,
    }

    encoder = {
        'cls': 'nemo.collections.asr.modules.ConvASREncoder',
        'params': {
            'feat_in': preprocessor["features"],
            'activation': 'relu',
            'conv_mask': True,
            'jasper': [
                {
                    'filters': model_defaults['enc_hidden'],
                    'repeat': 1,
                    'kernel': [1],
                    'stride': [1],
                    'dilation': [1],
                    'dropout': 0.0,
                    'residual': False,
                    'separable': True,
                    'se': True,
                    'se_context_size': -1,
                },
                {
                    'filters': model_defaults['enc_hidden'],
                    'repeat': 1,
                    'kernel': [1],
                    'stride': [1],
                    'dilation': [1],
                    'dropout': 0.0,
                    'residual': False,
                    'separable': True,
                    'se': True,
                    'se_context_size': -1,
                },
                {
                    'filters': model_defaults['enc_hidden'],
                    'repeat': 1,
                    'kernel': [1],
                    'stride': [1],
                    'dilation': [1],
                    'dropout': 0.0,
                    'residual': False,
                    'separable': True,
                    'se': True,
                    'se_context_size': -1,
                },
            ],
        },
    }

    spec_augment = {
        '_target_': 'nemo.collections.asr.modules.SpectrogramAugmentation',
        'freq_masks': 0,
        'time_masks': 0,
        'freq_width': 16,
        'time_width': 0.05,
    }

    masking = {
        "_target_": "nemo.collections.asr.modules.RandomBlockMasking",
        "block_size": 40,  # for pre_conv masking, 10ms per frame, 400ms per block with block_size=40
        "mask_prob": 0.01,  # for allow_overlap=True, this means the mask prob for each frame; otherwise it means the overall masked proportion
        "feat_in": preprocessor["features"],
        "freeze": True,
        "allow_overlap": True,
    }

    quantizer = {
        "_target_": "nemo.collections.asr.modules.RandomProjectionVectorQuantizer",
        "feat_in": preprocessor["features"],
        "code_dim": model_defaults["code_dim"],
        "num_books": model_defaults["num_books"],
        "num_classes": model_defaults["num_classes"],
        "dist_fn": "l2",  # choices=["l2", "cosine"]
        "freeze": True,
        "squeeze_single": model_defaults["squeeze_single"],
        "combine_time_steps": model_defaults["subsampling_factor"],  # conformer sub-sampling ratio
    }

    decoder = {
        "_target_": "nemo.collections.asr.modules.MultiSoftmaxDecoder",
        "feat_in": model_defaults["enc_hidden"],
        "num_classes": model_defaults["num_classes"],
        "num_decoders": model_defaults["num_books"],
        "squeeze_single": model_defaults["squeeze_single"],
        "use_bias": True,
    }

    loss = {
        "_target_": "nemo.collections.asr.losses.MultiMLMLoss",
        "combine_time_steps": model_defaults[
            "subsampling_factor"
        ],  # conformer sub-sampling ratio for 'pre_conv', 1 for 'post_conv'
        "mask_threshold": 0.8,
        "num_decoders": model_defaults["num_books"],
        "squeeze_single": model_defaults["squeeze_single"],
    }

    optim = {
        "name": "adamw",
        "lr": 5.0,
        # optimizer arguments
        "betas": [0.9, 0.98],
        "weight_decay": 1e-3,
    }

    model_config = DictConfig(
        {
            "preprocessor": DictConfig(preprocessor),
            "spec_augment": DictConfig(spec_augment),
            'model_defaults': DictConfig(model_defaults),
            "masking": DictConfig(masking),
            "quantizer": DictConfig(quantizer),
            "encoder": DictConfig(encoder),
            "decoder": DictConfig(decoder),
            "loss": DictConfig(loss),
            "optim": DictConfig(optim),
        }
    )
    ssl_model = EncDecDenoiseMaskedTokenPredModel(cfg=model_config)
    return ssl_model


class TestSSLModel:
    @pytest.mark.unit
    def test_constructor(self, ssl_model):
        confdict = ssl_model.to_config_dict()
        instance2 = SpeechEncDecSelfSupervisedModel.from_config_dict(confdict)
        assert isinstance(instance2, SpeechEncDecSelfSupervisedModel)

    @pytest.mark.unit
    def test_contr_nonquant(self, ssl_model):
        modelConfig_contr_nonquant = ssl_model.to_config_dict()

        loss_list_contr_nonquant = dict(modelConfig_contr_nonquant['loss_list'])
        del loss_list_contr_nonquant['mlm']

        loss_list_contr_nonquant['contr']['loss']['quantized_targets'] = False

        modelConfig_contr_nonquant['loss_list'] = DictConfig(loss_list_contr_nonquant)

        ssl_model = SpeechEncDecSelfSupervisedModel(cfg=modelConfig_contr_nonquant)

        input_signal = torch.randn(size=(4, 64000))
        length = torch.randint(low=48000, high=64000, size=[4])

        with torch.no_grad():
            spectrograms, spec_masks, encoded, encoded_len = ssl_model.forward(
                input_signal=input_signal, input_signal_length=length
            )

            loss_value, loss_val_dict = ssl_model.decoder_loss_step(spectrograms, spec_masks, encoded, encoded_len)

        assert len(loss_val_dict) == 1

    @pytest.mark.unit
    def test_contr_mlm(self, ssl_model):

        input_signal = torch.randn(size=(4, 64000))
        length = torch.randint(low=48000, high=64000, size=[4])

        with torch.no_grad():
            spectrograms, spec_masks, encoded, encoded_len = ssl_model.forward(
                input_signal=input_signal, input_signal_length=length
            )

        loss_value, loss_val_dict = ssl_model.decoder_loss_step(spectrograms, spec_masks, encoded, encoded_len)

        assert len(loss_val_dict) == 2

    @pytest.mark.unit
    def test_contr_mlm_multi(self, ssl_model):
        modelConfig_contr_mlm_multi = ssl_model.to_config_dict()

        model_defaults = modelConfig_contr_mlm_multi['model_defaults']

        loss_list_contr_mlm_multi = dict(modelConfig_contr_mlm_multi['loss_list'])
        loss_list_contr_mlm_multi['mlm_2'] = {
            'decoder': {
                '_target_': 'nemo.collections.asr.modules.ConvASRDecoder',
                'feat_in': model_defaults['enc_hidden'],
                'num_classes': 4096,
            },
            'loss': {'_target_': 'nemo.collections.asr.losses.MLMLoss', 'combine_time_steps': 1},
            'output_from_layer': "encoder.0",
            'targets_from_loss': "contr",
        }
        loss_list_contr_mlm_multi['mlm_3'] = {
            'decoder': {
                '_target_': 'nemo.collections.asr.modules.ConvASRDecoder',
                'feat_in': model_defaults['enc_hidden'],
                'num_classes': 4096,
            },
            'loss': {'_target_': 'nemo.collections.asr.losses.MLMLoss', 'combine_time_steps': 1},
            'output_from_layer': "encoder.1",
            'targets_from_loss': "contr",
        }
        modelConfig_contr_mlm_multi['loss_list'] = DictConfig(loss_list_contr_mlm_multi)

        ssl_model = SpeechEncDecSelfSupervisedModel(cfg=modelConfig_contr_mlm_multi)

        input_signal = torch.randn(size=(4, 64000))
        length = torch.randint(low=48000, high=64000, size=[4])

        with torch.no_grad():
            spectrograms, spec_masks, encoded, encoded_len = ssl_model.forward(
                input_signal=input_signal, input_signal_length=length
            )

            loss_value, loss_val_dict = ssl_model.decoder_loss_step(spectrograms, spec_masks, encoded, encoded_len)

        assert len(loss_val_dict) == 4


class TestContrastiveLoss:
    @pytest.mark.unit
    def test_sample_negatives_fewer_frames_than_num_negatives(self):
        num_negatives = 40
        num_frames = 5
        num = num_frames
        feat_dim = 128

        loss = ContrastiveLoss(in_dim=64, proj_dim=feat_dim, num_negatives=num_negatives, quantized_targets=False)
        y = torch.randn(num_frames, feat_dim)

        negs, neg_idxs = loss.sample_negatives(y, num)

        assert neg_idxs.shape == (num, num_negatives)
        assert negs.shape == (num_negatives, num, feat_dim)


class TestDenoiseMLMSSLModel:
    @pytest.mark.unit
    @pytest.mark.parametrize("model_class", [EncDecMaskedTokenPredModel, EncDecDenoiseMaskedTokenPredModel])
    @pytest.mark.parametrize(
        "enabled,interval,step,should_log",
        [(True, 0, 0, False), (False, 1, 0, False), (True, 2, 0, False), (True, 2, 1, True)],
    )
    def test_training_step_coverage_interval(self, model_class, enabled, interval, step, should_log):
        model = model_class.__new__(model_class)
        torch.nn.Module.__init__(model)
        model._cfg = DictConfig({"log_codebook_coverage": enabled})
        model._trainer = SimpleNamespace(global_step=step, log_every_n_steps=interval)
        model._optimizer = SimpleNamespace(param_groups=[{"lr": 0.001}])
        outputs = (torch.zeros(1, 1, 2), torch.tensor([1]), torch.ones(1, 1, 1), torch.zeros(1, 1).long())
        model._forward_with_target_lengths = Mock(return_value=(*outputs, torch.tensor([1])))
        model.loss = Mock(return_value=torch.tensor(0.5))
        model.log_codebook_coverage = Mock()
        audio = torch.zeros(1, 160)
        lengths = torch.tensor([160])
        if model_class is EncDecDenoiseMaskedTokenPredModel:
            batch = AudioNoiseBatch(audio=audio, audio_len=lengths, noisy_audio=audio, noisy_audio_len=lengths)
        else:
            batch = (audio, lengths)
        result = model.training_step(batch, batch_idx=step)
        torch.testing.assert_close(result['loss'], torch.tensor(0.5))
        assert model.log_codebook_coverage.call_count == int(should_log)

    @pytest.mark.unit
    @pytest.mark.parametrize("distributed,empty_rank", [(False, False), (True, False), (True, True)])
    @pytest.mark.parametrize("single_book", [False, True])
    def test_codebook_coverage(self, monkeypatch, distributed, empty_rank, single_book):
        model = SimpleNamespace(cfg=DictConfig({'num_classes': 4}), log=Mock())
        tokens = torch.tensor([[[0, 0], [1, 0], [3, 3]]])
        remote_counts = torch.tensor([[0, 1, 1, 0], [0, 1, 1, 0]])
        if single_book:
            tokens = tokens[:, :, 0]
            remote_counts = remote_counts[:1]

        def all_reduce(tensor, op):
            if op == torch.distributed.ReduceOp.SUM:
                tensor.add_(remote_counts)
            elif op == torch.distributed.ReduceOp.MAX:
                tensor.copy_(torch.maximum(tensor, (remote_counts > 0).sum(dim=1)))

        monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: distributed)
        monkeypatch.setattr(torch.distributed, 'all_reduce', all_reduce)
        expected_counts = torch.tensor([[1, 1, 0, 0], [2, 0, 0, 0]])[: remote_counts.size(0)]
        if empty_rank:
            expected_counts.zero_()
        if distributed:
            expected_counts += remote_counts

        for step in (1, 2):
            EncDecDenoiseMaskedTokenPredModel.log_codebook_coverage(
                model, tokens, torch.tensor([0 if empty_rank else 2])
            )
            torch.testing.assert_close(model.cumulative_token_count, step * expected_counts)
            logged = {call.args[0]: call.args[1] for call in model.log.call_args_list}
            coverage = (expected_counts > 0).sum(dim=1) / 4.0
            for n, expected in enumerate(coverage):
                torch.testing.assert_close(logged[f'codebook_coverage_cb{n}'], expected)
                torch.testing.assert_close(logged[f'cumul_codebook_coverage_cb{n}'], expected)
            torch.testing.assert_close(logged['codebook_coverage_avg'], coverage.mean())
            model.log.reset_mock()

    @pytest.mark.unit
    def test_forward(self, denoise_mlm_ssl_model):
        input_signal = torch.randn(size=(4, 64000))
        input_length = torch.randint(low=48000, high=64000, size=[4])
        noise = 0.1 * torch.ones_like(input_signal)
        noisy_input_signal = input_signal + noise
        noisy_input_length = input_length
        with torch.no_grad():
            with typecheck.disable_checks():
                log_probs, encoded_len, masks, tokens = denoise_mlm_ssl_model.forward(
                    input_signal=input_signal,
                    input_signal_length=input_length,
                    noisy_input_signal=noisy_input_signal,
                    noisy_input_signal_length=noisy_input_length,
                )

        assert log_probs.size(0) == 4
        assert log_probs.size(2) == denoise_mlm_ssl_model.cfg.model_defaults.num_classes
        assert encoded_len.size(0) == 4
        assert masks.size(0) == 4
        assert tokens.size(0) == 4
        assert masks.sum() == 0.0  # no mask should be applied to the input by default

    @pytest.mark.unit
    def test_forward_masked(self, denoise_mlm_ssl_model: EncDecDenoiseMaskedTokenPredModel):
        input_signal = torch.randn(size=(4, 64000))
        input_length = torch.randint(low=48000, high=64000, size=[4])
        noise = 0.1 * torch.ones_like(input_signal)
        noisy_input_signal = input_signal + noise
        noisy_input_length = input_length

        with torch.no_grad():
            with typecheck.disable_checks():
                log_probs, encoded_len, masks, tokens = denoise_mlm_ssl_model.forward(
                    input_signal=input_signal,
                    input_signal_length=input_length,
                    noisy_input_signal=noisy_input_signal,
                    noisy_input_signal_length=noisy_input_length,
                    apply_mask=True,
                )

        loss_value = denoise_mlm_ssl_model.loss(
            masks=masks, decoder_outputs=log_probs, targets=tokens, decoder_lengths=encoded_len
        )

        assert log_probs.size(0) == 4
        assert log_probs.size(2) == denoise_mlm_ssl_model.cfg.model_defaults.num_classes
        assert encoded_len.size(0) == 4
        assert masks.size(0) == 4
        assert tokens.size(0) == 4
        assert masks.sum() > 0.0  # mask should be applied to the input
        assert not torch.isnan(loss_value)


class TestMultiMLMLoss:
    @pytest.mark.unit
    @pytest.mark.parametrize("num_decoders,squeeze_single", [(1, True), (1, False), (2, False)])
    def test_alignment_ignores_unmatched_decoder_frame(self, num_decoders, squeeze_single):
        logits = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]]).unsqueeze(-1).repeat(1, 1, 1, num_decoders)
        logits.requires_grad_()
        log_probs = logits.log_softmax(dim=2)
        targets = torch.zeros(1, 1, num_decoders, dtype=torch.long)
        if squeeze_single:
            log_probs = log_probs.squeeze(-1)
            targets = targets.squeeze(-1)
        loss_fn = MultiMLMLoss(num_decoders=num_decoders, squeeze_single=squeeze_single)
        loss = loss_fn(
            masks=torch.ones(1, 1, 2),
            decoder_outputs=log_probs,
            targets=targets,
            decoder_lengths=torch.tensor([2]),
            target_lengths=torch.tensor([1]),
        )
        torch.testing.assert_close(loss, torch.tensor(0.126928))
        loss.backward()
        assert logits.grad[:, 0].abs().sum() > 0
        torch.testing.assert_close(logits.grad[:, 1], torch.zeros_like(logits.grad[:, 1]))


@pytest.mark.unit
@pytest.mark.parametrize("num_decoders", [1, 2])
def test_empty_mask_loss_has_finite_zero_gradient(num_decoders):
    logits = torch.randn(1, 7, 4, num_decoders, requires_grad=True)
    loss = MultiMLMLoss(num_decoders=num_decoders)(
        masks=torch.zeros(1, 2, 9),
        decoder_outputs=logits.log_softmax(dim=2),
        targets=torch.zeros(1, 8, num_decoders, dtype=torch.long),
    )
    assert loss.isfinite() and loss.item() == 0
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


@pytest.mark.unit
@pytest.mark.parametrize("recipe", ["nest_fast-conformer-v2-xlarge", "nest_streaming_fast-conformer-v2-xlarge"])
def test_short_single_item_recipe_loss_is_finite(recipe):
    from pathlib import Path
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(Path(__file__).resolve().parents[3] / f"examples/asr/conf/ssl/nest/{recipe}.yaml")
    assert cfg.model.train_ds.batch_size == 1
    cfg.model.encoder.n_layers = 1
    cfg.model.encoder.d_model = 16
    cfg.model.encoder.n_heads = 2
    cfg.model.encoder.subsampling_conv_channels = 16
    cfg.model.num_classes = 16
    cfg.model.train_ds = None
    cfg.model.validation_ds = None
    model = EncDecDenoiseMaskedTokenPredModel(cfg.model)
    assert model.quantizer.normalize_codebooks
    model._optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    model._trainer = SimpleNamespace(global_step=0, val_dataloaders=None)
    model.log_dict = Mock()
    audio = torch.randn(1, 17600)
    batch = AudioNoiseBatch(
        audio=audio, audio_len=torch.tensor([17600]), noisy_audio=audio.clone(), noisy_audio_len=torch.tensor([17600])
    )
    torch.manual_seed(0)
    result = model.training_step(batch, 0)
    assert result["loss"].isfinite() and result["loss"].item() == 0
    result["loss"].backward()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
    model.eval()
    torch.manual_seed(0)
    with torch.no_grad():
        result = model.validation_step(batch, 0)
    assert result["val_loss"].isfinite() and result["val_loss"].item() == 0


@pytest.mark.unit
@pytest.mark.parametrize("model_class", [EncDecMaskedTokenPredModel, EncDecDenoiseMaskedTokenPredModel])
@pytest.mark.parametrize("recipe", ["nest_fast-conformer-v2-xlarge", "nest_streaming_fast-conformer-v2-xlarge"])
@pytest.mark.parametrize("num_books,squeeze_single", [(1, True), (2, False)])
@pytest.mark.parametrize("mask_position", ["pre_conv", "post_conv"])
def test_training_coverage_excludes_clean_padding(model_class, recipe, num_books, squeeze_single, mask_position):
    from pathlib import Path
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(Path(__file__).resolve().parents[3] / f"examples/asr/conf/ssl/nest/{recipe}.yaml")
    cfg.model.encoder.n_layers = 1
    cfg.model.encoder.d_model = 16
    cfg.model.encoder.n_heads = 2
    cfg.model.encoder.subsampling_conv_channels = 16
    cfg.model.num_classes = 16
    cfg.model.num_books = num_books
    cfg.model.squeeze_single = squeeze_single
    cfg.model.mask_position = mask_position
    if mask_position == "post_conv":
        cfg.model.quantizer.combine_time_steps = 1
    cfg.model.train_ds = None
    cfg.model.validation_ds = None
    cfg.model.log_codebook_coverage = True
    torch.manual_seed(0)
    model = model_class(cfg.model).eval()
    model._optimizer = SimpleNamespace(param_groups=[{"lr": 0.01}])
    model._trainer = SimpleNamespace(global_step=0, log_every_n_steps=1)
    model.log = Mock()
    log_coverage = model.log_codebook_coverage
    model.log_codebook_coverage = lambda tokens, lengths: log_coverage(tokens[:1], lengths[:1])
    short = torch.randn(17600)
    long = torch.randn(41600)
    histograms = []
    for padded in (False, True):
        audio = torch.zeros(2 if padded else 1, 41600 if padded else 17600)
        audio[0, :17600] = short
        if padded:
            audio[1] = long
        lengths = torch.tensor([17600, 41600] if padded else [17600])
        if model_class is EncDecDenoiseMaskedTokenPredModel:
            batch = AudioNoiseBatch(
                audio=audio,
                audio_len=lengths,
                noisy_audio=torch.nn.functional.pad(audio, (0, 1600)),
                noisy_audio_len=lengths + 1600,
            )
        else:
            batch = (audio, lengths)
        model.cumulative_token_count = None
        with torch.no_grad():
            model.training_step(batch, 0)
        histograms.append(model.cumulative_token_count.clone())
    expected_count = 15 if mask_position == "post_conv" and "streaming" in recipe else 14
    assert histograms[0].sum() == expected_count * num_books
    torch.testing.assert_close(histograms[0], histograms[1])
