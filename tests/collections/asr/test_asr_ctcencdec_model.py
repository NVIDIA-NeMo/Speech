# SPDX-FileCopyrightText: Copyright (c) 2020, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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
import copy
from types import SimpleNamespace

import lightning.pytorch as pl
import pytest
import torch
from lhotse import CutSet, MonoCut
from lhotse.testing.dummies import DummyManifest
from omegaconf import DictConfig, OmegaConf, open_dict

import nemo.collections.asr as nemo_asr
from nemo.collections.asr.data import audio_to_text
from nemo.collections.asr.data.audio_to_text_lhotse import LhotseSpeechToTextBpeDataset
from nemo.collections.asr.models import EncDecCTCModel, configs
from nemo.collections.asr.parts.submodules.ctc_decoding import CTCDecoding, CTCDecodingConfig
from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis
from nemo.collections.common.parts.preprocessing.parsers import make_parser
from nemo.utils.config_utils import assert_dataclass_signature_match, update_model_config


@pytest.mark.unit
@pytest.mark.parametrize("upsampling_factor", [None, 1, 2])
@pytest.mark.parametrize("timestamps", [False, True])
def test_transcribe_timestamp_offsets_use_decoder_frame_rate(upsampling_factor, timestamps):
    lengths = torch.tensor([12])
    hypotheses = [
        Hypothesis(
            score=0.0,
            y_sequence=torch.tensor([0]),
            text="hello",
            timestamp={key: [dict(start_offset=10, end_offset=11)] for key in ("word", "char", "segment")},
        )
    ]

    def decode(logits, decoder_lengths, return_hypotheses):
        assert decoder_lengths is lengths
        assert return_hypotheses is timestamps
        return hypotheses if timestamps else ["hello"]

    model = SimpleNamespace(
        decoder=SimpleNamespace(**({} if upsampling_factor is None else dict(upsampling_factor=upsampling_factor))),
        encoder=SimpleNamespace(subsampling_factor=8),
        cfg={'preprocessor': {'window_stride': 0.01}},
        decoding=SimpleNamespace(ctc_decoder_predictions_tensor=decode),
    )
    output = EncDecCTCModel._transcribe_output_processing(
        model,
        dict(logits=torch.zeros(1, 16, 4), logits_len=lengths),
        SimpleNamespace(return_hypotheses=timestamps, timestamps=timestamps),
    )
    if not timestamps:
        assert output == ["hello"]
        return
    assert output[0].y_sequence.shape[0] == 12
    for key in ("word", "char", "segment"):
        interval = output[0].timestamp[key][0]
        assert (interval['start_offset'], interval['end_offset']) == (10, 11)
        assert (interval['start'], interval['end']) == pytest.approx(
            (0.8 / (upsampling_factor or 1), 0.88 / (upsampling_factor or 1))
        )


class _LengthAwareDecoder(torch.nn.Module):
    """Test double that proves EncDecCTCModel forwards encoded lengths."""

    requires_encoded_lengths = True

    def __init__(self, num_classes_with_blank: int, upsampling_factor: int = 1):
        super().__init__()
        self.num_classes_with_blank = num_classes_with_blank
        self.received_lengths = None
        self.upsampling_factor = upsampling_factor

    def output_lengths(self, encoded_lengths):
        return encoded_lengths * self.upsampling_factor

    def forward(self, encoder_output, encoded_lengths):
        self.received_lengths = encoded_lengths.detach().clone()
        logits = encoder_output.new_zeros(
            encoder_output.shape[0], encoder_output.shape[-1] * self.upsampling_factor, self.num_classes_with_blank
        )
        return torch.log_softmax(logits, dim=-1)


@pytest.fixture()
def asr_model():
    preprocessor = {'_target_': 'nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor'}
    encoder = {
        '_target_': 'nemo.collections.asr.modules.ConvASREncoder',
        'feat_in': 64,
        'activation': 'relu',
        'conv_mask': True,
        'jasper': [
            {
                'filters': 1024,
                'repeat': 1,
                'kernel': [1],
                'stride': [1],
                'dilation': [1],
                'dropout': 0.0,
                'residual': False,
                'separable': True,
                'se': True,
                'se_context_size': -1,
            }
        ],
    }

    decoder = {
        '_target_': 'nemo.collections.asr.modules.ConvASRDecoder',
        'feat_in': 1024,
        'num_classes': 28,
        'vocabulary': [
            ' ',
            'a',
            'b',
            'c',
            'd',
            'e',
            'f',
            'g',
            'h',
            'i',
            'j',
            'k',
            'l',
            'm',
            'n',
            'o',
            'p',
            'q',
            'r',
            's',
            't',
            'u',
            'v',
            'w',
            'x',
            'y',
            'z',
            "'",
        ],
    }
    modelConfig = DictConfig(
        {'preprocessor': DictConfig(preprocessor), 'encoder': DictConfig(encoder), 'decoder': DictConfig(decoder)}
    )

    model_instance = EncDecCTCModel(cfg=modelConfig)
    return model_instance


class TestEncDecCTCModel:
    @pytest.mark.unit
    def test_constructor(self, asr_model):
        asr_model.train()
        # TODO: make proper config and assert correct number of weights
        # Check to/from config_dict:
        confdict = asr_model.to_config_dict()
        instance2 = EncDecCTCModel.from_config_dict(confdict)
        assert isinstance(instance2, EncDecCTCModel)

    @pytest.mark.unit
    def test_frozen_encoder_stays_in_eval_when_parent_trains(self, asr_model):
        asr_model.freeze_encoder()
        asr_model.train()

        assert asr_model.training
        assert not asr_model.encoder.training
        assert all(not parameter.requires_grad for parameter in asr_model.encoder.parameters())

        asr_model.unfreeze_encoder()
        assert asr_model.encoder.training
        assert all(parameter.requires_grad for parameter in asr_model.encoder.parameters())

    @pytest.mark.unit
    def test_forward(self, asr_model):
        asr_model = asr_model.eval()

        asr_model.preprocessor.featurizer.dither = 0.0
        asr_model.preprocessor.featurizer.pad_to = 0

        input_signal = torch.randn(size=(4, 512))
        length = torch.randint(low=321, high=500, size=[4])

        with torch.no_grad():
            # batch size 1
            logprobs_instance = []
            for i in range(input_signal.size(0)):
                logprobs_ins, _, _ = asr_model.forward(
                    input_signal=input_signal[i : i + 1], input_signal_length=length[i : i + 1]
                )
                logprobs_instance.append(logprobs_ins)
                print(len(logprobs_ins))
            logprobs_instance = torch.cat(logprobs_instance, 0)

            # batch size 4
            logprobs_batch, _, _ = asr_model.forward(input_signal=input_signal, input_signal_length=length)

        assert logprobs_instance.shape == logprobs_batch.shape
        diff = torch.mean(torch.abs(logprobs_instance - logprobs_batch))
        assert diff <= 1e-6
        diff = torch.max(torch.abs(logprobs_instance - logprobs_batch))
        assert diff <= 1e-6

    @pytest.mark.unit
    @pytest.mark.parametrize("upsampling_factor", [1, 2])
    def test_forward_passes_lengths_to_length_aware_decoder(self, asr_model, upsampling_factor):
        asr_model = asr_model.eval()
        asr_model.preprocessor.featurizer.dither = 0.0
        asr_model.preprocessor.featurizer.pad_to = 0
        recording_decoder = _LengthAwareDecoder(asr_model.decoder.num_classes_with_blank, upsampling_factor)
        asr_model.decoder = recording_decoder

        input_signal = torch.randn(size=(2, 512))
        input_lengths = torch.tensor([512, 321])
        with torch.no_grad():
            _, encoded_lengths, _ = asr_model(
                input_signal=input_signal,
                input_signal_length=input_lengths,
            )

        assert torch.equal(recording_decoder.received_lengths * upsampling_factor, encoded_lengths)

    @pytest.mark.unit
    def test_predict_step(self, asr_model):
        token_list = [" ", "a", "b", "c"]
        asr_model = asr_model.eval()
        cuts = DummyManifest(CutSet, begin_id=0, end_id=1, with_data=True)
        dataset = LhotseSpeechToTextBpeDataset(tokenizer=make_parser(labels=token_list), return_cuts=True)
        batch = dataset[cuts]
        outputs = asr_model.predict_step(batch, 0)
        assert len(outputs) == 1
        assert len(outputs[0]) == 2
        assert isinstance(outputs[0][0], MonoCut)
        assert isinstance(outputs[0][1], Hypothesis)

    @pytest.mark.unit
    def test_vocab_change(self, asr_model):
        old_vocab = copy.deepcopy(asr_model.decoder.vocabulary)
        nw1 = asr_model.num_weights
        asr_model.change_vocabulary(new_vocabulary=old_vocab)
        # No change
        assert nw1 == asr_model.num_weights
        new_vocab = copy.deepcopy(old_vocab)
        new_vocab.append('!')
        new_vocab.append('$')
        new_vocab.append('@')
        asr_model.change_vocabulary(new_vocabulary=new_vocab)
        # fully connected + bias
        assert asr_model.num_weights == nw1 + 3 * (asr_model.decoder._feat_in + 1)

    @pytest.mark.unit
    def test_decoding_change(self, asr_model):
        assert asr_model.decoding is not None
        assert isinstance(asr_model.decoding, CTCDecoding)
        assert asr_model.decoding.cfg.strategy == "greedy_batch"
        assert asr_model.decoding.preserve_alignments is False
        assert asr_model.decoding.compute_timestamps is False

        cfg = CTCDecodingConfig(preserve_alignments=True, compute_timestamps=True)
        asr_model.change_decoding_strategy(cfg)

        assert asr_model.decoding.preserve_alignments is True
        assert asr_model.decoding.compute_timestamps is True

    @pytest.mark.unit
    def test_wer_text_normalize(self, asr_model):
        assert asr_model.wer.wer_text_normalize is False

        cfg = copy.deepcopy(asr_model.cfg)
        with open_dict(cfg):
            cfg.wer_text_normalize = True
        model = EncDecCTCModel(cfg=cfg)
        assert model.wer.wer_text_normalize is True

        # flag is preserved when WER is re-created
        model.change_decoding_strategy(decoding_cfg=CTCDecodingConfig(strategy='greedy'))
        assert model.wer.wer_text_normalize is True

        model.change_vocabulary(new_vocabulary=copy.deepcopy(model.decoder.vocabulary) + ['!'])
        assert model.wer.wer_text_normalize is True

    @pytest.mark.unit
    def test_change_conv_asr_se_context_window(self, asr_model):
        old_cfg = copy.deepcopy(asr_model.cfg)
        asr_model.change_conv_asr_se_context_window(context_window=32)  # 32 * 0.01s context
        new_config = asr_model.cfg

        assert old_cfg.encoder.jasper[0].se_context_size == -1
        assert new_config.encoder.jasper[0].se_context_size == 32

        for name, m in asr_model.encoder.named_modules():
            if type(m).__class__.__name__ == 'SqueezeExcite':
                assert m.context_window == 32

    @pytest.mark.unit
    def test_change_conv_asr_se_context_window_no_config_update(self, asr_model):
        old_cfg = copy.deepcopy(asr_model.cfg)
        asr_model.change_conv_asr_se_context_window(context_window=32, update_config=False)  # 32 * 0.01s context
        new_config = asr_model.cfg

        assert old_cfg.encoder.jasper[0].se_context_size == -1
        assert new_config.encoder.jasper[0].se_context_size == -1  # no change

        for name, m in asr_model.encoder.named_modules():
            if type(m).__class__.__name__ == 'SqueezeExcite':
                assert m.context_window == 32

    @pytest.mark.unit
    def test_dataclass_instantiation(self, asr_model):
        model_cfg = configs.EncDecCTCModelConfig()

        # Update mandatory values
        vocabulary = asr_model.decoder.vocabulary
        model_cfg.model.labels = vocabulary

        # Update encoder
        model_cfg.model.encoder.activation = 'relu'
        model_cfg.model.encoder.feat_in = 64
        model_cfg.model.encoder.jasper = [
            nemo_asr.modules.conv_asr.JasperEncoderConfig(
                filters=1024,
                repeat=1,
                kernel=[1],
                stride=[1],
                dilation=[1],
                dropout=0.0,
                residual=False,
                se=True,
                se_context_size=-1,
            )
        ]

        # Update decoder
        model_cfg.model.decoder.feat_in = 1024
        model_cfg.model.decoder.num_classes = 28
        model_cfg.model.decoder.vocabulary = vocabulary

        # Construct the model
        asr_cfg = OmegaConf.create({'model': asr_model.cfg})
        model_cfg_v1 = update_model_config(model_cfg, asr_cfg)
        new_model = EncDecCTCModel(cfg=model_cfg_v1.model)

        assert new_model.num_weights == asr_model.num_weights
        # trainer and exp manager should be there
        # assert 'trainer' in model_cfg_v1
        # assert 'exp_manager' in model_cfg_v1
        # datasets and optim/sched should not be there after ModelPT.update_model_dataclass()
        assert 'train_ds' not in model_cfg_v1.model
        assert 'validation_ds' not in model_cfg_v1.model
        assert 'test_ds' not in model_cfg_v1.model
        assert 'optim' not in model_cfg_v1.model

        # Construct the model, without dropping additional keys
        asr_cfg = OmegaConf.create({'model': asr_model.cfg})
        model_cfg_v2 = update_model_config(model_cfg, asr_cfg, drop_missing_subconfigs=False)

        # Assert all components are in config
        # assert 'trainer' in model_cfg_v2
        # assert 'exp_manager' in model_cfg_v2
        assert 'train_ds' in model_cfg_v2.model
        assert 'validation_ds' in model_cfg_v2.model
        assert 'test_ds' in model_cfg_v2.model
        assert 'optim' in model_cfg_v2.model

        # Remove extra components (optim and sched can be kept without issue)
        with open_dict(model_cfg_v2.model):
            model_cfg_v2.model.pop('train_ds')
            model_cfg_v2.model.pop('validation_ds')
            model_cfg_v2.model.pop('test_ds')

        new_model = EncDecCTCModel(cfg=model_cfg_v2.model)

        assert new_model.num_weights == asr_model.num_weights
        # trainer and exp manager should be there

    @pytest.mark.unit
    def test_ASRDatasetConfig_for_AudioToCharDataset(self):
        # ignore some additional arguments as dataclass is generic
        IGNORE_ARGS = [
            'is_tarred',
            'num_workers',
            'batch_size',
            'tarred_audio_filepaths',
            'shuffle',
            'pin_memory',
            'drop_last',
            'tarred_shard_strategy',
            'shard_manifests',
            'shuffle_n',
            'use_start_end_token',
            'use_start_end_token',
            'bucketing_batch_size',
            'bucketing_strategy',
            'bucketing_weights',
            'channel_selector',
            'use_lhotse',
            'tarred_random_access',
            'use_bucketing',
            'batch_duration',
            'quadratic_duration',
            'bucket_batch_size',
            'bucket_duration_bins',
            'num_buckets',
            'pin_memory',
        ]

        REMAP_ARGS = {'trim_silence': 'trim'}

        result = assert_dataclass_signature_match(
            audio_to_text.AudioToCharDataset,
            configs.ASRDatasetConfig,
            ignore_args=IGNORE_ARGS,
            remap_args=REMAP_ARGS,
        )
        signatures_match, cls_subset, dataclass_subset = result

        assert signatures_match
        assert cls_subset is None
        assert dataclass_subset is None

    @pytest.mark.unit
    def test_ASRDatasetConfig_for_TarredAudioToCharDataset(self):
        # ignore some additional arguments as dataclass is generic
        IGNORE_ARGS = [
            'is_tarred',
            'num_workers',
            'batch_size',
            'shuffle',
            'pin_memory',
            'drop_last',
            'global_rank',
            'world_size',
            'use_start_end_token',
            'bucketing_batch_size',
            'bucketing_strategy',
            'bucketing_weights',
            'max_utts',
            'use_lhotse',
            'tarred_random_access',
            'use_bucketing',
            'batch_duration',
            'quadratic_duration',
            'bucket_batch_size',
            'bucket_duration_bins',
            'num_buckets',
            'pin_memory',
        ]

        REMAP_ARGS = {
            'trim_silence': 'trim',
            'tarred_audio_filepaths': 'audio_tar_filepaths',
            'tarred_shard_strategy': 'shard_strategy',
            'shuffle_n': 'shuffle',
        }

        result = assert_dataclass_signature_match(
            audio_to_text.TarredAudioToCharDataset,
            configs.ASRDatasetConfig,
            ignore_args=IGNORE_ARGS,
            remap_args=REMAP_ARGS,
        )
        signatures_match, cls_subset, dataclass_subset = result

        assert signatures_match
        assert cls_subset is None
        assert dataclass_subset is None

    @pytest.mark.unit
    @pytest.mark.parametrize("limit_train_batches", [1.0, 0.5])
    def test_setup_training_data_lhotse_iterable_with_float_limit_train_batches(
        self, asr_model, tmp_path, limit_train_batches
    ):
        # Lhotse's iterable dataset wrapper has no length, so setup must not call len() on it.
        cuts_path = tmp_path / "cuts.jsonl.gz"
        cuts = DummyManifest(CutSet, begin_id=0, end_id=4, with_data=True)
        for cut in cuts:
            cut.features = None
            cut.custom = None
            cut.supervisions[0].custom = None
        cuts.save_audios(tmp_path / "audio").to_file(cuts_path)
        trainer = pl.Trainer(
            accelerator="cpu",
            devices=1,
            limit_train_batches=limit_train_batches,
            logger=False,
            enable_checkpointing=False,
        )
        asr_model.set_trainer(trainer)
        config = DictConfig(
            {
                'use_lhotse': True,
                'cuts_path': str(cuts_path),
                'force_iterable_dataset': True,
                'batch_size': 2,
                'num_workers': 0,
                'shuffle': True,
                'labels': list(asr_model.decoder.vocabulary),
            }
        )
        if limit_train_batches != 1.0:  # Lightning can't take a fraction of an unknown epoch length.
            with pytest.raises(ValueError, match="limit_train_batches=0.5 is a fraction"):
                asr_model.setup_training_data(config)
            return

        asr_model.setup_training_data(config)

        assert isinstance(asr_model._train_dl.dataset, torch.utils.data.IterableDataset)
        assert trainer.limit_train_batches == limit_train_batches
        assert type(trainer.limit_train_batches) is float
        audio, audio_lens, tokens, token_lens = next(iter(asr_model._train_dl))
        assert audio.shape[0] == audio_lens.shape[0] == 2
        assert tokens.shape[0] == token_lens.shape[0] == 2
