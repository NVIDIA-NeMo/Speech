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
import os
import sys
import tempfile

import pytest
import torch.cuda
from omegaconf import DictConfig, ListConfig, OmegaConf

from nemo.collections.asr.models import (
    EncDecClassificationModel,
    EncDecCTCModel,
    EncDecRNNTModel,
    EncDecSpeakerLabelModel,
)
from nemo.collections.asr.modules.conformer_encoder import ConformerEncoder
from nemo.collections.asr.modules.rnnt import RNNTDecoder, RNNTJoint
from nemo.collections.asr.modules.transformer.transformer import TransformerDecoderNM
from nemo.collections.asr.parts.submodules.rnnt_greedy_decoding import ONNXGreedyBatchedRNNTInfer
from nemo.collections.asr.parts.utils import asr_module_utils
from nemo.collections.common.parts.adapter_modules import LinearAdapterConfig
from nemo.core.utils import numba_utils
from nemo.core.utils.numba_utils import __NUMBA_MINIMUM_VERSION__
from nemo.utils import export_utils

NUMBA_RNNT_LOSS_AVAILABLE = numba_utils.numba_cuda_is_supported(__NUMBA_MINIMUM_VERSION__)


@pytest.fixture()
def onnx():
    pytest.importorskip("onnxscript")
    return pytest.importorskip("onnx")


class TestExportable:
    @pytest.mark.unit
    def test_conformer_default_export(self, tmp_path, onnx):
        encoder = ConformerEncoder(feat_in=4, n_layers=1, d_model=8, n_heads=2, subsampling=None).eval()
        path = str(tmp_path / "conformer.onnx")
        encoder.export(path, input_example=(torch.randn(2, 4, 16), torch.tensor([16, 12])))
        assert all(p.requires_grad for p in encoder.parameters())
        graph = onnx.load(path)
        onnx.checker.check_model(graph, full_check=True)
        assert [port.name for port in graph.graph.input] == ["audio_signal", "length"]
        assert "bypass_pre_encode" in encoder.input_types

    @pytest.mark.unit
    def test_streaming_conformer_rnnt(self, tmp_path, onnx):
        ort = pytest.importorskip("onnxruntime")
        torch.manual_seed(42)
        model = EncDecRNNTModel(cfg=_compact_streaming_conformer_rnnt_cfg()).eval()
        model.set_export_config({"cache_support": True})
        paths, _ = model.export(str(tmp_path / "streaming.onnx"), use_dynamo=True)
        session = ort.InferenceSession(paths[0], providers=["CPUExecutionProvider"])
        names = [node.name for node in session.get_inputs()]
        assert names == ["audio_signal", "length", "cache_last_channel", "cache_last_time", "cache_last_channel_len"]
        assert len(session.get_outputs()) == 5
        onnx.checker.check_model(paths[1], full_check=True)

        # Each backend carries its own cache through changing chunk lengths.
        with torch.no_grad():
            for batch in (1, 3):
                example = model.encoder.input_example(max_batch=batch)
                state = tuple(torch.zeros_like(x) for x in example[2:])
                ort_state = state
                for frames in (17, 16, 15):
                    audio = torch.randn(batch, 8, frames)
                    lengths = frames - torch.arange(batch)
                    expected = model.encoder.forward_for_export(audio, lengths, *state)
                    feed = dict(zip(names, (x.numpy() for x in (audio, lengths, *ort_state)), strict=True))
                    actual = tuple(torch.from_numpy(x) for x in session.run(None, feed))
                    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
                    state, ort_state = expected[2:], actual[2:]
                assert state[0].abs().max() > 0 and state[1].abs().max() > 0 and state[2].max() > 0

    @pytest.mark.unit
    def test_mismatched_opset_rejected_before_save(self, tmp_path, monkeypatch, onnx):
        encoder = ConformerEncoder(feat_in=4, n_layers=1, d_model=8, n_heads=2, subsampling=None).eval()
        path = tmp_path / "encoder.onnx"
        export = torch.onnx.export

        def failed_conversion(*args, **kwargs):
            # Simulate Dynamo retaining opset 18 when its downgrade to 17 fails.
            assert kwargs["opset_version"] == 17
            kwargs["opset_version"] = 18
            return export(*args, **kwargs)

        monkeypatch.setattr(torch.onnx, "export", failed_conversion)
        with pytest.raises(RuntimeError, match="requested ONNX opset 17.*produced opset 18"):
            encoder.export(
                str(path), input_example=(torch.randn(2, 4, 16), torch.tensor([16, 12])), onnx_opset_version=17
            )
        assert not list(tmp_path.iterdir())

    @pytest.mark.unit
    def test_offline_stacking_conformer_onnx_parity(self, tmp_path, onnx):
        ort = pytest.importorskip("onnxruntime")
        torch.manual_seed(42)
        encoder = ConformerEncoder(
            feat_in=8,
            n_layers=1,
            d_model=16,
            n_heads=2,
            subsampling="stacking",
            subsampling_factor=4,
            self_attention_model="rel_pos",
        ).eval()
        path = str(tmp_path / "stacking.onnx")
        example = (torch.randn(2, 8, 16), torch.tensor([16, 9]))
        encoder.export(path, input_example=example)
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        with torch.no_grad():
            for audio, lengths in (
                example,
                (torch.randn(1, 8, 7), torch.tensor([7])),
                (torch.randn(3, 8, 23), torch.tensor([23, 13, 1])),
            ):
                expected, encoded_lengths = encoder(audio_signal=audio, length=lengths)
                outputs = session.run(None, {"audio_signal": audio.numpy(), "length": lengths.numpy()})
                torch.testing.assert_close(torch.from_numpy(outputs[0]), expected, atol=2e-5, rtol=2e-5)
                torch.testing.assert_close(torch.from_numpy(outputs[1]), encoded_lengths, atol=0, rtol=0)

    @pytest.mark.unit
    @pytest.mark.parametrize("runtime", [False, True])
    def test_verify_external_weights(self, tmp_path, monkeypatch, runtime, onnx):
        if runtime:
            pytest.importorskip("onnxruntime")
        model = torch.nn.Linear(3, 2).eval()
        x = torch.randn(2, 3)
        path = tmp_path / "linear.onnx"
        torch.onnx.export(model, (x,), str(path), input_names=["x"], dynamo=True)
        graph = onnx.load(path)
        onnx.save_model(graph, path, save_as_external_data=True, location="weights.bin", size_threshold=0)
        assert (tmp_path / "weights.bin").is_file()

        # Loading the whole graph into a protobuf would fail for weights larger than 2 GiB.
        if not runtime:
            monkeypatch.setitem(sys.modules, "onnxruntime", None)
        monkeypatch.setattr(onnx, "load", lambda *args, **kwargs: pytest.fail("Expected path-based verification"))
        result = export_utils.verify_runtime(model, str(path), [(x,)], ["x"])
        assert result is (True if runtime else None)

    @pytest.mark.unit
    @pytest.mark.parametrize("use_dynamo", [False, True])
    def test_standalone_tdt_decoder_and_joiner(self, tmp_path, onnx, use_dynamo):
        ort = pytest.importorskip("onnxruntime")
        torch.manual_seed(42)
        decoder = RNNTDecoder(prednet={"pred_hidden": 8, "pred_rnn_layers": 2}, vocab_size=5).eval()
        joint = RNNTJoint(
            jointnet={"encoder_hidden": 12, "pred_hidden": 8, "joint_hidden": 16, "activation": "relu"},
            num_classes=5,
            num_extra_outputs=3,
        ).eval()

        def export_session(module, name):
            path = str(tmp_path / name)
            module.export(path, check_trace=True, use_dynamo=use_dynamo)
            onnx.checker.check_model(path, full_check=True)
            return ort.InferenceSession(path, providers=["CPUExecutionProvider"])

        def run(session, *inputs):
            feed = {port.name: x.numpy() for port, x in zip(session.get_inputs(), inputs, strict=True)}
            return tuple(torch.from_numpy(y) for y in session.run(None, feed))

        prediction = export_session(decoder, "decoder.onnx")
        joiner = export_session(joint, "joiner.onnx")
        assert isinstance(prediction.get_outputs()[0].shape[2], str)
        for state in prediction.get_outputs()[2:]:
            assert isinstance(state.shape[1], str)
        assert isinstance(joiner.get_outputs()[0].shape[2], str)
        with torch.no_grad():
            for batch, frames, tokens in [(1, 1, 1), (3, 5, 2)]:
                targets = torch.randint(0, 5, (batch, tokens), dtype=torch.int32)
                lengths = torch.full((batch,), tokens, dtype=torch.int32)
                states = tuple(torch.randn(2, batch, 8) for _ in range(2))
                encoded = torch.randn(batch, 12, frames)
                expected, next_states = decoder.predict(targets, state=states, add_sos=False)
                actual = run(prediction, targets, lengths, *states)
                torch.testing.assert_close(actual, (expected.transpose(1, 2), lengths, *next_states))
                logits = joint.joint(encoded.transpose(1, 2), expected)
                torch.testing.assert_close(run(joiner, encoded, actual[0]), (logits,))

    @pytest.mark.unit
    def test_rnnt_batched_onnx_inference(self, tmp_path, citrinet_rnnt_model, onnx):
        pytest.importorskip("onnxruntime")
        model = citrinet_rnnt_model.eval()
        # Force a known nonblank at every valid step, including frames whose features are zero.
        with torch.no_grad():
            projection = model.joint.joint_net[-1]
            projection.weight.zero_()
            projection.bias.zero_()
            projection.bias[7] = 1
        paths, _ = model.export(str(tmp_path / "model.onnx"))
        encoder = onnx.load(paths[0])
        onnx.save_model(encoder, paths[0], save_as_external_data=True, location="encoder.bin", size_threshold=1024)
        loader = ONNXGreedyBatchedRNNTInfer(*paths, max_symbols_per_step=2)
        assert loader._blank_index == model.decoder.blank_idx
        assert any(weight.external_data for weight in loader.encoder_model.graph.initializer)
        target_dims = loader.decoder_joint_inputs[1].type.tensor_type.shape.dim
        logits_dims = loader.decoder_joint_outputs[0].type.tensor_type.shape.dim
        assert logits_dims[2].dim_param == target_dims[1].dim_param != ""
        assert isinstance(loader.decoder_joint.get_outputs()[0].shape[2], str)
        for state in loader.decoder_joint_outputs[-2:]:
            dims = state.type.tensor_type.shape.dim
            assert len(dims) == 3 and dims[1].dim_param
        # Compress keeps every logit but prevents shape inference from recovering a static
        # vocabulary size. This exercises blank discovery from an actual decoder step.
        graph = onnx.load(paths[1])
        logits = graph.graph.output[0]
        vocab = model.decoder.blank_idx + 1
        mask = onnx.helper.make_tensor("keep", onnx.TensorProto.BOOL, [vocab], [True] * vocab)
        graph.graph.initializer.append(mask)
        graph.graph.node.append(onnx.helper.make_node("Compress", [logits.name, "keep"], ["scores"], axis=-1))
        logits.name = "scores"
        logits.type.tensor_type.shape.dim[-1].dim_param = "vocabulary"
        symbolic_path = str(tmp_path / "symbolic.onnx")
        onnx.save(graph, symbolic_path)
        symbolic = ONNXGreedyBatchedRNNTInfer(paths[0], symbolic_path, max_symbols_per_step=2)
        assert isinstance(symbolic.decoder_joint.get_outputs()[0].shape[-1], str)
        for decoder in (loader, symbolic):
            assert decoder._blank_index == model.decoder.blank_idx
            for batch in (1, 3):
                states = decoder._get_initial_states(batch)
                assert [tuple(s.shape) for s in states] == [(1, batch, 256)] * 2
                hypotheses = decoder(torch.zeros(batch, 80, 8), torch.tensor([8, 5, 2][:batch]))
                # Encoder stride two, two symbols per frame. Padding must not produce tokens.
                assert [h.y_sequence.tolist() for h in hypotheses] == [[7] * 8, [7] * 6, [7] * 2][:batch]

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.gpu
    def test_EncDecCTCModel_export_to_onnx(self, onnx):
        model_config = DictConfig(
            {
                'preprocessor': DictConfig(self.preprocessor),
                'encoder': DictConfig(self.encoder_dict),
                'decoder': DictConfig(self.decoder_dict),
            }
        )
        model = EncDecCTCModel(cfg=model_config).cuda()
        with tempfile.TemporaryDirectory() as tmpdir:
            filename = os.path.join(tmpdir, 'qn.onnx')
            model.export(
                output=filename,
                check_trace=True,
            )
            onnx_model = onnx.load(filename)
            onnx.checker.check_model(onnx_model, full_check=True)  # throws when failed
            assert onnx_model.graph.input[0].name == 'audio_signal'
            assert onnx_model.graph.output[0].name == 'logprobs'

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.gpu
    def test_EncDecClassificationModel_export_to_onnx(self, speech_classification_model, onnx):
        model = speech_classification_model.cuda()
        with tempfile.TemporaryDirectory() as tmpdir:
            filename = os.path.join(tmpdir, 'edc.onnx')
            model.export(
                output=filename,
                check_trace=True,
            )
            onnx_model = onnx.load(filename)
            onnx.checker.check_model(onnx_model, full_check=True)  # throws when failed
            assert onnx_model.graph.input[0].name == 'audio_signal'
            assert onnx_model.graph.output[0].name == 'logits'

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.gpu
    def test_EncDecSpeakerLabelModel_export_to_onnx(self, speaker_label_model, onnx):
        model = speaker_label_model.cuda()
        with tempfile.TemporaryDirectory() as tmpdir:
            filename = os.path.join(tmpdir, 'sl.onnx')
            model.export(output=filename)
            onnx_model = onnx.load(filename)
            onnx.checker.check_model(onnx_model, full_check=True)  # throws when failed
            assert onnx_model.graph.input[0].name == 'audio_signal'
            assert onnx_model.graph.output[0].name == 'logits'

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.gpu
    def test_EncDecCitrinetModel_export_to_onnx(self, citrinet_model, onnx):
        model = citrinet_model.cuda()
        with tempfile.TemporaryDirectory() as tmpdir:
            filename = os.path.join(tmpdir, 'citri.onnx')
            model.export(output=filename)
            onnx_model = onnx.load(filename)
            onnx.checker.check_model(onnx_model, full_check=True)  # throws when failed
            assert onnx_model.graph.input[0].name == 'audio_signal'
            assert onnx_model.graph.input[1].name == 'length'
            assert onnx_model.graph.output[0].name == 'logprobs'

    @pytest.mark.pleasefixme
    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    def test_ConformerModel_export_to_onnx(self, conformer_model, onnx):
        model = conformer_model.cuda()
        with tempfile.TemporaryDirectory() as tmpdir, torch.cuda.amp.autocast():
            filename = os.path.join(tmpdir, 'conf.onnx')
            device = next(model.parameters()).device
            input_example = torch.randn(4, model.encoder._feat_in, 777, device=device)
            input_example_length = torch.full(size=(input_example.shape[0],), fill_value=777, device=device)
            model.export(
                output=filename,
                input_example=tuple([input_example, input_example_length]),
                check_trace=True,
            )

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.gpu
    def test_EncDecCitrinetModel_limited_SE_export_to_onnx(self, citrinet_model, onnx):
        model = citrinet_model.cuda()
        asr_module_utils.change_conv_asr_se_context_window(model, context_window=24, update_config=False)

        with tempfile.TemporaryDirectory() as tmpdir, torch.cuda.amp.autocast():
            filename = os.path.join(tmpdir, 'citri_se.onnx')
            model.export(
                output=filename,
                check_trace=True,
            )
            onnx_model = onnx.load(filename)
            onnx.checker.check_model(onnx_model, full_check=True)  # throws when failed
            assert onnx_model.graph.input[0].name == 'audio_signal'
            assert onnx_model.graph.input[1].name == 'length'
            assert onnx_model.graph.output[0].name == 'logprobs'

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.gpu
    def test_EncDecRNNTModel_export_to_onnx(self, citrinet_rnnt_model, onnx):
        model = citrinet_rnnt_model.cuda()

        with tempfile.TemporaryDirectory() as tmpdir:
            fn = 'citri_rnnt.onnx'
            filename = os.path.join(tmpdir, fn)
            files, descr = model.export(output=filename, verbose=False)

            encoder_filename = os.path.join(tmpdir, 'encoder-' + fn)
            assert files[0] == encoder_filename
            assert os.path.exists(encoder_filename)
            onnx_model = onnx.load(encoder_filename)
            onnx.checker.check_model(onnx_model, full_check=True)  # throws when failed
            assert len(onnx_model.graph.input) == 2
            assert len(onnx_model.graph.output) == 2
            assert onnx_model.graph.input[0].name == 'audio_signal'
            assert onnx_model.graph.input[1].name == 'length'
            assert onnx_model.graph.output[0].name == 'outputs'
            assert onnx_model.graph.output[1].name == 'encoded_lengths'

            decoder_joint_filename = os.path.join(tmpdir, 'decoder_joint-' + fn)
            assert files[1] == decoder_joint_filename
            assert os.path.exists(decoder_joint_filename)
            onnx_model = onnx.load(decoder_joint_filename)
            onnx.checker.check_model(onnx_model, full_check=True)  # throws when failed

            input_examples = model.decoder.input_example()
            assert type(input_examples[-1]) == tuple
            num_states = len(input_examples[-1])
            state_name = list(model.decoder.output_types.keys())[-1]

            # enc_logits + (all decoder inputs - state tuple) + flattened state list
            assert len(onnx_model.graph.input) == (1 + (len(input_examples) - 1) + num_states)
            assert onnx_model.graph.input[0].name == 'encoder_outputs'
            assert onnx_model.graph.input[1].name == 'targets'
            assert onnx_model.graph.input[2].name == 'target_length'

            if num_states > 0:
                for idx, ip in enumerate(onnx_model.graph.input[3:]):
                    assert ip.name == "input_" + state_name + '_' + str(idx + 1)

            assert len(onnx_model.graph.output) == (len(input_examples) - 1) + num_states
            assert onnx_model.graph.output[0].name == 'outputs'
            assert onnx_model.graph.output[1].name == 'prednet_lengths'

            if num_states > 0:
                for idx, op in enumerate(onnx_model.graph.output[2:]):
                    assert op.name == "output_" + state_name + '_' + str(idx + 1)

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.gpu
    def test_EncDecCTCModel_adapted_export_to_onnx(self, onnx):
        model_config = DictConfig(
            {
                'preprocessor': DictConfig(self.preprocessor),
                'encoder': DictConfig(self.encoder_dict),
                'decoder': DictConfig(self.decoder_dict),
            }
        )

        # support adapter in encoder
        model_config.encoder.cls = model_config.encoder.cls + 'Adapter'  # ConvASREncoderAdapter

        # load model
        model = EncDecCTCModel(cfg=model_config)

        # add adapter
        adapter_cfg = OmegaConf.structured(
            LinearAdapterConfig(in_features=model_config.encoder.params.jasper[0].filters, dim=32)
        )
        model.add_adapter('temp', cfg=adapter_cfg)

        model = model.cuda()

        with tempfile.TemporaryDirectory() as tmpdir:
            filename = os.path.join(tmpdir, 'qn.onnx')
            model.export(
                output=filename,
                check_trace=True,
            )
            onnx_model = onnx.load(filename)
            onnx.checker.check_model(onnx_model, full_check=True)  # throws when failed
            assert onnx_model.graph.input[0].name == 'audio_signal'
            assert onnx_model.graph.output[0].name == 'logprobs'

    def setup_method(self):
        self.preprocessor = {
            'cls': 'nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor',
            'params': dict({}),
        }

        self.encoder_dict = {
            'cls': 'nemo.collections.asr.modules.ConvASREncoder',
            'params': {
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
            },
        }

        self.decoder_dict = {
            'cls': 'nemo.collections.asr.modules.ConvASRDecoder',
            'params': {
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
            },
        }


@pytest.fixture()
def speech_classification_model():
    preprocessor = {'cls': 'nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor', 'params': dict({})}
    encoder = {
        'cls': 'nemo.collections.asr.modules.ConvASREncoder',
        'params': {
            'feat_in': 64,
            'activation': 'relu',
            'conv_mask': True,
            'jasper': [
                {
                    'filters': 32,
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
        },
    }

    decoder = {
        'cls': 'nemo.collections.asr.modules.ConvASRDecoderClassification',
        'params': {
            'feat_in': 32,
            'num_classes': 30,
        },
    }

    modelConfig = DictConfig(
        {
            'preprocessor': DictConfig(preprocessor),
            'encoder': DictConfig(encoder),
            'decoder': DictConfig(decoder),
            'labels': ListConfig(["dummy_cls_{}".format(i + 1) for i in range(30)]),
        }
    )
    model = EncDecClassificationModel(cfg=modelConfig)
    return model


@pytest.fixture()
def speaker_label_model():
    preprocessor = {
        '_target_': 'nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor',
    }
    encoder = {
        '_target_': 'nemo.collections.asr.modules.ConvASREncoder',
        'feat_in': 64,
        'activation': 'relu',
        'conv_mask': True,
        'jasper': [
            {
                'filters': 512,
                'repeat': 1,
                'kernel': [1],
                'stride': [1],
                'dilation': [1],
                'dropout': 0.0,
                'residual': False,
                'separable': False,
            }
        ],
    }

    decoder = {
        '_target_': 'nemo.collections.asr.modules.SpeakerDecoder',
        'feat_in': 512,
        'num_classes': 2,
        'pool_mode': 'attention',
        'emb_sizes': [1024],
    }

    modelConfig = DictConfig(
        {'preprocessor': DictConfig(preprocessor), 'encoder': DictConfig(encoder), 'decoder': DictConfig(decoder)}
    )
    speaker_model = EncDecSpeakerLabelModel(cfg=modelConfig)
    return speaker_model


@pytest.fixture()
def citrinet_model():
    preprocessor = {'cls': 'nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor', 'params': dict({})}
    encoder = {
        'cls': 'nemo.collections.asr.modules.ConvASREncoder',
        'params': {
            'feat_in': 80,
            'activation': 'relu',
            'conv_mask': True,
            'jasper': [
                {
                    'filters': 512,
                    'repeat': 1,
                    'kernel': [5],
                    'stride': [1],
                    'dilation': [1],
                    'dropout': 0.0,
                    'residual': False,
                    'separable': True,
                    'se': True,
                    'se_context_size': -1,
                },
                {
                    'filters': 512,
                    'repeat': 5,
                    'kernel': [11],
                    'stride': [2],
                    'dilation': [1],
                    'dropout': 0.1,
                    'residual': True,
                    'separable': True,
                    'se': True,
                    'se_context_size': -1,
                    'stride_last': True,
                    'residual_mode': 'stride_add',
                },
                {
                    'filters': 512,
                    'repeat': 5,
                    'kernel': [13],
                    'stride': [1],
                    'dilation': [1],
                    'dropout': 0.1,
                    'residual': True,
                    'separable': True,
                    'se': True,
                    'se_context_size': -1,
                },
                {
                    'filters': 640,
                    'repeat': 1,
                    'kernel': [41],
                    'stride': [1],
                    'dilation': [1],
                    'dropout': 0.0,
                    'residual': True,
                    'separable': True,
                    'se': True,
                    'se_context_size': -1,
                },
            ],
        },
    }

    decoder = {
        'cls': 'nemo.collections.asr.modules.ConvASRDecoder',
        'params': {'feat_in': 640, 'num_classes': 1024, 'vocabulary': list(chr(i % 28) for i in range(0, 1024))},
    }

    modelConfig = DictConfig(
        {'preprocessor': DictConfig(preprocessor), 'encoder': DictConfig(encoder), 'decoder': DictConfig(decoder)}
    )
    citri_model = EncDecCTCModel(cfg=modelConfig)
    return citri_model


@pytest.fixture()
def citrinet_rnnt_model():
    labels = list(chr(i % 28) for i in range(0, 1024))
    model_defaults = {'enc_hidden': 640, 'pred_hidden': 256, 'joint_hidden': 320}

    preprocessor = {'cls': 'nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor', 'params': dict({})}
    encoder = {
        '_target_': 'nemo.collections.asr.modules.ConvASREncoder',
        'feat_in': 80,
        'activation': 'relu',
        'conv_mask': True,
        'jasper': [
            {
                'filters': 512,
                'repeat': 1,
                'kernel': [5],
                'stride': [1],
                'dilation': [1],
                'dropout': 0.0,
                'residual': False,
                'separable': True,
                'se': True,
                'se_context_size': -1,
            },
            {
                'filters': 512,
                'repeat': 5,
                'kernel': [11],
                'stride': [2],
                'dilation': [1],
                'dropout': 0.1,
                'residual': True,
                'separable': True,
                'se': True,
                'se_context_size': -1,
                'stride_last': True,
                'residual_mode': 'stride_add',
            },
            {
                'filters': 512,
                'repeat': 5,
                'kernel': [13],
                'stride': [1],
                'dilation': [1],
                'dropout': 0.1,
                'residual': True,
                'separable': True,
                'se': True,
                'se_context_size': -1,
            },
            {
                'filters': 640,
                'repeat': 1,
                'kernel': [41],
                'stride': [1],
                'dilation': [1],
                'dropout': 0.0,
                'residual': True,
                'separable': True,
                'se': True,
                'se_context_size': -1,
            },
        ],
    }

    decoder = {
        '_target_': 'nemo.collections.asr.modules.RNNTDecoder',
        'prednet': {'pred_hidden': 256, 'pred_rnn_layers': 1, 'dropout': 0.0},
    }

    joint = {
        '_target_': 'nemo.collections.asr.modules.RNNTJoint',
        'fuse_loss_wer': False,
        'jointnet': {'joint_hidden': 320, 'activation': 'relu', 'dropout': 0.0},
    }

    decoding = {'strategy': 'greedy_batch', 'greedy': {'max_symbols': 5}}

    modelConfig = DictConfig(
        {
            'preprocessor': DictConfig(preprocessor),
            'labels': labels,
            'model_defaults': DictConfig(model_defaults),
            'encoder': DictConfig(encoder),
            'decoder': DictConfig(decoder),
            'joint': DictConfig(joint),
            'decoding': DictConfig(decoding),
        }
    )
    citri_model = EncDecRNNTModel(cfg=modelConfig)
    return citri_model


@pytest.fixture()
def conformer_model():
    preprocessor = {'cls': 'nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor', 'params': dict({})}
    encoder = {
        'cls': 'nemo.collections.asr.modules.ConformerEncoder',
        'params': {
            'feat_in': 80,
            'feat_out': -1,
            'n_layers': 2,
            'd_model': 256,
            'subsampling': 'striding',
            'subsampling_factor': 4,
            'subsampling_conv_channels': 512,
            'reduction': None,
            'reduction_position': None,
            'reduction_factor': 1,
            'ff_expansion_factor': 4,
            'self_attention_model': 'rel_pos',
            'n_heads': 8,
            'att_context_size': [-1, -1],
            'xscaling': True,
            'untie_biases': True,
            'pos_emb_max_len': 500,
            'conv_kernel_size': 31,
            'dropout': 0.1,
            'dropout_pre_encoder': 0.1,
            'dropout_emb': 0.0,
            'dropout_att': 0.1,
        },
    }

    decoder = {
        'cls': 'nemo.collections.asr.modules.ConvASRDecoder',
        'params': {'feat_in': 256, 'num_classes': 1024, 'vocabulary': list(chr(i % 28) for i in range(0, 1024))},
    }

    modelConfig = DictConfig(
        {'preprocessor': DictConfig(preprocessor), 'encoder': DictConfig(encoder), 'decoder': DictConfig(decoder)}
    )
    conformer_model = EncDecCTCModel(cfg=modelConfig)
    return conformer_model


def _small_transformer_decoder():
    return TransformerDecoderNM(
        vocab_size=8, hidden_size=16, num_layers=1, inner_size=24, num_attention_heads=2, max_sequence_length=32
    ).eval()


class TestTransformerDecoderExportInputs:
    """Export example inputs of TransformerDecoderNM stay within the vocabulary and the positional table."""

    @pytest.mark.unit
    def test_input_example_is_bounded(self):
        decoder = _small_transformer_decoder()
        input_ids, decoder_mask, encoder_states, encoder_mask, decoder_mems = decoder.input_example(
            max_batch=2, max_dim=64
        )
        assert input_ids.shape == (2, 32) and int(input_ids.max()) < 8
        assert encoder_states.shape == (2, 32, 16) and decoder_mems.shape == (2, decoder.num_states, 31, 16)
        # the example runs through the module, as the exporter does before tracing
        decoder._prepare_for_export()
        with torch.no_grad():
            decoder(
                input_ids=input_ids,
                decoder_mask=decoder_mask,
                encoder_embeddings=encoder_states,
                encoder_mask=encoder_mask,
                decoder_mems=decoder_mems,
            )

    @pytest.mark.unit
    def test_tensor_start_position(self):
        decoder = _small_transformer_decoder()
        input_ids = torch.tensor([[3, 4]])
        with torch.no_grad():
            from_int = decoder.embedding(input_ids, start_pos=5)
            from_tensor = decoder.embedding(input_ids, start_pos=torch.tensor(5))
        torch.testing.assert_close(from_int, from_tensor)

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.gpu
    def test_tensor_start_position_on_cuda(self):
        # under tracing the start position derived from the input shape is a CPU tensor while the ids are on the GPU
        decoder = _small_transformer_decoder().cuda()
        input_ids = torch.tensor([[3, 4]], device='cuda')
        with torch.no_grad():
            from_int = decoder.embedding(input_ids, start_pos=5)
            from_tensor = decoder.embedding(input_ids, start_pos=torch.tensor(5))
        torch.testing.assert_close(from_int, from_tensor)

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.gpu
    def test_export_with_decoder_mems_on_cuda(self, onnx):
        decoder = _small_transformer_decoder().cuda()
        with tempfile.TemporaryDirectory() as tmpdir:
            filename = os.path.join(tmpdir, 'decoder.onnx')
            decoder.export(output=filename, check_trace=True)
            onnx_model = onnx.load(filename)
            onnx.checker.check_model(onnx_model, full_check=True)  # throws when failed
            assert [node.name for node in onnx_model.graph.input] == [
                'input_ids',
                'decoder_mask',
                'encoder_embeddings',
                'encoder_mask',
                'decoder_mems',
            ]


def _compact_streaming_conformer_rnnt_cfg():
    return DictConfig(
        {
            'preprocessor': {
                '_target_': 'nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor',
                'features': 8,
            },
            'labels': ['a', 'b', 'c', 'd'],
            'model_defaults': {'enc_hidden': 8, 'pred_hidden': 8, 'joint_hidden': 8},
            'encoder': {
                '_target_': 'nemo.collections.asr.modules.ConformerEncoder',
                'feat_in': 8,
                'n_layers': 1,
                'd_model': 8,
                'n_heads': 2,
                'feat_out': -1,
                'ff_expansion_factor': 1,
                'subsampling': 'stacking',
                'subsampling_factor': 4,
                'att_context_size': [4, 1],
                'att_context_style': 'chunked_limited',
                'conv_kernel_size': 3,
                'conv_context_size': 'causal',
                'pos_emb_max_len': 64,
                'xscaling': False,
                'untie_biases': False,
                'use_bias': False,
            },
            'decoder': {
                '_target_': 'nemo.collections.asr.modules.RNNTDecoder',
                'prednet': {'pred_hidden': 8, 'pred_rnn_layers': 1, 'dropout': 0.0},
            },
            'joint': {
                '_target_': 'nemo.collections.asr.modules.RNNTJoint',
                'fuse_loss_wer': False,
                'jointnet': {'joint_hidden': 8, 'activation': 'relu', 'dropout': 0.0},
            },
            'decoding': {'strategy': 'greedy_batch', 'greedy': {'max_symbols': 2}},
        }
    )
