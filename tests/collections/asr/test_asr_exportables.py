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
import pytest
import torch

from nemo.collections.asr.models import EncDecCTCModel, EncDecRNNTModel
from nemo.collections.asr.modules.conformer_encoder import ConformerEncoder
from nemo.collections.asr.modules.transformer.transformer import TransformerDecoderNM


@pytest.mark.unit
@pytest.mark.parametrize("model_cls", [EncDecCTCModel, EncDecRNNTModel])
@pytest.mark.parametrize("method", ["export", "to_torchscript", "to_onnx"])
def test_model_export_rejected_before_model_setup(model_cls, method):
    model = model_cls.__new__(model_cls)
    with pytest.raises(NotImplementedError, match="TorchScript.*ONNX export"):
        getattr(model, method)()


@pytest.mark.unit
def test_export_does_not_prepare_encoder(tmp_path):
    encoder = ConformerEncoder(feat_in=4, n_layers=1, d_model=8, n_heads=2, subsampling=None).eval()
    path = tmp_path / "encoder.onnx"
    with pytest.raises(NotImplementedError, match="ONNX export is no longer supported"):
        encoder.export(output=str(path), onnx_opset_version=17, export_modules_as_functions=True)
    assert not path.exists()
    assert not encoder.training
    assert "bypass_pre_encode" in encoder.input_types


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
