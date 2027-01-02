# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

"""Transformer decoder modules: configurable blocks (embedding, norm, self- and cross-attention, feed-forward),
and the key-value cache for incremental decoding."""

import functools
import math

import pytest
import torch
from functorch.compile import aot_function, nop
from omegaconf import DictConfig

from nemo.collections.asr.modules.transformer.transformer import TransformerDecoderNM
from nemo.collections.asr.modules.transformer.transformer_decoders import TransformerDecoderKeyValueCache
from nemo.collections.asr.modules.transformer.transformer_encoders import TransformerEncoder
from nemo.collections.asr.modules.transformer.transformer_modules import (
    FixedPositionalEncoding,
    GatedPositionWiseFF,
    MultiHeadAttention,
    PositionWiseFF,
    RMSNorm,
    TransformerEmbedding,
)
from nemo.collections.asr.modules.transformer.transformer_utils import get_nemo_transformer
from nemo.collections.asr.parts.packed_sequence import pack_encoder_output
from nemo.collections.asr.parts.submodules.broadcast_dropout import BroadcastDropout
from nemo.collections.asr.parts.submodules.multi_head_attention import RotaryPositionalEncoding
from nemo.collections.asr.parts.submodules.packed_attention import PackedAttentionContext
from nemo.collections.common.parts.transformer_utils import transformer_weights_init
from nemo.core.classes import ModelPT
from nemo.core.optim.muon import Muon

_FUSED_BLOCKS = dict(
    self_attn=functools.partial(MultiHeadAttention, use_bias=False, rotary_base=10000.0, fused_qkv=True),
    cross_attn=functools.partial(MultiHeadAttention, fused_kv=True),
)


def _composed_decoder(**overrides):
    options = dict(
        vocab_size=11,
        hidden_size=16,
        num_layers=2,
        inner_size=24,
        num_attention_heads=2,
        max_sequence_length=32,
        num_token_types=0,
        pre_ln=True,
        embedding=functools.partial(
            TransformerEmbedding,
            scale_embeddings=True,
            positional_encoding_layout="tensor2tensor",
            use_layer_norm=False,
        ),
        norm=functools.partial(RMSNorm, eps=1e-6),
        self_attn=functools.partial(MultiHeadAttention, use_bias=False, rotary_base=10000.0),
        feed_forward=functools.partial(GatedPositionWiseFF, hidden_act="swish"),
    )
    options.update(overrides)
    return TransformerDecoderNM(**options).eval()


class TestRotaryDecoderBuffers:
    @pytest.mark.unit
    def test_buffers_have_one_shape_whatever_the_target_lengths(self):
        """Two ranks of a distributed training see different target lengths; their buffers must still match.

        DDP broadcasts the buffers of every module before the forward; a buffer whose size depends on the batch
        a rank has seen hangs the broadcast under NCCL and overwrites a rank's table under gloo.
        The rotary tables are plain tensors of one size, built for the module's maximum length.
        """
        torch.manual_seed(0)
        ranks = [_composed_decoder(), _composed_decoder()]
        encoder_states, encoder_mask = torch.randn(1, 6, 16), torch.ones(1, 6)
        for decoder, length in zip(ranks, (5, 29)):
            input_ids = torch.randint(0, 8, (1, length))
            with torch.no_grad():
                decoder.decoder(decoder.embedding(input_ids), torch.ones_like(input_ids), encoder_states, encoder_mask)
        shapes = [[(name, tuple(buffer.shape)) for name, buffer in decoder.named_buffers()] for decoder in ranks]
        assert shapes[0] == shapes[1]
        assert not any(name.endswith(('.cos', '.sin')) for name, _ in shapes[0])
        tables = [
            [tuple(module.cos.shape) for module in decoder.modules() if isinstance(module, RotaryPositionalEncoding)]
            for decoder in ranks
        ]
        # the two self-attention blocks, at the module's default max_len and the per-head rotary width
        assert tables[0] == tables[1] == [(5000, 8), (5000, 8)]


class TestTransformerDecoderBlockComposition:
    @pytest.mark.unit
    def test_blocks_from_partials(self):
        decoder = _composed_decoder()
        block = decoder.decoder.layers[0]
        assert isinstance(block.layer_norm_1, RMSNorm) and block.layer_norm_1.eps == 1e-6
        assert isinstance(decoder.decoder.final_layer_norm, RMSNorm)
        assert block.first_sub_layer.query_net.bias is None and block.first_sub_layer.rotary_pos_enc is not None
        # the cross-attention keeps the default block
        assert block.second_sub_layer.key_net.bias is not None and block.second_sub_layer.rotary_pos_enc is None
        assert block.third_sub_layer.dense_in.weight.shape == (48, 16) and block.third_sub_layer.dense_in.bias is None
        assert decoder.embedding.layer_norm is None and decoder.embedding.embedding_scale == math.sqrt(16)
        assert decoder.embedding.token_embedding.num_embeddings == 11

    @pytest.mark.unit
    @pytest.mark.parametrize("rotary", [True, False])
    def test_incremental_decoding_matches_full_pass(self, rotary):
        torch.manual_seed(0)
        overrides = {} if rotary else dict(self_attn=functools.partial(MultiHeadAttention, use_bias=False))
        decoder = _composed_decoder(**overrides)
        for parameter in decoder.parameters():
            parameter.data.normal_(0, 0.3)
        input_ids = torch.tensor([[10, 1, 5, 7, 2], [10, 3, 4, 0, 0]])
        encoder_states = torch.randn(2, 9, 16)
        encoder_mask = torch.ones(2, 9)
        with torch.no_grad():
            full, _ = decoder.decoder(
                decoder.embedding(input_ids), torch.ones_like(input_ids), encoder_states, encoder_mask
            )
            mems = None
            for step in range(input_ids.shape[1]):
                embedded = decoder.embedding(input_ids[:, step : step + 1], start_pos=step)
                mems, _ = decoder.decoder(
                    embedded, torch.ones(2, 1), encoder_states, encoder_mask, mems, return_mems=True
                )
        torch.testing.assert_close(mems[-1], full, atol=1e-5, rtol=1e-5)

    @pytest.mark.unit
    @pytest.mark.parametrize("pre_ln", [True, False])
    @pytest.mark.parametrize("autocast_dtype", [None, torch.bfloat16])
    @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
    def test_fused_projections_match_separate_ones_with_the_same_weights(self, pre_ln, autocast_dtype, device):
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        torch.manual_seed(0)
        separate = _composed_decoder(pre_ln=pre_ln).to(device)
        for parameter in separate.parameters():
            parameter.data.normal_(0, 0.3)
        fused = _composed_decoder(pre_ln=pre_ln, **_FUSED_BLOCKS).to(device)
        fused.load_state_dict(separate.state_dict())
        input_ids = torch.tensor([[10, 1, 5, 7, 2], [10, 3, 4, 0, 0]], device=device)
        decoder_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], device=device)
        encoder_states = torch.randn(2, 9, 16, device=device)
        encoder_mask = (torch.arange(9, device=device) < torch.tensor([[9], [6]], device=device)).long()

        def run(decoder):
            # train mode without dropout, as a training step runs it
            decoder.train()
            with torch.autocast(device, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                states = decoder(
                    input_ids=input_ids,
                    decoder_mask=decoder_mask,
                    encoder_embeddings=encoder_states,
                    encoder_mask=encoder_mask,
                )
            states.float().square().sum().backward()
            return states, {name: parameter.grad for name, parameter in decoder.named_parameters()}

        states, grads = run(fused)
        expected_states, separate_grads = run(separate)
        torch.testing.assert_close(states, expected_states)
        # the gradient of a fused matrix is the gradients of its parts, stacked in the order query, key, value
        assert len(grads) < len(separate_grads)
        for name, grad in grads.items():
            if ".qkv_net." in name:
                parts = [name.replace("qkv_net", part) for part in ("query_net", "key_net", "value_net")]
            elif ".kv_net." in name:
                parts = [name.replace("kv_net", part) for part in ("key_net", "value_net")]
            else:
                parts = [name]
            expected = torch.cat([separate_grads[part] for part in parts])
            torch.testing.assert_close(grad, expected, msg=lambda text: f"{name}: {text}")

    @pytest.mark.unit
    @pytest.mark.parametrize("source", [dict(), dict(fused_qkv=True), dict(fused_kv=True)])
    @pytest.mark.parametrize("target", [dict(), dict(fused_qkv=True), dict(fused_kv=True)])
    @pytest.mark.parametrize("use_bias", [True, False])
    def test_projection_layouts_load_each_other_and_agree(self, source, target, use_bias):
        torch.manual_seed(0)
        reference = MultiHeadAttention(16, 2, use_bias=use_bias, **source)
        attention = MultiHeadAttention(16, 2, use_bias=use_bias, **target)
        result = attention.load_state_dict(reference.state_dict(), strict=False)
        assert not result.missing_keys and not result.unexpected_keys
        # three different tensors: each takes its own rows of a fused matrix
        queries, keys, values = torch.randn(3, 5, 16), torch.randn(3, 7, 16), torch.randn(3, 7, 16)
        mask = torch.zeros(3, 1, 5, 7)
        mask[1, :, :, 4:] = -10000.0
        output, _ = attention(queries, keys, values, mask)
        expected, _ = reference(queries, keys, values, mask)
        torch.testing.assert_close(output, expected)

    @pytest.mark.unit
    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize(
        "target, source, extra",
        [
            (dict(), dict(), "qkv_net"),
            (dict(), dict(), "kv_net"),
            (dict(fused_qkv=True), dict(), "kv_net"),
            (dict(fused_kv=True), dict(), "qkv_net"),
            (dict(fused_qkv=True), dict(), "qkv_net"),
            (dict(fused_kv=True), dict(), "kv_net"),
            (dict(), dict(fused_kv=True), "qkv_net"),
            (dict(fused_qkv=True), dict(fused_kv=True), "qkv_net"),
            (dict(fused_kv=True), dict(fused_kv=True), "qkv_net"),
        ],
    )
    def test_projection_layouts_in_one_state_dict_are_refused(self, target, source, extra, strict):
        # the entries of one layout plus a fused entry for the same rows: no layout takes precedence over the other
        state = MultiHeadAttention(16, 2, **source).state_dict()
        fused = MultiHeadAttention(16, 2, fused_qkv=extra == "qkv_net", fused_kv=extra == "kv_net").state_dict()
        state.update({name: torch.full_like(value, 7.0) for name, value in fused.items() if name.startswith(extra)})
        attention = MultiHeadAttention(16, 2, **target)
        with pytest.raises(RuntimeError, match="hold the same projections"):
            attention.load_state_dict(state, strict=strict)

    @pytest.mark.unit
    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("leaf", ["weight", "bias"])
    @pytest.mark.parametrize(
        "source, target, rows",
        [
            # the wrong row counts of the parts add up to the row count of the fused projection
            (dict(), dict(fused_qkv=True), dict(query_net=12, key_net=20)),
            (dict(), dict(fused_kv=True), dict(key_net=12, value_net=20)),
            (dict(fused_kv=True), dict(fused_qkv=True), dict(kv_net=40, query_net=8)),
            (dict(fused_qkv=True), dict(), dict(qkv_net=45)),
            (dict(fused_qkv=True), dict(fused_kv=True), dict(qkv_net=51)),
        ],
    )
    def test_projection_layouts_check_the_shapes_they_convert(self, source, target, rows, leaf, strict):
        state = MultiHeadAttention(16, 2, **source).state_dict()
        for name, count in rows.items():
            state[f"{name}.{leaf}"] = torch.zeros(count, 16) if leaf == "weight" else torch.zeros(count)
        attention = MultiHeadAttention(16, 2, **target)
        with pytest.raises(RuntimeError, match=f"{next(iter(rows))} has shape"):
            attention.load_state_dict(state, strict=strict)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "target, exclude, restored, untouched",
        [
            (dict(), "key_net", ["query_net", "value_net"], ["key_net"]),
            (dict(fused_qkv=True), "key_net", None, None),
            (dict(fused_kv=True), "value_net", None, None),
            # the query is not part of the fused key-value projection
            (dict(fused_kv=True), "query_net", ["kv_net"], ["query_net"]),
            (dict(fused_qkv=True), "_net", [], ["qkv_net"]),
        ],
    )
    def test_fused_projections_are_not_restored_in_part(self, target, exclude, restored, untouched):
        """The include and exclude filters of ``init_from_ptl_ckpt``, which load non-strictly."""
        torch.manual_seed(0)
        model = torch.nn.Module()
        model.attention = MultiHeadAttention(16, 2, **target)
        reference = MultiHeadAttention(16, 2, **target)
        checkpoint = {f"attention.{name}": value for name, value in MultiHeadAttention(16, 2).state_dict().items()}
        reference.load_state_dict({name.removeprefix("attention."): value for name, value in checkpoint.items()})
        before = {name: value.clone() for name, value in model.attention.state_dict().items()}

        def restore():
            # the filter is a method of ModelPT that needs nothing of a model but its state dict
            ModelPT.load_part_of_state_dict(model, checkpoint, include=["attention"], exclude=[exclude])

        if restored is None:
            with pytest.raises(RuntimeError, match="cannot be restored in part"):
                restore()
            return
        restore()
        after, expected = model.attention.state_dict(), reference.state_dict()
        for name in [*restored, "out_projection"]:
            torch.testing.assert_close(after[f"{name}.weight"], expected[f"{name}.weight"], msg=name)
        for name in untouched:
            torch.testing.assert_close(after[f"{name}.weight"], before[f"{name}.weight"], msg=name)

    @pytest.mark.unit
    def test_fused_projections_are_single_matrices_for_muon(self):
        block = _composed_decoder(**_FUSED_BLOCKS).decoder.layers[0]
        assert {name: tuple(p.shape) for name, p in block.first_sub_layer.named_parameters()} == {
            "qkv_net.weight": (48, 16),
            "out_projection.weight": (16, 16),
        }
        assert {name: tuple(p.shape) for name, p in block.second_sub_layer.named_parameters()} == {
            "query_net.weight": (16, 16),
            "query_net.bias": (16,),
            "kv_net.weight": (32, 16),
            "kv_net.bias": (32,),
            "out_projection.weight": (16, 16),
            "out_projection.bias": (16,),
        }
        for fused in (block.first_sub_layer.qkv_net, block.second_sub_layer.kv_net):
            assert Muon.selects_muon(fused.weight, use_muon=None, adam_dim_threshold=8192)
        # an initializer that depends on the shape sees the fused one
        block.apply(transformer_weights_init)
        assert block.first_sub_layer.qkv_net.weight.abs().max() <= math.sqrt(6 / (48 + 16))
        assert block.first_sub_layer.qkv_net.weight.abs().max() > 0.8 * math.sqrt(6 / (48 + 16))

    @pytest.mark.unit
    @pytest.mark.parametrize("pre_ln", [True, False])
    def test_fused_projections_incremental_decoding_matches_full_pass(self, pre_ln):
        torch.manual_seed(0)
        decoder = _composed_decoder(pre_ln=pre_ln, **_FUSED_BLOCKS)
        for parameter in decoder.parameters():
            parameter.data.normal_(0, 0.3)
        input_ids = torch.tensor([[10, 1, 5, 7, 2], [10, 3, 4, 0, 0]])
        encoder_states = torch.randn(2, 9, 16)
        encoder_mask = torch.ones(2, 9)
        with torch.no_grad():
            full, _ = decoder.decoder(
                decoder.embedding(input_ids), torch.ones_like(input_ids), encoder_states, encoder_mask
            )
            mems = None
            for step in range(input_ids.shape[1]):
                embedded = decoder.embedding(input_ids[:, step : step + 1], start_pos=step)
                mems, _ = decoder.decoder(
                    embedded, torch.ones(2, 1), encoder_states, encoder_mask, mems, return_mems=True
                )
        torch.testing.assert_close(mems[-1], full, atol=1e-5, rtol=1e-5)

    @pytest.mark.unit
    def test_fused_projections_checkpoints(self, tmp_path):
        torch.manual_seed(0)
        separate = _composed_decoder()
        # the default layout keeps its names and their order
        assert [name for name in separate.state_dict() if "layers.0.first_sub_layer" in name] == [
            f"_decoder.layers.0.first_sub_layer.{name}.weight"
            for name in ("query_net", "key_net", "value_net", "out_projection")
        ]
        inputs = dict(
            input_ids=torch.tensor([[10, 1, 5, 7, 2], [10, 3, 4, 0, 0]]),
            decoder_mask=torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]),
            encoder_embeddings=torch.randn(2, 9, 16),
            encoder_mask=torch.ones(2, 9, dtype=torch.long),
        )
        with torch.no_grad():
            expected = separate(**inputs)

        # a checkpoint with separate projections restores a fused decoder, strictly
        torch.save(separate.state_dict(), tmp_path / "separate.pt")
        fused = _composed_decoder(**_FUSED_BLOCKS)
        fused.load_state_dict(torch.load(tmp_path / "separate.pt"))
        with torch.no_grad():
            torch.testing.assert_close(fused(**inputs), expected)

        # and the fused checkpoint restores both layouts
        torch.save(fused.state_dict(), tmp_path / "fused.pt")
        assert "_decoder.layers.0.first_sub_layer.qkv_net.weight" in torch.load(tmp_path / "fused.pt")
        for options in (dict(), _FUSED_BLOCKS):
            restored = _composed_decoder(**options)
            restored.load_state_dict(torch.load(tmp_path / "fused.pt"))
            with torch.no_grad():
                torch.testing.assert_close(restored(**inputs), expected)

    @pytest.mark.unit
    def test_fused_projections_exclude_each_other(self):
        with pytest.raises(ValueError, match="fused_kv=True cannot be set"):
            MultiHeadAttention(16, 2, fused_qkv=True, fused_kv=True)

    @pytest.mark.unit
    def test_fused_projections_are_keyword_only(self):
        # the eighth positional argument is dropout_broadcast
        attention = MultiHeadAttention(16, 2, 0.0, 0.5, False, True, None, True)
        assert isinstance(attention.layer_dropout, BroadcastDropout)
        assert attention.qkv_net is None and attention.kv_net is None and attention.query_net is not None
        with pytest.raises(TypeError, match="positional"):
            MultiHeadAttention(16, 2, 0.0, 0.5, False, True, None, True, True)

    @pytest.mark.unit
    def test_blocks_from_hydra_sections(self):
        config = DictConfig(
            {
                "vocab_size": 11,
                "hidden_size": 16,
                "num_layers": 1,
                "inner_size": 24,
                "num_attention_heads": 2,
                "max_sequence_length": 32,
                "num_token_types": 0,
                "pre_ln": True,
                "norm": {
                    "_target_": "nemo.collections.asr.modules.transformer.transformer_modules.RMSNorm",
                    "_partial_": True,
                    "eps": 1e-6,
                },
                "self_attn": {
                    "_target_": "nemo.collections.asr.modules.transformer.transformer_modules.MultiHeadAttention",
                    "_partial_": True,
                    "use_bias": False,
                    "rotary_base": 10000.0,
                },
                "feed_forward": {
                    "_target_": "nemo.collections.asr.modules.transformer.transformer_modules.GatedPositionWiseFF",
                    "_partial_": True,
                    "hidden_act": "swish",
                },
            }
        )
        decoder = get_nemo_transformer(config_dict=config, encoder=False)
        block = decoder.decoder.layers[0]
        assert isinstance(block.layer_norm_1, RMSNorm) and block.layer_norm_1.eps == 1e-6
        assert block.first_sub_layer.query_net.bias is None and block.first_sub_layer.rotary_pos_enc is not None
        assert type(block.third_sub_layer) is GatedPositionWiseFF
        assert block.third_sub_layer.dense_in.weight.shape == (48, 16) and block.third_sub_layer.dense_in.bias is None
        assert isinstance(block.third_sub_layer.act_fn, torch.nn.SiLU)
        assert isinstance(decoder.embedding.layer_norm, torch.nn.LayerNorm)

    @pytest.mark.unit
    def test_fused_projections_from_hydra_sections(self):
        attention = "nemo.collections.asr.modules.transformer.transformer_modules.MultiHeadAttention"
        config = DictConfig(
            {
                "vocab_size": 11,
                "hidden_size": 16,
                "num_layers": 1,
                "inner_size": 24,
                "num_attention_heads": 2,
                "self_attn": {"_target_": attention, "_partial_": True, "fused_qkv": True},
                "cross_attn": {"_target_": attention, "_partial_": True, "fused_kv": True},
            }
        )
        block = get_nemo_transformer(config_dict=config, encoder=False).decoder.layers[0]
        assert block.first_sub_layer.qkv_net.weight.shape == (48, 16) and block.first_sub_layer.query_net is None
        assert block.second_sub_layer.kv_net.weight.shape == (32, 16) and block.second_sub_layer.key_net is None
        assert block.second_sub_layer.query_net.weight.shape == (16, 16)
        assert block.second_sub_layer.return_xatt_scores

    @pytest.mark.unit
    def test_rms_norm(self):
        torch.manual_seed(0)
        norm = RMSNorm(8, eps=1e-6)
        norm.weight.data.normal_()
        x = torch.randn(3, 8)
        torch.testing.assert_close(norm(x), torch.nn.functional.rms_norm(x, (8,), norm.weight, eps=1e-6))
        assert list(norm.state_dict()) == ["weight"]

    @pytest.mark.unit
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_rms_norm_half_precision(self, dtype):
        # the mean square must not overflow: 1000 squared is outside the float16 range
        norm = RMSNorm(8, eps=1e-6).to(dtype)
        large = torch.full((2, 8), 1000.0, dtype=dtype)
        torch.testing.assert_close(norm(large), torch.ones_like(large))
        # forward and backward against the float32 computation; mixed signs, a zero row, a non-unit weight
        torch.manual_seed(0)
        x32 = torch.randn(5, 8) * 300.0
        x32[2] = 0.0
        w32 = torch.randn(8)
        norm.weight.data = w32.to(dtype)
        x = x32.to(dtype).requires_grad_()
        out = norm(x)
        assert out.dtype == dtype
        out.sum().backward()
        reference = RMSNorm(8, eps=1e-6)
        reference.weight.data = w32.clone()
        x_ref = x32.clone().requires_grad_()
        expected = reference(x_ref)
        expected.sum().backward()
        torch.testing.assert_close(out.float(), expected, rtol=2e-2, atol=5e-2)
        torch.testing.assert_close(x.grad.float(), x_ref.grad, rtol=2e-2, atol=5e-2)
        torch.testing.assert_close(norm.weight.grad.float(), reference.weight.grad, rtol=2e-2, atol=5e-2)

    @pytest.mark.unit
    def test_export_covers_rotary_positions_beyond_the_example(self, tmp_path):
        # the exported graph holds the rotary table as a constant,
        # so it must cover every position the decoder supports, not only the example's key length
        decoder = _composed_decoder(max_sequence_length=8)
        for parameter in decoder.parameters():
            parameter.data.normal_(0, 0.3)

        def example(length):
            torch.manual_seed(length)
            input_ids = torch.randint(0, 11, (1, length))
            decoder_mask = torch.ones(1, length, dtype=torch.int64)
            encoder_states = torch.randn(1, 9, 16)
            encoder_mask = torch.ones(1, 9, dtype=torch.int64)
            decoder_mems = torch.randn(1, decoder.num_states, length - 1, 16)
            return input_ids, decoder_mask, encoder_states, encoder_mask, decoder_mems

        pytest.importorskip("onnxscript")
        try:
            import onnxruntime as ort
        except ImportError:
            ort = None
            ReferenceEvaluator = pytest.importorskip("onnx.reference").ReferenceEvaluator

        path = str(tmp_path / "decoder.onnx")
        decoder.export(path, input_example=example(4), check_trace=False)
        if ort is not None:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            exported = ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])
            exported_input_names = [inp.name for inp in exported.get_inputs()]
        else:
            exported = ReferenceEvaluator(path)
            exported_input_names = exported.input_names
        for length in (4, 5, 8):
            input_ids, decoder_mask, encoder_states, encoder_mask, decoder_mems = example(length)
            with torch.no_grad():
                # export switched the module to returning the states of every layer, as the graph does
                expected = decoder(
                    input_ids=input_ids,
                    decoder_mask=decoder_mask,
                    encoder_embeddings=encoder_states,
                    encoder_mask=encoder_mask,
                    decoder_mems=decoder_mems,
                )
            inputs = dict(
                zip(decoder.input_names, (input_ids, decoder_mask, encoder_states, encoder_mask, decoder_mems))
            )
            actual = exported.run(None, {name: inputs[name].numpy() for name in exported_input_names})
            assert len(actual) == 1
            torch.testing.assert_close(torch.from_numpy(actual[0]), expected, atol=2e-5, rtol=2e-5)

    @pytest.mark.unit
    def test_gated_feed_forward(self):
        torch.manual_seed(0)
        ff = GatedPositionWiseFF(16, 24)
        assert ff.dense_in.bias is None and ff.dense_in.weight.shape == (48, 16)
        x = torch.randn(3, 16)
        activated, gate = ff.dense_in(x).chunk(2, dim=-1)
        torch.testing.assert_close(ff(x), ff.dense_out(torch.nn.functional.silu(activated) * gate))
        # both activations are free: GEGLU-style first half with a gated second half, from registry names
        geglu = GatedPositionWiseFF(16, 24, hidden_act="gelu", gate_act="relu", use_bias=True)
        assert isinstance(geglu.act_fn, torch.nn.GELU) and isinstance(geglu.gate_act_fn, torch.nn.ReLU)
        assert geglu.dense_in.bias is not None
        # the plain network takes its activation from the registry as well
        assert isinstance(PositionWiseFF(16, 24, hidden_act="gelu").act_fn, torch.nn.GELU)
        with pytest.raises(ValueError, match="activation"):
            PositionWiseFF(16, 24, hidden_act="tanh")

    @pytest.mark.unit
    def test_gated_feed_forward_hidden_dropout(self):
        assert GatedPositionWiseFF(16, 24).hidden_dropout.p == 0.0
        # Dropping every gated activation leaves only the output projection's bias, so the dropout precedes it.
        ff = GatedPositionWiseFF(16, 24, use_bias=True, hidden_dropout=1.0).train()
        out = ff(torch.randn(3, 16))
        torch.testing.assert_close(out, ff.dense_out.bias.expand_as(out))
        assert [name for name, _ in ff.named_parameters()] == [
            "dense_in.weight",
            "dense_in.bias",
            "dense_out.weight",
            "dense_out.bias",
        ]

    @pytest.mark.unit
    def test_tensor2tensor_positional_table(self):
        table = FixedPositionalEncoding(8, max_sequence_length=4, layout="tensor2tensor", scale=1.0).pos_enc
        positions = torch.arange(4.0)[:, None]
        frequencies = torch.exp(-math.log(10000.0) / 3 * torch.arange(4.0))
        torch.testing.assert_close(table[:, :4], torch.sin(positions * frequencies))
        torch.testing.assert_close(table[:, 4:], torch.cos(positions * frequencies))
        default = FixedPositionalEncoding(8, max_sequence_length=4).pos_enc
        torch.testing.assert_close(default[1, 0], torch.sin(torch.tensor(1.0)) / math.sqrt(8))

    @pytest.mark.unit
    def test_defaults_unchanged(self):
        decoder = TransformerDecoderNM(
            vocab_size=8, hidden_size=16, num_layers=1, inner_size=24, num_attention_heads=2
        )
        block = decoder.decoder.layers[0]
        assert type(block.layer_norm_1) is torch.nn.LayerNorm and block.layer_norm_1.eps == 1e-5
        assert block.first_sub_layer.query_net.bias is not None and block.first_sub_layer.rotary_pos_enc is None
        assert type(block.third_sub_layer) is PositionWiseFF
        assert isinstance(block.third_sub_layer.act_fn, torch.nn.ReLU)
        assert block.third_sub_layer.dense_in.weight.shape == (24, 16)
        assert (
            isinstance(decoder.embedding.layer_norm, torch.nn.LayerNorm) and decoder.embedding.embedding_scale is None
        )
        assert decoder.decoder.final_layer_norm is None


HIDDEN, HEADS, VOCAB, FRAMES, BOS = 16, 2, 11, 9, 10
TOLERANCE = dict(atol=1e-5, rtol=1e-5)


def _cache_decoder(rotary=True, pre_ln=True, seed=0, **overrides):
    """A small random decoder: the composed form (rotary, RMSNorm, SwiGLU) or the default blocks."""
    torch.manual_seed(seed)
    blocks = {}
    if rotary:
        blocks["self_attn"] = functools.partial(MultiHeadAttention, use_bias=False, rotary_base=10000.0)
    if pre_ln:
        blocks.update(
            embedding=functools.partial(
                TransformerEmbedding,
                scale_embeddings=True,
                positional_encoding_layout="tensor2tensor",
                use_layer_norm=False,
            ),
            norm=functools.partial(RMSNorm, eps=1e-6),
            feed_forward=functools.partial(GatedPositionWiseFF, hidden_act="swish"),
        )
    blocks.update(overrides)
    decoder = TransformerDecoderNM(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        num_layers=2,
        inner_size=24,
        num_attention_heads=HEADS,
        max_sequence_length=32,
        num_token_types=0,
        pre_ln=pre_ln,
        **blocks,
    ).eval()
    for parameter in decoder.parameters():
        parameter.data.normal_(0, 0.3)
    return decoder


def _encoder(lengths, seed=1):
    torch.manual_seed(seed)
    states = torch.randn(len(lengths), FRAMES, HIDDEN)
    mask = (torch.arange(FRAMES)[None, :] < torch.tensor(lengths)[:, None]).float()
    return states, mask


def _full_pass(decoder, input_ids, decoder_mask, encoder_states, encoder_mask):
    return decoder.decoder(decoder.embedding(input_ids), decoder_mask, encoder_states, encoder_mask)


class TestTransformerDecoderKeyValueCache:
    """The key-value cache reproduces the full pass and the memory-list path of the decoder."""

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "rotary,pre_ln,blocks", [(True, True, {}), (False, True, {}), (False, False, {}), (True, True, _FUSED_BLOCKS)]
    )
    def test_steps_match_full_pass(self, rotary, pre_ln, blocks):
        decoder = _cache_decoder(rotary, pre_ln, **blocks)
        input_ids = torch.tensor([[BOS, 1, 5, 7, 2, 3], [BOS, 3, 4, 0, 0, 0]])  # pads after an ended hypothesis
        decoder_mask = (input_ids != 0).float()
        encoder_states, encoder_mask = _encoder([9, 6])
        with torch.no_grad():
            full, full_xatt = _full_pass(decoder, input_ids, decoder_mask, encoder_states, encoder_mask)
            cache = decoder.decoder.create_kv_cache(encoder_states, encoder_mask, capacity=8)
            outputs, xatts = [], []
            # a two-token prompt, then one token per step
            for start, end in [(0, 2), (2, 3), (3, 4), (4, 5), (5, 6)]:
                embedded = decoder.embedding(input_ids[:, start:end], start_pos=start)
                states, xatt = decoder.decoder(embedded, decoder_mask[:, start:end], kv_cache=cache)
                outputs.append(states)
                xatts.append(xatt)
        assert int(cache.length) == 6 and cache.capacity == 8 and cache.batch_size == 2
        torch.testing.assert_close(torch.cat(outputs, dim=1), full, **TOLERANCE)
        for layer in range(len(full_xatt)):
            torch.testing.assert_close(torch.cat([x[layer] for x in xatts], dim=2), full_xatt[layer], **TOLERANCE)

    @pytest.mark.unit
    def test_matches_memory_path(self):
        decoder = _cache_decoder()
        input_ids = torch.tensor([[BOS, 1, 5, 7, 2], [BOS, 3, 4, 6, 8]])
        encoder_states, encoder_mask = _encoder([9, 6])
        with torch.no_grad():
            cache = decoder.decoder.create_kv_cache(encoder_states, encoder_mask, capacity=5)
            mems = None
            for step in range(input_ids.shape[1]):
                embedded = decoder.embedding(input_ids[:, step : step + 1], start_pos=step)
                mask = torch.ones(2, 1)
                mems, mems_xatt = decoder.decoder(
                    embedded, mask, encoder_states, encoder_mask, mems, return_mems=True, return_mems_as_list=False
                )
                cached, cached_xatt = decoder.decoder(embedded, mask, kv_cache=cache, return_mems=True)
                assert len(cached) == mems.shape[0] == decoder.num_states
                torch.testing.assert_close(torch.stack(cached), mems[:, :, -1:], **TOLERANCE)
                for layer in range(len(mems_xatt)):
                    torch.testing.assert_close(cached_xatt[layer], mems_xatt[layer], **TOLERANCE)

    @pytest.mark.unit
    def test_hypotheses_repeat_reorder_and_select(self):
        decoder = _cache_decoder()
        encoder_states, encoder_mask = _encoder([9, 6])
        bos = torch.full((2, 1), BOS)
        first = torch.tensor([[1], [2], [3], [4], [5], [6]])
        backrefs = torch.tensor([1, 1, 0, 5, 3, 3])  # beam search back references within each source sequence
        second = torch.tensor([[7], [8], [9], [1], [2], [3]])
        with torch.no_grad():
            cache = decoder.decoder.create_kv_cache(encoder_states, encoder_mask, capacity=5)
            decoder.decoder(decoder.embedding(bos), None, kv_cache=cache)
            beams = cache.repeat_interleave(3)
            assert beams.batch_size == 6 and int(beams.length) == 1 and int(cache.length) == 1
            decoder.decoder(decoder.embedding(first, start_pos=1), None, kv_cache=beams)
            beams.reorder_hypotheses(backrefs)
            output, _ = decoder.decoder(decoder.embedding(second, start_pos=2), None, kv_cache=beams)
            prefixes = torch.cat([bos.repeat_interleave(3, dim=0), first[backrefs], second], dim=1)
            full, _ = _full_pass(
                decoder,
                prefixes,
                torch.ones(6, 3),
                encoder_states.repeat_interleave(3, dim=0),
                encoder_mask.repeat_interleave(3, dim=0),
            )
            torch.testing.assert_close(output, full[:, -1:], **TOLERANCE)

            chosen = torch.tensor([4, 0])
            selected = beams.index_select(chosen)
            third = torch.tensor([[2], [5]])
            output, _ = decoder.decoder(decoder.embedding(third, start_pos=3), None, kv_cache=selected)
            full, _ = _full_pass(
                decoder,
                torch.cat([prefixes[chosen], third], dim=1),
                torch.ones(2, 4),
                encoder_states[[1, 0]],
                encoder_mask[[1, 0]],
            )
            torch.testing.assert_close(output, full[:, -1:], **TOLERANCE)

    @pytest.mark.unit
    def test_bounded_buffers_reused_across_batches(self):
        decoder = _cache_decoder()
        cache = TransformerDecoderKeyValueCache(
            decoder.decoder, batch_size=8, frame_capacity=12, capacity=6, device=torch.device("cpu"), dtype=torch.float
        )
        assert cache.batch_size == 8 and cache.frame_capacity == 12 and cache.capacity == 6
        tokens = torch.tensor([[BOS, 3], [BOS, 4], [BOS, 5], [BOS, 6], [BOS, 7], [BOS, 8], [BOS, 1], [BOS, 2]])
        with torch.no_grad():
            for lengths, repeats, seed in [([9, 6], 3, 1), ([7], 2, 2)]:
                encoder_states, encoder_mask = _encoder(lengths, seed)
                rows = len(lengths) * repeats
                cache.load_encoder_states(decoder.decoder, encoder_states, encoder_mask, repeats=repeats)
                assert int(cache.length) == 0
                outputs = [
                    decoder.decoder(
                        decoder.embedding(tokens[:, step : step + 1], start_pos=step), None, kv_cache=cache
                    )[0]
                    for step in range(2)
                ]
                output = torch.cat(outputs, dim=1)
                assert torch.isfinite(output).all()
                exact = decoder.decoder.create_kv_cache(
                    encoder_states.repeat_interleave(repeats, dim=0),
                    encoder_mask.repeat_interleave(repeats, dim=0),
                    capacity=2,
                )
                expected, _ = decoder.decoder(decoder.embedding(tokens[:rows]), None, kv_cache=exact)
                torch.testing.assert_close(output[:rows], expected, **TOLERANCE)
        with pytest.raises(ValueError, match="exceed"):
            cache.load_encoder_states(decoder.decoder, torch.zeros(5, 3, HIDDEN), None, repeats=2)

    @pytest.mark.unit
    def test_rejects_conflicting_arguments(self):
        decoder = _cache_decoder()
        encoder_states, encoder_mask = _encoder([9, 6])
        cache = decoder.decoder.create_kv_cache(encoder_states, encoder_mask, capacity=4)
        embedded = decoder.embedding(torch.full((2, 1), BOS))
        with pytest.raises(ValueError, match="kv_cache carries"):
            decoder.decoder(embedded, None, encoder_states, encoder_mask, kv_cache=cache)
        rotary_cross = _cache_decoder(cross_attn=functools.partial(MultiHeadAttention, rotary_base=10000.0))
        with pytest.raises(ValueError, match="self-attention only"):
            rotary_cross.decoder.create_kv_cache(encoder_states, encoder_mask, capacity=4)

    @pytest.mark.unit
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="captures a CUDA graph")
    def test_captured_step_matches_eager(self):
        device = torch.device("cuda")
        decoder = _cache_decoder().to(device)
        encoder_states, encoder_mask = _encoder([9, 6])
        encoder_states, encoder_mask = encoder_states.to(device), encoder_mask.to(device)
        weight = decoder.embedding.token_embedding.weight
        steps = 6

        def decode(cache, tokens):
            """One step on static buffers: embed the last tokens at the cache length, decode, pick the next tokens."""
            embedded = decoder.embedding(tokens, start_pos=cache.length)
            output, _ = decoder.decoder(embedded, None, kv_cache=cache)
            tokens.copy_((output[:, -1] @ weight.T).argmax(dim=-1, keepdim=True))
            return output

        with torch.inference_mode():
            cache = decoder.decoder.create_kv_cache(encoder_states, encoder_mask, capacity=steps)
            tokens = torch.full((2, 1), BOS, device=device)
            expected = [decode(cache, tokens).clone() for _ in range(steps)]
            expected_tokens = tokens.clone()

            cache.reset()
            tokens.fill_(BOS)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                decode(cache, tokens)  # warm-up on the capture stream
            torch.cuda.current_stream().wait_stream(stream)
            cache.reset()
            tokens.fill_(BOS)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                static_output = decode(cache, tokens)
            cache.reset()
            tokens.fill_(BOS)
            outputs = []
            for _ in range(steps):
                graph.replay()
                outputs.append(static_output.clone())
            torch.cuda.synchronize()
        assert int(cache.length) == steps
        assert torch.equal(tokens, expected_tokens)
        for output, reference in zip(outputs, expected):
            torch.testing.assert_close(output, reference, **TOLERANCE)

    @pytest.mark.unit
    def test_aot_function_updates_self_cache_without_select_scatter(self):
        """Per-layer self-attention cache tensors stay in place under direct aot_function tracing."""
        decoder = _cache_decoder()
        encoder_states, encoder_mask = _encoder([9, 6])
        steps = 4
        tokens = torch.randint(0, decoder.embedding.token_embedding.num_embeddings, (2, steps))
        cache = decoder.decoder.create_kv_cache(encoder_states, encoder_mask, capacity=steps)
        with torch.no_grad():
            expected = [
                decoder.decoder(decoder.embedding(tokens[:, t : t + 1], start_pos=t), None, kv_cache=cache)[0].clone()
                for t in range(steps)
            ]
        traced_cache = decoder.decoder.create_kv_cache(encoder_states, encoder_mask, capacity=steps)
        slots = []
        seen = set()
        for m in decoder.decoder.modules():
            for n, p in m._parameters.items():
                if p is not None and id(p) not in seen:
                    seen.add(id(p))
                    slots.append((m, n, p, "param"))
            for n, b in m._buffers.items():
                if b is not None and id(b) not in seen:
                    seen.add(id(b))
                    slots.append((m, n, b, "buf"))
            for n, v in vars(m).items():
                if isinstance(v, torch.Tensor) and id(v) not in seen:
                    seen.add(id(v))
                    slots.append((m, n, v, "attr"))
        cache_slots = []
        cache_tensors = []
        for name, value in vars(traced_cache).items():
            if isinstance(value, torch.Tensor):
                cache_slots.append((name, value, len(cache_tensors), None))
                cache_tensors.append(value)
            elif isinstance(value, list) and value and all(isinstance(t, torch.Tensor) for t in value):
                cache_slots.append((name, value, len(cache_tensors), len(value)))
                cache_tensors.extend(value)
        n_pb, n_layers = len(slots), len(decoder.decoder.layers)

        def step_fn(*args):
            pb = args[:n_pb]
            cache_vals = args[n_pb:-1]
            emb = args[-1]
            for (m, n, _, kind), v in zip(slots, pb):
                if kind == "param":
                    m._parameters[n] = v
                elif kind == "buf":
                    m._buffers[n] = v
                else:
                    setattr(m, n, v)
            for name, _, offset, count in cache_slots:
                if count is None:
                    setattr(traced_cache, name, cache_vals[offset])
                else:
                    setattr(traced_cache, name, list(cache_vals[offset : offset + count]))
            try:
                return decoder.decoder(emb, None, kv_cache=traced_cache)[0]
            finally:
                for m, n, orig, kind in slots:
                    if kind == "param":
                        m._parameters[n] = orig
                    elif kind == "buf":
                        m._buffers[n] = orig
                    else:
                        setattr(m, n, orig)
                for name, orig, _, _ in cache_slots:
                    setattr(traced_cache, name, orig)

        seen_ops = []

        def record(gm, example_inputs):
            seen_ops.extend(str(n.target) for n in gm.graph.nodes if n.op == "call_function")
            return nop(gm, example_inputs)

        base_args = tuple(s[2].detach() for s in slots) + tuple(cache_tensors)
        traced = aot_function(
            step_fn,
            fw_compiler=record,
            num_params_buffers=len(base_args),
            keep_inference_input_mutations=True,
        )
        with torch.no_grad():
            actual = [
                traced(*base_args, decoder.embedding(tokens[:, t : t + 1], start_pos=t)).clone() for t in range(steps)
            ]
        assert seen_ops
        assert sum("index_copy" in op for op in seen_ops) == 1 + 2 * n_layers
        assert not any("select_scatter" in op for op in seen_ops)
        assert int(traced_cache.length) == steps
        for output, reference in zip(actual, expected):
            torch.testing.assert_close(output, reference, **TOLERANCE)
        for traced_k, ref_k in zip(traced_cache.self_keys, cache.self_keys):
            torch.testing.assert_close(traced_k, ref_k, **TOLERANCE)
        for traced_v, ref_v in zip(traced_cache.self_values, cache.self_values):
            torch.testing.assert_close(traced_v, ref_v, **TOLERANCE)


def _packed_inputs(input_ids, input_lengths, encoder_states, encoder_lengths):
    """Token-flat ids and encoder states with their packing metadata, in batch order."""
    valid = torch.arange(input_ids.shape[1], device=input_ids.device)[None, :] < input_lengths[:, None]
    packed_encoder = pack_encoder_output(encoder_states, encoder_lengths)
    return (
        input_ids[valid],
        PackedAttentionContext.from_lengths(input_lengths),
        packed_encoder.data,
        PackedAttentionContext(packed_encoder),
    )


def _valid_rows(padded, lengths):
    return padded[torch.arange(padded.shape[1], device=padded.device)[None, :] < lengths[:, None]]


class TestPackedTransformerDecoder:
    """Sequence-packed teacher forcing against the padded forward: outputs at valid positions and gradients."""

    @pytest.mark.unit
    @pytest.mark.parametrize("pre_ln", [True, False])
    def test_matches_padded_forward(self, pre_ln):
        torch.manual_seed(0)
        if pre_ln:
            decoder = _composed_decoder().double()
        else:
            options = dict(vocab_size=11, hidden_size=16, num_layers=2, inner_size=24, num_attention_heads=2)
            decoder = TransformerDecoderNM(num_token_types=0, **options).double().eval()
        for parameter in decoder.parameters():
            parameter.data.normal_(0, 0.3)
        input_ids = torch.tensor([[10, 1, 5, 7, 2], [10, 3, 4, 0, 0], [10, 6, 0, 0, 0]])
        input_lengths = torch.tensor([5, 3, 2])
        encoder_lengths = torch.tensor([9, 4, 7])
        encoder_states = torch.randn(3, 9, 16, dtype=torch.float64, requires_grad=True)
        decoder_mask = (torch.arange(5)[None, :] < input_lengths[:, None]).to(torch.int64)
        encoder_mask = (torch.arange(9)[None, :] < encoder_lengths[:, None]).to(torch.int64)

        padded = decoder(
            input_ids=input_ids,
            decoder_mask=decoder_mask,
            encoder_embeddings=encoder_states,
            encoder_mask=encoder_mask,
        )
        packed_encoder_states = encoder_states.detach().clone().requires_grad_()
        ids, decoder_context, states, encoder_context = _packed_inputs(
            input_ids, input_lengths, packed_encoder_states, encoder_lengths
        )
        packed = decoder.forward_packed(ids, decoder_context, states, encoder_context)

        torch.testing.assert_close(packed, _valid_rows(padded, input_lengths))
        _valid_rows(padded, input_lengths).square().sum().backward()
        reference_grads = {name: p.grad.clone() for name, p in decoder.named_parameters() if p.grad is not None}
        decoder.zero_grad()
        packed.square().sum().backward()
        torch.testing.assert_close(
            _valid_rows(packed_encoder_states.grad, encoder_lengths), _valid_rows(encoder_states.grad, encoder_lengths)
        )
        for name, parameter in decoder.named_parameters():
            if name in reference_grads:
                torch.testing.assert_close(parameter.grad, reference_grads[name], msg=name)

    @pytest.mark.unit
    def test_fused_projections_match_separate_ones(self):
        torch.manual_seed(0)
        separate = _composed_decoder().double()
        for parameter in separate.parameters():
            parameter.data.normal_(0, 0.3)
        fused = _composed_decoder(**_FUSED_BLOCKS).double()
        fused.load_state_dict(separate.state_dict())
        input_ids = torch.tensor([[10, 1, 5, 7, 2], [10, 3, 4, 0, 0], [10, 6, 0, 0, 0]])
        encoder_states = torch.randn(3, 9, 16, dtype=torch.float64)
        inputs = _packed_inputs(input_ids, torch.tensor([5, 3, 2]), encoder_states, torch.tensor([9, 4, 7]))

        packed = fused.forward_packed(*inputs)
        expected = separate.forward_packed(*inputs)
        torch.testing.assert_close(packed, expected)
        packed.square().sum().backward()
        expected.square().sum().backward()
        grads = dict(separate.named_parameters())
        for name, parameter in fused.named_parameters():
            if ".qkv_net." in name:
                parts = [name.replace("qkv_net", part) for part in ("query_net", "key_net", "value_net")]
            elif ".kv_net." in name:
                parts = [name.replace("kv_net", part) for part in ("key_net", "value_net")]
            else:
                parts = [name]
            torch.testing.assert_close(parameter.grad, torch.cat([grads[part].grad for part in parts]), msg=name)

    @pytest.mark.unit
    def test_rejects_sequences_beyond_the_learned_positions(self):
        decoder = _composed_decoder(max_sequence_length=4, learn_positional_encodings=True)
        ids, decoder_context, states, encoder_context = _packed_inputs(
            torch.tensor([[10, 1, 5, 7, 2]]), torch.tensor([5]), torch.randn(1, 3, 16), torch.tensor([3])
        )
        with pytest.raises(ValueError, match="longer than maximum"):
            decoder.forward_packed(ids, decoder_context, states, encoder_context)

    @pytest.mark.unit
    def test_rejects_other_diagonals_and_memories(self):
        decoder = _composed_decoder()
        ids, decoder_context, states, encoder_context = _packed_inputs(
            torch.tensor([[10, 1]]), torch.tensor([2]), torch.randn(1, 3, 16), torch.tensor([3])
        )
        decoder.decoder.diagonal = 1
        with pytest.raises(NotImplementedError, match="diagonal"):
            decoder.forward_packed(ids, decoder_context, states, encoder_context)
        decoder.decoder.diagonal = 0
        decoder.return_mems = True
        with pytest.raises(NotImplementedError, match="memories"):
            decoder.forward_packed(ids, decoder_context, states, encoder_context)

    @pytest.mark.unit
    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    @pytest.mark.parametrize("pre_ln", [True, False])
    def test_bf16_training_step_matches_padded_on_cuda(self, pre_ln):
        """Forward and backward under bfloat16 autocast through the projections, residual adds and norms.

        Both paths run in eval mode, so that dropout does not separate them, with a shared random upstream gradient.
        Gradients are compared by L2 norm: a relative part for the bfloat16 noise of two kernel orders and an absolute
        floor from the largest parameter gradient, since a key bias cancels in the softmax and its gradient is noise
        around zero on both paths.
        """
        torch.manual_seed(1)
        sizes = dict(vocab_size=11, hidden_size=64, num_layers=2, inner_size=96, num_attention_heads=2)
        if pre_ln:
            decoder = _composed_decoder(**sizes).cuda()
        else:
            decoder = TransformerDecoderNM(num_token_types=0, **sizes).cuda().eval()
        for parameter in decoder.parameters():
            parameter.data.normal_(0, 0.1)
        input_ids = torch.randint(1, 11, (3, 30), device="cuda")
        input_lengths = torch.tensor([30, 17, 2], device="cuda")
        encoder_lengths = torch.tensor([200, 45, 130], device="cuda")
        encoder_states = torch.randn(3, 200, 64, device="cuda", requires_grad=True)
        decoder_mask = (torch.arange(30, device="cuda")[None, :] < input_lengths[:, None]).to(torch.int64)
        encoder_mask = (torch.arange(200, device="cuda")[None, :] < encoder_lengths[:, None]).to(torch.int64)
        upstream = torch.randn(int(input_lengths.sum()), 64, device="cuda")

        with torch.autocast("cuda", dtype=torch.bfloat16):
            padded = decoder(
                input_ids=input_ids,
                decoder_mask=decoder_mask,
                encoder_embeddings=encoder_states,
                encoder_mask=encoder_mask,
            )
        padded = _valid_rows(padded, input_lengths)
        (padded.float() * upstream).sum().backward()
        reference_grads = {name: p.grad.clone() for name, p in decoder.named_parameters() if p.grad is not None}
        reference_encoder_grad = _valid_rows(encoder_states.grad, encoder_lengths).clone()
        decoder.zero_grad()
        encoder_states.grad = None

        with torch.autocast("cuda", dtype=torch.bfloat16):
            packed = decoder.forward_packed(*_packed_inputs(input_ids, input_lengths, encoder_states, encoder_lengths))
        (packed.float() * upstream).sum().backward()

        torch.testing.assert_close(packed.float(), padded.float(), atol=5e-2, rtol=5e-2)
        encoder_grad = _valid_rows(encoder_states.grad, encoder_lengths)
        assert (encoder_grad - reference_encoder_grad).norm() <= 5e-2 * reference_encoder_grad.norm()
        largest = max(grad.norm() for grad in reference_grads.values())
        for name, parameter in decoder.named_parameters():
            if name not in reference_grads:
                continue
            assert parameter.grad is not None, name
            reference = reference_grads[name]
            difference = (parameter.grad.float() - reference.float()).norm()
            assert difference <= 0.15 * reference.norm() + 0.02 * largest, (
                name,
                difference,
                reference.norm(),
                largest,
            )


def _padded_encoder_reference(encoder, states, lengths):
    """The padded forward of ``encoder``: outputs at the valid positions of every sequence."""
    mask = (torch.arange(states.shape[1], device=states.device)[None, :] < lengths[:, None]).to(torch.int64)
    return _valid_rows(encoder(encoder_states=states, encoder_mask=mask), lengths)


@pytest.mark.unit
@pytest.mark.parametrize("form", ["bidirectional", "causal", "cross"])
@pytest.mark.parametrize("surplus", ["queries", "keys", "values"])
def test_packed_attention_rejects_rows_that_differ_from_the_context(form, surplus):
    """Every form of ``MultiHeadAttention.forward_packed`` refuses inputs whose rows the contexts do not describe."""
    attention = MultiHeadAttention(16, 2).eval()
    query_context = PackedAttentionContext.from_lengths(torch.tensor([2, 3]))
    key_context = query_context if form != "cross" else PackedAttentionContext.from_lengths(torch.tensor([4, 1]))
    inputs = {name: torch.randn(5, 16) for name in ("queries", "keys", "values")}
    inputs[surplus] = torch.randn(6, 16)
    with pytest.raises(ValueError, match="rows"):
        attention.forward_packed(
            **inputs, query_context=query_context, key_context=key_context, causal=form == "causal"
        )


@pytest.mark.unit
def test_packed_cross_attention_takes_unequal_query_and_key_lengths():
    attention = MultiHeadAttention(16, 2).eval()
    query_context = PackedAttentionContext.from_lengths(torch.tensor([2, 3]))
    key_context = PackedAttentionContext.from_lengths(torch.tensor([4, 1]))
    output, _ = attention.forward_packed(
        torch.randn(5, 16), torch.randn(5, 16), torch.randn(5, 16), query_context, key_context
    )
    assert output.shape == (5, 16)


class TestPackedTransformerEncoder:
    """Sequence-packed forward of the encoder of ``modules.transformer`` against its padded forward."""

    @pytest.mark.unit
    @pytest.mark.parametrize("pre_ln", [True, False])
    @pytest.mark.parametrize("mask_future", [False, True])
    @pytest.mark.parametrize("dtype, tolerance", [(torch.float64, 1e-12), (torch.float32, 1e-6)])
    def test_matches_padded_forward_and_gradients(self, pre_ln, mask_future, dtype, tolerance):
        torch.manual_seed(0)
        encoder = TransformerEncoder(
            num_layers=2,
            hidden_size=16,
            inner_size=24,
            num_attention_heads=4,
            mask_future=mask_future,
            pre_ln=pre_ln,
        ).to(dtype)
        for parameter in encoder.parameters():
            parameter.data.normal_(0, 0.3)
        # unequal lengths, a sequence of one token and an empty one, in the middle of the batch
        lengths = torch.tensor([9, 1, 0, 4, 9])
        states = torch.randn(len(lengths), 9, 16, dtype=dtype, requires_grad=True)
        upstream = torch.randn(int(lengths.sum()), 16, dtype=dtype)

        padded = _padded_encoder_reference(encoder, states, lengths)
        (padded * upstream).sum().backward()
        reference_grads = {name: p.grad.clone() for name, p in encoder.named_parameters()}
        reference_input_grad = _valid_rows(states.grad, lengths).clone()
        encoder.zero_grad()

        packed_states = pack_encoder_output(states.detach(), lengths)
        inputs = packed_states.data.clone().requires_grad_()
        packed = encoder.forward_packed(inputs, PackedAttentionContext(packed_states))
        (packed * upstream).sum().backward()

        close = dict(atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(packed, padded, **close)
        torch.testing.assert_close(inputs.grad, reference_input_grad, **close)
        for name, parameter in encoder.named_parameters():
            torch.testing.assert_close(parameter.grad, reference_grads[name], msg=name, **close)

    @pytest.mark.unit
    def test_half_precision_self_attention_matches_padded_on_cpu(self):
        """Rows of 40 through identity projections: the packed self-attention pre-scales like the padded one."""
        attention = MultiHeadAttention(64, 1, use_bias=False).half().eval()
        for net in (attention.query_net, attention.key_net, attention.value_net, attention.out_projection):
            net.weight.data.copy_(torch.eye(64, dtype=torch.float16))
        x = torch.full((1, 2, 64), 40.0, dtype=torch.float16)
        padded, _ = attention(x, x, x, None)
        context = PackedAttentionContext.from_lengths(torch.tensor([2]))
        packed, _ = attention.forward_packed(x[0], x[0], x[0], context, context)
        assert torch.isfinite(packed).all()
        torch.testing.assert_close(packed, padded[0])

    @pytest.mark.unit
    def test_cross_attention_with_unequal_query_and_key_lengths_matches_padded(self):
        torch.manual_seed(0)
        attention = MultiHeadAttention(16, 2).double().eval()
        query_lengths, key_lengths = torch.tensor([2, 1]), torch.tensor([4, 3])
        queries = torch.randn(2, 2, 16, dtype=torch.float64)
        keys = torch.randn(2, 4, 16, dtype=torch.float64)
        key_mask = (torch.arange(4)[None, :] < key_lengths[:, None]).to(torch.float64)
        padded, _ = attention(queries, keys, keys, ((1 - key_mask) * -10000.0)[:, None, None, :])
        packed_keys = pack_encoder_output(keys, key_lengths)
        packed, _ = attention.forward_packed(
            pack_encoder_output(queries, query_lengths).data,
            packed_keys.data,
            packed_keys.data,
            PackedAttentionContext.from_lengths(query_lengths),
            PackedAttentionContext(packed_keys),
        )
        torch.testing.assert_close(packed, _valid_rows(padded, query_lengths))

    @pytest.mark.unit
    def test_rejects_other_diagonals(self):
        encoder = TransformerEncoder(num_layers=1, hidden_size=16, inner_size=24, num_attention_heads=2)
        context = PackedAttentionContext.from_lengths(torch.tensor([3]))
        encoder.diag = 7
        with pytest.raises(ValueError, match="diagonal 7"):
            encoder.forward_packed(torch.randn(3, 16), context)

    @pytest.mark.unit
    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    @pytest.mark.parametrize("autocast", [True, False])
    @pytest.mark.parametrize("mask_future", [False, True])
    def test_matches_padded_forward_on_cuda(self, autocast, mask_future):
        """Variable-length FlashAttention under bfloat16 autocast; in float32 FlexAttention,
        and memory-efficient attention for causal attention."""
        torch.manual_seed(0)
        encoder = TransformerEncoder(
            num_layers=2, hidden_size=64, inner_size=96, num_attention_heads=4, mask_future=mask_future
        ).cuda()
        lengths = torch.tensor([150, 1, 37, 0, 90], device="cuda")
        states = torch.randn(len(lengths), 150, 64, device="cuda")
        packed_states = pack_encoder_output(states, lengths)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            padded = _padded_encoder_reference(encoder, states, lengths)
            packed = encoder.forward_packed(packed_states.data, PackedAttentionContext(packed_states))
        tolerance = 3e-2 if autocast else 1e-4
        torch.testing.assert_close(packed.float(), padded.float(), atol=tolerance, rtol=tolerance)

    @pytest.mark.unit
    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    @pytest.mark.parametrize("autocast", [False, True], ids=["fp32", "bf16"])
    def test_trains_with_attention_dropout_on_cuda(self, autocast):
        """Attention dropout in training mode, also where FlashAttention does not run (float32, head width 4)."""
        torch.manual_seed(0)
        encoder = TransformerEncoder(
            num_layers=2, hidden_size=16, inner_size=24, num_attention_heads=4, attn_score_dropout=0.5
        )
        encoder = encoder.cuda().train()
        lengths = torch.tensor([40, 1, 0, 17], device="cuda")
        packed_states = pack_encoder_output(torch.randn(len(lengths), 40, 16, device="cuda"), lengths)
        inputs = packed_states.data.clone().requires_grad_()
        context = PackedAttentionContext(packed_states)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            first = encoder.forward_packed(inputs, context)
            second = encoder.forward_packed(inputs, context)
        first.float().sum().backward()
        assert (first - second).abs().max() > 0
        assert torch.isfinite(inputs.grad).all() and inputs.grad.abs().max() > 0
        assert torch.isfinite(first).all()
