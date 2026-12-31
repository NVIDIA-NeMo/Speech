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
import copy
import functools
import inspect
import os
import random

import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from nemo.collections.asr.models import EncDecCTCModel
from nemo.collections.asr.modules import conformer_encoder as conformer_encoder_module
from nemo.collections.asr.modules import transformer_encoder_utils
from nemo.collections.asr.modules.conformer_encoder import ConformerEncoder
from nemo.collections.asr.parts.packed_sequence import (
    PackedEncoderActivations,
    PackedSlotLayout,
    pack_encoder_output,
    packed_slot_layout,
    unpack_encoder_output,
)
from nemo.collections.asr.parts.submodules import broadcast_dropout, conformer_modules
from nemo.collections.asr.parts.submodules import packed_attention as packed_attention_module
from nemo.collections.asr.parts.submodules.batchnorm import masked_batch_norm
from nemo.collections.asr.parts.submodules.broadcast_dropout import BroadcastDropout
from nemo.collections.asr.parts.submodules.conformer_modules import (
    ConformerConvolution,
    ConformerFeedForward,
    ConformerLayer,
    packed_depthwise_conv_kernel_available,
)
from nemo.collections.asr.parts.submodules.multi_head_attention import (
    MultiHeadAttention,
    RelPositionalEncoding,
    RelPositionMultiHeadAttention,
    RelPositionMultiHeadAttentionLongformer,
)
from nemo.collections.asr.parts.submodules.packed_attention import PackedAttentionContext
from nemo.collections.asr.parts.submodules.subsampling import ConvSubsampling
from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer
from nemo.collections.common.parts.utils import SquaredReLU
from nemo.core.utils.optional_libs import TRITON_AVAILABLE


class TestStochasticDepth:
    """Testing stochastic depth functionality."""

    def test_stochastic_depth_model_creation(self):
        """Testing basic model creation and the drop probs are correctly assigned."""
        n_layers = 4
        model = ConformerEncoder(feat_in=10, n_layers=n_layers, d_model=4, feat_out=8)

        # checking that by default SD is disabled
        assert model.layer_drop_probs == [0.0] * n_layers

        # linear mode
        for drop_prob in [0.3, 0.5, 0.9]:
            for start_layer in [1, 3]:
                model = ConformerEncoder(
                    feat_in=10,
                    n_layers=n_layers,
                    d_model=4,
                    feat_out=8,
                    stochastic_depth_drop_prob=drop_prob,
                    stochastic_depth_start_layer=start_layer,
                )
                L = n_layers - start_layer
                assert model.layer_drop_probs == [0.0] * start_layer + [drop_prob * l / L for l in range(1, L + 1)]

        # uniform mode
        for drop_prob in [0.3, 0.5, 0.9]:
            model = ConformerEncoder(
                feat_in=10,
                n_layers=n_layers,
                d_model=4,
                feat_out=8,
                stochastic_depth_drop_prob=drop_prob,
                stochastic_depth_mode="uniform",
                stochastic_depth_start_layer=start_layer,
            )
            L = n_layers - start_layer
            assert model.layer_drop_probs == [0.0] * start_layer + [drop_prob] * L

        # checking for errors
        for drop_prob in [-1.0, 1.0]:
            with pytest.raises(ValueError, match="stochastic_depth_drop_prob has to be in"):
                ConformerEncoder(
                    feat_in=10,
                    n_layers=n_layers,
                    d_model=4,
                    feat_out=8,
                    stochastic_depth_drop_prob=drop_prob,
                    stochastic_depth_mode="uniform",
                )

        with pytest.raises(ValueError, match="stochastic_depth_mode has to be one of"):
            ConformerEncoder(feat_in=10, n_layers=n_layers, d_model=4, feat_out=8, stochastic_depth_mode="weird")

        for start_layer in [-1, 0, 5]:
            with pytest.raises(ValueError, match="stochastic_depth_start_layer has to be in"):
                ConformerEncoder(
                    feat_in=10,
                    n_layers=n_layers,
                    d_model=4,
                    feat_out=8,
                    stochastic_depth_start_layer=start_layer,
                )

    @pytest.mark.pleasefixme
    def test_stochastic_depth_forward(self):
        """Testing that forward works and we get randomness during training, but not during eval."""
        random_input = torch.rand((1, 2, 2))
        random_length = torch.tensor([2], dtype=torch.int64)

        model = ConformerEncoder(
            feat_in=2,
            n_layers=3,
            d_model=4,
            feat_out=4,
            stochastic_depth_drop_prob=0.8,
            dropout=0.0,
            dropout_pre_encoder=0.0,
            dropout_emb=0.0,
            conv_norm_type="layer_norm",
            conv_kernel_size=3,
        )
        model.train()
        outputs = [None] * 5
        for i in range(5):
            outputs[i] = model(audio_signal=random_input, length=random_length)[0]
        # checking that not all outputs are the same
        num_diff = 0
        for i in range(1, 5):
            if not torch.allclose(outputs[i], outputs[0]):
                num_diff += 1
        assert num_diff > 0

        model.eval()
        outputs = [None] * 5
        for i in range(5):
            outputs[i] = model(audio_signal=random_input, length=random_length)[0]
        # checking that not all outputs are the same
        num_diff = 0
        for i in range(1, 5):
            if not torch.allclose(outputs[i], outputs[0]):
                num_diff += 1
        assert num_diff == 0


class TestBypassPreEncode:
    """Testing bypass pre-encode functionality."""

    def test_bypass_pre_encode_forward(self):
        """Testing that forward works with "bypass pre-encode" mode."""
        # For pre-encoded embeddings, the shape is (batch_size, n_frames, emb_dim)
        batch_size = 2
        n_frames, emb_dim, feat_out = 17, 16, 8
        random_input = torch.rand((batch_size, n_frames, emb_dim))
        random_length = torch.tensor([n_frames], dtype=torch.int64)

        model = ConformerEncoder(
            feat_in=10,
            n_layers=3,
            d_model=emb_dim,
            feat_out=feat_out,
            stochastic_depth_drop_prob=0.0,
            dropout=0.0,
            dropout_pre_encoder=0.0,
            dropout_emb=0.0,
            conv_norm_type="layer_norm",
            conv_kernel_size=3,
        )
        model.train()
        fwd_outputs = model(audio_signal=random_input, length=random_length, bypass_pre_encode=True)[0]
        assert fwd_outputs.shape == (batch_size, feat_out, n_frames)

        model.eval()
        fwd_outputs = model(audio_signal=random_input, length=random_length, bypass_pre_encode=True)[0]
        assert fwd_outputs.shape == (batch_size, feat_out, n_frames)

    def test_error_shape_invalid_bypass_pre_encode_forward(self):
        """
        Testing that error messages are correctly triggered regarding "bypass pre-encode" mode.
        Both correct samples and wrongs samples are tested.

        (1) bypass_pre_encode = False (default):
            `audio_signal` must be a tensor containing audio features.
            Shape: (batch, self._feat_in, n_frames)
        (2) bypass_pre_encode = True:
            `audio_signal` must be a tensor containing pre-encoded embeddings.
            Shape: (batch, n_frame, self.d_model)
        """
        batch_size = 2
        n_frames, emb_dim, feat_in, feat_out = 17, 16, 10, 8

        pre_encode_input = torch.rand((batch_size, n_frames, emb_dim))
        feat_input = torch.rand((batch_size, feat_in, n_frames))
        input_length = torch.tensor([n_frames], dtype=torch.int64)

        model = ConformerEncoder(
            feat_in=feat_in,
            n_layers=3,
            d_model=emb_dim,
            feat_out=feat_out,
            stochastic_depth_drop_prob=0.0,
            dropout=0.0,
            dropout_pre_encoder=0.0,
            dropout_emb=0.0,
            conv_norm_type="layer_norm",
            conv_kernel_size=3,
        )
        sub_sampled_n_frames = np.ceil(n_frames / model.subsampling_factor)

        # Test with bypass_pre_encode = True, should be pre_encode_input but given feat_input.
        model.train()
        with pytest.raises(ValueError):
            model(audio_signal=feat_input, length=input_length, bypass_pre_encode=True)

        model.eval()
        with pytest.raises(ValueError):
            model(audio_signal=feat_input, length=input_length, bypass_pre_encode=True)

        # Test with bypass_pre_encode = True, given the correct input pre_encode_input.
        model.train()
        fwd_outputs = model(audio_signal=pre_encode_input, length=input_length, bypass_pre_encode=True)[0]
        assert fwd_outputs.shape == (batch_size, feat_out, n_frames)

        model.eval()
        fwd_outputs = model(audio_signal=pre_encode_input, length=input_length, bypass_pre_encode=True)[0]
        assert fwd_outputs.shape == (batch_size, feat_out, n_frames)

        # Test with bypass_pre_encode = False, should be feat_input but given pre_encode_input.
        model.train()
        with pytest.raises(ValueError):
            model(audio_signal=pre_encode_input, length=input_length, bypass_pre_encode=False)

        model.eval()
        with pytest.raises(ValueError):
            model(audio_signal=pre_encode_input, length=input_length, bypass_pre_encode=False)

        # Test with bypass_pre_encode = False, given the correct input feat_input.
        model.train()
        fwd_outputs = model(audio_signal=feat_input, length=input_length, bypass_pre_encode=False)[0]
        assert fwd_outputs.shape == (batch_size, feat_out, sub_sampled_n_frames)

        model.eval()
        fwd_outputs = model(audio_signal=feat_input, length=input_length, bypass_pre_encode=False)[0]
        assert fwd_outputs.shape == (batch_size, feat_out, sub_sampled_n_frames)


class TestConformerFeedForwardActivationDropout:
    """Activation, dropout and the second linear layer of the feed-forward as one fused path in training on CUDA."""

    class SeparateSquaredReLU(SquaredReLU):
        """The same activation as a subclass, which the fused path does not take: the separate modules run."""

    @staticmethod
    def _saved(module, x):
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
            out = module(x)
        return out, saved

    @classmethod
    def _pair(cls, d_ff, dropout, activation="squared_relu"):
        """The same feed-forward twice: with the fusable activation and with its unfused subclass."""
        torch.manual_seed(0)
        fused = ConformerFeedForward(16, d_ff, dropout, activation=activation, use_bias=False)
        separate = ConformerFeedForward(16, d_ff, dropout, activation=cls.SeparateSquaredReLU(), use_bias=False)
        separate.load_state_dict(fused.state_dict())
        return fused, separate

    @pytest.mark.unit
    def test_eval_and_cpu_run_the_modules(self):
        torch.manual_seed(0)
        module = ConformerFeedForward(16, 32, 0.5, activation="squared_relu")
        x = torch.randn(3, 7, 16)
        module.eval()
        with torch.no_grad():
            torch.testing.assert_close(module(x), module.linear2(module.activation(module.linear1(x))))
        module.train()
        torch.manual_seed(1)
        out = module(x)
        torch.manual_seed(1)
        expected = module.linear2(module.dropout(module.activation(module.linear1(x))))
        torch.testing.assert_close(out, expected)

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton")
    def test_training_on_cuda_saves_the_hidden_once(self):
        fused, separate = self._pair(4096, 0.1)
        fused.cuda().train()
        separate.cuda().train()
        x = torch.randn(3, 7, 16, device="cuda", requires_grad=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out, saved = self._saved(fused, x)
            _, saved_separate = self._saved(separate, x)
        hidden = [t for t in saved if t.numel() == 3 * 7 * 4096]
        assert len(hidden) == 1 and hidden[0].dtype == torch.bfloat16
        assert out.dtype == torch.bfloat16
        # the separate modules keep at least the activation output, the mask and the second linear layer's input
        assert len({t.untyped_storage().data_ptr() for t in saved_separate if t.numel() == 3 * 7 * 4096}) >= 3
        out.float().sum().backward()
        assert x.grad is not None and fused.linear1.weight.grad is not None and fused.linear2.weight.grad is not None
        assert torch.isfinite(fused.linear1.weight.grad).all() and torch.isfinite(fused.linear2.weight.grad).all()

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton")
    @pytest.mark.parametrize("name", ["activation", "dropout", "linear2"])
    @pytest.mark.parametrize(
        "kind", ["forward", "forward_pre", "full_backward", "full_backward_pre", "legacy_backward", "global_forward"]
    )
    def test_a_hook_on_a_fused_module_runs(self, name, kind):
        """With a hook on the activation, the dropout or the second linear layer the modules are called."""
        module = ConformerFeedForward(16, 64, 0.5, activation="squared_relu").cuda().train()
        target = getattr(module, name)
        x = torch.randn(3, 7, 16, device="cuda", requires_grad=True)
        assert module._fused_activation(module.linear1(x)) == "squared_relu"
        calls = []
        if kind == "forward":
            # the hook replaces the output of its module, which the output of the block must show
            handle = target.register_forward_hook(lambda mod, args, out: calls.append(mod) or out * 0)
        elif kind == "forward_pre":
            handle = target.register_forward_pre_hook(lambda mod, args: calls.append(mod))
        elif kind == "full_backward":
            handle = target.register_full_backward_hook(lambda mod, grad_in, grad_out: calls.append(mod))
        elif kind == "full_backward_pre":
            handle = target.register_full_backward_pre_hook(lambda mod, grad_out: calls.append(mod))
        elif kind == "legacy_backward":
            handle = target.register_backward_hook(lambda mod, grad_in, grad_out: calls.append(mod))
        else:
            handle = torch.nn.modules.module.register_module_forward_hook(
                lambda mod, args, out: calls.append(mod) if mod is target else None
            )
        try:
            assert module._fused_activation(module.linear1(x)) is None
            out = module(x)
            out.sum().backward()
        finally:
            handle.remove()
        assert calls == [target]
        if kind == "forward":
            expected = module.linear2.bias.expand_as(out) if name != "linear2" else torch.zeros_like(out)
            torch.testing.assert_close(out, expected)
        assert module._fused_activation(module.linear1(x)) == "squared_relu"

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton")
    def test_the_fused_path_stands_in_for_the_plain_modules_only(self):
        """Dropout zero, a float64 module, a replaced dropout or linear layer run the modules as they are."""
        x = torch.randn(3, 7, 16, device="cuda", requires_grad=True)
        hidden_count = lambda saved: len({t.untyped_storage().data_ptr() for t in saved if t.numel() == 3 * 7 * 64})
        no_dropout = ConformerFeedForward(16, 64, 0.0, activation="squared_relu").cuda().train()
        _, saved = self._saved(no_dropout, x)
        assert no_dropout._fused_activation(no_dropout.linear1(x)) is None and hidden_count(saved) >= 2
        double = ConformerFeedForward(16, 64, 0.1, activation="squared_relu").cuda().double().train()
        torch.manual_seed(2)
        out = double(x.double())
        torch.manual_seed(2)
        expected = double.linear2(double.dropout(double.activation(double.linear1(x.double()))))
        torch.testing.assert_close(out, expected)

        class ScaledLinear(torch.nn.Linear):
            def forward(self, x):
                return 2 * super().forward(x)

        replaced = ConformerFeedForward(16, 64, 0.1, activation="squared_relu").cuda().train()
        replaced.linear2 = ScaledLinear(64, 16).cuda()
        with torch.no_grad():
            replaced.linear2.weight.zero_()
            replaced.linear2.bias.fill_(1.0)
        assert torch.equal(replaced(x), torch.full((3, 7, 16), 2.0, device="cuda"))
        replaced.linear2 = torch.nn.Linear(64, 16).cuda()
        replaced.dropout = torch.nn.Identity()
        assert replaced._fused_activation(replaced.linear1(x)) is None
        assert replaced(x).shape == (3, 7, 16)

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton")
    @pytest.mark.parametrize("activation", ["squared_relu", "swish", "relu", "gelu"])
    def test_fused_path_matches_the_modules_in_expectation(self, activation):
        torch.manual_seed(0)
        module = ConformerFeedForward(16, 64, 0.5, activation=activation).cuda()
        x = torch.randn(4, 50, 16, device="cuda")
        module.eval()
        with torch.no_grad():
            expected = module(x)
            module.train()
            assert module._fused_activation(module.linear1(x)) is not None
            fused = torch.stack([module(x) for _ in range(400)])
            separate = torch.stack(
                [module.linear2(module.dropout(module.activation(module.linear1(x)))) for _ in range(400)]
            )
        # dropout is unbiased: the mean over draws is the evaluation output, with the same spread for both paths
        torch.testing.assert_close(fused.mean(0), expected, atol=0.08, rtol=0.0)
        torch.testing.assert_close(fused.std(0).mean(), separate.std(0).mean(), rtol=0.05, atol=0.0)
        assert not torch.equal(fused[0], fused[1])

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton")
    @pytest.mark.parametrize("activation", ["relu", "squared_relu", "swish", "gelu"])
    def test_a_diverged_first_projection_stays_visible(self, activation):
        module = ConformerFeedForward(16, 64, 0.1, activation=activation).cuda().train()
        with torch.no_grad():
            module.linear1.weight.fill_(float("nan"))
        x = torch.randn(2, 5, 16, device="cuda")
        assert module._fused_activation(module.linear1(x)) is not None
        assert torch.isnan(module(x)).all()

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton")
    @pytest.mark.skipif(not torch._dynamo.is_dynamo_supported(), reason="requires Dynamo")
    @pytest.mark.parametrize("dropout_broadcast", [False, True])
    def test_the_fused_path_compiles(self, dropout_broadcast):
        torch.manual_seed(0)
        module = ConformerFeedForward(16, 64, 0.5, activation="squared_relu", dropout_broadcast=dropout_broadcast)
        module.cuda().train()
        x = torch.randn(4, 50, 16, device="cuda")
        # under the autocast of the compiled calls below, the module chooses the fused path
        with torch.autocast("cuda", dtype=torch.bfloat16):
            assert module._fused_activation(module.linear1(x)) == "squared_relu"
        compiled = torch.compile(module, fullgraph=True)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                first, second = compiled(x), compiled(x)
            first.float().sum().backward()
        finally:
            torch._dynamo.reset()
        # the compiled step runs, with a fresh mask per call
        assert first.dtype == torch.bfloat16 and torch.isfinite(first).all()
        assert not torch.equal(first, second)
        assert all(torch.isfinite(p.grad).all() for p in module.parameters())

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton")
    def test_encoder_trains_through_the_fused_path(self):
        torch.manual_seed(0)
        encoder = _composed_encoder(dropout=0.1).cuda().train()
        features = torch.randn(2, 8, 40, device="cuda")
        lengths = torch.tensor([40, 25], device="cuda")
        states, _ = encoder(audio_signal=features, length=lengths)
        states.sum().backward()
        assert all(p.grad is not None for p in encoder.parameters())


class TestDropoutBroadcast:
    """`dropout_broadcast`: one mask over the feature axis per sequence, shared over the sequence's positions."""

    @staticmethod
    def _spy_on_the_kernel(monkeypatch):
        """The keyword arguments of every kernel call of `BroadcastDropout`; no call without Triton."""
        calls = []
        if TRITON_AVAILABLE:
            kernel = broadcast_dropout.activation_dropout

            def spy(*args, **kwargs):
                calls.append(kwargs)
                return kernel(*args, **kwargs)

            monkeypatch.setattr(broadcast_dropout, "activation_dropout", spy)
        return calls

    @staticmethod
    def _dropouts(encoder):
        yield encoder.pos_enc.dropout
        for layer in encoder.layers:
            yield layer.dropout
            yield layer.feed_forward1.dropout
            yield layer.feed_forward2.dropout

    @pytest.mark.unit
    def test_default_drops_per_element(self):
        encoder = _composed_encoder(dropout=0.1, dropout_pre_encoder=0.1)
        assert all(type(module) is torch.nn.Dropout and module.p == 0.1 for module in self._dropouts(encoder))
        assert type(ConformerFeedForward(16, 32, 0.1).dropout) is torch.nn.Dropout
        assert type(ConformerLayer(16, 32).dropout) is torch.nn.Dropout

    @pytest.mark.unit
    def test_option_reaches_every_layer_and_leaves_evaluation_unchanged(self):
        torch.manual_seed(0)
        encoder = _composed_encoder(dropout=0.1, dropout_pre_encoder=0.1, dropout_broadcast=True)
        assert all(type(module) is BroadcastDropout and module.p == 0.1 for module in self._dropouts(encoder))
        assert type(encoder.layers[0].self_attn.dropout) is torch.nn.Dropout
        default = _composed_encoder(dropout=0.1, dropout_pre_encoder=0.1)
        default.load_state_dict(encoder.state_dict())
        features = torch.randn(2, 8, 40)
        lengths = torch.tensor([40, 25])
        with torch.no_grad():
            states, _ = encoder(audio_signal=features, length=lengths)
            expected, _ = default(audio_signal=features, length=lengths)
        assert torch.equal(states, expected)

        # a feed-forward block without the argument keeps working with the default
        class PlainFeedForward(ConformerFeedForward):
            def __init__(self, d_model, d_ff, dropout, use_bias=True):
                super().__init__(d_model, d_ff, dropout, use_bias=use_bias)

        plain = _composed_encoder(dropout=0.1, feed_forward=PlainFeedForward)
        assert type(plain.layers[0].feed_forward1.dropout) is torch.nn.Dropout
        with pytest.raises(TypeError):
            _composed_encoder(dropout=0.1, dropout_broadcast=True, feed_forward=PlainFeedForward)

    @pytest.mark.unit
    def test_option_reaches_the_input_dropout_of_every_attention_model(self):
        """The pre-encoder dropout follows the option in the positional encodings and in the rope path."""
        pre = dict(dropout=0.1, dropout_pre_encoder=0.2, dropout_emb=0.1, dropout_broadcast=True)
        rel_pos = _composed_encoder(**pre)
        assert type(rel_pos.pos_enc.dropout) is BroadcastDropout and rel_pos.pos_enc.dropout.p == 0.2
        # the positional-embedding dropout stays per element, as the attention dropout
        assert type(rel_pos.pos_enc.dropout_emb) is torch.nn.Dropout
        abs_pos = _composed_encoder(self_attention_model="abs_pos", **pre)
        assert type(abs_pos.pos_enc.dropout) is BroadcastDropout and abs_pos.pos_enc.dropout.p == 0.2
        # the local-attention encoding receives the keyword through its own constructor (its rate is `dropout`)
        local = _composed_encoder(self_attention_model="rel_pos_local_attn", att_context_size=[2, 2], **pre)
        assert type(local.pos_enc.dropout) is BroadcastDropout and local.pos_enc.dropout.p == 0.1
        rope = _composed_encoder(self_attention_model="rope", **pre)
        assert type(rope.dropout_pre_encoder) is BroadcastDropout and rope.dropout_pre_encoder.p == 0.2
        assert type(_composed_encoder(self_attention_model="rope", dropout_pre_encoder=0.2).dropout_pre_encoder) is (
            torch.nn.Dropout
        )
        # a positional encoding with the option drops whole features of every sequence of its input
        encoding = RelPositionalEncoding(d_model=16, dropout_rate=0.5, max_len=64, dropout_broadcast=True).train()
        encoding.extend_pe(5, torch.device("cpu"), torch.float32)
        torch.manual_seed(0)
        out, _ = encoding(torch.ones(2, 5, 16))
        kept = out != 0
        assert torch.equal(kept, kept[:, :1].expand_as(kept)) and 0 < kept[0, 0].sum() < 16
        assert not torch.equal(kept[0, 0], kept[1, 0])
        assert type(RelPositionalEncoding(d_model=16, dropout_rate=0.5).dropout) is torch.nn.Dropout
        # a change of the attention model keeps the option from the config
        rel_pos._cfg = OmegaConf.create(
            {
                "d_model": 16,
                "n_heads": 2,
                "dropout": 0.1,
                "dropout_att": 0.0,
                "dropout_emb": 0.1,
                "dropout_pre_encoder": 0.2,
                "dropout_broadcast": True,
                "pos_emb_max_len": 5000,
            }
        )
        rel_pos.change_attention_model(att_context_size=[2, 2])
        assert type(rel_pos.pos_enc.dropout) is BroadcastDropout
        rel_pos.change_attention_model(self_attention_model="rope")
        assert type(rel_pos.dropout_pre_encoder) is BroadcastDropout and rel_pos.dropout_pre_encoder.p == 0.2

    @pytest.mark.unit
    @pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=pytest.mark.run_only_on("GPU"))])
    def test_module_draws_one_mask_per_sequence(self, device_type, monkeypatch):
        """Padded states get one mask per sequence over time, packed rows the mask of their sequence."""
        torch.manual_seed(0)
        kernel_calls = self._spy_on_the_kernel(monkeypatch)
        module = BroadcastDropout(0.5).to(device_type).train()
        assert repr(module) == "BroadcastDropout(p=0.5)"
        x = torch.ones(4, 7, 1000, device=device_type, requires_grad=True)
        out = module(x)
        kept = out != 0
        assert torch.equal(kept, kept[:, :1].expand_as(kept))
        assert not torch.equal(kept[0, 0], kept[3, 0])
        assert 0.4 < kept[:, 0].float().mean().item() < 0.6
        torch.testing.assert_close(out[kept], torch.full_like(out[kept], 2.0))
        out.sum().backward()
        assert torch.equal(x.grad != 0, kept) and torch.equal(x.grad[kept], torch.full_like(out[kept], 2.0))
        assert not torch.equal(module(x) != 0, kept)
        # sequence-packed states with their packing
        lengths = torch.tensor([4, 1, 0, 6], device=device_type)
        context = PackedAttentionContext.from_lengths(lengths)
        packed = torch.ones(11, 1000, device=device_type, dtype=torch.bfloat16, requires_grad=True)
        out = module(packed, context)
        assert out.dtype == torch.bfloat16 and set(out.unique().tolist()) == {0.0, 2.0}
        kept = (out != 0).split(lengths.tolist())
        assert all(torch.equal(rows, rows[:1].expand_as(rows)) for rows in kept)
        assert not torch.equal(kept[0][0], kept[3][0])
        out.float().sum().backward()
        assert torch.equal(packed.grad != 0, out != 0)
        # the kernel applied the three masks on CUDA, with the packing of the packed states
        if device_type == "cuda" and TRITON_AVAILABLE:
            assert [call["num_sequences"] for call in kernel_calls] == [None, None, 4]
            assert kernel_calls[-1]["sequence_ids"] is context.sequence_ids
        else:
            assert not kernel_calls
        # the same refusals on both devices
        with pytest.raises(ValueError, match="packing context"):
            module(torch.ones(11, 1000, device=device_type))
        with pytest.raises(ValueError, match="packing context of 11 tokens"):
            module(torch.ones(5, 1000, device=device_type), context)
        module.eval()
        assert module(x) is x and module(packed, context) is packed
        assert BroadcastDropout(0.0).train()(x) is x
        # a rate of one is torch's range, without the kernel
        assert (BroadcastDropout(1.0).to(device_type).train()(x) == 0).all()

    @pytest.mark.unit
    def test_option_is_keyword_only_and_leaves_the_positional_arguments(self):
        for module, following in ((ConformerEncoder, "stochastic_depth_drop_prob"), (ConformerLayer, "pos_bias_u")):
            parameters = inspect.signature(module.__init__).parameters
            assert parameters["dropout_broadcast"].kind is inspect.Parameter.KEYWORD_ONLY
            names = list(parameters)
            assert names[names.index("dropout_att") + 1] == following
        # a positional call written against the signature before the option
        u, v = torch.nn.Parameter(torch.zeros(2, 8)), torch.nn.Parameter(torch.ones(2, 8))
        layer = ConformerLayer(16, 32, 'rel_pos', 0, 1, False, 2, 3, 'layer_norm', None, 0.1, 0.0, u, v)
        assert layer.self_attn.pos_bias_u is u and layer.self_attn.pos_bias_v is v
        assert type(layer.dropout) is torch.nn.Dropout
        assert type(ConformerLayer(16, 32, dropout_broadcast=True).dropout) is BroadcastDropout

    @pytest.mark.unit
    def test_packed_forward_passes_the_packing_to_a_feed_forward_block_with_its_own_option(self):
        """The option bound in the feed-forward block alone, the layers' own dropouts per element."""
        torch.manual_seed(0)
        feed_forward = functools.partial(ConformerFeedForward, dropout_broadcast=True)
        encoder = _packed_encoder(dropout=0.3, feed_forward=feed_forward).train()
        assert type(encoder.layers[0].dropout) is torch.nn.Dropout
        assert type(encoder.layers[0].feed_forward1.dropout) is BroadcastDropout
        lengths = torch.tensor([40, 25])
        features = _packed_test_features(lengths, dtype=torch.float32, device="cpu")
        captured = []
        encoder.layers[0].feed_forward1.dropout.register_forward_hook(
            lambda module, args, out: captured.append((args[0], out))
        )
        packed = encoder.forward_sequence_packed(features, lengths)
        assert torch.isfinite(packed.data).all()
        ((hidden, out),) = captured
        kept = [
            (rows != 0)[inputs.ne(0).all(1)]
            for inputs, rows in zip(hidden.split(packed.lengths.tolist()), out.split(packed.lengths.tolist()))
        ]
        assert all(torch.equal(rows, rows[:1].expand_as(rows)) for rows in kept)
        assert not torch.equal(kept[0][0], kept[1][0])

        # with the encoder's option, or its own, a block takes the packing wherever it holds its dropout;
        # without them a block without the argument keeps working
        class Wrapped(torch.nn.Module):
            def __init__(self, d_model, d_ff, dropout, use_bias=True, dropout_broadcast=False):
                super().__init__()
                self.inner = ConformerFeedForward(d_model, d_ff, dropout, dropout_broadcast=dropout_broadcast)

            def forward(self, x, context=None):
                return self.inner(x, context=context)

        class StatesOnly(ConformerFeedForward):
            def forward(self, x):
                return super().forward(x)

        wrapped = _packed_encoder(dropout=0.3, dropout_broadcast=True, feed_forward=Wrapped).train()
        assert torch.isfinite(wrapped.forward_sequence_packed(features, lengths).data).all()
        feed_forward = functools.partial(Wrapped, dropout_broadcast=True)
        wrapped = _packed_encoder(dropout=0.3, feed_forward=feed_forward).train()
        assert torch.isfinite(wrapped.forward_sequence_packed(features, lengths).data).all()
        states_only = _packed_encoder(dropout=0.3, feed_forward=StatesOnly).train()
        assert torch.isfinite(states_only.forward_sequence_packed(features, lengths).data).all()
        # with the option such a block runs padded, and the packed forward names what it lacks
        states_only = _packed_encoder(dropout=0.3, dropout_broadcast=True, feed_forward=StatesOnly).train()
        out, _ = states_only(audio_signal=features, length=lengths)
        assert torch.isfinite(out).all()
        with pytest.raises(TypeError, match=r"StatesOnly.forward\(\) got an unexpected keyword argument 'context'"):
            states_only.forward_sequence_packed(features, lengths)

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.parametrize("dropout_broadcast", [False, True])
    def test_feed_forward_respects_a_dropout_in_evaluation(self, dropout_broadcast):
        torch.manual_seed(0)
        module = ConformerFeedForward(16, 64, 0.5, dropout_broadcast=dropout_broadcast).cuda().train()
        x = torch.randn(4, 50, 16, device="cuda")
        hidden = module.linear1(x)
        assert module._fused_activation(hidden) == ("silu" if TRITON_AVAILABLE else None)
        module.dropout.eval()
        assert module._fused_activation(hidden) is None
        assert torch.equal(module(x), module.linear2(module.activation(hidden)))

    @pytest.mark.unit
    @pytest.mark.parametrize("packed", [False, True])
    def test_bfloat16_states_on_cpu_are_scaled_in_float32(self, packed):
        # in bfloat16 the scale 1 / (1 - p) would round, 1 / 0.9 to 1.109375
        torch.manual_seed(0)
        p = 0.1
        module = BroadcastDropout(p).train()
        if packed:
            context = PackedAttentionContext.from_lengths(torch.tensor([30, 20]))
            x = (torch.rand(50, 64) + 0.5).to(torch.bfloat16)
            out = module(x, context)
        else:
            x = (torch.rand(4, 50, 64) + 0.5).to(torch.bfloat16)
            out = module(x)
        assert out.dtype == torch.bfloat16
        kept = out != 0
        assert 0.75 < kept.float().mean().item() < 0.99
        scaled = (x.float() * (1.0 / (1.0 - p))).to(torch.bfloat16)
        assert torch.equal(out, torch.where(kept, scaled, 0.0))
        assert not torch.equal(scaled, x * torch.tensor(1.0 / (1.0 - p), dtype=torch.bfloat16))

    @pytest.mark.unit
    def test_feed_forward_on_cpu_runs_the_modules_with_the_broadcast_mask(self):
        torch.manual_seed(0)
        module = ConformerFeedForward(16, 32, 0.5, activation="squared_relu", dropout_broadcast=True).train()
        x = torch.randn(3, 7, 16)
        torch.manual_seed(1)
        out = module(x)
        torch.manual_seed(1)
        expected = module.linear2(module.dropout(module.activation(module.linear1(x))))
        torch.testing.assert_close(out, expected)
        context = PackedAttentionContext.from_lengths(torch.tensor([5, 6]))
        packed = torch.randn(11, 16)
        torch.manual_seed(2)
        out = module(packed, context=context)
        torch.manual_seed(2)
        expected = module.linear2(module.dropout(module.activation(module.linear1(packed)), context))
        torch.testing.assert_close(out, expected)
        with pytest.raises(ValueError, match="packing context"):
            module(packed)

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton")
    def test_feed_forward_fuses_with_the_broadcast_mask(self, monkeypatch):
        from nemo.collections.asr.parts.triton.activation_dropout import activation_dropout_mask

        torch.manual_seed(0)
        module = ConformerFeedForward(16, 64, 0.5, activation="squared_relu", dropout_broadcast=True).cuda().train()
        x = torch.randn(4, 50, 16, device="cuda")
        assert module._fused_activation(module.linear1(x)) == "squared_relu"
        calls = []
        fused = conformer_modules.activation_dropout_linear

        def spy(*args, **kwargs):
            calls.append(kwargs)
            return fused(*args, **kwargs)

        monkeypatch.setattr(conformer_modules, "activation_dropout_linear", spy)
        out = module(x)
        assert calls == [{"broadcast": True, "sequence_ids": None, "num_sequences": None}] and out.shape == (4, 50, 16)
        context = PackedAttentionContext.from_lengths(torch.tensor([5, 6], device="cuda"))
        packed_out = module(torch.randn(11, 16, device="cuda"), context=context)
        assert packed_out.shape == (11, 16) and calls[-1]["num_sequences"] == 2
        assert calls[-1]["sequence_ids"] is context.sequence_ids
        with pytest.raises(ValueError, match="padded states"):
            module(torch.randn(11, 16, device="cuda"))
        # the training form: packed states under bfloat16 autocast, forward and backward through the fused path
        packed = torch.randn(11, 16, device="cuda", requires_grad=True)
        seed = torch.tensor([21], dtype=torch.int32, device="cuda")
        monkeypatch.setattr(conformer_modules, "activation_dropout_linear", functools.partial(fused, seed=seed))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            packed_out = module(packed, context=context)
            hidden = module.linear1(packed)
        assert packed_out.dtype == torch.bfloat16
        # the value: the modules under the kernel's mask of the rows' sequences
        keep = activation_dropout_mask((2, 64), 0.5, seed, packed.device)[context.sequence_ids]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            expected = module.linear2(
                torch.where(keep, module.activation(hidden.float()) / 0.5, 0.0).to(torch.bfloat16)
            )
        torch.testing.assert_close(packed_out.float(), expected.float(), rtol=2e-2, atol=2e-2)
        packed_out.float().sum().backward()
        assert packed.grad.dtype == torch.float32 and torch.isfinite(packed.grad).all()
        assert all(torch.isfinite(p.grad).all() for p in module.parameters())
        monkeypatch.setattr(conformer_modules, "activation_dropout_linear", fused)
        # the expectation over draws is the evaluation output, as with the per-element mask
        module.eval()
        with torch.no_grad():
            expected = module(x)
            module.train()
            draws = torch.stack([module(x) for _ in range(1000)])
        torch.testing.assert_close(draws.mean(0), expected, atol=0.1, rtol=0.0)
        assert not torch.equal(draws[0], draws[1])

    @pytest.mark.unit
    @pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=pytest.mark.run_only_on("GPU"))])
    def test_packed_forward_passes_the_packing_to_the_dropouts(self, device_type):
        """The packed encoder forward with the option gives every token the mask of its sequence."""
        torch.manual_seed(0)
        encoder = _packed_encoder(dropout=0.3, dropout_pre_encoder=0.2, dropout_broadcast=True).to(device_type).train()
        lengths = torch.tensor([40, 25, 61], device=device_type)
        features = _packed_test_features(lengths, dtype=torch.float32, device=device_type)
        captured = []
        encoder.layers[0].dropout.register_forward_hook(lambda module, args, out: captured.append((args[0], out)))
        packed = encoder.forward_sequence_packed(features, lengths)
        assert len(captured) == 4 and torch.isfinite(packed.data).all()
        for branch, out in captured:
            # the zero pattern of the rows with nonzero inputs (a zero frame stays zero under any mask)
            kept = [
                (rows != 0)[inputs.ne(0).all(1)]
                for inputs, rows in zip(branch.split(packed.lengths.tolist()), out.split(packed.lengths.tolist()))
            ]
            assert all(torch.equal(rows, rows[:1].expand_as(rows)) for rows in kept)
            assert not torch.equal(kept[0][0], kept[2][0])
        packed.data.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder.parameters())
        # the default stays per token
        plain = _packed_encoder(dropout=0.3, dropout_pre_encoder=0.2).to(device_type).train()
        captured.clear()
        plain.layers[0].dropout.register_forward_hook(lambda module, args, out: captured.append((args[0], out)))
        plain.forward_sequence_packed(features, lengths)
        kept = captured[0][1] != 0
        assert not torch.equal(kept[:1].expand_as(kept), kept)

    @pytest.mark.unit
    @pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=pytest.mark.run_only_on("GPU"))])
    @pytest.mark.parametrize("reduction", ["pooling", "striding"])
    def test_packed_forward_passes_the_reduced_packing_after_a_reduction_layer(self, device_type, reduction):
        """The layers after a reduction layer give every reduced token the mask of its sequence."""
        torch.manual_seed(0)
        encoder = _packed_encoder(
            n_layers=2,
            dropout=0.3,
            dropout_pre_encoder=0.2,
            dropout_broadcast=True,
            reduction=reduction,
            reduction_position=0,
            reduction_factor=2,
        )
        encoder = encoder.to(device_type).train()
        lengths = torch.tensor([40, 25, 61], device=device_type)
        features = _packed_test_features(lengths, dtype=torch.float32, device=device_type)
        captured = []
        encoder.layers[1].dropout.register_forward_hook(lambda module, args, out: captured.append((args[0], out)))
        packed = encoder.forward_sequence_packed(features, lengths)
        assert len(captured) == 4 and torch.isfinite(packed.data).all()
        reduced = packed.lengths.tolist()
        for branch, out in captured:
            assert out.shape[0] == sum(reduced)
            kept = [
                (rows != 0)[inputs.ne(0).all(1)] for inputs, rows in zip(branch.split(reduced), out.split(reduced))
            ]
            assert all(torch.equal(rows, rows[:1].expand_as(rows)) for rows in kept)
            assert not torch.equal(kept[0][0], kept[2][0])
        packed.data.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder.parameters())

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.unit
    @pytest.mark.parametrize("attention", ["rel_pos", "abs_pos", "rope", "rel_pos_local_attn"])
    def test_encoder_trains_with_the_option(self, attention, monkeypatch):
        torch.manual_seed(0)
        kernel_calls = self._spy_on_the_kernel(monkeypatch)
        options = dict(att_context_size=[2, 2]) if attention == "rel_pos_local_attn" else {}
        encoder = _composed_encoder(
            dropout=0.1, dropout_pre_encoder=0.1, dropout_broadcast=True, self_attention_model=attention, **options
        )
        encoder.cuda().train()
        features = torch.randn(2, 8, 40, device="cuda")
        lengths = torch.tensor([40, 25], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            states, _ = encoder(audio_signal=features, length=lengths)
        states.float().sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder.parameters())
        # the pre-encoder dropout and the four residual dropouts of each of the two layers;
        # the feed-forward dropouts run in their fused kernel
        assert len(kernel_calls) == (9 if TRITON_AVAILABLE else 0)


def _composed_encoder(**overrides):
    options = dict(
        feat_in=8,
        n_layers=2,
        d_model=16,
        n_heads=2,
        subsampling_factor=8,  # overridden by the block's own factor
        xscaling=False,
        dropout=0.0,
        dropout_pre_encoder=0.0,
        dropout_emb=0.0,
        pre_encode=functools.partial(
            ConvSubsampling, subsampling="dw_striding", subsampling_factor=4, conv_channels=4
        ),
        feed_forward=functools.partial(ConformerFeedForward, activation="squared_relu", use_bias=False),
        conv=functools.partial(ConformerConvolution, kernel_size=4, norm_eps=1e-3),
        norm=functools.partial(torch.nn.LayerNorm, eps=1e-6),
    )
    options.update(overrides)
    return ConformerEncoder(**options).eval()


class TestConformerBlockComposition:
    """Configurable blocks: subsampling, feed-forward, convolution, attention and norm."""

    @pytest.mark.unit
    def test_blocks_from_partials(self):
        encoder = _composed_encoder()
        assert isinstance(encoder.pre_encode, ConvSubsampling) and encoder.subsampling_factor == 4
        assert encoder.pre_encode._feat_in == 8 and encoder.pre_encode._feat_out == 16
        layer = encoder.layers[0]
        assert layer.feed_forward1.linear1.bias is None and layer.feed_forward2.linear2.bias is None
        assert type(layer.feed_forward1.activation).__name__ == "SquaredReLU"
        assert layer.conv.depthwise_conv.kernel_size == (4,)
        assert (layer.conv.depthwise_conv._left_padding, layer.conv.depthwise_conv._right_padding) == (1, 2)
        assert layer.conv.batch_norm.eps == 1e-3
        assert layer.norm_out.eps == 1e-6 and layer.norm_feed_forward1.eps == 1e-6 and layer.norm_conv.eps == 1e-6
        # the encoder follows the conv block's kernel for its streaming context
        assert encoder.conv_kernel_size == 4 and list(encoder.conv_context_size) == [1, 2]
        # attention keeps the bias: use_bias is the layer's default, the blocks only change their own arguments
        assert layer.self_attn.linear_q.bias is not None

    @pytest.mark.unit
    @pytest.mark.parametrize("kernel_size", [4, 32])
    def test_even_kernel_padding_invariance(self, kernel_size):
        torch.manual_seed(0)
        encoder = _composed_encoder(conv=functools.partial(ConformerConvolution, kernel_size=kernel_size))
        features = torch.randn(2, 8, 40)
        lengths = torch.tensor([40, 25])
        with torch.no_grad():
            states, out_lengths = encoder(audio_signal=features, length=lengths)
            alone, alone_lengths = encoder(audio_signal=features[1:, :, :25], length=lengths[1:])
        assert states.shape == (2, 16, 10) and out_lengths.tolist() == [10, 7] and alone_lengths.tolist() == [7]
        torch.testing.assert_close(states[1, :, :7], alone[0, :, :7], atol=1e-5, rtol=1e-5)

    @pytest.mark.unit
    def test_blocks_from_hydra_sections(self):
        config = DictConfig(
            {
                "_target_": "nemo.collections.asr.modules.ConformerEncoder",
                "feat_in": 8,
                "n_layers": 1,
                "d_model": 16,
                "n_heads": 2,
                "subsampling_conv_channels": 4,
                "feed_forward": {
                    "_target_": "nemo.collections.asr.parts.submodules.conformer_modules.ConformerFeedForward",
                    "_partial_": True,
                    "activation": "gelu",
                },
                "conv": {
                    "_target_": "nemo.collections.asr.parts.submodules.conformer_modules.ConformerConvolution",
                    "_partial_": True,
                    "kernel_size": 8,
                    "norm_type": "layer_norm",
                },
                "norm": {"_target_": "torch.nn.LayerNorm", "_partial_": True, "eps": 1e-6},
            }
        )
        encoder = ConformerEncoder.from_config_dict(config)
        layer = encoder.layers[0]
        assert isinstance(layer.feed_forward1.activation, torch.nn.GELU)
        assert layer.conv.depthwise_conv.kernel_size == (8,) and isinstance(layer.conv.batch_norm, torch.nn.LayerNorm)
        assert (layer.conv.depthwise_conv._left_padding, layer.conv.depthwise_conv._right_padding) == (3, 4)
        assert layer.norm_out.eps == 1e-6 and list(encoder.conv_context_size) == [3, 4]
        # the section's partial survives the round trip through the module's config
        assert encoder.to_config_dict()["conv"]["kernel_size"] == 8

    @pytest.mark.unit
    def test_attention_block(self):
        encoder = _composed_encoder(self_attn=functools.partial(RelPositionMultiHeadAttention, use_bias=False))
        assert encoder.layers[0].self_attn.linear_q.bias is None
        assert encoder.layers[0].self_attn.h == 2

    @pytest.mark.unit
    def test_conv_block_context_reaches_the_encoder(self):
        # a block that sets its own context: the encoder's streaming caches follow it, not the kernel option
        encoder = _composed_encoder(
            conv=functools.partial(ConformerConvolution, kernel_size=4, conv_context_size=[3, 0])
        )
        assert encoder.conv_kernel_size == 4 and list(encoder.conv_context_size) == [3, 0]
        assert list(encoder.layers[0].conv.conv_context_size) == [3, 0]
        _, cache_last_time, _ = encoder.get_initial_cache_state(batch_size=1)
        assert cache_last_time.shape == (2, 1, 16, 3)
        causal = _composed_encoder(
            conv=functools.partial(ConformerConvolution, kernel_size=4, conv_context_size="causal")
        )
        assert list(causal.conv_context_size) == [3, 0]
        with pytest.raises(ValueError, match="conv_context_size"):
            ConformerConvolution(d_model=16, kernel_size=4, conv_context_size=[1, 1])

    @pytest.mark.unit
    def test_callable_conv_block_context_reaches_the_encoder(self):
        # a plain callable binds nothing visibly, so the encoder reads the context from the module it built
        def causal4(**kwargs):
            kwargs.update(kernel_size=4, conv_context_size=[3, 0])
            return ConformerConvolution(**kwargs)

        encoder = _composed_encoder(conv=causal4, att_context_size=[2, 0])
        assert encoder.conv_kernel_size == 4 and list(encoder.conv_context_size) == [3, 0]
        cache_last_channel, cache_last_time, cache_len = encoder.get_initial_cache_state(batch_size=1)
        assert cache_last_time.shape == (2, 1, 16, 3)
        out, out_len, _, cache_last_time, _ = encoder(
            audio_signal=torch.randn(1, 20, 16),
            length=torch.tensor([20]),
            cache_last_channel=cache_last_channel,
            cache_last_time=cache_last_time,
            cache_last_channel_len=cache_len,
            bypass_pre_encode=True,
        )
        assert out.shape == (1, 16, 20) and out_len.tolist() == [20] and cache_last_time.shape == (2, 1, 16, 3)

    @pytest.mark.unit
    def test_integer_conv_context_size_is_symmetric_padding(self):
        # the form the module accepted before the kernel check: one integer for both sides
        conv = ConformerConvolution(d_model=16, kernel_size=5, conv_context_size=2)
        assert conv.conv_context_size == [2, 2]
        assert (conv.depthwise_conv._left_padding, conv.depthwise_conv._right_padding) == (2, 2)
        assert conv(torch.randn(2, 10, 16)).shape == (2, 10, 16)
        layer = ConformerLayer(d_model=16, d_ff=32, conv_kernel_size=5, conv_context_size=2)
        assert layer.conv.conv_context_size == [2, 2]
        with pytest.raises(ValueError, match="conv_context_size"):
            ConformerConvolution(d_model=16, kernel_size=4, conv_context_size=2)

    @pytest.mark.unit
    def test_change_attention_model_keeps_the_attention_block(self):
        encoder = _composed_encoder(self_attn=functools.partial(RelPositionMultiHeadAttention, use_bias=False))
        encoder._cfg = OmegaConf.create(
            {
                "d_model": 16,
                "n_heads": 2,
                "dropout": 0.0,
                "dropout_att": 0.0,
                "dropout_emb": 0.0,
                "pos_emb_max_len": 5000,
            }
        )
        encoder.change_attention_model(att_context_size=[2, 2])
        attention = encoder.layers[0].self_attn
        assert type(attention) is RelPositionMultiHeadAttention and attention.linear_q.bias is None
        assert attention._max_cache_len == 2
        # the stored block fixes the class, so a new attention model needs a block of its own
        with pytest.raises(ValueError, match="self_attn block"):
            encoder.change_attention_model(self_attention_model="abs_pos")
        # a partial has no config form, so it replaces the block only without a config update
        replacement = functools.partial(MultiHeadAttention, use_bias=False)
        with pytest.raises(ValueError, match="config form"):
            encoder.change_attention_model(self_attention_model="abs_pos", self_attn=replacement)
        encoder.change_attention_model(self_attention_model="abs_pos", self_attn=replacement, update_config=False)
        assert type(encoder.layers[0].self_attn) is MultiHeadAttention
        assert encoder.layers[0].self_attn.linear_q.bias is None
        # the replacement is the active block now: a context-only change rebuilds from it
        encoder.change_attention_model(att_context_size=[2, 2])
        for layer in encoder.layers:
            assert type(layer.self_attn) is MultiHeadAttention and layer.self_attn.linear_q.bias is None
            assert layer.self_attn._max_cache_len == 2

    @pytest.mark.unit
    def test_change_attention_model_persists_a_section_replacement(self):
        attention = "nemo.collections.asr.parts.submodules.multi_head_attention."
        config = DictConfig(
            {
                "_target_": "nemo.collections.asr.modules.ConformerEncoder",
                "feat_in": 8,
                "n_layers": 2,
                "d_model": 16,
                "n_heads": 2,
                "subsampling_conv_channels": 4,
                "dropout": 0.0,
                "dropout_att": 0.0,
                "dropout_emb": 0.0,
                "pos_emb_max_len": 64,
                "self_attn": {
                    "_target_": attention + "RelPositionMultiHeadAttention",
                    "_partial_": True,
                    "use_bias": False,
                },
            }
        )
        encoder = ConformerEncoder.from_config_dict(config).eval()
        encoder.change_attention_model(
            self_attention_model="abs_pos",
            self_attn={"_target_": attention + "MultiHeadAttention", "_partial_": True, "use_bias": False},
        )
        encoder.change_attention_model(att_context_size=[2, 2])
        for layer in encoder.layers:
            assert type(layer.self_attn) is MultiHeadAttention and layer.self_attn.linear_q.bias is None
        saved = encoder.to_config_dict()
        assert saved["self_attention_model"] == "abs_pos" and saved["self_attn"]["_target_"].endswith(
            ".MultiHeadAttention"
        )
        # the saved config rebuilds the replaced attention, and the weights fit it
        rebuilt = ConformerEncoder.from_config_dict(saved).eval()
        assert (
            type(rebuilt.layers[0].self_attn) is MultiHeadAttention
            and rebuilt.layers[0].self_attn.linear_q.bias is None
        )
        rebuilt.load_state_dict(encoder.state_dict(), strict=True)
        signal, length = torch.randn(1, 8, 40), torch.tensor([40])
        torch.testing.assert_close(
            rebuilt(audio_signal=signal, length=length)[0], encoder(audio_signal=signal, length=length)[0]
        )

    @pytest.mark.unit
    def test_defaults_unchanged(self):
        encoder = ConformerEncoder(feat_in=8, n_layers=1, d_model=16, n_heads=2, subsampling_conv_channels=4)
        layer = encoder.layers[0]
        assert type(layer.feed_forward1).__name__ == "ConformerFeedForward"
        assert type(layer.feed_forward1.activation).__name__ == "Swish"
        # an activation name resolves through the registry, where 'swish' is nn.SiLU like everywhere else in NeMo
        assert type(ConformerFeedForward(16, 32, 0.0, activation="swish").activation) is torch.nn.SiLU
        assert layer.feed_forward1.linear1.bias is not None
        assert type(layer.norm_out) is torch.nn.LayerNorm and layer.norm_out.eps == 1e-5
        assert layer.conv.batch_norm.eps == 1e-5
        assert (layer.conv.depthwise_conv._left_padding, layer.conv.depthwise_conv._right_padding) == (15, 15)
        assert list(encoder.conv_context_size) == [15, 15]
        assert encoder.pre_encode.out.bias is not None and encoder.subsampling_factor == 4
        # a standalone convolution module with an odd kernel keeps symmetric padding
        conv = ConformerConvolution(d_model=16, kernel_size=5)
        assert (conv.depthwise_conv._left_padding, conv.depthwise_conv._right_padding) == (2, 2)


class TestConformerConvolutionPointwise:
    """The pointwise convolutions run as linear() on a contiguous time-major input."""

    @pytest.mark.unit
    @pytest.mark.parametrize("norm_type", ["batch_norm", "layer_norm"])
    def test_pointwise_inputs_are_contiguous(self, norm_type, monkeypatch):
        linear = torch.nn.functional.linear
        inputs = []

        def recording_linear(x, weight, bias=None):
            inputs.append(x)
            return linear(x, weight, bias)

        monkeypatch.setattr(torch.nn.functional, "linear", recording_linear)
        conv = ConformerConvolution(d_model=16, kernel_size=5, norm_type=norm_type).eval()
        x = torch.randn(2, 7, 16)
        with torch.no_grad():
            out = conv(x)
        assert out.shape == x.shape
        assert len(inputs) == 2 and all(i.is_contiguous() for i in inputs)


class TestDefaultDeviceConstruction:
    """Parameters must follow the ambient default device, e.g. when a serving engine builds the model on GPU."""

    @pytest.mark.unit
    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA default device")
    @pytest.mark.parametrize("untie_biases", [False, True])
    def test_conformer_encoder_parameters_follow_default_device(self, untie_biases):
        with torch.device("cuda"):
            encoder = ConformerEncoder(
                feat_in=8, n_layers=2, d_model=8, n_heads=2, self_attention_model="rel_pos", untie_biases=untie_biases
            )
        misplaced = [name for name, p in encoder.named_parameters() if p.device.type != "cuda"]
        assert misplaced == []
        x = torch.randn(1, 8, 32, device="cuda")
        encoder(audio_signal=x, length=torch.tensor([32], device="cuda"))

    @pytest.mark.unit
    def test_rel_position_attention_parameters_follow_default_device(self):
        with torch.device("meta"):
            attn = RelPositionMultiHeadAttention(
                n_head=2, n_feat=8, dropout_rate=0.0, pos_bias_u=None, pos_bias_v=None
            )
        assert attn.pos_bias_u.device.type == "meta"
        assert attn.pos_bias_v.device.type == "meta"


_STRIDED_PRE_ENCODE = functools.partial(
    ConvSubsampling,
    subsampling="striding",
    subsampling_factor=6,
    conv_channels=[2, 3, 3],
    conv_strides=[1, 3, 2],
    freq_pools=[2, 1, 1],
    out_bias=False,
)
# the 10 % bf16 gradient bounds against the padded forward hold only without the fused first stage, which rounds once
_STRIDED_PRE_ENCODE_BF16_BOUND = functools.partial(_STRIDED_PRE_ENCODE, use_triton=False)


def _packed_encoder(**overrides):
    """A small Conformer with the strided subsampling block, an even conv kernel and no dropout."""
    options = dict(
        feat_in=8,
        n_layers=2,
        d_model=16,
        n_heads=2,
        subsampling_factor=6,
        xscaling=False,
        dropout=0.0,
        dropout_pre_encoder=0.0,
        dropout_emb=0.0,
        dropout_att=0.0,
        pre_encode=_STRIDED_PRE_ENCODE,
        feed_forward=functools.partial(ConformerFeedForward, activation="squared_relu", use_bias=False),
        conv=functools.partial(ConformerConvolution, kernel_size=4, norm_eps=1e-3),
        norm=functools.partial(torch.nn.LayerNorm, eps=1e-6),
    )
    options.update(overrides)
    return ConformerEncoder(**options)


def _packed_test_features(lengths, feat_in=8, dtype=torch.float64, device="cpu"):
    torch.manual_seed(0)
    return torch.randn(len(lengths), feat_in, int(max(lengths)), dtype=dtype, device=device)


def _valid_frames(padded_bdt, lengths):
    """Rows of a padded (B, D, T) encoder output inside the lengths, in packing order."""
    padded = padded_bdt.transpose(1, 2)
    mask = torch.arange(padded.shape[1], device=padded.device)[None, :] < lengths[:, None]
    return padded[mask]


def _fail(*args, **kwargs):
    raise AssertionError("this path must not run")


class TestPackedConformerConvolution:
    @pytest.mark.unit
    @pytest.mark.parametrize("kernel_size", [4, 31])
    def test_matches_padded_in_eval(self, kernel_size):
        torch.manual_seed(1)
        module = ConformerConvolution(d_model=6, kernel_size=kernel_size).double().eval()
        lengths = torch.tensor([9, 2, 40])
        padded_in = torch.randn(3, 40, 6, dtype=torch.float64, requires_grad=True)
        pad_mask = torch.arange(40)[None, :] >= lengths[:, None]
        padded_out = module(padded_in, pad_mask=pad_mask)
        packed_in = padded_in.detach().clone().requires_grad_()
        packed = pack_encoder_output(packed_in, lengths)
        packed_out = module.forward_packed(packed.data, packed_slot_layout(packed, gap=kernel_size - 1))
        valid = torch.arange(40)[None, :] < lengths[:, None]
        torch.testing.assert_close(packed_out, padded_out[valid])
        padded_out[valid].square().sum().backward()
        packed_out.square().sum().backward()
        torch.testing.assert_close(packed_in.grad[valid], padded_in.grad[valid])

    @pytest.mark.unit
    @pytest.mark.gpu
    @pytest.mark.skipif(not (torch.cuda.is_available() and TRITON_AVAILABLE), reason="requires CUDA and Triton")
    @pytest.mark.parametrize("autocast", [False, True])
    def test_kernel_matches_padded_without_a_gapped_copy(self, monkeypatch, autocast):
        """On CUDA with Triton the depthwise convolution runs the kernel over the token-flat rows:
        no slot layout is needed, no padded or gapped tensor forms,
        and the outputs and all gradients match the padded module (in float64) at the valid frames."""
        torch.manual_seed(2)
        module = ConformerConvolution(d_model=24, kernel_size=8).cuda().eval()
        reference = copy.deepcopy(module).double()
        lengths = torch.tensor([9, 2, 40, 0, 1], device="cuda")
        padded_in = torch.randn(5, 40, 24, device="cuda", dtype=torch.float64, requires_grad=True)
        valid = torch.arange(40, device="cuda")[None, :] < lengths[:, None]
        padded_out = reference(padded_in, pad_mask=~valid)
        padded_out[valid].square().sum().backward()

        packed_in = padded_in.detach().float().clone().requires_grad_()
        packed = pack_encoder_output(packed_in, lengths)
        context = packed_attention_module.PackedAttentionContext(packed)
        assert packed_depthwise_conv_kernel_available(packed.data)
        monkeypatch.setattr(PackedSlotLayout, "scatter", _fail)
        monkeypatch.setattr(torch.nn.functional, "pad", _fail)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            packed_out = module.forward_packed(packed.data, context=context)
        packed_out.float().square().sum().backward()
        tolerance = dict(rtol=3e-2, atol=3e-2) if autocast else dict(rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(packed_out.float(), padded_out[valid].float(), **tolerance)
        torch.testing.assert_close(packed_in.grad[valid], padded_in.grad[valid].float(), **tolerance)
        reference_grads = dict(reference.named_parameters())
        for name, parameter in module.named_parameters():
            torch.testing.assert_close(parameter.grad, reference_grads[name].grad.float(), msg=name, **tolerance)

    @pytest.mark.unit
    def test_without_the_kernel_the_gapped_layout_is_required(self):
        """Where the kernel does not run (here: float64 on the CPU) the module needs the gapped layout
        and ignores the context."""
        torch.manual_seed(3)
        module = ConformerConvolution(d_model=6, kernel_size=4).double().eval()
        lengths = torch.tensor([3, 5])
        packed = pack_encoder_output(torch.randn(2, 5, 6, dtype=torch.float64), lengths)
        context = packed_attention_module.PackedAttentionContext(packed)
        with pytest.raises(ValueError, match="gapped layout"):
            module.forward_packed(packed.data, context=context)
        layout = packed_slot_layout(packed, gap=3)
        torch.testing.assert_close(
            module.forward_packed(packed.data, layout, context=context), module.forward_packed(packed.data, layout)
        )


class _TwoArgumentConv(ConformerConvolution):
    """A block with the earlier ``forward_packed(x, layout)`` signature."""

    def forward_packed(self, x, layout):
        return super().forward_packed(x, layout)


class _TwoArgumentConvNamedContext(ConformerConvolution):
    """The earlier signature with the layout parameter named ``context``."""

    def forward_packed(self, x, context):
        return super().forward_packed(x, context)


class _TwoArgumentConvPositionalOnlyContext(ConformerConvolution):
    """The earlier signature with a third, positional-only parameter named ``context``."""

    def forward_packed(self, x, layout, context=None, /):
        return super().forward_packed(x, layout)


class TestPackedConformerEncoder:
    """forward_sequence_packed against forward at the valid frames, for the three attention types."""

    @pytest.mark.unit
    @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
    @pytest.mark.parametrize(
        "block", [_TwoArgumentConv, _TwoArgumentConvNamedContext, _TwoArgumentConvPositionalOnlyContext]
    )
    def test_conv_block_without_the_context_argument(self, device, block):
        """A block whose ``forward_packed`` cannot take ``context`` by keyword runs over the gapped layout,
        with the outputs and gradients of the built-in block."""
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        dtype = torch.float64 if device == "cpu" else torch.float32
        tolerance = dict(rtol=1e-4, atol=1e-5) if device == "cuda" else {}
        torch.manual_seed(5)
        encoder = _packed_encoder().to(device=device, dtype=dtype).eval()
        prior = _packed_encoder(conv=functools.partial(block, kernel_size=4, norm_eps=1e-3))
        prior = prior.to(device=device, dtype=dtype).eval()
        prior.load_state_dict(encoder.state_dict())
        assert not prior.layers[0].conv_takes_packed_context and encoder.layers[0].conv_takes_packed_context
        lengths = torch.tensor([50, 7, 31], device=device)
        features = _packed_test_features(lengths.cpu(), dtype=dtype, device=device)
        out = encoder.forward_sequence_packed(features, lengths).data
        prior_out = prior.forward_sequence_packed(features, lengths).data
        torch.testing.assert_close(prior_out, out, **tolerance)
        out.square().mean().backward()
        prior_out.square().mean().backward()
        grads = dict(encoder.named_parameters())
        for name, parameter in prior.named_parameters():
            torch.testing.assert_close(parameter.grad, grads[name].grad, msg=name, **tolerance)

    @pytest.mark.unit
    @pytest.mark.parametrize("self_attention_model", ["rel_pos", "abs_pos", "rope"])
    def test_matches_padded_in_eval(self, self_attention_model):
        torch.manual_seed(3)
        encoder = _packed_encoder(self_attention_model=self_attention_model).double().eval()
        lengths = torch.tensor([50, 7, 31, 1])
        features = _packed_test_features(lengths)
        padded_out, padded_lengths = encoder(audio_signal=features, length=lengths)
        packed = encoder.forward_sequence_packed(features, lengths)
        assert isinstance(packed, PackedEncoderActivations)
        assert packed.lengths.tolist() == padded_lengths.tolist()
        torch.testing.assert_close(packed.data, _valid_frames(padded_out, padded_lengths))
        torch.testing.assert_close(
            unpack_encoder_output(packed, total_length=padded_out.shape[-1]).transpose(1, 2),
            padded_out * (torch.arange(padded_out.shape[-1])[None, None, :] < padded_lengths[:, None, None]),
        )

    @pytest.mark.unit
    def test_parameter_gradients_match_padded(self):
        torch.manual_seed(4)
        padded_encoder = _packed_encoder().double().eval()
        packed_encoder = copy.deepcopy(padded_encoder)
        lengths = torch.tensor([50, 7, 31])
        features = _packed_test_features(lengths)
        padded_out, padded_lengths = padded_encoder(audio_signal=features, length=lengths)
        _valid_frames(padded_out, padded_lengths).square().mean().backward()
        packed_encoder.forward_sequence_packed(features, lengths).data.square().mean().backward()
        padded_grads = dict(padded_encoder.named_parameters())
        for name, parameter in packed_encoder.named_parameters():
            torch.testing.assert_close(parameter.grad, padded_grads[name].grad, msg=name)

    @pytest.mark.unit
    def test_accepts_packed_features_and_pre_encoded_states(self):
        torch.manual_seed(5)
        encoder = _packed_encoder().double().eval()
        lengths = torch.tensor([20, 13])
        features = _packed_test_features(lengths)
        from_padded = encoder.forward_sequence_packed(features, lengths)
        from_packed = encoder.forward_sequence_packed(pack_encoder_output(features.transpose(1, 2), lengths))
        torch.testing.assert_close(from_packed.data, from_padded.data)
        states = torch.randn(2, 5, 16, dtype=torch.float64)
        state_lengths = torch.tensor([5, 2])
        padded_out, _ = encoder(audio_signal=states, length=state_lengths, bypass_pre_encode=True)
        packed_out = encoder.forward_sequence_packed(states, state_lengths, bypass_pre_encode=True)
        torch.testing.assert_close(packed_out.data, _valid_frames(padded_out, state_lengths))
        with pytest.raises(ValueError, match="length must match"):
            encoder.forward_sequence_packed(pack_encoder_output(features.transpose(1, 2), lengths), lengths - 1)

    @pytest.mark.unit
    def test_output_padding_is_zero_whatever_the_input_padding(self):
        """Normalized packed features carry a (B, feat_in) padding tensor; the encoder output pads with zeros."""
        torch.manual_seed(5)
        lengths = torch.tensor([4, 2])
        for encoder, width in ((_packed_encoder(pre_encode=None, subsampling_factor=1), 8), (_packed_encoder(), 8)):
            encoder = encoder.double().eval()
            features = pack_encoder_output(torch.randn(2, 4, width, dtype=torch.float64), lengths)
            features = PackedEncoderActivations(
                features.data,
                features.lengths,
                features.cu_seqlens,
                features.max_seqlen,
                padding_value=torch.full((2, width), 7.0, dtype=torch.float64),
            )
            out = encoder.forward_sequence_packed(features)
            assert out.padding_value == 0.0
            unpacked = unpack_encoder_output(out)
            assert unpacked.shape == (2, int(out.lengths.max()), 16)
            assert torch.equal(unpacked[1, out.lengths[1] :], torch.zeros_like(unpacked[1, out.lengths[1] :]))
        states = torch.randn(2, 5, 16, dtype=torch.float64)
        packed_states = pack_encoder_output(states, torch.tensor([5, 2]))
        packed_states = PackedEncoderActivations(
            packed_states.data,
            packed_states.lengths,
            packed_states.cu_seqlens,
            packed_states.max_seqlen,
            padding_value=torch.full((2, 16), 7.0, dtype=torch.float64),
        )
        out = encoder.forward_sequence_packed(packed_states, bypass_pre_encode=True)
        assert out.padding_value == 0.0 and torch.equal(unpack_encoder_output(out)[1, 2:], torch.zeros(3, 16).double())

    @pytest.mark.unit
    def test_activation_checkpoint_wrappers_run_packed(self):
        """SpeechLM's activation checkpointing wraps the frontend and the layers; the packed path keeps both.

        The wrapped layer's packed forward runs once in the forward and once more in the backward (the recompute),
        and outputs, lengths and gradients equal the unwrapped encoder's.
        """
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

        torch.manual_seed(5)
        lengths = torch.tensor([20, 13])
        features = _packed_test_features(lengths).requires_grad_()
        plain = _packed_encoder().double().eval()
        wrapped = copy.deepcopy(plain)
        wrapped.pre_encode = checkpoint_wrapper(wrapped.pre_encode)
        for index in range(len(wrapped.layers)):
            wrapped.layers[index] = checkpoint_wrapper(wrapped.layers[index])
        calls = []
        layer = wrapped.layers[0]._checkpoint_wrapped_module
        layer_forward_packed = layer.forward_packed

        def counting_forward_packed(*args, **kwargs):
            calls.append(1)
            return layer_forward_packed(*args, **kwargs)

        layer.forward_packed = counting_forward_packed

        reference = plain.forward_sequence_packed(features, lengths)
        wrapped_features = features.detach().clone().requires_grad_()
        out = wrapped.forward_sequence_packed(wrapped_features, lengths)
        torch.testing.assert_close(out.data, reference.data)
        assert out.lengths.tolist() == reference.lengths.tolist()
        reference.data.square().sum().backward()
        out.data.square().sum().backward()
        torch.testing.assert_close(wrapped_features.grad, features.grad)
        for (name, parameter), (_, wrapped_parameter) in zip(plain.named_parameters(), wrapped.named_parameters()):
            torch.testing.assert_close(wrapped_parameter.grad, parameter.grad, msg=name)
        assert len(calls) == 2

    @pytest.mark.unit
    def test_batch_norm_training_semantics(self):
        """Training-mode BatchNorm agrees with the padded forward, with and without padding, as LayerNorm does."""
        torch.manual_seed(6)
        encoder = _packed_encoder().double().train()
        uneven = torch.tensor([50, 7, 31])
        features = _packed_test_features(uneven)
        padded_out, padded_lengths = encoder(audio_signal=features, length=uneven)
        packed = encoder.forward_sequence_packed(features, uneven)
        torch.testing.assert_close(packed.data, _valid_frames(padded_out, padded_lengths))

        even = torch.tensor([50, 50, 50])
        padded_out, padded_lengths = encoder(audio_signal=features, length=even)
        packed = encoder.forward_sequence_packed(features, even)
        torch.testing.assert_close(packed.data, _valid_frames(padded_out, padded_lengths))

        layer_norm_encoder = (
            _packed_encoder(conv=functools.partial(ConformerConvolution, kernel_size=4, norm_type="layer_norm"))
            .double()
            .train()
        )
        padded_out, padded_lengths = layer_norm_encoder(audio_signal=features, length=uneven)
        packed = layer_norm_encoder.forward_sequence_packed(features, uneven)
        torch.testing.assert_close(packed.data, _valid_frames(padded_out, padded_lengths))

    @pytest.mark.unit
    def test_empty_batch_runs_through_the_encoder(self):
        """A rank whose share of a batch is empty gets an empty output and a zero gradient for every parameter.

        The empty paths of the frontend and the attention alone did not carry the batch through the layers:
        the depthwise convolution cannot run over the empty slot layout and now skips it.
        The running statistics and the batch counter of the batch normalization stay untouched in training mode.
        """
        default_encoder = ConformerEncoder(
            feat_in=8, n_layers=1, d_model=16, n_heads=2, subsampling_factor=4, subsampling_conv_channels=4
        )
        for encoder in (_packed_encoder().double().train(), default_encoder.double().eval()):
            features = torch.empty(0, 8, 0, dtype=torch.float64, requires_grad=True)
            out = encoder.forward_sequence_packed(features, torch.empty(0, dtype=torch.long))
            assert out.data.shape == (0, 16)
            assert out.lengths.tolist() == [] and out.cu_seqlens.tolist() == [0] and out.max_seqlen == 0
            out.data.sum().backward()
            assert features.grad is not None and features.grad.shape == features.shape
            for name, parameter in encoder.named_parameters():
                assert parameter.grad is not None and not parameter.grad.any(), name
            for name, buffer in encoder.named_buffers():
                if name.endswith("running_mean"):
                    assert not buffer.any(), name
                elif name.endswith("running_var"):
                    assert torch.equal(buffer, torch.ones_like(buffer)), name

    @pytest.mark.unit
    def test_single_valid_frame_in_training_normalizes_to_the_bias(self):
        """``BatchNorm1d`` refuses one value per channel in training; the packed convolution module defines it.

        Two input frames at the sixfold subsampling leave one valid frame (and an empty utterance beside it):
        the frame is normalized to the bias, the running statistics and the batch counter keep their values
        (one frame supplies no variance), and the step completes forward and backward with finite gradients.
        The padded forward of the same batch gives the same frame.
        """
        torch.manual_seed(7)
        encoder = _packed_encoder().double().train()
        lengths = torch.tensor([2, 0])
        features = _packed_test_features(lengths).requires_grad_()
        out = encoder.forward_sequence_packed(features, lengths)
        assert out.lengths.tolist() == [1, 0] and torch.isfinite(out.data).all()
        out.data.square().sum().backward()
        assert features.grad is not None and torch.isfinite(features.grad).all()
        for name, parameter in encoder.named_parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        for name, module in encoder.named_modules():
            if isinstance(module, torch.nn.BatchNorm1d):
                assert int(module.num_batches_tracked) == 0, name
                assert torch.equal(module.running_var, torch.ones_like(module.running_var)), name
                assert torch.equal(module.running_mean, torch.zeros_like(module.running_mean)), name
        padded_out, padded_lengths = encoder(audio_signal=features.detach(), length=lengths)
        assert padded_lengths.tolist() == [1, 0] and torch.isfinite(padded_out).all()

        conv = ConformerConvolution(d_model=6, kernel_size=4).double().train()
        torch.nn.init.normal_(conv.batch_norm.bias)
        frame = torch.randn(1, 6, dtype=torch.float64, requires_grad=True)
        normalized = masked_batch_norm(conv.batch_norm, frame, valid=None)
        torch.testing.assert_close(normalized.detach(), conv.batch_norm.bias.detach()[None])
        assert torch.equal(conv.batch_norm.running_mean, torch.zeros(6, dtype=torch.float64))
        assert torch.equal(conv.batch_norm.running_var, torch.ones(6, dtype=torch.float64))
        assert conv.batch_norm.num_batches_tracked == 0
        normalized.sum().backward()
        assert frame.grad is not None and not frame.grad.any() and conv.batch_norm.weight.grad is not None

    @pytest.mark.unit
    @pytest.mark.parametrize("feat_out", [-1, 12])
    def test_interctc_capture_is_packed(self, feat_out):
        """The packed forward registers the InterCTC capture token-flat, the padded forward as (B, D, T)."""
        encoder = _packed_encoder(feat_out=feat_out).double().eval()
        lengths = torch.tensor([20, 13, 2])
        features = _packed_test_features(lengths)
        guid = getattr(encoder, "model_guid", None)
        encoder.update_access_cfg({"interctc": {"capture_layers": [0]}, "detach": True}, guid=guid)
        try:
            registries = []
            for packed in (False, True):
                # reset_registry switches the access off
                encoder.set_access_enabled(access_enabled=True, guid=guid)
                if packed:
                    assert encoder.supports_sequence_packed_output
                    encoder.forward_sequence_packed(features, lengths)
                else:
                    encoder(audio_signal=features, length=lengths)
                registry = {}
                for module_registry in encoder.get_module_registry(encoder).values():
                    registry.update(module_registry)
                assert sorted(registry) == ["interctc/layer_length_0", "interctc/layer_output_0"]
                assert all(len(captures) == 1 for captures in registry.values())
                registries.append({name: captures[0] for name, captures in registry.items()})
                encoder.reset_registry()
            padded, packed = registries
            capture = packed["interctc/layer_output_0"]
            assert isinstance(capture, PackedEncoderActivations) and not capture.data.requires_grad
            assert capture.data.shape[1] == (16 if feat_out == -1 else feat_out)
            padded_lengths = padded["interctc/layer_length_0"]
            assert padded_lengths.tolist() == [4, 3, 1]
            assert capture.lengths.tolist() == packed["interctc/layer_length_0"].tolist() == padded_lengths.tolist()
            torch.testing.assert_close(capture.data, _valid_frames(padded["interctc/layer_output_0"], padded_lengths))
        finally:
            encoder.reset_registry()
            encoder.set_access_enabled(access_enabled=False, guid=guid)
            # the access configuration is global: later tests must not see this capture
            encoder.access_cfg.pop("interctc")
            encoder.access_cfg["detach"] = False
            encoder.interctc_capture_at_layers = None

    @pytest.mark.unit
    def test_save_encoder_tensors_capture_is_rejected(self):
        """The consumers of this capture expect padded layer outputs, so the packed forward refuses it."""
        encoder = _packed_encoder().double().eval()
        lengths = torch.tensor([20, 13])
        features = _packed_test_features(lengths)
        guid = getattr(encoder, "model_guid", None)
        encoder.update_access_cfg({"save_encoder_tensors": True}, guid=guid)
        encoder.set_access_enabled(access_enabled=True, guid=guid)
        try:
            assert not encoder.supports_sequence_packed_output
            with pytest.raises(NotImplementedError, match="save_encoder_tensors"):
                encoder.forward_sequence_packed(features, lengths)
        finally:
            encoder.reset_registry()
            encoder.set_access_enabled(access_enabled=False, guid=guid)
            encoder.access_cfg.pop("save_encoder_tensors")

    @pytest.mark.unit
    def test_attention_dropout_runs_on_cpu(self):
        """Off CUDA the per-utterance reference attention applies the dropout, with the position bias too."""
        torch.manual_seed(8)
        encoder = _packed_encoder(dropout_att=0.1).double().train()
        assert encoder.supports_sequence_packed_output
        lengths = torch.tensor([20, 13])
        packed = encoder.forward_sequence_packed(_packed_test_features(lengths), lengths)
        assert packed.data.shape[1] == 16 and torch.isfinite(packed.data).all()

    @pytest.mark.unit
    def test_state_dict_unchanged(self):
        """The packed forward adds no parameter or buffer: the keys of a small encoder as recorded on `main`."""
        encoder = ConformerEncoder(
            feat_in=8, n_layers=1, d_model=16, n_heads=2, subsampling_conv_channels=4, subsampling_factor=4
        )
        recorded = {
            "pre_encode": ["conv.0.bias", "conv.0.weight", "conv.2.bias", "conv.2.weight", "out.bias", "out.weight"],
            "layers.0.feed_forward1": ["linear1.bias", "linear1.weight", "linear2.bias", "linear2.weight"],
            "layers.0.feed_forward2": ["linear1.bias", "linear1.weight", "linear2.bias", "linear2.weight"],
            "layers.0.self_attn": [
                "linear_k.bias",
                "linear_k.weight",
                "linear_out.bias",
                "linear_out.weight",
                "linear_pos.weight",
                "linear_q.bias",
                "linear_q.weight",
                "linear_v.bias",
                "linear_v.weight",
                "pos_bias_u",
                "pos_bias_v",
            ],
            "layers.0.conv": [
                "batch_norm.bias",
                "batch_norm.num_batches_tracked",
                "batch_norm.running_mean",
                "batch_norm.running_var",
                "batch_norm.weight",
                "depthwise_conv.bias",
                "depthwise_conv.weight",
                "pointwise_conv1.bias",
                "pointwise_conv1.weight",
                "pointwise_conv2.bias",
                "pointwise_conv2.weight",
            ],
        }
        norms = ["norm_conv", "norm_feed_forward1", "norm_feed_forward2", "norm_out", "norm_self_att"]
        keys = [f"{prefix}.{name}" for prefix, names in recorded.items() for name in names]
        keys += [f"layers.0.{norm}.{parameter}" for norm in norms for parameter in ("bias", "weight")]
        assert sorted(encoder.state_dict()) == sorted(keys)
        assert "layers.0.self_attn.linear_pos.weight" in _packed_encoder().state_dict()

    @pytest.mark.unit
    def test_block_arguments_keep_their_positions(self):
        """``packed_rel_pos_attention`` is keyword-only, after the block arguments: a positional ``None`` after
        ``use_triton`` still binds to ``pre_encode``, as it did before the option existed."""
        parameters = list(inspect.signature(ConformerEncoder.__init__).parameters.values())[1:]
        names = [parameter.name for parameter in parameters]
        assert names.index("pre_encode") == names.index("use_triton") + 1
        option = inspect.signature(ConformerEncoder.__init__).parameters["packed_rel_pos_attention"]
        assert option.kind is inspect.Parameter.KEYWORD_ONLY and option.default == "triton"
        sizes = {"feat_in": 8, "n_layers": 1, "d_model": 16}
        positional = [
            sizes.get(parameter.name, parameter.default) for parameter in parameters[: names.index("pre_encode")]
        ]
        encoder = ConformerEncoder(*positional, None)
        assert isinstance(encoder.pre_encode, ConvSubsampling) and encoder.packed_rel_pos_attention == "triton"


def _limited_context_encoder(self_attention_model, att_context_style, att_context_size, default=None, **overrides):
    """A small packed encoder with a limited attention context and position biases away from their zero init."""
    encoder = _packed_encoder(
        self_attention_model=self_attention_model,
        att_context_style=att_context_style,
        att_context_size=att_context_size,
        **overrides,
    )
    if default is not None:
        # chunked_limited_with_rc takes its sizes after construction, as does chunked_limited without a right limit
        encoder.set_default_att_context_size(default)
    for name, parameter in encoder.named_parameters():
        if "pos_bias" in name:
            torch.nn.init.normal_(parameter, std=0.5)
    return encoder


LIMITED_CONTEXTS = [
    pytest.param("rel_pos", "regular", [4, 2], None, id="regular"),
    pytest.param("rel_pos", "regular", [3, -1], None, id="regular_left_only"),
    pytest.param("rel_pos", "regular", [-1, 2], None, id="regular_right_only"),
    pytest.param("rel_pos", "regular", [0, 0], None, id="regular_own_frame"),
    pytest.param("abs_pos", "regular", [4, 2], None, id="regular_abs_pos"),
    pytest.param("rope", "regular", [4, 2], None, id="regular_rope"),
    pytest.param("rel_pos", "chunked_limited", [6, 2], None, id="chunked"),
    pytest.param("rel_pos", "chunked_limited", [-1, 3], None, id="chunked_all_left_chunks"),
    pytest.param("rel_pos", "chunked_limited", [6, 2], [5, -1], id="chunked_no_right_limit"),
    pytest.param("rel_pos", "chunked_limited", [0, 0], None, id="chunked_own_frame"),
    pytest.param("rel_pos", "chunked_limited", [6, 2], [5, 2], id="chunked_left_not_whole_chunks"),
    pytest.param("abs_pos", "chunked_limited", [6, 2], None, id="chunked_abs_pos"),
    pytest.param("rope", "chunked_limited", [6, 2], None, id="chunked_rope"),
    pytest.param("rel_pos", "chunked_limited_with_rc", None, [5, 3, 2], id="chunked_with_rc"),
    pytest.param("rel_pos", "chunked_limited_with_rc", None, [0, 4, 0], id="chunked_with_rc_own_chunk"),
    pytest.param("rope", "chunked_limited_with_rc", None, [5, 3, 2], id="chunked_with_rc_rope"),
    pytest.param("rel_pos_local_attn", "regular", [3, 3], None, id="local"),
    pytest.param("rel_pos_local_attn", "regular", [64, 64], None, id="local_wider_than_the_batch"),
]


class TestPackedConformerEncoderAttentionContext:
    """forward_sequence_packed with a limited attention context against forward, for every context style.

    The lengths give utterances of 34, 1, 17 and 0 frames after the subsampling.
    """

    @pytest.mark.unit
    @pytest.mark.parametrize("self_attention_model, att_context_style, att_context_size, default", LIMITED_CONTEXTS)
    def test_matches_padded_outputs_and_gradients(
        self, self_attention_model, att_context_style, att_context_size, default
    ):
        torch.manual_seed(11)
        padded_encoder = _limited_context_encoder(self_attention_model, att_context_style, att_context_size, default)
        padded_encoder = padded_encoder.double().eval()
        packed_encoder = copy.deepcopy(padded_encoder)
        assert packed_encoder.supports_sequence_packed_output
        lengths = torch.tensor([200, 1, 100, 0])
        features = _packed_test_features(lengths)
        padded_out, padded_lengths = padded_encoder(audio_signal=features, length=lengths)
        assert padded_lengths.tolist() == [34, 1, 17, 0]
        packed = packed_encoder.forward_sequence_packed(features, lengths)
        assert packed.lengths.tolist() == padded_lengths.tolist()
        padded_valid = _valid_frames(padded_out, padded_lengths)
        torch.testing.assert_close(packed.data, padded_valid)

        padded_valid.square().mean().backward()
        packed.data.square().mean().backward()
        padded_grads = dict(padded_encoder.named_parameters())
        for name, parameter in packed_encoder.named_parameters():
            torch.testing.assert_close(parameter.grad, padded_grads[name].grad, msg=name)

    @pytest.mark.unit
    def test_local_attention_set_by_change_attention_model_matches_padded(self):
        torch.manual_seed(17)
        encoder = _limited_context_encoder("rel_pos", "regular", [-1, -1]).double().eval()
        encoder._cfg = OmegaConf.create(
            {
                "d_model": 16,
                "n_heads": 2,
                "dropout": 0.0,
                "dropout_att": 0.0,
                "dropout_emb": 0.0,
                "pos_emb_max_len": 5000,
            }
        )
        encoder.change_attention_model("rel_pos_local_attn", [5, 5])
        encoder = encoder.double()
        assert encoder.supports_sequence_packed_output
        lengths = torch.tensor([200, 1, 100, 0])
        features = _packed_test_features(lengths)
        padded_out, padded_lengths = encoder(audio_signal=features, length=lengths)
        packed = encoder.forward_sequence_packed(features, lengths)
        torch.testing.assert_close(packed.data, _valid_frames(padded_out, padded_lengths))

    @pytest.mark.unit
    def test_local_window_follows_the_attention_block(self):
        """A ``self_attn`` block may bind another context than the encoder's; the layers attend by the block's."""
        torch.manual_seed(19)
        padded_encoder = ConformerEncoder(
            feat_in=8,
            n_layers=1,
            d_model=8,
            n_heads=2,
            subsampling_factor=1,
            dropout=0.0,
            dropout_pre_encoder=0.0,
            dropout_emb=0.0,
            dropout_att=0.0,
            self_attention_model="rel_pos_local_attn",
            att_context_size=[2, 4],
            self_attn=functools.partial(RelPositionMultiHeadAttentionLongformer, att_context_size=[3, 3]),
        )
        for name, parameter in padded_encoder.named_parameters():
            if "pos_bias" in name:
                torch.nn.init.normal_(parameter, std=0.5)
        padded_encoder = padded_encoder.double().eval()
        packed_encoder = copy.deepcopy(padded_encoder)
        assert packed_encoder.supports_sequence_packed_output
        first_key, last_key = packed_encoder._packed_key_window(packed_encoder.att_context_size, 10)
        assert (int(first_key[3]), int(last_key[3])) == (0, 6)
        states = torch.randn(2, 10, 8, dtype=torch.float64)
        lengths = torch.tensor([10, 7])
        padded_out, padded_lengths = padded_encoder(audio_signal=states, length=lengths, bypass_pre_encode=True)
        packed = packed_encoder.forward_sequence_packed(states, lengths, bypass_pre_encode=True)
        padded_valid = _valid_frames(padded_out, padded_lengths)
        torch.testing.assert_close(packed.data, padded_valid)
        padded_valid.square().mean().backward()
        packed.data.square().mean().backward()
        padded_grads = dict(padded_encoder.named_parameters())
        for name, parameter in packed_encoder.named_parameters():
            torch.testing.assert_close(parameter.grad, padded_grads[name].grad, msg=name)

    @pytest.mark.unit
    def test_limited_context_changes_the_output(self):
        """The window reaches the attention: the same weights with the full context give other outputs."""
        torch.manual_seed(12)
        limited = _limited_context_encoder("rel_pos", "regular", [4, 2]).double().eval()
        full = _limited_context_encoder("rel_pos", "regular", [-1, -1]).double().eval()
        full.load_state_dict(limited.state_dict())
        lengths = torch.tensor([200, 100])
        features = _packed_test_features(lengths)
        limited_out = limited.forward_sequence_packed(features, lengths).data
        full_out = full.forward_sequence_packed(features, lengths).data
        assert (limited_out - full_out).abs().max() > 1e-3

    @pytest.mark.unit
    def test_context_size_is_drawn_per_forward_in_training(self):
        """Training draws one of the configured sizes per forward, from the same random stream as the padded forward."""
        torch.manual_seed(13)
        padded_encoder = _limited_context_encoder(
            "rel_pos",
            "chunked_limited",
            [[6, 2], [6, 0], [6, 5], [-1, -1]],
            att_context_probs=[0.25, 0.25, 0.25, 0.25],
            conv=functools.partial(ConformerConvolution, kernel_size=4, norm_type="layer_norm"),
        )
        padded_encoder = padded_encoder.double().train()
        packed_encoder = copy.deepcopy(padded_encoder)
        assert packed_encoder.supports_sequence_packed_output
        lengths = torch.tensor([200, 7, 100])
        features = _packed_test_features(lengths)
        outputs = []
        padded_grads = dict(padded_encoder.named_parameters())
        for seed in range(8):
            padded_encoder.zero_grad()
            packed_encoder.zero_grad()
            random.seed(seed)
            padded_out, padded_lengths = padded_encoder(audio_signal=features, length=lengths)
            random.seed(seed)
            packed = packed_encoder.forward_sequence_packed(features, lengths)
            padded_valid = _valid_frames(padded_out, padded_lengths)
            torch.testing.assert_close(packed.data, padded_valid, msg=f"seed {seed}")
            padded_valid.square().mean().backward()
            packed.data.square().mean().backward()
            for name, parameter in packed_encoder.named_parameters():
                torch.testing.assert_close(parameter.grad, padded_grads[name].grad, msg=f"seed {seed}, {name}")
            outputs.append(packed.data.detach())
        distinct = {tuple(output.flatten()[:8].tolist()) for output in outputs}
        assert len(distinct) > 1

        packed_encoder.eval()
        default_out = packed_encoder.forward_sequence_packed(features, lengths)
        packed_encoder.set_default_att_context_size([6, 0])
        assert not torch.equal(packed_encoder.forward_sequence_packed(features, lengths).data, default_out.data)

    @pytest.mark.unit
    def test_attention_dropout_runs_on_cpu(self):
        torch.manual_seed(14)
        encoder = _limited_context_encoder("rel_pos", "chunked_limited", [6, 2], dropout_att=0.1).double().train()
        assert encoder.supports_sequence_packed_output
        lengths = torch.tensor([200, 100])
        packed = encoder.forward_sequence_packed(_packed_test_features(lengths), lengths)
        assert torch.isfinite(packed.data).all()

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "overrides, default, message",
        [
            (
                dict(self_attention_model="rel_pos_local_attn", att_context_size=[4, 4], global_tokens=1),
                None,
                "global tokens",
            ),
            (dict(self_attention_model="rel_pos_local_attn", att_context_size=[4, 2]), None, "both sides"),
            (dict(att_context_style="chunked_limited_with_rc"), [-1, 4, 2], "chunked_limited_with_rc"),
            (dict(att_context_style="chunked_limited_with_rc"), [4, 0, 2], "chunked_limited_with_rc"),
            (dict(att_context_style="chunked_limited", att_context_size=[6, 2]), [6, -2], "chunked_limited"),
        ],
        ids=[
            "local_global_tokens",
            "local_asymmetric",
            "with_rc_negative_left",
            "with_rc_no_chunk",
            "chunked_negative_right",
        ],
    )
    def test_rejects_contexts_without_a_packed_form(self, overrides, default, message):
        encoder = _packed_encoder(**overrides).double().eval()
        if default is not None:
            encoder.set_default_att_context_size(default)
        assert not encoder.supports_sequence_packed_output
        features = _packed_test_features(torch.tensor([60]))
        with pytest.raises(NotImplementedError, match=message):
            encoder.forward_sequence_packed(features, torch.tensor([60]))

    @pytest.mark.unit
    def test_a_drawn_size_without_a_packed_form_is_rejected_in_training_only(self):
        encoder = _packed_encoder(att_context_style="chunked_limited", att_context_size=[[6, 2], [6, -2]]).double()
        assert not encoder.train().supports_sequence_packed_output
        assert encoder.eval().supports_sequence_packed_output


@pytest.mark.gpu
@pytest.mark.usefixtures("fast_triton_tiles")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestPackedConformerEncoderAttentionContextCuda:
    """A limited attention context through FlexAttention: the block mask of the window, with and without a bias."""

    CONTEXTS = [
        pytest.param("rel_pos", "regular", [40, 13], None, id="regular"),
        pytest.param("abs_pos", "regular", [40, 13], None, id="regular_abs_pos"),
        pytest.param("rel_pos", "chunked_limited", [42, 13], None, id="chunked"),
        pytest.param("rope", "chunked_limited", [42, 13], None, id="chunked_rope"),
        pytest.param("rel_pos", "chunked_limited_with_rc", None, [30, 8, 4], id="chunked_with_rc"),
        pytest.param("rel_pos_local_attn", "regular", [24, 24], None, id="local"),
    ]

    @staticmethod
    def _encoders(self_attention_model, att_context_style, att_context_size, default, **overrides):
        padded_encoder = _limited_context_encoder(
            self_attention_model, att_context_style, att_context_size, default, d_model=32, n_heads=2, **overrides
        )
        padded_encoder = padded_encoder.cuda().eval()
        return padded_encoder, copy.deepcopy(padded_encoder)

    @pytest.mark.unit
    @pytest.mark.parametrize("self_attention_model, att_context_style, att_context_size, default", CONTEXTS)
    def test_matches_padded_outputs_and_gradients(
        self, self_attention_model, att_context_style, att_context_size, default
    ):
        """Utterances of 300, 1, 150, 0 and 260 frames: several blocks of 128 tokens, one frame and no frame."""
        torch.manual_seed(15)
        padded_encoder, packed_encoder = self._encoders(
            self_attention_model, att_context_style, att_context_size, default
        )
        lengths = torch.tensor([1800, 1, 900, 0, 1560], device="cuda")
        features = _packed_test_features(lengths, dtype=torch.float32, device="cuda")
        padded_out, padded_lengths = padded_encoder(audio_signal=features, length=lengths)
        assert padded_lengths.tolist() == [300, 1, 150, 0, 260]
        packed = packed_encoder.forward_sequence_packed(features, lengths)
        padded_valid = _valid_frames(padded_out, padded_lengths)
        torch.testing.assert_close(packed.data, padded_valid, atol=1e-4, rtol=1e-4)
        padded_valid.square().mean().backward()
        packed.data.square().mean().backward()
        padded_grads = dict(padded_encoder.named_parameters())
        for name, parameter in packed_encoder.named_parameters():
            torch.testing.assert_close(parameter.grad, padded_grads[name].grad, atol=1e-4, rtol=1e-3, msg=name)

    @pytest.mark.unit
    @pytest.mark.parametrize("self_attention_model, att_context_style, att_context_size, default", CONTEXTS)
    def test_bf16_autocast_matches_padded_outputs_and_gradients(
        self, self_attention_model, att_context_style, att_context_size, default, monkeypatch
    ):
        """Forward and backward under bfloat16 autocast; a limited context never takes variable-length FlashAttention."""

        def no_flash_attention(queries):
            raise AssertionError("variable-length FlashAttention cannot express a limited attention context")

        monkeypatch.setattr(packed_attention_module, "_flash_attention_varlen", no_flash_attention)
        torch.manual_seed(16)
        padded_encoder, packed_encoder = self._encoders(
            self_attention_model,
            att_context_style,
            att_context_size,
            default,
            pre_encode=_STRIDED_PRE_ENCODE_BF16_BOUND,
        )
        lengths = torch.tensor([1800, 1, 900, 0], device="cuda")
        features = _packed_test_features(lengths, dtype=torch.float32, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            padded_out, padded_lengths = padded_encoder(audio_signal=features, length=lengths)
            packed = packed_encoder.forward_sequence_packed(features, lengths)
        padded_valid = _valid_frames(padded_out, padded_lengths).float()
        torch.testing.assert_close(packed.data.float(), padded_valid, atol=5e-2, rtol=5e-2)
        padded_valid.square().mean().backward()
        packed.data.float().square().mean().backward()
        padded_grads = dict(padded_encoder.named_parameters())
        for name, parameter in packed_encoder.named_parameters():
            # bf16 rounds differently in the padded and the packed kernels, so the gradients are compared in norm
            reference = padded_grads[name].grad
            assert (parameter.grad - reference).norm() <= 0.1 * reference.norm() + 1e-5, name

    @pytest.mark.unit
    def test_training_draws_sizes_under_bf16_autocast(self):
        """Training mode on CUDA, forward and backward, with the size drawn from the padded forward's stream."""
        torch.manual_seed(18)
        padded_encoder = _limited_context_encoder(
            "rel_pos",
            "chunked_limited",
            [[42, 13], [42, 6], [42, 1], [-1, -1]],
            d_model=32,
            n_heads=2,
            pre_encode=_STRIDED_PRE_ENCODE_BF16_BOUND,
            conv=functools.partial(ConformerConvolution, kernel_size=4, norm_type="layer_norm"),
        )
        padded_encoder = padded_encoder.cuda().train()
        packed_encoder = copy.deepcopy(padded_encoder)
        lengths = torch.tensor([1800, 1, 900, 0], device="cuda")
        features = _packed_test_features(lengths, dtype=torch.float32, device="cuda")
        padded_grads = dict(padded_encoder.named_parameters())
        for seed in range(4):
            padded_encoder.zero_grad()
            packed_encoder.zero_grad()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                random.seed(seed)
                padded_out, padded_lengths = padded_encoder(audio_signal=features, length=lengths)
                random.seed(seed)
                packed = packed_encoder.forward_sequence_packed(features, lengths)
            padded_valid = _valid_frames(padded_out, padded_lengths).float()
            torch.testing.assert_close(packed.data.float(), padded_valid, atol=5e-2, rtol=5e-2, msg=f"seed {seed}")
            padded_valid.square().mean().backward()
            packed.data.float().square().mean().backward()
            for name, parameter in packed_encoder.named_parameters():
                reference = padded_grads[name].grad
                assert (parameter.grad - reference).norm() <= 0.1 * reference.norm() + 1e-5, (seed, name)

    @pytest.mark.unit
    @pytest.mark.parametrize("self_attention_model", ["rel_pos", "abs_pos", "rope", "rel_pos_local_attn"])
    def test_attention_dropout_is_rejected_in_training(self, self_attention_model):
        """FlexAttention carries the limited context and has no dropout, in bfloat16 as well."""
        encoder = _packed_encoder(self_attention_model=self_attention_model, att_context_size=[4, 4], dropout_att=0.1)
        encoder = encoder.cuda().train()
        lengths = torch.tensor([200, 100], device="cuda")
        features = _packed_test_features(lengths, dtype=torch.float32, device="cuda")
        for autocast in (False, True):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                assert not encoder.supports_sequence_packed_output
                with pytest.raises(NotImplementedError, match="limited attention context"):
                    encoder.forward_sequence_packed(features, lengths)
        encoder.eval()
        assert encoder.supports_sequence_packed_output
        assert torch.isfinite(encoder.forward_sequence_packed(features, lengths).data).all()


@pytest.mark.gpu
@pytest.mark.usefixtures("fast_triton_tiles")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestPackedConformerEncoderCuda:
    @pytest.mark.unit
    @pytest.mark.parametrize("self_attention_model", ["rel_pos", "abs_pos", "rope"])
    def test_matches_padded_outputs_and_gradients(self, self_attention_model):
        torch.manual_seed(8)
        padded_encoder = _packed_encoder(self_attention_model=self_attention_model, d_model=32, n_heads=2)
        padded_encoder = padded_encoder.cuda().eval()
        packed_encoder = copy.deepcopy(padded_encoder)
        lengths = torch.tensor([300, 7, 150, 1, 260], device="cuda")
        features = _packed_test_features(lengths, dtype=torch.float32, device="cuda")
        padded_out, padded_lengths = padded_encoder(audio_signal=features, length=lengths)
        packed = packed_encoder.forward_sequence_packed(features, lengths)
        padded_valid = _valid_frames(padded_out, padded_lengths)
        torch.testing.assert_close(packed.data, padded_valid, atol=1e-4, rtol=1e-4)
        padded_valid.square().mean().backward()
        packed.data.square().mean().backward()
        padded_grads = dict(padded_encoder.named_parameters())
        for name, parameter in packed_encoder.named_parameters():
            torch.testing.assert_close(parameter.grad, padded_grads[name].grad, atol=1e-4, rtol=1e-3, msg=name)

    @pytest.mark.unit
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton")
    def test_convolutions_run_the_kernel_without_a_slot_layout(self, monkeypatch):
        """With Triton the encoder passes the utterance boundaries to the convolution modules and builds
        no gapped layout; the outputs and gradients match the padded forward."""
        torch.manual_seed(12)
        padded_encoder = _packed_encoder(self_attention_model="rel_pos", d_model=32, n_heads=2).cuda().eval()
        packed_encoder = copy.deepcopy(padded_encoder)
        lengths = torch.tensor([300, 7, 150, 1, 260], device="cuda")
        features = _packed_test_features(lengths, dtype=torch.float32, device="cuda")
        padded_out, padded_lengths = padded_encoder(audio_signal=features, length=lengths)
        # the encoder's own layout construction (the subsampling block keeps its gapped slots through its own import)
        monkeypatch.setattr(conformer_encoder_module, "packed_slot_layout", _fail)
        packed = packed_encoder.forward_sequence_packed(features, lengths)
        padded_valid = _valid_frames(padded_out, padded_lengths)
        torch.testing.assert_close(packed.data, padded_valid, atol=1e-4, rtol=1e-4)
        padded_valid.square().mean().backward()
        packed.data.square().mean().backward()
        padded_grads = dict(padded_encoder.named_parameters())
        for name, parameter in packed_encoder.named_parameters():
            torch.testing.assert_close(parameter.grad, padded_grads[name].grad, atol=1e-4, rtol=1e-3, msg=name)

    @staticmethod
    def _half_precision_flash_attention_available():
        return transformer_encoder_utils._get_flash_attention_varlen_for_device(torch.device("cuda")) is not None

    @pytest.mark.unit
    @pytest.mark.parametrize("self_attention_model", ["rel_pos", "abs_pos", "rope"])
    def test_bf16_autocast_matches_padded_outputs_and_gradients(self, self_attention_model):
        """rel_pos runs the Triton kernel with the position term; abs_pos and rope run variable-length FlashAttention."""
        if self_attention_model != "rel_pos" and not self._half_precision_flash_attention_available():
            pytest.skip("requires a variable-length FlashAttention provider")
        torch.manual_seed(9)
        padded_encoder = _packed_encoder(
            self_attention_model=self_attention_model,
            d_model=32,
            n_heads=2,
            pre_encode=_STRIDED_PRE_ENCODE_BF16_BOUND,
        )
        padded_encoder = padded_encoder.cuda().eval()
        packed_encoder = copy.deepcopy(padded_encoder)
        lengths = torch.tensor([300, 7, 150], device="cuda")
        features = _packed_test_features(lengths, dtype=torch.float32, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            padded_out, padded_lengths = padded_encoder(audio_signal=features, length=lengths)
            packed = packed_encoder.forward_sequence_packed(features, lengths)
        padded_valid = _valid_frames(padded_out, padded_lengths).float()
        torch.testing.assert_close(packed.data.float(), padded_valid, atol=5e-2, rtol=5e-2)
        padded_valid.square().mean().backward()
        packed.data.float().square().mean().backward()
        padded_grads = dict(padded_encoder.named_parameters())
        for name, parameter in packed_encoder.named_parameters():
            # bf16 rounds differently in the padded and the packed kernels, so the gradients are compared in norm
            reference = padded_grads[name].grad
            assert (parameter.grad - reference).norm() <= 0.1 * reference.norm() + 1e-5, name

    @pytest.mark.unit
    @pytest.mark.parametrize("self_attention_model", ["abs_pos", "rope"])
    def test_attention_dropout_runs_through_flash_attention_in_bf16(self, self_attention_model):
        if not self._half_precision_flash_attention_available():
            pytest.skip("requires a variable-length FlashAttention provider")
        torch.manual_seed(10)
        encoder = _packed_encoder(self_attention_model=self_attention_model, dropout_att=0.1, d_model=32, n_heads=2)
        encoder = encoder.cuda().train()
        lengths = torch.tensor([300, 7, 150], device="cuda")
        features = _packed_test_features(lengths, dtype=torch.float32, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            packed = encoder.forward_sequence_packed(features, lengths)
        assert packed.data.shape == (int(packed.lengths.sum()), 32) and torch.isfinite(packed.data).all()
        packed.data.float().square().mean().backward()
        assert encoder.layers[0].self_attn.linear_q.weight.grad is not None

    @pytest.mark.unit
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton")
    def test_rel_pos_attention_dropout_runs_through_the_kernel(self, monkeypatch):
        """Attention dropout with rel_pos trains packed, in float32 and under bf16 autocast, without FlexAttention."""

        def no_flex_attention(*args, **kwargs):
            raise AssertionError("FlexAttention must not run")

        monkeypatch.setattr(packed_attention_module, "_flex_packed_attention", no_flex_attention)
        torch.manual_seed(11)
        encoder = _packed_encoder(self_attention_model="rel_pos", dropout_att=0.1, d_model=32, n_heads=2)
        encoder = encoder.cuda().train()
        lengths = torch.tensor([300, 7, 150], device="cuda")
        features = _packed_test_features(lengths, dtype=torch.float32, device="cuda")
        for autocast in (False, True):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                packed = encoder.forward_sequence_packed(features, lengths)
                again = encoder.forward_sequence_packed(features, lengths)
            assert packed.data.shape == (int(packed.lengths.sum()), 32) and torch.isfinite(packed.data).all()
            # the dropout draws a fresh mask per call
            assert not torch.equal(packed.data, again.data)
            encoder.zero_grad()
            packed.data.float().square().mean().backward()
            assert encoder.layers[0].self_attn.linear_pos.weight.grad is not None
            assert encoder.layers[0].self_attn.pos_bias_v.grad.abs().sum() > 0

    @pytest.mark.unit
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton")
    def test_flex_attention_stays_selectable_for_rel_pos(self, monkeypatch):
        """``packed_rel_pos_attention: flex`` keeps the backend before the kernel: FlexAttention over the rounded
        table, which has no dropout, so attention dropout in training mode is refused as before."""
        with pytest.raises(ValueError, match="packed_rel_pos_attention"):
            _packed_encoder(packed_rel_pos_attention="cuda")
        torch.manual_seed(8)
        encoder = _packed_encoder(self_attention_model="rel_pos", dropout_att=0.1, packed_rel_pos_attention="flex")
        encoder = encoder.cuda().train()
        reason = encoder.sequence_packed_unsupported_reason()
        assert reason is not None and "FlexAttention" in reason
        encoder.eval()
        assert encoder.sequence_packed_unsupported_reason() is None

        def no_kernel(*args, **kwargs):
            raise AssertionError("the Triton kernel must not run")

        monkeypatch.setattr(packed_attention_module, "packed_rel_pos_attention", no_kernel)
        lengths = torch.tensor([300, 7, 150], device="cuda")
        features = _packed_test_features(lengths, dtype=torch.float32, device="cuda")
        padded_out, padded_lengths = encoder(audio_signal=features, length=lengths)
        packed = encoder.forward_sequence_packed(features, lengths)
        torch.testing.assert_close(packed.data, _valid_frames(padded_out, padded_lengths), atol=1e-4, rtol=1e-4)

    @pytest.mark.unit
    @pytest.mark.parametrize("backend", ["flex", "triton"])
    def test_float64_attention_dropout_runs_the_reference_on_either_backend(self, monkeypatch, backend):
        """In float64 ``packed_attention`` runs the dense reference attention, with dropout, whichever backend the
        encoder selects, and the capability check at the encoder entry point follows that dispatch rule."""

        def no_flex_attention(*args, **kwargs):
            raise AssertionError("FlexAttention must not run")

        def no_kernel(*args, **kwargs):
            raise AssertionError("the Triton kernel must not run")

        monkeypatch.setattr(packed_attention_module, "_flex_packed_attention", no_flex_attention)
        monkeypatch.setattr(packed_attention_module, "packed_rel_pos_attention", no_kernel, raising=False)
        torch.manual_seed(5)
        encoder = _packed_encoder(
            self_attention_model="rel_pos", dropout_att=0.1, d_model=32, n_heads=2, packed_rel_pos_attention=backend
        )
        encoder = encoder.cuda().double().train()
        assert encoder.sequence_packed_unsupported_reason() is None
        lengths = torch.tensor([40, 7, 25], device="cuda")
        features = _packed_test_features(lengths, dtype=torch.float64, device="cuda")
        packed = encoder.forward_sequence_packed(features, lengths)
        again = encoder.forward_sequence_packed(features, lengths)
        assert packed.data.dtype == torch.float64 and torch.isfinite(packed.data).all()
        # the dropout draws a fresh mask per call
        assert not torch.equal(packed.data, again.data)
        packed.data.square().mean().backward()
        assert encoder.layers[0].self_attn.linear_pos.weight.grad is not None

    @pytest.mark.parametrize("self_attention_model", ["abs_pos", "rope"])
    def test_flash_and_flex_backends_match_padded_in_bf16(self, self_attention_model):
        """The same weights and inputs through both CUDA attention backends, each against the padded forward.

        Outputs, lengths, the input gradient at the valid frames and the parameter gradients are compared;
        the two packed backends are closer to each other than either is to the padded forward,
        whose kernels round bf16 differently.
        """
        if not self._half_precision_flash_attention_available():
            pytest.skip("requires a variable-length FlashAttention provider")
        torch.manual_seed(11)
        reference_encoder = _packed_encoder(self_attention_model=self_attention_model, d_model=32, n_heads=2)
        reference_encoder = reference_encoder.cuda().eval()
        lengths = torch.tensor([300, 7, 150, 1, 129], device="cuda")
        features = _packed_test_features(lengths, dtype=torch.float32, device="cuda")
        valid_input = torch.arange(features.shape[-1], device="cuda")[None, None, :] < lengths[:, None, None]

        def run(backend):
            encoder = copy.deepcopy(reference_encoder)
            x = features.detach().clone().requires_grad_()
            with pytest.MonkeyPatch.context() as patch:
                if backend == "flex":
                    patch.setattr(packed_attention_module, "_flash_attention_varlen", lambda queries: None)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if backend == "padded":
                        padded_out, out_lengths = encoder(audio_signal=x, length=lengths)
                        out = _valid_frames(padded_out, out_lengths)
                    else:
                        packed = encoder.forward_sequence_packed(x, lengths)
                        out, out_lengths = packed.data, packed.lengths
            out.float().square().mean().backward()
            grads = {name: parameter.grad for name, parameter in encoder.named_parameters()}
            return out.float(), out_lengths.tolist(), (x.grad * valid_input).float(), grads

        padded = run("padded")
        for backend in ("flash", "flex"):
            out, out_lengths, input_grad, grads = run(backend)
            assert out_lengths == padded[1]
            torch.testing.assert_close(out, padded[0], atol=5e-2, rtol=5e-2)
            assert (input_grad - padded[2]).norm() <= 0.1 * padded[2].norm() + 1e-5
            for name, grad in grads.items():
                assert (grad - padded[3][name]).norm() <= 0.1 * padded[3][name].norm() + 1e-5, name
        flash, flex = run("flash"), run("flex")
        torch.testing.assert_close(flash[0], flex[0], atol=2e-2, rtol=2e-2)
        assert (flash[2] - flex[2]).norm() <= 0.05 * flex[2].norm() + 1e-5
        for name, grad in flash[3].items():
            assert (grad - flex[3][name]).norm() <= 0.05 * flex[3][name].norm() + 1e-5, name

    @pytest.mark.unit
    def test_attention_dropout_without_flash_attention(self, monkeypatch):
        """FlexAttention has no dropout: rel_pos attention without its Triton kernel refuses dropout_att.
        abs_pos attention keeps its dropout where FlashAttention does not run (float32, a head width of 44,
        the FastConformer Small head) through memory-efficient attention.

        The refusal comes from the support check that ``supports_sequence_packed_output`` shares,
        so packed perception modules keep their padded path for these configurations instead;
        the kernel is switched off here, since with it rel_pos attention keeps its dropout.
        """
        monkeypatch.setattr(packed_attention_module, "TRITON_AVAILABLE", False)
        lengths = torch.tensor([30, 7], device="cuda")
        features = _packed_test_features(lengths, dtype=torch.float32, device="cuda")
        encoder = _packed_encoder(self_attention_model="rel_pos", dropout_att=0.1).cuda().train()
        assert not encoder.supports_sequence_packed_output
        with pytest.raises(NotImplementedError, match="dropout_att"):
            encoder.forward_sequence_packed(features, lengths)
        encoder.eval()
        assert encoder.supports_sequence_packed_output

        float32 = _packed_encoder(self_attention_model="abs_pos", dropout_att=0.5).cuda().train()
        narrow = _packed_encoder(self_attention_model="abs_pos", dropout_att=0.5, d_model=88, n_heads=2).cuda().train()
        for encoder, autocast in ((float32, False), (narrow, True)):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                assert encoder.supports_sequence_packed_output
                first = encoder.forward_sequence_packed(features, lengths).data
                second = encoder.forward_sequence_packed(features, lengths).data
            assert torch.isfinite(first).all() and (first - second).abs().max() > 0


def _gradient_difference(packed_encoder, padded_encoder):
    """The norm of the gradient difference over all parameters, relative to the padded encoder's gradient norm."""
    padded_parameters = dict(padded_encoder.named_parameters())
    difference = reference_norm = 0.0
    for name, parameter in packed_encoder.named_parameters():
        reference = padded_parameters[name].grad
        assert torch.isfinite(parameter.grad).all(), name
        difference += float((parameter.grad - reference).square().sum())
        reference_norm += float(reference.square().sum())
    return (difference / reference_norm) ** 0.5


def _projected_loss(out):
    """A loss whose gradient passes the final layer norm.

    The mean of squares of a normalized output is constant,
    so it leaves every parameter before that norm with a gradient at the rounding level.
    """
    generator = torch.Generator().manual_seed(17)
    projection = torch.randn(out.shape[-1], 2, generator=generator, dtype=torch.float64).to(out)
    projected = out @ projection
    return projected[:, 0].square().mean() + projected[:, 1].mean()


def _dropped_layers(encoder):
    """Per layer, whether stochastic depth dropped it in the last backward: all its gradients are zero."""
    return [not any(parameter.grad.any() for parameter in layer.parameters()) for layer in encoder.layers]


class TestPackedConformerReduction:
    """forward_sequence_packed with a reduction layer against forward: outputs, lengths and all gradients."""

    # 9, 2, 6, 3, 1, 0 and 8 frames after the sixfold subsampling: not divisible by the factors, one frame, none
    LENGTHS = [50, 7, 31, 13, 1, 0, 44]

    @staticmethod
    def _encoders(**options):
        torch.manual_seed(3)
        padded_encoder = _packed_encoder(n_layers=3, **options).double().eval()
        return padded_encoder, copy.deepcopy(padded_encoder)

    def _assert_matches_padded(self, padded_encoder, packed_encoder):
        lengths = torch.tensor(self.LENGTHS)
        features = _packed_test_features(lengths)
        padded_out, padded_lengths = padded_encoder(audio_signal=features, length=lengths)
        packed = packed_encoder.forward_sequence_packed(features, lengths)
        assert packed.lengths.tolist() == padded_lengths.tolist()
        assert packed.max_seqlen == int(padded_lengths.max()) and int(packed.cu_seqlens[-1]) == packed.data.shape[0]
        padded_valid = _valid_frames(padded_out, padded_lengths)
        torch.testing.assert_close(packed.data, padded_valid)
        _projected_loss(padded_valid).backward()
        _projected_loss(packed.data).backward()
        padded_grads = dict(padded_encoder.named_parameters())
        for name, parameter in packed_encoder.named_parameters():
            torch.testing.assert_close(parameter.grad, padded_grads[name].grad, msg=name)
        # the comparison is not one of zeros: the frontend, before every reduction position, has a real gradient
        assert padded_encoder.pre_encode.out.weight.grad.abs().max() > 1e-4
        return packed

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction", ["pooling", "striding"])
    @pytest.mark.parametrize("reduction_position", [0, 1, 2, -1])
    @pytest.mark.parametrize("reduction_factor", [2, 4])
    def test_matches_padded(self, reduction, reduction_position, reduction_factor):
        padded_encoder, packed_encoder = self._encoders(
            reduction=reduction, reduction_position=reduction_position, reduction_factor=reduction_factor
        )
        assert packed_encoder.supports_sequence_packed_output
        packed = self._assert_matches_padded(padded_encoder, packed_encoder)
        if reduction == "pooling":
            assert packed.lengths.tolist() == [frames // reduction_factor for frames in (9, 2, 6, 3, 1, 0, 8)]

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction", ["pooling", "striding"])
    @pytest.mark.parametrize("self_attention_model", ["abs_pos", "rope"])
    def test_matches_padded_for_the_other_attention_types(self, reduction, self_attention_model):
        """The layers after the reduction see the positions of the reduced utterances."""
        padded_encoder, packed_encoder = self._encoders(
            reduction=reduction, reduction_position=1, reduction_factor=2, self_attention_model=self_attention_model
        )
        self._assert_matches_padded(padded_encoder, packed_encoder)

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction", ["pooling", "striding"])
    @pytest.mark.parametrize(
        "self_attention_model, att_context_style, att_context_size, default",
        [
            pytest.param("rel_pos", "regular", [2, 1], None, id="regular"),
            pytest.param("abs_pos", "regular", [2, 1], None, id="regular_abs_pos"),
            pytest.param("rope", "regular", [2, 1], None, id="regular_rope"),
            pytest.param("rel_pos", "chunked_limited", [2, 1], None, id="chunked"),
            pytest.param("rel_pos", "chunked_limited_with_rc", None, [0, 2, 0], id="chunked_with_rc"),
            pytest.param("rel_pos_local_attn", "regular", [2, 2], None, id="local"),
        ],
    )
    def test_matches_padded_with_a_limited_attention_context(
        self, reduction, self_attention_model, att_context_style, att_context_size, default
    ):
        """The layers after the reduction keep the context size, counted in the frames of the reduced utterances."""
        torch.manual_seed(3)
        padded_encoder = _limited_context_encoder(
            self_attention_model,
            att_context_style,
            att_context_size,
            default,
            n_layers=3,
            reduction=reduction,
            reduction_position=0,
            reduction_factor=2,
        )
        padded_encoder = padded_encoder.double().eval()
        packed_encoder = copy.deepcopy(padded_encoder)
        assert packed_encoder.supports_sequence_packed_output
        packed = self._assert_matches_padded(padded_encoder, packed_encoder)
        # four or five frames remain in the longest utterances, more than any of these contexts lets one frame see
        assert packed.max_seqlen in (4, 5)

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction,reduction_position", [("pooling", 1), ("striding", 1), ("striding", -1)])
    @pytest.mark.parametrize("norm_type", ["batch_norm", "layer_norm"])
    def test_matches_padded_in_training_mode(self, reduction, reduction_position, norm_type):
        """Stochastic depth draws once per layer in both forms, so the same seed drops the same layers;
        the seed drops the second layer and keeps the third with the rescaled residual,
        which runs on the reduced utterances when the reduction is at position 1.
        """
        padded_encoder, packed_encoder = self._encoders(
            reduction=reduction,
            reduction_position=reduction_position,
            reduction_factor=2,
            stochastic_depth_drop_prob=0.5,
            stochastic_depth_mode="uniform",
            conv=functools.partial(ConformerConvolution, kernel_size=4, norm_type=norm_type),
        )
        padded_encoder.train()
        packed_encoder.train()
        lengths = torch.tensor(self.LENGTHS)
        features = _packed_test_features(lengths)
        torch.manual_seed(0)
        padded_out, padded_lengths = padded_encoder(audio_signal=features, length=lengths)
        torch.manual_seed(0)
        packed = packed_encoder.forward_sequence_packed(features, lengths)
        assert packed.lengths.tolist() == padded_lengths.tolist()
        padded_valid = _valid_frames(padded_out, padded_lengths)
        torch.testing.assert_close(packed.data, padded_valid)
        _projected_loss(padded_valid).backward()
        _projected_loss(packed.data).backward()
        padded_grads = dict(padded_encoder.named_parameters())
        for name, parameter in packed_encoder.named_parameters():
            torch.testing.assert_close(parameter.grad, padded_grads[name].grad, msg=name)
        assert _dropped_layers(padded_encoder) == _dropped_layers(packed_encoder) == [False, True, False]

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction,reduction_position", [("pooling", 1), ("pooling", -1), ("striding", 1)])
    def test_matches_padded_with_an_output_projection(self, reduction, reduction_position):
        """``feat_out``: the projection runs before the reduction of the output and inside the InterCTC capture."""
        padded_encoder, packed_encoder = self._encoders(
            reduction=reduction, reduction_position=reduction_position, reduction_factor=2, feat_out=12
        )
        packed = self._assert_matches_padded(padded_encoder, packed_encoder)
        assert packed.data.shape[1] == 12

    @pytest.mark.unit
    def test_matches_padded_for_pre_encoded_packed_input(self):
        padded_encoder, packed_encoder = self._encoders(
            reduction="pooling", reduction_position=1, reduction_factor=2, xscaling=True
        )
        torch.manual_seed(12)
        lengths = torch.tensor([9, 2, 6, 3, 1, 0, 8])
        states = torch.randn(7, 9, 16, dtype=torch.float64)
        padded_out, padded_lengths = padded_encoder(audio_signal=states, length=lengths, bypass_pre_encode=True)
        packed = packed_encoder.forward_sequence_packed(pack_encoder_output(states, lengths), bypass_pre_encode=True)
        assert packed.lengths.tolist() == padded_lengths.tolist() == [4, 1, 3, 1, 0, 0, 4]
        torch.testing.assert_close(packed.data, _valid_frames(padded_out, padded_lengths))

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction", ["pooling", "striding"])
    def test_interctc_captures_follow_the_reduction(self, reduction):
        """The capture of the reduction layer and of the layers after it carries the reduced utterances."""
        encoder = _packed_encoder(n_layers=3, reduction=reduction, reduction_position=1, reduction_factor=2)
        encoder = encoder.double().eval()
        lengths = torch.tensor(self.LENGTHS)
        features = _packed_test_features(lengths)
        guid = getattr(encoder, "model_guid", None)
        encoder.update_access_cfg({"interctc": {"capture_layers": [0, 1, 2]}}, guid=guid)
        try:
            registries = []
            for packed in (False, True):
                # reset_registry switches the access off
                encoder.set_access_enabled(access_enabled=True, guid=guid)
                if packed:
                    encoder.forward_sequence_packed(features, lengths)
                else:
                    encoder(audio_signal=features, length=lengths)
                registry = {}
                for module_registry in encoder.get_module_registry(encoder).values():
                    registry.update(module_registry)
                registries.append({name: captures[0] for name, captures in registry.items()})
                encoder.reset_registry()
            padded, packed = registries
            for layer, frames in ((0, [9, 2, 6, 3, 1, 0, 8]), (1, None), (2, None)):
                padded_lengths = padded[f"interctc/layer_length_{layer}"]
                capture = packed[f"interctc/layer_output_{layer}"]
                assert capture.lengths.tolist() == padded_lengths.tolist()
                assert packed[f"interctc/layer_length_{layer}"].tolist() == padded_lengths.tolist()
                if frames is not None:
                    assert padded_lengths.tolist() == frames
                else:
                    assert (
                        padded_lengths.tolist() == padded["interctc/layer_length_2"].tolist() != [9, 2, 6, 3, 1, 0, 8]
                    )
                torch.testing.assert_close(
                    capture.data, _valid_frames(padded[f"interctc/layer_output_{layer}"], padded_lengths)
                )
        finally:
            encoder.reset_registry()
            encoder.set_access_enabled(access_enabled=False, guid=guid)
            # the access configuration is global: later tests must not see this capture
            encoder.access_cfg.pop("interctc")
            encoder.interctc_capture_at_layers = None

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction", ["pooling", "striding"])
    @pytest.mark.parametrize("lengths", [[], [0, 0], [7, 13]])
    def test_batches_without_frames_after_the_reduction(self, reduction, lengths):
        """An empty batch, empty utterances and utterances shorter than the pooling window keep every gradient.

        The padded forward raises for an empty batch, for a batch of empty utterances
        and when the pooling leaves no frame at all, so these have no padded reference;
        the strided convolution over two and three frames has one and is covered by the comparisons above.
        """
        encoder = _packed_encoder(n_layers=3, reduction=reduction, reduction_position=1, reduction_factor=4)
        encoder = encoder.double().train()
        lengths = torch.tensor(lengths, dtype=torch.long)
        width = int(lengths.max()) if lengths.numel() else 0
        features = torch.randn(len(lengths), 8, width, dtype=torch.float64, requires_grad=True)
        out = encoder.forward_sequence_packed(features, lengths)
        # two and three frames after the subsampling: the pooling by 4 leaves none, the strided convolution one
        expected = [1, 1] if reduction == "striding" and width else [0] * len(lengths)
        assert out.lengths.tolist() == expected and out.data.shape == (sum(expected), 16)
        assert torch.isfinite(out.data).all()
        out.data.sum().backward()
        assert features.grad is not None and torch.isfinite(features.grad).all()
        for name, parameter in encoder.named_parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
            if not sum(expected):
                assert not parameter.grad.any(), name


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestPackedConformerReductionCuda:
    LENGTHS = [600, 7, 300, 13, 1, 0, 451]

    def _run(self, reduction, reduction_position, autocast, train=False):
        torch.manual_seed(8)
        padded_encoder = _packed_encoder(
            n_layers=3,
            d_model=32,
            n_heads=2,
            reduction=reduction,
            reduction_position=reduction_position,
            reduction_factor=2,
            conv=functools.partial(ConformerConvolution, kernel_size=4, norm_type="layer_norm"),
            # in training mode the seed drops the second layer and keeps the third, the one after the reduction
            stochastic_depth_drop_prob=0.5 if train else 0.0,
            stochastic_depth_mode="uniform",
        )
        padded_encoder = padded_encoder.cuda().train(train)
        packed_encoder = copy.deepcopy(padded_encoder)
        lengths = torch.tensor(self.LENGTHS, device="cuda")
        features = _packed_test_features(lengths, dtype=torch.float32, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            torch.manual_seed(0)
            padded_out, padded_lengths = padded_encoder(audio_signal=features, length=lengths)
            torch.manual_seed(0)
            packed = packed_encoder.forward_sequence_packed(features, lengths)
        assert packed.lengths.tolist() == padded_lengths.tolist()
        padded_valid = _valid_frames(padded_out, padded_lengths).float()
        _projected_loss(padded_valid).backward()
        _projected_loss(packed.data.float()).backward()
        assert _dropped_layers(padded_encoder) == _dropped_layers(packed_encoder) == [False, train, False]
        return packed.data.float(), padded_valid, _gradient_difference(packed_encoder, padded_encoder)

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction", ["pooling", "striding"])
    @pytest.mark.parametrize("reduction_position", [1, -1])
    def test_matches_padded_outputs_and_gradients(self, reduction, reduction_position):
        packed_out, padded_out, gradient_difference = self._run(reduction, reduction_position, autocast=False)
        torch.testing.assert_close(packed_out, padded_out, atol=1e-4, rtol=1e-4)
        # measured 6e-6 at most
        assert gradient_difference <= 1e-4

    @pytest.mark.unit
    @pytest.mark.parametrize("reduction", ["pooling", "striding"])
    @pytest.mark.parametrize("reduction_position", [1, -1])
    @pytest.mark.parametrize("train", [False, True])
    def test_bf16_autocast_matches_padded_outputs_and_gradients(self, reduction, reduction_position, train):
        packed_out, padded_out, gradient_difference = self._run(reduction, reduction_position, True, train=train)
        # measured 6e-2 at most on the outputs
        torch.testing.assert_close(packed_out, padded_out, atol=1.5e-1, rtol=1e-1)
        # measured 6e-3 at most: bf16 rounds differently in the padded and the packed kernels
        assert gradient_difference <= 3e-2


@pytest.mark.gpu
@pytest.mark.usefixtures("fast_triton_tiles", "disable_triton_autotune_benchmarking")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestPackedFastConformerSmoke:
    """A released FastConformer on real speech: the packed forward against the padded one.

    Parakeet 110M (hybrid TDT and CTC, ``dw_striding`` subsampling, rel_pos attention of width 64) encodes two AN4
    recordings padded and packed in evaluation mode.
    The padded forward runs the fused Triton kernel of the subsampling stack where Triton is available,
    while the packed form runs the stack layer by layer, so the two differ by that kernel's precision
    (1.7e-2 at most and 1.8e-4 on average over the two recordings, the same as the fused padded forward's
    deviation from the plain one); with the fusion off they agree to float32 rounding (1.5e-5 at most).
    The comparison runs with TF32 off in cuDNN,
    whose TF32 convolutions round the channels-last packed form differently from the padded one
    (1.6e-4 at most with TF32, 3.1e-5 with ``packed_channels_last`` off).
    """

    @pytest.mark.unit
    @pytest.mark.with_downloads
    def test_parakeet_110m_matches_padded_on_real_audio(self, test_data_dir, monkeypatch):
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
        from nemo.collections.asr.models import ASRModel
        from nemo.collections.asr.parts.preprocessing.segment import AudioSegment

        # loaded here rather than through the session fixture, so that a run without --with_downloads downloads nothing
        model = ASRModel.from_pretrained("parakeet-tdt_ctc-110m", map_location="cuda").eval()
        model.preprocessor.featurizer.dither = 0.0
        model.preprocessor.featurizer.pad_to = 0
        # a five-second and a one-second recording, so the padded batch holds real padding
        clips = [("ffmm", "cen2-ffmm-b.wav"), ("fash", "an253-fash-b.wav")]
        samples = [
            torch.as_tensor(
                AudioSegment.from_file(
                    os.path.join(test_data_dir, "an4_speaker", "an4", "wav", "an4_clstk", speaker, clip),
                    target_sr=16000,
                ).samples
            )
            for speaker, clip in clips
        ]
        audio = torch.nn.utils.rnn.pad_sequence(samples, batch_first=True).cuda()
        audio_lengths = torch.tensor([len(clip) for clip in samples], device="cuda")
        encoder = model.encoder
        stack = encoder.pre_encode.conv
        fused = stack.fuse_triton
        with torch.no_grad():
            features, feature_lengths = model.preprocessor(input_signal=audio, length=audio_lengths)
            packed = encoder.forward_sequence_packed(features, feature_lengths)
            errors = {}
            try:
                for fuse_triton in sorted({False, fused}):
                    stack.fuse_triton = fuse_triton
                    padded_out, padded_lengths = encoder(audio_signal=features, length=feature_lengths)
                    assert packed.lengths.tolist() == padded_lengths.tolist()
                    errors[fuse_triton] = (packed.data - _valid_frames(padded_out, padded_lengths)).abs().max().item()
            finally:
                stack.fuse_triton = fused
        assert errors[False] < 1e-4, errors
        assert errors.get(True, 0.0) < 5e-2, errors


class TestCacheAwareTraining:
    """Testing that training matches cache-aware streaming."""

    @pytest.mark.unit
    @pytest.mark.parametrize("subsampling", ["vggnet", "dw_striding_conv1d", "striding_conv1d"])
    def test_training_prefix_requires_causal_convolution(self, cache_aware_model_cfg, subsampling):
        encoder_cfg = cache_aware_model_cfg.encoder
        encoder_cfg.subsampling = subsampling
        encoder = ConformerEncoder.from_config_dict(encoder_cfg).cpu().train()
        features = torch.randn(1, encoder_cfg.feat_in, 16)
        expected_frames = features.size(-1)
        if subsampling == "striding_conv1d":
            expected_frames += encoder.streaming_cfg.pre_encode_cache_size[1]

        class ReachedFrontend(Exception):
            pass

        def check_input(module, args, kwargs):
            assert kwargs["x"].size(1) == kwargs["lengths"].item() == expected_frames
            raise ReachedFrontend

        with (
            encoder.pre_encode.register_forward_pre_hook(check_input, with_kwargs=True),
            pytest.raises(ReachedFrontend),
        ):
            encoder(audio_signal=features, length=torch.tensor([features.size(-1)]))

    @pytest.mark.unit
    def test_activation_checkpointing_preserves_pad_and_drop(self, cache_aware_model_cfg):
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

        torch.manual_seed(0)
        encoder = ConformerEncoder.from_config_dict(cache_aware_model_cfg.encoder).cpu().train()
        wrapped = copy.deepcopy(encoder)
        wrapped.pre_encode = checkpoint_wrapper(wrapped.pre_encode)
        features = torch.randn(1, cache_aware_model_cfg.encoder.feat_in, 128)
        lengths = torch.tensor([features.size(-1)])

        reference, reference_len = encoder(audio_signal=features, length=lengths)
        output, output_len = wrapped(audio_signal=features, length=lengths)
        assert output_len.tolist() == reference_len.tolist() == [16]
        torch.testing.assert_close(output, reference)

        grad = torch.randn_like(reference)
        reference.backward(grad)
        output.backward(grad)
        for parameter, wrapped_parameter in zip(encoder.parameters(), wrapped.parameters()):
            torch.testing.assert_close(wrapped_parameter.grad, parameter.grad)

    @pytest.mark.parametrize("n_frames", [7, 32])
    @pytest.mark.parametrize("subsampling", ["striding", "dw_striding"])
    def test_noncausal_train_matches_eval(self, cache_aware_model_cfg, n_frames, subsampling):
        """Noncausal training preserves output lengths and frame alignment."""
        torch.manual_seed(0)
        encoder_cfg = cache_aware_model_cfg.encoder
        encoder_cfg.update(
            n_layers=1, d_model=16, subsampling=subsampling, subsampling_conv_channels=8, causal_downsampling=False
        )
        model = ConformerEncoder.from_config_dict(encoder_cfg).cpu()
        feats = torch.randn(1, encoder_cfg.feat_in, n_frames)
        lengths = torch.tensor([n_frames])
        with torch.no_grad():
            model.eval()
            eval_out, eval_len = model(audio_signal=feats, length=lengths)
            model.train()
            train_out, train_len = model(audio_signal=feats, length=lengths)

        factor = encoder_cfg.subsampling_factor
        assert train_len.tolist() == eval_len.tolist() == [(n_frames + factor - 1) // factor]
        torch.testing.assert_close(train_out, eval_out)

    @pytest.mark.parametrize(
        "lengths,stream_in_train_mode",
        [((128,), False), ((127,), False), ((127, 73), False), pytest.param((128,), True, id="cached-training")],
    )
    @pytest.mark.parametrize(
        "att_context_size,context_index",
        [([16, 3], 0), ([[16, 3], [16, 1]], 0), ([[16, 3], [16, 1]], 1)],
    )
    def test_train_matches_streaming(
        self, cache_aware_model_cfg, lengths, stream_in_train_mode, att_context_size, context_index
    ):
        """Training matches real buffered streaming for partial chunks and ragged batches."""
        torch.manual_seed(0)
        encoder_cfg = cache_aware_model_cfg.encoder
        num_contexts = len(att_context_size) if isinstance(att_context_size[0], list) else 1
        encoder_cfg.att_context_size = att_context_size
        # Select each supported training lookahead deterministically for comparison with eval.
        encoder_cfg.att_context_probs = [float(i == context_index) for i in range(num_contexts)]
        model = EncDecCTCModel(cfg=cache_aware_model_cfg).cpu()
        encoder = model.encoder
        encoder.set_default_att_context_size(encoder.att_context_size_all[context_index])
        buffer = CacheAwareStreamingAudioBuffer(model, pad_and_drop_preencoded=True)
        for length in lengths:
            buffer.append_processed_signal(torch.randn(1, encoder_cfg.feat_in, length))
        feats, input_lengths = buffer.get_all_audios()

        model.train()
        with torch.no_grad():
            train_out, train_len = encoder(audio_signal=feats, length=input_lengths)

        model.train(stream_in_train_mode)
        cache_channel, cache_time, cache_len = encoder.get_initial_cache_state(batch_size=len(lengths))
        stream_out = [[] for _ in lengths]
        with torch.no_grad():
            for chunk, chunk_len in buffer:
                out, out_len, cache_channel, cache_time, cache_len = encoder.cache_aware_stream_step(
                    processed_signal=chunk,
                    processed_signal_length=chunk_len,
                    cache_last_channel=cache_channel,
                    cache_last_time=cache_time,
                    cache_last_channel_len=cache_len,
                    keep_all_outputs=buffer.is_buffer_empty(),
                    drop_extra_pre_encoded=encoder.streaming_cfg.drop_extra_pre_encoded,
                )
                for i, length in enumerate(out_len):
                    stream_out[i].append(out[i, :, :length])

        for i, outputs in enumerate(stream_out):
            streamed = torch.cat(outputs, dim=-1)
            assert streamed.shape[-1] == train_len[i].item()
            torch.testing.assert_close(train_out[i, :, : train_len[i]], streamed, atol=1e-5, rtol=1e-5)
