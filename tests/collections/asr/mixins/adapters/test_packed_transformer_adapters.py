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
"""Adapters of the Transformer encoder of ``modules.transformer`` over sequence-packed input, against the padded forward."""

import pytest
import torch
from omegaconf import OmegaConf

from nemo.collections.asr.modules.transformer.transformer_encoders import TransformerEncoderAdapter
from nemo.collections.asr.parts.packed_sequence import pack_encoder_output
from nemo.collections.asr.parts.submodules.adapters import (
    transformer_multi_head_attention_adapter_module as transformer_mha_adapters,
)
from nemo.collections.asr.parts.submodules.adapters.multi_head_attention_adapter_module import (
    MHAResidualAddAdapterStrategy,
)
from nemo.collections.asr.parts.submodules.packed_attention import PackedAttentionContext
from nemo.collections.common.parts import adapter_modules
from nemo.core.classes.mixins import AccessMixin, adapter_mixin_strategies

HIDDEN = 16
# adapter kind, adapter options
ADAPTER_CASES = [
    ("linear", dict(norm_position="pre")),
    ("linear", dict(norm_position="post")),
    ("mha", dict()),
    ("mha", dict(proj_dim=8)),
    ("mha", dict(proj_dim=-1)),
]
# unequal lengths, a sequence of one token and an empty one
LENGTHS = torch.tensor([9, 1, 0, 4, 9])


def _adapter_cfg(kind: str, **options):
    if kind == "linear":
        cfg = adapter_modules.LinearAdapterConfig(in_features=HIDDEN, dim=5, **options)
    elif kind == "mha":
        cfg = transformer_mha_adapters.TransformerMultiHeadAttentionAdapterConfig(
            hidden_size=HIDDEN, num_attention_heads=2, **options
        )
    else:
        raise ValueError(kind)
    return OmegaConf.structured(cfg)


def _encoder(pre_ln: bool = True, **overrides) -> TransformerEncoderAdapter:
    options = dict(num_layers=2, hidden_size=HIDDEN, inner_size=24, num_attention_heads=4, pre_ln=pre_ln)
    options.update(overrides)
    return TransformerEncoderAdapter(**options)


def _add_adapter(encoder: TransformerEncoderAdapter, name: str, kind: str, **options) -> None:
    """Add an adapter with random parameters: the default initialization makes every adapter the identity."""
    encoder.add_adapter(name, _adapter_cfg(kind, **options))
    for layer in encoder.layers:
        for parameter in layer.adapter_layer[name].parameters():
            torch.nn.init.normal_(parameter, std=0.3)


def _valid_rows(padded: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    return padded[torch.arange(padded.shape[1], device=padded.device)[None, :] < lengths[:, None].to(padded.device)]


def _padded_forward(encoder: TransformerEncoderAdapter, states: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    mask = (torch.arange(states.shape[1], device=states.device)[None, :] < lengths[:, None].to(states.device)).long()
    return _valid_rows(encoder(encoder_states=states, encoder_mask=mask), lengths)


def _packed_forward(encoder: TransformerEncoderAdapter, states: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    packed = pack_encoder_output(states, lengths.to(states.device))
    return encoder.forward_packed(packed.data, PackedAttentionContext(packed))


def _gradients(module: torch.nn.Module, inputs: torch.Tensor, loss: torch.Tensor) -> dict[str, torch.Tensor]:
    names, parameters = zip(*(item for item in module.named_parameters() if item[1].requires_grad))
    gradients = torch.autograd.grad(loss, (inputs,) + parameters)
    return dict(zip(("input",) + names, gradients))


class _OtherInputStrategy(MHAResidualAddAdapterStrategy):
    """A strategy of the adapter interface that gives the adapter one attention input other than its values."""

    def __init__(self, other_input: str):
        super().__init__()
        self.other_input = other_input

    def forward(self, input: dict, adapter: torch.nn.Module, *, module):
        other = input[self.other_input].flip(-1)
        return super().forward(dict(input, **{self.other_input: other}), adapter, module=module)


class TestPackedTransformerAdapters:
    @pytest.mark.unit
    @pytest.mark.parametrize("kind, options", ADAPTER_CASES)
    @pytest.mark.parametrize("pre_ln", [True, False])
    @pytest.mark.parametrize("training", [True, False])
    @pytest.mark.parametrize("mask_future", [False, True], ids=["full", "causal"])
    def test_matches_padded_outputs_and_gradients(self, kind, options, pre_ln, training, mask_future):
        """The attention adapters of a causal encoder attend causally, as under the padded causal mask."""
        torch.manual_seed(1)
        encoder = _encoder(pre_ln=pre_ln, mask_future=mask_future).double().train(training)
        states = torch.randn(len(LENGTHS), 9, HIDDEN, dtype=torch.float64, requires_grad=True)
        without_adapter = _packed_forward(encoder, states, LENGTHS).detach()
        _add_adapter(encoder, "adapter_0", kind, **options)
        encoder.double()

        packed = _packed_forward(encoder, states, LENGTHS)
        padded = _padded_forward(encoder, states, LENGTHS)
        torch.testing.assert_close(packed, padded)
        assert (packed - without_adapter).abs().max() > 1e-3
        packed_grads = _gradients(encoder, states, packed.square().sum())
        padded_grads = _gradients(encoder, states, padded.square().sum())
        # A key bias shifts every score of a query equally, so softmax gives it an exactly zero gradient.
        trained = {
            name: g for name, g in packed_grads.items() if "adapter_layer" in name and "key_net.bias" not in name
        }
        assert all(gradient.abs().max() > 0 for gradient in trained.values())
        for name, gradient in packed_grads.items():
            torch.testing.assert_close(gradient, padded_grads[name], msg=name)

    @pytest.mark.unit
    def test_linear_and_attention_adapters_together(self):
        torch.manual_seed(2)
        encoder = _encoder().double().train()
        _add_adapter(encoder, "linear_0", "linear")
        _add_adapter(encoder, "attention_0", "mha")
        encoder.double()
        states = torch.randn(len(LENGTHS), 9, HIDDEN, dtype=torch.float64, requires_grad=True)
        packed = _packed_forward(encoder, states, LENGTHS)
        padded = _padded_forward(encoder, states, LENGTHS)
        torch.testing.assert_close(packed, padded)
        packed_grads = _gradients(encoder, states, packed.square().sum())
        padded_grads = _gradients(encoder, states, padded.square().sum())
        for name, gradient in packed_grads.items():
            torch.testing.assert_close(gradient, padded_grads[name], msg=name)

        # one of the two disabled: the other still runs, as in the padded forward
        encoder.set_enabled_adapters("attention_0", enabled=False)
        only_linear = _packed_forward(encoder, states, LENGTHS)
        torch.testing.assert_close(only_linear, _padded_forward(encoder, states, LENGTHS))
        assert (only_linear - packed).abs().max() > 1e-3

    @pytest.mark.unit
    @pytest.mark.parametrize("kind", ["linear", "mha"])
    def test_disabled_adapter_does_not_run(self, kind):
        torch.manual_seed(3)
        encoder = _encoder().double().train()
        states = torch.randn(len(LENGTHS), 9, HIDDEN, dtype=torch.float64)
        without_adapter = _packed_forward(encoder, states, LENGTHS)
        # a disabled adapter with a strategy the packed form refuses is no reason either
        _add_adapter(encoder, "adapter_0", kind)
        for layer in encoder.layers:
            layer.adapter_layer["adapter_0"].adapter_strategy.l2_lambda = 0.1
        encoder.double()
        encoder.set_enabled_adapters(enabled=False)
        assert encoder.is_adapter_available()
        packed = _packed_forward(encoder, states, LENGTHS)
        torch.testing.assert_close(packed, without_adapter, rtol=0, atol=0)
        torch.testing.assert_close(packed, _padded_forward(encoder, states, LENGTHS))

    @pytest.mark.unit
    def test_attention_adapter_with_another_strategy(self):
        """The packed call is the adapter's own, so every strategy that calls the adapter reaches it."""
        torch.manual_seed(8)
        encoder = _encoder()
        _add_adapter(
            encoder, "adapter_0", "mha", adapter_strategy=adapter_mixin_strategies.ReturnResultAdapterStrategyConfig()
        )
        encoder.double().train()
        states = torch.randn(len(LENGTHS), 9, HIDDEN, dtype=torch.float64)
        torch.testing.assert_close(
            _packed_forward(encoder, states, LENGTHS), _padded_forward(encoder, states, LENGTHS)
        )

    @pytest.mark.unit
    @pytest.mark.parametrize("other_input", ["queries", "keys"])
    def test_strategy_with_distinct_attention_inputs_is_refused(self, other_input):
        """The packed attention adapter is self-attention over one tensor: distinct queries or keys are refused
        where taking the values alone would return another result than the padded forward."""
        torch.manual_seed(8)
        encoder = _encoder()
        _add_adapter(encoder, "adapter_0", "mha")
        encoder.double().train()
        states = torch.randn(len(LENGTHS), 9, HIDDEN, dtype=torch.float64)
        same_inputs = _padded_forward(encoder, states, LENGTHS)
        for layer in encoder.layers:
            layer.adapter_layer["adapter_0"].adapter_strategy = _OtherInputStrategy(other_input)
        assert (_padded_forward(encoder, states, LENGTHS) - same_inputs).abs().max() > 1e-3
        with pytest.raises(ValueError, match="query, key and value must be the same tensor"):
            _packed_forward(encoder, states, LENGTHS)

    @pytest.mark.unit
    @pytest.mark.parametrize("kind", ["linear", "mha"])
    def test_strategy_stochastic_depth(self, kind):
        """With probability one the strategy drops the adapter output in training mode, as in the padded forward."""
        torch.manual_seed(4)
        encoder = _encoder().double().train()
        states = torch.randn(len(LENGTHS), 9, HIDDEN, dtype=torch.float64)
        without_adapter = _packed_forward(encoder, states, LENGTHS)
        _add_adapter(encoder, "adapter_0", kind)
        for layer in encoder.layers:
            layer.adapter_layer["adapter_0"].adapter_strategy.stochastic_depth = 1.0
        encoder.double()
        packed = _packed_forward(encoder, states, LENGTHS)
        torch.testing.assert_close(packed, without_adapter)
        torch.testing.assert_close(packed, _padded_forward(encoder, states, LENGTHS))
        encoder.eval()
        packed = _packed_forward(encoder, states, LENGTHS)
        torch.testing.assert_close(packed, _padded_forward(encoder, states, LENGTHS))
        assert (packed - without_adapter).abs().max() > 1e-3

    @pytest.mark.unit
    @pytest.mark.parametrize("kind", ["linear", "mha"])
    def test_auxiliary_l2_loss_is_refused_in_training(self, kind):
        """The loss averages over padded batch rows; evaluation mode does not compute it and runs."""
        torch.manual_seed(5)
        encoder = _encoder()
        _add_adapter(encoder, "adapter_0", kind)
        for layer in encoder.layers:
            layer.adapter_layer["adapter_0"].adapter_strategy.l2_lambda = 0.1
        encoder.double().train()
        states = torch.randn(len(LENGTHS), 9, HIDDEN, dtype=torch.float64)
        with pytest.raises(NotImplementedError, match="adapter 'adapter_0'.*l2_lambda"):
            _packed_forward(encoder, states, LENGTHS)
        encoder.eval()
        torch.testing.assert_close(
            _packed_forward(encoder, states, LENGTHS), _padded_forward(encoder, states, LENGTHS)
        )

    @pytest.mark.unit
    @pytest.mark.parametrize("kind", ["linear", "mha"])
    @pytest.mark.parametrize("loss_off", ["access_cfg", "frozen"])
    def test_auxiliary_l2_loss_that_the_strategy_skips_runs_in_training(self, kind, loss_off):
        """With ``l2_lambda`` above zero the strategy computes no loss for an adapter when the
        ``compute_adapter_loss`` access setting is off or the adapter is frozen: the packed form runs."""
        torch.manual_seed(5)
        encoder = _encoder()
        states = torch.randn(len(LENGTHS), 9, HIDDEN, dtype=torch.float64, requires_grad=True)
        without_adapter = _packed_forward(encoder.double().train(), states, LENGTHS).detach()
        _add_adapter(encoder, "adapter_0", kind)
        for layer in encoder.layers:
            layer.adapter_layer["adapter_0"].adapter_strategy.l2_lambda = 0.1
            if loss_off == "frozen":
                layer.adapter_layer["adapter_0"].requires_grad_(False)
        encoder.double().train()
        if loss_off == "access_cfg":
            AccessMixin.update_access_cfg({"compute_adapter_loss": False})
        try:
            packed = _packed_forward(encoder, states, LENGTHS)
            padded = _padded_forward(encoder, states, LENGTHS)
            packed_grads = _gradients(encoder, states, packed.square().sum())
            padded_grads = _gradients(encoder, states, padded.square().sum())
        finally:
            encoder.layers[0].adapter_layer["adapter_0"].access_cfg.pop("compute_adapter_loss", None)
        torch.testing.assert_close(packed, padded)
        assert (packed - without_adapter).abs().max() > 1e-3
        for name, gradient in packed_grads.items():
            torch.testing.assert_close(gradient, padded_grads[name], msg=name)

    @pytest.mark.unit
    @pytest.mark.parametrize("pre_ln", [True, False])
    def test_causal_attention_adapter_with_full_dropout(self, pre_ln):
        """``attn_score_dropout=1.0`` drops every attention weight of a causal adapter in training,
        as in the padded forward: outputs and gradients match."""
        torch.manual_seed(9)
        encoder = _encoder(pre_ln=pre_ln, mask_future=True)
        _add_adapter(encoder, "adapter_0", "mha", attn_score_dropout=1.0)
        encoder.double().train()
        states = torch.randn(len(LENGTHS), 9, HIDDEN, dtype=torch.float64, requires_grad=True)
        packed = _packed_forward(encoder, states, LENGTHS)
        padded = _padded_forward(encoder, states, LENGTHS)
        torch.testing.assert_close(packed, padded)
        packed_grads = _gradients(encoder, states, packed.square().sum())
        padded_grads = _gradients(encoder, states, padded.square().sum())
        for name, gradient in packed_grads.items():
            torch.testing.assert_close(gradient, padded_grads[name], msg=name)

    @pytest.mark.unit
    @pytest.mark.parametrize("kind", ["linear", "mha"])
    def test_batch_without_tokens_keeps_gradient_edges(self, kind):
        """A rank without tokens connects every parameter to its output, adapters included."""
        encoder = _encoder()
        _add_adapter(encoder, "adapter_0", kind)
        encoder.train()
        states = torch.randn(2, 3, HIDDEN, requires_grad=True)
        output = _packed_forward(encoder, states, torch.zeros(2, dtype=torch.long))
        assert output.shape == (0, HIDDEN)
        gradients = _gradients(encoder, states, output.sum())
        assert all(not gradient.any() for gradient in gradients.values())

    @pytest.mark.unit
    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    @pytest.mark.parametrize("autocast", [False, True], ids=["fp32", "bf16"])
    def test_cuda_matches_the_float64_padded_reference(self, autocast):
        """Linear and attention adapters on CUDA: FlashAttention under bfloat16 autocast where it runs,
        memory-efficient or FlexAttention otherwise; the adapter with a projection has a head width of 4."""
        torch.manual_seed(6)
        encoder = _encoder()
        _add_adapter(encoder, "linear_0", "linear")
        _add_adapter(encoder, "attention_0", "mha", proj_dim=8)
        reference_encoder = _encoder()
        _add_adapter(reference_encoder, "linear_0", "linear")
        _add_adapter(reference_encoder, "attention_0", "mha", proj_dim=8)
        reference_encoder.load_state_dict(encoder.state_dict())
        encoder.cuda().eval()
        reference_encoder.double().eval()
        states = torch.randn(len(LENGTHS), 9, HIDDEN)
        reference = _padded_forward(reference_encoder, states.double(), LENGTHS)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            packed = _packed_forward(encoder, states.cuda(), LENGTHS.cuda())
        tolerance = 5e-2 if autocast else 1e-4
        torch.testing.assert_close(packed.double().cpu(), reference, atol=tolerance, rtol=tolerance)
