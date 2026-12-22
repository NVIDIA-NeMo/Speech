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

"""The fused activation and dropout kernel of the feed-forward hidden."""

import pytest
import torch

from nemo.collections.asr.parts.submodules.packed_attention import PackedAttentionContext
from nemo.collections.asr.parts.utils.activations import Swish
from nemo.collections.common.parts.utils import SquaredReLU
from nemo.core.utils.optional_libs import TRITON_AVAILABLE

if not TRITON_AVAILABLE:
    pytest.skip("requires Triton", allow_module_level=True)

from nemo.collections.asr.parts.triton import activation_dropout as kernels  # noqa: E402
from nemo.collections.asr.parts.triton.activation_dropout import (  # noqa: E402
    FUSED_ACTIVATIONS,
    activation_dropout,
    activation_dropout_linear,
    activation_dropout_mask,
    fused_activation_name,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

REFERENCE = {
    "identity": lambda x: x,
    "relu": torch.relu,
    "squared_relu": lambda x: torch.relu(x) ** 2,
    "silu": torch.nn.functional.silu,
    "gelu": torch.nn.functional.gelu,
}


def _seed(value: int) -> torch.Tensor:
    return torch.tensor([value], dtype=torch.int32, device="cuda")


class TestFusedActivationName:
    @pytest.mark.unit
    def test_registry_activations(self):
        assert fused_activation_name(torch.nn.Identity()) == "identity"
        assert fused_activation_name(torch.nn.ReLU()) == "relu"
        assert fused_activation_name(SquaredReLU()) == "squared_relu"
        assert fused_activation_name(torch.nn.SiLU()) == "silu"
        assert fused_activation_name(Swish()) == "silu"
        assert fused_activation_name(torch.nn.GELU()) == "gelu"
        assert set(FUSED_ACTIVATIONS) == {"identity", "relu", "squared_relu", "silu", "gelu"}

    @pytest.mark.unit
    def test_other_activations_are_not_fused(self):
        assert fused_activation_name(torch.nn.GELU(approximate="tanh")) is None
        assert fused_activation_name(torch.nn.Tanh()) is None
        assert fused_activation_name(torch.nn.Hardtanh()) is None

        class ReLUVariant(torch.nn.ReLU):
            def forward(self, x):
                return super().forward(x) * 2

        assert fused_activation_name(ReLUVariant()) is None


@requires_cuda
@pytest.mark.gpu
class TestActivationDropoutKernel:
    @pytest.mark.unit
    @pytest.mark.parametrize("activation", sorted(FUSED_ACTIVATIONS))
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_matches_reference_under_its_mask(self, activation, dtype):
        torch.manual_seed(0)
        x = (torch.randn(37, 1031, device="cuda") * 3).to(dtype).requires_grad_()
        d_out = torch.randn(37, 1031, device="cuda").to(dtype)
        p = 0.3
        out = activation_dropout(x, activation, p, seed=_seed(123))
        out.backward(d_out)
        keep = activation_dropout_mask(x.shape, p, _seed(123), x.device)
        reference = x.detach().double().requires_grad_()
        expected = torch.where(keep, REFERENCE[activation](reference) / (1 - p), 0.0)
        expected.backward(d_out.double())
        tolerance = dict(rtol=1e-5, atol=1e-5) if dtype == torch.float32 else dict(rtol=2e-2, atol=2e-2)
        assert out.dtype == dtype and x.grad.dtype == dtype
        torch.testing.assert_close(out.double(), expected, **tolerance)
        torch.testing.assert_close(x.grad.double(), reference.grad, **tolerance)
        assert 0.6 < keep.float().mean().item() < 0.8

    @pytest.mark.unit
    @pytest.mark.parametrize("activation", sorted(FUSED_ACTIVATIONS))
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("create_graph", [False, True])
    @pytest.mark.parametrize("incoming", [1.0, float("inf"), -float("inf"), float("nan")])
    def test_non_finite_values_match_the_separate_modules(self, activation, dtype, create_graph, incoming):
        # NaN and inf stay visible: a kernel that turned them into zeros would hide a diverged layer
        values = [float("nan"), float("inf"), -float("inf"), 1.5, -1.5, 0.0, -0.0]
        x = torch.tensor(values, device="cuda", dtype=dtype).repeat(64).requires_grad_()
        p = 0.5
        out = activation_dropout(x, activation, p, seed=_seed(5))
        (grad,) = torch.autograd.grad(out, x, torch.full_like(out, incoming), create_graph=create_graph)
        factor = activation_dropout_mask(x.shape, p, _seed(5), x.device).float() / (1 - p)
        reference = x.detach().float().requires_grad_()
        expected = REFERENCE[activation](reference) * factor
        (expected_grad,) = torch.autograd.grad(expected, reference, torch.full_like(expected, incoming))
        assert torch.isnan(out[0 :: len(values)]).all() and torch.isnan(expected[0 :: len(values)]).all()
        torch.testing.assert_close(out.float(), expected, rtol=1e-2, atol=1e-2, equal_nan=True)
        torch.testing.assert_close(grad.detach().float(), expected_grad, rtol=1e-2, atol=1e-2, equal_nan=True)

    @pytest.mark.unit
    def test_without_dropout_is_the_activation(self):
        x = torch.randn(5, 7, 64, device="cuda", requires_grad=True)
        out = activation_dropout(x, "silu", 0.0)
        out.sum().backward()
        reference = x.detach().requires_grad_()
        expected = torch.nn.functional.silu(reference)
        expected.sum().backward()
        torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(x.grad, reference.grad, rtol=1e-6, atol=1e-6)

    @pytest.mark.unit
    def test_mask_statistics(self):
        x = torch.ones(4_000_000, device="cuda")
        p = 0.35
        out = activation_dropout(x, "identity", p)
        kept = (out > 0).float().mean().item()
        # four standard deviations of the kept fraction of 4,000,000 Bernoulli draws
        assert abs(kept - (1 - p)) < 4 * ((1 - p) * p / 4_000_000) ** 0.5
        torch.testing.assert_close(out[out > 0], torch.full_like(out[out > 0], 1 / (1 - p)))
        # unbiased: the mean of the dropped-out activation is the mean of the activation
        assert abs(out.mean().item() - 1.0) < 2e-3

    @pytest.mark.unit
    def test_seed_determines_the_mask_and_calls_draw_fresh_ones(self):
        x = torch.randn(3, 1000, device="cuda")
        same = [activation_dropout(x, "relu", 0.5, seed=_seed(7)) for _ in range(2)]
        torch.testing.assert_close(same[0], same[1], rtol=0.0, atol=0.0)
        assert not torch.equal(same[0], activation_dropout(x, "relu", 0.5, seed=_seed(8)))
        torch.manual_seed(11)
        fresh = [activation_dropout(x, "relu", 0.5) for _ in range(2)]
        assert not torch.equal(fresh[0], fresh[1])
        torch.manual_seed(11)
        torch.testing.assert_close(activation_dropout(x, "relu", 0.5), fresh[0], rtol=0.0, atol=0.0)
        # a 64-bit seed is taken modulo 2**31
        wide = torch.tensor([2**31 + 7], dtype=torch.int64, device="cuda")
        torch.testing.assert_close(activation_dropout(x, "relu", 0.5, seed=wide), same[0], rtol=0.0, atol=0.0)

    @pytest.mark.unit
    def test_saves_the_input_and_the_seed_only(self):
        x = torch.randn(64, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append((t.dtype, t.numel())) or t, lambda t: t):
            out = activation_dropout(x, "squared_relu", 0.1)
        assert sorted(saved, key=str) == [(torch.bfloat16, x.numel()), (torch.int32, 1)]
        out.sum().backward()
        assert x.grad.shape == x.shape

    @pytest.mark.unit
    def test_cuda_graph_replays_draw_fresh_masks_and_follow_new_contents(self):
        torch.manual_seed(3)
        x = torch.randn(8, 512, device="cuda", requires_grad=True)
        d_out = torch.randn(8, 512, device="cuda")
        static_grad = torch.empty_like(x)

        def step():
            x.grad = None
            out = activation_dropout(x, "gelu", 0.25)
            out.backward(d_out)
            static_grad.copy_(x.grad)
            return out

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = step()
        outputs = []
        for _ in range(2):
            graph.replay()
            torch.cuda.synchronize()
            outputs.append(static_out.clone())
            kept = static_out != 0
            # the kept entries hold the activation scaled by 1 / (1 - p), the gradient follows the same mask
            expected = torch.nn.functional.gelu(x.detach()) / 0.75
            torch.testing.assert_close(static_out[kept], expected[kept], rtol=1e-5, atol=1e-5)
            assert torch.equal(static_grad != 0, kept | (d_out == 0))
        assert not torch.equal(outputs[0] != 0, outputs[1] != 0)
        with torch.no_grad():
            x.copy_(torch.randn_like(x) * 2)
        graph.replay()
        torch.cuda.synchronize()
        kept = static_out != 0
        torch.testing.assert_close(
            static_out[kept], (torch.nn.functional.gelu(x.detach()) / 0.75)[kept], rtol=1e-5, atol=1e-5
        )

    @pytest.mark.unit
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("bias", [True, False])
    def test_with_the_linear_layer_matches_the_separate_modules(self, dtype, bias):
        torch.manual_seed(0)
        linear = torch.nn.Linear(96, 24, bias=bias).cuda().to(dtype)
        x = torch.randn(3, 11, 96, device="cuda", dtype=dtype, requires_grad=True)
        d_out = torch.randn(3, 11, 24, device="cuda", dtype=dtype)
        p = 0.4
        out = activation_dropout_linear(x, "squared_relu", p, linear.weight, linear.bias, seed=_seed(5))
        out.backward(d_out)
        keep = activation_dropout_mask(x.shape, p, _seed(5), x.device)
        reference = torch.nn.Linear(96, 24, bias=bias).cuda().double()
        reference.load_state_dict(linear.state_dict())
        x_ref = x.detach().double().requires_grad_()
        expected = reference(torch.where(keep, torch.relu(x_ref) ** 2 / (1 - p), 0.0))
        expected.backward(d_out.double())
        assert out.dtype == dtype

        def close(actual, reference_value):
            # the absolute tolerance follows the tensor's magnitude: a sum of rounded products cancels at times
            relative = 1e-4 if dtype == torch.float32 else 2e-2
            scale = float(reference_value.detach().abs().max())
            torch.testing.assert_close(actual.double(), reference_value, rtol=relative, atol=relative * scale)

        close(out, expected)
        close(x.grad, x_ref.grad)
        close(linear.weight.grad, reference.weight.grad)
        if bias:
            close(linear.bias.grad, reference.bias.grad)

    @pytest.mark.unit
    def test_with_the_linear_layer_under_autocast(self):
        torch.manual_seed(0)
        linear = torch.nn.Linear(64, 16).cuda()
        x = torch.randn(5, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        saved = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
                out = activation_dropout_linear(x, "silu", 0.2, linear.weight, linear.bias, seed=_seed(9))
        assert out.dtype == torch.bfloat16
        # the pre-activation, the seed and the weight; no activation output, mask or linear input
        assert {(str(t.dtype), t.numel()) for t in saved} == {
            ("torch.bfloat16", x.numel()),
            ("torch.float32", linear.weight.numel()),
            ("torch.int32", 1),
        }
        out.float().sum().backward()
        keep = activation_dropout_mask(x.shape, 0.2, _seed(9), x.device)
        hidden = torch.where(keep, torch.nn.functional.silu(x.detach().float()) / 0.8, 0.0)
        torch.testing.assert_close(linear.weight.grad, hidden.sum(0).expand(16, 64), rtol=2e-2, atol=2e-2)
        assert linear.bias.grad.dtype == torch.float32
        torch.testing.assert_close(linear.bias.grad, torch.full((16,), 5.0, device="cuda"))
        assert x.grad.dtype == torch.bfloat16

    @pytest.mark.unit
    def test_rejects_what_the_kernels_cannot_take(self):
        x = torch.randn(4, 8, device="cuda")
        with pytest.raises(RuntimeError, match="CUDA"):
            activation_dropout(x.cpu(), "relu", 0.1)
        with pytest.raises(TypeError, match="float32, bfloat16 or float16"):
            activation_dropout(x.double(), "relu", 0.1)
        with pytest.raises(ValueError, match="unknown activation 'tanh'"):
            activation_dropout(x, "tanh", 0.1)
        with pytest.raises(ValueError, match=r"p must be in \[0, 1\)"):
            activation_dropout(x, "relu", 1.0)
        for seed in (torch.tensor([1, 2], device="cuda"), torch.tensor([1.0], device="cuda")):
            with pytest.raises(ValueError, match="seed must have one int32 or int64 element"):
                activation_dropout(x, "relu", 0.1, seed=seed)
            with pytest.raises(ValueError, match="seed must have one int32 or int64 element"):
                activation_dropout_mask((4, 8), 0.1, seed, x.device)
        with pytest.raises(TypeError, match="seed must be a tensor, got int"):
            activation_dropout(x, "relu", 0.1, seed=7)
        with pytest.raises(TypeError, match="seed must be a tensor, got int"):
            activation_dropout_mask((4, 8), 0.1, 7, x.device)
        for p in (1.5, -1.0, float("nan")):
            with pytest.raises(ValueError, match=r"p must be in \[0, 1\]"):
                activation_dropout_mask((4, 8), p, _seed(1), x.device)
        with pytest.raises(ValueError, match="got a scalar"):
            activation_dropout_linear(x.sum(), "relu", 0.1, torch.ones(2, 8, device="cuda"), None)
        assert activation_dropout(x[:0], "relu", 0.1).shape == (0, 8)


@requires_cuda
@pytest.mark.gpu
class TestBroadcastActivationDropout:
    """One mask over the last axis per sequence, shared by its positions, read from a (sequences, D) matrix."""

    # widths below, at and above the kernel's tile of 1,024, so a row takes a partial tile, one tile, or two
    WIDTHS = [48, 1024, 1536]

    @pytest.mark.unit
    @pytest.mark.parametrize("activation", sorted(FUSED_ACTIVATIONS))
    @pytest.mark.parametrize("width", WIDTHS)
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_padded_states_match_reference_under_their_masks(self, activation, width, dtype):
        torch.manual_seed(0)
        x = (torch.randn(3, 37, width, device="cuda") * 3).to(dtype).requires_grad_()
        d_out = torch.randn(3, 37, width, device="cuda").to(dtype)
        p = 0.3
        out = activation_dropout(x, activation, p, broadcast=True, seed=_seed(123))
        out.backward(d_out)
        keep = activation_dropout_mask((3, width), p, _seed(123), x.device)
        reference = x.detach().double().requires_grad_()
        expected = torch.where(keep[:, None, :], REFERENCE[activation](reference) / (1 - p), 0.0)
        expected.backward(d_out.double())
        tolerance = dict(rtol=1e-5, atol=1e-5) if dtype == torch.float32 else dict(rtol=2e-2, atol=2e-2)
        assert out.dtype == dtype and x.grad.dtype == dtype
        torch.testing.assert_close(out.double(), expected, **tolerance)
        torch.testing.assert_close(x.grad.double(), reference.grad, **tolerance)
        # a sequence drops the same features at every position, and every sequence its own
        for sequence in range(3):
            dropped = out[sequence][:, ~keep[sequence]]
            assert torch.equal(dropped, torch.zeros_like(dropped))
        assert not torch.equal(keep[0], keep[1]) and 0.5 < keep.float().mean().item() < 0.9

    @pytest.mark.unit
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_packed_states_take_the_mask_of_their_sequence(self, dtype):
        torch.manual_seed(0)
        lengths = torch.tensor([4, 1, 0, 6], device="cuda")
        context = PackedAttentionContext.from_lengths(lengths)
        x = (torch.randn(11, 1000, device="cuda") * 3).to(dtype).requires_grad_()
        d_out = torch.randn(11, 1000, device="cuda").to(dtype)
        p = 0.4
        out = activation_dropout(
            x, "silu", p, broadcast=True, sequence_ids=context.sequence_ids, num_sequences=4, seed=_seed(5)
        )
        out.backward(d_out)
        keep = activation_dropout_mask((4, 1000), p, _seed(5), x.device)[context.sequence_ids]
        reference = x.detach().double().requires_grad_()
        expected = torch.where(keep, torch.nn.functional.silu(reference) / (1 - p), 0.0)
        expected.backward(d_out.double())
        tolerance = dict(rtol=1e-5, atol=1e-5) if dtype == torch.float32 else dict(rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(out.double(), expected, **tolerance)
        torch.testing.assert_close(x.grad.double(), reference.grad, **tolerance)
        # the rows of a sequence share their mask, the sequences differ; a zero input is zero under either mask
        assert torch.equal(out[~keep], torch.zeros_like(out[~keep])) and (out != 0)[keep & (x.detach() != 0)].all()
        sequences = keep.split(lengths.tolist())
        assert all(torch.equal(rows, rows[:1].expand_as(rows)) for rows in sequences)
        assert not torch.equal(sequences[0][0], sequences[3][0])

    @pytest.mark.unit
    def test_masks_differ_per_sequence_and_per_call(self):
        torch.manual_seed(0)
        x = torch.ones(4, 16, 1000, device="cuda")
        p = 0.35
        out = activation_dropout(x, "identity", p, broadcast=True)
        kept = out != 0
        assert torch.equal(kept, kept[:, :1].expand_as(kept))
        assert not torch.equal(kept[0, 0], kept[1, 0])
        torch.testing.assert_close(out[kept], torch.full_like(out[kept], 1 / (1 - p)))
        # four thousand Bernoulli draws of the feature masks: four standard deviations of the kept fraction
        assert abs(kept[:, 0].float().mean().item() - (1 - p)) < 4 * ((1 - p) * p / 4000) ** 0.5
        assert not torch.equal(kept, activation_dropout(x, "identity", p, broadcast=True) != 0)
        same = [activation_dropout(x, "identity", p, broadcast=True, seed=_seed(3)) for _ in range(2)]
        torch.testing.assert_close(same[0], same[1], rtol=0.0, atol=0.0)

    @pytest.mark.unit
    def test_identity_saves_the_masks_alone_and_drops_the_gradient(self):
        x = torch.randn(8, 64, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append((t.dtype, t.numel())) or t, lambda t: t):
            out = activation_dropout(x, "identity", 0.1, broadcast=True, seed=_seed(11))
        assert sorted(saved, key=str) == [(torch.bool, 8 * 4096), (torch.int32, 1)]
        d_out = torch.randn_like(out)
        out.backward(d_out)
        # the mask itself is the oracle: an input of exactly zero (bfloat16 randn draws a few) is zero either way
        kept = activation_dropout_mask((8, 4096), 0.1, _seed(11), x.device)[:, None, :].expand_as(out)
        torch.testing.assert_close(out[kept], (x.detach() / 0.9)[kept], rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(x.grad[kept], (d_out / 0.9)[kept], rtol=1e-2, atol=1e-2)
        assert torch.equal(out[~kept], torch.zeros_like(out[~kept]))
        assert torch.equal(x.grad[~kept], torch.zeros_like(x.grad[~kept]))
        # sequence-packed states save their sequence ids as well, never a mask of their own size
        context = PackedAttentionContext.from_lengths(torch.tensor([300, 212], device="cuda"))
        packed = torch.randn(512, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        saved.clear()
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append((t.dtype, t.numel())) or t, lambda t: t):
            out = activation_dropout(
                packed, "identity", 0.1, broadcast=True, sequence_ids=context.sequence_ids, num_sequences=2
            )
        assert sorted(saved, key=str) == [(torch.bool, 2 * 4096), (torch.int32, 1), (torch.int64, 512)]
        out.sum().backward()
        assert packed.grad.shape == packed.shape
        # without the broadcast the identity saves the seed alone
        saved.clear()
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append((t.dtype, t.numel())) or t, lambda t: t):
            activation_dropout(x, "identity", 0.1).sum().backward()
        assert saved == [(torch.int32, 1)]

    @pytest.mark.unit
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_with_the_linear_layer_matches_the_separate_modules(self, dtype):
        torch.manual_seed(0)
        linear = torch.nn.Linear(96, 24).cuda().to(dtype)
        reference = torch.nn.Linear(96, 24).cuda().double()
        reference.load_state_dict(linear.state_dict())
        p = 0.4

        def close(actual, reference_value):
            relative = 1e-4 if dtype == torch.float32 else 2e-2
            scale = float(reference_value.detach().abs().max())
            torch.testing.assert_close(actual.double(), reference_value, rtol=relative, atol=relative * scale)

        # padded states: one mask per batch row
        x = torch.randn(3, 11, 96, device="cuda", dtype=dtype, requires_grad=True)
        d_out = torch.randn(3, 11, 24, device="cuda", dtype=dtype)
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
            out = activation_dropout_linear(
                x, "squared_relu", p, linear.weight, linear.bias, broadcast=True, seed=_seed(5)
            )
        # the pre-activation, the seed, the three masks and the weight
        assert sorted((str(t.dtype), t.numel()) for t in saved) == sorted(
            [(str(dtype), x.numel()), ("torch.int32", 1), ("torch.bool", 3 * 96), (str(dtype), linear.weight.numel())]
        )
        out.backward(d_out)
        keep = activation_dropout_mask((3, 96), p, _seed(5), x.device)
        x_ref = x.detach().double().requires_grad_()
        expected = reference(torch.where(keep[:, None, :], torch.relu(x_ref) ** 2 / (1 - p), 0.0))
        expected.backward(d_out.double())
        close(out, expected)
        close(x.grad, x_ref.grad)
        close(linear.weight.grad, reference.weight.grad)
        close(linear.bias.grad, reference.bias.grad)

        # sequence-packed states: the mask of the row's sequence
        linear.zero_grad()
        reference.zero_grad()
        context = PackedAttentionContext.from_lengths(torch.tensor([5, 6], device="cuda"))
        packed = torch.randn(11, 96, device="cuda", dtype=dtype, requires_grad=True)
        d_out = torch.randn(11, 24, device="cuda", dtype=dtype)
        out = activation_dropout_linear(
            packed,
            "squared_relu",
            p,
            linear.weight,
            linear.bias,
            broadcast=True,
            sequence_ids=context.sequence_ids,
            num_sequences=2,
            seed=_seed(6),
        )
        out.backward(d_out)
        keep = activation_dropout_mask((2, 96), p, _seed(6), x.device)[context.sequence_ids]
        packed_ref = packed.detach().double().requires_grad_()
        expected = reference(torch.where(keep, torch.relu(packed_ref) ** 2 / (1 - p), 0.0))
        expected.backward(d_out.double())
        close(out, expected)
        close(packed.grad, packed_ref.grad)
        close(linear.weight.grad, reference.weight.grad)

    @pytest.mark.unit
    def test_cuda_graph_replays_draw_fresh_sequence_masks(self):
        torch.manual_seed(3)
        x = torch.randn(2, 8, 512, device="cuda", requires_grad=True)

        def step():
            x.grad = None
            out = activation_dropout(x, "relu", 0.25, broadcast=True)
            out.sum().backward()
            return out

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = step()
        masks = []
        for _ in range(2):
            graph.replay()
            torch.cuda.synchronize()
            kept = static_out != 0
            masks.append(kept.clone())
            # one feature mask per sequence: a kept feature is nonzero wherever the activation is, so is its gradient
            assert torch.equal(kept, kept.any(1, keepdim=True) & (x.detach() > 0))
            torch.testing.assert_close(static_out[kept], (torch.relu(x.detach()) / 0.75)[kept], rtol=1e-5, atol=1e-5)
            assert torch.equal(x.grad != 0, kept)
        assert not torch.equal(masks[0], masks[1])

    @pytest.mark.unit
    def test_rejects_states_without_a_batch_axis_or_a_mismatched_packing(self):
        flat = torch.randn(5, 7, device="cuda")
        ids = torch.zeros(5, dtype=torch.int64, device="cuda")
        # token-flat states without their packing would share one mask over the batch
        with pytest.raises(ValueError, match="padded states"):
            activation_dropout(flat, "relu", 0.1, broadcast=True)
        with pytest.raises(ValueError, match="padded states"):
            activation_dropout(flat[0], "relu", 0.1, broadcast=True)
        with pytest.raises(ValueError, match="num_sequences"):
            activation_dropout(flat, "relu", 0.1, broadcast=True, sequence_ids=ids)
        with pytest.raises(ValueError, match="sequence of every row"):
            activation_dropout(
                torch.randn(2, 5, 7, device="cuda"), "relu", 0.1, broadcast=True, sequence_ids=ids, num_sequences=1
            )
        with pytest.raises(ValueError, match="sequence of every row"):
            activation_dropout(flat, "relu", 0.1, broadcast=True, sequence_ids=ids[:3], num_sequences=1)
        with pytest.raises(ValueError, match="need broadcast=True"):
            activation_dropout(flat, "relu", 0.1, sequence_ids=ids, num_sequences=1)
        with pytest.raises(ValueError, match="needs sequence_ids"):
            activation_dropout(torch.randn(2, 5, 7, device="cuda"), "relu", 0.1, broadcast=True, num_sequences=2)
        with pytest.raises(TypeError, match="int32 or int64"):
            activation_dropout(flat, "relu", 0.1, broadcast=True, sequence_ids=ids.float(), num_sequences=1)
        with pytest.raises(TypeError, match="Python int"):
            activation_dropout(flat, "relu", 0.1, broadcast=True, sequence_ids=ids, num_sequences=2.0)
        with pytest.raises(ValueError, match="not be negative"):
            activation_dropout(flat, "relu", 0.1, broadcast=True, sequence_ids=ids, num_sequences=-1)
        with pytest.raises(ValueError, match="cannot belong to zero sequences"):
            activation_dropout(flat, "relu", 0.1, broadcast=True, sequence_ids=ids, num_sequences=0)
        with pytest.raises(ValueError, match="device of x"):
            activation_dropout(flat, "relu", 0.1, broadcast=True, sequence_ids=ids.cpu(), num_sequences=1)
        # non-contiguous ids give the contiguous result
        strided = torch.tensor([0, 7, 1, 7, 0, 7, 1, 7, 0, 7], device="cuda")[::2]
        same = activation_dropout(
            flat, "relu", 0.1, broadcast=True, sequence_ids=strided, num_sequences=2, seed=_seed(4)
        )
        torch.testing.assert_close(
            same,
            activation_dropout(
                flat, "relu", 0.1, broadcast=True, sequence_ids=strided.contiguous(), num_sequences=2, seed=_seed(4)
            ),
            rtol=0.0,
            atol=0.0,
        )
        # an id outside the mask matrix drops its row whole instead of reading past the matrix, forward and backward
        wild = torch.tensor([0, -1, 1, 2, 2**62], device="cuda")
        x = torch.randn(5, 7, device="cuda", requires_grad=True)
        out = activation_dropout(x, "identity", 0.3, broadcast=True, sequence_ids=wild, num_sequences=2, seed=_seed(9))
        out.sum().backward()
        keep = activation_dropout_mask((2, 7), 0.3, _seed(9), x.device)
        torch.testing.assert_close(out[[0, 2]], torch.where(keep, x.detach()[[0, 2]] / 0.7, 0.0))
        assert torch.equal(out[[1, 3, 4]], torch.zeros(3, 7, device="cuda"))
        assert torch.equal(x.grad[[1, 3, 4]], torch.zeros(3, 7, device="cuda"))
        # empty batches, empty sequences and dropout zero
        assert activation_dropout(torch.randn(0, 5, 7, device="cuda"), "relu", 0.1, broadcast=True).shape == (0, 5, 7)
        assert activation_dropout(torch.randn(3, 0, 7, device="cuda"), "relu", 0.1, broadcast=True).shape == (3, 0, 7)
        empty = PackedAttentionContext.from_lengths(torch.tensor([0, 0], device="cuda"))
        assert activation_dropout(
            flat[:0], "relu", 0.1, broadcast=True, sequence_ids=empty.sequence_ids, num_sequences=2
        ).shape == (0, 7)
        padded = torch.randn(2, 5, 7, device="cuda")
        torch.testing.assert_close(activation_dropout(padded, "relu", 0.0, broadcast=True), torch.relu(padded))


@requires_cuda
@pytest.mark.gpu
class TestDropoutScale:
    """The kept elements are scaled by ``1 / (1 - p)`` in float32: in bfloat16 that scale would round to 1.109375."""

    @pytest.mark.unit
    @pytest.mark.parametrize("broadcast", [False, True])
    @pytest.mark.parametrize("create_graph", [False, True])
    def test_bfloat16_states_are_scaled_in_float32(self, broadcast, create_graph):
        torch.manual_seed(0)
        p = 0.1
        x = (torch.rand(4, 50, 64, device="cuda") + 0.5).to(torch.bfloat16).requires_grad_()
        incoming = (torch.rand(4, 50, 64, device="cuda") + 0.5).to(torch.bfloat16)
        out = activation_dropout(x, "relu", p, broadcast=broadcast)
        (grad,) = torch.autograd.grad(out, x, incoming, create_graph=create_graph)
        kept = out != 0
        assert 0.8 < kept.float().mean().item() < 0.97
        scaled = (x.detach().float() * (1.0 / (1.0 - p))).to(torch.bfloat16)
        scaled_grad = (incoming.float() * (1.0 / (1.0 - p))).to(torch.bfloat16)
        assert torch.equal(out.detach(), torch.where(kept, scaled, 0.0))
        assert torch.equal(grad.detach(), torch.where(kept, scaled_grad, 0.0))
        # and the scale rounded to bfloat16 gives other values, so the comparison above tells them apart
        assert not torch.equal(scaled, x.detach() * torch.tensor(1.0 / (1.0 - p), dtype=torch.bfloat16))


@requires_cuda
@pytest.mark.gpu
class TestActivationDropoutDevice:
    """The kernels launch on the device of their tensors, not on the current CUDA device."""

    @pytest.mark.unit
    @pytest.mark.parametrize("broadcast", [False, True])
    def test_every_launch_makes_the_device_of_the_tensors_current(self, broadcast, monkeypatch):
        entered = []

        class RecordingDevice(torch.cuda.device):
            def __init__(self, device):
                entered.append(torch.device(device))
                super().__init__(device)

        x = torch.randn(3, 5, 8, device="cuda:0", requires_grad=True)
        weight = torch.randn(4, 8, device="cuda:0", requires_grad=True)
        monkeypatch.setattr(torch.cuda, "device", RecordingDevice)
        out = activation_dropout_linear(x, "squared_relu", 0.5, weight, None, broadcast=broadcast)
        launches = len(entered)
        # the forward kernel, and the mask kernel of the broadcast mask
        assert launches == (2 if broadcast else 1)
        out.sum().backward()
        # the backward recomputes the hidden and runs the backward kernel
        assert len(entered) == launches + 2
        assert set(entered) == {x.device}

    @pytest.mark.unit
    @pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires at least 2 CUDA devices")
    @pytest.mark.parametrize("broadcast", [False, True])
    def test_on_a_device_that_is_not_current(self, broadcast):
        assert torch.cuda.current_device() == 0
        device = torch.device("cuda:1")
        torch.manual_seed(3)
        x = torch.randn(3, 5, 8, device=device, requires_grad=True)
        weight = torch.randn(4, 8, device=device, requires_grad=True)
        seed = _seed(11)
        out = activation_dropout_linear(x, "squared_relu", 0.5, weight, None, broadcast=broadcast, seed=seed)
        keep = activation_dropout_mask((3, 8) if broadcast else tuple(x.shape), 0.5, seed, device)
        assert keep.device == device
        if broadcast:
            keep = keep[:, None, :]
        expected = torch.nn.functional.linear(torch.relu(x).square() * keep / 0.5, weight)
        torch.testing.assert_close(out, expected)
        grads = torch.autograd.grad(out.sum(), [x, weight])
        expected_grads = torch.autograd.grad(expected.sum(), [x, weight])
        for grad, expected_grad in zip(grads, expected_grads):
            torch.testing.assert_close(grad, expected_grad)
        assert torch.cuda.current_device() == 0


@requires_cuda
@pytest.mark.gpu
class TestActivationDropoutEdgeCases:
    @pytest.mark.unit
    @pytest.mark.parametrize("seed", [7, 2**31 + 7, -1, 2**32 + 5])
    def test_mask_helper_takes_the_seed_as_the_operation_does(self, seed):
        seed = torch.tensor([seed], dtype=torch.int64, device="cuda")
        x = torch.ones(4, 6, 64, device="cuda")
        out = activation_dropout(x, "identity", 0.5, seed=seed)
        assert torch.equal(out != 0, activation_dropout_mask(x.shape, 0.5, seed, x.device))
        out = activation_dropout(x, "identity", 0.5, broadcast=True, seed=seed)
        assert torch.equal((out != 0)[:, 0], activation_dropout_mask((4, 64), 0.5, seed, x.device))

    @pytest.mark.unit
    @pytest.mark.parametrize("shape, d_out", [((3, 0), 4), ((3, 5), 0), ((0, 5), 4), ((2, 0, 5), 4)])
    def test_empty_axes_match_the_separate_modules(self, shape, d_out):
        torch.manual_seed(0)
        x = torch.randn(shape, device="cuda", requires_grad=True)
        reference = x.detach().clone().requires_grad_()
        linear = torch.nn.Linear(shape[-1], d_out).cuda()
        out = activation_dropout_linear(x, "silu", 0.2, linear.weight, linear.bias, seed=_seed(3))
        out.sum().backward()
        grads = linear.weight.grad.clone(), linear.bias.grad.clone()
        linear.zero_grad()
        keep = activation_dropout_mask(x.shape, 0.2, _seed(3), x.device)
        expected = linear(torch.where(keep, torch.nn.functional.silu(reference) / 0.8, 0.0))
        expected.sum().backward()
        assert out.shape == expected.shape and x.grad.shape == x.shape
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(x.grad, reference.grad)
        torch.testing.assert_close(grads[0], linear.weight.grad)
        torch.testing.assert_close(grads[1], linear.bias.grad)

    @pytest.mark.unit
    @pytest.mark.parametrize("activation", sorted(FUSED_ACTIVATIONS))
    @pytest.mark.parametrize("broadcast", [False, True])
    def test_second_derivatives_match_the_separate_modules(self, activation, broadcast, monkeypatch):
        """A backward with ``create_graph`` is differentiable; a plain backward stays in the kernels."""
        torch.manual_seed(0)
        calls = []
        differentiable = kernels._differentiable_backward
        monkeypatch.setattr(
            kernels, "_differentiable_backward", lambda *args: calls.append(1) or differentiable(*args)
        )
        linear = torch.nn.Linear(16, 4).cuda()
        x = torch.randn(3, 5, 16, device="cuda", requires_grad=True)
        if broadcast:
            keep = activation_dropout_mask((3, 16), 0.25, _seed(5), x.device)[:, None].expand(3, 5, 16)
        else:
            keep = activation_dropout_mask(x.shape, 0.25, _seed(5), x.device)

        def fused(states):
            return activation_dropout_linear(
                states, activation, 0.25, linear.weight, linear.bias, broadcast=broadcast, seed=_seed(5)
            )

        def separate(states):
            return linear(torch.where(keep, REFERENCE[activation](states) / 0.75, 0.0))

        results = []
        for forward in (fused, separate):
            states = x.detach().clone().requires_grad_()
            linear.zero_grad()
            (d_states,) = torch.autograd.grad(forward(states).pow(3).sum(), states, create_graph=True)
            d_states.pow(2).sum().backward()
            results.append((d_states.detach(), states.grad, linear.weight.grad.clone(), linear.bias.grad.clone()))
        assert calls
        for got, expected in zip(*results):
            torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)
        # the operation alone
        results = []
        for forward in (
            lambda states: activation_dropout(states, activation, 0.25, broadcast=broadcast, seed=_seed(5)),
            lambda states: torch.where(keep, REFERENCE[activation](states) / 0.75, 0.0),
        ):
            states = x.detach().clone().requires_grad_()
            (d_states,) = torch.autograd.grad(forward(states).pow(3).sum(), states, create_graph=True)
            d_states.pow(2).sum().backward()
            results.append((d_states.detach(), states.grad))
        for got, expected in zip(*results):
            torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)
        # the first-order backward runs the kernels
        del calls[:]
        fused(x).sum().backward()
        activation_dropout(x, activation, 0.25, seed=_seed(5)).sum().backward()
        assert not calls

    @pytest.mark.unit
    def test_second_derivatives_of_packed_states(self):
        """Packed rows take the mask of their sequence in the differentiated backward; a row outside is dropped."""
        torch.manual_seed(0)
        ids = torch.tensor([0, 0, 1, 5, 1, -1], device="cuda")
        x = torch.randn(6, 16, device="cuda", requires_grad=True)
        masks = activation_dropout_mask((2, 16), 0.25, _seed(5), x.device)
        keep = torch.stack([masks[i] if 0 <= i < 2 else torch.zeros_like(masks[0]) for i in ids.tolist()])
        results = []
        for forward in (
            lambda states: activation_dropout(
                states, "gelu", 0.25, broadcast=True, sequence_ids=ids, num_sequences=2, seed=_seed(5)
            ),
            lambda states: torch.where(keep, REFERENCE["gelu"](states) / 0.75, 0.0),
        ):
            states = x.detach().clone().requires_grad_()
            # the offset gives the dropped rows a nonzero output gradient, so their factor counts
            (d_states,) = torch.autograd.grad((forward(states) + 1).pow(3).sum(), states, create_graph=True)
            d_states.pow(2).sum().backward()
            results.append((d_states.detach(), states.grad))
        for got, expected in zip(*results):
            torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)
        assert torch.equal(results[0][0][[3, 5]], torch.zeros(2, 16, device="cuda"))
