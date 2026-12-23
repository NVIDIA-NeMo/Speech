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


"""The fused Triton first stage (convolution from one channel, ReLU, max-pool over features) against PyTorch."""

from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from nemo.core.utils.optional_libs import TRITON_AVAILABLE

if TRITON_AVAILABLE:
    from nemo.collections.asr.parts.triton import conv_relu_pool as conv_relu_pool_module
    from nemo.collections.asr.parts.triton.conv_relu_pool import conv_relu_pool, conv_relu_pool_supported

requires_kernel = pytest.mark.skipif(
    not (torch.cuda.is_available() and TRITON_AVAILABLE), reason="requires CUDA and Triton"
)

# a 3x3 convolution that keeps the shape and a pool over feature pairs, as most tests run it
PAIRS = dict(stride=(1, 1), padding=(1, 1), dilation=(1, 1), pool=2)
# (time, features, channels): tile boundaries in time and features, an odd feature count, one row, one channel,
# a channel count that is no power of two, and channel counts at and above the channel block of 64
SHAPES = [(100, 80, 32), (65, 17, 5), (1, 2, 1), (33, 6, 64), (257, 30, 16), (33, 9, 70)]
# (kernel, stride, padding, dilation, pool), each one compilation of both kernels:
# a filter that is no square with strides and dilation on both axes, no padding in time and no pool;
# the 63 taps, which run as a loop, with dilation and a pool; a 1x1 filter with a time stride and the widest pool
GEOMETRIES = [
    ((3, 5), (2, 3), (0, 4), (2, 2), 1),
    ((7, 9), (1, 2), (6, 4), (2, 1), 2),
    ((1, 1), (3, 1), (0, 0), (1, 1), 8),
]


def _inputs(time, features, channels, dtype=torch.float32, kernel=(3, 3)):
    torch.manual_seed(0)
    x = torch.randn(time, features, device="cuda", dtype=dtype)
    weight = (torch.randn(channels, *kernel, device="cuda", dtype=dtype) / 3).requires_grad_()
    bias = (torch.randn(channels, device="cuda", dtype=dtype) / 3).requires_grad_()
    return x, weight, bias


def _reference(x, weight, bias, stride, padding, dilation, pool):
    """The PyTorch layers, channels last."""
    out = F.relu(F.conv2d(x[None, None], weight[:, None], bias, stride, padding, dilation))
    if pool > 1:
        out = F.max_pool2d(out, (1, pool))
    return out[0].permute(1, 2, 0)


def _output_and_gradients(function, x, weight, bias, **geometry):
    out = function(x, weight, bias, **(geometry or PAIRS))
    probe = torch.linspace(0.5, 1.5, out.numel(), device=out.device).view_as(out)
    d_weight, d_bias = torch.autograd.grad((out.float() * probe).sum(), (weight, bias))
    return out, d_weight, d_bias


@requires_kernel
@pytest.mark.gpu
class TestConvReluPool:
    @pytest.mark.unit
    @pytest.mark.parametrize("time,features,channels", SHAPES)
    def test_float32_matches_float64_reference(self, time, features, channels):
        inputs = _inputs(time, features, channels)
        doubles = [tensor.detach().double().requires_grad_(tensor.requires_grad) for tensor in inputs]
        for got, want in zip(
            _output_and_gradients(conv_relu_pool, *inputs), _output_and_gradients(_reference, *doubles)
        ):
            assert got.shape == want.shape and got.dtype == torch.float32
            torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-4)

    @pytest.mark.unit
    @pytest.mark.parametrize("kernel,stride,padding,dilation,pool", GEOMETRIES)
    def test_geometries_match_float64_reference(self, kernel, stride, padding, dilation, pool):
        """A size with a partial tile on each axis, and an input row and column that the strides leave over."""
        geometry = dict(stride=stride, padding=padding, dilation=dilation, pool=pool)
        inputs = _inputs(68, 41, 17, kernel=kernel)
        doubles = [tensor.detach().double().requires_grad_(tensor.requires_grad) for tensor in inputs]
        for got, want in zip(
            _output_and_gradients(conv_relu_pool, *inputs, **geometry),
            _output_and_gradients(_reference, *doubles, **geometry),
        ):
            assert got.shape == want.shape and got.dtype == torch.float32
            torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-4)

    @pytest.mark.unit
    def test_most_unrolled_taps_with_the_largest_tile(self):
        """3x3 taps times four pool columns on the widest time block: the most that one program holds."""
        geometry = dict(PAIRS, pool=4)
        inputs = _inputs(40, 41, 2)
        doubles = [tensor.detach().double().requires_grad_(tensor.requires_grad) for tensor in inputs]
        for got, want in zip(
            _output_and_gradients(conv_relu_pool, *inputs, **geometry),
            _output_and_gradients(_reference, *doubles, **geometry),
        ):
            torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-4)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "limit,geometry",
        [(20000, PAIRS), (101376, dict(PAIRS, stride=(2, 1), pool=3))],
        ids=["three_halvings", "rtx_a6000_pool_3"],
    )
    def test_gradient_tile_fits_the_shared_memory_of_the_device(self, limit, geometry):
        """With the limit of a smaller device, the launched gradient kernel is the largest that fits this limit."""
        grad_kernel = conv_relu_pool_module._grad_kernel
        run, calls = grad_kernel.run, []

        def record(*arguments, warmup, **options):
            kernel = run(*arguments, warmup=warmup, **options)
            calls.append((warmup, options["BLOCK_T"], kernel.metadata.shared))
            return kernel

        inputs = _inputs(100, 80, 32)
        doubles = [tensor.detach().double().requires_grad_(tensor.requires_grad) for tensor in inputs]
        with (
            mock.patch.object(conv_relu_pool_module, "_shared_memory_limit", return_value=limit),
            mock.patch.object(grad_kernel, "run", record),
        ):
            got = _output_and_gradients(conv_relu_pool, *inputs, **geometry)
        *compiled, (only_compiled, block_t, shared) = calls
        assert not only_compiled and all(warmup for warmup, _, _ in compiled)
        assert shared <= limit and compiled[-1][1:] == (block_t, shared)
        assert len(compiled) > 1 and compiled[-2][1] == 2 * block_t and compiled[-2][2] > limit
        for value, want in zip(got, _output_and_gradients(_reference, *doubles, **geometry)):
            torch.testing.assert_close(value.double(), want, rtol=1e-4, atol=1e-4)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "time,features,channels,dtype",
        [(100, 80, 32, torch.bfloat16), (65, 17, 5, torch.bfloat16), (65, 17, 5, torch.float16)],
    )
    def test_half_precision_error_equals_pytorch(self, time, features, channels, dtype):
        """Against a float32 reference, the kernel is as close as the PyTorch layers in the same dtype."""
        x, weight, bias = _inputs(time, features, channels)
        wants = _output_and_gradients(_reference, x, weight, bias)
        low = (x.to(dtype), weight.detach().to(dtype).requires_grad_(), bias.detach().to(dtype).requires_grad_())
        kernel = _output_and_gradients(conv_relu_pool, *low)
        layers = _output_and_gradients(_reference, *low)
        assert kernel[0].dtype == dtype and kernel[1].dtype == dtype and kernel[2].dtype == dtype
        for got, same_dtype, want in zip(kernel, layers, wants):
            error = (got.float() - want).norm()
            assert error <= 1.5 * (same_dtype.float() - want).norm() + 1e-3 * want.norm()

    @pytest.mark.unit
    def test_first_of_equal_values_wins_and_nan_propagates(self):
        geometry = dict(PAIRS, pool=3)
        x, weight, bias = _inputs(4, 6, 3)
        with torch.no_grad():
            weight.zero_()
            bias.copy_(torch.tensor([1.0, -1.0, 0.0]))  # every window ties: at one, and at the ReLU's zero
        out, d_weight, d_bias = _output_and_gradients(conv_relu_pool, x, weight, bias, **geometry)
        want = _output_and_gradients(_reference, x, weight, bias, **geometry)
        torch.testing.assert_close(out, want[0])
        torch.testing.assert_close(d_weight, want[1], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(d_bias, want[2])
        assert d_bias[1] == 0 and d_bias[2] == 0
        with torch.no_grad():
            weight.fill_(0.1)
        # in the middle, and in the last row and column, which the taps of the first row and column do not read
        for position in [(1, 2), (3, 5)]:
            with_nan = x.clone()
            with_nan[position] = float("nan")
            for got, expected in zip(
                _output_and_gradients(conv_relu_pool, with_nan, weight, bias, **geometry),
                _output_and_gradients(_reference, with_nan, weight, bias, **geometry),
            ):
                torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4, equal_nan=True)

    @pytest.mark.unit
    def test_sum_and_bias_are_rounded_once(self):
        """1.0078125 + 2**-10 - 1 in bfloat16: rounded before the bias is added, the 2**-10 would be lost."""
        x = torch.tensor([[1.0078125, 1.0]], device="cuda", dtype=torch.bfloat16)
        weight = torch.zeros(1, 3, 3, device="cuda", dtype=torch.bfloat16)
        weight[0, 1, 1], weight[0, 1, 2] = 1.0, 2.0**-10
        bias = torch.tensor([-1.0], device="cuda", dtype=torch.bfloat16)
        assert conv_relu_pool(x, weight, bias, **PAIRS).item() == 0.0087890625

    @pytest.mark.unit
    def test_non_contiguous_arguments(self):
        x, weight, bias = _inputs(65, 34, 10)
        sliced = (x[:, ::2], weight[::2], bias[::2])
        dense = [tensor.detach().contiguous().requires_grad_(tensor.requires_grad) for tensor in sliced]
        out, d_weight, d_bias = _output_and_gradients(conv_relu_pool, *sliced)
        want = _output_and_gradients(conv_relu_pool, *dense)
        assert torch.equal(out, want[0]) and torch.equal(d_weight, want[1]) and torch.equal(d_bias, want[2])

    @pytest.mark.unit
    @pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
    def test_runs_on_a_device_that_is_not_current(self):
        inputs = _inputs(65, 17, 5)
        want = _output_and_gradients(conv_relu_pool, *inputs)
        other = [tensor.detach().to("cuda:1").requires_grad_(tensor.requires_grad) for tensor in inputs]
        for got, expected in zip(_output_and_gradients(conv_relu_pool, *other), want):
            assert got.device == other[0].device
            torch.testing.assert_close(got.cpu(), expected.cpu())

    @pytest.mark.unit
    def test_output_beyond_int32_element_offsets(self):
        """More than 2**31 output elements: the last row, which only 64-bit offsets reach, against a small input."""
        channels, features = 256, 4
        time = 2**31 // (channels * features) + 3
        x, weight, bias = _inputs(time, features, channels, torch.bfloat16)
        geometry = dict(PAIRS, pool=1)
        out = conv_relu_pool(x, weight.detach(), bias.detach(), **geometry)
        assert out.numel() > 2**31
        tail = conv_relu_pool(x[-8:].contiguous(), weight.detach(), bias.detach(), **geometry)
        assert torch.equal(out[-4:], tail[-4:])

    @pytest.mark.unit
    def test_gradients_are_deterministic(self):
        inputs = _inputs(5000, 80, 32, torch.bfloat16)
        first = _output_and_gradients(conv_relu_pool, *inputs)
        second = _output_and_gradients(conv_relu_pool, *inputs)
        for got, want in zip(first, second):
            assert torch.equal(got, want)

    @pytest.mark.unit
    def test_compiled_step_matches_eager(self):
        """``torch.compile`` runs the two custom ops through their fake implementations."""
        x, weight, bias = _inputs(100, 80, 32)

        def step(x, weight, bias):
            out = conv_relu_pool(x, weight, bias, **PAIRS)
            return out, out.square().sum()

        out, loss = step(x, weight, bias)
        grads = torch.autograd.grad(loss, (weight, bias))
        compiled_out, compiled_loss = torch.compile(step, fullgraph=True)(x, weight, bias)
        torch.testing.assert_close(compiled_out, out)
        for got, want in zip(torch.autograd.grad(compiled_loss, (weight, bias)), grads):
            torch.testing.assert_close(got, want)

    @pytest.mark.unit
    def test_cuda_graph_replay_follows_new_contents(self):
        x, weight, bias = _inputs(100, 80, 32)
        static_x = torch.zeros_like(x)
        conv_relu_pool(static_x, weight, bias, **PAIRS).sum().backward()  # compiles the kernels outside the capture
        weight.grad = bias.grad = None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = conv_relu_pool(static_x, weight, bias, **PAIRS)
            d_weight, d_bias = torch.autograd.grad(out.square().sum(), (weight, bias))
        static_x.copy_(x)
        graph.replay()
        want = conv_relu_pool(x, weight, bias, **PAIRS)
        torch.testing.assert_close(out, want)
        want_grads = torch.autograd.grad(want.square().sum(), (weight, bias))
        torch.testing.assert_close(d_weight, want_grads[0])
        torch.testing.assert_close(d_bias, want_grads[1])

    @pytest.mark.unit
    def test_rejects_what_the_kernels_cannot_take(self):
        x, weight, bias = _inputs(10, 8, 4)
        tensors = {
            "cpu": (x.cpu(), weight.cpu(), bias.cpu()),
            "float64": (x.double(), weight.double(), bias.double()),
            "mixed dtypes": (x.half(), weight, bias),
            "input gradient": (x.clone().requires_grad_(), weight, bias),
            "one feature": (x[:, :1], weight, bias),
            "no rows": (x[:0], weight, bias),
            "64 taps": (x, torch.zeros(4, 8, 8, device="cuda"), bias),
            "batched input": (x[None], weight, bias),
            "bias of another size": (x, weight, bias[:3]),
        }
        geometries = {
            "stride 0": dict(PAIRS, stride=(0, 1)),
            "negative padding": dict(PAIRS, padding=(1, -1)),
            "dilation 0": dict(PAIRS, dilation=(1, 0)),
            "one stride": dict(PAIRS, stride=1),
            "pool 0": dict(PAIRS, pool=0),
            "pool 9": dict(PAIRS, pool=9),
            "pool True": dict(PAIRS, pool=True),
            "stride beyond the bound": dict(PAIRS, stride=(2**16, 1)),
            "pool wider than the features": dict(PAIRS, padding=(1, 0), pool=7),
            "filter larger than the input": dict(PAIRS, padding=(0, 0), dilation=(5, 1)),
        }
        assert conv_relu_pool_supported(x, weight, bias, **PAIRS)
        for name, arguments in tensors.items():
            assert not conv_relu_pool_supported(*arguments, **PAIRS), name
            with pytest.raises(ValueError, match="does not support"):
                conv_relu_pool(*arguments, **PAIRS)
        for name, geometry in geometries.items():
            assert not conv_relu_pool_supported(x, weight, bias, **geometry), name
            with pytest.raises(ValueError, match="does not support"):
                conv_relu_pool(x, weight, bias, **geometry)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "kernel,geometry",
        [((3, 3), PAIRS), ((3, 5), dict(stride=(2, 3), padding=(0, 4), dilation=(2, 2), pool=1))],
        ids=["pairs", "strides_without_pool"],
    )
    def test_higher_derivatives_match_float64_reference(self, kernel, geometry):
        """The gradient of a squared loss, the gradient of a penalty on it, and the gradient of that in turn."""

        def derivatives(function, x, weight, bias):
            out = function(x, weight, bias, **geometry)
            first = torch.autograd.grad(out.square().sum(), (weight, bias), create_graph=True)
            penalty = sum(gradient.square().sum() for gradient in first)
            second = torch.autograd.grad(penalty, (weight, bias), create_graph=True)
            third = torch.autograd.grad(sum(gradient.square().sum() for gradient in second), (weight, bias))
            return *first, *second, *third

        inputs = _inputs(33, 17, 5, kernel=kernel)
        doubles = [tensor.detach().double().requires_grad_(tensor.requires_grad) for tensor in inputs]
        for got, want in zip(derivatives(conv_relu_pool, *inputs), derivatives(_reference, *doubles)):
            assert want.abs().max() > 0
            torch.testing.assert_close(got.double(), want, rtol=1e-3, atol=1e-3 * float(want.abs().max()))

    @pytest.mark.unit
    def test_higher_derivatives_of_a_linear_loss_are_zero(self):
        """The output gradient does not depend on the filter and the bias: zeros, as from the PyTorch layers."""

        def derivatives(function, x, weight, bias):
            first = torch.autograd.grad(function(x, weight, bias, **PAIRS).sum(), (weight, bias), create_graph=True)
            second = torch.autograd.grad(sum(g.sum() for g in first), (weight, bias), create_graph=True)
            third = torch.autograd.grad(sum(g.sum() for g in second), (weight, bias), create_graph=True)
            fourth = torch.autograd.grad(sum(g.sum() for g in third), (weight, bias))
            return *second, *third, *fourth

        inputs = _inputs(33, 17, 5)
        for got, want in zip(derivatives(conv_relu_pool, *inputs), derivatives(_reference, *inputs)):
            assert got.shape == want.shape and not got.any() and not want.any()

    @pytest.mark.unit
    @pytest.mark.parametrize("frozen", ["weight", "bias"])
    def test_second_derivative_with_a_frozen_parameter(self, frozen):
        def second(function, x, weight, bias):
            parameter = bias if frozen == "weight" else weight
            (first,) = torch.autograd.grad(
                function(x, weight, bias, **PAIRS).square().sum(), parameter, create_graph=True
            )
            return torch.autograd.grad(first.square().sum(), parameter)[0]

        x, weight, bias = _inputs(33, 17, 5)
        (weight if frozen == "weight" else bias).requires_grad_(False)
        doubles = [tensor.detach().double().requires_grad_(tensor.requires_grad) for tensor in (x, weight, bias)]
        got, want = second(conv_relu_pool, x, weight, bias), second(_reference, *doubles)
        assert not (weight if frozen == "weight" else bias).requires_grad
        torch.testing.assert_close(got.double(), want, rtol=1e-3, atol=1e-3 * float(want.abs().max()))

    @pytest.mark.unit
    @pytest.mark.parametrize("autocast", [False, True])
    def test_second_derivative_error_in_bfloat16_equals_pytorch(self, autocast):
        """Against a float32 reference, the kernel is as close as the PyTorch layers in bfloat16.

        Also with the gradients taken under autocast, where the rule of the second derivative keeps its dtypes.
        """

        def second(function, x, weight, bias):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast and x.dtype == torch.bfloat16):
                out = function(x, weight, bias, **PAIRS)
                first = torch.autograd.grad(out.float().square().sum(), (weight, bias), create_graph=True)
                penalty = sum(gradient.float().square().sum() for gradient in first)
                return torch.autograd.grad(penalty, (weight, bias))

        x, weight, bias = _inputs(65, 17, 5)
        low = (x.bfloat16(), weight.detach().bfloat16().requires_grad_(), bias.detach().bfloat16().requires_grad_())
        wants = second(_reference, x, weight, bias)
        for got, same_dtype, want in zip(second(conv_relu_pool, *low), second(_reference, *low), wants):
            assert got.dtype == torch.bfloat16
            error = (got.float() - want).norm()
            assert error <= 1.5 * (same_dtype.float() - want).norm() + 1e-2 * want.norm()
