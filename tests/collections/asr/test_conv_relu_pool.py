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

"""The fused Triton first stage (3x3 convolution, ReLU, max-pool over feature pairs) against PyTorch."""

import pytest
import torch
import torch.nn.functional as F

from nemo.core.utils.optional_libs import TRITON_AVAILABLE

if TRITON_AVAILABLE:
    from nemo.collections.asr.parts.triton.conv_relu_pool import conv3x3_relu_pool2, conv3x3_relu_pool2_supported

requires_kernel = pytest.mark.skipif(
    not (torch.cuda.is_available() and TRITON_AVAILABLE), reason="requires CUDA and Triton"
)

# (time, features, channels): tile boundaries in time and features, an odd feature count, one row, one channel,
# a channel count that is no power of two, and the largest channel count
SHAPES = [(100, 80, 32), (65, 17, 5), (1, 2, 1), (33, 6, 64), (257, 30, 16)]


def _inputs(time, features, channels, dtype=torch.float32):
    torch.manual_seed(0)
    x = torch.randn(time, features, device="cuda", dtype=dtype)
    weight = (torch.randn(channels, 3, 3, device="cuda", dtype=dtype) / 3).requires_grad_()
    bias = (torch.randn(channels, device="cuda", dtype=dtype) / 3).requires_grad_()
    return x, weight, bias


def _reference(x, weight, bias):
    """The PyTorch layers, ``(time, features // 2, channels)``."""
    out = F.max_pool2d(F.relu(F.conv2d(x[None, None], weight[:, None], bias, padding=1)), (1, 2))
    return out[0].permute(1, 2, 0)


def _output_and_gradients(function, x, weight, bias):
    out = function(x, weight, bias)
    probe = torch.linspace(0.5, 1.5, out.numel(), device=out.device).view_as(out)
    grads = torch.autograd.grad((out.float() * probe).sum(), (weight, bias))
    return out, *grads


@requires_kernel
@pytest.mark.gpu
class TestConv3x3ReluPool2:
    @pytest.mark.unit
    @pytest.mark.parametrize("time,features,channels", SHAPES)
    def test_float32_matches_float64_reference(self, time, features, channels):
        inputs = _inputs(time, features, channels)
        doubles = [tensor.detach().double().requires_grad_(tensor.requires_grad) for tensor in inputs]
        for got, want in zip(
            _output_and_gradients(conv3x3_relu_pool2, *inputs), _output_and_gradients(_reference, *doubles)
        ):
            assert got.shape == want.shape and got.dtype == torch.float32
            torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-4)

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
        kernel = _output_and_gradients(conv3x3_relu_pool2, *low)
        layers = _output_and_gradients(_reference, *low)
        assert kernel[0].dtype == dtype and kernel[1].dtype == dtype and kernel[2].dtype == dtype
        for got, same_dtype, want in zip(kernel, layers, wants):
            error = (got.float() - want).norm()
            assert error <= 1.5 * (same_dtype.float() - want).norm() + 1e-3 * want.norm()

    @pytest.mark.unit
    def test_first_of_equal_values_wins_and_nan_propagates(self):
        x, weight, bias = _inputs(4, 6, 3)
        with torch.no_grad():
            weight.zero_()
            bias.copy_(torch.tensor([1.0, -1.0, 0.0]))  # every pair ties: at one, and at the ReLU's zero
        out, d_weight, d_bias = _output_and_gradients(conv3x3_relu_pool2, x, weight, bias)
        want = _output_and_gradients(_reference, x, weight, bias)
        torch.testing.assert_close(out, want[0])
        torch.testing.assert_close(d_weight, want[1], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(d_bias, want[2])
        assert d_bias[1] == 0 and d_bias[2] == 0
        x[1, 2] = float("nan")
        with torch.no_grad():
            weight.fill_(0.1)
        for got, expected in zip(
            _output_and_gradients(conv3x3_relu_pool2, x, weight, bias),
            _output_and_gradients(_reference, x, weight, bias),
        ):
            torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4, equal_nan=True)

    @pytest.mark.unit
    def test_sum_and_bias_are_rounded_once(self):
        """1.0078125 + 2**-10 - 1 in bfloat16: rounded before the bias is added, the 2**-10 would be lost."""
        x = torch.tensor([[1.0078125, 1.0]], device="cuda", dtype=torch.bfloat16)
        weight = torch.zeros(1, 3, 3, device="cuda", dtype=torch.bfloat16)
        weight[0, 1, 1], weight[0, 1, 2] = 1.0, 2.0**-10
        bias = torch.tensor([-1.0], device="cuda", dtype=torch.bfloat16)
        assert conv3x3_relu_pool2(x, weight, bias).item() == 0.0087890625

    @pytest.mark.unit
    def test_non_contiguous_arguments(self):
        x, weight, bias = _inputs(65, 34, 10)
        sliced = (x[:, ::2], weight[::2], bias[::2])
        dense = [tensor.detach().contiguous().requires_grad_(tensor.requires_grad) for tensor in sliced]
        out, d_weight, d_bias = _output_and_gradients(conv3x3_relu_pool2, *sliced)
        want = _output_and_gradients(conv3x3_relu_pool2, *dense)
        assert torch.equal(out, want[0]) and torch.equal(d_weight, want[1]) and torch.equal(d_bias, want[2])

    @pytest.mark.unit
    @pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
    def test_runs_on_a_device_that_is_not_current(self):
        inputs = _inputs(65, 17, 5)
        want = _output_and_gradients(conv3x3_relu_pool2, *inputs)
        other = [tensor.detach().to("cuda:1").requires_grad_(tensor.requires_grad) for tensor in inputs]
        for got, expected in zip(_output_and_gradients(conv3x3_relu_pool2, *other), want):
            assert got.device == other[0].device
            torch.testing.assert_close(got.cpu(), expected.cpu())

    @pytest.mark.unit
    def test_sizes_beyond_int32_offsets_are_refused(self):
        _, weight, bias = _inputs(1, 3, 5)
        row = torch.empty(1, 3, device="cuda")  # expanded: no memory for the rows
        assert conv3x3_relu_pool2_supported(row.expand(14_000_000, 3), weight, bias)
        assert not conv3x3_relu_pool2_supported(row.expand(15_000_000, 3), weight, bias)

    @pytest.mark.unit
    def test_gradients_are_deterministic(self):
        inputs = _inputs(5000, 80, 32, torch.bfloat16)
        first = _output_and_gradients(conv3x3_relu_pool2, *inputs)
        second = _output_and_gradients(conv3x3_relu_pool2, *inputs)
        for got, want in zip(first, second):
            assert torch.equal(got, want)

    @pytest.mark.unit
    def test_compiled_step_matches_eager(self):
        """``torch.compile`` runs the two custom ops through their fake implementations."""
        x, weight, bias = _inputs(100, 80, 32)

        def step(x, weight, bias):
            out = conv3x3_relu_pool2(x, weight, bias)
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
        conv3x3_relu_pool2(static_x, weight, bias).sum().backward()  # compiles the kernels outside the capture
        weight.grad = bias.grad = None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = conv3x3_relu_pool2(static_x, weight, bias)
            d_weight, d_bias = torch.autograd.grad(out.square().sum(), (weight, bias))
        static_x.copy_(x)
        graph.replay()
        want = conv3x3_relu_pool2(x, weight, bias)
        torch.testing.assert_close(out, want)
        want_grads = torch.autograd.grad(want.square().sum(), (weight, bias))
        torch.testing.assert_close(d_weight, want_grads[0])
        torch.testing.assert_close(d_bias, want_grads[1])

    @pytest.mark.unit
    def test_rejects_what_the_kernels_cannot_take(self):
        x, weight, bias = _inputs(10, 8, 4)
        refused = {
            "cpu": (x.cpu(), weight.cpu(), bias.cpu()),
            "float64": (x.double(), weight.double(), bias.double()),
            "mixed dtypes": (x.half(), weight, bias),
            "input gradient": (x.clone().requires_grad_(), weight, bias),
            "one feature": (x[:, :1], weight, bias),
            "no rows": (x[:0], weight, bias),
            "5x5 filter": (x, torch.zeros(4, 5, 5, device="cuda"), bias),
            "too many channels": (x, torch.zeros(65, 3, 3, device="cuda"), torch.zeros(65, device="cuda")),
            "batched input": (x[None], weight, bias),
        }
        assert conv3x3_relu_pool2_supported(x, weight, bias)
        for name, arguments in refused.items():
            assert not conv3x3_relu_pool2_supported(*arguments), name
            with pytest.raises(ValueError, match="does not support"):
                conv3x3_relu_pool2(*arguments)

    @pytest.mark.unit
    def test_second_derivative_is_refused(self):
        x, weight, bias = _inputs(10, 8, 4)
        (d_weight,) = torch.autograd.grad(conv3x3_relu_pool2(x, weight, bias).sum(), weight, create_graph=True)
        with pytest.raises(RuntimeError, match="conv3x3_relu_pool2_bwd"):
            torch.autograd.grad(d_weight.sum(), weight)
