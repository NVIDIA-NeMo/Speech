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
"""Batch norm statistics of the Conformer convolution module without the padded frames of the batch."""

import copy

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nemo.collections.asr.parts.packed_sequence import PackedSlotLayout, pack_encoder_output
from nemo.collections.asr.parts.submodules.batchnorm import masked_batch_norm, replace_bn_with_fused_bn_all
from nemo.collections.asr.parts.submodules.conformer_modules import ConformerConvolution
from nemo.collections.asr.parts.submodules.packed_attention import PackedAttentionContext
from nemo.core.utils.optional_libs import TRITON_AVAILABLE
from tests.collections.asr.test_conformer_encoder import (
    _fail,
    _packed_encoder,
    _packed_test_features,
    _valid_frames,
    packed_slot_layout,
)


def _run_synchronized_masked_batch_norm(rank: int, world_size: int, init_file: str):
    """One process of ``test_sync_batch_norm_over_two_processes``: its part of the batch against the whole batch."""
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(1)  # the same module and batch in every process
        whole = ConformerConvolution(d_model=6, kernel_size=4).double()
        fresh = copy.deepcopy(whole)
        part = torch.nn.SyncBatchNorm.convert_sync_batchnorm(copy.deepcopy(whole))
        assert isinstance(part.batch_norm, torch.nn.SyncBatchNorm)
        lengths = torch.tensor([9, 2, 40])
        x = torch.randn(3, 40, 6, dtype=torch.float64, requires_grad=True)
        pad_mask = torch.arange(40)[None, :] >= lengths[:, None]
        rows = [[0], [1, 2]][rank]  # unequal shares of the valid frames

        whole_out = whole(x, pad_mask=pad_mask)
        whole_out[~pad_mask].square().sum().backward()
        whole_grad = x.grad.clone()
        x.grad = None

        part_out = part(x[rows], pad_mask=pad_mask[rows])
        torch.testing.assert_close(part_out, whole_out[rows])
        part_out[~pad_mask[rows]].square().sum().backward()
        torch.testing.assert_close(x.grad[rows], whole_grad[rows])
        for name, value in whole.batch_norm.state_dict().items():
            torch.testing.assert_close(part.batch_norm.state_dict()[name], value, msg=name)
        # the parameter gradients of the processes add up to those of the whole batch
        whole_parameters = dict(whole.named_parameters())
        for name, parameter in part.named_parameters():
            total = parameter.grad.clone()
            dist.all_reduce(total)
            torch.testing.assert_close(total, whole_parameters[name].grad, msg=name)

        # the packed forward: one path in every process, also in one without any frame
        whole, part = copy.deepcopy(fresh), torch.nn.SyncBatchNorm.convert_sync_batchnorm(copy.deepcopy(fresh))
        packed = pack_encoder_output(x.detach(), lengths)
        whole_out = whole.forward_packed(packed.data, packed_slot_layout(packed, gap=3))
        share = pack_encoder_output(x.detach(), lengths if rank == 1 else torch.zeros_like(lengths))
        part_out = part.forward_packed(share.data, packed_slot_layout(share, gap=3))
        if rank == 1:
            torch.testing.assert_close(part_out, whole_out)
        else:
            assert part_out.shape == (0, 6)
        for name, value in whole.batch_norm.state_dict().items():
            torch.testing.assert_close(part.batch_norm.state_dict()[name], value, msg=name)
    finally:
        dist.destroy_process_group()


def _forward_counting_padding(module: ConformerConvolution, x: torch.Tensor, pad_mask=None) -> torch.Tensor:
    """The padded forward with the batch norm module called on all frames, which counts the padded ones."""
    x = torch.nn.functional.glu(module._apply_pointwise(x, module.pointwise_conv1), dim=-1).transpose(1, 2)
    if pad_mask is not None:
        x = x.masked_fill(pad_mask.unsqueeze(1), 0.0)
    x = module.batch_norm(module.depthwise_conv(x)).transpose(1, 2)
    return module._apply_pointwise(module.activation(x), module.pointwise_conv2)


class TestConformerConvolutionBatchNormPadding:
    """The padded forward leaves the padded frames out of the batch norm statistics."""

    lengths = torch.tensor([9, 2, 40])

    def _modules(self, kernel_size=4):
        """The module, and a copy for ``_forward_counting_padding`` or the packed forward."""
        torch.manual_seed(1)
        module = ConformerConvolution(d_model=6, kernel_size=kernel_size).double()
        assert type(module.batch_norm) is torch.nn.BatchNorm1d
        return copy.deepcopy(module), module

    @pytest.mark.unit
    @pytest.mark.parametrize("kernel_size", [4, 31])
    def test_training_matches_packed(self, kernel_size):
        _, padded_module = self._modules(kernel_size)
        packed_module = copy.deepcopy(padded_module)
        padded_in = torch.randn(3, 40, 6, dtype=torch.float64, requires_grad=True)
        valid = torch.arange(40)[None, :] < self.lengths[:, None]
        padded_out = padded_module(padded_in, pad_mask=~valid)
        packed_in = padded_in.detach().clone().requires_grad_()
        packed = pack_encoder_output(packed_in, self.lengths)
        packed_out = packed_module.forward_packed(packed.data, packed_slot_layout(packed, gap=kernel_size - 1))
        torch.testing.assert_close(packed_out, padded_out[valid])
        for name, value in packed_module.batch_norm.state_dict().items():
            torch.testing.assert_close(value, padded_module.batch_norm.state_dict()[name], msg=name)
        assert padded_module.batch_norm.num_batches_tracked == 1
        padded_out[valid].square().sum().backward()
        packed_out.square().sum().backward()
        torch.testing.assert_close(packed_in.grad[valid], padded_in.grad[valid])
        for name, parameter in packed_module.named_parameters():
            torch.testing.assert_close(parameter.grad, dict(padded_module.named_parameters())[name].grad, msg=name)

    @pytest.mark.unit
    def test_differs_from_counting_the_padding_only_by_the_padded_frames(self):
        counting, module = self._modules()
        x = torch.randn(3, 40, 6, dtype=torch.float64)
        pad_mask = torch.arange(40)[None, :] >= self.lengths[:, None]
        valid = ~pad_mask
        # training on a batch with padding: the batch norm module on all frames counts the padded ones
        counted = _forward_counting_padding(counting, x, pad_mask)
        assert not torch.allclose(module(x, pad_mask=pad_mask)[valid], counted[valid])
        assert not torch.allclose(module.batch_norm.running_var, counting.batch_norm.running_var)
        # without padding, and without a mask at all, the two agree, also in their running statistics
        counting, module = self._modules()
        no_padding = torch.zeros(3, 40, dtype=torch.bool)
        torch.testing.assert_close(module(x, pad_mask=no_padding), _forward_counting_padding(counting, x, no_padding))
        torch.testing.assert_close(module(x), _forward_counting_padding(counting, x))
        for name, value in counting.batch_norm.state_dict().items():
            torch.testing.assert_close(module.batch_norm.state_dict()[name], value, msg=name)
        # evaluation uses the running statistics, which the padding does not touch
        counting.eval()
        module.eval()
        torch.testing.assert_close(module(x, pad_mask=pad_mask), _forward_counting_padding(counting, x, pad_mask))

    @pytest.mark.unit
    def test_more_padding_changes_nothing(self):
        """The valid frames and the running statistics do not depend on how far the batch is padded."""
        short, long = self._modules()
        x = torch.randn(3, 60, 6, dtype=torch.float64)
        pad_mask = torch.arange(60)[None, :] >= self.lengths[:, None]
        short_out = short(x[:, :40], pad_mask=pad_mask[:, :40])
        long_out = long(x, pad_mask=pad_mask)
        torch.testing.assert_close(long_out[:, :40][~pad_mask[:, :40]], short_out[~pad_mask[:, :40]])
        for name, value in short.batch_norm.state_dict().items():
            torch.testing.assert_close(long.batch_norm.state_dict()[name], value, msg=name)

    @pytest.mark.unit
    def test_one_valid_frame_in_training(self):
        """One frame, which BatchNorm1d refuses: normalized to the bias as in the packed forward."""
        _, padded_module = self._modules()
        packed_module = copy.deepcopy(padded_module)
        lengths = torch.tensor([1, 0])
        x = torch.randn(2, 3, 6, dtype=torch.float64)
        valid = torch.arange(3)[None, :] < lengths[:, None]
        padded_out = padded_module(x, pad_mask=~valid)
        packed = pack_encoder_output(x, lengths)
        packed_out = packed_module.forward_packed(packed.data, packed_slot_layout(packed, gap=3))
        torch.testing.assert_close(packed_out, padded_out[valid])
        assert torch.isfinite(padded_out).all()
        for name, value in packed_module.batch_norm.state_dict().items():
            torch.testing.assert_close(value, padded_module.batch_norm.state_dict()[name], msg=name)

    @pytest.mark.unit
    @pytest.mark.parametrize("eps", [0.0, -1.0])
    def test_nonpositive_eps_is_refused_in_training(self, eps):
        """As ``BatchNorm1d`` in training mode; the state of the batch norm stays as it is."""
        module = ConformerConvolution(6, 4, use_bias=False, norm_eps=eps).train()
        state = copy.deepcopy(module.batch_norm.state_dict())
        x = torch.zeros(2, 3, 6)
        pad_mask = torch.tensor([[False, False, False], [False, True, True]])
        packed = pack_encoder_output(x, torch.tensor([3, 1]))
        with pytest.raises(ValueError, match="positive eps"):
            module(x, pad_mask=pad_mask)
        with pytest.raises(ValueError, match="positive eps"):
            module(x)
        with pytest.raises(ValueError, match="eps"):
            module.forward_packed(packed.data, packed_slot_layout(packed, gap=3))
        for name in ("running_mean", "running_var"):
            assert torch.equal(module.batch_norm.state_dict()[name], state[name]), name

    @pytest.mark.unit
    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_padded_frame_overflow_in_float16_stays_out_of_the_gradients(self):
        """The valid frames are constant, so the padded frame is normalized to 256 / sqrt(eps), beyond float16."""
        dtype = torch.float16
        module = ConformerConvolution(1, 3, use_bias=False)
        with torch.no_grad():
            module.pointwise_conv1.weight.copy_(torch.tensor([1.0, 0.0]).view(2, 1, 1))
            module.depthwise_conv.weight.copy_(torch.tensor([16.0, 0.0, 0.0]).view(1, 1, 3))
            module.pointwise_conv2.weight.copy_(torch.tensor([1.0]).view(1, 1, 1))
        module = module.to(device="cuda", dtype=dtype).train()
        x = torch.tensor([0.0, 32.0, 0.0], device="cuda", dtype=dtype).view(1, 3, 1).requires_grad_()
        pad_mask = torch.tensor([[False, False, True]], device="cuda")
        out = module(x, pad_mask=pad_mask)
        assert torch.isfinite(out).all()
        out[~pad_mask].sum().backward()
        assert torch.isfinite(x.grad).all()
        for name, parameter in module.named_parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name

    @pytest.mark.unit
    def test_no_valid_frame_in_training(self):
        """The state of the batch norm stays as it is, as in the packed forward."""
        _, padded_module = self._modules()
        packed_module = copy.deepcopy(padded_module)
        state = copy.deepcopy(padded_module.batch_norm.state_dict())
        x = torch.randn(2, 3, 6, dtype=torch.float64)
        out = padded_module(x, pad_mask=torch.ones(2, 3, dtype=torch.bool))
        assert torch.isfinite(out).all()
        packed = pack_encoder_output(x, torch.tensor([0, 0]))
        packed_module.forward_packed(packed.data, packed_slot_layout(packed, gap=3))
        for module in (padded_module, packed_module):
            for name, value in module.batch_norm.state_dict().items():
                torch.testing.assert_close(value, state[name], msg=name)

    @pytest.mark.unit
    def test_batch_norm_in_evaluation_mode_inside_a_training_module(self):
        """A frozen batch norm (adapter fine-tuning) normalizes with its running statistics and keeps them."""
        counting, module = self._modules()
        x = torch.randn(3, 40, 6, dtype=torch.float64)
        pad_mask = torch.arange(40)[None, :] >= self.lengths[:, None]
        state = copy.deepcopy(module.batch_norm.state_dict())
        counting.batch_norm.eval()
        module.batch_norm.eval()
        torch.testing.assert_close(module(x, pad_mask=pad_mask), _forward_counting_padding(counting, x, pad_mask))
        for name, value in module.batch_norm.state_dict().items():
            torch.testing.assert_close(value, state[name], msg=name)

    @pytest.mark.unit
    def test_sync_batch_norm_conversion(self):
        """The trainer's sync_batchnorm conversion reaches the module and keeps the valid-frame statistics."""
        _, module = self._modules()
        converted = torch.nn.SyncBatchNorm.convert_sync_batchnorm(copy.deepcopy(module))
        assert isinstance(converted.batch_norm, torch.nn.SyncBatchNorm)
        x = torch.randn(3, 40, 6, dtype=torch.float64)
        pad_mask = torch.arange(40)[None, :] >= self.lengths[:, None]
        packed_module = copy.deepcopy(module)
        packed = pack_encoder_output(x, self.lengths)
        packed_out = packed_module.forward_packed(packed.data, packed_slot_layout(packed, gap=3))
        torch.testing.assert_close(converted(x, pad_mask=pad_mask)[~pad_mask], packed_out)
        for name, value in packed_module.batch_norm.state_dict().items():
            torch.testing.assert_close(converted.batch_norm.state_dict()[name], value, msg=name)

    @pytest.mark.unit
    def test_fused_replacement_runs_the_padded_forward(self):
        _, module = self._modules()
        x = torch.randn(3, 40, 6, dtype=torch.float64)
        pad_mask = torch.arange(40)[None, :] >= self.lengths[:, None]
        module(x, pad_mask=pad_mask)  # move the running statistics
        expected = module.eval()(x, pad_mask=pad_mask)
        assert replace_bn_with_fused_bn_all(module) == ["batch_norm"]
        torch.testing.assert_close(module(x, pad_mask=pad_mask), expected)
        torch.testing.assert_close(module.train()(x, pad_mask=pad_mask), expected)

    @pytest.mark.unit
    def test_fused_replacement_runs_the_packed_forward_with_one_frame(self):
        """The packed forward chooses by the module: one frame in training mode is no batch norm case here."""
        torch.manual_seed(1)
        module = ConformerConvolution(d_model=6, kernel_size=4).double()
        assert replace_bn_with_fused_bn_all(module) == ["batch_norm"]
        for lengths in (torch.tensor([1, 0]), torch.tensor([9, 2])):
            x = torch.randn(2, 9, 6, dtype=torch.float64)
            valid = torch.arange(9)[None, :] < lengths[:, None]
            packed = pack_encoder_output(x, lengths)
            packed_out = module.train().forward_packed(packed.data, packed_slot_layout(packed, gap=3))
            torch.testing.assert_close(packed_out, module(x, pad_mask=~valid)[valid])

    @pytest.mark.unit
    def test_packed_forward_refuses_an_unknown_norm_module(self):
        _, module = self._modules()
        module.batch_norm = torch.nn.Identity()
        x = torch.randn(1, 5, 6, dtype=torch.float64)
        packed = pack_encoder_output(x, torch.tensor([5]))
        with pytest.raises(TypeError, match="forward_packed covers .* got Identity"):
            module.forward_packed(packed.data, packed_slot_layout(packed, gap=3))

    @pytest.mark.unit
    def test_streaming_cache(self):
        _, module = self._modules()
        x = torch.randn(3, 40, 6, dtype=torch.float64)
        pad_mask = torch.arange(40)[None, :] >= self.lengths[:, None]
        offline = copy.deepcopy(module)
        module.depthwise_conv.cache_drop_size = 0  # the encoder's streaming setup sets it
        cache = torch.zeros(3, 6, module.conv_context_size[0], dtype=torch.float64)
        out, next_cache = module(x, pad_mask=pad_mask, cache=cache)
        assert next_cache.shape == cache.shape
        # a zero cache is the left zero padding of the offline forward
        torch.testing.assert_close(out, offline(x, pad_mask=pad_mask))

    @pytest.mark.unit
    @pytest.mark.parametrize("momentum", [0.1, None])
    @pytest.mark.parametrize("with_bias", [True, False])
    def test_masked_statistics_against_batch_norm_on_the_valid_frames(self, momentum, with_bias):
        torch.manual_seed(4)
        x = torch.randn(3, 40, 6, dtype=torch.float64) * 3 + 5.0
        valid = torch.arange(40)[None, :] < self.lengths[:, None]
        masked = torch.nn.BatchNorm1d(6, momentum=momentum).double()
        torch.nn.init.normal_(masked.bias)
        torch.nn.init.normal_(masked.weight)
        bias = masked.bias.detach().clone()
        if not with_bias:
            masked.register_parameter("bias", None)  # the state of BatchNorm1d(bias=False)
            bias.zero_()
        reference = copy.deepcopy(masked)
        for _ in range(2):  # the second call starts from moved statistics
            out = masked_batch_norm(masked, x, valid=valid)
            expected = reference(x[valid])
            assert out.shape == x.shape and out.dtype == x.dtype
            # the padded frames are normalized with the same statistics
            frames = x[valid]
            scale = masked.weight * torch.rsqrt(frames.var(0, unbiased=False) + masked.eps)
            torch.testing.assert_close(out[~valid], (x[~valid] - frames.mean(0)) * scale + bias)
            torch.testing.assert_close(out[valid], expected)
            for name, value in reference.state_dict().items():
                torch.testing.assert_close(masked.state_dict()[name], value, msg=name)

    @pytest.mark.unit
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_masked_statistics_in_half_precision(self, dtype):
        """Normalized in float32 and cast back; the running statistics stay float32."""
        torch.manual_seed(4)
        x = torch.randn(3, 40, 6) * 3 + 5.0
        valid = torch.arange(40)[None, :] < self.lengths[:, None]
        masked, reference = torch.nn.BatchNorm1d(6), torch.nn.BatchNorm1d(6)
        out = masked_batch_norm(masked, x.to(dtype), valid=valid)
        assert out.dtype == dtype and masked.running_var.dtype == torch.float32
        expected = reference(x.to(dtype).float()[valid])
        torch.testing.assert_close(out[valid], expected.to(dtype))
        torch.testing.assert_close(masked.running_var, reference.running_var)

    @pytest.mark.unit
    def test_masked_statistics_arguments_are_checked(self):
        x = torch.randn(3, 40, 6)
        valid = torch.ones(3, 40, dtype=torch.bool)

        class BatchNormSubclass(torch.nn.BatchNorm1d):
            pass

        # a subclass is one of the modules; a norm of another kind is refused
        torch.testing.assert_close(
            masked_batch_norm(BatchNormSubclass(6), x, valid=valid),
            masked_batch_norm(torch.nn.BatchNorm1d(6), x, valid=valid),
        )
        with pytest.raises(TypeError, match="got GroupNorm"):
            masked_batch_norm(torch.nn.GroupNorm(2, 6), x, valid=valid)
        for wrong in (valid.float(), valid[:1], valid[:, :1]):
            with pytest.raises(ValueError, match="valid must be a boolean mask"):
                masked_batch_norm(torch.nn.BatchNorm1d(6), x, valid=wrong)
        for wrong in (x[..., :1], x.long(), x[0, 0]):
            with pytest.raises(ValueError, match="x must be floating-point features"):
                masked_batch_norm(torch.nn.BatchNorm1d(6), wrong, valid=torch.ones(wrong.shape[:-1], dtype=torch.bool))

    @pytest.mark.unit
    def test_module_without_running_statistics_in_evaluation_mode(self):
        """It uses the batch statistics in evaluation mode as well, so the mask applies there too."""
        _, module = self._modules()
        x = torch.randn(3, 40, 6, dtype=torch.float64)
        for norm_class in (torch.nn.BatchNorm1d, torch.nn.SyncBatchNorm):
            module.batch_norm = norm_class(6, track_running_stats=False).double()
            torch.nn.init.normal_(module.batch_norm.bias)
            reference = copy.deepcopy(module)
            for lengths in (self.lengths, torch.tensor([0, 1, 0])):  # one frame as well, which BatchNorm1d refuses
                pad_mask = torch.arange(40)[None, :] >= lengths[:, None]
                packed = pack_encoder_output(x, lengths)
                packed_out = reference.eval().forward_packed(packed.data, packed_slot_layout(packed, gap=3))
                torch.testing.assert_close(module.eval()(x, pad_mask=pad_mask)[~pad_mask], packed_out)
            # the one frame is normalized to the bias
            assert packed_out.shape == (1, 6)
            bias_frame = module.activation(module.batch_norm.bias)[None]
            torch.testing.assert_close(packed_out, module._apply_pointwise(bias_frame, module.pointwise_conv2))

    @pytest.mark.unit
    def test_without_a_mask(self):
        """No mask means no padded frame: the result of the batch norm module on all frames."""
        counting, module = self._modules()
        x = torch.randn(3, 40, 6, dtype=torch.float64)
        torch.testing.assert_close(module(x), _forward_counting_padding(counting, x))
        for name, value in counting.batch_norm.state_dict().items():
            torch.testing.assert_close(module.batch_norm.state_dict()[name], value, msg=name)

    @pytest.mark.unit
    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    @pytest.mark.parametrize(
        "through_kernel",
        [False, pytest.param(True, marks=pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton"))],
    )
    def test_bfloat16_autocast_training_matches_packed_on_cuda(self, through_kernel):
        torch.manual_seed(1)
        padded_module = ConformerConvolution(d_model=16, kernel_size=9).to("cuda")
        packed_module = copy.deepcopy(padded_module)
        lengths = torch.tensor([9, 2, 40], device="cuda")
        padded_in = torch.randn(3, 40, 16, device="cuda", requires_grad=True)
        valid = torch.arange(40, device="cuda")[None, :] < lengths[:, None]
        packed_in = padded_in.detach().clone().requires_grad_()
        packed = pack_encoder_output(packed_in, lengths)
        if through_kernel:  # the depthwise convolution kernel over the token-flat rows, without a layout
            arguments = dict(context=PackedAttentionContext(packed))
        else:
            arguments = dict(layout=packed_slot_layout(packed, gap=8))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            padded_out = padded_module(padded_in, pad_mask=~valid)
            packed_out = packed_module.forward_packed(packed.data, **arguments)
        assert padded_out.dtype == torch.bfloat16
        torch.testing.assert_close(padded_out[valid].float(), packed_out.float(), rtol=0.05, atol=0.05)
        for name, value in packed_module.batch_norm.state_dict().items():
            torch.testing.assert_close(
                padded_module.batch_norm.state_dict()[name], value, rtol=1e-2, atol=1e-3, msg=name
            )
        padded_out[valid].float().square().sum().backward()
        packed_out.float().square().sum().backward()
        assert torch.isfinite(padded_in.grad).all() and (padded_in.grad[~valid] == 0).all()
        cosine = torch.nn.functional.cosine_similarity(
            padded_in.grad[valid].flatten(), packed_in.grad[valid].flatten(), dim=0
        )
        assert cosine > 0.99, cosine
        # the cosine does not see a scaled gradient
        ratio = padded_in.grad[valid].norm() / packed_in.grad[valid].norm()
        assert 0.95 < ratio < 1.05, ratio

    @pytest.mark.unit
    def test_no_shape_depends_on_the_lengths(self):
        """The padded training forward stays one graph under torch.compile's tracer."""
        _, module = self._modules()
        x = torch.randn(3, 40, 6, dtype=torch.float64)
        pad_mask = torch.arange(40)[None, :] >= self.lengths[:, None]
        explanation = torch._dynamo.explain(module)(x, pad_mask)
        assert (explanation.graph_count, explanation.graph_break_count) == (1, 0), explanation

    @pytest.mark.unit
    def test_sync_batch_norm_over_two_processes(self, tmp_path):
        """Two processes with a part of the batch each get the statistics and the gradients of the whole batch."""
        mp.spawn(_run_synchronized_masked_batch_norm, args=(2, str(tmp_path / "init")), nprocs=2, join=True)

    @pytest.mark.unit
    def test_encoder_training_matches_packed(self):
        torch.manual_seed(3)
        padded_encoder = _packed_encoder().double().train()
        assert all(type(layer.conv.batch_norm) is torch.nn.BatchNorm1d for layer in padded_encoder.layers)
        packed_encoder = copy.deepcopy(padded_encoder)
        lengths = torch.tensor([50, 7, 31, 1])
        features = _packed_test_features(lengths)
        padded_out, padded_lengths = padded_encoder(audio_signal=features, length=lengths)
        packed = packed_encoder.forward_sequence_packed(features, lengths)
        torch.testing.assert_close(packed.data, _valid_frames(padded_out, padded_lengths))
        padded_state = padded_encoder.state_dict()
        for name, value in packed_encoder.state_dict().items():
            torch.testing.assert_close(value, padded_state[name], msg=name)
        # a fixed random projection: a loss on the squares is constant behind the final layer norm
        projection = torch.randn_like(packed.data)
        (_valid_frames(padded_out, padded_lengths) * projection).sum().backward()
        (packed.data * projection).sum().backward()
        conv_weight = padded_encoder.layers[0].conv.depthwise_conv.weight
        assert conv_weight.grad.abs().max() > 1e-3  # the loss reaches the convolution module
        padded_parameters = dict(padded_encoder.named_parameters())
        for name, parameter in packed_encoder.named_parameters():
            torch.testing.assert_close(parameter.grad, padded_parameters[name].grad, msg=name)

    @pytest.fixture
    def float32_arithmetic(self):
        """TF32 off, which another test of the process may have left on: the float32 bounds are those of float32."""
        cudnn, matmul = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        yield
        torch.backends.cudnn.allow_tf32 = cudnn
        torch.backends.cuda.matmul.allow_tf32 = matmul

    @pytest.mark.unit
    @pytest.mark.gpu
    @pytest.mark.skipif(not (torch.cuda.is_available() and TRITON_AVAILABLE), reason="requires CUDA and Triton")
    def test_encoder_training_matches_packed_through_the_kernel_on_cuda(self, monkeypatch, float32_arithmetic):
        torch.manual_seed(3)
        padded_encoder = _packed_encoder().cuda().train()
        packed_encoder = copy.deepcopy(padded_encoder)
        lengths = torch.tensor([50, 7, 31, 1], device="cuda")
        features = _packed_test_features(lengths, dtype=torch.float32, device="cuda")
        padded_out, padded_lengths = padded_encoder(audio_signal=features, length=lengths)
        monkeypatch.setattr(PackedSlotLayout, "scatter", _fail)  # the convolution runs the kernel
        packed = packed_encoder.forward_sequence_packed(features, lengths)
        tolerance = dict(rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(packed.data, _valid_frames(padded_out, padded_lengths), **tolerance)
        padded_state = padded_encoder.state_dict()
        for name, value in packed_encoder.state_dict().items():
            torch.testing.assert_close(value, padded_state[name], msg=name, **tolerance)
        projection = torch.randn_like(packed.data)
        (_valid_frames(padded_out, padded_lengths) * projection).sum().backward()
        (packed.data * projection).sum().backward()
        assert padded_encoder.layers[0].conv.depthwise_conv.weight.grad.abs().max() > 1e-3
        padded_parameters = dict(padded_encoder.named_parameters())
        for name, parameter in packed_encoder.named_parameters():
            # the floor covers gradients that are zero in exact arithmetic, as the bias before a batch norm
            torch.testing.assert_close(parameter.grad, padded_parameters[name].grad, rtol=1e-3, atol=1e-3, msg=name)
