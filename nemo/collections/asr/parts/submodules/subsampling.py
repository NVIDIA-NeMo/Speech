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

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.modules.module as torch_module
import torch.utils.checkpoint
from torch.nn import LayerNorm

from nemo.collections.asr.parts.packed_sequence import (
    PackedEncoderActivations,
    PackedSlotLayout,
    lengths_to_cu_seqlens,
    packed_encoder_position_ids,
    packed_sequence_ids,
    packed_slot_layout,
    utterance_of_rows,
    zero_slack_rows,
)
from nemo.collections.asr.parts.submodules.causal_convs import CausalConv1D, CausalConv2D
from nemo.core.utils.optional_libs import TRITON_AVAILABLE, triton_required
from nemo.utils import logging

if TRITON_AVAILABLE:
    from nemo.collections.asr.parts.triton.conv_relu_pool import conv_relu_pool, conv_relu_pool_supported
    from nemo.collections.asr.parts.triton.depthwise_conv import dw_conv2d
    from nemo.collections.asr.parts.triton.subsampling import fused_conv_relu_dw


class FeatureStacking(nn.Module):
    """Stacks consecutive input frames and projects to model dimension.

    Reduces the temporal resolution by ``subsampling_factor`` while increasing
    the feature dimension proportionally, then linearly projects back to
    ``feat_out``.

    Args:
        subsampling_factor: Number of consecutive frames to stack.
        feat_in: Input feature dimension.
        feat_out: Output feature dimension.
    """

    def __init__(self, subsampling_factor: int, feat_in: int, feat_out: int):
        super().__init__()
        self.subsampling_factor = subsampling_factor
        self.proj = nn.Linear(subsampling_factor * feat_in, feat_out, bias=False)

    def compute_num_out_frames(self, in_frames):
        return (in_frames + self.subsampling_factor - 1) // self.subsampling_factor

    def get_sampling_frames(self):
        """Input frames consumed per output frame — probed by the cache-aware streaming utils."""
        return self.subsampling_factor

    def get_streaming_cache_size(self):
        """Input-frame look-back needed to reproduce the offline output. Stacking is
        non-overlapping, so a chunk aligned to ``subsampling_factor`` needs none."""
        return 0

    def forward(self, x, lengths=None):
        """
        Args:
            x: (B, C, T) input features.
            lengths: (B,) valid lengths per sample.
        Returns:
            x: (B, T', feat_out) stacked and projected features.
            lengths: (B,) updated lengths after subsampling.
        """
        if isinstance(x, PackedEncoderActivations):
            if lengths is not None:
                raise ValueError("lengths must be omitted when x is PackedEncoderActivations.")
            return self.forward_packed(x)
        if lengths is None:
            raise ValueError("lengths are required for padded FeatureStacking input.")
        x = x.transpose(1, 2)  # (B, C, T) -> (B, T, C)
        b, t, c = x.size()
        t_new = self.compute_num_out_frames(t)
        pad_size = t_new * self.subsampling_factor - t
        # Keep padding in the exported graph even when the example length is divisible.
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling() or pad_size > 0:
            x = nn.functional.pad(x, (0, 0, 0, pad_size))
        x = x.reshape(b, t_new, c * self.subsampling_factor)
        x = self.proj(x)
        lengths = self.compute_num_out_frames(lengths)
        return x, lengths

    def forward_packed(self, packed: PackedEncoderActivations) -> PackedEncoderActivations:
        """Stack and project token-flat feature sequences without batch padding."""
        stacked = self.stack_packed(packed)
        return stacked.with_data(self.proj(stacked.data))

    def stack_packed(self, packed: PackedEncoderActivations) -> PackedEncoderActivations:
        """Stack token-flat frames, retaining packed metadata for grouped projection.

        A bounded batch (capacity mode) gives a bounded batch
        with ``ceil((rows + B * (subsampling_factor - 1)) / subsampling_factor)`` rows,
        which holds for any content of the input rows, so nothing is copied from the GPU to the CPU.
        """
        if packed.data.shape[1] * self.subsampling_factor != self.proj.in_features:
            raise ValueError(
                f"Expected packed feature width {self.proj.in_features // self.subsampling_factor}, "
                f"got {packed.data.shape[1]}."
            )
        output_lengths = self.compute_num_out_frames(packed.lengths)
        output_cu_seqlens = torch.cat(
            [output_lengths.new_zeros(1, dtype=torch.int32), output_lengths.cumsum(0, dtype=torch.int32)]
        )
        data = packed.data
        if packed.bounded:
            # every utterance fills at most subsampling_factor - 1 slots more than it has frames
            slack_slots = packed.batch_size * (self.subsampling_factor - 1)
            slot_count = self.compute_num_out_frames(packed.total_tokens + slack_slots) * self.subsampling_factor
            # the rows after the valid frames go into the slots after the valid ones, which the projection computes on
            data = zero_slack_rows(data, packed.cu_seqlens)
        else:
            slot_count = int(output_cu_seqlens[-1].item()) * self.subsampling_factor
        slot_indices = torch.arange(slot_count, device=packed.data.device)
        slot_boundaries = output_cu_seqlens[1:].to(torch.int64) * self.subsampling_factor
        slot_sequence_ids = torch.bucketize(slot_indices, slot_boundaries, right=True)
        if isinstance(packed.padding_value, torch.Tensor):
            padding_value = packed.padding_value.to(packed.data)
            if packed.bounded:
                # the slots after the valid ones belong to no utterance: a row of zeros for them
                padding_value = torch.cat([padding_value, padding_value.new_zeros((1, padding_value.shape[1]))])
            slots = padding_value[slot_sequence_ids].clone()
        else:
            slots = packed.data.new_full((slot_count, packed.data.shape[1]), packed.padding_value)
        if packed.padded_length is not None and slot_count:
            slot_starts = output_cu_seqlens[slot_sequence_ids].to(torch.int64) * self.subsampling_factor
            local_slots = slot_indices - slot_starts
            slots.masked_fill_(local_slots.unsqueeze(1) >= packed.padded_length, 0.0)
        if packed.total_tokens:
            token_indices = torch.arange(packed.total_tokens, device=packed.data.device)
            sequence_ids = utterance_of_rows(token_indices, packed.cu_seqlens)
            local_positions = token_indices - packed.cu_seqlens[sequence_ids]
            slot_positions = output_cu_seqlens[sequence_ids].to(torch.int64) * self.subsampling_factor
            slots[slot_positions + local_positions] = data
        stacked = slots.reshape(-1, self.proj.in_features)
        max_seqlen = self.compute_num_out_frames(packed.max_seqlen)
        return PackedEncoderActivations.from_validated(
            stacked, output_lengths, output_cu_seqlens, max_seqlen, bounded=packed.bounded
        )


class WindowConvSubsampling(nn.Module):
    """The ``dw_striding`` conv stem of :class:`ConvSubsampling`, applied separately to each window.

    Each output frame encodes one non-overlapping, aligned window of ``subsampling_factor`` input
    frames, the same windows that :class:`FeatureStacking` stacks. No output frame depends on a
    neighbouring window, so streaming chunks aligned to ``subsampling_factor`` subsample exactly as
    in a full utterance, with no streaming cache. Sequence-packed input is not supported.

    Args:
        subsampling_factor: Input frames per window and output frame; a power of 2, at least 2.
        feat_in: Input feature dimension.
        feat_out: Output feature dimension.
        conv_channels: Channels of every conv stage.
        use_triton: Fused Triton kernels; ``None`` uses them when Triton is available. They need
            ``subsampling_factor >= 4``.
    """

    def __init__(
        self,
        subsampling_factor: int,
        feat_in: int,
        feat_out: int,
        conv_channels: int = 256,
        use_triton: bool | None = None,
    ):
        super().__init__()
        if subsampling_factor < 2 or subsampling_factor & (subsampling_factor - 1):
            raise ValueError(f"subsampling_factor must be a power of 2 and at least 2, got {subsampling_factor}.")
        self.subsampling_factor = subsampling_factor
        self.feat_in = feat_in
        self.conv_channels = conv_channels
        num_stages = int(math.log2(subsampling_factor))

        activation = nn.ReLU()
        layers = [nn.Conv2d(1, conv_channels, kernel_size=3, stride=2, padding=1), activation]
        for _ in range(num_stages - 1):
            layers += [
                nn.Conv2d(conv_channels, conv_channels, kernel_size=3, stride=2, padding=1, groups=conv_channels),
                nn.Conv2d(conv_channels, conv_channels, kernel_size=1),
                activation,
            ]
        self.conv = MaskedConvSequential(*layers)
        self.conv.all_frames_valid = True
        supported = num_stages >= 2
        if use_triton and not supported:
            raise ValueError("use_triton=True needs subsampling_factor >= 4; a factor of 2 has no depthwise to fuse.")
        self.conv.fuse_triton = supported and (TRITON_AVAILABLE if use_triton is None else use_triton)

        freq_out = feat_in
        for _ in range(num_stages):
            freq_out = (freq_out + 1) // 2
        self.out = nn.Linear(conv_channels * freq_out, feat_out)
        # The first stage's output is the largest tensor in the stem, and the fused kernels launch
        # one CUDA grid block per window on an axis capped at 65535.
        self._max_windows_per_conv = min(
            _MAX_CUDA_GRID_YZ,
            max(1, _MAX_CONV_NUMEL_32BIT // (conv_channels * (subsampling_factor // 2) * ((feat_in + 1) // 2))),
        )

    def compute_num_out_frames(self, in_frames):
        return (in_frames + self.subsampling_factor - 1) // self.subsampling_factor

    def get_sampling_frames(self):
        return self.subsampling_factor

    def get_streaming_cache_size(self):
        return 0

    def forward(self, x, lengths=None):
        """
        Args:
            x: (B, C, T) input features.
            lengths: (B,) valid lengths per sample.
        Returns:
            x: (B, T', feat_out) subsampled features.
            lengths: (B,) updated lengths after subsampling.
        """
        if isinstance(x, PackedEncoderActivations):
            raise NotImplementedError("WindowConvSubsampling does not support PackedEncoderActivations input.")
        if lengths is None:
            raise ValueError("lengths are required for WindowConvSubsampling input.")
        b, c, t = x.size()
        t_new = self.compute_num_out_frames(t)
        pad_size = t_new * self.subsampling_factor - t
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling() or pad_size > 0:
            x = nn.functional.pad(x, (0, pad_size))
        # (B, C, T) -> (B * T', subsampling_factor, C): one (time, freq) image per window, every frame valid.
        windows = x.transpose(1, 2).reshape(b * t_new, self.subsampling_factor, c)
        # Export records a fixed split size, which would not match other input shapes.
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_exporting():
            chunks = [windows]
        else:
            chunks = torch.split(windows, self._max_windows_per_conv)
        encoded = [
            self.conv(w, w.new_full((w.size(0),), self.subsampling_factor, dtype=torch.int64))[0] for w in chunks
        ]
        encoded = encoded[0] if len(encoded) == 1 else torch.cat(encoded)
        # (B * T', conv_channels, 1, F') -> (B, T', conv_channels * F')
        x = self.out(encoded.reshape(b, t_new, -1))
        return x, self.compute_num_out_frames(lengths)


class StackingSubsampling(torch.nn.Module):
    """Stacking subsampling which simply stacks consecutive frames to reduce the sampling rate
    Args:
        subsampling_factor (int): The subsampling factor
        feat_in (int): size of the input features
        feat_out (int): size of the output features
        norm (bool): whether to use an MLP layer after the stacking along with normalization. default is False.
    """

    def __init__(self, subsampling_factor, feat_in, feat_out, norm=False):
        super(StackingSubsampling, self).__init__()
        self.subsampling_factor = subsampling_factor
        self.proj_out = torch.nn.Linear(subsampling_factor * feat_in, feat_out)
        if norm:
            self.pre_norm = LayerNorm(feat_in)
        else:
            self.pre_norm = None

    def get_sampling_frames(self):
        return self.subsampling_factor

    def get_streaming_cache_size(self):
        return 0

    def get_streaming_drop_size(self, cache_size: int) -> int:
        """Number of subsampled output frames produced from `cache_size` input frames.

        Used by streaming encoders to know how many leading frames of the encoder output
        correspond to the pre-encode left-context cache, so they can be dropped after
        subsampling. For StackingSubsampling the relation is exact: subsampling_factor
        consecutive frames stack into one output frame.
        """
        if cache_size <= 0:
            return 0
        return cache_size // self.subsampling_factor

    def forward(self, x, lengths):
        b, t, h = x.size()
        t_new = (t + self.subsampling_factor - 1) // self.subsampling_factor
        pad_size = t_new * self.subsampling_factor - t
        x = torch.nn.functional.pad(x, (0, 0, 0, pad_size))
        if self.pre_norm is not None:
            x = self.pre_norm(x)
        x = torch.reshape(x, (b, t_new, h * self.subsampling_factor))
        x = self.proj_out(x)
        lengths = torch.div(lengths + pad_size, self.subsampling_factor, rounding_mode='floor')
        return x, lengths


# Conv kernels index elements with 32-bit ints, so a tensor entering or leaving a conv must
# hold fewer than this many elements. See https://github.com/pytorch/pytorch/issues/80020
_MAX_CONV_NUMEL_32BIT = 2**31 - 1
_MAX_CUDA_GRID_YZ = 65535


class ConvSubsampling(torch.nn.Module):
    """Convolutional subsampling which supports VGGNet and striding approach introduced in:
    VGGNet Subsampling: Transformer-transducer: end-to-end speech recognition with self-attention (https://arxiv.org/pdf/1910.12977.pdf)
    Striding Subsampling: "Speech-Transformer: A No-Recurrence Sequence-to-Sequence Model for Speech Recognition" by Linhao Dong et al. (https://ieeexplore.ieee.org/document/8462506)
    Args:
        subsampling (str): The subsampling technique from {"vggnet", "striding", "dw-striding"}
        subsampling_factor (int): The subsampling factor, a power of 2 for the default layout;
            with `conv_strides`, the product of the per-stage time strides
        subsampling_conv_chunking_factor (int): Input chunking factor which can be -1 (no chunking)
        1 (auto) or a power of 2. Default is 1
        feat_in (int): size of the input features
        feat_out (int): size of the output features
        conv_channels: number of channels of the convolution layers,
            one value for all stages, or one per stage together with `conv_strides`
        activation (Module): activation function, default is nn.ReLU()
        use_triton: Triton kernels: for "dw_striding" in `forward`, and in `forward_packed` for a first stage
            of a convolution, a ReLU and a `freq_pools` of 2 to 8, with `packed_channels_last`;
            `None` uses them when Triton is available
        conv_strides: for "striding", the time stride of each 3x3 stage instead of stride 2 on both axes;
            the frequency axis is then reduced only by `freq_pools`,
            and the product of the strides must equal `subsampling_factor`
        freq_pools: with `conv_strides`, a max-pool over the frequency axis after each stage, 1 for none
        out_bias: bias of the output projection
        packed_channels_last: `forward_packed` runs its convolutions channels-last,
            which is faster on a GPU under `torch.compile` and can be slower without it;
            a layer with a hook is called as it is, and `False` calls all of them. `forward` is unchanged

    Note:
        1D convolution stacks ('striding_conv1d', 'dw_striding_conv1d') run without masking
        and are not padding-invariant.
    """

    def __init__(
        self,
        subsampling,
        subsampling_factor,
        feat_in,
        feat_out,
        conv_channels: int | Sequence[int],
        subsampling_conv_chunking_factor=1,
        activation=nn.ReLU(),
        is_causal=False,
        use_triton: bool | None = None,
        conv_strides: Sequence[int] | None = None,
        freq_pools: Sequence[int] | None = None,
        out_bias: bool = True,
        packed_channels_last: bool = True,
    ):
        super(ConvSubsampling, self).__init__()
        self._subsampling = subsampling
        self.packed_channels_last = packed_channels_last
        # per-stage channel lists arrive as plain lists or as OmegaConf sequences from Hydra instantiation
        channels_per_stage = isinstance(conv_channels, Sequence) and not isinstance(conv_channels, str)
        if channels_per_stage and conv_strides is None:
            raise ValueError(f"conv_channels per stage ({list(conv_channels)}) needs conv_strides")
        # the 32-bit indexing guard sizes the output of the first convolution
        self._conv_channels = conv_channels[0] if channels_per_stage else conv_channels
        self._feat_in = feat_in
        self._feat_out = feat_out
        self._time_strides = list(conv_strides) if conv_strides is not None else None
        self._freq_pools = list(freq_pools) if freq_pools is not None else None

        if self._time_strides is not None:
            if subsampling != 'striding':
                raise ValueError("conv_strides is only supported with subsampling='striding'")
            if is_causal:
                raise ValueError("conv_strides is not supported with causal subsampling")
            if any(not isinstance(stride, int) or stride < 1 for stride in self._time_strides):
                raise ValueError(f"conv_strides must be positive integers, got {self._time_strides}")
            if self._freq_pools is not None and any(
                not isinstance(pool, int) or pool < 1 for pool in self._freq_pools
            ):
                raise ValueError(f"freq_pools must be positive integers, got {self._freq_pools}")
            if math.prod(self._time_strides) != subsampling_factor:
                raise ValueError(
                    f"The product of conv_strides {self._time_strides} must equal subsampling_factor {subsampling_factor}"
                )
            self._sampling_num = len(self._time_strides)
            if self._freq_pools is None:
                self._freq_pools = [1] * self._sampling_num
        else:
            if subsampling_factor % 2 != 0:
                raise ValueError("Sampling factor should be a multiply of 2!")
            self._sampling_num = int(math.log(subsampling_factor, 2))
        self.subsampling_factor = subsampling_factor
        self.is_causal = is_causal

        if (
            subsampling_conv_chunking_factor != -1
            and subsampling_conv_chunking_factor != 1
            and subsampling_conv_chunking_factor % 2 != 0
        ):
            raise ValueError("subsampling_conv_chunking_factor should be -1, 1, or a power of 2")
        self.subsampling_conv_chunking_factor = subsampling_conv_chunking_factor

        in_channels = 1
        layers = []

        if subsampling == 'vggnet':
            self._stride = 2
            self._kernel_size = 2
            self._ceil_mode = True

            self._left_padding = 0
            self._right_padding = 0

            for i in range(self._sampling_num):
                layers.append(
                    torch.nn.Conv2d(
                        in_channels=in_channels, out_channels=conv_channels, kernel_size=3, stride=1, padding=1
                    )
                )
                layers.append(activation)
                layers.append(
                    torch.nn.Conv2d(
                        in_channels=conv_channels, out_channels=conv_channels, kernel_size=3, stride=1, padding=1
                    )
                )
                layers.append(activation)
                layers.append(
                    torch.nn.MaxPool2d(
                        kernel_size=self._kernel_size,
                        stride=self._stride,
                        padding=self._left_padding,
                        ceil_mode=self._ceil_mode,
                    )
                )
                in_channels = conv_channels

        elif subsampling == 'dw_striding':
            self._stride = 2
            self._kernel_size = 3
            self._ceil_mode = False

            if self.is_causal:
                self._left_padding = self._kernel_size - 1
                self._right_padding = self._stride - 1
                self._max_cache_len = subsampling_factor + 1
            else:
                self._left_padding = (self._kernel_size - 1) // 2
                self._right_padding = (self._kernel_size - 1) // 2
                self._max_cache_len = 0

            # Layer 1
            if self.is_causal:
                layers.append(
                    CausalConv2D(
                        in_channels=in_channels,
                        out_channels=conv_channels,
                        kernel_size=self._kernel_size,
                        stride=self._stride,
                        padding=None,
                    )
                )
            else:
                layers.append(
                    torch.nn.Conv2d(
                        in_channels=in_channels,
                        out_channels=conv_channels,
                        kernel_size=self._kernel_size,
                        stride=self._stride,
                        padding=self._left_padding,
                    )
                )
            in_channels = conv_channels
            layers.append(activation)

            for i in range(self._sampling_num - 1):
                if self.is_causal:
                    layers.append(
                        CausalConv2D(
                            in_channels=in_channels,
                            out_channels=in_channels,
                            kernel_size=self._kernel_size,
                            stride=self._stride,
                            padding=None,
                            groups=in_channels,
                        )
                    )
                else:
                    layers.append(
                        torch.nn.Conv2d(
                            in_channels=in_channels,
                            out_channels=in_channels,
                            kernel_size=self._kernel_size,
                            stride=self._stride,
                            padding=self._left_padding,
                            groups=in_channels,
                        )
                    )

                layers.append(
                    torch.nn.Conv2d(
                        in_channels=in_channels,
                        out_channels=conv_channels,
                        kernel_size=1,
                        stride=1,
                        padding=0,
                        groups=1,
                    )
                )
                layers.append(activation)
                in_channels = conv_channels

        elif subsampling == 'striding' and self._time_strides is not None:
            self._stride = max(self._time_strides)
            self._kernel_size = 3
            self._ceil_mode = False
            self._left_padding = 1
            self._right_padding = 1
            self._max_cache_len = 0
            channels = list(conv_channels) if channels_per_stage else [conv_channels] * self._sampling_num
            if len(channels) != self._sampling_num or len(self._freq_pools) != self._sampling_num:
                raise ValueError("conv_channels and freq_pools need one entry per stride")
            for out_channels, stride, pool in zip(channels, self._time_strides, self._freq_pools):
                layers.append(
                    torch.nn.Conv2d(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        kernel_size=self._kernel_size,
                        stride=(stride, 1),
                        padding=self._left_padding,
                    )
                )
                layers.append(activation)
                if pool > 1:
                    layers.append(torch.nn.MaxPool2d(kernel_size=(1, pool), stride=(1, pool)))
                in_channels = out_channels

        elif subsampling == 'striding':
            self._stride = 2
            self._kernel_size = 3
            self._ceil_mode = False

            if self.is_causal:
                self._left_padding = self._kernel_size - 1
                self._right_padding = self._stride - 1
                self._max_cache_len = subsampling_factor + 1
            else:
                self._left_padding = (self._kernel_size - 1) // 2
                self._right_padding = (self._kernel_size - 1) // 2
                self._max_cache_len = 0

            for i in range(self._sampling_num):
                if self.is_causal:
                    layers.append(
                        CausalConv2D(
                            in_channels=in_channels,
                            out_channels=conv_channels,
                            kernel_size=self._kernel_size,
                            stride=self._stride,
                            padding=None,
                        )
                    )
                else:
                    layers.append(
                        torch.nn.Conv2d(
                            in_channels=in_channels,
                            out_channels=conv_channels,
                            kernel_size=self._kernel_size,
                            stride=self._stride,
                            padding=self._left_padding,
                        )
                    )
                layers.append(activation)
                in_channels = conv_channels

        elif subsampling == 'striding_conv1d':

            in_channels = feat_in

            self._stride = 2
            self._kernel_size = 5
            self._ceil_mode = False

            if self.is_causal:
                self._left_padding = self._kernel_size - 1
                self._right_padding = self._stride - 1
                self._max_cache_len = subsampling_factor + 1
            else:
                self._left_padding = (self._kernel_size - 1) // 2
                self._right_padding = (self._kernel_size - 1) // 2
                self._max_cache_len = 0

            for i in range(self._sampling_num):
                if self.is_causal:
                    layers.append(
                        CausalConv1D(
                            in_channels=in_channels,
                            out_channels=feat_out if self._sampling_num == i + 1 else conv_channels,
                            kernel_size=self._kernel_size,
                            stride=self._stride,
                            padding=None,
                        )
                    )
                else:
                    layers.append(
                        torch.nn.Conv1d(
                            in_channels=in_channels,
                            out_channels=feat_out if self._sampling_num == i + 1 else conv_channels,
                            kernel_size=self._kernel_size,
                            stride=self._stride,
                            padding=self._left_padding,
                        )
                    )
                layers.append(activation)
                in_channels = conv_channels

        elif subsampling == 'dw_striding_conv1d':

            in_channels = feat_in

            self._stride = 2
            self._kernel_size = 5
            self._ceil_mode = False

            self._left_padding = (self._kernel_size - 1) // 2
            self._right_padding = (self._kernel_size - 1) // 2

            # Layer 1
            layers.extend(
                [
                    torch.nn.Conv1d(
                        in_channels=in_channels,
                        out_channels=in_channels,
                        kernel_size=self._kernel_size,
                        stride=self._stride,
                        padding=self._left_padding,
                        groups=in_channels,
                    ),
                    torch.nn.Conv1d(
                        in_channels=in_channels,
                        out_channels=feat_out if self._sampling_num == 1 else conv_channels,
                        kernel_size=1,
                        stride=1,
                        padding=0,
                        groups=1,
                    ),
                ]
            )
            in_channels = conv_channels
            layers.append(activation)

            for i in range(self._sampling_num - 1):
                layers.extend(
                    [
                        torch.nn.Conv1d(
                            in_channels=in_channels,
                            out_channels=in_channels,
                            kernel_size=self._kernel_size,
                            stride=self._stride,
                            padding=self._left_padding,
                            groups=in_channels,
                        ),
                        torch.nn.Conv1d(
                            in_channels=in_channels,
                            out_channels=feat_out if self._sampling_num == i + 2 else conv_channels,
                            kernel_size=1,
                            stride=1,
                            padding=0,
                            groups=1,
                        ),
                    ]
                )
                layers.append(activation)
                in_channels = conv_channels

        else:
            raise ValueError(f"Not valid sub-sampling: {subsampling}!")

        if subsampling == "striding" and self._time_strides is not None:
            # the strided stages keep the frequency axis; only the pools reduce it
            freq = feat_in
            for pool in self._freq_pools:
                freq //= pool
            self.out = torch.nn.Linear(in_channels * freq, feat_out, bias=out_bias)
            self.conv2d_subsampling = True
        elif subsampling in ["vggnet", "dw_striding", "striding"]:

            in_length = torch.tensor(feat_in, dtype=torch.float)
            out_length = calc_length(
                lengths=in_length,
                all_paddings=self._left_padding + self._right_padding,
                kernel_size=self._kernel_size,
                stride=self._stride,
                ceil_mode=self._ceil_mode,
                repeat_num=self._sampling_num,
            )
            self.out = torch.nn.Linear(conv_channels * int(out_length), feat_out, bias=out_bias)
            self.conv2d_subsampling = True
        elif subsampling in ["striding_conv1d", "dw_striding_conv1d"]:
            self.out = None
            self.conv2d_subsampling = False
        else:
            raise ValueError(f"Not valid sub-sampling: {subsampling}!")

        if self.conv2d_subsampling:
            self.conv = MaskedConvSequential(*layers)
        else:
            self.conv = torch.nn.Sequential(*layers)

        # The kernels implement `dw_striding`'s layout, [conv, act] + (sampling_num - 1) x
        # [dw, pw, act], with ReLU baked in; a factor of 2 stops after [conv, act], leaving no
        # depthwise to fuse.
        supported = subsampling == 'dw_striding' and self._sampling_num >= 2 and isinstance(activation, nn.ReLU)
        # `forward_packed` has a kernel for a first stage [conv from one channel, ReLU, pool over features]
        packed_first_stage_supported = packed_channels_last and _first_stage_pool_width(layers) is not None
        if use_triton and not (supported or packed_first_stage_supported):
            logging.warning(
                "use_triton=True was requested, but the fused kernels only cover dw_striding with "
                "subsampling_factor >= 4 and a ReLU activation, and the sequence-packed first stage of "
                "conv_strides with packed_channels_last, a ReLU and a frequency pool of 2 to 8, "
                "falling back to PyTorch instead."
            )
        if self.conv2d_subsampling:
            self.conv.fuse_triton = supported and (TRITON_AVAILABLE if use_triton is None else use_triton)
        self._packed_first_stage_triton = packed_first_stage_supported and (
            TRITON_AVAILABLE if use_triton is None else use_triton
        )

    def get_sampling_frames(self):
        return [1, self.subsampling_factor]

    def get_streaming_cache_size(self):
        return [0, self.subsampling_factor + 1]

    def get_streaming_drop_size(self, cache_size: int) -> int:
        """Number of subsampled output frames produced from `cache_size` input frames.

        For convolutional subsampling with stride > 1, the length transformation through
        each layer is not a simple floor division: it follows the recurrence
        `L_next = floor((L + all_paddings - kernel_size) / stride) + 1` (or `ceil` when
        `_ceil_mode` is set). Composed over `_sampling_num` layers, the result is what
        `calc_length` already computes for the actual forward pass. Using the same helper
        here keeps the streaming-drop count consistent with the encoder's own length
        bookkeeping for arbitrary `cache_size`, instead of a divisor approximation that
        only happens to match the default `subsampling_factor + 1` cache size.
        """
        if cache_size <= 0:
            return 0
        out = calc_length(
            torch.tensor(cache_size, dtype=torch.float),
            all_paddings=self._left_padding + self._right_padding,
            kernel_size=self._kernel_size,
            stride=self._stride,
            ceil_mode=self._ceil_mode,
            repeat_num=self._sampling_num,
        )
        return int(out.item())

    def _first_conv_output_numel(self, x):
        """Element count of the first conv's output, the largest activation of the default stacks.

        ``x`` is the ``(B, T, F)`` input before the channel dim is added. Only valid for the
        strided 'striding'/'dw_striding' variants; 'vgg' starts with stride-1 convs, so its
        largest activation is not bounded by this estimate.
        With per-stage strides a later conv can be larger, see ``_max_conv_numel``.
        """
        b, t, f = x.size()
        pad = (self._left_padding, self._right_padding)
        if self._time_strides is not None:
            # the per-stage stages stride only in time and keep the frequency axis
            out_t = calculate_conv_output_size(t, self._kernel_size, self._time_strides[0], pad)
            out_f = calculate_conv_output_size(f, self._kernel_size, 1, pad)
        else:
            out_t = calculate_conv_output_size(t, self._kernel_size, self._stride, pad)
            out_f = calculate_conv_output_size(f, self._kernel_size, self._stride, pad)
        return b * self._conv_channels * out_t * out_f

    def _max_conv_numel(self, x):
        """Largest element count among the conv input and every conv output of the stack.

        The 32-bit indexing guard and the automatic chunking bound the batch by this count.
        With per-stage strides and channels a later conv can hold more elements than the first,
        when its channels grow faster than the strides and pools shrink the map,
        so the stages are walked one by one; the default stacks keep the first-conv estimate.
        """
        b, t, f = x.size()
        largest = b * t * f
        if self._time_strides is None:
            return max(largest, self._first_conv_output_numel(x))
        pad = (self._left_padding, self._right_padding)
        convs = (layer for layer in self.conv if isinstance(layer, torch.nn.Conv2d))
        for conv, stride, pool in zip(convs, self._time_strides, self._freq_pools):
            t = calculate_conv_output_size(t, self._kernel_size, stride, pad)
            f = calculate_conv_output_size(f, self._kernel_size, 1, pad)
            # the conv output is counted before the pool that follows it
            largest = max(largest, b * conv.out_channels * t * f)
            f //= pool
        return largest

    def forward_packed(self, packed: PackedEncoderActivations) -> PackedEncoderActivations:
        """Subsample token-flat features to token-flat outputs.

        The utterances are laid out on one gapped time axis (``PackedSlotLayout``):
        every slot starts at a multiple of the subsampling factor
        and keeps at least as many empty frames after the utterance as a layer pads, at every stage,
        and the frames outside the utterances are zeroed before every layer as the padded forward masks them.
        The strided convolutions therefore keep their stride phase per utterance and read zeros beyond it,
        on the left as well, where the padding of a causal stack is the gap after the utterance before,
        and the result equals ``forward`` on the padded batch at the valid frames.
        The ``striding`` and ``dw_striding`` stacks are supported, causal or not.
        A capacity batch (``packed.bounded``) is refused with a causal stack:
        the stack gives an utterance without frames one output frame, so the unused slots would become utterances.

        Args:
            packed: features of all utterances, data of shape ``(sum(T_i), feat_in)``.

        Returns:
            The subsampled features, data of shape ``(sum(T'_i), feat_out)``.
        """
        reason = self.sequence_packed_unsupported_reason()
        if reason is not None:
            raise NotImplementedError(reason)
        if packed.data.shape[1] != self._feat_in:
            raise ValueError(f"Packed features must have width {self._feat_in}, got {packed.data.shape[1]}.")
        gap = self._check_packed_stack_gaps()
        if packed.bounded and self.is_causal:
            raise NotImplementedError(
                "Causal subsampling (is_causal=True) has no capacity mode: "
                "the stack gives an utterance without frames one output frame, "
                "so the unused slots of a capacity batch would become utterances."
            )
        if packed.batch_size == 0:
            # a rank without utterances keeps every parameter in the graph, as the packed attention does
            anchor = packed.data.sum() * 0.0
            for parameter in self.conv.parameters():
                anchor = anchor + parameter.sum().to(anchor.dtype) * 0.0
            empty = self.out(packed.data.new_zeros((0, self.out.in_features))) + anchor
            return PackedEncoderActivations.from_validated(empty, packed.lengths, packed.cu_seqlens, 0)
        layout = packed_slot_layout(packed, alignment=self.subsampling_factor, gap=gap)
        if packed.bounded:
            # capacity mode: one group over the slot capacity, the output buffer sized by the frame capacity,
            # nothing read on the host; the slot buffer stays below the indexing limit when
            # channels x slots x features of the widest stage does, which the batch sizes of the packed
            # trainings keep (the split above is for the dense formula of the padded forward)
            out_bound = self._packed_output_frames(packed.max_seqlen)
            total_out = self._packed_output_frames(packed.total_tokens) + packed.batch_size * self._strided_stages()
            # the rows after the valid frames land in one slot, which the convolutions compute on
            rows = zero_slack_rows(packed.data, packed.cu_seqlens)
            data, out_lengths = self._forward_packed_group(
                rows, packed.lengths, layout.slot_offsets, layout.token_slots, layout.total_slots, total_out
            )
            out_lengths = out_lengths.to(torch.int64)
            return PackedEncoderActivations.from_validated(
                data, out_lengths, lengths_to_cu_seqlens(out_lengths), out_bound, bounded=True
            )
        outputs = []
        lengths = []
        for first, last in self._packed_sequence_groups(layout):
            group_slots = int((layout.slot_offsets[last - 1] + layout.slot_lengths[last - 1]).item()) - int(
                layout.slot_offsets[first].item()
            )
            start, end = int(packed.cu_seqlens[first].item()), int(packed.cu_seqlens[last].item())
            data, out_lengths = self._forward_packed_group(
                packed.data[start:end],
                packed.lengths[first:last],
                layout.slot_offsets[first:last] - layout.slot_offsets[first],
                layout.token_slots[start:end] - layout.slot_offsets[first],
                group_slots,
            )
            outputs.append(data)
            lengths.append(out_lengths)
        out_lengths = torch.cat(lengths).to(torch.int64)
        max_seqlen = int(out_lengths.max().item()) if out_lengths.numel() else 0
        return PackedEncoderActivations.from_validated(
            torch.cat(outputs), out_lengths, lengths_to_cu_seqlens(out_lengths), max_seqlen
        )

    def _packed_output_frames(self, frames: int) -> int:
        """Output frames of one utterance of ``frames`` input frames through the strided stages (host arithmetic)."""
        for layer in self.conv:
            if hasattr(layer, 'stride') and layer.stride != (1, 1):
                frames = calculate_conv_output_size(
                    frames, layer.kernel_size[0], layer.stride[0], _layer_padding(layer)
                )
        return int(frames)

    def _strided_stages(self) -> int:
        return sum(1 for layer in self.conv if hasattr(layer, 'stride') and layer.stride != (1, 1))

    def sequence_packed_unsupported_reason(self) -> str | None:
        """Why ``forward_packed`` cannot run this stack, or None when it can.

        The ``striding`` and ``dw_striding`` stacks have one, causal or not;
        VGGNet pools with ``ceil_mode``, which the floor-mode lengths of the gapped layout do not model,
        and the Conv1d stacks are not laid out on the gapped axis.
        A ``subsampling_factor`` that is no power of two builds a default stack that subsamples by less,
        while the slots are aligned to the factor, so the utterances would lose their stride phase.
        """
        # TODO(albertz): a packed form for these stacks once their padded forward runs again,
        # https://github.com/NVIDIA-NeMo/Speech/issues/16223
        if not self.conv2d_subsampling or self._subsampling == 'vggnet':
            return f"subsampling={self._subsampling!r} has no sequence-packed form."
        if self._time_strides is None and 2**self._sampling_num != self.subsampling_factor:
            return (
                f"subsampling_factor={self.subsampling_factor} is not a power of two: the stack subsamples by "
                f"{2**self._sampling_num}, which the sequence-packed form does not lay out."
            )
        return None

    def _check_packed_stack_gaps(self) -> int:
        """Verify that no layer of the stack reads across utterances on the gapped time axis; returns the input gap.

        At the input stage every slot starts at a multiple of the subsampling factor
        and leaves at least that many empty frames after its utterance for every frame a layer pads:
        the causal stacks pad two frames on the left, which the gap before an utterance holds at every stage.
        A layer with time kernel k (dilation included), stride s and padding (left, right) reads at most
        max(left, right) frames beyond an utterance, which must stay inside the gap,
        and leaves at least ceil((gap + k - left - right - s) / s) empty frames behind it.
        """
        gap = input_gap = self.subsampling_factor * max(self._left_padding, self._right_padding)
        for layer in self.conv:
            if not isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.MaxPool2d)):
                continue  # activations
            kernel, stride = _time_axis(layer.kernel_size), _time_axis(layer.stride)
            kernel = (kernel - 1) * _time_axis(layer.dilation) + 1
            left, right = _layer_padding(layer)
            if max(left, right) > gap:
                raise NotImplementedError(
                    f"{type(layer).__name__} with time padding {(left, right)} reads beyond the {gap} empty frames "
                    "between utterances; this convolution stack has no sequence-packed form."
                )
            gap = -(-(gap + kernel - left - right - stride) // stride)
        return input_gap

    def _packed_sequence_groups(self, layout: PackedSlotLayout) -> list[tuple[int, int]]:
        """Split the utterances into groups whose convolution activations stay below the indexing limit.

        The padded forward splits the batch for the same reason (``subsampling_conv_chunking_factor``);
        here a group is a run of utterances, and a group boundary is exact because the slots are independent.
        """
        batch_size = layout.slot_lengths.numel()
        if batch_size == 0:
            return []
        if self.subsampling_conv_chunking_factor == -1:
            return [(0, batch_size)]
        if self.subsampling_conv_chunking_factor > 1:
            group_count = min(self.subsampling_conv_chunking_factor, batch_size)
            bounds = [round(index * batch_size / group_count) for index in range(group_count + 1)]
            return [
                (bounds[index], bounds[index + 1]) for index in range(group_count) if bounds[index + 1] > bounds[index]
            ]
        # the widest activation of the stack must stay indexable, see https://github.com/pytorch/pytorch/issues/80020
        channels = max(layer.out_channels for layer in self.conv if isinstance(layer, nn.Conv2d))
        slot_limit = max(1, (2**31 - 1) // (channels * self._feat_in))
        if layout.total_slots <= slot_limit:
            return [(0, batch_size)]
        groups = []
        first = 0
        slot_lengths = layout.slot_lengths.tolist()
        current = 0
        for index, slots in enumerate(slot_lengths):
            if current and current + slots > slot_limit:
                groups.append((first, index))
                first, current = index, 0
            current += slots
        groups.append((first, batch_size))
        return groups

    def _forward_packed_group(
        self,
        data: torch.Tensor,
        lengths: torch.Tensor,
        slot_offsets: torch.Tensor,
        token_slots: torch.Tensor,
        total_slots: int,
        total_out: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The convolution stack over one gapped time axis; returns the valid output frames and their lengths.

        ``total_out`` (capacity mode) sizes the output buffer; its rows beyond the valid frames read the last slot.
        """
        x = data.new_zeros((total_slots, data.shape[1])).index_copy(0, token_slots, data)
        x = x.view(1, 1, total_slots, -1)
        current_lengths = lengths.to(torch.int64)
        current_offsets = slot_offsets
        layers = list(self.conv)
        pool = None
        if self.packed_channels_last and self._packed_first_stage_triton and x.is_cuda:
            pool = _first_stage_pool_width(layers)  # the layers may have been replaced
        if pool is not None and not any(_has_hooks(layer) for layer in layers[:3]):
            conv = layers[0]
            fused = _first_stage_fused(conv, pool, x)  # the rows outside the utterances are still zero
            if fused is not None:
                x, layers = fused, layers[3:]
                # the ReLU and the pool keep the time axis
                current_lengths, current_offsets = _packed_time_axis_after(conv, current_lengths, current_offsets)
        for layer in layers:
            x = x * self._packed_stage_mask(x, current_offsets, current_lengths)
            # exactly these types and no hooks: the helpers would skip a subclass's forward and the hooks
            channels_last = self.packed_channels_last and not _has_hooks(layer)
            if channels_last and type(layer) is nn.Conv2d:
                if layer.in_channels == 1:
                    # recomputed in the backward, as the unfolded input is the largest tensor the forward would keep
                    x = torch.utils.checkpoint.checkpoint(_conv2d_one_channel, layer, x, use_reentrant=False)
                else:
                    x = _conv2d_channels_last(layer, x)
            elif channels_last and type(layer) is nn.MaxPool2d:
                x = _max_pool2d_tiled(layer, x)
            else:
                x = layer(x)
            current_lengths, current_offsets = _packed_time_axis_after(layer, current_lengths, current_offsets)
        x = x * self._packed_stage_mask(x, current_offsets, current_lengths)

        if total_out is None:
            total_out = int(current_lengths.sum().item())
            out_sequence_ids = torch.repeat_interleave(
                torch.arange(current_lengths.numel(), device=x.device), current_lengths, output_size=total_out
            )
            out_starts = torch.cumsum(current_lengths, dim=0) - current_lengths
            out_positions = torch.arange(total_out, device=x.device) - out_starts[out_sequence_ids]
            out_slots = current_offsets[out_sequence_ids] + out_positions
        else:
            out_cu_seqlens = torch.cumsum(current_lengths, dim=0)
            out_rows = torch.arange(total_out, device=x.device)
            out_sequence_ids = torch.bucketize(out_rows, out_cu_seqlens, right=True)
            valid = out_sequence_ids < current_lengths.numel()
            clamped = out_sequence_ids.clamp(max=max(current_lengths.numel() - 1, 0))
            out_positions = out_rows - (out_cu_seqlens[clamped] - current_lengths[clamped])
            out_slots = torch.where(valid, current_offsets[clamped] + out_positions, x.shape[2] - 1)
        # the padded forward flattens channels before frequency bins
        x = x.squeeze(0).permute(1, 0, 2).reshape(x.shape[2], -1).index_select(0, out_slots)
        return self.out(x), current_lengths

    @staticmethod
    def _packed_stage_mask(x: torch.Tensor, slot_offsets: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """One for the slots inside an utterance's valid frames at this stage, zero elsewhere; shape (1, 1, S, 1)."""
        positions = torch.arange(x.shape[2], device=x.device)
        sequence_ids = utterance_of_rows(positions, slot_offsets)
        valid = positions - slot_offsets[sequence_ids] < lengths[sequence_ids]
        return valid.to(x.dtype).view(1, 1, -1, 1)

    def forward(self, x, lengths):
        if self._time_strides is not None:
            out_lengths = lengths
            for stride in self._time_strides:
                out_lengths = calc_length(
                    out_lengths,
                    all_paddings=self._left_padding + self._right_padding,
                    kernel_size=self._kernel_size,
                    stride=stride,
                    ceil_mode=self._ceil_mode,
                )
        else:
            out_lengths = calc_length(
                lengths,
                all_paddings=self._left_padding + self._right_padding,
                kernel_size=self._kernel_size,
                stride=self._stride,
                ceil_mode=self._ceil_mode,
                repeat_num=self._sampling_num,
            )

        # Transpose to Channel First mode
        if not self.conv2d_subsampling:
            x = x.transpose(1, 2)

        # split inputs if chunking_factor is set
        if not self.conv2d_subsampling:
            x = self.conv(x)
            lengths = out_lengths
        elif self.subsampling_conv_chunking_factor != -1:
            if self.subsampling_conv_chunking_factor == 1:
                # if subsampling_conv_chunking_factor is 1, we split only if needed
                # avoiding a bug / feature limiting indexing of tensors to 2**31
                # see https://github.com/pytorch/pytorch/issues/80020
                # Split on '>=': at equality the tensor already holds INT_MAX elements, the
                # value that trips canUse32BitIndexMath. Guard the conv input and every conv output.
                need_to_split = self._max_conv_numel(x) >= _MAX_CONV_NUMEL_32BIT
            else:
                # if subsampling_conv_chunking_factor > 1 we always split
                need_to_split = True

            if need_to_split:
                x, lengths, success = self.conv_split_by_batch(x, lengths)
                if not success:  # if unable to split by batch, try by channel
                    if self._subsampling == 'dw_striding':
                        # TODO: implement lengths inside conv_split_by_channel
                        x = self.conv_split_by_channel(x)
                        lengths = out_lengths
                    else:
                        x, lengths = self.conv(x, lengths)  # try anyway
            else:
                x, lengths = self.conv(x, lengths)
        else:
            x, lengths = self.conv(x, lengths)

        # Flatten Channel and Frequency Axes
        if self.conv2d_subsampling:
            b, c, t, f = x.size()
            x = self.out(x.transpose(1, 2).reshape(b, t, -1))
        # Transpose to Channel Last mode
        else:
            x = x.transpose(1, 2)

        return x, lengths

    def reset_parameters(self):
        # initialize weights
        if self._subsampling == 'dw_striding':
            with torch.no_grad():
                # init conv
                scale = 1.0 / self._kernel_size
                dw_max = (self._kernel_size**2) ** -0.5
                pw_max = self._conv_channels**-0.5

                torch.nn.init.uniform_(self.conv[0].weight, -scale, scale)
                torch.nn.init.uniform_(self.conv[0].bias, -scale, scale)

                for idx in range(2, len(self.conv), 3):
                    torch.nn.init.uniform_(self.conv[idx].weight, -dw_max, dw_max)
                    torch.nn.init.uniform_(self.conv[idx].bias, -dw_max, dw_max)
                    torch.nn.init.uniform_(self.conv[idx + 1].weight, -pw_max, pw_max)
                    torch.nn.init.uniform_(self.conv[idx + 1].bias, -pw_max, pw_max)

                # init fc (80 * 64 = 5120 from https://github.com/kssteven418/Squeezeformer/blob/13c97d6cf92f2844d2cb3142b4c5bfa9ad1a8951/src/models/conformer_encoder.py#L487
                fc_scale = (self._feat_out * self._feat_in / self._sampling_num) ** -0.5
                torch.nn.init.uniform_(self.out.weight, -fc_scale, fc_scale)
                if self.out.bias is not None:
                    torch.nn.init.uniform_(self.out.bias, -fc_scale, fc_scale)

    def conv_split_by_batch(self, x, lengths):
        """Tries to split input by batch, run conv and concat results"""
        b, *_ = x.size()
        if b == 1:  # can't split if batch size is 1
            return x, lengths, False

        if self.subsampling_conv_chunking_factor > 1:
            cf = self.subsampling_conv_chunking_factor
            logging.debug(f'using manually set chunking factor: {cf}')
        else:
            # avoiding a bug / feature limiting indexing of tensors to 2**31
            # see https://github.com/pytorch/pytorch/issues/80020
            # Smallest power-of-two split with each chunk strictly below the limit (+1 forces
            # strict); size against the largest of conv input and conv outputs.
            numel = self._max_conv_numel(x)
            cf = 2 ** math.ceil(math.log(numel // _MAX_CONV_NUMEL_32BIT + 1, 2))
            logging.debug(f'using auto set chunking factor: {cf}')

        new_batch_size = b // cf
        if new_batch_size == 0:
            # If cf > b and one sample fits, use single-sample batches rather than the channel
            # fallback (which runs the full first conv up front).
            if self._max_conv_numel(x[:1]) >= _MAX_CONV_NUMEL_32BIT:
                return x, lengths, False
            new_batch_size = 1

        logging.debug(f'conv subsampling: using split batch size {new_batch_size}')

        ans = [
            self.conv(chunk, ln)
            for chunk, ln in zip(
                torch.split(x, new_batch_size, 0),
                torch.split(lengths, new_batch_size, 0),
            )
        ]
        return torch.cat([a[0] for a in ans]), torch.cat([a[1] for a in ans]), True

    def conv_split_by_channel(self, x):
        """For dw convs, tries to split input by time, run conv and concat results"""

        # Note: this method doesn't use the convolution masking implemented in MaskedConvolutionSequential
        x = x.unsqueeze(0)
        x = self.conv[0](x)  # full conv2D
        x = self.conv[1](x)  # activation

        for i in range(self._sampling_num - 1):
            _, c, t, _ = x.size()

            if self.subsampling_conv_chunking_factor > 1:
                cf = self.subsampling_conv_chunking_factor
                logging.debug(f'using manually set chunking factor: {cf}')
            else:
                # avoiding a bug / feature limiting indexing of tensors to 2**31
                # see https://github.com/pytorch/pytorch/issues/80020
                # +1 keeps each chunk strictly below the limit and avoids a fractional factor.
                cf = 2 ** math.ceil(math.log(torch.numel(x) // _MAX_CONV_NUMEL_32BIT + 1, 2))
                logging.debug(f'using auto set chunking factor: {cf}')

            new_c = int(c // cf)
            if new_c == 0:
                logging.warning(f'chunking factor {cf} is too high; splitting down to one channel.')
                new_c = 1

            new_t = int(t // cf)
            if new_t == 0:
                logging.warning(f'chunking factor {cf} is too high; splitting down to one timestep.')
                new_t = 1

            logging.debug(f'conv dw subsampling: using split C size {new_c} and split T size {new_t}')
            x = self.channel_chunked_conv(self.conv[i * 3 + 2], new_c, x)  # conv2D, depthwise

            # splitting pointwise convs by time
            x = torch.cat([self.conv[i * 3 + 3](chunk) for chunk in torch.split(x, new_t, 2)], 2)  # conv2D, pointwise
            x = self.conv[i * 3 + 4](x)  # activation
        return x

    def channel_chunked_conv(self, conv, chunk_size, x):
        """Performs channel chunked convolution"""

        ind = 0
        out_chunks = []
        for chunk in torch.split(x, chunk_size, 1):
            step = chunk.size()[1]

            if self.is_causal:
                chunk = nn.functional.pad(
                    chunk, pad=(self._kernel_size - 1, self._stride - 1, self._kernel_size - 1, self._stride - 1)
                )
                ch_out = nn.functional.conv2d(
                    chunk,
                    conv.weight[ind : ind + step, :, :, :],
                    bias=conv.bias[ind : ind + step],
                    stride=self._stride,
                    padding=0,
                    groups=step,
                )
            else:
                ch_out = nn.functional.conv2d(
                    chunk,
                    conv.weight[ind : ind + step, :, :, :],
                    bias=conv.bias[ind : ind + step],
                    stride=self._stride,
                    padding=self._left_padding,
                    groups=step,
                )
            out_chunks.append(ch_out)
            ind += step

        return torch.cat(out_chunks, 1)

    def change_subsampling_conv_chunking_factor(self, subsampling_conv_chunking_factor: int):
        if (
            subsampling_conv_chunking_factor != -1
            and subsampling_conv_chunking_factor != 1
            and subsampling_conv_chunking_factor % 2 != 0
        ):
            raise ValueError("subsampling_conv_chunking_factor should be -1, 1, or a power of 2")
        self.subsampling_conv_chunking_factor = subsampling_conv_chunking_factor


def calc_length(lengths, all_paddings, kernel_size, stride, ceil_mode, repeat_num=1):
    """Calculates the output length of a Tensor passed through a convolution or max pooling layer"""
    add_pad: float = all_paddings - kernel_size
    one: float = 1.0
    for i in range(repeat_num):
        lengths = torch.div(lengths.to(dtype=torch.float) + add_pad, stride) + one
        if ceil_mode:
            lengths = torch.ceil(lengths)
        else:
            lengths = torch.floor(lengths)
    return lengths.to(dtype=torch.int)


class SubsamplingReductionModule(nn.Module):
    """Downsamples the audio signal in time dimension."""

    CAPACITY_MODE_REFUSAL = "capacity mode runs without reduction layers (reduction_position: null)."

    def __init__(self, reduction: str, d_model: int, reduction_factor: int = 2):
        super().__init__()

        assert reduction in ['pooling', 'striding']

        self.reduction = reduction
        self.d_model = d_model

        if reduction == 'pooling':
            self.reduction_enc = nn.MaxPool1d(kernel_size=reduction_factor)
            self.padding = 0
            self.kernel_size = self.reduction_enc.kernel_size
            self.stride = self.reduction_enc.stride
        elif reduction == 'striding':
            self.reduction_enc = ConvSubsampling(
                subsampling='striding',
                subsampling_factor=reduction_factor,
                feat_in=d_model,
                feat_out=d_model,
                conv_channels=d_model,
                activation=nn.ReLU(),
                is_causal=False,
            )

    def forward(self, x, lengths):
        """Shapes:
        - x: [B, T, C]
        - lengths: [B]
        """

        if self.reduction == 'striding':
            x, lengths = self.reduction_enc(x=x, lengths=lengths)
        else:
            x = torch.transpose(x, 1, 2)  # [B, C, T]
            lengths = calc_length(
                lengths=lengths,
                all_paddings=self.padding,
                kernel_size=self.kernel_size,
                stride=self.stride,
                ceil_mode=False,
                repeat_num=1,  # a single MaxPool1d(kernel_size=reduction_factor) is applied below
            )
            x = self.reduction_enc(x)
            x = torch.transpose(x, 1, 2)  # [B, T, C]

        return x, lengths

    def forward_packed(self, packed: PackedEncoderActivations) -> PackedEncoderActivations:
        """Downsample token-flat states within every utterance, equal to ``forward`` at the valid frames.

        A window never spans two utterances, and pooling drops the incomplete window at the end of an utterance.
        A batch whose utterances all lose every frame gives an empty result with zero lengths.
        A bounded batch (capacity mode) is refused.

        Args:
            packed: states of all utterances, data of shape ``(sum(T_i), C)``;
                striding needs ``C = d_model``, pooling takes any width.

        Returns:
            The downsampled states with their lengths, data of shape ``(sum(T'_i), C)``.
        """
        if not isinstance(packed, PackedEncoderActivations):
            raise TypeError(
                f"forward_packed expects PackedEncoderActivations, got {type(packed).__name__}; "
                "padded (B, T, C) states go to forward."
            )
        if packed.bounded:
            raise NotImplementedError(self.CAPACITY_MODE_REFUSAL)
        if self.reduction == 'striding':
            return self.reduction_enc.forward_packed(packed)
        lengths = torch.div(packed.lengths, self.kernel_size, rounding_mode='floor')
        in_complete_window = (
            packed_encoder_position_ids(packed) < (lengths * self.kernel_size)[packed_sequence_ids(packed)]
        )
        data = packed.data[in_complete_window]
        if data.shape[0] > 0:
            # all windows on one time axis: every utterance keeps a multiple of the kernel size
            data = self.reduction_enc(data.t().unsqueeze(0)).squeeze(0).t()
        return PackedEncoderActivations.from_validated(
            data, lengths, lengths_to_cu_seqlens(lengths), packed.max_seqlen // self.kernel_size
        )


def apply_channel_mask(tensor, mask, fill_value: float | None = None):
    """Apply mask to tensor with channel dimension, optionally filling masked entries directly."""
    # tensor: (batch, channels, time, features)
    # mask: (batch, time, features)
    batch_size, channels, time, features = tensor.shape
    expanded_mask = mask.unsqueeze(1).expand(batch_size, channels, time, features)
    if fill_value is not None:
        return tensor.masked_fill(expanded_mask == 0, fill_value)
    return tensor * expanded_mask


def calculate_conv_output_size(
    input_size: torch.Tensor,
    kernel_size: int,
    stride: int,
    padding: tuple[int, int],
    ceil_mode: bool = False,
):
    """Calculate exact output size after convolution or pooling.

    When ceil_mode is True, this matches PyTorch pooling output sizing only without padding
    (PyTorch drops the last window when it starts in the right padding), which is the vggnet case.
    """
    if ceil_mode:
        return (input_size + padding[0] + padding[1] - kernel_size + stride - 1) // stride + 1
    return (input_size + padding[0] + padding[1] - kernel_size) // stride + 1


class MaskedConvSequential(nn.Sequential):
    # Set by ConvSubsampling; off by default, so every other subsampling type stays on PyTorch.
    fuse_triton = False
    # Set by callers whose every input frame is valid; the PyTorch path then skips its no-op masks.
    all_frames_valid = False

    def forward(self, x, lengths):
        # Convert input (batch, time, features) to conv format
        x = x.unsqueeze(1)  # (batch, 1, time, features)
        current_lengths = lengths

        # Tracing, export and torch.compile cannot capture a Triton launch, the fused kernel returns
        # no input gradient, and its weight gradients accumulate through atomics, so their summation
        # order varies between runs.
        if (
            self.fuse_triton
            and x.is_cuda
            and not x.requires_grad
            and not torch.are_deterministic_algorithms_enabled()
            and not (torch.onnx.is_in_onnx_export() or torch.compiler.is_exporting() or torch.compiler.is_compiling())
        ):
            x, current_lengths, mask = self._forward_fused(x, current_lengths)
        elif self.all_frames_valid:
            return self._forward_unmasked(x, current_lengths)
        else:
            x, current_lengths, mask = self._forward_torch(x, current_lengths)

        # Final masking
        x = apply_channel_mask(x, mask)
        return x, current_lengths.long()

    def _forward_torch(self, x, current_lengths):
        mask = self._create_mask(x, current_lengths.long())

        # Process through each layer with mask propagation
        for i, layer in enumerate(self):
            is_max_pool = isinstance(layer, nn.MaxPool2d)
            if is_max_pool:
                # Mask invalid positions with -inf so max pooling never picks padded zeros over negative activations.
                x = apply_channel_mask(x, mask, fill_value=float('-inf'))
            else:
                x = apply_channel_mask(x, mask)

            # Apply layer
            x = layer(x)

            # A stride over either axis changes the shape of x, so the mask is rebuilt.
            if hasattr(layer, 'stride') and layer.stride not in (1, (1, 1)):
                current_lengths = calculate_conv_output_size(
                    current_lengths,
                    _time_axis(layer.kernel_size),
                    _time_axis(layer.stride),
                    _layer_padding(layer),
                    ceil_mode=getattr(layer, 'ceil_mode', False),
                )
                mask = self._create_mask(x, current_lengths.long())

            if is_max_pool:
                # Overwrite pooled -inf entries directly rather than multiplying by a zero mask, which yields NaN.
                x = apply_channel_mask(x, mask, fill_value=0.0)

        return x, current_lengths, mask

    def _forward_unmasked(self, x, current_lengths):
        for layer in self:
            x = layer(x)
            if hasattr(layer, 'stride') and layer.stride not in (1, (1, 1)):
                current_lengths = calculate_conv_output_size(
                    current_lengths,
                    _time_axis(layer.kernel_size),
                    _time_axis(layer.stride),
                    _layer_padding(layer),
                    ceil_mode=getattr(layer, 'ceil_mode', False),
                )
        return x, current_lengths.long()

    @triton_required
    def _forward_fused(self, x, current_lengths):
        """The `dw_striding` stack, with conv0 and the depthwise layers as Triton kernels.

        The stack is `[conv, act] + (sampling_num - 1) x [dw, pw, act]`. One kernel covers the
        leading `conv, act, dw`; the loop over `self[3:]` runs each depthwise as a kernel, each
        pointwise as a linear, and every other layer as itself. Lengths change only at the
        depthwise layers.

        Tensors are channels-last throughout, `(batch, time, freq, channels)`, and one permute at
        the end returns the `(batch, channels, time, freq)` the caller expects.

        The kernels read zeros beyond their input lengths and write zeros beyond their output
        lengths. Only the trailing pointwise and activation touch the padded tail, which
        `apply_channel_mask` clears at the end of `forward`.
        """
        conv0, _, first_depthwise, first_pointwise, activation = self[:5]
        # conv -> ReLU -> depthwise in one kernel; the intermediate never reaches memory.
        x, current_lengths = fused_conv_relu_dw(
            x,
            conv0.weight,
            conv0.bias,
            first_depthwise.weight,
            first_depthwise.bias,
            *_layer_padding(conv0),
            current_lengths,
        )
        x = _pointwise_block(x, first_pointwise, activation)

        body = self[5:]
        for i in range(0, len(body), 3):
            depthwise, pointwise, activation = body[i : i + 3]
            # The kernel masks its own output, so it needs the post-stride lengths.
            next_lengths = calculate_conv_output_size(
                current_lengths, depthwise.kernel_size[0], depthwise.stride[0], _layer_padding(depthwise)
            )
            x = dw_conv2d(
                x,
                depthwise.weight,
                depthwise.bias,
                depthwise.stride,
                *_layer_padding(depthwise),
                current_lengths,
                next_lengths,
            )
            current_lengths = next_lengths
            x = _pointwise_block(x, pointwise, activation)

        x = x.permute(0, 3, 1, 2)
        return x, current_lengths, self._create_mask(x, current_lengths.long())

    def _create_mask(self, tensor, lengths):
        """Create mask matching tensor dimensions."""
        batch_size, channels, time, features = tensor.shape
        time_mask = torch.arange(time, device=tensor.device).expand(batch_size, time) < lengths.unsqueeze(1)
        return time_mask.unsqueeze(-1).expand(batch_size, time, features).to(tensor.dtype)


def _layer_padding(layer):
    """The (start, end) padding of a convolution.

    nn.Conv2d's `.padding` is (pad_h, pad_w), one value per axis and symmetric within it, so the
    height value is both edges. CausalConv2D keeps its two edges on private attributes.
    """
    if hasattr(layer, "_left_padding"):
        return layer._left_padding, layer._right_padding
    if isinstance(layer.padding, int):  # pooling layers keep one value for both axes
        return layer.padding, layer.padding
    return layer.padding[0], layer.padding[0]


def _has_hooks(module: nn.Module) -> bool:
    """Whether a call of the module runs a forward or backward hook, of its own or a global one."""
    # the condition of ``nn.Module.__call__`` for its path without hooks
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or torch_module._global_forward_hooks
        or torch_module._global_forward_pre_hooks
        or torch_module._global_backward_hooks
        or torch_module._global_backward_pre_hooks
    )


def _conv2d_one_channel(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """``conv(x)`` for a convolution from one input channel, as a matrix product over the unfolded input."""
    if torch.is_autocast_enabled(x.device.type) and x.dtype != torch.float64:  # autocast leaves float64 alone
        x = x.to(torch.get_autocast_dtype(x.device.type))  # the unfolded input then has half the bytes
    patches = nn.functional.unfold(x, conv.kernel_size, conv.dilation, conv.padding, conv.stride)
    out = nn.functional.linear(patches.transpose(1, 2), conv.weight.flatten(1), conv.bias)
    height, width = (
        (size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1
        for size, padding, dilation, kernel, stride in zip(
            x.shape[2:], conv.padding, conv.dilation, conv.kernel_size, conv.stride
        )
    )
    return out.view(x.shape[0], height, width, conv.out_channels).permute(0, 3, 1, 2)


def _packed_time_axis_after(
    layer: nn.Module, lengths: torch.Tensor, slot_offsets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The valid lengths and the slot offsets of the utterances after a layer of the packed convolution stack."""
    if not hasattr(layer, 'stride') or layer.stride == (1, 1):
        return lengths, slot_offsets
    lengths = calculate_conv_output_size(lengths, layer.kernel_size[0], layer.stride[0], _layer_padding(layer))
    return lengths, torch.div(slot_offsets, layer.stride[0], rounding_mode='floor')


def _first_stage_pool_width(layers: list[nn.Module]) -> int | None:
    """The pool width when the first three layers are a stage that `_first_stage_fused` computes, or None.

    The stage is a convolution from one channel with a bias and zero padding, of any stride and dilation
    and at most 63 taps, a ReLU, and a max-pool whose windows of 2 to 8 values tile the feature axis alone.
    A first stage without a pool is left to the layers: the kernel is not faster there.
    """
    if len(layers) < 3:
        return None
    conv, activation, pool = layers[:3]
    # exactly these types: a subclass may change its forward, which the kernel would skip
    if not (type(conv) is nn.Conv2d and type(activation) is nn.ReLU and type(pool) is nn.MaxPool2d):
        return None
    if (conv.in_channels, conv.groups, conv.padding_mode) != (1, 1, "zeros") or conv.bias is None:
        return None
    if isinstance(conv.padding, str):  # "same" and "valid"
        return None
    if conv.kernel_size[0] * conv.kernel_size[1] > 63:  # MAX_TAPS of the kernel
        return None
    if not isinstance(pool.kernel_size, tuple) or pool.kernel_size[0] != 1:
        return None
    if not 2 <= pool.kernel_size[1] <= 8:  # MAX_POOL of the kernel
        return None
    if (pool.stride, pool.padding, pool.dilation, pool.ceil_mode) != (pool.kernel_size, 0, 1, False):
        return None
    return pool.kernel_size[1]


@triton_required
def _first_stage_fused(conv: nn.Conv2d, pool: int, x: torch.Tensor) -> torch.Tensor | None:
    """``conv(x)``, a ReLU and a max-pool over ``pool`` features as one Triton kernel; None where it does not run."""
    dtype = x.dtype
    if torch.is_autocast_enabled(x.device.type) and dtype != torch.float64:  # autocast leaves float64 alone
        dtype = torch.get_autocast_dtype(x.device.type)
    features, weight, bias = x[0, 0].to(dtype), conv.weight[:, 0].to(dtype), conv.bias.to(dtype)
    geometry = (conv.stride, conv.padding, conv.dilation, pool)
    if not conv_relu_pool_supported(features, weight, bias, *geometry):
        return None
    out = conv_relu_pool(features, weight, bias, *geometry)
    return out.unsqueeze(0).permute(0, 3, 1, 2)  # the strides of a channels-last tensor, also for the batch axis


def _conv2d_channels_last(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """``conv(x)`` with a channels-last weight."""
    weight = conv.weight.contiguous(memory_format=torch.channels_last)
    return nn.functional.conv2d(x, weight, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups)


def _max_pool2d_tiled(pool: nn.MaxPool2d, x: torch.Tensor) -> torch.Tensor:
    """``pool(x)`` for windows that tile the input; the first of equal maxima gets the gradient, as in ``pool``."""
    # TODO(albertz): call ``pool`` again when Inductor's max-pool backward is fast on channels-last views
    if pool.kernel_size != pool.stride or pool.padding != 0 or pool.dilation != 1 or pool.ceil_mode:
        raise NotImplementedError(f"packed_channels_last needs max-pool windows that tile the input, got {pool}")
    kernel_height, kernel_width = pool.kernel_size
    height, width = x.shape[2] // kernel_height, x.shape[3] // kernel_width
    if height == 0 or width == 0:
        raise ValueError(f"The input {tuple(x.shape[2:])} is smaller than the window of {pool}")
    x = x[:, :, : height * kernel_height, : width * kernel_width]
    return _TiledWindowMaximum.apply(x.unflatten(3, (width, kernel_width)).unflatten(2, (height, kernel_height)))


class _TiledWindowMaximum(torch.autograd.Function):
    """The maximum over the window axes 3 and 5 of ``(batch, channel, height, window, width, window)``.

    The first of equal maxima of a window, in the order of ``nn.MaxPool2d``, gets the gradient,
    where the gradient of ``amax`` would share it.
    """

    @staticmethod
    def forward(windows: torch.Tensor) -> torch.Tensor:
        return windows.amax((3, 5))

    @staticmethod
    def setup_context(ctx, inputs: tuple[torch.Tensor], output: torch.Tensor) -> None:
        ctx.save_for_backward(inputs[0], output)

    @staticmethod
    def backward(ctx, d_out: torch.Tensor) -> torch.Tensor:
        windows, out = ctx.saved_tensors
        out, d_out = out[:, :, :, None, :, None], d_out[:, :, :, None, :, None]
        # a NaN is the maximum of its window and equals nothing
        is_max = (windows == out) | (torch.isnan(out) & torch.isnan(windows))
        flat = is_max.permute(0, 1, 2, 4, 3, 5).flatten(4)  # the values of a window on one axis
        # in the smallest integer: the count has the size of the unpooled input
        count = flat.cumsum(-1, dtype=torch.uint8 if flat.shape[-1] < 256 else torch.int32)
        first = (flat & (count == 1)).unflatten(4, is_max.shape[3::2]).permute(0, 1, 2, 4, 3, 5)
        return first * d_out


def _time_axis(value):
    """The time (height) entry of a per-axis layer attribute, which pooling layers may keep as one int."""
    return value[0] if isinstance(value, (tuple, list)) else value


def _is_depthwise(layer):
    """A depthwise convolution: one group per channel."""
    return isinstance(layer, nn.Conv2d) and layer.groups > 1


def _is_pointwise(layer):
    """A 1x1 convolution over all channels, which is a contraction over the channel axis alone."""
    return isinstance(layer, nn.Conv2d) and layer.groups == 1 and layer.kernel_size == (1, 1)


def _pointwise_block(x, conv, activation):
    # kernel_size=1 convs are pointwise, i.e. linear, but nn.Conv2d dispatches to much slower
    # cuBLAS kernels. flatten(1) on the weight is a free view, so checkpoints are unchanged.
    # F.linear on an N-D input returns a view of its 2D result. An in-place activation on a
    # view copies the whole tensor in backward, so x is flattened and the activation runs on
    # the 2D result itself.
    # TODO: remove the shape manipulation once https://github.com/pytorch/pytorch/pull/194077
    # is in the minimum required PyTorch version.
    b, t, f, c = x.shape
    x = nn.functional.linear(x.view(-1, c), conv.weight.flatten(1), conv.bias)
    return activation(x).view(b, t, f, -1)
