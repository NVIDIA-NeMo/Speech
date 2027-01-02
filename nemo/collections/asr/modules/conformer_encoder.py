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
import random
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

import torch
import torch.distributed
from omegaconf import DictConfig, ListConfig, open_dict
from torch import nn

from nemo.collections.asr.models.configs import CacheAwareStreamingConfig
from nemo.collections.asr.parts.mixins.streaming import StreamingEncoder
from nemo.collections.asr.parts.packed_sequence import (
    PackedEncoderActivations,
    pack_encoder_output,
    packed_slot_layout,
    zero_slack_rows,
)
from nemo.collections.asr.parts.preprocessing.features import ZERO_LEVEL_SPEC_DB_VAL
from nemo.collections.asr.parts.submodules.causal_convs import CausalConv1D
from nemo.collections.asr.parts.submodules.conformer_modules import (
    ConformerLayer,
    build_self_attention,
    packed_depthwise_conv_kernel_available,
)
from nemo.collections.asr.parts.submodules.multi_head_attention import (
    LocalAttRelPositionalEncoding,
    MultiHeadAttention,
    PositionalEncoding,
    RelPositionalEncoding,
    RelPositionMultiHeadAttention,
    RelPositionMultiHeadAttentionLongformer,
    RotaryPositionalEncoding,
)
from nemo.collections.asr.parts.submodules.packed_attention import (
    PackedAttentionContext,
    packed_attention_supports_dropout,
)
from nemo.collections.asr.parts.submodules.subsampling import (
    ConvSubsampling,
    StackingSubsampling,
    SubsamplingReductionModule,
)
from nemo.collections.asr.parts.utils import adapter_utils
from nemo.collections.asr.parts.utils.regularization_utils import compute_stochastic_depth_drop_probs
from nemo.collections.common.parts.utils import ModuleBlock, build_module
from nemo.core.classes.common import typecheck
from nemo.core.classes.exportable import Exportable
from nemo.core.classes.mixins import AccessMixin, adapter_mixins
from nemo.core.classes.module import NeuralModule
from nemo.core.neural_types import (
    AcousticEncodedRepresentation,
    BoolType,
    ChannelType,
    LengthsType,
    NeuralType,
    SpectrogramType,
)
from nemo.utils import logging

__all__ = ['ConformerEncoder', 'ConformerMultiLayerFeatureExtractor']

try:
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
except ImportError:  # a torch build without torch.distributed
    CheckpointWrapper = ()


class ConformerEncoder(NeuralModule, StreamingEncoder, Exportable, AccessMixin):
    """
    The encoder for ASR model of Conformer.
    Based on this paper:
    'Conformer: Convolution-augmented Transformer for Speech Recognition' by Anmol Gulati et al.
    https://arxiv.org/abs/2005.08100

    Args:
        feat_in (int): the size of feature channels
        n_layers (int): number of layers of ConformerBlock
        d_model (int): the hidden size of the model
        feat_out (int): the size of the output features
            Defaults to -1 (means feat_out is d_model)
        subsampling (str): the method of subsampling:
            choices = ['vggnet', 'striding', 'dw-striding', 'stacking', 'stacking_norm']
            Defaults to striding.
        subsampling_factor (int): the subsampling factor which should be power of 2
            Defaults to 4.
        subsampling_conv_chunking_factor(int): optionally, force chunk inputs (helpful for large inputs)
            Should be power of 2, 1 (auto-chunking, default), or -1 (no chunking)
        subsampling_conv_channels (int): the size of the convolutions in the subsampling module
            Defaults to -1 which would set it to d_model.
        use_triton (bool, Optional): use the fused Triton subsampling kernels, for CUDA input with
            'dw_striding' subsampling. Defaults to None, enabling them whenever Triton is
            installed. Export always uses the PyTorch path.
        packed_rel_pos_attention (str): the backend of 'rel_pos' attention over packed sequences
            (``forward_sequence_packed``) on CUDA: 'triton', the fused attention kernel with attention
            dropout wherever Triton is installed (FlexAttention otherwise), or 'flex', FlexAttention always,
            the backend before the kernel, which computes in float32 and has no attention dropout.
            Keyword-only; defaults to 'triton'. In float64 both run the dense reference attention.
            A limited attention context runs FlexAttention with either value: the kernel has no key window.
        causal_downsampling_packed (bool): whether ``forward_sequence_packed`` runs an encoder
            with ``causal_downsampling``. Keyword-only; defaults to False, which reports the causal subsampling
            as having no sequence-packed form, so that a wrapper with ``allow_padded_fallback`` keeps running
            this encoder on the padded batch.
            On the valid frames of a batch with unequal lengths, the packed and the padded forward agree
            with ``conv_norm_type`` ``batch_norm``, ``layer_norm`` and ``fused_batch_norm``,
            in training and in evaluation mode,
            and never with ``instance_norm`` and ``group_norm<N>``.
            A capacity batch (``bounded``) is refused: the causal stack gives an utterance without frames
            one output frame, so the unused slots would become utterances.
        reduction (str, Optional): the method of reduction, choices=['pooling', 'striding']. If no value
            is passed, then no reduction is performed and the models runs with the original 4x subsampling.
        reduction_position (int, Optional): the index of the layer to apply reduction. If -1, apply reduction
            at the end.
        reduction_factor (int): the reduction factor which should be either 1 or a power of 2
            Defaults to 1.
        ff_expansion_factor (int): the expansion factor in feed forward layers
            Defaults to 4.
        self_attention_model (str): the type of the attention layer and positional encoding.

            'rel_pos':
                relative positional embedding and Transformer-XL
            'rel_pos_local_attn':
                relative positional embedding and Transformer-XL with local attention using
                overlapping chunks. Attention context is determined by att_context_size parameter.
            'abs_pos':
                absolute positional embedding and Transformer
            'rope':
                rotary position embedding

            Default is rel_pos.
        pos_emb_max_len (int): the maximum length of positional embeddings
            Defaults to 5000
        rope_base (float): theta base for the rotary position embedding.
            Defaults to 10000.
        rotary_fraction (float): fraction of the per-head dim to rotate.
            Defaults to 1.0.
        n_heads (int): number of heads in multi-headed attention layers
            Defaults to 4.
        att_context_size (List[Union[List[int],int]]): specifies the context sizes on each side.
            Each context size should be a list of two integers like `[100, 100]`.
            A list of context sizes like `[[100,100]`, `[100,50]]` can also be passed. -1 means unlimited context.
            Defaults to `[-1, -1]`
        att_context_probs (List[float]): a list of probabilities of each one of the att_context_size
            when a list of them is passed. If not specified, uniform distribution is being used.
            Defaults to None
        att_chunk_context_size (List[List[int]]): specifies the context sizes for unified (offline/streaming) ASR training.
            It defines the range of Left, Middle, and Right context sizes for the attention mechanism.
            At each streaming step, the context size is sampled from the range of Left, Middle, and Right context sizes.
            Example: att_chunk_context_size=[[70],[1,2,7,13],[0,1,3,7,13]] -> sampling -> [70, 2, 3] -> attention mask generation
        att_context_style (str): 'regular', 'chunked_limited', or 'chunked_limited_with_rc'.
            Defaults to 'regular'
        xscaling (bool): enables scaling the inputs to the multi-headed attention layers by `sqrt(d_model)`.
            Defaults to True.
        untie_biases (bool): whether to not share (untie) the bias weights between layers of Transformer-XL
            Defaults to True.
        conv_kernel_size (int): the size of the convolutions in the convolutional modules
            Defaults to 31.
        conv_norm_type (str): the type of the normalization in the convolutional modules
            Defaults to 'batch_norm'.
        conv_context_size (list): it can be"causal" or a list of two integers
            while `conv_context_size[0]+conv_context_size[1]+1==conv_kernel_size`.
            `None` means `[(conv_kernel_size-1)//2`, `(conv_kernel_size-1)//2]`, and 'causal' means
            `[(conv_kernel_size-1), 0]`.
            Defaults to None.
        conv_context_style (str): 'regular' or 'dcc'
            DCC - Dynamic Chunked Convolution that is used for unified ASR training.
            Defaults to 'regular'.
        conv_dual_mode (bool): specifies if convolution should be dual mode when dual_offline mode is being used.
            When enables, the left half of the convolution kernel would get masked in streaming cases.
            Defaults to False.
        use_bias (bool): Use bias in all Linear and Conv1d layers from each ConformerLayer to improve
            activation flow and stabilize training of huge models.
            Defaults to True.
        dropout (float): the dropout rate used in all layers except the attention layers
            Defaults to 0.1.
        dropout_pre_encoder (float): the dropout rate used before the encoder
            Defaults to 0.1.
        dropout_emb (float): the dropout rate used for the positional embeddings
            Defaults to 0.1.
        dropout_att (float): the dropout rate used for the attention layer
            Defaults to 0.0.
        stochastic_depth_drop_prob (float): if non-zero, will randomly drop
            layers during training. The higher this value, the more often layers
            are dropped. Defaults to 0.0.
        stochastic_depth_mode (str): can be either "linear" or "uniform". If
            set to "uniform", all layers have the same probability of drop. If
            set to "linear", the drop probability grows linearly from 0 for the
            first layer to the desired value for the final layer. Defaults to
            "linear".
        stochastic_depth_start_layer (int): starting layer for stochastic depth.
            All layers before this will never be dropped. Note that drop
            probability will be adjusted accordingly if mode is "linear" when
            start layer is > 1. Defaults to 1.
        global_tokens (int): number of tokens to be used for global attention.
            Only relevant if self_attention_model is 'rel_pos_local_attn'.
            Defaults to 0.
        global_tokens_spacing (int): how far apart the global tokens are
            Defaults to 1.
        global_attn_separate (bool): whether the q, k, v layers used for global tokens should be separate.
            Defaults to False.
        use_pytorch_sdpa (bool): use torch sdpa instead of manual attention.
            Defaults to False.
        use_pytorch_sdpa_backends (list[str]): list of backend names to use in sdpa.
            None or empty list means all backends. e.g. ["MATH"]
            Defaults to None.
        bypass_pre_encode: if True, skip the pre-encoder module and the `audio_signal` should be pre-encoded
            embeddings. The `audio_signal` input supports two formats depending on the `bypass_pre_encode`
            boolean flag. This determines the required format of the input variable `audio_signal`.
            Defaults to `bypass_pre_encode=False`. `bypass_pre_encode=True` is used for the cases
            where frame-level, context-independent embeddings are needed to be saved or reused.
            (e.g., speaker cache in streaming speaker diarization)
        sync_max_audio_length (bool): when true, performs NCCL all_reduce to allocate the same amount of memory for
            positional encoding buffers on all GPUs. Disabling this setting may help with deadlocks in certain
            scenarios such as model parallelism, or generally when this module is not being ran on some GPUs
            as a part of the training step.
        pre_encode: configurable subsampling block
            (a class, a callable or a Hydra partial with ``_target_`` and ``_partial_: true``),
            built with `feat_in` and `feat_out=d_model` in place of the subsampling options;
            its `subsampling_factor`, if it has one, becomes the encoder's
        feed_forward: block of the feed-forward modules of every layer, see `ConformerLayer`;
            the layer supplies sizes, dropouts and the options above, the block names what deviates
        conv: block of the convolution module of every layer, see `ConformerLayer`;
            the encoder takes `conv_kernel_size` and `conv_context_size` for its streaming caches from the module
            the block builds, which exposes them as `kernel_size` and `conv_context_size`
        self_attn: block of the self-attention of every layer, see `ConformerLayer`;
            `change_attention_model` rebuilds the attention from the same block
        norm: block of every layer norm, see `ConformerLayer`

    Besides the padded ``forward``, the encoder runs sequence-packed through ``forward_sequence_packed``,
    which keeps all activations token-flat with explicit utterance boundaries; see that method for its contract.
    """

    def input_example(self, max_batch=None, max_dim=256):
        """
        Generates input examples for tracing etc.
        Returns:
            A tuple of input examples.
        """
        # A singleton example can specialize the attention reshape to batch size one during capture.
        if max_batch is None:
            max_batch = 2 if self.export_cache_support else 1
        dev = next(self.parameters()).device
        if self.export_cache_support:
            window_size = max_dim
            if self.streaming_cfg is not None:
                if isinstance(self.streaming_cfg.chunk_size, list):
                    chunk_size = self.streaming_cfg.chunk_size[1]
                else:
                    chunk_size = self.streaming_cfg.chunk_size
                if isinstance(self.streaming_cfg.pre_encode_cache_size, list):
                    pre_encode_cache_size = self.streaming_cfg.pre_encode_cache_size[1]
                else:
                    pre_encode_cache_size = self.streaming_cfg.pre_encode_cache_size
                window_size = chunk_size + pre_encode_cache_size
            input_example = torch.randn(max_batch, self._feat_in, window_size, device=dev)
            input_example_length = torch.randint(
                window_size // 4, window_size, (max_batch,), device=dev, dtype=torch.int64
            )
            cache_last_channel, cache_last_time, cache_last_channel_len = self.get_initial_cache_state(
                batch_size=max_batch, device=dev, max_dim=max_dim
            )
            all_input_example = tuple(
                [
                    input_example,
                    input_example_length,
                    cache_last_channel.transpose(0, 1),
                    cache_last_time.transpose(0, 1),
                    cache_last_channel_len,
                ]
            )
        else:
            input_example = torch.randn(max_batch, self._feat_in, max_dim, device=dev)
            input_example_length = torch.randint(max_dim // 4, max_dim, (max_batch,), device=dev, dtype=torch.int64)
            all_input_example = tuple([input_example, input_example_length])

        return all_input_example

    @property
    def input_types(self):
        """Returns definitions of module input ports."""
        return OrderedDict(
            {
                "audio_signal": NeuralType(('B', 'D', 'T'), SpectrogramType()),
                "length": NeuralType(tuple('B'), LengthsType()),
                "cache_last_channel": NeuralType(('D', 'B', 'T', 'D'), ChannelType(), optional=True),
                "cache_last_time": NeuralType(('D', 'B', 'D', 'T'), ChannelType(), optional=True),
                "cache_last_channel_len": NeuralType(tuple('B'), LengthsType(), optional=True),
                "bypass_pre_encode": NeuralType(tuple(), BoolType(), optional=True),
            }
        )

    @property
    def input_types_for_export(self):
        """Returns definitions of module input ports."""
        return OrderedDict(
            {
                "audio_signal": NeuralType(('B', 'D', 'T'), SpectrogramType()),
                "length": NeuralType(tuple('B'), LengthsType()),
                "cache_last_channel": NeuralType(('B', 'D', 'T', 'D'), ChannelType(), optional=True),
                "cache_last_time": NeuralType(('B', 'D', 'D', 'T'), ChannelType(), optional=True),
                "cache_last_channel_len": NeuralType(tuple('B'), LengthsType(), optional=True),
            }
        )

    @property
    def output_types(self):
        """Returns definitions of module output ports."""
        return OrderedDict(
            {
                "outputs": NeuralType(('B', 'D', 'T'), AcousticEncodedRepresentation()),
                "encoded_lengths": NeuralType(tuple('B'), LengthsType()),
                "cache_last_channel_next": NeuralType(('D', 'B', 'T', 'D'), ChannelType(), optional=True),
                "cache_last_time_next": NeuralType(('D', 'B', 'D', 'T'), ChannelType(), optional=True),
                "cache_last_channel_next_len": NeuralType(tuple('B'), LengthsType(), optional=True),
            }
        )

    @property
    def output_types_for_export(self):
        """Returns definitions of module output ports."""
        return OrderedDict(
            {
                "outputs": NeuralType(('B', 'D', 'T'), AcousticEncodedRepresentation()),
                "encoded_lengths": NeuralType(tuple('B'), LengthsType()),
                "cache_last_channel_next": NeuralType(('B', 'D', 'T', 'D'), ChannelType(), optional=True),
                "cache_last_time_next": NeuralType(('B', 'D', 'D', 'T'), ChannelType(), optional=True),
                "cache_last_channel_next_len": NeuralType(tuple('B'), LengthsType(), optional=True),
            }
        )

    @property
    def disabled_deployment_input_names(self):
        if not self.export_cache_support:
            return set(["cache_last_channel", "cache_last_time", "cache_last_channel_len"])
        else:
            return set()

    @property
    def disabled_deployment_output_names(self):
        if not self.export_cache_support:
            return set(["cache_last_channel_next", "cache_last_time_next", "cache_last_channel_next_len"])
        else:
            return set()

    def __init__(
        self,
        feat_in,
        n_layers,
        d_model,
        feat_out=-1,
        causal_downsampling=False,
        subsampling='striding',
        subsampling_factor=4,
        subsampling_conv_chunking_factor=1,
        subsampling_conv_channels=-1,
        reduction=None,
        reduction_position=None,
        reduction_factor=1,
        ff_expansion_factor=4,
        self_attention_model='rel_pos',
        n_heads=4,
        att_context_size=None,
        att_context_probs=None,
        att_chunk_context_size=None,
        att_context_style='regular',
        xscaling=True,
        untie_biases=True,
        pos_emb_max_len=5000,
        conv_kernel_size=31,
        conv_norm_type='batch_norm',
        conv_context_size=None,
        conv_context_style='regular',
        use_bias=True,
        dropout=0.1,
        dropout_pre_encoder=0.1,
        dropout_emb=0.1,
        dropout_att=0.0,
        stochastic_depth_drop_prob: float = 0.0,
        stochastic_depth_mode: str = "linear",
        stochastic_depth_start_layer: int = 1,
        global_tokens: int = 0,
        global_tokens_spacing: int = 1,
        global_attn_separate: bool = False,
        use_pytorch_sdpa: bool = False,
        use_pytorch_sdpa_backends=None,
        sync_max_audio_length: bool = True,
        rope_base: float = 10000.0,
        rotary_fraction: float = 1.0,
        use_triton: bool | None = None,
        pre_encode: ModuleBlock | None = None,
        feed_forward: ModuleBlock | None = None,
        conv: ModuleBlock | None = None,
        self_attn: ModuleBlock | None = None,
        norm: ModuleBlock | None = None,
        *,
        packed_rel_pos_attention: str = 'triton',
        causal_downsampling_packed: bool = False,
    ):
        super().__init__()
        d_ff = d_model * ff_expansion_factor
        self.d_model = d_model
        self.n_layers = n_layers
        self._feat_in = feat_in
        self.att_context_style = att_context_style
        self.subsampling_factor = subsampling_factor
        self.subsampling_conv_chunking_factor = subsampling_conv_chunking_factor

        self.self_attention_model = self_attention_model
        if packed_rel_pos_attention not in ('triton', 'flex'):
            raise ValueError(f"packed_rel_pos_attention must be 'triton' or 'flex', got {packed_rel_pos_attention!r}.")
        self.packed_rel_pos_attention = packed_rel_pos_attention
        if not isinstance(causal_downsampling_packed, bool):
            raise TypeError(f"causal_downsampling_packed must be a bool, got {causal_downsampling_packed!r}.")
        self.causal_downsampling_packed = causal_downsampling_packed
        self.global_tokens = global_tokens
        self.global_attn_separate = global_attn_separate
        self.global_tokens_spacing = global_tokens_spacing
        self.use_pytorch_sdpa = use_pytorch_sdpa
        if use_pytorch_sdpa_backends is None:
            use_pytorch_sdpa_backends = []
        self.use_pytorch_sdpa_backends = use_pytorch_sdpa_backends
        self.sync_max_audio_length = sync_max_audio_length

        assert conv_context_style in ["regular", "dcc"], f"Invalid conv_context_style: {conv_context_style}!"
        self.conv_context_style = conv_context_style
        self.conv_kernel_size = conv_kernel_size

        # Setting up the att_chunk_context_size
        if att_chunk_context_size is not None:
            assert (
                att_context_style == "chunked_limited_with_rc"
            ), "att_chunk_context_size is only supported for chunked_limited_with_rc attention style!"
            assert (
                len(att_chunk_context_size) == 3
            ), "att_chunk_context_size must have 3 elements: [left_context, chunk_size, right_context]"
            self.att_chunk_context_size = att_chunk_context_size
        else:
            self.att_chunk_context_size = None

        # Setting up the att_context_size
        (
            self.att_context_size_all,
            self.att_context_size,
            self.att_context_probs,
            self.conv_context_size,
        ) = self._calc_context_sizes(
            att_context_style=att_context_style,
            att_context_size=att_context_size,
            att_context_probs=att_context_probs,
            conv_context_size=conv_context_size,
            conv_kernel_size=conv_kernel_size,
        )

        if xscaling:
            self.xscale = math.sqrt(d_model)
        else:
            self.xscale = None

        # Subsampling
        if subsampling_conv_channels == -1:
            subsampling_conv_channels = d_model
        if pre_encode is not None:
            # a configured block; the encoder supplies the feature sizes
            self.pre_encode = build_module(pre_encode, feat_in=feat_in, feat_out=d_model)
            self.subsampling_factor = getattr(self.pre_encode, 'subsampling_factor', subsampling_factor)
        elif subsampling and subsampling_factor > 1:
            if subsampling in ['stacking', 'stacking_norm']:
                # stacking_norm has an extra layer norm after stacking comparing to stacking
                self.pre_encode = StackingSubsampling(
                    subsampling_factor=subsampling_factor,
                    feat_in=feat_in,
                    feat_out=d_model,
                    norm=True if subsampling == 'stacking_norm' else False,
                )
            else:
                self.pre_encode = ConvSubsampling(
                    subsampling=subsampling,
                    subsampling_factor=subsampling_factor,
                    feat_in=feat_in,
                    feat_out=d_model,
                    conv_channels=subsampling_conv_channels,
                    subsampling_conv_chunking_factor=subsampling_conv_chunking_factor,
                    activation=nn.ReLU(True),
                    is_causal=causal_downsampling,
                    use_triton=use_triton,
                )
        else:
            self.pre_encode = nn.Linear(feat_in, d_model)

        # Reduction
        if reduction and reduction_factor > 1:
            assert reduction_position >= -1 and reduction_position < n_layers
            self.reduction_subsampling = SubsamplingReductionModule(
                reduction=reduction,
                d_model=d_model,
                reduction_factor=reduction_factor,
            )
            self.reduction_position = reduction_position
        else:
            self.reduction_subsampling = None
            self.reduction_position = None

        self._feat_out = d_model

        # Biases for relative positional encoding
        if not untie_biases and self_attention_model == "rel_pos":
            d_head = d_model // n_heads
            pos_bias_u = nn.Parameter(torch.empty(n_heads, d_head))
            pos_bias_v = nn.Parameter(torch.empty(n_heads, d_head))
            nn.init.zeros_(pos_bias_u)
            nn.init.zeros_(pos_bias_v)
        else:
            pos_bias_u = None
            pos_bias_v = None

        # Positional encodings
        self.pos_emb_max_len = pos_emb_max_len
        if self_attention_model == "rel_pos":
            self.pos_enc = RelPositionalEncoding(
                d_model=d_model,
                dropout_rate=dropout_pre_encoder,
                max_len=pos_emb_max_len,
                xscale=self.xscale,
                dropout_rate_emb=dropout_emb,
            )
        elif self_attention_model == 'rel_pos_local_attn':
            if max(att_context_size) <= 0:
                raise ValueError("When using local attention, context size must be set > 0")
            self.pos_enc = LocalAttRelPositionalEncoding(
                att_context_size=att_context_size,
                d_model=d_model,
                dropout_rate=dropout,
                max_len=pos_emb_max_len,
                xscale=self.xscale,
                dropout_rate_emb=dropout_emb,
            )
        elif self_attention_model == "abs_pos":
            pos_bias_u = None
            pos_bias_v = None
            self.pos_enc = PositionalEncoding(
                d_model=d_model, dropout_rate=dropout_pre_encoder, max_len=pos_emb_max_len, xscale=self.xscale
            )
        elif self_attention_model == "rope":
            self.dropout_pre_encoder = torch.nn.Dropout(dropout_pre_encoder)
            self.pos_enc = RotaryPositionalEncoding(
                d_k=d_model // n_heads,
                rotary_fraction=rotary_fraction,
                rope_base=rope_base,
                max_len=pos_emb_max_len,
            )
        else:
            raise ValueError(f"Not valid self_attention_model: '{self_attention_model}'!")

        layer_pos_enc = self.pos_enc if self_attention_model == 'rope' else None
        self.layers = nn.ModuleList()
        for i in range(n_layers):
            layer = ConformerLayer(
                d_model=d_model,
                d_ff=d_ff,
                self_attention_model=self_attention_model,
                global_tokens=global_tokens,
                global_tokens_spacing=global_tokens_spacing,
                global_attn_separate=global_attn_separate,
                n_heads=n_heads,
                conv_kernel_size=conv_kernel_size,
                conv_norm_type=conv_norm_type,
                conv_context_size=self.conv_context_size,
                dropout=dropout,
                dropout_att=dropout_att,
                pos_bias_u=pos_bias_u,
                pos_bias_v=pos_bias_v,
                att_context_size=self.att_context_size,
                use_bias=use_bias,
                use_pytorch_sdpa=self.use_pytorch_sdpa,
                use_pytorch_sdpa_backends=self.use_pytorch_sdpa_backends,
                pos_enc=layer_pos_enc,
                feed_forward=feed_forward,
                conv=conv,
                self_attn=self_attn,
                norm=norm,
            )
            self.layers.append(layer)
        if self.layers and conv is not None:
            # the conv block decides the kernel and the context, whatever its form; the streaming caches follow
            # the module it built
            self.conv_kernel_size = self.layers[0].conv.kernel_size
            self.conv_context_size = list(self.layers[0].conv.conv_context_size)
        self._self_attn_block = self_attn

        if feat_out > 0 and feat_out != self._feat_out:
            self.out_proj = nn.Linear(self._feat_out, feat_out)
            self._feat_out = feat_out
        else:
            self.out_proj = None
            self._feat_out = d_model
        self.set_max_audio_length(self.pos_emb_max_len)
        self.use_pad_mask = True

        self.setup_streaming_params()
        self.export_cache_support = False

        self.layer_drop_probs = compute_stochastic_depth_drop_probs(
            len(self.layers), stochastic_depth_drop_prob, stochastic_depth_mode, stochastic_depth_start_layer
        )
        # will be set in self.forward() if defined in AccessMixin config
        self.interctc_capture_at_layers = None

    def dynamic_shapes_for_export(self, use_dynamo=False):
        shapes = super().dynamic_shapes_for_export(use_dynamo)
        if self.export_cache_support:
            # Attention context and convolution kernel fix the cache capacities.
            # Only the batch axis varies. The active lengths are tensor inputs.
            for name in ("cache_last_channel", "cache_last_time"):
                shapes[name] = {0: shapes[name][0]} if use_dynamo else [0]
        return shapes

    def forward_for_export(
        self, audio_signal, length, cache_last_channel=None, cache_last_time=None, cache_last_channel_len=None
    ):
        """
        Forward function for model export. Please see `forward()` for more details.
        """
        if cache_last_channel is not None:
            cache_last_channel = cache_last_channel.transpose(0, 1)
            cache_last_time = cache_last_time.transpose(0, 1)

        rets = self.forward_internal(
            audio_signal,
            length,
            cache_last_channel=cache_last_channel,
            cache_last_time=cache_last_time,
            cache_last_channel_len=cache_last_channel_len,
        )
        rets = self.streaming_post_process(rets, keep_all_outputs=False)
        if len(rets) == 2:
            return rets
        elif rets[2] is None and rets[3] is None and rets[4] is None:
            return (rets[0], rets[1])
        else:
            return (
                rets[0],
                rets[1],
                rets[2].transpose(0, 1),
                rets[3].transpose(0, 1),
                rets[4],
            )

    def streaming_post_process(self, rets, keep_all_outputs=True):
        """
        Post-process the output of the forward function for streaming.

        Args:
            rets: The output of the forward function.
            keep_all_outputs: Whether to keep all outputs.
        """
        if len(rets) == 2:
            return rets[0], rets[1], None, None, None

        (encoded, encoded_len, cache_last_channel_next, cache_last_time_next, cache_last_channel_next_len) = rets

        if cache_last_channel_next is not None and self.streaming_cfg.last_channel_cache_size >= 0:
            if self.streaming_cfg.last_channel_cache_size > 0:
                cache_last_channel_next = cache_last_channel_next[
                    :, :, -self.streaming_cfg.last_channel_cache_size :, :
                ]

        if self.streaming_cfg.valid_out_len > 0 and (not keep_all_outputs or self.att_context_style == "regular"):
            encoded = encoded[:, :, : self.streaming_cfg.valid_out_len]
            encoded_len = torch.clamp(encoded_len, max=self.streaming_cfg.valid_out_len)

        return (encoded, encoded_len, cache_last_channel_next, cache_last_time_next, cache_last_channel_next_len)

    @typecheck()
    def forward(
        self,
        audio_signal,
        length,
        cache_last_channel=None,
        cache_last_time=None,
        cache_last_channel_len=None,
        bypass_pre_encode=False,
    ):
        """
        Forward function for the ConformerEncoder accepting an audio signal and its corresponding length.
        The ``audio_signal`` input supports two formats depending on ``bypass_pre_encode``:

        - ``bypass_pre_encode=False`` (default): ``audio_signal`` must be a tensor
          containing audio features. Shape: ``(batch, feat_in, n_frames)``.
        - ``bypass_pre_encode=True``: ``audio_signal`` must be a tensor containing
          pre-encoded embeddings. Shape: ``(batch, n_frame, d_model)``.
        """
        if not bypass_pre_encode and audio_signal.shape[-2] != self._feat_in:
            raise ValueError(
                f"If bypass_pre_encode is False, audio_signal should have shape "
                f"(batch, {self._feat_in}, n_frame) but got last dimension {audio_signal.shape[-2]}."
            )
        if bypass_pre_encode and audio_signal.shape[-1] != self.d_model:
            raise ValueError(
                f"If bypass_pre_encode is True, audio_signal should have shape "
                f"(batch, n_frame, {self.d_model}) but got last dimension {audio_signal.shape[-1]}."
            )

        if bypass_pre_encode:
            self.update_max_seq_length(seq_length=audio_signal.size(1), device=audio_signal.device)
        else:
            self.update_max_seq_length(seq_length=audio_signal.size(2), device=audio_signal.device)
        return self.forward_internal(
            audio_signal,
            length,
            cache_last_channel=cache_last_channel,
            cache_last_time=cache_last_time,
            cache_last_channel_len=cache_last_channel_len,
            bypass_pre_encode=bypass_pre_encode,
        )

    def forward_internal(
        self,
        audio_signal,
        length,
        cache_last_channel=None,
        cache_last_time=None,
        cache_last_channel_len=None,
        bypass_pre_encode=False,
    ):
        """
        The ``audio_signal`` input supports two formats depending on ``bypass_pre_encode``:

        - ``bypass_pre_encode=False`` (default): ``audio_signal`` must be a tensor
          containing audio features. Shape: ``(batch, feat_in, n_frames)``.
        - ``bypass_pre_encode=True``: ``audio_signal`` must be a tensor containing
          pre-encoded embeddings. Shape: ``(batch, n_frame, d_model)``.

        ``bypass_pre_encode=True`` is used in cases where frame-level, context-independent embeddings are
        needed to be saved or reused (e.g., speaker cache in streaming speaker diarization).
        """
        if length is None:
            length = audio_signal.new_full(
                (audio_signal.size(0),), audio_signal.size(-1), dtype=torch.int64, device=audio_signal.device
            )

        cur_att_context_size = self._current_att_context_size()

        if not bypass_pre_encode:
            audio_signal = torch.transpose(audio_signal, 1, 2)

            if isinstance(self.pre_encode, nn.Linear):
                audio_signal = self.pre_encode(audio_signal)
            else:
                pre_encode = _unwrap_checkpoint(self.pre_encode)
                pad_for_streaming = (
                    self.training
                    and cache_last_channel is None
                    and self.att_context_style == "chunked_limited"
                    and isinstance(pre_encode, ConvSubsampling)
                    and pre_encode.is_causal
                    and pre_encode._subsampling in ("striding", "dw_striding", "striding_conv1d")
                )
                # Later chunks carry pre_encode_cache_size frames over from the previous chunk.
                # The first one has nothing to carry over, so pad it with silence and let the drop
                # below handle it like any other chunk. Same as pad_and_drop_preencoded=True.
                if pad_for_streaming:
                    cache_size = self.streaming_cfg.pre_encode_cache_size
                    pad_frames = cache_size[1] if isinstance(cache_size, list) else cache_size
                    if pad_frames > 0:
                        audio_signal = nn.functional.pad(
                            audio_signal, (0, 0, pad_frames, 0), value=ZERO_LEVEL_SPEC_DB_VAL
                        )
                        length = length + pad_frames

                audio_signal, length = self.pre_encode(x=audio_signal, lengths=length)
                length = length.to(torch.int64)
                # `self.streaming_cfg` is set by setup_streaming_cfg(), called in the init
                if self.streaming_cfg.drop_extra_pre_encoded > 0 and (
                    cache_last_channel is not None or pad_for_streaming
                ):
                    audio_signal = audio_signal[:, self.streaming_cfg.drop_extra_pre_encoded :, :]
                    length = (length - self.streaming_cfg.drop_extra_pre_encoded).clamp(min=0)

            if self.reduction_position is not None and cache_last_channel is not None:
                raise ValueError("Caching with reduction feature is not supported yet!")

        max_audio_length = audio_signal.size(1)
        if cache_last_channel is not None:
            cache_len = self.streaming_cfg.last_channel_cache_size
            cache_keep_size = max_audio_length - self.streaming_cfg.cache_drop_size
            max_audio_length = max_audio_length + cache_len
            padding_length = length + cache_len
            offset = torch.neg(cache_last_channel_len) + cache_len
        else:
            padding_length = length
            cache_last_channel_next = None
            cache_len = 0
            offset = None

        if self.self_attention_model == 'rope':
            if self.xscale:
                audio_signal = audio_signal * self.xscale
            audio_signal = self.dropout_pre_encoder(audio_signal)
            pos_emb = None
        else:
            audio_signal, pos_emb = self.pos_enc(x=audio_signal, cache_len=cache_len)

        # Create the self-attention and padding masks
        pad_mask, att_mask = self._create_masks(
            att_context_size=cur_att_context_size,
            padding_length=padding_length,
            max_audio_length=max_audio_length,
            offset=offset,
            device=audio_signal.device,
        )

        if cache_last_channel is not None:
            pad_mask = pad_mask[:, cache_len:]
            if att_mask is not None:
                att_mask = att_mask[:, cache_len:]
            # Convert caches from the tensor to list
            cache_last_time_next = []
            cache_last_channel_next = []

        for lth, (drop_prob, layer) in enumerate(zip(self.layer_drop_probs, self.layers)):
            original_signal = audio_signal
            if cache_last_channel is not None:
                cache_last_channel_cur = cache_last_channel[lth]
                cache_last_time_cur = cache_last_time[lth]
            else:
                cache_last_channel_cur = None
                cache_last_time_cur = None
            audio_signal = layer(
                x=audio_signal,
                att_mask=att_mask,
                pos_emb=pos_emb,
                pad_mask=pad_mask,
                cache_last_channel=cache_last_channel_cur,
                cache_last_time=cache_last_time_cur,
            )

            if cache_last_channel_cur is not None:
                (audio_signal, cache_last_channel_cur, cache_last_time_cur) = audio_signal
                cache_last_channel_next.append(cache_last_channel_cur)
                cache_last_time_next.append(cache_last_time_cur)

            # applying stochastic depth logic from https://arxiv.org/abs/2102.03216
            if self.training and drop_prob > 0.0:
                should_drop = torch.rand(1) < drop_prob
                # adjusting to match expectation
                if should_drop:
                    # that's not efficient, but it's hard to implement distributed
                    # version of dropping layers without deadlock or random seed meddling
                    # so multiplying the signal by 0 to ensure all weights get gradients
                    audio_signal = audio_signal * 0.0 + original_signal
                else:
                    # not doing this operation if drop prob is 0 as it's identity in that case
                    audio_signal = (audio_signal - original_signal) / (1.0 - drop_prob) + original_signal

            if self.reduction_position == lth:
                audio_signal, length = self.reduction_subsampling(x=audio_signal, lengths=length)
                max_audio_length = audio_signal.size(1)
                # Don't update the audio_signal here because then it will again scale the audio_signal
                # and cause an increase in the WER
                if self.self_attention_model != 'rope':
                    _, pos_emb = self.pos_enc(x=audio_signal, cache_len=cache_len)
                pad_mask, att_mask = self._create_masks(
                    att_context_size=cur_att_context_size,
                    padding_length=length,
                    max_audio_length=max_audio_length,
                    offset=offset,
                    device=audio_signal.device,
                )
            # saving tensors if required for interctc loss
            if self.is_access_enabled(getattr(self, "model_guid", None)):
                if self.interctc_capture_at_layers is None:
                    self.interctc_capture_at_layers = self.access_cfg.get('interctc', {}).get('capture_layers', [])
                if lth in self.interctc_capture_at_layers:
                    lth_audio_signal = audio_signal
                    if self.out_proj is not None:
                        lth_audio_signal = self.out_proj(audio_signal)
                    # shape is the same as the shape of audio_signal output, i.e. [B, D, T]
                    self.register_accessible_tensor(
                        name=f'interctc/layer_output_{lth}', tensor=torch.transpose(lth_audio_signal, 1, 2)
                    )
                    self.register_accessible_tensor(name=f'interctc/layer_length_{lth}', tensor=length)

        if self.out_proj is not None:
            audio_signal = self.out_proj(audio_signal)

        # Reduction
        if self.reduction_position == -1:
            audio_signal, length = self.reduction_subsampling(x=audio_signal, lengths=length)

        audio_signal = torch.transpose(audio_signal, 1, 2)
        length = length.to(dtype=torch.int64)

        if cache_last_channel is not None:
            cache_last_channel_next = torch.stack(cache_last_channel_next, dim=0)
            cache_last_time_next = torch.stack(cache_last_time_next, dim=0)
            return (
                audio_signal,
                length,
                cache_last_channel_next,
                cache_last_time_next,
                torch.clamp(cache_last_channel_len + cache_keep_size, max=cache_len),
            )
        else:
            return audio_signal, length

    def forward_sequence_packed(
        self,
        audio_signal: torch.Tensor | PackedEncoderActivations,
        length: torch.Tensor | None = None,
        bypass_pre_encode: bool = False,
    ) -> PackedEncoderActivations:
        """Encode a batch with every activation token-flat, keeping the utterance boundaries explicit.

        The subsampling runs over gapped per-utterance slots, the depthwise convolutions over the token-flat rows
        through a Triton kernel on CUDA (over gapped slots elsewhere), and the self-attention over all tokens
        with the utterance boundaries, so no padded frame is computed.
        At the valid frames the result equals ``forward`` up to floating-point summation order,
        with one documented difference in the normalization of the convolution modules:
        instance and group normalization take the statistics of every utterance from its own frames, in both modes,
        while the padded forward of a batch counts the padded frames of the shorter utterances into theirs
        (see ``ConformerConvolution.forward_packed``).
        Dropout draws its masks per token, so same-seed elementwise equality with the padded forward is not promised.
        A ``dw_striding`` frontend runs its stack layer by layer here, while the padded forward may run the fused
        Triton kernel (``use_triton``), so with the fusion on the two forms differ by that kernel's precision:
        2e-2 at most and 2e-4 on average on the released 110M FastConformer over a five-second and a one-second
        recording, the fused padded forward's own deviation from the plain one, against 2e-5 at most without
        the fusion (see the smoke test).

        A limited attention context (``att_context_size`` with any ``att_context_style``, drawn per forward
        in training mode as in ``forward``, which a bounded batch refuses like stochastic depth,
        and ``rel_pos_local_attn`` without global tokens)
        narrows the keys of every frame inside its utterance; on CUDA it runs through FlexAttention,
        whose block mask skips the keys outside the context.

        Configurations without a sequence-packed form (streaming caches, ``rel_pos_local_attn`` with global tokens
        or different context sizes on the two sides, context sizes that ``att_context_style`` does not define,
        VGGNet subsampling, causal subsampling without ``causal_downsampling_packed``,
        the ``save_encoder_tensors`` capture,
        and in training mode attention dropout where FlexAttention would have to apply it)
        are named by ``sequence_packed_unsupported_reason`` and refused here with ``NotImplementedError``;
        the parallel expert encoder and the independent dual encoder consult ``supports_sequence_packed_output``
        at dispatch time and refuse them with the same reason unless their ``allow_padded_fallback`` is set,
        which runs the padded path with a warning; the plain perception module reports the reason.
        Of the adapters, only those are refused that ``ConformerLayer.sequence_packed_adapters_unsupported_reason``
        names: enabled linear and Conformer attention adapters run on the token-flat states.

        A reduction layer (``reduction_position``) pools or strides within every utterance,
        see ``SubsamplingReductionModule.forward_packed``,
        and the layers after it run on the reduced utterances with their own boundaries and positions.
        A bounded batch (capacity mode) is refused for such an encoder.

        InterCTC captures are registered token-flat:
        ``interctc/layer_output_X`` is a ``PackedEncoderActivations`` with data ``(sum(T'_i), feat_out)``
        where the padded forward registers ``(B, feat_out, T')``.

        Args:
            audio_signal: packed features (``PackedEncoderActivations`` with data ``(sum(T_i), feat_in)``),
                a padded feature batch ``(B, feat_in, T)``,
                or with ``bypass_pre_encode`` packed or padded ``(B, T, d_model)`` pre-encoded states.
            length: valid frames of every padded utterance; for packed input it must equal the packed lengths.
            bypass_pre_encode: whether ``audio_signal`` already holds encoder-width states.

        Returns:
            The encoder output as ``PackedEncoderActivations`` with data ``(sum(T'_i), feat_out)``;
            the padded ``forward`` output is ``unpack_encoder_output(...).transpose(1, 2)``.
        """
        self._check_sequence_packed_support()
        cur_att_context_size = self._current_att_context_size()
        packed = self._packed_input(audio_signal, length, bypass_pre_encode)
        linear_pre_encode = isinstance(_unwrap_checkpoint(self.pre_encode), nn.Linear)
        if packed.bounded and self.reduction_subsampling is not None:
            raise NotImplementedError(self.reduction_subsampling.CAPACITY_MODE_REFUSAL)
        if packed.bounded and self.training:
            # host draws: a captured step would repeat the draw of its capture
            if any(p > 0.0 for p in self.layer_drop_probs):
                raise NotImplementedError(
                    "capacity mode trains without stochastic depth (stochastic_depth_drop_prob: 0): "
                    "the layers to drop are drawn on the host."
                )
            if len(self.att_context_size_all) > 1:
                raise NotImplementedError(
                    "capacity mode trains with one att_context_size, "
                    f"got {self.att_context_size_all}: the context of a step is drawn on the host."
                )
        if packed.bounded and (bypass_pre_encode or linear_pre_encode):
            # the row-wise layers compute on the rows after the valid tokens (the subsampling zeroes its own input)
            packed = packed.with_data(zero_slack_rows(packed.data, packed.cu_seqlens))

        if not bypass_pre_encode:
            if linear_pre_encode:
                # the input's padding metadata describes features, not the projected states
                packed = PackedEncoderActivations.from_validated(
                    self.pre_encode(packed.data),
                    packed.lengths,
                    packed.cu_seqlens,
                    packed.max_seqlen,
                    bounded=packed.bounded,
                )
            else:
                packed = _forward_packed_module(self.pre_encode, packed)

        key_window = self._packed_key_window(cur_att_context_size, packed.max_seqlen)
        attention_context = PackedAttentionContext(
            packed, key_window=key_window, rel_pos_kernel=self.packed_rel_pos_attention == 'triton'
        )
        # the relative-position table covers the length the attention backend reads:
        # the longest utterance for the Triton kernel, the rounded kernel shape for FlexAttention
        if packed.bounded:
            # capacity mode: the bound is a host constant, no collective and no device read
            if attention_context.rel_pos_max_seqlen > self.max_audio_length:
                self.set_max_audio_length(attention_context.rel_pos_max_seqlen)
        else:
            self.update_max_seq_length(seq_length=attention_context.rel_pos_max_seqlen, device=packed.data.device)
        x = packed.data
        if self.self_attention_model == 'rope':
            if self.xscale:
                x = x * self.xscale
            x = self.dropout_pre_encoder(x)
            pos_emb = None
        elif self.self_attention_model == 'abs_pos':
            if self.pos_enc.xscale:
                x = x * self.pos_enc.xscale
            token_pos_emb = self.pos_enc.pe[0].index_select(0, attention_context.position_ids)
            if self.pos_enc.dropout_emb:
                token_pos_emb = self.pos_enc.dropout_emb(token_pos_emb)
            x = self.pos_enc.dropout(x + token_pos_emb)
            pos_emb = None
        else:
            if self.pos_enc.xscale:
                x = x * self.pos_enc.xscale
            x = self.pos_enc.dropout(x)
            pos_emb = self._packed_rel_pos_emb(attention_context, key_window)

        # the depthwise convolutions take the boundaries from the context where their Triton kernel runs;
        # elsewhere, or for a block without the context argument, they run over one gapped layout
        conv_layout = None
        if not (
            packed_depthwise_conv_kernel_available(x) and all(layer.conv_takes_packed_context for layer in self.layers)
        ):
            conv_gap = max(layer.conv.kernel_size for layer in self.layers) - 1
            conv_layout = packed_slot_layout(packed, gap=conv_gap)

        for lth, (drop_prob, layer) in enumerate(zip(self.layer_drop_probs, self.layers)):
            original_signal = x
            x = _forward_packed_module(
                layer, x, attention_context=attention_context, conv_layout=conv_layout, pos_emb=pos_emb
            )
            # stochastic depth as in forward_internal
            if self.training and drop_prob > 0.0:
                should_drop = torch.rand(1) < drop_prob
                if should_drop:
                    x = x * 0.0 + original_signal
                else:
                    x = (x - original_signal) / (1.0 - drop_prob) + original_signal
            if self.reduction_position == lth:
                packed = self.reduction_subsampling.forward_packed(
                    PackedEncoderActivations.from_validated(
                        x, packed.lengths, packed.cu_seqlens, packed.max_seqlen, bounded=packed.bounded
                    )
                )
                x = packed.data
                # the following layers see the reduced utterances, the context size counts reduced frames
                key_window = self._packed_key_window(cur_att_context_size, packed.max_seqlen)
                attention_context = PackedAttentionContext(
                    packed, key_window=key_window, rel_pos_kernel=self.packed_rel_pos_attention == 'triton'
                )
                if conv_layout is not None:
                    conv_layout = packed_slot_layout(packed, gap=conv_gap)
                if pos_emb is not None:
                    pos_emb = self._packed_rel_pos_emb(attention_context, key_window)
            if self.is_access_enabled(getattr(self, "model_guid", None)):
                if self.interctc_capture_at_layers is None:
                    self.interctc_capture_at_layers = self.access_cfg.get('interctc', {}).get('capture_layers', [])
                if lth in self.interctc_capture_at_layers:
                    # the capture stays token-flat, see InterCTCMixin for its consumer
                    lth_x = x if self.out_proj is None else self.out_proj(x)
                    self.register_accessible_tensor(
                        name=f'interctc/layer_output_{lth}',
                        tensor=PackedEncoderActivations.from_validated(
                            lth_x, packed.lengths, packed.cu_seqlens, packed.max_seqlen, bounded=packed.bounded
                        ),
                    )
                    self.register_accessible_tensor(name=f'interctc/layer_length_{lth}', tensor=packed.lengths)

        if self.out_proj is not None:
            x = self.out_proj(x)
        # encoder outputs pad with zeros, whatever padding metadata the input carried
        packed = PackedEncoderActivations.from_validated(
            x, packed.lengths, packed.cu_seqlens, packed.max_seqlen, bounded=packed.bounded
        )
        if self.reduction_position == -1:
            packed = self.reduction_subsampling.forward_packed(packed)
        return packed

    @property
    def supports_sequence_packed_output(self) -> bool:
        """Whether ``forward_sequence_packed`` runs this encoder as configured and in its current mode.

        The parallel expert encoder and the independent dual encoder read it before they dispatch.
        When it is False (see ``sequence_packed_unsupported_reason``) they raise with the reason,
        or run the encoder on the padded batch with a warning when their ``allow_padded_fallback`` is set;
        the answer depends on the mode and, under autocast, on the autocast dtype, so it is read per forward.
        """
        return self.sequence_packed_unsupported_reason() is None

    def sequence_packed_unsupported_reason(self) -> str | None:
        """Why ``forward_sequence_packed`` cannot run this encoder as configured, or None when it can.

        Without a sequence-packed form: ``rel_pos_local_attn`` with global tokens or with different context sizes
        on the two sides, attention context sizes that ``att_context_style`` does not define
        (see ``_att_context_unsupported_reason``),
        what ``ConformerLayer.sequence_packed_adapters_unsupported_reason`` names of the enabled adapters
        (linear and Conformer attention adapters run on the token-flat states, disabled adapters do not run),
        the ``save_encoder_tensors`` capture (its consumers expect padded tensors),
        frontends other than a linear layer or a ``ConvSubsampling`` that names no reason of its own,
        and whatever the convolution module of a layer names (both by ``sequence_packed_unsupported_reason``).
        Causal subsampling unless ``causal_downsampling_packed`` is set: the option is off by default,
        so that an encoder which a wrapper ran on the padded batch (``allow_padded_fallback``) stays there.
        With it, training with ``att_context_style: chunked_limited`` and causal subsampling: the padded forward
        then pads every utterance with silence before the subsampling and drops the frames of that padding.
        Attention dropout in training mode on CUDA: FlexAttention has no dropout, so ``rel_pos`` attention
        keeps its dropout only through its Triton kernel
        (``packed_rel_pos_attention: triton``, Triton installed, float32, bfloat16 or float16)
        or in float64, which runs the dense reference attention on every backend;
        ``abs_pos`` and ``rope`` attention over the whole utterance keep it in every dtype
        (variable-length FlashAttention or memory-efficient attention);
        a limited attention context runs through FlexAttention in every dtype but float64
        and needs ``dropout_att: 0`` there;
        see ``packed_attention_supports_dropout``. Off CUDA the dense reference attention applies the dropout.
        The rule reads every attention module that is in training mode, by its own mode, class and head width:
        the self-attention of every layer and the enabled attention adapters with their ``dropout_rate``.
        """
        layers = [_unwrap_checkpoint(layer) for layer in self.layers]
        if self.self_attention_model == 'rel_pos_local_attn':
            self_attn = layers[0].self_attn
            if not isinstance(self_attn, RelPositionMultiHeadAttentionLongformer):
                return f"{type(self_attn).__name__} as rel_pos_local_attn has no sequence-packed form."
            reason = self_attn.sequence_packed_unsupported_reason()
            if reason is not None:
                return reason
            limited_context = True
        else:
            # in training mode any of the sizes may be drawn
            sampled = self.training and len(self.att_context_size_all) > 1
            att_context_sizes = self.att_context_size_all if sampled else [self.att_context_size]
            for att_context_size in att_context_sizes:
                reason = self._att_context_unsupported_reason(att_context_size)
                if reason is not None:
                    return reason
            limited_context = not all(self._att_context_is_full(size) for size in att_context_sizes)
        if self.is_access_enabled(getattr(self, "model_guid", None)) and self.access_cfg.get(
            'save_encoder_tensors', False
        ):
            return (
                "The save_encoder_tensors capture has no sequence-packed form: "
                "its consumers, the self-supervised decoders and losses, expect padded (B, T, D) layer outputs."
            )
        pre_encode = _unwrap_checkpoint(self.pre_encode)
        if isinstance(pre_encode, ConvSubsampling):
            reason = pre_encode.sequence_packed_unsupported_reason()
            if reason is not None:
                return reason
            if pre_encode.is_causal and not self.causal_downsampling_packed:
                return (
                    "Causal subsampling runs sequence-packed only with causal_downsampling_packed=True, "
                    "the encoder option that is off by default."
                )
            # the condition of forward_internal, which then pads every utterance with silence before the
            # subsampling and drops the frames of that padding after it; the packed forward does neither
            if (
                self.training
                and self.att_context_style == "chunked_limited"
                and pre_encode.is_causal
                and pre_encode._subsampling in ("striding", "dw_striding", "striding_conv1d")
            ):
                return (
                    "Training with att_context_style: chunked_limited and causal subsampling pads the first chunk "
                    "with silence and drops the extra pre-encoded frames, which has no sequence-packed form."
                )
        elif not isinstance(pre_encode, nn.Linear):
            return f"{type(pre_encode).__name__} has no sequence-packed form."
        # the self-attention of every layer and its enabled attention adapters, which run the same packed attention
        attention_modules = []
        for layer in layers:
            reason = layer.conv.sequence_packed_unsupported_reason()
            if reason is not None:
                return reason
            reason = layer.sequence_packed_adapters_unsupported_reason()
            if reason is not None:
                return reason
            attention_modules.append(layer.self_attn)
            adapters = [layer.adapter_layer[name] for name in layer.get_enabled_adapters()]
            attention_modules.extend(adapter for adapter in adapters if isinstance(adapter, MultiHeadAttention))
        # every module applies its dropout by its own mode: a frozen encoder can hold adapters in training mode
        dropout_modules = [module for module in attention_modules if module.training and module.dropout_rate > 0]
        parameter = next(self.parameters(), None)
        if parameter is not None and parameter.device.type == 'cuda' and dropout_modules:
            # off CUDA the dense per-utterance reference path applies the dropout, with or without a position term
            autocast = torch.is_autocast_enabled('cuda')
            dtype = torch.get_autocast_dtype('cuda') if autocast else parameter.dtype
            rel_pos_modules = [m for m in dropout_modules if isinstance(m, RelPositionMultiHeadAttention)]
            # the same rule as the dispatch of packed_attention: FlexAttention for every limited context,
            # else for rel_pos the kernel where it is selected and runs, the dense reference in float64
            if limited_context:
                head_dim = dropout_modules[0].d_k
                if not packed_attention_supports_dropout(parameter.device, dtype, head_dim, limited_context=True):
                    return (
                        "A limited attention context over packed sequences runs through FlexAttention, "
                        "which has no dropout on the attention weights "
                        "(float64 runs the dense reference attention, which has it): "
                        "set dropout_att: 0 on the encoder (and dropout_rate: 0 on its attention adapters)."
                    )
            elif rel_pos_modules and not packed_attention_supports_dropout(
                parameter.device,
                dtype,
                rel_pos_modules[0].d_k,
                rel_pos=True,
                rel_pos_kernel=self.packed_rel_pos_attention == 'triton',
            ):
                return (
                    "rel_pos attention over packed sequences keeps its dropout through its Triton kernel "
                    "(packed_rel_pos_attention: triton; Triton installed; float32, bfloat16 or float16) "
                    "or in float64 (the dense reference attention), "
                    "and FlexAttention, the path otherwise, has no dropout on the attention weights: "
                    "set dropout_att: 0 on the encoder (and dropout_rate: 0 on its attention adapters) "
                    "or select the kernel."
                )
        return None

    def _check_sequence_packed_support(self) -> None:
        """Refuse ``forward_sequence_packed`` with the reason when the configuration has no packed form."""
        reason = self.sequence_packed_unsupported_reason()
        if reason is not None:
            raise NotImplementedError(reason)

    def _packed_input(
        self,
        audio_signal: torch.Tensor | PackedEncoderActivations,
        length: torch.Tensor | None,
        bypass_pre_encode: bool,
    ) -> PackedEncoderActivations:
        """The input of ``forward_sequence_packed`` as packed activations of the expected width."""
        if isinstance(audio_signal, PackedEncoderActivations):
            if (
                length is not None
                and length is not audio_signal.lengths
                and not torch.equal(length.to(audio_signal.lengths), audio_signal.lengths)
            ):
                raise ValueError("length must match audio_signal.lengths for packed input.")
            packed = audio_signal
        else:
            states = audio_signal if bypass_pre_encode else audio_signal.transpose(1, 2)
            if length is None:
                length = states.new_full((states.size(0),), states.size(1), dtype=torch.int64)
            packed = pack_encoder_output(states, length)
        expected_width = self.d_model if bypass_pre_encode else self._feat_in
        if packed.data.shape[-1] != expected_width:
            raise ValueError(
                f"Packed audio_signal must have feature width {expected_width}, got {packed.data.shape[-1]}."
            )
        return packed

    def _packed_rel_pos_emb(
        self,
        attention_context: PackedAttentionContext,
        key_window: tuple[torch.Tensor | None, torch.Tensor | None] | None,
    ) -> torch.Tensor:
        """The relative positions the packed attention reads for ``attention_context``, with their dropout."""
        if self.self_attention_model == 'rel_pos_local_attn':
            # the relative positions of the window, as LocalAttRelPositionalEncoding.forward
            pos_emb = self.pos_enc.pe[:, : self.pos_enc.left_context + self.pos_enc.right_context + 1]
        else:
            # the relative positions L - 1 down to -(L - 1) for the table length L,
            # as RelPositionalEncoding.forward
            center_pos = self.pos_enc.pe.size(1) // 2 + 1
            table_len = attention_context.rel_pos_max_seqlen
            if attention_context.key_window_is_bounded and attention_context.max_seqlen > 0:
                # no key is further from its query than the window reaches, so a shorter table serves it
                positions = torch.arange(attention_context.max_seqlen)
                reach = max((positions - key_window[0]).max(), (key_window[1] - positions).max())
                table_len = min(table_len, int(reach) + 1)
            pos_emb = self.pos_enc.pe[:, center_pos - table_len : center_pos + table_len - 1]
        if self.pos_enc.dropout_emb:
            pos_emb = self.pos_enc.dropout_emb(pos_emb)
        return pos_emb

    def _current_att_context_size(self) -> list[int]:
        # select a random att_context_size with the distribution specified by att_context_probs during training
        # for non-validation cases like test, validation or inference, it uses the first mode in self.att_context_size
        if self.training and len(self.att_context_size_all) > 1:
            return random.choices(self.att_context_size_all, weights=self.att_context_probs)[0]
        return self.att_context_size

    def _packed_key_window(
        self, att_context_size: list[int], max_seqlen: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None] | None:
        """The attention context as the first and the last key position of every query position of an utterance.

        What ``_create_masks`` masks in the padded forward, in the form of ``PackedAttentionContext(key_window=...)``:
        None for the full context, and None in place of a bound for a side without a limit.
        The bounds are host tensors: they are metadata of ``max_seqlen`` entries, and the forward reads their reach.
        """
        positions = torch.arange(max_seqlen)
        if self.self_attention_model == 'rel_pos_local_attn':
            # the window of the layers' local attention, whatever the style and the drawn size:
            # the attention block decides it (a block may bind another context than the encoder's),
            # and the support check admits the same context on both sides only
            left, right = _unwrap_checkpoint(self.layers[0]).self_attn.att_context_size
            return positions - left, positions + right
        if self._att_context_is_full(att_context_size):
            return None
        style = self.att_context_style
        if style == 'regular':
            left, right = att_context_size
            return positions - left if left >= 0 else None, positions + right if right >= 0 else None
        if style == 'chunked_limited':
            left, right = att_context_size
            if right == -1:
                return positions - left, None
            # the chunk of the query and whole chunks to its left, 10000 of them without a limit, as _create_masks
            chunk_size = right + 1
            left_chunks = left // chunk_size if left >= 0 else 10000
            chunk_start = positions // chunk_size * chunk_size
            return chunk_start - left_chunks * chunk_size, chunk_start + right
        # chunked_limited_with_rc: the chunk of the query with the frames to its left and to its right
        left, chunk_size, right = att_context_size
        chunk_start = positions // chunk_size * chunk_size
        return chunk_start - left, chunk_start + chunk_size - 1 + right

    def _att_context_is_full(self, att_context_size: list[int]) -> bool:
        """Whether ``att_context_size`` leaves the attention unrestricted under the style, as ``_create_masks``."""
        if self.att_context_style == 'chunked_limited':
            return att_context_size[1] == -1 and att_context_size[0] < 0
        if self.att_context_style == 'chunked_limited_with_rc':
            return sum(att_context_size) == -3
        return att_context_size[0] < 0 and att_context_size[1] < 0

    def _att_context_unsupported_reason(self, att_context_size: list[int]) -> str | None:
        """Why ``att_context_size`` has no sequence-packed form under ``att_context_style``, or None when it has.

        The sizes for which the masks of ``_create_masks`` are no context window around the frame.
        """
        style = self.att_context_style
        if style == 'regular':
            return None
        if style == 'chunked_limited':
            if att_context_size[1] < -1:
                return (
                    f"att_context_size={list(att_context_size)} has no sequence-packed form with chunked_limited: "
                    "the right context is a chunk size minus one, or -1 for no limit."
                )
            return None
        if style == 'chunked_limited_with_rc':
            if self._att_context_is_full(att_context_size):
                return None
            if len(att_context_size) != 3 or att_context_size[1] < 1 or min(att_context_size) < 0:
                return (
                    f"att_context_size={list(att_context_size)} has no sequence-packed form with "
                    "chunked_limited_with_rc: it takes [left_context, chunk_size, right_context] "
                    "with a chunk size of at least 1 and no negative context, or -1 for all three."
                )
            return None
        return f"att_context_style={style!r} has no sequence-packed form."

    def update_max_seq_length(self, seq_length: int, device):
        """
        Updates the maximum sequence length for the model.

        Args:
            seq_length (int): New maximum sequence length.
            device (torch.device): Device to use for computations.
        """
        # Find global max audio length across all nodes
        if self.sync_max_audio_length and torch.distributed.is_initialized():
            global_max_len = torch.tensor([seq_length], dtype=torch.float32, device=device)

            # Update across all ranks in the distributed system
            torch.distributed.all_reduce(global_max_len, op=torch.distributed.ReduceOp.MAX)

            seq_length = global_max_len.int().item()

        if seq_length > self.max_audio_length:
            self.set_max_audio_length(seq_length)

    def set_max_audio_length(self, max_audio_length):
        """
        Sets maximum input length.
        Pre-calculates internal seq_range mask.

        Args:
            max_audio_length (int): New maximum sequence length.
        """
        self.max_audio_length = max_audio_length
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        self.pos_enc.extend_pe(max_audio_length, device, dtype)

    def _create_masks(self, att_context_size, padding_length, max_audio_length, offset, device):
        if self.self_attention_model != "rel_pos_local_attn":
            att_mask = torch.ones(1, max_audio_length, max_audio_length, dtype=torch.bool, device=device)

            if self.att_context_style == "regular":
                if att_context_size[0] >= 0:
                    att_mask = att_mask.triu(diagonal=-att_context_size[0])
                if att_context_size[1] >= 0:
                    att_mask = att_mask.tril(diagonal=att_context_size[1])
            elif self.att_context_style == "chunked_limited":
                # When right context is unlimited, just the left side of the masking need to get updated
                if att_context_size[1] == -1:
                    if att_context_size[0] >= 0:
                        att_mask = att_mask.triu(diagonal=-att_context_size[0])
                else:
                    chunk_size = att_context_size[1] + 1
                    # left_chunks_num specifies the number of chunks to be visible by each chunk on the left side
                    if att_context_size[0] >= 0:
                        left_chunks_num = att_context_size[0] // chunk_size
                    else:
                        left_chunks_num = 10000

                    chunk_idx = torch.arange(0, max_audio_length, dtype=torch.int, device=att_mask.device)
                    chunk_idx = torch.div(chunk_idx, chunk_size, rounding_mode="trunc")
                    diff_chunks = chunk_idx.unsqueeze(1) - chunk_idx.unsqueeze(0)
                    chunked_limited_mask = torch.logical_and(
                        torch.le(diff_chunks, left_chunks_num), torch.ge(diff_chunks, 0)
                    )
                    att_mask = torch.logical_and(att_mask, chunked_limited_mask.unsqueeze(0))
            elif self.att_context_style == "chunked_limited_with_rc" and sum(att_context_size) != -3:
                assert (
                    len(att_context_size) == 3
                ), "att_context_size must have 3 elements: [left_context, chunk_size, right_context]"

                left_context_frames = att_context_size[0]
                chunk_size_frames = att_context_size[1]
                right_context_frames = att_context_size[2]
                assert chunk_size_frames >= 1, "chunk_size_frames must be greater than 0!"
                # Calculate chunk index for each frame (which processing group it belongs to)
                frame_idx = torch.arange(0, max_audio_length, dtype=torch.int, device=att_mask.device)
                chunk_idx = torch.div(frame_idx, chunk_size_frames, rounding_mode="trunc")

                window_start = chunk_idx * chunk_size_frames - left_context_frames
                window_start = torch.maximum(window_start, torch.zeros_like(window_start))
                window_end = chunk_idx * chunk_size_frames + chunk_size_frames - 1 + right_context_frames

                window_end = torch.minimum(window_end, torch.full_like(window_end, max_audio_length - 1))
                # Create the mask: frame i can see frame j if window_start[i] <= j <= window_end[i]
                j_indices = frame_idx.unsqueeze(0)  # [1, T]
                window_start_expanded = window_start.unsqueeze(1)  # [T, 1]
                window_end_expanded = window_end.unsqueeze(1)  # [T, 1]

                chunked_limited_mask = torch.logical_and(
                    j_indices >= window_start_expanded, j_indices <= window_end_expanded
                )
                att_mask = torch.logical_and(att_mask, chunked_limited_mask.unsqueeze(0))
        else:
            att_mask = None

        # pad_mask is the masking to be used to ignore paddings
        pad_mask = torch.arange(0, max_audio_length, device=device).expand(
            padding_length.size(0), -1
        ) < padding_length.unsqueeze(-1)

        if offset is not None:
            pad_mask_off = torch.arange(0, max_audio_length, device=device).expand(
                padding_length.size(0), -1
            ) >= offset.unsqueeze(-1)
            pad_mask = pad_mask_off.logical_and(pad_mask)

        if att_mask is not None:
            # pad_mask_for_att_mask is the mask which helps to ignore paddings
            pad_mask_for_att_mask = pad_mask.unsqueeze(1).repeat([1, max_audio_length, 1])
            pad_mask_for_att_mask = torch.logical_and(pad_mask_for_att_mask, pad_mask_for_att_mask.transpose(1, 2))
            # att_mask is the masking to be used by the MHA layers to ignore the tokens not supposed to be visible
            att_mask = att_mask[:, :max_audio_length, :max_audio_length]
            # paddings should also get ignored, so pad_mask_for_att_mask is used to ignore their corresponding scores
            att_mask = torch.logical_and(pad_mask_for_att_mask, att_mask.to(pad_mask_for_att_mask.device))
            att_mask = ~att_mask

        pad_mask = ~pad_mask
        return pad_mask, att_mask

    def enable_pad_mask(self, on=True):
        """
        Enables or disables the pad mask and assign the boolean state `on`.

        Returns:
            mask (bool): The current state of the pad mask.
        """
        # On inference, user may choose to disable pad mask
        mask = self.use_pad_mask
        self.use_pad_mask = on
        return mask

    def _calc_context_sizes(
        self, att_context_size, att_context_probs, att_context_style, conv_context_size, conv_kernel_size
    ):
        # convert att_context_size to a standard list of lists
        if att_context_size:
            att_context_size_all = list(att_context_size)
            if isinstance(att_context_size_all[0], int):
                att_context_size_all = [att_context_size_all]
            for i, att_cs in enumerate(att_context_size_all):
                if isinstance(att_cs, ListConfig):
                    att_context_size_all[i] = list(att_cs)
                if att_context_style == "chunked_limited":
                    if att_cs[0] > 0 and att_cs[0] % (att_cs[1] + 1) > 0:
                        raise ValueError(f"att_context_size[{i}][0] % (att_context_size[{i}][1] + 1) should be zero!")
                    if att_cs[1] < 0 and len(att_context_size_all) <= 1:
                        raise ValueError(
                            f"Right context (att_context_size[{i}][1]) can not be unlimited for chunked_limited style!"
                        )
        else:
            att_context_size_all = [[-1, -1]]

        if att_context_style == "chunked_limited_with_rc":
            att_context_size_all = [[-1, -1, -1]]

        if att_context_probs:
            if len(att_context_probs) != len(att_context_size_all):
                raise ValueError("The size of the att_context_probs should be the same as att_context_size.")
            att_context_probs = list(att_context_probs)
            if sum(att_context_probs) != 1:
                raise ValueError(
                    "The sum of numbers in att_context_probs should be equal to one to be a distribution."
                )
        else:
            att_context_probs = [1.0 / len(att_context_size_all)] * len(att_context_size_all)

        if conv_context_size is not None:
            if isinstance(conv_context_size, ListConfig):
                conv_context_size = list(conv_context_size)
            if not isinstance(conv_context_size, list) and not isinstance(conv_context_size, str):
                raise ValueError(
                    "Invalid conv_context_size! It should be the string 'causal' or a list of two integers."
                )
            if conv_context_size == "causal":
                conv_context_size = [conv_kernel_size - 1, 0]
            else:
                if conv_context_size[0] + conv_context_size[1] + 1 != conv_kernel_size:
                    raise ValueError(f"Invalid conv_context_size: {self.conv_context_size}!")
        else:
            # symmetric for odd kernels; an even kernel gets one more frame of right context
            conv_context_size = [(conv_kernel_size - 1) // 2, conv_kernel_size // 2]
        return att_context_size_all, att_context_size_all[0], att_context_probs, conv_context_size

    def set_default_att_context_size(self, att_context_size):
        """
        Sets the default attention context size from `att_context_size` argument.

        Args:
            att_context_size (list): The attention context size to be set.
        """
        if att_context_size not in self.att_context_size_all:
            logging.warning(
                f"att_context_size={att_context_size} is not among the list of the supported "
                f"look-aheads: {self.att_context_size_all}"
            )
        if att_context_size is not None:
            self.att_context_size = att_context_size

        self.setup_streaming_params()

    def setup_streaming_params(
        self,
        chunk_size: int = None,
        shift_size: int = None,
        left_chunks: int = None,
        att_context_size: list = None,
        max_context: int = 10000,
    ):
        """
        This function sets the needed values and parameters to perform streaming.
        The configuration would be stored in self.streaming_cfg.
        The streaming configuration is needed to simulate streaming inference.

        Args:
            chunk_size (int): overrides the chunk size
            shift_size (int): overrides the shift size for chunks
            left_chunks (int): overrides the number of left chunks visible to each chunk
            max_context (int): the value used for the cache size of last_channel layers
                               if left context is set to infinity (-1)
                               Defaults to -1 (means feat_out is d_model)
        """
        streaming_cfg = CacheAwareStreamingConfig()

        # When att_context_size is not specified, it uses the default_att_context_size
        if att_context_size is None:
            att_context_size = self.att_context_size

        if chunk_size is not None:
            if chunk_size < 1:
                raise ValueError("chunk_size needs to be a number larger or equal to one.")
            lookahead_steps = chunk_size - 1
            streaming_cfg.cache_drop_size = chunk_size - shift_size
        elif self.att_context_style == "chunked_limited":
            lookahead_steps = att_context_size[1]
            streaming_cfg.cache_drop_size = 0
        elif self.att_context_style == "chunked_limited_with_rc":
            lookahead_steps = att_context_size[2] * self.n_layers + self.conv_context_size[1] * self.n_layers
            streaming_cfg.cache_drop_size = 0
        elif self.att_context_style == "regular":
            lookahead_steps = att_context_size[1] * self.n_layers + self.conv_context_size[1] * self.n_layers
            streaming_cfg.cache_drop_size = lookahead_steps
        else:
            streaming_cfg.cache_drop_size = 0
            lookahead_steps = None

        if chunk_size is None:
            streaming_cfg.last_channel_cache_size = att_context_size[0] if att_context_size[0] >= 0 else max_context
        else:
            if left_chunks is None:
                streaming_cfg.last_channel_cache_size = (
                    att_context_size[0] if att_context_size[0] >= 0 else max_context
                )
                logging.warning(
                    f"left_chunks is not set. Setting it to default: {streaming_cfg.last_channel_cache_size}."
                )
            else:
                streaming_cfg.last_channel_cache_size = left_chunks * chunk_size

        if hasattr(self.pre_encode, "get_sampling_frames"):
            sampling_frames = self.pre_encode.get_sampling_frames()
        else:
            sampling_frames = 0

        if isinstance(sampling_frames, list):
            streaming_cfg.chunk_size = [
                sampling_frames[0] + self.subsampling_factor * lookahead_steps,
                sampling_frames[1] + self.subsampling_factor * lookahead_steps,
            ]
        else:
            streaming_cfg.chunk_size = sampling_frames * (1 + lookahead_steps)

        if isinstance(sampling_frames, list):
            streaming_cfg.shift_size = [
                sampling_frames[0] + sampling_frames[1] * (lookahead_steps - streaming_cfg.cache_drop_size),
                sampling_frames[1] + sampling_frames[1] * (lookahead_steps - streaming_cfg.cache_drop_size),
            ]
        else:
            streaming_cfg.shift_size = sampling_frames * (1 + lookahead_steps - streaming_cfg.cache_drop_size)

        if isinstance(streaming_cfg.shift_size, list):
            streaming_cfg.valid_out_len = (
                streaming_cfg.shift_size[1] - sampling_frames[1]
            ) // self.subsampling_factor + 1
        else:
            streaming_cfg.valid_out_len = streaming_cfg.shift_size // self.subsampling_factor

        if hasattr(self.pre_encode, "get_streaming_cache_size"):
            streaming_cfg.pre_encode_cache_size = self.pre_encode.get_streaming_cache_size()
        else:
            streaming_cfg.pre_encode_cache_size = 0

        if isinstance(streaming_cfg.pre_encode_cache_size, list):
            pre_encode_cache = streaming_cfg.pre_encode_cache_size[1]
        else:
            pre_encode_cache = streaming_cfg.pre_encode_cache_size

        if pre_encode_cache <= 0:
            streaming_cfg.drop_extra_pre_encoded = 0
        elif hasattr(self.pre_encode, "get_sampling_frames"):
            # The cache's frames are the ones that start before the chunk on the subsampling grid.
            # check_pre_encode_cache says when streaming with this cache matches a full pass.
            streaming_cfg.drop_extra_pre_encoded = -(-pre_encode_cache // self.subsampling_factor)
        elif isinstance(streaming_cfg.pre_encode_cache_size, list):
            # Custom pre_encode modules that declare no sampling frames keep the legacy rules.
            streaming_cfg.drop_extra_pre_encoded = 1 + (pre_encode_cache - 1) // self.subsampling_factor
        else:
            streaming_cfg.drop_extra_pre_encoded = pre_encode_cache // self.subsampling_factor

        for m in self.layers.modules():
            if hasattr(m, "_max_cache_len"):
                if isinstance(m, MultiHeadAttention):
                    m.cache_drop_size = streaming_cfg.cache_drop_size
                if isinstance(m, CausalConv1D):
                    m.cache_drop_size = streaming_cfg.cache_drop_size

        self.streaming_cfg = streaming_cfg

    def check_pre_encode_cache(self, pad_and_drop_preencoded: bool = False) -> None:
        """Check that cache-aware streaming with this pre-encode cache reproduces a full pass.

        The subsampling emits one frame per ``subsampling_factor`` input frames, counted from the start of its
        input, and every chunk after the first is fed the ``cache_size`` input frames before it. The frames that
        come before the chunk, the first ``ceil(cache_size / subsampling_factor)``, are dropped. The result matches
        a full pass only when all of these hold:

        * The chunk shifts after the first are multiples of ``subsampling_factor``, so every later chunk starts at
          the same point of the grid.
        * The cache starts on the grid. Without ``pad_and_drop_preencoded``, ``cache_size`` must leave the same
          remainder as the first shift when divided by ``subsampling_factor``. With it, the first chunk is padded by
          the cache size, as the full pass is, and any cache size lines up.
        * The cache holds the history the first kept frame reads: the dropped frames span at least the input frames
          that the subsampling reads before a frame's own position (``get_streaming_history``). An empty cache
          passes only for a subsampling that reads no history.

        A subsampling that is not causal also reads ahead, so the last frames of a chunk still differ from a full
        pass unless the chunk carries that lookahead.

        Without ``pad_and_drop_preencoded``, a first chunk shorter than the cache, as with no lookahead, leaves the
        second chunk fewer real cache frames than ``cache_size``, and the buffer fills the rest with zeros. A full
        pass pads each convolution with zeros instead, so the first frames the second chunk keeps can differ from it
        when the subsampling reads that far back. This is not rejected, because it is how a model streams with no
        lookahead in this layout; with ``pad_and_drop_preencoded`` the stream matches its padded full pass.

        Args:
            pad_and_drop_preencoded: whether the first chunk is padded by the cache size and its pre-encoded frames
                are dropped too, as ``CacheAwareStreamingAudioBuffer`` does with this option and the cache-aware
                inference pipelines do when they use the cache.

        Raises:
            ValueError: if a condition does not hold.
        """
        if not hasattr(self.pre_encode, "get_sampling_frames"):
            return
        cfg = self.streaming_cfg
        cache = cfg.pre_encode_cache_size
        cache_size = cache[1] if isinstance(cache, list) else cache
        factor = self.subsampling_factor
        shift = cfg.shift_size
        first_shift, next_shift = (shift[0], shift[1]) if isinstance(shift, list) else (shift, shift)
        if next_shift % factor != 0:
            raise ValueError(
                f"Chunks that start every {next_shift} frames do not stay on the grid of subsampling_factor "
                f"{factor}: the chunk shift must be a multiple of {factor}."
            )
        if not pad_and_drop_preencoded and (first_shift - cache_size) % factor != 0:
            raise ValueError(
                f"A pre-encode cache of {cache_size} frames does not line up with chunks that start at frame "
                f"{first_shift}: with subsampling_factor {factor}, the cache size must leave the same remainder as "
                f"{first_shift} when divided by {factor}, such as {factor + first_shift % factor}, or the buffer must "
                f"use pad_and_drop_preencoded."
            )
        history = self.pre_encode.get_streaming_history() if hasattr(self.pre_encode, "get_streaming_history") else 0
        if factor * cfg.drop_extra_pre_encoded < history:
            raise ValueError(
                f"A pre-encode cache of {cache_size} frames is too short: the first frame a chunk keeps reads "
                f"{history} input frames back, but the cache covers {factor * cfg.drop_extra_pre_encoded} of them."
            )

    def get_initial_cache_state(self, batch_size=1, dtype=torch.float32, device=None, max_dim=0):
        if device is None:
            device = next(self.parameters()).device
        if max_dim > 0:
            create_tensor = torch.randn
        else:
            create_tensor = torch.zeros
        last_time_cache_size = self.conv_context_size[0]
        cache_last_channel = create_tensor(
            (
                len(self.layers),
                batch_size,
                self.streaming_cfg.last_channel_cache_size,
                self.d_model,
            ),
            device=device,
            dtype=dtype,
        )
        cache_last_time = create_tensor(
            (len(self.layers), batch_size, self.d_model, last_time_cache_size),
            device=device,
            dtype=dtype,
        )
        if max_dim > 0:
            cache_last_channel_len = torch.randint(
                0,
                min(max_dim, self.streaming_cfg.last_channel_cache_size),
                (batch_size,),
                device=device,
                dtype=torch.int64,
            )
            for i in range(batch_size):
                cache_last_channel[:, i, cache_last_channel_len[i] :, :] = 0
                # what is the right rule to zero out cache_last_time?
                if cache_last_channel_len[i] == 0:
                    cache_last_time[:, i, :, :] = 0
        else:
            cache_last_channel_len = torch.zeros(batch_size, device=device, dtype=torch.int64)
        return cache_last_channel, cache_last_time, cache_last_channel_len

    def change_attention_model(
        self,
        self_attention_model: str = None,
        att_context_size: List[int] = None,
        update_config: bool = True,
        device: torch.device = None,
        rope_base: float = None,
        rotary_fraction: float = None,
        self_attn: ModuleBlock | None = None,
    ):
        """
        Update the self_attention_model which changes the positional encoding and attention layers.

        Args:
            self_attention_model (str): type of the attention layer and positional encoding

                'rel_pos':
                    relative positional embedding and Transformer-XL

                'rel_pos_local_attn':
                    relative positional embedding and Transformer-XL with local attention using
                    overlapping windows. Attention context is determined by att_context_size parameter.

                'abs_pos':
                    absolute positional embedding and Transformer

                'rope':
                    rotary position embedding

                If None is provided, the self_attention_model isn't changed. Defaults to None.
            att_context_size (List[int]): List of 2 ints corresponding to left and right attention context sizes,
                or None to keep as it is. Defaults to None.
            update_config (bool): Whether to update the config or not with the new attention model.
                Defaults to True.
            device (torch.device): If provided, new layers will be moved to the device.
                Defaults to None.
            rope_base (float): Theta base for rotary position embedding. Only used when
                ``self_attention_model='rope'``. If None, the stored config value is kept.
            rotary_fraction (float): Fraction of the per-head dim to rotate. Only used when
                ``self_attention_model='rope'``. If None, the stored config value is kept.
            self_attn: the block the new attention layers are built from, see `ConformerLayer`;
                default the block the encoder was built with, which keeps its settings when only the context changes.
                A stored block fixes the attention class, so a change of `self_attention_model` needs a new block here;
                the new block replaces the stored one, and with `update_config` it must be a Hydra section,
                since a class or partial has no config form.
        """

        if att_context_size:
            att_context_size = list(att_context_size)
        else:
            att_context_size = self.att_context_size

        replacement_block = self_attn
        if replacement_block is not None and update_config and not isinstance(replacement_block, Mapping):
            raise ValueError(
                "A self_attn block given as a class or partial has no config form; "
                "pass a Hydra section (a mapping with '_target_') or update_config=False."
            )
        if self_attn is None:
            self_attn = getattr(self, '_self_attn_block', None)
            if self_attn is not None and self_attention_model not in (None, self.self_attention_model):
                raise ValueError(
                    f"The encoder's self_attn block fixes the attention class of '{self.self_attention_model}'; "
                    f"pass a self_attn block for '{self_attention_model}' to change the attention model."
                )

        if self_attention_model is None:
            self_attention_model = self.self_attention_model

        if rope_base is None:
            rope_base = getattr(self._cfg, 'rope_base', 10000.0)
        if rotary_fraction is None:
            rotary_fraction = getattr(self._cfg, 'rotary_fraction', 1.0)

        if self_attention_model == 'rel_pos_local_attn' and max(att_context_size) <= 0:
            raise ValueError("When using local attention, context size must be set > 0")

        if self_attention_model == "rel_pos":
            new_pos_enc = RelPositionalEncoding(
                d_model=self._cfg.d_model,
                dropout_rate=self._cfg.dropout,
                max_len=self._cfg.pos_emb_max_len,
                xscale=self.xscale,
                dropout_rate_emb=self._cfg.dropout_emb,
            )
        elif self_attention_model == 'rel_pos_local_attn':
            new_pos_enc = LocalAttRelPositionalEncoding(
                att_context_size=att_context_size,
                d_model=self._cfg.d_model,
                dropout_rate=self._cfg.dropout,
                max_len=self._cfg.pos_emb_max_len,
                xscale=self.xscale,
                dropout_rate_emb=self._cfg.dropout_emb,
            )
        elif self_attention_model == "abs_pos":
            new_pos_enc = PositionalEncoding(
                d_model=self._cfg.d_model,
                dropout_rate=self._cfg.dropout,
                max_len=self._cfg.pos_emb_max_len,
                xscale=self.xscale,
            )
        elif self_attention_model == "rope":
            self.dropout_pre_encoder = torch.nn.Dropout(getattr(self._cfg, 'dropout_pre_encoder', 0.1))
            new_pos_enc = RotaryPositionalEncoding(
                d_k=self._cfg.d_model // self._cfg.n_heads,
                rotary_fraction=rotary_fraction,
                rope_base=rope_base,
                max_len=self._cfg.pos_emb_max_len,
            )
        else:
            raise ValueError(f"Not valid self_attention_model: '{self_attention_model}'!")

        if device is not None:
            new_pos_enc = new_pos_enc.to(device=device)
        del self.pos_enc
        self.pos_enc = new_pos_enc
        self.self_attention_model = self_attention_model
        self.att_context_size = att_context_size
        self.set_max_audio_length(self.pos_emb_max_len)

        for _, m in self.named_modules():
            if type(m) == ConformerLayer:
                new_attn = build_self_attention(
                    self_attn,
                    self_attention_model,
                    n_heads=self._cfg.n_heads,
                    d_model=self._cfg.d_model,
                    dropout_att=self._cfg.dropout_att,
                    att_context_size=att_context_size,
                    use_bias=getattr(self._cfg, 'use_bias', True),
                    use_pytorch_sdpa=self.use_pytorch_sdpa,
                    use_pytorch_sdpa_backends=self.use_pytorch_sdpa_backends,
                    pos_enc=new_pos_enc,
                )
                if device is not None:
                    new_attn = new_attn.to(device=device)
                new_attn.load_state_dict(m.self_attn.state_dict(), strict=False)
                del m.self_attn
                m.self_attn = new_attn
                m.self_attention_model = self_attention_model
        # later context-only changes rebuild from the block that is active now
        self._self_attn_block = self_attn

        if update_config:
            with open_dict(self._cfg):
                self._cfg.self_attention_model = self_attention_model
                self._cfg.att_context_size = att_context_size
                if self_attention_model == 'rope':
                    self._cfg.rope_base = rope_base
                    self._cfg.rotary_fraction = rotary_fraction
                if replacement_block is not None:
                    self._cfg.self_attn = dict(replacement_block)

    def change_subsampling_conv_chunking_factor(self, subsampling_conv_chunking_factor: int):
        """
        Update the conv_chunking_factor (int)
        Default is 1 (auto)
        Set it to -1 (disabled) or to a specific value (power of 2) if you OOM in the conv subsampling layers


        Args:
            subsampling_conv_chunking_factor (int)
        """

        if not hasattr(self.pre_encode, "change_subsampling_conv_chunking_factor"):
            logging.info("Model pre_encoder doesn't have a change_subsampling_conv_chunking_factor method ")
            return

        self.pre_encode.change_subsampling_conv_chunking_factor(
            subsampling_conv_chunking_factor=subsampling_conv_chunking_factor
        )


class ConformerEncoderAdapter(ConformerEncoder, adapter_mixins.AdapterModuleMixin):
    """This class inherits from ConformerEncoder and wraps the adapter mixin class."""

    # Higher level forwarding
    def add_adapter(self, name: str, cfg: dict):
        cfg = self._update_adapter_cfg_input_dim(cfg)
        for conformer_layer in self.layers:  # type: adapter_mixins.AdapterModuleMixin
            conformer_layer.add_adapter(name, cfg)

    def is_adapter_available(self) -> bool:
        return any([conformer_layer.is_adapter_available() for conformer_layer in self.layers])

    def set_enabled_adapters(self, name: Optional[str] = None, enabled: bool = True):
        for conformer_layer in self.layers:  # type: adapter_mixins.AdapterModuleMixin
            conformer_layer.set_enabled_adapters(name=name, enabled=enabled)

    def get_enabled_adapters(self) -> List[str]:
        names = set([])
        for conformer_layer in self.layers:  # type: adapter_mixins.AdapterModuleMixin
            names.update(conformer_layer.get_enabled_adapters())

        names = sorted(list(names))
        return names

    def _update_adapter_cfg_input_dim(self, cfg: DictConfig):
        cfg = adapter_utils.update_adapter_cfg_input_dim(self, cfg, module_dim=self.d_model)
        return cfg

    def get_accepted_adapter_types(
        self,
    ) -> Set[type]:
        types = super().get_accepted_adapter_types()

        if len(types) == 0:
            self.set_accepted_adapter_types(
                [
                    adapter_utils.LINEAR_ADAPTER_CLASSPATH,
                    adapter_utils.MHA_ADAPTER_CLASSPATH,
                    adapter_utils.RELMHA_ADAPTER_CLASSPATH,
                ]
            )
            types = self.get_accepted_adapter_types()
        return types


class ConformerMultiLayerFeatureExtractor(NeuralModule, Exportable, AccessMixin):
    """
    A wrapper module that extracts features from multiple layers of a ConformerEncoder,
    by reusing existing mechanisim for interctc loss.
    To use it, set `layer_idx_list` to  specify the indices of layers to extract from.
    Also, you can specify an `aggretator` module to aggregate the features from different layers,
    default not aggregating.
    """

    def __init__(
        self,
        encoder: ConformerEncoder,
        layer_idx_list: Optional[List[int]] = None,
        aggregator: Optional[NeuralModule] = None,
        detach: bool = False,
        convert_to_cpu: bool = False,
        include_final_output: bool = True,
    ):
        """
        This class is used to extract features from different layers of the ConformerEncoder.
        Args:
            encoder: ConformerEncoder instance.
            layer_idx_list: List of layer indices to extract features from. If None, all layers are extracted.
                Negative indices follow standard Python convention (``-1`` == ``num_layers - 1``).
            aggregator: Aggregator instance. If None, the features are returned as a list.
            detach: If True, the features are detached from the graph.
            convert_to_cpu: If True, the features are converted to CPU.
            include_final_output: If True (default), the post-encoder final output (the value returned
                by ``encoder.forward()`` after its out_proj + optional reduction) is appended to the
                feature list, after all intermediate-layer captures. This is distinct from capturing
                ``num_layers - 1`` via ``layer_idx_list`` — that captures the raw last-layer activation,
                whereas this captures the post-projection final output. Set False to return only the
                intermediate captures.
        """
        super().__init__()
        self.encoder = encoder
        self.num_layers = len(encoder.layers)
        self.layer_idx_list = []
        self.include_final_output = include_final_output
        if not layer_idx_list:
            layer_idx_list = list(range(self.num_layers))
        for lid in layer_idx_list:
            if lid < -self.num_layers or lid >= self.num_layers:
                raise ValueError(f"Invalid layer index {lid} for ConformerEncoder with {self.num_layers} layers.")
            if lid < 0:
                lid = self.num_layers + lid
            self.layer_idx_list.append(lid)
        self.layer_idx_list.sort()
        logging.info(
            f"Extracting ConformerEncoder features from layers: {self.layer_idx_list}"
            + (" (+ final encoder output)" if self.include_final_output else "")
        )
        # Layers past the last captured intermediate index contribute no gradient to any
        # downstream loss (their output is not consumed), so Adam would never allocate optimizer
        # state for them and DCP resume would fail with "Missing key in checkpoint state_dict".
        # Freeze them so the optimizer never adopts them in the first place. Skip when
        # ``include_final_output`` is set, since that path backprops through every layer.
        if not self.include_final_output and self.layer_idx_list:
            max_used_layer = self.layer_idx_list[-1]
            for layer in encoder.layers[max_used_layer + 1 :]:
                for p in layer.parameters():
                    p.requires_grad_(False)
        self.enc_access_cfg = {
            "interctc": {
                "capture_layers": self.layer_idx_list,
            },
            "detach": detach,
            "convert_to_cpu": convert_to_cpu,
        }
        self.aggregator = aggregator

    def forward(
        self, audio_signal, length, cache_last_channel=None, cache_last_time=None, cache_last_channel_len=None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            same interface as ConformerEncoder.forward()
        Returns:
            - Tuple[List[Tensor[B,D,T]], List[Tensor[B]]] if aggregator is None
            - Tuple[Tensor[B,H,T], Tensor[B]] if aggregator is not None, where H is the hidden size of the aggregator
        """
        old_access_flag = self.is_access_enabled(guid=getattr(self, "model_guid", None))
        self.update_access_cfg(self.enc_access_cfg, guid=getattr(self, "model_guid", None))
        self.set_access_enabled(access_enabled=True, guid=getattr(self, "model_guid", None))

        encoder_ret = self.encoder(
            audio_signal=audio_signal,
            length=length,
            cache_last_channel=cache_last_channel,
            cache_last_time=cache_last_time,
            cache_last_channel_len=cache_last_channel_len,
        )
        # ConformerEncoder.forward_internal returns (audio_signal, length) when caches are unused
        # and a 5-tuple (+ cache tensors) otherwise. First two elements are always the final
        # [B, D, T] output and the [B] length.
        encoder_out, encoder_out_len = encoder_ret[0], encoder_ret[1]

        # Chunk of code adapted from ConformerEncoder.forward_internal()
        total_registry = {}
        for module_registry in self.get_module_registry(self.encoder).values():
            for key in module_registry:
                if key.startswith("interctc/") and key in total_registry:
                    raise RuntimeError(f"layer {key} has been logged multiple times!")
            total_registry.update(module_registry)

        encoded_list = []
        encoded_len_list = []
        for layer_idx in self.layer_idx_list:
            try:
                layer_outputs = total_registry[f"interctc/layer_output_{layer_idx}"]
                layer_lengths = total_registry[f"interctc/layer_length_{layer_idx}"]
            except KeyError:
                raise RuntimeError(
                    f"Intermediate layer {layer_idx} was not captured! "
                    "Check the layer index and the number of ConformerEncoder layers."
                )
            if len(layer_outputs) > 1 or len(layer_lengths) > 1:
                raise RuntimeError("Make sure encoder.forward is called exactly one time")
            encoded_list.append(layer_outputs[0])  # [B, D, T]
            encoded_len_list.append(layer_lengths[0])  # [B]

        if self.include_final_output:
            # encoder_out is already [B, D, T] (ConformerEncoder.forward_internal transposes it
            # on line ~765), matching the layout of the captured interctc tensors above.
            encoded_list.append(encoder_out)
            encoded_len_list.append(encoder_out_len)

        self.encoder.reset_registry()
        self.set_access_enabled(access_enabled=old_access_flag, guid=getattr(self, "model_guid", None))
        # End of the adapted chunk

        if self.aggregator is not None:
            return self.aggregator(encoded_list, encoded_len_list)  # Tensor[B,H,T], Tensor[B]
        else:
            return encoded_list, encoded_len_list  # List[Tensor[B,D,T]], List[Tensor[B]]


# Register any additional information
if adapter_mixins.get_registered_adapter(ConformerEncoder) is None:
    adapter_mixins.register_adapter(base_class=ConformerEncoder, adapter_class=ConformerEncoderAdapter)


@dataclass
class ConformerChangeConfig:
    """
    Change self_attention_model for Conformer.

    Options:
     'rel_pos': relative positional embedding and Transformer-XL
     'rel_pos_local_attn': relative positional embedding and Transformer-XL with local attention using
      overlapping chunks. Attention context is determined by att_context_size parameter.
     'abs_pos': absolute positional embedding and Transformer
     'rope': rotary position embedding
    """

    # If None is provided, self_attention_model is not changed.
    self_attention_model: Optional[str] = None

    # Change the attention context size by providing 2 integers,
    # corresponding to left and right context, or -1 for full context.
    # If None is provided, the attention context size isn't changed.
    att_context_size: Optional[List[int]] = None

    # Rotary position embedding parameters; only used when self_attention_model is
    # being set to (or already is) 'rope'. If None, the values from the stored
    # config are kept.
    rope_base: Optional[float] = None
    rotary_fraction: Optional[float] = None


def _unwrap_checkpoint(module: nn.Module) -> nn.Module:
    """The module behind its activation-checkpoint wrapper, or the module itself."""
    if isinstance(module, CheckpointWrapper):
        return module._checkpoint_wrapped_module
    return module


def _forward_packed_module(module: nn.Module, *args, **kwargs):
    """A module's ``forward_packed``, through its activation-checkpoint wrapper when it has one.

    SpeechLM wraps the frontend and the layers in ``CheckpointWrapper`` (``_set_encoder_activation_checkpointing``):
    its attribute access reaches the wrapped module's methods, but only ``checkpoint_fn`` checkpoints them.
    """
    if isinstance(module, CheckpointWrapper):
        return module.checkpoint_fn(module._checkpoint_wrapped_module.forward_packed, *args, **kwargs)
    return module.forward_packed(*args, **kwargs)
