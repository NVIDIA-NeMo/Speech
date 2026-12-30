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
#

import inspect

import torch
from torch import nn as nn
from torch.nn import LayerNorm

from nemo.collections.asr.parts.packed_sequence import PackedSlotLayout
from nemo.collections.asr.parts.submodules.adapters.attention_adapter_mixin import AttentionAdapterModuleMixin
from nemo.collections.asr.parts.submodules.batchnorm import (
    MASKED_BATCH_NORM_TYPES,
    FusedBatchNorm1d,
    masked_batch_norm,
)
from nemo.collections.asr.parts.submodules.broadcast_dropout import BroadcastDropout
from nemo.collections.asr.parts.submodules.causal_convs import CausalConv1D
from nemo.collections.asr.parts.submodules.multi_head_attention import (
    MultiHeadAttention,
    RelPositionMultiHeadAttention,
    RelPositionMultiHeadAttentionLongformer,
    RoPEMultiHeadAttention,
)
from nemo.collections.asr.parts.submodules.packed_attention import PackedAttentionContext
from nemo.collections.asr.parts.utils.activations import Swish
from nemo.collections.common.parts.utils import ModuleBlock, activation_registry, block_binds, build_module
from nemo.core.classes.mixins import AccessMixin
from nemo.core.classes.mixins.adapter_mixin_strategies import ResidualAddAdapterStrategy
from nemo.core.utils.optional_libs import TRITON_AVAILABLE

if TRITON_AVAILABLE:
    from nemo.collections.asr.parts.triton.activation_dropout import (
        ACTIVATION_DROPOUT_DTYPES,
        activation_dropout_linear,
        fused_activation_name,
    )
    from nemo.collections.asr.parts.triton.packed_depthwise_conv import (
        PACKED_DEPTHWISE_CONV_DTYPES,
        packed_depthwise_conv1d,
    )

__all__ = [
    'ConformerConvolution',
    'ConformerFeedForward',
    'ConformerLayer',
    'apply_dropout',
    'build_self_attention',
    'packed_depthwise_conv_kernel_available',
]


def build_self_attention(
    self_attn: ModuleBlock | None,
    self_attention_model: str,
    *,
    n_heads: int,
    d_model: int,
    dropout_att: float,
    att_context_size,
    pos_bias_u=None,
    pos_bias_v=None,
    use_bias: bool = True,
    use_pytorch_sdpa: bool = False,
    use_pytorch_sdpa_backends=None,
    global_tokens: int = 0,
    global_tokens_spacing: int = 1,
    global_attn_separate: bool = False,
    pos_enc=None,
) -> nn.Module:
    """Build the self-attention module of a Conformer layer.

    `ConformerLayer` builds its attention here, and `ConformerEncoder.change_attention_model` rebuilds it here,
    so a `self_attn` block keeps its settings through both.

    Args:
        self_attn: the attention block (a class, a callable or a Hydra partial),
            default the attention class of `self_attention_model`;
            the block's own arguments win over the defaults below
        self_attention_model: 'rel_pos', 'rel_pos_local_attn', 'abs_pos' or 'rope',
            which picks the default class and the arguments it receives
        n_heads: number of attention heads
        d_model: size of the features
        dropout_att: dropout of the attention weights
        att_context_size: left and right context; the left size bounds the cache,
            and local attention receives the whole context
        pos_bias_u: positional bias U of the relative-position models, shared across layers when given
        pos_bias_v: positional bias V, likewise
        use_bias: bias in the projections
        use_pytorch_sdpa: PyTorch scaled dot-product attention; local attention does not support it and is built without
        use_pytorch_sdpa_backends: its backends
        global_tokens: global tokens of local attention
        global_tokens_spacing: their spacing
        global_attn_separate: separate projections for the global tokens
        pos_enc: the rotary encoding that 'rope' attention needs

    Returns:
        The attention module.
    """
    attention_defaults = dict(
        n_head=n_heads,
        n_feat=d_model,
        dropout_rate=dropout_att,
        max_cache_len=att_context_size[0],
        use_bias=use_bias,
    )
    sdpa_defaults = dict(use_pytorch_sdpa=use_pytorch_sdpa, use_pytorch_sdpa_backends=use_pytorch_sdpa_backends or [])

    if self_attention_model == 'rel_pos':
        return build_module(
            self_attn or RelPositionMultiHeadAttention,
            pos_bias_u=pos_bias_u,
            pos_bias_v=pos_bias_v,
            **attention_defaults,
            **sdpa_defaults,
        )
    if self_attention_model == 'rel_pos_local_attn':
        return build_module(
            self_attn or RelPositionMultiHeadAttentionLongformer,
            pos_bias_u=pos_bias_u,
            pos_bias_v=pos_bias_v,
            att_context_size=att_context_size,
            global_tokens=global_tokens,
            global_tokens_spacing=global_tokens_spacing,
            global_attn_separate=global_attn_separate,
            **attention_defaults,
        )
    if self_attention_model == 'abs_pos':
        return build_module(self_attn or MultiHeadAttention, **attention_defaults, **sdpa_defaults)
    if self_attention_model == 'rope':
        if pos_enc is None:
            raise ValueError("'rope' attention requires a RotaryPositionalEncoding via pos_enc.")
        return build_module(
            self_attn or RoPEMultiHeadAttention, pos_enc=pos_enc, **attention_defaults, **sdpa_defaults
        )
    raise ValueError(
        f"'{self_attention_model}' is not not a valid value for 'self_attention_model', "
        f"valid values can be from ['rel_pos', 'rel_pos_local_attn', 'abs_pos', 'rope']"
    )


class ConformerLayer(torch.nn.Module, AttentionAdapterModuleMixin, AccessMixin):
    """A single block of the Conformer encoder.

    Args:
        d_model (int): input dimension of MultiheadAttentionMechanism and PositionwiseFeedForward
        d_ff (int): hidden dimension of PositionwiseFeedForward
        self_attention_model (str): type of the attention layer and positional encoding
            'rel_pos': relative positional embedding and Transformer-XL
            'rel_pos_local_attn': relative positional embedding and Transformer-XL with local attention using
                overlapping chunks. Attention context is determined by att_context_size parameter.
            'abs_pos': absolute positional embedding and Transformer
            'rope': rotary position embedding
            Default is rel_pos.
        global_tokens (int): number of tokens to be used for global attention.
            Only relevant if self_attention_model is 'rel_pos_local_attn'.
            Defaults to 0.
        global_tokens_spacing (int): how far apart the global tokens are
            Defaults to 1.
        global_attn_separate (bool): whether the q, k, v layers used for global tokens should be separate.
            Defaults to False.
        n_heads (int): number of heads for multi-head attention
        conv_kernel_size (int): kernel size for depthwise convolution in convolution module
        dropout (float): dropout probabilities for linear layers
        dropout_att (float): dropout probabilities for attention distributions
        dropout_broadcast (bool): draw the masks of the feed-forward and residual dropouts once per sequence
            over the feature axis and share them over the sequence's positions (`BroadcastDropout`),
            instead of a mask per element; the attention dropout stays per element.
            Defaults to False.
        use_bias (bool): Apply bias to all Linear and Conv1d layers from each ConformerLayer to improve activation flow and stabilize training of huge models.
            Defaults to True.
        feed_forward: block of both feed-forward modules, default `ConformerFeedForward`;
            a block is a class, a callable or a Hydra partial (``_target_`` with ``_partial_: true``),
            built from the arguments the parent supplies, so a block section only names what deviates
        conv: block of the convolution module, default `ConformerConvolution`
        self_attn: block of the self-attention, default the attention class of `self_attention_model`
        norm: block of every layer norm, default `torch.nn.LayerNorm`
    """

    def __init__(
        self,
        d_model,
        d_ff,
        self_attention_model='rel_pos',
        global_tokens=0,
        global_tokens_spacing=1,
        global_attn_separate=False,
        n_heads=4,
        conv_kernel_size=31,
        conv_norm_type='batch_norm',
        conv_context_size=None,
        dropout=0.1,
        dropout_att=0.1,
        pos_bias_u=None,
        pos_bias_v=None,
        att_context_size=[-1, -1],
        use_bias=True,
        use_pytorch_sdpa=False,
        use_pytorch_sdpa_backends=None,
        pos_enc=None,
        feed_forward: ModuleBlock | None = None,
        conv: ModuleBlock | None = None,
        self_attn: ModuleBlock | None = None,
        norm: ModuleBlock | None = None,
        *,
        dropout_broadcast: bool = False,
    ):
        super(ConformerLayer, self).__init__()

        self.use_pytorch_sdpa = use_pytorch_sdpa
        if use_pytorch_sdpa_backends is None:
            use_pytorch_sdpa_backends = []
        self.use_pytorch_sdpa_backends = use_pytorch_sdpa_backends
        self.self_attention_model = self_attention_model
        self.n_heads = n_heads
        self.fc_factor = 0.5

        norm = norm or LayerNorm
        feed_forward = feed_forward or ConformerFeedForward
        ff_defaults = dict(d_model=d_model, d_ff=d_ff, dropout=dropout, use_bias=use_bias)
        if dropout_broadcast:
            # passed only when set, so a feed-forward block without the argument keeps working with the default
            ff_defaults['dropout_broadcast'] = True

        # first feed forward module
        self.norm_feed_forward1 = build_module(norm, normalized_shape=d_model)
        self.feed_forward1 = build_module(feed_forward, **ff_defaults)

        # convolution module
        self.norm_conv = build_module(norm, normalized_shape=d_model)
        conv_defaults = dict(
            d_model=d_model,
            kernel_size=conv_kernel_size,
            norm_type=conv_norm_type,
            conv_context_size=conv_context_size,
            use_bias=use_bias,
        )
        if block_binds(conv, 'kernel_size') and not block_binds(conv, 'conv_context_size'):
            # a block with its own kernel derives its own padding
            conv_defaults['conv_context_size'] = None
        self.conv = build_module(conv or ConformerConvolution, **conv_defaults)
        # a block with the earlier two-argument forward_packed keeps that call and the gapped layout:
        # only a ``context`` parameter after the first two that can be passed by keyword gets the new call
        conv_forward_packed = getattr(self.conv, 'forward_packed', None)
        self.conv_takes_packed_context = conv_forward_packed is not None and any(
            param.name == 'context' and param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
            for param in list(inspect.signature(conv_forward_packed).parameters.values())[2:]
        )

        # multi-headed self-attention module
        self.norm_self_att = build_module(norm, normalized_shape=d_model)
        self.self_attn = build_self_attention(
            self_attn,
            self_attention_model,
            n_heads=n_heads,
            d_model=d_model,
            dropout_att=dropout_att,
            att_context_size=att_context_size,
            pos_bias_u=pos_bias_u,
            pos_bias_v=pos_bias_v,
            use_bias=use_bias,
            use_pytorch_sdpa=self.use_pytorch_sdpa,
            use_pytorch_sdpa_backends=self.use_pytorch_sdpa_backends,
            global_tokens=global_tokens,
            global_tokens_spacing=global_tokens_spacing,
            global_attn_separate=global_attn_separate,
            pos_enc=pos_enc,
        )

        # second feed forward module
        self.norm_feed_forward2 = build_module(norm, normalized_shape=d_model)
        self.feed_forward2 = build_module(feed_forward, **ff_defaults)

        self.dropout = BroadcastDropout(dropout) if dropout_broadcast else nn.Dropout(dropout)
        self.norm_out = build_module(norm, normalized_shape=d_model)

    def forward(self, x, att_mask=None, pos_emb=None, pad_mask=None, cache_last_channel=None, cache_last_time=None):
        """
        Args:
            x (torch.Tensor): input signals (B, T, d_model)
            att_mask (torch.Tensor): attention masks(B, T, T)
            pos_emb (torch.Tensor): (L, 1, d_model)
            pad_mask (torch.tensor): padding mask
            cache_last_channel (torch.tensor) : cache for MHA layers (B, T_cache, d_model)
            cache_last_time (torch.tensor) : cache for convolutional layers (B, d_model, T_cache)
        Returns:
            x (torch.Tensor): (B, T, d_model)
            cache_last_channel (torch.tensor) : next cache for MHA layers (B, T_cache, d_model)
            cache_last_time (torch.tensor) : next cache for convolutional layers (B, d_model, T_cache)
        """
        residual = x
        x = self.norm_feed_forward1(x)
        x = self.feed_forward1(x)
        residual = residual + self.dropout(x) * self.fc_factor

        x = self.norm_self_att(residual)
        if self.self_attention_model == 'rel_pos':
            x = self.self_attn(query=x, key=x, value=x, mask=att_mask, pos_emb=pos_emb, cache=cache_last_channel)
        elif self.self_attention_model == 'rel_pos_local_attn':
            x = self.self_attn(query=x, key=x, value=x, pad_mask=pad_mask, pos_emb=pos_emb, cache=cache_last_channel)
        elif self.self_attention_model in ('abs_pos', 'rope'):
            # 'rope' rotates Q/K inside MultiHeadAttention via the attached pos_enc,
            # so the call site is identical to 'abs_pos' (no additive pos_emb).
            x = self.self_attn(query=x, key=x, value=x, mask=att_mask, cache=cache_last_channel)
        else:
            x = None

        if x is not None and cache_last_channel is not None:
            (x, cache_last_channel) = x

        residual = residual + self.dropout(x)

        if self.is_adapter_available():
            # Call the MHA adapters
            pack_input = {
                'x': residual,
                'loc': 'mha',
                'att_mask': att_mask,
                'pos_emb': pos_emb,
            }
            pack_input = self.forward_enabled_adapters(pack_input)
            residual = pack_input['x']

        x = self.norm_conv(residual)
        x = self.conv(x, pad_mask=pad_mask, cache=cache_last_time)
        if cache_last_time is not None:
            (x, cache_last_time) = x
        residual = residual + self.dropout(x)

        x = self.norm_feed_forward2(residual)
        x = self.feed_forward2(x)
        residual = residual + self.dropout(x) * self.fc_factor

        x = self.norm_out(residual)

        if self.is_adapter_available():
            # Call the adapters
            pack_input = {
                'x': x,
                'loc': 'post',
            }
            pack_input = self.forward_enabled_adapters(pack_input)
            x = pack_input['x']

        if self.is_access_enabled(getattr(self, "model_guid", None)) and self.access_cfg.get(
            'save_encoder_tensors', False
        ):
            self.register_accessible_tensor(name='encoder', tensor=x)
        if cache_last_channel is None:
            return x
        else:
            return x, cache_last_channel, cache_last_time

    def forward_packed(
        self,
        x: torch.Tensor,
        *,
        attention_context: PackedAttentionContext,
        conv_layout: PackedSlotLayout | None = None,
        pos_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The layer over token-flat input of all utterances, with explicit boundaries instead of padding masks.

        Streaming caches, local attention with global tokens and the ``save_encoder_tensors`` capture
        are not supported in this form.
        Enabled adapters run on the token-flat states at the places where ``forward`` runs them,
        see ``sequence_packed_adapters_unsupported_reason`` for what is refused.

        Args:
            x: input signals, shape ``(T_total, d_model)``.
            attention_context: packing metadata for the self-attention, with the limited attention context if any,
                and for the depthwise convolution.
            conv_layout: gapped layout for the depthwise convolution where its Triton kernel does not run
                (see ``ConformerConvolution.forward_packed``) or the block's ``forward_packed`` takes no ``context``,
                else None.
            pos_emb: relative positional embedding ``(1, 2 * max_seqlen - 1, d_model)`` for ``rel_pos`` attention,
                the one of the window for ``rel_pos_local_attn``, else None.

        Returns:
            The layer output, shape ``(T_total, d_model)``.
        """
        reason = self.sequence_packed_adapters_unsupported_reason()
        if reason is not None:
            raise NotImplementedError(reason)

        residual = x
        x = self.norm_feed_forward1(x)
        x = self._feed_forward_packed(self.feed_forward1, x, attention_context)
        residual = residual + apply_dropout(self.dropout, x, attention_context) * self.fc_factor

        x = self.norm_self_att(residual)
        x = self.self_attn.forward_packed(x, attention_context, pos_emb=pos_emb)
        residual = residual + apply_dropout(self.dropout, x, attention_context)

        if self.is_adapter_available():
            pack_input = {
                'x': residual,
                'loc': 'mha',
                'pos_emb': pos_emb,
                'attention_context': attention_context,
            }
            residual = self.forward_enabled_adapters(pack_input)['x']

        x = self.norm_conv(residual)
        if self.conv_takes_packed_context:
            x = self.conv.forward_packed(x, conv_layout, context=attention_context)
        else:
            x = self.conv.forward_packed(x, conv_layout)
        residual = residual + apply_dropout(self.dropout, x, attention_context)

        x = self.norm_feed_forward2(residual)
        x = self._feed_forward_packed(self.feed_forward2, x, attention_context)
        residual = residual + apply_dropout(self.dropout, x, attention_context) * self.fc_factor

        x = self.norm_out(residual)
        if self.is_adapter_available():
            pack_input = {'x': x, 'loc': 'post'}
            x = self.forward_enabled_adapters(pack_input)['x']
        return x

    def _feed_forward_packed(
        self, feed_forward: nn.Module, x: torch.Tensor, context: PackedAttentionContext
    ) -> torch.Tensor:
        """Run a feed-forward block on packed states, with their packing where a broadcast dropout needs it.

        Such a block has to accept ``context``; any other block receives the states alone.
        """
        if isinstance(self.dropout, BroadcastDropout) or any(
            isinstance(module, BroadcastDropout) for module in feed_forward.modules()
        ):
            return feed_forward(x, context=context)
        return feed_forward(x)

    def sequence_packed_adapters_unsupported_reason(self) -> str | None:
        """Why ``forward_packed`` cannot run the enabled adapters of this layer, or None when it can.

        Linear adapters are pointwise and run on the token-flat states as they are,
        and the Conformer attention adapters attend within the utterance boundaries.
        Without a sequence-packed form: the attention adapters of the Transformer blocks,
        an attention adapter in a layer whose attention is neither ``rel_pos`` nor ``abs_pos``
        (``rope``, ``rel_pos_local_attn``), which the padded forward refuses as well,
        and a residual strategy that computes an auxiliary L2 loss,
        which sums over the frames of a padded batch row and averages over the rows.
        Disabled adapters do not run and are never a reason.
        """
        # a function-level import as in AttentionAdapterModuleMixin, to prevent a circular import
        from nemo.collections.asr.modules.transformer import transformer_modules

        for name in self.get_enabled_adapters():
            adapter = self.adapter_layer[name]
            if isinstance(adapter, transformer_modules.MultiHeadAttention):
                return f"The adapter {name!r} ({type(adapter).__name__}) has no sequence-packed form."
            if isinstance(adapter, MultiHeadAttention) and self.self_attention_model not in ('rel_pos', 'abs_pos'):
                # forward_single_enabled_adapter_ raises for it, in the padded forward as well
                return (
                    f"The attention adapter {name!r} runs with rel_pos and abs_pos attention only, "
                    f"not with self_attention_model={self.self_attention_model!r}."
                )
            strategy = adapter.adapter_strategy
            if isinstance(strategy, ResidualAddAdapterStrategy) and strategy.computes_auxiliary_loss(
                adapter, module=self
            ):
                return (
                    f"The auxiliary L2 loss of the adapter {name!r} (l2_lambda={strategy.l2_lambda}) averages over "
                    "padded batch rows and has no sequence-packed form: set l2_lambda: 0 on its adapter_strategy."
                )
        return None


def packed_depthwise_conv_kernel_available(x: torch.Tensor) -> bool:
    """Whether the depthwise convolution of ``ConformerConvolution.forward_packed`` runs its Triton kernel for ``x``.

    The kernel runs on CUDA with Triton installed, in float32, bfloat16 and float16
    (:mod:`nemo.collections.asr.parts.triton.packed_depthwise_conv`); the encoder then builds no gapped layout
    unless the block of a layer takes no ``context``.
    Elsewhere the convolution runs over the gapped layout of the utterances.
    """
    return TRITON_AVAILABLE and x.is_cuda and x.dtype in PACKED_DEPTHWISE_CONV_DTYPES


class ConformerConvolution(nn.Module):
    """The convolution module for the Conformer model.
    Args:
        d_model (int): hidden dimension
        kernel_size (int): kernel size for depthwise convolution;
            an even kernel pads the sequence with (kernel_size - 1) // 2 frames on the left
            and kernel_size // 2 frames on the right, unless conv_context_size says otherwise
        pointwise_activation (str): name of the activation function to be used for the pointwise conv.
            Note that Conformer uses a special key `glu_` which is treated as the original default from
            the paper.
        use_bias (bool): Use bias in all Linear and Conv1d layers improve activation flow and stabilize training of huge models.
            Defaults to True
        norm_eps: epsilon of the normalization layer
    """

    def __init__(
        self,
        d_model,
        kernel_size,
        norm_type='batch_norm',
        conv_context_size=None,
        pointwise_activation='glu_',
        use_bias=True,
        norm_eps: float = 1e-5,
    ):
        super(ConformerConvolution, self).__init__()
        self.d_model = d_model
        self.kernel_size = kernel_size
        self.norm_type = norm_type
        self.use_bias = use_bias

        if conv_context_size is None:
            conv_context_size = [(kernel_size - 1) // 2, kernel_size // 2]
        elif conv_context_size == 'causal':
            conv_context_size = [kernel_size - 1, 0]
        elif isinstance(conv_context_size, int):
            conv_context_size = [conv_context_size, conv_context_size]
        conv_context_size = list(conv_context_size)
        if len(conv_context_size) != 2 or conv_context_size[0] + conv_context_size[1] + 1 != kernel_size:
            raise ValueError(
                f"Invalid conv_context_size {conv_context_size} for kernel_size {kernel_size}: "
                "the left and right context plus one must equal the kernel size."
            )
        # the encoder reads the context of its layers' convolution for the streaming caches
        self.conv_context_size = conv_context_size

        if pointwise_activation in activation_registry:
            self.pointwise_activation = activation_registry[pointwise_activation]()
            dw_conv_input_dim = d_model * 2

            if hasattr(self.pointwise_activation, 'inplace'):
                self.pointwise_activation.inplace = True
        else:
            self.pointwise_activation = pointwise_activation
            dw_conv_input_dim = d_model

        self.pointwise_conv1 = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model * 2,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=self.use_bias,
        )

        self.depthwise_conv = CausalConv1D(
            in_channels=dw_conv_input_dim,
            out_channels=dw_conv_input_dim,
            kernel_size=kernel_size,
            stride=1,
            padding=conv_context_size,
            groups=dw_conv_input_dim,
            bias=self.use_bias,
        )

        if norm_type == 'batch_norm':
            self.batch_norm = nn.BatchNorm1d(dw_conv_input_dim, eps=norm_eps)
        elif norm_type == 'instance_norm':
            self.batch_norm = nn.InstanceNorm1d(dw_conv_input_dim, eps=norm_eps)
        elif norm_type == 'layer_norm':
            self.batch_norm = nn.LayerNorm(dw_conv_input_dim, eps=norm_eps)
        elif norm_type == 'fused_batch_norm':
            self.batch_norm = FusedBatchNorm1d(dw_conv_input_dim)
        elif norm_type.startswith('group_norm'):
            num_groups = int(norm_type.replace("group_norm", ""))
            self.batch_norm = nn.GroupNorm(num_groups=num_groups, num_channels=d_model, eps=norm_eps)
        else:
            raise ValueError(f"conv_norm_type={norm_type} is not valid!")

        self.activation = Swish()
        self.pointwise_conv2 = nn.Conv1d(
            in_channels=dw_conv_input_dim,
            out_channels=d_model,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=self.use_bias,
        )

    @staticmethod
    def _apply_pointwise(x, conv):
        # kernel_size=1 convs are pointwise, i.e. linear, but nn.Conv1d dispatches to much slower
        # cuBLAS kernels. squeeze(-1) on the (O, I, 1) weight is a free view, so
        # the module stays an nn.Conv1d and checkpoints are unchanged.
        # contiguous() avoids a strided-batched fp16 GEMM that hits illegal memory access on sm_120.
        return nn.functional.linear(x.contiguous(), conv.weight.squeeze(-1), conv.bias)

    def forward(self, x, pad_mask=None, cache=None):
        x = self._apply_pointwise(x, self.pointwise_conv1)

        # Compute the activation function or use GLU for original Conformer
        if self.pointwise_activation == 'glu_':
            x = nn.functional.glu(x, dim=-1)
        else:
            x = self.pointwise_activation(x)

        # the depthwise conv and its streaming cache are channel-first
        x = x.transpose(1, 2)
        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(1), 0.0)

        x = self.depthwise_conv(x, cache=cache)
        if cache is not None:
            x, cache = x

        norm = self.batch_norm
        if self.norm_type == "layer_norm":
            x = x.transpose(1, 2)
            x = norm(x)
        elif isinstance(norm, MASKED_BATCH_NORM_TYPES) and (norm.training or norm.running_mean is None):
            # batch statistics: from the valid frames only, as in forward_packed
            x = masked_batch_norm(norm, x.transpose(1, 2), valid=None if pad_mask is None else ~pad_mask)
            if pad_mask is not None:
                # A padded frame can be far outside the statistics of the valid frames and overflow in half precision,
                # which would reach the valid frames' gradients through the activation.
                x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        else:
            x = norm(x)
            x = x.transpose(1, 2)

        x = self.activation(x)
        x = self._apply_pointwise(x, self.pointwise_conv2)
        if cache is None:
            return x
        else:
            return x, cache

    def forward_packed(
        self,
        x: torch.Tensor,
        layout: PackedSlotLayout | None = None,
        *,
        context: PackedAttentionContext | None = None,
    ) -> torch.Tensor:
        """The module over token-flat input of all utterances.

        The depthwise convolution runs its Triton kernel over the token-flat rows, with the utterance boundaries
        from ``context`` (see ``packed_depthwise_conv_kernel_available``); where the kernel does not run,
        it runs over the gapped ``layout``, whose empty frames are the zero padding between the utterances.
        Batch normalization takes its statistics from the valid frames only, as the padded forward does,
        so the two forms agree in training and in evaluation mode.
        Instance and group normalization take the statistics of every utterance from its own frames,
        in both modes (see ``_utterance_norm_packed``),
        so an utterance gets the result of the padded forward on that utterance alone;
        the padded forward of a batch counts the padded frames of the shorter utterances into their statistics.
        The normalization takes the utterance boundaries from ``context`` where the kernel runs, else from ``layout``.
        Without any frame (a rank whose share of a batch is empty) the convolution is skipped
        and its parameters keep a zero gradient edge;
        a single valid frame, which ``BatchNorm1d`` refuses when it normalizes with batch statistics,
        is normalized to the bias (see ``masked_batch_norm``).

        Args:
            x: input signals, shape ``(T_total, d_model)``.
            layout: gapped layout of the utterances with at least ``kernel_size - 1`` empty frames after each,
                so the depthwise convolution reads zeros beyond an utterance,
                as it does beyond the masked padding of a padded batch; needed where the kernel does not run.
            context: packing metadata of the batch (the utterance starts and lengths),
                which the kernel reads the boundaries from; needed where it runs.

        Returns:
            The module output, shape ``(T_total, d_model)``.
        """
        x = self._apply_pointwise(x, self.pointwise_conv1)
        if self.pointwise_activation == 'glu_':
            x = nn.functional.glu(x, dim=-1)
        else:
            x = self.pointwise_activation(x)

        if x.shape[0] == 0:
            # no frame to convolve, and a batch without utterances has a layout without slots,
            # which the convolution cannot take; the kernel keeps its zero gradient edge
            # as the empty matmuls keep the other parameters'
            anchor = x.new_zeros(())
            for parameter in self.depthwise_conv.parameters():
                anchor = anchor + parameter.sum().to(anchor.dtype) * 0.0
            x = x + anchor
        elif context is not None and packed_depthwise_conv_kernel_available(x):
            # the kernel over the token-flat rows;
            # it is opaque to autocast, so the parameters take the activations' dtype here, as nn.Conv1d's would
            conv = self.depthwise_conv
            weight = conv.weight.squeeze(1).to(x.dtype)
            bias = conv.bias.to(x.dtype) if conv.bias is not None else None
            x = packed_depthwise_conv1d(
                x,
                weight,
                bias,
                context.seq_starts,
                context.seq_lens,
                pad_left=self.conv_context_size[0],
                check_bounds=False,
            )
        elif layout is not None:
            # one channel-first sequence over the gapped slots; the empty slots are the zero padding between utterances
            slots = layout.scatter(x).transpose(0, 1).unsqueeze(0)
            slots = self.depthwise_conv(slots)
            x = layout.gather(slots.squeeze(0).transpose(0, 1))
        else:
            raise ValueError(
                "ConformerConvolution.forward_packed needs the gapped layout where the Triton depthwise convolution "
                "kernel does not run (without Triton, on the CPU, or in float64)."
            )

        # capacity mode: the layout or the context marks the rows that hold frames
        valid = None
        if layout is not None and layout.token_valid is not None:
            valid = layout.token_valid
        elif context is not None and context.bounded:
            valid = context.valid_rows()
        # by the module, not by norm_type: the fused replacement swaps the module of a batch_norm type
        norm = self.batch_norm
        if isinstance(norm, MASKED_BATCH_NORM_TYPES):
            batch_statistics = norm.training or norm.running_mean is None
            if batch_statistics and valid is not None:
                if type(norm) is not nn.BatchNorm1d:
                    # exactly BatchNorm1d: masked_batch_norm would skip a subclass's forward,
                    # and the reduction of a converted SyncBatchNorm over the processes is untested with slack rows
                    raise NotImplementedError(
                        "capacity mode takes masked batch statistics with nn.BatchNorm1d only, "
                        f"got {type(norm).__name__}."
                    )
                # the batch statistics leave the slack rows out
                x = masked_batch_norm(norm, x, valid=valid)
            elif (norm.training and isinstance(norm, nn.SyncBatchNorm)) or (batch_statistics and x.shape[0] <= 1):
                # one path in every process of a synchronized norm; torch refuses one frame and counts an empty batch
                x = masked_batch_norm(norm, x, valid=None)
            else:
                x = norm(x)
        elif isinstance(norm, (nn.InstanceNorm1d, nn.GroupNorm)):
            if valid is not None:
                raise NotImplementedError(f"conv_norm_type={self.norm_type} has no capacity-mode form.")
            x = self._utterance_norm_packed(x, layout, context)
        elif isinstance(norm, (nn.LayerNorm, FusedBatchNorm1d)):  # per frame, no statistics over frames
            x = norm(x)
        else:
            raise TypeError(
                "forward_packed covers torch.nn.BatchNorm1d, SyncBatchNorm, InstanceNorm1d, GroupNorm, LayerNorm "
                f"and FusedBatchNorm1d as the norm module (conv_norm_type), got {type(norm).__name__}."
            )
        x = self.activation(x)
        return self._apply_pointwise(x, self.pointwise_conv2)

    def sequence_packed_unsupported_reason(self) -> str | None:
        """Why ``forward_packed`` cannot run this module, or None when it can.

        The encoder asks the convolution block of every layer; this module runs every norm type.
        """
        return None

    def _utterance_norm_packed(
        self,
        x: torch.Tensor,
        layout: PackedSlotLayout | None,
        context: PackedAttentionContext | None = None,
    ) -> torch.Tensor:
        """Instance or group normalization of token-flat input ``(T_total, C)``, per utterance.

        The utterance lengths and indices are those of ``context`` when it is given, else those of ``layout``
        (the encoder builds the layout only where the depthwise convolution kernel does not run).
        Mean and variance of a group are taken over the frames of one utterance and the channels of the group,
        as ``InstanceNorm1d`` (one channel per group) and ``GroupNorm`` take them over ``(C / G, T)`` of a batch row.
        float16 and bfloat16 input is normalized in float32 and cast back:
        without autocast half-precision squares overflow and the sums lose the small terms,
        and in either case a mean rounded to half precision before the subtraction
        costs several percent of the output where the mean is large against the spread.
        A group with a single value, one frame of a one-channel group, which both modules refuse,
        has no variance and is normalized to the bias (zero without one).
        """
        norm = self.batch_norm
        num_groups = norm.num_groups if isinstance(norm, nn.GroupNorm) else x.shape[1]
        # the lengths and utterance indices the context or the layout was built from, the same tensors for every
        # layer; no step here reads a value back from the device
        if context is not None:
            sequence_ids, lengths = context.sequence_ids, context.lengths
        elif layout is not None:
            sequence_ids, lengths = layout.sequence_ids, layout.lengths
            if sequence_ids is None or lengths is None:
                # a layout built without them: utterances without frames can share their slot start
                # with the next utterance, so a token belongs to the last utterance that starts at or before its slot
                sequence_ids = torch.bucketize(layout.token_slots, layout.slot_offsets[1:], right=True)
                lengths = sequence_ids.new_zeros(layout.slot_offsets.numel())
                lengths = lengths.index_add_(0, sequence_ids, torch.ones_like(sequence_ids))
        else:
            raise ValueError("Instance and group normalization over packed input need the layout or the context.")
        counts = lengths.clamp(min=1) * (x.shape[1] // num_groups)

        def utterance_mean(values: torch.Tensor) -> torch.Tensor:
            """(T_total, G, C / G) to the mean over the utterance's frames and the group, per token (T_total, G, 1)."""
            # the tokens of an utterance are consecutive; segment_reduce adds them in a fixed order,
            # which index_add on CUDA does not, and the lengths are those of the context or the layout,
            # so they need no check
            sums = torch.segment_reduce(values.sum(dim=2), "sum", lengths=lengths, unsafe=True)
            return _UtteranceValuePerToken.apply(sums / counts.unsqueeze(1), sequence_ids, lengths).unsqueeze(2)

        dtype = x.dtype
        x = x.to(torch.promote_types(dtype, torch.float32)).unflatten(1, (num_groups, -1))
        x = x - utterance_mean(x)
        x = (x * torch.rsqrt(utterance_mean(x.square()) + norm.eps)).flatten(1)
        if norm.weight is not None:
            x = x * norm.weight.to(x.dtype)
        if norm.bias is not None:
            x = x + norm.bias.to(x.dtype)
        return x.to(dtype)

    def reset_parameters_conv(self):
        pw1_max = pw2_max = self.d_model**-0.5
        dw_max = self.kernel_size**-0.5

        with torch.no_grad():
            nn.init.uniform_(self.pointwise_conv1.weight, -pw1_max, pw1_max)
            nn.init.uniform_(self.pointwise_conv2.weight, -pw2_max, pw2_max)
            nn.init.uniform_(self.depthwise_conv.weight, -dw_max, dw_max)
            if self.use_bias:
                nn.init.uniform_(self.pointwise_conv1.bias, -pw1_max, pw1_max)
                nn.init.uniform_(self.pointwise_conv2.bias, -pw2_max, pw2_max)
                nn.init.uniform_(self.depthwise_conv.bias, -dw_max, dw_max)


class ConformerFeedForward(nn.Module):
    """Feed-forward module of the Conformer model.

    Args:
        d_model: input and output dimension
        d_ff: hidden dimension
        dropout: dropout probability after the activation
        activation: the activation module, or its name in the activation registry
            (`swish`, `relu`, `gelu`, `squared_relu`, ...); default `Swish`
        use_bias: bias in both linear layers
        dropout_broadcast: one dropout mask of width ``d_ff`` per sequence, shared by its positions
            (`BroadcastDropout`), instead of a mask per element; default False.
            Sequence-packed states ``(T_total, d_model)`` then need the packing ``context`` in ``forward``.

    In training with dropout on CUDA with Triton installed,
    the activation, the dropout and the second linear layer run fused
    (:mod:`nemo.collections.asr.parts.triton.activation_dropout`) for the activations the kernel implements.
    A hook on ``activation``, ``dropout`` or ``linear2``, a replaced ``dropout`` or ``linear2`` module,
    the other activations, evaluation (also of the dropout alone) and other devices use the plain modules.
    """

    def __init__(
        self,
        d_model,
        d_ff,
        dropout,
        activation: nn.Module | str = Swish(),
        use_bias=True,
        dropout_broadcast: bool = False,
    ):
        super(ConformerFeedForward, self).__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.use_bias = use_bias
        self.linear1 = nn.Linear(d_model, d_ff, bias=self.use_bias)
        if isinstance(activation, str):
            activation = activation_registry[activation]()
        self.activation = activation
        self.dropout = BroadcastDropout(dropout) if dropout_broadcast else nn.Dropout(p=dropout)
        self.linear2 = nn.Linear(d_ff, d_model, bias=self.use_bias)

    def forward(self, x, context: PackedAttentionContext | None = None):
        """
        Args:
            x: states ``(..., d_model)``; with ``dropout_broadcast`` padded states ``(..., T, d_model)``
                or sequence-packed states ``(T_total, d_model)`` with their ``context``
            context: the packing of sequence-packed states, read by the broadcast dropout only
        """
        x = self.linear1(x)
        fused_activation = self._fused_activation(x)
        if fused_activation is not None:
            broadcast = isinstance(self.dropout, BroadcastDropout)
            packed = broadcast and context is not None
            if packed and context.bounded:
                raise NotImplementedError("BroadcastDropout has no capacity mode: it takes no bounded context.")
            return activation_dropout_linear(
                x,
                fused_activation,
                self.dropout.p,
                self.linear2.weight,
                self.linear2.bias,
                broadcast=broadcast,
                sequence_ids=context.sequence_ids if packed else None,
                num_sequences=context.lengths.numel() if packed else None,
            )
        x = self.activation(x)
        x = apply_dropout(self.dropout, x, context)
        x = self.linear2(x)
        return x

    def _fused_activation(self, hidden: torch.Tensor) -> str | None:
        """The kernel's name of the activation when the fused path applies to this hidden, else None."""
        if not (TRITON_AVAILABLE and self.training and hidden.is_cuda and hidden.dtype in ACTIVATION_DROPOUT_DTYPES):
            return None
        # the fused path stands in for the plain modules only, not for a replaced dropout or linear layer
        if type(self.dropout) not in (nn.Dropout, BroadcastDropout):
            return None
        if not (self.dropout.training and 0.0 < self.dropout.p < 1.0):
            return None
        if type(self.linear2) is not nn.Linear:
            return None
        # the fused path does not call the three modules, so their hooks would not run
        if _has_hooks(self.activation) or _has_hooks(self.dropout) or _has_hooks(self.linear2):
            return None
        return fused_activation_name(self.activation)

    def reset_parameters_ff(self):
        ffn1_max = self.d_model**-0.5
        ffn2_max = self.d_ff**-0.5
        with torch.no_grad():
            nn.init.uniform_(self.linear1.weight, -ffn1_max, ffn1_max)
            nn.init.uniform_(self.linear2.weight, -ffn2_max, ffn2_max)
            if self.use_bias:
                nn.init.uniform_(self.linear1.bias, -ffn1_max, ffn1_max)
                nn.init.uniform_(self.linear2.bias, -ffn2_max, ffn2_max)


def _has_hooks(module: nn.Module) -> bool:
    """Whether calling the module runs any hook, of the module or global: the condition of ``nn.Module.__call__``."""
    module_hooks = torch.nn.modules.module
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or module_hooks._global_forward_hooks
        or module_hooks._global_forward_pre_hooks
        or module_hooks._global_backward_hooks
        or module_hooks._global_backward_pre_hooks
    )


def apply_dropout(dropout: nn.Module, x: torch.Tensor, context: PackedAttentionContext | None) -> torch.Tensor:
    """Apply a dropout module to states, passing the packing of sequence-packed states to a `BroadcastDropout`.

    ``torch.nn.Dropout`` and other modules take the states alone.
    """
    if isinstance(dropout, BroadcastDropout):
        return dropout(x, context)
    return dropout(x)


class _UtteranceValuePerToken(torch.autograd.Function):
    """One row per utterance ``(B, ...)`` repeated for every token of the utterance, ``(T_total, ...)``.

    The same values as ``values.index_select(0, sequence_ids)``.
    Its backward adds the token gradients of an utterance with ``segment_reduce``, in a fixed order,
    where the backward of ``index_select`` is an ``index_add``, whose result on CUDA changes from run to run.
    """

    @staticmethod
    def forward(ctx, values: torch.Tensor, sequence_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(lengths)
        return values.index_select(0, sequence_ids)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        (lengths,) = ctx.saved_tensors
        return torch.segment_reduce(grad_output, "sum", lengths=lengths, unsafe=True), None, None
