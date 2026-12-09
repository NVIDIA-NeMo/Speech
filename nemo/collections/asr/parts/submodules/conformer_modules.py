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

import torch
from torch import nn as nn
from torch.nn import LayerNorm

from nemo.collections.asr.parts.packed_sequence import PackedSlotLayout
from nemo.collections.asr.parts.submodules.adapters.attention_adapter_mixin import AttentionAdapterModuleMixin
from nemo.collections.asr.parts.submodules.batchnorm import FusedBatchNorm1d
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

__all__ = ['ConformerConvolution', 'ConformerFeedForward', 'ConformerLayer', 'build_self_attention']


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
        use_bias (bool): Apply bias to all Linear and Conv1d layers from each ConformerLayer to improve activation flow and stabilize training of huge models.
            Defaults to True.
        feed_forward: block of both feed-forward modules, default `ConformerFeedForward`;
            a block is a class, a callable or a Hydra partial (``_target_`` with ``_partial_: true``),
            built from the arguments the parent supplies, so a block section only names what deviates
        conv: block of the convolution module, default `ConformerConvolution`
        self_attn: block of the self-attention, default the attention class of `self_attention_model`
        norm: block of every layer norm, default `torch.nn.LayerNorm`
        conv_norm_mask_padding (bool): `norm_mask_padding` of the convolution module. Defaults to False.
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
        conv_norm_mask_padding: bool = False,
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

        # first feed forward module
        self.norm_feed_forward1 = build_module(norm, normalized_shape=d_model)
        self.feed_forward1 = build_module(feed_forward, d_model=d_model, d_ff=d_ff, dropout=dropout, use_bias=use_bias)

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
        if conv_norm_mask_padding is not False:
            # only then, so a conv block of another class need not know the argument; the block checks the value
            conv_defaults['norm_mask_padding'] = conv_norm_mask_padding
        self.conv = build_module(conv or ConformerConvolution, **conv_defaults)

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
        self.feed_forward2 = build_module(feed_forward, d_model=d_model, d_ff=d_ff, dropout=dropout, use_bias=use_bias)

        self.dropout = nn.Dropout(dropout)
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
        conv_layout: PackedSlotLayout,
        pos_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The layer over token-flat input of all utterances, with explicit boundaries instead of padding masks.

        Streaming caches, local attention with global tokens and the ``save_encoder_tensors`` capture
        are not supported in this form.
        Enabled adapters run on the token-flat states at the places where ``forward`` runs them,
        see ``sequence_packed_adapters_unsupported_reason`` for what is refused.

        Args:
            x: input signals, shape ``(T_total, d_model)``.
            attention_context: packing metadata for the self-attention, with the limited attention context if any.
            conv_layout: gapped layout for the depthwise convolution, see ``ConformerConvolution.forward_packed``.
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
        x = self.feed_forward1(x)
        residual = residual + self.dropout(x) * self.fc_factor

        x = self.norm_self_att(residual)
        x = self.self_attn.forward_packed(x, attention_context, pos_emb=pos_emb)
        residual = residual + self.dropout(x)

        if self.is_adapter_available():
            pack_input = {
                'x': residual,
                'loc': 'mha',
                'pos_emb': pos_emb,
                'attention_context': attention_context,
            }
            residual = self.forward_enabled_adapters(pack_input)['x']

        x = self.norm_conv(residual)
        x = self.conv.forward_packed(x, conv_layout)
        residual = residual + self.dropout(x)

        x = self.norm_feed_forward2(residual)
        x = self.feed_forward2(x)
        residual = residual + self.dropout(x) * self.fc_factor

        x = self.norm_out(residual)
        if self.is_adapter_available():
            pack_input = {'x': x, 'loc': 'post'}
            x = self.forward_enabled_adapters(pack_input)['x']
        return x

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
        norm_type (str): `batch_norm` (default), `instance_norm`, `layer_norm`,
            `fused_batch_norm` or `group_norm<groups>`.
        norm_eps: epsilon of the normalization layer
        norm_mask_padding (bool): with `batch_norm`, whether the padded forward in training mode
            takes the batch statistics from the valid frames only, as `forward_packed` always does.
            Defaults to False, which counts the padded frames of the batch.
            The module, its state and the evaluation mode are the same either way.
            The statistics are masked sums over the padded tensor, so no shape depends on the lengths
            (see `_masked_batch_norm`); with a `torch.nn.SyncBatchNorm` module they are taken
            over the valid frames of all processes.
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
        norm_mask_padding: bool = False,
    ):
        super(ConformerConvolution, self).__init__()
        if not isinstance(norm_mask_padding, bool):
            raise TypeError(f"norm_mask_padding must be a bool, got {norm_mask_padding!r}.")
        if norm_mask_padding and norm_type != 'batch_norm':
            raise ValueError(
                f"norm_mask_padding needs norm_type='batch_norm', got {norm_type!r} "
                "(conv_norm_mask_padding and conv_norm_type of the encoder)."
            )
        self.norm_mask_padding = norm_mask_padding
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

        if self.norm_type == "layer_norm":
            x = x.transpose(1, 2)
            x = self.batch_norm(x)
        elif (
            self.norm_mask_padding
            and pad_mask is not None
            and isinstance(self.batch_norm, nn.modules.batchnorm._BatchNorm)  # not its fused replacement
            and self.batch_norm.training
        ):
            x = _masked_batch_norm(self.batch_norm, x.transpose(1, 2), ~pad_mask)
        else:
            x = self.batch_norm(x)
            x = x.transpose(1, 2)

        x = self.activation(x)
        x = self._apply_pointwise(x, self.pointwise_conv2)
        if cache is None:
            return x
        else:
            return x, cache

    def forward_packed(self, x: torch.Tensor, layout: PackedSlotLayout) -> torch.Tensor:
        """The module over token-flat input of all utterances.

        Batch normalization takes its statistics from the valid frames only.
        The padded forward includes the padded frames by default,
        which hold the bias and the boundary tails of the depthwise convolution,
        so the two forms differ in training mode by the share of padding in the batch and agree in evaluation mode;
        with ``norm_mask_padding`` they agree in both modes.
        Instance and group normalization take the statistics of every utterance from its own frames,
        in both modes (see ``_utterance_norm_packed``),
        so an utterance gets the result of the padded forward on that utterance alone;
        the padded forward of a batch counts the padded frames of the shorter utterances into their statistics.
        Without any frame (a rank whose share of a batch is empty) the convolution is skipped
        and its parameters keep a zero gradient edge;
        a single valid frame, which ``BatchNorm1d`` refuses to normalize in training mode,
        is normalized to the bias (see ``_batch_norm_one_frame``).

        Args:
            x: input signals, shape ``(T_total, d_model)``.
            layout: gapped layout of the utterances with at least ``kernel_size - 1`` empty frames after each,
                so the depthwise convolution reads zeros beyond an utterance,
                as it does beyond the masked padding of a padded batch.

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
        else:
            # one channel-first sequence over the gapped slots; the empty slots are the zero padding between utterances
            slots = layout.scatter(x).transpose(0, 1).unsqueeze(0)
            slots = self.depthwise_conv(slots)
            x = layout.gather(slots.squeeze(0).transpose(0, 1))

        if self.norm_type == 'batch_norm' and self.batch_norm.training and x.shape[0] == 1:
            x = self._batch_norm_one_frame(x)
        elif self.norm_type == 'instance_norm' or self.norm_type.startswith('group_norm'):
            x = self._utterance_norm_packed(x, layout)
        else:
            x = self.batch_norm(x)
        x = self.activation(x)
        return self._apply_pointwise(x, self.pointwise_conv2)

    def sequence_packed_unsupported_reason(self) -> str | None:
        """Why ``forward_packed`` cannot run this module, or None when it can.

        The encoder asks the convolution block of every layer; this module runs every norm type.
        """
        return None

    def _batch_norm_one_frame(self, x: torch.Tensor) -> torch.Tensor:
        """Training-mode batch normalization of a batch that holds one valid frame, which ``BatchNorm1d`` refuses.

        The frame is its own batch mean, so its normalized value is zero and the output is the bias,
        the limit of the training formula for a vanishing batch variance.
        The running mean moves towards the frame as it does for any batch,
        and the running variance keeps its value, since one frame has no unbiased variance.
        The frame and the weight keep their (zero) gradient edges.
        """
        batch_norm = self.batch_norm
        if batch_norm.track_running_stats and batch_norm.running_mean is not None:
            with torch.no_grad():
                batch_norm.num_batches_tracked += 1
                momentum = batch_norm.momentum
                if momentum is None:  # cumulative moving average
                    momentum = 1.0 / float(batch_norm.num_batches_tracked)
                frame = x[0].to(batch_norm.running_mean.dtype)
                batch_norm.running_mean.mul_(1.0 - momentum).add_(frame, alpha=momentum)
        return x * 0.0 + batch_norm.weight.to(x.dtype) * 0.0 + batch_norm.bias.to(x.dtype)

    def _utterance_norm_packed(self, x: torch.Tensor, layout: PackedSlotLayout) -> torch.Tensor:
        """Instance or group normalization of token-flat input ``(T_total, C)``, per utterance.

        Mean and variance of a group are taken over the frames of one utterance and the channels of the group,
        as ``InstanceNorm1d`` (one channel per group) and ``GroupNorm`` take them over ``(C / G, T)`` of a batch row.
        float16 and bfloat16 input is normalized in float32 and cast back:
        without autocast half-precision squares overflow and the sums lose the small terms,
        and in either case a mean rounded to half precision before the subtraction
        costs several percent of the output where the mean is large against the spread.
        A group with a single value, one frame of a one-channel group, which both modules refuse,
        has no variance and is normalized to the bias.
        """
        norm = self.batch_norm
        num_groups = norm.num_groups if isinstance(norm, nn.GroupNorm) else x.shape[1]
        # the lengths and utterance indices the layout was built from, the same tensors for every layer;
        # no step here reads a value back from the device
        sequence_ids, lengths = layout.sequence_ids, layout.lengths
        if sequence_ids is None or lengths is None:
            # a layout built without them: utterances without frames can share their slot start
            # with the next utterance, so a token belongs to the last utterance that starts at or before its slot
            sequence_ids = torch.bucketize(layout.token_slots, layout.slot_offsets[1:], right=True)
            lengths = sequence_ids.new_zeros(layout.slot_offsets.numel())
            lengths = lengths.index_add_(0, sequence_ids, torch.ones_like(sequence_ids))
        counts = lengths.clamp(min=1) * (x.shape[1] // num_groups)

        def utterance_mean(values: torch.Tensor) -> torch.Tensor:
            """(T_total, G, C / G) to the mean over the utterance's frames and the group, per token (T_total, G, 1)."""
            # the tokens of an utterance are consecutive; segment_reduce adds them in a fixed order,
            # which index_add on CUDA does not, and the lengths are those of the layout, so they need no check
            sums = torch.segment_reduce(values.sum(dim=2), "sum", lengths=lengths, unsafe=True)
            return _UtteranceValuePerToken.apply(sums / counts.unsqueeze(1), sequence_ids, lengths).unsqueeze(2)

        dtype = x.dtype
        x = x.to(torch.promote_types(dtype, torch.float32)).unflatten(1, (num_groups, -1))
        x = x - utterance_mean(x)
        x = (x * torch.rsqrt(utterance_mean(x.square()) + norm.eps)).flatten(1)
        if norm.weight is not None:
            x = x * norm.weight.to(x.dtype) + norm.bias.to(x.dtype)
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


class _AllReduceSum(torch.autograd.Function):
    """Sum of a tensor over the processes of a ``torch.distributed`` group, with its gradient.

    Every process gets the same sum, so the gradient of one process's input is
    the sum of the gradients that the processes hold for their copy of the output:
    the backward pass is the same reduction.
    The processes must run the forward and the backward calls in the same order, as they do in DDP training.
    """

    @staticmethod
    def forward(ctx, values: torch.Tensor, group) -> torch.Tensor:
        ctx.group = group
        total = values.clone()
        torch.distributed.all_reduce(total, group=group)
        return total

    @staticmethod
    def backward(ctx, grad_total: torch.Tensor):
        grad = grad_total.clone()
        torch.distributed.all_reduce(grad, group=ctx.group)
        return grad, None


def _masked_batch_norm(norm: nn.modules.batchnorm._BatchNorm, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Training-mode batch normalization of ``x`` over the positions that ``valid`` marks, with ``norm``'s state.

    The semantics of ``torch.nn.functional.batch_norm`` in training mode on the valid positions alone:
    they are normalized by their biased variance, and the running variance moves towards the unbiased one.
    Mean and variance are masked sums over the whole tensor, so no shape depends on the number of valid positions
    and nothing is read back from the device.
    float16 and bfloat16 input is normalized in float32 and cast back.
    The positions that ``valid`` leaves out come back as the bias (zeros without one)
    and pass no gradient to the input.
    With one valid position the output is the bias, the running mean moves and the running variance stays;
    without any, both running statistics stay.

    For a ``torch.nn.SyncBatchNorm`` in a ``torch.distributed`` group of several processes,
    the sums and the count are reduced over the processes (``_AllReduceSum``),
    so every process normalizes with the statistics of the valid positions of all of them
    and stores the same running statistics;
    the gradients are those of the sum of the processes' losses.

    Args:
        norm: a ``torch.nn.BatchNorm1d`` or ``torch.nn.SyncBatchNorm``, in training mode.
        x: features with the channels last, shape ``(..., C)``.
        valid: boolean mask of the positions to count, shape ``x.shape[:-1]``.

    Returns:
        The normalized features, shape and dtype of ``x``.
    """
    if type(norm) not in (nn.BatchNorm1d, nn.SyncBatchNorm):
        raise NotImplementedError(
            "The masked batch statistics exist for torch.nn.BatchNorm1d and torch.nn.SyncBatchNorm, "
            f"got {type(norm).__name__}."
        )
    if valid.dtype != torch.bool or valid.shape != x.shape[:-1]:
        raise ValueError(
            f"valid must be a boolean mask of shape {tuple(x.shape[:-1])}, "
            f"got {valid.dtype} with shape {tuple(valid.shape)}."
        )
    group = None
    synchronized = False
    if type(norm) is nn.SyncBatchNorm and torch.distributed.is_available() and torch.distributed.is_initialized():
        group = norm.process_group
        synchronized = torch.distributed.get_world_size(group) > 1

    values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    mask = valid.unsqueeze(-1)
    dims = tuple(range(values.dim() - 1))
    # one reduction for the sum and the count: (C + 1,)
    moments = torch.cat([torch.where(mask, values, 0.0).sum(dim=dims), mask.sum().to(values.dtype).reshape(1)])
    if synchronized:
        moments = _AllReduceSum.apply(moments, group)
    count = moments[-1].detach()
    safe_count = count.clamp_min(1.0)
    mean = moments[:-1] / safe_count
    centered = torch.where(mask, values - mean, 0.0)  # also the numerator of the output
    squares = centered.square().sum(dim=dims)
    if synchronized:
        squares = _AllReduceSum.apply(squares, group)
    var = squares / safe_count
    if norm.track_running_stats and norm.running_mean is not None:
        with torch.no_grad():
            norm.num_batches_tracked += 1
            if norm.momentum is None:  # cumulative moving average
                momentum = 1.0 / norm.num_batches_tracked.to(values.dtype)
            else:
                momentum = norm.momentum
            # the running mean needs one valid position, the unbiased variance two
            unbiased = var * (count / (count - 1).clamp_min(1.0))
            norm.running_mean += torch.where(count > 0, (mean - norm.running_mean) * momentum, 0.0)
            norm.running_var += torch.where(count > 1, (unbiased - norm.running_var) * momentum, 0.0)
    scale = torch.rsqrt(var + norm.eps)
    if norm.affine:
        return torch.addcmul(norm.bias, centered, scale * norm.weight).to(x.dtype)
    return (centered * scale).to(x.dtype)


class ConformerFeedForward(nn.Module):
    """Feed-forward module of the Conformer model.

    Args:
        d_model: input and output dimension
        d_ff: hidden dimension
        dropout: dropout probability after the activation
        activation: the activation module, or its name in the activation registry
            (`swish`, `relu`, `gelu`, `squared_relu`, ...); default `Swish`
        use_bias: bias in both linear layers
    """

    def __init__(self, d_model, d_ff, dropout, activation: nn.Module | str = Swish(), use_bias=True):
        super(ConformerFeedForward, self).__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.use_bias = use_bias
        self.linear1 = nn.Linear(d_model, d_ff, bias=self.use_bias)
        if isinstance(activation, str):
            activation = activation_registry[activation]()
        self.activation = activation
        self.dropout = nn.Dropout(p=dropout)
        self.linear2 = nn.Linear(d_ff, d_model, bias=self.use_bias)

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x

    def reset_parameters_ff(self):
        ffn1_max = self.d_model**-0.5
        ffn2_max = self.d_ff**-0.5
        with torch.no_grad():
            nn.init.uniform_(self.linear1.weight, -ffn1_max, ffn1_max)
            nn.init.uniform_(self.linear2.weight, -ffn2_max, ffn2_max)
            if self.use_bias:
                nn.init.uniform_(self.linear1.bias, -ffn1_max, ffn1_max)
                nn.init.uniform_(self.linear2.bias, -ffn2_max, ffn2_max)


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
