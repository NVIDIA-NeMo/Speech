# Copyright 2018 The Google AI Language Team Authors and
# The HuggingFace Inc. team.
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

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from nemo.collections.asr.modules.transformer_encoder_utils import _apply_packed_rope
from nemo.collections.asr.parts.submodules.broadcast_dropout import BroadcastDropout
from nemo.collections.asr.parts.submodules.multi_head_attention import RotaryPositionalEncoding
from nemo.collections.asr.parts.submodules.packed_attention import (
    PackedAttentionContext,
    packed_attention,
    packed_cross_attention,
)
from nemo.collections.common.parts import form_attention_mask
from nemo.collections.common.parts.utils import build_activation

__all__ = ["TransformerEmbedding", "AttentionBridge", "RMSNorm", "PositionWiseFF", "GatedPositionWiseFF"]

# fused projection of MultiHeadAttention -> the separate projections whose output rows it holds, in this order
_FUSED_PROJECTIONS = {"qkv_net": ("query_net", "key_net", "value_net"), "kv_net": ("key_net", "value_net")}


class RMSNorm(nn.Module):
    """
    Root mean square normalization (Zhang and Sennrich, 2019) with a learned scale and no bias.

    Written with elementary ops so that ONNX export works:
    ``torch.nn.RMSNorm`` lowers to ``aten::rms_norm``, which the exporter does not support.
    The mean square is accumulated in float32, as ``torch.nn.functional.rms_norm`` does for half inputs,
    and only the scale is cast back to the input dtype, which the output keeps.
    The state is ``weight``, as in ``torch.nn.RMSNorm``.

    Args:
        normalized_shape: size of the normalized last axis
        eps: added to the mean square before the square root
    """

    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x):
        # in float16 the squares overflow from magnitude 256 on, so the mean square is taken in float32
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps).to(x.dtype) * self.weight


class FixedPositionalEncoding(nn.Module):
    """
    Fixed positional encoding (embedding layer) from sine and cosine functions
    of different frequencies according to https://arxiv.org/abs/1706.03762

    Args:
        hidden_size: size of the embeddings in the model, also known as d_model
        max_sequence_length: maximum allowed length of the input sequence
        layout: ``interleaved`` (default) alternates sine and cosine along the feature axis,
            with the frequencies ``10000**(-2i/hidden_size)``;
            ``tensor2tensor`` stores all sines before all cosines,
            with the frequencies ``10000**(-i/(hidden_size/2 - 1))`` of the original tensor2tensor implementation
        scale: multiplier of the table;
            the default ``1/sqrt(hidden_size)`` matches token embeddings of unit scale,
            ``1.0`` matches token embeddings scaled by ``sqrt(hidden_size)``
    """

    def __init__(self, hidden_size, max_sequence_length=512, layout: str = "interleaved", scale: float | None = None):
        super().__init__()

        if layout not in ("interleaved", "tensor2tensor"):
            raise ValueError(f"layout must be 'interleaved' or 'tensor2tensor', got {layout!r}")
        self._hidden_size = hidden_size
        self._max_sequence_length = max_sequence_length
        self._layout = layout
        self._scale = 1.0 / math.sqrt(hidden_size) if scale is None else scale
        self._build_pos_enc(hidden_size=self._hidden_size, max_sequence_length=self._max_sequence_length)

    def _build_pos_enc(self, hidden_size, max_sequence_length, device=None):
        """
        Builds/replaces pre-computed positional encoding.
        """
        pos_enc = torch.zeros(max_sequence_length, hidden_size, device=device)
        position = torch.arange(0.0, max_sequence_length).unsqueeze(1)
        if self._layout == "tensor2tensor":
            half = hidden_size // 2
            div_term = torch.exp(-math.log(10000.0) / max(half - 1, 1) * torch.arange(0.0, half))
            pos_enc[:, :half] = torch.sin(position * div_term)
            pos_enc[:, half:] = torch.cos(position * div_term)
        else:
            coef = -math.log(10000.0) / hidden_size
            div_term = torch.exp(coef * torch.arange(0.0, hidden_size, 2))
            pos_enc[:, 0::2] = torch.sin(position * div_term)
            pos_enc[:, 1::2] = torch.cos(position * div_term)
        pos_enc.mul_(self._scale)
        self.register_buffer('pos_enc', pos_enc)

    def forward(self, position_ids):
        embeddings = torch.embedding(self.pos_enc, position_ids)
        return embeddings


class TransformerEmbedding(nn.Module):
    """
    Embedding from token and position embeddings.
    Optionally add token_type embedding (e.g. type of the sentence in BERT).

    Args:
        vocab_size: size of the vocabulary
        hidden_size: size of the embeddings in the model, also known as d_model
        max_sequence_length: maximum allowed length of the input sequence
        num_token_types: number of different token types
            (e.g. tokens of sentence A and tokens of sentence B in BERT)
        embedding_dropout: probability of dropout applied to embeddings
        learn_positional_encodings: whether to learn positional encodings or
            use fixed (sine-cosine) ones
        scale_embeddings: multiply the token embeddings by ``sqrt(hidden_size)`` as in the original Transformer;
            the fixed positional table is then used unscaled
        positional_encoding_layout: layout of the fixed positional table, see ``FixedPositionalEncoding``
        use_layer_norm: apply the LayerNorm after adding the positions (default True)
    """

    def __init__(
        self,
        vocab_size,
        hidden_size,
        max_sequence_length=512,
        num_token_types=2,
        embedding_dropout=0.0,
        learn_positional_encodings=False,
        scale_embeddings: bool = False,
        positional_encoding_layout: str = "interleaved",
        use_layer_norm: bool = True,
    ):
        super().__init__()

        self.max_sequence_length = max_sequence_length
        self.learn_positional_encodings = learn_positional_encodings
        self.embedding_scale = math.sqrt(hidden_size) if scale_embeddings else None
        self.token_embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        if learn_positional_encodings:
            self.position_embedding = nn.Embedding(max_sequence_length, hidden_size)
        else:
            self.position_embedding = FixedPositionalEncoding(
                hidden_size,
                max_sequence_length,
                layout=positional_encoding_layout,
                scale=1.0 if scale_embeddings else None,
            )
        if num_token_types > 0:
            self.token_type_embedding = nn.Embedding(num_token_types, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-5) if use_layer_norm else None
        self.dropout = nn.Dropout(embedding_dropout)

    def forward(self, input_ids, token_type_ids=None, start_pos=0):
        seq_length = input_ids.size(1)
        # we fail here only with parametric positional embedding. FixedPositionalEncoding automatically extends.
        if self.learn_positional_encodings and (seq_length > self.max_sequence_length):
            raise ValueError(
                f"Input sequence is longer than maximum allowed sequence length for positional encoding. "
                f"Got {seq_length} and {self.max_sequence_length}"
            )

        # prepare position embedding for asynchronius decoding (canary streaming)
        if torch.is_tensor(start_pos):
            # under tracing the shape-derived start position is a CPU tensor even for CUDA inputs
            shift_pos = start_pos.unsqueeze(-1).to(input_ids.device)
            start_pos = 0
        else:
            shift_pos = None

        position_ids = torch.arange(
            start=start_pos, end=start_pos + seq_length, dtype=torch.long, device=input_ids.device
        )
        position_ids = position_ids.unsqueeze(0).repeat(input_ids.size(0), 1)
        if torch.is_tensor(shift_pos):
            # shift_pos is a tensor, so we need to add it to the position_ids
            # and make sure that the resulting position_ids are within the
            # range of the positional embedding
            position_ids = position_ids + shift_pos

        token_embeddings = self.token_embedding(input_ids)
        if self.embedding_scale is not None:
            token_embeddings = token_embeddings * self.embedding_scale
        position_embeddings = self.position_embedding(position_ids)
        embeddings = token_embeddings + position_embeddings

        if token_type_ids is not None:
            token_type_embeddings = self.token_type_embedding(token_type_ids)
            embeddings = embeddings + token_type_embeddings

        if self.layer_norm is not None:
            embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)

        return embeddings

    def forward_packed(self, input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        """Embed token-flat ids with explicit positions.

        Args:
            input_ids: ids of all sequences, shape ``(U_total,)``.
            position_ids: position of every id within its sequence, shape ``(U_total,)``.

        Returns:
            The embeddings, shape ``(U_total, hidden_size)``.
        """
        token_embeddings = self.token_embedding(input_ids)
        if self.embedding_scale is not None:
            token_embeddings = token_embeddings * self.embedding_scale
        embeddings = token_embeddings + self.position_embedding(position_ids)
        if self.layer_norm is not None:
            embeddings = self.layer_norm(embeddings)
        return self.dropout(embeddings)


class MultiHeadAttention(nn.Module):
    """
    Multi-head scaled dot-product attention layer.

    Args:
        hidden_size: size of the embeddings in the model, also known as d_model
        num_attention_heads: number of heads in multi-head attention
        attn_score_dropout: probability of dropout applied to attention scores
        attn_layer_dropout: probability of dropout applied to the output of the
            whole layer, but before layer normalization
        use_bias: bias in the query, key, value and output projections (default True)
        rotary_base: theta base of a rotary position embedding applied to queries and keys, self-attention only;
            keys longer than the queries are treated as a cache prefix;
            None (default) for no rotation
        dropout_broadcast: one mask per sequence, shared over time, for ``attn_layer_dropout``,
            see ``BroadcastDropout``; the dropout on the attention scores keeps its mask per element
        fused_qkv: hold the query, key and value projections as one weight matrix ``qkv_net``
            of shape ``(3 * hidden_size, hidden_size)``, rows in the order query, key, value,
            in place of ``query_net``, ``key_net`` and ``value_net``; for self-attention.
            Model weights load across layouts.
            To resume training with optimizer state, keep the original layout.
        fused_kv: hold the key and value projections as one weight matrix ``kv_net``
            of shape ``(2 * hidden_size, hidden_size)``, rows in the order key, value,
            in place of ``key_net`` and ``value_net``, and keep ``query_net``; for cross-attention.
            Excludes ``fused_qkv``; loading and resuming as for it.
    """

    def __init__(
        self,
        hidden_size,
        num_attention_heads,
        attn_score_dropout=0.0,
        attn_layer_dropout=0.0,
        return_xatt_scores=False,
        use_bias: bool = True,
        rotary_base: float | None = None,
        dropout_broadcast: bool = False,
        *,
        fused_qkv: bool = False,
        fused_kv: bool = False,
    ):
        super().__init__()
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number "
                "of attention heads (%d)" % (hidden_size, num_attention_heads)
            )
        if fused_qkv and fused_kv:
            raise ValueError(
                "MultiHeadAttention: fused_qkv=True already holds the key and value projections in qkv_net, "
                "so fused_kv=True cannot be set with it."
            )
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.attn_head_size = int(hidden_size / num_attention_heads)
        self.attn_scale = math.sqrt(math.sqrt(self.attn_head_size))

        self.query_net = None if fused_qkv else nn.Linear(hidden_size, hidden_size, bias=use_bias)
        self.key_net = None if fused_qkv or fused_kv else nn.Linear(hidden_size, hidden_size, bias=use_bias)
        self.value_net = None if fused_qkv or fused_kv else nn.Linear(hidden_size, hidden_size, bias=use_bias)
        self.qkv_net = nn.Linear(hidden_size, 3 * hidden_size, bias=use_bias) if fused_qkv else None
        self.kv_net = nn.Linear(hidden_size, 2 * hidden_size, bias=use_bias) if fused_kv else None
        self.out_projection = nn.Linear(hidden_size, hidden_size, bias=use_bias)
        self.rotary_pos_enc = (
            RotaryPositionalEncoding(d_k=self.attn_head_size, rope_base=rotary_base)
            if rotary_base is not None
            else None
        )

        self.attn_dropout = nn.Dropout(attn_score_dropout)
        self.layer_dropout = _dropout(attn_layer_dropout, dropout_broadcast)
        self.return_xatt_scores = return_xatt_scores

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attn_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def _project_query(self, queries: torch.Tensor) -> torch.Tensor:
        if self.qkv_net is not None:
            return _linear_rows(self.qkv_net, queries, 0, self.hidden_size)
        return self.query_net(queries)

    def _project_key_value(self, keys: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        size = self.hidden_size
        if self.qkv_net is not None:
            return (
                _linear_rows(self.qkv_net, keys, size, 2 * size),
                _linear_rows(self.qkv_net, values, 2 * size, 3 * size),
            )
        if self.kv_net is not None:
            return _linear_rows(self.kv_net, keys, 0, size), _linear_rows(self.kv_net, values, size, 2 * size)
        return self.key_net(keys), self.value_net(values)

    def _project(
        self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (self._project_query(queries), *self._project_key_value(keys, values))

    def _load_from_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict,
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # a checkpoint of another projection layout holds the same weights under other names:
        # split the fused entries this module does not hold, then join the ones it holds.
        # What cannot be converted is an error also for a non-strict load, which would otherwise skip it silently.
        held = next((fused for fused in _FUSED_PROJECTIONS if getattr(self, fused) is not None), None)
        names = (*_FUSED_PROJECTIONS, *_FUSED_PROJECTIONS["qkv_net"])
        for leaf, columns in (("weight", (self.hidden_size,)), ("bias", ())):
            entries = {
                name: state_dict[f"{prefix}{name}.{leaf}"] for name in names if f"{prefix}{name}.{leaf}" in state_dict
            }
            converted, error = _convert_projection_entries(entries, held, self.hidden_size, columns)
            if error is not None:
                error_msgs.append(f"{type(self).__name__} {prefix}*.{leaf}: {error}")
                continue
            for name in entries:
                del state_dict[f"{prefix}{name}.{leaf}"]
            state_dict.update({f"{prefix}{name}.{leaf}": tensor for name, tensor in converted.items()})
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def project_queries(self, queries: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        """Query heads, pre-divided by ``sqrt(sqrt(d))`` for numerical stability.

        Args:
            queries: (B, T, hidden_size)
            positions: absolute positions (T,) to rotate at with a rotary position embedding;
                None leaves the rotation to the caller, as ``forward`` rotates queries and keys together

        Returns:
            query heads (B, H, T, head_size)
        """
        query = self.transpose_for_scores(self._project_query(queries)) / self.attn_scale
        if positions is not None and self.rotary_pos_enc is not None:
            query = self.rotary_pos_enc.rotate(query, positions)
        return query

    def project_keys_values(
        self, keys: torch.Tensor, values: torch.Tensor, positions: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Key and value heads; the keys are pre-divided like the queries.

        The projections of a fixed sequence, such as encoder states under cross-attention,
        can be computed once and reused for every query.

        Args:
            keys: (B, T, hidden_size)
            values: (B, T, hidden_size)
            positions: as in ``project_queries``

        Returns:
            key heads and value heads, each (B, H, T, head_size)
        """
        key, value = self._project_key_value(keys, values)
        key = self.transpose_for_scores(key) / self.attn_scale
        value = self.transpose_for_scores(value)
        if positions is not None and self.rotary_pos_enc is not None:
            key = self.rotary_pos_enc.rotate(key, positions)
        return key, value

    def attend(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attention_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Scaled dot-product attention over projected heads, followed by the output projection.

        Args:
            query: (B, H, T1, head_size) from ``project_queries``
            key: (B, H, T2, head_size) from ``project_keys_values``
            value: (B, H, T2, head_size) from ``project_keys_values``
            attention_mask: additive mask broadcastable to (B, H, T1, T2), or None

        Returns:
            output states (B, T1, hidden_size) and the attention probabilities (B, H, T1, T2)
        """
        attention_scores = torch.matmul(query, key.transpose(-1, -2))
        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask.to(attention_scores.dtype)
        attention_probs = torch.softmax(attention_scores, dim=-1)
        attention_probs = self.attn_dropout(attention_probs)

        context = torch.matmul(attention_probs, value)
        context_hidden_size = context.size()[-1] * self.num_attention_heads
        context = context.permute(0, 2, 1, 3).contiguous()
        new_context_shape = context.size()[:-2] + (context_hidden_size,)
        context = context.view(*new_context_shape)

        # output projection
        output_states = self.out_projection(context)
        output_states = self.layer_dropout(output_states)
        return output_states, attention_probs

    def forward(self, queries, keys, values, attention_mask):

        # attention_mask is needed to hide the tokens which correspond to [PAD]
        # in the case of BERT, or to hide the future tokens in the case of
        # vanilla language modeling and translation
        query = self.project_queries(queries)
        key, value = self.project_keys_values(keys, values)
        if self.rotary_pos_enc is not None:
            # the rotation commutes with the scalar scaling above; the table grows with the key length
            self.rotary_pos_enc.extend_pe(key.size(2), key.device, key.dtype)
            query, key = self.rotary_pos_enc(query, key)

        output_states, attention_probs = self.attend(query, key, value, attention_mask)

        extra_output = {}
        if self.return_xatt_scores:
            extra_output['xatt_scores'] = attention_probs

        return output_states, extra_output

    def forward_packed(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        query_context: PackedAttentionContext,
        key_context: PackedAttentionContext,
        *,
        causal: bool = False,
    ) -> tuple[torch.Tensor, dict]:
        """Attention over token-flat queries and keys with explicit sequence boundaries instead of masks.

        Every form runs in any floating-point dtype on CUDA (see ``packed_attention`` and ``packed_cross_attention``).

        Args:
            queries: shape ``(Q_total, hidden_size)``.
            keys: shape ``(K_total, hidden_size)``, packed in the same sequence order as the queries.
            values: shape ``(K_total, hidden_size)``.
            query_context: boundaries and positions of the queries.
            key_context: boundaries and positions of the keys; self-attention passes the ``query_context`` object
                itself, which the rotary position embedding requires.
            causal: let every query see only the keys at its position or before (self-attention).

        Returns:
            The output states, shape ``(Q_total, hidden_size)``, and an empty ``extra_output``:
            the attention weights that the padded forward returns with ``return_xatt_scores``
            are not formed by the fused kernels.

        Raises:
            ValueError: for queries, keys or values whose rows differ from the tokens of their contexts.
        """
        if queries.shape[0] != query_context.total_tokens:
            raise ValueError(
                f"q has {queries.shape[0]} rows, query_context describes {query_context.total_tokens} tokens."
            )
        if keys.shape[0] != key_context.total_tokens or values.shape[0] != key_context.total_tokens:
            raise ValueError(
                f"k and v have {keys.shape[0]} and {values.shape[0]} rows, "
                f"key_context describes {key_context.total_tokens} tokens."
            )
        heads, head_size = self.num_attention_heads, self.attn_head_size
        query, key, value = (x.view(-1, heads, head_size) for x in self._project(queries, keys, values))
        if self.rotary_pos_enc is not None:
            if query_context is not key_context:
                raise NotImplementedError("The rotary position embedding applies to self-attention only.")
            self.rotary_pos_enc.extend_pe(query_context.max_seqlen, key.device, key.dtype)
            query, key = _apply_packed_rope(self.rotary_pos_enc, query, key, query_context.position_ids)
        dropout_p = self.attn_dropout.p if self.training else 0.0
        if query_context is key_context and not causal:
            # pre-scaled like the padded forward, so that half-precision scores stay finite on every backend
            root = self.attn_scale
            context = packed_attention(query / root, key / root, value, query_context, dropout_p=dropout_p, scale=1.0)
        else:
            context = packed_cross_attention(
                query, key, value, query_context, key_context, causal=causal, dropout_p=dropout_p
            )
        output_states = self.out_projection(context.reshape(-1, heads * head_size))
        return _apply_dropout(self.layer_dropout, output_states, query_context), {}


class PositionWiseFF(nn.Module):
    """
    Position-wise feed-forward network of Transformer block.

    Args:
        hidden_size: size of the embeddings in the model, also known as d_model
        inner_size: number of neurons in the intermediate part of feed-forward
            net, usually is (4-8 x hidden_size) in the papers
        ffn_dropout: probability of dropout applied to net output
        hidden_act: activation between the two linear layers, a module or its name in the activation registry
            (``relu``, ``gelu``, ``swish``, ``squared_relu``, ...)
        use_bias: bias in both projections (default True)
        hidden_dropout: probability of dropout applied to the activation output, before the second projection
        dropout_broadcast: one mask per sequence, shared over time, for both dropouts, see ``BroadcastDropout``
    """

    def __init__(
        self,
        hidden_size,
        inner_size,
        ffn_dropout=0.0,
        hidden_act: nn.Module | str = "relu",
        use_bias: bool = True,
        hidden_dropout: float = 0.0,
        dropout_broadcast: bool = False,
    ):
        super().__init__()
        self.dense_in = nn.Linear(hidden_size, inner_size, bias=use_bias)
        self.dense_out = nn.Linear(inner_size, hidden_size, bias=use_bias)
        self.hidden_dropout = _dropout(hidden_dropout, dropout_broadcast)
        self.layer_dropout = _dropout(ffn_dropout, dropout_broadcast)
        self.act_fn = build_activation(hidden_act)

    def forward(self, hidden_states: torch.Tensor, context: PackedAttentionContext | None = None) -> torch.Tensor:
        """
        Args:
            hidden_states: padded states of shape ``(..., T, hidden_size)``,
                or with ``context`` sequence-packed states of shape ``(T_total, hidden_size)``
            context: the packing of token-flat states, which ``dropout_broadcast`` needs for its mask per sequence

        Returns:
            The output states, same shape as ``hidden_states``.
        """
        output_states = self.dense_in(hidden_states)
        output_states = self.act_fn(output_states)
        output_states = _apply_dropout(self.hidden_dropout, output_states, context)
        output_states = self.dense_out(output_states)
        output_states = _apply_dropout(self.layer_dropout, output_states, context)
        return output_states


class GatedPositionWiseFF(nn.Module):
    """
    Gated position-wise feed-forward network (the GLU variants of Shazeer, 2020), SwiGLU with the defaults.

    The first projection has twice the inner size; its first half goes through ``hidden_act``
    and gates its second half, which goes through ``gate_act``:
    ``dense_out(hidden_act(a) * gate_act(b))`` with ``a, b = dense_in(x).chunk(2)``.
    A decoder block passes its own ``hidden_act`` on to this block, so a block section names ``hidden_act: swish``
    for SwiGLU unless the decoder's activation is already the one wanted.

    Args:
        hidden_size: size of the embeddings in the model, also known as d_model
        inner_size: size of the gated intermediate representation;
            the paper keeps the parameter count of the plain network with two thirds of its inner size
        ffn_dropout: probability of dropout applied to net output
        hidden_act: activation of the first half, a module or its name in the activation registry; default ``swish``
        gate_act: activation of the second half; default ``identity``
        use_bias: bias in both projections; default False, as the gated variants are usually trained
        hidden_dropout: probability of dropout applied to the gated intermediate representation; default 0
        dropout_broadcast: one mask per sequence, shared over time, for both dropouts, see ``BroadcastDropout``
    """

    def __init__(
        self,
        hidden_size,
        inner_size,
        ffn_dropout=0.0,
        hidden_act: nn.Module | str = "swish",
        gate_act: nn.Module | str = "identity",
        use_bias: bool = False,
        hidden_dropout: float = 0.0,
        dropout_broadcast: bool = False,
    ):
        super().__init__()
        self.dense_in = nn.Linear(hidden_size, 2 * inner_size, bias=use_bias)
        self.dense_out = nn.Linear(inner_size, hidden_size, bias=use_bias)
        self.hidden_dropout = _dropout(hidden_dropout, dropout_broadcast)
        self.layer_dropout = _dropout(ffn_dropout, dropout_broadcast)
        self.act_fn = build_activation(hidden_act)
        self.gate_act_fn = build_activation(gate_act)

    def forward(self, hidden_states: torch.Tensor, context: PackedAttentionContext | None = None) -> torch.Tensor:
        """
        Args:
            hidden_states: padded states of shape ``(..., T, hidden_size)``,
                or with ``context`` sequence-packed states of shape ``(T_total, hidden_size)``
            context: the packing of token-flat states, which ``dropout_broadcast`` needs for its mask per sequence

        Returns:
            The output states, same shape as ``hidden_states``.
        """
        activated, gate = self.dense_in(hidden_states).chunk(2, dim=-1)
        output_states = self.act_fn(activated) * self.gate_act_fn(gate)
        output_states = _apply_dropout(self.hidden_dropout, output_states, context)
        output_states = self.dense_out(output_states)
        output_states = _apply_dropout(self.layer_dropout, output_states, context)
        return output_states


class AttentionBridge(torch.nn.Module):
    """
    A multi-head attention bridge to project a variable-size hidden states
    to k hidden states (per attention head).

    Code is based on the paper https://arxiv.org/pdf/1703.03130.pdf
    """

    def __init__(self, hidden_size, k, bridge_size):
        """
        hidden_size - size of input hidden state
        k - number of attention heads
        bridge_size - size of internal feed forward weights (i.e., attention head size)
        """
        super().__init__()

        self.hidden_size = hidden_size
        self.k = k
        self.bridge_size = bridge_size

        self.attn_scale = np.sqrt(np.sqrt(self.bridge_size))

        # build model

        self.W1 = torch.nn.Linear(hidden_size, bridge_size, bias=False)
        self.W2 = torch.nn.Linear(bridge_size, k, bias=False)
        self.act = torch.nn.ReLU()

    def forward(self, hidden, hidden_mask=None, return_ortho_loss=False):
        """
        Project hidden [B x N x H] to fixed-size [B x k x H]

        return_ortho_loss - if True returns loss term to encourage
                              orthogonal attention vectors
        """

        attention_scores = self.W2(self.act(self.W1(hidden) / self.attn_scale) / self.attn_scale).transpose(-1, -2)

        attention_mask = form_attention_mask(hidden_mask)
        if attention_mask is not None:
            attention_mask.squeeze_(1)
            attention_scores = attention_scores + attention_mask.to(attention_scores.dtype)

        A = torch.softmax(attention_scores, dim=-1)
        M = A @ hidden

        if return_ortho_loss:
            ortho_loss = ((A @ A.transpose(-1, -2)) - torch.eye(self.k).type_as(A)).pow(2).sum()

            return M, ortho_loss
        else:
            return M


def _convert_projection_entries(
    entries: dict[str, torch.Tensor], held: str | None, hidden_size: int, columns: tuple[int, ...]
) -> tuple[dict[str, torch.Tensor], str | None]:
    """
    Convert the projection weights (or biases) of a state dict to the layout of the module that loads them.

    Args:
        entries: projection name (``query_net``, ``key_net``, ``value_net``, ``qkv_net``, ``kv_net``) -> tensor,
            as far as the state dict has them.
        held: the fused projection of the loading module, ``None`` for separate projections.
        hidden_size: rows of one separate projection.
        columns: shape after the row axis, ``(hidden_size,)`` for weights and ``()`` for biases.

    Returns:
        The entries under the names of the loading module and ``None``, or the unchanged entries and
        the reason why they cannot be converted.
        Entries that need no conversion pass through unchecked; the regular load reports them.
    """

    def wrong_shape(name: str) -> str | None:
        expected = (hidden_size * len(_FUSED_PROJECTIONS.get(name, (name,))), *columns)
        if not torch.is_tensor(entries[name]):
            return f"{name} is a {type(entries[name]).__name__}, a conversion to another layout needs a tensor"
        if tuple(entries[name].shape) == expected:
            return None
        return f"{name} has shape {tuple(entries[name].shape)}, a conversion to another layout needs {expected}"

    for fused, parts in _FUSED_PROJECTIONS.items():
        doubled = [
            name for name in entries if name != fused and set(_FUSED_PROJECTIONS.get(name, (name,))) & set(parts)
        ]
        if fused in entries and doubled:
            return (
                entries,
                f"the state dict has {fused} together with {', '.join(doubled)}, which hold the same projections",
            )
    converted = dict(entries)
    for fused, parts in _FUSED_PROJECTIONS.items():
        if fused in converted and fused != held:
            error = wrong_shape(fused)
            if error is not None:
                return entries, error
            converted.update(zip(parts, converted.pop(fused).chunk(len(parts))))
    if held is not None and held not in converted:
        parts = _FUSED_PROJECTIONS[held]
        missing = [part for part in parts if part not in converted]
        if len(missing) == len(parts):
            return converted, None
        if missing:
            return entries, (
                f"{held} needs all of {', '.join(parts)}, but the state dict has no {', '.join(missing)}; "
                f"a fused projection cannot be restored in part"
            )
        for part in parts:
            # the rows of a part are entries of the original state dict or chunks of a checked fused one
            error = wrong_shape(part) if part in entries else None
            if error is not None:
                return entries, error
        converted[held] = torch.cat([converted.pop(part) for part in parts])
    return converted, None


def _linear_rows(linear: nn.Linear, inputs: torch.Tensor, start: int, stop: int) -> torch.Tensor:
    # queries, keys and values can be three different tensors, so each takes its rows of the fused layer
    bias = None if linear.bias is None else linear.bias[start:stop]
    return F.linear(inputs, linear.weight[start:stop], bias)


def _dropout(p: float, broadcast: bool) -> nn.Module:
    return BroadcastDropout(p) if broadcast else nn.Dropout(p)


def _apply_dropout(dropout: nn.Module, x: torch.Tensor, context: PackedAttentionContext | None) -> torch.Tensor:
    # only the mask per sequence needs the packing of token-flat states
    if isinstance(dropout, BroadcastDropout):
        return dropout(x, context)
    if isinstance(dropout, nn.Dropout):
        return dropout(x)
    raise TypeError(f"{dropout!r} ({type(dropout).__name__}) is not a dropout module of this file")
