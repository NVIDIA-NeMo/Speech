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

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
from omegaconf.omegaconf import MISSING, DictConfig

from nemo.collections.asr.modules.transformer.decoder_module import DecoderModule
from nemo.collections.asr.modules.transformer.encoder_module import EncoderModule
from nemo.collections.asr.modules.transformer.transformer_decoders import TransformerDecoder, TransformerDecoderAdapter
from nemo.collections.asr.modules.transformer.transformer_encoders import TransformerEncoder
from nemo.collections.asr.modules.transformer.transformer_modules import TransformerEmbedding
from nemo.collections.asr.parts.submodules.multi_head_attention import RotaryPositionalEncoding
from nemo.collections.asr.parts.submodules.packed_attention import PackedAttentionContext
from nemo.collections.asr.parts.utils import adapter_utils
from nemo.collections.common.parts.utils import ModuleBlock, build_module
from nemo.core.classes.common import typecheck
from nemo.core.classes.exportable import Exportable
from nemo.core.classes.mixins import adapter_mixins
from nemo.core.neural_types import ChannelType, NeuralType


@dataclass
class NeMoTransformerConfig:
    # must be configured by the user
    hidden_size: int = MISSING
    num_layers: int = MISSING
    inner_size: int = MISSING
    num_attention_heads: int = MISSING

    # embedding
    max_sequence_length: int = 512
    num_token_types: int = 2
    embedding_dropout: float = 0.0
    learn_positional_encodings: bool = False

    # transformer
    ffn_dropout: float = 0.0
    attn_score_dropout: float = 0.0
    attn_layer_dropout: float = 0.0
    hidden_act: str = 'relu'
    pre_ln: bool = False
    pre_ln_final_layer_norm: bool = True

    # named model arguments
    library: str = 'nemo'
    model_name: Optional[str] = None
    pretrained: bool = False


@dataclass
class NeMoTransformerEncoderConfig(NeMoTransformerConfig):
    mask_future: bool = False


@dataclass
class NeMoTransformerDecoderConfig(NeMoTransformerConfig):
    r2l: bool = False

    # configurable blocks (Hydra sections with _target_ and _partial_: true), see TransformerDecoderNM
    embedding: Optional[Any] = None
    norm: Optional[Any] = None
    self_attn: Optional[Any] = None
    cross_attn: Optional[Any] = None
    feed_forward: Optional[Any] = None

    ffn_hidden_dropout: float = 0.0  # dropout inside the feed-forward
    dropout_broadcast: bool = False  # one dropout mask per sequence, shared over time, see TransformerDecoderNM


class TransformerEncoderNM(EncoderModule, Exportable):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_layers: int,
        inner_size: int,
        num_attention_heads: int,
        max_sequence_length: int = 512,
        num_token_types: int = 2,
        embedding_dropout: float = 0.0,
        learn_positional_encodings: bool = False,
        ffn_dropout: float = 0.0,
        attn_score_dropout: float = 0.0,
        attn_layer_dropout: float = 0.0,
        hidden_act: str = 'relu',
        mask_future: bool = False,
        pre_ln: bool = False,
        pre_ln_final_layer_norm: bool = True,
    ):
        super().__init__()

        self._vocab_size = vocab_size
        self._hidden_size = hidden_size
        self._max_sequence_length = max_sequence_length

        self._embedding = TransformerEmbedding(
            vocab_size=self._vocab_size,
            hidden_size=self._hidden_size,
            max_sequence_length=max_sequence_length,
            num_token_types=num_token_types,
            embedding_dropout=embedding_dropout,
            learn_positional_encodings=learn_positional_encodings,
        )

        self._encoder = TransformerEncoder(
            hidden_size=self._hidden_size,
            num_layers=num_layers,
            inner_size=inner_size,
            num_attention_heads=num_attention_heads,
            ffn_dropout=ffn_dropout,
            attn_score_dropout=attn_score_dropout,
            attn_layer_dropout=attn_layer_dropout,
            hidden_act=hidden_act,
            mask_future=mask_future,
            pre_ln=pre_ln,
            pre_ln_final_layer_norm=pre_ln_final_layer_norm,
        )

    @typecheck()
    def forward(self, input_ids, encoder_mask):
        embeddings = self._embedding(input_ids=input_ids)
        encoder_hidden_states = self._encoder(encoder_states=embeddings, encoder_mask=encoder_mask)
        return encoder_hidden_states

    @property
    def hidden_size(self):
        return self._hidden_size

    @property
    def vocab_size(self):
        return self._vocab_size

    @property
    def max_sequence_length(self):
        return self._max_sequence_length

    @property
    def embedding(self):
        return self._embedding

    @property
    def encoder(self):
        return self._encoder

    def input_example(self, max_batch=1, max_dim=256):
        """
        Generates input examples for tracing etc.
        Returns:
            A tuple of input examples.
        """
        sample = next(self.parameters())
        sz = (max_batch, max_dim)
        input_ids = torch.randint(low=0, high=2048, size=sz, device=sample.device)
        encoder_mask = torch.randint(low=0, high=1, size=sz, device=sample.device)
        return tuple([input_ids, encoder_mask])


class TransformerDecoderNM(DecoderModule, Exportable):
    """
    Transformer decoder with its token and position embedding, as a NeMo decoder module.

    Args:
        vocab_size: size of the vocabulary
        hidden_size: size of the embeddings in the model, also known as d_model
        num_layers: number of decoder blocks
        inner_size: number of neurons in the intermediate part of the feed-forward net
        num_attention_heads: number of heads in multi-head attention
        max_sequence_length: maximum allowed length of the input sequence
        num_token_types: number of different token types, 0 for none
        embedding_dropout: probability of dropout applied to embeddings
        learn_positional_encodings: whether to learn positional encodings or use fixed (sine-cosine) ones
        ffn_dropout: probability of dropout applied to the feed-forward output
        attn_score_dropout: probability of dropout applied to attention scores
        attn_layer_dropout: probability of dropout applied to the output of the attention layers,
            but before layer normalization
        hidden_act: activation function used between the two linear layers of the feed-forward net
        pre_ln: whether to apply the layer norms before the sub-layers instead of after them
        pre_ln_final_layer_norm: with `pre_ln`, whether a final layer norm follows the last block
        embedding: block of the embedding, default `TransformerEmbedding`,
            built with the vocabulary and embedding arguments above;
            a block is a class, a callable or a Hydra partial (``_target_`` with ``_partial_: true``),
            built from the arguments the parent supplies, so a block section only names what deviates
        norm: block of every layer norm of the decoder, see `TransformerDecoderBlock`
        self_attn: block of the self-attention of every block, see `TransformerDecoderBlock`
        cross_attn: block of the attention over the encoder states of every block, see `TransformerDecoderBlock`
        feed_forward: block of the feed-forward sub-layer of every block, see `TransformerDecoderBlock`
        ffn_hidden_dropout: probability of dropout applied inside the feed-forward, before its second projection
        dropout_broadcast: one mask per sequence, shared over time, for the dropouts on the sub-layer outputs
            and inside the feed-forward, see `TransformerDecoderBlock`;
            the embedding dropout and the dropout on the attention scores keep their masks per element
    """

    DECODER_TYPE: type = TransformerDecoder

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_layers: int,
        inner_size: int,
        num_attention_heads: int,
        max_sequence_length: int = 512,
        num_token_types: int = 2,
        embedding_dropout: float = 0.0,
        learn_positional_encodings: bool = False,
        ffn_dropout: float = 0.0,
        attn_score_dropout: float = 0.0,
        attn_layer_dropout: float = 0.0,
        hidden_act: str = 'relu',
        pre_ln: bool = False,
        pre_ln_final_layer_norm: bool = True,
        embedding: ModuleBlock | None = None,
        norm: ModuleBlock | None = None,
        self_attn: ModuleBlock | None = None,
        cross_attn: ModuleBlock | None = None,
        feed_forward: ModuleBlock | None = None,
        ffn_hidden_dropout: float = 0.0,
        dropout_broadcast: bool = False,
    ):
        super().__init__()

        self._vocab_size = vocab_size
        self._hidden_size = hidden_size
        self._max_sequence_length = max_sequence_length
        self.num_states = num_layers + 1
        self.return_mems = False
        if pre_ln_final_layer_norm:
            self.num_states += 1

        self._embedding = build_module(
            embedding or TransformerEmbedding,
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            max_sequence_length=max_sequence_length,
            num_token_types=num_token_types,
            embedding_dropout=embedding_dropout,
            learn_positional_encodings=learn_positional_encodings,
        )

        self._decoder = self.DECODER_TYPE(
            hidden_size=self.hidden_size,
            num_layers=num_layers,
            inner_size=inner_size,
            num_attention_heads=num_attention_heads,
            ffn_dropout=ffn_dropout,
            attn_score_dropout=attn_score_dropout,
            attn_layer_dropout=attn_layer_dropout,
            hidden_act=hidden_act,
            pre_ln=pre_ln,
            pre_ln_final_layer_norm=pre_ln_final_layer_norm,
            norm=norm,
            self_attn=self_attn,
            cross_attn=cross_attn,
            feed_forward=feed_forward,
            # named only when set, so a custom DECODER_TYPE without the options keeps working
            **(dict(ffn_hidden_dropout=ffn_hidden_dropout) if ffn_hidden_dropout != 0.0 else {}),
            **(dict(dropout_broadcast=True) if dropout_broadcast else {}),
        )

    @typecheck()
    def forward(
        self,
        input_ids,
        decoder_mask,
        encoder_embeddings,
        encoder_mask,
        decoder_mems=None,
    ):
        start_pos = 0
        if decoder_mems is not None:
            start_pos = input_ids.shape[1] - 1
            input_ids = input_ids[:, -1:]
            decoder_mask = decoder_mask[:, -1:]
            decoder_mems = torch.transpose(decoder_mems, 0, 1)
        decoder_embeddings = self._embedding(input_ids=input_ids, start_pos=start_pos)
        decoder_hidden_states, xatt_scores_list = self._decoder(
            decoder_states=decoder_embeddings,
            decoder_mask=decoder_mask,
            encoder_states=encoder_embeddings,
            encoder_mask=encoder_mask,
            decoder_mems_list=decoder_mems,
            return_mems=self.return_mems,
            return_mems_as_list=False,
        )
        if self.return_mems:
            decoder_hidden_states = torch.transpose(decoder_hidden_states, 0, 1)
        return decoder_hidden_states

    def forward_packed(
        self,
        input_ids: torch.Tensor,
        decoder_context: PackedAttentionContext,
        encoder_states: torch.Tensor,
        encoder_context: PackedAttentionContext,
    ) -> torch.Tensor:
        """Decoder hidden states for token-flat input ids, see ``TransformerDecoder.forward_packed``.

        Args:
            input_ids: token ids of all sequences, shape ``(U_total,)``.
            decoder_context: boundaries and positions of the ids.
            encoder_states: packed encoder output, shape ``(T_total, hidden_size)``.
            encoder_context: boundaries of the encoder output.

        Returns:
            The decoder hidden states, shape ``(U_total, hidden_size)``.
        """
        if self.return_mems:
            raise NotImplementedError("forward_packed does not return the decoder memories of incremental decoding.")
        if (
            isinstance(self._embedding, TransformerEmbedding)
            and self._embedding.learn_positional_encodings
            and decoder_context.max_seqlen > self._embedding.max_sequence_length
        ):
            raise ValueError(
                f"Input sequence is longer than maximum allowed sequence length for positional encoding. "
                f"Got {decoder_context.max_seqlen} and {self._embedding.max_sequence_length}"
            )
        decoder_embeddings = self._embedding.forward_packed(input_ids, decoder_context.position_ids)
        return self._decoder.forward_packed(decoder_embeddings, decoder_context, encoder_states, encoder_context)

    @property
    def hidden_size(self):
        return self._hidden_size

    @property
    def vocab_size(self):
        return self._vocab_size

    @property
    def max_sequence_length(self):
        return self._max_sequence_length

    @property
    def embedding(self):
        return self._embedding

    @property
    def decoder(self):
        return self._decoder

    def input_example(self, max_batch=1, max_dim=256):
        """
        Generates input examples for tracing etc.
        Returns:
            A tuple of input examples.
        """
        sample = next(self.parameters())
        # ids must exist in the vocabulary and positions in the fixed positional table
        max_dim = min(max_dim, self._max_sequence_length)
        sz = (max_batch, max_dim)
        input_ids = torch.randint(low=0, high=self._vocab_size, size=sz, device=sample.device)
        encoder_mask = torch.randint(low=0, high=1, size=sz, device=sample.device)
        mem_size = [max_batch, self.num_states, max_dim - 1, self._hidden_size]
        decoder_mems = torch.rand(mem_size, device=sample.device)
        return tuple([input_ids, encoder_mask, self._embedding(input_ids), encoder_mask, decoder_mems])

    def _prepare_for_export(self, **kwargs):
        self._decoder.diagonal = None
        self.return_mems = True
        # rotary tables are constants in the exported graph and grow beyond their max_len in eager mode only,
        # so they cover every position the decoder supports before the example is traced
        sample = next(self.parameters())
        for module in self._decoder.modules():
            if isinstance(module, RotaryPositionalEncoding):
                module.extend_pe(self.max_sequence_length, sample.device, sample.dtype)
        super()._prepare_for_export(**kwargs)

    @property
    def output_types(self) -> Optional[Dict[str, NeuralType]]:
        if self.return_mems:
            return {"last_hidden_states": NeuralType(('B', 'D', 'T', 'D'), ChannelType())}
        else:
            return {"last_hidden_states": NeuralType(('B', 'T', 'D'), ChannelType())}


class TransformerDecoderNMAdapter(TransformerDecoderNM, adapter_mixins.AdapterModuleMixin):
    DECODER_TYPE: type = TransformerDecoderAdapter

    # Higher level forwarding
    def add_adapter(self, name: str, cfg: dict):
        cfg = self._update_adapter_cfg_input_dim(cfg)
        self._decoder.add_adapter(name, cfg)  # type: adapter_mixins.AdapterModuleMixin

    def is_adapter_available(self) -> bool:
        return self._decoder.is_adapter_available()  # type: adapter_mixins.AdapterModuleMixin

    def set_enabled_adapters(self, name: Optional[str] = None, enabled: bool = True):
        self._decoder.set_enabled_adapters(name=name, enabled=enabled)  # # type: adapter_mixins.AdapterModuleMixin

    def get_enabled_adapters(self) -> List[str]:
        names = set([])
        names.update(self._decoder.get_enabled_adapters())  # type: adapter_mixins.AdapterModuleMixin

        names = sorted(list(names))
        return names

    def _update_adapter_cfg_input_dim(self, cfg: DictConfig):
        cfg = adapter_utils.update_adapter_cfg_input_dim(self, cfg, module_dim=self._hidden_size)
        return cfg


"""
Register any additional information
"""
if adapter_mixins.get_registered_adapter(TransformerDecoderNM) is None:
    adapter_mixins.register_adapter(base_class=TransformerDecoderNM, adapter_class=TransformerDecoderNMAdapter)
