# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attention alignment supervision and causal streaming token timestamps.

Training targets map acoustic alignment positions to conditioning text keys.
Streaming timestamps observe the ordinary full-key attention probabilities and
retain token spans, incremental events, and optional frame records. Use
``build_token_timestamps`` to crop records to a waveform and
``save_token_timestamps`` to save them beside the audio.
"""

import copy
import json
import math
import operator
from collections.abc import Iterable, Mapping, Sequence
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from threading import local
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


@dataclass
class AttentionAlignmentTurn:
    """Output queries and text keys on the decoder's absolute, pre-shifted timeline.

    ``token_end_indices`` optionally gives exclusive word-span ends, with
    ``token_indices`` supplying the starts. Span targets supervise attention
    mass on the word, leaving its distribution among BPE keys unrestricted.
    An optional ``band_width`` adds Gaussian falloff outside that span and
    permits a soft forward prior using the same unnormalized band weights.
    ``observation_positions`` optionally includes unsupervised frames consumed
    by the causal readout before selecting ``query_positions`` for its output.
    """

    batch_index: int
    query_positions: torch.Tensor
    key_positions: torch.Tensor
    token_indices: torch.Tensor
    token_end_indices: torch.Tensor | None = None
    band_width: float | None = None
    language: str | None = None
    intermediate_positions: torch.Tensor | None = None
    observation_positions: torch.Tensor | None = None


@dataclass
class AttentionAlignmentGuidance:
    """No parameters or mutable loss accumulators are stored in this request.

    ``prior_strength=0`` preserves decoder outputs exactly while still computing
    the auxiliary loss. One is a soft text-band prior; intermediate values mix
    that prior with all ones. Heads not listed here always retain ordinary
    attention. ``heads=None`` supervises all heads. ``layers`` selects zero-based
    attention-layer ordinals, excluding intervening Mamba/MLP blocks. ``'middle'``
    selects ordinal ``num_attention_layers // 2``; ``None`` selects every layer.
    Optional look-back/look-ahead token counts give the soft band a flat local
    tolerance window before Gaussian falloff; causal visibility still applies.
    Word-span turns without a per-turn band width require a zero prior.
    """

    turns: list[AttentionAlignmentTurn]
    prior_strength: float = 0.0
    band_width: float = 1.0
    heads: tuple[int, ...] | None = (0,)
    query_chunk_size: int = 128
    layers: str | tuple[int, ...] | None = 'middle'
    look_back_tokens: int = 0
    look_ahead_tokens: int = 0

    def __post_init__(self):
        if not math.isfinite(self.prior_strength) or not 0 <= self.prior_strength <= 1:
            raise ValueError('prior_strength must be finite and in [0, 1]')
        if not math.isfinite(self.band_width) or self.band_width <= 0:
            raise ValueError('band_width must be finite and positive')
        if type(self.query_chunk_size) is not int or self.query_chunk_size < 1:
            raise ValueError('query_chunk_size must be a positive integer')
        for name in ('look_back_tokens', 'look_ahead_tokens'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        if self.heads is not None:
            self.heads = tuple(self.heads)
            if (
                not self.heads
                or any(type(head) is not int or head < 0 for head in self.heads)
                or len(set(self.heads)) != len(self.heads)
            ):
                raise ValueError('heads must be null or distinct nonnegative head indices')
        if isinstance(self.layers, str):
            if self.layers != 'middle':
                raise ValueError('layers must be middle, null or distinct nonnegative attention-layer indices')
        elif self.layers is not None:
            if not isinstance(self.layers, (list, tuple)):
                raise ValueError('layers must be middle, null or distinct nonnegative attention-layer indices')
            self.layers = tuple(self.layers)
            if (
                not self.layers
                or any(type(layer) is not int or layer < 0 for layer in self.layers)
                or len(set(self.layers)) != len(self.layers)
            ):
                raise ValueError('layers must be middle, null or distinct nonnegative attention-layer indices')

    def resolve_layers(self, num_attention_layers: int) -> tuple[int, ...]:
        """Resolve the selected ordinals against the decoder's actual attention count."""
        if type(num_attention_layers) is not int or num_attention_layers < 1:
            raise ValueError('Attention alignment requires at least one attention layer')
        if self.layers == 'middle':
            return (num_attention_layers // 2,)
        if self.layers is None:
            return tuple(range(num_attention_layers))
        if any(layer >= num_attention_layers for layer in self.layers):
            raise ValueError('An attention alignment layer index exceeds the decoder attention-layer count')
        return self.layers


@dataclass
class BlankAlignmentTargets:
    """Ordered native BPE spans and speech bounds on the physical query timeline.

    ``word_times`` retain native ASR speech bounds, before any convention that
    assigns inter-word pauses to neighboring words. Times count decoder positions;
    a query at ``q`` observes the interval ``[q, q + 1)``. Silence and word-boundary
    tolerance therefore use the same clock as the delayed audio queries.
    """

    word_spans: torch.Tensor
    word_times: torch.Tensor
    boundary_tolerance_frames: float = 1.0
    min_silence_frames: int = 3
    monotonic_loss_weight: float = 1.0

    def __post_init__(self):
        spans, times = self.word_spans, self.word_times
        if (
            not isinstance(spans, torch.Tensor)
            or spans.ndim != 2
            or spans.size(-1) != 2
            or spans.dtype not in (torch.int32, torch.int64)
            or torch.any(spans[:, 0] < 0)
            or torch.any(spans[:, 1] <= spans[:, 0])
            or torch.any(spans[1:, 0] < spans[:-1, 1])
        ):
            raise ValueError('Blank-alignment word spans must be ordered, disjoint, nonempty native text ranges')
        if (
            not isinstance(times, torch.Tensor)
            or times.shape != spans.shape
            or not times.is_floating_point()
            or not torch.isfinite(times).all()
            or torch.any(times[:, 1] <= times[:, 0])
        ):
            raise ValueError('Blank-alignment word times must be finite increasing speech bounds matching word spans')
        for name in ('boundary_tolerance_frames', 'monotonic_loss_weight'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f'Blank-alignment {name} must be finite and nonnegative')
        if type(self.min_silence_frames) is not int or self.min_silence_frames < 1:
            raise ValueError('Blank-alignment min_silence_frames must be a positive integer')


@dataclass
class AttentionReadoutRequest:
    """Native text occurrences to observe without changing synthesis attention."""

    turns: list[AttentionAlignmentTurn]
    detach_inputs: bool = True
    query_chunk_size: int = 128
    qk_adapters: tuple = ()
    use_attention_composition: bool = False
    composition_head_weights: tuple = ()
    composition_cache: dict | None = None
    text_context: torch.Tensor | None = None
    context_biases: torch.Tensor | None = None
    composition_path_weights: tuple = ()
    composition_layer_weights: tuple = ()
    encoder_cache: dict | None = None
    word_mask_widths: tuple = ()
    word_mask_spans: tuple = ()
    start_labels: tuple = ()
    blank_alignment: tuple = ()

    def __post_init__(self):
        if type(self.detach_inputs) is not bool:
            raise ValueError('detach_inputs must be a boolean')
        if type(self.query_chunk_size) is not int or self.query_chunk_size < 1:
            raise ValueError('query_chunk_size must be a positive integer')
        if not isinstance(self.qk_adapters, tuple):
            raise ValueError('qk_adapters must be a tuple of per-layer adapters')
        if type(self.use_attention_composition) is not bool:
            raise ValueError('use_attention_composition must be a boolean')
        if self.composition_cache is not None and not isinstance(self.composition_cache, dict):
            raise ValueError('composition_cache must be a dictionary or null')
        if self.encoder_cache is not None and not isinstance(self.encoder_cache, dict):
            raise ValueError('encoder_cache must be a dictionary or null')
        if not isinstance(self.blank_alignment, tuple) or (
            self.blank_alignment and len(self.blank_alignment) != len(self.turns)
        ):
            raise ValueError('Blank alignment must be empty or contain one target object per turn')
        for targets, turn in zip(self.blank_alignment, self.turns):
            if not isinstance(targets, BlankAlignmentTargets):
                raise ValueError('Blank alignment requires BlankAlignmentTargets objects')
            if torch.any(targets.word_spans[:, 1] > turn.key_positions.numel()):
                raise ValueError('Blank-alignment word spans exceed the native text count')
            if turn.query_positions.ndim != 1 or torch.any(turn.query_positions[1:] <= turn.query_positions[:-1]):
                raise ValueError('Blank-alignment queries must be in increasing physical order')
        if not isinstance(self.start_labels, tuple) or (
            self.start_labels and len(self.start_labels) != len(self.turns)
        ):
            raise ValueError('START labels must be empty or contain one tensor per turn')
        for labels, turn in zip(self.start_labels, self.turns):
            if (
                not isinstance(labels, torch.Tensor)
                or labels.dtype != torch.bool
                or labels.ndim != 1
                or labels.shape != turn.query_positions.shape
            ):
                raise ValueError('START labels must be boolean tensors matching supervised query rows')
        if not isinstance(self.word_mask_widths, tuple) or not isinstance(self.word_mask_spans, tuple):
            raise ValueError('Word-mask widths and spans must be tuples')
        if bool(self.word_mask_widths) != bool(self.word_mask_spans) or (
            self.word_mask_widths
            and (len(self.word_mask_widths) != len(self.turns) or len(self.word_mask_spans) != len(self.turns))
        ):
            raise ValueError('Word-mask widths and spans must be empty or contain one tensor per turn')
        for widths, spans, turn in zip(self.word_mask_widths, self.word_mask_spans, self.turns):
            if (
                not isinstance(widths, torch.Tensor)
                or widths.shape != turn.query_positions.shape
                or widths.ndim != 1
                or widths.dtype == torch.bool
                or widths.is_complex()
                or not torch.isfinite(widths).all()
                or not (widths > 0).all()
            ):
                raise ValueError('Word-mask widths must be finite positive tensors matching supervised query rows')
            if (
                not isinstance(spans, torch.Tensor)
                or spans.shape != (turn.query_positions.numel(), 2)
                or spans.dtype not in (torch.int32, torch.int64)
                or torch.any(spans[:, 0] < 0)
                or torch.any(spans[:, 1] <= spans[:, 0])
                or torch.any(spans[:, 1] > turn.key_positions.numel())
            ):
                raise ValueError('Word-mask spans must identify nonempty native text ranges for supervised query rows')


def collect_attention_readout(
    query,
    key,
    request,
    attention_mask=None,
    cache_position=None,
    sliding_window=None,
    layer_index=0,
    attended_values=None,
):
    """Return per-turn ``[heads, queries, text occurrences + blank]`` probabilities.

    The denominator includes every visible physical key. Only requested query
    rows are recomputed, in bounded chunks; no conversation-square map is saved.
    Detachment happens before Q/K arithmetic and blocks only auxiliary gradients.
    Optional residual adapters project queries and all physical keys in a
    separate alignment branch; repeated turns reuse the projected sample keys.
    Context adapters also consume native per-head attention outputs, before any prior.
    """
    if query.ndim != 4 or key.ndim != 4 or query.shape[:2] != key.shape[:2] or query.size(-1) != key.size(-1):
        raise ValueError('Expected expanded Q/K [batch, heads, queries/keys, head_dim]')
    if query.size(2) < 1 or key.size(2) < query.size(2):
        raise ValueError('Attention readout requires nonempty queries within the physical key cache')
    if attention_mask is not None and attention_mask.ndim not in (2, 4):
        raise ValueError('Attention readout requires a 2D padding or 4D attention mask')
    if sliding_window is not None and (type(sliding_window) is not int or sliding_window < 1):
        raise ValueError('sliding_window must be a positive integer or null')
    if request.detach_inputs:
        query, key = query.detach(), key.detach()
        if attended_values is not None:
            attended_values = attended_values.detach()
    adapter = None
    if request.qk_adapters:
        if type(layer_index) is not int or not 0 <= layer_index < len(request.qk_adapters):
            raise ValueError('Readout adapter index exceeds the attention-layer count')
        adapter = request.qk_adapters[layer_index]
        if adapter.use_attended_values and (attended_values is None or attended_values.shape != query.shape):
            raise ValueError('Context readout requires attended_values matching the query shape')
    projected_keys = {}
    positions = (
        torch.arange(key.size(2) - query.size(2), key.size(2), device=query.device)
        if cache_position is None
        else cache_position.to(query.device).reshape(-1)
    )
    if positions.numel() != query.size(2) or torch.any(positions < 0) or torch.any(positions[1:] <= positions[:-1]):
        raise ValueError('cache_position must identify each query in increasing physical order')
    heads = torch.arange(query.size(1), device=query.device)
    result = []
    for turn_index, turn in enumerate(request.turns):
        if type(turn.batch_index) is not int or not 0 <= turn.batch_index < query.size(0):
            raise ValueError('Attention readout batch index is out of range')
        if any(
            field.ndim != 1 or field.dtype not in (torch.int32, torch.int64)
            for field in (turn.query_positions, turn.key_positions)
        ):
            raise ValueError('Attention readout positions must be 1D integer tensors')
        observed = turn.query_positions if turn.observation_positions is None else turn.observation_positions
        if observed.ndim != 1 or observed.dtype not in (torch.int32, torch.int64):
            raise ValueError('Attention readout observations must be a 1D integer tensor')
        rows = observed.to(query.device).long()
        if torch.any(rows[1:] <= rows[:-1]):
            raise ValueError('Attention readout observations must be distinct and increasing')
        keys = turn.key_positions.to(query.device).long()
        if rows.ndim != 1 or keys.ndim != 1 or torch.any(keys < 0) or torch.any(keys >= key.size(2)):
            raise ValueError('Attention readout positions must be 1D and keys within the physical cache')
        if torch.any(keys[1:] <= keys[:-1]):
            raise ValueError('Attention readout text keys must be distinct and increasing')
        indices = torch.searchsorted(positions, rows)
        if torch.any(indices >= positions.numel()) or torch.any(
            positions[indices.clamp_max(positions.numel() - 1)] != rows
        ):
            raise ValueError('Attention readout queries are unavailable in this decoder call')
        packet = None
        if (
            request.use_attention_composition
            and adapter is None
            and (attention_mask is None or not attention_mask.requires_grad)
        ):
            with torch.no_grad():
                packet = _collect_attention_composition(
                    query.detach()[turn.batch_index],
                    key.detach()[turn.batch_index],
                    positions,
                    rows,
                    keys,
                    turn.intermediate_positions,
                    request,
                    turn_index,
                    layer_index,
                    attention_mask,
                    sliding_window,
                    query.new_zeros(query.size(1), 0, keys.numel() + 1).float(),
                )
        # Sharing is safe only when both original branches use exactly the same
        # query chunks. Adapters change the direct Q/K and require separate work.
        reuse = packet is not None and torch.equal(packet.queries, rows)
        cached_probabilities = []
        chunks = []
        for start in range(0, rows.numel(), request.query_chunk_size):
            selected = indices[start : start + request.query_chunk_size]
            absolute = rows[start : start + request.query_chunk_size]
            mask = (
                torch.ones(1, 1, key.size(2), dtype=torch.bool, device=query.device)
                if attention_mask is None
                else _select_attention_mask(attention_mask, turn.batch_index, heads, selected, key.size(2))
            )
            q, k = query[turn.batch_index].index_select(1, selected), key[turn.batch_index]
            if adapter is not None:
                cache_key = (
                    (turn.batch_index, adapter.language_index(turn.language))
                    if adapter.use_language_conditioning
                    else turn.batch_index
                )
                if cache_key not in projected_keys:
                    projected_keys[cache_key] = adapter.project_key(k, language=turn.language)
                context = (
                    attended_values[turn.batch_index].index_select(1, selected)
                    if adapter.use_attended_values
                    else None
                )
                q, k = adapter.project_query(q, context, language=turn.language), projected_keys[cache_key]
            args = (q, k, absolute, keys, mask, sliding_window)
            if reuse:
                with torch.no_grad():
                    cached = _shared_readout_probabilities(*args, packet.intermediate_positions)
                cached_probabilities.append(cached)
                evidence = (
                    _ReplayReadoutAttention.apply(*args, cached.direct)
                    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad)
                    else cached.direct
                )
            else:
                evidence = (
                    checkpoint(_attention_readout_chunk, *args, use_reentrant=False)
                    if (torch.is_grad_enabled() and (q.requires_grad or k.requires_grad))
                    else _attention_readout_chunk(*args)
                )
            if attention_mask is not None and attention_mask.ndim == 2:
                evidence = evidence * attention_mask[turn.batch_index, absolute].bool()[None, :, None]
            chunks.append(evidence)
        direct = torch.cat(chunks, dim=1) if chunks else query.new_zeros(query.size(1), 0, keys.numel() + 1).float()
        if packet is not None:
            # Create attached native views after the direct branches, matching
            # the original graph's BF16 key-gradient accumulation order.
            result.append(
                packet._replace(
                    direct=direct,
                    query=query[turn.batch_index],
                    key=key[turn.batch_index],
                    weights=request.composition_head_weights[turn_index][layer_index].to(query.device),
                    cached_probabilities=tuple(cached_probabilities),
                )
            )
        else:
            result.append(
                _collect_attention_composition(
                    query[turn.batch_index],
                    key[turn.batch_index],
                    positions,
                    rows,
                    keys,
                    turn.intermediate_positions,
                    request,
                    turn_index,
                    layer_index,
                    attention_mask,
                    sliding_window,
                    direct,
                )
                if request.use_attention_composition
                else direct
            )
    return tuple(result)


class AttentionReadout(nn.Module):
    """Fuse every backbone layer/head while preserving unavailable text mass."""

    def __init__(
        self,
        num_layers,
        num_heads,
        hidden_size=144,
        query_chunk_size=128,
        qk_adapters=False,
        head_dim=None,
        query_hidden_size=144,
        key_hidden_size=16,
        use_attended_values=False,
        use_language_conditioning=False,
        languages=(),
        use_attention_composition=False,
        use_context_conditioning=False,
        context_dim=None,
        context_hidden_size=32,
        composition_num_routes=4,
        readout_type='pointwise',
        encoder_layers=2,
        encoder_kernel_size=3,
        boundary_head=None,
    ):
        super().__init__()
        for name, value in (
            ('num_layers', num_layers),
            ('num_heads', num_heads),
            ('hidden_size', hidden_size),
            ('query_chunk_size', query_chunk_size),
            ('composition_num_routes', composition_num_routes),
            ('encoder_layers', encoder_layers),
            ('encoder_kernel_size', encoder_kernel_size),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if readout_type not in ('pointwise', 'causal_encoder'):
            raise ValueError('readout_type must be pointwise or causal_encoder')
        self.readout_type = readout_type
        self.encoder_receptive_field = encoder_layers * (encoder_kernel_size - 1)
        for name, value in (
            ('qk_adapters', qk_adapters),
            ('use_attended_values', use_attended_values),
            ('use_language_conditioning', use_language_conditioning),
            ('use_attention_composition', use_attention_composition),
            ('use_context_conditioning', use_context_conditioning),
        ):
            if type(value) is not bool:
                raise ValueError(f'{name} must be a boolean')
        if use_language_conditioning and not (use_attended_values or use_attention_composition):
            raise ValueError(
                'Language-conditioned readout requires use_attended_values=true or use_attention_composition=true'
            )
        self.use_language_conditioning = use_language_conditioning
        self.languages = _readout_languages(languages)
        if use_language_conditioning and not self.languages:
            raise ValueError('Language-conditioned readout requires at least one configured language')
        self.language_to_id = {language: index + 1 for index, language in enumerate(self.languages)}
        if qk_adapters or use_attended_values:
            for name, value in (
                ('head_dim', head_dim),
                ('query_hidden_size', query_hidden_size),
                ('key_hidden_size', key_hidden_size),
            ):
                if type(value) is not int or value < 1:
                    raise ValueError(f'{name} must be a positive integer with Q/K adapters')
        if use_attention_composition and num_layers < 2:
            raise ValueError('Attention composition requires at least two backbone attention layers')
        self.num_layers, self.num_heads = num_layers, num_heads
        self.use_attention_composition = use_attention_composition
        self.use_context_conditioning = use_context_conditioning
        self.composition_num_routes = composition_num_routes
        self.num_channels = num_layers * num_heads + (
            (num_layers - 1) * composition_num_routes if use_attention_composition else 0
        )
        self.query_chunk_size = query_chunk_size
        self.mixture_logits = nn.Parameter(torch.zeros(self.num_channels))
        self.down = nn.Linear(self.num_channels, hidden_size, bias=False)
        self.up = nn.Linear(hidden_size, 1, bias=False)
        nn.init.zeros_(self.up.weight)
        if readout_type == 'causal_encoder':
            self.encoder = nn.ModuleList(
                nn.ModuleDict(
                    dict(
                        norm=nn.LayerNorm(hidden_size),
                        context=nn.Linear(hidden_size, hidden_size, bias=False),
                        temporal=nn.Conv1d(hidden_size, hidden_size, encoder_kernel_size, groups=hidden_size),
                    )
                )
                for _ in range(encoder_layers)
            )
        self.log_temperature = nn.Parameter(torch.zeros(()))
        self.blank_bias = nn.Parameter(torch.zeros(()))
        self.qk_adapters = (
            nn.ModuleList(
                _AttentionReadoutQKAdapter(
                    num_heads,
                    head_dim,
                    query_hidden_size,
                    key_hidden_size,
                    use_attended_values=use_attended_values,
                    use_language_conditioning=use_language_conditioning,
                    languages=self.languages,
                )
                for _ in range(num_layers)
            )
            if qk_adapters or use_attended_values
            else nn.ModuleList()
        )
        if use_language_conditioning:
            self.language_mixture_logits = nn.Embedding(len(self.languages) + 1, self.num_channels)
            nn.init.zeros_(self.language_mixture_logits.weight)
        if use_attention_composition:
            self.composition_head_logits = nn.Parameter(torch.zeros(num_layers, 2, composition_num_routes, num_heads))
            if composition_num_routes > 1:
                nn.init.normal_(self.composition_head_logits, std=0.01)
            if num_layers > 2:
                self.composition_path_logits = nn.Parameter(torch.zeros(num_layers - 2, composition_num_routes))
                self.composition_layer_logits = nn.Parameter(
                    torch.zeros(num_layers - 2, composition_num_routes, num_layers - 1)
                )
            if use_language_conditioning:
                self.composition_language_logits = nn.Embedding(
                    len(self.languages) + 1, 2 * num_layers * composition_num_routes * num_heads
                )
                nn.init.zeros_(self.composition_language_logits.weight)
        if use_context_conditioning:
            for name, value in (('context_dim', context_dim), ('context_hidden_size', context_hidden_size)):
                if type(value) is not int or value < 1:
                    raise ValueError(f'{name} must be positive with context-conditioned readout')
            output_size = self.num_channels + (
                composition_num_routes * (2 * num_layers * num_heads + max(num_layers - 2, 0) * num_layers)
                if use_attention_composition
                else 0
            )
            self.context_down = nn.Linear(context_dim, context_hidden_size)
            self.context_up = nn.Linear(context_hidden_size, output_size, bias=False)
            nn.init.zeros_(self.context_up.weight)
        if boundary_head is not None and not isinstance(boundary_head, Mapping):
            raise ValueError('boundary_head must be a mapping or null')
        boundary_head = {} if boundary_head is None else dict(boundary_head)
        if boundary_head.keys() - {'enabled', 'projection_size', 'pos_weight', 'loss_weight'}:
            raise ValueError('Unknown boundary_head options')
        if type(boundary_head.get('enabled', False)) is not bool:
            raise ValueError('boundary_head.enabled must be a boolean')
        if type(boundary_head.get('projection_size', 128)) is not int or boundary_head.get('projection_size', 128) < 1:
            raise ValueError('boundary_head.projection_size must be a positive integer')
        for name, default in (('pos_weight', 3.0), ('loss_weight', 0.1)):
            value = boundary_head.get(name, default)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
                or (name == 'pos_weight' and value == 0)
            ):
                condition = 'positive' if name == 'pos_weight' else 'nonnegative'
                raise ValueError(f'boundary_head.{name} must be finite and {condition}')
        if boundary_head.get('enabled', False):
            from nemo.collections.tts.modules.nemotron_tts.v2.timestamp_head import TimestampHead

            self.boundary_head = TimestampHead(
                hidden_size,
                projection_size=boundary_head.get('projection_size', 128),
                pos_weight=boundary_head.get('pos_weight', 3.0),
            )

    def prepare_request(self, request):
        """Bind the registered alignment adapters without changing the caller's request."""
        if not self.qk_adapters and not self.use_attention_composition and not self.use_context_conditioning:
            return request
        context = None
        if self.use_context_conditioning:
            context = request.text_context
            if (
                not isinstance(context, torch.Tensor)
                or context.ndim != 2
                or context.size(-1) != self.context_down.in_features
            ):
                raise ValueError(
                    'Context-conditioned readout requires pooled context text embeddings [batch, embedding]'
                )
            if any(turn.batch_index >= context.size(0) for turn in request.turns):
                raise ValueError('Context text embeddings must cover every requested conditional batch row')
            if request.detach_inputs:
                context = context.detach()
            with torch.autocast(device_type=context.device.type, enabled=False):
                hidden = F.silu(
                    F.linear(context.float(), self.context_down.weight.float(), self.context_down.bias.float())
                )
                context = F.linear(hidden, self.context_up.weight.float())
        weights, paths, layers = [], [], []
        if self.use_attention_composition:
            for turn in request.turns:
                logits = self.composition_head_logits.float()
                if self.use_language_conditioning:
                    logits = logits + self.composition_language_logits.weight[
                        self.language_index(turn.language)
                    ].float().reshape_as(logits)
                if context is not None:
                    offset = self.num_channels
                    logits = logits + context[turn.batch_index, offset : offset + logits.numel()].reshape_as(logits)
                weights.append(logits.softmax(-1))
                if self.num_layers > 2:
                    path = self.composition_path_logits.float()
                    layer = self.composition_layer_logits.float()
                    if context is not None:
                        offset = self.num_channels + logits.numel()
                        path = path + context[turn.batch_index, offset : offset + path.numel()].reshape_as(path)
                        layer = layer + context[turn.batch_index, offset + path.numel() :].reshape_as(layer)
                    paths.append(path.sigmoid())
                    layers.append(
                        tuple(layer[index, :, : index + 2].softmax(-1) for index in range(self.num_layers - 2))
                    )
        return replace(
            request,
            qk_adapters=tuple(self.qk_adapters),
            use_attention_composition=self.use_attention_composition,
            composition_head_weights=tuple(weights),
            context_biases=context,
            composition_path_weights=tuple(paths),
            composition_layer_weights=tuple(layers),
        )

    def language_index(self, language):
        """Resolve a configured language code, falling back to the shared unknown row."""
        return _readout_language_index(language, self.language_to_id)

    def forward(self, features, request=None, return_features=False):
        """Fuse attention, optionally returning causal posterior-pooled hidden states."""
        if self.use_context_conditioning and (request is None or request.context_biases is None):
            raise ValueError('Prepare a context-conditioned request before readout fusion')
        if (
            (self.use_language_conditioning or self.use_context_conditioning)
            and request is not None
            and len(request.turns) != len(features)
        ):
            raise ValueError('Each conditioned readout turn requires one feature matrix')
        outputs, pooled_outputs = [], []
        for index, evidence in enumerate(features):
            if self.use_attention_composition:
                evidence = self._compose_turn(evidence, request, index)
            if evidence.ndim != 3 or evidence.size(0) != self.num_channels:
                raise ValueError('Readout evidence must have shape [layers * heads, queries, text + blank]')
            turn = request.turns[index] if request is not None else None
            language_index = self.language_index(turn.language) if self.use_language_conditioning and turn else 0
            context = (
                request.context_biases[turn.batch_index, : self.num_channels]
                if self.use_context_conditioning
                else None
            )
            if self.readout_type == 'causal_encoder':
                values = self._encode_turn(
                    evidence,
                    turn,
                    request.encoder_cache if request else None,
                    language_index,
                    context,
                    return_features,
                )
            else:
                chunks = []
                for start in range(0, evidence.size(1), self.query_chunk_size):
                    rows = evidence[:, start : start + self.query_chunk_size]
                    use_checkpoint = torch.is_grad_enabled() and (
                        rows.requires_grad or any(parameter.requires_grad for parameter in self.parameters())
                    )
                    chunks.append(
                        checkpoint(
                            self._fuse_chunk, rows, language_index, context, None, return_features, use_reentrant=False
                        )
                        if use_checkpoint
                        else self._fuse_chunk(rows, language_index, context, return_features=return_features)
                    )
                values = self._concatenate_chunks(chunks, evidence, return_features)
            if return_features:
                values, pooled = values
                pooled_outputs.append(self._select_queries(pooled, turn))
            outputs.append(self._select_queries(values, turn))
        return (tuple(outputs), tuple(pooled_outputs)) if return_features else tuple(outputs)

    def _concatenate_chunks(self, chunks, evidence, return_features):
        if chunks:
            return tuple(torch.cat(parts) for parts in zip(*chunks)) if return_features else torch.cat(chunks)
        empty = evidence.new_zeros(0, evidence.size(-1)).float()
        if return_features:
            return empty, evidence.new_zeros(0, self.down.out_features).float()
        return empty

    @staticmethod
    def _select_queries(values, turn):
        if turn is None or turn.observation_positions is None:
            return values
        observed = turn.observation_positions.to(values.device)
        queries = turn.query_positions.to(values.device)
        indices = torch.searchsorted(observed, queries)
        if observed.numel() != values.size(0) or (queries.numel() and not observed.numel()):
            raise ValueError('Readout observations must cover every output query')
        if torch.any(indices >= observed.numel()) or torch.any(
            observed[indices.clamp_max(observed.numel() - 1)] != queries
        ):
            raise ValueError('Readout observations must cover every output query')
        return values.index_select(0, indices)

    def _encode_turn(self, evidence, turn, cache, language_index, context, return_features=False):
        """Advance a causal encoder on physical positions, retaining only its receptive field."""
        positions = (
            torch.arange(evidence.size(1), device=evidence.device)
            if turn is None
            else (turn.query_positions if turn.observation_positions is None else turn.observation_positions).to(
                evidence.device
            )
        )
        if (
            positions.numel() != evidence.size(1)
            or torch.any(positions < 0)
            or torch.any(positions[1:] <= positions[:-1])
        ):
            raise ValueError('Causal readout observations must identify each frame in increasing physical order')
        if not positions.numel():
            return self._concatenate_chunks([], evidence, return_features)
        keys = (
            torch.arange(evidence.size(-1) - 1, device=evidence.device)
            if turn is None
            else turn.key_positions.to(evidence.device)
        )
        if keys.numel() + 1 != evidence.size(-1):
            raise ValueError('Causal readout text keys must match its evidence columns')
        cache_key, cached = None, None
        if cache is not None:
            if torch.is_grad_enabled():
                raise ValueError('Streaming encoder caches require inference without gradients')
            cache_key = (turn.batch_index, int(keys[0]) if keys.numel() else -1)
            cached = cache.get(cache_key)
        history = evidence[:, :0]
        history_positions = positions[:0]
        if cached is not None:
            if positions[0] <= cached['last_position']:
                raise ValueError('Causal readout observations must follow the cached positions')
            previous_keys, previous_values = cached['keys'].to(keys.device), cached['values'].to(evidence.device)
            matches = torch.searchsorted(keys, previous_keys)
            valid = matches < keys.numel()
            if keys.numel():
                valid &= keys[matches.clamp_max(keys.numel() - 1)] == previous_keys
            history = evidence.new_zeros(evidence.size(0), previous_values.size(1), evidence.size(-1))
            history[..., -1] = previous_values[..., -1]
            history = history.index_copy(2, matches[valid], previous_values[..., :-1][..., valid])
            history_positions = cached['positions'].to(positions.device)
        receptive = self.encoder_receptive_field
        chunks, start = [], 0
        while start < positions.numel():
            end = int(torch.searchsorted(positions, positions[start] + self.query_chunk_size))
            origin = positions[start] - receptive
            absolute = torch.cat((history_positions, positions[start:end]))
            values = torch.cat((history, evidence[:, start:end]), dim=1)
            available = absolute >= origin
            length = int(positions[end - 1] - origin + 1)
            dense = evidence.new_zeros(evidence.size(0), length, evidence.size(-1)).index_copy(
                1, (absolute[available] - origin).long(), values[:, available]
            )
            physical = torch.arange(length, device=evidence.device) + origin
            visible = (
                torch.cat(
                    (keys[None] <= physical[:, None], torch.ones(length, 1, device=evidence.device, dtype=torch.bool)),
                    dim=-1,
                )
                & (dense.sum(0).sum(-1) > 0)[:, None]
            )
            use_checkpoint = torch.is_grad_enabled() and (
                dense.requires_grad or any(parameter.requires_grad for parameter in self.parameters())
            )
            probabilities = (
                checkpoint(
                    self._fuse_chunk, dense, language_index, context, visible, return_features, use_reentrant=False
                )
                if use_checkpoint
                else self._fuse_chunk(dense, language_index, context, visible, return_features)
            )
            rows = (positions[start:end] - origin).long()
            chunks.append(
                tuple(part.index_select(0, rows) for part in probabilities)
                if return_features
                else probabilities.index_select(0, rows)
            )
            history = dense[:, -receptive:] if receptive else dense[:, :0]
            history_positions = torch.arange(
                positions[end - 1] + 1 - history.size(1), positions[end - 1] + 1, device=positions.device
            )
            start = end
        if cache is not None:
            cache[cache_key] = dict(
                keys=keys.detach(),
                positions=history_positions.detach(),
                values=history.detach(),
                last_position=positions[-1].detach(),
            )
        return self._concatenate_chunks(chunks, evidence, return_features)

    def _compose_turn(self, layers, request, turn_index):
        """Compose ordered native position-attention paths through phoneme input rows."""
        if len(layers) != self.num_layers or any(
            not isinstance(layer, _AttentionCompositionFeatures) for layer in layers
        ):
            raise ValueError('Attention composition requires one native evidence packet per backbone layer')
        first = layers[0]
        cached = None
        cache = request.composition_cache if request is not None else None
        if cache is not None:
            if torch.is_grad_enabled():
                raise ValueError('Streaming composition caches require inference without gradients')
            turn = request.turns[turn_index]
            cache_key = (turn.batch_index, int(turn.key_positions[0]) if turn.key_positions.numel() else -1)
            language = self.language_index(turn.language)
            cached = cache.get(cache_key)
            if cached is None or cached['language'] != language or cached.get('routes') != self.composition_num_routes:
                cached = dict(language=language, routes=self.composition_num_routes, layers=[None] * self.num_layers)
                cache[cache_key] = cached
        previous, composed = [], []
        for index, packet in enumerate(layers):
            if index:
                if index == 1:
                    lower = previous[0]
                else:
                    weights = (
                        request.composition_layer_weights[turn_index][index - 2]
                        if request is not None and request.composition_layer_weights
                        else self.composition_layer_logits[index - 2, :, :index].float().softmax(-1)
                    )
                    lower = sum(weights[:, ordinal, None, None] * values for ordinal, values in enumerate(previous))
                gate = None
                if index + 1 < self.num_layers:
                    gate = (
                        request.composition_path_weights[turn_index][index - 1]
                        if request is not None and request.composition_path_weights
                        else self.composition_path_logits[index - 1].float().sigmoid()
                    )
            else:
                lower, gate = None, None
            routes, indirect = self._composition_routes(packet, lower, gate)
            if index:
                composed.append(indirect)
                if index + 1 == self.num_layers:
                    continue
            pmap = _cached_composition_rows(
                cached['layers'][index] if cached is not None else None,
                first.intermediate_positions,
                first.text_positions,
                routes,
            )
            if packet.queries.numel() and first.intermediate_positions.numel():
                selected = torch.searchsorted(packet.queries, first.intermediate_positions)
                available = selected < packet.queries.numel()
                available &= (
                    packet.queries[selected.clamp_max(packet.queries.numel() - 1)] == first.intermediate_positions
                )
                positions = torch.nonzero(available, as_tuple=False).flatten()
                pmap = pmap.index_copy(1, positions, routes.index_select(1, selected[available]))
            previous.append(pmap)
            if cached is not None:
                cached['layers'][index] = (
                    first.intermediate_positions.detach(),
                    first.text_positions.detach(),
                    pmap.detach(),
                )
        return torch.cat([packet.direct for packet in layers] + composed, dim=0)

    def _composition_routes(self, packet, lower, gate):
        routes, composed = [], []
        indices = torch.searchsorted(packet.positions, packet.queries)
        heads = torch.arange(packet.query.size(0), device=packet.query.device)
        starts = range(0, packet.queries.numel(), self.query_chunk_size)
        reuse = bool(packet.cached_probabilities) and len(packet.cached_probabilities) == len(starts)
        if reuse:
            reuse = all(
                cached.direct.size(1) == min(self.query_chunk_size, packet.queries.numel() - start)
                for cached, start in zip(packet.cached_probabilities, starts)
            )
        for start in range(0, packet.queries.numel(), self.query_chunk_size):
            end = start + self.query_chunk_size
            selected, absolute = indices[start:end], packet.queries[start:end]
            mask = (
                torch.ones(1, 1, packet.key.size(1), dtype=torch.bool, device=packet.query.device)
                if packet.attention_mask is None
                else _select_attention_mask(
                    packet.attention_mask, packet.batch_index, heads, selected, packet.key.size(1)
                )
            )
            audio = packet.audio_indices[(packet.audio_indices >= start) & (packet.audio_indices < end)] - start
            valid = (
                packet.attention_mask[packet.batch_index, absolute].bool()
                if packet.attention_mask is not None and packet.attention_mask.ndim == 2
                else torch.ones(absolute.numel(), device=absolute.device, dtype=torch.bool)
            )
            args = (
                packet.query.index_select(1, selected),
                packet.key,
                absolute,
                packet.text_positions,
                packet.intermediate_positions,
                mask,
                packet.sliding_window,
                packet.weights,
                lower,
                gate,
                audio,
                valid,
            )
            if reuse:
                cached = packet.cached_probabilities[start // self.query_chunk_size]
                values = (
                    _ReplayCompositionAttention.apply(*args, cached)
                    if torch.is_grad_enabled() and (args[0].requires_grad or args[1].requires_grad)
                    else _composition_from_probabilities(cached, *args[7:])
                )
            else:
                values = (
                    checkpoint(_attention_composition_chunk, *args, use_reentrant=False)
                    if torch.is_grad_enabled()
                    and any(isinstance(value, torch.Tensor) and value.requires_grad for value in args)
                    else _attention_composition_chunk(*args)
                )
            routes.append(values[0])
            if lower is not None:
                composed.append(values[1])
        return (
            (
                torch.cat(routes, dim=1)
                if routes
                else packet.query.new_zeros(self.composition_num_routes, 0, packet.text_positions.numel()).float()
            ),
            (
                torch.cat(composed, dim=1)
                if composed
                else packet.query.new_zeros(self.composition_num_routes, 0, packet.text_positions.numel() + 1).float()
            ),
        )

    def _fuse_chunk(self, evidence, language_index=0, context=None, visible=None, return_features=False):
        with torch.autocast(device_type=evidence.device.type, enabled=False):
            evidence = evidence.float()
            if visible is None:
                visible = evidence.sum(0) > 0
            logits = self.mixture_logits.float()
            if self.use_language_conditioning:
                logits = logits + self.language_mixture_logits.weight[language_index].float()
            if context is not None:
                logits = logits + context.float()
            mixture = (logits.softmax(0)[:, None, None] * evidence).sum(0)
            values = F.layer_norm(evidence.permute(1, 2, 0), (self.num_channels,))
            hidden = F.silu(F.linear(values, self.down.weight.float()))
            if self.readout_type == 'causal_encoder':
                conditioning = logits - self.mixture_logits.float()
                hidden = (hidden + F.linear(conditioning, self.down.weight.float())) * visible[..., None]
                for block in self.encoder:
                    norm = block['norm']
                    normalized = F.layer_norm(hidden, (hidden.size(-1),), norm.weight.float(), norm.bias.float())
                    pooled = (normalized * visible[..., None]).sum(1) / visible.sum(1).clamp_min(1)[:, None]
                    normalized = normalized + F.linear(pooled, block['context'].weight.float())[:, None]
                    normalized = normalized.masked_fill(~visible[..., None], 0.0).permute(1, 2, 0)
                    conv = block['temporal']
                    update = F.conv1d(
                        F.pad(normalized, (conv.kernel_size[0] - 1, 0)),
                        conv.weight.float(),
                        conv.bias.float(),
                        groups=conv.groups,
                    ).permute(2, 0, 1)
                    hidden = (hidden + F.silu(update)) * visible[..., None]
            residual = F.linear(hidden, self.up.weight.float()).squeeze(-1)
            floor = 1e-6 if self.readout_type == 'causal_encoder' else torch.finfo(torch.float32).tiny
            scores = mixture.clamp_min(floor).log()
            scores = scores / self.log_temperature.float().clamp(-2.3, 2.3).exp() + residual
            scores = torch.cat((scores[:, :-1], scores[:, -1:] + self.blank_bias.float()), dim=-1)
            valid = visible.any(-1, keepdim=True)
            scores = scores.masked_fill(~visible, -torch.inf).masked_fill(~valid, 0.0)
            probabilities = scores.softmax(-1).masked_fill(~visible, 0.0)
            if return_features:
                return probabilities, (hidden * probabilities[..., None]).sum(1)
            return probabilities


def attention_readout_loss(probabilities, request):
    """Word-span, soft word-band, or blank-aware ordered-alignment loss."""
    if len(probabilities) != len(request.turns):
        raise ValueError('Each readout turn requires one probability matrix')
    if request.blank_alignment:
        return _blank_alignment_loss(probabilities, request)
    prototype = probabilities[0] if probabilities else torch.zeros(())
    total, count, correct, text_mass = (prototype.sum() * 0.0 for _ in range(4))
    for turn_index, (values, turn) in enumerate(zip(probabilities, request.turns)):
        starts = turn.token_indices.to(values.device).long()
        ends = starts + 1 if turn.token_end_indices is None else turn.token_end_indices.to(values.device).long()
        if values.ndim != 2 or values.shape != (starts.numel(), turn.key_positions.numel() + 1):
            raise ValueError('Readout probabilities must match requested query and text counts')
        if torch.any(starts < 0) or torch.any(ends <= starts) or torch.any(ends >= values.size(-1)):
            raise ValueError('Readout targets must identify nonempty native text spans')
        indices = torch.arange(values.size(-1) - 1, device=values.device)[None]
        spans = (indices >= starts[:, None]) & (indices < ends[:, None])
        if request.word_mask_widths:
            loss_spans = request.word_mask_spans[turn_index].to(device=values.device)
            weights = _word_span_log_weights(
                indices, loss_spans[:, 0], loss_spans[:, 1], request.word_mask_widths[turn_index]
            ).exp()
            mass = (values[:, :-1] * weights).sum(-1)
        else:
            mass = (values[:, :-1] * spans).sum(-1)
        causal = turn.key_positions.to(values.device)[None] <= turn.query_positions.to(values.device)[:, None]
        valid = (values.sum(-1) > 0) & (causal & spans).any(-1)
        total = total - mass.clamp_min(torch.finfo(torch.float32).tiny).log().masked_fill(~valid, 0.0).sum()
        predicted = values.argmax(-1)
        correct = correct + ((predicted >= starts) & (predicted < ends) & valid).sum()
        text_mass = text_mass + values[:, :-1].sum(-1).masked_fill(~valid, 0.0).sum()
        count = count + valid.sum()
    denominator = count.clamp_min(1)
    return total / denominator, dict(
        valid_frames=count.detach(),
        accuracy=(correct / denominator).detach(),
        text_mass=(text_mass / denominator).detach(),
    )


def build_blank_alignment_targets(turn, targets):
    """Build allowed word/blank masks and unambiguous labels for speech frames.

    Labels are blank=0, ordered word occurrences=1..N, and -100 near uncertain
    boundaries. Short pauses accept either blank or the preceding word. A long
    pause's interior receives a positive blank target after guarding speech ends.
    """
    positions = turn.query_positions
    times = targets.word_times.to(device=positions.device, dtype=torch.float64)
    rows, words = positions.numel(), times.size(0)
    centers = positions.double()[:, None] + 0.5
    tolerance = targets.boundary_tolerance_frames
    if not words or not rows:
        blank = torch.ones(rows, device=positions.device, dtype=torch.bool)
        return dict(
            word_mask=torch.zeros(rows, words, device=positions.device, dtype=torch.bool),
            blank_mask=blank,
            confident_blank=blank,
            frame_targets=torch.zeros(rows, device=positions.device, dtype=torch.long),
        )
    starts, ends = times[:, 0], times[:, 1]
    word_mask = (centers >= starts - tolerance) & (centers < ends + tolerance)
    interiors = (centers >= starts + tolerance) & (centers < ends - tolerance)
    left = torch.cat((positions[:1].double(), ends))
    right = torch.cat((starts, positions[-1:].double() + 1))
    left_guard = torch.full_like(left, tolerance)
    left_guard[0] = 0
    right_guard = torch.full_like(right, tolerance)
    right_guard[-1] = 0
    gaps = (centers >= left) & (centers < right)
    long_gaps = right - left >= targets.min_silence_frames
    confident_blank = (gaps & long_gaps[None] & (centers >= left + left_guard) & (centers < right - right_guard)).any(
        -1
    )
    short_gap = (gaps & ~long_gaps[None]).any(-1)
    owner = torch.searchsorted(starts.contiguous(), centers[:, 0], right=True).sub(1).clamp(0, words - 1)
    word_mask |= short_gap[:, None] & F.one_hot(owner, words).bool()
    word_mask &= ~confident_blank[:, None]
    labels = torch.full((rows,), -100, device=positions.device, dtype=torch.long)
    confident_word = interiors.any(-1) & ~confident_blank
    labels[confident_word] = interiors.long().argmax(-1)[confident_word] + 1
    labels[confident_blank] = 0
    return dict(
        word_mask=word_mask, blank_mask=~interiors.any(-1), confident_blank=confident_blank, frame_targets=labels
    )


def apply_attention_alignment(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    ordinary_output: torch.Tensor,
    guidance: AttentionAlignmentGuidance,
    attention_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Guide selected heads without retaining a conversation-square matrix.

    Q/K/V and ordinary output have shape ``[B,H,T,D]``; grouped K/V must have
    already been repeated to the query head count. Cached decoding is deliberately
    unsupported: this teacher is only available for complete training/validation
    examples. Chunk-level non-reentrant checkpointing bounds retained attention
    probabilities while preserving gradients through the guidance and prior.
    """
    if query.ndim != 4 or key.shape != value.shape or ordinary_output.shape != query.shape:
        raise ValueError('Expected Q/K/V and attention output [B,H,T,D]')
    if key.shape[:2] != query.shape[:2] or key.size(-1) != query.size(-1):
        raise ValueError('Attention guidance requires expanded K/V with matching query heads')
    if key.size(2) != query.size(2):
        raise ValueError('Attention guidance does not support cached decoding')
    if attention_mask is not None and attention_mask.ndim not in (2, 4):
        raise ValueError('Attention guidance requires a 2D padding or 4D attention mask')
    if guidance.prior_strength and any(
        turn.token_end_indices is not None and turn.band_width is None for turn in guidance.turns
    ):
        raise ValueError('Word-span attention supervision requires prior_strength=0')

    batch_size, num_heads, query_length, _ = query.shape
    head_indices = tuple(range(num_heads)) if guidance.heads is None else guidance.heads
    if any(head >= num_heads for head in head_indices):
        raise ValueError('An attention alignment head index exceeds the decoder head count')
    selected_heads = torch.tensor(head_indices, device=query.device, dtype=torch.long)
    # Retain the original tensor and arithmetic exactly when the prior is off.
    output = ordinary_output.clone() if guidance.prior_strength else ordinary_output
    loss_sum = query.float().sum() * 0.0 + key.float().sum() * 0.0
    count = 0
    seen_queries = set()
    for turn in guidance.turns:
        query_positions = _validate_turn(turn, query, query_length, batch_size)
        if not turn.query_positions.numel() or not turn.key_positions.numel():
            continue
        positions = turn.query_positions.detach().long()
        keys = turn.key_positions.detach().long()
        centers = turn.token_indices.detach().long()
        ends = None if turn.token_end_indices is None else turn.token_end_indices.detach().long()
        target_exists = (centers >= 0) & (centers < keys.numel())
        center_keys = keys[centers.clamp(0, keys.numel() - 1)]
        target_exists = target_exists & (center_keys <= positions)
        if attention_mask is not None and attention_mask.ndim == 2:
            target_exists = target_exists & attention_mask[turn.batch_index, positions].bool()
        # Validate overlapping output spans once, outside checkpointed arithmetic.
        for position in query_positions:
            identity = (turn.batch_index, position)
            if identity in seen_queries:
                raise ValueError('Attention alignment query spans must not overlap')
            seen_queries.add(identity)
        if attention_mask is not None and ends is None:
            center_mask = _select_center_mask(attention_mask, turn.batch_index, selected_heads, positions, center_keys)
            target_exists = target_exists & _mask_visibility(center_mask).all(dim=0)
        positions = positions[target_exists]
        centers = centers[target_exists]
        if ends is not None:
            ends = ends[target_exists]
        if not positions.numel():
            continue
        selected_query = query[turn.batch_index].index_select(0, selected_heads)
        selected_key = key[turn.batch_index].index_select(0, selected_heads)
        selected_value = value[turn.batch_index].index_select(0, selected_heads)
        selected_ordinary = (
            ordinary_output[turn.batch_index].index_select(0, selected_heads)
            if turn.band_width is not None and guidance.prior_strength
            else None
        )
        word_band_key_map = None
        if (
            ends is not None
            and turn.band_width is not None
            and not guidance.prior_strength
            and _can_fuse_word_band(query, key, attention_mask)
        ):
            word_band_key_map = _make_word_band_key_map(keys, key.size(2))
        for start in range(0, positions.numel(), guidance.query_chunk_size):
            rows = positions[start : start + guidance.query_chunk_size]
            row_centers = centers[start : start + guidance.query_chunk_size]
            q = selected_query.index_select(1, rows)
            if attention_mask is None:
                # Keep checkpoint inputs compact; the causal query axis is
                # reconstructed inside the chunk rather than retained per row.
                mask = torch.ones((1, 1, key.size(2)), device=q.device, dtype=torch.bool)
            else:
                mask = _select_attention_mask(attention_mask, turn.batch_index, selected_heads, rows, key.size(2))
            args = (
                q,
                selected_key,
                selected_value,
                rows,
                keys,
                row_centers,
                mask,
                guidance.prior_strength,
                guidance.band_width,
                dropout_p,
                guidance.look_back_tokens,
                guidance.look_ahead_tokens,
            )
            if ends is not None:
                args += (ends[start : start + guidance.query_chunk_size],)
                if turn.band_width is not None:
                    ordinary_chunk = None if selected_ordinary is None else selected_ordinary.index_select(1, rows)
                    args += (turn.band_width, ordinary_chunk, word_band_key_map)
            if (
                word_band_key_map is None
                and torch.is_grad_enabled()
                and any(tensor.requires_grad for tensor in (q, selected_key, selected_value))
            ):
                result = checkpoint(_alignment_chunk, *args, use_reentrant=False)
            else:
                result = _alignment_chunk(*args)
            chunk_loss, guided_output = result[:2]
            loss_sum = loss_sum + chunk_loss
            if ends is None:
                count += len(head_indices) * rows.numel()
            else:
                count += guided_output if turn.band_width is None else result[2]
            if guidance.prior_strength:
                output[turn.batch_index, selected_heads[:, None], rows[None, :], :] = guided_output
    return output, loss_sum / (count.clamp_min(1) if isinstance(count, torch.Tensor) else max(count, 1))


class AttentionTimestampTracker:
    """Convert streaming attention into timestamp records and incremental events.

    Args:
        confirmation_frames: Consecutive frames confirming a new position. One
            confirms the first observed frame. Short forward runs are retained
            as ``short_evidence`` when this value is greater than one.
        min_confidence: Minimum probability of the selected visible text key,
            measured in the original full-key attention distribution.
        min_text_mass: Minimum attention mass on registered visible text keys.
        min_margin: Minimum selected-key probability minus the strongest other
            visible key. Zero disables this gate in monotonic mode, permitting
            weak positions recovered from the sequence posterior.
        method: Causal forward-only posterior path, ``monotonic``.
        force_progress: Permit approximate forward progress when attention has
            left the current position. Forced portions have zero confidence.
        progress_threshold: Relative support decay needed to escape a stall.
        skip_penalty: Log-score cost per skipped text occurrence. Skips allow
            zero-evidence positions to stay unaligned instead of stalling.
        record_frames: Enqueue one instantaneous alignment record per observed
            audio query for ``drain_frames``. Drain this queue regularly.
        blank_threshold: Minimum explicit blank probability to hold alignment
            progress during silence. ``None`` preserves text-only decoding.

    ``update`` returns newly generated events and also enqueues them for
    ``drain_events``. Clients should use either delivery mechanism, not both.
    Drain the event queue regularly during long streams. Only aggregated spans,
    one current span and input-position metadata are retained. Events are
    returned on every update, without buffering future audio or attention frames.
    """

    def __init__(
        self,
        confirmation_frames: int = 2,
        min_confidence: float = 0.0,
        min_text_mass: float = 0.0,
        min_margin: float = 0.0,
        method: str = 'monotonic',
        force_progress: bool = True,
        progress_threshold: float = 0.5,
        skip_penalty: float = 6.0,
        record_frames: bool = False,
        blank_threshold: float | None = None,
    ) -> None:
        self.confirmation_frames = _index(confirmation_frames, 'confirmation_frames', minimum=1)
        self.min_confidence = _probability_setting(min_confidence, 'min_confidence')
        self.min_text_mass = _probability_setting(min_text_mass, 'min_text_mass')
        self.min_margin = _probability_setting(min_margin, 'min_margin')
        if method != 'monotonic':
            raise ValueError('method must be monotonic')
        self.method = method
        if not isinstance(force_progress, bool):
            raise ValueError('force_progress must be a boolean')
        self.force_progress = force_progress
        self.progress_threshold = _probability_setting(progress_threshold, 'progress_threshold')
        self.skip_penalty = _nonnegative_setting(skip_penalty, 'skip_penalty')
        if not isinstance(record_frames, bool):
            raise ValueError('record_frames must be a boolean')
        self.record_frames = record_frames
        self._path_decoder = StreamingAttentionPathDecoder(
            skip_penalty=self.skip_penalty,
            force_progress=self.force_progress,
            progress_threshold=self.progress_threshold,
            min_confidence=self.min_confidence,
            min_text_mass=self.min_text_mass,
            min_margin=self.min_margin,
            blank_threshold=blank_threshold,
        )
        self._tokens = {}
        self._current = None
        self._last_end = None
        self._input_end = None
        self._duration = None
        self._events = []
        self._next_span_id = 0
        self._frames = []
        self._next_frame_index = 0

    def register_token(self, token_index: int, token_id: int, token: str | None = None) -> None:
        """Register one input occurrence, preserving adjacent repeated token IDs."""
        self._require_open()
        token_index = _index(token_index, 'token_index')
        token_id = _index(token_id, 'token_id')
        if token is not None and not isinstance(token, str):
            raise ValueError('token must be a string or None')
        previous = self._tokens.get(token_index)
        if previous is not None:
            if previous['token_id'] != token_id or (token is not None and previous['token'] not in (None, token)):
                raise ValueError('A registered token position cannot change its identity')
            if token is not None:
                previous['token'] = token
            return
        self._tokens[token_index] = {
            'token_id': token_id,
            'token': token,
            'spans': [],
            'observed_frames': 0,
            'posterior_support': 0.0,
            'max_probability': 0.0,
            'candidate_frames': 0,
        }

    def update(
        self,
        probabilities: Iterable[float],
        *,
        start: float,
        end: float,
        token_indices: Iterable[int] | None = None,
        blank_probability: float | None = None,
    ) -> list[dict]:
        """Observe one query covering ``[start, end)`` on the audio clock.

        ``token_indices`` maps probabilities to registered input positions. When
        omitted, probabilities must cover every registered position in sorted
        order. Explicit unregistered positions are ignored, so unseen future text
        cannot receive a timestamp. Callers must omit padded/context queries and
        clip a partial final frame before feeding it. Zero-length intervals are
        ignored. Gaps and invalid/insufficient evidence never extend a label.
        """
        self._require_open()
        start, end = _time(start, 'start'), _time(end, 'end')
        if end < start:
            raise ValueError('end must be >= start')
        if self._input_end is not None and start < self._input_end - 1e-9:
            raise ValueError('Audio intervals must be nonoverlapping and ordered')
        try:
            values = [float(value) for value in probabilities]
        except (TypeError, ValueError, OverflowError):
            raise ValueError('probabilities must be a one-dimensional iterable of numeric values') from None
        if token_indices is None:
            indices = sorted(self._tokens)
        else:
            indices = [_index(index, 'token_indices') for index in token_indices]
        if len(values) != len(indices) or len(set(indices)) != len(indices):
            raise ValueError('probabilities and distinct token_indices must have matching lengths')
        if blank_probability is not None:
            blank_probability = _probability_setting(blank_probability, 'blank_probability')
            if all(math.isfinite(value) and 0 <= value <= 1 for value in values) and (
                math.fsum(values) + blank_probability > 1 + 1e-5
            ):
                raise ValueError('Text and blank probabilities must sum to at most one')
        if end == start:
            return []
        event_start = len(self._events)
        self._input_end = end
        visible = self._observe_probabilities(values, indices, end - start)
        decisions = self._path_decoder.update(
            [value for value, _ in visible] if visible else [],
            token_indices=[index for _, index in visible] if visible else [],
            start=start,
            end=end,
            blank_probability=blank_probability,
        )
        assignments = self._consume_decisions(decisions)
        if self.record_frames:
            self._record_frame(assignments, start, end)
        return copy.deepcopy(self._events[event_start:])

    def update_many(
        self,
        probabilities: Iterable[Iterable[float]],
        *,
        starts: Iterable[float],
        ends: Iterable[float],
        token_indices: Iterable[int] | None = None,
        blank_probabilities: Iterable[float] | None = None,
    ) -> list[dict]:
        """Consume a chunk of queries with the same registered text-key mapping.

        This is equivalent to consecutive ``update`` calls, so chunk size cannot
        change boundaries or confirmation latency. Future keys in a dense chunk
        must retain zero probability until they are causally available.
        """
        rows, starts, ends = list(probabilities), list(starts), list(ends)
        if len(rows) != len(starts) or len(rows) != len(ends):
            raise ValueError('Attention rows, starts and ends must have matching lengths')
        blanks = [None] * len(rows) if blank_probabilities is None else list(blank_probabilities)
        if len(blanks) != len(rows):
            raise ValueError('Blank probabilities must match attention rows')
        token_indices = None if token_indices is None else list(token_indices)
        events = []
        for row, start, end, blank in zip(rows, starts, ends, blanks):
            events.extend(self.update(row, start=start, end=end, token_indices=token_indices, blank_probability=blank))
        return events

    def snapshot(self) -> list[dict]:
        """Return independent JSON-ready records, including active/provisional spans."""
        result = []
        for index, token in sorted(self._tokens.items()):
            spans = [self._span_record(span, 'finalized') for span in token['spans']]
            status = 'observed' if spans else 'unaligned'
            if self._current is not None and self._current['token_index'] == index:
                status = 'active' if self._current['confirmed'] else 'provisional'
                spans.append(self._span_record(self._current, status))
            if self._duration is not None and spans:
                status = 'finalized'
            primary_index = max(range(len(spans)), key=lambda i: spans[i]['support']) if spans else None
            primary = spans[primary_index] if primary_index is not None else None
            forced = any(span['forced'] for span in spans)
            result.append(
                {
                    'source': 'attention',
                    'method': self.method,
                    'token_index': index,
                    'token_id': token['token_id'],
                    'token': token['token'],
                    'start': primary['start'] if primary else None,
                    'end': primary['end'] if primary else None,
                    'confidence': 0.0 if forced else primary['confidence'] if primary else None,
                    'attention_confidence': primary['attention_confidence'] if primary else None,
                    'forced': forced,
                    'text_attention_mass': primary['text_attention_mass'] if primary else None,
                    'status': status,
                    'ambiguous': len(spans) > 1,
                    'short_evidence': primary['short_evidence'] if primary else False,
                    'primary_span_index': primary_index,
                    'reason': None if spans else self._unaligned_reason(token),
                    'observed_frames': token['observed_frames'],
                    'posterior_support': token['posterior_support'],
                    'max_probability': token['max_probability'],
                    'candidate_frames': token['candidate_frames'],
                    'spans': spans,
                }
            )
        return result

    def drain_events(self) -> list[dict]:
        """Consume pending incremental events; finalized spans themselves are immutable."""
        events, self._events = self._events, []
        return events

    def drain_frames(self) -> list[dict]:
        """Consume instantaneous query records independently of token-span events.

        Records are available immediately after ``update``. Each covers the
        supplied audio interval, with its endpoint assignment and any approximate
        subdivisions in ``assignments``. These causal observations remain unchanged
        when aggregate spans are confirmed or finalized.
        """
        frames, self._frames = self._frames, []
        return frames

    def finalize(self, duration: float) -> list[dict]:
        """Close the stream without extending observations through an unobserved tail.

        ``duration`` is an endpoint on the same clock as update intervals and
        must not precede an already supplied interval. Supplying valid clipped
        audio intervals before update keeps emitted finalized spans immutable.
        Repeated finalization with the same endpoint is idempotent.
        """
        duration = _time(duration, 'duration')
        if self._duration is not None:
            if abs(duration - self._duration) > 1e-9:
                raise ValueError('A finalized stream cannot change duration')
            return self.snapshot()
        if self._input_end is not None and duration < self._input_end - 1e-9:
            raise ValueError('duration cannot precede an observed audio interval; clip before update')
        self._path_decoder.finalize(duration)
        self._end_current(duration)
        self._duration = duration
        return self.snapshot()

    def _apply_candidate(self, candidate, start, end, emitted_at):
        if self._last_end is not None and start > self._last_end + 1e-9:
            self._end_current(emitted_at)
        self._last_end = end
        if candidate is None:
            self._end_current(emitted_at)
            return
        index, confidence, text_mass, forced = candidate
        if self._current is not None and self._current['token_index'] != index:
            self._end_current(emitted_at)
        if self._current is None:
            self._begin(index, start, end, confidence, text_mass, forced, emitted_at)
            return
        self._extend(self._current, end, confidence, text_mass, forced)
        event = 'update'
        if not self._current['confirmed'] and self._current['frame_count'] >= self.confirmation_frames:
            self._current['confirmed'] = True
            event = 'confirmed'
        self._emit(event, self._current, emitted_at)

    def _require_open(self):
        if self._duration is not None:
            raise ValueError('The timestamp stream is already finalized')

    def _observe_probabilities(self, values, indices, duration):
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
            return None
        if math.fsum(values) > 1 + 1e-5:
            return None
        visible = [(value, index) for value, index in zip(values, indices) if index in self._tokens]
        if not visible:
            return None
        for probability, index in visible:
            token = self._tokens[index]
            token['observed_frames'] += 1
            token['posterior_support'] += probability * duration
            token['max_probability'] = max(token['max_probability'], probability)
        return visible

    def _consume_decisions(self, decisions):
        assignments = []
        for decision in decisions:
            index = decision['token_index']
            candidate = None
            if index is not None:
                self._tokens[index]['candidate_frames'] += 1
                candidate = index, decision['probability'], decision['text_attention_mass'], decision['forced']
            self._apply_candidate(candidate, decision['start'], decision['end'], decision['emitted_at'])
            if self.record_frames:
                assignments.append(
                    self._frame_assignment(
                        candidate,
                        decision['start'],
                        decision['end'],
                        decision['emitted_at'],
                        decision['margin'],
                        decision['text_attention_mass'],
                        blank_probability=decision.get('blank_probability'),
                        blank=decision.get('blank', False),
                    )
                )
        return assignments

    def _frame_assignment(
        self, candidate, start, end, emitted_at, margin, text_mass, blank_probability=None, blank=False
    ):
        index = candidate[0] if candidate is not None else None
        token = self._tokens[index] if index is not None else None
        probability = candidate[1] if candidate is not None else None
        forced = candidate[3] if candidate is not None else False
        return {
            'source': 'attention',
            'method': self.method,
            'start': start,
            'end': end,
            'emitted_at': emitted_at,
            'token_index': index,
            'token_id': token['token_id'] if token is not None else None,
            'token': token['token'] if token is not None else None,
            'confidence': 0.0 if forced else probability,
            'attention_confidence': probability,
            'forced': forced,
            'text_attention_mass': text_mass,
            'margin': margin if candidate is not None else None,
            'status': 'blank' if blank else 'aligned' if candidate is not None else 'unaligned',
            **({'blank_probability': blank_probability} if blank_probability is not None else {}),
        }

    def _record_frame(self, assignments, start, end):
        frame = {
            **assignments[-1],
            'frame_index': self._next_frame_index,
            'start': start,
            'end': end,
            'emitted_at': end,
            'assignments': assignments,
        }
        self._next_frame_index += 1
        self._frames.append(frame)

    def _begin(self, index, start, end, confidence, text_mass, forced, emitted_at):
        span = {
            'span_id': self._next_span_id,
            'token_index': index,
            'start': start,
            'end': start,
            'probability_weight': 0.0,
            'mass_weight': 0.0,
            'frame_count': 0,
            'confirmed': self.confirmation_frames == 1,
            'forced': False,
        }
        self._next_span_id += 1
        self._extend(span, end, confidence, text_mass, forced)
        self._current = span
        self._emit('start', span, emitted_at)

    @staticmethod
    def _extend(span, end, confidence, text_mass, forced=False):
        duration = end - span['end']
        span['probability_weight'] += confidence * duration
        span['mass_weight'] += text_mass * duration
        span['end'] = end
        span['frame_count'] += 1
        span['forced'] = span['forced'] or forced

    def _end_current(self, emitted_at):
        if self._current is not None:
            span, self._current = self._current, None
            self._tokens[span['token_index']]['spans'].append(span)
            self._emit('end', span, emitted_at)

    @staticmethod
    def _unaligned_reason(token):
        if not token['observed_frames']:
            return 'not_observed'
        if not token['max_probability']:
            return 'no_positive_attention'
        return 'never_selected'

    @staticmethod
    def _span_record(span, status):
        duration = span['end'] - span['start']
        return {
            'span_id': span['span_id'],
            'start': span['start'],
            'end': span['end'],
            'confidence': 0.0 if span['forced'] else span['probability_weight'] / duration,
            'attention_confidence': span['probability_weight'] / duration,
            'forced': span['forced'],
            'text_attention_mass': span['mass_weight'] / duration,
            'frame_count': span['frame_count'],
            'confirmed': span['confirmed'],
            'short_evidence': not span['confirmed'],
            'support': span['probability_weight'],
            'status': status,
        }

    def _emit(self, event, span, emitted_at):
        token = self._tokens[span['token_index']]
        status = 'active' if span['confirmed'] else 'provisional'
        if event == 'end':
            status = 'finalized'
        boundary = span['start'] if event in ('start', 'confirmed') else span['end']
        self._events.append(
            {
                **self._span_record(span, status),
                'event': event,
                'source': 'attention',
                'token_index': span['token_index'],
                'token_id': token['token_id'],
                'token': token['token'],
                'emitted_at': emitted_at,
                'latency_seconds': max(0.0, emitted_at - boundary),
            }
        )


class StreamingAttentionPathDecoder:
    """Causal monotonic attention decoding with explicitly marked estimates.

    Ordinary transitions stay, advance, or pay ``skip_penalty`` per crossed
    occurrence. A decayed current peak plus stronger forward evidence can escape
    that skip penalty. Crossed positive-support positions share only the current
    observed frame, with ``forced=True``; no prior boundary is revised. The
    relative-support and text-mass checks avoid advancing solely because the
    head stopped attending to text. Zero-evidence positions and unobserved tails
    stay unaligned. Confidence, text-mass, and margin gates are applied before
    committing progress, so rejected evidence cannot skip a later valid token.
    """

    def __init__(
        self,
        skip_penalty: float = 6.0,
        force_progress: bool = True,
        progress_threshold: float = 0.5,
        min_confidence: float = 0.0,
        min_text_mass: float = 0.0,
        min_margin: float = 0.0,
        blank_threshold: float | None = None,
    ) -> None:
        self.skip_penalty = _nonnegative_setting(skip_penalty, 'skip_penalty')
        if not isinstance(force_progress, bool):
            raise ValueError('force_progress must be a boolean')
        self.force_progress = force_progress
        self.progress_threshold = _probability_setting(progress_threshold, 'progress_threshold')
        self.min_confidence = _probability_setting(min_confidence, 'min_confidence')
        self.min_text_mass = _probability_setting(min_text_mass, 'min_text_mass')
        self.min_margin = _probability_setting(min_margin, 'min_margin')
        self.blank_threshold = (
            None if blank_threshold is None else _probability_setting(blank_threshold, 'blank_threshold')
        )
        self._known_indices = set()
        self._last_index = None
        self._peak_current_support = 0.0
        self._peak_text_mass = 0.0
        self._last_end = None
        self._duration = None

    def update(
        self,
        probabilities: Iterable[float],
        *,
        start: float,
        end: float,
        token_indices: Iterable[int] | None = None,
        blank_probability: float | None = None,
    ) -> list[dict]:
        if self._duration is not None:
            raise ValueError('The attention path is already finalized')
        start, end = _time(start, 'start'), _time(end, 'end')
        if end < start or (self._last_end is not None and start < self._last_end - 1e-9):
            raise ValueError('Audio intervals must be nonoverlapping and ordered')
        values = [float(value) for value in probabilities]
        indices = (
            list(range(len(values))) if token_indices is None else [_index(i, 'token_indices') for i in token_indices]
        )
        if len(values) != len(indices) or len(set(indices)) != len(indices):
            raise ValueError('probabilities and distinct token_indices must have matching lengths')
        if blank_probability is not None:
            blank_probability = _probability_setting(blank_probability, 'blank_probability')
            if all(math.isfinite(value) and 0 <= value <= 1 for value in values) and (
                math.fsum(values) + blank_probability > 1 + 1e-5
            ):
                raise ValueError('Text and blank probabilities must sum to at most one')
        if self.blank_threshold is None:
            blank_probability = None
        if end == start:
            return []
        self._last_end = end
        valid = (
            bool(values)
            and all(math.isfinite(value) and 0 <= value <= 1 for value in values)
            and math.fsum(values) <= 1 + 1e-5
        )
        observed = dict(zip(indices, values)) if valid else {}
        self._known_indices.update(observed)
        text_mass = math.fsum(observed.values())
        if (
            blank_probability is not None
            and blank_probability >= self.blank_threshold
            and blank_probability >= max(observed.values(), default=0.0)
        ):
            return [self._decision(None, observed, start, end, end, blank_probability=blank_probability, blank=True)]
        eligible = {
            index for index, probability in observed.items() if probability > 0 and probability >= self.min_confidence
        }
        if text_mass < self.min_text_mass:
            eligible.clear()
        if self.min_margin > 0 and eligible:
            ranked = sorted(observed, key=lambda index: (-observed[index], index))
            best = ranked[0]
            runner_up = observed[ranked[1]] if len(ranked) > 1 else 0.0
            eligible.intersection_update([best] if observed[best] - runner_up >= self.min_margin else [])
        if eligible:
            self._peak_text_mass = max(self._peak_text_mass, text_mass)
        ranks = {index: rank for rank, index in enumerate(sorted(self._known_indices))}
        current_rank = ranks[self._last_index] if self._last_index is not None else -1
        emissions = {index: observed[index] for index in eligible if ranks[index] >= current_rank}
        if not emissions:
            return [self._decision(None, observed, start, end, end, blank_probability=blank_probability)]
        selected = max(
            emissions,
            key=lambda index: (
                math.log(emissions[index]) - self.skip_penalty * max(0, ranks[index] - current_rank - 1),
                -index,
            ),
        )
        forced = False
        force_allowed = self.force_progress and text_mass >= self.progress_threshold * self._peak_text_mass
        if force_allowed and self._last_index is not None:
            current_support = observed.get(self._last_index, 0.0) / text_mass
            forward = [index for index in emissions if ranks[index] > current_rank]
            if forward:
                ahead = max(forward, key=lambda index: (emissions[index], -index))
                ahead_support = emissions[ahead] / text_mass
                threshold = self.progress_threshold
                if (
                    current_support <= threshold * self._peak_current_support
                    and ahead_support > current_support
                    and ahead_support >= threshold * self._peak_current_support
                    and ranks[ahead] > ranks[selected]
                ):
                    selected, forced = ahead, True
        crossed = []
        if force_allowed and self._last_index is not None:
            crossed = sorted(index for index in emissions if current_rank < ranks[index] < ranks[selected])
        assigned = crossed + [selected]
        forced = forced or bool(crossed)
        # Current-frame subdivision is approximate. Mark the selected endpoint
        # as forced too, since its boundary depends on the same subdivision.
        step = (end - start) / len(assigned)
        decisions = [
            self._decision(
                index,
                observed,
                start + offset * step,
                end if offset == len(assigned) - 1 else start + (offset + 1) * step,
                end,
                forced=forced,
                blank_probability=blank_probability,
            )
            for offset, index in enumerate(assigned)
        ]
        support = emissions[selected] / text_mass
        self._peak_current_support = (
            max(self._peak_current_support, support) if selected == self._last_index else support
        )
        self._last_index = selected
        return decisions

    def finalize(self, duration: float) -> list[dict]:
        duration = _time(duration, 'duration')
        if self._duration is not None and abs(duration - self._duration) > 1e-9:
            raise ValueError('A finalized attention path cannot change duration')
        if self._last_end is not None and duration < self._last_end - 1e-9:
            raise ValueError('duration cannot precede an observed audio interval')
        self._duration = duration
        return []

    @staticmethod
    def _decision(index, probabilities, start, end, emitted_at, forced=False, blank_probability=None, blank=False):
        probability = probabilities.get(index, 0.0) if index is not None else 0.0
        alternatives = [p for key, p in probabilities.items() if key != index]
        return {
            'token_index': index,
            'probability': probability,
            'forced': forced,
            'text_attention_mass': math.fsum(probabilities.values()),
            'margin': probability - max(alternatives, default=0.0),
            'start': start,
            'end': end,
            'emitted_at': emitted_at,
            **({'blank_probability': blank_probability, 'blank': blank} if blank_probability is not None else {}),
        }


def build_token_timestamps(
    trace,
    tokenizer=None,
    start_time=0.0,
    end_time=None,
    turn_index=None,
    expected_input_text=None,
    expected_input_token_ids=None,
):
    """Clip timestamp records to a saved waveform without manufacturing boundaries.

    ``trace`` is one batch item's timestamp output. Times are relative to its
    returned waveform. A multiturn caller selects a turn and crops that waveform;
    all saved times are then rebased to the cropped audio. Requested but unseen
    input occurrences remain present with null times and ``status=unobserved``.
    Heuristically forced spans have zero ``confidence``; ``attention_confidence``
    retains their underlying attention probability for debugging. Any retained
    forced span makes the containing token forced, even if its primary span has
    direct attention support. Frame records preserve each causal decoder query,
    including its instantaneous score and availability time. These scores are
    not calibrated correctness odds.
    """
    if trace is None:
        raise ValueError('Timestamp recording was requested but the model returned no timestamps')
    duration = float(trace['audio_duration_seconds'])
    if not math.isfinite(duration) or duration < 0:
        raise ValueError('Timestamp audio duration must be finite and nonnegative')
    start_time = float(start_time)
    end_time = duration if end_time is None else float(end_time)
    if not math.isfinite(start_time) or not math.isfinite(end_time):
        raise ValueError('Timestamp crop times must be finite')
    start_time = max(0.0, min(start_time, duration))
    end_time = max(start_time, min(end_time, duration))
    result = {
        key: copy.deepcopy(value)
        for key, value in trace.items()
        if key not in ('timestamps', 'turns', 'events', 'frames')
    }
    result.update(
        schema_version=1,
        source=trace.get('source', 'attention'),
        timings_are_estimates=True,
        timing_kind='attention_estimate',
        audio_duration_seconds=end_time - start_time,
        audio_offset_seconds=start_time,
        source_audio_duration_seconds=duration,
        primary_span_rule='largest probability-duration support; all disjoint spans are retained',
        confidence_kind=(
            'mean_attention_readout_probability'
            if trace.get('source') == 'attention_readout'
            else 'mean_full_key_attention_probability'
        ),
        confidence_is_calibrated=False,
    )
    if 'decoder_padding_interval' in result:
        padding = _crop_interval(result['decoder_padding_interval'], start_time, end_time)
        if padding is None:
            result.pop('decoder_padding_interval')
        else:
            result['decoder_padding_interval'] = padding
    if turn_index is not None:
        result['source_turn_index'] = turn_index
    turns = [
        copy.deepcopy(turn)
        for turn in trace.get('turns', [])
        if turn_index is None or turn.get('turn_index', 0) == turn_index
    ]
    result['turns'] = turns
    records = [
        copy.deepcopy(token)
        for token in trace.get('timestamps', [])
        if turn_index is None or token.get('turn_index', 0) == turn_index
    ]
    timestamps = []
    for token in records:
        token.setdefault('turn_index', 0 if turn_index is None else turn_index)
        token.setdefault('observed', True)
        source_spans = token['spans']
        spans = []
        for span in source_spans:
            clipped = _crop_interval(span, start_time, end_time)
            if clipped is None:
                continue
            if clipped.get('clipped'):
                frame_step = float(trace.get('frame_step_seconds', 0.0))
                if 'frame_count' in clipped and frame_step > 0:
                    clipped['source_frame_count'] = clipped['frame_count']
                    clipped['frame_count'] = min(
                        clipped['frame_count'],
                        max(1, math.ceil((clipped['end'] - clipped['start']) / frame_step - 1e-8)),
                    )
            spans.append(clipped)
        token['spans'] = spans
        token['source'] = result['source']
        if spans:
            primary = max(
                range(len(spans)),
                key=lambda index: (
                    float(spans[index].get('attention_confidence') or 0.0)
                    * (spans[index]['end'] - spans[index]['start']),
                    -spans[index]['start'],
                ),
            )
            forced = any(span['forced'] for span in spans)
            token.update(
                start=spans[primary]['start'],
                end=spans[primary]['end'],
                confidence=0.0 if forced else spans[primary].get('confidence'),
                attention_confidence=spans[primary].get('attention_confidence'),
                forced=forced,
                text_attention_mass=spans[primary].get('text_attention_mass', token.get('text_attention_mass')),
                primary_span_index=primary,
                ambiguous=len(spans) > 1,
                short_evidence=spans[primary].get('short_evidence', token.get('short_evidence', False)),
            )
        else:
            token.update(
                start=None,
                end=None,
                confidence=None,
                attention_confidence=None,
                forced=False,
                text_attention_mass=None,
                primary_span_index=None,
                ambiguous=False,
                short_evidence=False,
            )
            if source_spans:
                token['status'] = 'outside_audio_slice'
                token['reason'] = 'outside_audio_slice'
        token['token'] = _label(tokenizer, token['token_id'], token.get('token'))
        timestamps.append(token)
    if expected_input_token_ids is not None:
        expected = list(expected_input_token_ids)
        indices = {(token.get('turn_index', 0), token['token_index']): token for token in timestamps}
        selected_turns = {token.get('turn_index', 0) for token in timestamps}
        if turn_index is None and len(selected_turns) > 1:
            raise ValueError('Expected input IDs require selecting one turn for a multiturn timestamp trace')
        selected = turn_index if turn_index is not None else next(iter(selected_turns), 0)
        if any(token['token_index'] >= len(expected) for token in timestamps):
            raise ValueError('Timestamp trace contains positions beyond the requested input sequence')
        for index, token_id in enumerate(expected):
            token = indices.get((selected, index))
            if token is not None:
                if token['token_id'] != token_id:
                    raise ValueError(f'Timestamp token {index} does not match the requested input token')
                continue
            timestamps.append(
                {
                    'source': result['source'],
                    'turn_index': selected,
                    'token_index': index,
                    'token_id': token_id,
                    'token': _label(tokenizer, token_id),
                    'start': None,
                    'end': None,
                    'confidence': None,
                    'attention_confidence': None,
                    'forced': False,
                    'text_attention_mass': None,
                    'status': 'unobserved',
                    'reason': 'not_observed',
                    'observed': False,
                    'ambiguous': False,
                    'short_evidence': False,
                    'primary_span_index': None,
                    'spans': [],
                }
            )
        result['expected_input_token_ids'] = expected
        result['token_scope'] = 'requested_input'
    else:
        result['token_scope'] = 'observed_streaming_input'
    result['timestamps'] = sorted(timestamps, key=lambda token: (token.get('turn_index', 0), token['token_index']))
    if 'frames' in trace:
        result['frames'] = _crop_frames(trace, tokenizer, start_time, end_time, turn_index)
        result['source_frame_count'] = trace.get('frame_count', len(trace['frames']))
        history_retained = trace.get('frame_history_retained', True)
        if history_retained:
            result['frame_count'] = len(result['frames'])
        elif turn_index is not None or start_time != 0.0 or end_time != duration:
            result['frame_count'] = None
        result['frame_confidence_kind'] = (
            'instantaneous_attention_readout_probability'
            if result['source'] == 'attention_readout'
            else 'instantaneous_full_key_attention_probability'
        )
    if expected_input_text is not None:
        result['expected_input_text'] = expected_input_text
    return result


def save_token_timestamps(audio_path, trace, tokenizer=None, *, word_lattice=False, timestamp_language=None, **kwargs):
    """Atomically save ``<audio stem>.timestamps.json`` and return its absolute path."""
    audio_path = Path(audio_path).resolve()
    destination = audio_path.with_suffix('.timestamps.json')
    record = build_token_timestamps(trace, tokenizer=tokenizer, **kwargs)
    if word_lattice:
        from nemo.collections.tts.modules.attention_timestamp_metrics import prepare_word_alignment

        prepare_word_alignment(record, tokenizer, timestamp_language)
    record['predicted_audio_filepath'] = str(audio_path)
    temporary = destination.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(destination)
    return str(destination)


def plot_aligned_text_head_alignment(diagnostic, tokenizer):
    """Return a text-versus-speech figure and unaltered framewise predictions."""
    import matplotlib.pyplot as plt

    tokens = diagnostic['token_ids']
    start, end = diagnostic['start_frame'], diagnostic['end_frame']
    seconds = diagnostic['frame_seconds']
    special = diagnostic.get('special_token_labels', {})

    def label(token_id):
        return special[token_id] if token_id in special else _token_label(tokenizer, token_id)

    rows = [
        [
            frame,
            frame * seconds,
            (frame + 1) * seconds,
            predicted,
            label(predicted),
            probability,
            target,
            label(target),
            supervised,
        ]
        for frame, predicted, probability, target, supervised in zip(
            range(start, end),
            diagnostic['predicted_token_ids'],
            diagnostic['predicted_probabilities'],
            diagnostic['target_token_ids'],
            diagnostic['supervised'],
        )
    ]
    figure, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    colormap = plt.get_cmap('viridis').copy()
    colormap.set_bad('lightgray')
    ticks = torch.linspace(0, len(tokens) - 1, min(len(tokens), 32)).round().long().unique().tolist()
    labels = [f'{index}: {label(tokens[index])}' for index in ticks]
    for axis, name, values in zip(
        axes, ['MAS teacher', 'BPE head probability'], [diagnostic['mas_alignment'], diagnostic['head_probabilities']]
    ):
        maximum = 1.0 if name == 'MAS teacher' else max(float(torch.nan_to_num(values).max()), 1e-8)
        image = axis.imshow(
            values.numpy(),
            origin='lower',
            aspect='auto',
            interpolation='nearest',
            cmap=colormap,
            vmin=0,
            vmax=maximum,
            extent=(-0.5, len(tokens) - 0.5, start * seconds, end * seconds),
        )
        axis.set_title(name)
        axis.set_xlabel('Conditioning BPE token occurrence')
        axis.set_xticks(ticks, labels, rotation=60, ha='right', fontsize=7)
        for tick in axis.get_xticklabels():
            tick.set_parse_math(False)
        colorbar = figure.colorbar(image, ax=axis, fraction=0.046)
        if name != 'MAS teacher':
            colorbar.set_label('Full-vocabulary probability')
    axes[0].set_ylabel('Speech time (s)')
    figure.suptitle(f'Teacher-forced validation: sample {diagnostic["batch_index"]}, turn {diagnostic["turn_index"]}')
    curriculum = (
        'MAS-repeated head targets.'
        if diagnostic['curriculum_active']
        else 'Head targets are right-padded during warmup.'
    )
    figure.text(
        0.5,
        0.01,
        'Duplicate BPE IDs share head probabilities; the head does not identify separate occurrences.\n'
        f'Gray: no MAS assignment or masked supervision. Long sequences are max-pooled for display. {curriculum}',
        ha='center',
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.95))
    return figure, rows


def resolve_timestamp_config(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate independent, opt-in timestamp recording configuration."""
    values = dict(
        enabled=False,
        layer='middle',
        head=0,
        confirmation_frames=2,
        min_confidence=0.0,
        min_text_mass=0.0,
        min_margin=0.0,
        method='monotonic',
        force_progress=True,
        progress_threshold=0.5,
        skip_penalty=6.0,
        retain_frame_history=True,
        retain_posteriors=False,
        blank_threshold=None,
    )
    if config is not None and not isinstance(config, Mapping):
        raise ValueError('timestamp_config must be a mapping')
    unknown = set(config or {}) - values.keys()
    if unknown:
        raise ValueError(f'Unknown timestamp_config options: {sorted(unknown)}')
    values.update(config or {})
    if type(values['enabled']) is not bool:
        raise ValueError('timestamp_config.enabled must be a boolean')
    if type(values['retain_frame_history']) is not bool:
        raise ValueError('timestamp_config.retain_frame_history must be a boolean')
    if type(values['retain_posteriors']) is not bool:
        raise ValueError('timestamp_config.retain_posteriors must be a boolean')
    if values['retain_posteriors'] and not values['retain_frame_history']:
        raise ValueError('Retained posteriors require retained frame history')
    if values['layer'] != 'middle' and (type(values['layer']) is not int or values['layer'] < 0):
        raise ValueError('timestamp_config.layer must be middle or a nonnegative main-backbone attention ordinal')
    if type(values['head']) is not int or values['head'] < 0:
        raise ValueError('timestamp_config.head must be a nonnegative integer')
    AttentionTimestampTracker(
        **{
            key: value
            for key, value in values.items()
            if key not in ('enabled', 'layer', 'head', 'retain_frame_history', 'retain_posteriors')
        }
    )
    return values


class StreamingTimestampSession:
    """Per-stream timestamp state, independent from inference attention policy.

    ``frame_index`` counts emitted decoder audio steps; ``codec_frame_start``
    and ``codec_frame_end`` identify the covered unstacked codec frames. Codec
    indices and times are relative to the first generated audio frame, matching
    ``streaming_finalize``. ``audio_lengths`` supplied to ``snapshots`` are seconds.
    """

    def __init__(
        self,
        batch_size: int,
        codec_frame_seconds: float,
        frame_stacking_factor: int,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        if not math.isfinite(codec_frame_seconds) or codec_frame_seconds <= 0:
            raise ValueError('codec_frame_seconds must be finite and positive')
        if type(frame_stacking_factor) is not int or frame_stacking_factor < 1:
            raise ValueError('frame_stacking_factor must be positive')
        self.batch_size = batch_size
        self.codec_frame_seconds = float(codec_frame_seconds)
        self.frame_stacking_factor = frame_stacking_factor
        self.config = resolve_timestamp_config(config)
        self._turns = [[self._new_turn(0)] for _ in range(batch_size)]
        self._origins = [None] * batch_size
        self._ends = [None] * batch_size
        self._events = []
        self._frames = []
        self._frame_history = [[] for _ in range(batch_size)]
        self._frame_counts = [0] * batch_size
        self._raw_attention = None
        self._raw_blank = None
        self._uses_readout = False
        self._composition_cache = {}
        self._encoder_cache = {}

    def begin_step(self) -> None:
        """Clear the previous query before a new decoding step begins."""
        self._raw_attention = None
        self._raw_blank = None

    def register_text(self, row: int, key_position: int, token_id: int, token: str | None = None) -> None:
        """Register a source token occurrence at its current decoder key position."""
        self._validate_row(row)
        turn = self._turns[row][-1]
        if turn['finalized']:
            raise ValueError('Reset the timestamp turn before registering more text')
        if type(key_position) is not int or key_position < 0:
            raise ValueError('Text key position must be a nonnegative integer')
        if turn['keys'] and key_position <= turn['keys'][-1]:
            raise ValueError('Text key positions must increase within each turn')
        index = len(turn['keys'])
        turn['tracker'].register_token(index, token_id, token)
        turn['keys'].append(key_position)
        turn['ids'].append(token_id)

    def reset_turn(self, row: int) -> None:
        """Finalize a response and start its next source-token sequence."""
        self._validate_row(row)
        if self._raw_blank is not None:
            self._raw_blank[row] = None
        for cache in (self._composition_cache, self._encoder_cache):
            for key in tuple(cache):
                if key[0] == row:
                    del cache[key]
        turn = self._turns[row][-1]
        if not turn['keys'] and not turn['has_audio']:
            turn['phonemes'].clear()
            return
        self._finish_turn(row)
        self._turns[row].append(self._new_turn(turn['turn_index'] + 1))

    def get_turn_indices(self) -> list[int]:
        """Return the current response ordinal for each conditional batch row."""
        return [turns[-1]['turn_index'] for turns in self._turns]

    def register_phoneme(self, row: int, key_position: int) -> None:
        """Register a physical decoder position carrying a consumed phoneme input."""
        self._validate_row(row)
        turn = self._turns[row][-1]
        if turn['finalized'] or type(key_position) is not int or key_position < 0:
            raise ValueError('Phoneme positions must belong to an active timestamp turn')
        if turn['phonemes'] and key_position <= turn['phonemes'][-1]:
            raise ValueError('Phoneme positions must increase within each timestamp turn')
        turn['phonemes'].append(key_position)

    def make_readout_request(
        self, query_position: int, languages: Sequence[str | None] | None = None
    ) -> AttentionReadoutRequest | None:
        """Observe the current physical query for registered conditional rows."""
        if type(query_position) is not int or query_position < 0:
            raise ValueError('query_position must be a nonnegative integer')
        if languages is not None and (
            not isinstance(languages, Sequence)
            or isinstance(languages, str)
            or len(languages) != self.batch_size
            or any(language is not None and not isinstance(language, str) for language in languages)
        ):
            raise ValueError('Timestamp languages must contain one language string or null per batch row')
        turns = []
        for row, history in enumerate(self._turns):
            keys = history[-1]['keys']
            if not keys:
                continue
            turns.append(
                AttentionAlignmentTurn(
                    batch_index=row,
                    query_positions=torch.tensor([query_position]),
                    key_positions=torch.tensor(keys),
                    token_indices=torch.zeros(1, dtype=torch.long),
                    token_end_indices=torch.ones(1, dtype=torch.long),
                    language=languages[row] if languages is not None else None,
                    intermediate_positions=torch.tensor(history[-1]['phonemes'], dtype=torch.long),
                )
            )
        return (
            AttentionReadoutRequest(
                turns, composition_cache=self._composition_cache, encoder_cache=self._encoder_cache
            )
            if turns
            else None
        )

    def observe_readout(self, request: AttentionReadoutRequest, probabilities) -> None:
        """Feed fused native-key probabilities into the existing streaming tracker."""
        if len(request.turns) != len(probabilities):
            raise ValueError('Each timestamp readout turn requires one probability matrix')
        length = max((int(turn.key_positions.max()) + 1 for turn in request.turns), default=0)
        raw = torch.zeros(self.batch_size, length)
        blanks = (
            [None] * self.batch_size
            if self.config['blank_threshold'] is not None or self.config['retain_posteriors']
            else None
        )
        for turn, values in zip(request.turns, probabilities):
            self._validate_row(turn.batch_index)
            if values.shape != (1, turn.key_positions.numel() + 1):
                raise ValueError('Streaming readout must contain one current query and a final blank class')
            raw[turn.batch_index, turn.key_positions.cpu()] = values[0, :-1].detach().float().cpu()
            if blanks is not None:
                blanks[turn.batch_index] = float(values[0, -1].detach().float().cpu())
        self._raw_attention = raw
        self._raw_blank = blanks
        self._uses_readout = True

    def observe_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cache_position: torch.Tensor | None = None,
    ) -> None:
        """Observe expanded Q/K in ``[batch, heads, queries/keys, head_dim]``.

        CFG's unconditional rows are excluded. The full-key softmax is used;
        text attention is never renormalized independently of other channels.
        """
        head = self.config['head']
        self._raw_blank = None
        if head >= query.size(1):
            raise ValueError('timestamp_config.head is outside the main-backbone attention heads')
        q = query[: self.batch_size, head, -1:, :].detach().float()
        k = key[: self.batch_size, head, :, :].detach().float()
        logits = (q @ k.transpose(-1, -2)).squeeze(1) / math.sqrt(query.size(-1))
        allowed = torch.ones_like(logits, dtype=torch.bool)
        if cache_position is not None:
            position = cache_position.reshape(-1)[-1]
            allowed &= torch.arange(k.size(-2), device=k.device)[None, :] <= position
        if attention_mask is not None:
            mask = attention_mask[: self.batch_size]
            if mask.dim() == 4:
                mask = mask[:, head if mask.size(1) > 1 else 0, -1, : k.size(-2)]
                if mask.dtype == torch.bool:
                    allowed &= mask
                else:
                    logits = logits + mask.float()
                    allowed &= mask > torch.finfo(mask.dtype).min / 2
            elif mask.dim() == 2:
                allowed &= mask[:, : k.size(-2)].bool()
            else:
                raise ValueError('Timestamp observer requires a 2D padding mask or 4D attention mask')
        logits = logits.masked_fill(~allowed, -torch.inf)
        self._raw_attention = torch.softmax(logits, dim=-1).nan_to_num(0.0).cpu()

    def observe_audio(
        self,
        needs_audio: torch.Tensor | Sequence[bool],
        frame_start: int,
        valid_frames: torch.Tensor | Sequence[int] | None = None,
    ) -> None:
        """Publish current-frame events immediately, after clipping audio EOS."""
        needed_rows = _values(needs_audio)
        counts = None if valid_frames is None else _values(valid_frames)
        if len(needed_rows) != self.batch_size or (counts is not None and len(counts) != self.batch_size):
            raise ValueError('Audio masks and frame counts must match the conditional batch size')
        intervals = []
        for row, needed in enumerate(needed_rows):
            if not needed:
                continue
            count = self.frame_stacking_factor if counts is None else counts[row]
            self._validate_audio_interval(row, frame_start, count)
            intervals.append((row, count))
        for row, count in intervals:
            self.observe_row(row, frame_start, count)
        self._raw_attention = None
        self._raw_blank = None

    def observe_row(self, row: int, frame_start: int, valid_frames: int) -> None:
        """Record one emitted audio interval on the absolute unstacked codec grid."""
        self._validate_row(row)
        self._validate_audio_interval(row, frame_start, valid_frames)
        if self._origins[row] is None:
            self._origins[row] = frame_start
        self._ends[row] = frame_start + valid_frames
        if valid_frames <= 0:
            return
        turn = self._turns[row][-1]
        turn['has_audio'] = True
        raw = self._raw_attention[row].tolist() if self._raw_attention is not None else []
        positions = [(index, position) for index, position in enumerate(turn['keys']) if position < len(raw)]
        turn['tracker'].update(
            [raw[position] for _, position in positions],
            token_indices=[index for index, _ in positions],
            start=(frame_start - self._origins[row]) * self.codec_frame_seconds,
            end=(self._ends[row] - self._origins[row]) * self.codec_frame_seconds,
            **({'blank_probability': self._raw_blank[row]} if self._raw_blank is not None else {}),
        )
        self._collect(row, turn)
        for record in turn['tracker'].drain_frames():
            for assignment in record['assignments']:
                index = assignment['token_index']
                assignment['text_key_position'] = turn['keys'][index] if index is not None else None
            index = record['token_index']
            frame = dict(
                record,
                text_key_position=turn['keys'][index] if index is not None else None,
                batch_index=row,
                turn_index=turn['turn_index'],
                turn_frame_index=record['frame_index'],
                frame_index=self._frame_counts[row],
                codec_frame_start=frame_start - self._origins[row],
                codec_frame_end=self._ends[row] - self._origins[row],
                valid_codec_frames=valid_frames,
            )
            if self.config['retain_posteriors']:
                values = [float(raw[position]) for _, position in positions]
                frame.update(
                    posterior_token_indices=[index for index, _ in positions],
                    posterior_probabilities=values,
                    posterior_blank_probability=(
                        float(self._raw_blank[row])
                        if self._raw_blank is not None and self._raw_blank[row] is not None
                        else max(0.0, 1.0 - math.fsum(values))
                    ),
                )
            self._frame_counts[row] += 1
            self._frames.append(frame)
            if self.config['retain_frame_history']:
                self._frame_history[row].append(deepcopy(frame))

    def drain_events(self, batch_indices: Iterable[int] | None = None) -> list[dict[str, Any]]:
        """Consume token-span events for the selected conditional batch rows."""
        self._events, events = self._drain(self._events, batch_indices)
        return events

    def drain_frames(self, batch_indices: Iterable[int] | None = None) -> list[dict[str, Any]]:
        """Consume current-step decisions, independently of token-span events.

        A record is emitted for every positive-duration audio step, including
        steps with unavailable or insufficient attention evidence. History in
        ``snapshots`` remains available after draining when retention is enabled.
        """
        self._frames, frames = self._drain(self._frames, batch_indices)
        return frames

    def snapshots(
        self, finalize: bool = False, audio_lengths: torch.Tensor | Sequence[float] | None = None
    ) -> list[dict[str, Any]]:
        """Return independent traces; optional waveform lengths are in seconds."""
        results = []
        lengths = _values(audio_lengths) if audio_lengths is not None else None
        if lengths is not None:
            if len(lengths) != self.batch_size:
                raise ValueError('Audio lengths must match the conditional batch size')
            if any(not math.isfinite(length) or length < 0 for length in lengths):
                raise ValueError('Audio lengths must be finite and nonnegative')
        for row, turns in enumerate(self._turns):
            if finalize:
                self._finish_turn(row)
            duration = self._duration(row) if lengths is None else float(lengths[row])
            results.append(
                dict(
                    schema_version=1,
                    source='attention_readout' if self._uses_readout else 'attention',
                    timings_are_estimates=True,
                    confidence_is_calibrated=False,
                    guidance_enabled=False,
                    causal=True,
                    audio_duration_seconds=duration,
                    frame_step_seconds=self.frame_stacking_factor * self.codec_frame_seconds,
                    attention_layer='all' if self._uses_readout else self.config['layer'],
                    attention_head='all' if self._uses_readout else self.config['head'],
                    codec_frame_seconds=self.codec_frame_seconds,
                    frame_count=self._frame_counts[row],
                    frame_history_retained=self.config['retain_frame_history'],
                    frames=deepcopy(self._frame_history[row]),
                    timestamps=[
                        dict(record, turn_index=turn['turn_index'])
                        for turn in turns
                        for record in turn['tracker'].snapshot()
                    ],
                    turns=[
                        dict(
                            turn_index=turn['turn_index'],
                            source_token_ids=list(turn['ids']),
                            source_key_positions=list(turn['keys']),
                        )
                        for turn in turns
                    ],
                )
            )
        return results

    def _new_turn(self, turn_index: int) -> dict[str, Any]:
        settings = {
            key: value
            for key, value in self.config.items()
            if key not in ('enabled', 'layer', 'head', 'retain_frame_history', 'retain_posteriors')
        }
        return dict(
            turn_index=turn_index,
            tracker=AttentionTimestampTracker(record_frames=True, **settings),
            keys=[],
            ids=[],
            phonemes=[],
            finalized=False,
            has_audio=False,
        )

    def _duration(self, row: int) -> float:
        if self._origins[row] is None or self._ends[row] is None:
            return 0.0
        return max(0, self._ends[row] - self._origins[row]) * self.codec_frame_seconds

    def _finish_turn(self, row: int) -> None:
        turn = self._turns[row][-1]
        if not turn['finalized']:
            turn['tracker'].finalize(self._duration(row))
            turn['finalized'] = True
            self._collect(row, turn)

    def _collect(self, row: int, turn: dict[str, Any]) -> None:
        self._events.extend(
            dict(event, batch_index=row, turn_index=turn['turn_index']) for event in turn['tracker'].drain_events()
        )

    def _drain(self, queue, batch_indices):
        if batch_indices is None:
            return [], queue
        selected = set(batch_indices)
        for row in selected:
            self._validate_row(row)
        return (
            [record for record in queue if record['batch_index'] not in selected],
            [record for record in queue if record['batch_index'] in selected],
        )

    def _validate_row(self, row: int) -> None:
        if type(row) is not int or not 0 <= row < self.batch_size:
            raise ValueError('Timestamp batch index is outside the conditional batch')

    def _validate_audio_interval(self, row: int, frame_start: int, valid_frames: int) -> None:
        if self._turns[row][-1]['finalized']:
            raise ValueError('Reset the timestamp turn before observing more audio')
        if type(frame_start) is not int or frame_start < 0:
            raise ValueError('Audio frame start must be a nonnegative integer')
        if type(valid_frames) is not int or not 0 <= valid_frames <= self.frame_stacking_factor:
            raise ValueError('Valid audio frames must be an integer between zero and the frame stacking factor')
        if self._ends[row] is not None and frame_start < self._ends[row]:
            raise ValueError('Audio intervals must be nonoverlapping and ordered')


class _AttentionCompositionFeatures(NamedTuple):
    """Lazy native Q/K evidence; dense intermediate attention maps are never retained."""

    direct: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    positions: torch.Tensor
    queries: torch.Tensor
    audio_indices: torch.Tensor
    text_positions: torch.Tensor
    intermediate_positions: torch.Tensor
    weights: torch.Tensor
    attention_mask: torch.Tensor | None
    batch_index: int
    sliding_window: int | None
    cached_probabilities: tuple = ()


class _ReadoutProbabilities(NamedTuple):
    """Compact native attention, independent of trainable head/route mixtures."""

    direct: torch.Tensor
    phonemes: torch.Tensor
    valid_rows: torch.Tensor


def _collect_attention_composition(
    query,
    key,
    positions,
    rows,
    text_keys,
    intermediates,
    request,
    turn_index,
    layer_index,
    attention_mask,
    sliding_window,
    direct,
):
    if len(request.composition_head_weights) != len(request.turns):
        raise ValueError('Prepare the readout request before collecting composed attention')
    if intermediates is not None and (
        not isinstance(intermediates, torch.Tensor) or intermediates.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError('Intermediate phoneme positions must be a 1D integer tensor')
    intermediates = (
        torch.empty(0, device=query.device, dtype=torch.long)
        if intermediates is None
        else intermediates.to(query.device).long()
    )
    if intermediates.ndim != 1 or torch.any(intermediates < 0) or torch.any(intermediates >= key.size(1)):
        raise ValueError('Intermediate phoneme positions must be within the physical key cache')
    if torch.any(intermediates[1:] <= intermediates[:-1]):
        raise ValueError('Intermediate phoneme positions must be distinct and increasing')
    available = torch.searchsorted(positions, intermediates)
    present = available < positions.numel()
    present &= positions[available.clamp_max(positions.numel() - 1)] == intermediates
    queries = torch.unique(torch.cat((rows, intermediates[present])), sorted=True)
    if torch.any(rows[1:] <= rows[:-1]):
        raise ValueError('Composed attention query positions must be distinct and increasing')
    weights = request.composition_head_weights[turn_index][layer_index].to(query.device)
    return _AttentionCompositionFeatures(
        direct,
        query,
        key,
        positions,
        queries,
        torch.searchsorted(queries, rows),
        text_keys,
        intermediates,
        weights,
        attention_mask,
        request.turns[turn_index].batch_index,
        sliding_window,
    )


def _attention_composition_chunk(
    query,
    key,
    rows,
    text_keys,
    intermediates,
    mask,
    sliding_window,
    weights,
    lower,
    gate,
    audio,
    row_valid,
):
    with torch.autocast(device_type=query.device.type, enabled=False):
        scores = query.float() @ key.float().transpose(-1, -2) / math.sqrt(query.size(-1))
        key_positions = torch.arange(key.size(1), device=query.device)[None, None, :]
        visible = (key_positions <= rows[None, :, None]) & _mask_visibility(mask)
        if sliding_window is not None:
            visible &= key_positions > rows[None, :, None] - sliding_window
        if mask.dtype != torch.bool:
            scores = scores + mask.float()
        valid = visible.any(-1, keepdim=True)
        probabilities = scores.masked_fill(~visible, -torch.inf).masked_fill(~valid, 0.0).softmax(-1)
        probabilities = probabilities.masked_fill(~visible, 0.0)
        text = (
            torch.einsum('hqt,rh->rqt', probabilities.index_select(-1, text_keys), weights[0].float())
            * row_valid[None, :, None]
            if lower is None or gate is not None
            else probabilities.new_zeros(weights.size(1), 0, text_keys.numel())
        )
        if lower is None:
            return text, text.new_zeros(text.size(0), 0, text.size(-1) + 1)
        phonemes = torch.einsum('hqp,rh->rqp', probabilities.index_select(-1, intermediates), weights[1].float())
        indirect = (phonemes @ lower) * row_valid[None, :, None]
        routes = text if gate is None else (1.0 - gate[:, None, None]) * text + gate[:, None, None] * indirect
        selected = indirect.index_select(1, audio)
        valid_rows = row_valid & (probabilities.sum((0, 2)) > 0)
        blank = (1.0 - selected.sum(-1, keepdim=True)).clamp_min(0.0) * valid_rows[None, audio, None]
        return routes, torch.cat((selected, blank), dim=-1)


_READOUT_RECOMPUTING = ContextVar('nemotron_readout_recomputing', default=False)
_READOUT_PROBABILITY_CONTEXT = ContextVar('nemotron_readout_probability_context', default=None)


class _ReadoutProbabilityCache:
    """Bounded, checkpoint-local copies of pure selected attention outputs."""

    def __init__(self, max_cache_bytes):
        if type(max_cache_bytes) is not int or max_cache_bytes < 0:
            raise ValueError('max_cache_bytes must be a nonnegative integer')
        self.max_cache_bytes = max_cache_bytes
        self.bytes_used = 0
        self.entries = []

    def append(self, signature, probabilities):
        size = sum(value.numel() * value.element_size() for value in probabilities)
        if size <= self.max_cache_bytes - self.bytes_used:
            self.entries.append((signature, probabilities))
            self.bytes_used += size
        else:
            self.entries.append(None)


class _ReadoutProbabilityUse:
    def __init__(self, cache, recomputing):
        self.cache = cache
        self.recomputing = recomputing
        self.cursor = 0


class _ReadoutRecomputeContext:
    """Reusable/thread-safe checkpoint context without native activation capture."""

    def __init__(self, cache=None, recomputing=True):
        self.cache = cache
        self.recomputing = recomputing
        self._state = local()

    def __enter__(self):
        if not hasattr(self._state, 'tokens'):
            self._state.tokens = []
        # Each replay gets its own cursor, including retained-graph and parallel
        # backward calls. Cache entries are written only by the original pass.
        use = _ReadoutProbabilityUse(self.cache, self.recomputing) if self.cache is not None else None
        if self.cache is not None and not self.recomputing:
            self.cache.entries.clear()
            self.cache.bytes_used = 0
        self._state.tokens.append((_READOUT_RECOMPUTING.set(self.recomputing), _READOUT_PROBABILITY_CONTEXT.set(use)))
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        replay_token, probability_token = self._state.tokens.pop()
        _READOUT_PROBABILITY_CONTEXT.reset(probability_token)
        _READOUT_RECOMPUTING.reset(replay_token)
        return False


def _readout_checkpoint_contexts(cache_probabilities=False, max_cache_bytes=32 * 1024 * 1024):
    """Keep original probabilities and optionally reuse pure replay outputs.

    The byte budget counts cached tensors only, per checkpoint invocation.
    No Q/K tensors or full physical-key probability maps are retained.
    """
    cache = _ReadoutProbabilityCache(max_cache_bytes) if cache_probabilities else None
    return _ReadoutRecomputeContext(cache, False), _ReadoutRecomputeContext(cache, True)


def _readout_probability_signature(*values):
    signature = []
    for value in values:
        if isinstance(value, torch.Tensor):
            try:
                version = value._version
            except RuntimeError:  # Inference-created index tensors have no version counter.
                version = None
            signature.append(
                (tuple(value.shape), tuple(value.stride()), value.storage_offset(), value.dtype, value.device, version)
            )
        else:
            signature.append(value)
    return tuple(signature)


def _shared_readout_probabilities(query, key, rows, text_keys, mask, sliding_window, intermediates):
    # A compiled checkpoint uses its original path. ContextVar access is kept
    # outside compiled graphs, which require TorchDispatchMode contexts.
    use = None if torch.compiler.is_compiling() else _READOUT_PROBABILITY_CONTEXT.get()
    args = (query, key, rows, text_keys, mask, sliding_window, intermediates)
    if use is None:
        return _compute_shared_readout_probabilities(*args)
    index, use.cursor = use.cursor, use.cursor + 1
    signature = _readout_probability_signature(*args)
    pure = not torch.is_grad_enabled()
    if use.recomputing:
        if pure and index < len(use.cache.entries):
            entry = use.cache.entries[index]
            if entry is not None and entry[0] == signature:
                return entry[1]
        return _compute_shared_readout_probabilities(*args)
    probabilities = _compute_shared_readout_probabilities(*args)
    if pure:
        use.cache.append(signature, probabilities)
    else:
        use.cache.entries.append(None)
    return probabilities


def _compute_shared_readout_probabilities(query, key, rows, text_keys, mask, sliding_window, intermediates):
    """Evaluate native attention once, retaining only text/phoneme probabilities.

    This is called without autograd. Attached branches replay their original
    backward separately, preserving the native-dtype gradient accumulation.
    """
    with torch.autocast(device_type=query.device.type, enabled=False):
        scores = query.float() @ key.float().transpose(-1, -2) / math.sqrt(query.size(-1))
        key_positions = torch.arange(key.size(1), device=key.device)[None, None, :]
        visible = (key_positions <= rows[None, :, None]) & _mask_visibility(mask)
        if sliding_window is not None:
            visible &= key_positions > rows[None, :, None] - sliding_window
        if mask.dtype != torch.bool:
            scores = scores + mask.float()
        valid = visible.any(-1, keepdim=True)
        probabilities = scores.masked_fill(~visible, -torch.inf).masked_fill(~valid, 0.0).softmax(-1)
        probabilities = probabilities.masked_fill(~visible, 0.0)
        text = probabilities.index_select(-1, text_keys)
        blank = (1.0 - text.sum(-1, keepdim=True)).clamp_min(0.0) * valid
        return _ReadoutProbabilities(
            torch.cat((text, blank), dim=-1),
            probabilities.index_select(-1, intermediates),
            probabilities.sum((0, 2)) > 0,
        )


def _composition_from_probabilities(cached, weights, lower, gate, audio, row_valid):
    """Train route mixtures independently of the frozen attention calculation."""
    with torch.autocast(device_type=cached.direct.device.type, enabled=False):
        # Match the original index_select layout as well as its values. A
        # strided text view can select a different GEMM accumulation kernel.
        text_probabilities = cached.direct[..., :-1].contiguous()
        text = (
            torch.einsum('hqt,rh->rqt', text_probabilities, weights[0].float()) * row_valid[None, :, None]
            if lower is None or gate is not None
            else text_probabilities.new_zeros(weights.size(1), 0, text_probabilities.size(-1))
        )
        if lower is None:
            return text, text.new_zeros(text.size(0), 0, text.size(-1) + 1)
        phonemes = torch.einsum('hqp,rh->rqp', cached.phonemes, weights[1].float())
        indirect = (phonemes @ lower) * row_valid[None, :, None]
        routes = text if gate is None else (1.0 - gate[:, None, None]) * text + gate[:, None, None] * indirect
        selected = indirect.index_select(1, audio)
        valid_rows = row_valid & cached.valid_rows
        blank = (1.0 - selected.sum(-1, keepdim=True)).clamp_min(0.0) * valid_rows[None, audio, None]
        return routes, torch.cat((selected, blank), dim=-1)


def _save_readout_replay(ctx, args):
    # Save tensors through autograd's hooks so outer decoder checkpointing can
    # release/reconstruct them normally. Do not retain a dense probability map.
    ctx.tensor_positions = tuple(index for index, value in enumerate(args) if isinstance(value, torch.Tensor))
    ctx.other_arguments = {index: value for index, value in enumerate(args) if not isinstance(value, torch.Tensor)}
    ctx.argument_count = len(args)
    ctx.save_for_backward(*(args[index] for index in ctx.tensor_positions))


def _readout_replay_backward(ctx, function, grad_outputs, differentiable):
    args = [ctx.other_arguments.get(index) for index in range(ctx.argument_count)]
    for index, value in zip(ctx.tensor_positions, ctx.saved_tensors):
        args[index] = value
    selected = [index for index in differentiable if ctx.needs_input_grad[index]]
    create_graph = torch.is_grad_enabled()
    with torch.enable_grad():
        outputs = function(*args)
        if isinstance(outputs, torch.Tensor):
            outputs = (outputs,)
        active = [
            (value, gradient)
            for value, gradient in zip(outputs, grad_outputs)
            if value.requires_grad and gradient is not None
        ]
        gradients = (
            torch.autograd.grad(
                tuple(value for value, _ in active),
                tuple(args[index] for index in selected),
                grad_outputs=tuple(gradient for _, gradient in active),
                allow_unused=True,
                create_graph=create_graph,
            )
            if active
            else (None,) * len(selected)
        )
    result = [None] * (ctx.argument_count + 1)
    for index, gradient in zip(selected, gradients):
        result[index] = gradient
    return tuple(result)


class _ReplayReadoutAttention(torch.autograd.Function):
    """Reuse forward probabilities but retain the original direct Q/K edge."""

    @staticmethod
    def forward(ctx, query, key, rows, text_keys, mask, sliding_window, cached_direct):
        _save_readout_replay(ctx, (query, key, rows, text_keys, mask, sliding_window))
        return cached_direct

    @staticmethod
    def backward(ctx, grad_output):
        return _readout_replay_backward(ctx, _attention_readout_chunk, (grad_output,), (0, 1))


class _ReplayCompositionAttention(torch.autograd.Function):
    """Replay the original composed branch only when Q/K need gradients."""

    @staticmethod
    def forward(ctx, *args):
        original, cached = args[:-1], args[-1]
        # An unused route output must not create zero gradients for parameters
        # that the original graph left unused (important for optimizer state).
        ctx.set_materialize_grads(False)
        _save_readout_replay(ctx, original)
        return _composition_from_probabilities(cached, *original[7:])

    @staticmethod
    def backward(ctx, *grad_outputs):
        return _readout_replay_backward(ctx, _attention_composition_chunk, grad_outputs, (0, 1, 7, 8, 9))


def _cached_composition_rows(cached, positions, keys, prototype):
    result = prototype.new_zeros(prototype.size(0), positions.numel(), keys.numel())
    if cached is None or not positions.numel() or not keys.numel():
        return result
    old_positions, old_keys, rows = cached
    old_positions, old_keys = old_positions.to(positions.device), old_keys.to(keys.device)
    selected_rows, selected_keys = torch.searchsorted(positions, old_positions), torch.searchsorted(keys, old_keys)
    valid_rows = selected_rows < positions.numel()
    valid_rows &= positions[selected_rows.clamp_max(positions.numel() - 1)] == old_positions
    valid_keys = selected_keys < keys.numel()
    valid_keys &= keys[selected_keys.clamp_max(keys.numel() - 1)] == old_keys
    result[:, selected_rows[valid_rows, None], selected_keys[None, valid_keys]] = rows[:, valid_rows][
        :, :, valid_keys
    ].to(result)
    return result


def _readout_languages(languages):
    if isinstance(languages, str) or not isinstance(languages, Sequence):
        raise ValueError('Readout languages must be a sequence of distinct nonempty language codes')
    codes = []
    for language in languages:
        if not isinstance(language, str) or not language.strip():
            raise ValueError('Readout languages must be distinct nonempty language codes')
        codes.append(language.strip().lower().replace('_', '-'))
    if len(set(codes)) != len(codes):
        raise ValueError('Readout language codes must be distinct after normalization')
    return tuple(sorted(codes))


def _readout_language_index(language, language_to_id):
    if language is None:
        return 0
    if not isinstance(language, str):
        raise ValueError('Readout turn language must be a string or null')
    code = language.strip().lower().replace('_', '-')
    return language_to_id.get(code, language_to_id.get(code.split('-')[0], 0))


class _AttentionReadoutQKAdapter(nn.Module):
    """Residual alignment projections, optionally mixing heads with retrieved context."""

    def __init__(
        self,
        num_heads,
        head_dim,
        query_hidden_size,
        key_hidden_size,
        use_attended_values=False,
        use_language_conditioning=False,
        languages=(),
    ):
        super().__init__()
        self.use_attended_values = use_attended_values
        self.use_language_conditioning = use_language_conditioning
        self.language_to_id = {language: index + 1 for index, language in enumerate(languages)}
        self.num_heads, self.head_dim = num_heads, head_dim
        query_shape = (
            (2 * num_heads * head_dim, query_hidden_size)
            if use_attended_values
            else (num_heads, head_dim, query_hidden_size)
        )
        key_shape = (
            (num_heads * head_dim, key_hidden_size) if use_attended_values else (num_heads, head_dim, key_hidden_size)
        )
        self.query_down = nn.Parameter(torch.empty(query_shape))
        self.query_up = nn.Parameter(
            torch.zeros(query_hidden_size, num_heads * head_dim)
            if use_attended_values
            else torch.zeros(num_heads, query_hidden_size, head_dim)
        )
        self.key_down = nn.Parameter(torch.empty(key_shape))
        self.key_up = nn.Parameter(
            torch.zeros(key_hidden_size, num_heads * head_dim)
            if use_attended_values
            else torch.zeros(num_heads, key_hidden_size, head_dim)
        )
        for parameter in (self.query_down, self.key_down):
            bound = 1.0 / math.sqrt(parameter.size(0) if use_attended_values else head_dim)
            nn.init.uniform_(parameter, -bound, bound)

        if use_language_conditioning:
            # Separate Q, K, and retrieved-context projections for each native head.
            self.source_down = nn.Parameter(torch.empty(3, num_heads, head_dim, key_hidden_size))
            self.source_up = nn.Parameter(torch.zeros(3, num_heads, key_hidden_size, head_dim))
            nn.init.uniform_(self.source_down, -1.0 / math.sqrt(head_dim), 1.0 / math.sqrt(head_dim))
            self.language_gates = nn.Embedding(len(languages) + 1, num_heads)
            nn.init.zeros_(self.language_gates.weight)

    def language_index(self, language):
        return _readout_language_index(language, self.language_to_id)

    def project_query(self, values, attended_values=None, language=None):
        if self.use_attended_values:
            if attended_values is None or attended_values.shape != values.shape:
                raise ValueError('Context readout requires attended values for each query head')
            if self.use_language_conditioning:
                values = self._project_source(values, 0, language)
                attended_values = self._project_source(attended_values, 2, language)
            return self._project_cross_head(values, self.query_down, self.query_up, attended_values)
        return self._project(values, self.query_down, self.query_up)

    def project_key(self, values, language=None):
        if self.use_attended_values:
            if self.use_language_conditioning:
                values = self._project_source(values, 1, language)
            return self._project_cross_head(values, self.key_down, self.key_up)
        return self._project(values, self.key_down, self.key_up)

    def _project_source(self, values, source_index, language):
        values = self._project(values, self.source_down[source_index], self.source_up[source_index])
        with torch.autocast(device_type=values.device.type, enabled=False):
            gates = 2.0 * self.language_gates.weight[self.language_index(language)].float().sigmoid()
            return values * gates[:, None, None]

    def _project_cross_head(self, values, down, up, context=None):
        if values.ndim != 3 or values.size(0) != self.num_heads or values.size(-1) != self.head_dim:
            raise ValueError('Readout adapter expects [heads, positions, head_dim]')
        args = (values, down, up, context)
        if torch.is_grad_enabled() and any(value is not None and value.requires_grad for value in args):
            return checkpoint(self._project_cross_head_residual, *args, use_reentrant=False)
        return self._project_cross_head_residual(*args)

    def _project(self, values, down, up):
        if values.ndim != 3 or values.size(0) != down.size(0) or values.size(-1) != down.size(1):
            raise ValueError('Readout adapter expects [heads, positions, head_dim]')
        if torch.is_grad_enabled() and (values.requires_grad or down.requires_grad or up.requires_grad):
            return checkpoint(self._project_residual, values, down, up, use_reentrant=False)
        return self._project_residual(values, down, up)

    @staticmethod
    def _project_residual(values, down, up):
        with torch.autocast(device_type=values.device.type, enabled=False):
            values = values.float()
            hidden = F.layer_norm(values, (values.size(-1),)) @ down.float()
            return values + F.silu(hidden) @ up.float()

    @staticmethod
    def _project_cross_head_residual(values, down, up, context):
        with torch.autocast(device_type=values.device.type, enabled=False):
            source = values if context is None else torch.cat((values, context), dim=-1)
            source = source.float().transpose(0, 1).flatten(1)
            hidden = F.layer_norm(source, (source.size(-1),)) @ down.float()
            residual = (F.silu(hidden) @ up.float()).reshape(values.size(1), values.size(0), values.size(2))
            return values.float() + residual.transpose(0, 1)


def _word_span_log_weights(indices, starts, ends, band_width):
    """Keep a flat word span with Gaussian falloff over neighboring text occurrences."""
    distance = (starts[:, None] - indices).clamp_min(0) + (indices - ends[:, None] + 1).clamp_min(0)
    if isinstance(band_width, torch.Tensor):
        band_width = band_width.detach().to(device=distance.device, dtype=torch.float32)[:, None]
    return -0.5 * (distance.float() / band_width).square()


def _attention_readout_chunk(query, key, rows, text_keys, mask, sliding_window):
    with torch.autocast(device_type=query.device.type, enabled=False):
        scores = query.float() @ key.float().transpose(-1, -2) / math.sqrt(query.size(-1))
        key_positions = torch.arange(key.size(1), device=key.device)[None, None, :]
        visible = (key_positions <= rows[None, :, None]) & _mask_visibility(mask)
        if sliding_window is not None:
            visible &= key_positions > rows[None, :, None] - sliding_window
        if mask.dtype != torch.bool:
            scores = scores + mask.float()
        valid = visible.any(-1, keepdim=True)
        scores = scores.masked_fill(~visible, -torch.inf).masked_fill(~valid, 0.0)
        probabilities = scores.softmax(-1).masked_fill(~visible, 0.0)
        text = probabilities.index_select(-1, text_keys)
        blank = (1.0 - text.sum(-1, keepdim=True)).clamp_min(0.0) * valid
        return torch.cat((text, blank), dim=-1)


def _alignment_chunk(
    query,
    key,
    value,
    rows,
    text_keys,
    centers,
    mask,
    prior_strength,
    band_width,
    dropout_p,
    look_back_tokens,
    look_ahead_tokens,
    token_ends=None,
    token_band_width=None,
    ordinary_output=None,
    word_band_key_map=None,
):
    with torch.autocast(device_type=query.device.type, enabled=False):
        if (
            token_ends is not None
            and token_band_width is not None
            and not prior_strength
            and _can_fuse_word_band(query, key, mask)
            and mask.ndim == 3
            and all(
                size in (1, extent) for size, extent in zip(mask.shape, (query.size(0), query.size(1), key.size(1)))
            )
        ):
            loss, valid = _fused_word_band_qk_loss(
                query, key, text_keys, centers, token_ends, rows, mask, token_band_width, word_band_key_map
            )
            return loss, query.new_empty((0,)), valid
        scores = torch.matmul(query.float(), key.float().transpose(-1, -2)) / math.sqrt(query.size(-1))
        causal = torch.arange(key.size(1), device=query.device)[None, None, :] <= rows[None, :, None]
        visible = causal & _mask_visibility(mask)
        if mask.dtype != torch.bool:
            scores = scores + mask.float()
        scores = scores.masked_fill(~visible, -torch.inf)
        if token_ends is not None:
            indices = torch.arange(text_keys.numel(), device=query.device)[None, :]
            spans = (indices >= centers[:, None]) & (indices < token_ends[:, None])
            text_visible = visible.expand(query.size(0), -1, -1).index_select(-1, text_keys)
            target_visible = text_visible & spans[None]
            valid = target_visible.any(dim=-1)
            # Sanitizing empty head/query pairs keeps all-masked logsumexp gradients finite.
            safe_scores = scores.masked_fill(~valid[..., None], 0.0)
            word_scores = safe_scores.index_select(-1, text_keys)
            if token_band_width is None:
                word_scores = word_scores.masked_fill(~target_visible, -torch.inf)
            else:
                log_weights = _word_span_log_weights(indices, centers, token_ends, token_band_width)
                word_scores = (word_scores + log_weights[None]).masked_fill(~text_visible, -torch.inf)
            word_scores = word_scores.masked_fill(~valid[..., None], 0.0)
            losses = safe_scores.logsumexp(dim=-1) - word_scores.logsumexp(dim=-1)
            loss = losses.masked_fill(~valid, 0.0).sum()
            if token_band_width is None:
                return loss, valid.sum()
            if not prior_strength:
                return loss, query.new_empty((0,)), valid.sum()
            target = log_weights.exp()[None].expand(query.size(0), -1, -1)
            scores = safe_scores
        else:
            log_probs = F.log_softmax(scores, dim=-1)
            token_distance = torch.arange(text_keys.numel(), device=query.device)[None, :] - centers[:, None]
            distance = (token_distance - look_ahead_tokens).clamp_min(0) + (
                -token_distance - look_back_tokens
            ).clamp_min(0)
            target = torch.exp(-0.5 * (distance.float() / band_width).square())
            text_visible = visible.expand(query.size(0), -1, -1).index_select(-1, text_keys)
            target = target[None, :, :] * text_visible
            target = (target / target.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)).detach()
            text_log_probs = log_probs.index_select(-1, text_keys)
            loss = -(target * torch.where(target > 0, text_log_probs, 0.0)).sum()
            if not prior_strength:
                return loss, query.new_empty((0,))
        prior = torch.full_like(scores, 1e-6)
        prior = prior.scatter(-1, text_keys[None, None, :].expand_as(target), target.clamp_min(1e-6))
        prior = (1.0 - prior_strength) + prior_strength * prior
        probabilities = F.softmax(scores + prior.log(), dim=-1)
        probabilities = F.dropout(probabilities, p=dropout_p, training=dropout_p > 0)
        guided_output = torch.matmul(probabilities, value.float()).to(dtype=query.dtype)
        if token_ends is not None:
            guided_output = torch.where(valid[..., None], guided_output, ordinary_output)
            return loss, guided_output, valid.sum()
        return loss, guided_output


def _validate_turn(turn, query, query_length, batch_size):
    if type(turn.batch_index) is not int or not 0 <= turn.batch_index < batch_size:
        raise ValueError('Attention alignment batch_index is out of range')
    if turn.band_width is not None and (
        turn.token_end_indices is None
        or isinstance(turn.band_width, bool)
        or not isinstance(turn.band_width, (int, float))
        or not math.isfinite(turn.band_width)
        or turn.band_width <= 0
    ):
        raise ValueError('Per-turn band_width requires word spans and a finite positive scalar')
    fields = (turn.query_positions, turn.key_positions, turn.token_indices)
    if turn.token_end_indices is not None:
        fields += (turn.token_end_indices,)
    for field in fields:
        if field.ndim != 1 or field.dtype not in (torch.int32, torch.int64) or field.device != query.device:
            raise ValueError(
                'Attention alignment positions and indices must be 1D integer tensors on the query device'
            )
    if turn.query_positions.shape != turn.token_indices.shape:
        raise ValueError('Each guided query requires one teacher token index')
    if turn.token_end_indices is not None:
        if turn.token_end_indices.shape != turn.token_indices.shape:
            raise ValueError('Each word-span start requires one exclusive end index')
    lengths = [field.numel() for field in fields]
    values = torch.cat([field.detach() for field in fields]).cpu().split(lengths)
    query_positions, key_positions, token_indices = [field.tolist() for field in values[:3]]
    if turn.token_end_indices is not None:
        ends = values[3].tolist()
        if any(start < 0 or start >= end or end > len(key_positions) for start, end in zip(token_indices, ends)):
            raise ValueError('Word-span indices must satisfy 0 <= start < end <= text key count')
    for positions in (query_positions, key_positions):
        if any(position < 0 or position >= query_length for position in positions) or any(
            right <= left for left, right in zip(positions, positions[1:])
        ):
            raise ValueError(
                'Attention alignment positions must be strictly increasing and within the decoder timeline'
            )
    return query_positions


def _select_attention_mask(mask, batch_index, heads, rows, key_length):
    if mask.ndim == 2:
        return mask[batch_index, :key_length].bool()[None, None, :].expand(heads.numel(), rows.numel(), -1)
    batch_mask = mask[batch_index if mask.size(0) > 1 else 0]
    if batch_mask.size(0) == 1:
        batch_mask = batch_mask.expand(heads.numel(), -1, -1)
    else:
        batch_mask = batch_mask.index_select(0, heads)
    if batch_mask.size(1) == 1:
        return batch_mask[:, :, :key_length].expand(-1, rows.numel(), -1)
    return batch_mask.index_select(1, rows)[:, :, :key_length]


def _select_center_mask(mask, batch_index, heads, rows, centers):
    if mask.ndim == 2:
        return mask[batch_index, centers].bool()[None, :].expand(heads.numel(), -1)
    selected_batch = batch_index if mask.size(0) > 1 else 0
    selected_heads = heads if mask.size(1) > 1 else torch.zeros_like(heads)
    selected_rows = rows if mask.size(2) > 1 else torch.zeros_like(rows)
    return mask[selected_batch, selected_heads[:, None], selected_rows[None, :], centers[None, :]]


def _mask_visibility(mask):
    if mask.dtype == torch.bool:
        return mask
    if not mask.is_floating_point():
        return mask != 0
    return torch.isfinite(mask) & (mask > torch.finfo(mask.dtype).min / 2)


def _index(value, name, minimum=0):
    try:
        result = operator.index(value)
    except TypeError:
        raise ValueError(f'{name} must be an integer >= {minimum}') from None
    if isinstance(value, bool) or result < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return result


def _probability_setting(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f'{name} must be finite and in [0, 1]')
    return float(value)


def _nonnegative_setting(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be finite and nonnegative')
    return float(value)


def _time(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be a finite nonnegative time')
    return float(value)


def _crop_frames(trace, tokenizer, start_time, end_time, turn_index):
    frames = []
    codec_step = float(trace.get('codec_frame_seconds', 0.0))
    for original in trace['frames']:
        if turn_index is not None and original.get('turn_index', 0) != turn_index:
            continue
        frame = _crop_interval(original, start_time, end_time)
        if frame is None:
            continue
        frame['source_frame_index'] = original['frame_index']
        frame['frame_index'] = len(frames)
        for name in ('codec_frame_start', 'codec_frame_end', 'valid_codec_frames'):
            if name in original:
                frame[f'source_{name}'] = original[name]
        # Seconds remain exact for arbitrary waveform crops. Integer codec
        # indices describe only intervals whose boundaries lie on that grid.
        left = _codec_grid_index(frame['start'], codec_step)
        right = _codec_grid_index(frame['end'], codec_step)
        if _codec_grid_index(start_time, codec_step) is None or left is None or right is None:
            frame.update(codec_frame_start=None, codec_frame_end=None, valid_codec_frames=None)
        else:
            frame.update(codec_frame_start=left, codec_frame_end=right, valid_codec_frames=right - left)
        assignments = []
        for assignment in original.get('assignments', []):
            clipped = _crop_interval(assignment, start_time, end_time)
            if clipped is not None:
                _label_frame(clipped, tokenizer)
                assignments.append(clipped)
        if 'assignments' in original:
            frame['assignments'] = assignments
        if assignments:
            # A partial crop may remove the source query's final subdivision.
            # Its retained endpoint is then the last surviving assignment.
            for name in (
                'token_index',
                'token_id',
                'token',
                'text_key_position',
                'confidence',
                'attention_confidence',
                'forced',
                'text_attention_mass',
                'margin',
                'status',
            ):
                if name in assignments[-1]:
                    frame[name] = assignments[-1][name]
        _label_frame(frame, tokenizer)
        frames.append(frame)
    return frames


def _crop_interval(record, start_time, end_time):
    left, right = max(float(record['start']), start_time), min(float(record['end']), end_time)
    if right <= left:
        return None
    clipped = copy.deepcopy(record)
    clipped.update(start=left - start_time, end=right - start_time)
    if left != record['start'] or right != record['end']:
        clipped['clipped'] = True
    if record.get('emitted_at') is not None:
        clipped['emitted_at'] = float(record['emitted_at']) - start_time
    if clipped.get('forced', False):
        clipped['confidence'] = 0.0
    return clipped


def _codec_grid_index(seconds, step):
    if not math.isfinite(step) or step <= 0:
        return None
    value = seconds / step
    rounded = round(value)
    return rounded if abs(value - rounded) <= 1e-7 else None


def _label_frame(record, tokenizer):
    if record.get('token_id') is not None:
        record['token'] = _label(tokenizer, record['token_id'], record.get('token'))


def _label(tokenizer, token_id, existing=None):
    if existing is not None:
        return existing
    return _token_label(tokenizer, token_id) if tokenizer is not None else str(token_id)


def _token_label(tokenizer, token_id):
    components = getattr(tokenizer, 'tokenizers', None)
    if components is not None:
        for name, component in components.items():
            offset = tokenizer.tokenizer_offsets[name]
            if offset <= token_id < offset + tokenizer.num_tokens_per_tokenizer[name]:
                tokenizer, token_id = component, token_id - offset
                break
        else:
            return str(token_id)
    convert = getattr(tokenizer, 'convert_ids_to_tokens', None)
    if callable(convert):
        return str(convert(token_id))
    tokens = getattr(tokenizer, 'tokens', None)
    if tokens is not None and 0 <= token_id < len(tokens):
        return str(tokens[token_id])
    return str(token_id)


def _values(value: torch.Tensor | Sequence[Any]) -> list[Any]:
    return value.detach().cpu().tolist() if isinstance(value, torch.Tensor) else list(value)


def _can_fuse_word_band(query, key, mask):
    return (
        triton is not None
        and query.is_cuda
        and key.device == query.device
        and query.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and key.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and 0 < key.size(-2) <= 8192
        and not torch.compiler.is_compiling()
        and (
            mask is None
            or (
                mask.device == query.device
                and not mask.requires_grad
                and mask.dtype in (torch.bool, torch.int32, torch.int64, torch.float16, torch.bfloat16, torch.float32)
            )
        )
    )


def _make_word_band_key_map(text_keys, key_length):
    key_map = torch.full((key_length,), -1, device=text_keys.device, dtype=torch.int32)
    key_map.scatter_(0, text_keys.long(), torch.arange(text_keys.numel(), device=text_keys.device, dtype=torch.int32))
    return key_map


def _fused_word_band_qk_loss(query, key, text_keys, centers, ends, rows, mask, bandwidth, key_map=None):
    """Return summed loss/count; retain Q/K and row statistics, not score matrices."""
    if triton is None or not query.is_cuda:
        raise RuntimeError('Fused Q/K word-band loss requires Triton and CUDA')
    if query.ndim != 3 or key.ndim != 3 or query.size(0) != key.size(0) or query.size(-1) != key.size(-1):
        raise ValueError('Expected query [H,R,D] and key [H,K,D]')
    if bandwidth <= 0:
        raise ValueError('bandwidth must be positive')
    if not query.numel():
        return query.float().sum() * 0.0 + key.float().sum() * 0.0, torch.zeros(
            (), dtype=torch.long, device=query.device
        )
    if key_map is None:
        key_map = _make_word_band_key_map(text_keys, key.size(-2))
    return _WordBandQKLoss.apply(query, key, key_map, centers, ends, rows, mask, float(bandwidth))


class _WordBandQKLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, key_map, centers, ends, rows, mask, bandwidth):
        heads, queries, width = query.shape
        keys = key.size(-2)
        mask = mask.expand(heads, queries, keys)
        kind = 1 if mask.is_floating_point() else (0 if mask.dtype == torch.bool else 2)
        threshold = torch.finfo(mask.dtype).min / 2 if kind == 1 else 0.0
        loss = torch.empty((heads, queries), device=query.device, dtype=torch.float32)
        valid = torch.empty((heads, queries), device=query.device, dtype=torch.int32)
        normalizers = torch.empty((2, heads, queries), device=query.device, dtype=torch.float32)
        options = dict(
            R=queries,
            K=keys,
            C_STRIDE=centers.stride(0),
            E_STRIDE=ends.stride(0),
            Q_STRIDE=rows.stride(0),
            M0=mask.stride(0),
            M1=mask.stride(1),
            M2=mask.stride(2),
            MAP_STRIDE=key_map.stride(0),
            KIND=kind,
            MIN_MASK=threshold,
            WIDTH=bandwidth,
            BLOCK=triton.next_power_of_2(keys),
        )
        with torch.cuda.device(query.device), torch.autocast(device_type='cuda', enabled=False):
            scores = torch.matmul(query.float(), key.float().transpose(-1, -2)) / math.sqrt(width)
            _word_band_forward[(heads * queries,)](
                scores,
                key_map,
                centers,
                ends,
                rows,
                mask,
                loss,
                valid,
                normalizers,
                **options,
                num_warps=4 if keys <= 4096 else 8,
            )
        ctx.save_for_backward(query, key, key_map, centers, ends, rows, mask, valid, normalizers)
        ctx.options = options
        count = valid.sum(dtype=torch.long)
        ctx.mark_non_differentiable(count)
        return loss.sum(), count

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss, grad_count):
        query, key, key_map, centers, ends, rows, mask, valid, normalizers = ctx.saved_tensors
        with torch.cuda.device(query.device), torch.autocast(device_type='cuda', enabled=False):
            query_float, key_float = query.float(), key.float()
            scale = math.sqrt(query.size(-1))
            scores = torch.matmul(query_float, key_float.transpose(-1, -2)) / scale
            gradient = torch.empty_like(scores)
            _word_band_backward[(query.size(0) * query.size(1),)](
                scores,
                key_map,
                centers,
                ends,
                rows,
                mask,
                valid,
                normalizers,
                grad_loss,
                gradient,
                **ctx.options,
                num_warps=4 if key.size(-2) <= 4096 else 8,
            )
            # Match DivBackward before MatmulBackward; gradients return in source dtype.
            gradient.div_(scale)
            query_gradient = torch.matmul(gradient, key_float).to(query.dtype) if ctx.needs_input_grad[0] else None
            key_gradient = (
                torch.matmul(gradient.transpose(-1, -2), query_float).to(key.dtype)
                if ctx.needs_input_grad[1]
                else None
            )
        return query_gradient, key_gradient, None, None, None, None, None, None


if triton is not None:

    @triton.jit
    def _word_band_row(
        S,
        Map,
        Centers,
        Ends,
        Rows,
        Mask,
        pid,
        offsets,
        R,
        K,
        C_STRIDE: tl.constexpr,
        E_STRIDE: tl.constexpr,
        Q_STRIDE: tl.constexpr,
        M0,
        M1,
        M2,
        MAP_STRIDE: tl.constexpr,
        KIND: tl.constexpr,
        MIN_MASK: tl.constexpr,
        WIDTH: tl.constexpr,
    ):
        head, row = pid // R, pid % R
        qpos = tl.load(Rows + row * Q_STRIDE)
        center = tl.load(Centers + row * C_STRIDE)
        end = tl.load(Ends + row * E_STRIDE)
        ordinal = tl.load(Map + offsets * MAP_STRIDE, offsets < K, other=-1)
        bias = tl.load(Mask + head * M0 + row * M1 + offsets * M2, offsets < K, other=0)
        visible = (offsets < K) & (offsets <= qpos)
        if KIND == 0:
            visible = visible & bias
        elif KIND == 1:
            visible = visible & (bias > MIN_MASK) & (tl.abs(bias) != float('inf'))
        else:
            visible = visible & (bias != 0)
        score = tl.load(S + pid * K + offsets, offsets < K, other=0)
        if KIND != 0:
            score = score + bias.to(tl.float32)
        score = tl.where(visible, score, float('-inf'))
        distance = (tl.maximum(center - ordinal, 0) + tl.maximum(ordinal - end + 1, 0)).to(tl.float32)
        distance = distance / WIDTH
        weighted = tl.where(visible & (ordinal >= 0), score - 0.5 * distance * distance, float('-inf'))
        valid = tl.sum((visible & (ordinal >= center) & (ordinal < end)).to(tl.int32), axis=0) > 0
        return score, weighted, valid

    @triton.jit
    def _word_band_forward(
        S,
        Map,
        Centers,
        Ends,
        Rows,
        Mask,
        Loss,
        Valid,
        Norm,
        R,
        K,
        C_STRIDE: tl.constexpr,
        E_STRIDE: tl.constexpr,
        Q_STRIDE: tl.constexpr,
        M0,
        M1,
        M2,
        MAP_STRIDE: tl.constexpr,
        KIND: tl.constexpr,
        MIN_MASK: tl.constexpr,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offsets = tl.arange(0, BLOCK)
        score, weighted, valid = _word_band_row(
            S,
            Map,
            Centers,
            Ends,
            Rows,
            Mask,
            pid,
            offsets,
            R,
            K,
            C_STRIDE,
            E_STRIDE,
            Q_STRIDE,
            M0,
            M1,
            M2,
            MAP_STRIDE,
            KIND,
            MIN_MASK,
            WIDTH,
        )
        # Invalid rows contribute zero and have finite saved normalizers.
        score = tl.where(valid, score, 0.0)
        weighted = tl.where(valid, weighted, 0.0)
        maximum = tl.max(score, axis=0)
        word_maximum = tl.max(weighted, axis=0)
        denominator = maximum + tl.log(tl.sum(tl.exp(score - maximum), axis=0))
        numerator = word_maximum + tl.log(tl.sum(tl.exp(weighted - word_maximum), axis=0))
        tl.store(Loss + pid, tl.where(valid, denominator - numerator, 0.0))
        tl.store(Valid + pid, valid.to(tl.int32))
        tl.store(Norm + pid, denominator)
        tl.store(Norm + tl.num_programs(0) + pid, numerator)

    @triton.jit
    def _word_band_backward(
        S,
        Map,
        Centers,
        Ends,
        Rows,
        Mask,
        Valid,
        Norm,
        GradLoss,
        GradS,
        R,
        K,
        C_STRIDE: tl.constexpr,
        E_STRIDE: tl.constexpr,
        Q_STRIDE: tl.constexpr,
        M0,
        M1,
        M2,
        MAP_STRIDE: tl.constexpr,
        KIND: tl.constexpr,
        MIN_MASK: tl.constexpr,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offsets = tl.arange(0, BLOCK)
        score, weighted, _ = _word_band_row(
            S,
            Map,
            Centers,
            Ends,
            Rows,
            Mask,
            pid,
            offsets,
            R,
            K,
            C_STRIDE,
            E_STRIDE,
            Q_STRIDE,
            M0,
            M1,
            M2,
            MAP_STRIDE,
            KIND,
            MIN_MASK,
            WIDTH,
        )
        valid = tl.load(Valid + pid) != 0
        denominator = tl.load(Norm + pid)
        numerator = tl.load(Norm + tl.num_programs(0) + pid)
        gradient = (tl.exp(score - denominator) - tl.exp(weighted - numerator)) * tl.load(GradLoss)
        tl.store(GradS + pid * K + offsets, tl.where(valid, gradient, 0.0), offsets < K)


def _blank_alignment_loss(probabilities, request):
    prototype = probabilities[0] if probabilities else torch.zeros(())
    zero = prototype.sum() * 0.0
    frame_sum = monotonic_sum = weighted_monotonic_sum = count = correct = text_mass = zero
    true_blank = predicted_blank = target_blank = blank_frames = invalid_paths = zero
    for values, turn, targets in zip(probabilities, request.turns, request.blank_alignment):
        if values.shape != (turn.query_positions.numel(), turn.key_positions.numel() + 1):
            raise ValueError('Readout probabilities must match requested query and text counts')
        masks = build_blank_alignment_targets(turn, targets)
        masks = {key: value.to(values.device) for key, value in masks.items()}
        spans = targets.word_spans.to(device=values.device, dtype=torch.long)
        prefix = F.pad(values[:, :-1].float().cumsum(-1), (1, 0))
        words = (prefix[:, spans[:, 1]] - prefix[:, spans[:, 0]]).clamp_min(0)
        visible = (
            turn.key_positions.to(values.device)[spans[:, 0]][None] <= turn.query_positions.to(values.device)[:, None]
        )
        valid = (values.sum(-1) > 0) & (masks['blank_mask'] | (masks['word_mask'] & visible).any(-1))
        selected_words = words * masks['word_mask']
        selected_blank = values[:, -1:].float() * masks['blank_mask'][:, None]
        selected = torch.cat((selected_blank, selected_words), -1)
        mass = selected.sum(-1)
        frame_sum = frame_sum - mass.clamp_min(torch.finfo(torch.float32).tiny).log().masked_fill(~valid, 0).sum()
        count = count + valid.sum()
        raw = torch.cat((values[:, -1:].float(), words), -1)
        prediction = raw.detach().argmax(-1)
        allowed = torch.cat((masks['blank_mask'][:, None], masks['word_mask']), -1)
        correct = correct + (allowed.gather(-1, prediction[:, None]).squeeze(-1) & valid).sum()
        text_mass = text_mass + values[:, :-1].sum(-1).masked_fill(~valid, 0).sum()
        labelled = (masks['frame_targets'] >= 0) & valid
        target = masks['frame_targets'] == 0
        predicted = prediction == 0
        true_blank = true_blank + (target & predicted & labelled).sum()
        predicted_blank = predicted_blank + (predicted & labelled).sum()
        target_blank = target_blank + (target & labelled).sum()
        blank_frames = blank_frames + labelled.sum()
        # OTHER retains excluded temporal-window mass rather than renormalizing it away.
        other = (values.sum(-1, keepdim=True).float() - selected.sum(-1, keepdim=True)).clamp_min(0)
        coarse = torch.cat((selected, other), -1)[valid]
        monotonic, invalid = _blank_alignment_forward_sum(coarse, spans.size(0))
        monotonic_sum = monotonic_sum + monotonic
        weighted_monotonic_sum = weighted_monotonic_sum + targets.monotonic_loss_weight * monotonic
        invalid_paths = invalid_paths + invalid
    denominator = count.clamp_min(1)
    precision = true_blank / predicted_blank.clamp_min(1)
    recall = true_blank / target_blank.clamp_min(1)
    return (frame_sum + weighted_monotonic_sum) / denominator, dict(
        valid_frames=count.detach(),
        accuracy=(correct / denominator).detach(),
        text_mass=(text_mass / denominator).detach(),
        frame_loss=(frame_sum / denominator).detach(),
        monotonic_loss=(monotonic_sum / denominator).detach(),
        monotonic_loss_weighted=(weighted_monotonic_sum / denominator).detach(),
        invalid_paths=invalid_paths.detach(),
        blank_precision=precision.detach(),
        blank_recall=recall.detach(),
        blank_f1=(2 * precision * recall / (precision + recall).clamp_min(torch.finfo(torch.float32).tiny)).detach(),
        blank_true_positives=true_blank.detach(),
        blank_predicted_frames=predicted_blank.detach(),
        blank_target_frames=target_blank.detach(),
        blank_supervised_frames=blank_frames.detach(),
    )


def _blank_alignment_forward_sum(probabilities, words):
    """Score ordered occurrence paths; a detached hard-mask probe rejects bad timing.

    The differentiable CTC pass uses a normalized numerical floor, preventing
    undefined gradients at exact-zero emissions. Mask-infeasible turns contribute
    finite graph-connected zero and are counted, rather than aborting training.
    """
    frames = probabilities.size(0)
    if not frames:
        return probabilities.sum() * 0.0, probabilities.new_tensor(float(words > 0))
    probabilities = probabilities / probabilities.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    labels = torch.arange(1, words + 1, device=probabilities.device)
    lengths = torch.tensor([frames], dtype=torch.long)
    target_lengths = torch.tensor([words], dtype=torch.long)
    with torch.no_grad():
        hard = probabilities.detach().log()[:, None]
        feasible = torch.isfinite(
            F.ctc_loss(hard, labels, lengths, target_lengths, blank=0, reduction='sum', zero_infinity=False)
        )
    safe = F.log_softmax(probabilities.clamp_min(torch.finfo(torch.float32).tiny).log(), -1)[:, None]
    loss = F.ctc_loss(safe, labels, lengths, target_lengths, blank=0, reduction='sum', zero_infinity=True)
    return torch.where(feasible, loss, safe.sum() * 0.0), (~feasible).to(probabilities.dtype)
