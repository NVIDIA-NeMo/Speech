# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in passive V2 attention observation and trained alignment readout.

Native Q/K copies are graph-safe; grouped K history is retained per request.
request dispatch and timestamp transport stay outside CUDA graphs. Ordinary
attention and all sampling execute unchanged. The native path decoder runs in
the consuming frontend, keeping Python path decoding off the GPU worker loop.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import torch
from easymagpie_vllm_omni.device_fast_readout import DeviceAwareFastCausalReadout as FastCausalReadout
from easymagpie_vllm_omni.device_fast_readout import FastReadoutCache
from easymagpie_vllm_omni.timestamps import load_attention_readout, load_timestamp_runtime, pack_alignment_packet


class V2TimestampObserver:
    """Publish selected-head or trained all-layer causal text-key posteriors."""

    def __init__(self, model, vllm_config):
        if model.arch.acoustic_predictor_type != 'acoustic_codes_predictor':
            raise ValueError('Attention timestamps currently require the V2 acoustic predictor architecture')
        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise ValueError('V2 attention timestamps currently require tensor/pipeline parallel size one')
        if vllm_config.cache_config.enable_prefix_caching:
            raise ValueError('V2 attention timestamps require --no-enable-prefix-caching')
        self.model = model
        config = json.loads((Path(model.model_path) / 'config.json').read_text())
        if not config.get('timestamp_runtime_file'):
            raise ValueError('Reconvert the checkpoint to bundle the native timestamp runtime')
        device = model._combined_embeddings.device
        self.readout = load_attention_readout(model.model_path, device)
        self.runtime = load_timestamp_runtime(model.model_path) if self.readout is not None else None
        if self.readout is None and getattr(model, '_cfg_enabled', False):
            raise ValueError('Selected-head V2 attention timestamps currently require CFG off')
        settings = config.get('timestamp_config') or {}
        self.blank_threshold = settings.get('blank_threshold') if self.readout is not None else None
        self.include_blank = (
            self.blank_threshold is not None or config.get('timestamp_decoder') == 'lattice_original_scores'
        )
        backend = config.get('timestamp_readout_backend', 'auto')
        if backend not in ('auto', 'native', 'triton'):
            raise ValueError('timestamp_readout_backend must be auto, native, or triton')
        self.fast_readout = None
        if self.readout is not None and backend != 'native' and not self.readout.qk_adapters:
            if device.type == 'cuda' or backend == 'triton':
                self.fast_readout = FastCausalReadout(self.readout, self.runtime)
        elif backend == 'triton':
            raise ValueError('The Triton backend requires a trained readout without Q/K adapters')
        blocks = [
            (i, layer.mixer)
            for i, layer in enumerate(model.backbone.layers)
            if getattr(layer, 'mixer', None).__class__.__name__ == 'NemotronHAttention'
        ]
        if not blocks:
            raise ValueError('Timestamp recording requires main-backbone full-attention layers')
        self.blocks = blocks
        if self.readout is not None:
            if self.readout.num_layers != len(blocks) or any(
                attention.num_heads != self.readout.num_heads for _, attention in blocks
            ):
                raise ValueError('Exported attention readout does not match the backbone attention layers/heads')
            if any(adapter.use_attended_values for adapter in self.readout.qk_adapters):
                raise ValueError('vLLM attention readout does not support attended-value adapters')
            self.block_index = self.head = self.kv_head = None
        else:
            selection = settings.get('layer', 'middle')
            ordinal = len(blocks) // 2 if selection == 'middle' else int(selection)
            if not 0 <= ordinal < len(blocks):
                raise ValueError('Timestamp layer is outside the main-backbone full-attention layers')
            self.block_index, attention = blocks[ordinal]
            self.head = int(settings.get('head', 0))
            if not 0 <= self.head < attention.num_heads:
                raise ValueError('Timestamp head is outside the main-backbone query heads')
            self.kv_head = self.head // (attention.num_heads // attention.num_kv_heads)
            self.head_dim = attention.head_dim
            self.scaling = attention.scaling
        self.max_len = int(vllm_config.model_config.max_model_len)
        self.text_bos_id = int(config.get('text_bos_id', model.text_eos_id - 1))
        self.text_pad_id = int(config.get('text_pad_id', model.text_eos_id + 1))
        from easymagpie_vllm_omni.codec.config import EasyMagpieCodecConfig

        codec = EasyMagpieCodecConfig(**json.loads((Path(model.model_path) / 'codec_native/config.json').read_text()))
        self.codec_frame_seconds = codec.samples_per_codec_frame / codec.output_sample_rate
        if self.readout is not None and config.get('timestamp_frame_seconds') is not None:
            seconds = float(config['timestamp_frame_seconds'])
            if not math.isfinite(seconds) or seconds <= 0 or not math.isclose(seconds, self.codec_frame_seconds):
                raise ValueError('The exported timestamp frame clock does not match the converted codec')
            self.codec_frame_seconds = seconds
        self.stacking = model.arch.frame_stacking_factor
        self.chunk_head = (
            self.fast_readout.device_step_graphs.fusion.chunked if self.fast_readout is not None else None
        )
        if self.chunk_head is not None and self.stacking != 1:
            raise ValueError('Chunk timestamps currently require one codec frame per AR step')
        self._queries = []
        self._states: dict[str, _RequestState] = {}
        self.output_packets = []
        self._wire_cache = {}
        self._fused_wire = os.environ.get("EASYMAGPIE_FUSED_TIMESTAMP_WIRE", "0") == "1"
        kwargs = dict(device=model._combined_embeddings.device, dtype=model._combined_embeddings.dtype)
        size = vllm_config.scheduler_config.max_num_batched_tokens
        if self.readout is not None:
            self._query = tuple(
                torch.empty(size, attention.num_heads, attention.head_dim, **kwargs) for _, attention in blocks
            )
            self._key = tuple(
                torch.empty(size, attention.num_kv_heads, attention.head_dim, **kwargs) for _, attention in blocks
            )
            self._hooks = [self._capture_layer(index, attention) for index, (_, attention) in enumerate(blocks)]
            return
        self._query = torch.empty(size, self.head_dim, **kwargs)
        self._key = torch.empty(size, self.head_dim, **kwargs)

        def capture(_module, args):
            query, key = args[:2]
            count = query.shape[0]
            self._query[:count].copy_(query.reshape(count, attention.num_heads, self.head_dim)[:, self.head])
            self._key[:count].copy_(key.reshape(count, attention.num_kv_heads, self.head_dim)[:, self.kv_head])

        self._hook = attention.attn.register_forward_pre_hook(capture)

    def _capture_layer(self, index, attention):
        def capture(_module, args):
            query, key = args[:2]
            count = query.shape[0]
            self._query[index][:count].copy_(query.reshape(count, attention.num_heads, attention.head_dim))
            self._key[index][:count].copy_(key.reshape(count, attention.num_kv_heads, attention.head_dim))

        return attention.attn.register_forward_pre_hook(capture)

    def register_query(
        self,
        input_ids,
        info,
        update,
        batch_start,
        *,
        text_context=None,
        context_key=None,
        phoneme_positions=(),
        phoneme_content=None,
        text_start_position=None,
    ):
        """Record CPU request identity and the exact positions of consumed source tokens."""
        request_id = info.get('request_id')
        if request_id is None:
            return  # Synthetic memory profiling/capture has no logical requests.
        enabled = bool(info.get('return_timestamps', False)) and info.get('cfg_role') != 'uncond'
        length = int(input_ids.shape[0])
        offset = int(info['_omni_num_computed_tokens'])
        prefill = bool(info['_omni_is_prefill'])
        decode_offset = int(info.get('decode_offset', 0) or 0)
        state = self._states.get(request_id)
        if self.readout is not None and enabled and state is not None and prefill and offset >= state.prompt_end:
            raise ValueError('Attention readout timestamps require a new request for each response')
        # Async scheduling can already have queued another step when EOS is
        # sampled. Retain the closed state until finished_req_ids arrives;
        # neither recreate it mid-sequence nor publish audio beyond EOS.
        enabled = enabled and not (state is not None and state.closed)
        self._queries.append((request_id, batch_start, length, offset, prefill, decode_offset, enabled))
        if not enabled:
            return
        if self.readout is None and not info.get('speaker_id'):
            raise ValueError('V2 attention timestamps currently require a known speaker_id')
        if state is None:
            if offset != 0:
                raise ValueError('Timestamp recording must start with the first request prefill')
            if self.readout is not None:
                keys = tuple(value.new_empty(self.max_len, value.size(1), value.size(2)) for value in self._key)
            else:
                keys = self._key.new_empty(self.max_len, self.head_dim)
            state = _RequestState(keys=keys, prompt_end=int(info['_omni_prompt_len']))
            self._states[request_id] = state
            from easymagpie_vllm_omni.device_phoneme_positions import DevicePhonemePositions

            state.device_phonemes = DevicePhonemePositions(self.max_len, self._key[0].device, deferred=True)
            state.gpu_closed = torch.zeros((), dtype=torch.bool, device=self._key[0].device)
            state.alignment_input_indices = []
            state.gpu_lattice = None
            mapping = info.get('_gpu_lattice_mapping')
            if mapping is not None:
                from easymagpie_vllm_omni.gpu_lattice import GpuWordLattice

                state.gpu_lattice = GpuWordLattice(
                    mapping['owners'],
                    mapping['word_count'],
                    self._key[0].device,
                    max_steps=self.max_len,
                    penalty=info.get('_gpu_lattice_penalty', 2.0),
                )

        mapping = info.get('_gpu_lattice_mapping')
        if mapping is not None and int(mapping.get('version', 0)) != getattr(state, 'gpu_mapping_version', -1):
            if state.gpu_lattice is None:
                from easymagpie_vllm_omni.gpu_lattice import GpuWordLattice

                state.gpu_lattice = GpuWordLattice([], 0, self._key[0].device, max_steps=self.max_len)
            state.gpu_lattice.update_mapping(mapping)
            state.gpu_mapping_version = int(mapping.get('version', 0))
        state.gpu_debug = bool(info.get('_gpu_timestamp_debug', getattr(state, 'gpu_debug', False)))
        if offset != state.key_length:
            raise ValueError('Timestamp K history is incomplete; restart a preempted request with a new request ID')
        if self.readout is not None:
            if text_context is not None:
                state.text_context = (
                    text_context.detach().to(device=self._key[0].device, dtype=torch.float32).reshape(1, -1)
                )
            if text_context is not None:
                state.fast_cache.conditioning_key = context_key
            if self.readout.use_context_conditioning and state.text_context is None:
                raise ValueError('Context-conditioned readout requires pooled context-text embeddings')
            for position in phoneme_positions:
                position = int(position)
                if not offset <= position < offset + length or (state.phonemes and position <= state.phonemes[-1]):
                    raise ValueError('Consumed phoneme positions must increase within the current decoder chunk')
                state.phonemes.append(position)
            state.language = info.get('language')
        if not prefill and phoneme_content is not None:
            state.device_phonemes.append(phoneme_content, offset)
        state.next_decode_offset = int(update.get('decode_offset', decode_offset + (0 if prefill else 1)))
        state.phoneme_ended = update.get('phoneme_ended', info.get('phoneme_ended', False))
        tokens = update.get('text_tokens', info.get('text_tokens')) or []
        if prefill:
            prefix_count = int(info.get('text_prefill_num', 0) or 0)
            first_text_position = int(info['_omni_prompt_len']) - prefix_count
            if text_start_position is None:
                text_start_position = update.get(
                    'timestamp_current_text_start', info.get('timestamp_current_text_start')
                )
            if text_start_position is not None:
                first_text_position = int(text_start_position)
                prefix_count = int(
                    update.get(
                        'timestamp_current_text_count',
                        info.get('timestamp_current_text_count', int(info['_omni_prompt_len']) - first_text_position),
                    )
                )
                if not 0 <= first_text_position <= first_text_position + prefix_count <= int(info['_omni_prompt_len']):
                    raise ValueError('Current timestamp text rows must lie inside the request prefill')
                prefix = tokens[:prefix_count] or info.get('prefill_text_tokens') or []
            else:
                prefix = info.get('prefill_text_tokens') or tokens[:prefix_count]
            # Historical text and neutral USER-tail rows remain causal keys,
            # but only this response's consumed text is an alignment source.
            prefix_end = min(offset + length, first_text_position + prefix_count)
            for position in range(max(offset, first_text_position), prefix_end):
                index = position - first_text_position
                if index < len(prefix):
                    self._register_token(state, index, int(prefix[index]), position)
        elif decode_offset < len(tokens):
            self._register_token(state, decode_offset, int(tokens[decode_offset]), offset)

    @torch.no_grad()
    def finish_forward(self):
        queries, self._queries = self._queries, []
        self.output_packets = [torch.empty(0, dtype=torch.uint8) for _ in queries]
        active = [(i, q) for i, q in enumerate(queries) if q[-1]]
        if self.readout is None:
            self._finish_selected_head(active)
            return
        from easymagpie_vllm_omni.batched_key_history import copy_key_history

        if not copy_key_history(active, self._states, self._key, self.max_len):
            for _, (request_id, start, length, offset, *_) in active:
                state = self._states[request_id]
                if offset + length > self.max_len:
                    raise ValueError('Timestamp key history overflow')
                for stored, current in zip(state.keys, self._key):
                    stored[offset : offset + length].copy_(current[start : start + length])
                state.key_length += length
        steps = self.fast_readout.device_step_graphs if self.fast_readout is not None else None
        self._direct_readout_views = len(active) >= 4
        if steps is not None:
            steps.defer = True
        if steps is not None and steps.cohort_metadata and self._direct_readout_views:
            steps.cohort_stream = torch.cuda.current_stream(self._key[0].device)
        try:
            readouts = {i: self._readout_query(q, include_blank=True) for i, q in active}
            if steps is not None:
                steps.flush()
        finally:
            if steps is not None:
                steps.cohort_stream = None
        packets = []
        lattice_items = []
        indices = []
        progress = []
        progress_values = []
        progress_physical = []
        progress_closed = []
        progress_indices = []
        for i, q in active:
            request_id, start, length, offset, prefill, decode_offset, _ = q
            if prefill or decode_offset < self.model.speech_delay or readouts[i] is None:
                continue
            state = self._states[request_id]
            posterior = readouts[i]
            packet = dict(
                type='attention.observation',
                sequence=state.sequence,
                attention_block=None,
                attention_head=None,
                codec_frame_seconds=self.codec_frame_seconds,
                codec_frame_start=state.codec_frames,
                valid_codec_frames=self.stacking,
                registrations=state.pending_registrations,
                token_indices=list(range(len(state.positions))),
                audio_eos=False,
                source='attention_readout',
                attention_blocks=[j for j, _ in self.blocks],
                attention_heads_per_layer=self.readout.num_heads,
                readout_type=self.readout.readout_type,
            )
            physical = start + length - 1
            if state.gpu_lattice is not None:
                mapping = state.alignment_input_indices
                owner_key = (len(mapping), getattr(state.gpu_lattice, 'mapping_version', 0))
                if getattr(state, 'gpu_owner_count', None) != owner_key:
                    if mapping == list(range(len(mapping))):
                        state.gpu_owners = state.gpu_lattice.owners[: len(mapping)]
                    else:
                        index = torch.tensor(mapping, dtype=torch.long, pin_memory=True).to(
                            posterior.device, non_blocking=True
                        )
                        state.gpu_owners = state.gpu_lattice.owners.index_select(0, index)
                    state.gpu_owner_count = owner_key
                packet['_gpu_lattice_snapshot'] = True
                packet['_gpu_mapping_version'] = getattr(state, 'gpu_mapping_version', 0)
                if state.gpu_debug:
                    packet['_gpu_debug_posterior_words'] = state.gpu_lattice.words
                packets.append(packet)
                lattice_items.append((state.gpu_lattice, posterior, physical, state.gpu_owners))
                indices.append(i)
            else:
                if self.chunk_head is not None:
                    packet = self.chunk_head.enqueue(request_id, packet, posterior)
                    posterior = self.chunk_head.dummy
                progress.append(packet)
                progress_values.append(posterior)
                progress_physical.append(physical)
                progress_closed.append(state.gpu_closed)
                progress_indices.append(i)
            state.pending_registrations = []
            state.sequence += 1
            state.codec_frames += self.stacking
        if packets:
            from easymagpie_vllm_omni.batched_device_alignment_wire import pack_device_alignment_packets
            from easymagpie_vllm_omni.gpu_lattice import advance_lattice_batch

            values = [
                snapshot.view(torch.float32)
                for snapshot in advance_lattice_batch(
                    lattice_items, self.model._out_codes, stacking=self.stacking, audio_eos=self.model.audio_eos_id
                )
            ]
            values = [
                torch.cat((value, item[1])) if '_gpu_debug_posterior_words' in packet else value
                for value, item, packet in zip(values, lattice_items, packets)
            ]
            for i, packet in zip(indices, pack_device_alignment_packets(packets, values, include_blank=False)):
                self.output_packets[i] = packet
        if progress:
            from easymagpie_vllm_omni.device_progress_wire import pack_device_progress_packets

            packed = pack_device_progress_packets(
                progress,
                progress_values,
                progress_physical,
                progress_closed,
                self.model._out_codes,
                stacking=self.stacking,
                audio_eos=self.model.audio_eos_id,
            )
            for i, packet in zip(progress_indices, packed):
                self.output_packets[i] = packet

    def _finish_selected_head(self, active):
        """Preserve the passive selected-GQA-head path without a trained readout."""
        for _, (request_id, start, length, offset, *_rest) in active:
            state = self._states[request_id]
            if offset + length > self.max_len:
                raise ValueError('Timestamp key history exceeded max_model_len')
            state.keys[offset : offset + length].copy_(self._key[start : start + length])
            state.key_length += length
        audio_queries = [(i, q) for i, q in active if not q[4] and q[5] >= self.model.speech_delay]
        if not audio_queries:
            return
        indices = [q[1] + q[2] - 1 for _, q in audio_queries]
        codes = self.model._out_codes[indices].detach().cpu().tolist()
        for (packet_index, query), code_row in zip(audio_queries, codes, strict=True):
            request_id, start, length, *_ = query
            state = self._states[request_id]
            eos = [
                s
                for s in range(self.stacking)
                if any(
                    code_row[c * self.stacking + s] == self.model.audio_eos_id
                    for c in range(self.model.arch.num_audio_codebooks)
                )
            ]
            valid = min(eos) if eos else self.stacking
            q = self._query[start + length - 1].float().reshape(1, -1)
            k = state.keys[: state.key_length].float()
            logits = (q @ k.transpose(0, 1)).reshape(-1) * self.scaling
            if state.positions_gpu is None:
                state.positions_gpu = torch.tensor(state.positions, device=k.device, dtype=torch.long)
            # Keep every historical causal key in the denominator. Only the
            # current response's registered occurrences receive timestamps.
            probabilities = torch.softmax(logits, dim=-1).nan_to_num(0.0).index_select(0, state.positions_gpu)
            self.output_packets[packet_index] = pack_alignment_packet(
                {
                    'type': 'attention.observation',
                    'sequence': state.sequence,
                    'attention_block': self.block_index,
                    'attention_head': self.head,
                    'codec_frame_seconds': self.codec_frame_seconds,
                    'codec_frame_start': state.codec_frames,
                    'valid_codec_frames': valid,
                    'registrations': state.pending_registrations,
                    'token_indices': list(range(len(state.positions))),
                    'probabilities': probabilities.cpu().tolist(),
                    'audio_eos': bool(eos),
                }
            )
            state.pending_registrations = []
            state.sequence += 1
            state.codec_frames += valid
            if eos:
                state.closed = True

    def _readout_query(self, query, include_blank=False):
        request_id, start, length, offset, *_ = query
        state = self._states[request_id]
        if self.fast_readout is not None:
            values = None
            if getattr(self, '_direct_readout_views', False) and length == 1 and not query[4]:
                values = self.fast_readout.observe_existing_single(
                    self._query,
                    state.keys,
                    start=start,
                    key_length=state.key_length,
                    offset=offset,
                    text_positions=state.positions,
                    language=state.language,
                    cache=state.fast_cache,
                    device_phonemes=state.device_phonemes,
                )
            if values is not None:
                return values if include_blank else values[:-1]
            values = self.fast_readout.observe(
                tuple(q[start : start + length] for q in self._query),
                tuple(k[: state.key_length] for k in state.keys),
                offset=offset,
                text_positions=state.positions,
                phoneme_positions=state.phonemes,
                context=state.text_context,
                language=state.language,
                cache=state.fast_cache,
                device_phonemes=state.device_phonemes if query[2] == 1 and not query[4] else None,
            )
            return values if values is None or include_blank else values[:-1]
        if not state.positions:
            return None
        device = self._key[0].device
        first = max(offset, state.positions[0])
        if first >= offset + length:
            return None
        rows = torch.arange(first, offset + length, device=device)
        if state.positions_gpu is None:
            state.positions_gpu = torch.tensor(state.positions, device=device, dtype=torch.long)
        turn = self.runtime.AttentionAlignmentTurn(
            batch_index=0,
            query_positions=rows,
            key_positions=state.positions_gpu,
            token_indices=torch.zeros_like(rows),
            token_end_indices=torch.ones_like(rows),
            language=state.language,
            intermediate_positions=torch.tensor(state.phonemes, device=device, dtype=torch.long),
        )
        request = self.readout.prepare_request(
            self.runtime.AttentionReadoutRequest(
                [turn],
                composition_cache=state.composition_cache,
                encoder_cache=state.encoder_cache,
                text_context=state.text_context,
            )
        )
        positions = torch.arange(offset, offset + length, device=device)
        layers = []
        for index, (_, attention) in enumerate(self.blocks):
            q = self._query[index][start : start + length].permute(1, 0, 2).unsqueeze(0)
            k = state.keys[index][: state.key_length].permute(1, 0, 2)
            k = k.repeat_interleave(attention.num_heads // attention.num_kv_heads, dim=0).unsqueeze(0)
            layers.append(
                self.runtime.collect_attention_readout(q, k, request, cache_position=positions, layer_index=index)[0]
            )
        evidence = tuple(layers) if self.readout.use_attention_composition else torch.cat(layers, dim=0)
        probabilities = self.readout((evidence,), request=request)[0][-1]
        return probabilities if include_blank else probabilities[:-1]

    def cached_phoneme_content(self, info):
        if not self._fused_wire:
            return None
        state = self._states.get(info.get('request_id', info.get('req_id')))
        if state is None or state.next_phoneme_position != int(info['_omni_num_computed_tokens']):
            return None
        return state.next_phoneme_content

    def discard_requests(self, request_ids):
        """Release K history on completion, cancellation and generation-cap termination."""
        if self.chunk_head is not None:
            self.chunk_head.cancel(request_ids)
        for request_id in request_ids:
            state = self._states.pop(request_id, None)
            if state is not None and self.fast_readout is not None:
                self.fast_readout.device_step_graphs.release(state.fast_cache)

    def _register_token(self, state, input_index, token_id, key_position):
        if not 0 <= token_id < self.text_bos_id or token_id == self.text_pad_id:
            return  # Match NeMo's native content-key eligibility, including control/IPA exclusions.
        registration = {
            'token_index': len(state.positions),
            'input_token_index': input_index,
            'token_id': token_id,
            'text_key_position': key_position,
        }
        state.alignment_input_indices.append(input_index)
        state.positions.append(key_position)
        state.pending_registrations.append(registration)
        state.positions_gpu = None


@dataclass
class _RequestState:
    keys: torch.Tensor | tuple[torch.Tensor, ...]
    next_phoneme_position: int = -1
    next_phoneme_content: bool = False
    next_decode_offset: int = 0
    phoneme_ended: object = False
    prompt_end: int = 0
    key_length: int = 0
    positions: list[int] = field(default_factory=list)
    pending_registrations: list[dict] = field(default_factory=list)
    positions_gpu: torch.Tensor | None = None
    codec_frames: int = 0
    sequence: int = 0
    closed: bool = False
    phonemes: list[int] = field(default_factory=list)
    language: str | None = None
    text_context: torch.Tensor | None = None
    composition_cache: dict = field(default_factory=dict)
    encoder_cache: dict = field(default_factory=dict)
    fast_cache: FastReadoutCache = field(default_factory=FastReadoutCache)


def patch_alignment_transport() -> None:
    """Expose opt-in alignment/prediction deltas without accumulating old rows."""
    from vllm_omni.outputs import output_modality
    from vllm_omni.utils import mm_outputs

    keys = {
        'alignment',
        'generation_audio_codes',
        'generation_audio_valid',
        'generation_audio_eos',
        'generation_phoneme_tokens',
        'generation_phoneme_valid',
        'generation_head_triggered',
    }
    mm_outputs._CLIENT_MM_ROOT_KEYS = mm_outputs._CLIENT_MM_ROOT_KEYS | keys
    output_modality.DRAINABLE_MODALITIES.update(keys)
    for key in keys - {'alignment'}:
        output_modality.register_key_accumulation_strategy(key, output_modality.TensorAccumulationStrategy.CONCAT_DIM0)
