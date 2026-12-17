# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chunk-boundary neural readout with frame-owned causal input windows.

Attention composition and raw evidence history advance on the AR stream. The
learned encoder consumes independent, immutable past/current windows only when
the native CPU output confirms a codec chunk or a terminal tail is ready.
"""
from __future__ import annotations

import atexit
import itertools
import json
import os
import struct
import threading
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
import triton
import triton.language as tl

GPU_CAPTURE_LOCK = threading.RLock()


@dataclass
class ChunkWindow:
    data: torch.Tensor
    context: torch.Tensor
    meta: torch.Tensor
    text: torch.Tensor
    row: int
    language: int
    last_only: bool
    reference: torch.Tensor | None = None


class ChunkedTimestampHead:
    def __init__(self, head):
        if head.readout_type != 'causal_encoder' or head.qk_adapters:
            raise ValueError('Chunk timestamps require the causal encoder without Q/K adapters')
        if os.environ.get('EASYMAGPIE_GPU_LATTICE') == '1':
            raise ValueError('Chunk timestamps currently require the CPU lattice')
        self.head = head
        self.device = next(head.parameters()).device
        self.stream = torch.cuda.Stream(device=self.device)
        self.lock = threading.RLock()
        self.identities = itertools.count()
        self.tasks = {}
        self.pending = defaultdict(list)
        self.chunks = defaultdict(int)
        self.generated = defaultdict(int)
        self.limits = {}
        self.cancelled = OrderedDict()
        self.dummy = torch.zeros(1, device=self.device, dtype=torch.float32)
        self.fusion_cache = None
        if os.environ.get('EASYMAGPIE_CHUNK_FUSION_GRAPH', '1') == '1':
            from easymagpie_vllm_omni.chunk_fusion_graph import ChunkFusionCache

            self.fusion_cache = ChunkFusionCache(head)
        self.audit = os.environ.get('EASYMAGPIE_CHUNK_HEAD_AUDIT') == '1'
        self.stats = dict(
            captured_windows=0,
            published_frames=0,
            head_calls=0,
            head_rows=0,
            chunk_flushes=0,
            eos_flushes=0,
            limit_flushes=0,
            max_probability_error=0.0,
        )
        atexit.register(self._report)

    @torch.no_grad()
    def capture(self, owner, pending, shared_table):
        from easymagpie_vllm_omni.batched_readout_fusion import _merged_width, _prepare
        from easymagpie_vllm_omni.compiled_readout_fusion import last_fusion_supported

        groups = defaultdict(list)
        width = _merged_width(pending, shared_table)
        mixed = width is not None
        if mixed:
            groups[(width, pending[0][0].language)] = pending
        else:
            for entry in pending:
                groups[(entry[0].text.numel() + 1, entry[0].language)].append(entry)
        owner._replay_evidence(pending, shared_table)
        group_start = 0
        for (width, language), entries in groups.items():
            count = len(entries)
            c, r = self.head.num_channels, self.head.encoder_receptive_field
            data = torch.empty(count, c, r + 1, width, device=self.device)
            context = torch.empty(count, c, device=self.device)
            meta = torch.empty(count, 5, device=self.device, dtype=torch.long)
            text = torch.empty(count, width - 1, device=self.device, dtype=torch.long)
            stream = torch.cuda.current_stream(self.device)
            if shared_table is None:
                rows = []
                for graph, out, *_ in entries:
                    values = [graph.history, graph.output, graph.meta, graph.text, graph.context, out]
                    for value in values:
                        value.record_stream(stream)
                    rows.append([value.data_ptr() for value in values])
                table = torch.tensor(rows, dtype=torch.long, pin_memory=True).to(self.device, non_blocking=True)
                row_width = 6
            else:
                shared, row_width, fusion_offset = shared_table[:3]
                table = shared[group_start * row_width + fusion_offset :]
                group_start += count
            block = max(256, triton.next_power_of_2(max(width, c, 5)))
            _prepare[(count, triton.cdiv(c * (r + 1) * width, block))](
                table,
                data,
                context,
                meta,
                text,
                C=c,
                R=r,
                W=width,
                BLOCK=block,
                ROW=row_width,
                MIXED=mixed,
            )
            # Only evidence history advances here. The per-frame posterior
            # scratch is not published and must never be written asynchronously.
            _save_history[(count, triton.cdiv(c * r * width, block))](
                table,
                data,
                C=c,
                R=r,
                W=width,
                BLOCK=block,
                ROW=row_width,
                MIXED=mixed,
            )
            last = count >= 4 and last_fusion_supported(self.head)
            reference = None
            if self.audit:
                with GPU_CAPTURE_LOCK:
                    reference = self._forward(data, context, meta, text, language, last).clone()
            for row, (graph, out, _, cache, _) in enumerate(entries):
                out._chunk_window = ChunkWindow(data, context, meta, text, row, language, last, reference)
                cache.history = graph.history
            self.stats['captured_windows'] += count

    def enqueue(self, request_id, packet, posterior):
        window = getattr(posterior, '_chunk_window', None)
        if window is None:
            raise RuntimeError('Chunk head has no owned causal input window')
        identity = next(self.identities)
        with self.lock:
            self.tasks[identity] = (request_id, window)
        return dict(packet, _chunk_head_task=identity)

    def register_limit(self, request_id, maximum):
        if maximum is not None:
            with self.lock:
                self.cancelled.pop(request_id, None)
                self.limits.setdefault(request_id, int(maximum))

    def register_tail_limit(self, request_id, remaining):
        with self.lock:
            maximum = self.generated[request_id] + int(remaining)
            self.limits[request_id] = min(self.limits.get(request_id, maximum), maximum)

    def cancel(self, request_ids):
        with self.lock:
            for request_id in request_ids:
                self.cancelled[request_id] = None
                self.pending.pop(request_id, None)
                self.chunks.pop(request_id, None)
                self.generated.pop(request_id, None)
                self.limits.pop(request_id, None)
            while len(self.cancelled) > 1024:
                self.cancelled.popitem(last=False)
            ids = set(request_ids)
            self.tasks = {key: value for key, value in self.tasks.items() if value[0] not in ids}

    @torch.no_grad()
    def materialize(self, output):
        from easymagpie_vllm_omni.device_alignment_wire import decode_alignment_bytes

        payloads = output.multimodal_outputs
        if payloads is None:
            payloads = [{} for _ in output.req_ids]
            output.multimodal_outputs = payloads
        if len(payloads) != len(output.req_ids):
            raise ValueError('Chunk output request axis changed')
        ready = []
        with self.lock:
            for row, request_id in enumerate(output.req_ids):
                payload = payloads[row]
                if payload is None:
                    payload = payloads[row] = {}
                value = payload.pop('alignment', None)
                packets = []
                task_ids = []
                if value is not None:
                    values = value if isinstance(value, list) else [value]
                    if any(v.is_cuda for v in values):
                        raise RuntimeError('Chunk boundary detection requires native CPU materialization')
                    raw = b''.join(v.numpy().tobytes() for v in values)
                    packets = decode_alignment_bytes(
                        raw, packet_callback=lambda packet: task_ids.append(packet['_chunk_head_task'])
                    )
                if request_id in self.cancelled:
                    for identity in task_ids:
                        self.tasks.pop(identity, None)
                    continue
                sampled = output.sampled_token_ids[row] if output.sampled_token_ids is not None else []
                self.generated[request_id] += len(sampled)
                limit = self.limits.get(request_id)
                terminal_limit = limit is not None and self.generated[request_id] >= limit
                for packet in packets:
                    identity = packet.pop('_chunk_head_task')
                    owner, window = self.tasks.pop(identity)
                    if owner != request_id:
                        raise ValueError('Chunk timestamp source belongs to another request')
                    packet.pop('probabilities')
                    packet.pop('blank_probability')
                    self.pending[request_id].append((packet, window))
                # The native status decoder drops speculative post-EOS rows.
                for identity in task_ids:
                    self.tasks.pop(identity, None)
                pending = self.pending.get(request_id, [])
                frames = sum(p['valid_codec_frames'] for p, _ in pending)
                eos = any(p['audio_eos'] for p, _ in pending)
                target = (6, 6)[self.chunks[request_id]] if self.chunks[request_id] < 2 else 8
                if pending and (frames >= target or eos or terminal_limit):
                    if frames > target:
                        raise ValueError('Chunk head crossed an audio boundary')
                    ready.append((row, list(pending)))
                    self.pending[request_id].clear()
                    self.chunks[request_id] += 1
                    self.stats['chunk_flushes'] += 1
                    self.stats['eos_flushes'] += int(eos)
                    self.stats['limit_flushes'] += int(terminal_limit)
        if not ready:
            return output
        groups = defaultdict(list)
        for row, records in ready:
            for packet, window in records:
                groups[(window.data.size(-1), window.language, window.last_only)].append((row, packet, window))
        completed = {}
        with GPU_CAPTURE_LOCK, torch.cuda.stream(self.stream):
            transfers = []
            for (_, language, last), items in groups.items():
                if getattr(self, 'fusion_cache', None) is not None:
                    probabilities = self.fusion_cache.run([w for _, _, w in items], language, last)
                else:
                    tensors = []
                    for name in ['data', 'context', 'meta', 'text']:
                        pieces = []
                        for _, _, window in items:
                            tensor = getattr(window, name)
                            tensor.record_stream(self.stream)
                            pieces.append(tensor[window.row : window.row + 1])
                        tensors.append(torch.cat(pieces, 0))
                    data, context, meta, text = tensors
                    probabilities = self._forward(data, context, meta, text, language, last)
                host = torch.empty(probabilities.shape, dtype=torch.float32, device='cpu', pin_memory=True)
                host.copy_(probabilities, non_blocking=True)
                references = None
                if self.audit:
                    reference = torch.stack([w.reference[w.row] for _, _, w in items])
                    references = torch.empty(reference.shape, dtype=torch.float32, device='cpu', pin_memory=True)
                    references.copy_(reference, non_blocking=True)
                transfers.append((items, host, references))
                self.stats['head_calls'] += 1
                self.stats['head_rows'] += len(items)
                if self.stats['head_calls'] == 1:
                    print('CHUNK_TIMESTAMP_HEAD_ACTIVE', len(items), flush=True)
            event = torch.cuda.Event()
            event.record(self.stream)
            event.synchronize()
            if getattr(self, 'fusion_cache', None) is not None:
                self.fusion_cache.complete()
        # D2H is complete; CPU packing must not block the next AR submission.
        for items, host, references in transfers:
            raw_values = memoryview(host.numpy()).cast('B')
            stride = host.size(1) * 4
            for index, (_, packet, window) in enumerate(items):
                nt = len(packet['token_indices'])
                offset = index * stride
                if references is not None:
                    p = torch.cat((host[index, :nt], host[index, -1:]))
                    ref = torch.cat((references[index, :nt], references[index, -1:]))
                    error = float((p - ref).abs().max())
                    self.stats['max_probability_error'] = max(self.stats['max_probability_error'], error)
                    torch.testing.assert_close(p, ref, atol=2e-6, rtol=2e-5)
                    packet['_chunk_reference_probabilities'] = ref.tolist()
                completed[id(packet)] = (
                    raw_values[offset : offset + 4 * nt].tobytes()
                    + raw_values[offset + stride - 4 : offset + stride].tobytes()
                )
        for row, records in ready:
            raw = b''.join(_encode(packet, completed[id(packet)]) for packet, _ in records)
            payloads[row]['alignment'] = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            self.stats['published_frames'] += sum(p['valid_codec_frames'] for p, _ in records)
        if self.stats['chunk_flushes'] % 64 == 0 or self.stats['head_calls'] == 1:
            self._report()
        return output

    def _forward(self, data, context, meta, text, language, last):
        from easymagpie_vllm_omni.compiled_readout_fusion import compiled_fusion, compiled_last_fusion

        past = torch.arange(-self.head.encoder_receptive_field, 1, device=self.device)
        words = torch.arange(data.size(-1) - 1, device=self.device)
        function = compiled_last_fusion if last else compiled_fusion
        return function(self.head, data, context, meta, text, past, words, language)

    def _report(self):
        if getattr(self, 'fusion_cache', None) is not None:
            self.stats['fusion_graph_cache'] = self.fusion_cache.stats
        directory = os.environ.get('EASYMAGPIE_CHUNK_HEAD_STATS')
        if directory:
            path = Path(directory)
            path.mkdir(parents=True, exist_ok=True)
            (path / ('chunk_head_' + str(os.getpid()) + '.json')).write_text(json.dumps(self.stats, indent=2))


def _encode(packet, probabilities):
    encoded = json.dumps(
        dict(packet=packet, blank=True), ensure_ascii=False, separators=(',', ':'), allow_nan=False
    ).encode()
    size = 4 + len(encoded) + len(probabilities)
    return struct.pack('<II', size | (1 << 31), len(encoded)) + encoded + probabilities


def _task_ids(raw):
    result = []
    offset = 0
    while offset < len(raw):
        tagged, json_size = struct.unpack_from('<II', raw, offset)
        if not tagged & (1 << 31):
            raise ValueError('Chunk timestamp status must use the native binary wire')
        envelope = json.loads(raw[offset + 8 : offset + 8 + json_size])
        result.append(envelope['packet']['_chunk_head_task'])
        offset += 4 + (tagged & ((1 << 31) - 1))
    if offset != len(raw):
        raise ValueError('Chunk timestamp status has invalid framing')
    return result


@triton.jit
def _save_history(
    TABLE,
    DATA,
    C: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
    ROW: tl.constexpr,
    MIXED: tl.constexpr,
    SRC_FIELD: tl.constexpr = 16,
):
    row = tl.program_id(0)
    x = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    table = TABLE + row * ROW
    history = tl.load(table).to(tl.pointer_type(tl.float32))
    source_width = tl.load(table + SRC_FIELD) + 1 if MIXED else W
    channel = x // (R * source_width)
    time = x // source_width % R
    word = x % source_width
    source_word = tl.where(word == source_width - 1, W - 1, word)
    value = tl.load(
        DATA + row * C * (R + 1) * W + channel * (R + 1) * W + (time + 1) * W + source_word,
        x < C * R * source_width,
        0.0,
    )
    tl.store(history + x, value, x < C * R * source_width)
