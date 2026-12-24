# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Causal EasyMagpie v2 timestamp emissions and per-request Viterbi."""

import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from easymagpie_vllm_omni.timestamp_weights import ADAPTER_FILE, validate_timestamp_architecture
from safetensors.torch import load_file
from torch import nn

MAX_TIMESTAMP_WORDS = 128
TIMESTAMP_ROW_WIDTH = MAX_TIMESTAMP_WORDS + 3  # frame index, valid subframes, blank, words
_WORD = re.compile(r"[^\s—]+")


def timestamp_text(tokenizer, text: str) -> tuple[list[int], list[str], list[float]]:
    """Return exact text IDs, word occurrences, and flattened sparse token ownership."""
    if tokenizer.enabled and (tokenizer.bop_marker in text or tokenizer.eop_marker in text):
        raise ValueError("Word timestamps require plain text without pronunciation markers.")
    encoded = tokenizer.base_tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    words = list(_WORD.finditer(text))
    if not 0 < len(words) <= MAX_TIMESTAMP_WORDS:
        raise ValueError(f"Word timestamps require between 1 and {MAX_TIMESTAMP_WORDS} text units.")
    sparse = []
    for token_index, (start, end) in enumerate(encoded["offset_mapping"]):
        weights = [max(0, min(end, word.end()) - max(start, word.start())) for word in words]
        total = sum(weights)
        if total:
            for word_index, overlap in enumerate(weights):
                if overlap:
                    sparse.extend((token_index, word_index, overlap / total))
    if len(set(sparse[1::3])) != len(words):
        raise ValueError("Timestamp tokenizer offsets do not cover every text unit.")
    return list(encoded["input_ids"]), [word.group() for word in words], sparse


class TimestampReadout(nn.Module):
    """Apply the trained Q/K residual and learned blank to a cohort of audio frames."""

    def __init__(self, blank_prior: float, *, head_dim: int = 128, rank: int = 16, blank_width: int = 24):
        super().__init__()
        self.log_blank_prior = math.log(blank_prior)
        self.head_dim = head_dim
        self.rank = rank
        self.query_projection = nn.Linear(head_dim, rank, bias=False, dtype=torch.float32)
        self.key_projection = nn.Linear(head_dim, rank, bias=False, dtype=torch.float32)
        self.blank_gate = nn.Sequential(
            nn.Linear(2 * head_dim + 4, blank_width, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(blank_width, 1, dtype=torch.float32),
        )

    def project_key(self, key: torch.Tensor) -> torch.Tensor:
        return self.key_projection(F.layer_norm(key, (self.head_dim,)))

    def forward(
        self,
        query: torch.Tensor,
        previous: torch.Tensor,
        has_previous: torch.Tensor,
        key: torch.Tensor,
        projected_key: torch.Tensor,
        visible: torch.Tensor,
        anchors: torch.Tensor,
        reader: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query_norm = F.layer_norm(query, (self.head_dim,))
        logits = torch.bmm(key, query[:, :, None]).squeeze(-1) / math.sqrt(self.head_dim)
        queries = self.query_projection(query_norm)
        logits = logits + torch.bmm(projected_key, queries[:, :, None]).squeeze(-1) / math.sqrt(self.rank)
        anchor_probs = logits.masked_fill(~visible, -torch.inf).softmax(-1) * anchors
        evidence = torch.bmm(anchor_probs[:, None], reader).squeeze(1)
        mass = evidence.sum(-1, keepdim=True)
        conditional = evidence / mass.clamp_min(1e-30)
        conditional_anchors = anchor_probs / anchor_probs.sum(-1, keepdim=True).clamp_min(1e-30)
        entropy = -(conditional_anchors * conditional_anchors.clamp_min(1e-30).log()).sum(-1, keepdim=True)
        stats = torch.cat(
            (
                mass.clamp_min(1e-5).log() / 5,
                (1 - mass).clamp_min(1e-5).log() / 5,
                conditional.amax(-1, keepdim=True),
                entropy,
            ),
            dim=-1,
        )
        difference = torch.where(has_previous[:, None], query_norm - previous, 0.0)
        delta = self.blank_gate(torch.cat((query_norm, difference, stats), dim=-1))
        blank = torch.where(mass > 0, (self.log_blank_prior + delta).sigmoid(), 1.0)
        return torch.cat((blank, (1 - blank) * conditional), dim=-1), query_norm


class TimestampRecorder(nn.Module):
    """Capture selected backbone projections and build independent stage-0 emissions.

    Hooks only copy into fixed-address buffers. Request history and emissions are
    assembled by the eager Omni output hook after replay.
    """

    def __init__(
        self, backbone, model_path: str, prior: float, batch_tokens: int, max_len: int, arch, *, config: dict
    ):
        super().__init__()
        heads = config["timestamp_alignment_heads"]
        self.head_dim, q_heads, kv_heads = validate_timestamp_architecture(config, heads)
        parameters = load_file(Path(model_path) / ADAPTER_FILE)
        self.rank = parameters["query_projection.weight"].shape[0]
        self.readout = TimestampReadout(
            prior, head_dim=self.head_dim, rank=self.rank, blank_width=parameters["blank_gate.0.bias"].numel()
        )
        self.readout.load_state_dict(parameters)
        self.readout.requires_grad_(False)
        self.arch = arch
        self.max_len = max_len

        reader_heads = [tuple(pair) for pair in heads["text_phoneme"]]
        alignment_layer, alignment_head = heads["phoneme_audio"]
        group_size = q_heads // kv_heads
        reader_keys = list(dict.fromkeys((layer, head // group_size) for layer, head in reader_heads))
        # Fixed destinations survive compiled backbone and CUDA graph replay.
        self.reader_query = torch.empty(batch_tokens, len(reader_heads), self.head_dim, dtype=torch.float32)
        self.reader_key = torch.empty(batch_tokens, len(reader_keys), self.head_dim, dtype=torch.float32)
        self.align_query = torch.empty(batch_tokens, self.head_dim, dtype=torch.float32)
        self.align_key = torch.empty_like(self.align_query)
        self.lexical = torch.zeros(batch_tokens, dtype=torch.bool)
        self.subframes = torch.arange(arch.frame_stacking_factor)
        self.reader_kv = torch.tensor([reader_keys.index((layer, head // group_size)) for layer, head in reader_heads])
        self.positions = torch.arange(max_len)
        self.requests = {}
        self.plans = {}

        def capture(layer, queries, keys, query_buffer, key_buffer):
            attention = getattr(backbone.layers[layer], "mixer", None)
            if (getattr(attention, "q_size", None), getattr(attention, "kv_size", None)) != (
                q_heads * self.head_dim,
                kv_heads * self.head_dim,
            ):
                raise ValueError(f"Timestamp attention requires the unsharded GQA projections at layer {layer}.")
            if getattr(attention.attn, "sliding_window", None):
                raise ValueError(f"Timestamp attention requires full causal attention at layer {layer}.")
            attention.qkv_proj.register_forward_hook(
                _capture_qk(queries, keys, query_buffer, key_buffer, q_heads, kv_heads)
            )

        for layer in dict.fromkeys(layer for layer, _ in reader_heads):
            queries = [(dst, head) for dst, (block, head) in enumerate(reader_heads) if block == layer]
            keys = [(dst, head) for dst, (block, head) in enumerate(reader_keys) if block == layer]
            capture(layer, queries, keys, self.reader_query, self.reader_key)
        capture(
            alignment_layer,
            [(0, alignment_head)],
            [(0, alignment_head // group_size)],
            self.align_query[:, None],
            self.align_key[:, None],
        )

    def begin_step(self, intermediate: dict) -> None:
        self.plans.clear()
        for request_id in self.requests.keys() - intermediate.keys():
            del self.requests[request_id]

    def plan(self, start: int, length: int, info: dict, text_index: int, *, prefill: bool, audio: bool) -> None:
        request_id = info.get("request_id")
        state = self.requests.get(request_id)
        if state is None and not info.get("easy_timestamps"):
            return
        offset = int(info["_omni_num_computed_tokens"])
        if state is None and offset == 0:
            state = _TimestampHistory(
                self,
                self.max_len,
                int(info["timestamp_words"]),
                info["timestamp_token_map"],
            )
            self.requests[request_id] = state
        if state is None:
            return  # No full history after a prefix-cache hit.
        if offset != state.end:
            # Existing rows may be replayed after victim preemption. Exact
            # timestamp history cannot be reconstructed from flattened inputs.
            if offset == 0:
                del self.requests[request_id]
            return
        if offset + length > self.max_len:
            raise ValueError("Timestamp history exceeds the configured model length.")
        text_start = offset - text_index if not prefill else int(info["_omni_prompt_len"]) - text_index
        self.plans[start] = (state, offset, length, text_start, audio, text_index)

    def outputs(self, codes: torch.Tensor, *, speech_delay: int) -> torch.Tensor | None:
        if not self.plans:
            return None
        histories = dict(keys=([], []), projected=([], []), reader_keys=([], []), text=([], []))
        reader_rows, audio_rows = [], []
        projected = self.readout.project_key(self.align_key[: len(codes)])
        for start, (state, offset, length, text_start, audio, text_index) in self.plans.items():
            end = offset + length
            scratch = slice(start, start + length)
            for name, source in (
                ("keys", self.align_key[scratch]),
                ("projected", projected[scratch]),
                ("reader_keys", self.reader_key[scratch]),
            ):
                targets, sources = histories[name]
                targets.append(getattr(state, name)[offset:end])
                sources.append(source)
            first = max(offset, text_start)
            last = min(end, text_start + len(state.token_to_word))
            if first < last:
                targets, sources = histories["text"]
                targets.append(state.text[first:last])
                sources.append(state.token_to_word[first - text_start : last - text_start])
            if offset > 0 and length == 1:
                reader_rows.append((state, start, offset))
            if audio:
                audio_rows.append((state, start, end, text_index - speech_delay))
            state.end = end
        for targets, sources in histories.values():
            if targets:
                torch._foreach_copy_(targets, sources)
        if reader_rows:
            self._update_reader(reader_rows)
        torch._foreach_copy_(
            [state.prev_reader_query for state, *_ in self.plans.values()],
            [self.reader_query[start + length - 1] for start, (_, _, length, *_) in self.plans.items()],
        )
        return self._audio_emissions(codes, audio_rows) if audio_rows else None

    def _update_reader(self, rows):
        states, starts, offsets = zip(*rows)
        prefix = max(offsets)
        words = max(state.words for state in states)
        starts, offsets_device = _device_indices(self.reader_key, list(zip(starts, offsets))).unbind(1)
        visible = self.positions[:prefix] < offsets_device[:, None]
        lexical = self.lexical[starts]
        query = torch.stack([state.prev_reader_query for state in states])
        key = _stack_history(states, "reader_keys", prefix).index_select(2, self.reader_kv)
        logits = torch.einsum("bhd,bkhd->bhk", query, key) / math.sqrt(self.head_dim)
        per_head = logits.masked_fill(~visible[:, None], -torch.inf).softmax(-1)
        text = torch.stack([state.text[:prefix, :words] for state in states])
        evidence = torch.bmm(per_head.sum(1, keepdim=True), text).squeeze(1)
        normalized = evidence / evidence.sum(-1, keepdim=True).clamp_min(1e-30) * lexical[:, None]
        torch._foreach_copy_(
            [state.reader[offset, :words] for state, offset in zip(states, offsets)], list(normalized.unbind())
        )
        torch._foreach_copy_([state.anchors[offset] for state, offset in zip(states, offsets)], list(lexical.unbind()))

    def _audio_emissions(self, codes, rows):
        states, starts, ends, frames = zip(*rows)
        prefix = max(ends)
        words = max(state.words for state in states)
        metadata = list(zip(starts, ends, frames, [state.has_prev_audio for state in states]))
        starts, ends, frames, has_previous = _device_indices(self.align_key, metadata).unbind(1)
        visible = self.positions[:prefix] < ends[:, None]
        probabilities, normalized = self.readout(
            self.align_query[starts],
            torch.stack([state.prev_audio_query for state in states]),
            has_previous.bool(),
            _stack_history(states, "keys", prefix),
            _stack_history(states, "projected", prefix),
            visible,
            _stack_history(states, "anchors", prefix),
            torch.stack([state.reader[:prefix, :words] for state in states]),
        )
        torch._foreach_copy_([state.prev_audio_query for state in states], list(normalized.unbind()))
        for state in states:
            state.has_prev_audio = True
        subframes = self.arch.frame_stacking_factor
        controls = (codes[starts].reshape(len(states), -1, subframes) >= self.arch.codebook_size).any(dim=1)
        lengths = torch.where(controls, self.subframes, subframes).amin(dim=1)
        result = self.align_key.new_zeros((len(codes), TIMESTAMP_ROW_WIDTH))
        result[:, 0].fill_(-1)
        result[starts, : 3 + words] = torch.cat((frames[:, None], lengths[:, None], probabilities), dim=1)
        return result


class WordTimestampLattice:
    """Incremental monotonic CTC Viterbi with on-demand prefix snapshots."""

    def __init__(self, words: list[str], frame_ms: float, stacking: int):
        self.words = words
        self.frame_ms = frame_ms
        self.stacking = stacking
        self.labels = np.zeros(2 * len(words) + 1, dtype=np.int64)
        self.labels[1::2] = np.arange(1, len(words) + 1)
        self.scores = np.full(len(self.labels), -np.inf)
        self.scores[0] = 0.0
        self.back = []
        self.ends = []

    def observe(self, rows: list | torch.Tensor) -> None:
        """Accept explicit frame IDs, including cumulative/repeated stage snapshots."""
        rows = [rows] if isinstance(rows, torch.Tensor) else rows
        for block in rows:
            batch = block.reshape(-1, TIMESTAMP_ROW_WIDTH).numpy()
            pending = batch[(batch[:, 0] >= len(self.back)) & (batch[:, 1] > 0)]
            for row in pending:
                frame, subframes = int(row[0]), int(row[1])
                if frame < len(self.back):
                    continue
                if frame != len(self.back):
                    raise ValueError(f"Missing EasyMagpie timestamp frame {len(self.back)} before {frame}.")
                probabilities = row[2:][self.labels]
                if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
                    raise ValueError(f"Invalid EasyMagpie timestamp probabilities at frame {frame}.")
                with np.errstate(divide="ignore"):
                    emission = np.log(probabilities)
                advance = np.r_[-np.inf, self.scores[:-1]]
                skip = np.r_[-np.inf, -np.inf, self.scores[:-2]]
                skip[::2] = -np.inf
                transitions = np.stack((self.scores, advance, skip))
                choices = transitions.argmax(axis=0)
                indices = np.arange(len(self.labels))
                self.scores = transitions[choices, indices] + emission
                self.back.append(indices - choices)
                self.ends.append((frame + subframes / self.stacking) * self.frame_ms)

    @property
    def reaches_final_word(self) -> bool:
        return bool(self.back and np.isfinite(self.scores[-2:]).any())

    def snapshot(self, *, final: bool) -> list[dict]:
        if not self.back:
            return []
        end = self.scores.argmax()
        if final and self.reaches_final_word:
            end = len(self.labels) - 2 + self.scores[-2:].argmax()
        ranges = {}
        for frame in reversed(range(len(self.back))):
            label = int(self.labels[end])
            if label:
                _, last = ranges.get(label, (frame, frame))
                ranges[label] = (frame, last)
            end = self.back[frame][end]
        return [
            {"word": self.words[label - 1], "start_ms": round(first * self.frame_ms), "end_ms": round(self.ends[last])}
            for label, (first, last) in sorted(ranges.items())
        ]


class _TimestampHistory:
    def __init__(self, recorder: TimestampRecorder, limit: int, words: int, ownership: list[float]):
        like = recorder.align_key
        self.words = words
        token_count = 1 + max(int(token) for token in ownership[::3])
        self.token_to_word = like.new_zeros((token_count, MAX_TIMESTAMP_WORDS))
        mapping = torch.tensor(ownership, dtype=torch.float32, device=like.device).view(-1, 3)
        self.token_to_word[mapping[:, 0].long(), mapping[:, 1].long()] = mapping[:, 2]
        self.end = 0
        self.keys = like.new_zeros((limit, recorder.head_dim))
        self.projected = like.new_zeros((limit, recorder.rank))
        self.text = like.new_zeros((limit, MAX_TIMESTAMP_WORDS))
        self.prev_audio_query = like.new_zeros(recorder.head_dim)
        self.has_prev_audio = False
        self.reader_keys = like.new_zeros((limit, *recorder.reader_key.shape[1:]))
        self.reader = like.new_zeros((limit, MAX_TIMESTAMP_WORDS))
        self.anchors = torch.zeros(limit, dtype=torch.bool, device=like.device)
        self.prev_reader_query = like.new_zeros(recorder.reader_query.shape[1:])


def _stack_history(states, field, prefix):
    return torch.stack([getattr(state, field)[:prefix] for state in states])


def _device_indices(like, values):
    if not like.is_cuda:
        return torch.tensor(values, dtype=torch.long, device=like.device)
    return torch.tensor(values, dtype=torch.long, device="cpu", pin_memory=True).to(like.device, non_blocking=True)


def _capture_qk(queries, keys, query_buffer, key_buffer, q_heads, kv_heads):
    query_dest, query_src = (query_buffer.new_tensor(index, dtype=torch.long) for index in zip(*queries))
    key_dest, key_src = (key_buffer.new_tensor(index, dtype=torch.long) for index in zip(*keys))

    def capture(_module, _inputs, output):
        qkv, _ = output
        rows = qkv.shape[0]
        q, k, _v = qkv.reshape(rows, q_heads + 2 * kv_heads, query_buffer.shape[-1]).split(
            (q_heads, kv_heads, kv_heads), dim=1
        )
        query_buffer[:rows].index_copy_(1, query_dest, q.index_select(1, query_src).to(torch.float32))
        key_buffer[:rows].index_copy_(1, key_dest, k.index_select(1, key_src).to(torch.float32))

    return capture
