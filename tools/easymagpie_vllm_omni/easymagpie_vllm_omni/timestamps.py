# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Causal EasyMagpie v2 timestamp emissions and per-request Viterbi."""

import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from easymagpie_vllm_omni.timestamp_weights import ADAPTER_FILE, ALIGNMENT_LAYER, READER_HEADS, READER_LAYER
from safetensors.torch import load_file
from torch import nn

TIMESTAMP_OUTPUT_KEY = "latents"
MAX_TIMESTAMP_WORDS = 128
TIMESTAMP_ROW_WIDTH = MAX_TIMESTAMP_WORDS + 3  # frame index, valid subframes, blank, words
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
_READER_KV = (0, 0, 0, 1, 1)  # Local indices after selecting global KV heads 1 and 3.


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
    """One audio row of the exact English-trained Q/K and blank readout."""

    def __init__(self, blank_prior: float, *, device=None):
        super().__init__()
        self.log_blank_prior = math.log(blank_prior)
        self.query_projection = nn.Linear(128, 16, bias=False, dtype=torch.float32, device=device)
        self.key_projection = nn.Linear(128, 16, bias=False, dtype=torch.float32, device=device)
        self.blank_gate = nn.Sequential(
            nn.Linear(260, 24, dtype=torch.float32, device=device),
            nn.SiLU(),
            nn.Linear(24, 1, dtype=torch.float32, device=device),
        )

    def project_key(self, key: torch.Tensor) -> torch.Tensor:
        return self.key_projection(F.layer_norm(key, (128,)))

    def forward(
        self,
        query: torch.Tensor,
        previous: torch.Tensor,
        key: torch.Tensor,
        projected_key: torch.Tensor,
        anchors: torch.Tensor,
        reader: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Caller supplies only visible keys. Padding, if used, must be masked before softmax."""
        query_norm = F.layer_norm(query, (128,))
        logits = torch.mv(key, query) / math.sqrt(128)
        logits = logits + torch.mv(projected_key, self.query_projection(query_norm)) / 4
        anchor_probs = logits.softmax(-1) * anchors
        evidence = anchor_probs @ reader
        mass = evidence.sum()
        conditional = evidence / mass.clamp_min(1e-30)
        conditional_anchors = anchor_probs / anchor_probs.sum().clamp_min(1e-30)
        entropy = -(conditional_anchors * conditional_anchors.clamp_min(1e-30).log()).sum()
        stats = torch.stack(
            (mass.clamp_min(1e-5).log() / 5, (1 - mass).clamp_min(1e-5).log() / 5, conditional.amax(), entropy)
        )
        delta = self.blank_gate(torch.cat((query_norm, query_norm - previous, stats)))
        blank = torch.where(mass > 0, (self.log_blank_prior + delta).sigmoid(), 1.0)
        return torch.cat((blank, (1 - blank) * conditional)), query_norm


class TimestampRecorder(nn.Module):
    """Capture selected backbone projections and build independent stage-0 emissions.

    Hooks only copy into fixed-address buffers. Request history and emissions are
    assembled by the eager Omni output hook after replay.
    """

    def __init__(self, backbone, model_path: str, prior: float, batch_tokens: int, max_len: int, arch):
        super().__init__()
        self.readout = TimestampReadout(prior)
        self.readout.load_state_dict(load_file(Path(model_path) / ADAPTER_FILE))
        self.readout.requires_grad_(False)
        self.arch = arch
        self.max_len = max_len

        # Fixed destinations survive compiled backbone and CUDA graph replay.
        self.reader_query = torch.empty(batch_tokens, len(READER_HEADS), 128, dtype=torch.float32)
        self.reader_key = torch.empty(batch_tokens, 2, 128, dtype=torch.float32)
        self.align_query = torch.empty(batch_tokens, 128, dtype=torch.float32)
        self.align_key = torch.empty_like(self.align_query)
        self.lexical = torch.zeros(batch_tokens, dtype=torch.bool)
        self.subframes = torch.arange(arch.frame_stacking_factor)
        self.reader_kv = torch.tensor(_READER_KV)
        self.requests = {}
        self.plans = {}

        for layer, query_heads, key_heads, query_buffer, key_buffer in (
            (READER_LAYER, READER_HEADS, (1, 3), self.reader_query, self.reader_key),
            (ALIGNMENT_LAYER, (0,), (0,), self.align_query[:, None], self.align_key[:, None]),
        ):
            attention = getattr(backbone.layers[layer], "mixer", None)
            if getattr(attention, "q_size", None) != 12 * 128 or getattr(attention, "kv_size", None) != 4 * 128:
                raise ValueError("Timestamp attention requires the unsharded EasyMagpie v2 L5/L12 GQA projections.")
            if getattr(attention.attn, "sliding_window", None):
                raise ValueError("Timestamp attention requires full causal attention on layers 5 and 12.")
            attention.qkv_proj.register_forward_hook(_capture_qk(query_heads, key_heads, query_buffer, key_buffer))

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
        state = self.requests.get(request_id)
        if state is None and offset == 0:
            words = int(info["timestamp_words"])
            state = _TimestampHistory(
                self.align_key,
                self.max_len,
                words,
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
        text_start = offset - text_index if not prefill else int(info["_omni_prompt_len"]) - text_index
        self.plans[start] = (state, offset, length, text_start, audio, text_index)

    def outputs(self, codes: torch.Tensor, *, speech_delay: int) -> torch.Tensor | None:
        if not self.plans:
            return None
        result = self.align_key.new_zeros((len(codes), TIMESTAMP_ROW_WIDTH))
        result[:, 0].fill_(-1)
        for start, (state, offset, length, text_start, audio, text_index) in self.plans.items():
            end = offset + length
            keys = slice(offset, end)
            scratch = slice(start, start + length)
            state.keys[keys].copy_(self.align_key[scratch])
            state.projected[keys].copy_(self.readout.project_key(self.align_key[scratch]))
            first = max(offset, text_start)
            last = min(end, text_start + len(state.token_to_word))
            if first < last:
                state.text[first:last].copy_(state.token_to_word[first - text_start : last - text_start])

            state.reader_keys[keys].copy_(self.reader_key[scratch])
            if offset > 0 and length == 1:
                lexical = self.lexical[start]
                logits = torch.einsum(
                    "hd,khd->hk", state.prev_reader_query, state.reader_keys[:offset, self.reader_kv]
                ) / math.sqrt(128)
                evidence = logits.softmax(-1).sum(0) @ state.text[:offset]
                state.reader[offset].copy_(evidence / evidence.sum().clamp_min(1e-30) * lexical)
                state.anchors[offset].copy_(lexical)
            state.prev_reader_query.copy_(self.reader_query[scratch][-1])

            if audio:
                query = self.align_query[start]
                previous = torch.where(state.has_prev_audio, state.prev_audio_query, F.layer_norm(query, (128,)))
                probabilities, norm_query = self.readout(
                    query, previous, state.keys[:end], state.projected[:end], state.anchors[:end], state.reader[:end]
                )
                state.prev_audio_query.copy_(norm_query)
                state.has_prev_audio.fill_(True)
                subframes = self.arch.frame_stacking_factor
                controls = (codes[start].reshape(-1, subframes) >= self.arch.codebook_size).any(dim=0)
                result[start, 0] = text_index - speech_delay
                result[start, 1] = torch.where(controls, self.subframes, subframes).amin()
                result[start, 2 : 3 + state.words].copy_(probabilities)
            state.end = end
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
            for row in block.reshape(-1, TIMESTAMP_ROW_WIDTH).numpy():
                frame, subframes = int(row[0]), int(row[1])
                if frame < len(self.back) or subframes == 0:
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
    def __init__(self, like: torch.Tensor, limit: int, words: int, ownership: list[float]):
        token_count = 1 + max(int(token) for token in ownership[::3])
        self.token_to_word = like.new_zeros((token_count, words))
        mapping = torch.tensor(ownership, dtype=torch.float32, device=like.device).view(-1, 3)
        self.token_to_word[mapping[:, 0].long(), mapping[:, 1].long()] = mapping[:, 2]
        self.words = words
        self.end = 0
        self.keys = like.new_empty((limit, 128))
        self.projected = like.new_empty((limit, 16))
        self.text = like.new_zeros((limit, words))
        self.prev_audio_query = like.new_zeros(128)
        self.has_prev_audio = torch.zeros((), dtype=torch.bool, device=like.device)
        self.reader_keys = like.new_empty((limit, 2, 128))
        self.reader = like.new_zeros((limit, words))
        self.anchors = torch.zeros(limit, dtype=torch.bool, device=like.device)
        self.prev_reader_query = like.new_zeros((len(READER_HEADS), 128))


def _capture_qk(query_heads, key_heads, query_buffer, key_buffer):
    def capture(_module, _inputs, output):
        qkv, _ = output
        rows = qkv.shape[0]
        q, k, _v = qkv.reshape(rows, 20, 128).split((12, 4, 4), dim=1)
        query_buffer[:rows].copy_(q[:, query_heads])
        key_buffer[:rows].copy_(k[:, key_heads])

    return capture
