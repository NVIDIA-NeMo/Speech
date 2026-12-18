# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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
"""Request and output hooks for the EasyMagpie vLLM-Omni runner."""

from __future__ import annotations

from typing import Any, Optional

import torch
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.utils.device_copy import index_to_device

# Per-row control values shared with the model's forward path.
DUMMY_TOKEN_ID = 0
PHONEME_FEEDBACK = 2
PREFILL_AUDIO_ROW = -1


def merge_streaming_text_chunk(
    text_tokens: list[int], incoming: list[int], text_token_start: Any
) -> tuple[list[int], bool]:
    """Merge one absolute-position text chunk into a request's token buffer.

    vLLM async scheduling can expose the next segment's metadata one decode
    step early. Absolute positions make that lookahead harmless: an already
    merged chunk is a no-op, while the next contiguous chunk is appended once.
    Gaps and conflicting overlaps indicate a malformed streaming request and
    are rejected instead of silently dropping text conditioning.
    """
    if not incoming:
        return text_tokens, False
    if text_token_start is None:
        raise ValueError("Streaming text_token updates require text_token_start")

    start = int(text_token_start)
    if start < 0 or start > len(text_tokens):
        raise ValueError(f"Invalid text_token_start={start} for accumulated text length {len(text_tokens)}")

    chunk = [int(token) for token in incoming]
    overlap = min(len(chunk), len(text_tokens) - start)
    if text_tokens[start : start + overlap] != chunk[:overlap]:
        raise ValueError(f"Conflicting streaming text chunk at absolute position {start}")
    if overlap == len(chunk):
        return text_tokens, False

    return text_tokens + chunk[overlap:], True


def _flatten_preprocess_info(info: dict[str, Any]) -> dict[str, Any]:
    nested = info.get("additional_information")
    if not isinstance(nested, dict):
        return info
    return {**nested, **{key: value for key, value in info.items() if key != "additional_information"}}


class EasyMagpieRequestHooks:
    """Translate Omni request metadata and model buffers into per-step inputs and outputs."""

    # Omni runner hooks.
    has_preprocess: bool = True
    has_postprocess: bool = True
    # Keep token-id views available to the custom Omni preprocess hook.
    requires_raw_input_tokens: bool = True
    have_multimodal_outputs: bool = True

    # Stage 1 (Code2Wav) consumes only the sampled codes (multimodal outputs),
    # never the backbone hidden states. Opt out of attaching ``hidden`` to the
    # inter-stage pooler payload so the runner skips the per-step D2H copy +
    # transport of hidden states (the default is True and would pass them).
    omni_pooler_payload_include_hidden: bool = False
    use_async_omni_output: bool = True
    eager_omni_postprocess_before_async_output: bool = True

    gpu_resident_buffer_keys: set[tuple[str, str]] = {
        ("gpu_state", "last_audio_codes"),
        ("gpu_state", "last_phoneme_token"),
    }

    def preprocess(
        self,
        input_ids: torch.Tensor,
        input_embeds: Optional[torch.Tensor],
        *,
        start: int = 0,
        end: int = 0,
        **info_dict: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Build per-request ``(input_ids, inputs_embeds)`` for this step.

        Prefill (as marked by vLLM-Omni): assemble the full context embedding
        (``[task_embedding | speaker_embedding | context_text_embedded]`` from
        the per-request inputs; see :meth:`_build_prefill_embeds`), slice this
        chunk out of it, and return it;
        ``input_ids`` are placeholders. Decode (``span_len == 1``): write the per-token decode
        inputs (previous codes, current text token, previous phoneme) into the
        model buffers at ``start`` and return a zero embedding that
        :meth:`forward` accumulates into.
        """
        info_dict = _flatten_preprocess_info(info_dict)

        device = input_ids.device
        span_len = int(input_ids.shape[0])
        if span_len <= 0:
            base = input_embeds if input_embeds is not None else self.embed_input_ids(input_ids)
            return input_ids, base, {}

        start = self._batch_slot_offset(input_ids, start)
        # Omni includes the resumed text placeholder in the prompt length.
        # This row consumes text and advances acoustic decode after the speaker prefix.
        context_len = info_dict.get("text_stream_context_len")
        resumed_text = (
            span_len == 1
            and context_len is not None
            and int(info_dict["_omni_num_computed_tokens"]) >= context_len
            and "text_token" in info_dict
        )
        if info_dict["_omni_is_prefill"] and not resumed_text:
            # A one-token prefill shares the decode query shape. Mark it without
            # feeding back stale text, audio, or phoneme state for this slot.
            stop = start + span_len
            self._dec_text_mask[start:stop].zero_()
            self._dec_audio_valid[start:stop].fill_(PREFILL_AUDIO_ROW)
            result = self._preprocess_prefill(input_ids, input_embeds, span_len, device, info_dict)
            if self.has_phoneme:
                self._dec_phoneme_valid[start:stop].zero_()
                ended = self._dec_phoneme_state[start:stop, -1]
                last_phon = info_dict.get("gpu_state", {}).get("last_phoneme_token")
                if result[2].get("user_audio_prefilled") or last_phon is None:
                    ended.zero_()
                else:
                    ended.copy_(last_phon[0, -1], non_blocking=True)
            return result

        embeds, (update,) = self._preprocess_decode_rows(input_ids, start, [info_dict])
        return input_ids, embeds, update

    def preprocess_decode_batch(
        self, *, input_ids: torch.Tensor, req_infos: list[dict[str, Any]]
    ) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
        """Prepare a contiguous group of one-token decode rows from Omni."""
        start = self._batch_slot_offset(input_ids, 0)
        embeds, updates = self._preprocess_decode_rows(
            input_ids, start, [_flatten_preprocess_info(i) for i in req_infos]
        )
        return input_ids, embeds, updates

    @staticmethod
    def _batch_slot_offset(input_ids_view: torch.Tensor, fallback: int) -> int:
        """Recover a request's batch-row offset from its 1-D ``input_ids`` view.
        The runner passes ``input_ids = input_ids_buffer[s:e]``
        """
        if input_ids_view.dim() == 1 and input_ids_view.is_contiguous():
            return int(input_ids_view.storage_offset())
        return int(fallback)

    def _preprocess_decode_rows(
        self, input_ids: torch.Tensor, start: int, req_infos: list[dict[str, Any]]
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        controls, updates = [], []
        for offset, info in enumerate(req_infos, start):
            row, update = self._prepare_decode_row(offset, input_ids.device, info)
            controls.extend(row)
            updates.append(update)

        # Keep scalar controls together so a decode group needs one pinned upload.
        slots = slice(start, start + len(req_infos))
        device_controls = index_to_device(controls, input_ids.device).view(len(req_infos), 4)
        self._dec_text_tokens[slots].copy_(device_controls[:, 0])
        self._dec_text_mask[slots].copy_(device_controls[:, 1])
        self._dec_audio_valid[slots].copy_(device_controls[:, 2])
        if self.has_phoneme:
            self._dec_phoneme_valid[slots].copy_(device_controls[:, 3])
        embeds = self._combined_embeddings.new_zeros((len(req_infos), self.embedding_dim))
        return embeds, updates

    def _prepare_decode_row(
        self, start: int, device: torch.device, info_dict: dict[str, Any]
    ) -> tuple[tuple[int, int, int, int], dict[str, Any]]:
        decode_offset = int(info_dict.get("decode_offset", 0) or 0)
        info_update: dict[str, Any] = {"decode_offset": decode_offset + 1}
        gpu_state = info_dict.get("gpu_state", {})

        # ── Text channel ── (delay 0: one subword per step from step 0). The text
        # stream leads the phoneme/audio streams by their respective delays. The
        # model always consumes exactly one buffered subword id per decode step,
        # indexed by ``decode_offset`` from a persistent ``text_tokens`` list. That
        # list is populated by one of two mutually exclusive input modes:
        #
        # * **Whole-text (non-streaming)** — the caller passed ``text`` whole at
        #   prefill; it was tokenized in-model and stashed as the ``text_tokens``
        #   list (see :meth:`_preprocess_prefill`). No per-step ``text_token``
        #   arrives, so the buffer never grows here.
        # * **Streamed** — the caller did *not* pass ``text`` at prefill and instead
        #   pushes subword ids during decode via ``additional_information`` under
        #   ``text_token`` (always a ``list[int]``). Each chunk may carry a single id
        #   (``[id]`` with ``max_tokens == 1``, one frame per chunk) or several ids at
        #   once (``max_tokens == N``, so the engine free-runs N frames off one chunk —
        #   fewer round-trips). Those ids are appended to ``text_tokens`` and consumed
        #   one per step.
        #
        # In both modes, once the buffer is exhausted the channel is masked off
        # (adds nothing) rather than repeating the last token, so the caller can keep
        # pumping decode steps (passing an empty ``text_token`` list) while the audio
        # tail finishes.
        #
        # A streamed chunk's ``text_token`` payload stays identical across every
        # decode step of its segment. ``text_token_start`` is its absolute position
        # in the accumulated buffer, which makes repeated metadata and async
        # one-segment lookahead safe.
        text_tokens = info_dict.get("text_tokens") or []
        incoming = info_dict.get("text_token") or []
        text_token_start = info_dict.get("text_token_start")
        if incoming:
            text_tokens, appended = merge_streaming_text_chunk(text_tokens, incoming, text_token_start)
            if appended:
                info_update["text_tokens"] = text_tokens
        text_valid = decode_offset < len(text_tokens)
        text_id = int(text_tokens[decode_offset]) if text_valid else DUMMY_TOKEN_ID

        # ── Phoneme channel ── opens at decode step == ``phonemes_delay`` (seeded
        # with phoneme BOS), then feeds back the previous step's prediction, and
        # closes one step after the model emits the phoneme EOS (sticky flag).
        phoneme_valid = 0
        if self.has_phoneme:
            last_phon = gpu_state.get("last_phoneme_token")
            state = self._dec_phoneme_state[start]
            has_feedback = isinstance(last_phon, torch.Tensor) and last_phon.numel() > 0
            if has_feedback:
                state.copy_(last_phon.reshape(-1), non_blocking=True)
            else:
                state[-1].zero_()
            if decode_offset == self.phonemes_delay:
                state[:-1].fill_(self.phoneme_bos_id)
                phoneme_valid = 1
            elif has_feedback and decode_offset > self.phonemes_delay:
                phoneme_valid = PHONEME_FEEDBACK

        # ── Audio channel ── opens at decode step == ``speech_delay`` (seeded with
        # audio BOS), then feeds back the previous frame's codes. For the leading
        # ``speech_delay`` steps the channel is masked off (only text/phoneme
        # condition the backbone); the acoustic predictor still runs for CUDA-graph
        # stability but its codes for those frames are discarded by the caller and
        # never fed back here.
        if decode_offset == self.speech_delay:
            if info_dict.get("user_audio_prefilled") and self.arch.use_user_speaking_end_token:
                # Native multiturn inference places USER_SPEAKING_END in the
                # input slot that predicts the first agent acoustic frame.
                self._dec_audio_codes[start].fill_(self.arch.audio_user_speaking_end_id)
            else:
                self._dec_audio_codes[start].fill_(self.arch.audio_bos_id)
        elif decode_offset > self.speech_delay:
            last_codes = gpu_state.get("last_audio_codes")
            if isinstance(last_codes, torch.Tensor) and last_codes.numel() > 0:
                c = last_codes.to(device=device, dtype=torch.long).reshape(-1)[: self.num_codebooks]
                self._dec_audio_codes[start, : c.shape[0]].copy_(c)
            else:
                # Recover an active channel with no previous frame by seeding BOS.
                self._dec_audio_codes[start].fill_(self.arch.audio_bos_id)

        audio_valid = decode_offset >= self.speech_delay
        return (text_id, int(text_valid), int(audio_valid), phoneme_valid), info_update

    def make_omni_output(
        self, model_outputs, *, request_token_spans: list[tuple[int, int]] | None = None, **_: Any
    ) -> OmniOutput:
        """Deliver sampled codes to the decoder or single-stage client."""
        if isinstance(model_outputs, OmniOutput):
            return model_outputs
        hidden = model_outputs
        # Omni slices async payloads by scheduled length when their hidden
        # states are omitted. Exclude CUDA graph padding from the code tensor.
        num_tokens = request_token_spans[-1][1] if request_token_spans else hidden.shape[0]
        audio_codes = self._out_codes[:num_tokens].clone()
        if self._single_stage_audio:
            # Drainable client key (see ``self._single_stage_audio`` in __init__):
            # ``model_outputs`` is remapped to the ``audio`` modality and drained
            # per step, so the client streams true deltas rather than a growing
            # cumulative payload. ``postprocess`` also reads this key.
            return OmniOutput(
                text_hidden_states=hidden,
                multimodal_outputs={"model_outputs": audio_codes},
            )
        return OmniOutput(
            text_hidden_states=hidden,
            multimodal_outputs={"codes": {"audio": audio_codes}},
        )

    def postprocess(self, hidden_states: torch.Tensor, multimodal_outputs: Optional[dict[str, Any]] = None, **_: Any):
        """Stash the last frame's codes (and phoneme) for the next decode step."""
        if hidden_states.numel() == 0:
            return {}
        stride0 = hidden_states.stride(0) or 1
        req_start = hidden_states.storage_offset() // stride0
        last = req_start + hidden_states.shape[0] - 1

        out: dict[str, Any] = {}
        mm = multimodal_outputs or {}
        # Two-stage output uses codes.audio, which the runner may flatten.
        # Single-stage output uses model_outputs.
        audio_codes = mm.get("audio_codes")
        if audio_codes is None:
            audio_codes = mm.get("model_outputs")
        if audio_codes is None:
            codes = mm.get("codes")
            if isinstance(codes, dict):
                audio_codes = codes.get("audio")
            elif "codes.audio" in mm:
                audio_codes = mm.get("codes.audio")
        if isinstance(audio_codes, torch.Tensor) and audio_codes.numel() > 0:
            out["gpu_state"] = {"last_audio_codes": audio_codes[last : last + 1]}
        if self.has_phoneme:
            out.setdefault("gpu_state", {})["last_phoneme_token"] = self._dec_phoneme_state[last : last + 1]
        return out
