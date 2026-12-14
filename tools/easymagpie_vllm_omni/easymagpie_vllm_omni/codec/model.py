# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""vLLM/vLLM-Omni model adapter for the stateful packed codec."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
from easymagpie_vllm_omni.codec.config import EasyMagpieCodecConfig
from easymagpie_vllm_omni.codec.packed import (
    CODEC_STATE_ELEMENTS,
    OWNED_CODEC_STATE,
    CodecStateLayer,
    OwnedCodecStateMetadata,
    PackedEasyMagpieCodec,
)
from vllm.config import VllmConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncCalculator
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm_omni.model_executor.models.output_templates import OmniOutput


class EasyMagpieCodecForConditionalGeneration(nn.Module):
    """One-placeholder-per-frame vLLM model producing packed waveform chunks.

    Real code matrices arrive through ``runtime_additional_information``. The
    scheduled ``input_ids`` are only placeholders, but their per-request counts
    must equal the number of EasyMagpie model frames so vLLM metadata is at the
    base time resolution used by every cache layer.
    """

    input_modalities = "audio"
    # vLLM-managed state pages (vLLM-Omni 0.26), or model-owned per-request state slots (0.34, MRV2).
    has_inner_state = not OWNED_CODEC_STATE
    is_attention_free = True
    requires_request_ids = OWNED_CODEC_STATE

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig) -> tuple[tuple[int]]:
        from easymagpie_vllm_omni.codec.packed import CODEC_STATE_ELEMENTS

        return ((CODEC_STATE_ELEMENTS,),)

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig) -> tuple[torch.dtype]:
        return (vllm_config.model_config.dtype,)

    @classmethod
    def get_mamba_state_copy_func(cls):
        return MambaStateCopyFuncCalculator.linear_attention_state_copy_func()

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        if not isinstance(config, EasyMagpieCodecConfig):
            # AutoConfig registration is process-global and some inspection
            # paths may deserialize a generic PretrainedConfig first.
            config = EasyMagpieCodecConfig(**config.to_dict())
        self.config = config
        self.vllm_config = vllm_config
        self.codec = PackedEasyMagpieCodec(
            config,
            dtype=vllm_config.model_config.dtype,
            prefix=prefix,
        )
        from easymagpie_vllm_omni.codec.uniform_groups import CodecUniformGroups, uniform_groups_enabled

        # Opt-in: split a mixed-length batch into uniform groups so each takes the batched cuDNN path.
        # Opt-in: replay captured CUDA graphs for exact uniform (batch, frames) shapes.
        from easymagpie_vllm_omni.codec.cuda_graph import CodecCudaGraphs, codec_graphs_enabled

        self._codec_graphs = CodecCudaGraphs(self.codec, vllm_config) if codec_graphs_enabled() else None
        self._codec_groups = (
            CodecUniformGroups(self.codec, vllm_config, self._codec_graphs) if uniform_groups_enabled() else None
        )
        self._state_layers = [m for m in self.codec.modules() if isinstance(m, CodecStateLayer)]
        # Model-owned state (0.34): one slot per live stream, keyed by request id. Allocated on first use, on the
        # model's device. ``_slot_initialized`` holds slots whose history came from an earlier chunk.
        self._slot_capacity = int(vllm_config.scheduler_config.max_num_seqs) + 8
        self._slot_of: dict[str, int] = {}
        self._free_slots: list[int] = list(range(self._slot_capacity - 1, -1, -1))
        self._slot_initialized: set[str] = set()
        self._state_pool_ready = False
        # DEV ONLY (0.34 port): dump each stream's received codes to this directory when it finishes.
        import os

        self._debug_codes_dir = os.environ.get("EASYMAGPIE_DEBUG_CODES_DIR")
        self._debug_codes: dict[str, list[torch.Tensor]] = {}
        self.have_multimodal_outputs = True
        self.has_preprocess = False
        self.has_postprocess = False
        self.requires_raw_input_tokens = True

    def prewarm_codec_graphs(self, batch_sizes, frame_sizes=(1, 2, 6, 8), *, descending=False):
        """Capture codec graph shapes after state-cache binding and before service."""
        graphs = getattr(self, "_codec_graphs", None)
        if graphs is None:
            return {"enabled": False}
        if OWNED_CODEC_STATE:
            # Model-owned state pages are allocated lazily; graphs capture against their addresses.
            self._ensure_state_pool(self.vllm_config.device_config.device, self.vllm_config.model_config.dtype)
        return graphs.prewarm(batch_sizes, frame_sizes, descending=descending)

    def embed_input_ids(self, input_ids: torch.Tensor, **_: Any) -> torch.Tensor:
        return torch.zeros((input_ids.shape[0], 1), dtype=torch.float32, device=input_ids.device)

    def compute_logits(self, hidden_states: Any, sampling_metadata: Any = None) -> None:
        return None

    def _payload_codes(
        self,
        runtime_infos: list[dict[str, Any]],
        device: torch.device,
        request_token_spans: list[tuple[int, int]] | None = None,
    ) -> tuple[torch.Tensor, list[int], list[int]]:
        q = self.config.num_stacked_codebooks
        packed: list[torch.Tensor] = []
        frame_counts: list[int] = []
        valid_sample_counts: list[int] = []
        if request_token_spans is not None and len(request_token_spans) != len(runtime_infos):
            raise ValueError(f"got {len(request_token_spans)} request spans for {len(runtime_infos)} codec payloads")
        for index, info in enumerate(runtime_infos):
            scheduled_frames = None
            if request_token_spans is not None:
                start, end = request_token_spans[index]
                scheduled_frames = end - start
                if scheduled_frames == 0:
                    continue
            codes = info.get("codes", {}) if isinstance(info, dict) else {}
            audio = codes.get("audio") if isinstance(codes, dict) else None
            # Keep the payload on the host: valid-sample trimming is decided there, so no per-request GPU read-back.
            tensor = torch.as_tensor(audio, dtype=torch.long)
            if tensor.ndim == 2:
                if tensor.shape[1] != q:
                    raise ValueError(f"expected codec payload [frames, {q}], got {tuple(tensor.shape)}")
                rows = tensor
            elif tensor.ndim == 1:
                flat = tensor.reshape(-1)
                if flat.numel() % q:
                    raise ValueError(f"codec payload length {flat.numel()} is not divisible by {q}")
                frames = flat.numel() // q
                rows = flat.view(q, frames).transpose(0, 1)
            else:
                raise ValueError(f"expected a 1-D or 2-D codec payload, got {tuple(tensor.shape)}")
            if rows.shape[0] == 0 and scheduled_frames:
                # A segment boundary without new codes (vLLM-Omni 0.34 schedules it as one placeholder).
                packed.append(rows)
                frame_counts.append(0)
                valid_sample_counts.append(0)
                continue
            if scheduled_frames is not None and rows.shape[0] != scheduled_frames:
                raise ValueError(
                    f"scheduled {scheduled_frames} placeholders for request {index}, "
                    f"but its codec payload has {rows.shape[0]} frames"
                )
            packed.append(rows)
            frame_counts.append(int(rows.shape[0]))
            valid_sample_counts.append(self._valid_sample_count(rows))
        if not packed:
            return torch.empty((0, q), dtype=torch.long, device=device), [], []
        if all(rows.device.type == "cpu" for rows in packed):
            codes = torch.cat(packed, dim=0).to(device=device, non_blocking=True)
        else:
            codes = torch.cat([rows.to(device=device, non_blocking=True) for rows in packed], dim=0)
        return codes, frame_counts, valid_sample_counts

    def _valid_sample_count(self, rows: torch.Tensor) -> int:
        """Samples to keep for one request's chunk: the control code in the last frame trims its tail."""
        frames = int(rows.shape[0])
        if frames == 0:
            return 0
        values = rows.detach()
        if values.device.type != "cpu":
            values = values.to(device="cpu")
        control = values[frames - 1].view(-1, self.config.frame_stacking_factor).ge(self.config.codebook_size).any(dim=0)
        indices = control.nonzero(as_tuple=False)
        if indices.numel():
            valid_subframes = int(indices[0].item())
            return (frames - 1) * self.config.samples_per_frame + valid_subframes * self.config.samples_per_codec_frame
        return frames * self.config.samples_per_frame

    def _ensure_state_pool(self, device: torch.device, dtype: torch.dtype) -> None:
        if self._state_pool_ready:
            return
        for layer in self._state_layers:
            layer.kv_cache = [torch.zeros((self._slot_capacity, CODEC_STATE_ELEMENTS), dtype=dtype, device=device)]
        self._state_pool_ready = True

    def _slot(self, request_id: str) -> int:
        slot = self._slot_of.get(request_id)
        if slot is None:
            if not self._free_slots:
                raise RuntimeError(f"EasyMagpie codec has no free state slot ({self._slot_capacity} streams)")
            slot = self._free_slots.pop()
            self._slot_of[request_id] = slot
        return slot

    def on_requests_finished(self, finished_req_ids) -> None:
        """Release the state slots of finished or aborted streams (vLLM-Omni 0.34 hook)."""
        for request_id in finished_req_ids:
            dumped = self._debug_codes.pop(request_id, None)
            if dumped and self._debug_codes_dir:
                torch.save(dumped, f"{self._debug_codes_dir}/{request_id.replace('/', '_')}.pt")
            slot = self._slot_of.pop(request_id, None)
            self._slot_initialized.discard(request_id)
            if slot is not None:
                self._free_slots.append(slot)

    def reset_request_state(self, request_id: str) -> None:
        """Start the next chunk of ``request_id`` from silence (a new dialogue utterance)."""
        self._slot_initialized.discard(request_id)

    def _owned_metadata(
        self, request_ids: list[str], frame_counts: list[int], device: torch.device
    ) -> OwnedCodecStateMetadata:
        if len(request_ids) != len(frame_counts):
            raise ValueError(f"got {len(request_ids)} request ids for {len(frame_counts)} codec payloads")
        live = [(rid, n) for rid, n in zip(request_ids, frame_counts, strict=True) if n > 0]
        starts = [0]
        for _, frames in live:
            starts.append(starts[-1] + frames)
        slots = [self._slot(rid) for rid, _ in live]
        initial = [rid in self._slot_initialized for rid, _ in live]
        self._slot_initialized.update(rid for rid, _ in live)
        return OwnedCodecStateMetadata(
            num_prefills=len(live),
            num_prefill_tokens=starts[-1],
            num_reqs=len(live),
            query_start_loc_p=torch.tensor(starts, dtype=torch.int32).to(device, non_blocking=True),
            state_indices_tensor_p=torch.tensor(slots, dtype=torch.int32).to(device, non_blocking=True),
            has_initial_states_p=torch.tensor(initial, dtype=torch.bool).to(device, non_blocking=True),
            codec_max_query_len=max((n for _, n in live), default=0),
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        runtime_additional_information: list[dict[str, Any]] | None = None,
        codec_codes: torch.Tensor | None = None,
        request_token_spans: list[tuple[int, int]] | None = None,
        request_ids: list[str] | None = None,
        seq_token_counts: list[int] | None = None,
        **_: Any,
    ) -> OmniOutput:
        del positions, intermediate_tensors, inputs_embeds
        if OWNED_CODEC_STATE and request_token_spans is None and seq_token_counts is not None:
            # vLLM-Omni 0.34 forwards per-request scheduled token counts instead of spans.
            request_token_spans = []
            start = 0
            for count in seq_token_counts:
                request_token_spans.append((start, start + int(count)))
                start += int(count)
        if input_ids is None:
            input_ids = torch.empty((0,), dtype=torch.long, device=self.vllm_config.device_config.device)

        if codec_codes is not None:
            source_codes = codec_codes.to(dtype=torch.long)
            valid_sample_counts = [self._valid_sample_count(source_codes)]
            codes = source_codes.to(device=input_ids.device, non_blocking=True)
            frame_counts = [int(codes.shape[0])]
        elif runtime_additional_information:
            codes, frame_counts, valid_sample_counts = self._payload_codes(
                runtime_additional_information,
                input_ids.device,
                request_token_spans,
            )
        else:
            # Profile runs do not carry connector payloads. One scheduled
            # placeholder still represents one model frame.
            frames = int(input_ids.numel())
            codes = torch.zeros(
                (frames, self.config.num_stacked_codebooks),
                dtype=torch.long,
                device=input_ids.device,
            )
            frame_counts = [frames]
            valid_sample_counts = [frames * self.config.samples_per_frame]

        boundary_placeholders = 0
        if request_token_spans is not None and codec_codes is None and runtime_additional_information:
            boundary_placeholders = sum(
                end - start
                for (start, end), frames in zip(
                    [span for span in request_token_spans if span[1] > span[0]], frame_counts, strict=True
                )
                if frames == 0
            )
        if codes.shape[0] + boundary_placeholders != input_ids.numel():
            raise ValueError(
                "EasyMagpie native codec requires one scheduled placeholder per model frame: "
                f"got {input_ids.numel()} placeholders and {codes.shape[0]} code frames"
            )
        if OWNED_CODEC_STATE and request_ids is not None and runtime_additional_information:
            packed_audio = self._run_owned(codes, request_ids, request_token_spans, frame_counts)
        else:
            groups = getattr(self, "_codec_groups", None)
            packed_audio = self.codec(codes) if groups is None else groups.run(codes, frame_counts)
        outputs: list[torch.Tensor] = []
        offset = 0
        for frames, valid_samples in zip(frame_counts, valid_sample_counts, strict=True):
            outputs.append(packed_audio[offset : offset + valid_samples].float())
            offset += frames * self.config.samples_per_frame
        sample_rate = torch.tensor(self.config.output_sample_rate, dtype=torch.int32)
        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={
                "model_outputs": outputs,
                "sr": [sample_rate for _ in outputs],
            },
        )

    def _run_owned(self, codes, request_ids, request_token_spans, frame_counts) -> torch.Tensor:
        """Decode one step against model-owned per-stream state (vLLM-Omni 0.34)."""
        if request_token_spans is not None:
            # ``_payload_codes`` drops requests with no scheduled frames; keep ids aligned with its outputs.
            request_ids = [rid for rid, (start, end) in zip(request_ids, request_token_spans, strict=True) if end > start]
        self._ensure_state_pool(codes.device, self.vllm_config.model_config.dtype)
        metadata = self._owned_metadata(request_ids, frame_counts, codes.device)
        if self._debug_codes_dir:
            offset = 0
            for rid, frames in zip(request_ids, frame_counts, strict=True):
                self._debug_codes.setdefault(rid, []).append(codes[offset : offset + frames].cpu())
                offset += frames
        live_counts = [n for n in frame_counts if n > 0]
        metadata.codec_uniform = bool(live_counts) and len(set(live_counts)) == 1
        # Publish per-layer metadata the way vLLM does on 0.26 so uniform groups and codec graphs apply unchanged.
        with set_forward_context({layer.prefix: metadata for layer in self._state_layers}, self.vllm_config):
            groups = getattr(self, "_codec_groups", None)
            if groups is not None and live_counts:
                return groups.run(codes, live_counts)
            graphs = getattr(self, "_codec_graphs", None)
            return self.codec(codes) if graphs is None else graphs.run(codes)

    def make_omni_output(self, model_outputs: OmniOutput | tuple, **_: Any) -> OmniOutput:
        if isinstance(model_outputs, OmniOutput):
            return model_outputs
        if isinstance(model_outputs, tuple) and len(model_outputs) == len(OmniOutput._fields):
            return OmniOutput(*model_outputs)
        raise TypeError(f"unexpected EasyMagpie codec output: {type(model_outputs)}")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # The dequantizer weights are not used by the packed codec. vLLM 0.34's AutoWeightsLoader dropped
        # ``skip_prefixes``, so filter them here (same effect on every version).
        mapped = (
            (f"codec.{name}" if name.startswith("audio_decoder.") else name, tensor) for name, tensor in weights
        )
        kept = ((name, tensor) for name, tensor in mapped if not name.startswith("codec.dequantizer."))
        return AutoWeightsLoader(self).load_weights(kept)
