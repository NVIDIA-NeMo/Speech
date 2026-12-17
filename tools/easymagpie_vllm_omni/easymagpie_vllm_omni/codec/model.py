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
from easymagpie_vllm_omni.codec.packed import PackedEasyMagpieCodec
from vllm.config import VllmConfig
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
    has_inner_state = True
    is_attention_free = True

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
        if bool(getattr(config, "longform", False)):
            _configure_native_codec(config, config)
        self.config = config
        self.vllm_config = vllm_config
        self.codec = PackedEasyMagpieCodec(
            config,
            dtype=vllm_config.model_config.dtype,
            prefix=prefix,
        )
        # Opt-in: split a mixed-length batch into uniform groups so each takes the batched cuDNN path.
        # Opt-in: replay captured CUDA graphs for exact uniform (batch, frames) shapes.
        from easymagpie_vllm_omni.codec.cuda_graph import CodecCudaGraphs, codec_graphs_enabled
        from easymagpie_vllm_omni.codec.uniform_groups import CodecUniformGroups, uniform_groups_enabled

        self._codec_graphs = CodecCudaGraphs(self.codec, vllm_config) if codec_graphs_enabled() else None
        self._codec_groups = (
            CodecUniformGroups(self.codec, vllm_config, self._codec_graphs) if uniform_groups_enabled() else None
        )
        self.have_multimodal_outputs = True
        self.has_preprocess = False
        self.has_postprocess = False
        self.requires_raw_input_tokens = True

    def prewarm_codec_graphs(self, batch_sizes, frame_sizes=(1, 2, 6, 8), *, descending=False):
        """Capture codec graph shapes after state-cache binding and before service."""
        graphs = getattr(self, "_codec_graphs", None)
        if graphs is None:
            return {"enabled": False}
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
                rows = tensor.contiguous()
            elif tensor.ndim == 1:
                flat = tensor.reshape(-1)
                if flat.numel() % q:
                    raise ValueError(f"codec payload length {flat.numel()} is not divisible by {q}")
                frames = flat.numel() // q
                rows = flat.view(q, frames).transpose(0, 1).contiguous()
            else:
                raise ValueError(f"expected a 1-D or 2-D codec payload, got {tuple(tensor.shape)}")
            if scheduled_frames is not None and rows.shape[0] != scheduled_frames:
                raise ValueError(
                    f"scheduled {scheduled_frames} placeholders for request {index}, "
                    f"but its codec payload has {rows.shape[0]} frames"
                )
            # The previous+current window exports speech only. Its EOS remains
            # a terminal control row rather than an additional silence frame.
            context_frames = (info.get('meta') or {}).get('codec_left_context_frames')
            if context_frames is None:
                rows = _replace_terminal_control(rows, self.config)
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
        control = (
            values[frames - 1].view(-1, self.config.frame_stacking_factor).ge(self.config.codebook_size).any(dim=0)
        )
        indices = control.nonzero(as_tuple=False)
        if indices.numel():
            valid_subframes = int(indices[0].item())
            return (frames - 1) * self.config.samples_per_frame + valid_subframes * self.config.samples_per_codec_frame
        return frames * self.config.samples_per_frame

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
        **_: Any,
    ) -> OmniOutput:
        del intermediate_tensors, inputs_embeds
        if input_ids is None:
            input_ids = torch.empty((0,), dtype=torch.long, device=self.vllm_config.device_config.device)

        if codec_codes is not None:
            source_codes = _replace_terminal_control(codec_codes.to(dtype=torch.long), self.config)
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

        if codes.shape[0] != input_ids.numel():
            raise ValueError(
                "EasyMagpie native codec requires one scheduled placeholder per model frame: "
                f"got {input_ids.numel()} placeholders and {codes.shape[0]} code frames"
            )
        groups = getattr(self, "_codec_groups", None)
        packed_audio = self.codec(codes) if groups is None else groups.run(codes, frame_counts)
        outputs: list[torch.Tensor] = []
        skip_samples = (
            _prefix_skip_samples(
                self.config, positions, frame_counts, request_token_spans, runtime_additional_information
            )
            if codec_codes is not None or runtime_additional_information
            else [0] * len(frame_counts)
        )
        offset = 0
        for frames, valid_samples, skip in zip(frame_counts, valid_sample_counts, skip_samples, strict=True):
            outputs.append(packed_audio[offset + skip : offset + max(skip, valid_samples)].float())
            offset += frames * self.config.samples_per_frame
        sample_rate = torch.tensor(self.config.output_sample_rate, dtype=torch.int32)
        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={
                "model_outputs": outputs,
                "sr": [sample_rate for _ in outputs],
            },
        )

    def make_omni_output(self, model_outputs: OmniOutput | tuple, **_: Any) -> OmniOutput:
        if isinstance(model_outputs, OmniOutput):
            return model_outputs
        if isinstance(model_outputs, tuple) and len(model_outputs) == len(OmniOutput._fields):
            return OmniOutput(*model_outputs)
        raise TypeError(f"unexpected EasyMagpie codec output: {type(model_outputs)}")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapped = ((f"codec.{name}" if name.startswith("audio_decoder.") else name, tensor) for name, tensor in weights)
        retained = ((name, tensor) for name, tensor in mapped if not name.startswith('codec.dequantizer.'))
        return AutoWeightsLoader(self).load_weights(retained)


def _replace_terminal_control(rows, config):
    if (
        not getattr(config, "longform", False)
        or not getattr(config, "include_terminal_eos_frame", False)
        or rows.shape[0] == 0
    ):
        return rows
    if bool(rows[-1].ge(config.codebook_size).any().item()):
        rows = rows.clone()
        rows[-1] = torch.as_tensor(config.silence_codes, dtype=rows.dtype, device=rows.device)
    return rows


def _prefix_skip_samples(config, positions, frame_counts, request_token_spans, runtime_infos=None):
    prefix = int(getattr(config, "prefix_silence_frames", 0)) if getattr(config, "longform", False) else 0
    prefixes = [prefix] * len(frame_counts)
    if runtime_infos is not None:
        active_infos = runtime_infos
        if request_token_spans is not None:
            active_infos = [info for info, (a, b) in zip(runtime_infos, request_token_spans, strict=True) if b > a]
        if len(active_infos) != len(frame_counts):
            raise ValueError('Codec context metadata does not match active requests')
        for index, info in enumerate(active_infos):
            count = (info.get('meta') or {}).get('codec_left_context_frames')
            if count is not None:
                if isinstance(count, bool) or int(count) != count or count < 0:
                    raise ValueError('codec_left_context_frames must be a nonnegative integer')
                prefixes[index] = int(count)
    if not any(prefixes):
        return [0] * len(frame_counts)
    if positions is None:
        raise ValueError("codec prefix trimming requires absolute frame positions")
    if request_token_spans is None:
        starts = []
        offset = 0
        for count in frame_counts:
            starts.append(offset)
            offset += count
    else:
        starts = [start for start, end in request_token_spans if end > start]
    if len(starts) != len(frame_counts):
        raise ValueError("codec frame spans do not match active requests")
    return [
        max(0, min(count, context - int(positions[start].item()))) * config.samples_per_frame
        for start, count, context in zip(starts, frame_counts, prefixes, strict=True)
    ]


def _configure_native_codec(config, hf_config):
    config.prefix_silence_frames = int(getattr(hf_config, "prefix_silence_frames", 0))
    silence = getattr(hf_config, "silence_codes", None)
    config.silence_codes = None if silence is None else list(silence)
    config.include_terminal_eos_frame = bool(getattr(hf_config, "include_terminal_eos_frame", False))
    if not 0 <= config.prefix_silence_frames <= 64:
        raise ValueError("prefix_silence_frames must be between 0 and 64")
    if config.prefix_silence_frames or config.include_terminal_eos_frame:
        if config.frame_stacking_factor != 1:
            raise ValueError("longform codec warm-up currently requires frame_stacking_factor=1")
        if config.silence_codes is None or len(config.silence_codes) != config.num_stacked_codebooks:
            raise ValueError("longform codec settings require one silence code per codebook")
        if any(not 0 <= value < config.codebook_size for value in config.silence_codes):
            raise ValueError("silence_codes must be codec vocabulary indices")
