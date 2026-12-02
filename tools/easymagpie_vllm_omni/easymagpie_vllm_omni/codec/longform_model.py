# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in codec warm-up; regular codec implementation and configuration are unchanged."""
from __future__ import annotations

from typing import Any
import torch
from easymagpie_vllm_omni.codec.model import EasyMagpieCodecForConditionalGeneration, OmniOutput


class EasyMagpieLongformCodecForConditionalGeneration(EasyMagpieCodecForConditionalGeneration):
    """Decode native warm-up and control frames in the separate longform pipeline."""

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        _configure_native_codec(self.config, vllm_config.model_config.hf_config)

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
            _prefix_skip_samples(self.config, positions, frame_counts, request_token_spans)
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


def _replace_terminal_control(rows, config):
    if not getattr(config, "include_terminal_eos_frame", False) or rows.shape[0] == 0:
        return rows
    if bool(rows[-1].ge(config.codebook_size).any().item()):
        rows = rows.clone()
        rows[-1] = torch.as_tensor(config.silence_codes, dtype=rows.dtype, device=rows.device)
    return rows


def _prefix_skip_samples(config, positions, frame_counts, request_token_spans):
    prefix = int(getattr(config, "prefix_silence_frames", 0))
    if not prefix:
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
        max(0, min(count, prefix - int(positions[start].item()))) * config.samples_per_frame
        for start, count in zip(starts, frame_counts, strict=True)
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
