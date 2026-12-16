# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from vllm.config import VllmConfig
from vllm_omni.model_executor.models.output_templates import OmniOutput

from nemo.collections.asr.parts.submodules.transducer_decoding.label_looping_base import LabelLoopingStateItem

from .buffering import CHUNK_FRAMES, LEFT_FRAMES, RIGHT_FRAMES, SAMPLE_RATE, SAMPLES_PER_FRAME
from .checkpoint import restore_model


class NeMoRNNTForTranslation(nn.Module):
    """One vLLM generation request processes one buffered RNNT window."""

    input_modalities = "audio"
    is_attention_free = True  # Encoder attention is local to forward(), with no vLLM KV cache.
    have_multimodal_outputs = True
    enable_update_additional_information = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config

    def load_checkpoint(self) -> None:
        config = self.vllm_config
        with torch.device("cpu"):
            self.rnnt = restore_model(config.model_config.hf_config.checkpoint)
        torch.set_float32_matmul_precision("high")
        self.rnnt.to(device=config.device_config.device, dtype=config.model_config.dtype)
        self.decoder = self.rnnt.decoding.decoding.decoding_computer
        preprocessor = self.rnnt.cfg.preprocessor
        stride = round(SAMPLE_RATE * preprocessor.window_stride) * self.rnnt.encoder.subsampling_factor
        if preprocessor.sample_rate != SAMPLE_RATE or stride != SAMPLES_PER_FRAME:
            raise ValueError("RNNT serving requires a 16 kHz checkpoint with an 80 ms encoder frame")

    def embed_input_ids(self, input_ids: torch.Tensor, **_: Any) -> torch.Tensor:
        return torch.zeros((input_ids.numel(), 1), device=input_ids.device)

    def compute_logits(self, hidden_states: Any) -> None:
        return None

    def get_dummy_runtime_additional_information(self, num_reqs: int) -> list[dict]:
        # Profile the largest live window so Omni accounts for RNNT activations.
        samples = (LEFT_FRAMES + CHUNK_FRAMES + RIGHT_FRAMES) * SAMPLES_PER_FRAME
        info = {
            "rnnt_pcm": torch.zeros(samples, dtype=torch.int16),
            "rnnt_crop": torch.tensor([LEFT_FRAMES, CHUNK_FRAMES]),
        }
        return [info] * num_reqs

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        model_intermediate_buffer: list[dict] | None = None,
        runtime_additional_information: list[dict] | None = None,
        **_: Any,
    ) -> OmniOutput:
        infos = model_intermediate_buffer or runtime_additional_information
        if not infos:
            return OmniOutput(text_hidden_states=None, multimodal_outputs={})

        device = self.rnnt.device
        pcm = [info["rnnt_pcm"].reshape(-1) for info in infos]
        crops = [info["rnnt_crop"].tolist() for info in infos]
        audio = pad_sequence(pcm, batch_first=True).to(device=device, dtype=torch.float32).div_(32768)
        # The centered frontend needs extra padding for short final windows.
        min_samples = self.rnnt.preprocessor.featurizer.n_fft // 2 + 1
        if audio.shape[1] < min_samples:
            audio = nn.functional.pad(audio, (0, min_samples - audio.shape[1]))
        sample_lengths = torch.tensor([row.numel() for row in pcm], device=device)
        encoded, lengths = self.rnnt(input_signal=audio, input_signal_length=sample_lengths)
        encoded = encoded.transpose(1, 2)

        # Decode the body only. The encoder has already seen both context regions.
        bodies = pad_sequence([row[left:] for row, (left, _) in zip(encoded, crops)], batch_first=True)
        left, body = torch.tensor(crops, device=device).unbind(dim=1)
        lengths = (lengths - left).clamp_min(0)
        lengths = torch.where(body < 0, lengths, torch.minimum(lengths, body))
        if bodies.shape[1] == 0:
            return OmniOutput(
                text_hidden_states=None,
                multimodal_outputs={"rnnt_token_ids": [torch.empty(0, dtype=torch.long)] * len(infos)},
            )

        prior = [_state_from_payload(info, device, encoded.dtype) for info in infos]
        prior_batch = self.decoder.merge_to_batched_state(prior) if any(item is not None for item in prior) else None
        hypotheses, state = self.decoder(x=bodies, out_len=lengths, prev_batched_state=prior_batch)
        token_counts = hypotheses.current_lengths.tolist()
        tokens = [row[:count] for row, count in zip(hypotheses.transcript, token_counts)]
        states = self.decoder.split_batched_state(state)
        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={
                "rnnt_token_ids": tokens,
                # Omni's request serializer goes through NumPy, which has no native BF16 dtype.
                "rnnt_h": [item.predictor_state[0].float() for item in states],
                "rnnt_c": [item.predictor_state[1].float() for item in states],
                "rnnt_projection": [item.predictor_output.float() for item in states],
                "rnnt_label": [item.label for item in states],
                "rnnt_length": [item.decoded_length for item in states],
            },
        )


def _state_from_payload(info: dict, device: torch.device, dtype: torch.dtype) -> LabelLoopingStateItem | None:
    if "rnnt_h" not in info:
        return None
    return LabelLoopingStateItem(
        predictor_state=(info["rnnt_h"].to(device, dtype), info["rnnt_c"].to(device, dtype)),
        predictor_output=info["rnnt_projection"].to(device, dtype),
        label=info["rnnt_label"].to(device),
        decoded_length=info["rnnt_length"].to(device),
    )
