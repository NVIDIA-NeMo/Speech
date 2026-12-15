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
"""Architecture-specific acoustic-code predictors for EasyMagpie serving."""
from __future__ import annotations

import os
from collections.abc import Iterable, Sequence

import torch
from easymagpie_vllm_omni.config import NUM_SPECIAL_AUDIO_TOKENS, EasyMagpieOmniArch
from easymagpie_vllm_omni.local_transformer import EasyMagpieLocalTransformerPredictor
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.activation import get_act_fn
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.nemotron_h import NemotronHAttentionDecoderLayer, NemotronHMLPDecoderLayer

_DEFAULT_TOP_K = 80
_MIN_SAMPLING_TEMPERATURE = 1e-4

# Opt-in: run the 16-block predictor loop through vLLM's torch.compile + piecewise CUDA graphs
# (AcousticCodesLoop) for prefill, mixed and decode steps instead of eagerly.
_PREDICTOR_COMPILE = os.environ.get("EASYMAGPIE_PREDICTOR_COMPILE", "0") == "1"


class CodecLatentAudioEmbedder(nn.Module):
    """Embed stacked FSQ indices exactly like NemotronTTS v2."""

    def __init__(self, arch: EasyMagpieOmniArch) -> None:
        super().__init__()
        self.num_codebooks = arch.num_stacked_codebooks
        self.codebook_size = arch.codebook_size
        self.embedding_dim = arch.embedding_dim
        self.latent_dim = len(arch.codec_num_levels_per_group)

        levels = torch.tensor(arch.codec_num_levels_per_group, dtype=torch.long)
        bases = torch.cumprod(torch.tensor([1, *arch.codec_num_levels_per_group[:-1]]), dim=0)
        self.register_buffer("levels", levels, persistent=False)
        self.register_buffer("bases", bases, persistent=False)
        self.register_buffer("channels", torch.arange(self.num_codebooks).view(1, -1), persistent=False)

        self.audio_code_projection = nn.Linear(self.num_codebooks * self.latent_dim, self.embedding_dim)
        self.audio_special_embeddings = nn.Embedding(
            self.num_codebooks * NUM_SPECIAL_AUDIO_TOKENS,
            self.embedding_dim,
        )

    def _decode(self, codes: torch.Tensor) -> torch.Tensor:
        nonnegative = torch.div(codes.unsqueeze(-1), self.bases, rounding_mode="floor") % self.levels
        scale = torch.div(self.levels, 2, rounding_mode="floor")
        return ((nonnegative - scale) / scale).to(self.audio_code_projection.weight.dtype)

    def _special_rows(self, channels: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        special_ids = (codes - self.codebook_size).clamp(min=0, max=NUM_SPECIAL_AUDIO_TOKENS - 1)
        return channels * NUM_SPECIAL_AUDIO_TOKENS + special_ids

    def embed_audio_frame(self, codes: torch.Tensor) -> torch.Tensor:
        """Embed every stacked codebook in one serving frame."""
        if codes.shape[-1] != self.num_codebooks:
            raise ValueError(f"expected {self.num_codebooks} code channels, got {codes.shape[-1]}")
        codes = codes.long()
        is_special = codes >= self.codebook_size
        latent = self._decode(codes.clamp(max=self.codebook_size - 1)).masked_fill(is_special.unsqueeze(-1), 0.0)
        embedded = self.audio_code_projection(latent.flatten(start_dim=1))

        special = self.audio_special_embeddings(self._special_rows(self.channels, codes))
        return embedded + (special * is_special.unsqueeze(-1)).sum(dim=1)

    def embed_codebooks(self, codes: torch.Tensor, codebook_indices: Sequence[int]) -> torch.Tensor:
        """Embed selected predictor channels using their slices of the shared projection."""
        if codes.shape[-1] != len(codebook_indices):
            raise ValueError(f"got {codes.shape[-1]} codes for {len(codebook_indices)} codebook indices")
        codes = codes.long()
        embedded = None
        for input_index, codebook_index in enumerate(codebook_indices):
            channel_codes = codes[:, input_index]
            is_special = (channel_codes >= self.codebook_size).unsqueeze(-1)
            latent = self._decode(channel_codes.clamp(max=self.codebook_size - 1)).masked_fill(is_special, 0.0)
            start = codebook_index * self.latent_dim
            stop = start + self.latent_dim
            weight = self.audio_code_projection.weight[:, start:stop]
            channel_embedded = torch.nn.functional.linear(latent, weight, self.audio_code_projection.bias)
            rows = self._special_rows(codebook_index, channel_codes)
            channel_embedded = channel_embedded + self.audio_special_embeddings(rows) * is_special
            embedded = channel_embedded if embedded is None else embedded + channel_embedded
        assert embedded is not None
        return embedded / len(codebook_indices)


class AcousticCodesPredictorBlock(nn.Module):
    """One cached v2 predictor block: one attention/MLP pair plus one code head."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        predictor_config,
        codebook_index: int,
        num_output_tokens: int,
        prefix: str,
        cache_layer_index: int,
    ) -> None:
        super().__init__()
        self.codebook_indices = (codebook_index,)
        self.num_codes = 1
        self.layers = nn.ModuleList(
            [
                NemotronHAttentionDecoderLayer(
                    config=predictor_config,
                    layer_idx=0,
                    model_config=vllm_config.model_config,
                    cache_config=vllm_config.cache_config,
                    quant_config=vllm_config.quant_config,
                    parallel_config=vllm_config.parallel_config,
                    prefix=f"{prefix}.cache_layers.{cache_layer_index}",
                ),
                NemotronHMLPDecoderLayer(
                    config=predictor_config,
                    layer_idx=1,
                    model_config=vllm_config.model_config,
                    cache_config=vllm_config.cache_config,
                    quant_config=vllm_config.quant_config,
                    parallel_config=vllm_config.parallel_config,
                    prefix=f"{prefix}.blocks.{codebook_index}.layers.1",
                ),
            ]
        )
        activation = str(predictor_config.mlp_hidden_act).lower()
        if activation not in {"silu", "swish", "gelu", "relu", "relu2", "relu_squared"}:
            raise ValueError(f"unsupported acoustic predictor MLP activation {activation!r}")
        self.layers[1].mixer.act_fn = get_act_fn("relu2" if activation == "relu_squared" else activation)

        self.norm = RMSNorm(predictor_config.hidden_size, eps=predictor_config.layer_norm_epsilon)
        self.codebook_projection = nn.Linear(predictor_config.hidden_size, num_output_tokens)
        self.num_output_tokens = num_output_tokens

    def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.codebook_projection(hidden_states)
        return logits.unsqueeze(1)


# dynamic_arg_dims is explicit because this module uses PEP 563 string
# annotations. Every tensor argument except temperature is [num_tokens, ...].
@support_torch_compile(dynamic_arg_dims={"hidden_states": 0, "positions": 0, "predict": 0, "noise": 0})
class AcousticCodesLoop(nn.Module):
    """Compiled v2 predictor loop: every block, logits and sampling in one graph.

    The predictor's attention layers are vLLM splitting ops, so the loop runs as
    piecewise CUDA graphs between them. Pure-prefill steps call it with an
    all-false predict mask, which feeds MASK codes between blocks exactly as
    advance does; their sampled codes are discarded.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        # Tuple so nn.Module does not register the parent (no duplicate params).
        self._predictor_ref: tuple = ()

    def bind_predictor(self, predictor: "EasyMagpieAcousticCodesPredictor") -> None:
        self._predictor_ref = (predictor,)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        predict: torch.Tensor,
        noise: torch.Tensor,
        temperature: torch.Tensor,
    ) -> torch.Tensor:
        return self._predictor_ref[0]._codes_loop(hidden_states, positions, predict, noise, temperature)


class EasyMagpieAcousticCodesPredictor(nn.Module):
    """NemotronTTS v2 predictor backed by vLLM-managed global KV caches."""

    requires_all_tokens: bool = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        arch = EasyMagpieOmniArch.from_hf_config(vllm_config.model_config.hf_config)
        self.arch = arch
        self.audio_embedder = CodecLatentAudioEmbedder(arch)
        self.num_codebooks = arch.num_stacked_codebooks
        self.num_output_tokens = arch.codebook_size + 1
        self.register_buffer("_temperature_buf", torch.full((1,), 0.7, dtype=torch.float32), persistent=False)
        self.temperature = 0.7
        self.top_k = _DEFAULT_TOP_K
        self._sample_top_k = min(self.top_k, self.num_output_tokens)

        predictor_config = vllm_config.model_config.hf_config
        self.blocks = nn.ModuleList(
            [
                AcousticCodesPredictorBlock(
                    vllm_config=vllm_config,
                    predictor_config=predictor_config,
                    codebook_index=codebook_index,
                    num_output_tokens=self.num_output_tokens,
                    prefix=prefix,
                    cache_layer_index=predictor_config.num_hidden_layers + codebook_index,
                )
                for codebook_index in range(self.num_codebooks)
            ]
        )

        max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.register_buffer(
            "_gumbel_buf",
            torch.zeros(max_num_tokens, self.num_codebooks, self._sample_top_k, dtype=torch.float32),
            persistent=False,
        )
        self._code_loop: AcousticCodesLoop | None = None
        if _PREDICTOR_COMPILE:
            # Piecewise CUDA graphs replay from captured input addresses, so every
            # tensor fed to the compiled loop must live in a persistent buffer.
            self.register_buffer(
                "_loop_hidden",
                torch.zeros(max_num_tokens, predictor_config.hidden_size, dtype=vllm_config.model_config.dtype),
                persistent=False,
            )
            self.register_buffer("_loop_predict", torch.zeros(max_num_tokens, dtype=torch.bool), persistent=False)
            self._code_loop = AcousticCodesLoop(vllm_config=vllm_config, prefix=f"{prefix}.code_loop")
            self._code_loop.bind_predictor(self)

    @property
    def temperature(self) -> float:
        return self._temperature

    @temperature.setter
    def temperature(self, value: float) -> None:
        # Set during preprocessing, outside graphs; captured graphs read the buffer.
        self._temperature = float(value)
        self._temperature_buf.fill_(max(self._temperature, _MIN_SAMPLING_TEMPERATURE))

    def embed_audio_frame(self, codes: torch.Tensor) -> torch.Tensor:
        return self.audio_embedder.embed_audio_frame(codes)

    @torch.no_grad()
    def advance(self, hidden_states: torch.Tensor, *, positions: torch.Tensor) -> None:
        """Populate every predictor cache using MASK conditioning between blocks."""
        num_tokens = hidden_states.shape[0]
        if getattr(self, "_code_loop", None) is not None:
            predict = self._loop_predict[:num_tokens]
            predict.zero_()
            # Noise only feeds discarded samples here, so it is not refreshed.
            self._run_code_loop(hidden_states, positions, predict)
            return
        previous_codes = None
        previous_indices = None
        for block in self.blocks:
            if previous_codes is not None:
                hidden_states = hidden_states + self.audio_embedder.embed_codebooks(previous_codes, previous_indices)
            hidden_states = block(hidden_states, positions)
            previous_codes = torch.full(
                (num_tokens, block.num_codes),
                self.arch.mask_token_id,
                dtype=torch.long,
                device=hidden_states.device,
            )
            previous_indices = block.codebook_indices

    @torch.no_grad()
    def generate_codes(
        self,
        hidden_states: torch.Tensor,
        *,
        positions: torch.Tensor,
        predict: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance every cache row and sample only rows in ``predict``."""
        num_tokens = hidden_states.shape[0]
        if predict is None:
            predict = torch.ones(num_tokens, dtype=torch.bool, device=hidden_states.device)
        if predict.shape != (num_tokens,):
            raise ValueError(f"expected predict mask {(num_tokens,)}, got {tuple(predict.shape)}")

        noise = self._gumbel_buf[:num_tokens]
        noise.uniform_(1e-20, 1.0 - 1e-20)
        noise.log_().neg_().log_().neg_()
        if getattr(self, "_code_loop", None) is not None:
            static_predict = self._loop_predict[:num_tokens]
            static_predict.copy_(predict)
            return self._run_code_loop(hidden_states, positions, static_predict)
        temperature = max(float(self.temperature), _MIN_SAMPLING_TEMPERATURE)
        return self._codes_loop(hidden_states, positions, predict, noise, temperature)

    def _run_code_loop(self, hidden_states: torch.Tensor, positions: torch.Tensor, predict: torch.Tensor) -> torch.Tensor:
        """Copy the backbone output into the persistent input and run the compiled loop.

        The copy also keeps the caller's tensor (read again by the phoneme head)
        out of the compiled graph's residual stream.
        """
        assert self._code_loop is not None
        num_tokens = hidden_states.shape[0]
        static_hidden = self._loop_hidden[:num_tokens]
        static_hidden.copy_(hidden_states)
        return self._code_loop(static_hidden, positions, predict, self._gumbel_buf[:num_tokens], self._temperature_buf)

    def _codes_loop(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        predict: torch.Tensor,
        noise: torch.Tensor,
        temperature: torch.Tensor | float,
    ) -> torch.Tensor:
        """Run every block, sampling rows in ``predict`` and feeding MASK elsewhere."""
        num_tokens = hidden_states.shape[0]
        codes = torch.full(
            (num_tokens, self.num_codebooks),
            self.arch.mask_token_id,
            dtype=torch.long,
            device=hidden_states.device,
        )
        previous_codes = None
        previous_indices = None
        code_offset = 0
        for block in self.blocks:
            if previous_codes is not None:
                hidden_states = hidden_states + self.audio_embedder.embed_codebooks(previous_codes, previous_indices)
            hidden_states = block(hidden_states, positions)
            logits = block.compute_logits(hidden_states)
            logits = torch.nan_to_num(logits, nan=0.0, posinf=100.0, neginf=-100.0).clamp(-100.0, 100.0)
            values, indices = torch.topk(logits, self._sample_top_k, dim=-1)
            picked = (values / temperature + noise[:, code_offset : code_offset + block.num_codes]).argmax(
                dim=-1, keepdim=True
            )
            sampled = indices.gather(-1, picked).squeeze(-1)
            sampled = torch.where(sampled == self.arch.codebook_size, self.arch.audio_eos_id, sampled)
            previous_codes = torch.where(
                predict.unsqueeze(-1),
                sampled,
                torch.full_like(sampled, self.arch.mask_token_id),
            )
            codes[:, code_offset : code_offset + block.num_codes] = previous_codes
            previous_indices = block.codebook_indices
            code_offset += block.num_codes
        return codes

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load NeMo predictor weights, packing q/k/v through vLLM loaders."""
        params = dict(self.named_parameters())
        loaded = set()
        for name, tensor in weights:
            for shard_name, shard_id in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v")):
                marker = f".{shard_name}."
                if marker not in name:
                    continue
                mapped = name.replace(marker, ".qkv_proj.")
                param = params[mapped]
                param.weight_loader(param, tensor, shard_id)
                loaded.add(mapped)
                break
            else:
                param = params[name]
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, tensor)
                loaded.add(name)
        return loaded


def create_acoustic_predictor(*, vllm_config: VllmConfig, prefix: str = "") -> nn.Module:
    """Construct the predictor selected by the converted artifact."""
    arch = EasyMagpieOmniArch.from_hf_config(vllm_config.model_config.hf_config)
    if arch.acoustic_predictor_type == "local_transformer":
        return EasyMagpieLocalTransformerPredictor(vllm_config=vllm_config, prefix=prefix)
    if arch.acoustic_predictor_type == "acoustic_codes_predictor":
        return EasyMagpieAcousticCodesPredictor(vllm_config=vllm_config, prefix=prefix)
    raise ValueError(f"unsupported acoustic predictor {arch.acoustic_predictor_type!r}")
