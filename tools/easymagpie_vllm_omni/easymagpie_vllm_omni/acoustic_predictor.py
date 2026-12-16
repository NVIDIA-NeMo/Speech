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

from collections.abc import Iterable, Sequence

import torch
from easymagpie_vllm_omni.cfg_graph import CFGGraphBuffers
from easymagpie_vllm_omni.cfg_pairing import CFGPairingLayout
from easymagpie_vllm_omni.config import NUM_SPECIAL_AUDIO_TOKENS, EasyMagpieOmniArch
from easymagpie_vllm_omni.local_transformer import EasyMagpieLocalTransformerPredictor
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.activation import get_act_fn
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.nemotron_h import NemotronHAttentionDecoderLayer, NemotronHMLPDecoderLayer

_MIN_SAMPLING_TEMPERATURE = 1e-4
_DEFAULT_TOP_K = 80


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
        self.temperature = 0.7
        self.top_k = _DEFAULT_TOP_K
        self._sample_top_k = min(_DEFAULT_TOP_K, self.num_output_tokens)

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
        # Sampling scratch follows the predictor device and stays out of checkpoints.
        self.register_buffer(
            "_gumbel_buf",
            torch.zeros(max_num_tokens, 1, self.num_output_tokens, dtype=torch.float32),
            persistent=False,
        )
        # Original frame layout: one draw for every codebook before the loop.
        self.register_buffer(
            "_frame_gumbel_buf",
            torch.zeros(max_num_tokens, self.num_codebooks, self._sample_top_k, dtype=torch.float32),
            persistent=False,
        )

    def embed_audio_frame(self, codes: torch.Tensor) -> torch.Tensor:
        return self.audio_embedder.embed_audio_frame(codes)

    @torch.no_grad()
    def advance(
        self,
        hidden_states: torch.Tensor,
        *,
        positions: torch.Tensor,
        forced: torch.Tensor | None = None,
        forced_codes: torch.Tensor | None = None,
    ) -> None:
        """Populate every predictor cache using MASK conditioning between blocks.

        Args:
            hidden_states: Backbone output rows.
            positions: Absolute model positions.
            forced: Rows replayed after preemption, which feed ``forced_codes`` instead of MASK.
            forced_codes: Codes each replayed row sampled when it was first decoded.
        """
        num_tokens = hidden_states.shape[0]
        # Decoder residual norms may update their input in place. The phoneme
        # head still consumes the shared backbone output after this predictor.
        hidden_states = hidden_states.clone()
        previous_codes = None
        previous_indices = None
        code_offset = 0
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
            previous_codes = _force_feedback(previous_codes, forced, forced_codes, code_offset, block.num_codes)
            previous_indices = block.codebook_indices
            code_offset += block.num_codes

    @torch.no_grad()
    def generate_codes(
        self,
        hidden_states: torch.Tensor,
        *,
        positions: torch.Tensor,
        predict: torch.Tensor | None = None,
        pairing: CFGPairingLayout | None = None,
        graph_pairing: CFGGraphBuffers | None = None,
        cfg_scale: torch.Tensor | None = None,
        temperature: torch.Tensor | float | None = None,
        top_k: torch.Tensor | int | None = None,
        fixed_sampling: bool = False,
        forced: torch.Tensor | None = None,
        forced_codes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance physical caches, guide logits, and share logical sampled feedback.

        Rows in ``forced`` are replayed after preemption: their caches are rebuilt with the codes they
        sampled when first decoded (``forced_codes``), whatever is sampled now.

        ``pairing`` is an eager-only token-row map supplied after runner reordering.
        ``graph_pairing`` instead supplies fixed-shape runtime tensor mappings.
        Sampling settings index physical token rows; conditional rows own settings.
        The runner selects ``fixed_sampling`` only for batches validated on the host
        as temperature 0.7 / top-k 80 / CFG scale 2.5. Other batches use runtime
        settings outside full graph replay.
        """
        num_tokens = hidden_states.shape[0]
        if predict is None:
            predict = torch.ones(num_tokens, dtype=torch.bool, device=hidden_states.device)
        if predict.shape != (num_tokens,):
            raise ValueError(f"expected predict mask {(num_tokens,)}, got {tuple(predict.shape)}")

        # Identity row gathers/scatters still launch CUDA kernels during graph replay.
        # Keep unpaired sampling and feedback in physical-row order to avoid this
        # repeated overhead in the per-codebook decoding loop.
        unpaired = pairing is None and graph_pairing is None
        # Without request settings an unpaired batch samples with the predictor's
        # model-wide settings, in the frame layout of fixed sampling.
        model_wide = unpaired and temperature is None and top_k is None and not fixed_sampling
        frame_layout = fixed_sampling or model_wide
        frame_temperature = max(float(self.temperature), _MIN_SAMPLING_TEMPERATURE) if model_wide else 0.7
        frame_top_k = self._sample_top_k if model_wide else min(_DEFAULT_TOP_K, self.num_output_tokens)
        temperature = self.temperature if temperature is None else temperature
        top_k = self.top_k if top_k is None else top_k
        if graph_pairing is not None:
            owners = graph_pairing.owners[:num_tokens]
            partners = graph_pairing.partners[:num_tokens]
            predict = predict & graph_pairing.active[:num_tokens]
            # Sample a fixed physical shape, then gather only public-owner results.
            # Private and padding draws never feed valid acoustic histories.
            rows = torch.arange(num_tokens, device=hidden_states.device)
        elif pairing is not None:
            # Allocate row mappings only for CFG; unpaired decoding needs no index buffers.
            owners = torch.arange(num_tokens, device=hidden_states.device)
            partners = owners.clone()
            for conditional, unconditional in zip(pairing.conditional_rows, pairing.unconditional_rows):
                c = torch.tensor(conditional, device=hidden_states.device, dtype=torch.long)
                u = torch.tensor(unconditional, device=hidden_states.device, dtype=torch.long)
                if not torch.equal(predict[c], predict[u]):
                    raise ValueError("CFG prediction masks must agree between branches")
                owners[u] = c
                partners[c] = u
            # CFG is eager: sample only logical audio rows, including in mixed prefill.
            rows = torch.nonzero(predict & (owners == torch.arange(num_tokens, device=owners.device))).flatten()

        def select_setting(value: float | int | torch.Tensor) -> float | int | torch.Tensor:
            """Select and broadcast sampling settings for the active physical rows.

            Args:
                value: Value to validate or stage.

            Returns:
                Scalar settings unchanged, or settings selected and broadcast for active rows.
            """
            if isinstance(value, torch.Tensor):
                # Unpaired settings already follow physical-row order; reshape without a gather.
                return (value if unpaired else value[rows]).reshape(-1, 1, 1)
            return value

        row_temperature = frame_temperature if frame_layout else select_setting(temperature)
        row_top_k = frame_top_k if frame_layout else select_setting(top_k)
        if pairing is not None and isinstance(row_temperature, torch.Tensor) and (row_temperature <= 0).all():
            row_temperature = 0.0  # Eager CFG greedy inference consumes no random draws.

        frame_noise = None
        if frame_layout:
            # Use the physical batch size directly without constructing identity row indices.
            # Keep draws for masked rows to preserve RNG consumption and fixed graph shapes.
            frame_noise = self._frame_gumbel_buf[: num_tokens if unpaired else rows.shape[0]]
            frame_noise.uniform_(1e-20, 1.0 - 1e-20)
            frame_noise.log_().neg_().log_().neg_()

        codes = torch.full(
            (num_tokens, self.num_codebooks),
            self.arch.mask_token_id,
            dtype=torch.long,
            device=hidden_states.device,
        )
        # Decoder residual norms may update their input in place. The phoneme
        # head still consumes the shared backbone output after this predictor.
        hidden_states = hidden_states.clone()
        previous_codes = None
        previous_indices = None
        code_offset = 0
        for block in self.blocks:
            if previous_codes is not None:
                hidden_states = hidden_states + self.audio_embedder.embed_codebooks(previous_codes, previous_indices)
            hidden_states = block(hidden_states, positions)
            logits = block.compute_logits(hidden_states)
            # Reuse unpaired logits directly; an identity gather would copy them in every block.
            logical_logits = logits if unpaired else logits[rows]
            if not unpaired:
                # Partner lookup and guidance arithmetic are needed only for CFG rows.
                scales = 2.5 if fixed_sampling else cfg_scale[rows].reshape(-1, 1, 1)
                # NeMo multiplies by Python scalars: half/BF16 products use FP32
                # arithmetic then round individually before the branch sum.
                if fixed_sampling:
                    conditional = scales * logical_logits
                    unconditional = (1.0 - scales) * logits[partners[rows]]
                else:
                    conditional = (scales * logical_logits.float()).to(logits.dtype)
                    unconditional = ((1.0 - scales) * logits[partners[rows]].float()).to(logits.dtype)
                guided = conditional + unconditional
                if graph_pairing is not None or fixed_sampling:
                    paired = partners[rows] != rows
                    logical_logits = torch.where(paired[:, None, None], guided, logical_logits)
                else:
                    logical_logits = guided
            logits = logical_logits
            logits = torch.nan_to_num(logits, nan=0.0, posinf=100.0, neginf=-100.0).clamp(-100.0, 100.0)
            if frame_layout:
                values, indices = torch.topk(logits, frame_top_k, dim=-1)
                noise = frame_noise[:, code_offset : code_offset + block.num_codes]
                picked = (values / frame_temperature + noise).argmax(dim=-1, keepdim=True)
                sampled = indices.gather(-1, picked).squeeze(-1)
            else:
                sampled = self._sample_codes(logits, temperature=row_temperature, top_k=row_top_k)
            sampled = torch.where(sampled == self.arch.codebook_size, self.arch.audio_eos_id, sampled)
            if unpaired:
                # Physical rows already own their samples and next-block feedback.
                # Apply masks directly, avoiding buffer fill, scatter and owner gather per block.
                previous_codes = torch.where(predict[:, None], sampled, self.arch.mask_token_id)
                previous_codes = _force_feedback(previous_codes, forced, forced_codes, code_offset, block.num_codes)
            else:
                # CFG still needs remapping so paired branches receive their owner's feedback.
                previous_codes = torch.full(
                    (num_tokens, block.num_codes),
                    self.arch.mask_token_id,
                    dtype=torch.long,
                    device=hidden_states.device,
                )
                previous_codes[rows] = torch.where(predict[rows, None], sampled, self.arch.mask_token_id)
                # Replayed public rows carry their recorded codes; the gather shares them with partners.
                previous_codes = _force_feedback(previous_codes, forced, forced_codes, code_offset, block.num_codes)
                previous_codes = previous_codes[owners]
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

    def _sample_codes(
        self,
        logits: torch.Tensor,
        *,
        temperature: float | torch.Tensor,
        top_k: int | torch.Tensor,
    ) -> torch.Tensor:
        """Match NeMo cutoff ties and argmax semantics, with request-owned settings.

        Args:
            logits: Acoustic code logits.
            temperature: Acoustic sampling temperature, scalar or per-row tensor.
            top_k: Acoustic cutoff, scalar or per-row tensor.

        Returns:
            Sampled acoustic code IDs for each logical row and codebook.
        """
        if isinstance(top_k, torch.Tensor):
            cutoff_index = (top_k.clamp(1, self.num_output_tokens) - 1).expand(*logits.shape[:-1], 1)
            cutoff = logits.sort(dim=-1, descending=True).values.gather(-1, cutoff_index)
        else:
            cutoff = logits.topk(min(top_k, self.num_output_tokens), dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < cutoff, float("-inf"))
        if not isinstance(temperature, torch.Tensor) and temperature <= 0:
            return logits.argmax(dim=-1)
        noise = self._gumbel_buf[: logits.shape[0], : logits.shape[1]]
        noise.uniform_(1e-20, 1.0 - 1e-20)
        noise.log_().neg_().log_().neg_()
        positive_temperature = (
            torch.where(temperature > 0, temperature, torch.ones_like(temperature))
            if isinstance(temperature, torch.Tensor)
            else temperature
        )
        sampled = (logits.float() / positive_temperature + noise).argmax(dim=-1)
        if isinstance(temperature, torch.Tensor):
            sampled = torch.where((temperature <= 0).squeeze(-1), logits.argmax(dim=-1), sampled)
        return sampled


def create_acoustic_predictor(*, vllm_config: VllmConfig, prefix: str = "") -> nn.Module:
    """Construct the predictor selected by the converted artifact."""
    arch = EasyMagpieOmniArch.from_hf_config(vllm_config.model_config.hf_config)
    if arch.acoustic_predictor_type == "local_transformer":
        return EasyMagpieLocalTransformerPredictor(vllm_config=vllm_config, prefix=prefix)
    if arch.acoustic_predictor_type == "acoustic_codes_predictor":
        return EasyMagpieAcousticCodesPredictor(vllm_config=vllm_config, prefix=prefix)
    raise ValueError(f"unsupported acoustic predictor {arch.acoustic_predictor_type!r}")


def _force_feedback(
    codes: torch.Tensor,
    forced: torch.Tensor | None,
    forced_codes: torch.Tensor | None,
    offset: int,
    count: int,
) -> torch.Tensor:
    """Replace the next-block feedback of replayed rows with the codes they originally sampled.

    Args:
        codes: Feedback codes of one block, one row per token.
        forced: Replayed rows, or ``None``.
        forced_codes: Recorded codes of every codebook, one row per token.
        offset: First codebook of this block.
        count: Number of codebooks of this block.

    Returns:
        The feedback codes with replayed rows replaced (graph-safe, no host synchronization).
    """
    if forced is None:
        return codes
    return torch.where(forced[:, None], forced_codes[:, offset : offset + count], codes)
