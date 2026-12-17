# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Architecture-specific acoustic-code predictors for EasyMagpie serving."""
from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from copy import copy

import torch
from easymagpie_vllm_omni.config import NUM_SPECIAL_AUDIO_TOKENS, EasyMagpieOmniArch
from easymagpie_vllm_omni.local_transformer import EasyMagpieLocalTransformerPredictor
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.nemotron_h import NemotronHAttentionDecoderLayer, NemotronHMLPDecoderLayer

_DEFAULT_TOP_K = 80
_MIN_SAMPLING_TEMPERATURE = 1e-4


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

    @torch.no_grad()
    def prepare_codebook_lookup(self):
        weight = self.audio_code_projection.weight
        if weight.device.type != 'cuda' or weight.dtype != torch.bfloat16 or torch.cuda.is_current_stream_capturing():
            return False
        if (
            self.num_codebooks
            * (self.codebook_size + NUM_SPECIAL_AUDIO_TOKENS)
            * self.embedding_dim
            * weight.element_size()
            > 256 * 1024**2
        ):
            return False
        ids = torch.arange(self.codebook_size + NUM_SPECIAL_AUDIO_TOKENS, device=weight.device).unsqueeze(-1)
        table = torch.stack([self._embed_codebooks_original(ids, (channel,)) for channel in range(self.num_codebooks)])
        from easymagpie_vllm_omni.fused_embedding_lookup import validate_lookup

        valid = validate_lookup(self, table)
        print('CODEBOOK_EMBEDDING_LOOKUP_VALIDATED', valid, flush=True)
        self.register_buffer('_codebook_lookup', table if valid else None, persistent=False)
        if not valid:
            return False
        return True

    def embed_codebooks(self, codes: torch.Tensor, codebook_indices: Sequence[int]) -> torch.Tensor:
        table = getattr(self, '_codebook_lookup', None)
        if (
            table is not None
            and table.dtype == self.audio_code_projection.weight.dtype == torch.bfloat16
            and table.device == codes.device == self.audio_code_projection.weight.device
            and len(codebook_indices) == 1
            and 0 <= codebook_indices[0] < self.num_codebooks
            and codes.ndim == 2
            and codes.shape[1] == 1
            and 0 < codes.shape[0] <= 32
            and codes.is_cuda
            and codes.dtype == torch.long
        ):
            from easymagpie_vllm_omni.fused_embedding_lookup import lookup_codebook

            return lookup_codebook(table, codes, codebook_indices[0], self.codebook_size)
        return self._embed_codebooks_original(codes, codebook_indices)

    def _embed_codebooks_original(self, codes: torch.Tensor, codebook_indices: Sequence[int]) -> torch.Tensor:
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
        mlp = self.layers[1]
        activation = str(predictor_config.mlp_hidden_act).lower()
        if activation in {"silu", "swish"}:
            mlp.mixer.act_fn = nn.SiLU()
        elif activation == "gelu":
            mlp.mixer.act_fn = nn.GELU()
        elif activation == "relu":
            mlp.mixer.act_fn = nn.ReLU()
        elif activation not in {"relu2", "relu_squared"}:
            raise ValueError(f"unsupported acoustic predictor MLP activation {activation!r}")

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
        self._fused_sampling = os.environ.get("EASYMAGPIE_FUSED_ACOUSTIC_SAMPLING", "0") == "1"
        self._selected_sampling = os.environ.get("EASYMAGPIE_SELECTED_ACOUSTIC_SAMPLING", "0") == "1"
        self.temperature = 0.7
        self.top_k = _DEFAULT_TOP_K
        self._sample_top_k = min(self.top_k, self.num_output_tokens)

        predictor_config = copy(vllm_config.model_config.hf_config)
        intermediate_size = getattr(predictor_config, "acoustic_codes_predictor_intermediate_size", None)
        if intermediate_size is not None:
            if int(intermediate_size) <= 0:
                raise ValueError("acoustic_codes_predictor_intermediate_size must be positive")
            predictor_config.intermediate_size = int(intermediate_size)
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
        self._gumbel_buf = torch.zeros(
            max_num_tokens,
            self.num_codebooks,
            self._sample_top_k,
            dtype=torch.float32,
        )
        self.uses_longform_sampling = bool(self.arch.longform)
        self.audio_eos_policy = (
            getattr(vllm_config.model_config.hf_config, "easymagpie_audio_eos_policy", "majority")
            if self.uses_longform_sampling
            else "any"
        )
        if self.audio_eos_policy not in {"any", "majority"}:
            raise ValueError("easymagpie_audio_eos_policy must be any or majority")
        self.eos_resample_count = 0
        self.cfg_pairs = []
        self.cfg_pair_provider = None

    def embed_audio_frame(self, codes: torch.Tensor) -> torch.Tensor:
        return self.audio_embedder.embed_audio_frame(codes)

    @torch.no_grad()
    def advance(
        self, hidden_states: torch.Tensor, *, positions: torch.Tensor, teacher_codes: torch.Tensor | None = None
    ) -> None:
        """Populate caches, optionally teacher-forcing historical acoustic targets."""
        self._validate_history_conditions(hidden_states, teacher_codes=teacher_codes)
        if getattr(self, "uses_longform_sampling", False):
            self._prepare_cfg_pairs(None, positions)
            hidden_states = hidden_states.clone()
        num_tokens = hidden_states.shape[0]
        previous_codes = None
        previous_indices = None
        for block in self.blocks:
            if previous_codes is not None:
                hidden_states = hidden_states + self.audio_embedder.embed_codebooks(previous_codes, previous_indices)
            hidden_states = block(hidden_states, positions)
            previous_codes = (
                torch.full(
                    (num_tokens, block.num_codes),
                    self.arch.mask_token_id,
                    dtype=torch.long,
                    device=hidden_states.device,
                )
                if teacher_codes is None
                else teacher_codes[:, list(block.codebook_indices)]
            )
            previous_indices = block.codebook_indices

    @torch.no_grad()
    def generate_codes(
        self,
        hidden_states: torch.Tensor,
        *,
        positions: torch.Tensor,
        predict: torch.Tensor | None = None,
        sample_indices: torch.Tensor | None = None,
        force_eos: torch.Tensor | None = None,
        teacher_codes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance every cache row and sample only rows in ``predict``."""
        self._validate_history_conditions(hidden_states, teacher_codes=teacher_codes, force_eos=force_eos)
        if predict is None:
            sample_indices = None
        if getattr(self, "uses_longform_sampling", False):
            self._prepare_cfg_pairs(predict, positions)
            hidden_states = hidden_states.clone()
        if getattr(self, "audio_eos_policy", "any") == "any" or force_eos is not None:
            return self._generate_codes_pass(
                hidden_states,
                positions=positions,
                predict=predict,
                sample_indices=sample_indices,
                force_eos=force_eos,
                teacher_codes=teacher_codes,
            )
        if predict is None:
            predict = torch.ones(hidden_states.shape[0], dtype=torch.bool, device=hidden_states.device)
        # Predictor attention/MLP kernels may update their residual input in place.
        original_hidden = hidden_states.clone()
        codes = self._generate_codes_pass(
            hidden_states,
            positions=positions,
            predict=predict,
            sample_indices=sample_indices,
            teacher_codes=teacher_codes,
        )
        votes = (codes == self.arch.audio_eos_id).sum(dim=-1)
        majority = votes * 2 > self.num_codebooks
        normalized = torch.where(majority[:, None], torch.full_like(codes, self.arch.audio_eos_id), codes)
        retry = (votes > 0) & ~majority & predict
        if not bool(retry.any().item()):
            return normalized
        self.eos_resample_count += int(retry.sum().item())
        # These blocks contain attention KV caches only. Re-evaluate at the SAME
        # vLLM positions/slots: current KV rows are overwritten, not appended.
        # Preserve every non-retried row's first-pass choices while rebuilding
        # downstream codebook conditioning for the EOS-free redraw.
        corrected = self._generate_codes_pass(
            original_hidden,
            positions=positions,
            predict=predict,
            eos_free=True,
            preserve_codes=codes,
            retry=retry,
            teacher_codes=teacher_codes,
        )
        return torch.where(retry[:, None], corrected, normalized)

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

    def _generate_codes_pass(
        self,
        hidden_states: torch.Tensor,
        *,
        positions: torch.Tensor,
        predict: torch.Tensor | None = None,
        sample_indices: torch.Tensor | None = None,
        eos_free: bool = False,
        preserve_codes: torch.Tensor | None = None,
        retry: torch.Tensor | None = None,
        force_eos: torch.Tensor | None = None,
        teacher_codes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        if predict is None:
            sample_indices = None
            predict = torch.ones(num_tokens, dtype=torch.bool, device=hidden_states.device)
        if predict.shape != (num_tokens,):
            raise ValueError(f"expected predict mask {(num_tokens,)}, got {tuple(predict.shape)}")

        noise = self._gumbel_buf[:num_tokens]
        noise.uniform_(1e-20, 1.0 - 1e-20)
        noise.log_().neg_().log_().neg_()
        temperature = max(float(self.temperature), _MIN_SAMPLING_TEMPERATURE)

        codes = torch.full(
            (num_tokens, self.num_codebooks),
            self.arch.mask_token_id,
            dtype=torch.long,
            device=hidden_states.device,
        )
        selected = (
            sample_indices
            if getattr(self, '_selected_sampling', False)
            and self._fused_sampling
            and hidden_states.is_cuda
            and sample_indices is not None
            and sample_indices.is_cuda
            and sample_indices.device == hidden_states.device
            and 0 < 2 * sample_indices.numel() < num_tokens
            and preserve_codes is None
            and not getattr(self, 'cfg_pairs', ())
            and force_eos is None
            and teacher_codes is None
            else None
        )
        previous_codes = None
        previous_indices = None
        code_offset = 0
        for block in self.blocks:
            if previous_codes is not None:
                hidden_states = hidden_states + self.audio_embedder.embed_codebooks(previous_codes, previous_indices)
            hidden_states = block(hidden_states, positions)
            logits = block.compute_logits(hidden_states)
            pairs = getattr(self, "cfg_pairs", ())
            if pairs:
                from easymagpie_vllm_omni.cfg import blend_cfg_logits, synchronize_cfg_codes

                logits = blend_cfg_logits(logits, pairs)
            if selected is not None and logits.is_contiguous():
                from easymagpie_vllm_omni.selected_acoustic_sampling import (
                    sample_selected_topk,
                    sanitize_selected_logits,
                )

                sampled_logits = sanitize_selected_logits(logits, selected)
                if eos_free:
                    sampled_logits[..., self.arch.codebook_size] = -torch.inf
                values, indices = torch.topk(sampled_logits, self._sample_top_k, dim=-1)
                previous_codes = sample_selected_topk(
                    values,
                    indices,
                    noise[:, code_offset : code_offset + block.num_codes],
                    predict,
                    codes,
                    selected,
                    code_offset,
                    temperature,
                    self.arch.codebook_size,
                    self.arch.audio_eos_id,
                    self.arch.mask_token_id,
                )
                previous_indices = block.codebook_indices
                code_offset += block.num_codes
                continue
            if self._fused_sampling and logits.is_cuda and logits.is_contiguous():
                from easymagpie_vllm_omni.fused_acoustic_sampling import sanitize_logits

                logits = sanitize_logits(logits)
            else:
                logits = torch.nan_to_num(logits, nan=0.0, posinf=100.0, neginf=-100.0).clamp(-100.0, 100.0)
            if eos_free:
                logits[..., self.arch.codebook_size] = -torch.inf
            values, indices = torch.topk(logits, self._sample_top_k, dim=-1)
            if (
                self._fused_sampling
                and values.is_cuda
                and not pairs
                and preserve_codes is None
                and force_eos is None
                and teacher_codes is None
            ):
                from easymagpie_vllm_omni.fused_acoustic_sampling import sample_topk

                previous_codes = sample_topk(
                    values,
                    indices,
                    noise[:, code_offset : code_offset + block.num_codes],
                    predict,
                    codes,
                    code_offset,
                    temperature,
                    self.arch.codebook_size,
                    self.arch.audio_eos_id,
                    self.arch.mask_token_id,
                )
            else:
                picked = (values / temperature + noise[:, code_offset : code_offset + block.num_codes]).argmax(
                    dim=-1, keepdim=True
                )
                sampled = indices.gather(-1, picked).squeeze(-1)
                if pairs:
                    sampled = synchronize_cfg_codes(sampled, pairs)
                sampled = torch.where(sampled == self.arch.codebook_size, self.arch.audio_eos_id, sampled)
                previous_codes = torch.where(
                    predict.unsqueeze(-1),
                    sampled,
                    torch.full_like(sampled, self.arch.mask_token_id),
                )
                if preserve_codes is not None:
                    previous_codes = torch.where(
                        retry[:, None],
                        previous_codes,
                        preserve_codes[:, code_offset : code_offset + block.num_codes],
                    )
                codes[:, code_offset : code_offset + block.num_codes] = previous_codes
            # Native EOS-head decisions override this bank before its codes
            # condition the next bank. Non-audio prefill positions stay MASK.
            if force_eos is not None:
                previous_codes = torch.where(
                    (force_eos & predict)[:, None],
                    torch.full_like(previous_codes, self.arch.audio_eos_id),
                    previous_codes,
                )
                codes[:, code_offset : code_offset + block.num_codes] = previous_codes
            if teacher_codes is not None:
                previous_codes = torch.where(
                    predict[:, None], previous_codes, teacher_codes[:, list(block.codebook_indices)]
                )
            previous_indices = block.codebook_indices
            code_offset += block.num_codes
        return codes

    def _validate_history_conditions(self, hidden_states, *, teacher_codes=None, force_eos=None):
        count = hidden_states.shape[0]
        if teacher_codes is not None:
            if teacher_codes.shape != (count, self.num_codebooks) or teacher_codes.dtype != torch.long:
                raise ValueError("teacher_codes must be long [tokens, codebooks]")
            if teacher_codes.device != hidden_states.device:
                raise ValueError("teacher_codes must share the hidden-state device")
        if force_eos is not None:
            if force_eos.shape != (count,) or force_eos.dtype != torch.bool:
                raise ValueError("force_eos must be bool [tokens]")
            if force_eos.device != hidden_states.device:
                raise ValueError("force_eos must share the hidden-state device")

    def _prepare_cfg_pairs(self, predict, positions):
        provider_ref = getattr(self, "cfg_pair_provider", None)
        if provider_ref is not None:
            provider = provider_ref()
            if provider is None:
                raise RuntimeError("Longform model was released before its acoustic predictor")
            self.cfg_pairs = provider(predict, positions)


def create_acoustic_predictor(*, vllm_config: VllmConfig, prefix: str = "") -> nn.Module:
    """Construct the predictor selected by the converted artifact."""
    arch = EasyMagpieOmniArch.from_hf_config(vllm_config.model_config.hf_config)
    if arch.acoustic_predictor_type == "local_transformer":
        return EasyMagpieLocalTransformerPredictor(vllm_config=vllm_config, prefix=prefix)
    if arch.acoustic_predictor_type == "acoustic_codes_predictor":
        return EasyMagpieAcousticCodesPredictor(vllm_config=vllm_config, prefix=prefix)
    raise ValueError(f"unsupported acoustic predictor {arch.acoustic_predictor_type!r}")
