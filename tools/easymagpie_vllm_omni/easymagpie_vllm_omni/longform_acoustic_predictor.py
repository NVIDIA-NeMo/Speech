# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in acoustic guidance and EOS sampling; regular predictor stays unchanged."""
from __future__ import annotations

import torch
from easymagpie_vllm_omni.acoustic_predictor import _MIN_SAMPLING_TEMPERATURE, EasyMagpieAcousticCodesPredictor
from vllm.config import VllmConfig


class EasyMagpieLongformAcousticCodesPredictor(EasyMagpieAcousticCodesPredictor):
    """Opt-in CFG, majority EOS, and protection of backbone residual storage."""

    uses_longform_sampling = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.audio_eos_policy = getattr(vllm_config.model_config.hf_config, "easymagpie_audio_eos_policy", "any")
        if self.audio_eos_policy not in {"any", "majority"}:
            raise ValueError("easymagpie_audio_eos_policy must be any or majority")
        self.eos_resample_count = 0
        self.cfg_pairs = []
        self.cfg_pair_provider = None

    @torch.no_grad()
    def advance(self, hidden_states: torch.Tensor, *, positions: torch.Tensor) -> None:
        self._prepare_cfg_pairs(None, positions)
        return super().advance(hidden_states.clone(), positions=positions)

    @torch.no_grad()
    def generate_codes(
        self,
        hidden_states: torch.Tensor,
        *,
        positions: torch.Tensor,
        predict: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance every cache row and sample only rows in ``predict``."""
        self._prepare_cfg_pairs(predict, positions)
        hidden_states = hidden_states.clone()
        if getattr(self, "audio_eos_policy", "any") == "any":
            return self._generate_codes_pass(hidden_states, positions=positions, predict=predict)
        if predict is None:
            predict = torch.ones(hidden_states.shape[0], dtype=torch.bool, device=hidden_states.device)
        # Predictor attention/MLP kernels may update their residual input in place.
        original_hidden = hidden_states.clone()
        codes = self._generate_codes_pass(hidden_states, positions=positions, predict=predict)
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
        )
        return torch.where(retry[:, None], corrected, normalized)

    def _generate_codes_pass(
        self,
        hidden_states: torch.Tensor,
        *,
        positions: torch.Tensor,
        predict: torch.Tensor | None = None,
        eos_free: bool = False,
        preserve_codes: torch.Tensor | None = None,
        retry: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        if predict is None:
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
            logits = torch.nan_to_num(logits, nan=0.0, posinf=100.0, neginf=-100.0).clamp(-100.0, 100.0)
            if eos_free:
                logits[..., self.arch.codebook_size] = -torch.inf
            values, indices = torch.topk(logits, self._sample_top_k, dim=-1)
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
            previous_indices = block.codebook_indices
            code_offset += block.num_codes
        return codes

    def _prepare_cfg_pairs(self, predict, positions):
        provider_ref = getattr(self, "cfg_pair_provider", None)
        if provider_ref is not None:
            provider = provider_ref()
            if provider is None:
                raise RuntimeError("Longform model was released before its acoustic predictor")
            self.cfg_pairs = provider(predict, positions)
