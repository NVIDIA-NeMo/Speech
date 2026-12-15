# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import math
from dataclasses import replace
from typing import List, Optional, Tuple

import torch

from nemo.collections.tts.modules.nemotron_h_decoder import (
    HybridMambaAttentionDynamicCache,
    NemotronHBlock,
    NemotronHConfig,
    NemotronHRMSNorm,
)
from nemo.collections.tts.parts.utils.helpers import get_mask_from_lengths


_IGNORE_INDEX = -100


class AcousticCodesPredictorBlock(torch.nn.Module):
    """A causal stack of Nemotron-H attention and feed-forward layer pairs."""

    def __init__(
        self,
        backbone_config: NemotronHConfig,
        first_code: int,
        num_codes: int,
        num_output_tokens: int,
        n_layers: int = 1,
    ):
        """Build a block that predicts one or more consecutive codebooks.

        Args:
            backbone_config: Configuration of the Nemotron-H backbone.
            first_code: Index of the first codebook predicted by this block.
            num_codes: Number of consecutive codebooks predicted by this block.
            num_output_tokens: Number of output classes for each codebook.
            n_layers: Number of attention and feed-forward layer pairs.
        """
        super().__init__()
        assert n_layers > 0, "acoustic_codes_predictor_n_layers must be positive"
        self.codebook_indices = tuple(range(first_code, first_code + num_codes))
        self.num_codes = num_codes
        self.num_output_tokens = num_output_tokens
        self.config = replace(
            backbone_config,
            num_hidden_layers=2 * n_layers,
            hybrid_override_pattern="*-" * n_layers,
        )
        self.layers = torch.nn.ModuleList(
            [NemotronHBlock(self.config, layer_idx=idx) for idx in range(self.config.num_hidden_layers)]
        )
        self.norm = NemotronHRMSNorm(self.config.hidden_size, eps=self.config.layer_norm_epsilon)
        self.codebook_projection = torch.nn.Linear(self.config.hidden_size, num_codes * num_output_tokens)
        self._init_weights()

    def make_cache(self, batch_size: int, device, dtype) -> HybridMambaAttentionDynamicCache:
        """Create the cache used by this block during streaming.

        Args:
            batch_size: Number of sequences stored in the cache.
            device: Device on which to allocate the cache.
            dtype: Data type used by the cached states.

        Returns:
            An empty cache configured for this block.
        """
        return HybridMambaAttentionDynamicCache(
            self.config,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Optional[HybridMambaAttentionDynamicCache] = None,
    ) -> torch.Tensor:
        """Run the causal layers and update the cache when one is provided.

        Args:
            hidden_states: Input features with shape ``(batch, frames, hidden_size)``.
            cache: Optional streaming cache. It is updated in place.

        Returns:
            Output features with the same shape as ``hidden_states``.
        """
        cached = cache.get_seq_length() if cache is not None else 0
        if cached > 0 and hidden_states.size(1) > 1 and self.config._attn_implementation == "flash_attention_2":
            return torch.cat(
                [self(hidden_states[:, frame : frame + 1], cache=cache) for frame in range(hidden_states.size(1))],
                dim=1,
            )

        attention_mask = self._offset_causal_mask(hidden_states, cache)
        for layer in self.layers:
            hidden_states = layer(hidden_states, cache_params=cache, attention_mask=attention_mask)
        return self.norm(hidden_states).to(self.norm.weight.dtype)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project only the code channels assigned to this predictor block.

        Args:
            hidden_states: Predictor features with shape ``(batch, frames, hidden_size)``.

        Returns:
            Logits with shape ``(batch, frames, num_codes, num_output_tokens)``.
        """
        logits = self.codebook_projection(hidden_states)
        return logits.reshape(hidden_states.shape[:2] + (self.num_codes, self.num_output_tokens))

    @staticmethod
    def _offset_causal_mask(
        hidden_states: torch.Tensor,
        cache: Optional[HybridMambaAttentionDynamicCache],
    ) -> Optional[torch.Tensor]:
        """Build a causal mask that accounts for frames already in the cache."""
        frames = hidden_states.size(1)
        cached = cache.get_seq_length() if cache is not None else 0
        if cached == 0 or frames == 1:
            return None

        device = hidden_states.device
        query_positions = torch.arange(cached, cached + frames, device=device).unsqueeze(1)
        blocked = torch.arange(cached + frames, device=device) > query_positions
        mask = torch.zeros(blocked.shape, dtype=hidden_states.dtype, device=device)
        return mask.masked_fill(blocked, torch.finfo(hidden_states.dtype).min)[None, None]

    def _init_weights(self) -> None:
        """Initialize linear layers using the decoder's initialization settings."""
        for module in self.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

        if self.config.rescale_prenorm_residual:
            for name, parameter in self.named_parameters():
                if name.endswith(("o_proj.weight", "down_proj.weight")):
                    with torch.no_grad():
                        parameter /= math.sqrt(self.config.num_hidden_layers)


class AcousticCodesPredictor(torch.nn.Module):
    """Predict all acoustic-code channels iteratively from backbone hidden states."""

    def __init__(
        self,
        backbone_config: NemotronHConfig,
        embed_codes,
        num_audio_codebooks: int,
        audio_eos_id: int,
        mask_token_id: int,
        codebook_size: int,
        prediction_schedule,
        n_layers: int = 1,
    ):
        """Build the sequence of predictor blocks described by ``prediction_schedule``.

        Args:
            backbone_config: Configuration of the Nemotron-H backbone.
            embed_codes: Callable that embeds selected acoustic-code channels.
            num_audio_codebooks: Total number of acoustic-code channels to predict.
            audio_eos_id: Token id used for the end of the audio sequence.
            mask_token_id: Token id used when an acoustic code is unavailable.
            codebook_size: Number of codec tokens in each codebook.
            prediction_schedule: Number of codebooks predicted by each block.
            n_layers: Number of attention and feed-forward layer pairs in each block.
        """
        super().__init__()
        prediction_schedule = tuple(int(num_codes) for num_codes in prediction_schedule)
        assert prediction_schedule, "acoustic_codes_predictor_schedule must not be empty"
        assert all(
            num_codes > 0 for num_codes in prediction_schedule
        ), "acoustic_codes_predictor_schedule values must be positive"
        assert sum(prediction_schedule) == num_audio_codebooks, (
            f"acoustic_codes_predictor_schedule predicts {sum(prediction_schedule)} codes, "
            f"expected {num_audio_codebooks}"
        )

        self.embed_codes = embed_codes
        self.num_audio_codebooks = num_audio_codebooks
        self.audio_eos_id = audio_eos_id
        self.mask_token_id = mask_token_id
        self.codebook_size = codebook_size
        self.num_output_tokens = codebook_size + 1
        self.prediction_schedule = prediction_schedule
        self.sampling_in_fp32 = False

        blocks = []
        first_code = 0
        for num_codes in prediction_schedule:
            blocks.append(
                AcousticCodesPredictorBlock(
                    backbone_config=backbone_config,
                    first_code=first_code,
                    num_codes=num_codes,
                    num_output_tokens=self.num_output_tokens,
                    n_layers=n_layers,
                )
            )
            first_code += num_codes
        self.blocks = torch.nn.ModuleList(blocks)

    def make_cache(self, batch_size: int, device, dtype) -> List[HybridMambaAttentionDynamicCache]:
        """Create one streaming cache for each predictor block.

        Args:
            batch_size: Number of sequences stored in each cache.
            device: Device on which to allocate the caches.
            dtype: Data type used by the cached states.

        Returns:
            A list containing one empty cache per predictor block.
        """
        return [block.make_cache(batch_size, device=device, dtype=dtype) for block in self.blocks]

    @staticmethod
    def cached_frames(cache: List[HybridMambaAttentionDynamicCache]) -> int:
        """Return the number of frames stored in the predictor caches.

        Args:
            cache: Predictor caches created by :meth:`make_cache`.

        Returns:
            Number of cached frames.
        """
        return cache[0].get_seq_length()

    def compute_loss(
        self,
        hidden_states: torch.Tensor,
        target_codes: torch.Tensor,
        lengths: torch.Tensor,
        loss_mask: Optional[torch.Tensor] = None,
        feature_masking=None,
        label_smoothing=0.0,
    ) -> torch.Tensor:
        """Compute loss over codec tokens and AUDIO_EOS on the backbone timeline.

        Args:
            hidden_states: Backbone features with shape ``(batch, frames, hidden_size)``.
            target_codes: Target codes with shape ``(batch, frames, num_audio_codebooks)``.
            lengths: Number of valid target frames in each sequence.
            loss_mask: Optional boolean mask selecting supervised frames.
            feature_masking: Optional masking module applied to previous-code embeddings.

        Returns:
            Mean cross-entropy loss over supervised codebook tokens.
        """
        assert target_codes.size(-1) == sum(self.prediction_schedule), (
            f"target has {target_codes.size(-1)} codes, but acoustic_codes_predictor_schedule "
            f"predicts {sum(self.prediction_schedule)}"
        )
        target_codes = target_codes.long()
        time_mask = get_mask_from_lengths(lengths, x=target_codes[:, :, 0])
        has_target = time_mask.unsqueeze(-1) & (
            ((target_codes >= 0) & (target_codes < self.codebook_size)) | (target_codes == self.audio_eos_id)
        )
        if loss_mask is None:
            supervised = has_target
        else:
            assert (
                loss_mask.shape == target_codes.shape[:2]
            ), f"loss mask has shape {tuple(loss_mask.shape)}, expected {tuple(target_codes.shape[:2])}"
            supervised = has_target & loss_mask.to(device=target_codes.device, dtype=torch.bool).unsqueeze(-1)

        compact_targets = torch.where(target_codes == self.audio_eos_id, self.codebook_size, target_codes)
        loss_sum = hidden_states.new_zeros((), dtype=torch.float32)
        num_predictions = torch.zeros((), dtype=torch.long, device=target_codes.device)
        previous_codes = None
        previous_codebook_indices = None

        for block in self.blocks:
            if previous_codes is not None:
                embedded_codes = self._embed(previous_codes, previous_codebook_indices)
                if feature_masking is not None:
                    embedded_codes = feature_masking(inputs=embedded_codes, input_len=lengths)
                hidden_states = hidden_states + embedded_codes
            hidden_states = block(hidden_states)
            logits = block.compute_logits(hidden_states)

            first_code = block.codebook_indices[0]
            last_code = block.codebook_indices[-1] + 1
            block_is_supervised = supervised[:, :, first_code:last_code]
            block_has_target = has_target[:, :, first_code:last_code]
            block_targets = compact_targets[:, :, first_code:last_code]
            step_targets = torch.where(
                block_is_supervised,
                block_targets,
                torch.full_like(block_targets, _IGNORE_INDEX),
            )
            loss_sum = loss_sum + torch.nn.functional.cross_entropy(
                logits.reshape(-1, self.num_output_tokens).float(),
                step_targets.reshape(-1),
                ignore_index=_IGNORE_INDEX,
                reduction='sum',
                label_smoothing=label_smoothing,
            )
            num_predictions = num_predictions + block_is_supervised.sum()
            previous_codes = torch.where(
                block_has_target,
                target_codes[:, :, first_code:last_code],
                torch.full_like(block_targets, self.mask_token_id),
            )
            previous_codebook_indices = block.codebook_indices

        return loss_sum / num_predictions.clamp(min=1)

    @staticmethod
    def _transform_po_logits(
        logits: torch.Tensor,
        temperature: Optional[float] = None,
        topk: Optional[int] = None,
        sanitize_logits: bool = True,
    ) -> torch.Tensor:
        """Transform compact predictor logits in FP32 to match rollout sampling support."""
        logits = logits.float()
        if sanitize_logits:
            logits = torch.nan_to_num(logits, nan=0.0, posinf=100.0, neginf=-100.0)
            logits = logits.clamp(min=-100.0, max=100.0)
        if topk is not None and 0 < topk < logits.size(-1):
            cutoff = logits.topk(topk, dim=-1).values[..., -1:]
            logits = logits.masked_fill(logits < cutoff, float('-inf'))
        if temperature is not None:
            logits = logits / temperature
        return logits

    def compute_po_components(
        self,
        hidden_states: torch.Tensor,
        target_codes: torch.Tensor,
        lengths: torch.Tensor,
        advantages: torch.Tensor,
        group_validities: torch.Tensor,
        loss_mask: Optional[torch.Tensor] = None,
        reference_predictor: Optional["AcousticCodesPredictor"] = None,
        reference_hidden_states: Optional[torch.Tensor] = None,
        sampling_temperature: Optional[float] = None,
        sampling_topk: Optional[int] = None,
        loss_type: str = "grpo",
        max_decoder_steps: int = 220,
        sanitize_logits: bool = True,
        kl_on_invalid_groups: bool = False,
        token_norm_denom: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute block-by-block GRPO/DR-GRPO loss, exact forward KL, and entropy.

        Iterates over ``self.blocks`` (and ``reference_predictor.blocks`` in lockstep
        when provided) so only one block's compact ``(B, T, num_codes, codebook_size + 1)``
        logits are materialized at a time, avoiding the memory cost of holding all 16
        codebooks' logits simultaneously.
        """
        assert target_codes.size(-1) == sum(self.prediction_schedule), (
            f"target has {target_codes.size(-1)} codes, but acoustic_codes_predictor_schedule "
            f"predicts {sum(self.prediction_schedule)}"
        )
        use_reference = reference_predictor is not None and reference_hidden_states is not None
        if use_reference and len(reference_predictor.blocks) != len(self.blocks):
            raise ValueError(
                f"Reference predictor has {len(reference_predictor.blocks)} blocks, expected {len(self.blocks)}"
            )

        target_codes = target_codes.long()
        time_mask = get_mask_from_lengths(lengths, x=target_codes[:, :, 0])
        has_target = time_mask.unsqueeze(-1) & (
            ((target_codes >= 0) & (target_codes < self.codebook_size)) | (target_codes == self.audio_eos_id)
        )
        if loss_mask is None:
            supervised = has_target
        else:
            assert (
                loss_mask.shape == target_codes.shape[:2]
            ), f"loss mask has shape {tuple(loss_mask.shape)}, expected {tuple(target_codes.shape[:2])}"
            supervised = has_target & loss_mask.to(device=target_codes.device, dtype=torch.bool).unsqueeze(-1)

        compact_targets = torch.where(target_codes == self.audio_eos_id, self.codebook_size, target_codes)
        adv = advantages.float()
        group_mask = group_validities.float()
        total_po_loss = hidden_states.new_zeros((), dtype=torch.float32)
        total_kl = hidden_states.new_zeros((), dtype=torch.float32)
        total_entropy = hidden_states.new_zeros((), dtype=torch.float32)
        previous_codes = None
        previous_codebook_indices = None
        ref_hidden_states = reference_hidden_states

        for block_idx, block in enumerate(self.blocks):
            if previous_codes is not None:
                hidden_states = hidden_states + self._embed(previous_codes, previous_codebook_indices)
                if use_reference:
                    with torch.no_grad():
                        ref_hidden_states = ref_hidden_states + reference_predictor._embed(
                            previous_codes, previous_codebook_indices
                        )
            hidden_states = block(hidden_states)
            logits = block.compute_logits(hidden_states)

            ref_logits = None
            if use_reference:
                with torch.no_grad():
                    ref_block = reference_predictor.blocks[block_idx]
                    ref_hidden_states = ref_block(ref_hidden_states)
                    ref_logits = ref_block.compute_logits(ref_hidden_states)

            first_code = block.codebook_indices[0]
            last_code = block.codebook_indices[-1] + 1
            block_is_supervised = supervised[:, :, first_code:last_code]
            block_has_target = has_target[:, :, first_code:last_code]
            block_targets = compact_targets[:, :, first_code:last_code]
            safe_targets = torch.where(block_is_supervised, block_targets, torch.zeros_like(block_targets))

            with torch.amp.autocast('cuda', enabled=False):
                stream_logits = self._transform_po_logits(
                    logits,
                    temperature=sampling_temperature,
                    topk=sampling_topk,
                    sanitize_logits=sanitize_logits,
                )
                log_probs = stream_logits.log_softmax(dim=-1)
                probs = log_probs.exp()
                per_token_logps = log_probs.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
                per_token_po_loss = -(torch.exp(per_token_logps - per_token_logps.detach()) * adv[:, None, None])
                per_token_po_loss = per_token_po_loss * group_mask[:, None, None]

                safe_log_probs = torch.where(probs > 0, log_probs, torch.zeros_like(log_probs))
                per_token_entropy = -(probs * safe_log_probs).sum(dim=-1)

                if ref_logits is not None:
                    with torch.no_grad():
                        ref_stream_logits = self._transform_po_logits(
                            ref_logits,
                            temperature=sampling_temperature,
                            topk=sampling_topk,
                            sanitize_logits=sanitize_logits,
                        )
                        ref_log_probs = ref_stream_logits.log_softmax(dim=-1)
                    log_ratio = torch.nan_to_num(log_probs - ref_log_probs, nan=0.0, posinf=0.0, neginf=0.0)
                    per_token_kl = (probs * log_ratio).sum(dim=-1).clamp_min(0.0)
                    if not kl_on_invalid_groups:
                        per_token_kl = per_token_kl * group_mask[:, None, None]
                else:
                    per_token_kl = None

                for local_code_idx in range(block.num_codes):
                    stream_mask = block_is_supervised[:, :, local_code_idx].float()
                    denom = stream_mask.sum(dim=1).clamp_min(1e-8)
                    if loss_type == "grpo":
                        stream_po_loss = ((per_token_po_loss[:, :, local_code_idx] * stream_mask).sum(dim=1) / denom).mean()
                    elif loss_type == "token_grpo":
                        tok_denom = (
                            stream_mask.new_tensor(max(token_norm_denom * stream_mask.size(0), 1.0))
                            if token_norm_denom is not None
                            else stream_mask.sum().clamp_min(1.0)
                        )
                        stream_po_loss = (per_token_po_loss[:, :, local_code_idx] * stream_mask).sum() / tok_denom
                    elif loss_type == "dr_grpo":
                        total_tokens = per_token_po_loss.size(0) * max_decoder_steps
                        stream_po_loss = (per_token_po_loss[:, :, local_code_idx] * stream_mask).sum() / max(
                            total_tokens, 1
                        )
                    else:
                        raise ValueError(f"Unknown loss function: {loss_type}")

                    stream_entropy = ((per_token_entropy[:, :, local_code_idx] * stream_mask).sum(dim=1) / denom).mean()
                    if per_token_kl is not None:
                        if loss_type == "token_grpo":
                            tok_denom = (
                                stream_mask.new_tensor(max(token_norm_denom * stream_mask.size(0), 1.0))
                                if token_norm_denom is not None
                                else stream_mask.sum().clamp_min(1.0)
                            )
                            stream_kl = (per_token_kl[:, :, local_code_idx] * stream_mask).sum() / tok_denom
                        else:
                            stream_kl = ((per_token_kl[:, :, local_code_idx] * stream_mask).sum(dim=1) / denom).mean()
                    else:
                        stream_kl = hidden_states.new_zeros((), dtype=torch.float32)

                    total_po_loss = total_po_loss + stream_po_loss
                    total_kl = total_kl + stream_kl
                    total_entropy = total_entropy + stream_entropy

            previous_codes = torch.where(
                block_has_target,
                target_codes[:, :, first_code:last_code],
                torch.full_like(block_targets, self.mask_token_id),
            )
            previous_codebook_indices = block.codebook_indices

        num_streams = max(self.num_audio_codebooks, 1)
        return total_po_loss / num_streams, total_kl / num_streams, total_entropy / num_streams

    @torch.no_grad()
    def advance_with_codes(
        self,
        hidden_states: torch.Tensor,
        target_codes: torch.Tensor,
        cache: List[HybridMambaAttentionDynamicCache],
        use_cfg: bool = False,
    ) -> None:
        """Populate every predictor block's cache using ground-truth codes (e.g., GT-prefix replay)."""
        target_codes = target_codes.long()
        has_target = ((target_codes >= 0) & (target_codes < self.codebook_size)) | (target_codes == self.audio_eos_id)
        previous_codes = None
        previous_codebook_indices = None
        for block, block_cache in zip(self.blocks, cache):
            if previous_codes is not None:
                embedded = self._embed(previous_codes, previous_codebook_indices)
                if use_cfg:
                    embedded = embedded.repeat(2, 1, 1)
                hidden_states = hidden_states + embedded
            hidden_states = block(hidden_states, cache=block_cache)
            first_code = block.codebook_indices[0]
            last_code = block.codebook_indices[-1] + 1
            block_codes = target_codes[:, :, first_code:last_code]
            block_has_target = has_target[:, :, first_code:last_code]
            previous_codes = torch.where(
                block_has_target,
                block_codes,
                torch.full_like(block_codes, self.mask_token_id),
            )
            previous_codebook_indices = block.codebook_indices

    @torch.no_grad()
    def advance(
        self,
        hidden_states: torch.Tensor,
        cache: List[HybridMambaAttentionDynamicCache],
    ) -> None:
        """Populate every predictor block's cache for positions without audio targets.

        Args:
            hidden_states: Backbone features with shape ``(batch, frames, hidden_size)``.
            cache: Predictor caches to update in place.
        """
        previous_codes = None
        previous_codebook_indices = None
        for block, block_cache in zip(self.blocks, cache):
            if previous_codes is not None:
                hidden_states = hidden_states + self._embed(previous_codes, previous_codebook_indices)
            hidden_states = block(hidden_states, cache=block_cache)
            previous_codes = torch.full(
                (hidden_states.size(0), hidden_states.size(1), block.num_codes),
                self.mask_token_id,
                dtype=torch.long,
                device=hidden_states.device,
            )
            previous_codebook_indices = block.codebook_indices

    @torch.no_grad()
    def predict_codes(
        self,
        hidden_states: torch.Tensor,
        cache: Optional[List[HybridMambaAttentionDynamicCache]] = None,
        temperature: float = 1.0,
        topk: int = 80,
        use_cfg: bool = False,
        cfg_scale: float = 1.0,
        sanitize_logits: bool = False,
        predict: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sample every acoustic-code channel without using backbone code predictions.

        Args:
            hidden_states: Backbone features with shape ``(batch, frames, hidden_size)``. With CFG enabled,
                the conditional and unconditional batches are concatenated in that order.
            cache: Optional list of streaming caches, one per predictor block.
            temperature: Sampling temperature. Values at or below zero use greedy decoding.
            topk: Number of highest-scoring tokens considered during sampling.
            use_cfg: Whether ``hidden_states`` contains conditional and unconditional batches for CFG.
            cfg_scale: Classifier-free guidance scale.
            sanitize_logits: Whether to replace non-finite logits and clamp their range before sampling.
            predict: Optional boolean mask selecting batch rows for which codes should be generated.

        Returns:
            Sampled codes with shape ``(batch, frames, num_audio_codebooks)``.
        """
        num_streams = hidden_states.size(0) // 2 if use_cfg else hidden_states.size(0)
        assert not use_cfg or hidden_states.size(0) == 2 * num_streams
        if predict is None:
            predict = torch.ones(num_streams, dtype=torch.bool, device=hidden_states.device)
        assert predict.shape == (
            num_streams,
        ), f"expected predict mask with shape {(num_streams,)}, got {tuple(predict.shape)}"

        codes = torch.full(
            (num_streams, hidden_states.size(1), self.num_audio_codebooks),
            self.mask_token_id,
            dtype=torch.long,
            device=hidden_states.device,
        )
        predicted_rows = predict.view(-1, 1, 1)
        previous_codes = None
        previous_codebook_indices = None
        for step, block in enumerate(self.blocks):
            if previous_codes is not None:
                embedded = self._embed(previous_codes, previous_codebook_indices)
                if use_cfg:
                    embedded = embedded.repeat(2, 1, 1)
                hidden_states = hidden_states + embedded
            hidden_states = block(hidden_states, cache=None if cache is None else cache[step])
            logits = block.compute_logits(hidden_states)
            if use_cfg:
                logits = cfg_scale * logits[:num_streams] + (1.0 - cfg_scale) * logits[num_streams:]
            if sanitize_logits:
                logits = torch.nan_to_num(logits, nan=0.0, posinf=100.0, neginf=-100.0)
                logits = logits.clamp(min=-100.0, max=100.0)

            sampled = self._sample_codes(logits, temperature=temperature, topk=topk)
            sampled = torch.where(sampled == self.codebook_size, self.audio_eos_id, sampled)
            previous_codes = torch.where(
                predicted_rows,
                sampled,
                torch.full_like(sampled, self.mask_token_id),
            )
            first_code = block.codebook_indices[0]
            last_code = block.codebook_indices[-1] + 1
            codes[:, :, first_code:last_code] = previous_codes
            previous_codebook_indices = block.codebook_indices

        return codes

    def _embed(self, codes: torch.Tensor, codebook_indices) -> torch.Tensor:
        """Embed selected codebooks and return features on the backbone timeline."""
        return self.embed_codes(codes.transpose(1, 2), codebook_indices=codebook_indices)

    def _sample_codes(self, logits: torch.Tensor, temperature: float, topk: int) -> torch.Tensor:
        """Sample from the top-k logits, or use argmax when temperature is zero."""
        if self.sampling_in_fp32:
            logits = logits.float()
        if topk is not None and 0 < topk < self.num_output_tokens:
            cutoff = logits.topk(topk, dim=-1).values[..., -1:]
            logits = logits.masked_fill(logits < cutoff, float('-inf'))
        if temperature <= 0.0:
            return logits.argmax(dim=-1)
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs.reshape(-1, self.num_output_tokens), num_samples=1).reshape(probs.shape[:-1])
