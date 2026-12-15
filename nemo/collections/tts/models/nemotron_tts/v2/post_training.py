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

import copy
from typing import Dict, Optional

import torch
from lightning.pytorch import Trainer
from omegaconf import DictConfig, open_dict

from nemo.collections.tts.models.easy_magpietts_preference_optimization import OnlinePreferenceOptimizationMixin
from nemo.collections.tts.models.nemotron_tts.v2.model import NemotronTTSModel


class NemotronTTSModelOnlinePO(OnlinePreferenceOptimizationMixin, NemotronTTSModel):
    """Online GRPO / DR-GRPO for Nemotron-TTS v2.

    Reuses :class:`OnlinePreferenceOptimizationMixin` for reward ASR routing,
    speaker similarity, UTMOSv2, group advantage normalization, chunked
    teacher-forcing, and optional GT-prefix multi-turn GRPO while scoring
    acoustic-code policies block-by-block through :class:`AcousticCodesPredictor`
    in its compact ``codebook_size + 1`` output space.
    """

    def __init__(self, cfg: DictConfig, trainer: Optional[Trainer] = None):
        if cfg.get('inference_temperature', 0.7) <= 0.0:
            raise ValueError('NemotronTTS v2 online PO requires a positive inference_temperature.')
        if cfg.get('feature_masking') is not None:
            raise ValueError('NemotronTTS v2 online PO requires feature_masking=null.')

        model_cfg = copy.deepcopy(cfg)
        with open_dict(model_cfg):
            # Prevent NemotronTTSModel.__init__ from eagerly loading Whisper / duplicate
            # speaker-verification models; OnlinePreferenceOptimizationMixin owns reward ASR
            # and sets run_val_inference = True.
            model_cfg.run_val_inference = False
            model_cfg.label_smoothing = 0.0
            model_cfg.train_shuffle_context_embedding_prob = 0.0
            model_cfg.drop_eos_from_audio_input_sample_prob = 0.0

        super().__init__(model_cfg, trainer)

        if self.mode_name_to_mode[self.default_inference_mode].text_input_mode != 'streaming':
            raise ValueError('NemotronTTS v2 online PO requires a streaming default inference mode.')

        self.acoustic_codes_predictor.sampling_in_fp32 = True
        self._capture_policy_rollout = False
        self._policy_rollout = None

        for name in ('final_proj', 'audio_out_projection', 'lm_text_head'):
            module = getattr(self, name, None)
            if module is not None:
                module.requires_grad_(False)

    def _create_reference_model(self, cfg: DictConfig) -> NemotronTTSModel:
        ref_cfg = copy.deepcopy(cfg)
        with open_dict(ref_cfg):
            ref_cfg.feature_masking = None
            ref_cfg.label_smoothing = 0.0
            ref_cfg.train_shuffle_context_embedding_prob = 0.0
            ref_cfg.drop_eos_from_audio_input_sample_prob = 0.0
        return NemotronTTSModel(cfg=ref_cfg)

    def _audio_sampling_vocab_size(self) -> int:
        return self.acoustic_codes_predictor.num_output_tokens

    def _streaming_init_extra_kwargs(self, use_local_transformer_for_inference: bool) -> Dict:
        del use_local_transformer_for_inference
        return {}

    def save_to(self, save_path: str):
        """Export an ordinary v2 inference archive while preserving the live training config."""
        training_cfg = self._cfg
        self._cfg = copy.deepcopy(training_cfg)
        with open_dict(self._cfg):
            self._cfg.target = f'{NemotronTTSModel.__module__}.{NemotronTTSModel.__name__}'
            self._cfg.run_val_inference = False
            self._cfg.use_utmos = False
        try:
            return super().save_to(save_path)
        finally:
            self._cfg = training_cfg

    def sample_codes_from_logits_phoneme(self, all_code_logits_t, temperature=0.7, topk=80):
        return super().sample_codes_from_logits_phoneme(
            all_code_logits_t.float(),
            temperature=temperature,
            topk=topk,
        )

    def setup_optimizer_param_groups(self):
        """Exclude frozen eval/reference models and unused heads from the policy optimizer."""
        modules_to_exclude = {
            '_speaker_verification_model',
            '_codec_model',
            '_eval_asr_model',
            '_eval_speaker_verification_model',
            '_reference_model',
            'whisper_model',
            'whisper_processor',
            '_utmos_calculator',
            'final_proj',
            'audio_out_projection',
            'lm_text_head',
        }
        phoneme_pg = self.phoneme_po_loss_weight > 0.0
        phoneme_ce = float(self.cfg.get('gt_phoneme_input_prob', 0.0)) > 0.0 and self.aux_phoneme_loss_weight > 0.0
        if not phoneme_pg and not phoneme_ce:
            modules_to_exclude.add('phoneme_final_proj')

        excluded_param_ids = set()
        for name, module in self.named_children():
            if name in modules_to_exclude and hasattr(module, "parameters"):
                for param in module.parameters():
                    excluded_param_ids.add(id(param))

        trainable_params = [p for p in self.parameters() if p.requires_grad and id(p) not in excluded_param_ids]
        self._optimizer_param_groups = [{"params": trainable_params}]

    def generate_and_reward(self, *args, **kwargs):
        # Single-turn rollouts capture exact raw stacked actions (including terminal EOS)
        # prior to streaming_finalize's EOS cropping and codec-decode padding. Multi-turn
        # GT-prefix GRPO builds its full prefix+target replay via _build_multiturn_po_replay.
        self._capture_policy_rollout = not self.multiturn_grpo_enabled
        self._policy_rollout = None
        try:
            return super().generate_and_reward(*args, **kwargs)
        finally:
            self._capture_policy_rollout = False
            self._policy_rollout = None

    def streaming_finalize(self, state, **kwargs):
        """Retain complete sampled acoustic actions before waveform EOS cropping."""
        if self._capture_policy_rollout:
            if not state.all_predictions:
                raise RuntimeError('A v2 GRPO rollout produced no acoustic-code actions.')
            codes = torch.cat(state.all_predictions, dim=-1)  # (B, C, T_total_frames)
            lengths = state.audio_steps.long().clone()  # (B,) in stacked steps
            max_steps = max(int(lengths.max().item()), 1)
            stacked = codes.new_full(
                (codes.size(0), self.num_audio_codebooks * self.frame_stacking_factor, max_steps),
                self.mask_token_id,
            )
            for item, length in enumerate(lengths.tolist()):
                if length <= 0:
                    continue
                start = max(int(state.audio_prediction_start_idx[item].item()), 0)
                frames = codes[item, :, start : start + length * self.frame_stacking_factor]
                actual_steps = frames.size(-1) // self.frame_stacking_factor
                if actual_steps <= 0:
                    lengths[item] = 0
                    continue
                frames = frames[:, : actual_steps * self.frame_stacking_factor]
                stacked[item, :, :actual_steps] = (
                    frames.reshape(self.num_audio_codebooks, actual_steps, self.frame_stacking_factor)
                    .permute(0, 2, 1)
                    .reshape(-1, actual_steps)
                )
                lengths[item] = actual_steps
            self._policy_rollout = {
                '_po_audio_codes_stacked': stacked,
                '_po_audio_codes_lens': lengths,
            }
        return super().streaming_finalize(state, **kwargs)

    def _prepare_rollout_batch(self, output, batch: Dict, phoneme_input_type: str) -> None:
        del output, phoneme_input_type
        if self.multiturn_grpo_enabled:
            return
        if self._policy_rollout is None:
            raise RuntimeError('The v2 rollout is missing its captured policy actions.')
        batch.update(self._policy_rollout)

    def _run_easy_process_batch(
        self,
        model: NemotronTTSModel,
        batch: Dict,
        audio_codes: torch.Tensor,
        audio_codes_lens: torch.Tensor,
        mode: str,
    ):
        del mode
        if 'context_audio_codes' in batch:
            context_audio_codes = batch['context_audio_codes']
            context_audio_codes_lens = batch['context_audio_codes_lens']
        else:
            context_audio_codes, context_audio_codes_lens = model._codec_helper.audio_to_codes(
                batch['context_audio'], batch['context_audio_lens']
            )

        use_stacked = '_po_audio_codes_stacked' in batch and '_po_audio_codes_lens' in batch
        if use_stacked:
            po_lens = batch['_po_audio_codes_lens']
            max_len = max(int(po_lens.max().item()), 1)
            po_codes = batch['_po_audio_codes_stacked'][..., :max_len]
        else:
            po_codes = audio_codes
            po_lens = audio_codes_lens

        # Temporarily switch to eval() so self.training-gated stochastic paths in v2
        # (context shuffling, EOS-input dropping, feature masking) stay disabled during
        # teacher-forced policy scoring while gradients remain enabled.
        was_training = model.training
        model.eval()
        try:
            return model.process_batch(
                text=batch['text'].clone(),
                text_lens=batch['text_lens'],
                context_text_tokens=batch['context_text_tokens'],
                context_text_tokens_lens=batch['context_text_tokens_lens'],
                audio_codes=po_codes,
                audio_codes_lens=po_lens,
                context_audio_codes=context_audio_codes,
                context_audio_codes_lens=context_audio_codes_lens,
                phoneme_tokens=batch.get('phoneme_tokens'),
                phoneme_tokens_lens=batch.get('phoneme_tokens_lens'),
                phoneme_turn_dropout=batch.get('phoneme_turn_dropout'),
                mode='val',
                training_mode=model.mode_name_to_mode[model.default_inference_mode],
                task=batch.get('task'),
                agent_mask=batch.get('agent_mask'),
                user_audio_embedded=batch.get('user_audio_embedded'),
                return_po_state=True,
                audio_codes_are_stacked=use_stacked,
                audio_action_mask=batch.get('audio_action_mask'),
            )
        finally:
            model.train(was_training)

    def _compute_po_losses_from_outputs(
        self,
        policy_output,
        reference_output,
        advantages: torch.Tensor,
        group_validities: torch.Tensor,
        rollout_phoneme_input_type: str,
        audio_action_mask: Optional[torch.Tensor] = None,
        audio_token_norm_denom: Optional[float] = None,
        phoneme_token_norm_denom: Optional[float] = None,
    ):
        """Compute block-by-block v2 acoustic predictor GRPO + exact KL and optional phoneme GRPO."""
        del audio_action_mask  # Already aligned into policy_output.predictor_loss_mask by process_batch.
        grpo_beta = float(getattr(self, '_current_grpo_beta', self.cfg.get('grpo_beta', 0.0)))
        use_reference = (not self.reference_free) and (reference_output is not None) and (grpo_beta > 0.0)

        audio_po_loss, audio_kl, audio_entropy = self.acoustic_codes_predictor.compute_po_components(
            hidden_states=policy_output.transformer_hidden_states,
            target_codes=policy_output.predictor_targets,
            lengths=policy_output.combined_channel_lens,
            advantages=advantages,
            group_validities=group_validities,
            loss_mask=policy_output.predictor_loss_mask,
            reference_predictor=self._reference_model.acoustic_codes_predictor if use_reference else None,
            reference_hidden_states=reference_output.transformer_hidden_states if use_reference else None,
            sampling_temperature=self.audio_sampling_temperature,
            sampling_topk=self.audio_sampling_topk,
            loss_type=self.loss_type,
            max_decoder_steps=self.max_decoder_steps,
            sanitize_logits=True,
            kl_on_invalid_groups=bool(getattr(self, 'kl_on_invalid_groups', False)),
            token_norm_denom=audio_token_norm_denom,
        )

        zero = audio_po_loss.new_zeros((), dtype=torch.float32)
        phoneme_po_loss = zero
        phoneme_kl = zero
        phoneme_entropy = zero
        if rollout_phoneme_input_type == 'pred' and self.phoneme_po_loss_weight > 0.0:
            if (
                policy_output.phoneme_logits is None
                or policy_output.phoneme_tokens_target is None
                or policy_output.phoneme_tokens_lens_target is None
            ):
                raise RuntimeError("Predicted-phoneme PO requires phoneme logits, targets, and target lengths.")
            reference_phoneme_logits = reference_output.phoneme_logits if reference_output is not None else None
            phoneme_po_loss, phoneme_kl, phoneme_entropy = self._compute_action_po_components(
                logits=policy_output.phoneme_logits,
                reference_logits=reference_phoneme_logits,
                targets=policy_output.phoneme_tokens_target,
                target_lens=policy_output.phoneme_tokens_lens_target,
                vocab_size=self.phoneme_vocab_size,
                advantages=advantages,
                group_validities=group_validities,
                sampling_temperature=self.phoneme_sampling_temperature,
                token_norm_denom=phoneme_token_norm_denom,
            )

        phoneme_aux_loss = policy_output.phoneme_loss if rollout_phoneme_input_type == 'gt' else zero
        if phoneme_aux_loss is None:
            phoneme_aux_loss = zero

        po_loss = audio_po_loss + self.phoneme_po_loss_weight * phoneme_po_loss
        kl_loss = audio_kl + self.phoneme_po_loss_weight * phoneme_kl
        entropy = audio_entropy + self.phoneme_po_loss_weight * phoneme_entropy
        total_loss = po_loss + grpo_beta * kl_loss + self.aux_phoneme_loss_weight * phoneme_aux_loss
        if self.entropy_coeff > 0:
            total_loss = total_loss - self.entropy_coeff * entropy

        return {
            'loss': total_loss,
            'po_loss': po_loss,
            'audio_po_loss': audio_po_loss,
            'phoneme_po_loss': phoneme_po_loss,
            'phoneme_aux_loss': phoneme_aux_loss,
            'kl_loss': kl_loss,
            'audio_kl_loss': audio_kl,
            'phoneme_kl_loss': phoneme_kl,
            'entropy': entropy,
            'audio_entropy': audio_entropy,
            'phoneme_entropy': phoneme_entropy,
            'used_gt_phoneme_input': float(rollout_phoneme_input_type == 'gt'),
        }
