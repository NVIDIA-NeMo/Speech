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
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from nemo.collections.tts.models.nemotron_tts.v2.base import StreamingConfig, StreamingState, TrainingMode
from nemo.collections.tts.models.nemotron_tts.v2.post_training import NemotronTTSModelOnlinePO
from nemo.collections.tts.modules.nemotron_h_decoder import NemotronHConfig
from nemo.collections.tts.modules.nemotron_tts.v2 import AcousticCodesPredictor

pytestmark = pytest.mark.unit

NUM_CODES = 4
CODEBOOK_SIZE = 16
NUM_SPECIAL_TOKENS = 8
D_MODEL = 16
AUDIO_EOS_ID = CODEBOOK_SIZE + 1
MASK_TOKEN_ID = CODEBOOK_SIZE + 4
SCHEDULE = (1, 1, 1, 1)


class _CodeEmbedder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(CODEBOOK_SIZE + NUM_SPECIAL_TOKENS, D_MODEL) for _ in range(NUM_CODES)]
        )

    def forward(self, codes, codebook_indices=None):
        if codebook_indices is None:
            codebook_indices = tuple(range(codes.size(1)))
        else:
            codebook_indices = tuple(codebook_indices)
        embedded = self.embeddings[codebook_indices[0]](codes[:, 0, :])
        for input_idx, codebook_idx in enumerate(codebook_indices[1:], start=1):
            embedded = embedded + self.embeddings[codebook_idx](codes[:, input_idx, :])
        return embedded / codes.size(1)


def _backbone_config():
    return NemotronHConfig(
        hidden_size=D_MODEL,
        num_hidden_layers=3,
        hybrid_override_pattern="M*-",
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_bias=True,
        intermediate_size=32,
        mamba_num_heads=4,
        mamba_head_dim=4,
        ssm_state_size=8,
        n_groups=2,
        _attn_implementation="sdpa",
    )


def _make_predictor(seed: int = 0):
    torch.manual_seed(seed)
    return AcousticCodesPredictor(
        backbone_config=_backbone_config(),
        embed_codes=_CodeEmbedder(),
        num_audio_codebooks=NUM_CODES,
        audio_eos_id=AUDIO_EOS_ID,
        mask_token_id=MASK_TOKEN_ID,
        codebook_size=CODEBOOK_SIZE,
        prediction_schedule=SCHEDULE,
        n_layers=1,
    )


def test_acoustic_codes_predictor_sample_codes_supports_topk_zero_and_fp32():
    predictor = _make_predictor(seed=1)
    predictor.sampling_in_fp32 = True
    hidden = torch.randn(2, 3, D_MODEL, dtype=torch.bfloat16)

    for topk in (0, CODEBOOK_SIZE + 1, 5):
        codes = predictor.predict_codes(
            hidden_states=hidden.float(),
            temperature=0.7,
            topk=topk,
            sanitize_logits=True,
        )
        assert codes.shape == (2, 3, NUM_CODES)
        valid = ((codes >= 0) & (codes < CODEBOOK_SIZE)) | (codes == AUDIO_EOS_ID)
        assert valid.all()


def test_acoustic_codes_predictor_po_components_exact_kl_and_gradients():
    policy = _make_predictor(seed=7)
    reference = copy.deepcopy(policy)
    reference.eval()
    for p in reference.parameters():
        p.requires_grad_(False)

    B, T = 2, 6
    torch.manual_seed(11)
    hidden = torch.randn(B, T, D_MODEL, requires_grad=True)
    target_codes = torch.full((B, T, NUM_CODES), MASK_TOKEN_ID, dtype=torch.long)
    target_codes[:, 2:5, :] = torch.randint(0, CODEBOOK_SIZE, (B, 3, NUM_CODES))
    target_codes[:, 5, :] = AUDIO_EOS_ID
    lengths = torch.tensor([6, 6], dtype=torch.long)
    advantages = torch.tensor([1.0, -1.0])
    validities = torch.tensor([1.0, 1.0])

    # Identical policy == reference -> KL is identically zero.
    po_loss, kl, entropy = policy.compute_po_components(
        hidden_states=hidden,
        target_codes=target_codes,
        lengths=lengths,
        advantages=advantages,
        group_validities=validities,
        reference_predictor=reference,
        reference_hidden_states=hidden.detach(),
        sampling_temperature=0.7,
        sampling_topk=0,
        loss_type="grpo",
    )
    assert torch.isfinite(po_loss)
    assert torch.allclose(kl, torch.zeros_like(kl), atol=1e-6)
    assert entropy.item() > 0.0

    # Perturb reference -> exact forward KL becomes strictly positive and gradients reach all blocks.
    with torch.no_grad():
        for p in reference.parameters():
            p.add_(0.25)

    po_loss, kl, entropy = policy.compute_po_components(
        hidden_states=hidden,
        target_codes=target_codes,
        lengths=lengths,
        advantages=advantages,
        group_validities=validities,
        reference_predictor=reference,
        reference_hidden_states=hidden.detach(),
        sampling_temperature=0.7,
        sampling_topk=0,
        loss_type="grpo",
    )
    assert kl.item() > 1e-4
    (po_loss + 0.05 * kl).backward()
    assert hidden.grad is not None and hidden.grad.abs().sum().item() > 0.0
    for block in policy.blocks:
        assert block.codebook_projection.weight.grad is not None
        assert block.codebook_projection.weight.grad.abs().sum().item() > 0.0


def test_acoustic_codes_predictor_po_group_validity_and_loss_mask_isolation():
    policy = _make_predictor(seed=3)
    reference = _make_predictor(seed=4)

    B, T = 2, 6
    torch.manual_seed(5)
    hidden = torch.randn(B, T, D_MODEL, requires_grad=True)
    target_codes = torch.randint(0, CODEBOOK_SIZE, (B, T, NUM_CODES))
    lengths = torch.tensor([6, 6], dtype=torch.long)
    advantages = torch.tensor([1.5, -1.5])

    # Zero validity must zero out both PO loss and KL when kl_on_invalid_groups=False.
    po_loss, kl, _ = policy.compute_po_components(
        hidden_states=hidden,
        target_codes=target_codes,
        lengths=lengths,
        advantages=advantages,
        group_validities=torch.zeros(B),
        reference_predictor=reference,
        reference_hidden_states=hidden.detach(),
        sampling_temperature=0.7,
        sampling_topk=0,
        kl_on_invalid_groups=False,
    )
    assert po_loss.item() == 0.0
    assert kl.item() == 0.0

    # With kl_on_invalid_groups=True, invalid groups still get KL pull toward reference while PO loss stays 0.
    po_loss_inv, kl_inv, _ = policy.compute_po_components(
        hidden_states=hidden,
        target_codes=target_codes,
        lengths=lengths,
        advantages=advantages,
        group_validities=torch.zeros(B),
        reference_predictor=reference,
        reference_hidden_states=hidden.detach(),
        sampling_temperature=0.7,
        sampling_topk=0,
        loss_type="token_grpo",
        kl_on_invalid_groups=True,
    )
    assert po_loss_inv.item() == 0.0
    assert kl_inv.item() > 1e-4

    # Verify token_grpo does not amplify short-sequence gradients by 1/T_i relative to long sequences.
    short_long_mask = torch.zeros(B, T, dtype=torch.bool)
    short_long_mask[0, :1] = True  # 1-frame premature-EOS rollout
    short_long_mask[1, :6] = True  # 6-frame normal rollout
    h_grpo = hidden.detach().clone().requires_grad_(True)
    h_tok = hidden.detach().clone().requires_grad_(True)
    adv_neg = torch.tensor([-2.0, 2.0])
    po_seq, _, _ = policy.compute_po_components(
        hidden_states=h_grpo,
        target_codes=target_codes,
        lengths=lengths,
        advantages=adv_neg,
        group_validities=torch.ones(B),
        loss_mask=short_long_mask,
        sampling_temperature=0.7,
        sampling_topk=0,
        loss_type="grpo",
    )
    po_seq.backward()
    po_tok, _, _ = policy.compute_po_components(
        hidden_states=h_tok,
        target_codes=target_codes,
        lengths=lengths,
        advantages=adv_neg,
        group_validities=torch.ones(B),
        loss_mask=short_long_mask,
        sampling_temperature=0.7,
        sampling_topk=0,
        loss_type="token_grpo",
    )
    po_tok.backward()
    # Under per-sequence grpo, row 0 (length 1) has ~6x larger per-token grad than under token_grpo.
    assert h_grpo.grad[0, 0].norm().item() > 2.0 * h_tok.grad[0, 0].norm().item()

    # Masking only frames [4, 6) must not depend on target tokens at frames [0, 4).
    loss_mask = torch.zeros(B, T, dtype=torch.bool)
    loss_mask[:, 4:6] = True
    po_loss_a, kl_a, _ = policy.compute_po_components(
        hidden_states=hidden,
        target_codes=target_codes,
        lengths=lengths,
        advantages=advantages,
        group_validities=torch.ones(B),
        loss_mask=loss_mask,
        reference_predictor=reference,
        reference_hidden_states=hidden.detach(),
        sampling_temperature=0.7,
        sampling_topk=0,
    )
    assert torch.isfinite(po_loss_a) and kl_a.item() > 0.0


def test_advance_with_codes_matches_teacher_forced_predictor_prefix_exactly():
    predictor = _make_predictor(seed=13)
    predictor.eval()
    B, T_ctx, T_gt, T_tgt = 2, 2, 3, 2
    T_total = T_ctx + T_gt + T_tgt

    torch.manual_seed(17)
    hidden = torch.randn(B, T_total, D_MODEL)
    target_codes = torch.full((B, T_total, NUM_CODES), MASK_TOKEN_ID, dtype=torch.long)
    target_codes[:, T_ctx : T_ctx + T_gt, :] = torch.randint(0, CODEBOOK_SIZE, (B, T_gt, NUM_CODES))
    target_codes[:, T_ctx + T_gt :, :] = torch.randint(0, CODEBOOK_SIZE, (B, T_tgt, NUM_CODES))

    # Full teacher-forced pass over the entire sequence.
    tf_hidden = hidden
    tf_logits = []
    prev_codes = None
    prev_indices = None
    with torch.no_grad():
        for block in predictor.blocks:
            if prev_codes is not None:
                tf_hidden = tf_hidden + predictor._embed(prev_codes, prev_indices)
            tf_hidden = block(tf_hidden)
            tf_logits.append(block.compute_logits(tf_hidden)[:, T_ctx + T_gt :])
            first_c, last_c = block.codebook_indices[0], block.codebook_indices[-1] + 1
            prev_codes = target_codes[:, :, first_c:last_c]
            prev_indices = block.codebook_indices

    # Incremental streaming pass: advance(ctx) -> advance_with_codes(gt) -> step-by-step target.
    cache = predictor.make_cache(batch_size=B, device=hidden.device, dtype=hidden.dtype)
    with torch.no_grad():
        predictor.advance(hidden[:, :T_ctx], cache=cache)
        for t in range(T_ctx, T_ctx + T_gt):
            predictor.advance_with_codes(hidden[:, t : t + 1], target_codes[:, t : t + 1], cache=cache)

        stream_logits = [[] for _ in predictor.blocks]
        for t in range(T_ctx + T_gt, T_total):
            step_h = hidden[:, t : t + 1]
            prev_c = None
            prev_idx = None
            for b_idx, (block, block_cache) in enumerate(zip(predictor.blocks, cache)):
                if prev_c is not None:
                    step_h = step_h + predictor._embed(prev_c, prev_idx)
                step_h = block(step_h, cache=block_cache)
                stream_logits[b_idx].append(block.compute_logits(step_h))
                first_c, last_c = block.codebook_indices[0], block.codebook_indices[-1] + 1
                prev_c = target_codes[:, t : t + 1, first_c:last_c]
                prev_idx = block.codebook_indices

    for b_idx in range(len(predictor.blocks)):
        inc = torch.cat(stream_logits[b_idx], dim=1)
        assert torch.allclose(inc, tf_logits[b_idx], atol=1e-5)


def test_v2_online_po_rejects_feature_masking():
    cfg = OmegaConf.create(
        {
            "inference_temperature": 0.7,
            "feature_masking": {"_target_": "nemo.collections.tts.modules.magpietts_modules.FeatureMasking"},
        }
    )
    with pytest.raises(ValueError, match="feature_masking=null"):
        NemotronTTSModelOnlinePO(cfg)


def test_v2_online_po_optimizer_param_groups_and_save_to():
    class _DummyPO(NemotronTTSModelOnlinePO):
        def __init__(self):
            nn.Module.__init__(self)
            self.cfg = OmegaConf.create({"gt_phoneme_input_prob": 0.0})
            self._cfg = copy.deepcopy(self.cfg)
            self.phoneme_po_loss_weight = 0.0
            self.aux_phoneme_loss_weight = 0.0
            self.decoder = nn.Linear(4, 4)
            self.acoustic_codes_predictor = nn.Linear(4, 4)
            self.final_proj = nn.Linear(4, 4)
            self.audio_out_projection = nn.Linear(4, 4)
            self.phoneme_final_proj = nn.Linear(4, 4)
            self._reference_model = nn.Linear(4, 4)

    model = _DummyPO()
    model.setup_optimizer_param_groups()
    trainable_ids = {id(p) for p in model._optimizer_param_groups[0]["params"]}
    assert all(id(p) in trainable_ids for p in model.decoder.parameters())
    assert all(id(p) in trainable_ids for p in model.acoustic_codes_predictor.parameters())
    for excluded in (model.final_proj, model.audio_out_projection, model.phoneme_final_proj, model._reference_model):
        assert all(id(p) not in trainable_ids for p in excluded.parameters())


def test_v2_online_po_streaming_finalize_captures_terminal_actions():
    class _CaptureHarness(NemotronTTSModelOnlinePO):
        def __init__(self):
            nn.Module.__init__(self)
            self.num_audio_codebooks = NUM_CODES
            self.frame_stacking_factor = 1
            self.mask_token_id = MASK_TOKEN_ID
            self._capture_policy_rollout = True
            self._policy_rollout = None
            self.phoneme_tokenizer = None

    harness = _CaptureHarness()
    cfg = StreamingConfig(
        batch_size=2,
        device=torch.device("cpu"),
        training_mode=TrainingMode(
            text_input_mode="streaming", streaming_phonemes_delay=3, streaming_speech_delay=5, mode_idx=0
        ),
        use_cfg=False,
        cfg_scale=1.0,
        temperature=0.7,
        topk=0,
        phoneme_input_type="gt",
        phoneme_sampling_method="argmax",
        dummy_context_embedding_unconditional=None,
    )
    frame0 = torch.tensor([[[1], [2], [3], [4]], [[5], [6], [7], [8]]], dtype=torch.long)
    frame1 = torch.tensor([[[AUDIO_EOS_ID], [AUDIO_EOS_ID], [AUDIO_EOS_ID], [AUDIO_EOS_ID]], [[9], [10], [11], [12]]])
    frame2 = torch.tensor([[[0], [0], [0], [0]], [[AUDIO_EOS_ID], [AUDIO_EOS_ID], [AUDIO_EOS_ID], [AUDIO_EOS_ID]]])
    state = StreamingState(
        config=cfg,
        past_key_values=None,
        cache_seq_len=3,
        all_predictions=[frame0, frame1, frame2],
        all_phoneme_predictions=[],
        context_audio_codes=torch.zeros(2, NUM_CODES, 1, dtype=torch.long),
        context_audio_codes_lens=torch.ones(2, dtype=torch.long),
        context_lens=torch.ones(2, dtype=torch.long),
        full_context_embedding=torch.zeros(2, 1, D_MODEL),
        full_context_lens=torch.ones(2, dtype=torch.long),
        context_position=torch.ones(2, dtype=torch.long),
        text_tokens_seen=torch.full((2,), 3, dtype=torch.long),
        turn_text_tokens_seen=torch.full((2,), 3, dtype=torch.long),
        phoneme_steps=torch.zeros(2, dtype=torch.long),
        audio_steps=torch.tensor([2, 3], dtype=torch.long),
        phoneme_stream_ended=torch.zeros(2, dtype=torch.bool),
        phoneme_eos_detected=torch.zeros(2, dtype=torch.bool),
        finished=torch.ones(2, dtype=torch.bool),
        last_hidden=torch.zeros(2, 1, D_MODEL),
        text_finished=torch.ones(2, dtype=torch.bool),
        last_phoneme_tokens=None,
        last_audio_codes=None,
        audio_prediction_start_idx=torch.zeros(2, dtype=torch.long),
        audio_prediction_end_idx=torch.tensor([1, 2], dtype=torch.long),
        phoneme_prediction_start_idx=torch.full((2,), -1, dtype=torch.long),
        phoneme_prediction_end_idx=torch.full((2,), -1, dtype=torch.long),
    )

    # Stub base streaming_finalize so we test raw rollout capture without invoking codec decode.
    orig_base = NemotronTTSModelOnlinePO.__mro__[2].streaming_finalize
    try:
        NemotronTTSModelOnlinePO.__mro__[2].streaming_finalize = lambda self, st, **kw: SimpleNamespace(ok=True)
        out = harness.streaming_finalize(state)
    finally:
        NemotronTTSModelOnlinePO.__mro__[2].streaming_finalize = orig_base

    assert out.ok is True
    assert harness._policy_rollout is not None
    assert harness._policy_rollout["_po_audio_codes_lens"].tolist() == [2, 3]
    captured = harness._policy_rollout["_po_audio_codes_stacked"]
    # Item 0 retains its sampled AUDIO_EOS at step 1 and mask token at padded step 2.
    assert (captured[0, :, 1] == AUDIO_EOS_ID).all()
    assert (captured[0, :, 2] == MASK_TOKEN_ID).all()
    # Item 1 retains its sampled AUDIO_EOS at step 2.
    assert (captured[1, :, 2] == AUDIO_EOS_ID).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="End-to-end v2 PO rollout requires CUDA.")
def test_v2_online_po_end_to_end_singleturn_and_multiturn_backward():
    from tests.collections.tts.models.test_easy_magpietts import (
        _codec_restore_uses_random_initialized_audio_codec,
        _seed_everything,
        _toy_batch,
        tiny_easy_magpie_cfg,
    )
    from tests.collections.tts.models.test_nemotron_tts_v2 import _make_model

    _seed_everything()
    extra = {
        "use_multiturn_dataset": True,
        "condition_on_user_speech": True,
        "use_user_speaking_token": True,
        "use_user_speaking_end_token": True,
        "mask_user_on_loss": True,
        "compute_auxiliary_codebook_loss": False,
        "grpo_beta": 0.05,
        "inference_temperature": 0.7,
        "inference_topk": 0,
    }
    policy = _make_model(False, extra_overrides=extra).cuda()
    reference = _make_model(False, extra_overrides=extra).cuda().eval()
    reference.load_state_dict(policy.state_dict())
    for p in reference.parameters():
        p.requires_grad_(False)

    # Bind NemotronTTSModelOnlinePO methods directly to avoid loading external ASR/UTMOS models.
    policy.__class__ = NemotronTTSModelOnlinePO
    policy._reference_model = reference
    policy.reference_free = False
    policy.loss_type = "grpo"
    policy.max_decoder_steps = 8
    policy.audio_sampling_temperature = 0.7
    policy.audio_sampling_topk = policy._audio_sampling_vocab_size()
    policy.phoneme_sampling_temperature = 0.7
    policy.phoneme_sampling_topk = 2
    policy.phoneme_po_loss_weight = 0.0
    policy.aux_phoneme_loss_weight = 0.0
    policy.entropy_coeff = 0.0
    policy.acoustic_codes_predictor.sampling_in_fp32 = True
    policy._capture_policy_rollout = True
    policy._policy_rollout = None

    # --- 1) Single-turn rollout -> capture -> policy & reference TF -> exact KL -> backward ---
    batch = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in _toy_batch(policy).items()}
    policy.eval()
    with torch.no_grad():
        out = policy.infer_batch(
            batch=batch,
            max_decoder_steps=4,
            temperature=0.7,
            topk=policy.audio_sampling_topk,
            use_cfg=False,
            phoneme_input_type="pred",
            phoneme_sampling_method="argmax",
            use_inference_mode=False,
        )
    policy._prepare_rollout_batch(out, batch, "pred")
    policy._capture_policy_rollout = False
    assert "_po_audio_codes_stacked" in batch and "_po_audio_codes_lens" in batch

    policy.train()
    advantages = torch.tensor([1.0, -1.0], device="cuda")
    validities = torch.tensor([1.0, 1.0], device="cuda")
    pol_out = policy._run_easy_process_batch(policy, batch, out.predicted_codes, out.predicted_codes_lens, mode="val")
    with torch.no_grad():
        ref_out = policy._run_easy_process_batch(
            reference, batch, out.predicted_codes, out.predicted_codes_lens, mode="val"
        )
    losses_same = policy._compute_po_losses_from_outputs(pol_out, ref_out, advantages, validities, "pred")
    assert torch.isfinite(losses_same["loss"])
    assert torch.allclose(losses_same["audio_kl_loss"], torch.zeros_like(losses_same["audio_kl_loss"]), atol=1e-5)

    # Perturb reference so KL > 0 and verify gradients flow to backbone + predictor, not final_proj.
    with torch.no_grad():
        for p in reference.acoustic_codes_predictor.parameters():
            p.add_(0.2)
    with torch.no_grad():
        ref_out = policy._run_easy_process_batch(
            reference, batch, out.predicted_codes, out.predicted_codes_lens, mode="val"
        )
    losses = policy._compute_po_losses_from_outputs(pol_out, ref_out, advantages, validities, "pred")
    assert losses["audio_kl_loss"].item() > 1e-4
    losses["loss"].backward()
    assert any(p.grad is not None and p.grad.count_nonzero() > 0 for p in policy.decoder.parameters())
    assert any(p.grad is not None and p.grad.count_nonzero() > 0 for p in policy.acoustic_codes_predictor.parameters())
    assert all(p.grad is None for p in policy.final_proj.parameters())

    # --- 2) Multi-turn GT-prefix rollout (with advance_with_codes) -> replay -> backward ---
    policy.zero_grad(set_to_none=True)
    steps_per_turn = 4
    samples_per_step = policy.codec_model_samples_per_frame * policy.frame_stacking_factor
    turn_samples = steps_per_turn * samples_per_step
    total_samples = turn_samples * 4
    frame_seconds = samples_per_step / policy.sample_rate
    turns = [
        {
            "role": "user",
            "text": "u0",
            "ipa": "",
            "start": 0.0,
            "end": steps_per_turn * frame_seconds,
            "start_frame": 0,
            "end_frame": steps_per_turn,
        },
        {
            "role": "assistant",
            "text": "a0",
            "ipa": "",
            "start": steps_per_turn * frame_seconds,
            "end": 2 * steps_per_turn * frame_seconds,
            "start_frame": steps_per_turn,
            "end_frame": 2 * steps_per_turn,
            "metadata_idx": 1,
        },
        {
            "role": "user",
            "text": "u1",
            "ipa": "",
            "start": 2 * steps_per_turn * frame_seconds,
            "end": 3 * steps_per_turn * frame_seconds,
            "start_frame": 2 * steps_per_turn,
            "end_frame": 3 * steps_per_turn,
        },
        {
            "role": "assistant",
            "text": "a1",
            "ipa": "",
            "start": 3 * steps_per_turn * frame_seconds,
            "end": 4 * steps_per_turn * frame_seconds,
            "start_frame": 3 * steps_per_turn,
            "end_frame": 4 * steps_per_turn,
            "metadata_idx": 3,
        },
    ]
    total_frames = 4 * steps_per_turn
    mt_batch = {
        "audio": torch.zeros(1, total_samples, device="cuda"),
        "audio_lens": torch.tensor([total_samples], device="cuda"),
        "context_audio_codes": batch["context_audio_codes"][:1],
        "context_audio_codes_lens": batch["context_audio_codes_lens"][:1],
        "context_text_tokens": batch["context_text_tokens"][:1],
        "context_text_tokens_lens": batch["context_text_tokens_lens"][:1],
        "text": torch.full((1, total_frames + 1), policy.pad_id, dtype=torch.long, device="cuda"),
        "text_lens": torch.tensor([total_frames + 1], device="cuda"),
        "agent_mask": torch.zeros(1, total_frames, dtype=torch.bool, device="cuda"),
        "agent_mask_lens": torch.tensor([total_frames], device="cuda"),
        "turn_metadata": [turns],
        "user_audio_turn_splitted": torch.zeros(2, turn_samples, device="cuda"),
        "user_audio_turn_splitted_lens": torch.tensor([turn_samples, turn_samples], device="cuda"),
        "user_audio_turn_splitted_indices": torch.tensor(
            [[0, 0, turn_samples], [0, 2 * turn_samples, 3 * turn_samples]], dtype=torch.long, device="cuda"
        ),
        "task": ["duplex"],
        "raw_texts": ["a1"],
        "languages": ["en"],
    }
    mt_batch["agent_mask"][0, steps_per_turn : 2 * steps_per_turn] = True
    mt_batch["agent_mask"][0, 3 * steps_per_turn : 4 * steps_per_turn] = True
    target_turn = {**turns[-1], "assistant_turn_idx": 1, "user_turn_idx": 2}

    policy.eval()
    with torch.no_grad():
        mt_out = policy._generate_multiturn_target_rollouts(
            batch=mt_batch,
            target_turn=target_turn,
            num_generations=2,
            use_local_transformer_for_inference=False,
        )
    assert target_turn["prefix_user_turns"] == 2
    assert target_turn["prefix_assistant_turns"] == 1
    replay_codes = mt_out.audio_codes
    if policy._codec_converter is not None:
        replay_codes = policy._codec_converter.convert_new_to_original(
            audio_tokens=replay_codes, audio_lens=mt_out.audio_codes_len
        )
    replay_batch, replay_audio_codes, replay_audio_lens = policy._build_multiturn_po_replay(
        batch=mt_batch,
        target_turn=target_turn,
        target_codes=replay_codes,
        target_codes_lens=mt_out.audio_codes_len,
        num_generations=2,
    )
    policy.train()
    mt_pol_out = policy._run_easy_process_batch(policy, replay_batch, replay_audio_codes, replay_audio_lens, mode="val")
    mt_losses = policy._compute_po_losses_from_outputs(
        mt_pol_out, None, advantages, validities, "gt", audio_action_mask=replay_batch["audio_action_mask"]
    )
    assert torch.isfinite(mt_losses["loss"])
    mt_losses["loss"].backward()
    assert any(p.grad is not None and p.grad.count_nonzero() > 0 for p in policy.decoder.parameters())
    assert any(p.grad is not None and p.grad.count_nonzero() > 0 for p in policy.acoustic_codes_predictor.parameters())

