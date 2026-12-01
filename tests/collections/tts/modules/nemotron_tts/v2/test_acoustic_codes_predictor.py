# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

import inspect
from dataclasses import fields

import pytest
import torch
from torch import nn

from nemo.collections.tts.modules.magpietts_modules import FeatureMasking
from nemo.collections.tts.modules.nemotron_h_decoder import NemotronHConfig
from nemo.collections.tts.modules.nemotron_tts.v2 import AcousticCodesPredictor


pytestmark = pytest.mark.unit

NUM_CODES = 8
CODEBOOK_SIZE = 32
NUM_SPECIAL_TOKENS = 8
D_MODEL = 16
AUDIO_EOS_ID = CODEBOOK_SIZE + 1
MASK_TOKEN_ID = CODEBOOK_SIZE + 4
SCHEDULE = (2, 6)


class _CodeEmbedder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(CODEBOOK_SIZE + NUM_SPECIAL_TOKENS, D_MODEL) for _ in range(NUM_CODES)]
        )
        self.calls = []

    def forward(self, codes, codebook_indices=None):
        if codebook_indices is None:
            codebook_indices = tuple(range(codes.size(1)))
        else:
            codebook_indices = tuple(codebook_indices)
        assert len(codebook_indices) == codes.size(1)
        self.calls.append((codebook_indices, codes.detach().clone()))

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
        intermediate_size=48,
        mamba_num_heads=4,
        mamba_head_dim=4,
        ssm_state_size=8,
        n_groups=2,
        _attn_implementation="sdpa",
    )


def _make_predictor(**overrides):
    torch.manual_seed(0)
    kwargs = {
        "backbone_config": _backbone_config(),
        "embed_codes": _CodeEmbedder(),
        "num_audio_codebooks": NUM_CODES,
        "audio_eos_id": AUDIO_EOS_ID,
        "mask_token_id": MASK_TOKEN_ID,
        "codebook_size": CODEBOOK_SIZE,
        "prediction_schedule": SCHEDULE,
        "n_layers": 2,
    }
    kwargs.update(overrides)
    predictor = AcousticCodesPredictor(**kwargs)
    predictor.eval()
    return predictor


def _cache(predictor, batch_size):
    return predictor.make_cache(batch_size, device=torch.device("cpu"), dtype=torch.float32)


def test_blocks_reuse_the_complete_backbone_config():
    backbone_config = _backbone_config()
    predictor = _make_predictor(backbone_config=backbone_config)

    for block in predictor.blocks:
        for config_field in fields(NemotronHConfig):
            if config_field.name not in {"num_hidden_layers", "hybrid_override_pattern"}:
                assert getattr(block.config, config_field.name) == getattr(backbone_config, config_field.name)
        assert block.config.num_hidden_layers == 4
        assert block.config.hybrid_override_pattern == "*-*-"
        assert [layer.block_type for layer in block.layers] == ["attention", "mlp", "attention", "mlp"]

    assert [block.codebook_indices for block in predictor.blocks] == [(0, 1), (2, 3, 4, 5, 6, 7)]
    assert [block.codebook_projection.out_features for block in predictor.blocks] == [66, 198]
    assert not hasattr(predictor, "out_proj")


def test_predictor_can_override_ffn_width_without_changing_backbone_or_attention():
    config = _backbone_config()
    predictor = _make_predictor(backbone_config=config, intermediate_size=32)

    assert config.intermediate_size == 48
    for block in predictor.blocks:
        assert block.config.intermediate_size == 32
        assert block.config.num_attention_heads == config.num_attention_heads
        for layer in block.layers:
            if layer.block_type == 'mlp':
                assert layer.mixer.up_proj.out_features == 32
                assert layer.mixer.down_proj.in_features == 32


@pytest.mark.parametrize('width', [0, -1])
def test_predictor_rejects_nonpositive_ffn_width(width):
    with pytest.raises(ValueError, match='intermediate_size must be positive'):
        _make_predictor(intermediate_size=width)


def test_schedule_must_cover_every_code_channel():
    with pytest.raises(AssertionError, match="expected 8"):
        _make_predictor(prediction_schedule=(2, 5))


def test_target_channels_must_match_schedule():
    predictor = _make_predictor()
    with pytest.raises(AssertionError, match="target has 7 codes"):
        predictor.compute_loss(
            hidden_states=torch.randn(2, 3, D_MODEL),
            target_codes=torch.zeros(2, 3, NUM_CODES - 1, dtype=torch.long),
            lengths=torch.tensor([3, 3]),
        )


def test_loss_includes_audio_eos_and_excludes_other_special_tokens():
    predictor = _make_predictor()
    with torch.no_grad():
        for block in predictor.blocks:
            block.codebook_projection.weight.zero_()
            block.codebook_projection.bias.zero_()

    hidden_states = torch.randn(2, 3, D_MODEL)
    lengths = torch.tensor([3, 3])
    eos_targets = torch.full((2, 3, NUM_CODES), AUDIO_EOS_ID)
    eos_loss = predictor.compute_loss(hidden_states, eos_targets, lengths)
    torch.testing.assert_close(eos_loss, torch.tensor(float(torch.log(torch.tensor(CODEBOOK_SIZE + 1)))))

    masked_targets = torch.full((2, 3, NUM_CODES), MASK_TOKEN_ID)
    assert predictor.compute_loss(hidden_states, masked_targets, lengths) == 0.0


def test_loss_mask_controls_supervision_without_hiding_teacher_forced_codes():
    predictor = _make_predictor()
    target_codes = torch.randint(0, CODEBOOK_SIZE, (2, 3, NUM_CODES))
    hidden_states = torch.randn(2, 3, D_MODEL)
    lengths = torch.tensor([3, 3])
    loss_mask = torch.zeros(2, 3, dtype=torch.bool)

    predictor.embed_codes.calls.clear()
    loss = predictor.compute_loss(hidden_states, target_codes, lengths, loss_mask=loss_mask)

    assert loss == 0.0
    assert len(predictor.embed_codes.calls) == 1
    codebook_indices, embedded_codes = predictor.embed_codes.calls[0]
    assert codebook_indices == predictor.blocks[0].codebook_indices
    torch.testing.assert_close(
        embedded_codes,
        target_codes[:, :, : SCHEDULE[0]].transpose(1, 2),
    )


def test_loss_masks_teacher_forced_code_embeddings_between_blocks():
    predictor = _make_predictor()
    feature_masking = FeatureMasking(hidden_size=D_MODEL, mask_min=1.0, mask_max=1.0)
    target_codes = torch.randint(0, CODEBOOK_SIZE, (2, 3, NUM_CODES))

    loss = predictor.compute_loss(
        hidden_states=torch.randn(2, 3, D_MODEL),
        target_codes=target_codes,
        lengths=torch.tensor([3, 3]),
        feature_masking=feature_masking,
    )
    loss.backward()

    assert feature_masking.masked_emb.grad is not None
    assert torch.count_nonzero(feature_masking.masked_emb.grad) > 0
    for embedding in predictor.embed_codes.embeddings[: SCHEDULE[0]]:
        assert embedding.weight.grad is not None
        assert torch.count_nonzero(embedding.weight.grad) == 0


def test_next_block_embeds_only_codes_predicted_by_the_previous_block():
    predictor = _make_predictor()
    embedder = predictor.embed_codes
    hidden_states = torch.randn(2, 3, D_MODEL)

    codes = predictor.predict_codes(hidden_states, temperature=0.0)

    assert len(embedder.calls) == 1
    codebook_indices, embedded_codes = embedder.calls[0]
    assert codebook_indices == predictor.blocks[0].codebook_indices
    torch.testing.assert_close(
        embedded_codes,
        codes[:, :, : SCHEDULE[0]].transpose(1, 2),
    )


def test_prediction_returns_only_codec_tokens_or_audio_eos():
    predictor = _make_predictor()
    codes = predictor.predict_codes(torch.randn(3, 2, D_MODEL), temperature=0.7, topk=80)

    assert codes.shape == (3, 2, NUM_CODES)
    assert (((codes >= 0) & (codes < CODEBOOK_SIZE)) | (codes == AUDIO_EOS_ID)).all()


def test_predictor_does_not_take_backbone_code_predictions():
    predictor = _make_predictor()
    assert "pred_codes" not in inspect.signature(predictor.predict_codes).parameters
    codes = predictor.predict_codes(torch.randn(2, 1, D_MODEL), temperature=0.0)
    assert codes.shape == (2, 1, NUM_CODES)


def test_cached_streaming_matches_whole_sequence_prediction():
    torch.manual_seed(1)
    hidden_states = torch.randn(2, 6, D_MODEL)

    whole = _make_predictor().predict_codes(hidden_states, temperature=0.0)

    predictor = _make_predictor()
    cache = _cache(predictor, batch_size=2)
    streamed = torch.cat(
        [
            predictor.predict_codes(hidden_states[:, frame : frame + 1], cache=cache, temperature=0.0)
            for frame in range(hidden_states.size(1))
        ],
        dim=1,
    )

    assert AcousticCodesPredictor.cached_frames(cache) == hidden_states.size(1)
    torch.testing.assert_close(streamed, whole)


@pytest.mark.parametrize("schedule", [(2, 6), (1, 1, 6)])
def test_teacher_forced_policy_logits_match_streaming_with_context_and_eos(schedule):
    predictor = _make_predictor(prediction_schedule=schedule)
    hidden_states = torch.randn(2, 6, D_MODEL)
    lengths = torch.tensor([6, 4])
    prefix_length = 2
    with torch.no_grad():
        predictor.blocks[0].codebook_projection.bias[CODEBOOK_SIZE] = 20.0

    captured = [[] for _ in predictor.blocks]
    hooks = [
        block.codebook_projection.register_forward_hook(
            lambda module, inputs, output, index=index: captured[index].append(output.detach().clone())
        )
        for index, block in enumerate(predictor.blocks)
    ]
    cache = _cache(predictor, batch_size=2)
    predictor.advance(hidden_states[:, :prefix_length], cache=cache)
    codes = [torch.full((2, prefix_length, NUM_CODES), MASK_TOKEN_ID, dtype=torch.long)]
    for frame in range(prefix_length, hidden_states.size(1)):
        codes.append(
            predictor.predict_codes(
                hidden_states[:, frame : frame + 1],
                cache=cache,
                temperature=0.0,
                predict=frame < lengths,
            )
        )
    for hook in hooks:
        hook.remove()
    targets = torch.cat(codes, dim=1)
    assert targets[0, prefix_length, 0] == AUDIO_EOS_ID

    loss, logits = predictor.compute_loss(hidden_states, targets, lengths, return_logits=True)
    streamed_logits = torch.cat(
        [
            torch.cat(block_logits, dim=1).reshape(2, -1, block.num_codes, CODEBOOK_SIZE + 1)
            for block, block_logits in zip(predictor.blocks, captured)
        ],
        dim=2,
    )

    assert torch.isfinite(loss)
    assert logits.shape == (2, 6, NUM_CODES, CODEBOOK_SIZE + 1)
    torch.testing.assert_close(logits[:, prefix_length:], streamed_logits, atol=2e-6, rtol=2e-5)


def test_returning_policy_logits_preserves_supervised_loss_and_eos_mapping():
    predictor = _make_predictor()
    hidden_states = torch.randn(2, 4, D_MODEL, requires_grad=True)
    targets = torch.randint(0, CODEBOOK_SIZE, (2, 4, NUM_CODES))
    targets[0, 1, 0] = AUDIO_EOS_ID
    targets[1, 2:] = MASK_TOKEN_ID
    lengths = torch.tensor([4, 2])
    supervised = torch.tensor([[True, True, False, True], [True, False, False, False]])

    expected_loss = predictor.compute_loss(hidden_states, targets, lengths, loss_mask=supervised)
    loss, logits = predictor.compute_loss(hidden_states, targets, lengths, loss_mask=supervised, return_logits=True)
    compact_targets = torch.where(targets == AUDIO_EOS_ID, CODEBOOK_SIZE, targets)
    compact_targets = compact_targets.masked_fill(~supervised.unsqueeze(-1), -100)
    actual = nn.functional.cross_entropy(
        logits.reshape(-1, CODEBOOK_SIZE + 1).float(), compact_targets.reshape(-1), ignore_index=-100
    )

    torch.testing.assert_close(loss, expected_loss)
    torch.testing.assert_close(loss, actual)
    loss.backward()
    assert hidden_states.grad is not None and hidden_states.grad.abs().sum() > 0
    assert all(block.codebook_projection.weight.grad.abs().sum() > 0 for block in predictor.blocks)


def test_policy_rollouts_sample_in_fp32_with_bf16_predictor(monkeypatch):
    predictor = _make_predictor().to(dtype=torch.bfloat16)
    predictor.sampling_in_fp32 = True
    sampled_probabilities = []
    multinomial = torch.multinomial

    def record_probabilities(probabilities, *args, **kwargs):
        sampled_probabilities.append(probabilities.detach().clone())
        return multinomial(probabilities, *args, **kwargs)

    monkeypatch.setattr(torch, 'multinomial', record_probabilities)
    predictor.predict_codes(torch.randn(2, 2, D_MODEL, dtype=torch.bfloat16), temperature=0.7, topk=80)

    assert sampled_probabilities
    assert all(probabilities.dtype == torch.float32 for probabilities in sampled_probabilities)
    assert all(torch.isfinite(probabilities).all() for probabilities in sampled_probabilities)


def test_skipped_prediction_populates_the_same_cache_as_advance():
    torch.manual_seed(2)
    hidden_states = torch.randn(1, 3, D_MODEL)

    advanced = _make_predictor()
    advanced_cache = _cache(advanced, batch_size=1)
    advanced.advance(hidden_states[:, :2], cache=advanced_cache)
    after_advance = advanced.predict_codes(hidden_states[:, 2:], cache=advanced_cache, temperature=0.0)

    skipped = _make_predictor()
    skipped_cache = _cache(skipped, batch_size=1)
    for frame in range(2):
        codes = skipped.predict_codes(
            hidden_states[:, frame : frame + 1],
            cache=skipped_cache,
            temperature=0.0,
            predict=torch.tensor([False]),
        )
        assert (codes == MASK_TOKEN_ID).all()
    after_skips = skipped.predict_codes(hidden_states[:, 2:], cache=skipped_cache, temperature=0.0)

    assert AcousticCodesPredictor.cached_frames(advanced_cache) == 3
    assert AcousticCodesPredictor.cached_frames(skipped_cache) == 3
    torch.testing.assert_close(after_skips, after_advance)


def test_cfg_uses_doubled_hidden_states_and_returns_one_stream():
    predictor = _make_predictor()
    codes = predictor.predict_codes(
        hidden_states=torch.randn(6, 1, D_MODEL),
        temperature=0.0,
        use_cfg=True,
        cfg_scale=2.5,
    )
    assert codes.shape == (3, 1, NUM_CODES)


def test_flash_attention_config_handles_a_batched_suffix_behind_a_warm_cache(monkeypatch):
    monkeypatch.setattr("nemo.collections.tts.modules.nemotron_h_decoder.FLASH_ATTN_AVAILABLE", False)
    torch.manual_seed(3)
    hidden_states = torch.randn(1, 6, D_MODEL)
    backbone_config = _backbone_config()
    backbone_config._attn_implementation = "flash_attention_2"

    whole = _make_predictor(backbone_config=backbone_config).predict_codes(hidden_states, temperature=0.0)

    predictor = _make_predictor(backbone_config=backbone_config)
    cache = _cache(predictor, batch_size=1)
    prefix = predictor.predict_codes(hidden_states[:, :2], cache=cache, temperature=0.0)
    suffix = predictor.predict_codes(hidden_states[:, 2:], cache=cache, temperature=0.0)

    assert AcousticCodesPredictor.cached_frames(cache) == hidden_states.size(1)
    torch.testing.assert_close(torch.cat([prefix, suffix], dim=1), whole)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="True-precision training requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_true_precision_predictor_trains_with_fp32_residuals(dtype):
    predictor = _make_predictor().to(device="cuda", dtype=dtype).train()
    hidden_states = torch.randn(2, 8, D_MODEL, device="cuda", dtype=dtype, requires_grad=True)
    targets = torch.randint(0, CODEBOOK_SIZE, (2, 8, NUM_CODES), device="cuda")
    lengths = torch.tensor([8, 6], device="cuda")
    loss = predictor.compute_loss(hidden_states, targets, lengths)
    loss.backward()

    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    assert hidden_states.grad is not None and torch.isfinite(hidden_states.grad).all()
    for block in predictor.blocks:
        assert block.codebook_projection.weight.grad is not None
        assert block.codebook_projection.weight.grad.abs().sum() > 0
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in predictor.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="True-precision training requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_true_precision_predictor_accumulates_long_sequence_loss_in_fp32(dtype):
    predictor = _make_predictor().to(device="cuda", dtype=dtype).train()
    with torch.no_grad():
        for block in predictor.blocks:
            block.layers = nn.ModuleList()
            block.codebook_projection.weight.zero_()
            block.codebook_projection.bias.zero_()
    hidden_states = torch.randn(1, 4096, D_MODEL, device="cuda", dtype=dtype, requires_grad=True)
    targets = torch.zeros(1, 4096, NUM_CODES, device="cuda", dtype=torch.long)
    lengths = torch.tensor([4096], device="cuda")
    loss = predictor.compute_loss(hidden_states, targets, lengths)
    loss.backward()

    expected = torch.tensor(CODEBOOK_SIZE + 1, device="cuda", dtype=torch.float32).log()
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    torch.testing.assert_close(loss, expected)
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in predictor.parameters())
