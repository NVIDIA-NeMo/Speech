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

import random
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from omegaconf import OmegaConf
from torch import nn

from nemo.collections.tts.data.text_to_speech_dataset_lhotse_multiturn import MagpieTTSLhotseMultiturnDataset
from nemo.collections.tts.models import AudioCodecModel
from nemo.collections.tts.models.easy_magpietts import EasyMagpieTTSModel
from nemo.collections.tts.models.easy_magpietts_inference import EasyModelInferenceParameters, TrainingMode
from nemo.collections.tts.modules.magpietts_modules import FeatureMasking, LocalTransformerType
from tests.collections.tts.data.test_magpietts_dataset_lhotse import _multiturn_cutset
from tests.collections.tts.models.test_audio_codec import create_codec_config


pytestmark = pytest.mark.unit

BPE_TOKENIZER_NAME = "nemotron_bpe"
BPE_TOKENIZER_MODEL = "nvidia/NVIDIA-Nemotron-Nano-9B-v2"
try:
    # Attempt to resolve local cache for CI tests
    BPE_TOKENIZER_MODEL = snapshot_download(BPE_TOKENIZER_MODEL, local_files_only=True)
except LocalEntryNotFoundError:
    # For local tests, can call into HF servers to download as needed
    pass


@pytest.fixture(autouse=True, scope="module")
def _default_device_cuda():
    """Run this module with a CUDA default device without leaking it to later modules."""
    if not torch.cuda.is_available():
        yield
        return

    prev = torch.get_default_device()
    torch.set_default_device("cuda")
    try:
        yield
    finally:
        torch.set_default_device(prev)


def _restore_codec_as_random_initialized_model(*args, **kwargs):
    del args
    if kwargs.get("return_config", False):
        return create_codec_config()

    codec_cfg = kwargs.get("override_config_path", None)
    if codec_cfg is None:
        codec_cfg = create_codec_config()
    codec_model = AudioCodecModel(cfg=codec_cfg)
    codec_model.freeze()
    return codec_model


@contextmanager
def _codec_restore_uses_random_initialized_audio_codec():
    from nemo.collections.tts.models import easy_magpietts_inference

    with patch.object(
        easy_magpietts_inference.AudioCodecModel,
        "restore_from",
        staticmethod(_restore_codec_as_random_initialized_model),
    ):
        yield


def _seed_everything():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


def tiny_easy_magpie_cfg(overrides=None):
    cfg = OmegaConf.create(
        {
            "codecmodel_path": "dummy_codec.nemo",
            "decoder_type": "nemotron_h",
            "embedding_dim": 32,
            "hidden_dim": 32,
            "audio_embedding_dim": 16,
            "frame_stacking_factor": 1,
            "local_transformer_type": "none",
            "disable_lm_text_head": True,
            "disable_subword_embedding": False,
            "use_bpe_char_tokenizer": True,
            "text_conditioning_tokenizer_name": BPE_TOKENIZER_NAME,
            "use_multiturn_dataset": False,
            "run_val_inference": False,
            "use_utmos": False,
            "cfg_unconditional_prob": 0.0,
            "dropout_text_input_prob": 0.0,
            "phoneme_corruption_batch_prob": 0.0,
            "phoneme_corruption_timestep_ratio": 0.0,
            "phoneme_as_text_prob": 0.0,
            "mask_user_on_loss": True,
            "text_tokenizers": {
                BPE_TOKENIZER_NAME: {
                    "_target_": "AutoTokenizer",
                    "pretrained_model": BPE_TOKENIZER_MODEL,
                }
            },
            "training_modes": [
                {
                    "text_input_mode": "streaming",
                    "streaming_phonemes_delay": 1,
                    "streaming_speech_delay": 2,
                }
            ],
            "nemotron_h_config": {
                "hidden_size": 32,
                "num_hidden_layers": 1,
                "vocab_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "mamba_num_heads": 4,
                "mamba_head_dim": 8,
                "ssm_state_size": 8,
                "n_groups": 2,
                "intermediate_size": 64,
                "hybrid_override_pattern": "*",
                "use_cache": True,
                "_attn_implementation": "sdpa",
            },
            "optimizer": {
                "_target_": "torch.optim.AdamW",
                "lr": 0.001,
            },
        }
    )
    if overrides is not None:
        cfg = OmegaConf.merge(cfg, overrides)
    return cfg


def _make_easy_magpie_model(cfg=None):
    _seed_everything()
    with _codec_restore_uses_random_initialized_audio_codec():
        model = EasyMagpieTTSModel(cfg or tiny_easy_magpie_cfg())
    model.eval()
    return model


@pytest.fixture()
def model():
    return _make_easy_magpie_model()


@pytest.mark.gpu
@pytest.mark.parametrize("frame_stacking_factor", [1, 2])
def test_local_audio_prediction_preserves_codes_rng_and_head_selection(frame_stacking_factor):
    cfg = tiny_easy_magpie_cfg(
        {
            "local_transformer_type": "autoregressive",
            "local_transformer_hidden_dim": 32,
            "local_transformer_n_layers": 1,
            "local_transformer_n_heads": 4,
            "frame_stacking_factor": frame_stacking_factor,
        }
    )
    model = _make_easy_magpie_model(cfg)
    head_calls = []
    hook = model.final_proj.register_forward_hook(lambda *args: head_calls.append(1))
    try:
        with torch.inference_mode():
            for training in (False, True):
                model.train(training)
                for use_cfg in (False, True):
                    for temperature in (0.0, 0.6):
                        for use_local in (False, True):
                            state = SimpleNamespace(
                                config=SimpleNamespace(
                                    batch_size=2,
                                    use_cfg=use_cfg,
                                    cfg_scale=2.5,
                                    temperature=temperature,
                                    topk=8,
                                    use_local_transformer=use_local,
                                ),
                                last_hidden=torch.randn(4 if use_cfg else 2, 3, 32, device=model.device),
                            )
                            initial_rng = torch.get_rng_state()
                            initial_cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
                            logits = model.final_proj(model.audio_out_projection(state.last_hidden[:, -1, :]))
                            if use_cfg:
                                logits = 2.5 * logits[:2] + (1.0 - 2.5) * logits[2:]
                            expected = model._sample_audio_codes(
                                last_hidden=state.last_hidden,
                                all_code_logits_t=logits,
                                temperature=temperature,
                                topk=8,
                                use_local_transformer_for_inference=use_local,
                                use_cfg=use_cfg,
                                cfg_scale=2.5,
                            )
                            expected_rng = torch.get_rng_state()
                            expected_cuda_rng = torch.cuda.get_rng_state_all() if initial_cuda_rng else []
                            torch.set_rng_state(initial_rng)
                            if initial_cuda_rng:
                                torch.cuda.set_rng_state_all(initial_cuda_rng)
                            head_calls.clear()
                            actual = model._predict_audio_codes(state)
                            assert all(torch.equal(a, b) for a, b in zip(actual, expected))
                            assert torch.equal(torch.get_rng_state(), expected_rng)
                            if initial_cuda_rng:
                                assert all(
                                    torch.equal(a, b)
                                    for a, b in zip(torch.cuda.get_rng_state_all(), expected_cuda_rng)
                                )
                            assert len(head_calls) == (0 if use_local and not training else 1)
                            if use_local:
                                assert actual[0] is actual[1]
                                assert actual[0].shape == (2, model.num_audio_codebooks * model.frame_stacking_factor)
            model.eval()
            for kind in (LocalTransformerType.NO_LT, LocalTransformerType.MASKGIT):
                model.local_transformer_type = kind
                state.config.use_local_transformer = True
                head_calls.clear()
                with pytest.raises(ValueError, match="Local transformer inference requested"):
                    model._predict_audio_codes(state)
                assert head_calls == [1]
    finally:
        hook.remove()


def _padded_token_tensor(model, texts):
    tokenized = [model.tokenizer.encode(text, tokenizer_name=BPE_TOKENIZER_NAME) + [model.eos_id] for text in texts]
    lens = torch.tensor([len(tokens) for tokens in tokenized], dtype=torch.long)
    max_len = int(lens.max().item())
    padded = torch.full((len(tokenized), max_len), model.pad_id, dtype=torch.long)
    for idx, tokens in enumerate(tokenized):
        padded[idx, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
    return padded, lens


def _toy_codes(model, batch_size, num_frames):
    codes = torch.zeros(batch_size, model.num_audio_codebooks, num_frames, dtype=torch.long)
    frame_ids = torch.arange(num_frames, dtype=torch.long)
    for batch_idx in range(batch_size):
        for codebook_idx in range(model.num_audio_codebooks):
            codes[batch_idx, codebook_idx] = (frame_ids + batch_idx + codebook_idx * 7) % model.codebook_size
    return codes


def _toy_batch(model):
    text, text_lens = _padded_token_tensor(model, ["abc", "de"])
    context_text_tokens, context_text_tokens_lens = _padded_token_tensor(model, ["hi", "ok"])

    audio_codes = _toy_codes(model, batch_size=2, num_frames=4)
    audio_codes_lens = torch.tensor([4, 3], dtype=torch.long)
    context_audio_codes = _toy_codes(model, batch_size=2, num_frames=2)
    context_audio_codes[1, :, 1] = 0
    context_audio_codes_lens = torch.tensor([2, 1], dtype=torch.long)
    agent_mask = torch.tensor(
        [
            [False, True, True, False, False],
            [True, False, True, False, False],
        ],
        dtype=torch.bool,
    )

    return {
        "text": text,
        "text_lens": text_lens,
        "context_text_tokens": context_text_tokens,
        "context_text_tokens_lens": context_text_tokens_lens,
        "audio_codes": audio_codes,
        "audio_codes_lens": audio_codes_lens,
        "context_audio_codes": context_audio_codes,
        "context_audio_codes_lens": context_audio_codes_lens,
        "agent_mask": agent_mask,
        "task": ["tts", "tts"],
    }


@pytest.fixture()
def toy_batch(model):
    return _toy_batch(model)


def test_training_mode_and_inference_parameters():
    mode = TrainingMode(
        text_input_mode="streaming",
        streaming_phonemes_delay=4,
        streaming_speech_delay=8,
        mode_idx=2,
    )
    assert mode.name == "streaming_4_8"

    params = EasyModelInferenceParameters.from_dict(
        {
            "max_decoder_steps": 11,
            "temperature": 0.25,
            "topk": 7,
            "cfg_scale": 1.5,
            "unknown_key": "ignored",
        }
    )
    assert params == EasyModelInferenceParameters(
        max_decoder_steps=11,
        temperature=0.25,
        topk=7,
        cfg_scale=1.5,
    )


@pytest.mark.gpu
def test_easy_magpietts_model_construction(model):
    expected_device = "cuda" if torch.cuda.is_available() else "cpu"
    assert next(model.parameters()).device.type == expected_device
    assert model.tokenizer is not None
    assert model.decoder is not None
    assert len(model.audio_embeddings) == model.num_audio_codebooks * model.frame_stacking_factor
    assert isinstance(model.audio_in_projection, nn.Linear)
    assert isinstance(model.audio_out_projection, nn.Linear)
    assert model.final_proj.out_features == model.num_audio_codebooks * model.num_all_tokens_per_codebook
    assert model.audio_bos_id == model.codebook_size
    assert model.audio_eos_id == model.codebook_size + 1
    assert model.training_modes[0].name == "streaming_1_2"
    assert model.default_inference_mode == "streaming_1_2"
    assert model.lm_text_head is None
    assert model.use_bpe_char_tokenizer
    assert model.text_conditioning_tokenizer_name == BPE_TOKENIZER_NAME
    assert hasattr(model, "cas_encoder")


@pytest.mark.gpu
def test_state_dict_excludes_codec(model):
    state = model.state_dict()
    assert state
    assert not any("_codec_model" in key for key in state)
    assert any(key.startswith("audio_embeddings.") for key in state)
    assert any(key.startswith("final_proj.") for key in state)


@pytest.mark.gpu
def test_audio_and_text_embedding_shapes(model):
    audio_tokens = _toy_codes(model, batch_size=2, num_frames=3)
    audio_tokens[0, :, -1] = model.audio_eos_id
    audio_embedded = model.embed_audio_tokens(audio_tokens)
    assert audio_embedded.shape == (2, 3, model.cfg.embedding_dim)
    assert audio_embedded.dtype == torch.float32
    assert torch.isfinite(audio_embedded).all()

    text_tokens, text_lens = _padded_token_tensor(model, ["abc", "de"])
    text_embedded = model.embed_text_tokens(text_tokens, text_lens=text_lens)
    assert text_embedded.shape == (2, text_tokens.size(1), model.cfg.embedding_dim)
    assert text_embedded.dtype == torch.float32
    assert torch.isfinite(text_embedded).all()


@pytest.mark.gpu
def test_stack_codes_round_trip_expected_shape(model):
    codes = _toy_codes(model, batch_size=2, num_frames=4)
    codes_lens = torch.tensor([4, 4], dtype=torch.long)

    stacked, stacked_lens = model.stack_codes(
        codes,
        codes_lens,
        bos_id=model.audio_bos_id,
        eos_id=model.audio_eos_id,
        stacking_factor=2,
        num_codebooks=model.num_audio_codebooks,
    )
    unstacked, unstacked_lens = model.unstack_codes(stacked, stacked_lens, stacking_factor=2)

    assert stacked.shape == (2, model.num_audio_codebooks * 2, 2)
    assert stacked_lens.tolist() == [2, 2]
    assert unstacked.shape == codes.shape
    assert unstacked_lens.tolist() == codes_lens.tolist()
    torch.testing.assert_close(unstacked, codes)


@pytest.mark.gpu
def test_compute_loss_with_and_without_agent_mask(model):
    _seed_everything()
    batch_size, num_frames = 2, 5
    audio_codes = torch.randint(
        low=0,
        high=model.num_all_tokens_per_codebook,
        size=(batch_size, model.num_audio_codebooks, num_frames),
    )
    audio_codes_lens = torch.tensor([5, 3], dtype=torch.long)
    logits = torch.randn(
        batch_size,
        num_frames,
        model.num_audio_codebooks * model.num_all_tokens_per_codebook,
    )
    agent_mask = torch.tensor(
        [
            [True, True, False, False, False],
            [False, True, True, False, False],
        ],
        dtype=torch.bool,
    )

    loss, loss_mask = model.compute_loss(logits, audio_codes, audio_codes_lens)
    masked_loss, masked_loss_mask = model.compute_loss(
        logits,
        audio_codes,
        audio_codes_lens,
        agent_mask_target=agent_mask,
    )

    assert loss.ndim == 0
    assert masked_loss.ndim == 0
    assert torch.isfinite(loss)
    assert torch.isfinite(masked_loss)
    assert loss_mask.shape == (batch_size, model.num_audio_codebooks, num_frames)
    assert masked_loss_mask.shape == loss_mask.shape
    assert loss_mask.dtype == torch.bool


@pytest.mark.gpu
def test_prepare_audio_channel_embeddings_shapes(model):
    audio_codes = _toy_codes(model, batch_size=2, num_frames=3)
    audio_codes[1, :, 2] = 0
    audio_codes_lens = torch.tensor([3, 2], dtype=torch.long)
    delay = torch.tensor([2, 1], dtype=torch.long)
    agent_mask = torch.tensor(
        [
            [True, False, False, False],
            [False, True, False, False],
        ],
        dtype=torch.bool,
    )

    embeddings, lens, targets, target_lens, loss_agent_mask = model.prepare_audio_channel_embeddings(
        audio_codes=audio_codes,
        audio_codes_lens=audio_codes_lens,
        delay=delay,
        agent_mask=agent_mask,
    )

    assert embeddings.shape == (2, int((delay + target_lens).max().item()), model.cfg.embedding_dim)
    assert embeddings.dtype == torch.float32
    assert torch.isfinite(embeddings).all()
    assert lens.tolist() == (delay + target_lens).tolist()
    assert targets.shape == (2, model.num_audio_codebooks, int(target_lens.max().item()))
    assert target_lens.tolist() == [4, 3]
    assert loss_agent_mask.shape == (2, targets.size(2))
    assert loss_agent_mask.dtype == torch.bool


@pytest.mark.gpu
def test_forward_with_inputs_embeds(model):
    _seed_everything()
    inputs_embeds = torch.randn(2, 6, model.cfg.embedding_dim)
    attention_mask = torch.ones(2, 6, dtype=torch.bool)

    output = model.forward(inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=True)

    assert output.last_hidden_state.shape == inputs_embeds.shape
    assert output.last_hidden_state.dtype == torch.float32
    assert torch.isfinite(output.last_hidden_state).all()
    assert output.past_key_values is not None


@pytest.mark.gpu
def test_logits_to_audio_codes_schema(model):
    logits = torch.zeros(2, 4, model.num_audio_codebooks * model.num_all_tokens_per_codebook)
    expected_tokens = []
    for codebook_idx in range(model.num_audio_codebooks):
        token_id = codebook_idx + 3
        expected_tokens.append(token_id)
        offset = codebook_idx * model.num_all_tokens_per_codebook
        logits[:, :, offset + token_id] = 5.0
    audio_codes_lens = torch.tensor([4, 2], dtype=torch.long)

    audio_codes = model.logits_to_audio_codes(logits, audio_codes_lens)

    assert audio_codes.shape == (2, model.num_audio_codebooks, 4)
    assert audio_codes.dtype == torch.long
    for codebook_idx, token_id in enumerate(expected_tokens):
        assert audio_codes[0, codebook_idx].tolist() == [token_id] * 4
    assert audio_codes[1, :, 2:].eq(0).all()


@pytest.mark.gpu
def test_process_batch_smoke(model, toy_batch):
    _seed_everything()
    output = model.process_batch(
        text=toy_batch["text"],
        text_lens=toy_batch["text_lens"],
        context_text_tokens=toy_batch["context_text_tokens"],
        context_text_tokens_lens=toy_batch["context_text_tokens_lens"],
        audio_codes=toy_batch["audio_codes"],
        audio_codes_lens=toy_batch["audio_codes_lens"],
        context_audio_codes=toy_batch["context_audio_codes"],
        context_audio_codes_lens=toy_batch["context_audio_codes_lens"],
        mode="val",
        training_mode=model.training_modes[0],
        agent_mask=toy_batch["agent_mask"],
    )

    assert output.selected_training_mode == model.default_inference_mode
    assert torch.isfinite(output.loss)
    assert torch.isfinite(output.codebook_loss)
    assert output.phoneme_loss is None
    assert output.local_transformer_loss is None
    assert output.logits.shape[:2] == output.audio_codes_target.shape[0::2]
    assert output.logits.shape[-1] == model.num_audio_codebooks * model.num_all_tokens_per_codebook
    assert output.audio_codes_target.dtype == torch.long
    assert output.context_audio_codes.shape[1] == model.num_audio_codebooks


@pytest.mark.gpu
def test_process_batch_with_multiturn_dataset_enabled():
    _seed_everything()
    model = _make_easy_magpie_model(tiny_easy_magpie_cfg({"use_multiturn_dataset": True}))
    batch = _toy_batch(model)
    text = batch["text"].clone()
    text[0, 0] = model.interruption_token_id

    output = model.process_batch(
        text=text,
        text_lens=batch["text_lens"],
        context_text_tokens=batch["context_text_tokens"],
        context_text_tokens_lens=batch["context_text_tokens_lens"],
        audio_codes=batch["audio_codes"],
        audio_codes_lens=batch["audio_codes_lens"],
        context_audio_codes=batch["context_audio_codes"],
        context_audio_codes_lens=batch["context_audio_codes_lens"],
        mode="val",
        training_mode=model.training_modes[0],
        task=batch["task"],
        agent_mask=batch["agent_mask"],
    )

    assert text[0, 0].item() == model.pad_id
    assert torch.isfinite(output.loss)
    assert torch.isfinite(output.codebook_loss)
    assert output.local_transformer_loss is None


@pytest.mark.gpu
def test_process_batch_with_autoregressive_local_transformer():
    _seed_everything()
    model = _make_easy_magpie_model(
        tiny_easy_magpie_cfg(
            {
                "local_transformer_type": "autoregressive",
                "local_transformer_hidden_dim": 32,
                "local_transformer_n_layers": 1,
                "local_transformer_n_heads": 4,
                "local_transformer_loss_scale": 0.5,
            }
        )
    )
    batch = _toy_batch(model)

    output = model.process_batch(
        text=batch["text"],
        text_lens=batch["text_lens"],
        context_text_tokens=batch["context_text_tokens"],
        context_text_tokens_lens=batch["context_text_tokens_lens"],
        audio_codes=batch["audio_codes"],
        audio_codes_lens=batch["audio_codes_lens"],
        context_audio_codes=batch["context_audio_codes"],
        context_audio_codes_lens=batch["context_audio_codes_lens"],
        mode="val",
        training_mode=model.training_modes[0],
        agent_mask=batch["agent_mask"],
    )

    assert torch.isfinite(output.loss)
    assert torch.isfinite(output.codebook_loss)
    assert torch.isfinite(output.local_transformer_loss)
    assert output.local_transformer_logits is not None
    assert output.local_transformer_logits.shape == output.logits.shape


@pytest.mark.gpu
def test_process_batch_with_feature_masking():
    """``feature_masking`` runs through ``FeatureMasking.forward`` for the audio channel embeddings and for the
    local transformer inputs: random masking in training mode, pass-through in eval mode."""
    _seed_everything()
    model = _make_easy_magpie_model(
        tiny_easy_magpie_cfg(
            {
                "local_transformer_type": "autoregressive",
                "local_transformer_hidden_dim": 32,
                "local_transformer_n_layers": 1,
                "local_transformer_n_heads": 4,
                "feature_masking": {
                    "_target_": "nemo.collections.tts.modules.magpietts_modules.FeatureMasking",
                    "hidden_size": 32,
                    "mask_min": 0.5,
                    "mask_max": 0.5,
                },
            }
        )
    )
    assert isinstance(model.feature_masking, FeatureMasking)
    # Make masked positions distinguishable from the zero embeddings of the delay padding.
    torch.nn.init.constant_(model.feature_masking.masked_emb, 1.0)
    batch = _toy_batch(model)
    forward = model.feature_masking.forward
    calls = []

    def spy(inputs, input_len):
        outputs = forward(inputs=inputs, input_len=input_len)
        calls.append((inputs, input_len, outputs))
        return outputs

    for mode in ("train", "val"):
        model.train(mode == "train")
        calls.clear()
        with patch.object(model.feature_masking, "forward", new=spy):
            output = model.process_batch(
                text=batch["text"],
                text_lens=batch["text_lens"],
                context_text_tokens=batch["context_text_tokens"],
                context_text_tokens_lens=batch["context_text_tokens_lens"],
                audio_codes=batch["audio_codes"],
                audio_codes_lens=batch["audio_codes_lens"],
                context_audio_codes=batch["context_audio_codes"],
                context_audio_codes_lens=batch["context_audio_codes_lens"],
                mode=mode,
                training_mode=model.training_modes[0],
                agent_mask=batch["agent_mask"],
            )

        assert torch.isfinite(output.loss)
        assert torch.isfinite(output.codebook_loss)
        assert torch.isfinite(output.local_transformer_loss)

        # One call per site: the audio channel (B, T, E), then the local transformer inputs (B * T', C, E).
        assert len(calls) == 2
        (audio_inputs, _, _), (lt_inputs, lt_input_len, _) = calls
        assert audio_inputs.shape[0] == batch["audio_codes"].shape[0]
        assert lt_inputs.shape[1] == model.num_audio_codebooks
        assert torch.all(lt_input_len == model.num_audio_codebooks)
        for inputs, _, outputs in calls:
            assert inputs.shape[-1] == model.feature_masking.masked_emb.shape[-1]
            masked = (outputs == 1.0).all(dim=-1)
            if mode == "train":
                assert masked.any(dim=1).all(), "every item should have at least one masked timestep"
            else:
                assert torch.equal(outputs, inputs)


@pytest.mark.gpu
def test_training_step_smoke(model, toy_batch):
    _seed_everything()
    model.train()

    with (
        patch.object(model, "log", lambda *args, **kwargs: None),
        patch.object(model, "log_dict", lambda *args, **kwargs: None),
    ):
        loss = model.training_step(toy_batch, batch_idx=0)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() > 0


@pytest.mark.gpu
def test_validation_step_smoke(model, toy_batch, tmp_path):
    _seed_everything()
    model.eval()
    object.__setattr__(
        model,
        "_trainer",
        SimpleNamespace(world_size=1, global_rank=0, local_rank=0, log_dir=str(tmp_path), current_epoch=0),
    )

    with patch.object(model, "log_val_audio_example", lambda *args, **kwargs: {}):
        output = model.validation_step(toy_batch, batch_idx=1)

    assert set(output.keys()) == {"val_loss", "val_codebook_loss", "val_local_transformer_loss"}
    assert torch.isfinite(output["val_loss"])
    assert torch.isfinite(output["val_codebook_loss"])
    assert output["val_local_transformer_loss"] is None
    assert model.validation_step_outputs[-1] == output


@pytest.mark.run_only_on('CPU')
def test_multiturn_lhotse_dataloader_omits_alignment_prior():
    """EMTTS multiturn batches must omit the alignment prior, rather than return a zero-scaled tensor."""
    with torch.device('cpu'):
        cfg = tiny_easy_magpie_cfg(
            {'use_bpe_char_tokenizer': False, 'load_cached_codes_if_available': True, 'use_multiturn_dataset': True}
        )
        cfg.text_tokenizers = {
            'english_char': {
                '_target_': 'nemo.collections.common.tokenizers.text_to_speech.tts_tokenizers.EnglishCharsTokenizer'
            }
        }
        cfg.text_conditioning_tokenizer_name = 'english_char'
        cfg.context_duration_min = 0.04
        cfg.context_duration_max = 0.04
        model = _make_easy_magpie_model(cfg)

        cuts = _multiturn_cutset()
        for cut in cuts:
            cut.tokenizer_names = ['english_char']
        dataset_cfg = OmegaConf.create(
            {
                'use_lhotse': True,
                'volume_norm': False,
                'dataset': {'batch_size': 1},
            }
        )

        # Supply in-memory cuts while exercising the real Lhotse sampler, dataset, and dataloader.
        with patch(
            'nemo.collections.common.data.lhotse.dataloader.read_cutset_from_config', return_value=(cuts, False)
        ):
            model.setup_training_data(dataset_cfg)
        dataloader = model.train_dataloader()
        assert isinstance(dataloader.dataset.dataset, MagpieTTSLhotseMultiturnDataset)
        batch = next(iter(dataloader))

        assert batch['audio_codes'].shape == (1, model.data_num_audio_codebooks, 8)
        assert batch['text_lens'].item() > 0
        assert batch['raw_texts'] == ['hello okay']
        assert batch['user_mask'].sum().item() > 0
        assert batch['agent_mask'].sum().item() > 0
        # Ensure the alignment prior is not present
        assert 'align_prior_matrix' not in batch


@pytest.mark.parametrize("mode", ["map", "iterable"])
def test_multiturn_lhotse_dataloader_resumes_random_context_slices(mode, tmp_path):
    """The multiturn loader must expose the dataset RNG to StatefulDataLoader so resumed batches match exactly."""
    from lhotse import CutSet
    from lhotse.utils import fastcopy

    from tests.collections.common.lhotse_indexed import as_indexed_cutset
    from tests.collections.tts.data.test_magpietts_dataset_lhotse import _cached_codes, _memory_temporal_array

    with torch.device('cpu'):
        cfg = tiny_easy_magpie_cfg(
            {'use_bpe_char_tokenizer': False, 'load_cached_codes_if_available': True, 'use_multiturn_dataset': True}
        )
        cfg.text_tokenizers = {
            'english_char': {
                '_target_': 'nemo.collections.common.tokenizers.text_to_speech.tts_tokenizers.EnglishCharsTokenizer'
            }
        }
        cfg.text_conditioning_tokenizer_name = 'english_char'
        cfg.context_duration_min = 0.1
        cfg.context_duration_max = 0.6
        model = _make_easy_magpie_model(cfg)

        template = next(iter(_multiturn_cutset()))
        cuts = []
        for i in range(6):
            cut = fastcopy(template, id=f"multiturn-{i}")
            cut.tokenizer_names = ['english_char']
            # 40 codec frames of distinguishable context, so each read slices a random duration and offset.
            cut.context_codes = _memory_temporal_array(_cached_codes(num_frames=40, offset=i))
            cuts.append(cut)
        cuts = as_indexed_cutset(CutSet.from_cuts(cuts), tmp_path)
        dataset_cfg = OmegaConf.create(
            {
                'use_lhotse': True,
                'volume_norm': False,
                'dataset': {
                    'batch_size': 2,
                    'shuffle': True,
                    'seed': 0,
                    'shard_seed': 0,
                    'num_workers': 0,
                    'use_stateful_dataloader': True,
                    'force_map_dataset': mode == 'map',
                    'force_iterable_dataset': mode == 'iterable',
                },
            }
        )

        def make_loader():
            with patch(
                'nemo.collections.common.data.lhotse.dataloader.read_cutset_from_config', return_value=(cuts, False)
            ):
                model.setup_training_data(dataset_cfg)
            return model.train_dataloader()

        def summarize(batch):
            return (
                list(batch['sample_id']),
                batch['context_audio_codes'].tolist(),
                batch['context_audio_codes_lens'].tolist(),
            )

        uninterrupted = [summarize(batch) for batch in make_loader()]
        loader = make_loader()
        it = iter(loader)
        next(it)
        state = loader.state_dict()
        loader = make_loader()
        loader.load_state_dict(state)
        resumed = [summarize(batch) for batch in loader]

        assert len(uninterrupted) == 3
        assert resumed == uninterrupted[1:]
