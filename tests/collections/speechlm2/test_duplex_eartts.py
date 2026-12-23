# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

import json
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from huggingface_hub import PyTorchModelHubMixin
from lhotse import CutSet, SupervisionSegment
from lhotse.testing.dummies import dummy_cut, dummy_recording
from omegaconf import DictConfig
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from nemo.collections.common.data.utils import move_data_to_device
from nemo.collections.speechlm2.data.duplex_ear_tts_dataset import (
    DuplexEARTTSDataset,
    add_speech_delay,
    sample_audio_segments_repeat,
)
from nemo.collections.speechlm2.models import DuplexEARTTS
from nemo.collections.speechlm2.modules.ear_tts_vae_codec import RVQVAEModel
from nemo.collections.speechlm2.parts import hf_hub


# Run on CUDA when available, without leaking the default device to other test modules (see conftest.py).
pytestmark = pytest.mark.usefixtures("cuda_default_device")


def test_load_language_model_uses_configured_remote_code_policy(monkeypatch):
    captured = {}

    class DummyLanguageModel:
        def eval(self):
            return self

    def fake_load_pretrained_hf(*args, **kwargs):
        captured.update(kwargs)
        return DummyLanguageModel()

    monkeypatch.setattr("nemo.collections.speechlm2.models.duplex_ear_tts.load_pretrained_hf", fake_load_pretrained_hf)
    cfg = DictConfig({"pretrained_lm_name": "untrusted/repository", "trust_remote_code": False})

    DuplexEARTTS._load_language_model(SimpleNamespace(cfg=cfg), cfg)

    assert captured["trust_remote_code"] is False


@pytest.mark.unit
@pytest.mark.parametrize('layout', ['direct', 'interpolated'])
@pytest.mark.parametrize('route', ['hub', 'local_weights', 'distributed'])
@pytest.mark.parametrize(
    'stored_policy,caller_kwargs,expected',
    [(True, {}, False), (True, {'trust_remote_code': False}, False), (False, {'trust_remote_code': True}, True)],
)
def test_from_pretrained_applies_policy_to_nested_eartts_config(
    tmp_path, monkeypatch, layout, route, stored_policy, caller_kwargs, expected
):
    config = deepcopy(test_eartts_config)
    config['trust_remote_code'] = stored_policy
    config['model']['trust_remote_code'] = stored_policy
    config['model']['tts_config']['context_hidden_size'] = None
    if layout == 'interpolated':
        # The artifact hides the model mapping behind an internal reference, so the
        # caller's policy must also apply to the mapping it resolves to.
        config['template'] = config.pop('model')
        config['model'] = '${template}'
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(config))
    captured = {}

    class TokenizerReached(Exception):
        pass

    def capture_tokenizer(*args, **kwargs):
        captured.update(kwargs)
        raise TokenizerReached

    def construct_model(cls, **kwargs):
        return cls(cfg=kwargs['cfg'])

    monkeypatch.setattr('nemo.collections.speechlm2.models.duplex_ear_tts.AutoTokenizer', capture_tokenizer)
    monkeypatch.setattr(
        hf_hub,
        'cached_file',
        lambda _model_id, filename, **kwargs: str(config_path) if filename == hf_hub.CONFIG_NAME else None,
    )
    monkeypatch.setattr(PyTorchModelHubMixin, '_from_pretrained', classmethod(construct_model))
    if route == 'local_weights':
        from safetensors.torch import save_file

        weights = tmp_path / 'model.safetensors'
        save_file({'weight': torch.ones(1, device='cpu')}, weights)
        caller_kwargs = dict(caller_kwargs, weights_path=weights)
    elif route == 'distributed':
        monkeypatch.setattr(
            hf_hub, '_distributed_from_pretrained', lambda cls, model_kwargs, **kwargs: cls(**model_kwargs)
        )
        caller_kwargs = dict(
            caller_kwargs, distributed_setup=SimpleNamespace(mesh_context=SimpleNamespace(device_mesh=object()))
        )

    with pytest.raises(TokenizerReached):
        DuplexEARTTS._from_pretrained(
            model_id=str(tmp_path),
            revision=None,
            cache_dir=None,
            force_download=False,
            local_files_only=True,
            token=None,
            **caller_kwargs,
        )
    assert captured['trust_remote_code'] is expected


test_eartts_config = {
    "model": {
        "pretrained_lm_name": "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
        "pretrained_ae_dir": None,
        "pretrained_tts_model": None,
        "trust_remote_code": True,
        "scoring_asr": "stt_en_fastconformer_transducer_large",
        "freeze_params": [
            r"^audio_codec\..+$",  # Keep audio codec frozen as it only provides supervision for training.
            r"^embed_tokens\..+$",  # Keep embed_tokens frozen as done in eartts
        ],
        "bos_token": "<s>",
        "eos_token": "</s>",
        "pad_token": "<SPECIAL_12>",
        "audio_codec_run_dtype": "float32",
        "prevent_freeze_params": [],
        "audio_save_path": "",
        "inference_guidance_scale": 0.5,
        "inference_noise_scale": 0.8,
        "inference_top_p_or_k": 0.8,
        "inference_guidance_enabled": False,
        "subword_mask_exactly_as_eartts": False,
        "context_hidden_mask_exactly_as_eartts": False,
        "exclude_norm_from_wd": True,
        "optimizer": {
            "_target_": "torch.optim.AdamW",
            "lr": 4e-5,
            "betas": [0.9, 0.98],
            "weight_decay": 0,
            "foreach": True,
        },
        "lr_scheduler": {
            "_target_": "nemo.core.optim.lr_scheduler.InverseSquareRootAnnealing",
            "warmup_steps": 2500,
            "min_lr": 1e-6,
            "max_steps": 100_000_000,
        },
        "codec_config": {
            "latent_size": 512,
            "n_fft": 16,
            "hop_length": 4,
            "base_hidden_size": 384,
            "channel_mult": [1, 2, 4],
            "rates": [7, 7, 9],
            "num_blocks": 3,
            "kernel_size": 7,
            "groups": 1,
            "codebook_size": 1024,
            "num_quantizers": 31,
            "wav_to_token_ratio": 1764,
        },
        "num_delay_speech_tokens": 2,
        "tts_config": {
            "use_gated_fusion_for_text_audio": True,
            "disable_eos_prediction": True,
            "use_bos_eos_emb": True,
            "use_subword_flag_emb": True,
            "backbone_type": "gemma3_text",
            "backbone_model_class": None,
            "backbone_config_class": None,
            "backbone_config": {
                "hidden_size": 1152,
                "intermediate_size": 4608,
                "num_hidden_layers": 1,
                "num_attention_heads": 16,
                "num_key_value_heads": 16,
                "head_dim": 72,
                "attention_dropout": 0.1,
                "use_cache": False,
            },
            "latent_size": 512,
            "codebook_size": 1024,
            "num_quantizers": 31,
            "context_hidden_size": None,
            "cas_config": {
                "backbone_type": "t5gemma",
                "backbone_model_class": None,
                "backbone_config_class": None,
                "backbone_config": {
                    "is_encoder_decoder": False,
                    "encoder": {
                        "hidden_size": 1152,
                        "intermediate_size": 4608,
                        "num_hidden_layers": 1,
                        "num_attention_heads": 16,
                        "num_key_value_heads": 16,
                        "head_dim": 72,
                        "use_cache": False,
                        "attention_dropout": 0.1,
                    },
                },
            },
            "mog_head_config": {
                "intermediate_size": 4608,
                "num_layers": 3,
                "low_rank": 64,
                "num_predictions": 1024,
                "min_log_std": -4.0,
                "eps": 1e-6,
            },
            "p_uncond": 0.1,
            "label_smoothing": 0.01,
            "max_training_rate": 0.8,
            "quantizer_dropout": 0.5,
            "random_target_masking": False,
            "exponent": 3.0,
        },
    },
    "trainer": {
        "devices": -1,
        "accelerator": "gpu",
        "num_nodes": 1,
        "precision": 32,
        "logger": False,
        "enable_checkpointing": False,
        "use_distributed_sampler": False,
        "max_steps": 100_000_000,
        "val_check_interval": 1000,
        "limit_train_batches": "${trainer.val_check_interval}",
        "limit_val_batches": 2,
        "log_every_n_steps": 20,
        "num_sanity_val_steps": 0,
        "gradient_clip_val": 1.0,
        "accumulate_grad_batches": 1,
        "strategy": {
            "_target_": "lightning.pytorch.strategies.DDPStrategy",
            "gradient_as_bucket_view": True,
            "find_unused_parameters": True,
        },
    },
    "data": {
        "add_text_bos_and_eos_in_each_turn": True,
        "add_audio_prompt": True,
        "audio_prompt_duration": 3.0,
        "frame_length": 0.08,
        "source_sample_rate": 22050,
        "target_sample_rate": 22050,
        "input_roles": ["user", "User"],
        "output_roles": ["agent", "Assistant", "assistant", "Agent"],
    },
    "exp_manager": {
        "exp_dir": None,
        "explicit_log_dir": "",
        "name": "eartts",
        "create_tensorboard_logger": False,
        "create_checkpoint_callback": True,
        "use_datetime_version": True,
        "max_time_per_run": "00:03:50:00",
        "resume_from_checkpoint": None,
        "resume_if_exists": True,
        "resume_ignore_no_checkpoint": True,
        "create_wandb_logger": True,
        "wandb_logger_kwargs": {
            "name": "duplex_eartts_test",
            "project": "duplex_eartts",
            "resume": True,
        },
    },
}

# set CI cached path
if os.path.exists("/home/TestData/nvidia--NVIDIA-Nemotron-Nano-9B-v2/"):
    test_eartts_config["model"]["pretrained_lm_name"] = "/home/TestData/nvidia--NVIDIA-Nemotron-Nano-9B-v2/"


@pytest.mark.gpu
@pytest.mark.unit
def test_codec_silence_tokens_are_computed_lazily(monkeypatch):
    # Running the codec on CPU at construction time fails with oneDNN on arm64 (long depthwise conv).
    encode_calls = []
    original_encode = RVQVAEModel.encode

    def spy_encode(self, *args, **kwargs):
        encode_calls.append(args[0].shape)
        return original_encode(self, *args, **kwargs)

    monkeypatch.setattr(RVQVAEModel, "encode", spy_encode)
    model = DuplexEARTTS(deepcopy(test_eartts_config))
    assert encode_calls == [], "The audio codec must not run during model construction."

    expected = model.get_codec_silence_frame()
    encode_calls.clear()
    tokens = model.get_codec_silence_tokens()
    assert len(encode_calls) == 1
    assert torch.equal(tokens, expected)
    assert torch.equal(model.codec_silence_tokens, expected)
    # The result is cached in the buffer and saved with the checkpoint.
    assert torch.equal(model.get_codec_silence_tokens(), expected)
    assert torch.equal(model.state_dict()["codec_silence_tokens"], expected)
    assert len(encode_calls) == 1

    # Silence tokens stored in a checkpoint take precedence and are not recomputed.
    stored = (expected + 1) % test_eartts_config["model"]["codec_config"]["codebook_size"]
    model.load_state_dict({**model.state_dict(), "codec_silence_tokens": stored})
    assert torch.equal(model.get_codec_silence_tokens(), stored.to(model.device))
    assert len(encode_calls) == 1

    # A checkpoint saved before first use holds the -1 placeholder; it is recomputed after loading.
    model.load_state_dict({**model.state_dict(), "codec_silence_tokens": torch.full_like(stored, -1)})
    assert torch.equal(model.get_codec_silence_tokens(), expected)
    assert len(encode_calls) == 2


@pytest.fixture(scope="module")
def model(cuda_default_device, tmp_path_factory):
    cfg = deepcopy(test_eartts_config)
    cfg["exp_manager"]["explicit_log_dir"] = str(tmp_path_factory.mktemp("eartts_logs"))
    model = DuplexEARTTS(cfg)
    if torch.cuda.is_available():
        model.to("cuda")
    return model


@pytest.fixture()
def small_model(cuda_default_device, tmp_path: Path) -> DuplexEARTTS:
    """Build the real generation path without pretrained assets or production-sized layers."""
    tokens = ["<unk>", "<s>", "</s>", "<SPECIAL_12>", "hi", "hello"]
    vocab = {token: idx for idx, token in enumerate(dict.fromkeys([*tokens, *"".join(tokens)]))}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer_path = tmp_path / "tokenizer"
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", bos_token="<s>", eos_token="</s>", pad_token="<SPECIAL_12>"
    ).save_pretrained(tokenizer_path)

    cfg = deepcopy(test_eartts_config)
    cfg["exp_manager"]["explicit_log_dir"] = str(tmp_path)
    cfg["model"]["tokenizer_path"] = str(tokenizer_path)
    codec_cfg = cfg["model"]["codec_config"]
    codec_cfg.update(latent_size=16, base_hidden_size=16, num_quantizers=4, codebook_size=16)
    tts_cfg = cfg["model"]["tts_config"]
    tts_cfg.update(latent_size=16, num_quantizers=4, codebook_size=16)
    for backbone_cfg in (tts_cfg["backbone_config"], tts_cfg["cas_config"]["backbone_config"]["encoder"]):
        backbone_cfg.update(
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=16,
            vocab_size=len(vocab),
        )
    tts_cfg["mog_head_config"].update(intermediate_size=128, low_rank=8, num_predictions=16)
    return DuplexEARTTS(cfg).eval()


@pytest.fixture(scope="module")
def dataset(model):
    return DuplexEARTTSDataset(
        model.tokenizer,
        add_text_bos_and_eos_in_each_turn=True,
        add_audio_prompt=True,
        audio_prompt_duration=3.0,
        frame_length=0.08,
        source_sample_rate=22050,
        target_sample_rate=22050,
        input_roles=["user", "User"],
        output_roles=["agent", "Assistant", "assistant", "Agent"],
    )


@pytest.fixture(scope="module")
def training_cutset_batch(cuda_default_device):
    cut = dummy_cut(0, recording=dummy_recording(0, with_data=True, duration=1.0, sampling_rate=22050))
    cut.target_audio = dummy_recording(1, with_data=True, duration=1.0, sampling_rate=22050)
    cut.supervisions = [
        SupervisionSegment(
            id=cut.id,
            recording_id=cut.recording_id,
            start=0,
            duration=0.1,
            text='hi',
            speaker="user",
        ),
        SupervisionSegment(
            id=cut.id,
            recording_id=cut.recording_id,
            start=0.3,
            duration=0.1,
            text='hello',
            speaker="assistant",
        ),
        SupervisionSegment(
            id=cut.id,
            recording_id=cut.recording_id,
            start=0.5,
            duration=0.1,
            text='ok',
            speaker="user",
        ),
        SupervisionSegment(
            id=cut.id,
            recording_id=cut.recording_id,
            start=0.6,
            duration=0.1,
            text='okay',
            speaker="assistant",
        ),
    ]
    return CutSet([cut])


@pytest.mark.gpu
def test_eartts_dataset(dataset, training_cutset_batch):
    batch = dataset[training_cutset_batch]
    expected_keys = {
        "sample_id",
        "non_prompt_mask",
        "prompt_lens",
        "aligned_attention_mask",
        "aligned_position_ids",
        "source_audio",
        "source_audio_lens",
        "target_audio",
        "target_audio_lens",
        "target_text_tokens",
        "target_token_lens",
        "source_tokens",
        "source_token_lens",
        "target_texts",
        "audio_prompt",
        "audio_prompt_lens",
        "task",
    }

    for key in expected_keys:
        assert key in batch, f"Missing key: {key}"

    tensor_keys = [
        "non_prompt_mask",
        "aligned_attention_mask",
        "aligned_position_ids",
        "source_audio",
        "source_audio_lens",
        "target_audio",
        "target_audio_lens",
        "target_text_tokens",
        "target_token_lens",
        "source_tokens",
        "source_token_lens",
        "audio_prompt",
        "audio_prompt_lens",
    ]

    for key in tensor_keys:
        assert torch.is_tensor(batch[key]), f"{key} must be a tensor"

    # Check target text consistency
    assert batch["target_texts"] == ["hello okay"]
    assert batch["source_tokens"].tolist() == [
        [
            2,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            2,
            1,
            2,
            12,
            12,
            12,
            12,
            1,
            1662,
            2,
            12,
            12,
            12,
            12,
        ]
    ]

    assert batch["target_text_tokens"].tolist() == [
        [
            2,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            12,
            2,
            12,
            12,
            12,
            12,
            1,
            2,
            12,
            12,
            1,
            2,
            1417,
            12,
            12,
        ]
    ]

    # Check task
    assert batch["task"] == ["s2s_duplex"]


# test extra functions inside of eartts dataset
@pytest.mark.gpu
def test_add_speech_delay():
    source_audio = torch.ones(1, 16000)
    target_audio = torch.ones(1, 22050)

    source_lens = torch.tensor([16000])
    target_lens = torch.tensor([22050])

    num_delays = 2

    # samples per frame (float → int handled explicitly)
    target_samples_per_frame = source_audio.size(1) / 12.5
    source_samples_per_frame = target_audio.size(1) / 12.5

    expected_extra_src_size = int(source_samples_per_frame * num_delays)
    expected_extra_tgt_size = int(target_samples_per_frame * num_delays)

    out_src, out_src_lens, out_tgt, out_tgt_lens = add_speech_delay(
        source_audio=source_audio,
        source_audio_lens=source_lens,
        target_audio=target_audio,
        target_audio_lens=target_lens,
        num_delay_speech_tokens=num_delays,
        target_samples_per_frame=target_samples_per_frame,
        source_samples_per_frame=source_samples_per_frame,
    )

    # --------------------------------------------------
    # Shape & length bookkeeping
    # --------------------------------------------------
    assert out_src.shape == (1, source_audio.size(1) + expected_extra_src_size)
    assert out_tgt.shape == (1, target_audio.size(1) + expected_extra_tgt_size)
    assert out_src_lens.item() == source_lens.item() + expected_extra_src_size
    assert out_tgt_lens.item() == target_lens.item() + expected_extra_tgt_size

    # --------------------------------------------------
    # Padding direction & content
    # --------------------------------------------------
    # Target audio is left-padded
    assert torch.all(out_tgt[:, :expected_extra_tgt_size] == 0)
    assert torch.all(out_tgt[:, expected_extra_tgt_size:] == 1)

    # Source audio is right-padded
    assert torch.all(out_src[:, : source_audio.size(1)] == 1)
    assert torch.all(out_src[:, source_audio.size(1) :] == 0)


@pytest.mark.gpu
def test_sample_audio_segments_repeat():
    cases = [
        # (audio, lens, n_sample, expected_when_sample_false)
        (
            torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]]),
            torch.tensor([5]),
            3,
            torch.tensor([[1.0, 2.0, 3.0]]),
        ),
        (
            torch.tensor([[1.0, 2.0]]),
            torch.tensor([2]),
            5,
            torch.tensor([[1.0, 2.0, 1.0, 2.0, 1.0]]),
        ),
        (
            torch.zeros(1, 10),
            torch.tensor([0]),
            4,
            torch.zeros(1, 4),
        ),
    ]

    for prompt_audio, prompt_audio_lens, n_sample, expected in cases:
        # --------------------------------------------------
        # sample=False → deterministic + sequence check
        # --------------------------------------------------
        out = sample_audio_segments_repeat(
            prompt_audio,
            prompt_audio_lens,
            n_sample=n_sample,
            sample=False,
        )

        assert out.shape == expected.shape
        assert torch.equal(out, expected)

        # --------------------------------------------------
        # sample=True → stochastic, shape only
        # --------------------------------------------------
        out = sample_audio_segments_repeat(
            prompt_audio,
            prompt_audio_lens,
            n_sample=n_sample,
            sample=True,
        )

        assert out.shape == expected.shape


@pytest.mark.gpu
def test_eartts_training_step(model, dataset, training_cutset_batch):
    model.train()
    model.on_train_epoch_start()
    batch = dataset[training_cutset_batch]
    batch = move_data_to_device(batch, device=model.device)
    results = model.training_step(batch, batch_idx=0)
    assert torch.is_tensor(results["loss"])
    assert not torch.isnan(results["loss"])
    assert results["loss"] > 0


@pytest.mark.gpu
def test_eartts_validation_step(model, dataset, training_cutset_batch):
    model.eval()
    model.on_validation_epoch_start()
    batch = dataset[training_cutset_batch]
    batch = move_data_to_device(batch, device=model.device)
    results = model.validation_step({"dummy_val_set": batch}, batch_idx=0)
    assert results is None  # no return value


@pytest.mark.gpu
def test_eartts_offline_generation(model):
    model.eval()
    # generate random subword_ids
    subword_ids = torch.ones(2, 10).long()

    # set init inputs and get it
    model.set_init_inputs(
        speaker_audio=torch.randn(1, 22050),
        speaker_audio_lens=torch.tensor([22050]),
    )
    init_inputs = model.get_init_inputs(B=subword_ids.size(0))
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    gen_audio, gen_audio_len = model.offline_inference(
        next_subword_ids=subword_ids,
        init_inputs=init_inputs,
    )
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    gen_audio_inc, gen_audio_len_inc = model.offline_inference(
        next_subword_ids=subword_ids, init_inputs=init_inputs, incremental_audio_decoding=True
    )

    assert torch.equal(
        gen_audio_len, gen_audio_len_inc
    ), "Audio lengths differ between incremental and non-incremental decoding."

    # compare waveform
    torch.testing.assert_close(
        gen_audio,
        gen_audio_inc,
        atol=1e-1,
        rtol=0,
    )

    assert gen_audio.shape == (2, 17640)
    assert gen_audio_len[0] == gen_audio.size(-1)
    assert gen_audio.dtype == torch.float32


def test_set_init_inputs_takes_the_batch_system_prompts_and_rejects_different_ones(model, monkeypatch):
    """A list with one prompt per row behaves like the string; different prompts in one batch fail loudly."""
    model.eval()
    monkeypatch.setitem(model.cfg, "use_system_prompt", True)
    speaker_audio = torch.randn(2, 22050)
    speaker_audio_lens = torch.tensor([22050, 22050])

    model.set_init_inputs(
        speaker_audio=speaker_audio, speaker_audio_lens=speaker_audio_lens, system_prompt="Speak slowly."
    )
    from_string = model.get_init_inputs(B=2)
    model.set_init_inputs(
        speaker_audio=speaker_audio,
        speaker_audio_lens=speaker_audio_lens,
        system_prompt=["Speak slowly.", "Speak slowly."],
    )
    from_list = model.get_init_inputs(B=2)
    assert from_list.keys() == from_string.keys()
    for key, value in from_string.items():
        assert (value is None and from_list[key] is None) or torch.equal(from_list[key], value)

    with pytest.raises(ValueError, match="different system prompts"):
        model.set_init_inputs(
            speaker_audio=speaker_audio,
            speaker_audio_lens=speaker_audio_lens,
            system_prompt=["Speak slowly.", "Shout."],
        )


@pytest.mark.parametrize("prompts", [["Speak slowly.", "Shout."], ["Speak slowly.", "Speak slowly."], None])
def test_evaluation_forwards_every_rows_system_prompt_to_the_initializer(prompts):
    """run_evaluation_one_batch hands the whole batch's prompts to set_init_inputs, which checks their agreement."""

    class InitReached(Exception):
        pass

    def capture_init(**kwargs):
        assert kwargs["system_prompt"] == prompts
        raise InitReached

    probe = SimpleNamespace(
        prepare_inputs=lambda batch: {},
        get_teacher_force_inference_audio=lambda batch: (None, None),
        set_init_inputs=capture_init,
    )
    batch = {
        "audio_prompt": torch.zeros(2, 1),
        "audio_prompt_lens": torch.ones(2, dtype=torch.long),
        "system_prompts_raw": prompts,
    }
    with pytest.raises(InitReached):
        DuplexEARTTS.run_evaluation_one_batch(probe, "val", batch)


@pytest.mark.parametrize("lens_on_cpu", [False, True])
@pytest.mark.parametrize("incremental_audio_decoding", [False, True])
def test_eartts_offline_generation_audio_len_of_a_short_row_matches_the_row_alone(
    model, incremental_audio_decoding, lens_on_cpu
):
    """A row with fewer text tokens than the batch width gets the audio length of the row generated alone."""
    model.eval()
    subword_ids = torch.ones(2, 10).long()
    subword_lens = torch.tensor([10, 4], device="cpu" if lens_on_cpu else None)

    model.set_init_inputs(
        speaker_audio=torch.randn(1, 22050),
        speaker_audio_lens=torch.tensor([22050]),
    )
    _, batched_lens = model.offline_inference(
        next_subword_ids=subword_ids,
        next_subword_lens=subword_lens,
        init_inputs=model.get_init_inputs(B=2),
        incremental_audio_decoding=incremental_audio_decoding,
    )
    _, short_alone_lens = model.offline_inference(
        next_subword_ids=subword_ids[1:, :4],
        init_inputs=model.get_init_inputs(B=1),
        incremental_audio_decoding=incremental_audio_decoding,
    )

    assert batched_lens.tolist() == [10 * 1764, 4 * 1764]
    assert batched_lens[1] == short_alone_lens[0]
    assert batched_lens.device == short_alone_lens.device


@pytest.mark.parametrize("subword_lens", [[[10], [4]], [10, 11]], ids=["shape", "range"])
def test_eartts_offline_generation_rejects_malformed_text_lengths(model, subword_lens):
    model.eval()
    model.set_init_inputs(
        speaker_audio=torch.randn(1, 22050),
        speaker_audio_lens=torch.tensor([22050]),
    )
    with pytest.raises(ValueError, match="next_subword_lens"):
        model.offline_inference(
            next_subword_ids=torch.ones(2, 10).long(),
            next_subword_lens=torch.tensor(subword_lens),
            init_inputs=model.get_init_inputs(B=2),
        )


@pytest.mark.gpu
@pytest.mark.parametrize("num_delay_speech_tokens", [0, 2])
def test_eartts_evaluation_scores_each_row_on_its_own_audio_length(small_model, num_delay_speech_tokens):
    """run_evaluation_one_batch scores each row on its own codec frames after the prompt, as the row alone."""
    model = small_model
    dataset = DuplexEARTTSDataset(
        model.tokenizer,
        add_text_bos_and_eos_in_each_turn=True,
        add_audio_prompt=True,
        audio_prompt_duration=3.0,
        frame_length=0.08,
        source_sample_rate=22050,
        target_sample_rate=22050,
        input_roles=["user", "User"],
        output_roles=["agent", "Assistant", "assistant", "Agent"],
        num_delay_speech_tokens=num_delay_speech_tokens,
    )
    cuts = []
    for idx, duration in enumerate((1.0, 0.6)):
        cut = dummy_cut(
            idx,
            duration=duration,
            recording=dummy_recording(idx, with_data=True, duration=duration, sampling_rate=22050),
        )
        cut.target_audio = dummy_recording(idx + 10, with_data=True, duration=duration, sampling_rate=22050)
        cut.supervisions = [
            SupervisionSegment(
                id=cut.id, recording_id=cut.recording_id, start=0, duration=0.1, text='hi', speaker="user"
            ),
            SupervisionSegment(
                id=cut.id, recording_id=cut.recording_id, start=0.3, duration=0.1, text='hello', speaker="assistant"
            ),
        ]
        cuts.append(cut)
    batch = move_data_to_device(dataset[CutSet(cuts)], device=model.device)
    assert batch["target_token_lens"][0] > batch["target_token_lens"][1]

    # Check the scoring inputs, not pretrained ASR or speaker-model quality.
    seen = {}

    def spy(**kwargs) -> list[str]:
        seen.update(kwargs)
        return ["hello"] * len(kwargs["pred_audio_lens"])

    model.asr_bleu = Mock()
    model.asr_bleu.asr.transcribe.side_effect = lambda audios, **kwargs: [
        SimpleNamespace(text="hello") for _ in audios
    ]
    model.asr_bleu.update.side_effect = spy
    model.intelligibility = Mock()
    model.secs = Mock()
    model.results_logger = Mock()
    model.run_evaluation_one_batch("dummy_val_set", batch)
    batched_lens = seen["pred_audio_lens"].tolist()

    # the codec frames of each row's target audio (speech delay included, rounded up to a frame), minus the prompt
    frames = -(-batch["target_audio_lens"] // model.target_samples_per_frame)
    expected = frames - torch.as_tensor(batch["prompt_lens"], device=model.device)
    assert (
        batched_lens == (expected * model.target_samples_per_frame / model.target_sample_rate * 16000).long().tolist()
    )
    for row, cut in enumerate(cuts):
        model.run_evaluation_one_batch(
            "dummy_val_set", move_data_to_device(dataset[CutSet([cut])], device=model.device)
        )
        assert seen["pred_audio_lens"].tolist() == [batched_lens[row]]
