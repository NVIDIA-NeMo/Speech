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

import pytest
import torch
from lhotse import CutSet, SupervisionSegment
from lhotse.testing.dummies import dummy_cut, dummy_recording

from nemo.collections.common.data.utils import move_data_to_device
from nemo.collections.common.tokenizers import AutoTokenizer
from nemo.collections.speechlm2 import DuplexSTTDataset
from nemo.collections.speechlm2.models import NemotronVoiceChat

# Run on CUDA when available, without leaking the default device to other test modules (see conftest.py).
pytestmark = pytest.mark.usefixtures("cuda_default_device")


# STT sampling rate
source_sample_rate = 16000
# TTS sampling rate
target_sample_rate = 22050


def create_model(
    pretrained_llm,
    scoring_asr,
    log_dir,
    predict_user_text=False,
    force_use_noise_augmentation=False,
    old_noise_prob=0.0,
    old_noise_min_snr=0.0,
    old_noise_max_snr=0.0,
):
    """Helper function to create a model with configurable settings."""
    tts_vocab_size = AutoTokenizer(
        pretrained_llm,
        use_fast=True,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<SPECIAL_12>",
    ).vocab_size

    test_stt_cfg = {
        "model": {
            "pretrained_llm": pretrained_llm,
            "pretrained_weights": False,
            "audio_loss_weight": 1,
            "text_loss_weight": 3,
            "source_sample_rate": source_sample_rate,
            "validation_save_path": str(log_dir / "stt_logs"),
            "perception": {
                "_target_": "nemo.collections.speechlm2.modules.perception.AudioPerceptionModule",
                "preprocessor": {
                    "_target_": "nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
                    "features": 16,
                    "n_fft": 256,
                    "window_size": 0.016,
                    "window_stride": 0.01,
                    "dither": 0.0,
                },
                "encoder": {
                    "_target_": "nemo.collections.asr.modules.ConformerEncoder",
                    "feat_in": 16,
                    "d_model": 32,
                    "n_heads": 4,
                    "n_layers": 1,
                    "ff_expansion_factor": 2,
                    "conv_kernel_size": 3,
                    "subsampling_conv_channels": 16,
                    "subsampling_factor": 8,
                    "use_triton": False,
                },
                "modality_adapter": {
                    "_target_": "nemo.collections.speechlm2.modules.perception.IdentityConnector",
                    "d_model": 32,
                },
                "output_dim": 32,
            },
            "predict_user_text": predict_user_text,
            "force_use_noise_augmentation": force_use_noise_augmentation,
            "old_noise_prob": old_noise_prob,
            "old_noise_min_snr": old_noise_min_snr,
            "old_noise_max_snr": old_noise_max_snr,
            "optimizer": {"_target_": "torch.optim.AdamW"},
        },
        "data": {
            "source_sample_rate": 16000,
        },
        "exp_manager": {
            "explicit_log_dir": str(log_dir / "stt_logs"),
        },
    }

    test_tts_config = {
        "model": {
            "pretrained_lm_name": pretrained_llm,
            "pretrained_ae_dir": None,
            "pretrained_tts_model": None,
            "scoring_asr": scoring_asr,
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
                "latent_size": 16,
                "n_fft": 72,
                "hop_length": 36,
                "base_hidden_size": 16,
                "channel_mult": [1, 2],
                "rates": [7, 7],
                "num_blocks": 1,
                "kernel_size": 7,
                "groups": 1,
                "codebook_size": 16,
                "num_quantizers": 4,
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
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 4,
                    "head_dim": 16,
                    "vocab_size": tts_vocab_size,
                    "attention_dropout": 0.1,
                    "use_cache": False,
                },
                "latent_size": 16,
                "codebook_size": 16,
                "num_quantizers": 4,
                "context_hidden_size": None,
                "cas_config": {
                    "backbone_type": "t5gemma",
                    "backbone_model_class": None,
                    "backbone_config_class": None,
                    "backbone_config": {
                        "is_encoder_decoder": False,
                        "encoder": {
                            "hidden_size": 64,
                            "intermediate_size": 128,
                            "num_hidden_layers": 1,
                            "num_attention_heads": 4,
                            "num_key_value_heads": 4,
                            "head_dim": 16,
                            "vocab_size": tts_vocab_size,
                            "use_cache": False,
                            "attention_dropout": 0.1,
                        },
                    },
                },
                "mog_head_config": {
                    "intermediate_size": 128,
                    "num_layers": 2,
                    "low_rank": 8,
                    "num_predictions": 16,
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
        "data": {
            "add_text_bos_and_eos_in_each_turn": True,
            "add_audio_prompt": True,
            "audio_prompt_duration": 3.0,
            "frame_length": 0.08,
            "source_sample_rate": source_sample_rate,
            "target_sample_rate": target_sample_rate,
        },
        "exp_manager": {
            "explicit_log_dir": str(log_dir / "tts_logs"),
        },
    }

    test_config = {
        "model": {
            "scoring_asr": scoring_asr,
            "stt": test_stt_cfg,
            "speech_generation": test_tts_config,
        },
        "data": {
            "frame_length": 0.08,
            "source_sample_rate": source_sample_rate,
            "target_sample_rate": target_sample_rate,
            "input_roles": ["user", "User"],
            "output_roles": ["agent", "Assistant", "assistant", "Agent"],
        },
        "exp_manager": {
            "explicit_log_dir": str(log_dir / "voicechat_logs"),
        },
    }
    model = NemotronVoiceChat(test_config)
    if torch.cuda.is_available():
        model.to("cuda")
    return model


@pytest.fixture(scope="module")
def model(
    cuda_default_device,
    speechlm2_tiny_llama_checkpoint,
    speechlm2_tiny_scoring_asr_checkpoint,
    tmp_path_factory,
):
    return create_model(
        pretrained_llm=speechlm2_tiny_llama_checkpoint,
        scoring_asr=speechlm2_tiny_scoring_asr_checkpoint,
        log_dir=tmp_path_factory.mktemp("nemotron_voicechat"),
        predict_user_text=False,
    )


@pytest.fixture(scope="module")
def dataset(speechlm2_tiny_llama_checkpoint):
    tokenizer = AutoTokenizer(speechlm2_tiny_llama_checkpoint, use_fast=True)
    return DuplexSTTDataset(
        tokenizer,
        frame_length=0.08,
        source_sample_rate=source_sample_rate,
        input_roles=["user"],
        output_roles=["assistant"],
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
def test_e2e_validation_step(model, dataset, training_cutset_batch):
    model.eval()
    model.on_validation_epoch_start()
    batch = dataset[training_cutset_batch]
    batch = move_data_to_device(batch, device=model.device)
    results = model.validation_step(
        {"dummy_val_set": batch},
        batch_idx=0,
        speaker_audio=torch.randn(1, 22050, device=model.device),
        speaker_audio_lens=torch.tensor([22050], device=model.device),
    )
    assert results is None  # no return value


@pytest.mark.gpu
def test_safetensors_load_revalidates_codec_silence_tokens(model, tmp_path, monkeypatch):
    from safetensors.torch import save_file

    tts = model.tts_model
    expected = tts.get_codec_silence_tokens().clone()
    calls = []
    monkeypatch.setattr(tts, "get_codec_silence_frame", lambda: calls.append(1) or expected)
    sentinel = torch.full_like(expected, -1).cpu()

    # A checkpoint saved before first use holds the -1 placeholder; it is recomputed on next use.
    save_file({"tts_model.codec_silence_tokens": sentinel}, tmp_path / "model.safetensors")
    model.init_from_safetensors_ckpt(str(tmp_path))
    assert calls == []
    assert torch.equal(tts.get_codec_silence_tokens(), expected)
    assert torch.equal(tts.get_codec_silence_tokens(), expected)
    assert len(calls) == 1

    # Prefixed route with valid stored tokens: they are used as-is.
    stored = (expected.cpu() + 1) % tts.audio_codec.config.codebook_size
    save_file({"codec_silence_tokens": stored}, tmp_path / "model.safetensors")
    model.init_from_safetensors_ckpt(str(tmp_path), prefix="tts_model.")
    assert torch.equal(tts.get_codec_silence_tokens(), stored.to(expected.device))
    assert len(calls) == 1
    tts.codec_silence_tokens.copy_(expected)


@pytest.mark.gpu
def test_e2s_offline_generation(model):
    model.eval()
    # 16000 samples == 1 second == 12.5 frames ~= 14 frames after encoder padding
    ans = model.offline_inference(
        input_signal=torch.randn(1, 16000, device=model.device),
        input_signal_lens=torch.tensor([16000], device=model.device),
        speaker_audio=torch.randn(1, 22050, device=model.device),
        speaker_audio_lens=torch.tensor([22050], device=model.device),
    )

    assert ans.keys() == {
        'text',
        'src_text',
        'tokens_text_src',
        'tokens_text',
        'tokens_len',
        'source_audio',
        'source_audio_len',
        "audio",
        "audio_len",
    }

    assert isinstance(ans["text"], list)
    assert isinstance(ans["text"][0], str)

    gen_text = ans["tokens_text"]
    assert gen_text.shape == (1, 14)
    assert gen_text.dtype == torch.long
    assert (gen_text >= 0).all()
    assert (gen_text < model.stt_model.text_vocab_size).all()
    # 14 tokens = 24696 audio frames
    gen_audio = ans["audio"]
    assert gen_audio.shape == (1, 24696)


@pytest.mark.parametrize("with_prompt", [False, True])
@pytest.mark.parametrize("incremental_audio_decoding", [False, True])
def test_e2s_offline_generation_audio_len_of_a_short_row_matches_the_row_alone(
    model, incremental_audio_decoding, with_prompt
):
    """The audio length of a row padded to a longer row equals the length of the row generated alone."""
    model.eval()
    torch.manual_seed(0)
    audio = torch.randn(2, 16000, device=model.device)
    audio[1, 8000:] = 0.0
    audio_lens = torch.tensor([16000, 8000], device=model.device)
    speaker_audio = torch.randn(2, 22050, device=model.device)
    speaker_audio_lens = torch.tensor([22050, 22050], device=model.device)
    if with_prompt:
        pad_id = model.stt_model.text_pad_id
        prompts = {
            "prompt_tokens": torch.tensor([[5, 6, pad_id], [5, 6, 7]], device=model.device),
            "prompt_token_lens": torch.tensor([2, 3], device=model.device),
        }
        short_prompts = {key: value[1:] for key, value in prompts.items()}
    else:
        prompts = short_prompts = {}

    batched = model.offline_inference(
        audio,
        audio_lens,
        speaker_audio=speaker_audio,
        speaker_audio_lens=speaker_audio_lens,
        incremental_audio_decoding=incremental_audio_decoding,
        **prompts,
    )
    short_alone = model.offline_inference(
        audio[1:, :8000],
        audio_lens[1:],
        speaker_audio=speaker_audio[1:],
        speaker_audio_lens=speaker_audio_lens[1:],
        incremental_audio_decoding=incremental_audio_decoding,
        **short_prompts,
    )

    assert batched["tokens_len"][1] == short_alone["tokens_len"][0]
    assert batched["audio_len"][1] == short_alone["audio_len"][0]
    assert short_alone["audio_len"][0] <= short_alone["audio"].shape[1]
