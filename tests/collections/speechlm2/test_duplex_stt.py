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
from nemo.collections.speechlm2.data import DuplexSTTDataset
from nemo.collections.speechlm2.models import DuplexSTTModel

# Run on CUDA when available, without leaking the default device to other test modules (see conftest.py).
pytestmark = pytest.mark.usefixtures("cuda_default_device")


def create_model(
    pretrained_llm,
    log_dir,
    predict_user_text=False,
    force_use_noise_augmentation=False,
    old_noise_prob=0.0,
    old_noise_min_snr=0.0,
    old_noise_max_snr=0.0,
):
    """Helper function to create a model with configurable settings."""
    cfg = {
        "model": {
            "pretrained_llm": pretrained_llm,
            "pretrained_weights": False,
            "trust_remote_code": True,
            "audio_loss_weight": 1,
            "text_loss_weight": 3,
            "source_sample_rate": 16000,
            "validation_save_path": str(log_dir),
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
            "explicit_log_dir": str(log_dir),
        },
    }
    model = DuplexSTTModel(cfg["model"])
    if torch.cuda.is_available():
        model.to("cuda")
    return model


@pytest.fixture(scope="module")
def model(cuda_default_device, speechlm2_tiny_llama_checkpoint, tmp_path_factory):
    return create_model(
        pretrained_llm=speechlm2_tiny_llama_checkpoint,
        log_dir=tmp_path_factory.mktemp("duplex_stt_logs"),
        predict_user_text=False,
    )


@pytest.fixture(scope="module")
def dataset(speechlm2_tiny_llama_checkpoint):
    tokenizer = AutoTokenizer(speechlm2_tiny_llama_checkpoint, use_fast=True)
    return DuplexSTTDataset(
        tokenizer,
        frame_length=0.08,
        source_sample_rate=16000,
        input_roles=["user"],
        output_roles=["assistant"],
    )


@pytest.fixture(scope="module")
def training_cutset_batch(cuda_default_device):
    cut = dummy_cut(0, recording=dummy_recording(0, with_data=True))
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
            duration=0.4,
            text='okay',
            speaker="assistant",
        ),
    ]
    return CutSet([cut])


@pytest.mark.gpu
def test_stt_training_step(model, dataset, training_cutset_batch):
    model.on_train_epoch_start()
    batch = dataset[training_cutset_batch]
    batch = move_data_to_device(batch, device=model.device)
    results = model.training_step(batch, batch_idx=0)
    assert torch.is_tensor(results["loss"])
    assert not torch.isnan(results["loss"])
    assert results["loss"] > 0


@pytest.fixture(scope="module")
def model_with_asr(cuda_default_device, speechlm2_tiny_llama_checkpoint, tmp_path_factory):
    """Model fixture with ASR head enabled."""
    return create_model(
        pretrained_llm=speechlm2_tiny_llama_checkpoint,
        log_dir=tmp_path_factory.mktemp("duplex_stt_asr_logs"),
        predict_user_text=True,
    )


@pytest.fixture(scope="function")
def model_with_noise(speechlm2_tiny_llama_checkpoint, tmp_path):
    """Model fixture with noise augmentation enabled."""
    model = create_model(
        pretrained_llm=speechlm2_tiny_llama_checkpoint,
        log_dir=tmp_path,
        force_use_noise_augmentation=True,
        old_noise_prob=0.9,
        old_noise_min_snr=5.0,
        old_noise_max_snr=15.0,
    )
    return model


@pytest.fixture(scope="function")
def model_with_asr_and_noise(speechlm2_tiny_llama_checkpoint, tmp_path):
    """Model fixture with both ASR head and noise augmentation enabled."""
    model = create_model(
        pretrained_llm=speechlm2_tiny_llama_checkpoint,
        log_dir=tmp_path,
        predict_user_text=True,
        force_use_noise_augmentation=True,
        old_noise_prob=0.9,
        old_noise_min_snr=5.0,
        old_noise_max_snr=15.0,
    )
    return model


@pytest.mark.gpu
def test_stt_training_step_with_asr(model_with_asr, dataset, training_cutset_batch):
    model_with_asr.on_train_epoch_start()
    batch = dataset[training_cutset_batch]
    batch = move_data_to_device(batch, device=model_with_asr.device)
    results = model_with_asr.training_step(batch, batch_idx=0)
    assert torch.is_tensor(results["loss"])
    assert not torch.isnan(results["loss"])
    assert results["loss"] > 0

    assert "asr_loss" in results
    assert torch.is_tensor(results["asr_loss"])
    assert not torch.isnan(results["asr_loss"])
    assert results["asr_loss"] >= 0


@pytest.mark.gpu
def test_stt_training_step_with_noise(model_with_asr_and_noise, dataset, training_cutset_batch):
    model_with_asr_and_noise.on_train_epoch_start()
    batch = dataset[training_cutset_batch]
    batch = move_data_to_device(batch, device=model_with_asr_and_noise.device)
    results = model_with_asr_and_noise.training_step(batch, batch_idx=0)
    assert torch.is_tensor(results["loss"])
    assert not torch.isnan(results["loss"])
    assert results["loss"] > 0

    assert "asr_loss" in results
    assert torch.is_tensor(results["asr_loss"])
    assert not torch.isnan(results["asr_loss"])
    assert results["asr_loss"] >= 0


@pytest.mark.gpu
def test_stt_validation_step(model, dataset, training_cutset_batch):
    model.on_validation_epoch_start()
    batch = dataset[training_cutset_batch]
    batch = move_data_to_device(batch, device=model.device)
    results = model.validation_step({"dummy_val_set": batch}, batch_idx=0)
    assert results is None  # no return value


@pytest.mark.gpu
def test_stt_offline_generation(model):
    # 16000 samples == 1 second == 12.5 frames ~= 14 frames after encoder padding
    ans = model.streaming_inference.offline_inference(
        input_signal=torch.randn(1, 16000, device=model.device),
        input_signal_lens=torch.tensor([16000], device=model.device),
    )

    assert ans.keys() == {
        'text',
        'src_text',
        'tokens_text_src',
        'tokens_text',
        'tokens_len',
        'source_audio',
        'source_audio_len',
    }

    assert isinstance(ans["text"], list)
    assert isinstance(ans["text"][0], str)

    gen_text = ans["tokens_text"]
    assert gen_text.shape == (1, 14)
    assert gen_text.dtype == torch.long
    assert (gen_text >= 0).all()
    assert (gen_text < model.text_vocab_size).all()


@pytest.mark.gpu
def test_stt_offline_generation_with_asr(model_with_asr):
    """Test offline generation with ASR head enabled for user text prediction."""
    # 16000 samples == 1 second == 12.5 frames ~= 14 frames after encoder padding
    ans = model_with_asr.streaming_inference.offline_inference(
        input_signal=torch.randn(1, 16000, device=model_with_asr.device),
        input_signal_lens=torch.tensor([16000], device=model_with_asr.device),
    )

    # Verify all expected output keys are present
    assert ans.keys() == {
        'text',
        'src_text',
        'tokens_text_src',
        'tokens_text',
        'tokens_len',
        'source_audio',
        'source_audio_len',
    }

    # Verify agent text output
    assert isinstance(ans["text"], list)
    assert isinstance(ans["text"][0], str)

    # Verify user text (ASR) output
    assert isinstance(ans["src_text"], list)
    assert isinstance(ans["src_text"][0], str)

    # Verify generated text tokens
    gen_text = ans["tokens_text"]
    assert gen_text.shape == (1, 14)
    assert gen_text.dtype == torch.long
    assert (gen_text >= 0).all()
    assert (gen_text < model_with_asr.text_vocab_size).all()

    # Verify ASR tokens
    asr_tokens = ans["tokens_text_src"]
    assert asr_tokens.shape[0] == 1  # batch size
    assert asr_tokens.dtype == torch.long
    assert (asr_tokens >= 0).all()
    assert (asr_tokens < model_with_asr.text_vocab_size).all()


@pytest.mark.gpu
def test_stt_offline_generation_mixed_prompt_batch_matches_single_rows(model_with_asr):
    """Each row of a batch where only some rows carry a prompt decodes like the row alone."""
    model = model_with_asr.eval()
    torch.manual_seed(0)
    audio = torch.randn(2, 16000, device=model.device)
    audio_lens = torch.tensor([16000, 16000], device=model.device)
    prompt_tokens = torch.tensor([[0, 0, 0, 0], [5, 6, 7, 8]], device=model.device)
    prompt_token_lens = torch.tensor([0, 4], device=model.device)

    inference = model.streaming_inference
    batched = inference.offline_inference(
        audio, audio_lens, prompt_tokens=prompt_tokens, prompt_token_lens=prompt_token_lens
    )
    without_prompt = inference.offline_inference(audio[:1], audio_lens[:1])
    with_prompt = inference.offline_inference(
        audio[1:], audio_lens[1:], prompt_tokens=prompt_tokens[1:], prompt_token_lens=prompt_token_lens[1:]
    )

    for row, alone in ((0, without_prompt), (1, with_prompt)):
        length = alone["tokens_len"][0]
        assert batched["tokens_len"][row] == length
        assert torch.equal(batched["tokens_text"][row, :length], alone["tokens_text"][0, :length])
        assert torch.equal(batched["tokens_text_src"][row, :length], alone["tokens_text_src"][0, :length])


@pytest.mark.gpu
def test_trailing_pad_loss_scale_is_masked(dataset, training_cutset_batch, speechlm2_tiny_llama_checkpoint, tmp_path):
    """Test that trailing pad positions (from batching) have loss_scale=0 when token_loss_weight is set."""
    model = create_model(
        pretrained_llm=speechlm2_tiny_llama_checkpoint,
        log_dir=tmp_path,
        predict_user_text=True,
    )
    # Enable token_loss_weight with non-zero pad weight
    model.cfg["token_loss_weight"] = {"pad": 1.0, "bos": 10.0, "eos": 5.0, "text": 5.0}
    model.cfg["mask_sequence_loss"] = True
    if torch.cuda.is_available():
        model.to("cuda")

    batch = dataset[training_cutset_batch]
    batch = move_data_to_device(batch, device=model.device)
    inputs = model.prepare_inputs(batch["audio_data"])

    loss_scale = inputs["loss_scale"]  # (B, T, 1)
    asr_loss_scale = inputs["asr_loss_scale"]  # (B, T, 1)
    seq_mask = inputs["seq_mask"]  # (B, T, 1)
    target_token_lens = batch["audio_data"]["target_token_lens"]

    for i in range(target_token_lens.size(0)):
        end_idx = target_token_lens[i]
        # Trailing positions (after target_token_lens) must have loss_scale=0
        assert (loss_scale[i, end_idx:, :] == 0).all(), f"Batch {i}: loss_scale not zero after position {end_idx}"
        assert (
            asr_loss_scale[i, end_idx:, :] == 0
        ).all(), f"Batch {i}: asr_loss_scale not zero after position {end_idx}"
        # In-sequence positions should have non-zero loss_scale
        assert (loss_scale[i, :end_idx, :] > 0).any(), f"Batch {i}: loss_scale all zero before position {end_idx}"
