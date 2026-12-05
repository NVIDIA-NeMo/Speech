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
from transformers import GenerationConfig

from nemo.collections.common.data.lhotse import NeMoMultimodalConversation
from nemo.collections.common.data.lhotse.text_adapters import AudioTurn, TextTurn
from nemo.collections.common.data.utils import move_data_to_device
from nemo.collections.common.prompts import PromptFormatter
from nemo.collections.speechlm2.data import SALMDataset
from nemo.collections.speechlm2.models.salm_asr_decoder import SALMWithAsrDecoder
from tests.collections.speechlm2._salm_test_utils import create_salm_asr_checkpoints

# Run on CUDA when available, without leaking the default device to other test modules (see conftest.py).
pytestmark = pytest.mark.usefixtures("cuda_default_device")

AUDIO_LOCATOR_TAG = "<|audioplaceholder|>"
PROMPT = "llama2"


@pytest.fixture(scope="module")
def model(cuda_default_device, tmp_path_factory, test_data_dir):
    checkpoint_dir = tmp_path_factory.mktemp("salm_asr_decoder_multilayer")
    llm_path, asr_path = create_salm_asr_checkpoints(checkpoint_dir, test_data_dir, asr_num_layers=5)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(0)
        model = SALMWithAsrDecoder(
            {
                "pretrained_llm": str(llm_path),
                "pretrained_asr": str(asr_path),
                "pretrained_weights": True,
                "prompt_format": PROMPT,
                "audio_locator_tag": AUDIO_LOCATOR_TAG,
                "perception": {
                    "target": "nemo.collections.speechlm2.modules.perception.AudioTranscriptionPerceptionModule",
                    "output_dim": 32,
                    "modality_adapter": {
                        "_target_": "nemo.collections.speechlm2.modules.perception.MultiLayerProjectionConnector",
                        "target_layer_ids": [0, 1, 2, 3],
                        "input_dim": 8,
                        "output_dim": 32,
                    },
                },
                "optimizer": {"_target_": "torch.optim.AdamW"},
            }
        )
    assert sum(p.numel() for p in model.parameters()) < 3_000_000
    assert len(model.perception.encoder.layers) == 5
    assert model.perception.encoder_multilayer.layer_idx_list == [0, 1, 2, 3]
    assert model.perception.encoder_multilayer.include_final_output
    assert model.perception.modality_adapter.proj.in_features == 8 * 5
    if torch.cuda.is_available():
        model.to("cuda")
    return model


@pytest.fixture(scope="module")
def dataset(model):
    return SALMDataset(model.tokenizer)


@pytest.fixture(scope="module")
def prompt_formatter(model):
    return PromptFormatter.resolve(PROMPT)(model.tokenizer)


@pytest.fixture(scope="module")
def training_cutset_batch(cuda_default_device):
    cut = dummy_cut(0, recording=dummy_recording(0, with_data=True))
    cut.supervisions = [
        SupervisionSegment(
            id=cut.id, recording_id=cut.recording_id, start=0, duration=1.0, text='Some text transcription.'
        )
    ]
    return CutSet(
        [
            NeMoMultimodalConversation(
                id="example-0",
                turns=[
                    TextTurn(role="user", value="Repeat after me:"),
                    AudioTurn(role="user", cut=cut, audio_locator_tag=AUDIO_LOCATOR_TAG),
                    TextTurn(role="assistant", value=cut.supervisions[0].text),
                ],
                token_equivalent_duration=0.08,
            )
        ]
    )


@pytest.mark.gpu
def test_salm_dataset(dataset, prompt_formatter, training_cutset_batch):
    # This first step pre-tokenizes the examples, usually handled within `get_lhotse_dataloder_from_config`.
    training_cutset_batch = training_cutset_batch.map(lambda c: c.apply_prompt_format(prompt_formatter), apply_fn=None)
    # fmt: off
    tokenized = training_cutset_batch[0].input_ids
    assert (
        prompt_formatter.tokenizer.tokenizer.decode(tokenized) ==
        f"<s> [INST] Repeat after me: {AUDIO_LOCATOR_TAG} [/INST] Some text transcription. </s>"
    )
    # fmt: on
    batch = dataset[training_cutset_batch]
    for key in ("audios", "audio_lens", "input_ids", "loss_mask"):
        assert key in batch
        assert torch.is_tensor(batch[key])


@pytest.mark.gpu
def test_salm_multilayer_features_and_projection_gradients(model):
    perception = model.perception
    training = perception.training
    perception.eval()
    perception.zero_grad(set_to_none=True)
    observed = []

    def record_layer(module, inputs, output):
        observed.append(output.transpose(1, 2).detach().clone())

    handles = [layer.register_forward_hook(record_layer) for layer in perception.encoder.layers[:4]]
    try:
        signal = torch.randn(2, 8, 64, device=model.device)
        signal_lengths = torch.tensor([64, 48], device=model.device)
        features, lengths = perception.forward_encoder(processed_signal=signal, processed_signal_length=signal_lengths)
        assert len(features) == len(lengths) == 5
        assert len(observed) == 4
        for feature, expected in zip(features[:4], observed):
            torch.testing.assert_close(feature, expected)
        for handle in handles:
            handle.remove()
        with torch.no_grad():
            final_features, final_lengths = perception.encoder(audio_signal=signal, length=signal_lengths)
        torch.testing.assert_close(features[-1], final_features)
        assert torch.equal(lengths[-1], final_lengths)
        assert all(feature.shape[:2] == (2, 8) for feature in features)
        assert all(torch.equal(length, lengths[-1]) for length in lengths)
        adapter = perception.modality_adapter
        projected, projected_lengths = adapter(features, lengths)
        assert projected.shape == (2, 32, features[0].shape[-1])
        assert torch.equal(projected_lengths, lengths[0])
        projected.square().mean().backward()
        gradient = adapter.proj.weight.grad.reshape(32, 5, 8)
        assert torch.isfinite(gradient).all()
        assert (gradient.abs().sum(dim=(0, 2)) > 0).all()
        for layer in perception.encoder.layers:
            gradients = [parameter.grad for parameter in layer.parameters() if parameter.grad is not None]
            assert gradients
            assert all(torch.isfinite(gradient).all() for gradient in gradients)
            assert sum(gradient.abs().sum() for gradient in gradients) > 0
    finally:
        for handle in handles:
            handle.remove()
        perception.train(training)
        perception.zero_grad(set_to_none=True)


@pytest.mark.gpu
def test_salm_training_step(model, dataset, prompt_formatter, training_cutset_batch):
    training_cutset_batch = training_cutset_batch.map(lambda c: c.apply_prompt_format(prompt_formatter), apply_fn=None)
    batch = dataset[training_cutset_batch]
    batch = move_data_to_device(batch, device=model.device)
    results = model.training_step(batch, batch_idx=0)
    assert torch.is_tensor(results["loss"])
    assert not torch.isnan(results["loss"])
    assert torch.isfinite(results["loss"])
    assert results["loss"] > 0


@pytest.mark.gpu
def test_salm_validation_step(model, dataset, prompt_formatter, training_cutset_batch):
    model.on_validation_epoch_start()
    training_cutset_batch = training_cutset_batch.map(lambda c: c.apply_prompt_format(prompt_formatter), apply_fn=None)
    batch = dataset[training_cutset_batch]
    batch = move_data_to_device(batch, device=model.device)
    results = model.validation_step({"dummy_val_set": batch}, batch_idx=0)
    assert results is None
    (loss,) = model._partial_val_losses["dummy_val_set"]
    (accuracy,) = model._partial_accuracies["dummy_val_set"]
    assert torch.isfinite(loss) and loss > 0
    assert torch.isfinite(accuracy) and 0 <= accuracy <= 1


@pytest.mark.gpu
def test_salm_generation(model):
    answer = model.generate(
        prompts=[
            [
                {"role": "user", "slots": {"message": f"Repeat after me: {AUDIO_LOCATOR_TAG}"}},
            ]
        ],
        audios=torch.randn(1, 16000),
        audio_lens=torch.tensor([16000]),
        max_new_tokens=4,
    )
    assert answer.shape == (1, 4)
    assert answer.dtype == torch.long
    assert (answer >= 0).all()
    assert (answer < model.text_vocab_size).all()


@pytest.mark.gpu
def test_salm_generation_audios_via_prompt(model, tmp_path):
    audio_path = tmp_path / "audio.wav"
    dummy_cut(0, with_data=True).save_audio(audio_path)

    answer = model.generate(
        prompts=[
            [{"role": "user", "content": f"Repeat after me: {AUDIO_LOCATOR_TAG}", "audio": [audio_path]}],
            [
                {
                    "role": "user",
                    "content": f"Repeat after me: {AUDIO_LOCATOR_TAG} and {AUDIO_LOCATOR_TAG}",
                    "audio": [audio_path, audio_path],
                }
            ],
        ],
        generation_config=GenerationConfig(max_new_tokens=4),
    )
    assert answer.shape == (2, 4)
    assert answer.dtype == torch.long
    assert (answer >= 0).all()
    assert (answer < model.text_vocab_size).all()


@pytest.mark.gpu
def test_salm_generation_prompts_as_tensor(model):
    answer = model.generate(
        prompts=torch.tensor([[1, 2, 3, 4, 5, 6, 7, model.audio_locator_tag_id]]),
        audios=torch.randn(1, 16000),
        audio_lens=torch.tensor([16000]),
        max_new_tokens=4,
    )
    assert answer.shape == (1, 4)
    assert answer.dtype == torch.long
    assert (answer >= 0).all()
    assert (answer < model.text_vocab_size).all()
