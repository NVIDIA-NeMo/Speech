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
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from lhotse import CutSet, SupervisionSegment
from lhotse.testing.dummies import dummy_cut, dummy_recording
from omegaconf import DictConfig
from tokenizers.models import BPE
from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM, LlamaTokenizer
from transformers.convert_slow_tokenizer import SentencePieceExtractor

from nemo.collections.asr.models.rnnt_bpe_models import EncDecRNNTBPEModel
from nemo.collections.common.data.lhotse import NeMoMultimodalConversation
from nemo.collections.common.data.lhotse.text_adapters import AudioTurn, TextTurn
from nemo.collections.common.data.utils import move_data_to_device
from nemo.collections.common.prompts import PromptFormatter
from nemo.collections.speechlm2.data import SALMDataset
from nemo.collections.speechlm2.models.salm_asr_decoder import SALMWithAsrDecoder, setup_speech_encoder_with_asr
from nemo.collections.speechlm2.modules.perception import AudioTranscriptionPerceptionModule

# Run on CUDA when available, without leaking the default device to other test modules (see conftest.py).
pytestmark = pytest.mark.usefixtures("cuda_default_device")

AUDIO_LOCATOR_TAG = "<|audioplaceholder|>"
PROMPT = "llama2"


@pytest.fixture(scope="module")
def model(cuda_default_device, tmp_path_factory, test_data_dir):
    checkpoint_dir = tmp_path_factory.mktemp("salm_asr_decoder")
    llm_path = checkpoint_dir / "llm"
    asr_path = checkpoint_dir / "asr.nemo"
    durations = [0, 1, 2, 3, 4]
    # Exercise real checkpoint loading and inference without loading billion-parameter models.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(0)
        tokenizer_model = Path(test_data_dir) / "multimodal/tiny-neva/tokenizer_add_special.model"
        tokenizer = LlamaTokenizer(
            **SentencePieceExtractor(str(tokenizer_model)).extract(BPE), legacy=True, add_prefix_space=True
        )
        tokenizer.add_special_tokens({"additional_special_tokens": [AUDIO_LOCATOR_TAG]})
        tokenizer.save_pretrained(llm_path)
        LlamaForCausalLM(
            LlamaConfig(
                vocab_size=len(tokenizer),
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=1024,
                bos_token_id=tokenizer.bos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.unk_token_id,
            )
        ).save_pretrained(llm_path)
        asr_cfg = DictConfig(
            {
                "sample_rate": 16000,
                "preprocessor": {
                    "_target_": "nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
                    "sample_rate": 16000,
                    "features": 8,
                    "n_fft": 256,
                    "window_size": 0.016,
                    "window_stride": 0.01,
                    "dither": 0.0,
                    "pad_to": 0,
                },
                "encoder": {
                    "_target_": "nemo.collections.asr.modules.ConformerEncoder",
                    "feat_in": 8,
                    "n_layers": 1,
                    "d_model": 8,
                    "n_heads": 2,
                    "subsampling": "dw_striding",
                    "subsampling_factor": 8,
                    "subsampling_conv_channels": 8,
                    "ff_expansion_factor": 2,
                    "conv_kernel_size": 3,
                    "dropout": 0.0,
                    "dropout_pre_encoder": 0.0,
                    "dropout_att": 0.0,
                },
                "model_defaults": {"enc_hidden": 8, "pred_hidden": 8, "tdt_durations": durations},
                "tokenizer": {"dir": str(Path(test_data_dir) / "asr/tokenizers/an4_spe_128"), "type": "bpe"},
                "decoder": {
                    "_target_": "nemo.collections.asr.modules.RNNTDecoder",
                    "prednet": {"pred_hidden": 8, "pred_rnn_layers": 1},
                },
                "joint": {
                    "_target_": "nemo.collections.asr.modules.RNNTJoint",
                    "num_extra_outputs": len(durations),
                    "jointnet": {"joint_hidden": 8, "activation": "relu"},
                },
                "decoding": {
                    "strategy": "greedy_batch",
                    "model_type": "tdt",
                    "durations": durations,
                    "greedy": {"max_symbols": 5, "use_cuda_graph_decoder": False},
                },
                "loss": {"loss_name": "tdt", "tdt_kwargs": {"durations": durations, "sigma": 0.02}},
            }
        )
        EncDecRNNTBPEModel(asr_cfg).save_to(str(asr_path))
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
                        "_target_": "nemo.collections.speechlm2.modules.perception.IdentityConnector",
                        "d_model": 8,
                    },
                },
                "optimizer": {"_target_": "torch.optim.AdamW"},
            }
        )
    assert sum(p.numel() for p in model.parameters()) < 3_000_000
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
def test_salm_training_step(model, dataset, prompt_formatter, training_cutset_batch):
    training_cutset_batch = training_cutset_batch.map(lambda c: c.apply_prompt_format(prompt_formatter), apply_fn=None)
    batch = dataset[training_cutset_batch]
    batch = move_data_to_device(batch, device=model.device)
    results = model.training_step(batch, batch_idx=0)
    assert torch.is_tensor(results["loss"])
    assert not torch.isnan(results["loss"])
    assert results["loss"] > 0
    assert torch.is_tensor(model._last_batch_num_tokens)
    assert model._last_batch_num_tokens.ndim == 0
    assert model._last_batch_num_tokens > 0
    assert model._last_batch_num_examples == batch["input_ids"].shape[0]


@pytest.mark.gpu
def test_salm_validation_step(model, dataset, prompt_formatter, training_cutset_batch):
    model.on_validation_epoch_start()
    training_cutset_batch = training_cutset_batch.map(lambda c: c.apply_prompt_format(prompt_formatter), apply_fn=None)
    batch = dataset[training_cutset_batch]
    batch = move_data_to_device(batch, device=model.device)
    results = model.validation_step({"dummy_val_set": batch}, batch_idx=0)
    assert results is None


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


@pytest.mark.parametrize(
    ("enable_thinking", "expected_formatter_kwargs"),
    [
        (False, {"enable_thinking": False}),
        (None, {}),
    ],
)
@pytest.mark.gpu
def test_salm_generation_passes_enable_thinking(model, monkeypatch, enable_thinking, expected_formatter_kwargs):
    seen = {}

    class _FakeFormatter:
        def __init__(self, tokenizer):
            pass

        def encode_dialog(self, turns, **kwargs):
            seen["turns"] = turns
            seen["formatter_kwargs"] = kwargs
            return {"input_ids": torch.tensor([1, 2], dtype=torch.long)}

    def fake_generate(*, inputs_embeds, attention_mask, generation_config, **kwargs):
        seen["inputs_embeds"] = inputs_embeds
        seen["attention_mask"] = attention_mask
        max_new_tokens = kwargs["max_new_tokens"]
        return torch.zeros((inputs_embeds.shape[0], max_new_tokens), dtype=torch.long, device=inputs_embeds.device)

    monkeypatch.setattr(PromptFormatter, "resolve", staticmethod(lambda name: _FakeFormatter))
    monkeypatch.setattr(model.llm, "generate", fake_generate, raising=False)

    answer = model.generate(
        prompts=[[{"role": "user", "slots": {"message": "test"}}]],
        enable_thinking=enable_thinking,
        max_new_tokens=3,
    )

    assert seen["formatter_kwargs"] == expected_formatter_kwargs
    assert seen["turns"] == [{"role": "user", "slots": {"message": "test"}}]
    assert seen["inputs_embeds"].shape[:2] == (1, 2)
    assert torch.equal(seen["attention_mask"], torch.ones((1, 2), dtype=torch.bool, device=model.device))
    assert answer.shape == (1, 3)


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


def _perception_stub(target: str) -> SimpleNamespace:
    return SimpleNamespace(
        cfg=DictConfig({"pretrained_asr": "unused", "perception": {"target": target}}),
        llm=SimpleNamespace(config=SimpleNamespace(hidden_size=8)),
    )


def test_setup_speech_encoder_with_asr_rejects_a_perception_target_without_asr_decoder():
    """perception.target is read; a class that is not the transcription module fails loudly instead of silently."""
    stub = _perception_stub("nemo.collections.speechlm2.modules.perception.IdentityConnector")
    with pytest.raises(TypeError, match="perception.target"):
        setup_speech_encoder_with_asr(stub, pretrained_weights=False)


def test_setup_speech_encoder_with_asr_maps_the_legacy_perception_target(monkeypatch):
    """Configs and checkpoints from the shipped salm_asr_decoder.yaml, which named the plain module, keep working."""
    from nemo.collections.speechlm2.models import salm_asr_decoder

    built = MagicMock()
    resolved = []
    warnings = []

    def resolve(target, base, option):
        resolved.append((target, base, option))
        return built

    monkeypatch.setattr(salm_asr_decoder, "resolve_target_class", resolve)
    monkeypatch.setattr(salm_asr_decoder.logging, "warning", warnings.append)
    stub = _perception_stub("nemo.collections.speechlm2.modules.perception.AudioPerceptionModule")

    setup_speech_encoder_with_asr(stub, pretrained_weights=False)

    transcription_target = (
        f"{AudioTranscriptionPerceptionModule.__module__}.{AudioTranscriptionPerceptionModule.__name__}"
    )
    assert resolved == [(transcription_target, AudioTranscriptionPerceptionModule, "perception.target")]
    built.assert_called_once_with(stub.cfg.perception, "unused")
    assert len(warnings) == 1 and "perception.target" in warnings[0]
    # the saved config names the class that was built
    assert stub.cfg.perception.target == transcription_target
