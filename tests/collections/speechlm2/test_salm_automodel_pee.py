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
"""SALMAutomodel tests for the Parallel Expert Encoder (PEE) recipe.

Mirrors ``test_salm_automodel.py`` but swaps the plain ConformerEncoder for a
``ParallelExpertEncoder`` (streaming Sortformer diarizer + ASR Conformer, fused).
The tiny-but-real PE encoder is the same dummy bundle built in
``tests/collections/asr/test_parallel_expert_encoder.py`` (``build_toy_pe_encoder``);
this file mounts it onto ``model.perception.encoder`` exactly the way
``nemo.collections.speechlm2.parts.pretrained.setup_parallel_expert_encoder`` does
and exercises the SALM training / validation / generation path end to end, plus the
``spk_targets -> spk_targets`` routing that is unique to the PEE recipe.
"""
import importlib.util
import os
from types import SimpleNamespace

import pytest
import torch
from lhotse import CutSet, SupervisionSegment
from lhotse.testing.dummies import dummy_cut, dummy_recording
from omegaconf import DictConfig

from nemo.collections.asr.modules.parallel_expert_encoder import ParallelExpertEncoder
from nemo.collections.common.data.lhotse import NeMoMultimodalConversation
from nemo.collections.common.data.lhotse.text_adapters import AudioTurn, TextTurn
from nemo.collections.common.data.utils import move_data_to_device
from nemo.collections.common.prompts import PromptFormatter
from nemo.collections.speechlm2.data import SALMDataset
from nemo.collections.speechlm2.data.salm_dataset import MultiSpeakerConfig, SALMMultiSpeakerProcessor
from nemo.collections.speechlm2.models import SALMAutomodel
from nemo.collections.speechlm2.modules.perception import AudioPerceptionModule, IdentityConnector
from nemo.core.utils.optional_libs import TRITON_AVAILABLE

# Reuse the toy PE encoder (and its dimensions) defined for the standalone
# ParallelExpertEncoder tests, so both suites share one dummy bundle definition.
from tests.collections.asr.test_parallel_expert_encoder import (
    _ASR_D_MODEL,
    _MEL_FEATURES,
    _N_SPK,
    _SUBSAMPLING_FACTOR,
    build_toy_pe_encoder,
)

# SALMAutomodel.configure_model() pulls in the (gitignored) nemo_automodel package,
# so the full-model tests need both CUDA and that dependency to be importable.
# Build a precise skip reason that names only the piece that is actually missing
# (so a CUDA-equipped box without nemo_automodel doesn't get a misleading "requires CUDA").
_HAS_CUDA = torch.cuda.is_available()
_HAS_AUTOMODEL = importlib.util.find_spec("nemo_automodel") is not None
_MISSING = [name for name, ok in (("CUDA", _HAS_CUDA), ("the nemo_automodel package", _HAS_AUTOMODEL)) if not ok]
requires_cuda = pytest.mark.skipif(
    bool(_MISSING),
    reason="SALMAutomodel needs " + " and ".join(_MISSING) if _MISSING else "",
)

# NOTE: deliberately do NOT call torch.set_default_device('cuda') here. It is a
# global, process-wide mutation that leaks into other test modules collected in
# the same pytest session (e.g. the device-agnostic CPU tests in
# tests/collections/asr/test_parallel_expert_encoder.py), causing spurious
# cuda/cpu device-mismatch failures. CUDA tests below place their tensors on
# model.device explicitly instead.


def resolve_pretrained_models():
    if os.path.exists("/home/TestData/speechlm/pretrained_models"):
        # CI pre-cached paths:
        return {
            "pretrained_llm": "/home/TestData/speechlm/pretrained_models/Qwen--Qwen3-1.7B",
            "pretrained_asr": "/home/TestData/speechlm/pretrained_models/canary-1b-flash.nemo",
        }
    else:
        # HF URLs:
        return {
            "pretrained_asr": "nvidia/canary-1b-flash",
            "pretrained_llm": "Qwen/Qwen3-1.7B",
        }


AUDIO_LOCATOR_TAG = "<|audioplaceholder|>"
PROMPT = "qwen"

# Speaker-activity (SOT) target settings; num_speakers matches the PE encoder's n_spk.
SOT_CFG = {
    "num_speakers": _N_SPK,
    "sample_rate": 16000,
    "window_stride": 0.01,
    "subsampling_factor": _SUBSAMPLING_FACTOR,
}


@pytest.mark.unit
def test_multispeaker_processor_preserves_missing_rttm_sentinel_after_variable_length_collation(monkeypatch):
    processor = SALMMultiSpeakerProcessor(MultiSpeakerConfig(num_speakers=_N_SPK))
    missing_rttm = torch.full((2, _N_SPK), -1.0)
    explicit_rttm = torch.zeros((4, _N_SPK))
    monkeypatch.setattr(processor, "_build_speaker_activities", lambda conversations: [missing_rttm, explicit_rttm])
    batch = {
        "conversations": object(),
        "audios": torch.zeros(2, 640),
        "audio_lens": torch.tensor([320, 640], dtype=torch.long),
    }

    processor(batch)

    assert batch["spk_targets"].shape == (2, 4, _N_SPK)
    assert torch.all(batch["spk_targets"][0] == -1.0)
    assert torch.all(batch["spk_targets"][1] == 0.0)
    assert torch.equal(batch["spk_target_length"], torch.tensor([2, 4]))
    encoder = build_toy_pe_encoder().eval()
    assert encoder._missing_target_rows(batch["spk_targets"]).tolist() == [True, False]


def mount_dummy_pe_encoder(model: SALMAutomodel) -> ParallelExpertEncoder:
    """Mount a dummy ParallelExpertEncoder onto ``model.perception.encoder``.

    Replicates ``setup_parallel_expert_encoder`` without needing an on-disk
    ``.nemo`` bundle: it swaps the perception encoder for a tiny-but-real PE
    encoder, disables the outer preprocessor normalization (the PE encoder
    re-applies ASR normalization internally), and matches the model dtype/device.
    """
    pe_encoder = build_toy_pe_encoder()
    # The PE encoder consumes un-normalised mels; turn off the perception
    # preprocessor's normalization just like the real mounting helper does.
    model.perception.preprocessor.featurizer.normalize = None
    model.perception.encoder = pe_encoder
    target_dtype = next(model.llm.parameters()).dtype
    model.perception.to(device=model.device, dtype=target_dtype)
    return pe_encoder


@pytest.fixture(scope="session")
def model():
    if _MISSING:
        pytest.skip("SALMAutomodel needs " + " and ".join(_MISSING))
    cfg = {
        **resolve_pretrained_models(),
        "pretrained_weights": False,
        "automodel_kwargs": {
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "layer_types": ["full_attention", "full_attention"],
        },
        "prompt_format": PROMPT,
        "audio_locator_tag": AUDIO_LOCATOR_TAG,
        "perception": {
            "target": "nemo.collections.speechlm2.modules.perception.AudioPerceptionModule",
            "output_dim": 2048,
            # Placeholder encoder; its only job is to define a d_model that matches
            # the dummy PE encoder we mount in its place (mount validation checks this).
            "encoder": {
                "_target_": "nemo.collections.asr.modules.ConformerEncoder",
                "att_context_size": [-1, -1],
                "causal_downsampling": False,
                "conv_context_size": None,
                "conv_kernel_size": 9,
                "conv_norm_type": "batch_norm",
                "d_model": _ASR_D_MODEL,
                "dropout": 0.0,
                "dropout_att": 0.0,
                "dropout_emb": 0.0,
                "dropout_pre_encoder": 0.0,
                "feat_in": _MEL_FEATURES,
                "feat_out": -1,
                "ff_expansion_factor": 4,
                "n_heads": 4,
                "n_layers": 1,
                "pos_emb_max_len": 5000,
                "self_attention_model": "rel_pos",
                "subsampling": "dw_striding",
                "subsampling_conv_channels": 16,
                "subsampling_factor": _SUBSAMPLING_FACTOR,
            },
            "modality_adapter": {
                "_target_": "nemo.collections.speechlm2.modules.perception.IdentityConnector",
                "d_model": _ASR_D_MODEL,
            },
            "preprocessor": {
                "_target_": "nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
                "dither": 1e-05,
                "features": _MEL_FEATURES,
                "frame_splicing": 1,
                "log": True,
                "n_fft": 512,
                "normalize": "per_feature",
                "pad_to": 0,
                "pad_value": 0.0,
                "sample_rate": 16000,
                "window": "hann",
                "window_size": 0.025,
                "window_stride": 0.01,
            },
        },
        "optimizer": {"_target_": "torch.optim.AdamW"},
        "torch_dtype": "bfloat16",
    }
    model = SALMAutomodel(cfg)
    model.configure_model()
    model.to("cuda")
    mount_dummy_pe_encoder(model)
    return model


@pytest.fixture(scope="session")
def dataset(model):
    # SOT mode: each batch additionally carries RTTM-derived `spk_targets`.
    return SALMDataset(model.tokenizer, multispeaker_cfg=SOT_CFG)


@pytest.fixture(scope="session")
def prompt_formatter(model):
    return PromptFormatter.resolve(PROMPT)(model.tokenizer)


@pytest.fixture(scope="session")
def training_cutset_batch():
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


@requires_cuda
@pytest.mark.gpu
def test_salm_automodel_pee_uses_parallel_expert_encoder(model):
    assert isinstance(model.perception.encoder, ParallelExpertEncoder)
    assert model._uses_parallel_expert_encoder()
    # The mounted PE encoder is a drop-in: its d_model drives the perception output projection.
    assert model.perception.encoder.d_model == _ASR_D_MODEL
    assert model.perception.encoder.n_spk == _N_SPK
    # PE encoder consumes un-normalised mels; the outer preprocessor normalization is disabled.
    assert model.perception.preprocessor.featurizer.normalize is None
    from nemo_automodel.components.models.qwen3.model import Qwen3ForCausalLM
    from transformers import AutoConfig

    original_config = AutoConfig.from_pretrained(resolve_pretrained_models()["pretrained_llm"])
    assert isinstance(model.llm, Qwen3ForCausalLM)
    assert model.llm.config.vocab_size == original_config.vocab_size
    assert model.llm.config.tie_word_embeddings == original_config.tie_word_embeddings
    assert model.llm.config.bos_token_id == original_config.bos_token_id
    assert model.llm.config.eos_token_id == original_config.eos_token_id
    assert model.llm.config.model_type == "qwen3"
    assert model.llm.config.hidden_size == 128
    assert len(model.llm.model.layers) == 2
    assert model.perception.proj.in_features == _ASR_D_MODEL
    assert model.perception.proj.out_features == 128
    assert model.perception.proj.weight.device == next(model.llm.parameters()).device
    assert model.perception.proj.weight.dtype == next(model.llm.parameters()).dtype
    for layer in model.llm.model.layers:
        assert layer.self_attn.q_norm is not None and layer.self_attn.k_norm is not None
        assert layer.self_attn.q_proj.weight.shape == (128, 128)
        assert layer.self_attn.v_proj.weight.shape == (64, 128)


@pytest.mark.unit
def test_pee_fixture_bounds_only_random_decoder_dimensions(monkeypatch):
    created = []
    mounted = []

    class RecordedModel:
        def __init__(self, cfg):
            self.cfg = cfg
            created.append(self)

        def configure_model(self):
            return None

        def to(self, device):
            assert device == "cuda"
            return self

    monkeypatch.setitem(model.__wrapped__.__globals__, "_MISSING", [])
    monkeypatch.setitem(model.__wrapped__.__globals__, "SALMAutomodel", RecordedModel)
    monkeypatch.setitem(model.__wrapped__.__globals__, "mount_dummy_pe_encoder", mounted.append)
    result = model.__wrapped__()
    assert created == mounted == [result]
    assert result.cfg["pretrained_weights"] is False
    assert result.cfg["pretrained_llm"] == resolve_pretrained_models()["pretrained_llm"]
    assert result.cfg["torch_dtype"] == "bfloat16"
    assert result.cfg["perception"]["encoder"]["d_model"] == _ASR_D_MODEL
    assert result.cfg["automodel_kwargs"] == {
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "layer_types": ["full_attention", "full_attention"],
    }


@requires_cuda
@pytest.mark.gpu
def test_salm_automodel_pee_dataset_emits_speaker_targets(dataset, prompt_formatter, training_cutset_batch):
    training_cutset_batch = training_cutset_batch.map(lambda c: c.apply_prompt_format(prompt_formatter), apply_fn=None)
    batch = dataset[training_cutset_batch]
    for key in ("audios", "audio_lens", "input_ids", "loss_mask", "spk_targets"):
        assert key in batch
        assert torch.is_tensor(batch[key])
    # spk_targets: (B, T_target, num_speakers) -> last dim must match the PE encoder n_spk.
    assert batch["spk_targets"].ndim == 3
    assert batch["spk_targets"].shape[0] == batch["audios"].shape[0]
    assert batch["spk_targets"].shape[-1] == _N_SPK


@requires_cuda
@pytest.mark.gpu
def test_salm_automodel_pee_training_step(model, dataset, prompt_formatter, training_cutset_batch):
    training_cutset_batch = training_cutset_batch.map(lambda c: c.apply_prompt_format(prompt_formatter), apply_fn=None)
    batch = dataset[training_cutset_batch]
    assert "spk_targets" in batch  # injected as spk_targets into the PE encoder during training
    batch = move_data_to_device(batch, device=model.device)
    results = model._training_step_batch(batch, batch_idx=0)
    assert torch.is_tensor(results["loss"])
    assert not torch.isnan(results["loss"])
    assert results["loss"] > 0


@requires_cuda
@pytest.mark.gpu
@pytest.mark.skipif(not TRITON_AVAILABLE, reason="the native packed rel_pos path with attention dropout needs Triton")
@pytest.mark.parametrize("dropout_att", [0.1, 1.0], ids=["partial_dropout", "full_dropout"])
def test_salm_automodel_pee_packed_training_step_with_attention_dropout(
    model, dataset, prompt_formatter, training_cutset_batch, monkeypatch, dropout_att
):
    """Packed encoder sequences train through the native packed FastConformer branch with attention dropout,
    at the boundary of the kernel's range as well: ``dropout_att: 1.0``, a valid ``nn.Dropout`` setting,
    drops every attention weight and still completes the loss, the backward and finite ASR gradients."""
    monkeypatch.setitem(model.cfg, "packed_encoder_sequences", True)
    asr_encoder = model.perception.encoder.asr_encoder
    for layer in asr_encoder.layers:
        monkeypatch.setattr(layer.self_attn, "dropout_rate", dropout_att)
    was_training = model.training
    model.train()
    try:
        assert asr_encoder.supports_sequence_packed_output
        training_cutset_batch = training_cutset_batch.map(
            lambda c: c.apply_prompt_format(prompt_formatter), apply_fn=None
        )
        batch = move_data_to_device(dataset[training_cutset_batch], device=model.device)
        results = model._training_step_batch(batch, batch_idx=0)
        assert torch.isfinite(results["loss"]) and results["loss"] > 0
        results["loss"].backward()
        grads = [parameter.grad for parameter in asr_encoder.parameters() if parameter.grad is not None]
        assert grads and all(torch.isfinite(grad).all() for grad in grads)
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)


@requires_cuda
@pytest.mark.gpu
def test_salm_automodel_pee_validation_step(model, dataset, prompt_formatter, training_cutset_batch):
    model.on_validation_epoch_start()
    training_cutset_batch = training_cutset_batch.map(lambda c: c.apply_prompt_format(prompt_formatter), apply_fn=None)
    batch = dataset[training_cutset_batch]
    batch = move_data_to_device(batch, device=model.device)
    # Validation ignores spk_targets and lets the PE encoder run its embedded Sortformer.
    results = model.validation_step({"dummy_val_set": batch}, batch_idx=0)
    assert results is None


@requires_cuda
@pytest.mark.gpu
def test_salm_automodel_pee_generation(model):
    # No spk_targets at inference -> the PE encoder predicts diarization internally.
    answer = model.generate(
        prompts=[
            [
                {"role": "user", "slots": {"message": f"Repeat after me: {AUDIO_LOCATOR_TAG}"}},
            ]
        ],
        audios=torch.randn(1, 16000, device=model.device),
        audio_lens=torch.tensor([16000], device=model.device),
        max_new_tokens=4,
    )
    assert answer.shape == (1, 4)
    assert answer.dtype == torch.long
    assert (answer >= 0).all()
    assert (answer < model.text_vocab_size).all()


# ----------------------------------------------------------------------------- #
# CPU-only: spk_targets -> spk_targets routing in prepare_inputs.
#
# Uses a bare SALMAutomodel (no LLM/ASR download) with a stub perception whose
# `.encoder` is the real dummy ParallelExpertEncoder, so `_uses_parallel_expert_encoder`
# takes the PEE branch and we can assert how speaker targets are forwarded.
# ----------------------------------------------------------------------------- #
class _PEETestTokenizer:
    pad = 0
    unk_id = None
    bos_id = 1
    eos_id = 2

    def __init__(self, audio_locator_tag):
        self._audio_locator_tag = audio_locator_tag
        self.tokenizer = SimpleNamespace(all_special_tokens=["<s>", "</s>", "<spk:0>"])

    def token_to_id(self, token):
        assert token == self._audio_locator_tag
        return 99

    def ids_to_text(self, ids, remove_special_tokens=True):
        assert not remove_special_tokens
        return "<s><spk:0> generated transcript</s>"


class _TimestampInputEncoder(torch.nn.Module):
    supports_ctc_timestamp_inputs = True

    def __init__(self):
        super().__init__()
        self.timestamp_inputs = object()

    def forward(self, audio_signal, length, return_ctc_timestamp_inputs=False):
        result = (audio_signal, length)
        if return_ctc_timestamp_inputs:
            result += (self.timestamp_inputs,)
        return result


class _FeaturePassthrough(torch.nn.Module):
    def forward(self, input_signal, length):
        return input_signal, length


@pytest.mark.unit
def test_perception_returns_request_owned_ctc_timestamp_inputs():
    perception = AudioPerceptionModule.__new__(AudioPerceptionModule)
    torch.nn.Module.__init__(perception)
    perception.preprocessor = _FeaturePassthrough()
    perception._modules["encoder"] = _TimestampInputEncoder()
    perception.modality_adapter = IdentityConnector()
    perception.proj = torch.nn.Identity()
    perception.spec_augmentation = None
    perception.rote = None
    features = torch.randn(1, 4, 6)
    lengths = torch.tensor([6])

    encoded, encoded_lengths, timestamp_inputs = perception(
        input_signal=features,
        input_signal_length=lengths,
        return_ctc_timestamp_inputs=True,
    )

    assert encoded.shape == (1, 6, 4)
    assert torch.equal(encoded_lengths, lengths)
    assert timestamp_inputs is perception.encoder.timestamp_inputs


class _PEETestLLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(128, 1)
        with torch.no_grad():
            self.model.embed_tokens.weight.zero_()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def generate(self, **kwargs):
        device = kwargs["inputs_embeds"].device
        return torch.tensor([[11, 12]], dtype=torch.long, device=device)


class _PEETestPerception(torch.nn.Module):
    """Stub perception that exposes a real PE encoder and records the spk_targets it receives."""

    def __init__(self, pe_encoder: ParallelExpertEncoder):
        super().__init__()
        self.encoder = pe_encoder  # real ParallelExpertEncoder -> drives the PEE branch
        self.preprocessor = SimpleNamespace(featurizer=SimpleNamespace(sample_rate=16000, hop_length=160))
        self.spk_targets_calls = []
        self.timestamp_request_calls = []

    def forward(
        self,
        input_signal=None,
        input_signal_length=None,
        spk_targets=None,
        return_ctc_timestamp_inputs=False,
    ):
        self.spk_targets_calls.append(spk_targets)
        self.timestamp_request_calls.append(return_ctc_timestamp_inputs)
        max_len = int(input_signal_length.max().item())
        result = (input_signal[:, :max_len].unsqueeze(-1), input_signal_length.clone())
        if return_ctc_timestamp_inputs:
            result += (self.timestamp_inputs,)
        return result


def _make_pee_routing_test_model(pe_encoder, cfg=None):
    model = SALMAutomodel.__new__(SALMAutomodel)
    torch.nn.Module.__init__(model)
    model.cfg = DictConfig(cfg or {"encoder_chunk_size_seconds": None})
    model.audio_locator_tag = AUDIO_LOCATOR_TAG
    model.tokenizer = _PEETestTokenizer(AUDIO_LOCATOR_TAG)
    model.llm = _PEETestLLM()
    model.perception = _PEETestPerception(pe_encoder)
    model.perception.timestamp_inputs = object()
    model._use_tp = False
    return model


@pytest.fixture(scope="module")
def dummy_pe_encoder():
    return build_toy_pe_encoder().eval()


@pytest.mark.unit
def test_pee_prepare_inputs_detects_parallel_expert_encoder(dummy_pe_encoder):
    model = _make_pee_routing_test_model(dummy_pe_encoder)
    assert model._uses_parallel_expert_encoder()


@pytest.mark.unit
def test_pee_prepare_inputs_routes_spk_targets_as_spk_targets(dummy_pe_encoder):
    model = _make_pee_routing_test_model(dummy_pe_encoder)
    spk_targets = torch.rand(1, 4, _N_SPK)
    batch = {
        "audios": torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]]),
        "audio_lens": torch.tensor([5], dtype=torch.long),
        "input_ids": torch.tensor([[model.audio_locator_tag_id, 10]], dtype=torch.long),
        "loss_mask": torch.tensor([[False, True]], dtype=torch.bool),
        "spk_targets": spk_targets,
    }

    # RTTM-derived spk_targets are forwarded when present in the batch.
    model.prepare_inputs(batch)
    assert model.perception.spk_targets_calls[-1] is spk_targets

    # No spk_targets key means the embedded Sortformer predicts speaker activity.
    batch_without_spk_targets = {k: v for k, v in batch.items() if k != "spk_targets"}
    model.prepare_inputs(batch_without_spk_targets)
    assert model.perception.spk_targets_calls[-1] is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("packed_encoder_sequences", "expected_outer_chunk_size"),
    [(False, 30.0), (True, None)],
)
def test_pee_prepare_inputs_routes_shared_chunk_size_at_the_correct_layer(
    dummy_pe_encoder, monkeypatch, packed_encoder_sequences, expected_outer_chunk_size
):
    from nemo.collections.speechlm2.parts import cp_helpers

    model = _make_pee_routing_test_model(
        dummy_pe_encoder,
        cfg={
            "encoder_chunk_size_seconds": 30.0,
            "encoder_chunk_batch_size": None,
            "packed_encoder_sequences": packed_encoder_sequences,
        },
    )
    batch = {
        "audios": torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]]),
        "audio_lens": torch.tensor([5], dtype=torch.long),
        "input_ids": torch.tensor([[model.audio_locator_tag_id, 10]], dtype=torch.long),
        "loss_mask": torch.tensor([[False, True]], dtype=torch.bool),
    }
    recorded = {}
    original = cp_helpers.encode_audio_with_cp_distribution

    def record_chunk_routing(*args, **kwargs):
        recorded["chunk_size_seconds"] = kwargs["chunk_size_seconds"]
        # This test isolates routing. Other tests exercise the native packed path.
        kwargs["sequence_packed"] = False
        return original(*args, **kwargs)

    monkeypatch.setattr(cp_helpers, "encode_audio_with_cp_distribution", record_chunk_routing)

    model.prepare_inputs(batch)

    assert recorded["chunk_size_seconds"] == expected_outer_chunk_size


@pytest.mark.unit
def test_pee_generation_warns_that_outer_chunking_is_ignored(dummy_pe_encoder):
    model = _make_pee_routing_test_model(
        dummy_pe_encoder,
        cfg={"pe_encoder_path": "/tmp/pee.nemo", "encoder_chunk_size_seconds": 30.0},
    )

    with pytest.warns(UserWarning, match="generate ignores encoder_chunk_size_seconds"):
        model._warn_parallel_expert_encoder_inference_chunking()


@pytest.mark.unit
def test_pee_generation_without_timestamps_preserves_tensor_return(dummy_pe_encoder):
    model = _make_pee_routing_test_model(dummy_pe_encoder)

    result = model.generate(
        prompts=torch.tensor([[model.audio_locator_tag_id, 10]], dtype=torch.long),
        audios=torch.tensor([[1.0, 2.0, 3.0]]),
        audio_lens=torch.tensor([3], dtype=torch.long),
    )

    assert torch.equal(result, torch.tensor([[11, 12]]))
    assert model.perception.timestamp_request_calls == [False]


@pytest.mark.unit
def test_pee_generation_with_timestamps_aligns_generated_text(dummy_pe_encoder, monkeypatch):
    model = _make_pee_routing_test_model(dummy_pe_encoder)
    dummy_pe_encoder.ctc_timestamp_model_path = "/tmp/adapter.nemo"
    expected = {"speaker_word_timestamps": {0: [{"word": "generated", "start": 0.1, "end": 0.2}]}}
    calls = []
    original_generate = model.llm.generate

    def generate_text(**kwargs):
        calls.append("llm")
        return original_generate(**kwargs)

    def generate_ctc_timestamps(**kwargs):
        calls.append("ctc")
        calls.append(kwargs)
        return [expected]

    monkeypatch.setattr(model.llm, "generate", generate_text)
    monkeypatch.setattr(dummy_pe_encoder, "generate_ctc_timestamps", generate_ctc_timestamps)
    result = model.generate(
        prompts=torch.tensor([[model.audio_locator_tag_id, 10]], dtype=torch.long),
        audios=torch.tensor([[1.0, 2.0, 3.0]]),
        audio_lens=torch.tensor([3], dtype=torch.long),
        generate_timestamps=True,
    )

    assert torch.equal(result["answer_ids"], torch.tensor([[11, 12]]))
    assert result["timestamps"] == [expected]
    assert model.perception.timestamp_request_calls == [True]
    assert calls[:2] == ["llm", "ctc"]
    assert calls[2]["timestamp_inputs"] is model.perception.timestamp_inputs
    assert calls[2]["sot_transcripts"] == ["<spk:0> generated transcript"]
    assert calls[2]["audio_durations"] == [3 / 16000]
    assert "ctc_timestamp_model_path" not in calls[2]


@pytest.mark.unit
@pytest.mark.parametrize(
    'options,expected',
    [
        ({}, '<spk:0> hello <ev:laughter>'),
        (
            {'special_token_ignored': [], 'special_token_added': ['<sty:*>', '<noise>']},
            '<spk:0> <sty:stt:flat> hello <sty:end:flat> <noise>',
        ),
    ],
)
def test_pee_timestamp_decode_uses_configured_special_token_policy(dummy_pe_encoder, monkeypatch, options, expected):
    model = _make_pee_routing_test_model(dummy_pe_encoder)
    dummy_pe_encoder.ctc_timestamp_alignment = options
    text = '<s> <spk:0> <sty:stt:flat> hello <ev:laughter> <sty:end:flat> <noise> </s>'
    model.tokenizer = SimpleNamespace(
        ids_to_text=lambda ids, remove_special_tokens: text,
        tokenizer=SimpleNamespace(all_special_tokens=[word for word in text.split() if word.startswith('<')]),
    )
    captured = {}
    monkeypatch.setattr(dummy_pe_encoder, 'generate_ctc_timestamps', lambda **kwargs: captured.update(kwargs))
    model.generate_ctc_timestamps(torch.tensor([[11, 12]]), torch.ones(1, 3), torch.tensor([3]), object())
    assert captured['sot_transcripts'] == [expected]
    assert captured['audio_durations'] == [3 / 16000]
