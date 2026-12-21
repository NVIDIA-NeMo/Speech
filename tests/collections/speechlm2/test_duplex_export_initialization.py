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
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_model
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaPreTrainedModel

from nemo.collections.speechlm2.models import duplex_s2s_speech_decoder_model as duplex
from nemo.collections.speechlm2.parts.pretrained import load_pretrained_hf

pytestmark = [pytest.mark.unit, pytest.mark.run_only_on("CPU")]


@pytest.fixture(params=[False, True], ids=["untied", "tied"])
def tiny_llama_config(tmp_path, request):
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=16,
        tie_word_embeddings=request.param,
        attention_dropout=0.0,
    )
    config.save_pretrained(tmp_path / "llm")
    return tmp_path / "llm", config


def _assert_tied(model, tied):
    assert (model.get_input_embeddings().weight is model.get_output_embeddings().weight) == tied


def _assert_nonpersistent_buffers_finite(model):
    buffers = [
        buffer
        for module in model.modules()
        for name, buffer in module.named_buffers(recurse=False)
        if name in module._non_persistent_buffers_set and buffer.is_floating_point()
    ]
    assert buffers
    assert all(torch.isfinite(buffer).all() for buffer in buffers)


def test_hf_full_restore_skips_initialization_and_preserves_weights(tiny_llama_config, monkeypatch):
    path, config = tiny_llama_config
    reference = load_pretrained_hf(str(path), pretrained_weights=False).eval()

    def unexpected_initialization(*args, **kwargs):
        pytest.fail("HF weight initialization ran during full-checkpoint construction")

    with monkeypatch.context() as patch:
        patch.setattr(LlamaPreTrainedModel, "_init_weights", unexpected_initialization)
        rng_state = torch.get_rng_state()
        restored = load_pretrained_hf(str(path), pretrained_weights=False, skip_initialization=True).eval()
        assert torch.equal(torch.get_rng_state(), rng_state)

    _assert_tied(restored, config.tie_word_embeddings)
    _assert_nonpersistent_buffers_finite(restored)
    restored.load_state_dict(reference.state_dict(), strict=True)
    for name, value in reference.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
    tokens = torch.tensor([[1, 3, 7, 2]])
    with torch.no_grad():
        torch.testing.assert_close(restored(tokens).logits, reference(tokens).logits, rtol=0, atol=0)

    # Leaving the export context must restore normal random initialization for training.
    rng_state = torch.get_rng_state()
    training = load_pretrained_hf(str(path), pretrained_weights=False)
    assert not torch.equal(torch.get_rng_state(), rng_state)
    _assert_tied(training, config.tie_word_embeddings)
    assert all(torch.isfinite(parameter).all() for parameter in training.parameters())
    assert training.get_input_embeddings().weight.count_nonzero() > 0
    loss = training(tokens, labels=tokens).loss
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(training.get_input_embeddings().weight.grad).all()


@pytest.mark.parametrize("corruption", ["missing", "shape"])
def test_hf_full_restore_rejects_invalid_checkpoint(tiny_llama_config, corruption):
    path, _ = tiny_llama_config
    reference = load_pretrained_hf(str(path), pretrained_weights=False)
    restored = load_pretrained_hf(str(path), pretrained_weights=False, skip_initialization=True)
    state = reference.state_dict()
    key = "model.layers.0.self_attn.q_proj.weight"
    if corruption == "missing":
        del state[key]
    else:
        state[key] = state[key][:-1]
    with pytest.raises(RuntimeError, match="Missing key" if corruption == "missing" else "size mismatch"):
        restored.load_state_dict(state, strict=True)


def test_hf_skip_initialization_rejects_pretrained_loading():
    with pytest.raises(ValueError, match="pretrained_weights=False"):
        load_pretrained_hf("unused", skip_initialization=True)


@pytest.fixture
def duplex_factory(tiny_llama_config, monkeypatch):
    path, config = tiny_llama_config

    def setup_codec(model):
        model.audio_codec = torch.nn.Module()
        model.audio_codec.vector_quantizer = SimpleNamespace(codebook_size=8, num_groups=2)

    def setup_encoder(model, **kwargs):
        model.perception = torch.nn.Linear(config.hidden_size, config.hidden_size)

    monkeypatch.setattr(duplex, "setup_audio_codec", setup_codec)
    monkeypatch.setattr(duplex, "setup_speech_encoder", setup_encoder)
    monkeypatch.setattr(duplex, "maybe_install_lora", lambda model: None)
    monkeypatch.setattr(
        duplex,
        "AutoTokenizer",
        lambda *args, **kwargs: SimpleNamespace(vocab_size=32, bos_id=1, eos_id=2, pad_id=0),
    )
    model_cfg = {
        "pretrained_llm": str(path),
        "pretrained_weights": False,
        "speech_decoder": {
            "n_layers": 1,
            "d_model": 8,
            "d_ffn": 16,
            "sa_n_heads": 2,
            "kernel_size": 3,
            "is_causal": True,
            "max_length_causal_mask": 16,
        },
    }

    def construct(**kwargs):
        return duplex.DuplexS2SSpeechDecoderModel(model_cfg, **kwargs)

    return construct, model_cfg, config


def _duplex_logits(model):
    tokens = torch.tensor([[1, 3, 7, 2]])
    with torch.no_grad():
        hidden = model.llm(inputs_embeds=model.embed_tokens(tokens)).last_hidden_state
        return model.lm_head(hidden)


def test_duplex_full_restore_ties_before_splitting_without_persisting_opt_in(duplex_factory):
    construct, model_cfg, config = duplex_factory
    reference = construct().eval()
    restored = construct(skip_llm_initialization=True).eval()
    assert all(torch.isfinite(parameter).all() for parameter in reference.parameters())
    assert reference.speech_generation.t5_decoder.n_layers == restored.speech_generation.t5_decoder.n_layers == 1
    assert (restored.embed_tokens.weight is restored.lm_head.weight) == config.tie_word_embeddings
    assert "skip_llm_initialization" not in restored.hparams
    assert "skip_llm_initialization" not in restored.cfg
    assert "skip_llm_initialization" not in model_cfg
    restored.load_state_dict(reference.state_dict(), strict=True)
    for name, value in reference.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
    _assert_nonpersistent_buffers_finite(restored)
    torch.testing.assert_close(_duplex_logits(restored), _duplex_logits(reference), rtol=0, atol=0)


def test_duplex_export_opts_in_and_strictly_restores_full_checkpoint(duplex_factory, tmp_path, monkeypatch):
    construct, model_cfg, config = duplex_factory
    source = construct().eval()
    checkpoint = tmp_path / "step=1.ckpt"
    torch.save({"state_dict": source.state_dict()}, checkpoint)
    training_config = tmp_path / "training.yaml"
    OmegaConf.save({"model": model_cfg}, training_config)
    script = Path(__file__).parents[3] / "examples" / "speechlm2" / "to_hf.py"
    spec = importlib.util.spec_from_file_location("duplex_to_hf_for_test", script)
    to_hf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(to_hf)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setattr(to_hf, "_try_prepare_for_vllm", lambda *args: None)
    calls = []
    original_load = duplex.load_pretrained_hf

    def track_load(*args, **kwargs):
        calls.append(kwargs.get("skip_initialization", False))
        return original_load(*args, **kwargs)

    monkeypatch.setattr(duplex, "load_pretrained_hf", track_load)
    export_cfg = to_hf.HfExportConfig(
        class_path="nemo.collections.speechlm2.models.DuplexS2SSpeechDecoderModel",
        ckpt_path=str(checkpoint),
        ckpt_config=str(training_config),
        output_dir=str(tmp_path / "export"),
        dtype="float32",
    )
    to_hf.main(export_cfg)
    assert calls == [True]
    exported_config = json.loads((Path(export_cfg.output_dir) / "config.json").read_text())
    assert "skip_llm_initialization" not in exported_config
    assert "skip_initialization" not in exported_config
    reloaded = duplex.DuplexS2SSpeechDecoderModel(exported_config).eval()
    assert calls == [True, False]
    load_model(reloaded, str(Path(export_cfg.output_dir) / "model.safetensors"), strict=True)
    assert (reloaded.embed_tokens.weight is reloaded.lm_head.weight) == config.tie_word_embeddings
    torch.testing.assert_close(_duplex_logits(reloaded), _duplex_logits(source), rtol=0, atol=0)
    _assert_nonpersistent_buffers_finite(reloaded)


@pytest.mark.parametrize("corruption", ["missing", "shape"])
def test_duplex_export_rejects_invalid_checkpoint_before_saving(duplex_factory, tmp_path, monkeypatch, corruption):
    construct, model_cfg, _ = duplex_factory
    state = construct().state_dict()
    key = "llm.layers.0.self_attn.q_proj.weight"
    if corruption == "missing":
        del state[key]
    else:
        state[key] = state[key][:-1]
    checkpoint = tmp_path / "invalid.ckpt"
    torch.save({"state_dict": state}, checkpoint)
    training_config = tmp_path / "training.yaml"
    OmegaConf.save({"model": model_cfg}, training_config)
    script = Path(__file__).parents[3] / "examples" / "speechlm2" / "to_hf.py"
    spec = importlib.util.spec_from_file_location("invalid_duplex_to_hf_for_test", script)
    to_hf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(to_hf)
    monkeypatch.delenv("RANK", raising=False)
    output = tmp_path / "export"
    export_cfg = to_hf.HfExportConfig(
        class_path="nemo.collections.speechlm2.models.DuplexS2SSpeechDecoderModel",
        ckpt_path=str(checkpoint),
        ckpt_config=str(training_config),
        output_dir=str(output),
        dtype="float32",
    )
    with pytest.raises(RuntimeError, match="Missing key" if corruption == "missing" else "size mismatch"):
        to_hf.main(export_cfg)
    assert not output.exists()
