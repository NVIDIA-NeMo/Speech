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

from types import SimpleNamespace

import pytest
import torch
from huggingface_hub import PyTorchModelHubMixin
from safetensors.torch import save_file, save_model

import nemo.collections.speechlm2.parts.hf_hub as hf_hub
from nemo.collections.speechlm2.parts.ctc_timestamp_utils import CTC_TIMESTAMP_ARTIFACT_FORMAT
from nemo.collections.speechlm2.parts.hf_hub import (
    HFHubMixin,
    _attach_bundled_ctc_timestamp,
    _inject_local_artifact_paths,
)


class _DummyHubModel(HFHubMixin):
    def __init__(self, cfg):
        self.cfg = cfg


def _cached_file_kwargs():
    return {
        "cache_dir": None,
        "force_download": False,
        "local_files_only": True,
        "token": None,
        "revision": None,
        "_raise_exceptions_for_gated_repo": False,
        "_raise_exceptions_for_missing_entries": False,
        "_raise_exceptions_for_connection_errors": False,
    }


def _write_local_export_artifacts(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text("{}")
    (tmp_path / "llm_backbone").mkdir()
    (tmp_path / "llm_backbone" / "config.json").write_text("{}")


def _capture_pretrained_config(tmp_path, monkeypatch, repo_trust_remote_code, **model_kwargs):
    config_path = tmp_path / "config.json"
    config_path.write_text(f"trust_remote_code: {str(repo_trust_remote_code).lower()}\n")

    def fake_cached_file(_model_id, filename, **_kwargs):
        return str(config_path) if filename == hf_hub.CONFIG_NAME else None

    captured = {}

    def fake_from_pretrained(_cls, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(hf_hub, "cached_file", fake_cached_file)
    monkeypatch.setattr(PyTorchModelHubMixin, "_from_pretrained", classmethod(fake_from_pretrained))

    _DummyHubModel._from_pretrained(
        model_id="untrusted/repository",
        revision=None,
        cache_dir=None,
        force_download=False,
        local_files_only=True,
        token=None,
        **model_kwargs,
    )
    return captured["cfg"]


@pytest.mark.parametrize(
    ("repo_trust_remote_code", "model_kwargs", "expected"),
    [
        pytest.param(True, {}, False, id="repository-cannot-opt-in"),
        pytest.param(True, {"trust_remote_code": False}, False, id="explicit-opt-out-wins"),
        pytest.param(False, {"trust_remote_code": True}, True, id="explicit-opt-in-wins"),
    ],
)
def test_from_pretrained_remote_code_requires_explicit_opt_in(
    tmp_path, monkeypatch, repo_trust_remote_code, model_kwargs, expected
):
    cfg = _capture_pretrained_config(tmp_path, monkeypatch, repo_trust_remote_code, **model_kwargs)

    assert cfg["trust_remote_code"] is expected


@pytest.mark.parametrize('nested', [False, True])
def test_save_pretrained_does_not_persist_remote_code_trust(tmp_path, monkeypatch, nested):
    captured = {}

    def fake_save_pretrained(_self, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(PyTorchModelHubMixin, "save_pretrained", fake_save_pretrained)
    model = object.__new__(_DummyHubModel)
    model.cfg = {"model": {"trust_remote_code": True}} if nested else {"trust_remote_code": True}

    model.save_pretrained(tmp_path)

    effective_saved = captured["config"]["model"] if nested else captured["config"]
    effective_original = model.cfg["model"] if nested else model.cfg
    assert "trust_remote_code" not in effective_saved
    assert effective_original["trust_remote_code"] is True


@pytest.mark.parametrize(
    ("cfg", "expected"),
    [
        pytest.param(
            {"pe_encoder_path": "/models/pee.nemo"},
            "Nemotron3_5TranscribeForConditionalGeneration",
            id="transcribe",
        ),
        pytest.param({}, "NeMoSpeechLMForConditionalGeneration", id="no-pe-encoder"),
        pytest.param({"architectures": ["Custom"]}, "Custom", id="explicit-name-kept"),
    ],
)
def test_save_pretrained_names_architecture_after_structure(tmp_path, monkeypatch, cfg, expected):
    captured = {}

    def fake_save_pretrained(_self, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(PyTorchModelHubMixin, "save_pretrained", fake_save_pretrained)
    model = object.__new__(_DummyHubModel)
    model.cfg = cfg
    model.llm = SimpleNamespace(config=SimpleNamespace(architectures=["NemotronHForCausalLM"]))

    model.save_pretrained(tmp_path)

    assert captured["config"]["architectures"] == [expected]


def test_inject_local_artifact_paths_salm_config(tmp_path):
    _write_local_export_artifacts(tmp_path)
    cfg = {
        "pretrained_llm": "remote-llm",
        "pretrained_asr": "remote-asr",
    }

    _inject_local_artifact_paths(cfg, str(tmp_path), _cached_file_kwargs())

    assert cfg["pretrained_llm"] == str(tmp_path / "llm_backbone")
    assert cfg["pretrained_asr"] == "remote-asr"
    assert cfg["tokenizer_path"] == str(tmp_path)


def test_inject_local_artifact_paths_duplex_eartts_config(tmp_path):
    _write_local_export_artifacts(tmp_path)
    cfg = {
        "pretrained_lm_name": "remote-llm",
        "tts_config": {},
    }

    _inject_local_artifact_paths(cfg, str(tmp_path), _cached_file_kwargs())

    assert cfg["pretrained_lm_name"] == str(tmp_path / "llm_backbone")
    assert cfg["tokenizer_path"] == str(tmp_path)


def test_from_pretrained_loads_alternate_local_weights_path(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text("{}")
    weights_path = tmp_path / "model_ctc.safetensors"
    save_file({"weight": torch.ones(1)}, weights_path)

    def fake_cached_file(_model_id, filename, **_kwargs):
        return str(config_path) if filename == hf_hub.CONFIG_NAME else None

    captured = {}

    def fake_load(_cls, model, model_file, map_location, strict):
        captured.update(model_file=model_file, map_location=map_location, strict=strict)
        return model

    monkeypatch.setattr(hf_hub, "cached_file", fake_cached_file)
    monkeypatch.setattr(_DummyHubModel, "_load_as_safetensor", classmethod(fake_load))

    model = _DummyHubModel._from_pretrained(
        model_id=str(tmp_path),
        revision=None,
        cache_dir=None,
        force_download=False,
        local_files_only=True,
        token=None,
        weights_path=weights_path,
    )

    assert isinstance(model, _DummyHubModel)
    assert captured == {"model_file": str(weights_path), "map_location": "cpu", "strict": False}


def test_attach_bundled_ctc_timestamp_sets_encoder_artifact_path(tmp_path):
    weights_path = tmp_path / "model_ctc.safetensors"
    save_file(
        {"weight": torch.ones(1)},
        weights_path,
        metadata={"ctc_timestamp_format": CTC_TIMESTAMP_ARTIFACT_FORMAT},
    )
    encoder = SimpleNamespace(supports_ctc_timestamp_inputs=True, ctc_timestamp_model_path=None)
    model = SimpleNamespace(perception=SimpleNamespace(encoder=encoder))

    _attach_bundled_ctc_timestamp(model, weights_path)

    assert encoder.ctc_timestamp_model_path == str(weights_path.resolve())


def test_inject_local_artifact_paths_no_artifacts_keeps_old_config(tmp_path):
    cfg = {
        "pretrained_llm": "remote-llm",
        "pretrained_weights": True,
    }

    _inject_local_artifact_paths(cfg, str(tmp_path), _cached_file_kwargs())

    assert cfg == {
        "pretrained_llm": "remote-llm",
        "pretrained_weights": True,
    }


@pytest.mark.unit
def test_hub_config_rejects_external_resolvers_before_model_init(tmp_path, monkeypatch):
    config = tmp_path / 'config.json'
    config.write_text('model:\n  metadata: ${oc.env:MODEL_TEST_VALUE,unset}\n')
    monkeypatch.setattr(hf_hub, 'cached_file', lambda *args, **kwargs: str(config))
    with pytest.raises(ValueError, match='resolver'):
        _DummyHubModel._from_pretrained(
            model_id=str(tmp_path),
            revision=None,
            cache_dir=None,
            force_download=False,
            local_files_only=True,
            token=None,
        )


@pytest.mark.unit
@pytest.mark.parametrize('mode', ['ordinary', 'local', 'distributed'])
@pytest.mark.parametrize('child_weights', [None, False, True])
def test_hub_aliases_observe_runtime_configuration(tmp_path, monkeypatch, mode, child_weights):
    from omegaconf import OmegaConf

    _write_local_export_artifacts(tmp_path)
    weights = tmp_path / hf_hub.SAFETENSORS_SINGLE_FILE
    save_file({'weight': torch.ones(1)}, weights)
    source = {
        'use_nemo_automodel': True,
        'pretrained_weights': True,
        'pretrained_llm_weights': '${pretrained_weights}' if child_weights is None else child_weights,
        'pretrained_asr_weights': '${pretrained_weights}' if child_weights is None else child_weights,
        'pretrained_llm': 'remote-llm',
        'tokenizer_path': 'remote-tokenizer',
        'tokenizer_alias': '${tokenizer_path}',
        'backbone_alias': '${pretrained_llm}',
        'torch_dtype': 'float32',
        'dtype_alias': '${torch_dtype}',
        'init_configure_model': True,
        'init_alias': '${init_configure_model}',
        'trust_remote_code': True,
        'trust_alias': '${trust_remote_code}',
        'model': {'trust_remote_code': True, 'trust_alias': '${.trust_remote_code}'},
        'width': 4,
        'double_width': '${multiply:${width},2}',
    }
    OmegaConf.save(OmegaConf.create(source), tmp_path / hf_hub.CONFIG_NAME)

    def cached_file(_model_id, filename, **kwargs):
        path = tmp_path / filename
        return str(path) if path.exists() else None

    def from_pretrained(cls, **kwargs):
        return cls(cfg=kwargs['cfg'])

    monkeypatch.setattr(hf_hub, 'cached_file', cached_file)
    monkeypatch.setattr(PyTorchModelHubMixin, '_from_pretrained', classmethod(from_pretrained))
    monkeypatch.setattr(_DummyHubModel, '_load_as_safetensor', classmethod(lambda cls, model, *args: model))
    monkeypatch.setattr(_DummyHubModel, 'configure_model', lambda self, **kwargs: None, raising=False)
    monkeypatch.setattr(hf_hub, '_load_state_dict_with_dtensors', lambda *args, **kwargs: None)
    kwargs = {}
    if mode == 'local':
        kwargs['weights_path'] = weights
    elif mode == 'distributed':
        kwargs['distributed_setup'] = SimpleNamespace(mesh_context=SimpleNamespace(device_mesh=object()))
    model = _DummyHubModel._from_pretrained(
        model_id=str(tmp_path),
        revision=None,
        cache_dir=None,
        force_download=False,
        local_files_only=True,
        token=None,
        torch_dtype=torch.bfloat16,
        **kwargs,
    )
    expected = False if child_weights is None else child_weights
    assert model.cfg['pretrained_weights'] is False
    assert model.cfg['pretrained_llm_weights'] is expected
    assert model.cfg['pretrained_asr_weights'] is expected
    assert model.cfg['trust_alias'] is False
    assert model.cfg['model']['trust_alias'] is False
    assert model.cfg['init_alias'] is (mode != 'distributed')
    assert model.cfg['dtype_alias'] == 'bfloat16'
    assert model.cfg['tokenizer_alias'] == str(tmp_path)
    assert model.cfg['backbone_alias'] == str(tmp_path / 'llm_backbone')
    assert model.cfg['double_width'] == 8


@pytest.mark.unit
@pytest.mark.parametrize('field', ['trust_remote_code', 'pretrained_weights', 'init_configure_model', 'torch_dtype'])
def test_hub_rejects_external_resolvers_in_overwritten_fields(tmp_path, monkeypatch, field):
    from omegaconf import OmegaConf

    source = {'use_nemo_automodel': True, field: '${oc.env:MODEL_TEST_VALUE,unset}'}
    config = tmp_path / hf_hub.CONFIG_NAME
    OmegaConf.save(OmegaConf.create(source), config)
    monkeypatch.setattr(hf_hub, 'cached_file', lambda *args, **kwargs: str(config))
    with pytest.raises(ValueError, match='resolver'):
        _DummyHubModel._from_pretrained(
            model_id=str(tmp_path),
            revision=None,
            cache_dir=None,
            force_download=False,
            local_files_only=True,
            token=None,
            torch_dtype=torch.bfloat16,
        )


@pytest.mark.unit
def test_from_pretrained_partial_checkpoint_preserves_constructor_init_and_buffers(tmp_path):
    import json

    class _PartialModel(torch.nn.Module, HFHubMixin):
        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            # Constructor-only parameter (no reset_parameters hook, no HF owner).
            raw = torch.full((4, 4), float("nan"))
            torch.nn.init.normal_(raw, mean=0.0, std=0.02)
            self.init_hidden = torch.nn.Parameter(raw)
            self.bn = torch.nn.BatchNorm1d(2)

    (tmp_path / hf_hub.CONFIG_NAME).write_text(json.dumps({"dummy": True}))
    # Omit init_hidden and bn.bias, while saving non-default BatchNorm buffers and bn.weight.
    save_file(
        {
            "bn.weight": torch.tensor([2.0, 2.0]),
            "bn.running_mean": torch.tensor([3.0, 3.0]),
            "bn.running_var": torch.tensor([5.0, 5.0]),
            "bn.num_batches_tracked": torch.tensor(7),
        },
        tmp_path / hf_hub.SAFETENSORS_SINGLE_FILE,
    )

    loaded = _PartialModel.from_pretrained(str(tmp_path), local_files_only=True, strict=False)
    assert torch.isfinite(loaded.init_hidden).all()
    assert torch.isfinite(loaded.bn.bias).all()
    torch.testing.assert_close(loaded.bn.weight.data, torch.tensor([2.0, 2.0]))
    torch.testing.assert_close(loaded.bn.running_mean, torch.tensor([3.0, 3.0]))
    torch.testing.assert_close(loaded.bn.running_var, torch.tensor([5.0, 5.0]))
    assert int(loaded.bn.num_batches_tracked.item()) == 7


@pytest.mark.unit
def test_hf_hub_fast_init_full_and_partial_safetensors(tmp_path):
    class _ToyHubModule(torch.nn.Module, HFHubMixin):
        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            self.embed = torch.nn.Embedding(16, 8)
            self.proj = torch.nn.Linear(8, 8, bias=True)
            self.head = torch.nn.Linear(8, 16, bias=False)
            self.norm = torch.nn.LayerNorm(8)
            self.register_buffer("inv_freq", torch.arange(4, dtype=torch.float32), persistent=False)
            if cfg.get("tie_weights", True):
                self.head.weight = self.embed.weight

    torch.manual_seed(0)
    ref = _ToyHubModule({"tie_weights": True})
    ref_dir = tmp_path / "full"
    ref_dir.mkdir()
    (ref_dir / "config.json").write_text('{"tie_weights": true}')
    save_model(ref, str(ref_dir / "model.safetensors"))

    loaded = _ToyHubModule.from_pretrained(str(ref_dir), local_files_only=True, strict=False)
    assert loaded.head.weight is loaded.embed.weight
    for name, p in ref.named_parameters(remove_duplicate=False):
        assert torch.equal(dict(loaded.named_parameters(remove_duplicate=False))[name], p)
    assert torch.equal(loaded.inv_freq, ref.inv_freq)

    # Partial checkpoint: omit proj.bias and embed/head -> unloaded params must be cleanly re-initialized
    # while loaded params (proj.weight, norm.*) remain bitwise identical.
    partial_dir = tmp_path / "partial"
    partial_dir.mkdir()
    (partial_dir / "config.json").write_text('{"tie_weights": false}')
    save_file(
        {
            "proj.weight": ref.proj.weight.detach().clone(),
            "norm.weight": ref.norm.weight.detach().clone(),
            "norm.bias": ref.norm.bias.detach().clone(),
        },
        str(partial_dir / "model.safetensors"),
    )

    partial = _ToyHubModule.from_pretrained(str(partial_dir), local_files_only=True, strict=False)
    assert torch.equal(partial.proj.weight, ref.proj.weight)
    assert torch.equal(partial.norm.weight, ref.norm.weight)
    assert torch.equal(partial.norm.bias, ref.norm.bias)
    assert torch.isfinite(partial.proj.bias).all()
    assert torch.isfinite(partial.embed.weight).all()
    assert torch.isfinite(partial.head.weight).all()
    assert partial.embed.weight.abs().sum().item() > 0
    assert partial.head.weight.abs().sum().item() > 0


@pytest.mark.unit
def test_hf_hub_fast_init_qwen3_lora_tied_weights_and_rope_buffers(tmp_path):
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM

    class _QwenLoraHubModel(torch.nn.Module, HFHubMixin):
        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            qcfg = Qwen3Config(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                tie_word_embeddings=True,
            )
            base = Qwen3ForCausalLM(qcfg)
            self.llm = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))

    torch.manual_seed(7)
    ref = _QwenLoraHubModel({})
    ckpt_dir = tmp_path / "qwen_lora"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text("{}")
    save_model(ref, str(ckpt_dir / "model.safetensors"))

    loaded = _QwenLoraHubModel.from_pretrained(str(ckpt_dir), local_files_only=True, strict=False)
    assert loaded.llm.base_model.model.lm_head.weight is loaded.llm.base_model.model.model.embed_tokens.weight
    for name, p in ref.named_parameters(remove_duplicate=False):
        assert torch.equal(dict(loaded.named_parameters(remove_duplicate=False))[name], p)
    for name, b in ref.named_buffers():
        assert torch.equal(dict(loaded.named_buffers())[name], b)

    ids = torch.randint(0, 128, (2, 6))
    ref.eval()
    loaded.eval()
    with torch.no_grad():
        assert torch.equal(ref.llm(ids).logits, loaded.llm(ids).logits)


@pytest.mark.unit
def test_hf_hub_fast_init_keyword_tensor_initializer_roundtrip(tmp_path):
    class _KeywordInitHubModule(torch.nn.Module, HFHubMixin):
        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            self.weight = torch.nn.Parameter(torch.nn.init.xavier_uniform_(tensor=torch.empty(2, 2)))

    torch.manual_seed(0)
    ref = _KeywordInitHubModule({})
    ckpt_dir = tmp_path / "kw_init"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text("{}")
    save_model(ref, str(ckpt_dir / "model.safetensors"))

    loaded = _KeywordInitHubModule.from_pretrained(str(ckpt_dir), local_files_only=True, strict=True)
    assert loaded.weight.shape == (2, 2)
    torch.testing.assert_close(loaded.weight, ref.weight, rtol=0, atol=0)
