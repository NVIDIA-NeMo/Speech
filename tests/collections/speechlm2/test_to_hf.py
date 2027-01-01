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
"""Unit tests for ``examples/speechlm2/to_hf.py::prepare_for_vllm``.

The script lives under ``examples/`` (not an importable package), so we load
it via ``importlib`` and patch ``AutoTokenizer`` / ``_detect_vllm_architecture``
to avoid any network or real-model dependencies.
"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file
from torch.distributed.checkpoint import save as save_dcp
from torch.distributed.checkpoint.api import CheckpointException

_TO_HF_PATH = Path(__file__).parents[3] / "examples" / "speechlm2" / "to_hf.py"
_spec = importlib.util.spec_from_file_location("to_hf_for_test", _TO_HF_PATH)
to_hf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(to_hf)

AUDIO_TOKEN = "<|audio|>"
CHAT_TEMPLATE_INLINE = "{% for msg in messages %}{{msg.content}}{% endfor %}"
CHAT_TEMPLATE_LARGE = "{% for msg in messages %}" + "X" * 4096 + "{{msg.content}}{% endfor %}"


class _FakeTokenizer:
    """Minimal stand-in for an HF ``AutoTokenizer`` instance.

    Mimics only the surface used by ``prepare_for_vllm``:
      * ``get_vocab`` / ``add_special_tokens``
      * ``save_pretrained`` (writes tokenizer_config.json, optionally
        splitting a large chat_template into a separate .jinja file)
      * ``eos_token_id``
    """

    def __init__(
        self,
        *,
        vocab_tokens=(),
        chat_template=CHAT_TEMPLATE_INLINE,
        split_chat_template=False,
        tokenizer_class="Qwen2Tokenizer",
        eos_token_id=42,
        pad_token=None,
    ):
        self._vocab = {tok: i for i, tok in enumerate(vocab_tokens)}
        self._chat_template = chat_template
        self._split_chat_template = split_chat_template
        self._tokenizer_class = tokenizer_class
        self.eos_token_id = eos_token_id
        self.pad_token = pad_token
        self.add_special_tokens_calls = []

    @property
    def pad_token_id(self):
        return self._vocab.get(self.pad_token)

    def get_vocab(self):
        return dict(self._vocab)

    def add_special_tokens(self, special_tokens_dict):
        added = special_tokens_dict.get("additional_special_tokens", [])
        for tok in added:
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab)
        self.add_special_tokens_calls.append(added)
        return len(added)

    def save_pretrained(self, output_dir):
        output_dir = Path(output_dir)
        # Transformers writes extra_special_tokens as a LIST (not dict); mimic
        # that here so the dict-form coercion in to_hf.py is exercised.
        tok_cfg = {
            "tokenizer_class": self._tokenizer_class,
            "extra_special_tokens": [AUDIO_TOKEN],
        }
        if self.pad_token is not None:
            tok_cfg["pad_token"] = self.pad_token
        if self._split_chat_template:
            (output_dir / "chat_template.jinja").write_text(self._chat_template)
        else:
            tok_cfg["chat_template"] = self._chat_template
        (output_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg))
        (output_dir / "tokenizer.json").write_text('{"fake": true}')


def _seed_output_dir(tmp_path, llm_arch="Qwen2ForCausalLM"):
    """Pre-populate ``output_dir`` with what ``save_hf_checkpoint`` would write."""
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": [llm_arch],
                "hidden_size": 2048,
                "num_hidden_layers": 24,
                "audio_token_index": 17,
                "image_token_index": 18,
            }
        )
    )
    return tmp_path


class _FakeLLMConfig:
    def save_pretrained(self, output_dir):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen2",
                    "architectures": ["Qwen2ForCausalLM"],
                    "hidden_size": 2048,
                }
            )
        )


class _FakeExportModel:
    cfg = {
        "pretrained_llm": "fake-model",
        "pretrained_asr": "fake-asr",
        "pretrained_weights": False,
        "dtype": "bf16",
        "torch_dtype": "bf16",
        "audio_locator_tag": AUDIO_TOKEN,
    }
    llm = type("_FakeLLM", (), {"config": _FakeLLMConfig()})()


class _FakeMTPBackboneConfig(_FakeLLMConfig):
    num_nextn_predict_layers = 1
    mtp_hybrid_override_pattern = None
    mtp_layers_block_type = ["attention", "moe"]


class _FakeMTPExportModel:
    cfg = {
        "pretrained_llm": "fake-model",
        "pretrained_asr": "fake-asr",
        "pretrained_weights": False,
        "compute_mtp": True,
        "mtp": None,
        "dtype": "bf16",
        "torch_dtype": "bf16",
        "audio_locator_tag": AUDIO_TOKEN,
    }
    llm = type(
        "_FakeMTPLLM",
        (),
        {
            "config": _FakeMTPBackboneConfig(),
            "mtp_config": SimpleNamespace(num_layers=1, use_repeated_layer=False),
        },
    )()


class _FakeExplicitMTPExportModel:
    cfg = {
        **_FakeMTPExportModel.cfg,
        "compute_mtp": False,
        "mtp": {
            "enabled": True,
            "num_nextn_predict_layers": 1,
            "use_repeated_layer": False,
            "hybrid_override_pattern": "*E",
        },
    }
    llm = _FakeMTPExportModel.llm


class _FakeStaleLegacyMTPExportModel:
    cfg = {
        **_FakeMTPExportModel.cfg,
        "compute_mtp": True,
        "mtp": None,
    }
    llm = type(
        "_FakeDisabledMTPLLM",
        (),
        {
            "config": type(
                "_FakeDisabledMTPBackboneConfig",
                (_FakeLLMConfig,),
                {"num_nextn_predict_layers": 0},
            )(),
            "mtp_config": None,
        },
    )()


def test_hf_export_config_persists_built_mtp_pattern_without_mutating_recipe():
    """A preserved native head's physical pattern must override stale recipe metadata."""
    model = SimpleNamespace(
        cfg={
            "mtp": {
                "enabled": True,
                "hybrid_override_pattern": "*",
                "num_nextn_predict_layers": 1,
            }
        },
        llm=SimpleNamespace(config=SimpleNamespace(mtp_hybrid_override_pattern="*E", num_nextn_predict_layers=1)),
    )

    config = to_hf._hf_export_config(model, "bfloat16")

    assert config["mtp"]["hybrid_override_pattern"] == "*E"
    assert model.cfg["mtp"]["hybrid_override_pattern"] == "*"


def test_hf_export_config_persists_built_list_form_mtp_pattern():
    """A native list-form head must override stale replacement-recipe metadata."""
    model = SimpleNamespace(
        cfg={
            "mtp": {
                "enabled": True,
                "hybrid_override_pattern": "*",
                "num_nextn_predict_layers": 1,
            }
        },
        llm=SimpleNamespace(
            config=SimpleNamespace(
                mtp_hybrid_override_pattern=None,
                mtp_layers_block_type=["attention", "moe"],
                num_nextn_predict_layers=1,
            )
        ),
    )

    config = to_hf._hf_export_config(model, "bfloat16")

    assert config["mtp"]["hybrid_override_pattern"] == "*E"
    assert model.cfg["mtp"]["hybrid_override_pattern"] == "*"


def test_hf_export_config_does_not_persist_remote_code_trust():
    model = SimpleNamespace(cfg={"trust_remote_code": True})

    config = to_hf._hf_export_config(model, "bfloat16")

    assert "trust_remote_code" not in config
    assert model.cfg["trust_remote_code"] is True


def test_hf_export_config_persists_built_non_repeated_mtp_depth():
    """A preserved native head's actual depth must override stale recipe metadata."""
    model = SimpleNamespace(
        cfg={
            "mtp": {
                "enabled": True,
                "hybrid_override_pattern": "*",
                "num_nextn_predict_layers": 4,
                "use_repeated_layer": False,
            }
        },
        llm=SimpleNamespace(config=SimpleNamespace(mtp_hybrid_override_pattern="*E", num_nextn_predict_layers=1)),
    )

    config = to_hf._hf_export_config(model, "bfloat16")

    assert config["mtp"]["num_nextn_predict_layers"] == 1
    assert model.cfg["mtp"]["num_nextn_predict_layers"] == 4


def test_hf_export_config_keeps_logical_depth_for_repeated_mtp():
    model = SimpleNamespace(
        cfg={
            "mtp": {
                "enabled": True,
                "hybrid_override_pattern": "*",
                "num_nextn_predict_layers": 4,
                "use_repeated_layer": True,
            }
        },
        llm=SimpleNamespace(
            config=SimpleNamespace(mtp_hybrid_override_pattern="*E", num_nextn_predict_layers=1),
            mtp_config=SimpleNamespace(num_layers=4, use_repeated_layer=True),
        ),
    )

    config = to_hf._hf_export_config(model, "bfloat16")

    assert config["mtp"]["num_nextn_predict_layers"] == 4


@pytest.mark.parametrize("depth", [False, 0, -1])
def test_hf_export_config_rejects_invalid_built_mtp_depth(depth):
    model = SimpleNamespace(
        cfg={
            "mtp": {
                "enabled": True,
                "hybrid_override_pattern": "*",
                "num_nextn_predict_layers": 1,
            }
        },
        llm=SimpleNamespace(config=SimpleNamespace(mtp_hybrid_override_pattern="*", num_nextn_predict_layers=depth)),
    )

    with pytest.raises(ValueError, match="num_nextn_predict_layers"):
        to_hf._hf_export_config(model, "bfloat16")


@pytest.mark.parametrize("pattern", ["", 3])
def test_hf_export_config_rejects_invalid_built_mtp_pattern(pattern):
    model = SimpleNamespace(
        cfg={
            "mtp": {
                "enabled": True,
                "hybrid_override_pattern": "*",
                "num_nextn_predict_layers": 1,
            }
        },
        llm=SimpleNamespace(config=SimpleNamespace(mtp_hybrid_override_pattern=pattern, num_nextn_predict_layers=1)),
    )

    with pytest.raises(ValueError, match="mtp_hybrid_override_pattern"):
        to_hf._hf_export_config(model, "bfloat16")


def test_save_hf_checkpoint_validates_config_before_writing_weights(tmp_path):
    model = SimpleNamespace(
        cfg={
            "mtp": {
                "enabled": True,
                "hybrid_override_pattern": "*",
                "num_nextn_predict_layers": 1,
            }
        },
        llm=SimpleNamespace(config=SimpleNamespace(mtp_hybrid_override_pattern="", num_nextn_predict_layers=1)),
    )
    cfg = to_hf.HfExportConfig(
        class_path="fake.Class",
        ckpt_path="fake.ckpt",
        ckpt_config="fake.yaml",
        output_dir=str(tmp_path),
    )

    with pytest.raises(ValueError, match="mtp_hybrid_override_pattern"):
        to_hf.save_hf_checkpoint(model, {"weight": torch.zeros(1)}, cfg)

    assert not (tmp_path / "model.safetensors").exists()


def test_save_hf_checkpoint_writes_llm_backbone_config(tmp_path):
    cfg = to_hf.HfExportConfig(
        class_path="fake.Class",
        ckpt_path="fake.ckpt",
        ckpt_config="fake.yaml",
        output_dir=str(tmp_path),
        dtype="bfloat16",
    )
    to_hf.save_hf_checkpoint(_FakeExportModel(), {"weight": torch.zeros(1)}, cfg)

    root_cfg = json.loads((tmp_path / "config.json").read_text())
    llm_cfg = json.loads((tmp_path / "llm_backbone" / "config.json").read_text())

    assert "llm_config" not in root_cfg
    assert root_cfg["pretrained_llm"] == "fake-model"
    assert root_cfg["dtype"] == "bfloat16"
    assert root_cfg["torch_dtype"] == "bfloat16"
    assert llm_cfg["model_type"] == "qwen2"
    assert llm_cfg["architectures"] == ["Qwen2ForCausalLM"]
    assert _FakeExportModel.cfg["dtype"] == "bf16"


@pytest.mark.parametrize("mtp_layers", [0, 1])
def test_nemotron_backbone_export_preserves_portable_topology(tmp_path, mtp_layers):
    from transformers import AutoConfig, NemotronHConfig

    blocks = ["mamba", "moe", "attention", "mlp"]
    config = NemotronHConfig(
        layers_block_type=blocks,
        mtp_layers_block_type=["attention", "moe"],
        num_nextn_predict_layers=mtp_layers,
        architectures=["NemotronHForCausalLM"],
    )
    before = config.to_dict()
    model = SimpleNamespace(llm=SimpleNamespace(config=config))

    to_hf.save_llm_backbone_config(model, tmp_path)

    backbone_dir = tmp_path / "llm_backbone"
    saved = json.loads((backbone_dir / "config.json").read_text())
    assert saved["layers_block_type"] == blocks
    assert saved["mtp_layers_block_type"] == ["attention", "moe"]
    assert saved["num_nextn_predict_layers"] == mtp_layers
    assert config.to_dict() == before
    reloaded = AutoConfig.from_pretrained(backbone_dir, local_files_only=True)
    assert reloaded.hybrid_override_pattern == "ME*-"
    assert reloaded.mtp_hybrid_override_pattern == "*E"
    assert reloaded.num_nextn_predict_layers == mtp_layers
    assert tuple(reloaded.time_step_limit) == tuple(config.time_step_limit)

    # The serving wrapper must embed the same portable config, not the live one.
    _seed_output_dir(tmp_path)
    tokenizer = _FakeTokenizer(vocab_tokens=("a", AUDIO_TOKEN))
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer):
        to_hf.prepare_for_vllm(str(tmp_path), _FakeExportModel.cfg)
    wrapper = json.loads((tmp_path / "config.json").read_text())
    assert wrapper["llm_config"] == saved


_REMOTE_NEMOTRON_CONFIG_CODE = '''
from transformers import PretrainedConfig


class RemoteNemotronHConfig(PretrainedConfig):
    model_type = "nemotron_h"

    def __init__(self, layers_block_type=("mamba", "attention"), vocab_size=100, **kwargs):
        self.layers_block_type = list(layers_block_type)
        self.vocab_size = vocab_size
        super().__init__(**kwargs)
'''


@pytest.mark.parametrize("trust_remote_code", [True, False])
def test_nemotron_remote_code_backbone_export_is_reloadable(tmp_path, trust_remote_code):
    """A Nemotron-H backbone export must reload whether training used the remote or the native config class.

    With ``trust_remote_code=False`` (the SALMAutomodel default) the native Transformers class is used, but it
    keeps the source ``auto_map``; the export must not advertise remote code it does not ship.
    """
    from transformers import AutoConfig

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "configuration_nemotron_h.py").write_text(_REMOTE_NEMOTRON_CONFIG_CODE)
    (src_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "nemotron_h",
                "architectures": ["NemotronHForCausalLM"],
                "auto_map": {"AutoConfig": "configuration_nemotron_h.RemoteNemotronHConfig"},
                "layers_block_type": ["mamba", "attention"],
                "vocab_size": 100,
            }
        )
    )
    config = AutoConfig.from_pretrained(src_dir, trust_remote_code=trust_remote_code)
    model = SimpleNamespace(llm=SimpleNamespace(config=config))
    output_dir = tmp_path / "out"

    to_hf.save_llm_backbone_config(model, output_dir)

    backbone_dir = output_dir / "llm_backbone"
    saved = json.loads((backbone_dir / "config.json").read_text())
    assert saved["layers_block_type"] == ["mamba", "attention"]
    # vLLM prep reloads the exported backbone config with trust_remote_code=True.
    reloaded = AutoConfig.from_pretrained(backbone_dir, trust_remote_code=True)
    assert type(reloaded).__name__ == type(config).__name__
    assert type(reloaded).__module__.startswith("transformers_modules.") == trust_remote_code
    # Newer native classes normalize the portable on-disk names in memory; compare in-memory topologies.
    assert reloaded.layers_block_type == config.layers_block_type
    if trust_remote_code:
        assert (backbone_dir / "configuration_nemotron_h.py").exists()
    else:
        # The native class wrote config.json; the source ``auto_map`` would point at code it was not saved with.
        assert "auto_map" not in saved

    # vLLM prep (which also writes the tokenizer) must succeed on this export.
    _seed_output_dir(output_dir)
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_FakeTokenizer()):
        to_hf.prepare_for_vllm(str(output_dir), {"pretrained_llm": "fake-model", "audio_locator_tag": AUDIO_TOKEN})
    assert (output_dir / "tokenizer_config.json").exists()


def test_try_prepare_for_vllm_raises_when_backbone_export_has_no_tokenizer(tmp_path):
    """A failed prep must not exit cleanly with a bundled backbone config but no tokenizer to load it with."""
    output_dir = _seed_output_dir(tmp_path)
    (output_dir / "llm_backbone").mkdir()
    (output_dir / "llm_backbone" / "config.json").write_text(json.dumps({"model_type": "nemotron_h"}))

    with patch.object(to_hf, "_detect_vllm_architecture", side_effect=ValueError("cannot load backbone config")):
        with pytest.raises(RuntimeError, match="no tokenizer was written"):
            to_hf._try_prepare_for_vllm(
                str(output_dir), {"pretrained_llm": "fake-model", "audio_locator_tag": AUDIO_TOKEN}
            )

    # An explicit tokenizer_path keeps the HF-only export loadable: the HF loader only redirects the
    # backbone config, so prep failure stays a warning.
    with patch.object(to_hf, "_detect_vllm_architecture", side_effect=ValueError("cannot load backbone config")):
        to_hf._try_prepare_for_vllm(
            str(output_dir),
            {"pretrained_llm": "fake-model", "audio_locator_tag": AUDIO_TOKEN, "tokenizer_path": "fake-tokenizer"},
        )
    assert not (output_dir / "tokenizer_config.json").exists()

    # Non-SALM exports (e.g. DuplexSTTModel / DuplexS2SModel) have no audio_locator_tag and are not vLLM
    # targets: prep is skipped with a warning, as before, even with a bundled backbone and no tokenizer.
    to_hf._try_prepare_for_vllm(str(output_dir), {"pretrained_llm": "fake-model"})
    assert not (output_dir / "tokenizer_config.json").exists()

    # Without a bundled backbone config, the HF-only export stays loadable and prep failure is a warning.
    (output_dir / "llm_backbone" / "config.json").unlink()
    with patch.object(to_hf, "_detect_vllm_architecture", side_effect=ValueError("cannot load backbone config")):
        to_hf._try_prepare_for_vllm(
            str(output_dir), {"pretrained_llm": "fake-model", "audio_locator_tag": AUDIO_TOKEN}
        )


def test_save_hf_checkpoint_accepts_bf16_export_dtype(tmp_path):
    cfg = to_hf.HfExportConfig(
        class_path="fake.Class",
        ckpt_path="fake.ckpt",
        ckpt_config="fake.yaml",
        output_dir=str(tmp_path),
        dtype="bf16",
    )
    to_hf.save_hf_checkpoint(_FakeExportModel(), {"weight": torch.zeros(1)}, cfg)

    root_cfg = json.loads((tmp_path / "config.json").read_text())
    state_dict = load_file(tmp_path / "model.safetensors")

    assert root_cfg["dtype"] == "bfloat16"
    assert root_cfg["torch_dtype"] == "bfloat16"
    assert state_dict["weight"].dtype == torch.bfloat16


def test_save_hf_checkpoint_preserves_adapter_forced_fp32_tensors(tmp_path):
    class _Adapter:
        @staticmethod
        def forced_hf_dtype_mapping(state_dict):
            return {"mamba_state": "F32"}

    model = _FakeExportModel()
    model.llm = SimpleNamespace(config=_FakeLLMConfig(), state_dict_adapter=_Adapter())
    cfg = to_hf.HfExportConfig(
        class_path="fake.Class",
        ckpt_path="fake.ckpt",
        ckpt_config="fake.yaml",
        output_dir=str(tmp_path),
        dtype="bfloat16",
    )
    to_hf.save_hf_checkpoint(
        model,
        {"mamba_state": torch.ones(1), "ordinary_weight": torch.ones(1)},
        cfg,
    )
    exported = load_file(tmp_path / "model.safetensors")

    assert exported["mamba_state"].dtype == torch.float32
    assert exported["ordinary_weight"].dtype == torch.bfloat16


def test_hf_export_config_embeds_portable_phpee_architecture():
    original_cfg = {
        "pe_encoder_path": "/models/placeholderParallelExpertEncoder.nemo",
        "pe_encoder_overrides": {
            "speaker_feature_config_version": 1,
            "speaker_feature_mode": "thresholded",
            "speaker_activity_threshold": 0.5,
        },
    }
    pe_encoder = SimpleNamespace(
        _bundle_config=OmegaConf.create(
            {
                "target": "ParallelExpertEncoderPT",
                "chunk_size_seconds": 15.0,
                "asr_chunk_size_seconds": 10.0,
                "diar_chunk_size_seconds": 20.0,
                "align_diarization_output_resolution": True,
            }
        ),
        asr_normalize_type="per_feature",
        diar_normalize_type="per_feature",
        chunk_size_seconds=30.0,
        frame_shift_seconds=0.01,
        missing_rttm_target=-1.0,
        speaker_feature_mode="thresholded",
        speaker_activity_threshold=0.5,
        spk_kernel_scale=1.0,
        allow_padded_fallback=True,
    )
    model = SimpleNamespace(cfg=original_cfg, perception=SimpleNamespace(encoder=pe_encoder))

    exported = to_hf._hf_export_config(model, "bfloat16")

    assert exported["pe_encoder_path"] is None
    assert exported["pe_encoder_config"]["allow_padded_fallback"] is True
    assert exported["pe_encoder_config"]["target"] == "ParallelExpertEncoderPT"
    assert exported["pe_encoder_config"]["speaker_feature_config_version"] == 1
    assert exported["pe_encoder_config"]["speaker_feature_mode"] == "thresholded"
    assert exported["pe_encoder_config"]["speaker_activity_threshold"] == 0.5
    assert exported["pe_encoder_config"]["diar_normalize_type"] == "per_feature"
    assert exported["pe_encoder_config"]["chunk_size_seconds"] == 30.0
    assert "asr_chunk_size_seconds" not in exported["pe_encoder_config"]
    assert "diar_chunk_size_seconds" not in exported["pe_encoder_config"]
    assert "align_diarization_output_resolution" not in exported["pe_encoder_config"]
    assert "pe_encoder_overrides" not in exported
    assert original_cfg["pe_encoder_overrides"]["speaker_feature_mode"] == "thresholded"

    pe_encoder.chunk_size_seconds = 60.0
    model.cfg = exported
    reexported = to_hf._hf_export_config(model, "bfloat16")
    assert reexported["pe_encoder_path"] is None
    assert reexported["pe_encoder_config"]["chunk_size_seconds"] == 60.0
    assert exported["pe_encoder_config"]["chunk_size_seconds"] == 30.0


@pytest.mark.parametrize("allowed", [False, True])
def test_hf_export_config_embeds_portable_independent_dual_architecture(allowed):
    original_cfg = {
        "speaker_encoder": {"path": "/models/speaker-transformer", "frozen": True},
    }
    dual = SimpleNamespace(
        auxiliary_encoder_config={"_target_": "example.SpeakerEncoder", "d_model": 512},
        freeze_auxiliary=True,
        auxiliary_chunk_size_seconds=120.0,
        asr_chunk_size_seconds=None,
        allow_padded_fallback=allowed,
    )
    model = SimpleNamespace(cfg=original_cfg, perception=SimpleNamespace(encoder=dual))

    exported = to_hf._hf_export_config(model, "bfloat16")

    assert exported["speaker_encoder"] == {
        "encoder_config": {"_target_": "example.SpeakerEncoder", "d_model": 512},
        "frozen": True,
        "chunk_size_seconds": 120.0,
        "asr_chunk_size_seconds": None,
        "allow_padded_fallback": allowed,
    }
    assert "path" not in exported["speaker_encoder"]
    assert original_cfg == {"speaker_encoder": {"path": "/models/speaker-transformer", "frozen": True}}


def test_save_hf_checkpoint_writes_explicit_mtp_contract(tmp_path):
    """Nemotron 3.5 list-form topology should export as vLLM's *E pattern."""
    cfg = to_hf.HfExportConfig(
        class_path="fake.Class",
        ckpt_path="fake.ckpt",
        ckpt_config="fake.yaml",
        output_dir=str(tmp_path),
        dtype="bfloat16",
    )

    to_hf.save_hf_checkpoint(_FakeMTPExportModel(), {"weight": torch.zeros(1)}, cfg)

    root_cfg = json.loads((tmp_path / "config.json").read_text())
    assert root_cfg["mtp"] == {
        "enabled": True,
        "num_nextn_predict_layers": 1,
        "use_repeated_layer": False,
        "hybrid_override_pattern": "*E",
    }


def test_save_hf_checkpoint_preserves_explicit_mtp_contract_without_compute_flag(
    tmp_path,
):
    cfg = to_hf.HfExportConfig(
        class_path="fake.Class",
        ckpt_path="fake.ckpt",
        ckpt_config="fake.yaml",
        output_dir=str(tmp_path),
        dtype="bfloat16",
    )

    to_hf.save_hf_checkpoint(_FakeExplicitMTPExportModel(), {"weight": torch.zeros(1)}, cfg)

    root_cfg = json.loads((tmp_path / "config.json").read_text())
    assert root_cfg["mtp"] == _FakeExplicitMTPExportModel.cfg["mtp"]


def test_hf_export_config_disables_stale_legacy_mtp_flag_without_runtime_head():
    exported = to_hf._hf_export_config(_FakeStaleLegacyMTPExportModel(), "bfloat16")

    assert exported["compute_mtp"] is False
    assert exported["mtp"] is None


# ──────────────────────────────────────────────────────────────────────
# Error paths (no mocking required — checks run before any HF calls)
# ──────────────────────────────────────────────────────────────────────


def test_prepare_for_vllm_missing_pretrained_llm(tmp_path):
    with pytest.raises(ValueError, match="pretrained_llm"):
        to_hf.prepare_for_vllm(str(tmp_path), {"audio_locator_tag": AUDIO_TOKEN})


def test_prepare_for_vllm_missing_audio_locator_tag(tmp_path):
    with pytest.raises(ValueError, match="audio_locator_tag"):
        to_hf.prepare_for_vllm(str(tmp_path), {"pretrained_llm": "fake-model"})


def test_detect_vllm_architecture_returns_model_embedding_vocab():
    """Exporter bounds must use the model config, not tokenizer.vocab_size."""
    backbone = SimpleNamespace(architectures=["Qwen2ForCausalLM"], vocab_size=151936)
    with patch("transformers.AutoConfig.from_pretrained", return_value=backbone):
        architecture, vocab_size = to_hf._detect_vllm_architecture({"pretrained_llm": "fake-model"})

    assert architecture == "NeMoSpeechLMForConditionalGeneration"
    assert vocab_size == 151936


def test_detect_vllm_architecture_names_transcribe():
    """A ParallelExpertEncoder on a NemotronH backbone exports under its dedicated architecture name."""
    backbone = SimpleNamespace(architectures=["NemotronHForCausalLM"], vocab_size=131072)
    with patch("transformers.AutoConfig.from_pretrained", return_value=backbone):
        architecture, _ = to_hf._detect_vllm_architecture(
            {"pretrained_llm": "fake-model", "pe_encoder_path": "/models/pee.nemo"}
        )

    assert architecture == "Nemotron3_5TranscribeForConditionalGeneration"


@pytest.mark.parametrize("vocab_size", [None, True, 0, -1])
def test_detect_vllm_architecture_rejects_invalid_model_vocab(vocab_size):
    backbone = SimpleNamespace(architectures=["Qwen2ForCausalLM"], vocab_size=vocab_size)
    with (
        patch("transformers.AutoConfig.from_pretrained", return_value=backbone),
        pytest.raises(ValueError, match="vocab_size"),
    ):
        to_hf._detect_vllm_architecture({"pretrained_llm": "fake-model"})


# ──────────────────────────────────────────────────────────────────────
# Happy paths (mock AutoTokenizer + _detect_vllm_architecture)
# ──────────────────────────────────────────────────────────────────────


def _run_prepare(
    tmp_path,
    fake_tok,
    arch="NeMoSpeechLMForConditionalGeneration",
    llm_arch="Qwen2ForCausalLM",
    backbone_vocab_size=100,
    model_cfg=None,
):
    output_dir = _seed_output_dir(tmp_path, llm_arch=llm_arch)
    with (
        patch.object(
            to_hf,
            "_detect_vllm_architecture",
            return_value=(arch, backbone_vocab_size),
        ),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok),
    ):
        cfg = {"pretrained_llm": "fake-model", "audio_locator_tag": AUDIO_TOKEN}
        cfg.update(model_cfg or {})
        to_hf.prepare_for_vllm(str(output_dir), cfg)
    return output_dir


def test_prepare_for_vllm_patches_config_json(tmp_path):
    """config.json persists the resolved audio ID without legacy token-index fields."""
    output_dir = _run_prepare(tmp_path, _FakeTokenizer())
    cfg = json.loads((output_dir / "config.json").read_text())
    assert cfg["model_type"] == "nemo_speechlm"
    assert cfg["architectures"] == ["NeMoSpeechLMForConditionalGeneration"]
    assert cfg["audio_locator_tag"] == AUDIO_TOKEN
    assert cfg["audio_token_id"] == 0
    assert cfg["speechlm_runtime_added_token_ids"] == [0]
    assert "audio_token_index" not in cfg
    assert "image_token_index" not in cfg
    # Original LLM fields are preserved.
    assert cfg["hidden_size"] == 2048


def test_prepare_for_vllm_embeds_bundled_backbone_config(tmp_path):
    """The vLLM root config must not reload the stale training backbone reference."""
    output_dir = _seed_output_dir(tmp_path)
    backbone_dir = output_dir / "llm_backbone"
    backbone_dir.mkdir()
    backbone_config = {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": 2048,
        "vocab_size": 100,
    }
    (backbone_dir / "config.json").write_text(json.dumps(backbone_config))

    with (
        patch.object(
            to_hf,
            "_detect_vllm_architecture",
            return_value=("NeMoSpeechLMForConditionalGeneration", 100),
        ) as detect_architecture,
        patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=_FakeTokenizer(),
        ),
    ):
        to_hf.prepare_for_vllm(
            str(output_dir),
            {
                "pretrained_llm": "stale-training-model",
                "audio_locator_tag": AUDIO_TOKEN,
            },
        )

    cfg = json.loads((output_dir / "config.json").read_text())
    assert cfg["pretrained_llm"] == "llm_backbone"
    assert cfg["llm_config"] == backbone_config
    detect_architecture.assert_called_once_with(
        {
            "pretrained_llm": str(backbone_dir),
            "audio_locator_tag": AUDIO_TOKEN,
        }
    )


def test_prepare_for_vllm_adds_audio_token_to_vocab(tmp_path):
    """Audio token is registered via add_special_tokens when not already in vocab."""
    fake_tok = _FakeTokenizer(vocab_tokens=["<|im_start|>", "<|im_end|>"])
    _run_prepare(tmp_path, fake_tok)
    assert fake_tok.add_special_tokens_calls == [[AUDIO_TOKEN]]
    assert AUDIO_TOKEN in fake_tok.get_vocab()


def test_prepare_for_vllm_skips_add_if_audio_token_already_in_vocab(tmp_path):
    """Avoid re-adding a token that was already present in the backbone vocab."""
    fake_tok = _FakeTokenizer(vocab_tokens=["<|im_start|>", "<|im_end|>", AUDIO_TOKEN])
    output_dir = _run_prepare(tmp_path, fake_tok)
    cfg = json.loads((output_dir / "config.json").read_text())
    assert cfg["speechlm_runtime_added_token_ids"] == []
    assert fake_tok.add_special_tokens_calls == []


def test_prepare_for_vllm_rejects_invalid_audio_token_id(tmp_path):
    fake_tok = _FakeTokenizer(vocab_tokens=[AUDIO_TOKEN])
    fake_tok._vocab[AUDIO_TOKEN] = -1

    with pytest.raises(ValueError, match="valid ID"):
        _run_prepare(tmp_path, fake_tok)


def test_prepare_for_vllm_rejects_audio_token_outside_padded_embeddings(tmp_path):
    tokens = [f"<extra_{i}>" for i in range(11)] + [AUDIO_TOKEN]
    fake_tok = _FakeTokenizer(vocab_tokens=tokens)

    with pytest.raises(ValueError, match="outside the SpeechLM embedding table"):
        _run_prepare(tmp_path, fake_tok, backbone_vocab_size=1)


def test_prepare_for_vllm_accepts_audio_token_inside_non_boundary_embedding_row(
    tmp_path,
):
    """Qwen-style reserved rows may put the audio token below the model-vocab boundary."""
    fake_tok = _FakeTokenizer(vocab_tokens=["<pad>"])

    output_dir = _run_prepare(tmp_path, fake_tok, backbone_vocab_size=100)

    cfg = json.loads((output_dir / "config.json").read_text())
    assert cfg["audio_token_id"] == fake_tok.get_vocab()[AUDIO_TOKEN] == 1
    assert cfg["speechlm_runtime_added_token_ids"] == [1]
    assert "audio_token_index" not in cfg
    assert "image_token_index" not in cfg


def test_prepare_for_vllm_uses_training_tokenizer_path(tmp_path):
    """Conversion must persist the tokenizer that supplied training token IDs."""
    output_dir = _seed_output_dir(tmp_path)
    fake_tok = _FakeTokenizer()
    with (
        patch.object(
            to_hf,
            "_detect_vllm_architecture",
            return_value=("NeMoSpeechLMForConditionalGeneration", 100),
        ),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok) as load_tokenizer,
    ):
        to_hf.prepare_for_vllm(
            str(output_dir),
            {
                "pretrained_llm": "fake-model",
                "tokenizer_path": "custom-tokenizer",
                "audio_locator_tag": AUDIO_TOKEN,
            },
        )

    load_tokenizer.assert_called_once_with("custom-tokenizer", trust_remote_code=True)


def test_prepare_for_vllm_tokenizer_config_normalized(tmp_path):
    """tokenizer_config.json has dict-form extra_special_tokens + forced tokenizer_class."""
    output_dir = _run_prepare(tmp_path, _FakeTokenizer(tokenizer_class="TokenizersBackend"))
    tok_cfg = json.loads((output_dir / "tokenizer_config.json").read_text())
    assert tok_cfg["tokenizer_class"] == "PreTrainedTokenizerFast"
    assert tok_cfg["extra_special_tokens"] == {"audio_token": AUDIO_TOKEN}


def test_prepare_for_vllm_preserves_inline_chat_template_verbatim(tmp_path):
    """No enable_thinking patching: chat_template is byte-identical after prep."""
    output_dir = _run_prepare(tmp_path, _FakeTokenizer(chat_template=CHAT_TEMPLATE_INLINE))
    tok_cfg = json.loads((output_dir / "tokenizer_config.json").read_text())
    assert tok_cfg["chat_template"] == CHAT_TEMPLATE_INLINE


def test_prepare_for_vllm_rescues_chat_template_jinja_file(tmp_path):
    """Qwen3-style: chat_template split to .jinja file → inlined + file removed."""
    fake_tok = _FakeTokenizer(chat_template=CHAT_TEMPLATE_LARGE, split_chat_template=True)
    output_dir = _run_prepare(tmp_path, fake_tok)
    tok_cfg = json.loads((output_dir / "tokenizer_config.json").read_text())
    assert tok_cfg["chat_template"] == CHAT_TEMPLATE_LARGE
    assert not (output_dir / "chat_template.jinja").exists()


def test_prepare_for_vllm_generation_config(tmp_path):
    """generation_config.json gets written with the tokenizer's eos_token_id."""
    output_dir = _run_prepare(tmp_path, _FakeTokenizer(eos_token_id=99))
    gen_cfg = json.loads((output_dir / "generation_config.json").read_text())
    assert gen_cfg == {"eos_token_id": [99]}


def test_prepare_for_vllm_preserves_model_pad_and_eos_contract(tmp_path):
    fake_tok = _FakeTokenizer(vocab_tokens=["<unk>", "<|im_end|>"], eos_token_id=1, pad_token="<|im_end|>")
    output_dir = _run_prepare(tmp_path, fake_tok, model_cfg={"pad_token": "<unk>"})

    cfg = json.loads((output_dir / "config.json").read_text())
    tok_cfg = json.loads((output_dir / "tokenizer_config.json").read_text())
    gen_cfg = json.loads((output_dir / "generation_config.json").read_text())
    assert fake_tok.pad_token == "<unk>"
    assert tok_cfg["pad_token"] == "<unk>"
    assert cfg["pad_token_id"] == 0
    assert cfg["eos_token_id"] == [1]
    assert gen_cfg == {"eos_token_id": [1], "pad_token_id": 0}


def test_prepare_for_vllm_missing_pad_token_leaves_checkpoint_unchanged(tmp_path):
    output_dir = _seed_output_dir(tmp_path)
    original_config = (output_dir / "config.json").read_bytes()
    fake_tok = _FakeTokenizer(vocab_tokens=[AUDIO_TOKEN, "<unk>"], pad_token="<unk>")

    with (
        patch.object(
            to_hf,
            "_detect_vllm_architecture",
            return_value=("NeMoSpeechLMForConditionalGeneration", 100),
        ),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok),
        pytest.raises(ValueError, match="pad_token"),
    ):
        to_hf.prepare_for_vllm(
            str(output_dir),
            {
                "pretrained_llm": "fake-model",
                "audio_locator_tag": AUDIO_TOKEN,
                "pad_token": "<missing>",
            },
        )

    assert (output_dir / "config.json").read_bytes() == original_config
    assert not (output_dir / "tokenizer_config.json").exists()
    assert not (output_dir / "tokenizer.json").exists()
    assert not (output_dir / "generation_config.json").exists()


def test_try_prepare_for_vllm_serialization_failure_leaves_checkpoint_unchanged(tmp_path):
    class _FailingTokenizer(_FakeTokenizer):
        def save_pretrained(self, output_dir):
            (Path(output_dir) / "tokenizer_config.json").write_text('{"partial": true}')
            raise ValueError("simulated tokenizer serialization failure")

    output_dir = _seed_output_dir(tmp_path)
    original_artifacts = {
        "config.json": (output_dir / "config.json").read_bytes(),
        "tokenizer_config.json": b'{"original": "tokenizer config"}',
        "tokenizer.json": b'{"original": "tokenizer"}',
        "generation_config.json": b'{"original": "generation"}',
    }
    for name, content in original_artifacts.items():
        (output_dir / name).write_bytes(content)

    fake_tok = _FailingTokenizer(vocab_tokens=[AUDIO_TOKEN])
    with (
        patch.object(
            to_hf,
            "_detect_vllm_architecture",
            return_value=("NeMoSpeechLMForConditionalGeneration", 100),
        ),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok),
    ):
        to_hf._try_prepare_for_vllm(
            str(output_dir),
            {"pretrained_llm": "fake-model", "audio_locator_tag": AUDIO_TOKEN},
        )

    for name, content in original_artifacts.items():
        assert (output_dir / name).read_bytes() == content
    assert list(output_dir.parent.glob(f".{output_dir.name}-vllm-*")) == []


def test_prepare_for_vllm_publication_failure_rolls_back_all_artifacts(tmp_path):
    output_dir = _seed_output_dir(tmp_path)
    original_artifacts = {
        "config.json": (output_dir / "config.json").read_bytes(),
        "tokenizer_config.json": b'{"original": "tokenizer config"}',
        "tokenizer.json": b'{"original": "tokenizer"}',
        "generation_config.json": b'{"original": "generation"}',
        "chat_template.jinja": b"original external template",
    }
    for name, content in original_artifacts.items():
        (output_dir / name).write_bytes(content)

    real_replace = Path.replace
    publication_calls = 0

    def fail_second_artifact_replace(source, target):
        nonlocal publication_calls
        if source.parent.name == "artifacts":
            publication_calls += 1
            if publication_calls == 2:
                raise OSError("simulated publication failure")
        return real_replace(source, target)

    fake_tok = _FakeTokenizer(vocab_tokens=[AUDIO_TOKEN])
    with (
        patch.object(
            to_hf,
            "_detect_vllm_architecture",
            return_value=("NeMoSpeechLMForConditionalGeneration", 100),
        ),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok),
        patch.object(Path, "replace", new=fail_second_artifact_replace),
        pytest.raises(OSError, match="simulated publication failure"),
    ):
        to_hf.prepare_for_vllm(
            str(output_dir),
            {"pretrained_llm": "fake-model", "audio_locator_tag": AUDIO_TOKEN},
        )

    assert publication_calls == 2
    for name, content in original_artifacts.items():
        assert (output_dir / name).read_bytes() == content
    assert list(output_dir.parent.glob(f".{output_dir.name}-vllm-*")) == []


@pytest.mark.unit
@pytest.mark.parametrize("training_ep_size", [1, 8])
def test_single_rank_automodel_dcp_preserves_weights_at_their_export_dtype(
    tmp_path, monkeypatch, mocker, training_ep_size
):
    checkpoint = tmp_path / "step=4.ckpt"
    original = {"llm.A_log": torch.tensor([0.1234567]), "llm.weight": torch.tensor([-0.3456789])}
    save_dcp({"state_dict": original}, checkpoint_id=checkpoint)
    config = tmp_path / "training.yaml"
    strategy_config = {
        "_target_": "nemo.collections.speechlm2.parts.parallel.AutomodelParallelStrategy",
        "tp_size": 1,
        "cp_size": 1,
        "pp_size": 1,
        "ep_size": training_ep_size,
    }
    OmegaConf.save({"model": {}, "trainer": {"strategy": strategy_config}}, config)
    cfg = to_hf.HfExportConfig(
        class_path="nemo.collections.speechlm2.models.SALMAutomodel",
        ckpt_path=str(checkpoint),
        ckpt_config=str(config),
        output_dir=str(tmp_path / "export"),
    )
    monkeypatch.setenv("RANK", "0")
    dist = mocker.patch.object(to_hf, "dist")
    dist.is_initialized.return_value = True
    dist.get_world_size.return_value = 1
    build_mesh = mocker.patch.object(to_hf, "setup_distributed_from_config")
    mocker.patch.object(to_hf, "_try_prepare_for_vllm")
    model = torch.nn.Module()
    model.cfg = {}
    model.llm = torch.nn.Module()
    model.llm.A_log = torch.nn.Parameter(torch.zeros(1))
    model.llm.weight = torch.nn.Parameter(torch.zeros(1))
    model.llm.state_dict_adapter = SimpleNamespace(forced_hf_dtype_mapping=lambda _: {"llm.A_log": "F32"})
    construct_model = mocker.Mock(return_value=model)
    mocker.patch.object(to_hf, "import_class_by_path", return_value=construct_model)

    to_hf.main(cfg)

    build_mesh.assert_not_called()
    assert construct_model.call_args.args[0]["init_configure_model"] is True
    exported = load_file(Path(cfg.output_dir) / "model.safetensors")
    torch.testing.assert_close(exported["llm.A_log"], original["llm.A_log"], rtol=0, atol=0)
    torch.testing.assert_close(exported["llm.weight"], original["llm.weight"].to(torch.bfloat16), rtol=0, atol=0)


@pytest.mark.unit
def test_multi_rank_automodel_dcp_configures_the_conversion_mesh(tmp_path, monkeypatch, mocker):
    checkpoint = tmp_path / "step=4.ckpt"
    checkpoint.mkdir()
    config = tmp_path / "training.yaml"
    strategy_config = {
        "_target_": "nemo.collections.speechlm2.parts.parallel.AutomodelParallelStrategy",
        "ep_size": 8,
    }
    OmegaConf.save({"model": {}, "trainer": {"strategy": strategy_config}}, config)
    cfg = to_hf.HfExportConfig(
        class_path="nemo.collections.speechlm2.models.SALMAutomodel",
        ckpt_path=str(checkpoint),
        ckpt_config=str(config),
        output_dir=str(tmp_path / "export"),
    )
    monkeypatch.setenv("RANK", "0")
    dist = mocker.patch.object(to_hf, "dist")
    dist.is_initialized.return_value = True
    dist.get_rank.return_value = 0
    dist.get_world_size.return_value = 8
    model = mocker.Mock()
    construct_model = mocker.Mock(return_value=model)
    mocker.patch.object(to_hf, "import_class_by_path", return_value=construct_model)
    build_mesh = mocker.patch.object(to_hf, "setup_distributed_from_config")
    mocker.patch.object(to_hf, "load_checkpoint")
    state = {"llm.A_log": torch.tensor([0.1234567])}
    mocker.patch.object(to_hf, "consolidate_state_dict", return_value=state)
    save_hf_checkpoint = mocker.patch.object(to_hf, "save_hf_checkpoint")
    mocker.patch.object(to_hf, "_try_prepare_for_vllm")

    to_hf.main(cfg)

    build_mesh.assert_called_once_with(strategy_config)
    assert construct_model.call_args.args[0]["init_configure_model"] is False
    model.configure_model.assert_called_once_with(distributed_setup=build_mesh.return_value.distributed_setup)
    save_hf_checkpoint.assert_called_once_with(model, state, cfg)


def test_adapt_strategy_collapses_incompatible_hsdp_replicate_axis() -> None:
    original = {
        "dp_size": None,
        "dp_replicate_size": 16,
        "tp_size": 1,
        "pp_size": 1,
        "cp_size": 1,
        "ep_size": 8,
    }
    adapted = to_hf._adapt_strategy_for_conversion_world(original, world_size=8)
    assert adapted["dp_replicate_size"] == 1
    assert adapted["ep_size"] == 8
    assert original["dp_replicate_size"] == 16


def test_adapt_strategy_remaps_explicit_training_dp_size() -> None:
    original = {
        "dp_size": 256,
        "dp_replicate_size": 2,
        "tp_size": 1,
        "pp_size": 1,
        "cp_size": 1,
        "ep_size": 8,
    }
    adapted = to_hf._adapt_strategy_for_conversion_world(original, world_size=8)
    assert adapted["dp_size"] == 8
    assert adapted["dp_replicate_size"] == 2
    assert adapted["ep_size"] == 8
    assert original["dp_size"] == 256


def test_adapt_strategy_preserves_compatible_hsdp_replicate_axis() -> None:
    original = {
        "dp_size": None,
        "dp_replicate_size": 2,
        "tp_size": 1,
        "pp_size": 1,
        "cp_size": 1,
    }
    adapted = to_hf._adapt_strategy_for_conversion_world(original, world_size=8)
    assert adapted["dp_replicate_size"] == 2


def test_vllm_publication_stays_inside_the_output_mount(tmp_path):
    # A parent directory can be on the container overlay while output_dir is
    # a writable bind mount; rename must keep both endpoints in that mount.
    real_replace = Path.replace
    publication_targets = []

    def require_same_output_mount(source, target):
        target = Path(target)
        assert target.parent in source.parents
        publication_targets.append(target.name)
        return real_replace(source, target)

    with patch.object(Path, "replace", new=require_same_output_mount):
        output_dir = _run_prepare(tmp_path, _FakeTokenizer(vocab_tokens=[AUDIO_TOKEN]))
    assert "tokenizer.json" in publication_targets
    assert publication_targets[-1] == "config.json"
    assert list(output_dir.glob(".*-vllm-*")) == []


def test_save_hf_checkpoint_preserves_frozen_ctc_storage_and_metadata(tmp_path):
    from safetensors import safe_open

    model = _FakeExportModel()
    metadata = {
        'ctc_timestamp_format': 'nemo_ctc_timestamp_artifact_v1',
        'ctc_timestamp_decoder_config': '{}',
        'ctc_timestamp_tokenizer_config': '{}',
    }
    model.ctc_timestamp = SimpleNamespace(artifact_metadata=metadata)
    state = {
        'ordinary_weight': torch.ones(1),
        'ctc_timestamp.decoder.weight': torch.tensor([1.000123], dtype=torch.float32),
        'ctc_timestamp.tokenizer.model_proto': torch.tensor([0, 1, 127, 128, 255], dtype=torch.uint8),
    }
    cfg = to_hf.HfExportConfig(
        class_path='fake.Class',
        ckpt_path='fake.ckpt',
        ckpt_config='fake.yaml',
        output_dir=str(tmp_path),
        dtype='bfloat16',
    )
    to_hf.save_hf_checkpoint(model, state, cfg)
    exported = load_file(tmp_path / 'model.safetensors')
    with safe_open(tmp_path / 'model.safetensors', framework='pt') as handle:
        assert handle.metadata() == metadata
    for name in ('ctc_timestamp.decoder.weight', 'ctc_timestamp.tokenizer.model_proto'):
        assert exported[name].dtype == state[name].dtype
        assert torch.equal(exported[name], state[name].cpu())
    assert exported['ordinary_weight'].dtype == torch.bfloat16


class _ExtraStateLinear(torch.nn.Linear):
    """A linear layer whose ``_extra_state`` is metadata that is non-empty only after (FP8) training."""

    def __init__(self, metadata: bytes = b""):
        super().__init__(2, 3)
        self.metadata = metadata

    def get_extra_state(self):
        return torch.frombuffer(bytearray(self.metadata), dtype=torch.uint8) if self.metadata else torch.empty(0)

    def set_extra_state(self, state):
        self.metadata = bytes(state.to(torch.uint8).tolist())


class _TransformerEngineLinear(_ExtraStateLinear):
    """Mirrors a Transformer Engine module, whose ``_extra_state`` holds FP8 scaling metadata."""

    def get_extra_state(self):
        return super().get_extra_state()

    def set_extra_state(self, state):
        super().set_extra_state(state)


_TransformerEngineLinear.__module__ = "transformer_engine.pytorch.module.linear"


def _extra_state_model(te_metadata: bytes = b"", other_metadata: bytes = b"") -> torch.nn.Module:
    model = torch.nn.Module()
    model.te = _TransformerEngineLinear(te_metadata)
    model.other = _ExtraStateLinear(other_metadata)
    model.plain = torch.nn.Linear(3, 2)
    return model


def _save_dcp(tmp_path, state_dict) -> str:
    from torch.distributed.checkpoint import save

    path = tmp_path / "dcp"
    save({"state_dict": state_dict}, checkpoint_id=str(path))
    return str(path)


def test_load_checkpoint_skips_transformer_engine_extra_state(tmp_path):
    trained = _extra_state_model(te_metadata=b"fp8-scaling", other_metadata=b"keep")
    path = _save_dcp(tmp_path, trained.state_dict())
    fresh = _extra_state_model(other_metadata=b"zzzz")
    assert fresh.state_dict()["te._extra_state"].numel() == 0  # size differs from the saved 11 bytes

    to_hf.load_checkpoint(fresh, path)

    for name, value in trained.state_dict().items():
        if not name.endswith("_extra_state"):
            assert torch.equal(fresh.state_dict()[name], value), name
    assert fresh.te.metadata == b""  # fresh Transformer Engine metadata kept
    assert fresh.other.metadata == b"keep"  # other modules' extra state still loads


def test_load_checkpoint_keeps_non_transformer_engine_extra_state_strict(tmp_path):
    state = _extra_state_model(other_metadata=b"keep").state_dict()
    path = _save_dcp(tmp_path, {k: v for k, v in state.items() if k != "other._extra_state"})
    with pytest.raises(CheckpointException, match="other._extra_state"):
        to_hf.load_checkpoint(_extra_state_model(), path)


@pytest.mark.parametrize(
    "corrupt",
    [
        pytest.param(lambda state: state.pop("plain.weight"), id="missing_weight"),
        pytest.param(lambda state: state.update({"plain.weight": torch.zeros(3, 3)}), id="wrong_shape_weight"),
    ],
)
def test_load_checkpoint_still_rejects_invalid_weights(tmp_path, corrupt):
    state = _extra_state_model(te_metadata=b"fp8-scaling").state_dict()
    corrupt(state)
    path = _save_dcp(tmp_path, state)
    with pytest.raises(CheckpointException, match="plain.weight"):
        to_hf.load_checkpoint(_extra_state_model(), path)


def test_to_hf_partial_duplex_stt_checkpoint_initializes_missing_weight(
    tmp_path, monkeypatch, speechlm2_tiny_llama_checkpoint
):
    from nemo.collections.speechlm2.models import DuplexSTTModel

    model_cfg = {
        "pretrained_llm": speechlm2_tiny_llama_checkpoint,
        "pretrained_weights": False,
        "trust_remote_code": True,
        "audio_loss_weight": 1,
        "text_loss_weight": 3,
        "source_sample_rate": 16000,
        "validation_save_path": str(tmp_path / "val"),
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
        "predict_user_text": False,
        "optimizer": {"_target_": "torch.optim.AdamW"},
    }
    source = DuplexSTTModel(model_cfg)
    missing_key = "llm.layers.0.self_attn.q_proj.weight"
    kept_key = "llm.layers.0.self_attn.k_proj.weight"
    state_dict = {k: v.detach().cpu().clone() for k, v in source.state_dict().items()}
    assert missing_key in state_dict
    del state_dict[missing_key]

    ckpt_path = tmp_path / "partial.ckpt"
    torch.save({"state_dict": state_dict}, ckpt_path)
    ckpt_config = tmp_path / "exp_config.yaml"
    OmegaConf.save({"model": model_cfg}, ckpt_config)
    output_dir = tmp_path / "hf_export"

    # Deterministically fill newly allocated float tensors with NaN so skipped initialization would leak NaNs.
    orig_empty = torch.empty

    def _nan_empty(*args, **kwargs):
        tensor = orig_empty(*args, **kwargs)
        if tensor.is_floating_point():
            tensor.fill_(float("nan"))
        return tensor

    monkeypatch.setattr(torch, "empty", _nan_empty)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setattr(to_hf, "_try_prepare_for_vllm", lambda *args, **kwargs: None)

    cfg = to_hf.HfExportConfig(
        class_path="nemo.collections.speechlm2.models.DuplexSTTModel",
        ckpt_path=str(ckpt_path),
        ckpt_config=str(ckpt_config),
        output_dir=str(output_dir),
        dtype="float32",
    )
    to_hf.main(cfg)

    exported = load_file(output_dir / "model.safetensors")
    assert missing_key in exported
    assert torch.isfinite(exported[missing_key]).all()
    torch.testing.assert_close(exported[kept_key], state_dict[kept_key], rtol=0, atol=0)
