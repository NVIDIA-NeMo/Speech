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

"""Unit tests for nightly model-support acceleration utilities and HFHubMixin fast init."""

from __future__ import annotations

import os
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file, save_model

import nemo.collections.speechlm2.parts.hf_hub as hf_hub
from tests.e2e_nightly import conftest as nightly_conftest
from tests.e2e_nightly import e2e_utils
from tests.e2e_nightly import test_model_support_asr_shared_architectures as shared_asr


@pytest.mark.unit
def test_stage_file_parallel_roundtrip_and_edge_cases(tmp_path):
    # Multi-chunk file whose size is not a multiple of chunk_size.
    src = tmp_path / "src.bin"
    payload = os.urandom(3 * 64 * 1024 + 137)
    src.write_bytes(payload)

    dst = tmp_path / "nested" / "dst.bin"
    out = e2e_utils.stage_file_parallel(str(src), str(dst), max_workers=4, chunk_size=64 * 1024)
    assert out == str(dst)
    assert dst.read_bytes() == payload

    # Empty file roundtrip.
    empty_src = tmp_path / "empty.bin"
    empty_src.write_bytes(b"")
    empty_dst = tmp_path / "empty_dst.bin"
    e2e_utils.stage_file_parallel(str(empty_src), str(empty_dst), max_workers=4, chunk_size=1024)
    assert empty_dst.read_bytes() == b""

    with pytest.raises(ValueError, match="max_workers"):
        e2e_utils.stage_file_parallel(str(src), str(dst), max_workers=0)
    with pytest.raises(ValueError, match="chunk_size"):
        e2e_utils.stage_file_parallel(str(src), str(dst), chunk_size=0)


@pytest.mark.unit
@pytest.mark.parametrize("write_mode,suffix", [("w", ".nemo"), ("w:gz", ".nemo.gz")])
def test_extract_nemo_archive_single_pass_and_skips_unsafe(tmp_path, write_mode, suffix):
    src_cfg = tmp_path / "model_config.yaml"
    src_cfg.write_text("target: dummy\n")
    src_weights = tmp_path / "model_weights.ckpt"
    src_weights.write_bytes(b"weights-payload" * 512)

    archive = tmp_path / f"ckpt{suffix}"
    with tarfile.open(archive, write_mode) as tar:
        tar.add(src_cfg, arcname="./model_config.yaml")
        tar.add(src_weights, arcname="./model_weights.ckpt")
        unsafe = tarfile.TarInfo(name="../escape.txt")
        unsafe.size = 4
        import io

        tar.addfile(unsafe, io.BytesIO(b"evil"))

    out_dir = tmp_path / f"out_{write_mode.replace(':', '_')}"
    e2e_utils.extract_nemo_archive(str(archive), str(out_dir))

    assert (out_dir / "model_config.yaml").read_text() == "target: dummy\n"
    assert (out_dir / "model_weights.ckpt").read_bytes() == b"weights-payload" * 512
    assert not (tmp_path / "escape.txt").exists()


@pytest.mark.unit
def test_nemo_archive_prefetcher_sliding_window_and_cleanup(tmp_path):
    archives = []
    for idx in range(5):
        cfg = tmp_path / f"cfg_{idx}.yaml"
        cfg.write_text(f"idx: {idx}\n")
        arch = tmp_path / f"model_{idx}.nemo"
        with tarfile.open(arch, "w") as tar:
            tar.add(cfg, arcname="./model_config.yaml")
        archives.append(str(arch))

    missing = str(tmp_path / "does_not_exist.nemo")

    with e2e_utils.NemoArchivePrefetcher([*archives, missing], max_workers=2, prefetch=2) as prefetcher:
        root_dir = Path(prefetcher._root_dir)
        assert root_dir.is_dir()
        assert prefetcher.acquire(missing) is None

        extracted_dirs = []
        for idx, arch in enumerate(archives):
            d = prefetcher.acquire(arch)
            assert d is not None
            assert (Path(d) / "model_config.yaml").read_text() == f"idx: {idx}\n"
            extracted_dirs.append(Path(d))
            prefetcher.release(arch)
            assert not Path(d).exists()

    assert not root_dir.exists()


@pytest.mark.unit
def test_skip_weight_init_preserves_constants_and_restores_hooks():
    orig_kaiming = torch.nn.init.kaiming_uniform_
    orig_normal = torch.nn.init.normal_
    orig_ones = torch.nn.init.ones_
    orig_zeros = torch.nn.init.zeros_

    with e2e_utils.skip_weight_init():
        assert torch.nn.init.kaiming_uniform_ is not orig_kaiming
        assert torch.nn.init.normal_ is not orig_normal
        # Constant/norm initializers must remain untouched.
        assert torch.nn.init.ones_ is orig_ones
        assert torch.nn.init.zeros_ is orig_zeros
        ln = torch.nn.LayerNorm(8)
        assert torch.equal(ln.weight, torch.ones(8))
        assert torch.equal(ln.bias, torch.zeros(8))

    assert torch.nn.init.kaiming_uniform_ is orig_kaiming
    assert torch.nn.init.normal_ is orig_normal


@pytest.mark.unit
def test_nightly_conftest_triton_fixture_patches_and_restores(monkeypatch):
    try:
        import triton.runtime.autotuner as triton_autotuner
    except ImportError:
        pytest.skip("requires Triton")

    from tests import _triton_test_utils

    # Ensure we test from an unpatched state even if the session fixture already ran.
    orig_run = getattr(
        triton_autotuner.Autotuner.run, _triton_test_utils._ORIG_RUN_ATTR, triton_autotuner.Autotuner.run
    )
    monkeypatch.setattr(triton_autotuner.Autotuner, "run", orig_run)

    gen = nightly_conftest.disable_triton_autotune_benchmarking_nightly.__wrapped__()
    next(gen)
    assert hasattr(triton_autotuner.Autotuner.run, _triton_test_utils._ORIG_RUN_ATTR)
    assert getattr(triton_autotuner.Autotuner.run, _triton_test_utils._ORIG_RUN_ATTR) is orig_run

    with pytest.raises(StopIteration):
        next(gen)
    assert triton_autotuner.Autotuner.run is orig_run


@pytest.mark.unit
def test_shared_asr_models_shards_cover_all_46_unique_checkpoints():
    assert len(shared_asr.ASR_MODELS) == 46
    names = [m[0] for m in shared_asr.ASR_MODELS]
    files = [m[1] for m in shared_asr.ASR_MODELS]
    assert len(set(names)) == 46
    assert len(set(files)) == 46

    sharded = [m for shard in range(4) for m in shared_asr.ASR_MODELS[shard::4]]
    assert len(sharded) == 46
    assert set(sharded) == set(shared_asr.ASR_MODELS)


class _ToyHubModule(torch.nn.Module, hf_hub.HFHubMixin):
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


@pytest.mark.unit
def test_hf_hub_fast_init_full_and_partial_safetensors(tmp_path):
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

    # Partial checkpoint: omit proj.bias and change embed shape -> unloaded params must be cleanly re-initialized
    # while loaded params (proj.weight, norm.*) remain bitwise identical!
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
    # Embed/head were re-initialized (not all zeros / NaN garbage).
    assert partial.embed.weight.abs().sum().item() > 0
    assert partial.head.weight.abs().sum().item() > 0


@pytest.mark.unit
def test_hf_hub_fast_init_qwen3_lora_tied_weights_and_rope_buffers(tmp_path):
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM

    class _QwenLoraHubModel(torch.nn.Module, hf_hub.HFHubMixin):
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
def test_restore_from_extracted_wires_connector_only_when_dir_present(tmp_path):
    calls = []

    class _FakeModel:
        @classmethod
        def restore_from(cls, filepath, **kwargs):
            calls.append((filepath, kwargs))
            return SimpleNamespace(filepath=filepath)

    extracted = tmp_path / "extracted"
    extracted.mkdir()

    e2e_utils.restore_from_extracted(_FakeModel, "/path/a.nemo", str(extracted), map_location="cpu")
    e2e_utils.restore_from_extracted(_FakeModel, "/path/b.nemo", None, map_location="cpu")

    assert len(calls) == 2
    assert calls[0][0] == "/path/a.nemo"
    assert calls[0][1]["save_restore_connector"].model_extracted_dir == str(extracted)
    assert calls[1][0] == "/path/b.nemo"
    assert "save_restore_connector" not in calls[1][1]


@pytest.mark.unit
def test_canary_qwen_load_model_stages_local_safetensors(tmp_path, monkeypatch):
    from tests.e2e_nightly import test_model_support_nvidia__canary_qwen_2_5b as canary

    model_dir = tmp_path / canary.NEMO_FILE
    model_dir.mkdir()
    payload = b"safetensors-test-bytes" * 1024
    (model_dir / "model.safetensors").write_bytes(payload)

    captured = {}

    class _FakeSALM:
        @classmethod
        def from_pretrained(cls, filepath, *, weights_path=None, map_location="cpu"):
            captured["filepath"] = filepath
            captured["weights_path"] = weights_path
            captured["map_location"] = map_location
            if weights_path is not None:
                captured["staged_bytes"] = Path(weights_path).read_bytes()
            return SimpleNamespace(to=lambda device: SimpleNamespace(device=device))

    import nemo.collections.speechlm2.models as speechlm2_models

    monkeypatch.setattr(canary, "MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(canary, "_DEVICE", torch.device("cpu"))
    monkeypatch.setattr(canary, "_model", None)
    monkeypatch.setattr(speechlm2_models, "SALM", _FakeSALM)

    loaded = canary._load_model()
    assert loaded.device == torch.device("cpu")
    assert captured["filepath"] == str(model_dir)
    assert captured["weights_path"] is not None
    assert captured["weights_path"] != str(model_dir / "model.safetensors")
    assert captured["staged_bytes"] == payload
    # Temp staging directory is cleaned up after from_pretrained completes.
    assert not Path(captured["weights_path"]).exists()
