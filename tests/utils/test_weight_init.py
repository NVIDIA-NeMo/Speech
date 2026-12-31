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

"""Unit tests for ``nemo.utils.weight_init`` and built-in ``SaveRestoreConnector`` fast restore."""

from __future__ import annotations

import builtins
import sys
import tarfile
import threading

import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from nemo.core.classes.common import Serialization
from nemo.core.classes.modelPT import ModelPT
from nemo.core.connectors.save_restore_connector import SaveRestoreConnector
from nemo.utils.weight_init import skip_redundant_weight_init, uses_strict_module_loader


class _StrictToyModel(ModelPT):
    def __init__(self, cfg: DictConfig, trainer=None):
        super().__init__(cfg=cfg, trainer=trainer)
        dim = int(cfg.hidden_dim)
        self.proj = torch.nn.Linear(dim, dim)
        self.extra = torch.nn.Linear(dim, dim)
        self.kw_weight = torch.nn.Parameter(torch.nn.init.xavier_uniform_(tensor=torch.empty(dim, dim)))
        self.norm = torch.nn.LayerNorm(dim)

    def setup_training_data(self, train_data_config):
        pass

    def setup_validation_data(self, val_data_config):
        pass

    @classmethod
    def list_available_models(cls):
        return []


class _PartialLoaderToyModel(_StrictToyModel):
    def load_state_dict(self, state_dict, strict=True):
        return super().load_state_dict(state_dict, strict=False)


def _write_nemo_archive(tmp_path, name: str, cfg: DictConfig, state_dict: dict[str, torch.Tensor]) -> str:
    work_dir = tmp_path / f"build_{name}"
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = work_dir / "model_config.yaml"
    ckpt_path = work_dir / "model_weights.ckpt"
    OmegaConf.save(cfg, cfg_path)
    torch.save(state_dict, ckpt_path)

    archive_path = tmp_path / f"{name}.nemo"
    with tarfile.open(archive_path, "w") as tar:
        tar.add(cfg_path, arcname="./model_config.yaml")
        tar.add(ckpt_path, arcname="./model_weights.ckpt")
    return str(archive_path)


def _patch_nan_empty(monkeypatch):
    orig_empty = torch.empty

    def _nan_empty(*args, **kwargs):
        tensor = orig_empty(*args, **kwargs)
        if tensor.is_floating_point():
            tensor.fill_(float("nan"))
        return tensor

    monkeypatch.setattr(torch, "empty", _nan_empty)


@pytest.mark.unit
def test_skip_redundant_weight_init_preserves_constants_and_restores_on_exit():
    orig_kaiming = torch.nn.init.kaiming_uniform_
    orig_normal = torch.nn.init.normal_
    orig_ones = torch.nn.init.ones_
    orig_zeros = torch.nn.init.zeros_

    with skip_redundant_weight_init():
        assert torch.nn.init.kaiming_uniform_ is not orig_kaiming
        assert torch.nn.init.normal_ is not orig_normal
        assert torch.nn.init.ones_ is orig_ones
        assert torch.nn.init.zeros_ is orig_zeros
        ln = torch.nn.LayerNorm(8)
        assert torch.equal(ln.weight, torch.ones(8))
        assert torch.equal(ln.bias, torch.zeros(8))

        buf = torch.full((4, 4), float("nan"))
        assert torch.nn.init.kaiming_uniform_(buf) is buf
        assert torch.isnan(buf).all()

        kw_buf = torch.full((2, 2), float("nan"))
        assert torch.nn.init.xavier_uniform_(tensor=kw_buf) is kw_buf
        assert torch.isnan(kw_buf).all()

    assert torch.nn.init.kaiming_uniform_ is orig_kaiming
    assert torch.nn.init.normal_ is orig_normal

    def _raise_boom():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        with skip_redundant_weight_init():
            _raise_boom()
    assert torch.nn.init.kaiming_uniform_ is orig_kaiming


@pytest.mark.unit
def test_skip_redundant_weight_init_thread_safety_and_nesting():
    orig_kaiming = torch.nn.init.kaiming_uniform_
    t1_entered = threading.Event()
    t2_entered = threading.Event()
    t1_exited = threading.Event()
    unrelated_ok = []

    def worker_1():
        with skip_redundant_weight_init():
            with skip_redundant_weight_init():
                t1_entered.set()
                t2_entered.wait(timeout=5)
        t1_exited.set()

    def worker_2():
        t1_entered.wait(timeout=5)
        with skip_redundant_weight_init():
            t2_entered.set()
            t1_exited.wait(timeout=5)

    def unrelated_worker():
        t2_entered.wait(timeout=5)
        buf = torch.full((4, 4), float("nan"))
        torch.nn.init.kaiming_uniform_(buf)
        unrelated_ok.append(bool(torch.isfinite(buf).all().item()))

    threads = [threading.Thread(target=fn) for fn in (worker_1, worker_2, unrelated_worker)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert unrelated_ok == [True]
    assert torch.nn.init.kaiming_uniform_ is orig_kaiming

    buf = torch.full((4, 4), float("nan"))
    torch.nn.init.kaiming_uniform_(buf)
    assert torch.isfinite(buf).all()


@pytest.mark.unit
def test_skip_redundant_weight_init_does_not_import_transformers(monkeypatch):
    monkeypatch.delitem(sys.modules, "transformers", raising=False)
    real_import = builtins.__import__

    def _forbid_transformers(name, *args, **kwargs):
        if name == "transformers" or name.startswith("transformers."):
            raise AssertionError(f"Unexpected import of {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _forbid_transformers)
    with skip_redundant_weight_init():
        layer = torch.nn.Linear(4, 4)
        assert layer.weight.shape == (4, 4)
    assert "transformers" not in sys.modules


@pytest.mark.unit
def test_skip_redundant_weight_init_patches_loaded_transformers_initialize_weights():
    transformers = pytest.importorskip("transformers")
    orig_init_weights = transformers.PreTrainedModel.initialize_weights
    with skip_redundant_weight_init():
        assert transformers.PreTrainedModel.initialize_weights is not orig_init_weights
    assert transformers.PreTrainedModel.initialize_weights is orig_init_weights


@pytest.mark.unit
def test_uses_strict_module_loader_and_config_target_resolution():
    from nemo.collections.asr.models import ASRModel
    from nemo.collections.speechlm2.models import SALM, DuplexSTTModel
    from nemo.collections.tts.models import AudioCodecModel

    assert uses_strict_module_loader(ModelPT) is True
    assert uses_strict_module_loader(ASRModel) is True
    assert uses_strict_module_loader(SALM) is True
    assert uses_strict_module_loader(DuplexSTTModel) is False
    assert uses_strict_module_loader(AudioCodecModel) is False
    assert uses_strict_module_loader(lambda: None) is False

    # Safe NeMo targets resolve cleanly; untrusted targets return None without importing.
    assert (
        Serialization.resolve_config_target_class(
            DictConfig({"target": "nemo.collections.asr.models.EncDecCTCModelBPE"})
        ).__name__
        == "EncDecCTCModelBPE"
    )
    assert Serialization.resolve_config_target_class(DictConfig({"target": "os.system"})) is None


@pytest.mark.unit
def test_save_restore_strict_skips_init_and_restores_exact_weights(tmp_path, monkeypatch):
    torch.manual_seed(0)
    cfg = DictConfig({"hidden_dim": 8})
    source = _StrictToyModel(cfg)
    archive = _write_nemo_archive(tmp_path, "strict_full", cfg, source.state_dict())

    orig_kaiming = torch.nn.init.kaiming_uniform_
    init_was_skipped = []
    orig_from_config = _StrictToyModel.from_config_dict

    @classmethod
    def _spy_from_config(cls, config, trainer=None):
        init_was_skipped.append(torch.nn.init.kaiming_uniform_ is not orig_kaiming)
        return orig_from_config.__func__(cls, config, trainer=trainer)

    monkeypatch.setattr(_StrictToyModel, "from_config_dict", _spy_from_config)
    _patch_nan_empty(monkeypatch)

    restored = _StrictToyModel.restore_from(archive, map_location="cpu", strict=True)
    assert init_was_skipped == [True]
    for key, expected in source.state_dict().items():
        actual = restored.state_dict()[key]
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.unit
def test_save_restore_non_strict_and_partial_loaders_keep_normal_init(tmp_path, monkeypatch):
    torch.manual_seed(1)
    cfg = DictConfig({"hidden_dim": 8})
    source = _StrictToyModel(cfg)
    partial_sd = {k: v.clone() for k, v in source.state_dict().items() if k != "extra.weight"}
    archive = _write_nemo_archive(tmp_path, "partial", cfg, partial_sd)

    _patch_nan_empty(monkeypatch)

    # 1) strict=False must keep normal initialization so omitted keys are finite.
    restored_non_strict = _StrictToyModel.restore_from(archive, map_location="cpu", strict=False)
    assert torch.isfinite(restored_non_strict.extra.weight).all()
    torch.testing.assert_close(restored_non_strict.proj.weight, partial_sd["proj.weight"], rtol=0, atol=0)

    # 2) Custom load_state_dict subclass must keep normal initialization even when strict=True.
    restored_custom = _PartialLoaderToyModel.restore_from(archive, map_location="cpu", strict=True)
    assert torch.isfinite(restored_custom.extra.weight).all()
    torch.testing.assert_close(restored_custom.proj.weight, partial_sd["proj.weight"], rtol=0, atol=0)

    # 3) Direct load_config_and_state_dict outside restore_from must keep normal initialization.
    _, instance, _ = SaveRestoreConnector().load_config_and_state_dict(
        _StrictToyModel, archive, map_location="cpu", strict=True
    )
    assert torch.isfinite(instance.extra.weight).all()

    # 4) strict=True on a standard loader with a missing key still raises RuntimeError.
    with pytest.raises(RuntimeError, match="extra.weight"):
        _StrictToyModel.restore_from(archive, map_location="cpu", strict=True)
