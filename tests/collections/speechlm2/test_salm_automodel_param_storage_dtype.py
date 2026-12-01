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
"""``trainer.strategy.param_storage_dtype``: parameters stored in one dtype, computed in another."""

import types
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import DictConfig
from torch.distributed.fsdp import MixedPrecisionPolicy

import nemo.collections.speechlm2.models.salm_automodel as salm_module
from nemo.collections.speechlm2.parts.parallel import AutomodelParallelStrategy
from nemo.utils.trainer_utils import AutomodelBF16Precision, HalfPrecisionForAudio


class _Perception(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(2, 4, bias=False)
        self.encoder = torch.nn.Linear(2, 2, bias=False)
        self.register_buffer("window", torch.ones(2))

    def set_activation_checkpointing(self, _enabled):
        return None


class _LLM(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=4)
        self.mtp = None
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(5, 4).to(dtype)

    def get_input_embeddings(self):
        return self.model.embed_tokens


class _Mesh:
    mesh_dim_names = ("dp",)

    def __getitem__(self, _name):
        return SimpleNamespace(size=lambda: 1)


def _strategy(storage_dtype):
    from nemo_automodel.components.distributed.config import FSDP2Config

    return SimpleNamespace(param_storage_dtype=storage_dtype, distributed_config=FSDP2Config())


def _configure(monkeypatch, storage_dtype=torch.float32, freeze_config=None, with_trainer=True, with_mesh=True):
    model = salm_module.SALMAutomodel.__new__(salm_module.SALMAutomodel)
    torch.nn.Module.__init__(model)
    model.cfg = DictConfig(
        {
            "pretrained_llm": "unused",
            "pretrained_asr": "unused",
            "torch_dtype": "bfloat16",
            "perception_freeze_config": freeze_config,
        }
    )
    model._trainer = (
        SimpleNamespace(precision="bf16-automodel", strategy=_strategy(storage_dtype)) if with_trainer else None
    )
    model._use_fsdp = False
    model._use_tp = False
    model.setup_moe_options = lambda: None
    loaded, sharded = {}, {}

    def load_llm(*_args, dtype, **_kwargs):
        loaded["dtype"] = dtype
        return _LLM(dtype)

    def shard_perception(perception, _mesh, **kwargs):
        sharded.update(kwargs)
        return perception

    monkeypatch.setattr(salm_module, "load_pretrained_automodel_llm", load_llm)
    monkeypatch.setattr(
        salm_module, "setup_speech_encoder", lambda model, **_kwargs: setattr(model, "perception", _Perception())
    )
    monkeypatch.setattr(salm_module, "update_perception_output_dim", lambda _model: None)
    monkeypatch.setattr(salm_module, "maybe_load_pretrained_models", lambda _model: None)
    monkeypatch.setattr(salm_module, "_fully_shard_perception", shard_perception)
    setup = None
    if with_mesh:
        setup = SimpleNamespace(mesh_context=SimpleNamespace(device_mesh=_Mesh(), moe_mesh=None, pp_size=1))
    salm_module.SALMAutomodel.configure_model(model, distributed_setup=setup)
    return model, loaded, sharded


def test_fp32_storage_with_bf16_compute(monkeypatch):
    model, loaded, sharded = _configure(monkeypatch)

    assert loaded["dtype"] == torch.float32
    assert all(p.dtype == torch.float32 for p in model.perception.parameters())
    assert model.perception.window.dtype == torch.bfloat16
    # Wrapped even on a single rank: its mixed-precision policy is what casts the stored parameters for compute.
    assert sharded["mixed_precision"] == MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
    )
    assert model._use_fsdp
    assert model._in_compute_dtype(model.embed_tokens.weight).dtype == torch.bfloat16
    assert model._embed_tokens(torch.tensor([0, 1])).dtype == torch.bfloat16


@pytest.mark.parametrize("storage_dtype", [None, torch.bfloat16])
def test_storage_in_compute_dtype_is_unchanged(monkeypatch, storage_dtype):
    model, loaded, sharded = _configure(monkeypatch, storage_dtype=storage_dtype)

    assert loaded["dtype"] == torch.bfloat16
    assert all(p.dtype == torch.bfloat16 for p in model.perception.parameters())
    assert sharded == {}  # single rank without a separate storage dtype: perception is not wrapped
    weight = model.embed_tokens.weight
    assert model._in_compute_dtype(weight) is weight


def test_storage_dtype_does_not_apply_without_a_trainer(monkeypatch):
    # Inference and export construct the model without a trainer: the requested dtype is used for everything.
    model, loaded, _ = _configure(monkeypatch, with_trainer=False, with_mesh=False)

    assert loaded["dtype"] == torch.bfloat16
    assert getattr(model, "_weight_compute_dtype", None) is None


def test_storage_dtype_with_perception_freeze_config(monkeypatch):
    freeze = {"freeze_modules": [{"path": "encoder"}]}
    model, loaded, sharded = _configure(monkeypatch, freeze_config=freeze)

    assert loaded["dtype"] == torch.float32
    perception = model.perception
    assert perception.proj.weight.requires_grad and perception.proj.weight.dtype == torch.float32
    assert not perception.encoder.weight.requires_grad and perception.encoder.weight.dtype == torch.bfloat16
    assert perception.window.dtype == torch.bfloat16
    assert sharded["mixed_precision"].param_dtype == torch.bfloat16


def test_storage_dtype_requires_a_device_mesh(monkeypatch):
    with pytest.raises(ValueError, match="device mesh"):
        _configure(monkeypatch, with_mesh=False)


def _validated(precision_plugin, distributed_config=None, storage="float32"):
    from nemo_automodel.components.distributed.config import FSDP2Config

    strategy = AutomodelParallelStrategy(param_storage_dtype=storage)
    strategy.precision_plugin = precision_plugin
    strategy._distributed_config = distributed_config if distributed_config is not None else FSDP2Config()
    strategy._validate_param_storage_dtype()
    return strategy


def test_strategy_accepts_bf16_automodel_with_fsdp2():
    assert _validated(AutomodelBF16Precision()).param_storage_dtype == torch.float32


@pytest.mark.parametrize("plugin", [HalfPrecisionForAudio("bf16-true")])
def test_strategy_rejects_precision_that_would_cast_storage_away(plugin):
    with pytest.raises(ValueError, match="bf16-automodel"):
        _validated(plugin)


def test_strategy_rejects_non_fsdp2_distributed_config():
    from nemo_automodel.components.distributed.config import DDPConfig

    with pytest.raises(ValueError, match="FSDP2"):
        _validated(AutomodelBF16Precision(), DDPConfig())


def test_strategy_rejects_fp32_compute_policy():
    from nemo_automodel.components.distributed.config import FSDP2Config

    config = FSDP2Config(mp_policy=MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32))
    with pytest.raises(ValueError, match="mp_policy.param_dtype"):
        _validated(AutomodelBF16Precision(), config)


def test_strategy_rejects_unsupported_storage_dtype():
    with pytest.raises(ValueError, match="float32, bfloat16 or None"):
        AutomodelParallelStrategy(param_storage_dtype="float16")


def _run_sharded_compute_dtype(rank, world_size, init_file):
    """Each placement of a (dp, tp) mesh: the bf16 cast keeps placements and gradients reach the fp32 shards."""
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"))
        torch.manual_seed(0)
        full = torch.randn(8, 6)
        ids = torch.tensor([[0, 3, 7], [5, 1, 2]])
        reference = torch.nn.Parameter(full.clone())
        torch.nn.functional.embedding(ids, reference.to(torch.bfloat16)).float().square().sum().backward()
        for placements in ((Shard(0), Shard(0)), (Shard(0), Shard(1)), (Shard(0), Replicate()), (Replicate(),) * 2):
            weight = torch.nn.Parameter(distribute_tensor(full.clone(), mesh, placements))
            host = SimpleNamespace(embed_tokens=SimpleNamespace(weight=weight), _weight_compute_dtype=torch.bfloat16)
            host._in_compute_dtype = types.MethodType(salm_module.SALMAutomodel._in_compute_dtype, host)
            cast = host._in_compute_dtype(weight)
            assert isinstance(cast, DTensor) and cast.placements == placements and cast.dtype == torch.bfloat16
            out = salm_module.SALMAutomodel._embed_tokens(host, ids)
            assert out.dtype == torch.bfloat16
            torch.testing.assert_close(out, torch.nn.functional.embedding(ids, full.to(torch.bfloat16)))
            out.float().square().sum().backward()
            assert weight.grad.dtype == torch.float32 and weight.grad.placements == placements
            torch.testing.assert_close(weight.grad.full_tensor(), reference.grad)
    finally:
        dist.destroy_process_group()


def test_compute_dtype_cast_on_dp_and_tp_sharded_weights(tmp_path):
    mp.spawn(_run_sharded_compute_dtype, args=(4, str(tmp_path / "init")), nprocs=4, join=True)
