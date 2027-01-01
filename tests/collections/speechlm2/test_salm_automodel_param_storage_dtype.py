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
from nemo_automodel.components.loss.linear_ce_base import LinearCrossEntropy
from nemo_automodel.components.models.common import utils as automodel_utils
from omegaconf import DictConfig
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor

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


def _configure(
    monkeypatch,
    storage_dtype=torch.float32,
    freeze_config=None,
    with_trainer=True,
    with_mesh=True,
    llm_sharded=True,
    lora=None,
):
    model = salm_module.SALMAutomodel.__new__(salm_module.SALMAutomodel)
    torch.nn.Module.__init__(model)
    model.cfg = DictConfig(
        {
            "pretrained_llm": "unused",
            "pretrained_asr": "unused",
            "torch_dtype": "bfloat16",
            "perception_freeze_config": freeze_config,
            **({"lora": lora} if lora is not None else {}),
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
    # Automodel shards the LLM with FSDP2 (and applies its mixed-precision policy) only on a multi-rank mesh.
    monkeypatch.setattr(salm_module, "_llm_is_fsdp2_sharded", lambda _mesh: llm_sharded)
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
    assert model._weight_compute_dtype is None


@pytest.mark.skipif(
    not hasattr(automodel_utils, "prepare_frozen_parameters_for_sharding"),
    reason="perception_freeze_config needs a newer NeMo Automodel",
)
def test_storage_dtype_with_perception_freeze_config(monkeypatch):
    freeze = {"freeze_modules": [{"path": "encoder"}]}
    model, loaded, sharded = _configure(monkeypatch, freeze_config=freeze)

    assert loaded["dtype"] == torch.float32
    perception = model.perception
    assert perception.proj.weight.requires_grad and perception.proj.weight.dtype == torch.float32
    assert not perception.encoder.weight.requires_grad and perception.encoder.weight.dtype == torch.bfloat16
    assert perception.window.dtype == torch.bfloat16
    assert sharded["mixed_precision"].param_dtype == torch.bfloat16


@pytest.mark.parametrize("lora", [None, {"dim": 4, "alpha": 8, "target_modules": ["q_proj"]}])
def test_storage_dtype_is_rejected_without_fsdp2_sharding_before_loading(monkeypatch, lora):
    # On one rank Automodel does not FSDP2-shard the LLM: no mixed-precision policy would cast its parameters (or
    # keep LoRA adapters in the storage dtype), so the request fails before anything is loaded.
    loaded = {}
    monkeypatch.setattr(salm_module, "load_pretrained_automodel_llm", lambda *a, **k: loaded.setdefault("called", 1))
    with pytest.raises(ValueError, match="single rank"):
        _configure(monkeypatch, llm_sharded=False, lora=lora)
    assert loaded == {}


def test_storage_dtype_requires_a_device_mesh(monkeypatch):
    with pytest.raises(ValueError, match="single rank"):
        _configure(monkeypatch, with_mesh=False)


def test_real_single_rank_mesh_is_not_fsdp2_sharded():
    # The production check: a world of one rank is never sharded by Automodel.
    assert not salm_module._llm_is_fsdp2_sharded(_Mesh())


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


@pytest.mark.parametrize("name", ["float_32", "fp33", "torch.flaot32"])
def test_strategy_rejects_unknown_dtype_names(name):
    with pytest.raises(ValueError, match="Unrecognized dtype"):
        AutomodelParallelStrategy(param_storage_dtype=name)


@pytest.mark.parametrize(
    "value, expected",
    [
        ("float32", torch.float32),
        ("fp32", torch.float32),
        ("torch.float32", torch.float32),
        (torch.float32, torch.float32),
        ("bf16", torch.bfloat16),
        (None, None),
    ],
)
def test_strategy_parses_storage_dtype_from_yaml(value, expected):
    from nemo.utils.trainer_utils import resolve_trainer_cfg

    strategy = {"_target_": "nemo.collections.speechlm2.parts.parallel.AutomodelParallelStrategy"}
    if value is not None:
        strategy["param_storage_dtype"] = str(value) if isinstance(value, torch.dtype) else value
    trainer = resolve_trainer_cfg(DictConfig({"strategy": strategy}))
    assert trainer["strategy"].param_storage_dtype == expected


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
            host = SimpleNamespace(
                embed_tokens=SimpleNamespace(weight=weight),
                _weight_compute_dtype=torch.bfloat16,
                _get_moe_dp_group=lambda: mesh["dp"].get_group(),
            )
            host._in_compute_dtype = types.MethodType(salm_module.SALMAutomodel._in_compute_dtype, host)
            host._gather_embedding_weight = types.MethodType(salm_module.SALMAutomodel._gather_embedding_weight, host)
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


def test_compute_dtype_cast_on_dp_and_tp_sharded_weights(tmp_path, speechlm2_cpu_mp_start_method):
    mp.start_processes(
        _run_sharded_compute_dtype,
        args=(4, str(tmp_path / "init")),
        nprocs=4,
        join=True,
        start_method=speechlm2_cpu_mp_start_method,
    )


class _FusedCE:
    """CPU stand-in for the fused linear CE: Automodel's gradient-correct materializer plus a linear loss."""

    materialize_lm_weight = staticmethod(LinearCrossEntropy.materialize_lm_weight)

    def __init__(self, coeffs):
        self.coeffs = coeffs
        self.seen = []

    def __call__(self, hidden, targets, weight, grad_reduce_group=None):
        weight = self.materialize_lm_weight(weight, grad_reduce_group=grad_reduce_group)
        self.seen.append((weight.dtype, isinstance(weight, DTensor)))
        return (weight.float() * self.coeffs).sum()


def _run_weight_paths(rank, world_size, init_file):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("dp",))
        group = mesh.get_group()
        # Per-rank loss coefficients (= per-rank weight gradients) 1 and 2**-9: summed in bf16 they round to 1.
        coeff = torch.full((4, 3), 1.0 if rank == 0 else 2.0**-9)
        expected = torch.full((4, 3), (1.0 + 2.0**-9) / world_size)  # fp32 average, as FSDP reduces gradients

        def host(main_fused, mtp_fused):
            weight = torch.nn.Parameter(distribute_tensor(torch.zeros(4, 3), mesh, [Shard(0)]))
            h = SimpleNamespace(
                _weight_compute_dtype=torch.bfloat16,
                _fused_linear_cross_entropy=_FusedCE(coeff) if main_fused else None,
                _mtp_loss_fn=_FusedCE(coeff) if mtp_fused else None,
                llm=SimpleNamespace(get_output_embeddings=lambda: SimpleNamespace(weight=weight)),
            )
            for name in ("_in_compute_dtype", "_lm_head_weight", "_materialize_lm_weights"):
                setattr(h, name, types.MethodType(getattr(salm_module.SALMAutomodel, name), h))
            return h, weight

        def check(weight):
            assert weight.grad.dtype == torch.float32
            torch.testing.assert_close(weight.grad.full_tensor(), expected, atol=0, rtol=0)

        # Main-only fused CE: gathered in fp32, then cast; bf16 compute.
        h, weight = host(main_fused=True, mtp_fused=False)
        loss, _ = salm_module.SALMAutomodel._compute_training_cross_entropy_sum(
            h, {"hidden_states": torch.zeros(1)}, torch.zeros(1), group
        )
        assert h._fused_linear_cross_entropy.seen == [(torch.bfloat16, False)]
        loss.backward()
        check(weight)

        # Shared main + MTP gather, and eager main CE with a fused MTP loss.
        for main_fused in (True, False):
            h, weight = host(main_fused=main_fused, mtp_fused=True)
            main_w, mtp_w = h._materialize_lm_weights(True, group)
            assert mtp_w.dtype == torch.bfloat16 and not isinstance(mtp_w, DTensor)
            assert (main_w is mtp_w) if main_fused else main_w is None
            (mtp_w.float() * coeff).sum().backward()
            check(weight)
    finally:
        dist.destroy_process_group()


def test_lm_head_weight_is_gathered_in_storage_dtype_then_cast(tmp_path, speechlm2_cpu_mp_start_method):
    """Two ranks with different gradients: the cross-rank reduction keeps the fp32 sum (bf16 would lose it)."""
    mp.start_processes(
        _run_weight_paths,
        args=(2, str(tmp_path / "init")),
        nprocs=2,
        join=True,
        start_method=speechlm2_cpu_mp_start_method,
    )
