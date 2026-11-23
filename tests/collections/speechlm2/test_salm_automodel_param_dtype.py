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
"""``model.param_dtype`` and ``perception.output_norm`` in SALMAutomodel."""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import DictConfig
from torch.distributed.fsdp import MixedPrecisionPolicy

import nemo.collections.speechlm2.models.salm_automodel as salm_module
from nemo.collections.speechlm2.modules.perception import AudioPerceptionModule, sphere_project


class _Perception(torch.nn.Module):
    def __init__(self, output_norm=None):
        super().__init__()
        self.proj = torch.nn.Linear(2, 4, bias=False)
        self.register_buffer("window", torch.ones(2))
        self.output_norm = output_norm

    def set_activation_checkpointing(self, _enabled):
        return None


class _LLM(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=4)
        self.mtp = None
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(5, 4).to(dtype)
        with torch.no_grad():
            self.model.embed_tokens.weight.copy_(torch.eye(5, 4) * 3.0)


class _Mesh:
    mesh_dim_names = ("dp",)

    def __getitem__(self, _name):
        return SimpleNamespace(size=lambda: 1)


def _configure(monkeypatch, param_dtype=None, output_norm=None, with_mesh=True):
    model = salm_module.SALMAutomodel.__new__(salm_module.SALMAutomodel)
    torch.nn.Module.__init__(model)
    model.cfg = DictConfig(
        {
            "pretrained_llm": "unused",
            "pretrained_asr": "unused",
            "torch_dtype": "bfloat16",
            "param_dtype": param_dtype,
            "perception": {"output_norm": output_norm},
        }
    )
    model._trainer = None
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
        salm_module,
        "setup_speech_encoder",
        lambda model, **_kwargs: setattr(model, "perception", _Perception(output_norm)),
    )
    monkeypatch.setattr(salm_module, "update_perception_output_dim", lambda _model: None)
    monkeypatch.setattr(salm_module, "maybe_load_pretrained_models", lambda _model: None)
    monkeypatch.setattr(salm_module, "_fully_shard_perception", shard_perception)
    setup = None
    if with_mesh:
        setup = SimpleNamespace(mesh_context=SimpleNamespace(device_mesh=_Mesh(), moe_mesh=None, pp_size=1))
    salm_module.SALMAutomodel.configure_model(model, distributed_setup=setup)
    return model, loaded, sharded


def test_param_dtype_stores_fp32_and_computes_in_bf16(monkeypatch):
    model, loaded, sharded = _configure(monkeypatch, param_dtype="float32")

    assert loaded["dtype"] == torch.float32
    assert all(p.dtype == torch.float32 for p in model.perception.parameters())
    assert model.perception.window.dtype == torch.bfloat16
    # Wrapped even on a single rank: the policy is what casts the fp32 storage for compute.
    assert sharded["mixed_precision"] == MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
    )
    assert model._use_fsdp
    weight = model.embed_tokens.weight
    assert model._in_compute_dtype(weight).dtype == torch.bfloat16
    assert model._embed_tokens(torch.tensor([0, 1])).dtype == torch.bfloat16


def test_without_param_dtype_storage_is_unchanged(monkeypatch):
    model, loaded, sharded = _configure(monkeypatch)

    assert loaded["dtype"] == torch.bfloat16
    assert all(p.dtype == torch.bfloat16 for p in model.perception.parameters())
    assert sharded == {}  # single rank, no mixed-precision policy: perception is not wrapped
    weight = model.embed_tokens.weight
    assert model._in_compute_dtype(weight) is weight


def test_param_dtype_rejects_perception_freeze_config(monkeypatch):
    model = salm_module.SALMAutomodel.__new__(salm_module.SALMAutomodel)
    torch.nn.Module.__init__(model)
    model.cfg = DictConfig(
        {"torch_dtype": "bfloat16", "param_dtype": "float32", "perception_freeze_config": {"freeze_modules": []}}
    )
    model._trainer = None
    with pytest.raises(ValueError, match="perception_freeze_config"):
        salm_module.SALMAutomodel.configure_model(model)


def test_output_norm_auto_resolves_to_mean_embedding_norm(monkeypatch):
    model, _, _ = _configure(monkeypatch, output_norm="auto", with_mesh=False)

    expected = (torch.eye(5, 4) * 3.0).norm(dim=-1).mean().item()  # one zero row: 4 x 3.0 / 5
    assert model.perception.output_norm == pytest.approx(expected)
    assert model.cfg.perception.output_norm == pytest.approx(expected)


def test_output_norm_fixed_radius_is_kept(monkeypatch):
    model, _, _ = _configure(monkeypatch, output_norm=2.5, with_mesh=False)

    assert model.perception.output_norm == 2.5


@pytest.mark.parametrize("te_fp8, expected", [(None, 1), (object(), 16)])
def test_packed_token_alignment_covers_fp8_weight_gradient_gemm(te_fp8, expected):
    model = salm_module.SALMAutomodel.__new__(salm_module.SALMAutomodel)
    torch.nn.Module.__init__(model)
    model.llm = SimpleNamespace(backend=SimpleNamespace(te_fp8=te_fp8))
    # FP8 weight-gradient GEMMs use the token count as the leading dimension: cuBLASLt needs it divisible by 16.
    assert model._packed_token_alignment() == expected


def _perception_projection(output_norm):
    perception = AudioPerceptionModule.__new__(AudioPerceptionModule)
    torch.nn.Module.__init__(perception)
    perception.proj = torch.nn.Linear(3, 6)
    perception.output_norm = output_norm
    return perception


@pytest.mark.parametrize("radius", [1.0, 51.2])
def test_perception_output_lies_on_the_sphere(radius):
    out = _perception_projection(radius)._project(torch.randn(2, 7, 3))

    torch.testing.assert_close(out.norm(dim=-1), torch.full((2, 7), radius))


def test_perception_without_output_norm_is_the_plain_projection():
    perception = _perception_projection(None)
    x = torch.randn(4, 3)

    torch.testing.assert_close(perception._project(x), perception.proj(x))


def test_perception_rejects_unresolved_auto_output_norm():
    with pytest.raises(ValueError, match="resolved"):
        _perception_projection("auto")._project(torch.randn(1, 3))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_sphere_project_scale_extremes(dtype):
    finfo = torch.finfo(dtype)
    rows = torch.randn(6, 64, dtype=torch.float64)
    scales = [finfo.tiny / 64, finfo.tiny * 1e3, 1e-20, 1.0, 1e20, finfo.max / 1e3]  # first row is subnormal
    x = torch.stack([(r / r.abs().max()) * s for r, s in zip(rows, scales)]).to(dtype)
    assert x[0].abs().max() < finfo.tiny
    x = torch.cat([x, torch.zeros(1, 64, dtype=dtype)])
    x.requires_grad_(True)
    y = sphere_project(x, 1.0)
    assert y.dtype == dtype and torch.isfinite(y).all()
    norms = y[:-1].double().norm(dim=-1)
    atol = 2**-8 if dtype == torch.bfloat16 else 10 * finfo.eps
    torch.testing.assert_close(norms, torch.ones_like(norms), rtol=0, atol=atol)
    assert torch.equal(y[-1], torch.zeros_like(y[-1]))  # zero row -> zero, not NaN
    y.double().sum().backward()
    assert torch.isfinite(x.grad[-3:]).all()


def test_sphere_project_gradient_is_the_tangent_projection():
    x = torch.randn(5, 16, dtype=torch.float64, requires_grad=True)
    g = torch.randn(5, 16, dtype=torch.float64)
    (sphere_project(x, 2.0) * g).sum().backward()
    xd = x.detach()
    u = xd / xd.norm(dim=-1, keepdim=True)
    expected = 2.0 * (g - (g * u).sum(-1, keepdim=True) * u) / xd.norm(dim=-1, keepdim=True)
    torch.testing.assert_close(x.grad, expected, rtol=1e-12, atol=1e-12)
    assert (x.grad * xd).sum(-1).abs().max() < 1e-12
