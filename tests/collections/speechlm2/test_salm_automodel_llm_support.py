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
"""Looped and nGPT LLM support and ``model.automodel_kwargs`` in SALMAutomodel."""

import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import tomllib
import torch
from lightning import LightningModule
from omegaconf import DictConfig, OmegaConf

import nemo.collections.speechlm2.models.salm_automodel as salm_module

hypersphere = pytest.importorskip("nemo_automodel.components.optim.hypersphere")
loop_schedule = pytest.importorskip("nemo_automodel.components.training.loop_schedule")


class _LoopedLLM(torch.nn.Module, loop_schedule.LoopScheduled):
    """A looped LLM whose schedule records its calls and runs ``step + dp_rank`` loops."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(2))
        self.calls = []
        self.loop_schedule = self._schedule

    def _schedule(self, step, dp_rank, dp_size):
        self.calls.append((step, dp_rank, dp_size))
        return step + dp_rank


class _UnitRowsLLM(torch.nn.Module, hypersphere.UnitHypersphereWeights):
    """An nGPT-style LLM whose weight rows keep unit norm."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.nn.functional.normalize(torch.randn(3, 4), dim=1))

    def weight_specs(self):
        return [("weight", self.weight, 1)]


class _StopAtForward(Exception):
    pass


def _model(llm, trainer=None):
    model = salm_module.SALMAutomodel.__new__(salm_module.SALMAutomodel)
    LightningModule.__init__(model)
    model.llm = llm
    model._trainer = trainer
    model._llm_num_loops = None
    # With context parallelism (2 ranks per sequence), the data-parallel group alone is rank 1 of 4.
    model._get_moe_dp_group = lambda include_cp=True: (
        SimpleNamespace(rank=lambda: 3, size=lambda: 8)
        if include_cp
        else SimpleNamespace(rank=lambda: 1, size=lambda: 4)
    )
    model._garbage_collection = SimpleNamespace(on_optimizer_step=lambda: None)
    logged = {}
    model.log = lambda name, value, **kwargs: logged.setdefault(name, []).append((value, kwargs))
    return model, logged


def test_the_training_forward_gets_the_loop_count_of_the_step():
    llm = _LoopedLLM()
    model, logged = _model(llm, trainer=SimpleNamespace(global_step=2))
    model.perception = SimpleNamespace(preprocessor=torch.nn.Identity(), encoder=torch.nn.Identity())
    model._log_training_batch_debug = lambda batch, batch_idx: None
    model._record_training_stats = lambda batch, inputs: None
    model.prepare_inputs = lambda batch: {
        "input_embeds": None,
        "attention_mask": None,
        "llm_kwargs": {"cu_seqlens": "packed"},
    }
    forward_kwargs = {}

    def forward(input_embeds, attention_mask=None, **kwargs):
        forward_kwargs.update(kwargs)
        raise _StopAtForward

    model.forward = forward
    with pytest.raises(_StopAtForward):
        model._training_step_batch({"input_ids": None}, batch_idx=0)

    assert llm.calls == [(2, 1, 4)]  # the step and this rank of the data-parallel group
    assert forward_kwargs == {"cu_seqlens": "packed", "num_loops": 3}
    assert logged["num_loops"] == [(3.0, {"on_step": True, "on_epoch": False, "batch_size": 1})]


def test_micro_batches_of_one_step_share_its_loop_count():
    llm = _LoopedLLM()
    model, _ = _model(llm, trainer=SimpleNamespace(global_step=7))
    model._llm_train_step_start()
    model._llm_train_step_start()  # a second micro-batch of the same optimizer step

    assert [c[0] for c in llm.calls] == [7, 7]
    assert model._llm_num_loops == 8


def test_the_loop_schedule_counts_steps_outside_a_trainer():
    llm = _LoopedLLM()
    model, _ = _model(llm)
    for _ in range(3):
        model._llm_train_step_start()

    assert [c[0] for c in llm.calls] == [0, 1, 2]


def test_a_looped_llm_without_a_loop_schedule_runs_its_default_loops():
    llm = _LoopedLLM()
    llm.loop_schedule = None
    model, logged = _model(llm)
    model._llm_train_step_start()

    assert model._llm_num_loops is None and logged == {}


def test_a_compiled_looped_llm_still_follows_its_loop_schedule():
    llm = _LoopedLLM()
    model, _ = _model(torch.compile(llm), trainer=SimpleNamespace(global_step=2))
    model._llm_train_step_start()

    assert llm.calls == [(2, 1, 4)] and model._llm_num_loops == 3


@pytest.mark.parametrize("compiled", [False, True])
def test_unit_norm_weights_are_projected_back_after_every_optimizer_step(compiled):
    llm = _UnitRowsLLM()
    model, _ = _model(torch.compile(llm) if compiled else llm)
    model.cfg = DictConfig({"optimizer": {"_target_": "torch.optim.SGD", "lr": 1.0}})
    optimizer = model.configure_optimizers()["optimizer"]
    llm.weight.grad = torch.randn(3, 4)
    optimizer.step()

    torch.testing.assert_close(llm.weight.detach().norm(dim=1), torch.ones(3))


def test_other_llms_are_unaffected():
    llm = torch.nn.Linear(2, 2)
    model, logged = _model(llm)
    model.cfg = DictConfig({"optimizer": {"_target_": "torch.optim.SGD", "lr": 1.0}})
    optimizer = model.configure_optimizers()["optimizer"]
    llm.weight.grad = torch.ones(2, 2)
    before = llm.weight.detach().clone()
    optimizer.step()
    model._llm_train_step_start()

    torch.testing.assert_close(llm.weight.detach(), before - 1.0)  # a plain SGD step
    assert model._llm_num_loops is None and logged == {}


def test_an_old_automodel_fails_with_install_instructions(monkeypatch):
    monkeypatch.setitem(sys.modules, "nemo_automodel.components.training.loop_schedule", None)  # as in 0.7.0
    with pytest.raises(ImportError, match="pinned Automodel commit"):
        salm_module.SALMAutomodel({"pretrained_llm": "unused", "audio_locator_tag": "<|audio|>"})


def test_the_pip_install_guide_pins_the_same_automodel_commit_as_uv():
    root = Path(__file__).parents[3]
    rev = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["uv"]["sources"]["nemo_automodel"]["rev"]
    guide = (root / "docs/source/starthere/install.rst").read_text()
    assert f"git+https://github.com/NVIDIA-NeMo/Automodel.git@{rev}'" in guide


def _configure_with(monkeypatch, **cfg):
    """Run ``configure_model`` up to the LLM loader and return the loader's keyword arguments."""
    model = salm_module.SALMAutomodel.__new__(salm_module.SALMAutomodel)
    torch.nn.Module.__init__(model)
    model.cfg = DictConfig({"pretrained_llm": "unused", "pretrained_asr": "unused", "torch_dtype": "bfloat16", **cfg})
    model._trainer = None
    model._use_fsdp = False
    model._use_tp = False
    model.setup_moe_options = lambda: None
    loader_kwargs = {}

    class _Stop(Exception):
        pass

    def load_llm(*_args, **kwargs):
        loader_kwargs.update(kwargs)
        raise _Stop

    monkeypatch.setattr(salm_module, "load_pretrained_automodel_llm", load_llm)
    with pytest.raises(_Stop):
        salm_module.SALMAutomodel.configure_model(model)
    return loader_kwargs


def test_automodel_kwargs_reach_the_loader(monkeypatch):
    kwargs = _configure_with(monkeypatch, automodel_kwargs={"truncation_depth": 1, "loop_schedule": {"max_loops": 4}})
    assert kwargs["truncation_depth"] == 1
    assert kwargs["loop_schedule"] == {"max_loops": 4}
    assert type(kwargs["loop_schedule"]) is dict  # a plain container, not DictConfig


def test_automodel_kwargs_target_builds_a_typed_automodel_config(monkeypatch):
    common = pytest.importorskip("nemo_automodel.components.models.common")
    target = "nemo_automodel.components.models.common.BackendConfig"
    kwargs = _configure_with(monkeypatch, automodel_kwargs={"typed": {"_target_": target, "attn": "sdpa"}})
    assert isinstance(kwargs["typed"], common.BackendConfig)
    assert kwargs["typed"].attn == "sdpa"


def test_the_documented_automodel_kwargs_reach_the_loader(monkeypatch):
    qat = pytest.importorskip("nemo_automodel.components.quantization.qat")
    docs = Path(__file__).parents[3] / "docs" / "source" / "speechlm2" / "configs.rst"
    block = docs.read_text().split("**Extra Automodel arguments", 1)[1].split(".. code-block:: yaml", 1)[1]
    yaml_lines = []
    for line in block.splitlines()[1:]:
        if line.strip() and not line.startswith(" "):
            break  # the end of the indented code block
        yaml_lines.append(line)
    documented = OmegaConf.create(textwrap.dedent("\n".join(yaml_lines))).model.automodel_kwargs

    kwargs = _configure_with(monkeypatch, automodel_kwargs=documented)

    assert kwargs["use_liger_kernel"] is False
    assert isinstance(kwargs["qat_config"], qat.QATConfig)
    assert kwargs["qat_config"].quantizer_type == "int8_dynact_int4weight"


def test_automodel_kwargs_allow_other_allowlisted_targets(monkeypatch):
    kwargs = _configure_with(
        monkeypatch, automodel_kwargs={"layer": {"_target_": "torch.nn.Linear", "in_features": 2, "out_features": 3}}
    )
    assert isinstance(kwargs["layer"], torch.nn.Linear)


def test_automodel_kwargs_reject_targets_outside_the_allowlist(monkeypatch):
    with pytest.raises(ValueError, match="unsafe target 'os.system'"):
        _configure_with(monkeypatch, automodel_kwargs={"typed": {"_target_": "os.system", "command": "true"}})


def test_automodel_kwargs_cannot_override_what_salm_sets(monkeypatch):
    with pytest.raises(ValueError, match="trust_remote_code"):
        _configure_with(monkeypatch, automodel_kwargs={"trust_remote_code": True})
    with pytest.raises(ValueError, match="num_nextn_predict_layers"):
        _configure_with(monkeypatch, automodel_kwargs={"num_nextn_predict_layers": 1})


def test_automodel_config_registry_is_loaded_before_the_tokenizer(monkeypatch):
    # The tokenizer reads the LLM's config.json via AutoConfig, which knows Automodel-only model types (registered
    # when nemo_automodel's registry is imported) only after that import.
    # Unload nemo_automodel for this test only, and restore the original module objects afterwards: modules
    # re-imported here must not leak into later tests (duplicate classes break their isinstance checks).
    original = {name: module for name, module in sys.modules.items() if name.startswith("nemo_automodel")}
    for name in original:
        del sys.modules[name]
    try:
        _check_registry_loaded_before_tokenizer(monkeypatch)
    finally:
        for name in [m for m in sys.modules if m.startswith("nemo_automodel")]:
            del sys.modules[name]
        sys.modules.update(original)


def _check_registry_loaded_before_tokenizer(monkeypatch):
    seen = {}

    class _Stop(Exception):
        pass

    def tokenizer(*_args, **_kwargs):
        seen["registry"] = "nemo_automodel._transformers.registry" in sys.modules
        raise _Stop

    monkeypatch.setattr(salm_module, "AutoTokenizer", tokenizer)
    with pytest.raises(_Stop):
        salm_module.SALMAutomodel({"pretrained_llm": "unused", "audio_locator_tag": "<|audio|>"})
    assert seen["registry"]


class _NonHFLayoutLLM(torch.nn.Module):
    """An LLM whose embedding is not at ``model.embed_tokens`` and whose head scales its logits."""

    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Module()
        self.backbone.embeddings = torch.nn.Embedding(5, 3)
        self.head = torch.nn.Linear(3, 5, bias=False)
        self.head.logit_scale = torch.nn.Parameter(torch.full((5,), 2.0))
        self.head.logits_weight = lambda: self.head.weight * self.head.logit_scale.unsqueeze(-1)

    def get_input_embeddings(self):
        return self.backbone.embeddings

    def get_output_embeddings(self):
        return self.head


def test_embeddings_come_from_get_input_embeddings():
    llm = _NonHFLayoutLLM()
    model, _ = _model(llm)
    assert model.embed_tokens is llm.backbone.embeddings
    ids = torch.tensor([[0, 4]])
    torch.testing.assert_close(model._embed_tokens(ids), llm.backbone.embeddings(ids))


def test_fused_linear_ce_uses_the_heads_logits_weight():
    llm = _NonHFLayoutLLM()
    model, _ = _model(llm)
    seen = {}

    def fused_ce(hidden, targets, weight, grad_reduce_group=None):
        seen["weight"] = weight
        return weight.sum()

    model._fused_linear_cross_entropy = fused_ce
    model._compute_training_cross_entropy_sum({"hidden_states": torch.zeros(1, 2, 3)}, torch.zeros(1, 2), None)
    torch.testing.assert_close(seen["weight"], 2.0 * llm.head.weight)
    seen["weight"].sum().backward()  # gradients reach the weight and the scale
    assert llm.head.weight.grad is not None and llm.head.logit_scale.grad is not None


@pytest.mark.parametrize("main_fused", [False, True])
def test_fused_mtp_loss_uses_the_heads_logits_weight(main_fused):
    llm = _NonHFLayoutLLM()
    model, _ = _model(llm)
    calls = []

    def materializer(name):
        def materialize(weight, grad_reduce_group=None):
            calls.append(name)
            return weight

        return SimpleNamespace(materialize_lm_weight=materialize)

    model._mtp_loss_fn = materializer("mtp")
    model._fused_linear_cross_entropy = materializer("main") if main_fused else None

    main, mtp = model._materialize_lm_weights(True, None)

    torch.testing.assert_close(mtp, 2.0 * llm.head.weight)  # the scaled head's effective weight
    if main_fused:
        assert main is mtp and calls == ["main"]  # one shared materialization
    else:
        assert main is None and calls == ["mtp"]
    assert model._materialize_lm_weights(False, None) == (None, None)
