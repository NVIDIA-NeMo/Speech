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

import dataclasses
import functools
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from hydra.core.utils import env_override
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.strategies import DDPStrategy
from omegaconf import DictConfig
from torch.distributed.fsdp import MixedPrecisionPolicy

from nemo.collections.common.tokenizers.text_to_speech.tts_tokenizers import BaseTokenizer
from nemo.collections.tts.g2p.models.base import BaseG2p
from nemo.constants import NEMO_ENV_ALLOWED_TARGET_PREFIXES
from nemo.core.classes import common
from nemo.core.classes.common import (
    Serialization,
    UnsafeTargetError,
    _is_target_allowed,
    add_allowed_target_prefixes,
    safe_instantiate,
)
from nemo.utils.decorators import experimental


class MockDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 1

    def __getitem__(self, index):
        return index


def get_class_path(cls):
    return f"{cls.__module__}.{cls.__name__}"


class MockG2p(BaseG2p):
    def __call__(self, text: str) -> str:
        return text


class MockTokenizer(BaseTokenizer):
    def __init__(self):
        super().__init__(tokens=["a"])

    def encode(self, text: str) -> list[int]:
        return [0]


@experimental
class MockExperimentalModule(torch.nn.Module):
    """nn.Module wrapped by @experimental (wrapt), like asr's TransformerEncoder."""

    def __init__(self, value: int = 0):
        super().__init__()
        self.value = value


@pytest.mark.unit
@pytest.mark.parametrize(
    "config,expected_type",
    [
        ({"_target_": "torch.nn.Linear", "in_features": 1, "out_features": 1}, torch.nn.Linear),
        ({"_target_": get_class_path(MockDataset)}, MockDataset),
        ({"_target_": "torch.distributed.fsdp.MixedPrecisionPolicy"}, MixedPrecisionPolicy),
        ({"_target_": "lightning.pytorch.callbacks.ModelCheckpoint"}, ModelCheckpoint),
        ({"_target_": "lightning.pytorch.strategies.DDPStrategy"}, DDPStrategy),
    ],
)
def test_safe_instantiate_allows_approved_targets(config, expected_type):
    obj = safe_instantiate(DictConfig(config))
    assert isinstance(obj, expected_type)


@pytest.mark.unit
@pytest.mark.parametrize(
    "target,target_type",
    [
        ("nemo_text_processing.text_normalization.normalize.Normalizer", type("MockNormalizer", (), {})),
        ("nemo.collections.tts.torch.g2ps.EnglishG2p", MockG2p),
        ("nemo.collections.tts.torch.tts_tokenizers.EnglishPhonemesTokenizer", MockTokenizer),
    ],
)
def test_safe_instantiate_allows_exact_exception_targets(target, target_type):
    sentinel = object()
    config = DictConfig({"_target_": target})

    with (
        patch("hydra.utils.get_class", return_value=target_type),
        patch("hydra.utils.instantiate", return_value=sentinel) as instantiate_mock,
    ):
        obj = safe_instantiate(config)

    assert obj is sentinel
    instantiate_mock.assert_called_once_with(config)


@pytest.mark.unit
@pytest.mark.parametrize(
    "target_type,allowed",
    [
        (type("FlashAdamW", (torch.optim.AdamW,), {}), True),
        (type("NotAnOptimizer", (), {}), False),
    ],
)
def test_safe_instantiate_allows_only_flashoptim_optimizers(target_type, allowed):
    # The speechlm2 Automodel recipes (e.g. examples/speechlm2/conf/salm_automodel.yaml) use flashoptim.FlashAdamW.
    with patch("hydra.utils.get_class", return_value=target_type):
        assert _is_target_allowed("flashoptim.FlashAdamW") is allowed


@pytest.mark.unit
@pytest.mark.parametrize(
    "target_type,allowed",
    [
        (dataclasses.make_dataclass("LoopSchedule", [("max_loops", int)]), True),
        (type("Module", (torch.nn.Module,), {}), False),
        (type("NotADataclass", (), {}), False),
    ],
)
def test_safe_instantiate_allows_only_automodel_dataclasses(target_type, allowed):
    # SALMAutomodel's model.automodel_kwargs build NeMo Automodel's typed config objects, e.g. a QATConfig.
    with patch("hydra.utils.get_class", return_value=target_type):
        assert _is_target_allowed("nemo_automodel.components.models.dory.LoopSchedule") is allowed


@pytest.mark.unit
def test_model_restoration_builds_automodel_dataclasses_and_blocks_other_automodel_classes():
    qat = pytest.importorskip("nemo_automodel.components.quantization.qat")
    target = "nemo_automodel.components.quantization.qat.QATConfig"

    built = Serialization.from_config_dict(DictConfig({"_target_": target, "quantizer_type": "int4_weight_only"}))
    assert isinstance(built, qat.QATConfig) and built.quantizer_type == "int4_weight_only"

    module = "nemo_automodel.components.loss.masked_ce.MaskedCrossEntropy"  # an nn.Module, not a dataclass
    with pytest.raises(ValueError, match=f"Instantiation of unsafe target '{module}' is blocked"):
        Serialization.from_config_dict(DictConfig({"_target_": module}))


@pytest.mark.unit
@pytest.mark.parametrize(
    "target",
    [
        "subprocess.Popen",
        "builtins.open",
        "os.system",
    ],
)
def test_safe_instantiate_blocks_unsafe_targets_before_hydra(target):
    config = DictConfig({"_target_": target})
    with patch("hydra.utils.instantiate") as instantiate_mock:
        with pytest.raises(ValueError, match=f"Instantiation of unsafe target '{target}' is blocked"):
            safe_instantiate(config)

    instantiate_mock.assert_not_called()


@pytest.mark.unit
def test_safe_instantiate_requires_explicit_approval_for_asr_functions():
    config = DictConfig({"_target_": "nemo.collections.asr.parts.submodules.tdnn_attention.lens_to_mask"})
    with patch("hydra.utils.instantiate") as instantiate_mock, pytest.raises(UnsafeTargetError):
        safe_instantiate(config)

    instantiate_mock.assert_not_called()


@pytest.mark.unit
def test_missing_dependency_does_not_approve_unresolved_asr_functions():
    target = "nemo.collections.asr.parts.submodules.tdnn_attention.lens_to_mask"
    with (
        patch("hydra.utils.get_class", side_effect=ImportError("No module named optional")),
        patch("hydra.utils.get_object", side_effect=ImportError("No module named optional")),
    ):
        assert not _is_target_allowed(target)


@pytest.mark.unit
@pytest.mark.parametrize(
    "target",
    [
        "nemo.collections.asr.modules.transformer.get_nemo_transformer",
        "nemo.collections.asr.modules.transformer.transformer_utils.get_nemo_transformer",
    ],
)
def test_safe_instantiate_allows_asr_transformer_factory(target):
    assert _is_target_allowed(target)


@pytest.mark.unit
def test_safe_instantiate_validates_nested_targets_before_hydra():
    config = DictConfig(
        {
            "_target_": "torch.nn.ModuleList",
            "modules": [
                {"_target_": "torch.nn.Linear", "in_features": 1, "out_features": 1},
                {"_target_": "subprocess.Popen"},
            ],
        }
    )

    with patch("hydra.utils.instantiate") as instantiate_mock:
        with pytest.raises(ValueError, match="Instantiation of unsafe target 'subprocess.Popen' is blocked"):
            safe_instantiate(config)

    instantiate_mock.assert_not_called()


@pytest.mark.unit
def test_safe_instantiate_allows_wrapt_decorated_module():
    """Regression: a wrapt-decorated (@experimental) nn.Module must not be blocked."""
    target = get_class_path(MockExperimentalModule)

    assert _is_target_allowed(target) is True

    obj = safe_instantiate(DictConfig({"_target_": target, "value": 7}))
    assert isinstance(obj, torch.nn.Module)
    assert obj.value == 7


@pytest.mark.unit
def test_safe_instantiate_allows_experimental_asr_transformer_encoder():
    """The originally reported target: an @experimental nn.Module in asr.modules."""
    pytest.importorskip("nemo.collections.asr.modules.transformer_encoder")

    assert _is_target_allowed("nemo.collections.asr.modules.transformer_encoder.TransformerEncoder") is True
    assert _is_target_allowed("nemo.collections.asr.modules.TransformerEncoder") is True


@pytest.mark.unit
def test_safe_instantiate_allows_nemo_optimizers_only():
    # NeMo's own optimizers (e.g. Muon) are torch Optimizer subclasses under nemo.core.optim
    assert _is_target_allowed("nemo.core.optim.muon.Muon") is True
    assert _is_target_allowed("nemo.core.optim.Muon") is True
    # other callables in that namespace stay blocked
    assert _is_target_allowed("nemo.core.optim.muon.zeropower_via_newtonschulz5") is False
    # LR schedulers in the same namespace keep their own rule
    assert _is_target_allowed("nemo.core.optim.lr_scheduler.CosineAnnealing") is True


@pytest.fixture
def external_package(tmp_path, monkeypatch):
    """Provide packages outside NeMo's allow-list for testing target opt-in and namespace isolation."""
    (tmp_path / "trusted_blocks").mkdir()
    (tmp_path / "trusted_blocks" / "__init__.py").write_text(
        textwrap.dedent(
            """
            import functools
            import os
            import torch
            from torch.nn import Linear

            from nemo.utils.decorators import experimental
            from trusted_blocks.layers import Scale, scale


            @experimental
            class ExperimentalScale(Scale):
                pass


            @functools.lru_cache
            def cached_scale(factor: float = 2.0):
                return Scale(factor)


            def self_wrapped_scale(factor: float = 2.0):
                return Scale(factor)


            self_wrapped_scale.__wrapped__ = self_wrapped_scale
            partial_scale = functools.partial(scale)
            """
        )
    )
    (tmp_path / "trusted_blocks" / "layers.py").write_text(
        textwrap.dedent(
            """
            import torch


            class Scale(torch.nn.Module):
                def __init__(self, factor: float = 2.0):
                    super().__init__()
                    self.factor = factor

                def forward(self, x):
                    return x * self.factor


            def scale(factor: float = 2.0):
                return Scale(factor)


            class Plain:
                pass


            class FromConfig:
                def __init__(self, cfg):
                    self.cfg = cfg
            """
        )
    )
    (tmp_path / "trusted_blocks_other.py").write_text(
        textwrap.dedent(
            """
            import torch


            class Scale(torch.nn.Module):
                pass
            """
        )
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(common, "_ADDED_TARGET_PREFIXES", set())
    monkeypatch.setattr(common, "_ENV_TARGET_PREFIXES", "")
    yield "trusted_blocks"
    for name in [name for name in sys.modules if name.startswith("trusted_blocks")]:
        del sys.modules[name]


@pytest.mark.unit
def test_external_target_is_blocked_by_default(external_package):
    assert _is_target_allowed("trusted_blocks.Scale") is False
    assert _is_target_allowed("trusted_blocks.layers.scale") is False

    with pytest.raises(UnsafeTargetError, match="NEMO_ALLOWED_TARGET_PREFIXES") as excinfo:
        safe_instantiate(DictConfig({"_target_": "trusted_blocks.Scale"}))
    assert "Instantiation of unsafe target 'trusted_blocks.Scale' is blocked" in str(excinfo.value)
    assert "add_allowed_target_prefixes" in str(excinfo.value)


@pytest.mark.unit
@pytest.mark.parametrize(
    "target",
    [
        "trusted_blocks.Scale",
        "trusted_blocks.layers.Scale",
        "trusted_blocks.scale",
        "trusted_blocks.layers.scale",
    ],
)
def test_added_prefix_allows_classes_and_functions(external_package, target):
    add_allowed_target_prefixes(external_package)

    assert _is_target_allowed(target) is True
    obj = safe_instantiate(DictConfig({"_target_": target, "factor": 3.0}))
    assert type(obj).__name__ == "Scale"
    assert obj.factor == 3.0


@pytest.mark.unit
def test_added_prefix_allows_a_partial_section(external_package):
    """The form a parent module builds a configurable block from: `_partial_: true`, the parent fills the rest."""
    add_allowed_target_prefixes("trusted_blocks.")

    partial = safe_instantiate(DictConfig({"_target_": "trusted_blocks.Scale", "_partial_": True}))
    assert isinstance(partial, functools.partial)
    assert partial(factor=5.0).factor == 5.0


@pytest.mark.unit
@pytest.mark.parametrize(
    "target",
    ["trusted_blocks.ExperimentalScale", "trusted_blocks.cached_scale", "trusted_blocks.self_wrapped_scale"],
)
def test_added_prefix_allows_decorated_classes_and_functions(external_package, target):
    add_allowed_target_prefixes(external_package)

    obj = safe_instantiate(DictConfig({"_target_": target, "factor": 3.0}))
    assert isinstance(obj, torch.nn.Module)
    assert obj.factor == 3.0


@pytest.mark.unit
def test_added_prefix_allows_a_block_nested_in_a_builtin_target(external_package):
    config = DictConfig(
        {"_target_": "torch.nn.Sequential", "_args_": [{"_target_": "trusted_blocks.Scale", "factor": 3.0}]}
    )
    with pytest.raises(UnsafeTargetError, match="Instantiation of unsafe target 'trusted_blocks.Scale' is blocked"):
        safe_instantiate(config)

    add_allowed_target_prefixes(external_package)

    module = safe_instantiate(config)
    assert isinstance(module, torch.nn.Sequential)
    assert module[0].factor == 3.0


class MockSerialization(Serialization):
    def __init__(self, cfg):
        self.cfg = cfg


@pytest.mark.unit
def test_added_prefix_allows_the_legacy_target_key(external_package):
    config = DictConfig({"target": "trusted_blocks.layers.FromConfig"})
    with pytest.raises(UnsafeTargetError, match="Instantiation of unsafe target"):
        MockSerialization.from_config_dict(config)

    add_allowed_target_prefixes(external_package)

    assert type(MockSerialization.from_config_dict(config)).__name__ == "FromConfig"


@pytest.mark.unit
def test_added_prefix_allows_plain_classes_defined_in_the_package(external_package):
    add_allowed_target_prefixes(external_package)

    assert _is_target_allowed("trusted_blocks.layers.Plain") is True


@pytest.mark.unit
def test_added_prefix_can_be_a_submodule(external_package):
    add_allowed_target_prefixes("trusted_blocks.layers")

    assert _is_target_allowed("trusted_blocks.layers.Scale") is True
    # the target itself must lie under the prefix, not only the object it resolves to
    assert _is_target_allowed("trusted_blocks.Scale") is False


@pytest.mark.unit
@pytest.mark.parametrize(
    "target",
    [
        "trusted_blocks.os.system",
        "trusted_blocks.torch.nn.Linear",
        "trusted_blocks.layers.torch.save",
        "trusted_blocks.Linear",
        "trusted_blocks.partial_scale",
        "trusted_blocks",
        "trusted_blocks.layers",
        "trusted_blocks.missing",
        "trusted_blocks_other.Scale",
    ],
)
def test_added_prefix_does_not_leak_out_of_the_package(external_package, target):
    """Blocked: an attribute path out of the package, a name from elsewhere, a module, a missing name, a sibling."""
    add_allowed_target_prefixes(external_package)

    assert _is_target_allowed(target) is False
    with pytest.raises(UnsafeTargetError):
        safe_instantiate(DictConfig({"_target_": target}))


@pytest.mark.unit
def test_refused_target_under_an_added_prefix_is_not_told_to_add_the_prefix(external_package):
    add_allowed_target_prefixes(external_package)

    with pytest.raises(UnsafeTargetError, match="does not resolve to a class or function") as excinfo:
        safe_instantiate(DictConfig({"_target_": "trusted_blocks.Linear"}))
    assert NEMO_ENV_ALLOWED_TARGET_PREFIXES not in str(excinfo.value)


@pytest.mark.unit
def test_class_path_as_prefix_is_refused_with_the_reason(external_package):
    add_allowed_target_prefixes("trusted_blocks.layers.Scale")

    with pytest.raises(UnsafeTargetError, match="a prefix names a module, not a class"):
        safe_instantiate(DictConfig({"_target_": "trusted_blocks.layers.Scale"}))


@pytest.mark.unit
def test_added_prefixes_from_the_environment(external_package, monkeypatch):
    """`_ENV_TARGET_PREFIXES` holds the value the variable had when NeMo was imported."""
    monkeypatch.setattr(common, "_ENV_TARGET_PREFIXES", " some_other_package, trusted_blocks. ")

    assert safe_instantiate(DictConfig({"_target_": "trusted_blocks.Scale", "factor": 3.0})).factor == 3.0
    assert _is_target_allowed("trusted_blocks_other.Scale") is False


@pytest.mark.unit
def test_environment_is_read_when_nemo_is_imported(external_package):
    """A fresh process: the variable set before the start is trusted, the one set after the import is not."""
    script = textwrap.dedent(
        f"""
        import os
        from nemo.core.classes.common import _is_target_allowed

        os.environ["{NEMO_ENV_ALLOWED_TARGET_PREFIXES}"] = "trusted_blocks_other"
        print(_is_target_allowed("trusted_blocks.Scale"), _is_target_allowed("trusted_blocks_other.Scale"))
        """
    )
    env = {**os.environ, NEMO_ENV_ALLOWED_TARGET_PREFIXES: "trusted_blocks", "PYTHONPATH": os.pathsep.join(sys.path)}
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[-2:] == ["True", "False"]


def _run_hydra_runner_script(
    tmp_path: Path, job_config: str, trusted_at_start: str | None
) -> subprocess.CompletedProcess:
    """Run a `hydra_runner` script whose config has `job_config` as its `hydra.job` section, in a fresh process."""
    (tmp_path / "config.yaml").write_text(f"hydra:\n  job:\n    {job_config}\n")
    (tmp_path / "script.py").write_text(
        textwrap.dedent(
            """
            from nemo.core.config import hydra_runner


            @hydra_runner(config_path=".", config_name="config")
            def main(cfg):
                print("task function ran")


            main()
            """
        )
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    env.pop(NEMO_ENV_ALLOWED_TARGET_PREFIXES, None)
    if trusted_at_start is not None:
        env[NEMO_ENV_ALLOWED_TARGET_PREFIXES] = trusted_at_start
    command = [sys.executable, str(tmp_path / "script.py")]
    return subprocess.run(command, env=env, cwd=tmp_path, capture_output=True, text=True, timeout=300)


@pytest.mark.unit
@pytest.mark.parametrize("trusted_at_start", [None, "trusted_blocks_other"])
def test_hydra_runner_refuses_a_config_that_sets_the_environment_variable(tmp_path, trusted_at_start):
    """Processes started by the task function, such as the other DDP ranks, would import NeMo with the variable set."""
    job_config = f"env_set: {{{NEMO_ENV_ALLOWED_TARGET_PREFIXES}: trusted_blocks}}"
    result = _run_hydra_runner_script(tmp_path, job_config, trusted_at_start)

    assert result.returncode != 0
    assert "UnsafeTargetError" in result.stderr and "is 'trusted_blocks' when" in result.stderr, result.stderr
    assert "task function ran" not in result.stdout


@pytest.mark.unit
def test_hydra_runner_refuses_a_value_that_resolves_differently_inside_the_task_function(tmp_path):
    """The interpolation gives `trusted_blocks` when Hydra applies it and an empty value once `TRUST_SOURCE` is set."""
    interpolation = '"${oc.env:TRUST_SOURCE,trusted_blocks}"'
    job_config = f'env_set: {{{NEMO_ENV_ALLOWED_TARGET_PREFIXES}: {interpolation}, TRUST_SOURCE: ""}}'
    result = _run_hydra_runner_script(tmp_path, job_config, trusted_at_start=None)

    assert result.returncode != 0
    assert "UnsafeTargetError" in result.stderr and "is 'trusted_blocks' when" in result.stderr, result.stderr
    assert "task function ran" not in result.stdout


@pytest.mark.unit
def test_hydra_runner_allows_a_config_that_forwards_the_environment_variable(tmp_path):
    """`hydra.job.env_copy` puts the value of the launch environment into `env_set`: no new trust."""
    job_config = f"env_copy: [{NEMO_ENV_ALLOWED_TARGET_PREFIXES}]"
    result = _run_hydra_runner_script(tmp_path, job_config, trusted_at_start="trusted_blocks")

    assert result.returncode == 0, result.stderr
    assert "task function ran" in result.stdout


@pytest.mark.unit
def test_hydra_env_set_cannot_grant_trust(external_package):
    """Hydra applies `hydra.job.env_set` of a config around the task function: a config must not trust itself."""
    with env_override({NEMO_ENV_ALLOWED_TARGET_PREFIXES: "trusted_blocks"}):
        assert _is_target_allowed("trusted_blocks.Scale") is False
        with pytest.raises(UnsafeTargetError, match="Instantiation of unsafe target 'trusted_blocks.Scale'"):
            safe_instantiate(DictConfig({"_target_": "trusted_blocks.Scale"}))


@pytest.mark.unit
@pytest.mark.parametrize("prefix", ["", " ", ".", "my-blocks", "my..blocks", "os.system()"])
def test_add_allowed_target_prefixes_rejects_invalid_prefixes(external_package, prefix):
    with pytest.raises(ValueError, match=re.escape(f"Invalid module prefix {prefix!r}")):
        add_allowed_target_prefixes("trusted_blocks", prefix)
    assert _is_target_allowed("trusted_blocks.Scale") is False


@pytest.mark.unit
@pytest.mark.parametrize("prefix", ["builtins", "os", "os.path", "subprocess."])
def test_standard_library_modules_cannot_be_trusted(external_package, monkeypatch, prefix):
    with pytest.raises(ValueError, match="standard library"):
        add_allowed_target_prefixes("trusted_blocks", prefix)
    assert _is_target_allowed("trusted_blocks.Scale") is False

    monkeypatch.setattr(common, "_ENV_TARGET_PREFIXES", prefix)
    with pytest.raises(UnsafeTargetError, match="standard library"):
        safe_instantiate(DictConfig({"_target_": "builtins.print"}))


@pytest.mark.unit
@pytest.mark.parametrize("prefix", [None, ["trusted_blocks"], b"trusted_blocks"])
def test_add_allowed_target_prefixes_rejects_non_strings(external_package, prefix):
    with pytest.raises(TypeError, match="must be a string"):
        add_allowed_target_prefixes("trusted_blocks", prefix)
    assert _is_target_allowed("trusted_blocks.Scale") is False


@pytest.mark.unit
@pytest.mark.parametrize("target", ["trusted_blocks.Scale", "torch.nn.Linear"])
def test_invalid_prefix_in_the_environment_fails_every_check(external_package, monkeypatch, target):
    monkeypatch.setattr(common, "_ENV_TARGET_PREFIXES", "trusted_blocks,my-blocks")

    with pytest.raises(UnsafeTargetError, match="Invalid module prefix 'my-blocks' in NEMO_ALLOWED_TARGET_PREFIXES"):
        safe_instantiate(DictConfig({"_target_": target}))


@pytest.mark.unit
def test_invalid_prefix_in_the_environment_fails_the_legacy_target_key(external_package, monkeypatch):
    """The legacy path falls back to the calling class when the target class cannot be built."""
    monkeypatch.setattr(common, "_ENV_TARGET_PREFIXES", "my-blocks")

    with pytest.raises(UnsafeTargetError, match="Invalid module prefix 'my-blocks'"):
        MockSerialization.from_config_dict(DictConfig({"target": "trusted_blocks.layers.FromConfig"}))


@pytest.mark.unit
def test_added_prefix_leaves_the_builtin_allow_list_unchanged(external_package):
    add_allowed_target_prefixes(external_package)

    assert _is_target_allowed("torch.nn.Linear") is True
    assert _is_target_allowed("subprocess.Popen") is False
