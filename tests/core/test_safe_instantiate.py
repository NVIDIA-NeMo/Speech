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
from unittest.mock import patch

import pytest
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.strategies import DDPStrategy
from omegaconf import DictConfig
from torch.distributed.fsdp import MixedPrecisionPolicy

from nemo.collections.common.tokenizers.text_to_speech.tts_tokenizers import BaseTokenizer
from nemo.collections.tts.g2p.models.base import BaseG2p
from nemo.core.classes.common import Serialization, _is_target_allowed, safe_instantiate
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
