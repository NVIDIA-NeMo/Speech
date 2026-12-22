# SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

import sys
from inspect import isclass
from typing import Any, Type

import pytest
import torch
import torch.nn as nn

import nemo.core.neural_types.elements as nelements
from nemo.core.classes import Exportable, ModelPT, NeuralModule, typecheck
from nemo.core.classes.mixins import AdapterModuleMixin
from nemo.core.neural_types import FloatType, NeuralType, VoidType
from nemo.utils.export_utils import ExportFormat


def get_all_neural_types() -> list[Type[nelements.ElementType]]:
    """Get all neural types (elements) by inspecting neural_types.element module"""
    neural_types = []
    for neural_type_str in dir(nelements):
        candidate = getattr(nelements, neural_type_str)
        if (
            isclass(candidate)
            and issubclass(candidate, nelements.ElementType)
            and candidate is not nelements.ElementType
        ):
            neural_types.append(candidate)
    return neural_types


class SimpleLinear(NeuralModule):
    """Simple linear projection. Test use of NeuralModule instead of nn.Module"""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 20, bias=False)

    def forward(self, x):
        return self.linear(x)


class SimpleLinearExportable(NeuralModule, Exportable):
    """Simple linear projection. Test use of NeuralModule with Exportable mixin"""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 20, bias=False)

    def forward(self, x):
        return self.linear(x)


class SimpleLinearWithAdapterMixin(NeuralModule, AdapterModuleMixin):
    """Simple linear projection. Test use of NeuralModule with AdapterModuleMixin mixin"""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 20, bias=False)

    def forward(self, x):
        return self.linear(x)


class SimpleLinearWithTypes(NeuralModule):
    """Simple linear projection. Test use of NeuralModule with input/output types"""

    @property
    def input_types(self) -> dict[str, Any]:
        return {
            "x": NeuralType(None, FloatType()),
        }

    @property
    def output_types(self) -> dict[str, Any]:
        return {
            "output": NeuralType(None, VoidType()),
        }

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 20, bias=False)

    @typecheck()
    def forward(self, x):
        return self.linear(x)


class DummyModuleWithIOTypes(NeuralModule):
    """Identity module. For testing input/output types in a sequence of network calls"""

    @property
    def input_types(self) -> dict[str, NeuralType]:
        return {
            "x": NeuralType(None, VoidType()),
        }

    @property
    def output_types(self) -> dict[str, NeuralType]:
        return {
            "output": NeuralType(None, FloatType()),
        }

    def forward(self, x):
        return x


class TestEagerModules:
    @pytest.mark.unit
    def test_simple_linear(self):
        """Test basic module derived from NeuralModule"""
        module = SimpleLinear()
        x = torch.zeros(2, 10)
        result = module(x)
        assert result.shape == (2, 20)
        assert torch.allclose(result, torch.zeros_like(result))

    @pytest.mark.unit
    def test_simple_linear_exportable(self):
        """Test basic module derived from NeuralModule and Exportable"""
        module = SimpleLinearExportable()
        x = torch.zeros(2, 10)
        result = module(x)
        assert result.shape == (2, 20)
        assert torch.allclose(result, torch.zeros_like(result))

    @pytest.mark.unit
    def test_simple_linear_with_adapter_mixin(self):
        """Test basic module derived from NeuralModule and Adapter Mixin"""
        module = SimpleLinearWithAdapterMixin()
        x = torch.zeros(2, 10)
        result = module(x)
        assert result.shape == (2, 20)
        assert torch.allclose(result, torch.zeros_like(result))

    @pytest.mark.unit
    def test_simple_linear_with_types(self):
        """Test basic module derived from NeuralModule containing types"""
        module = SimpleLinearWithTypes()
        x = torch.zeros(2, 10)
        result = module(x=x)
        assert result.shape == (2, 20)
        assert torch.allclose(result, torch.zeros_like(result))

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "neural_type",
        get_all_neural_types(),
    )
    def test_element_identity(self, neural_type: Type[nelements.ElementType]):
        element = neural_type()
        assert NeuralType(elements_type=element).elements_type is element
        assert repr(element) == neural_type.__name__

    @pytest.mark.unit
    @pytest.mark.parametrize("missing", ["onnx", "onnxscript"])
    def test_missing_export_dependency(self, tmp_path, monkeypatch, missing):
        monkeypatch.setitem(sys.modules, missing, None)
        module = SimpleLinearExportable()
        path = tmp_path / "model.onnx"
        with pytest.raises(ImportError, match=r"pip install 'nemo_toolkit\[onnx\]'"):
            module.export(str(path))
        assert module.training and module.linear.weight.requires_grad
        assert not path.exists()

    @pytest.mark.unit
    def test_lightning_torchscript_entry_point(self):
        with pytest.raises(NotImplementedError, match=r"TorchScript.*PyTorch 2\.16"):
            ModelPT.to_torchscript(None)

    @pytest.mark.unit
    def test_module_functions_rejected_before_export(self, tmp_path):
        module = SimpleLinearExportable()
        path = tmp_path / "model.onnx"
        with pytest.raises(ValueError, match="export_modules_as_functions"):
            module.export(str(path), input_example=(torch.zeros(2, 10),), export_modules_as_functions=True)
        assert module.training
        assert module.linear.weight.requires_grad
        assert not path.exists()

    @pytest.mark.unit
    @pytest.mark.parametrize("extension", [".ts", ".pt"])
    def test_unsupported_export_preserves_training_state(self, tmp_path, extension):
        module = SimpleLinearExportable()
        assert module.supported_export_formats == [ExportFormat.ONNX]
        path = tmp_path / f"model{extension}"
        with pytest.raises(ValueError, match=r"\.onnx"):
            module.export(str(path), input_example=(torch.zeros(2, 10),))
        assert module.training
        assert module.linear.weight.requires_grad
        assert not path.exists()

    @pytest.mark.unit
    def test_dummy_module_with_io_types(self):
        """Test module with input/output types"""
        module = DummyModuleWithIOTypes()
        x = torch.rand(2, 10)
        result = module(x)
        assert result.shape == x.shape
        assert torch.allclose(result, x)

    @pytest.mark.unit
    def test_chain_with_types(self):
        """Test applying 2 modules consecutively with input/output types"""
        dummy_module = DummyModuleWithIOTypes()
        module = SimpleLinearWithTypes()
        x = torch.zeros(2, 10)
        result = module(x=dummy_module(x))
        assert result.shape == (2, 20)
        assert torch.allclose(result, torch.zeros_like(result))
