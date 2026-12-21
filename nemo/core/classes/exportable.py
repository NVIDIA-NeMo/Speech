# SPDX-FileCopyrightText: Copyright (c) 2020, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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
from abc import ABC
from typing import Dict, List, NoReturn, Optional

from nemo.core.neural_types import NeuralType
from nemo.core.utils.neural_type_utils import get_dynamic_axes, get_io_names

__all__ = ['Exportable']


class Exportable(ABC):
    """Retain the legacy export entry point and model input/output metadata."""

    def export(self, *args, **kwargs) -> NoReturn:
        """Reject legacy export calls before preparing inputs or changing model state."""
        raise NotImplementedError(
            "TorchScript is deprecated as of PyTorch 2.16. "
            "ONNX export is no longer supported in NeMo Speech. "
            "To save a NeMo model checkpoint, use model.save_to('model.nemo')."
        )

    @property
    def input_module(self):
        return self

    @property
    def output_module(self):
        return self

    @property
    def disabled_deployment_input_names(self) -> List[str]:
        """Implement this method to return a set of input names disabled for export"""
        return []

    @property
    def disabled_deployment_output_names(self) -> List[str]:
        """Implement this method to return a set of output names disabled for export"""
        return []

    @property
    def supported_export_formats(self) -> List[str]:
        """NeMo Speech no longer provides model export formats."""
        return []

    def _prepare_for_export(self, **kwargs):
        """Hook for modules that prepare inputs for native PyTorch graph capture."""

    def _export_teardown(self):
        """
        Override this method for any teardown code after export.
        """
        pass

    @property
    def input_names(self):
        return get_io_names(self.input_module.input_types_for_export, self.disabled_deployment_input_names)

    @property
    def output_names(self):
        return get_io_names(self.output_module.output_types_for_export, self.disabled_deployment_output_names)

    @property
    def input_types_for_export(self) -> Optional[Dict[str, NeuralType]]:
        return self.input_types

    @property
    def output_types_for_export(self):
        return self.output_types

    def dynamic_shapes_for_export(self, use_dynamo=False):
        return get_dynamic_axes(self.input_module.input_types_for_export, self.input_names, use_dynamo)

    def get_export_subnet(self, subnet=None):
        """
        Returns Exportable subnet model/module to export
        """
        if subnet is None or subnet == 'self':
            return self
        else:
            return getattr(self, subnet)

    def list_export_subnets(self):
        """
        Returns default set of subnet names exported for this model
        First goes the one receiving input (input_example)
        """
        return ['self']

    def get_export_config(self):
        """
        Returns export_config dictionary
        """
        return getattr(self, 'export_config', {})

    def set_export_config(self, args):
        """
        Sets/updates export_config dictionary
        """
        ex_config = self.get_export_config()
        ex_config.update(args)
        self.export_config = ex_config
