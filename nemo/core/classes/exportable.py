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
from importlib import import_module
from typing import Dict, List, Optional, Union

import torch

from nemo.core.classes import is_typecheck_enabled, typecheck
from nemo.core.neural_types import NeuralType
from nemo.core.utils.neural_type_utils import get_dynamic_axes, get_io_names
from nemo.utils import logging
from nemo.utils.export_utils import (
    ExportFormat,
    augment_filename,
    get_export_format,
    parse_input_example,
    replace_for_export,
    verify_runtime,
    wrap_forward_method,
)

__all__ = ['ExportFormat', 'Exportable']


class Exportable(ABC):
    """
    This interface should be implemented by classes derived from nemo.core.NeuralModule or nemo.core.ModelPT.
    It gives these entities the ability to be exported for deployment to ONNX.

    Usage:
        # exporting pre-trained model to ONNX file for deployment.
        model.eval()
        model.to('cuda')  # or to('cpu') if you don't have GPU

        model.export('mymodel.onnx', [options])  # all arguments apart from `output` are optional.
    """

    @property
    def input_module(self):
        return self

    @property
    def output_module(self):
        return self

    def export(
        self,
        output: str,
        input_example=None,
        verbose=False,
        do_constant_folding=True,
        onnx_opset_version=None,
        check_trace: Union[bool, List[torch.Tensor]] = False,
        dynamic_axes=None,
        check_tolerance=0.01,
        export_modules_as_functions=False,
        keep_initializers_as_inputs=None,
        use_dynamo=False,
    ):
        """
        Export the model to ONNX with the PyTorch Dynamo exporter.

        Args:
            output (str): Output file name ending in .onnx.
            input_example (list or dict): Example input to the model's forward function. This is used to
                trace the model and export it to ONNX. If the model takes multiple inputs, then
                input_example should be a list of input examples. If the model takes named inputs, then
                input_example should be a dictionary of input examples.
            verbose (bool): If True, will print out a detailed description of the model's export steps, along with
                the internal trace logs of the export process.
            do_constant_folding (bool): If True, will execute constant folding optimization on the model's graph
                before exporting. This is ONNX specific.
            onnx_opset_version (int): The ONNX opset version to export the model to. If None, use
                opset 18. Export raises RuntimeError if Dynamo produces a different opset.
            check_trace (bool): If True, will verify that the model's output matches the output of the traced
                model, upto some tolerance.
            dynamic_axes (dict): A dictionary mapping input and output names to their dynamic axes. This is
                used to specify the dynamic axes of the model's inputs and outputs. If the model takes multiple inputs,
                then dynamic_axes should be a list of dictionaries. If the model takes named inputs, then dynamic_axes
                should be a dictionary of dictionaries. If None, will use the dynamic axes of the input_example
                derived from the NeuralType of the input and output of the model.
            check_tolerance (float): The tolerance to use when checking the model's output against the traced
                model's output. This is only used if check_trace is True. Note the high tolerance is used because
                the traced model is not guaranteed to be 100% accurate.
            export_modules_as_functions (bool): Must be False. Dynamo exports submodules inline.
            keep_initializers_as_inputs (bool): If True, will keep the model's initializers as inputs in the ONNX
                graph. This is ONNX specific.
            use_dynamo (bool): Interpret dynamic_axes as torch.export dynamic_shapes when True.
                Both modes use the Dynamo exporter.

        Returns:
            A tuple of two outputs.
            Item 0 in the output is a list of outputs, the outputs of each subnet exported.
            Item 1 in the output is a list of string descriptions. The description of each subnet exported can be
            used for logging purposes.
        """
        get_export_format(output)
        if export_modules_as_functions:
            raise ValueError("Dynamo ONNX export requires export_modules_as_functions=False. Submodules are inlined.")
        try:
            import_module("onnx")
            import_module("onnxscript")
        except ImportError as exc:
            raise ImportError(
                "ONNX export requires onnx and onnxscript. Install them with pip install 'nemo_toolkit[onnx]'."
            ) from exc

        all_out = []
        all_descr = []
        for subnet_name in self.list_export_subnets():
            model = self.get_export_subnet(subnet_name)
            out_name = augment_filename(output, subnet_name)
            out, descr, out_example = model._export(
                out_name,
                input_example=input_example,
                verbose=verbose,
                do_constant_folding=do_constant_folding,
                onnx_opset_version=onnx_opset_version,
                check_trace=check_trace,
                dynamic_axes=dynamic_axes,
                check_tolerance=check_tolerance,
                export_modules_as_functions=export_modules_as_functions,
                keep_initializers_as_inputs=keep_initializers_as_inputs,
                use_dynamo=use_dynamo,
            )
            # Propagate input example (default scenario, may need to be overriden)
            if input_example is not None:
                input_example = out_example
            all_out.append(out)
            all_descr.append(descr)
            logging.info("Successfully exported {} to {}".format(model.__class__.__name__, out_name))
        return (all_out, all_descr)

    def _export(
        self,
        output: str,
        input_example=None,
        verbose=False,
        do_constant_folding=True,
        onnx_opset_version=None,
        check_trace: Union[bool, List[torch.Tensor]] = False,
        dynamic_axes=None,
        check_tolerance=0.01,
        export_modules_as_functions=False,
        keep_initializers_as_inputs=None,
        use_dynamo=False,
    ):
        my_args = locals().copy()
        my_args.pop('self')

        format = get_export_format(output)
        typechecks_enabled = is_typecheck_enabled()
        original_typecheck_call = typecheck.__call__
        forward_method = None
        self.eval()

        exportables = []
        for m in self.modules():
            if isinstance(m, Exportable):
                exportables.append(m)

        qual_name = self.__module__ + '.' + self.__class__.__qualname__
        output_descr = f"{qual_name} exported to {format}"

        if onnx_opset_version is None:
            onnx_opset_version = 18

        try:
            # Disable typechecks
            typecheck.set_typecheck_enabled(enabled=False)

            # Allow user to completely override forward method to export
            forward_method, old_forward_method = wrap_forward_method(self)

            # Capture the model at its own precision even inside a CUDA autocast context.
            with torch.inference_mode(), torch.autocast("cuda", enabled=False):

                if input_example is None:
                    input_example = self.input_module.input_example()

                # Remove i/o examples from args we propagate to enclosed Exportables
                my_args.pop('output')
                my_args.pop('input_example')

                # Prepare nested modules before the top-level export.
                for ex in exportables:
                    ex._prepare_for_export(**my_args, noreplace=True)
                self._prepare_for_export(output=output, input_example=input_example, **my_args)

                input_list, input_dict = parse_input_example(input_example)
                input_names = self.input_names
                output_names = self.output_names
                output_example = self.forward(*input_list, **input_dict)
                if not isinstance(output_example, tuple):
                    output_example = (output_example,)

                if check_trace:
                    if isinstance(check_trace, bool):
                        check_trace_input = [input_example]
                    else:
                        check_trace_input = check_trace

                if dynamic_axes is None:
                    dynamic_axes = self.dynamic_shapes_for_export(use_dynamo)
                typecheck.enable_wrapping(enabled=False)
                program = torch.onnx.export(
                    self,
                    tuple(input_list),
                    kwargs=input_dict,
                    input_names=input_names,
                    output_names=output_names,
                    verbose=verbose,
                    do_constant_folding=do_constant_folding,
                    dynamic_axes=None if use_dynamo else dynamic_axes,
                    dynamic_shapes=dynamic_axes if use_dynamo else None,
                    opset_version=onnx_opset_version,
                    dynamo=True,
                )
                self._prepare_onnx_graph(program.model.graph)
                actual_opset = program.model.opset_imports.get("")
                if actual_opset != onnx_opset_version:
                    raise RuntimeError(
                        f"Cannot save {output!r}: requested ONNX opset {onnx_opset_version}, "
                        f"but Dynamo produced opset {actual_opset}. "
                        "Check the exporter warnings and choose an opset supported by the model and runtime."
                    )
                program.save(
                    output,
                    keep_initializers_as_inputs=bool(keep_initializers_as_inputs),
                    external_data=False,
                )

                if check_trace:
                    verify_runtime(self, output, check_trace_input, input_names, check_tolerance=check_tolerance)
        finally:
            typecheck.__call__ = original_typecheck_call
            typecheck.set_typecheck_enabled(enabled=typechecks_enabled)
            if forward_method:
                type(self).forward = old_forward_method
            self._export_teardown()
        return (output, output_descr, output_example)

    @property
    def disabled_deployment_input_names(self) -> List[str]:
        """Implement this method to return a set of input names disabled for export"""
        return []

    @property
    def disabled_deployment_output_names(self) -> List[str]:
        """Implement this method to return a set of output names disabled for export"""
        return []

    @property
    def supported_export_formats(self) -> List[ExportFormat]:
        """Implement this method to return a set of export formats supported. Default is all types."""
        return [ExportFormat.ONNX]

    def _prepare_for_export(self, **kwargs):
        """
        Override this method to prepare module for export. This is in-place operation.
        Base version does common necessary module replacements (Apex etc)
        """
        if not 'noreplace' in kwargs:
            replace_for_export(self)

    def _prepare_onnx_graph(self, graph):
        """Override to refine ONNX graph metadata before serialization and verification."""
        pass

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
