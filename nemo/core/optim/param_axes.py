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

"""Declared axes of a parameter: the role of each axis and the blocks it is made of.

A module states what the shape of a parameter does not show,
for example that a ``(3 * d, d)`` matrix holds three stacked ``(d, d)`` projections,
or that an axis indexes a vocabulary.
An optimizer reads the declaration from the parameter group option ``param_axes``,
see :class:`nemo.core.optim.muon.Muon`.
"""

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn

__all__ = ['set_param_axes', 'apply_param_axes', 'check_param_axes', 'AXIS_ROLES']

AXIS_ROLES = ('output', 'input', 'vocab', 'kernel')

ParamAxes = Tuple[Tuple[str, Optional[Tuple[int, ...]]], ...]

PARAM_AXES_ATTR = '_param_axes'

# roles of the `weight` axes of the standard layers
DEFAULT_WEIGHT_ROLES = (
    (nn.Linear, ('output', 'input')),
    (nn.Embedding, ('vocab', 'output')),
    (nn.Conv1d, ('output', 'input', 'kernel')),
    (nn.Conv2d, ('output', 'input', 'kernel', 'kernel')),
    (nn.Conv3d, ('output', 'input', 'kernel', 'kernel', 'kernel')),
)


def set_param_axes(module: nn.Module, param_name: str, axes: Sequence[Sequence[Any]]) -> None:
    """Declare the axes of a parameter that ``module`` owns.

    Example, a ``(3 * d, d)`` weight that stacks the query, key and value projections::

        set_param_axes(self, 'weight', [('output', (d, d, d)), ('input', None)])

    Args:
        module: the module that holds the parameter as a direct attribute
        param_name: the parameter's name in ``module``
        axes: one ``(role, parts)`` pair per axis, see :func:`check_param_axes`
    """
    params = dict(module.named_parameters(recurse=False))
    if param_name not in params:
        raise ValueError(f"{type(module).__name__} has no parameter {param_name!r}, it has {sorted(params)}")
    declared = dict(vars(module).get(PARAM_AXES_ATTR, {}))
    declared[param_name] = check_param_axes(params[param_name].shape, axes)
    setattr(module, PARAM_AXES_ATTR, declared)


def apply_param_axes(
    module: nn.Module, param_groups: Union[Sequence[Dict[str, Any]], Iterable[torch.Tensor]]
) -> List[Dict[str, Any]]:
    """Split optimizer parameter groups so that each declared parameter carries its axes as the option ``param_axes``.

    A parameter's axes come from :func:`set_param_axes` on a module that owns it,
    and a group that already sets ``param_axes`` is kept as it is.
    Without a declaration, only these weights have axes:
    ``torch.nn.Linear`` ``(output, input)``, ``torch.nn.Embedding`` ``(vocab, output)``
    and ``torch.nn.Conv1d``, ``Conv2d`` and ``Conv3d`` with ``groups=1`` ``(output, input, kernel...)``.
    So declare an output projection yourself: as a ``Linear`` it counts as a hidden matrix.
    A parameter whose owners disagree on the default (a tied embedding and output projection) has none.
    The split changes the optimizer's parameter groups, for every optimizer:
    a saved optimizer state fails to load after a changed declaration,
    or loads onto other parameters when the group counts and sizes still match.

    Args:
        module: the module whose parameters the groups hold
        param_groups: parameter groups as the optimizer takes them,
            dicts with ``params`` (parameters or a single parameter) or plain parameters

    Returns:
        the split parameter groups; parameters without axes keep their group's options
    """
    param_groups = list(param_groups)
    if param_groups and not isinstance(param_groups[0], dict):
        param_groups = [{'params': param_groups}]

    declared: Dict[int, List[Tuple[str, ParamAxes]]] = {}
    defaults: Dict[int, List[ParamAxes]] = {}
    for module_name, owner in module.named_modules(remove_duplicate=False):
        owner_params = dict(owner.named_parameters(recurse=False, remove_duplicate=False))
        owner_axes = vars(owner).get(PARAM_AXES_ATTR, {})
        for param_name, axes in owner_axes.items():
            full_name = f"{module_name}.{param_name}" if module_name else param_name
            if param_name not in owner_params:
                raise ValueError(f"Axes are declared for {full_name!r}, which is not a parameter of its module")
            param = owner_params[param_name]
            try:
                axes = check_param_axes(param.shape, axes)
            except ValueError as e:
                raise ValueError(f"Parameter {full_name!r}: {e}") from e
            declared.setdefault(id(param), []).append((full_name, axes))
        if 'weight' in owner_params and 'weight' not in owner_axes:
            weight = owner_params['weight']
            # the groups of a grouped convolution are separate matrices, which no default states
            grouped = isinstance(owner, (nn.Conv1d, nn.Conv2d, nn.Conv3d)) and owner.groups != 1
            for layer_type, roles in DEFAULT_WEIGHT_ROLES:
                if isinstance(owner, layer_type) and weight.ndim == len(roles) and not grouped:
                    defaults.setdefault(id(weight), []).append(tuple((role, None) for role in roles))

    def axes_of(param: torch.Tensor) -> Optional[ParamAxes]:
        if id(param) in declared:
            names, candidates = zip(*declared[id(param)])
            if len(set(candidates)) > 1:
                raise ValueError(f"The shared parameter {names} is declared with different axes: {candidates}")
            return candidates[0]
        candidates = set(defaults.get(id(param), ()))
        return candidates.pop() if len(candidates) == 1 else None

    result: List[Dict[str, Any]] = []
    for group in param_groups:
        if group.get('param_axes') is not None:
            result.append(group)
            continue
        group_params = group['params']
        if isinstance(group_params, torch.Tensor):
            group_params = [group_params]
        buckets: Dict[Optional[ParamAxes], List[torch.Tensor]] = {}
        for param in group_params:
            buckets.setdefault(axes_of(param), []).append(param)
        for axes, params in buckets.items():
            new_group = {key: value for key, value in group.items() if key != 'params'}
            if axes is not None:
                new_group['param_axes'] = axes
            new_group['params'] = params
            result.append(new_group)
    return result


def check_param_axes(shape: Sequence[int], axes: Sequence[Sequence[Any]]) -> ParamAxes:
    """Validate declared axes against a parameter shape.

    Args:
        shape: the parameter's shape
        axes: one ``(role, parts)`` pair per axis.
            ``role``: ``'output'`` or ``'input'`` for the two sides of a layer,
            ``'vocab'`` for an axis that indexes a vocabulary (embeddings, output projections),
            ``'kernel'`` for a spatial axis of a convolution filter.
            ``parts``: ``None``, or the sizes of the consecutive blocks the axis is made of.

    Returns:
        the axes as nested tuples
    """
    if isinstance(axes, str) or not isinstance(axes, Sequence):
        raise ValueError(f"Expected one (role, parts) pair per axis, got {axes!r}")
    if len(axes) != len(shape):
        raise ValueError(f"{len(axes)} axes are declared for a parameter of shape {tuple(shape)}: {axes!r}")
    result = []
    for size, axis in zip(shape, axes):
        if isinstance(axis, str) or not isinstance(axis, Sequence) or len(axis) != 2:
            raise ValueError(f"Expected a (role, parts) pair, got {axis!r}")
        role, parts = axis
        if role not in AXIS_ROLES:
            raise ValueError(f"Unknown axis role {role!r}, expected one of {AXIS_ROLES}")
        if parts is not None:
            if isinstance(parts, str) or not isinstance(parts, Sequence):
                raise ValueError(f"Expected a sequence of part sizes or None, got {parts!r}")
            if not all(isinstance(part, int) and not isinstance(part, bool) and part > 0 for part in parts):
                raise ValueError(f"Part sizes must be positive integers, got {parts!r}")
            if sum(parts) != size:
                raise ValueError(f"The parts {tuple(parts)} do not sum to the axis size {size}")
            parts = tuple(parts)
        result.append((role, parts))
    return tuple(result)
