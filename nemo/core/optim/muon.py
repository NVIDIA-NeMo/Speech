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

"""Muon optimizer (MomentUm Orthogonalized by Newton-Schulz) with an AdamW fallback.

Muon (Keller Jordan et al., 2024, https://kellerjordan.github.io/posts/muon/) updates a weight matrix
with an approximately semi-orthogonal matrix derived from the momentum-averaged gradient,
computed with a quintic Newton-Schulz iteration in bfloat16.
Parameters that are not matrices (biases, normalization scales, convolution filters)
and matrices with a dimension of at least ``adam_dim_threshold`` (large embeddings and output projections)
are updated with AdamW at a fixed fraction of the learning rate,
as the public reference trainings (modded-nanogpt, nanochat) do with their embeddings and heads.
An embedding below the threshold is a matrix like any other and takes the Muon update
unless its parameter group sets ``use_muon=False``, see :class:`Muon`.
One optimizer instance handles both kinds,
so one learning-rate schedule drives both with a fixed ratio.
"""

import itertools
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.optim.optimizer import Optimizer

from nemo.core.optim.param_axes import ParamAxes, check_param_axes

__all__ = ['Muon', 'update_scale', 'zeropower_via_newtonschulz5']

SCALE_MODES = ('fan_in', 'fan_out', 'rms', 'none')
# Moonlight (Liu et al., 2025, https://arxiv.org/abs/2502.16982): 0.2 * sqrt(max(rows, columns)) gives the
# orthogonalized update the root mean square 0.2 of a typical AdamW update.
RMS_MATCH = 0.2
# at most this many matrix elements per rank and batch of the multi-tensor Newton-Schulz iteration
# (a larger matrix alone)
BATCH_ELEMENTS = 48 * 2**20


class Muon(Optimizer):
    """Muon for weight matrices with an AdamW fallback for the other parameters, see the module docstring.

    Which parameters take the Muon update is decided per parameter:
    with the default ``use_muon=None`` a parameter takes it
    when it is a matrix whose larger dimension is below ``adam_dim_threshold``,
    so biases, normalization scales, convolution filters and wide embeddings or output projections fall back to AdamW.
    The shape alone does not tell an embedding from a hidden matrix:
    a small-vocabulary embedding (``1026 x 512``) is below the default threshold and takes the Muon update,
    so put embeddings and tied output projections that are to stay on AdamW
    into a parameter group with ``use_muon=False`` (and usually ``weight_decay=0.0``)::

        Muon([{'params': hidden}, {'params': [embedding.weight], 'use_muon': False, 'weight_decay': 0.0}], lr=0.02)

    A parameter group can force the choice either way with ``use_muon=True`` or ``use_muon=False``;
    a forced parameter with more than two dimensions (a convolution filter)
    is orthogonalized as the matrix ``(out_channels, -1)``.

    The orthogonalized update of a ``(rows, columns)`` matrix is multiplied by a shape-dependent factor.
    ``scale_mode='fan_in'`` (the default) uses ``sqrt(max(1, rows / columns))``,
    which for the ``(out, in)`` layout of ``torch.nn.Linear``
    gives every update the root mean square ``1 / sqrt(fan_in)`` (the modded-nanogpt convention).
    ``'fan_out'`` uses ``sqrt(max(1, columns / rows))``, the root mean square ``1 / sqrt(fan_out)``,
    which is the same rule applied to the transposed ``(in, out)`` layout of other frameworks.
    ``'rms'`` uses ``0.2 * sqrt(max(rows, columns))``, the root mean square ``0.2`` of an AdamW update
    (the Moonlight convention), so a learning rate tuned for AdamW can be reused for the Muon matrices.
    The AdamW fallback parameters still use ``lr * adam_lr_ratio``;
    set ``adam_lr_ratio=1.0`` to give them the AdamW learning rate unchanged::

        Muon(model.parameters(), lr=1e-4, weight_decay=0.05, scale_mode='rms', adam_lr_ratio=1.0)
    ``'none'`` applies no factor.
    The same matrix in the two layouts receives the same update, transposed, when the two modes are paired,
    up to the bfloat16 rounding of the Newton-Schulz iteration.

    Weight decay is decoupled:
    it multiplies the parameter by ``1 - lr * weight_decay`` for Muon parameters
    and by ``1 - lr * adam_lr_ratio * weight_decay`` for AdamW parameters,
    so the relative decay per step is the same fraction of the respective learning rate;
    set ``weight_decay: 0.0`` on a parameter group to exclude it.

    ``split_blocks`` and ``select_by_role`` read the parameter group option ``param_axes``,
    the axes a module declares for its parameters, see :func:`nemo.core.optim.param_axes.apply_param_axes`.

    ``foreach=True`` (the default) runs batched Newton-Schulz iterations over the matrices of one shape
    and the remaining arithmetic as ``torch._foreach`` operations:
    faster, with bounded transient memory for the batched matrices.
    ``foreach=False`` updates one parameter after the other.
    Both keep the same state and compute the same update up to bfloat16 rounding.

    For a step captured in a CUDA graph or compiled with ``torch.compile``,
    pass ``lr`` as a one-element float32 or float64 tensor on the parameters' device
    (a scheduler updates it in place) and set ``capturable=True``,
    which keeps the AdamW step counts on the device.
    A loaded state dict keeps this instance's execution options.

    Muon supports sharded ``DTensor`` parameters (e.g. FSDP2) with ``Shard`` and ``Replicate`` placements,
    including uneven shards; their update equals the update of the unsharded parameter.
    By default each rank orthogonalizes every matrix. With ``foreach=True`` and
    ``distribute_orthogonalization=True``, ranks can share the work on batches of evenly row-sharded
    matrices with the same shape. Other layouts keep the default update.
    A state saved with other placements on the same device mesh loads and continues as if never resharded.

    Args:
        params: iterable of parameters or of parameter-group dicts
        lr: learning rate of the Muon update, a float or a one-element tensor on the parameters' device
        momentum: momentum factor of the gradient buffer
        nesterov: apply the momentum buffer in Nesterov form
        ns_steps: number of Newton-Schulz iterations
        weight_decay: decoupled weight decay
        scale_mode: ``'fan_in'``, ``'fan_out'``, ``'rms'`` or ``'none'``, see above
        adam_betas: coefficients of the AdamW moving averages
        adam_eps: term added to the AdamW denominator
        adam_lr_ratio: the AdamW learning rate is ``lr * adam_lr_ratio``
        adam_dim_threshold: matrices with a dimension of at least this size fall back to AdamW
        use_muon: force (``True``) or exclude (``False``) the Muon update;
            ``None`` selects by shape, or by role with ``select_by_role``
        foreach: the multi-tensor step (``True``) or the per-parameter loop (``False``), see above
        capturable: keep the AdamW step count on the device, for a step captured in a CUDA graph, see above
        distribute_orthogonalization: divide whole-matrix work across shard ranks in the multi-tensor path
        split_blocks: orthogonalize and scale each declared block on its own,
            so a matrix that stacks several projections gets the update of the separate matrices;
            an error when no Muon parameter declares blocks, and for a sharded ``DTensor`` parameter with blocks
        select_by_role: in place of the shape rule and ``adam_dim_threshold``,
            a parameter takes the Muon update when it has an output and an input axis, whatever its size,
            convolution filters included;
            a parameter with two or more dimensions then needs declared axes or an explicit ``use_muon``
    """

    def __init__(
        self,
        params: Union[Iterable[torch.Tensor], Iterable[Dict[str, Any]]],
        lr: Union[float, torch.Tensor] = 2e-2,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        scale_mode: str = 'fan_in',
        adam_betas: Tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
        adam_lr_ratio: float = 0.025,
        adam_dim_threshold: int = 8192,
        use_muon: Optional[bool] = None,
        foreach: bool = True,
        capturable: bool = False,
        distribute_orthogonalization: bool = False,
        split_blocks: bool = False,
        select_by_role: bool = False,
    ) -> None:
        _validate_lr(lr)
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        if ns_steps < 1:
            raise ValueError(f"Invalid number of Newton-Schulz steps: {ns_steps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight decay: {weight_decay}")
        if not (0.0 <= adam_betas[0] < 1.0 and 0.0 <= adam_betas[1] < 1.0):
            raise ValueError(f"Invalid AdamW betas: {adam_betas}")
        if adam_eps < 0.0:
            raise ValueError(f"Invalid AdamW epsilon: {adam_eps}")
        if adam_lr_ratio < 0.0:
            raise ValueError(f"Invalid AdamW learning rate ratio: {adam_lr_ratio}")
        if adam_dim_threshold < 1:
            raise ValueError(f"Invalid AdamW dimension threshold: {adam_dim_threshold}")
        if scale_mode not in SCALE_MODES:
            raise ValueError(f"Unknown scale_mode {scale_mode!r}, expected one of {SCALE_MODES}")
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            scale_mode=scale_mode,
            adam_betas=tuple(adam_betas),
            adam_eps=adam_eps,
            adam_lr_ratio=adam_lr_ratio,
            adam_dim_threshold=adam_dim_threshold,
            use_muon=use_muon,
            foreach=foreach,
            capturable=capturable,
            distribute_orthogonalization=distribute_orthogonalization,
            split_blocks=split_blocks,
            select_by_role=select_by_role,
            param_axes=None,
        )
        super().__init__(params, defaults)
        for group in self.param_groups:
            _validate_lr(group['lr'])
            if group['scale_mode'] not in SCALE_MODES:
                raise ValueError(f"Unknown scale_mode {group['scale_mode']!r}, expected one of {SCALE_MODES}")
            if group['use_muon']:
                for param in group['params']:
                    if param.ndim < 2:
                        raise ValueError(
                            f"use_muon=True needs at least two dimensions, got shape {tuple(param.shape)}"
                        )
        self._check_split_blocks(self.param_groups)

    def add_param_group(self, param_group: Dict[str, Any]) -> None:
        """Adds a parameter group, as in ``torch.optim``, and checks its ``param_axes`` against its parameters.

        Args:
            param_group: the parameters and the group's options
        """
        super().add_param_group(param_group)
        try:
            self._check_param_axes(self.param_groups[-1])
        except ValueError:
            self.param_groups.pop()
            raise

    def _check_param_axes(self, group: Dict[str, Any]) -> None:
        if group['select_by_role'] and group['use_muon'] is None and group['param_axes'] is None:
            undeclared = [tuple(param.shape) for param in group['params'] if param.ndim >= 2]
            if undeclared:
                raise ValueError(
                    f"select_by_role=True, but parameters of these shapes have no declared axes: {undeclared}; "
                    "pass the modules' axes to the optimizer (optim_param_axes: true in the model config, "
                    "or nemo.core.optim.param_axes.apply_param_axes), declare the missing ones "
                    "(nemo.core.optim.param_axes.set_param_axes), or set use_muon on their parameter group"
                )
        for param in group['params']:
            if group['param_axes'] is not None:
                group['param_axes'] = check_param_axes(param.shape, group['param_axes'])
            if (
                group['split_blocks']
                and isinstance(param, DTensor)
                and len(_block_indices(group['param_axes'])) > 1
                and self._selects_muon(param, group)
            ):
                # the blocks of a sharded parameter would have to be cut out of the gathered matrix
                raise ValueError(
                    "split_blocks=True does not support sharded DTensor parameters (e.g. FSDP2), "
                    f"got one of shape {tuple(param.shape)} with param_axes={group['param_axes']!r}"
                )
            if group['select_by_role'] and group['use_muon'] is None and self._selects_muon(param, group):
                roles = [role for role, _ in group['param_axes']]
                if roles[0] != 'output' or 'output' in roles[1:]:
                    # the matrix of a parameter is (size(0), -1)
                    raise ValueError(
                        "select_by_role=True needs the output axis first, "
                        f"got param_axes={group['param_axes']!r}; set use_muon on its parameter group"
                    )

    def _check_split_blocks(self, groups: Sequence[Dict[str, Any]]) -> None:
        split_groups = [group for group in groups if group['split_blocks']]
        if split_groups and not any(
            any(parts is not None and len(parts) > 1 for _, parts in group['param_axes'])
            for group in split_groups
            if group['param_axes'] is not None and any(self._selects_muon(param, group) for param in group['params'])
        ):
            raise ValueError(
                "split_blocks=True, but no Muon parameter declares blocks in param_axes: "
                "declare them (nemo.core.optim.param_axes.set_param_axes) and pass them to the optimizer "
                "(optim_param_axes: true in the model config, or nemo.core.optim.param_axes.apply_param_axes)"
            )

    def __setstate__(self, state: Dict[str, Any]) -> None:
        super().__setstate__(state)
        # Older pickles also need defaults for parameter groups added after restoring.
        for group in [self.defaults, *self.param_groups]:
            group.setdefault('foreach', True)
            group.setdefault('capturable', False)
            group.setdefault('distribute_orthogonalization', False)
            group.setdefault('split_blocks', False)
            group.setdefault('select_by_role', False)
            group.setdefault('param_axes', None)
        self._convert_step_counts()

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Load optimizer state while preserving this instance's execution options and ``param_axes``.

        The other group options, the learning rate included, come from the state dict, as in ``torch.optim``.
        The execution options (``foreach``, ``capturable``, ``distribute_orthogonalization``)
        describe how this instance executes and ``param_axes`` describes the model,
        not the saved training, so they stay,
        and so do ``split_blocks`` and ``select_by_role`` when the state was saved before they existed.
        A state whose options do not fit the axes of this instance is an error.

        Args:
            state_dict: an optimizer state as :meth:`state_dict` returns it
        """
        execution_keys = ('foreach', 'capturable', 'distribute_orthogonalization')
        saved_groups = state_dict['param_groups']
        kept = [
            {
                key: group[key]
                for key in (*execution_keys, 'param_axes', 'split_blocks', 'select_by_role')
                if key not in ('split_blocks', 'select_by_role') or key not in saved_group
            }
            for group, saved_group in zip(self.param_groups, saved_groups)
        ]
        if len(saved_groups) == len(self.param_groups):
            loaded = [
                {**saved_group, **options, 'params': group['params']}
                for group, saved_group, options in zip(self.param_groups, saved_groups, kept)
            ]
            for group in loaded:
                self._check_param_axes(group)
            self._check_split_blocks(loaded)
        super().load_state_dict(state_dict)
        for group, options in zip(self.param_groups, kept):
            group.update(options)
        self._convert_step_counts()

    def _convert_step_counts(self) -> None:
        # the AdamW step count follows the group's `capturable`: a float32 tensor on the device, or an int
        for group in self.param_groups:
            for param in group['params']:
                param_state = self.state.get(param)
                if param_state is None or 'step' not in param_state:
                    continue
                if group['capturable']:
                    param_state['step'] = torch.as_tensor(
                        param_state['step'], device=param.device, dtype=torch.float32
                    )
                elif isinstance(param_state['step'], torch.Tensor):
                    param_state['step'] = int(param_state['step'])

    @staticmethod
    def selects_muon(
        param: torch.Tensor,
        *,
        use_muon: Optional[bool],
        adam_dim_threshold: int,
        select_by_role: bool = False,
        param_axes: Optional[ParamAxes] = None,
    ) -> bool:
        """Whether ``param`` takes the Muon update under the given group options.

        Args:
            param: the parameter
            use_muon: the group's ``use_muon`` option, see the class docstring
            adam_dim_threshold: the group's ``adam_dim_threshold`` option
            select_by_role: the group's ``select_by_role`` option
            param_axes: the group's ``param_axes`` option

        Returns:
            True for the Muon update, False for the AdamW fallback
        """
        if use_muon is not None:
            return bool(use_muon)
        if not select_by_role:
            return param.ndim == 2 and max(param.shape) < adam_dim_threshold
        if param.ndim < 2:
            return False
        if param_axes is None:
            raise ValueError(
                f"select_by_role=True, but a parameter of shape {tuple(param.shape)} has no declared axes: "
                "pass the modules' axes to the optimizer (optim_param_axes: true in the model config, "
                "or nemo.core.optim.param_axes.apply_param_axes), declare them "
                "(nemo.core.optim.param_axes.set_param_axes), or set use_muon on its parameter group"
            )
        roles = [role for role, _ in param_axes]
        return 'output' in roles and 'input' in roles

    def _selects_muon(self, param: torch.Tensor, group: Dict[str, Any]) -> bool:
        return self.selects_muon(
            param,
            use_muon=group['use_muon'],
            adam_dim_threshold=group['adam_dim_threshold'],
            select_by_role=group['select_by_role'],
            param_axes=group['param_axes'],
        )

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        """Performs a single optimization step.

        Args:
            closure: re-evaluates the model and returns the loss

        Returns:
            the loss returned by ``closure``, or None
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # checks of the eager step only: the capture query has no Dynamo trace
        capturing = (
            not torch.compiler.is_compiling()
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        )
        for group in self.param_groups:
            muon_params: List[torch.Tensor] = []
            adamw_params: List[torch.Tensor] = []
            for param in group['params']:
                if param.grad is None:
                    continue
                if self._selects_muon(param, group):
                    muon_params.append(param)
                else:
                    adamw_params.append(param)
            lr = group['lr']
            if isinstance(lr, torch.Tensor):
                lr = lr.reshape(())
            if capturing:
                # a captured step bakes Python numbers in: the step count and the learning rate must live on the device
                if not group['capturable']:
                    raise RuntimeError(
                        "A CUDA graph capture of Muon.step needs capturable=True in every parameter group"
                    )
                devices = {param.device for param in muon_params + adamw_params}
                if not isinstance(lr, torch.Tensor) or (devices and lr.device not in devices):
                    raise RuntimeError(
                        "A CUDA graph capture of Muon.step needs the learning rate as a tensor "
                        f"on the parameters' device, got {lr!r}"
                    )
            muon_options = dict(
                lr=lr,
                momentum=group['momentum'],
                nesterov=group['nesterov'],
                ns_steps=group['ns_steps'],
                weight_decay=group['weight_decay'],
                scale_mode=group['scale_mode'],
                blocks=_block_indices(group['param_axes']) if group['split_blocks'] else [()],
            )
            adamw_options = dict(
                lr=lr * group['adam_lr_ratio'],
                betas=group['adam_betas'],
                eps=group['adam_eps'],
                weight_decay=group['weight_decay'],
                capturable=group['capturable'],
            )
            if group['foreach']:
                if muon_params:
                    _muon_update_foreach(
                        muon_params,
                        [param.grad for param in muon_params],
                        [self.state[param] for param in muon_params],
                        distribute_orthogonalization=group['distribute_orthogonalization'],
                        **muon_options,
                    )
                if adamw_params:
                    _adamw_update_foreach(
                        adamw_params,
                        [param.grad for param in adamw_params],
                        [self.state[param] for param in adamw_params],
                        **adamw_options,
                    )
            else:
                for param in muon_params:
                    _muon_update(param, param.grad, self.state[param], **muon_options)
                for param in adamw_params:
                    _adamw_update(param, param.grad, self.state[param], **adamw_options)
        return loss


def zeropower_via_newtonschulz5(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate the orthogonal factor of a matrix or of a batch of matrices with a quintic Newton-Schulz iteration.

    For the singular value decomposition ``grad = U S V^T`` the result approximates ``U V^T``:
    the iteration pushes the singular values towards one, not exactly onto it,
    with the modded-nanogpt coefficients,
    which are tuned for a fast start of the iteration rather than for convergence to exactly orthogonal factors.
    The iteration runs in bfloat16, and transposing the input transposes the result up to bfloat16 rounding;
    the result has the dtype of the input.
    A batch of matrices is iterated as one, with batched matrix products.

    Args:
        grad: a matrix of shape (rows, columns) or a batch of matrices of shape (n, rows, columns), any float dtype
        steps: number of Newton-Schulz iterations

    Returns:
        the approximately semi-orthogonal matrix or matrices, same shape and dtype as ``grad``
    """
    if grad.ndim not in (2, 3):
        raise ValueError(f"Expected a matrix or a batch of matrices, got a tensor of shape {tuple(grad.shape)}")
    x = grad.bfloat16()
    x = _newton_schulz(x if x.ndim == 3 else x.unsqueeze(0), steps)
    return x.view(grad.shape).to(grad.dtype)


def update_scale(shape: Sequence[int], scale_mode: str) -> float:
    """Factor on the orthogonalized update of a ``(rows, columns)`` matrix.

    Args:
        shape: the two dimensions of the matrix
        scale_mode: ``'fan_in'``, ``'fan_out'``, ``'rms'`` or ``'none'``, see :class:`Muon`

    Returns:
        the factor
    """
    rows, columns = shape
    if scale_mode not in SCALE_MODES:
        raise ValueError(f"Unknown scale_mode {scale_mode!r}, expected one of {SCALE_MODES}")
    if rows == 0 or columns == 0:
        # the update of an empty matrix is empty
        return 1.0
    if scale_mode == 'fan_in':
        return max(1.0, rows / columns) ** 0.5
    if scale_mode == 'fan_out':
        return max(1.0, columns / rows) ** 0.5
    if scale_mode == 'rms':
        return RMS_MATCH * max(rows, columns) ** 0.5
    if scale_mode == 'none':
        return 1.0
    raise NotImplementedError(f"scale_mode {scale_mode!r} has no factor")


def _muon_update(
    param: torch.Tensor,
    grad: torch.Tensor,
    state: Dict[str, Any],
    *,
    lr: float,
    momentum: float,
    nesterov: bool,
    ns_steps: int,
    weight_decay: float,
    scale_mode: str,
    blocks: Sequence[Tuple[slice, ...]],
) -> None:
    if 'momentum_buffer' not in state:
        state['momentum_buffer'] = torch.zeros_like(param)
    _align_state(state, param, ('momentum_buffer',))
    buf = state['momentum_buffer']
    buf.mul_(momentum).add_(grad)
    update = grad.add(buf, alpha=momentum) if nesterov else buf
    sharded = isinstance(param, DTensor)
    if sharded:
        # the whole matrix in bfloat16, the iteration's precision; every rank keeps its own shard below
        update = _stacked_dtensor(_local(update, param).bfloat16().unsqueeze(0), param).full_tensor().squeeze(0)
    local = param.to_local() if sharded else param
    if weight_decay != 0:
        local.mul_(1 - lr * weight_decay)
    # a sharded parameter is one block, see Muon._check_param_axes
    for index in blocks:
        block, target = _block(update, index), _block(local, index)
        matrix = block if block.ndim == 2 else block.flatten(1)
        orthogonal = zeropower_via_newtonschulz5(matrix, steps=ns_steps).reshape_as(block)
        if sharded:
            orthogonal = _local_part(orthogonal, param).to(param.dtype)
        scale = update_scale(matrix.shape, scale_mode)
        if isinstance(lr, torch.Tensor):
            target.addcmul_(orthogonal, lr, value=-scale)
        else:
            target.add_(orthogonal, alpha=-lr * scale)


def _muon_update_foreach(
    params: List[torch.Tensor],
    grads: List[torch.Tensor],
    states: List[Dict[str, Any]],
    *,
    lr: float,
    momentum: float,
    nesterov: bool,
    ns_steps: int,
    weight_decay: float,
    scale_mode: str,
    distribute_orthogonalization: bool,
    blocks: Sequence[Tuple[slice, ...]],
) -> None:
    for param, state in zip(params, states):
        if 'momentum_buffer' not in state:
            state['momentum_buffer'] = torch.zeros_like(param)
        _align_state(state, param, ('momentum_buffer',))
    # the arithmetic runs on the local shards of sharded parameters; `layouts` keeps their global shapes
    layouts = params
    bufs = [_local(state['momentum_buffer'], param) for param, state in zip(params, states)]
    grads = [_local(grad, param) for grad, param in zip(grads, params)]
    params = [_local(param, param) for param in params]
    split = len(blocks) > 1
    if split:
        # on the whole tensors: under torch.compile an in-place operation on a block copies its whole parameter
        torch._foreach_mul_(bufs, momentum)
        torch._foreach_add_(bufs, grads)
        if weight_decay != 0:
            torch._foreach_mul_(params, 1 - lr * weight_decay)
    # With `split_blocks` the matrices are the declared blocks of the parameters, as views.
    layouts, bufs, grads, params = (
        [_block(tensor, index) for tensor in tensors for index in blocks] for tensors in (layouts, bufs, grads, params)
    )
    # batched Newton-Schulz iterations per matrix shape; torch.stack needs one device and dtype per batch,
    # and the shards of one batch of sharded parameters are gathered together, so they share one layout
    groups: Dict[Tuple[Any, ...], List[int]] = {}
    for index, layout in enumerate(layouts):
        rows, columns = layout.size(0), math.prod(layout.shape[1:])
        # shards are gathered in their parameter's own shape, so one batch of them needs one whole shape
        sharding = (layout.device_mesh, layout.placements, layout.shape) if isinstance(layout, DTensor) else None
        groups.setdefault((layout.device, layout.dtype, rows, columns, sharding), []).append(index)
    for (_, _, rows, columns, sharding), group in groups.items():

        def stacked(tensors: List[torch.Tensor]) -> torch.Tensor:
            # whole tensors of different shapes (e.g. (d, d) and (d, d, 1)) share a batch as (rows, columns)
            if sharding is not None:
                return torch.stack(tensors)
            return torch.stack([tensor.reshape(rows, columns) for tensor in tensors])

        layout = layouts[group[0]]
        scale = update_scale((rows, columns), scale_mode)
        ranks = _sharing_ranks(layout, distribute_orthogonalization)
        starts = [0, *itertools.accumulate(_batch_sizes(len(group), rows * columns, ranks))]
        for indices in [group[start:end] for start, end in zip(starts, starts[1:])]:
            batch_params = [params[index] for index in indices]
            batch_bufs = [bufs[index] for index in indices]
            batch_grads = [grads[index] for index in indices]
            if not split:
                # the momentum and the decay next to their use, so that a compiled step holds one batch at a time
                torch._foreach_mul_(batch_bufs, momentum)
                torch._foreach_add_(batch_bufs, batch_grads)
                if weight_decay != 0:
                    torch._foreach_mul_(batch_params, 1 - lr * weight_decay)
            update = stacked(batch_grads if nesterov else batch_bufs)
            if nesterov:
                update.add_(stacked(batch_bufs), alpha=momentum)
            if sharding is None:
                orthogonal = _newton_schulz(update.bfloat16(), ns_steps).to(layout.dtype)
            else:
                orthogonal = _orthogonalize_shards(update, layout, ns_steps, distribute_orthogonalization)
            del update
            if isinstance(lr, torch.Tensor):
                # `alpha` takes no tensor: scale the stack by the learning rate first
                orthogonal.mul_(lr * -scale)
                alpha = 1.0
            else:
                alpha = -lr * scale
            torch._foreach_add_(
                batch_params,
                [matrix.reshape_as(param) for param, matrix in zip(batch_params, orthogonal.unbind(0))],
                alpha=alpha,
            )
            # in eager mode, the next batch's iteration would otherwise run with this result still alive
            del orthogonal


def _adamw_update(
    param: torch.Tensor,
    grad: torch.Tensor,
    state: Dict[str, Any],
    *,
    lr: Union[float, torch.Tensor],
    betas: Tuple[float, float],
    eps: float,
    weight_decay: float,
    capturable: bool,
) -> None:
    if 'exp_avg' not in state:
        state['step'] = _initial_step(param, capturable)
        state['exp_avg'] = torch.zeros_like(param)
        state['exp_avg_sq'] = torch.zeros_like(param)
    _align_state(state, param, ('exp_avg', 'exp_avg_sq'))
    state['step'] += 1
    step = state['step']
    beta1, beta2 = betas
    exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
    exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
    bias_correction1 = 1 - beta1**step
    bias_correction2 = 1 - beta2**step
    if weight_decay != 0:
        param.mul_(1 - lr * weight_decay)
    step_size = lr / bias_correction1
    denom = (exp_avg_sq.sqrt() / (bias_correction2**0.5)).add_(eps)
    if isinstance(step_size, torch.Tensor):
        # a tensor step size scales the quotient, in float32 for float16 (the quotient can exceed its range)
        param.addcmul_(_float32_range(exp_avg) / _float32_range(denom), step_size, value=-1.0)
    else:
        param.addcdiv_(exp_avg, denom, value=-step_size)


def _adamw_update_foreach(
    params: List[torch.Tensor],
    grads: List[torch.Tensor],
    states: List[Dict[str, Any]],
    *,
    lr: Union[float, torch.Tensor],
    betas: Tuple[float, float],
    eps: float,
    weight_decay: float,
    capturable: bool,
) -> None:
    for param, state in zip(params, states):
        if 'exp_avg' not in state:
            state['step'] = _initial_step(param, capturable)
            state['exp_avg'] = torch.zeros_like(param)
            state['exp_avg_sq'] = torch.zeros_like(param)
        _align_state(state, param, ('exp_avg', 'exp_avg_sq'))
    beta1, beta2 = betas
    # the step count differs between parameters after a step without a gradient: one batch per Python count
    if capturable:
        steps = [state['step'] for state in states]
        if not all(isinstance(step, torch.Tensor) for step in steps):
            # reached under torch.compile only: Dynamo sets `capturable` while tracing
            raise RuntimeError(
                "The multi-tensor capturable Muon step needs the AdamW step counts on the device: "
                "construct the optimizer with capturable=True (a loaded state dict is converted) "
                "or compile the step before the first one"
            )
        torch._foreach_add_(steps, 1)
        batches: Dict[Any, List[int]] = {None: list(range(len(params)))}
    else:
        batches = {}
        for index, state in enumerate(states):
            state['step'] += 1
            batches.setdefault(state['step'], []).append(index)
    # the arithmetic runs on the local shards of sharded parameters
    for step, indices in batches.items():
        step_params = [_local(params[index], params[index]) for index in indices]
        step_grads = [_local(grads[index], params[index]) for index in indices]
        exp_avgs = [_local(states[index]['exp_avg'], params[index]) for index in indices]
        exp_avg_sqs = [_local(states[index]['exp_avg_sq'], params[index]) for index in indices]
        torch._foreach_mul_(exp_avgs, beta1)
        torch._foreach_add_(exp_avgs, step_grads, alpha=1 - beta1)
        torch._foreach_mul_(exp_avg_sqs, beta2)
        torch._foreach_addcmul_(exp_avg_sqs, step_grads, step_grads, value=1 - beta2)
        if weight_decay != 0:
            torch._foreach_mul_(step_params, 1 - lr * weight_decay)
        denoms = torch._foreach_sqrt(exp_avg_sqs)
        if capturable:
            # step sizes `-lr / (1 - beta1^t)` and bias corrections as device tensors, one per parameter
            steps = [states[index]['step'] for index in indices]
            negative_step_sizes = torch._foreach_pow(beta1, steps)
            torch._foreach_sub_(negative_step_sizes, 1)
            torch._foreach_reciprocal_(negative_step_sizes)
            torch._foreach_mul_(negative_step_sizes, lr)
            bias_correction2_sqrts = torch._foreach_pow(beta2, steps)
            torch._foreach_sub_(bias_correction2_sqrts, 1)
            torch._foreach_neg_(bias_correction2_sqrts)
            torch._foreach_sqrt_(bias_correction2_sqrts)
            torch._foreach_div_(denoms, bias_correction2_sqrts)
            torch._foreach_add_(denoms, eps)
            # as in the loop: the step size scales the quotient, in float32 for float16
            updates = torch._foreach_div(
                [_float32_range(exp_avg) for exp_avg in exp_avgs], [_float32_range(denom) for denom in denoms]
            )
            torch._foreach_mul_(updates, negative_step_sizes)
            torch._foreach_add_(step_params, updates)
        else:
            bias_correction1 = 1 - beta1**step
            bias_correction2 = 1 - beta2**step
            torch._foreach_div_(denoms, bias_correction2**0.5)
            torch._foreach_add_(denoms, eps)
            step_size = lr / bias_correction1
            if isinstance(step_size, torch.Tensor):
                # as in the loop: the step size scales the quotient, in float32 for float16
                updates = torch._foreach_div(
                    [_float32_range(exp_avg) for exp_avg in exp_avgs], [_float32_range(denom) for denom in denoms]
                )
                torch._foreach_mul_(updates, -step_size)
                torch._foreach_add_(step_params, updates)
            else:
                torch._foreach_addcdiv_(step_params, exp_avgs, denoms, value=-step_size)


def _block_indices(param_axes: Optional[ParamAxes]) -> List[Tuple[slice, ...]]:
    # the blocks are the grid over all axes' parts; `()` stands for a parameter that is one block
    if param_axes is None or all(parts is None or len(parts) == 1 for _, parts in param_axes):
        return [()]
    axis_slices = []
    for _, parts in param_axes:
        ends = list(itertools.accumulate(parts)) if parts is not None else [None]
        axis_slices.append([slice(start, end) for start, end in zip([0] + ends, ends)])
    return list(itertools.product(*axis_slices))


def _block(tensor: torch.Tensor, index: Tuple[slice, ...]) -> torch.Tensor:
    # the whole tensor itself for the one block of an unsplit parameter, else a view
    return tensor[index] if index else tensor


def _newton_schulz(x: torch.Tensor, steps: int) -> torch.Tensor:
    # the iteration of `zeropower_via_newtonschulz5` on a bfloat16 batch (n, rows, columns)
    a, b, c = 3.4445, -4.7750, 2.0315
    tall = x.size(-2) > x.size(-1)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        # a tall matrix takes the Gram matrix from the right, so it needs no transposed copy
        aa = x.mT @ x if tall else x @ x.mT
        bb = torch.baddbmm(aa, aa, aa, beta=b, alpha=c)
        # a * x + bb @ x as (a * I + bb) @ x, `a` added in float32: on the CPU a bfloat16 tensor rounds it first
        diagonal = bb.diagonal(dim1=-2, dim2=-1)
        diagonal.copy_(diagonal.float() + a)
        x = x @ bb if tall else bb @ x
    return x


def _local(tensor: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
    # the local shard of `tensor` in the layout of the sharded `param`; tensors of other parameters as they are
    if not isinstance(param, DTensor):
        return tensor
    return _aligned(tensor, param).to_local()


def _align_state(state: Dict[str, Any], param: torch.Tensor, keys: Sequence[str]) -> None:
    # a state restored from another layout is stored converted: the updates of a converted copy would be lost
    if isinstance(param, DTensor):
        for key in keys:
            state[key] = _aligned(state[key], param)


def _aligned(tensor: torch.Tensor, param: DTensor) -> DTensor:
    # `tensor` in the placements of `param`, e.g. a state saved from replicated parameters, loaded into sharded ones
    if not isinstance(tensor, DTensor):
        raise TypeError(f"The gradient and the state of a DTensor parameter must be DTensors, got {type(tensor)}")
    if tensor.device_mesh != param.device_mesh:
        raise ValueError(
            f"The gradient and the state of a DTensor parameter must be on its device mesh {param.device_mesh}, "
            f"got {tensor.device_mesh}"
        )
    if tensor.placements != param.placements:
        tensor = tensor.redistribute(param.device_mesh, param.placements)
    return tensor


def _sharing_ranks(param: torch.Tensor, distribute: bool) -> int:
    # the number of shard ranks that can share the iterations of a batch of matrices of `param`, 1 if none can:
    # evenly row-sharded matrices along one mesh dimension
    if not distribute or not isinstance(param, DTensor) or param.ndim != 2:
        return 1
    axes = [axis for axis, placement in enumerate(param.placements) if isinstance(placement, Shard)]
    if len(axes) != 1 or param.placements[axes[0]].dim != 0:
        return 1
    ranks = param.device_mesh.size(axes[0])
    return ranks if param.size(0) % ranks == 0 else 1


def _batch_sizes(count: int, elements: int, ranks: int) -> List[int]:
    # batches of `count` matrices of `elements` elements each, at most BATCH_ELEMENTS per rank (a larger matrix alone)
    if elements == 0:
        return [count]
    per_rank = max(1, BATCH_ELEMENTS // elements)
    size = per_rank * ranks
    if ranks > 1:
        # `ranks` ranks share batches of even sizes, so that no small rest is left to iterate on every rank
        batches = -(-count // size)
        sizes = [count // batches + (batch < count % batches) for batch in range(batches)]
        if all(_shares_work(part, ranks) for part in sizes):
            return sizes
    sizes = [size] * (count // size)
    rest = count % size
    if rest and ranks > 1 and not _shares_work(rest, ranks):
        # a rest too small to share is split as for one rank
        sizes += [per_rank] * (rest // per_rank)
        rest %= per_rank
    return sizes + [rest] if rest else sizes


def _shares_work(count: int, ranks: int) -> bool:
    # A single matrix cannot share work. Small batches leave most ranks idle during the exchange.
    return ranks > 1 and count >= max(2, (ranks + 1) // 2)


def _orthogonalize_shards(update: torch.Tensor, param: DTensor, steps: int, distribute: bool) -> torch.Tensor:
    stack = _stacked_dtensor(update.bfloat16(), param)
    ranks = _sharing_ranks(param, distribute)
    if _shares_work(stack.size(0), ranks):
        axis = next(axis for axis, placement in enumerate(stack.placements) if isinstance(placement, Shard))
        placements = list(stack.placements)
        placements[axis] = Shard(0)
        matrices = stack.redistribute(placements=placements)
        result = zeropower_via_newtonschulz5(matrices.to_local(), steps=steps).contiguous()
        result = DTensor.from_local(result, stack.device_mesh, placements, shape=stack.shape, stride=stack.stride())
        return result.redistribute(placements=stack.placements).to_local().to(param.dtype)

    full = stack.full_tensor()
    result = zeropower_via_newtonschulz5(full.flatten(2), steps=steps).reshape_as(full)
    return _local_part(result, param).to(param.dtype)


def _stacked_dtensor(shards: torch.Tensor, param: DTensor) -> DTensor:
    placements = []
    for placement in param.placements:
        if isinstance(placement, Replicate):
            placements.append(placement)
        elif type(placement) is Shard:
            # the stack dimension comes first
            placements.append(Shard(placement.dim + 1))
        else:
            raise ValueError(
                f"Muon supports DTensor parameters with Shard and Replicate placements, got {param.placements}"
            )
    shape = (shards.size(0), *param.shape)
    stride = tuple(math.prod(shape[dim + 1 :]) for dim in range(len(shape)))
    return DTensor.from_local(shards, param.device_mesh, placements, run_check=False, shape=shape, stride=stride)


def _local_part(full: torch.Tensor, param: DTensor) -> torch.Tensor:
    # the slice of the whole tensor (or of a stack of them, in front) that the local shard of `param` holds
    # a private torch helper, but torch has no public API for the slice that an uneven shard holds
    shape, offset = compute_local_shape_and_global_offset(param.shape, param.device_mesh, param.placements)
    return full[(..., *(slice(start, start + size) for start, size in zip(offset, shape)))]


def _float32_range(tensor: torch.Tensor) -> torch.Tensor:
    # float16 is the one floating-point dtype with a smaller range than float32 (bfloat16 has float32's)
    return tensor.float() if tensor.dtype == torch.float16 else tensor


def _initial_step(param: torch.Tensor, capturable: bool) -> Union[int, torch.Tensor]:
    # float32 whatever the default dtype is: a half-precision count stops advancing at 256 or 2048
    return torch.zeros((), device=param.device, dtype=torch.float32) if capturable else 0


def _validate_lr(lr: Union[float, torch.Tensor]) -> None:
    if isinstance(lr, torch.Tensor):
        if lr.numel() != 1:
            raise ValueError(f"A tensor learning rate needs one element, got shape {tuple(lr.shape)}")
        if not lr.dtype.is_floating_point or torch.finfo(lr.dtype).bits < 32:
            # a half-precision learning rate rounds the decay factor 1 - lr * weight_decay to 1
            raise ValueError(f"A tensor learning rate needs a float32 or float64 tensor, got {lr.dtype}")
    if lr < 0.0:
        raise ValueError(f"Invalid learning rate: {lr}")
