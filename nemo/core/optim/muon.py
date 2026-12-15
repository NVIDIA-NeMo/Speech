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

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.optim.optimizer import Optimizer

__all__ = ['Muon', 'update_scale', 'zeropower_via_newtonschulz5']

SCALE_MODES = ('fan_in', 'fan_out', 'rms', 'none')
# https://github.com/NoahAmsel/PolarExpress/blob/f717e2c6b3ef6f67a5e00ab7f5371a85377e6fbe/polar_express.py
# optimal_composition(l=1e-3, num_iters=10, degree=5, safety_factor_eps=1e-2, cushion=0.02)
_PE_COEFFS = (
    (8.2373124905, -23.1577474146, 16.6805684114),
    (4.0824419991, -2.8930477353, 0.5252849257),
    (3.9263479923, -2.8547468035, 0.5318022423),
    (3.2982187133, -2.4245419810, 0.4863200836),
    (2.2970369435, -1.6366255813, 0.4002628456),
    (1.8763805351, -1.2347896578, 0.3589188750),
    (1.8564423486, -1.2132449881, 0.3568003488),
    (1.8564366930, -1.2132397424, 0.3568006413),
    (1.8564311670, -1.2132289082, 0.3567953310),
    (1.8749954776, -1.2499909552, 0.3749954776),
)

# Moonlight (Liu et al., 2025, https://arxiv.org/abs/2502.16982): 0.2 * sqrt(max(rows, columns)) gives the
# orthogonalized update the root mean square 0.2 of a typical AdamW update.
RMS_MATCH = 0.2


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

    ``foreach=True`` (the default) runs one batched Newton-Schulz iteration per matrix shape
    and the remaining arithmetic as ``torch._foreach`` operations:
    faster, with transient memory for the stacked matrices of the largest shape group.
    ``foreach=False`` updates one parameter after the other.
    Both keep the same state and compute the same update up to bfloat16 rounding.

    For a step captured in a CUDA graph or compiled with ``torch.compile``,
    pass ``lr`` as a one-element float32 or float64 tensor on the parameters' device
    (a scheduler updates it in place) and set ``capturable=True``,
    which keeps the AdamW step counts on the device.
    A loaded state dict keeps the ``foreach`` and ``capturable`` of this instance.

    Muon supports sharded ``DTensor`` parameters (e.g. FSDP2) with ``Shard`` and ``Replicate`` placements,
    including uneven shards; their update equals the update of the unsharded parameter.
    Every rank orthogonalizes the whole matrices, so the Muon step does not get cheaper with more ranks.
    A state saved with other placements on the same device mesh loads and continues as if never resharded.

    Args:
        params: iterable of parameters or of parameter-group dicts
        lr: learning rate of the Muon update, a float or a one-element tensor on the parameters' device
        momentum: momentum factor of the gradient buffer
        nesterov: apply the momentum buffer in Nesterov form
        ns_steps: number of Newton-Schulz iterations
        coefficient_type: coefficient schedule, ``'standard'`` or ``'polar_express'``
        weight_decay: decoupled weight decay
        scale_mode: ``'fan_in'``, ``'fan_out'``, ``'rms'`` or ``'none'``, see above
        adam_betas: coefficients of the AdamW moving averages
        adam_eps: term added to the AdamW denominator
        adam_lr_ratio: the AdamW learning rate is ``lr * adam_lr_ratio``
        adam_dim_threshold: matrices with a dimension of at least this size fall back to AdamW
        use_muon: force (``True``) or exclude (``False``) the Muon update; ``None`` selects by shape
        foreach: the multi-tensor step (``True``) or the per-parameter loop (``False``), see above
        capturable: keep the AdamW step count on the device, for a step captured in a CUDA graph, see above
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
        *,
        coefficient_type: str = 'standard',
    ) -> None:
        _validate_lr(lr)
        _validate_coefficient_type(coefficient_type)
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
            coefficient_type=coefficient_type,
            weight_decay=weight_decay,
            scale_mode=scale_mode,
            adam_betas=tuple(adam_betas),
            adam_eps=adam_eps,
            adam_lr_ratio=adam_lr_ratio,
            adam_dim_threshold=adam_dim_threshold,
            use_muon=use_muon,
            foreach=foreach,
            capturable=capturable,
        )
        super().__init__(params, defaults)
        for group in self.param_groups:
            _validate_lr(group['lr'])
            _validate_coefficient_type(group['coefficient_type'])
            if group['scale_mode'] not in SCALE_MODES:
                raise ValueError(f"Unknown scale_mode {group['scale_mode']!r}, expected one of {SCALE_MODES}")
            if group['use_muon']:
                for param in group['params']:
                    if param.ndim < 2:
                        raise ValueError(
                            f"use_muon=True needs at least two dimensions, got shape {tuple(param.shape)}"
                        )

    def __setstate__(self, state: Dict[str, Any]) -> None:
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault('foreach', True)
            group.setdefault('capturable', False)
            _validate_coefficient_type(group.setdefault('coefficient_type', 'standard'))
        self.defaults.setdefault('coefficient_type', 'standard')
        self._convert_step_counts()

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Loads the optimizer state; ``foreach`` and ``capturable`` stay as this instance was constructed.

        The other group options, the learning rate included, come from the state dict, as in ``torch.optim``.

        Args:
            state_dict: an optimizer state as :meth:`state_dict` returns it
        """
        # the two options describe how this instance executes, not the saved training
        options = [(group['foreach'], group['capturable']) for group in self.param_groups]
        super().load_state_dict(state_dict)
        for group, (foreach, capturable) in zip(self.param_groups, options):
            group['foreach'], group['capturable'] = foreach, capturable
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
    def selects_muon(param: torch.Tensor, *, use_muon: Optional[bool], adam_dim_threshold: int) -> bool:
        """Whether ``param`` takes the Muon update under the given group options.

        Args:
            param: the parameter
            use_muon: the group's ``use_muon`` option, see the class docstring
            adam_dim_threshold: the group's ``adam_dim_threshold`` option

        Returns:
            True for the Muon update, False for the AdamW fallback
        """
        if use_muon is not None:
            return bool(use_muon)
        return param.ndim == 2 and max(param.shape) < adam_dim_threshold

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
                if self.selects_muon(
                    param, use_muon=group['use_muon'], adam_dim_threshold=group['adam_dim_threshold']
                ):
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
                coefficient_type=group['coefficient_type'],
                weight_decay=group['weight_decay'],
                scale_mode=group['scale_mode'],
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


def zeropower_via_newtonschulz5(
    grad: torch.Tensor, steps: int = 5, *, coefficient_type: str = 'standard'
) -> torch.Tensor:
    """Approximate the orthogonal factor of a matrix or of a batch of matrices with a quintic Newton-Schulz iteration.

    For the singular value decomposition ``grad = U S V^T`` the result approximates ``U V^T``:
    the iteration pushes the singular values towards one, not exactly onto it.
    By default it uses the modded-nanogpt coefficients,
    which are tuned for a fast start of the iteration rather than for convergence to exactly orthogonal factors.
    The iteration runs in bfloat16 on the wide orientation of the matrix (rows <= columns),
    so transposing the input transposes the result;
    the result has the dtype of the input.
    A batch of matrices is iterated as one, with batched matrix products.

    Args:
        grad: a matrix of shape (rows, columns) or a batch of matrices of shape (n, rows, columns), any float dtype
        steps: number of Newton-Schulz iterations
        coefficient_type: ``'standard'`` uses fixed coefficients. ``'polar_express'`` uses a different polynomial
            at each step and repeats the tenth for further steps.

    Returns:
        the approximately semi-orthogonal matrix or matrices, same shape and dtype as ``grad``
    """
    if grad.ndim not in (2, 3):
        raise ValueError(f"Expected a matrix or a batch of matrices, got a tensor of shape {tuple(grad.shape)}")
    _validate_coefficient_type(coefficient_type)
    x = grad.bfloat16()
    transpose = grad.size(-2) > grad.size(-1)
    if transpose:
        x = x.mT
    if coefficient_type == 'polar_express':
        x = x / (x.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-7)
        for i in range(steps):
            x = _polar_express_step(x, i)
    else:
        a, b, c = 3.4445, -4.7750, 2.0315
        x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        for _ in range(steps):
            aa = x @ x.mT
            bb = b * aa + c * (aa @ aa)
            x = a * x + bb @ x
    if transpose:
        x = x.mT
    return x.to(grad.dtype)


def update_scale(shape: Sequence[int], scale_mode: str) -> float:
    """Factor on the orthogonalized update of a ``(rows, columns)`` matrix.

    Args:
        shape: the two dimensions of the matrix
        scale_mode: ``'fan_in'``, ``'fan_out'``, ``'rms'`` or ``'none'``, see :class:`Muon`

    Returns:
        the factor
    """
    rows, columns = shape
    if scale_mode == 'fan_in':
        return max(1.0, rows / columns) ** 0.5
    if scale_mode == 'fan_out':
        return max(1.0, columns / rows) ** 0.5
    if scale_mode == 'rms':
        return RMS_MATCH * max(rows, columns) ** 0.5
    if scale_mode == 'none':
        return 1.0
    raise ValueError(f"Unknown scale_mode {scale_mode!r}, expected one of {SCALE_MODES}")


def _muon_update(
    param: torch.Tensor,
    grad: torch.Tensor,
    state: Dict[str, Any],
    *,
    lr: float,
    momentum: float,
    nesterov: bool,
    ns_steps: int,
    coefficient_type: str,
    weight_decay: float,
    scale_mode: str,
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
        update = _full_matrices(_local(update, param).bfloat16().unsqueeze(0), param).squeeze(0)
    matrix = update if update.ndim == 2 else update.reshape(update.size(0), -1)
    orthogonal = zeropower_via_newtonschulz5(matrix, ns_steps, coefficient_type=coefficient_type).reshape_as(update)
    target = param
    if sharded:
        orthogonal = _local_part(orthogonal, param).to(param.dtype)
        target = param.to_local()
    if weight_decay != 0:
        target.mul_(1 - lr * weight_decay)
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
    coefficient_type: str,
    weight_decay: float,
    scale_mode: str,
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
    torch._foreach_mul_(bufs, momentum)
    torch._foreach_add_(bufs, grads)
    if weight_decay != 0:
        torch._foreach_mul_(params, 1 - lr * weight_decay)
    # one batched Newton-Schulz iteration per matrix shape; torch.stack needs one device and dtype per batch,
    # and the shards of one batch of sharded parameters are gathered together, so they share one layout
    batches: Dict[Tuple[Any, ...], List[int]] = {}
    for index, layout in enumerate(layouts):
        rows, columns = layout.size(0), math.prod(layout.shape[1:])
        # shards are gathered in their parameter's own shape, so one batch of them needs one whole shape
        sharding = (layout.device_mesh, layout.placements, layout.shape) if isinstance(layout, DTensor) else None
        batches.setdefault((layout.device, layout.dtype, rows, columns, sharding), []).append(index)
    for (_, _, rows, columns, sharding), indices in batches.items():

        def stacked(tensors: List[torch.Tensor]) -> torch.Tensor:
            # whole tensors of different shapes (e.g. (d, d) and (d, d, 1)) share a batch as (rows, columns)
            if sharding is not None:
                return torch.stack([tensors[index] for index in indices])
            return torch.stack([tensors[index].reshape(rows, columns) for index in indices])

        update = stacked(grads if nesterov else bufs)
        if nesterov:
            update.add_(stacked(bufs), alpha=momentum)
        layout = layouts[indices[0]]
        if sharding is not None:
            # the whole matrices in bfloat16, the iteration's precision; every rank keeps its own shards below
            update = _full_matrices(update.bfloat16(), layout)
        orthogonal = zeropower_via_newtonschulz5(
            update.reshape(-1, rows, columns), ns_steps, coefficient_type=coefficient_type
        )
        if sharding is not None:
            orthogonal = _local_part(orthogonal.reshape(-1, *layout.shape), layout).to(layout.dtype)
        scale = update_scale((rows, columns), scale_mode)
        if isinstance(lr, torch.Tensor):
            # `alpha` takes no tensor: scale the stack by the learning rate first
            orthogonal.mul_(lr * -scale)
            alpha = 1.0
        else:
            alpha = -lr * scale
        torch._foreach_add_(
            [params[index] for index in indices],
            [matrix.reshape_as(params[index]) for index, matrix in zip(indices, orthogonal.unbind(0))],
            alpha=alpha,
        )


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


def _full_matrices(shards: torch.Tensor, param: DTensor) -> torch.Tensor:
    # the whole tensors of a stack of local shards in the layout of `param`, gathered as one tensor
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
    stack = DTensor.from_local(shards, param.device_mesh, placements, run_check=False, shape=shape, stride=stride)
    return stack.full_tensor()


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


def _polar_express_step(x: torch.Tensor, i: int) -> torch.Tensor:
    a, b, c = _PE_COEFFS[min(i, len(_PE_COEFFS) - 1)]
    aa = x @ x.mT
    bb = b * aa + (c * aa) @ aa
    return a * x + bb @ x


def _validate_coefficient_type(coefficient_type: str) -> None:
    if coefficient_type not in ('standard', 'polar_express'):
        raise ValueError(f"Unknown coefficient_type {coefficient_type!r}, expected 'standard' or 'polar_express'")


def _validate_lr(lr: Union[float, torch.Tensor]) -> None:
    if isinstance(lr, torch.Tensor):
        if lr.numel() != 1:
            raise ValueError(f"A tensor learning rate needs one element, got shape {tuple(lr.shape)}")
        if not lr.dtype.is_floating_point or torch.finfo(lr.dtype).bits < 32:
            # a half-precision learning rate rounds the decay factor 1 - lr * weight_decay to 1
            raise ValueError(f"A tensor learning rate needs a float32 or float64 tensor, got {lr.dtype}")
    if lr < 0.0:
        raise ValueError(f"Invalid learning rate: {lr}")
