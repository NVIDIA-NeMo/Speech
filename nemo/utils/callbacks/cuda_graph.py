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

# CUDAGraphCallback is a full iteration CUDA graph callback designed for
# models with PyTorch Lightning first, this has been tested with Stable
# Diffusion right now.
#
# Prerequisites for this callback:
# 1. Capturable: user has to make sure (almost) all the host & device
#    synchronizations are removed, some of the syncs regarding logging
#    of metrics introduced by PyTorch Lightning itself have been removed
#    by this callback. This ensures the graph can be captured.
# 2. Topology: user has to make sure there's no dynamic control flow
#    within the iteration. Please use APEX alternatives for building
#    blocks that contain dynamic control flow, e.g. gradient clipping.
#    Otherwise the captured graph can run, but may raise silent failure,
#    e.g. NaN loss.
# 3. Parameters: user has to make sure pointers involved in the graph
#    capturing range don't change across iterations. In this case users
#    have to ensure that data is copied to static tensors. Otherwise this
#    can also lead to silent failure.

import functools
import gc
import inspect
import math
import numbers
import os
import time
from dataclasses import dataclass
from types import MethodType
from typing import Any, Callable, Dict, Optional

import lightning.pytorch as pl
import torch
import torch._functorch.config
from lightning.pytorch import LightningModule
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loops.optimization.automatic import ClosureResult
from lightning.pytorch.utilities import CombinedLoader, rank_zero_info
from lightning.pytorch.utilities.signature_utils import is_param_in_hook_signature
from lightning.pytorch.utilities.types import STEP_OUTPUT
from torch.nn.parallel import DistributedDataParallel

from nemo.core.classes.modelPT import ModelPT

__all__ = ["CUDAGraphCallback"]

COMPILE_STEP_MODES = ("torch_compile",)


def struct_copy_one(src):
    """Copy a nested structure while cloning tensor leaves."""
    if isinstance(src, tuple):
        return tuple(struct_copy_one(i) for i in src)
    elif isinstance(src, list):
        return list(struct_copy_one(i) for i in src)
    elif isinstance(src, dict):
        return {k: struct_copy_one(src[k]) for k in src}
    elif isinstance(src, torch.Tensor):
        return src.clone().detach().cuda()
    else:
        return src


_STATIC_BUFFER_TYPES = (tuple, list, dict, torch.Tensor)


def _scalar_equal(left: Any, right: Any) -> bool:
    """Compare two immutable non-tensor leaves with exact type matching and NaN-safe equality."""
    # Exact type match keeps bool distinct from int (True == 1).
    if type(left) is not type(right):
        return False
    if left is right:
        return True
    if (
        isinstance(left, numbers.Real)
        and not isinstance(left, numbers.Integral)
        and math.isnan(left)
        and math.isnan(right)
    ):
        return True
    try:
        eq = left == right
        # Unwrap 0-d NumPy boolean scalars without importing numpy.
        if not isinstance(eq, bool) and getattr(eq, "ndim", None) == 0 and hasattr(eq, "item"):
            eq = eq.item()
        return eq if isinstance(eq, bool) else False
    except (TypeError, ValueError):
        return False


def struct_copy_two(tgt, src):
    """Copy values between matching nested structures into static buffers."""
    if isinstance(src, tuple):
        if not isinstance(tgt, tuple):
            raise TypeError(f"Static buffer expected {type(tgt).__name__}, got tuple")
        if len(tgt) != len(src):
            raise ValueError(
                f"Static buffer tuple mismatch: expected tuple of length {len(tgt)}, got tuple of length {len(src)}"
            )
        for i, item in enumerate(src):
            if isinstance(item, _STATIC_BUFFER_TYPES):
                struct_copy_two(tgt[i], item)
            elif isinstance(tgt[i], _STATIC_BUFFER_TYPES):
                raise TypeError(
                    f"Static buffer tuple element {i} expected {type(tgt[i]).__name__}, got {type(item).__name__}"
                )
            elif not _scalar_equal(tgt[i], item):
                raise ValueError(
                    f"Static buffer tuple element {i} is non-tensor and changed from {tgt[i]!r} to {item!r}"
                )
    elif isinstance(src, list):
        if not isinstance(tgt, list):
            raise TypeError(f"Static buffer expected {type(tgt).__name__}, got list")
        if len(tgt) != len(src):
            raise ValueError(
                f"Static buffer list mismatch: expected list of length {len(tgt)}, got list of length {len(src)}"
            )
        for i, item in enumerate(src):
            if isinstance(item, _STATIC_BUFFER_TYPES):
                struct_copy_two(tgt[i], item)
            elif isinstance(tgt[i], _STATIC_BUFFER_TYPES):
                raise TypeError(
                    f"Static buffer list element {i} expected {type(tgt[i]).__name__}, got {type(item).__name__}"
                )
            else:
                tgt[i] = item
    elif isinstance(src, dict):
        if not isinstance(tgt, dict):
            raise TypeError(f"Static buffer expected {type(tgt).__name__}, got dict")
        if tgt.keys() != src.keys():
            raise ValueError(
                f"Static buffer dict keys mismatch: expected {sorted(tgt.keys(), key=repr)}, "
                f"got {sorted(src.keys(), key=repr)}"
            )
        for k, item in src.items():
            if isinstance(item, _STATIC_BUFFER_TYPES):
                struct_copy_two(tgt[k], item)
            elif isinstance(tgt[k], _STATIC_BUFFER_TYPES):
                raise TypeError(
                    f"Static buffer dict entry {k!r} expected {type(tgt[k]).__name__}, got {type(item).__name__}"
                )
            else:
                tgt[k] = item
    elif isinstance(src, torch.Tensor):
        if not isinstance(tgt, torch.Tensor):
            raise TypeError(f"Static buffer expected {type(tgt).__name__}, got Tensor")
        if tgt.shape != src.shape or tgt.dtype != src.dtype:
            raise ValueError(
                f"Static buffer tensor mismatch: expected shape {tuple(tgt.shape)} and dtype {tgt.dtype}, "
                f"got shape {tuple(src.shape)} and dtype {src.dtype}"
            )
        tgt.copy_(src, non_blocking=True)
    else:
        raise TypeError(f"Expect top-level as container type or Tensor, got: {type(src)}")


class StaticBufferLoader:
    """Load data to static buffers."""

    def __init__(self, loader):
        self.loader = loader
        self.stream = torch.cuda.Stream()
        self.static = None

    def __iter__(self):
        for inputs in self.loader:
            if self.static is None:
                with torch.cuda.stream(self.stream):
                    self.static = struct_copy_one(inputs)

            with torch.cuda.stream(self.stream):
                struct_copy_two(self.static, inputs)
            torch.cuda.current_stream().wait_stream(self.stream)
            yield self.static

    def __len__(self):
        return len(self.loader)


def _group_device(lr_scheduler: Any, group_idx: int) -> torch.device:
    """Return the device of the parameters in ``group_idx``, falling back to CPU when empty."""
    param_groups = lr_scheduler.optimizer.param_groups
    if group_idx < len(param_groups):
        for param in param_groups[group_idx]["params"]:
            if isinstance(param, torch.Tensor):
                return param.device
    return torch.device("cpu")


def _to_static_lr_tensor(lr: Any, device: torch.device) -> torch.Tensor:
    """Create a detached 0-d static learning-rate tensor on ``device``."""
    if isinstance(lr, torch.Tensor):
        if lr.numel() != 1:
            raise ValueError(f"Static LR tensor must have 1 element, got shape {tuple(lr.shape)}")
        return lr.detach().reshape(()).clone().to(device=device)
    return torch.tensor(float(lr), dtype=torch.float32, device=device)


def _restore_last_lr_list(last_lr: Any, was_scalar: list[bool]) -> Any:
    """Convert originally scalar LR tensors inside a ``_last_lr`` list back to Python floats."""
    if not isinstance(last_lr, list):
        return last_lr
    return [
        float(v.item()) if i < len(was_scalar) and was_scalar[i] and isinstance(v, torch.Tensor) else v
        for i, v in enumerate(last_lr)
    ]


def _restore_scheduler_last_lr(scheduler: Any, was_scalar: list[bool]) -> None:
    """Restore scalar ``_last_lr`` entries on a scheduler and any nested child ``_schedulers``."""
    if hasattr(scheduler, "_last_lr"):
        scheduler._last_lr = _restore_last_lr_list(scheduler._last_lr, was_scalar)
    for child in getattr(scheduler, "_schedulers", ()) or ():
        _restore_scheduler_last_lr(child, was_scalar)


def _restore_scheduler_state_dict_last_lr(state_dict: dict[str, Any], was_scalar: list[bool]) -> None:
    """Restore scalar ``_last_lr`` entries inside a checkpoint scheduler state dict."""
    if "_last_lr" in state_dict:
        state_dict["_last_lr"] = _restore_last_lr_list(state_dict["_last_lr"], was_scalar)
    children = state_dict.get("_schedulers")
    if isinstance(children, list):
        for child in children:
            if isinstance(child, dict):
                _restore_scheduler_state_dict_last_lr(child, was_scalar)


def _init_static_lrs(lr_scheduler: Any) -> list[bool]:
    """Convert optimizer param-group LRs to static device tensors before graph capture.

    Returns a per-group mask of whether the original LR was a non-tensor scalar,
    so ``on_train_end`` and ``on_save_checkpoint`` can restore Python floats.
    """
    static_lrs: list[torch.Tensor] = []
    was_scalar: list[bool] = []
    for i, group in enumerate(lr_scheduler.optimizer.param_groups):
        orig_lr = group["lr"]
        was_scalar.append(not isinstance(orig_lr, torch.Tensor))
        tensor_lr = _to_static_lr_tensor(orig_lr, _group_device(lr_scheduler, i))
        group["lr"] = tensor_lr
        static_lrs.append(tensor_lr)
    lr_scheduler.static_lrs = static_lrs
    return was_scalar


def get_lr(lr_scheduler: Any) -> list[torch.Tensor]:
    """Copy scheduler learning rates into static device tensors for CUDA graph replay."""
    lrs = lr_scheduler.__orig_get_lr__()
    if not hasattr(lr_scheduler, "static_lrs"):
        lr_scheduler.static_lrs = [
            _to_static_lr_tensor(lr, _group_device(lr_scheduler, i)) for i, lr in enumerate(lrs)
        ]
        return lr_scheduler.static_lrs
    if len(lr_scheduler.static_lrs) != len(lrs):
        raise ValueError(f"Static LR group count mismatch: expected {len(lr_scheduler.static_lrs)}, got {len(lrs)}")
    with torch.no_grad():
        for i, lr in enumerate(lrs):
            if isinstance(lr, torch.Tensor):
                if lr.numel() != 1:
                    raise ValueError(f"Static LR tensor must have 1 element, got shape {tuple(lr.shape)}")
                lr_scheduler.static_lrs[i].copy_(lr.detach().reshape(()), non_blocking=True)
            else:
                lr_scheduler.static_lrs[i].fill_(float(lr))
    return lr_scheduler.static_lrs


def zero_grad(optimizer, *args, **kwargs):
    # We invoke zero_grad before graph capturing.
    if torch.cuda.is_current_stream_capturing():
        rank_zero_info("CUDAGraphCallback: set optimizer.zero_grad as nop during graph capturing.")
    else:
        optimizer.__orig_zero_grad__(*args, **kwargs)


def to_tensor(self, value, name):
    """Convert a state value to a named tensor."""
    # Log metrics in PyTorch Lightning often invokes CPU & GPU synchronizations. Here
    # we implement smart metrics to avoid those synchronizations.
    # Refer to: https://github.com/Lightning-AI/pytorch-lightning/blob/2.0.7/src/lightning/pytorch/core/module.py#L615
    value = value.clone().detach() if isinstance(value, torch.Tensor) else torch.tensor(value)
    if not torch.numel(value) == 1:
        raise ValueError(
            f"`self.log({name}, {value})` was called, but the tensor must have a single element."
            f" You can try doing `self.log({name}, {value}.mean())`"
        )
    value = value.squeeze()
    return value


def get_optimizer_step(state):
    """Create the optimizer-step function for the current capture state."""

    def optimizer_step(
        self,
        epoch,
        batch_idx,
        optimizer,
        optimizer_closure=None,
    ) -> None:
        # Not all optimizer supports set_to_none.
        if not hasattr(optimizer, "support_set_to_none"):
            optimizer.support_set_to_none = is_param_in_hook_signature(
                optimizer.zero_grad, "set_to_none", explicit=True
            )
        if optimizer.support_set_to_none:
            zero_grad_kwargs = {"set_to_none": True}
        else:
            zero_grad_kwargs = {}

        if 0 <= state.current_iteration < state.capture_iteration or state.capture_iteration < 0:
            state.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(state.stream):
                optimizer.zero_grad(**zero_grad_kwargs)
                self.__orig_optimizer_step__(
                    epoch,
                    batch_idx,
                    optimizer,
                    optimizer_closure=optimizer_closure,
                )
            torch.cuda.current_stream().wait_stream(state.stream)

        if state.current_iteration == state.capture_iteration:
            torch.cuda.synchronize()
            # Sleep for one second to let environment stable
            time.sleep(1)
            rank_zero_info("CUDAGraphCallback: capturing CUDA graph for module %s.", self.__class__.__name__)
            gc_was_enabled = gc.isenabled()
            gc.disable()
            try:
                with torch.cuda.graph(state.graph, stream=state.stream, capture_error_mode="global"):
                    # PyTorch CUDA graph doc for whole-network capturing mentions:
                    #
                    #   Sets grads to None before capture, so backward() will create
                    #   .grad attributes with allocations from the graph's private pool
                    #
                    # But it's not necessary, and it can lead to CUDA kernels inside
                    # `zero_grad()` being not captured.
                    optimizer.zero_grad(**zero_grad_kwargs)
                    self.__orig_optimizer_step__(
                        epoch,
                        batch_idx,
                        optimizer,
                        optimizer_closure=optimizer_closure,
                    )
            finally:
                if gc_was_enabled:
                    gc.enable()
            torch.cuda.synchronize()

        # Graph replay and reconstruct missing result
        if state.current_iteration >= state.capture_iteration >= 0:
            state.graph.replay()
            optimizer_closure._result = ClosureResult.from_training_step_output(state.output)

        # If something is not capturable, try to put it there, e.g. `self.log()`.
        if hasattr(self, "non_cuda_graph_capturable"):
            self.non_cuda_graph_capturable()

        state.current_iteration += 1

    return optimizer_step


def get_training_step(state):
    """Create the training-step wrapper for the capture state; it forwards all arguments to the module's step."""

    def training_step(self, *args, **kwargs):
        compiled_calls = state.compiled_calls
        state.in_training_step = True
        try:
            results = self.__orig_training_step__(*args, **kwargs)
        finally:
            state.in_training_step = False
        if state.compile_step is not None and state.compiled_calls == compiled_calls:
            raise RuntimeError(
                f"compile_step={state.compile_step!r} is set, "
                f"but the training_step of {type(self).__name__} does not call training_loss, "
                "so nothing would be compiled"
            )
        if state.output is None:
            state.output = struct_copy_one(results)

        # Copy results to static buffer to rebuild states required by PL.
        with torch.no_grad():
            struct_copy_two(state.output, results)
        return results

    return training_step


def get_training_step_signature_source(step):
    """Return the level of the step's decorator chain whose signature says whether the step takes the batch index.

    A level with ``*args`` and no parameter for the index does not say it and is skipped.
    """
    seen = set()
    while id(step) not in seen:
        seen.add(id(step))
        spec = inspect.getfullargspec(step)
        undecided = spec.varargs is not None and len(spec.args) <= 2 and "batch_idx" not in spec.args
        if not undecided or not callable(getattr(step, "__wrapped__", None)):
            break
        step = step.__wrapped__
    return getattr(step, "__func__", step)


def get_compiled_training_loss(state: "CUDAGraphState", pl_module: ModelPT) -> Callable:
    """Create the replacement of ``training_loss``: one compiled graph inside the training step, as it is outside."""
    training_loss = pl_module.training_loss
    compiled = torch.compile(training_loss, dynamic=False, fullgraph=True)

    def compiled_training_loss(*args, **kwargs):
        if not state.in_training_step:
            return training_loss(*args, **kwargs)
        state.compiled_calls += 1
        # Lightning runs the backward outside of autocast; the default would trace it under the forward's autocast
        with torch._functorch.config.patch(backward_pass_autocast="off"):
            return compiled(*args, **kwargs)

    return compiled_training_loss


def get_amp_autocast_init(state):
    """Create the replacement of ``torch.autocast.__init__`` that turns the cache off unless the caller asks for it."""

    def amp_autocast_init(
        self,
        device_type: str,
        dtype: Optional[torch.dtype] = None,
        enabled: bool = True,
        cache_enabled: Optional[bool] = None,
    ):
        if cache_enabled is None:
            cache_enabled = False
            if state.current_iteration == 0:
                rank_zero_info("CUDAGraphCallback: disable autocast cache.")
        return self.__orig_init__(device_type, dtype=dtype, enabled=enabled, cache_enabled=cache_enabled)

    return amp_autocast_init


def get_ddp_init(state):
    def init(self, *args, **kwargs):
        rank_zero_info("CUDAGraphCallback: init DDP on side stream.")
        with torch.cuda.stream(state.stream):
            self.__orig_init__(*args, **kwargs)

    return init


@dataclass
class CUDAGraphState:
    current_iteration: int = 0
    capture_iteration: int = -1  # -1 to disable
    stream: torch.cuda.Stream = None
    graph: torch.cuda.CUDAGraph = None
    output: Any = None  # static forward output
    compile_step: Optional[str] = None
    compiled_calls: int = 0
    in_training_step: bool = False


class CUDAGraphCallback(Callback):
    """Full iteration CUDA graph callback.

    Dataloader and LR scheduler are not included in the CUDA graph with this callback.

    Args:
        capture_iteration: The iteration at which the graph is captured, after that many eager iterations,
            at least 12. -1 disables the callback.
        compile_step: ``"torch_compile"`` runs the model's ``training_loss`` through ``torch.compile`` as one graph,
            so the captured graph holds the compiled forward and backward (see ``ModelPT.training_loss``).
            A graph break raises. Needs ``capture_iteration``, PyTorch 2.9 or newer and automatic optimization.
    """

    def __init__(self, capture_iteration: int = -1, compile_step: Optional[str] = None):
        super().__init__()

        if compile_step is not None and compile_step not in COMPILE_STEP_MODES:
            raise ValueError(f"compile_step must be None or one of {COMPILE_STEP_MODES}, got {compile_step!r}")
        if compile_step is not None and capture_iteration < 0:
            raise ValueError(f"compile_step={compile_step!r} needs a capture_iteration, got {capture_iteration}")
        # PyTorch 2.9 added the setting that keeps the compiled backward out of the forward's autocast
        if compile_step is not None and not hasattr(torch._functorch.config, "backward_pass_autocast"):
            raise RuntimeError(f"compile_step={compile_step!r} needs PyTorch 2.9 or newer, got {torch.__version__}")

        # Required by CUDA graph with DDP
        # Ref: https://pytorch.org/docs/stable/notes/cuda.html#usage-with-distributeddataparallel
        if 0 <= capture_iteration <= 11:
            raise Exception("Warmup must run at least 11 DDP-enabled eager iterations before capture.")
        if torch.distributed.is_initialized():
            raise Exception("CUDAGraphCallback should be initialized before process group.")
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"

        self.state = CUDAGraphState(capture_iteration=capture_iteration, compile_step=compile_step)
        self._orig_lr_was_scalar: dict[int, list[bool]] = {}

    def setup(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", stage: str) -> None:
        """Called when fit, validate, test, predict, or tune begins."""
        if self.state.capture_iteration < 0:
            return

        if self.state.compile_step is not None:
            if not isinstance(pl_module, ModelPT):
                raise TypeError(
                    f"compile_step={self.state.compile_step!r} compiles ModelPT.training_loss, "
                    f"but {type(pl_module).__name__} is not a ModelPT"
                )
            if type(pl_module).training_loss is ModelPT.training_loss:
                raise NotImplementedError(
                    f"compile_step={self.state.compile_step!r} is set, "
                    f"but {type(pl_module).__name__} does not implement training_loss"
                )
            # a manual backward runs inside the training step: under its autocast, and never captured
            if not pl_module.automatic_optimization:
                raise NotImplementedError(
                    f"compile_step={self.state.compile_step!r} needs automatic optimization, "
                    f"but {type(pl_module).__name__} optimizes manually"
                )

        # Hack to avoid CUDA graph issue with AMP, PyTorch Lightning doesn't support
        # changing autocast arguments for now.
        # https://github.com/pytorch/pytorch/blob/v1.13.1/torch/cuda/graphs.py#L234
        torch.autocast.__orig_init__ = torch.autocast.__init__
        torch.autocast.__init__ = get_amp_autocast_init(self.state)

        # Before full-backward capture, DDP must be constructed in a side-stream context.
        # We've merged the change that init DDP on side stream to PyTorch Lightning V2,
        # but not all user defined strategy init DDP on side stream.
        DistributedDataParallel.__orig_init__ = DistributedDataParallel.__init__
        DistributedDataParallel.__init__ = get_ddp_init(self.state)

    def teardown(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", stage: str) -> None:
        """Called when fit, validate, test, predict, or tune ends."""
        if self.state.capture_iteration < 0:
            return

        torch.autocast.__init__ = torch.autocast.__orig_init__
        del torch.autocast.__orig_init__

        DistributedDataParallel.__init__ = DistributedDataParallel.__orig_init__
        del DistributedDataParallel.__orig_init__

    def on_fit_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Called when fit begins."""
        if self.state.capture_iteration < 0:
            return

        if is_param_in_hook_signature(pl_module.training_step, "dataloader_iter", explicit=True):
            raise Exception(
                "Found `dataloader_iter` argument in the `training_step`. This is "
                "not supported by full iteration CUDA graph capturing yet since "
                "dataloader will be within the CUDA graph capturing range.\n"
                "Try to change `dataloader_iter` to `batch` and remove "
                "`next(dataloader_iter)` from `training_step`."
            )

        # Now that CUDA device has been set, we can init stream and graph now
        self.state.stream = torch.cuda.Stream()
        self.state.graph = torch.cuda.CUDAGraph()

    def on_fit_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Called when fit ends."""
        if self.state.capture_iteration < 0:
            return

    def on_train_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Called when the train begins."""
        if self.state.capture_iteration < 0:
            return

        # Ensure training dataloader loads data to static buffer
        dataloader = trainer.fit_loop._combined_loader._iterables
        assert isinstance(
            dataloader, torch.utils.data.dataloader.DataLoader
        ), f"Expect Dataloader type but got {type(dataloader)}"
        static_loader = StaticBufferLoader(dataloader)
        _mode = trainer.fit_loop._combined_loader._mode
        combined_loader = CombinedLoader(static_loader, mode=_mode)
        trainer.fit_loop.__orig_combined_loader__ = trainer.fit_loop._combined_loader
        trainer.fit_loop._combined_loader = combined_loader
        trainer.fit_loop._data_fetcher.setup(trainer.fit_loop._combined_loader)
        iter(trainer.fit_loop._data_fetcher)

        # Warn if `optimizer.zero_grad()` invoked during graph capturing
        for optimizer in trainer.optimizers:
            assert isinstance(optimizer, torch.optim.Optimizer), f"Expect Optimizer type but got {type(optimizer)}"
            optimizer.__orig_zero_grad__ = optimizer.zero_grad
            optimizer.zero_grad = MethodType(zero_grad, optimizer)

        # Ensure LR scheduler writes to static buffer
        # We don't include LR scheduler in the full CUDA graph for now since
        # its overhead is very small.
        # PyTorch 2.0 renamed _LRScheduler to LRScheduler; accept both for built-in and NeMo schedulers.
        lr_scheduler_types = tuple(
            cls
            for cls in (
                getattr(torch.optim.lr_scheduler, "LRScheduler", None),
                getattr(torch.optim.lr_scheduler, "_LRScheduler", None),
            )
            if cls is not None
        )
        self._orig_lr_was_scalar.clear()
        for config in trainer.lr_scheduler_configs:
            assert isinstance(
                config.scheduler, lr_scheduler_types
            ), f"Expect LRScheduler type but got {type(config.scheduler)}"
            # Eagerly bind static device tensors before capture,
            # so epoch-interval and composite schedulers update the captured LR addresses.
            opt_id = id(config.scheduler.optimizer)
            if opt_id not in self._orig_lr_was_scalar:
                self._orig_lr_was_scalar[opt_id] = _init_static_lrs(config.scheduler)
            else:
                config.scheduler.static_lrs = [g["lr"] for g in config.scheduler.optimizer.param_groups]
            config.scheduler.__orig_get_lr__ = config.scheduler.get_lr
            config.scheduler.get_lr = MethodType(get_lr, config.scheduler)

        # Use smart metrics to avoid syncs
        LightningModule.__orig_to_tensor__ = LightningModule._LightningModule__to_tensor
        LightningModule._LightningModule__to_tensor = to_tensor

        # Save model outputs to static buffer for PL states reconstruct
        pl_module.__orig_training_step__ = pl_module.training_step
        training_step = get_training_step(self.state)
        # Lightning reads this signature to decide whether it passes the batch index
        functools.update_wrapper(training_step, get_training_step_signature_source(pl_module.training_step))
        pl_module.training_step = MethodType(training_step, pl_module)

        # Capture CUDA graph from model forward propagation to optimizer step
        pl_module.__orig_optimizer_step__ = pl_module.optimizer_step
        optimizer_step = get_optimizer_step(self.state)
        pl_module.optimizer_step = MethodType(optimizer_step, pl_module)

        if self.state.compile_step is not None:
            pl_module.__orig_training_loss__ = pl_module.training_loss
            pl_module.training_loss = get_compiled_training_loss(self.state, pl_module)

    def on_train_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Called when the train ends."""
        if self.state.capture_iteration < 0:
            return

        trainer.fit_loop._combined_loader = trainer.fit_loop.__orig_combined_loader__
        trainer.fit_loop._data_fetcher.setup(trainer.fit_loop._combined_loader)
        iter(trainer.fit_loop._data_fetcher)
        del trainer.fit_loop.__orig_combined_loader__

        for optimizer in trainer.optimizers:
            optimizer.zero_grad = optimizer.__orig_zero_grad__
            del optimizer.__orig_zero_grad__

        for config in trainer.lr_scheduler_configs:
            config.scheduler.get_lr = config.scheduler.__orig_get_lr__
            del config.scheduler.__orig_get_lr__
            if hasattr(config.scheduler, "static_lrs"):
                del config.scheduler.static_lrs
            was_scalar = self._orig_lr_was_scalar.get(id(config.scheduler.optimizer))
            if was_scalar is not None:
                for i, group in enumerate(config.scheduler.optimizer.param_groups):
                    if i < len(was_scalar) and was_scalar[i] and isinstance(group["lr"], torch.Tensor):
                        group["lr"] = float(group["lr"].item())
                _restore_scheduler_last_lr(config.scheduler, was_scalar)
        self._orig_lr_was_scalar.clear()

        LightningModule._LightningModule__to_tensor = LightningModule.__orig_to_tensor__
        del LightningModule.__orig_to_tensor__

        pl_module.training_step = pl_module.__orig_training_step__
        del pl_module.__orig_training_step__

        pl_module.optimizer_step = pl_module.__orig_optimizer_step__
        del pl_module.__orig_optimizer_step__

        if self.state.compile_step is not None:
            pl_module.training_loss = pl_module.__orig_training_loss__
            del pl_module.__orig_training_loss__

        # A graph with captured DDP collectives blocks torch.distributed.destroy_process_group().
        if self.state.graph is not None:
            self.state.graph.reset()
            self.state.graph = None

    def on_train_epoch_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Called when the train epoch begins."""
        pass

    def on_train_epoch_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Called when the train epoch ends.

        To access all batch outputs at the end of the epoch, either:

        1. Implement `training_epoch_end` in the `LightningModule` and access outputs via the module OR
        2. Cache data across train batch hooks inside the callback implementation to post-process in this hook.
        """
        pass

    def on_train_batch_start(
        self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", batch: Any, batch_idx: int
    ) -> None:
        """Called when the train batch begins."""
        pass

    def on_train_batch_end(
        self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", outputs: STEP_OUTPUT, batch: Any, batch_idx: int
    ) -> None:
        """Called when the train batch ends.

        Note:
            The value ``outputs["loss"]`` here will be the normalized value w.r.t ``accumulate_grad_batches`` of the
            loss returned from ``training_step``.
        """
        pass

    def on_save_checkpoint(
        self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", checkpoint: Dict[str, Any]
    ) -> None:
        r"""
        Called when saving a checkpoint to give you a chance to store anything else you might want to save.

        Args:
            trainer: the current :class:`~lightning.pytorch.trainer.Trainer` instance.
            pl_module: the current :class:`~lightning.pytorch.core.module.LightningModule` instance.
            checkpoint: the checkpoint dictionary that will be saved.
        """
        # Since we've add bound method to optimizer and lr_scheduler, it can lead to more
        # CUDA tensors passed to consumer process unexpectedly.
        if "optimizer_states" in checkpoint:
            for optimizer_state in checkpoint["optimizer_states"]:
                for k in list(optimizer_state.keys()):
                    v = optimizer_state[k]
                    if isinstance(v, MethodType) and hasattr(v, "__self__"):
                        del optimizer_state[k]
        if "optimizer_states" in checkpoint:
            for opt_idx, opt_state in enumerate(checkpoint["optimizer_states"]):
                if opt_idx < len(trainer.optimizers):
                    was_scalar = self._orig_lr_was_scalar.get(id(trainer.optimizers[opt_idx]))
                    if was_scalar is not None and "param_groups" in opt_state:
                        for i, group in enumerate(opt_state["param_groups"]):
                            if i < len(was_scalar) and was_scalar[i] and isinstance(group.get("lr"), torch.Tensor):
                                group["lr"] = float(group["lr"].item())
        if "lr_schedulers" in checkpoint:
            for sched_idx, lr_scheduler in enumerate(checkpoint["lr_schedulers"]):
                lr_scheduler.pop("static_lrs", None)
                if sched_idx < len(trainer.lr_scheduler_configs):
                    was_scalar = self._orig_lr_was_scalar.get(
                        id(trainer.lr_scheduler_configs[sched_idx].scheduler.optimizer)
                    )
                    if was_scalar is not None:
                        _restore_scheduler_state_dict_last_lr(lr_scheduler, was_scalar)
                for k in list(lr_scheduler.keys()):
                    v = lr_scheduler[k]
                    if isinstance(v, MethodType) and hasattr(v, "__self__"):
                        del lr_scheduler[k]
