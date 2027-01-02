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
import inspect
import math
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
from torch.func import functional_call
from torch.nn.parallel import DistributedDataParallel
from torch.utils._pytree import tree_flatten, tree_unflatten

from nemo.core.classes.modelPT import ModelPT

__all__ = ["CUDAGraphCallback"]

COMPILE_STEP_MODES = ("torch_compile", "aot_autograd")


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


def struct_copy_two(tgt, src):
    """Copy values between matching nested structures."""
    if isinstance(src, tuple):
        raise Exception(f"Unsupported copy for tuple yet: {type(src)}")
    elif isinstance(src, list):
        for i in range(len(src)):
            if isinstance(src[i], (tuple, list, dict, torch.Tensor)):
                struct_copy_two(tgt[i], src[i])
            else:
                tgt[i] = src[i]
    elif isinstance(src, dict):
        for k in src:
            if isinstance(src[k], (tuple, list, dict, torch.Tensor)):
                struct_copy_two(tgt[k], src[k])
            else:
                tgt[k] = src[k]
    elif isinstance(src, torch.Tensor):
        tgt.copy_(src, non_blocking=True)
    else:
        raise Exception(f"Expect top-level as container type but got: {type(src)}")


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


def get_lr(lr_scheduler):
    lrs = lr_scheduler.__orig_get_lr__()
    if not hasattr(lr_scheduler, "static_lrs"):
        lr_scheduler.static_lrs = lrs
    for i in range(len(lrs)):
        lr_scheduler.static_lrs[i].copy_(lrs[i])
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


class _TrainingLossCaller(torch.nn.Module):
    """Adapter that lets ``torch.func.functional_call`` invoke ``training_loss``."""

    def __init__(self, module: ModelPT, training_loss: Callable) -> None:
        super().__init__()
        self.module = module
        self._training_loss = training_loss

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Call the wrapped model's ``training_loss``."""
        return self._training_loss(*args, **kwargs)


def _collect_module_state(module: torch.nn.Module) -> tuple[list[torch.Tensor], dict[str, int]]:
    """Collect deduplicated parameters and non-None buffers from ``module``."""
    unique_tensors: list[torch.Tensor] = []
    id_to_idx: dict[int, int] = {}
    name_to_idx: dict[str, int] = {}
    named_state = list(module.named_parameters(remove_duplicate=False)) + list(
        module.named_buffers(remove_duplicate=False)
    )
    for name, tensor in named_state:
        if tensor is None:
            continue
        tensor_id = id(tensor)
        if tensor_id not in id_to_idx:
            id_to_idx[tensor_id] = len(unique_tensors)
            unique_tensors.append(tensor)
        name_to_idx[name] = id_to_idx[tensor_id]
    return unique_tensors, name_to_idx


def _tensor_meta(tensors: list[torch.Tensor]) -> tuple[tuple[Any, ...], ...]:
    """Return the static shape, stride, dtype, device, layout, and grad metadata of ``tensors``."""
    return tuple((t.shape, t.stride(), t.dtype, t.device, t.layout, t.requires_grad) for t in tensors)


def _non_tensor_equal(left: Any, right: Any) -> bool:
    """Compare two non-tensor leaves with exact type matching and NaN-safe equality."""
    if type(left) is not type(right):
        return False
    if left is right:
        return True
    if isinstance(left, float) and math.isnan(left) and math.isnan(right):
        return True
    try:
        eq = left == right
        return bool(eq) if isinstance(eq, bool) else False
    except (TypeError, ValueError):
        return False


def _execution_context(pl_module: ModelPT, tensors: list[torch.Tensor]) -> tuple[Any, ...]:
    """Capture the training, grad, and autocast state that affects AOT tracing."""
    device_types = sorted({t.device.type for t in tensors} | {"cpu", "cuda"})
    autocast = tuple((dev, torch.is_autocast_enabled(dev), torch.get_autocast_dtype(dev)) for dev in device_types)
    return (pl_module.training, torch.is_grad_enabled(), autocast)


def _split_inputs(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[list[torch.Tensor], tuple[int, ...], tuple[tuple[int, Any], ...], Any, tuple[tuple[Any, ...], ...]]:
    """Flatten call arguments into tensor leaves, non-tensor leaves, spec, and tensor metadata."""
    leaves, spec = tree_flatten((args, kwargs))
    tensor_positions: list[int] = []
    tensors: list[torch.Tensor] = []
    non_tensors: list[tuple[int, Any]] = []
    for idx, leaf in enumerate(leaves):
        if isinstance(leaf, torch.Tensor):
            tensor_positions.append(idx)
            tensors.append(leaf)
        else:
            non_tensors.append((idx, leaf))
    return tensors, tuple(tensor_positions), tuple(non_tensors), spec, _tensor_meta(tensors)


def _validate_aot_call(
    caller: _TrainingLossCaller,
    traced_spec: Any,
    traced_tensor_positions: tuple[int, ...],
    traced_non_tensors: tuple[tuple[int, Any], ...],
    traced_tensor_meta: tuple[tuple[Any, ...], ...],
    traced_context: tuple[Any, ...],
    traced_state_ids: tuple[int, ...],
    traced_state_meta: tuple[tuple[Any, ...], ...],
    spec: Any,
    tensor_positions: tuple[int, ...],
    non_tensors: tuple[tuple[int, Any], ...],
    tensor_meta: tuple[tuple[Any, ...], ...],
    context: tuple[Any, ...],
) -> None:
    """Raise ``ValueError`` if a subsequent ``aot_autograd`` call differs from the traced contract."""
    if spec != traced_spec or tensor_positions != traced_tensor_positions:
        raise ValueError(
            "compile_step='aot_autograd' expects static input structure; "
            "batch container layout or tensor positions changed after tracing"
        )
    if len(non_tensors) != len(traced_non_tensors) or any(
        p1 != p2 or not _non_tensor_equal(v1, v2) for (p1, v1), (p2, v2) in zip(non_tensors, traced_non_tensors)
    ):
        raise ValueError(
            "compile_step='aot_autograd' expects static non-tensor inputs; "
            f"got {non_tensors!r} (traced {traced_non_tensors!r})"
        )
    if tensor_meta != traced_tensor_meta:
        raise ValueError(
            "compile_step='aot_autograd' expects static input shapes, strides, dtypes, and devices; "
            f"got {tensor_meta} (traced {traced_tensor_meta})"
        )
    if context != traced_context:
        raise ValueError(
            "compile_step='aot_autograd' expects unchanged training, grad, and autocast state; "
            f"got {context} (traced {traced_context})"
        )
    current_state, _ = _collect_module_state(caller)
    if tuple(id(t) for t in current_state) != traced_state_ids or _tensor_meta(current_state) != traced_state_meta:
        raise ValueError("compile_step='aot_autograd' expects unchanged module parameters and buffers after tracing")


def _compile_training_loss_aot(pl_module: ModelPT, training_loss: Callable) -> Callable:
    """Trace ``training_loss`` directly with AOTAutograd and Torch Inductor, bypassing TorchDynamo."""
    # Defer Inductor imports so importing CUDAGraphCallback pays no Inductor startup cost.
    from torch._functorch.aot_autograd import aot_function
    from torch._guards import TracingContext, tracing
    from torch._inductor.compile_fx import compile_fx_inner, partition_fn
    from torch._inductor.decomposition import select_decomp_table
    from torch._inductor.utils import BoxedBool
    from torch._inductor.virtualized import V
    from torch._subclasses import FakeTensorMode

    signature_obj = inspect.signature(training_loss)
    cached: Optional[tuple[Any, ...]] = None

    def _aot_training_loss(*args: Any, **kwargs: Any) -> Any:
        nonlocal cached
        bound = signature_obj.bind(*args, **kwargs)
        bound.apply_defaults()
        tensors, tensor_positions, non_tensors, spec, tensor_meta = _split_inputs(bound.args, bound.kwargs)

        if cached is not None:
            (
                compiled_fn,
                caller,
                state_tensors,
                traced_spec,
                traced_tensor_positions,
                traced_non_tensors,
                traced_tensor_meta,
                traced_context,
                traced_state_ids,
                traced_state_meta,
            ) = cached
            context = _execution_context(pl_module, tensors + state_tensors)
            _validate_aot_call(
                caller,
                traced_spec,
                traced_tensor_positions,
                traced_non_tensors,
                traced_tensor_meta,
                traced_context,
                traced_state_ids,
                traced_state_meta,
                spec,
                tensor_positions,
                non_tensors,
                tensor_meta,
                context,
            )
            return compiled_fn(*state_tensors, *tensors)

        caller = _TrainingLossCaller(pl_module, training_loss)
        state_tensors, name_to_idx = _collect_module_state(caller)
        num_state = len(state_tensors)
        static_input_idxs = tuple(range(num_state))
        num_leaves = len(tensor_positions) + len(non_tensors)
        traced_context = _execution_context(pl_module, tensors + state_tensors)
        traced_state_ids = tuple(id(t) for t in state_tensors)
        traced_state_meta = _tensor_meta(state_tensors)

        def flat_fn(*all_tensors: torch.Tensor) -> Any:
            state_dict = {name: all_tensors[idx] for name, idx in name_to_idx.items()}
            leaves: list[Any] = [None] * num_leaves
            for pos, tensor in zip(tensor_positions, all_tensors[num_state:]):
                leaves[pos] = tensor
            for pos, value in non_tensors:
                leaves[pos] = value
            call_args, call_kwargs = tree_unflatten(leaves, spec)
            return functional_call(caller, state_dict, call_args, call_kwargs)

        fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
        tracing_ctx = TracingContext(fake_mode)

        def _partition(joint_module, joint_inputs, **part_kwargs):
            with V.set_fake_mode(fake_mode), tracing(tracing_ctx):
                return partition_fn(joint_module, joint_inputs, **part_kwargs)

        def _compile_fw(gm, example_inputs):
            with V.set_fake_mode(fake_mode), tracing(tracing_ctx):
                return compile_fx_inner(
                    gm, example_inputs, cudagraphs=BoxedBool(False), static_input_idxs=static_input_idxs
                )

        def _compile_bw(gm, example_inputs):
            with V.set_fake_mode(fake_mode), tracing(tracing_ctx):
                return compile_fx_inner(gm, example_inputs, cudagraphs=BoxedBool(False), is_backward=True)

        compiled_fn = aot_function(
            flat_fn,
            fw_compiler=_compile_fw,
            bw_compiler=_compile_bw,
            partition_fn=_partition,
            decompositions=select_decomp_table(),
            keep_inference_input_mutations=True,
            num_params_buffers=num_state,
        )
        with tracing(tracing_ctx):
            result = compiled_fn(*state_tensors, *tensors)
        cached = (
            compiled_fn,
            caller,
            state_tensors,
            spec,
            tensor_positions,
            non_tensors,
            tensor_meta,
            traced_context,
            traced_state_ids,
            traced_state_meta,
        )
        return result

    return _aot_training_loss


def get_compiled_training_loss(state: "CUDAGraphState", pl_module: ModelPT) -> Callable:
    """Create the replacement of ``training_loss``: one compiled graph inside the training step, as it is outside."""
    training_loss = pl_module.training_loss
    if state.compile_step == "aot_autograd":
        compiled = _compile_training_loss_aot(pl_module, training_loss)
    elif state.compile_step in (None, "torch_compile"):
        compiled = torch.compile(training_loss, dynamic=False, fullgraph=True)
    else:
        raise ValueError(f"compile_step must be None or one of {COMPILE_STEP_MODES}, got {state.compile_step!r}")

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
            so the captured graph holds the compiled forward and backward (see ``ModelPT.training_loss``);
            a graph break raises.
            ``"aot_autograd"`` traces ``training_loss`` directly with AOTAutograd and Torch Inductor
            without TorchDynamo for static shapes.
            Needs ``capture_iteration``, PyTorch 2.9 or newer, and automatic optimization.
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
        for config in trainer.lr_scheduler_configs:
            assert isinstance(
                config.scheduler, torch.optim.lr_scheduler._LRScheduler
            ), f"Expect _LRScheduler type but got {type(config.scheduler)}"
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
        if "lr_schedulers" in checkpoint:
            for lr_scheduler in checkpoint["lr_schedulers"]:
                for k in list(lr_scheduler.keys()):
                    v = lr_scheduler[k]
                    if isinstance(v, MethodType) and hasattr(v, "__self__"):
                        del lr_scheduler[k]
