# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

import abc
import contextlib
import math
from typing import Any, Callable, Optional

import torch
import torch.nn as nn

from nemo.utils import logging
from nemo.utils.gc_utils import disable_gc


class WithOptionalCudaGraphs(abc.ABC):
    """
    Abstract interface for modules with CUDA graphs.
    Allows to enable/disable CUDA graphs on the fly.
    """

    @classmethod
    def disable_cuda_graphs_recursive(cls, module: nn.Module, attribute_path: Optional[str] = None):
        """
        Disable CUDA graphs Enable CUDA graphs, finding submodule recursively.

        Args:
            module: instance of nn.Module
            attribute_path: field containing instance of WithOptionalCudaGraphs
                   E.g., "decoding.decoding" means that "<module>.decoding.decoding" are checked.
                   If None, "<module>" is checked.
        """
        attributes = attribute_path.split(".") if attribute_path else []

        for name, submodule in module.named_modules():
            object_to_check = submodule
            try:
                # recursively get attribute by iterating attribute_path
                for attribute in attributes:
                    object_to_check = getattr(object_to_check, attribute)
            except AttributeError:
                continue  # loop over modules, no attribute

            if isinstance(object_to_check, cls):
                state_changed = object_to_check.disable_cuda_graphs()
                if state_changed:
                    logging.info(f"Disabled CUDA graphs for module {type(submodule)}" + ".".join([name] + attributes))

    @classmethod
    def enable_cuda_graphs_recursive(cls, module: nn.Module, attribute_path: Optional[str] = None):
        """
        Enable CUDA graphs, finding submodule recursively

        Args:
            module: instance of nn.Module
            attribute_path: field containing instance of WithOptionalCudaGraphs
                   E.g., "decoding.decoding" means that "<module>.decoding.decoding" are checked.
                   If None, "<module>" is checked.
        """
        attributes = attribute_path.split(".") if attribute_path else []

        for name, submodule in module.named_modules():
            object_to_check = submodule
            try:
                # recursively get attribute by iterating attribute_path
                for attribute in attributes:
                    object_to_check = getattr(object_to_check, attribute)
            except AttributeError:
                continue  # loop over modules, no attribute

            if isinstance(object_to_check, cls):
                state_changed = object_to_check.maybe_enable_cuda_graphs()
                if state_changed:
                    logging.info(f"Enabled CUDA graphs for module {type(submodule)}" + ".".join([name] + attributes))

    @abc.abstractmethod
    def disable_cuda_graphs(self) -> bool:
        """Disable (maybe temporary) CUDA graphs, return True if state changed"""
        raise NotImplementedError

    @abc.abstractmethod
    def maybe_enable_cuda_graphs(self) -> bool:
        """Enable CUDA graphs if all conditions met, return True if state changed"""
        raise NotImplementedError


@contextlib.contextmanager
def cuda_graph_setup_device(device: Optional[torch.device | str | int]):
    """
    Make ``device`` the current CUDA device while CUDA graphs are set up on it.

    Streams, graphs and the stream restored on leaving a ``with torch.cuda.stream(...)`` block belong to the
    *current* device, which stays ``cuda:0`` when a model is moved to another GPU. Setting up graphs for tensors on
    ``cuda:1`` then opens a CUDA context on GPU 0, or captures on the wrong device. The previous current device is
    restored on exit. Does nothing for a CPU device or ``None``.

    Args:
        device: Device of the tensors the graphs are built for.
    """
    if device is None or torch.device(device).type != "cuda":
        yield
        return
    with torch.cuda.device(device):
        yield


# PyTorch's own default capture stream is created once, on the GPU that is current at the first capture, and then
# reused for every GPU: a graph for another GPU captured on it records nothing.
_CAPTURE_STREAMS: dict[int, torch.cuda.Stream] = {}


def _capture_stream() -> torch.cuda.Stream:
    """Stream the graphs of the current device are captured on; one per device, shared by all graphs on it."""
    index = torch.cuda.current_device()
    if index not in _CAPTURE_STREAMS:
        _CAPTURE_STREAMS[index] = torch.cuda.Stream()
    return _CAPTURE_STREAMS[index]


def capture_cuda_graph(
    fn: Callable[[], Any], pool=None, device: Optional[torch.device | str | int] = None
) -> tuple[torch.cuda.CUDAGraph, Any]:
    """
    Capture ``fn()`` into a CUDA graph and return the graph with the outputs of the captured call.

    ``fn`` first runs once eagerly on a side stream, so lazy initialization (compilation, autotuning, library
    workspaces) happens outside the capture. Garbage collection is paused through warmup and capture. Each replay
    rewrites the returned outputs in place.

    Args:
        fn: Callable to capture; it reads its inputs from tensors that callers update before each replay.
        pool: Optional memory pool handle shared with other graphs (``torch.cuda.graph_pool_handle()``).
        device: Device of the tensors ``fn`` works on. Defaults to the current device, which is wrong for a model
            on another GPU: pass the tensors' device there.
    """
    # Graph destruction can release a shared pool while side-stream work still uses it.
    with disable_gc(), cuda_graph_setup_device(device):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            fn()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with _unlimited_block_splitting(), torch.cuda.graph(graph, pool=pool, stream=_capture_stream()):
            outputs = fn()
    return graph, outputs


class SharedGraphBuffers:
    """
    Static input and output buffers shared by CUDA graphs that are never replayed concurrently.

    Every graph reads an input from, or writes an output to, a view of the first elements of one flat buffer per
    ``(slot, dtype, device)``, so a set of graphs needs the memory of its largest tensor per slot instead of the sum.
    A graph that copies its results into such views inside the capture also lets later captures reuse the pool memory
    of its intermediate outputs. A replay's inputs must be copied in right before it, and its outputs read before the
    next replay. A request larger than the buffer allocates a new one; graphs captured earlier keep the old one
    alive, so capturing the largest graphs first allocates once.
    """

    def __init__(self):
        self._buffers = {}

    def view(self, slot: str, shape: tuple, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """
        Return a contiguous ``shape`` view of the shared buffer for ``slot``, ``dtype`` and ``device``.

        Args:
            slot: Name of the tensor's role; tensors one graph uses at the same time need distinct slots.
            shape: Shape of the tensor.
            dtype: Data type of the tensor.
            device: Device of the tensor.
        """
        numel = math.prod(shape)
        key = (slot, dtype, torch.device(device))
        buffer = self._buffers.get(key)
        if buffer is None or buffer.numel() < numel:
            buffer = torch.zeros(numel, dtype=dtype, device=device)
            self._buffers[key] = buffer
        return buffer[:numel].view(shape)

    def store(self, slot: str, tensor: torch.Tensor) -> torch.Tensor:
        """
        Copy ``tensor`` into the shared buffer for ``slot`` and return the copy.

        Inside a capture, this moves a graph output out of the graph's memory pool, so later captures can reuse the
        pool memory it came from.
        """
        return self.view(slot, tuple(tensor.shape), tensor.dtype, tensor.device).copy_(tensor)


def copy_padded_rows(static: torch.Tensor, rows: torch.Tensor) -> None:
    """
    Copy ``rows`` into the first rows of a graph's static input and fill the remaining rows with copies of the first.

    Padding with a real row keeps every row of the graph on its usual numerical path; callers drop the padded rows'
    outputs.
    """
    n = rows.shape[0]
    static[:n].copy_(rows)
    static[n:].copy_(rows[:1].expand_as(static[n:]))


@contextlib.contextmanager
def _unlimited_block_splitting():
    """
    Lift the CUDA allocator's ``max_split_size_mb`` for the duration of a capture, restoring the settings after.

    vLLM 0.32 profiles a model, and so any graphs captured at its first forward, under ``max_split_size_mb:20``. The
    allocator then never hands a free block of 20 MiB or more to a smaller request, so a graph pool cannot reuse the
    blocks it freed: every tensor just under 20 MiB takes a new segment, and a pool shared by many graphs grows with
    each capture.
    """
    get_settings = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    set_settings = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    settings = get_settings() if get_settings is not None and set_settings is not None else ""
    fields = [field.strip() for field in settings.split(",") if field.strip()]
    kept = [field for field in fields if field.partition(":")[0].strip() != "max_split_size_mb"]
    if len(kept) == len(fields):
        yield
        return
    # The setter resets every option the string leaves out, so the other options are passed back unchanged.
    set_settings(",".join(kept))
    try:
        yield
    finally:
        set_settings(settings)
