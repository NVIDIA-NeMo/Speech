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

import contextlib
import os
import weakref
from collections.abc import Iterator

import numpy as np
import torch
from packaging.version import Version

from nemo.core.utils.optional_libs import CUDA_PYTHON_AVAILABLE, cuda_python_required
from nemo.utils.exceptions import NeMoBaseException

if CUDA_PYTHON_AVAILABLE:
    from cuda.bindings import __version__ as cuda_python_version
    from cuda.bindings import driver as cuda
    from cuda.bindings import nvrtc
    from cuda.bindings import runtime as cudart

__CUDA_PYTHON_MINIMUM_VERSION_CUDA_GRAPH_CONDITIONAL_NODES_SUPPORTED__ = (12, 6)  # 12060


class NeMoCUDAPythonException(NeMoBaseException):
    """Exception caused by python-cuda in NeMo"""

    pass


CUDA_GRAPH_COMPILE_ERROR_TYPES = (NeMoCUDAPythonException,)
if hasattr(torch, "AcceleratorError"):
    CUDA_GRAPH_COMPILE_ERROR_TYPES += (torch.AcceleratorError,)


def check_cuda_python_cuda_graphs_conditional_nodes_supported():
    """Check if CUDA and CUDA-Python are available with CUDA Graphs with conditional nodes support"""
    # for CPU-only environment we need to raise an exception, otherwise cuda-python library will fail
    if not torch.cuda.is_available():
        raise EnvironmentError("CUDA is not available")

    try:
        from cuda.bindings import driver as cuda
    except ImportError:
        raise ModuleNotFoundError("No `cuda-python` module. Please do `pip install cuda-python>=12.3`")

    from cuda.bindings import __version__ as cuda_python_version

    if Version(cuda_python_version) < Version("12.3.0"):
        raise ImportError(f"Found cuda-python {cuda_python_version}, but at least version 12.3.0 is needed.")

    error, driver_version = cuda.cuDriverGetVersion()
    if error != cuda.CUresult.CUDA_SUCCESS:
        raise ImportError(f"cuDriverGetVersion() returned {cuda.cuGetErrorString(error)}")

    driver_version_major = driver_version // 1000
    driver_version_minor = (driver_version % 1000) // 10

    driver_version = (driver_version_major, driver_version_minor)
    if driver_version < __CUDA_PYTHON_MINIMUM_VERSION_CUDA_GRAPH_CONDITIONAL_NODES_SUPPORTED__:
        required_version = __CUDA_PYTHON_MINIMUM_VERSION_CUDA_GRAPH_CONDITIONAL_NODES_SUPPORTED__
        raise ImportError(
            f"""Driver supports cuda toolkit version \
{driver_version_major}.{driver_version_minor}, but the driver needs to support \
at least {required_version[0]},{required_version[1]}. Please update your cuda driver."""
        )


def skip_cuda_python_test_if_cuda_graphs_conditional_nodes_not_supported():
    """
    Helper method to skip pytest test case if cuda graph conditionals nodes are not supported.
    """
    try:
        check_cuda_python_cuda_graphs_conditional_nodes_supported()
    except (ImportError, ModuleNotFoundError, EnvironmentError) as e:
        import pytest

        pytest.skip(
            "Test using cuda graphs with conditional nodes is being skipped because "
            f"cuda graphs with conditional nodes aren't supported. Error message: {e}"
        )


@cuda_python_required
def assert_drv(err):
    """
    Throws an exception if the return value of a cuda-python call is not success.
    """
    if isinstance(err, cuda.CUresult):
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise NeMoCUDAPythonException("Cuda Error: {}".format(err))
    elif isinstance(err, nvrtc.nvrtcResult):
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise NeMoCUDAPythonException("Nvrtc Error: {}".format(err))
    elif isinstance(err, cudart.cudaError_t):
        if err != cudart.cudaError_t.cudaSuccess:
            raise NeMoCUDAPythonException("Cuda Runtime Error: {}".format(err))
    else:
        raise NeMoCUDAPythonException("Unknown error type: {}".format(err))


@cuda_python_required
def cu_call(f_call_out):
    """
    Makes calls to cuda-python's functions inside cuda.cuda more python by throwing an exception
    if they return a status which is not cudaSuccess
    """
    error, *others = f_call_out
    if error != cudart.cudaError_t.cudaSuccess:
        raise NeMoCUDAPythonException(f"CUDA failure! {error}")
    else:
        return tuple(others)


def create_conditional_node_mempool(device: torch.device) -> torch.cuda.MemPool:
    """
    Create a memory pool for capturing a CUDA graph that contains conditional nodes.

    Capture the graph inside ``use_conditional_node_mempool`` with this pool, and keep the pool for as long as the
    graph can be replayed. Allocations made while capturing the conditional node bodies then come from this pool
    instead of the default pool, where ``torch.cuda.empty_cache()`` can return them to the driver while the graph
    still uses them.
    """
    with torch.cuda.device(device):
        pool = torch.cuda.MemPool()
    _CONDITIONAL_NODE_MEMPOOLS.add(pool)
    return pool


_CONDITIONAL_NODE_MEMPOOLS: weakref.WeakSet[torch.cuda.MemPool] = weakref.WeakSet()
_CONDITIONAL_NODE_MEMPOOLS_INHERITED_BY_FORK: list[torch.cuda.MemPool] = []


def _keep_conditional_node_mempools_alive_in_forked_child() -> None:
    # A forked child cannot use CUDA: destroying a MemPool there, e.g. by its GC, aborts the process.
    # TODO(albertz): drop this once https://github.com/pytorch/pytorch/issues/208790 is fixed in our minimum torch.
    _CONDITIONAL_NODE_MEMPOOLS_INHERITED_BY_FORK.extend(_CONDITIONAL_NODE_MEMPOOLS)


if hasattr(os, "register_at_fork"):  # not available on Windows, which cannot fork
    os.register_at_fork(after_in_child=_keep_conditional_node_mempools_alive_in_forked_child)


def _torch_mempool_rejects_expandable_segments(torch_version: str) -> bool:
    """
    torch 2.7 raises on any allocation inside ``torch.cuda.use_mem_pool`` while expandable segments are enabled
    ("torch.cuda.MemPool doesn't currently support expandable_segments"). torch 2.8 narrowed the check to pools
    with a custom allocator.
    """
    return Version(torch_version).release[:2] < (2, 8)


_MEMPOOL_REJECTS_EXPANDABLE_SEGMENTS: bool = _torch_mempool_rejects_expandable_segments(torch.__version__)


@contextlib.contextmanager
def use_conditional_node_mempool(pool: torch.cuda.MemPool, device: torch.device) -> Iterator[None]:
    """
    Route the allocations made inside the block to ``pool``, which ``create_conditional_node_mempool`` returns.

    Use it as the innermost item of the ``with`` statement that captures the graph: on torch 2.7 the check above
    fires for every allocation made while a pool is active, including the parent graph's own. On torch < 2.8
    expandable segments are turned off for the duration of the block and restored afterwards, so the segments
    allocated meanwhile are regular ones, which ``MemPool`` accepts.
    """
    restore_settings: str | None = None
    if _MEMPOOL_REJECTS_EXPANDABLE_SEGMENTS:
        # torch 2.7 has no public getter for the allocator settings. The snapshot reports the live ones, including
        # settings applied at runtime, which the environment variable alone would miss.
        settings = torch.cuda.memory._snapshot()["allocator_settings"]
        if settings.get("expandable_segments", False):
            restore_settings = settings["PYTORCH_CUDA_ALLOC_CONF"]
            # Setting only expandable_segments:False would reset every other option to its default on torch 2.7.
            # Appending to the current settings keeps them, because later keys win.
            torch.cuda.memory._set_allocator_settings(restore_settings + ",expandable_segments:False")
    try:
        with torch.cuda.use_mem_pool(pool, device=device):
            yield
    finally:
        if restore_settings is not None:
            torch.cuda.memory._set_allocator_settings(restore_settings)


@contextlib.contextmanager
@cuda_python_required
def with_conditional_node(while_loop_kernel, while_loop_args, while_loop_conditional_handle, device):
    """
    Even though we add a conditional node only once, we need to
    capture the kernel that calls cudaGraphSetConditional() both
    before in the parent graph containing the while loop body graph
    and after the rest of the while loop body graph (because we need
    to decide both whether to enter the loop, and also whether to
    execute the next iteration of the loop).

    The body is captured on its own stream, so ``torch.cuda.graph`` does not route the body's allocations to
    the parent graph's private pool. Callers route them with ``create_conditional_node_mempool``.
    """
    # NB: depending on cuda-python version, cudaStreamGetCaptureInfo can return either 5 or 6 elements
    capture_status, _, graph, *_ = cu_call(
        cudart.cudaStreamGetCaptureInfo(torch.cuda.current_stream(device=device).cuda_stream)
    )
    assert capture_status == cudart.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive

    cuda.cuLaunchKernel(
        while_loop_kernel,
        1,
        1,
        1,
        1,
        1,
        1,
        0,
        torch.cuda.current_stream(device=device).cuda_stream,
        while_loop_args.ctypes.data,
        0,
    )

    # NB: depending on cuda-python version, cudaStreamGetCaptureInfo can return either 5 or 6 elements
    capture_status, _, graph, dependencies, *_ = cu_call(
        cudart.cudaStreamGetCaptureInfo(torch.cuda.current_stream(device=device).cuda_stream)
    )
    assert capture_status == cudart.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive

    driver_params = cuda.CUgraphNodeParams()
    driver_params.type = cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_CONDITIONAL
    driver_params.conditional.handle = while_loop_conditional_handle
    driver_params.conditional.type = cuda.CUgraphConditionalNodeType.CU_GRAPH_COND_TYPE_WHILE
    driver_params.conditional.size = 1
    if Version(cuda_python_version) == Version("12.3.0"):
        # Work around for https://github.com/NVIDIA/cuda-python/issues/55
        # Originally, cuda-python version 12.3.0 failed to allocate phGraph_out
        # on its own.
        # This bug is fixed in cuda-python version 12.4.0. In fact, we can
        # no longer write to phGraph_out in cuda-python 12.4.0, so we must
        # condition on the version number.
        driver_params.conditional.phGraph_out = [cuda.CUgraph()]
    (ctx,) = cu_call(cuda.cuCtxGetCurrent())
    driver_params.conditional.ctx = ctx

    # Use driver API here because of bug in cuda-python runtime API: https://github.com/NVIDIA/cuda-python/issues/55
    # TODO: Change call to this after fix goes in (and we bump minimum cuda-python version to 12.4.0):
    # node, = cu_call(cudart.cudaGraphAddNode(graph, dependencies, len(dependencies), driver_params))
    # CUDA 13 (cuda-python >= 13.0.0) adds an edgeData parameter to cuGraphAddNode and
    # cudaStreamUpdateCaptureDependencies; CUDA 12 does not accept it.
    _cuda13 = Version(cuda_python_version) >= Version("13.0.0")
    if _cuda13:
        (node,) = cu_call(cuda.cuGraphAddNode(graph, dependencies, None, len(dependencies), driver_params))
    else:
        (node,) = cu_call(cuda.cuGraphAddNode(graph, dependencies, len(dependencies), driver_params))
    body_graph = driver_params.conditional.phGraph_out[0]

    if _cuda13:
        cu_call(
            cudart.cudaStreamUpdateCaptureDependencies(
                torch.cuda.current_stream(device=device).cuda_stream,
                [node],
                None,
                1,
                cudart.cudaStreamUpdateCaptureDependenciesFlags.cudaStreamSetCaptureDependencies,
            )
        )
    else:
        cu_call(
            cudart.cudaStreamUpdateCaptureDependencies(
                torch.cuda.current_stream(device=device).cuda_stream,
                [node],
                1,
                cudart.cudaStreamUpdateCaptureDependenciesFlags.cudaStreamSetCaptureDependencies,
            )
        )
    body_stream = torch.cuda.Stream(device)
    previous_stream = torch.cuda.current_stream(device=device)
    body_capture_active = False
    cu_call(
        cudart.cudaStreamBeginCaptureToGraph(
            body_stream.cuda_stream,
            body_graph,
            None,
            None,
            0,
            cudart.cudaStreamCaptureMode.cudaStreamCaptureModeThreadLocal,
        )
    )
    body_capture_active = True

    try:
        torch.cuda.set_stream(body_stream)
        yield body_stream, body_graph

        cuda.cuLaunchKernel(
            while_loop_kernel, 1, 1, 1, 1, 1, 1, 0, body_stream.cuda_stream, while_loop_args.ctypes.data, 0
        )

        end_capture_out = cudart.cudaStreamEndCapture(body_stream.cuda_stream)
        body_capture_active = False
        cu_call(end_capture_out)
    finally:
        if body_capture_active:
            try:
                end_capture_out = cudart.cudaStreamEndCapture(body_stream.cuda_stream)
                body_capture_active = False
                cu_call(end_capture_out)
            except Exception:
                pass
        torch.cuda.set_stream(previous_stream)


@cuda_python_required
def run_nvrtc(kernel_string: str, kernel_name: bytes, program_name: bytes):
    """Compile a kernel and load it into the current CUDA context."""
    err, prog = nvrtc.nvrtcCreateProgram(str.encode(kernel_string), program_name, 0, [], [])
    assert_drv(err)
    try:
        err, module = _compile_and_load_module(prog)
        if err == cuda.CUresult.CUDA_ERROR_UNSUPPORTED_PTX_VERSION:
            # A newer NVRTC can emit PTX that the driver's JIT cannot read.
            major, minor = torch.cuda.get_device_capability()
            err, module = _compile_and_load_module(prog, arch=f"sm_{major}{minor}")
        assert_drv(err)
    finally:
        (cleanup_err,) = nvrtc.nvrtcDestroyProgram(prog)
    assert_drv(cleanup_err)

    err, kernel = cuda.cuModuleGetFunction(module, kernel_name)
    assert_drv(err)
    return kernel


def _compile_and_load_module(prog, arch: str | None = None):
    opts = [] if arch is None else [f"--gpu-architecture={arch}".encode()]
    (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    assert_drv(err)
    err, size = nvrtc.nvrtcGetProgramLogSize(prog)
    assert_drv(err)
    buf = bytearray(size)
    (err,) = nvrtc.nvrtcGetProgramLog(prog, buf)
    assert_drv(err)

    if arch is None:
        get_size, get_image = nvrtc.nvrtcGetPTXSize, nvrtc.nvrtcGetPTX
    else:
        get_size, get_image = nvrtc.nvrtcGetCUBINSize, nvrtc.nvrtcGetCUBIN
    err, size = get_size(prog)
    assert_drv(err)
    image = bytearray(size)
    (err,) = get_image(prog, image)
    assert_drv(err)
    return cuda.cuModuleLoadData(np.frombuffer(image, dtype=np.uint8).ctypes.data)
