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

import ctypes
import enum
import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nemo.core.utils import cuda_python_utils


class _DummyNvrtcResult(enum.IntEnum):
    NVRTC_SUCCESS = 0


class _DummyCudaResult(enum.IntEnum):
    CUDA_SUCCESS = 0
    CUDA_ERROR_INVALID_PTX = 218
    CUDA_ERROR_UNSUPPORTED_PTX_VERSION = 222


@pytest.mark.unit
@pytest.mark.parametrize("ptx_result", list(_DummyCudaResult), ids=lambda result: result.name)
def test_run_nvrtc(monkeypatch, ptx_result):
    """Only a PTX version mismatch should retry with a binary for the current device."""
    success = _DummyNvrtcResult.NVRTC_SUCCESS
    compile_program = Mock(return_value=(success,))
    get_log = Mock(side_effect=_write_buffer(b"\0"))
    nvrtc = SimpleNamespace(
        nvrtcResult=_DummyNvrtcResult,
        nvrtcCreateProgram=Mock(return_value=(success, "prog")),
        nvrtcCompileProgram=compile_program,
        nvrtcGetProgramLogSize=Mock(return_value=(success, 1)),
        nvrtcGetProgramLog=get_log,
        nvrtcGetPTXSize=Mock(return_value=(success, 4)),
        nvrtcGetPTX=_write_buffer(b"ptx\0"),
        nvrtcGetCUBINSize=Mock(return_value=(success, 4)),
        nvrtcGetCUBIN=_write_buffer(b"c\0ub"),
        nvrtcDestroyProgram=Mock(return_value=(success,)),
    )
    images = []

    def load_module(ptr):
        image = ctypes.string_at(ptr, 4)
        images.append(image)
        if image == b"ptx\0":
            return ptx_result, "module"
        assert image == b"c\0ub"
        return _DummyCudaResult.CUDA_SUCCESS, "module"

    driver = SimpleNamespace(
        CUresult=_DummyCudaResult,
        cuModuleLoadData=load_module,
        cuModuleGetFunction=Mock(return_value=(_DummyCudaResult.CUDA_SUCCESS, "kernel")),
    )
    monkeypatch.setattr(cuda_python_utils, "nvrtc", nvrtc, raising=False)
    monkeypatch.setattr(cuda_python_utils, "cuda", driver, raising=False)
    monkeypatch.setattr(cuda_python_utils.torch.cuda, "get_device_capability", lambda: (10, 3))
    # Exercise the loader on CPU builds where the optional cuda-python guard raises on entry.
    monkeypatch.setattr(cuda_python_utils, "assert_drv", inspect.unwrap(cuda_python_utils.assert_drv))
    run_nvrtc = inspect.unwrap(cuda_python_utils.run_nvrtc)

    if ptx_result == _DummyCudaResult.CUDA_ERROR_INVALID_PTX:
        with pytest.raises(cuda_python_utils.NeMoCUDAPythonException):
            run_nvrtc("kernel", b"kernel_name", b"kernel")
    else:
        assert run_nvrtc("kernel", b"kernel_name", b"kernel") == "kernel"

    assert get_log.called
    nvrtc.nvrtcDestroyProgram.assert_called_once_with("prog")
    if ptx_result == _DummyCudaResult.CUDA_ERROR_UNSUPPORTED_PTX_VERSION:
        assert images == [b"ptx\0", b"c\0ub"]
        assert compile_program.call_args.args[2] == [b"--gpu-architecture=sm_103"]
    else:
        assert images == [b"ptx\0"]


def _write_buffer(data):
    def write(_prog, buf):
        assert isinstance(buf, (bytearray, memoryview))
        assert len(buf) == len(data)
        buf[:] = data
        return (_DummyNvrtcResult.NVRTC_SUCCESS,)

    return write
