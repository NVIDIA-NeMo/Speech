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

import functools
import inspect
from types import MethodType, SimpleNamespace

import pytest
import torch
import torch._dynamo
from lightning.pytorch import LightningModule
from lightning.pytorch.utilities import CombinedLoader
from lightning.pytorch.utilities.compile import from_compiled
from lightning.pytorch.utilities.signature_utils import is_param_in_hook_signature
from torch.utils.data import DataLoader, TensorDataset

from nemo.utils.callbacks import cuda_graph as cuda_graph_module
from nemo.utils.callbacks.cuda_graph import CUDAGraphCallback, CUDAGraphState, get_training_step


class _Module(LightningModule):
    def training_step(self, batch, batch_idx):
        return {"loss": batch.sum() + batch_idx}


class _BatchOnlyModule(LightningModule):
    def training_step(self, batch):
        return {"loss": batch.sum()}


def _decorated(step):
    @functools.wraps(step)
    def wrapper(*args, **kwargs):
        return step(*args, **kwargs)

    return wrapper


class _DecoratedBatchOnlyModule(LightningModule):
    @_decorated
    def training_step(self, batch):
        return {"loss": batch.sum()}


class _TwiceDecoratedBatchOnlyModule(LightningModule):
    @_decorated
    @_decorated
    def training_step(self, batch):
        return {"loss": batch.sum()}


def _compiled_batch_only_module():
    """The module as ``Trainer.fit`` prepares a compiled one: its steps wrapped by Dynamo."""
    return from_compiled(torch.compile(_BatchOnlyModule(), backend="eager"))


def _copy_on_the_host(src):
    """``struct_copy_one`` for a CPU test of the wrapper: the callback's copy moves the step output to CUDA."""
    return {key: value.clone() for key, value in src.items()}


class _Fetcher:
    """The two calls of the trainer's data fetcher that the callback makes."""

    def setup(self, combined_loader):
        """Nothing to prepare."""

    def __iter__(self):
        return iter(())


class TestCUDAGraphCallbackPatches:
    @pytest.mark.unit
    def test_autocast_replacement_keeps_the_signature_and_compiles_autocast_scopes(self, monkeypatch):
        """The replacement installed by ``setup`` keeps the original parameters, which Dynamo binds against."""
        monkeypatch.setenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")  # the constructor sets it for the process
        original = torch.autocast.__init__
        callback = CUDAGraphCallback(capture_iteration=12)
        callback.setup(trainer=None, pl_module=None, stage="fit")
        torch._dynamo.reset()
        try:
            assert torch.autocast.__init__ is not original
            assert list(inspect.signature(torch.autocast.__init__).parameters) == list(
                inspect.signature(original).parameters
            )
            with torch.autocast("cpu", dtype=torch.bfloat16):
                assert torch.is_autocast_cache_enabled() is False
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
                assert torch.is_autocast_cache_enabled() is True

            def step(x):
                with torch.autocast(device_type="cpu", enabled=False):
                    y = x.float() * 2
                return y + 1

            # the eager backend: the binding of the scope's arguments is Dynamo's, no kernel is generated
            out = torch.compile(step, backend="eager", fullgraph=True)(torch.ones(4))
            torch.testing.assert_close(out, torch.full((4,), 3.0))
        finally:
            callback.teardown(trainer=None, pl_module=None, stage="fit")
            torch._dynamo.reset()
        assert torch.autocast.__init__ is original

    @pytest.mark.unit
    def test_training_step_wrapper_forwards_the_batch_index(self, monkeypatch):
        monkeypatch.setattr(cuda_graph_module, "struct_copy_one", _copy_on_the_host)
        module = _Module()
        module.__orig_training_step__ = module.training_step
        module.training_step = MethodType(get_training_step(CUDAGraphState(capture_iteration=12)), module)
        assert float(module.training_step(torch.ones(2), 3)["loss"]) == 5.0

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "make_module, parameters, step_args, loss",
        [
            (_Module, ["batch", "batch_idx"], (torch.ones(2), 3), 5.0),
            (_BatchOnlyModule, ["batch"], (torch.ones(2),), 2.0),
            (_DecoratedBatchOnlyModule, ["batch"], (torch.ones(2),), 2.0),
            # Lightning reads the inner decorator here and passes the index, with or without the callback
            (_TwiceDecoratedBatchOnlyModule, ["batch"], (torch.ones(2),), 2.0),
            (_compiled_batch_only_module, ["batch"], (torch.ones(2),), 2.0),
        ],
    )
    def test_wrapped_training_step_keeps_the_signature_lightning_reads(
        self, monkeypatch, make_module, parameters, step_args, loss
    ):
        """Lightning decides on the batch index as it does without the callback."""
        monkeypatch.setenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        # the static-buffer loader and the output copy need CUDA; the signature and the forwarding do not
        monkeypatch.setattr(cuda_graph_module, "StaticBufferLoader", lambda loader: loader)
        monkeypatch.setattr(cuda_graph_module, "struct_copy_one", _copy_on_the_host)
        module = make_module()
        loader = DataLoader(TensorDataset(torch.zeros(2, 1)), batch_size=1)
        fit_loop = SimpleNamespace(_combined_loader=CombinedLoader(loader), _data_fetcher=_Fetcher())
        trainer = SimpleNamespace(fit_loop=fit_loop, optimizers=[], lr_scheduler_configs=[])
        original = module.training_step
        takes_index = is_param_in_hook_signature(original, "batch_idx", min_args=2)
        callback = CUDAGraphCallback(capture_iteration=12)
        callback.on_train_start(trainer, module)
        try:
            assert is_param_in_hook_signature(module.training_step, "batch_idx", min_args=2) is takes_index
            assert list(inspect.signature(module.training_step).parameters) == parameters
            assert float(module.training_step(*step_args)["loss"]) == loss
        finally:
            callback.on_train_end(trainer, module)
        assert module.training_step == original
        assert fit_loop._combined_loader._iterables is loader
