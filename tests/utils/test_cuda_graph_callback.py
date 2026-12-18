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
from collections import OrderedDict
from types import MethodType, SimpleNamespace

import pytest
import torch
import torch._dynamo
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.loops.training_epoch_loop import _TrainingEpochLoop
from lightning.pytorch.utilities import CombinedLoader
from lightning.pytorch.utilities.compile import from_compiled
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, TensorDataset

from nemo.utils.callbacks import cuda_graph as cuda_graph_module
from nemo.utils.callbacks.cuda_graph import CUDAGraphCallback, CUDAGraphState, get_training_step


class _Module(LightningModule):
    def training_step(self, batch, batch_idx):
        return {"loss": batch.sum() + batch_idx}


class _RecordingModule(LightningModule):
    """Records the batch index that its step and a decorator of the step receive."""

    def __init__(self):
        super().__init__()
        self.step_indices = []
        self.decorator_indices = []


class _FitModule(LightningModule):
    """Counts the calls of its step, which returns the given keys."""

    def __init__(self, keys):
        super().__init__()
        self.linear = torch.nn.Linear(3, 3)
        self.keys = keys
        self.calls = 0

    def training_step(self, batch, batch_idx):
        self.calls += 1
        loss = (self.linear(batch[0]) - batch[0]).square().mean()
        return {key: loss if key == "loss" else loss.detach() * 2 for key in self.keys}

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def _indexed(self, batch, batch_idx):
    self.step_indices.append(batch_idx)
    return {"loss": batch.sum()}


def _batch_only(self, batch):
    self.step_indices.append(None)
    return {"loss": batch.sum()}


def _forwards(step):
    @functools.wraps(step)
    def wrapper(*args, **kwargs):
        return step(*args, **kwargs)

    return wrapper


def _forwards_named(step):
    @functools.wraps(step)
    def wrapper(self, batch, *args, **kwargs):
        return step(self, batch, *args, **kwargs)

    return wrapper


def _consumes_index(step):
    @functools.wraps(step)
    def wrapper(self, batch, batch_idx):
        self.decorator_indices.append(batch_idx)
        return step(self, batch)

    return wrapper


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
    @pytest.fixture(autouse=True)
    def _isolate_distributed_state(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # These host-only patch tests do not use the process group left by other tests.
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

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
    @pytest.mark.run_only_on('GPU')
    def test_every_fit_captures_its_own_module(self, monkeypatch):
        monkeypatch.setenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        # a fit that raises skips the callback's teardown: restore what its setup replaces
        for owner, name in (
            (torch.autocast, "__init__"),
            (DistributedDataParallel, "__init__"),
            (LightningModule, "_LightningModule__to_tensor"),
        ):
            monkeypatch.setattr(owner, name, getattr(owner, name))
        with monkeypatch.context() as patch:
            # an earlier test of the session may have left a process group, which the constructor refuses
            patch.setattr(torch.distributed, "is_initialized", lambda: False)
            callback = CUDAGraphCallback(capture_iteration=12)
        for keys in (("loss",), ("loss", "twice")):
            module = _FitModule(keys)
            trainer = Trainer(
                accelerator="gpu",
                devices=1,
                max_steps=15,
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                callbacks=[callback],
            )
            trainer.fit(module, DataLoader(TensorDataset(torch.ones(30, 3)), batch_size=2))
            assert module.calls == 13  # 12 eager steps and the capture; the last two steps are replays
            assert set(callback.state.output) == set(keys)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "step, compiled, step_index, decorator_indices",
        [
            pytest.param(_indexed, False, 3, [], id="indexed"),
            pytest.param(_batch_only, False, None, [], id="batch-only"),
            pytest.param(_forwards(_batch_only), False, None, [], id="forwarded"),
            pytest.param(_forwards(_forwards(_batch_only)), False, None, [], id="forwarded-twice"),
            pytest.param(_forwards_named(_batch_only), False, None, [], id="forwarded-named-batch"),
            pytest.param(_forwards(_forwards_named(_batch_only)), False, None, [], id="forwarded-twice-named-batch"),
            pytest.param(_forwards(_forwards(_indexed)), False, 3, [], id="forwarded-twice-indexed"),
            pytest.param(_batch_only, True, None, [], id="compiled"),
            pytest.param(_forwards(_batch_only), True, None, [], id="compiled-forwarded"),
            pytest.param(_indexed, True, 3, [], id="compiled-indexed"),
            pytest.param(_consumes_index(_batch_only), False, None, [3], id="index-consumed"),
            pytest.param(_forwards(_consumes_index(_batch_only)), False, None, [3], id="forwarded-index-consumed"),
            pytest.param(_consumes_index(_batch_only), True, None, [3], id="compiled-index-consumed"),
        ],
    )
    def test_lightning_passes_the_batch_index_only_where_it_is_taken(
        self, monkeypatch, step, compiled, step_index, decorator_indices
    ):
        """Forwarding wrappers keep a batch-only step working; a decorator that takes the index gets it."""
        monkeypatch.setenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        # the static-buffer loader and the output copy need CUDA; the arguments Lightning builds do not
        monkeypatch.setattr(cuda_graph_module, "StaticBufferLoader", lambda loader: loader)
        monkeypatch.setattr(cuda_graph_module, "struct_copy_one", _copy_on_the_host)
        module = type("_StepModule", (_RecordingModule,), {"training_step": step})()
        if compiled:
            # the module as ``Trainer.fit`` prepares a compiled one: its steps wrapped by Dynamo
            module = from_compiled(torch.compile(module, backend="eager"))
        loader = DataLoader(TensorDataset(torch.zeros(2, 1)), batch_size=1)
        fit_loop = SimpleNamespace(_combined_loader=CombinedLoader(loader), _data_fetcher=_Fetcher())
        trainer = SimpleNamespace(fit_loop=fit_loop, optimizers=[], lr_scheduler_configs=[], lightning_module=module)
        original = module.training_step
        callback = CUDAGraphCallback(capture_iteration=12)
        torch._dynamo.reset()
        callback.on_train_start(trainer, module)
        try:
            # the arguments of the step as the training loop builds and passes them
            kwargs = _TrainingEpochLoop._build_kwargs(
                SimpleNamespace(trainer=trainer), OrderedDict(), torch.ones(2), 3
            )
            assert float(module.training_step(*kwargs.values())["loss"]) == 2.0
            assert callback.state.output is not None
        finally:
            callback.on_train_end(trainer, module)
            torch._dynamo.reset()
        assert module.step_indices == [step_index]
        assert module.decorator_indices == decorator_indices
        assert module.training_step == original
        assert fit_loop._combined_loader._iterables is loader
