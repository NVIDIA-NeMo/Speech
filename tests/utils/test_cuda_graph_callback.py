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
import gc
import inspect
from collections import OrderedDict
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch
import torch._dynamo
import torch.nn.functional as F
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.loops.training_epoch_loop import _TrainingEpochLoop
from lightning.pytorch.utilities import CombinedLoader
from lightning.pytorch.utilities.compile import from_compiled
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nemo.core.classes.modelPT import ModelPT
from nemo.utils.callbacks import cuda_graph as cuda_graph_module
from nemo.utils.callbacks.cuda_graph import (
    CUDAGraphCallback,
    CUDAGraphState,
    get_compiled_training_loss,
    get_lr,
    get_optimizer_step,
    get_training_step,
    struct_copy_two,
)

CAPTURE_ITERATION = 12
STEPS = 18


@pytest.fixture(autouse=True)
def _no_process_group(monkeypatch):
    """Another test of the session may have left a process group, which the callback refuses; no test here uses DDP."""
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)


class _Module(LightningModule):
    def training_step(self, batch, batch_idx):
        return {"loss": batch.sum() + batch_idx}


class _RecordingModule(LightningModule):
    """Records the batch index that its step and a decorator of the step receive."""

    def __init__(self):
        super().__init__()
        self.step_indices = []
        self.decorator_indices = []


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


class _Graph:
    """Stands in for ``torch.cuda.CUDAGraph`` on the CPU."""

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def replay(self):
        pass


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

    @pytest.mark.unit
    def test_train_end_releases_the_graph(self, monkeypatch):
        monkeypatch.setenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        monkeypatch.setattr(cuda_graph_module, "StaticBufferLoader", lambda loader: loader)
        module = _Module()
        loader = DataLoader(TensorDataset(torch.zeros(2, 1)), batch_size=1)
        fit_loop = SimpleNamespace(_combined_loader=CombinedLoader(loader), _data_fetcher=_Fetcher())
        trainer = SimpleNamespace(fit_loop=fit_loop, optimizers=[], lr_scheduler_configs=[], lightning_module=module)
        callback = CUDAGraphCallback(capture_iteration=12)
        graph = _Graph()
        callback.state.graph = graph
        callback.on_train_start(trainer, module)
        callback.on_train_end(trainer, module)
        assert graph.resets == 1
        assert callback.state.graph is None


class _LossModel(ModelPT):
    """A small regression model whose ``training_step`` runs through ``training_loss``."""

    def __init__(self, dropout: float = 0.0, lr: float = 0.1):
        super().__init__(OmegaConf.create({}))
        self.net = nn.Sequential(nn.Linear(7, 13), nn.ReLU(), nn.Dropout(dropout), nn.Linear(13, 3))
        self.lr = lr
        self.losses = []

    def training_loss(self, batch):
        features, targets = batch
        outputs = self.net(features)
        return F.mse_loss(outputs, targets), {"output_norm": outputs.norm()}

    def training_step(self, batch, batch_idx):
        loss, logs = self.training_loss(batch)
        return {"loss": loss, "log": logs}

    def on_train_batch_end(self, outputs, batch, batch_idx):
        self.losses.append(float(outputs["loss"]))

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=self.lr)

    def list_available_models(self):
        return []

    def setup_training_data(self, train_data_config):
        pass

    def setup_validation_data(self, val_data_config):
        pass


class _BranchingModel(_LossModel):
    def training_loss(self, batch):
        loss, logs = super().training_loss(batch)
        if loss > 1:
            loss = loss * 2
        return loss, logs


class _ScaledModel(_LossModel):
    scale = 1

    def training_loss(self, batch):
        loss, logs = super().training_loss(batch)
        return loss * self.scale, logs


class _Float32OperationModel(_LossModel):
    """A float32 matrix product in an autocast-disabled block of ``training_loss``."""

    def training_loss(self, batch):
        features, targets = batch
        with torch.autocast("cuda", enabled=False):
            weight = self.net[-1].weight
            outputs = self.net(features) @ weight @ weight.T
        return F.mse_loss(outputs, targets), {}


class _NoLossModel(_LossModel):
    training_loss = ModelPT.training_loss


class _ManualOptimizationModel(_LossModel):
    def __init__(self):
        super().__init__()
        self.automatic_optimization = False


class _FailingStepsModel(_LossModel):
    """The step at index 1 does not call ``training_loss``, the step at index 2 raises after calling it."""

    def training_step(self, batch, batch_idx):
        if batch_idx == 1:
            features, targets = batch
            return {"loss": F.mse_loss(self.net(features), targets)}
        output = super().training_step(batch, batch_idx)
        if batch_idx == 2:
            raise ValueError("step failed")
        return output


def _fit(model: ModelPT, compile_step: str | None, same_batches: bool = False, precision: str = "32-true") -> None:
    """Train for ``STEPS`` iterations on one GPU; with ``compile_step`` the last ones replay the captured graph."""
    generator = torch.Generator().manual_seed(0)
    features, targets = torch.randn(STEPS * 4, 7, generator=generator), torch.randn(STEPS * 4, 3, generator=generator)
    if same_batches:
        features, targets = features[:4].repeat(STEPS, 1), targets[:4].repeat(STEPS, 1)
    callbacks = [] if compile_step is None else [CUDAGraphCallback(CAPTURE_ITERATION, compile_step=compile_step)]
    trainer = Trainer(
        accelerator="gpu",
        devices=1,
        max_steps=STEPS,
        precision=precision,
        callbacks=callbacks,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    torch._dynamo.reset()
    try:
        trainer.fit(model, DataLoader(TensorDataset(features, targets), batch_size=4))
    finally:
        torch._dynamo.reset()


@pytest.mark.skipif(
    not hasattr(torch._functorch.config, "backward_pass_autocast"), reason="compile_step needs PyTorch 2.9 or newer"
)
class TestCUDAGraphCallbackCompiledStep:
    @pytest.mark.unit
    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"capture_iteration": CAPTURE_ITERATION, "compile_step": "inductor"}, "compile_step must be None or"),
            ({"compile_step": "torch_compile"}, "needs a capture_iteration"),
        ],
    )
    def test_unsupported_arguments_raise_at_construction(self, monkeypatch, kwargs, message):
        monkeypatch.setenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        with pytest.raises(ValueError, match=message):
            CUDAGraphCallback(**kwargs)

    @pytest.mark.unit
    def test_torch_without_the_backward_autocast_setting_raises_at_construction(self, monkeypatch):
        monkeypatch.setenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        monkeypatch.setattr(torch._functorch, "config", SimpleNamespace())
        with pytest.raises(RuntimeError, match="needs PyTorch 2.9 or newer"):
            CUDAGraphCallback(CAPTURE_ITERATION, compile_step="torch_compile")
        CUDAGraphCallback(CAPTURE_ITERATION)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "module, error, message",
        [
            (_Module, TypeError, "_Module is not a ModelPT"),
            (_NoLossModel, NotImplementedError, "_NoLossModel does not implement training_loss"),
            (_ManualOptimizationModel, NotImplementedError, "_ManualOptimizationModel optimizes manually"),
        ],
    )
    def test_unsupported_module_raises_before_patching(self, monkeypatch, module, error, message):
        monkeypatch.setenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        original = torch.autocast.__init__
        callback = CUDAGraphCallback(CAPTURE_ITERATION, compile_step="torch_compile")
        with pytest.raises(error, match=message):
            callback.setup(trainer=None, pl_module=module(), stage="fit")
        assert torch.autocast.__init__ is original

    @pytest.mark.unit
    def test_default_training_loss_raises(self):
        with pytest.raises(NotImplementedError, match="_NoLossModel does not implement training_loss"):
            _NoLossModel().training_loss(None)

    @pytest.mark.unit
    def test_graph_break_in_training_loss_raises(self):
        """A graph break is an error, not a step that runs partly eager."""
        compiled = get_compiled_training_loss(CUDAGraphState(in_training_step=True), _BranchingModel())
        torch._dynamo.reset()
        try:
            with pytest.raises(torch._dynamo.exc.Unsupported):
                compiled((torch.randn(4, 7), torch.randn(4, 3)))
        finally:
            torch._dynamo.reset()

    @pytest.mark.unit
    def test_training_loss_outside_the_training_step_is_not_compiled(self):
        """A validation step may share ``training_loss``; its batches change shape."""
        model = _BranchingModel()
        state = CUDAGraphState()
        batch = (torch.randn(5, 7), torch.randn(5, 3))
        torch.testing.assert_close(get_compiled_training_loss(state, model)(batch), model.training_loss(batch))
        assert state.compiled_calls == 0

    @pytest.mark.run_only_on('GPU')
    def test_step_that_recompiles_in_every_iteration_raises(self):
        """Dynamo's recompile limit is an error too, the step never continues eagerly."""
        model = _ScaledModel().cuda()
        compiled = get_compiled_training_loss(CUDAGraphState(in_training_step=True), model)
        batch = (torch.randn(4, 7, device="cuda"), torch.randn(4, 3, device="cuda"))
        torch._dynamo.reset()
        try:
            with torch._dynamo.config.patch(recompile_limit=2):
                with pytest.raises(torch._dynamo.exc.FailOnRecompileLimitHit):
                    for scale in range(1, 2 * torch._dynamo.config.recompile_limit + 1):
                        model.scale = scale
                        compiled(batch)
        finally:
            torch._dynamo.reset()

    @pytest.mark.run_only_on('GPU')
    def test_training_loss_is_compiled_inside_the_training_step_only(self):
        """Through the training-step wrapper, without a fit: a fit that raises leaves the callback's patches."""
        model = _FailingStepsModel().cuda()
        state = CUDAGraphState(capture_iteration=CAPTURE_ITERATION, compile_step="torch_compile")
        model.__orig_training_step__ = model.training_step
        model.training_step = MethodType(get_training_step(state), model)
        model.training_loss = get_compiled_training_loss(state, model)
        batch = (torch.randn(4, 7, device="cuda"), torch.randn(4, 3, device="cuda"))
        other_shape = (torch.randn(5, 7, device="cuda"), torch.randn(5, 3, device="cuda"))
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        try:
            model.training_step(batch, 0)
            assert state.compiled_calls == 1
            model.training_loss(other_shape)
            with pytest.raises(RuntimeError, match="_FailingStepsModel does not call training_loss"):
                model.training_step(batch, 1)
            with pytest.raises(ValueError, match="step failed"):
                model.training_step(batch, 2)
            model.training_loss(other_shape)
            assert state.compiled_calls == 2
            assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == 1
        finally:
            torch._dynamo.reset()

    @pytest.mark.run_only_on('GPU')
    def test_every_batch_shape_is_its_own_static_graph(self):
        model = _LossModel().cuda()
        compiled = get_compiled_training_loss(CUDAGraphState(in_training_step=True), model)
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        try:
            for rows in (4, 5, 6):
                compiled((torch.randn(rows, 7, device="cuda"), torch.randn(rows, 3, device="cuda")))
            assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == 3
        finally:
            torch._dynamo.reset()

    @pytest.mark.run_only_on('GPU')
    def test_compiled_training_loss_is_one_graph_with_the_eager_loss_and_gradients(self):
        torch.manual_seed(0)
        model = _LossModel().cuda()
        batch = (torch.randn(4, 7, device="cuda"), torch.randn(4, 3, device="cuda"))
        loss, logs = model.training_loss(batch)
        gradients = torch.autograd.grad(loss, list(model.parameters()))
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        try:
            compiled = get_compiled_training_loss(CUDAGraphState(in_training_step=True), model)
            compiled(batch)
            compiled_loss, compiled_logs = compiled(batch=batch)
            compiled_gradients = torch.autograd.grad(compiled_loss, list(model.parameters()))
            assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == 1
            assert not torch._dynamo.utils.counters["graph_break"]
        finally:
            torch._dynamo.reset()
        torch.testing.assert_close(compiled_loss, loss)
        torch.testing.assert_close(compiled_logs, logs)
        torch.testing.assert_close(compiled_gradients, gradients)

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_compiled_backward_runs_outside_of_autocast_as_the_eager_backward(self, dtype):
        """Under mixed precision the backward of a float32 operation stays in float32."""
        torch.manual_seed(0)
        model = _Float32OperationModel().cuda()
        batch = (torch.randn(4, 7, device="cuda"), torch.randn(4, 3, device="cuda"))
        with torch.autocast("cuda", dtype=dtype):
            loss, _ = model.training_loss(batch)
        gradients = torch.autograd.grad(loss, list(model.parameters()))
        torch._dynamo.reset()
        try:
            compiled = get_compiled_training_loss(CUDAGraphState(in_training_step=True), model)
            with torch.autocast("cuda", dtype=dtype):
                compiled_loss, _ = compiled(batch)
            compiled_gradients = torch.autograd.grad(compiled_loss, list(model.parameters()))
        finally:
            torch._dynamo.reset()
        for compiled_gradient, gradient in zip(compiled_gradients, gradients):
            assert (compiled_gradient - gradient).norm() <= 1e-5 * gradient.norm()

    @pytest.mark.run_only_on('GPU')
    def test_captured_compiled_step_trains_as_the_eager_step(self):
        torch.manual_seed(0)
        eager = _LossModel()
        compiled = _LossModel()
        compiled.load_state_dict(eager.state_dict())
        _fit(eager, None)
        _fit(compiled, "torch_compile")
        assert len(compiled.losses) == STEPS
        torch.testing.assert_close(torch.tensor(compiled.losses), torch.tensor(eager.losses), rtol=1e-4, atol=1e-6)
        for parameter, reference in zip(compiled.parameters(), eager.parameters()):
            torch.testing.assert_close(parameter, reference, rtol=1e-4, atol=1e-6)
        assert compiled.training_loss.__func__ is _LossModel.training_loss

    @pytest.mark.run_only_on('GPU')
    def test_captured_compiled_step_trains_as_the_eager_step_under_mixed_precision(self):
        """Lightning runs the backward outside of its autocast scope; so does the compiled step."""
        torch.manual_seed(0)
        eager = _Float32OperationModel()
        compiled = _Float32OperationModel()
        compiled.load_state_dict(eager.state_dict())
        _fit(eager, None, precision="bf16-mixed")
        _fit(compiled, "torch_compile", precision="bf16-mixed")
        for parameter, reference in zip(compiled.parameters(), eager.parameters()):
            assert (parameter - reference).norm() <= 1e-5 * reference.norm()

    @pytest.mark.run_only_on('GPU')
    def test_replays_of_the_captured_compiled_step_draw_new_dropout_masks(self):
        torch.manual_seed(0)
        model = _LossModel(dropout=0.5, lr=0.0)
        _fit(model, "torch_compile", same_batches=True)
        replayed = model.losses[CAPTURE_ITERATION + 1 :]
        assert len(set(replayed)) == len(replayed)


class _TupleBatchModel(LightningModule):
    """A model whose training step consumes tuple batches and emits a tuple entry in outputs."""

    def __init__(self, lr: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, 13), nn.ReLU(), nn.Linear(13, 3))
        self.lr = lr
        self.losses = []

    def training_step(self, batch, batch_idx):
        features, targets = batch
        outputs = self.net(features)
        loss = F.mse_loss(outputs, targets)
        return {"loss": loss, "extra": (outputs.norm(), "tag")}

    def on_train_batch_end(self, outputs, batch, batch_idx):
        self.losses.append(float(outputs["loss"]))

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=self.lr)


class _ScheduledLRModel(_LossModel):
    """A model with configurable LR scheduler mode and capturable AdamW."""

    def __init__(self, lr: float = 0.05, schedule: str = "cosine_step"):
        super().__init__(lr=lr)
        self.schedule = schedule
        self.recorded_lrs = []

    def on_train_batch_end(self, outputs, batch, batch_idx):
        super().on_train_batch_end(outputs, batch, batch_idx)
        lr = self.trainer.optimizers[0].param_groups[0]["lr"]
        self.recorded_lrs.append(float(lr))

    def configure_optimizers(self):
        if self.schedule == "cpu_tensor_lr":
            optimizer = torch.optim.AdamW(self.parameters(), lr=torch.tensor(self.lr), capturable=True)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS, eta_min=1e-4)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, capturable=True)
        if self.schedule == "cosine_step":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS, eta_min=1e-4)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
        if self.schedule == "step_epoch":
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.1)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}
        if self.schedule == "sequential_step":
            # Milestone at 14 fires after CAPTURE_ITERATION=12 so the transition runs under replay.
            first = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.5, total_iters=14)
            second = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS - 14, eta_min=1e-4)
            scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [first, second], milestones=[14])
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
        raise ValueError(f"Unknown schedule: {self.schedule}")


class _TupleDataset(torch.utils.data.Dataset):
    def __init__(self, features, targets):
        self.features = features
        self.targets = targets

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]


def _tuple_collate(samples):
    xs, ys = zip(*samples)
    return (torch.stack(xs), torch.stack(ys))


class TestCUDAGraphStaticBuffersAndLR:
    @pytest.mark.unit
    def test_struct_copy_two_supports_tuples_and_nested_containers(self):
        tgt = (
            torch.zeros(2, 3),
            {"x": [torch.zeros(2), 1]},
            "meta",
            float("nan"),
            np.int64(7),
            np.float32("nan"),
            10**400,
        )
        src = (
            torch.ones(2, 3),
            {"x": [torch.full((2,), 5.0), 9]},
            "meta",
            float("nan"),
            np.int64(7),
            np.float32("nan"),
            10**400,
        )
        struct_copy_two(tgt, src)
        torch.testing.assert_close(tgt[0], torch.ones(2, 3))
        torch.testing.assert_close(tgt[1]["x"][0], torch.full((2,), 5.0))
        assert tgt[1]["x"][1] == 9

    @pytest.mark.unit
    def test_struct_copy_two_rejects_changed_non_tensor_tuple_element(self):
        tgt = (torch.zeros(2), "a")
        with pytest.raises(ValueError, match="tuple element 1 is non-tensor and changed"):
            struct_copy_two(tgt, (torch.ones(2), "b"))
        with pytest.raises(ValueError, match="tuple element 1 is non-tensor and changed"):
            struct_copy_two((torch.zeros(2), 1), (torch.ones(2), True))

    @pytest.mark.unit
    def test_struct_copy_two_rejects_shape_and_dtype_mismatch_without_broadcasting(self):
        tgt = torch.zeros(4, 3, dtype=torch.float32)
        # (1, 3) would silently broadcast into (4, 3) without an explicit shape check.
        with pytest.raises(ValueError, match="Static buffer tensor mismatch"):
            struct_copy_two(tgt, torch.ones(1, 3, dtype=torch.float32))
        with pytest.raises(ValueError, match="Static buffer tensor mismatch"):
            struct_copy_two(tgt, torch.ones(4, 3, dtype=torch.float16))

    @pytest.mark.unit
    def test_struct_copy_two_rejects_container_and_slot_type_mismatches(self):
        with pytest.raises(ValueError, match="tuple mismatch"):
            struct_copy_two((torch.zeros(2),), (torch.ones(2), torch.ones(2)))
        with pytest.raises(ValueError, match="list mismatch"):
            struct_copy_two([torch.zeros(2)], [torch.ones(2), torch.ones(2)])
        with pytest.raises(ValueError, match="dict keys mismatch"):
            struct_copy_two({"a": torch.zeros(2)}, {"b": torch.ones(2)})
        with pytest.raises(TypeError, match="Static buffer expected list, got tuple"):
            struct_copy_two([torch.zeros(2)], (torch.ones(2),))
        # Never drop a static tensor or container reference by overwriting it with None.
        with pytest.raises(TypeError, match="tuple element 0 expected Tensor, got NoneType"):
            struct_copy_two((torch.zeros(2),), (None,))
        with pytest.raises(TypeError, match="list element 0 expected Tensor, got NoneType"):
            struct_copy_two([torch.zeros(2)], [None])
        with pytest.raises(TypeError, match="dict entry .* expected Tensor, got NoneType"):
            struct_copy_two({"a": torch.zeros(2)}, {"a": None})
        with pytest.raises(TypeError, match="dict entry .* expected list, got NoneType"):
            struct_copy_two({"b": [torch.zeros(2)]}, {"b": None})

    @pytest.mark.unit
    def test_get_lr_handles_float_and_tensor_schedulers_and_rejects_group_change(self):
        p0 = nn.Parameter(torch.randn(3))
        optimizer = torch.optim.SGD([{"params": [p0], "lr": 0.1}, {"params": [], "lr": 0.05}])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=0.01)
        scheduler.__orig_get_lr__ = scheduler.get_lr
        scheduler.get_lr = MethodType(get_lr, scheduler)
        optimizer.step()
        scheduler.step()
        assert len(scheduler.static_lrs) == 2
        first_tensors = list(scheduler.static_lrs)
        first_vals = [float(t) for t in first_tensors]
        optimizer.step()
        scheduler.step()
        assert [t is f for t, f in zip(scheduler.static_lrs, first_tensors)] == [True, True]
        assert float(scheduler.static_lrs[0]) < first_vals[0]
        # Verify standalone tensor-returning first call and group-count mismatch refusal.
        tensor_sched = SimpleNamespace(
            optimizer=optimizer,
            __orig_get_lr__=lambda: [torch.tensor(0.2, requires_grad=True), torch.tensor(0.1)],
        )
        out = get_lr(tensor_sched)
        assert out[0].requires_grad is False and float(out[0]) == pytest.approx(0.2)
        # 1-element 1-d tensor LRs normalize cleanly to 0-d static tensors; multi-element tensors raise.
        tensor_sched.__orig_get_lr__ = lambda: [torch.tensor([0.3], requires_grad=True), torch.tensor([0.15])]
        out2 = get_lr(tensor_sched)
        assert out2[0] is out[0] and out2[0].ndim == 0 and float(out2[0]) == pytest.approx(0.3)
        tensor_sched.__orig_get_lr__ = lambda: [torch.tensor([0.3, 0.4]), torch.tensor(0.15)]
        with pytest.raises(ValueError, match="Static LR tensor must have 1 element"):
            get_lr(tensor_sched)
        tensor_sched.__orig_get_lr__ = lambda: [torch.tensor(0.3)]
        with pytest.raises(ValueError, match="Static LR group count mismatch"):
            get_lr(tensor_sched)

    @pytest.mark.unit
    def test_train_start_end_and_save_checkpoint_manage_static_lrs(self, monkeypatch):
        monkeypatch.setenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        monkeypatch.setattr(cuda_graph_module, "StaticBufferLoader", lambda loader: loader)
        module = _Module()
        param = nn.Parameter(torch.randn(2))
        optimizer = torch.optim.SGD([param], lr=0.1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)
        loader = DataLoader(TensorDataset(torch.zeros(2, 1)), batch_size=1)
        fit_loop = SimpleNamespace(_combined_loader=CombinedLoader(loader), _data_fetcher=_Fetcher())
        trainer = SimpleNamespace(
            fit_loop=fit_loop,
            optimizers=[optimizer],
            lr_scheduler_configs=[SimpleNamespace(scheduler=scheduler)],
            lightning_module=module,
        )
        callback = CUDAGraphCallback(capture_iteration=12)
        callback.on_train_start(trainer, module)
        assert hasattr(scheduler, "static_lrs")
        assert isinstance(optimizer.param_groups[0]["lr"], torch.Tensor)
        assert optimizer.param_groups[0]["lr"] is scheduler.static_lrs[0]
        optimizer.step()
        scheduler.step()
        checkpoint = {
            "optimizer_states": [optimizer.state_dict()],
            "lr_schedulers": [dict(scheduler.state_dict())],
        }
        callback.on_save_checkpoint(trainer, module, checkpoint)
        assert "static_lrs" not in checkpoint["lr_schedulers"][0]
        assert isinstance(checkpoint["optimizer_states"][0]["param_groups"][0]["lr"], float)
        assert isinstance(checkpoint["lr_schedulers"][0]["_last_lr"][0], float)
        # Live optimizer state still holds the static tensor during training.
        assert optimizer.param_groups[0]["lr"] is scheduler.static_lrs[0]
        callback.on_train_end(trainer, module)
        assert not hasattr(scheduler, "static_lrs")
        assert isinstance(optimizer.param_groups[0]["lr"], float)
        assert isinstance(scheduler.get_last_lr()[0], float)

    @pytest.mark.unit
    @pytest.mark.parametrize("initial_gc_enabled", [True, False])
    @pytest.mark.parametrize("fail_capture", [False, True])
    def test_gc_is_disabled_during_capture_and_restored(self, monkeypatch, initial_gc_enabled, fail_capture):
        gc_states = []

        class _DummyStream:
            def wait_stream(self, other):
                pass

        class _DummyCtx:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class _DummyGraphCtx:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                gc_states.append(gc.isenabled())
                if fail_capture:
                    raise RuntimeError("capture failed")
                return self

            def __exit__(self, *args):
                return False

        monkeypatch.setattr(torch.cuda, "Stream", _DummyStream)
        monkeypatch.setattr(torch.cuda, "current_stream", _DummyStream)
        monkeypatch.setattr(torch.cuda, "stream", _DummyCtx)
        monkeypatch.setattr(torch.cuda, "CUDAGraph", _Graph)
        monkeypatch.setattr(torch.cuda, "graph", _DummyGraphCtx)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
        monkeypatch.setattr(cuda_graph_module.time, "sleep", lambda _: None)
        state = CUDAGraphState(
            capture_iteration=0, graph=_Graph(), stream=_DummyStream(), output={"loss": torch.tensor(0.0)}
        )
        module = _Module()
        module.__orig_optimizer_step__ = lambda *args, **kwargs: None
        optimizer = SimpleNamespace(zero_grad=lambda **kwargs: None)
        closure = SimpleNamespace(_result=None)
        step = get_optimizer_step(state)
        prev_gc = gc.isenabled()
        try:
            if initial_gc_enabled:
                gc.enable()
            else:
                gc.disable()
            if fail_capture:
                with pytest.raises(RuntimeError, match="capture failed"):
                    step(module, 0, 0, optimizer, optimizer_closure=closure)
            else:
                step(module, 0, 0, optimizer, optimizer_closure=closure)
            assert gc_states == [False]
            assert gc.isenabled() is initial_gc_enabled
        finally:
            if prev_gc:
                gc.enable()
            else:
                gc.disable()

    @pytest.mark.run_only_on('GPU')
    def test_cuda_graph_handles_tuple_batches_and_tuple_outputs(self):
        torch.manual_seed(0)
        generator = torch.Generator().manual_seed(0)
        features = torch.randn(STEPS * 4, 7, generator=generator)
        targets = torch.randn(STEPS * 4, 3, generator=generator)
        eager = _TupleBatchModel()
        captured = _TupleBatchModel()
        captured.load_state_dict(eager.state_dict())
        for model, callbacks in ((eager, []), (captured, [CUDAGraphCallback(CAPTURE_ITERATION)])):
            trainer = Trainer(
                accelerator="gpu",
                devices=1,
                max_steps=STEPS,
                callbacks=callbacks,
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
            )
            loader = DataLoader(_TupleDataset(features, targets), batch_size=4, collate_fn=_tuple_collate)
            trainer.fit(model, loader)
        torch.testing.assert_close(torch.tensor(captured.losses), torch.tensor(eager.losses), rtol=1e-4, atol=1e-6)
        for parameter, reference in zip(captured.parameters(), eager.parameters()):
            torch.testing.assert_close(parameter, reference, rtol=1e-4, atol=1e-6)

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.parametrize("schedule", ["cosine_step", "step_epoch", "sequential_step", "cpu_tensor_lr"])
    def test_cuda_graph_with_lr_scheduler_and_capturable_adamw_matches_eager(self, schedule):
        torch.manual_seed(0)
        generator = torch.Generator().manual_seed(0)
        # Use 16 steps/epoch x 2 epochs for step_epoch so the first LR decay happens after capture.
        steps_per_epoch = 16 if schedule == "step_epoch" else STEPS
        max_steps = 24 if schedule == "step_epoch" else STEPS
        features = torch.randn(steps_per_epoch * 4, 7, generator=generator)
        targets = torch.randn(steps_per_epoch * 4, 3, generator=generator)
        eager = _ScheduledLRModel(lr=0.05, schedule=schedule)
        captured = _ScheduledLRModel(lr=0.05, schedule=schedule)
        captured.load_state_dict(eager.state_dict())
        for model, callbacks in ((eager, []), (captured, [CUDAGraphCallback(CAPTURE_ITERATION)])):
            trainer = Trainer(
                accelerator="gpu",
                devices=1,
                max_steps=max_steps,
                callbacks=callbacks,
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
            )
            trainer.fit(model, DataLoader(TensorDataset(features, targets), batch_size=4))
        assert captured.recorded_lrs[-1] < captured.recorded_lrs[CAPTURE_ITERATION]
        torch.testing.assert_close(torch.tensor(captured.recorded_lrs), torch.tensor(eager.recorded_lrs))
        torch.testing.assert_close(torch.tensor(captured.losses), torch.tensor(eager.losses), rtol=1e-4, atol=1e-6)
        for parameter, reference in zip(captured.parameters(), eager.parameters()):
            torch.testing.assert_close(parameter, reference, rtol=1e-4, atol=1e-6)
