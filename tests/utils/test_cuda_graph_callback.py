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
import torch.nn.functional as F
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.loops.training_epoch_loop import _TrainingEpochLoop
from lightning.pytorch.utilities import CombinedLoader
from lightning.pytorch.utilities.compile import from_compiled
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nemo.core.classes.common import typecheck
from nemo.core.classes.modelPT import ModelPT
from nemo.core.classes.module import NeuralModule
from nemo.core.neural_types import ChannelType, NeuralType
from nemo.utils.callbacks import cuda_graph as cuda_graph_module
from nemo.utils.callbacks.cuda_graph import (
    CUDAGraphCallback,
    CUDAGraphState,
    get_compiled_training_loss,
    get_training_step,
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
            ({"compile_step": "aot_autograd"}, "needs a capture_iteration"),
        ],
    )
    def test_unsupported_arguments_raise_at_construction(self, monkeypatch, kwargs, message):
        monkeypatch.setenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        with pytest.raises(ValueError, match=message):
            CUDAGraphCallback(**kwargs)

    @pytest.mark.unit
    @pytest.mark.parametrize("compile_step", ["torch_compile", "aot_autograd"])
    def test_torch_without_the_backward_autocast_setting_raises_at_construction(self, monkeypatch, compile_step):
        monkeypatch.setenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        monkeypatch.setattr(torch._functorch, "config", SimpleNamespace())
        with pytest.raises(RuntimeError, match="needs PyTorch 2.9 or newer"):
            CUDAGraphCallback(CAPTURE_ITERATION, compile_step=compile_step)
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
    @pytest.mark.parametrize("compile_step", ["torch_compile", "aot_autograd"])
    def test_unsupported_module_raises_before_patching(self, monkeypatch, module, error, message, compile_step):
        monkeypatch.setenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        original = torch.autocast.__init__
        callback = CUDAGraphCallback(CAPTURE_ITERATION, compile_step=compile_step)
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
    @pytest.mark.parametrize("compile_step", ["torch_compile", "aot_autograd"])
    def test_training_loss_outside_the_training_step_is_not_compiled(self, compile_step):
        """A validation step may share ``training_loss``; its batches change shape."""
        model = _BranchingModel()
        state = CUDAGraphState(compile_step=compile_step)
        batch = (torch.randn(5, 7), torch.randn(5, 3))
        torch.testing.assert_close(get_compiled_training_loss(state, model)(batch), model.training_loss(batch))
        assert state.compiled_calls == 0

    @pytest.mark.unit
    def test_get_compiled_training_loss_rejects_unknown_mode(self):
        with pytest.raises(ValueError, match="compile_step must be None or"):
            get_compiled_training_loss(CUDAGraphState(compile_step="unknown"), _LossModel())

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
    @pytest.mark.parametrize("compile_step", ["torch_compile", "aot_autograd"])
    def test_training_loss_is_compiled_inside_the_training_step_only(self, compile_step):
        """Through the training-step wrapper, without a fit: a fit that raises leaves the callback's patches."""
        model = _FailingStepsModel().cuda()
        state = CUDAGraphState(capture_iteration=CAPTURE_ITERATION, compile_step=compile_step)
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
            expected_graphs = 1 if compile_step == "torch_compile" else 0
            assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == expected_graphs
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
    @pytest.mark.parametrize("compile_step", ["torch_compile", "aot_autograd"])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_compiled_backward_runs_outside_of_autocast_as_the_eager_backward(self, compile_step, dtype):
        """Under mixed precision the backward of a float32 operation stays in float32."""
        torch.manual_seed(0)
        model = _Float32OperationModel().cuda()
        batch = (torch.randn(4, 7, device="cuda"), torch.randn(4, 3, device="cuda"))
        with torch.autocast("cuda", dtype=dtype):
            loss, _ = model.training_loss(batch)
        gradients = torch.autograd.grad(loss, list(model.parameters()))
        torch._dynamo.reset()
        try:
            state = CUDAGraphState(in_training_step=True, compile_step=compile_step)
            compiled = get_compiled_training_loss(state, model)
            with torch.autocast("cuda", dtype=dtype):
                compiled_loss, _ = compiled(batch)
            compiled_gradients = torch.autograd.grad(compiled_loss, list(model.parameters()))
        finally:
            torch._dynamo.reset()
        for compiled_gradient, gradient in zip(compiled_gradients, gradients):
            assert (compiled_gradient - gradient).norm() <= 1e-5 * gradient.norm()

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.parametrize("compile_step", ["torch_compile", "aot_autograd"])
    def test_captured_compiled_step_trains_as_the_eager_step(self, compile_step):
        torch.manual_seed(0)
        eager = _LossModel()
        compiled = _LossModel()
        compiled.load_state_dict(eager.state_dict())
        _fit(eager, None)
        _fit(compiled, compile_step)
        assert len(compiled.losses) == STEPS
        torch.testing.assert_close(torch.tensor(compiled.losses), torch.tensor(eager.losses), rtol=1e-4, atol=1e-6)
        for parameter, reference in zip(compiled.parameters(), eager.parameters()):
            torch.testing.assert_close(parameter, reference, rtol=1e-4, atol=1e-6)
        assert compiled.training_loss.__func__ is _LossModel.training_loss

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.parametrize("compile_step", ["torch_compile", "aot_autograd"])
    def test_captured_compiled_step_trains_as_the_eager_step_under_mixed_precision(self, compile_step):
        """Lightning runs the backward outside of its autocast scope; so does the compiled step."""
        torch.manual_seed(0)
        eager = _Float32OperationModel()
        compiled = _Float32OperationModel()
        compiled.load_state_dict(eager.state_dict())
        _fit(eager, None, precision="bf16-mixed")
        _fit(compiled, compile_step, precision="bf16-mixed")
        for parameter, reference in zip(compiled.parameters(), eager.parameters()):
            assert (parameter - reference).norm() <= 1e-5 * reference.norm()

    @pytest.mark.run_only_on('GPU')
    @pytest.mark.parametrize("compile_step", ["torch_compile", "aot_autograd"])
    def test_replays_of_the_captured_compiled_step_draw_new_dropout_masks(self, compile_step):
        torch.manual_seed(0)
        model = _LossModel(dropout=0.5, lr=0.0)
        _fit(model, compile_step, same_batches=True)
        replayed = model.losses[CAPTURE_ITERATION + 1 :]
        assert len(set(replayed)) == len(replayed)

    @pytest.mark.run_only_on('GPU')
    def test_aot_autograd_bypasses_dynamo_matches_eager_and_fires_grad_hooks(self):
        torch.manual_seed(0)
        model = _LossModel().cuda()
        batch = (torch.randn(4, 7, device="cuda"), torch.randn(4, 3, device="cuda"))
        loss, logs = model.training_loss(batch)
        gradients = torch.autograd.grad(loss, list(model.parameters()))
        hook_hits: list[int] = []
        handles = [
            p.register_post_accumulate_grad_hook(lambda _p, idx=i: hook_hits.append(idx))
            for i, p in enumerate(model.parameters())
        ]
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        try:
            state = CUDAGraphState(in_training_step=True, compile_step="aot_autograd")
            compiled = get_compiled_training_loss(state, model)
            compiled(batch)
            compiled_loss, compiled_logs = compiled(batch=batch)
            compiled_loss.backward()
            assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == 0
        finally:
            for h in handles:
                h.remove()
            torch._dynamo.reset()
        torch.testing.assert_close(compiled_loss, loss)
        torch.testing.assert_close(compiled_logs, logs)
        for param, ref_grad in zip(model.parameters(), gradients):
            torch.testing.assert_close(param.grad, ref_grad)
        assert len(hook_hits) == len(list(model.parameters()))

    @pytest.mark.run_only_on('GPU')
    def test_aot_autograd_validates_static_contract_and_recovers_after_first_call_error(self):
        class _KwargsModel(_LossModel):
            def training_loss(self, batch, meta=None, flag=True):
                if meta is not None and meta.get("fail"):
                    raise RuntimeError("boom")
                loss, logs = super().training_loss(batch)
                return (loss * 2 if flag else loss), logs

        model = _KwargsModel().cuda()
        state = CUDAGraphState(in_training_step=True, compile_step="aot_autograd")
        compiled = get_compiled_training_loss(state, model)
        x = torch.randn(4, 7, device="cuda")
        y = torch.randn(4, 3, device="cuda")
        with pytest.raises(RuntimeError, match="boom"):
            compiled((x, y), meta={"fail": True, "nan": float("nan")})
        meta = {"fail": False, "nan": float("nan"), "tags": [1, 2]}
        loss1, _ = compiled((x, y), meta=meta, flag=True)
        loss2, _ = compiled((x, y), meta={"fail": False, "nan": float("nan"), "tags": [1, 2]}, flag=True)
        torch.testing.assert_close(loss1, loss2)
        with pytest.raises(ValueError, match="shapes, strides, dtypes, and devices"):
            compiled((torch.randn(5, 7, device="cuda"), torch.randn(5, 3, device="cuda")), meta=meta)
        with pytest.raises(ValueError, match="shapes, strides, dtypes, and devices"):
            compiled((torch.randn(7, 4, device="cuda").T, y), meta=meta)
        with pytest.raises(ValueError, match="shapes, strides, dtypes, and devices"):
            compiled((x.to(torch.bfloat16), y), meta=meta)
        with pytest.raises(ValueError, match="static non-tensor inputs"):
            compiled((x, y), meta=meta, flag=1)
        with pytest.raises(ValueError, match="static input structure"):
            compiled([x, y], meta=meta)
        with pytest.raises(ValueError, match="training, grad, and autocast state"):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                compiled((x, y), meta=meta)
        with pytest.raises(ValueError, match="training, grad, and autocast state"):
            with torch.no_grad():
                compiled((x, y), meta=meta)
        model.eval()
        try:
            with pytest.raises(ValueError, match="training, grad, and autocast state"):
                compiled((x, y), meta=meta)
        finally:
            model.train()
        first_param = next(model.parameters())
        first_param.requires_grad_(False)
        try:
            with pytest.raises(ValueError, match="module parameters and buffers"):
                compiled((x, y), meta=meta)
        finally:
            first_param.requires_grad_(True)
        model.register_buffer("extra", torch.ones(1, device="cuda"))
        with pytest.raises(ValueError, match="module parameters and buffers"):
            compiled((x, y), meta=meta)

    @pytest.mark.run_only_on('GPU')
    def test_aot_autograd_handles_buffers_tied_weights_plain_tables_and_typecheck(self):
        """BatchNorm buffers, None buffers, tied weights, plain tensor tables, and @typecheck work end to end."""

        class _TypecheckedBlock(NeuralModule):
            def __init__(self):
                super().__init__()
                self.lin1 = nn.Linear(7, 7)
                self.bn = nn.BatchNorm1d(7)
                self.lin2 = nn.Linear(7, 7)
                self.lin2.weight = self.lin1.weight
                self.out = nn.Linear(7, 3)
                self.frozen = nn.Parameter(torch.ones(7), requires_grad=False)
                self.register_buffer("optional_buf", None)
                self.table = torch.linspace(0.5, 1.5, 7)

            def _apply(self, fn, recurse=True):
                module = super()._apply(fn, recurse)
                self.table = fn(self.table)
                return module

            @property
            def input_types(self):
                return {
                    "x": NeuralType(("B", "D"), ChannelType()),
                    "scale": NeuralType(("B", "D"), ChannelType(), optional=True),
                }

            @property
            def output_types(self):
                return {"y": NeuralType(("B", "D"), ChannelType())}

            @typecheck()
            def forward(self, x, scale=None):
                h = self.bn(self.lin1(x))
                h = self.lin2(torch.relu(h)) * self.table * self.frozen
                y = self.out(h)
                return y if scale is None else y * scale

        class _RichModel(_LossModel):
            def __init__(self):
                super().__init__()
                self.net = _TypecheckedBlock()

            def training_loss(self, batch):
                features, targets = batch
                outputs = self.net(x=features)
                return F.mse_loss(outputs, targets), {"output_norm": outputs.norm()}

        torch.manual_seed(0)
        eager = _RichModel()
        compiled = _RichModel()
        compiled.load_state_dict(eager.state_dict())
        _fit(eager, None)
        _fit(compiled, "aot_autograd")
        torch.testing.assert_close(torch.tensor(compiled.losses), torch.tensor(eager.losses), rtol=1e-4, atol=1e-5)
        for parameter, reference in zip(compiled.parameters(), eager.parameters()):
            torch.testing.assert_close(parameter, reference, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(compiled.net.bn.running_mean, eager.net.bn.running_mean, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(compiled.net.bn.running_var, eager.net.bn.running_var, rtol=1e-4, atol=1e-5)
        assert int(compiled.net.bn.num_batches_tracked) == int(eager.net.bn.num_batches_tracked) == STEPS
