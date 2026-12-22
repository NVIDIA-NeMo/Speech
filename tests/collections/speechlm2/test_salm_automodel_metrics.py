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
"""Training metrics for uneven SALM supervision and gradient accumulation."""

import csv
from pathlib import Path
from types import SimpleNamespace

import lightning.pytorch as pl
import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from lightning.pytorch.loggers import CSVLogger
from omegaconf import DictConfig

from nemo.collections.speechlm2.models.salm_automodel import SALMAutomodel
from nemo.collections.speechlm2.parts.gc import GarbageCollectionManager


@pytest.mark.unit
def test_distributed_training_metrics(tmp_path):
    torch.multiprocessing.spawn(_check_distributed_metrics, args=(f"file://{tmp_path}/store",), nprocs=2)


@pytest.mark.unit
def test_accumulated_metrics_include_partial_final_update(tmp_path):
    model = _TinySALM()
    model._use_fsdp = True
    batches = [{"input_ids": torch.tensor(row)} for row in ([0, 0], [1, -100], [-100, -100])]
    logger = CSVLogger(tmp_path)
    monitor = _CheckpointMonitor()
    trainer = pl.Trainer(
        callbacks=[monitor],
        default_root_dir=tmp_path,
        accelerator="cpu",
        max_epochs=1,
        accumulate_grad_batches=2,
        gradient_clip_val=0.1,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=logger,
        log_every_n_steps=1,
    )
    trainer.fit(model, train_dataloaders=torch.utils.data.DataLoader(batches, batch_size=1))
    with (Path(logger.log_dir) / "metrics.csv").open() as stream:
        metrics = list(csv.DictReader(stream))
    assert [float(row["optimizer_step"]) for row in metrics] == [1, 2]
    assert monitor.losses == [float(row["loss"]) for row in metrics]
    assert [int(row["step"]) for row in metrics] == [0, 1]
    assert not {"loss_local", "loss_global", "num_frames", "num_frames_global", "num_frames_destination"}.intersection(
        metrics[0]
    )
    expected = F.cross_entropy(torch.tensor([[2.0, 0.0]]).expand(3, -1), torch.tensor([0, 0, 1]))
    assert float(metrics[0]["loss"]) == pytest.approx(expected.item())
    assert float(metrics[1]["loss"]) == 0
    assert [float(row["grad_clip_fraction"]) for row in metrics] == [1, 0]
    assert float(metrics[0]["grad_norm"]) > 0.1
    assert float(metrics[1]["grad_norm"]) == 0


@pytest.mark.unit
@pytest.mark.parametrize("accumulate", [1, 2, 3])
def test_iterator_step_matches_explicit_gradient_accumulation(tmp_path, accumulate):
    model = _TinySALM()
    rows = [[0, 1], [0, -100], [1, 1], [0, 1], [0, 0], [1, 0], [-100, -100]]
    batches = [{"input_ids": torch.tensor(row)} for row in rows]
    trainer = pl.Trainer(
        default_root_dir=tmp_path,
        accelerator="cpu",
        max_epochs=1,
        accumulate_grad_batches=accumulate,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
    )
    reference = model.scores.detach().clone().requires_grad_()
    optimizer = torch.optim.SGD([reference], lr=0.1)
    for start in range(0, len(rows), accumulate):
        optimizer.zero_grad()
        for row in rows[start : start + accumulate]:
            targets = torch.tensor(row)
            loss = F.cross_entropy(reference.expand(2, -1), targets, reduction="sum")
            (loss / (targets != -100).sum().clamp_min(1) / accumulate).backward()
        optimizer.step()
    trainer.fit(model, train_dataloaders=torch.utils.data.DataLoader(batches, batch_size=1))
    torch.testing.assert_close(model.scores, reference)


@pytest.mark.unit
def test_clip_metrics_count_updates_between_logs():
    model = _TinySALM()
    model._use_fsdp = True
    logged = _capture_metrics(model)
    model.trainer = SimpleNamespace(log_every_n_steps=2, global_step=0)
    optimizer = model.configure_optimizers()
    for step, magnitude in enumerate([2.0, 0.5, 0.25]):
        model.trainer.global_step = step
        model.scores.grad = torch.tensor([magnitude, 0.0])
        model.configure_gradient_clipping(optimizer, gradient_clip_val=1.0)
        assert logged["grad_norm"] == magnitude
        assert logged["grad_clip_fraction"] == [1.0, 0.5, 0.0][step]
        assert model.scores.grad.norm() == pytest.approx(min(magnitude, 1.0), abs=1e-6)


class _CheckpointMonitor(pl.Callback):
    def __init__(self):
        self.losses = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step > len(self.losses):
            self.losses.append(trainer.callback_metrics["loss"].item())


class _TinySALM(SALMAutomodel):
    """Run the real SALM loss and optimization hooks without a pretrained backbone."""

    def __init__(self):
        pl.LightningModule.__init__(self)
        self.cfg = DictConfig({"debug_log_training_batches": 0})
        self.tokenizer = SimpleNamespace(pad=-1, unk_id=None)
        self.perception = SimpleNamespace(preprocessor=torch.nn.Identity(), encoder=torch.nn.Identity())
        self.llm = torch.nn.Identity()
        self.lss_loss = None
        self.scores = torch.nn.Parameter(torch.tensor([2.0, 0.0]))
        self._use_fsdp = False
        self._garbage_collection = GarbageCollectionManager(None)

    def configure_model(self, *args, **kwargs):
        pass

    def configure_optimizers(self):
        return torch.optim.SGD([self.scores], lr=0.1)

    def prepare_inputs(self, batch):
        ids = batch["input_ids"]
        return {
            "input_embeds": self.scores.expand(*ids.shape, 2),
            "target_ids": ids,
            "attention_mask": None,
            "num_tokens": ids.numel(),
        }

    def forward(self, inputs, **kwargs):
        return {"logits": inputs}


def _capture_metrics(model):
    logged = {}
    model.log = lambda name, value, **kwargs: logged.update({name: value})
    return logged


def _check_distributed_metrics(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank)
    try:
        model = _TinySALM()
        logged = _capture_metrics(model)
        model._get_moe_dp_group = lambda: dist.group.WORLD
        model.trainer = SimpleNamespace(global_step=0, optimizers=[model.configure_optimizers()])
        for step, rows in enumerate([[[0, 0], [1, -100]], [[-100, -100], [1, 1]], [[-100, -100]] * 2]):
            targets = torch.tensor(rows)
            batch = {"input_ids": targets[rank : rank + 1]}
            outputs = model._training_step_batch(batch, step)
            outputs["loss"].backward()
            model._training_metrics.log_update(model)
            model.trainer.global_step += 1
            reference = model.scores.detach().clone().requires_grad_()
            losses = F.cross_entropy(reference.expand(4, -1), targets.flatten(), reduction="none").view_as(targets)
            expected = losses.sum() / (targets != -100).sum().clamp_min(1)
            expected.backward()
            dist.all_reduce(model.scores.grad)
            torch.testing.assert_close(model.scores.grad / 2, reference.grad)
            model.scores.grad = None
            torch.testing.assert_close(logged["loss"], expected)
            assert "loss_local" not in logged and "loss_global" not in logged
            assert not any(key.startswith("num_frames") for key in logged)
            assert not logged["loss"].requires_grad
    finally:
        dist.destroy_process_group()


class _UnsizedBatches(torch.utils.data.IterableDataset):
    def __iter__(self):
        for target in (0, 1, 1):
            yield {"input_ids": torch.tensor([target])}


@pytest.mark.unit
def test_incomplete_iterable_window_does_not_cross_epochs(tmp_path):
    model = _TinySALM()
    reference = model.scores.detach().clone().requires_grad_()
    optimizer = torch.optim.SGD([reference], lr=0.1)
    expected_losses = []
    for _ in range(2):
        optimizer.zero_grad()
        loss = F.cross_entropy(reference.expand(2, -1), torch.tensor([0, 1]))
        expected_losses.append(loss.item())
        loss.backward()
        optimizer.step()

    logger = CSVLogger(tmp_path)
    trainer = pl.Trainer(
        accelerator="cpu",
        max_epochs=2,
        accumulate_grad_batches=2,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=logger,
        log_every_n_steps=1,
    )
    trainer.fit(model, train_dataloaders=torch.utils.data.DataLoader(_UnsizedBatches(), batch_size=1))
    assert trainer.global_step == 2
    torch.testing.assert_close(model.scores, reference)
    with (Path(logger.log_dir) / "metrics.csv").open() as stream:
        assert [float(row["loss"]) for row in csv.DictReader(stream)] == pytest.approx(expected_losses)
