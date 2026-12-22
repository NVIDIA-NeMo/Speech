# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
import lightning as L
import pytest
import torch
from torch.utils.data import DataLoader

from nemo.collections.speechlm2.parts.nsight import NsightProfiling


class _Model(L.LightningModule):
    def __init__(self, events):
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)
        self.events = events

    def _step(self, batch):
        self.events.append(("step", int(batch[0])))
        return self.layer(batch.float().unsqueeze(-1)).sum()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.0)

    def train_dataloader(self):
        return DataLoader(torch.arange(8), batch_size=1)


class _BatchModel(_Model):
    def training_step(self, batch, batch_idx):
        return self._step(batch)


class _IterModel(_Model):
    def training_step(self, dataloader_iter):
        batch, _, _ = next(dataloader_iter)
        return self._step(batch)


@pytest.mark.unit
@pytest.mark.parametrize("model_cls", [_BatchModel, _IterModel])
def test_nsight_profiles_exactly_begin_to_end_step(model_cls, monkeypatch, tmp_path):
    events = []

    class _Cudart:
        def cudaProfilerStart(self):
            events.append(("start",))

        def cudaProfilerStop(self):
            events.append(("stop",))

    monkeypatch.setattr(torch.cuda.profiler, "cudart", lambda: _Cudart())
    trainer = L.Trainer(
        accelerator="cpu",
        max_epochs=1,
        callbacks=[NsightProfiling(begin_step=2, end_step=4)],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )
    trainer.fit(model_cls(events))
    start, stop = events.index(("start",)), events.index(("stop",))
    assert events[start + 1] == ("step", 2)
    assert events[stop - 1] == ("step", 4)
