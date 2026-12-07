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
"""speechlm2 models resume a stateful train dataloader at the next batch, via ``StatefulTrainStepMixin``.

Lightning prefetches one batch for ``training_step(batch, batch_idx)``, so the saved loader state is one batch ahead
and a resumed run skips a batch. The mixin turns prefetch off for stateful loaders and keeps the public signature.
"""
import importlib
import inspect

import pytest
import torch
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from torchdata.stateful_dataloader import StatefulDataLoader

from nemo.core.utils.lightning_utils import StatefulTrainStepMixin

MODELS = [
    ("nemo.collections.speechlm2.models.salm", "SALM"),
    ("nemo.collections.speechlm2.models.salm_asr_decoder", "SALMWithAsrDecoder"),
    ("nemo.collections.speechlm2.models.duplex_ear_tts", "DuplexEARTTS"),
    ("nemo.collections.speechlm2.models.duplex_stt_model", "DuplexSTTModel"),
    ("nemo.collections.speechlm2.models.duplex_s2s_model", "DuplexS2SModel"),
    ("nemo.collections.speechlm2.models.duplex_s2s_speech_decoder_model", "DuplexS2SSpeechDecoderModel"),
]


@pytest.mark.unit
@pytest.mark.parametrize("module_name,cls_name", MODELS)
def test_model_uses_mixin_and_keeps_public_training_step(module_name, cls_name):
    cls = getattr(importlib.import_module(module_name), cls_name)
    assert issubclass(cls, StatefulTrainStepMixin)
    assert cls.__mro__.index(StatefulTrainStepMixin) < cls.__mro__.index(LightningModule)
    assert list(inspect.signature(cls.training_step).parameters) == ["self", "batch", "batch_idx"]


@pytest.mark.unit
def test_stateful_loader_resumes_at_next_batch(tmp_path):
    full = _fit(tmp_path / "a", max_steps=6)
    ckpt = next((tmp_path / "a").glob("*step=3.ckpt"))
    resumed = _fit(tmp_path / "b", max_steps=6, ckpt_path=str(ckpt))
    assert resumed.seen == full.seen[3:]
    assert list(inspect.signature(type(resumed).training_step).parameters) == ["self", "batch", "batch_idx"]


@pytest.mark.unit
def test_duplex_eartts_epoch_end_stats_log_without_batch_size(tmp_path):
    """``DuplexEARTTS.on_train_epoch_end`` logs weight stats without ``batch_size``; the mixin fills it in."""
    from nemo.collections.speechlm2.models.duplex_ear_tts import DuplexEARTTS

    class _EpochEndStats(_Tiny):
        on_train_epoch_end = DuplexEARTTS.on_train_epoch_end
        log_model_stats = DuplexEARTTS.log_model_stats

        def __init__(self):
            super().__init__()
            self.frozen = torch.nn.Parameter(torch.tensor([100.0]), requires_grad=False)

    model = _EpochEndStats()
    with torch.no_grad():
        model.w.copy_(torch.tensor([3.0, 4.0]))
    trainer = _trainer(None, max_epochs=1)
    trainer.fit(model, StatefulDataLoader(torch.arange(4), batch_size=2))

    assert model._reads_own_train_batches()
    metrics = trainer.callback_metrics
    assert metrics["weights/L2"].item() == pytest.approx(5.0)
    assert metrics["weights/max_abs"].item() == pytest.approx(4.0)


class _Ids(torch.utils.data.IterableDataset):
    def __iter__(self):
        return iter(range(20))


class _Tiny(StatefulTrainStepMixin, LightningModule):
    """Records the sample ids of each training batch; a plain ``LightningModule`` like the speechlm2 models."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(2))
        self.seen = []

    def training_step(self, batch, batch_idx):
        self.seen.append(batch.tolist())
        loss = (self.w.sum() - batch.float().mean()) ** 2
        self.log("loss", loss, on_step=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD([self.w], lr=0.0)


def _trainer(ckpt_dir, **kwargs) -> Trainer:
    return Trainer(
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=ckpt_dir is not None,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[ModelCheckpoint(dirpath=ckpt_dir, every_n_train_steps=3, save_top_k=-1)] if ckpt_dir else [],
        **kwargs,
    )


def _fit(ckpt_dir, ckpt_path=None, **kwargs) -> _Tiny:
    model = _Tiny()
    _trainer(ckpt_dir, **kwargs).fit(model, StatefulDataLoader(_Ids(), batch_size=2), ckpt_path=ckpt_path)
    return model
