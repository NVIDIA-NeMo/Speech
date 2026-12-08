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
import dataclasses
from pathlib import Path

import hydra
import pytest
import torch

from omegaconf import OmegaConf

from nemo.collections.common.data.lhotse.dataloader import LhotseDataLoadingConfig


REPO_ROOT = Path(__file__).parents[3]


def test_salm_automodel_uses_portable_moe_dispatcher():
    cfg = OmegaConf.load(REPO_ROOT / "examples/speechlm2/conf/salm_automodel.yaml")

    assert cfg.model.automodel_backend.dispatcher == "torch"


def test_salm_nemotron_keeps_silent_failure_guards():
    cfg = OmegaConf.load(REPO_ROOT / "examples/speechlm2/conf/salm_nemotron.yaml")
    train_ds = cfg.data.train_ds

    # bf16-true casts the LLM's FP32 tensors to BF16 without raising.
    assert cfg.trainer.precision == "bf16-automodel"
    # max_tokens is a filter: anything longer than a batch would be dropped silently.
    assert train_ds.max_tokens == train_ds.batch_tokens
    assert train_ds.use_packed_sequence_sampling is True
    assert train_ds.packing_buffer_size >= 1024


def test_salm_nemotron_train_ds_keys_are_known_to_the_dataloader():
    cfg = OmegaConf.load(REPO_ROOT / "examples/speechlm2/conf/salm_nemotron.yaml")
    known = {field.name for field in dataclasses.fields(LhotseDataLoadingConfig)}

    assert set(cfg.data.train_ds.keys()) <= known


def test_salm_dory_data_keys_are_known_to_their_readers():
    cfg = OmegaConf.load(REPO_ROOT / "examples/speechlm2/conf/salm_dory.yaml")
    known = {field.name for field in dataclasses.fields(LhotseDataLoadingConfig)}
    # MultiSpeakerConfig.from_dict reads only these keys and ignores any other
    multispeaker_keys = {"num_speakers", "max_alignment_permutations", "sample_rate", "window_stride"}
    multispeaker_keys.add("subsampling_factor")

    assert set(cfg.data.train_ds.keys()) <= known
    assert set(cfg.data.multispeaker_cfg.keys()) <= multispeaker_keys


def test_salm_dory_loop_schedule_builds():
    dory = pytest.importorskip("nemo_automodel.components.models.dory")
    cfg = OmegaConf.load(REPO_ROOT / "examples/speechlm2/conf/salm_dory.yaml")

    schedule = hydra.utils.instantiate(cfg.model.automodel_kwargs.loop_schedule)

    assert isinstance(schedule, dory.LoopSchedule)


def test_salm_dory_optimizer_builds_from_the_config():
    from nemo.collections.speechlm2.parts.optim_setup import configure_optimizers

    cfg = OmegaConf.load(REPO_ROOT / "examples/speechlm2/conf/salm_dory.yaml")
    model = torch.nn.Module()
    model.perception = torch.nn.Module()
    model.perception.preprocessor = torch.nn.Linear(2, 2)
    model.perception.proj = torch.nn.Linear(4, 4, bias=False)
    model.llm = torch.nn.Linear(4, 4, bias=False)
    model.cfg = OmegaConf.create(
        {
            key: OmegaConf.to_container(cfg.model[key], resolve=True)
            for key in ("optimizer", "lr_multipliers", "freeze_params", "prevent_freeze_params")
        }
    )

    optimizer = configure_optimizers(model)["optimizer"]

    group_of = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    assert id(model.perception.preprocessor.weight) not in group_of  # frozen
    assert group_of[id(model.perception.proj.weight)]["lr"] == pytest.approx(3 * cfg.model.optimizer.lr)
    assert group_of[id(model.perception.proj.weight)]["weight_decay"] == 0.05
    assert group_of[id(model.llm.weight)]["lr"] == pytest.approx(cfg.model.optimizer.lr)
    assert group_of[id(model.llm.weight)]["weight_decay"] == 0.0

    for p in (model.perception.proj.weight, model.llm.weight):
        p.grad = torch.ones_like(p)
    optimizer.step()  # one real Muon step with these groups


def test_salm_dory_scales_audio_embeddings_to_unit_length():
    # Dory's text embeddings have length 1. Without this, audio embeddings have a different scale and nothing fails.
    cfg = OmegaConf.load(REPO_ROOT / "examples/speechlm2/conf/salm_dory.yaml")

    assert cfg.model.perception.normalize_output is True
