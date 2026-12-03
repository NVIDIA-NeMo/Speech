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
"""The stateful bucketing dataloader must run without concurrent bucketing, so it resumes exactly."""

import random
import time

import pytest
import torch
from lhotse import CutSet
from lhotse.indexing import create_jsonl_index
from lhotse.testing.dummies import DummyManifest
from omegaconf import OmegaConf

import nemo.collections.common.data.lhotse.dataloader as lhotse_dataloader

pytest.importorskip("torchdata.stateful_dataloader")


class _CutIds(torch.utils.data.Dataset):
    def __getitem__(self, cuts):
        # Consumer-side work, so a background bucketing thread (if any) would race with batch selection.
        time.sleep(0.003)
        return tuple(c.id for c in cuts)


@pytest.fixture(scope="module")
def cutset_path(tmp_path_factory):
    """48 indexed cuts with varied durations, spread across buckets."""
    cuts = DummyManifest(CutSet, begin_id=0, end_id=48, with_data=False)
    for i, c in enumerate(cuts):
        c.duration = 1.0 + (i * 7 % 13) / 4
    path = tmp_path_factory.mktemp("cb") / "cuts.jsonl"
    cuts.to_file(path)
    create_jsonl_index(path)
    return path


@pytest.fixture
def samplers(monkeypatch):
    """Collects every DynamicBucketingSampler that NeMo builds."""
    built = []

    class _Recorder(lhotse_dataloader.DynamicBucketingSampler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(self)

    monkeypatch.setattr(lhotse_dataloader, "DynamicBucketingSampler", _Recorder)
    return built


@pytest.fixture
def slow_source(monkeypatch):
    """Slows the source with a seeded per-cut jitter, so a background bucketing thread would race."""
    original_read = lhotse_dataloader.read_cutset_from_config
    jitter = random.Random(1234)  # only drives sleep durations, never the data order

    def _slow(cut):
        time.sleep(jitter.random() * 0.004)
        return cut

    def _read_slowly(config):
        cuts, is_tarred = original_read(config)
        return cuts.map(_slow), is_tarred

    monkeypatch.setattr(lhotse_dataloader, "read_cutset_from_config", _read_slowly)


def _build(cutset_path, **overrides):
    options = dict(
        cuts_path=str(cutset_path),
        indexed=True,
        use_stateful_dataloader=True,
        shuffle=True,
        num_workers=0,
        use_bucketing=True,
        num_buckets=4,
        batch_duration=8.0,
        bucket_buffer_size=24,
        shuffle_buffer_size=10,
        seed=0,
        shard_seed=0,
        force_map_dataset=True,
        drop_last=False,
    )
    options.update(overrides)
    config = OmegaConf.create(options)
    return lhotse_dataloader.get_lhotse_dataloader_from_config(config, global_rank=0, world_size=1, dataset=_CutIds())


@pytest.mark.unit
@pytest.mark.parametrize("concurrent_bucketing", [None, True])
def test_stateful_bucketing_is_not_concurrent(cutset_path, samplers, concurrent_bucketing):
    overrides = {} if concurrent_bucketing is None else {"concurrent_bucketing": concurrent_bucketing}
    _build(cutset_path, **overrides)
    assert [s.concurrent for s in samplers] == [False]


@pytest.mark.unit
def test_stateful_bucketing_batch_order_is_deterministic(cutset_path, slow_source):
    runs = [list(_build(cutset_path)) for _ in range(3)]
    assert sum(len(b) for b in runs[0]) == 48
    assert runs[1] == runs[0]
    assert runs[2] == runs[0]


@pytest.mark.unit
def test_stateful_bucketing_resume_matches_uninterrupted_run(cutset_path, slow_source):
    expected = list(_build(cutset_path))
    split = len(expected) // 2
    assert 0 < split < len(expected)

    interrupted = _build(cutset_path)
    it = iter(interrupted)
    consumed = [next(it) for _ in range(split)]
    state = interrupted.state_dict()
    del it, interrupted

    resumed = _build(cutset_path)
    resumed.load_state_dict(state)

    assert consumed == expected[:split]
    assert list(resumed) == expected[split:]
