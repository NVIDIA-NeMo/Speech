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
"""A resumed map-style Lhotse ``StatefulDataLoader`` must match the uninterrupted run across epoch boundaries.

The tests drive the loader like Lightning does: ``set_epoch`` then ``iter`` at each epoch start. On resume, Lightning
loads the loader state, creates the iterator, and then calls ``set_epoch`` for the resumed epoch.
"""

import multiprocessing
import pickle
from copy import deepcopy

import pytest
import torch
from lhotse import CutSet
from lhotse.indexing import create_jsonl_index
from lhotse.testing.dummies import DummyManifest

from nemo.collections.common.data.lhotse.dataloader import (
    _build_dataloader,
    _PerRankStatefulDataLoader,
    get_lhotse_dataloader_from_config,
)

pytest.importorskip("torchdata.stateful_dataloader")

NUM_CUTS, BATCH_SIZE, NUM_EPOCHS = 30, 3, 3
BATCHES_PER_EPOCH = NUM_CUTS // BATCH_SIZE


@pytest.fixture(scope="module")
def cuts_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("epoch_boundary") / "cuts.jsonl"
    DummyManifest(CutSet, begin_id=0, end_id=NUM_CUTS).to_jsonl(path)
    create_jsonl_index(path)
    return path


@pytest.mark.unit
@pytest.mark.parametrize("limit", [4, BATCHES_PER_EPOCH], ids=["limit_train_batches", "natural_epoch_end"])
@pytest.mark.parametrize("split", [2, 4, 6, 8, 9, 10])
@pytest.mark.parametrize("num_workers", [0, 2])
def test_map_stateful_dataloader_resume_matches_across_epoch_boundary(cuts_path, limit, split, num_workers):
    # The dataset is smaller than the shuffle buffer, so the checkpoint is saved after the buffer read the whole
    # source. Splits 4, 8 and 10 save the checkpoint on the last batch of an epoch.
    if num_workers and multiprocessing.get_start_method() != "fork":
        pytest.skip("Spawned workers can't import the dataset class defined in this test module.")
    expected, state = [], None
    dloader = _make_dataloader(cuts_path, num_workers)
    for epoch in range(NUM_EPOCHS):
        dloader.sampler.set_epoch(epoch)
        for _, batch in zip(range(limit), dloader):
            expected.append(batch)
            if len(expected) == split:
                state = deepcopy(dloader.state_dict())
    assert len(expected) == NUM_EPOCHS * limit

    actual = []
    dloader = _make_dataloader(cuts_path, num_workers)
    dloader.load_state_dict(state)
    iterator = iter(dloader)
    epoch = split // limit
    dloader.sampler.set_epoch(epoch)
    actual.extend(batch for _, batch in zip(range(limit - split % limit), iterator))
    for epoch in range(epoch + 1, NUM_EPOCHS):
        dloader.sampler.set_epoch(epoch)
        actual.extend(batch for _, batch in zip(range(limit), dloader))

    assert actual == expected[split:]


@pytest.mark.unit
def test_per_rank_stateful_dataloader_is_picklable():
    # Spawn-based launchers pickle models that hold their dataloaders.
    per_rank = _build_dataloader(
        True, dp_rank=0, dp_world_size=2, dataset=torch.utils.data.TensorDataset(torch.arange(4)), batch_size=2
    )
    assert isinstance(per_rank, _PerRankStatefulDataLoader)
    assert torch.equal(next(iter(pickle.loads(pickle.dumps(per_rank))))[0], torch.tensor([0, 1]))


class _CutIds(torch.utils.data.Dataset):
    def __getitem__(self, cuts: CutSet) -> list[str]:
        return [cut.id for cut in cuts]


def _make_dataloader(cuts_path, num_workers=0):
    config = {
        "cuts_path": str(cuts_path),
        "indexed": True,
        "batch_size": BATCH_SIZE,
        "shuffle": True,
        "seed": 0,
        "shard_seed": 0,
        "num_workers": num_workers,
        "force_map_dataset": True,
        "use_stateful_dataloader": True,
    }
    return get_lhotse_dataloader_from_config(config, global_rank=0, world_size=1, dataset=_CutIds())
