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


import pytest
from lhotse import CutSet
from lhotse.dataset import AudioSamples
from lhotse.testing.dummies import dummy_cut

from nemo.collections.common.data.lhotse.audio_loading import LhotseAudioLoadingDatasetMixin
from nemo.collections.common.data.lhotse.elastic import ElasticCutLoader


class ReadIDs(LhotseAudioLoadingDatasetMixin):
    def __init__(self):
        self.load_audio = AudioSamples(fault_tolerant=True)

    def __getitem__(self, cuts):
        assert not self.load_audio.fault_tolerant
        assert self.load_audio.mono_downmix is True
        return [c.id for c in cuts]


def loader(count=19, rank=0, size=1, workers=0, identity="run"):
    dataset = ReadIDs()
    cuts = CutSet.from_cuts(dummy_cut(i) for i in range(count))
    instance = ElasticCutLoader(
        cuts,
        dataset,
        schedule_id=identity,
        global_batch_size=8,
        rank=rank,
        world_size=size,
        num_workers=workers,
        mono_downmix=True,
    )
    assert dataset.load_audio.fault_tolerant
    assert dataset.load_audio.mono_downmix is None
    return instance


def test_uncommitted_batches_are_replayed():
    it = loader(workers=1)
    batches = iter(it)
    first = next(batches)
    assert it.state_dict()["next_position"] == 0
    it.commit_step()
    second = next(batches)
    assert it.state_dict()["next_position"] == len(first)
    restored = loader()
    restored.load_state_dict(it.state_dict())
    assert next(iter(restored)) == second
    with pytest.raises(ValueError, match="schedule"):
        loader(identity="new").load_state_dict(it.state_dict())
    with pytest.raises(ValueError, match="position"):
        loader().load_state_dict(dict(it.state_dict(), next_position=-1))


@pytest.mark.parametrize("size", [1, 2, 3, 4, 6, 8])
def test_resize_between_steps(size):
    original = loader(count=25)
    expected = [cut for step in loader(count=25) for cut in step]
    first = next(iter(original))
    original.commit_step()
    ranks = [loader(count=25, rank=r, size=size) for r in range(size)]
    for rank in ranks:
        rank.load_state_dict(original.state_dict())
    assert len(set(map(len, ranks))) == 1
    rest = []
    for batches in zip(*ranks, strict=True):
        assert all(batches)
        rest.extend(cut for batch in batches for cut in batch)
        for rank in ranks:
            rank.commit_step()
    assert first + rest == expected
    assert all(rank.state_dict()["next_position"] == 25 for rank in ranks)


def test_accumulation():
    loader1 = loader()
    it = iter(loader1)
    next(it)
    next(it)
    loader1.commit_step()
    assert loader1.state_dict()["next_position"] == 16
    with pytest.raises(RuntimeError):
        loader1.commit_step()


def test_tail_too_small_for_world_size():
    data = loader(count=3, size=4)
    with pytest.raises(ValueError, match="Fewer remaining"):
        len(data)
    with pytest.raises(ValueError, match="Fewer remaining"):
        next(iter(data))


@pytest.mark.parametrize("blended", [False, True])
def test_downmix_is_loader_local(tmp_path, blended):
    from nemo.collections.common.data.lhotse import get_lhotse_dataloader_from_config

    cuts = CutSet.from_cuts(dummy_cut(i) for i in range(4))
    path = tmp_path / "cuts.jsonl"
    cuts.to_file(path)
    source = {"cuts_path": str(path), "batch_size": 2, "sample_rate": 16000}
    config = {"multi_config": True, "first": source, "second": source} if blended else source
    config.update(seed=0, shard_seed=0, shuffle=False, mono_downmix=True, fault_tolerant_audio_loading=False)
    dataset = ReadIDs()
    dl = get_lhotse_dataloader_from_config(config=config, global_rank=0, world_size=1, dataset=dataset)
    assert dl.dataset.load_audio.mono_downmix is True
    assert dataset.load_audio.mono_downmix is None
    assert next(iter(dl))
