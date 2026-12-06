# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Blends that Lhotse can't checkpoint or shard are rejected when the dataloader is built, with an actionable error.

(a) A stateful loader whose blend has a part that isn't indexed: the error names that part.
(b) An iterable blend of indexed sources read by several shards with ``shard_seed='randomized'``.
"""
import json
from itertools import islice

import pytest
from lhotse import CutSet
from lhotse.indexing import create_jsonl_index
from lhotse.testing.dummies import DummyManifest
from omegaconf import OmegaConf

from nemo.collections.common.data.lhotse.dataloader import (
    get_lhotse_dataloader_from_config,
    get_lhotse_sampler_from_config,
    make_structured_with_schema_warnings,
)


class _Identity:
    def __getitem__(self, cuts):
        return cuts


@pytest.fixture
def lhotse_cuts_paths(tmp_path):
    """Two Lhotse JSONL manifests: ``a`` has an .idx sidecar, ``b`` doesn't (yet)."""
    paths = {}
    for name, begin in (("a", 0), ("b", 100)):
        cuts = DummyManifest(CutSet, begin_id=begin, end_id=begin + 20, with_data=False)
        for c in cuts:
            c.duration = 1.0
        path = tmp_path / f"cuts_{name}.jsonl"
        cuts.to_file(path)
        paths[name] = path
    create_jsonl_index(paths["a"])
    return paths


@pytest.fixture
def nemo_manifest_path(tmp_path):
    path = tmp_path / "nemo_manifest.json"
    with path.open("w") as f:
        for i in range(20):
            print(json.dumps({"audio_filepath": f"{i}.wav", "duration": 1.0, "text": "x"}), file=f)
    return path


def _blend(paths, **overrides):
    return {
        "use_lhotse": True,
        "seed": 0,
        "shard_seed": 0,
        "shuffle": True,
        "num_workers": 0,
        "use_stateful_dataloader": True,
        "force_map_dataset": True,
        "use_bucketing": True,
        "num_buckets": 2,
        "bucket_duration_bins": [1.5],
        "batch_duration": 3.0,
        "bucket_buffer_size": 20,
        "shuffle_buffer_size": 20,
        "concurrent_bucketing": False,
        "input_cfg": [
            {"type": "group", "input_cfg": [{"weight": 0.5, **src} for src in paths]},
        ],
        **overrides,
    }


def _lhotse_sources(paths):
    return [{"type": "lhotse", "cuts_path": str(p)} for p in (paths["a"], paths["b"])]


def _build_loader(cfg, world_size=1):
    return get_lhotse_dataloader_from_config(
        OmegaConf.create(cfg), global_rank=0, world_size=world_size, dataset=_Identity()
    )


def _build_sampler(cfg, world_size=1):
    config = make_structured_with_schema_warnings(OmegaConf.create(cfg))
    return get_lhotse_sampler_from_config(config, global_rank=0, world_size=world_size)


_NO_BUCKETING = {"use_bucketing": False, "bucket_duration_bins": None, "batch_size": 2}


@pytest.mark.unit
@pytest.mark.parametrize("overrides", [{}, _NO_BUCKETING])
def test_stateful_blend_of_indexed_and_streamed_lhotse_sources_raises(lhotse_cuts_paths, overrides):
    # cuts_a.jsonl (has .idx) is indexed; cuts_b.jsonl opts out and streams.
    sources = _lhotse_sources(lhotse_cuts_paths)
    sources[1]["indexed"] = False
    with pytest.raises(ValueError, match="requires indexed lazy inputs, but LazyJsonlIterator is not indexed"):
        _build_loader(_blend(sources, **overrides))


@pytest.mark.unit
def test_stateful_blend_of_nemo_and_indexed_lhotse_sources_raises(lhotse_cuts_paths, nemo_manifest_path):
    sources = [
        {"type": "nemo", "manifest_filepath": str(nemo_manifest_path), "indexed": False},
        {"type": "lhotse", "cuts_path": str(lhotse_cuts_paths["a"])},
    ]
    with pytest.raises(ValueError, match="LazyJsonlIterator is not indexed") as exc:
        _build_loader(_blend(sources))
    assert "LazyCutMixer" not in str(exc.value)


@pytest.mark.unit
def test_blend_of_indexed_and_streamed_sources_without_stateful_loader(lhotse_cuts_paths):
    _build_loader(_blend(_lhotse_sources(lhotse_cuts_paths), use_stateful_dataloader=False))


@pytest.mark.unit
def test_bucketing_blend_of_indexed_sources_checkpoints(lhotse_cuts_paths):
    create_jsonl_index(lhotse_cuts_paths["b"])
    sampler, _ = _build_sampler(_blend(_lhotse_sources(lhotse_cuts_paths), indexed=True))
    batches = list(islice(iter(sampler), 3))
    assert len(batches) == 3
    sampler.state_dict()


def _iterable_indexed_blend(paths, **overrides):
    create_jsonl_index(paths["b"])
    cfg = _blend(
        _lhotse_sources(paths),
        indexed=True,
        force_map_dataset=False,
        force_iterable_dataset=True,
        use_bucketing=False,
        bucket_duration_bins=None,
        batch_size=2,
    )
    cfg.update(overrides)
    return cfg


@pytest.mark.unit
@pytest.mark.parametrize("num_workers,world_size", [(2, 1), (0, 2), (1, 2)])
def test_indexed_iterable_blend_multi_shard_randomized_shard_seed_raises(lhotse_cuts_paths, num_workers, world_size):
    cfg = _iterable_indexed_blend(lhotse_cuts_paths, shard_seed="randomized", num_workers=num_workers)
    with pytest.raises(ValueError, match="Set an integer shard_seed"):
        _build_loader(cfg, world_size=world_size)


@pytest.mark.unit
@pytest.mark.parametrize(
    "overrides,world_size",
    [
        ({"shard_seed": 1234, "num_workers": 2}, 2),  # integer seed: disjoint slices, no duplication
        ({"shard_seed": "trng", "num_workers": 2}, 1),  # Lhotse accepts 'trng'
        ({"shard_seed": "randomized", "num_workers": 0}, 1),  # single shard
    ],
)
def test_indexed_iterable_blend_passing_shard_seeds(lhotse_cuts_paths, overrides, world_size):
    _build_sampler(_iterable_indexed_blend(lhotse_cuts_paths, **overrides), world_size=world_size)


@pytest.mark.unit
def test_streaming_iterable_blend_randomized_shard_seed_is_allowed(lhotse_cuts_paths):
    # Lhotse only restricts 'randomized' for blends of indexed sources.
    cfg = _iterable_indexed_blend(
        lhotse_cuts_paths, shard_seed="randomized", num_workers=2, indexed=False, use_stateful_dataloader=False
    )
    _build_sampler(cfg, world_size=1)


@pytest.fixture
def noise_cuts_path(tmp_path):
    cuts = DummyManifest(CutSet, begin_id=500, end_id=505, with_data=False)
    for c in cuts:
        c.duration = 1.0
    path = tmp_path / "noise.jsonl"
    cuts.to_file(path)
    return path


@pytest.mark.unit
def test_indexed_blend_with_streamed_noise_names_the_mixer(lhotse_cuts_paths, noise_cuts_path):
    # Every data source is indexed but the noise streams: the error must name the mixer and noise_path.
    create_jsonl_index(lhotse_cuts_paths["b"])
    noise_path = {"cuts_path": str(noise_cuts_path), "indexed": False}
    cfg = _blend(_lhotse_sources(lhotse_cuts_paths), indexed=True, noise_path=noise_path)
    with pytest.raises(ValueError, match="LazyCutMixer") as exc:
        _build_loader(cfg)
    assert "because noise_path is not indexed" in str(exc.value)
    assert "LazyJsonlIterator" not in str(exc.value)


@pytest.mark.unit
def test_bucketing_indexed_blend_with_indexed_noise_checkpoints(lhotse_cuts_paths, noise_cuts_path):
    create_jsonl_index(lhotse_cuts_paths["b"])
    create_jsonl_index(noise_cuts_path)
    cfg = _blend(_lhotse_sources(lhotse_cuts_paths), indexed=True, noise_path=str(noise_cuts_path))
    sampler, _ = _build_sampler(cfg)
    assert len(list(islice(iter(sampler), 3))) == 3
    sampler.state_dict()
