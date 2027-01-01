# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""With indexed: true, every index must be pre-built: NeMo raises MissingIndexError instead of building it."""
import json

import pytest
from lhotse import CutSet
from lhotse.indexing import create_jsonl_index, create_tar_index, index_file_path
from lhotse.testing.dummies import DummyManifest
from omegaconf import OmegaConf

from nemo.collections.common.data.lhotse.dataloader import (
    get_lhotse_sampler_from_config,
    make_structured_with_schema_warnings,
)
from nemo.collections.common.data.lhotse.indexed_adapters import IndexedTarMemberReader, MissingIndexError
from nemo.collections.common.data.lhotse.indexed_adapters import create_tar_index as create_nemo_tar_index


@pytest.mark.unit
def test_from_shar_gets_auto_create_index_false(monkeypatch):
    # Remote Shar directories can't be listed by NeMo, so Lhotse must refuse to build their indexes.
    from nemo.collections.common.data.lhotse.cutset import read_cutset_from_config

    calls = []

    def fake_from_shar(fields=None, in_dir=None, *, indexed=None, auto_create_index=True, **kwargs):
        calls.append({"indexed": indexed, "auto_create_index": auto_create_index})
        return DummyManifest(CutSet, begin_id=0, end_id=2)

    monkeypatch.setattr(CutSet, "from_shar", staticmethod(fake_from_shar))
    read_cutset_from_config(
        OmegaConf.create({"shar_path": "ais://bucket/shar", "indexed": True, "force_finite": True})
    )
    assert calls == [{"indexed": True, "auto_create_index": False}]


@pytest.fixture
def lhotse_path(tmp_path):
    cuts = DummyManifest(CutSet, begin_id=0, end_id=20, with_data=False)
    for c in cuts:
        c.duration = 1.0
    path = tmp_path / "cuts.jsonl"
    cuts.to_file(path)
    return path


@pytest.fixture
def nemo_path(tmp_path):
    path = tmp_path / "nemo_manifest.json"
    with path.open("w") as f:
        for i in range(20):
            print(json.dumps({"audio_filepath": f"{i}.wav", "duration": 1.0, "text": "x"}), file=f)
    return path


def _cfg(sources, **overrides):
    return {
        "use_lhotse": True,
        "seed": 0,
        "shard_seed": 0,
        "shuffle": True,
        "num_workers": 0,
        "indexed": True,
        "force_map_dataset": True,
        "batch_size": 2,
        "input_cfg": [{"weight": 1.0, **src} for src in sources],
        **overrides,
    }


def _sampler_cuts(cfg):
    config = make_structured_with_schema_warnings(OmegaConf.create(cfg))
    sampler, _ = get_lhotse_sampler_from_config(config, global_rank=0, world_size=1)
    (cuts,) = sampler.cuts
    return cuts


def _nemo(path, **kw):
    return {"type": "nemo", "manifest_filepath": str(path), **kw}


def _lhotse(path, **kw):
    return {"type": "lhotse", "cuts_path": str(path), **kw}


@pytest.fixture
def shar_dir(tmp_path):
    import numpy as np
    import soundfile as sf
    from lhotse import Recording

    cuts = []
    for i in range(4):
        wav = tmp_path / f"{i}.wav"
        sf.write(wav, np.zeros(1600, dtype=np.float32), 16000)
        cuts.append(Recording.from_file(wav).to_cut())
    out = tmp_path / "shar"
    out.mkdir()
    CutSet(cuts).to_shar(out, fields={"recording": "wav"}, shard_size=2, compress_jsonl=False)
    for p in out.glob("*.idx"):  # start without indexes, whatever the Shar writer does
        p.unlink()
    return out


@pytest.fixture
def nemo_tarred_paths(tmp_path):
    import io
    import tarfile

    import numpy as np
    import soundfile as sf

    tar_path, manifest_path = tmp_path / "audio_0.tar", tmp_path / "manifest_0.json"
    with tarfile.open(tar_path, "w") as tar, manifest_path.open("w") as mf:
        for i in range(4):
            buf = io.BytesIO()
            sf.write(buf, np.zeros(1600, dtype=np.float32), 16000, format="WAV")
            info = tarfile.TarInfo(f"{i}.wav")
            info.size = buf.tell()
            buf.seek(0)
            tar.addfile(info, buf)
            print(json.dumps({"audio_filepath": f"{i}.wav", "duration": 0.1, "text": "x", "shard_id": 0}), file=mf)
    return manifest_path, tar_path


def _all_sources(paths):
    lhotse_path, nemo_path, shar, (tarred_manifest, tar) = paths
    return {
        "nemo": (_nemo(nemo_path), [nemo_path]),
        "lhotse": (_lhotse(lhotse_path), [lhotse_path]),
        "lhotse_shar": ({"type": "lhotse_shar", "shar_path": str(shar)}, sorted(shar.glob("*.*[lr]"))),
        "nemo_tarred": (
            {"type": "nemo_tarred", "manifest_filepath": str(tarred_manifest), "tarred_audio_filepaths": str(tar)},
            [tarred_manifest, tar],
        ),
    }


@pytest.mark.unit
@pytest.mark.parametrize("source", ["nemo", "lhotse", "lhotse_shar", "nemo_tarred"])
@pytest.mark.parametrize("stateful", [True, False])
def test_indexed_read_requires_prebuilt_indexes(lhotse_path, nemo_path, shar_dir, nemo_tarred_paths, source, stateful):
    # A missing index is an error at startup, and no index is built next to the data.
    src, data_files = _all_sources((lhotse_path, nemo_path, shar_dir, nemo_tarred_paths))[source]
    data_files = [f for f in data_files if f.suffix in (".jsonl", ".json", ".tar")]
    cfg = _cfg([src], use_stateful_dataloader=stateful)
    with pytest.raises(MissingIndexError, match="build_indexes.py") as exc:
        _sampler_cuts(cfg)
    assert str(data_files[0]) in str(exc.value)
    assert not any(f.with_name(f.name + ".idx").exists() for f in data_files)

    # With the indexes built ahead of time, the source is read through them.
    for f in data_files:
        if f.suffix == ".tar" and source == "nemo_tarred":
            create_nemo_tar_index(f, f.with_name(f.name + ".idx"))
        elif f.suffix == ".tar":
            create_tar_index(f)
        else:
            create_jsonl_index(f)
    assert _sampler_cuts(cfg).is_indexed


@pytest.mark.unit
def test_missing_index_error_respects_indexes_root(nemo_path, tmp_path):
    idx_root = tmp_path / "idx_root"
    create_jsonl_index(nemo_path)  # next to the data, but the config points at indexes_root
    cfg = _cfg([_nemo(nemo_path)], indexes_root=str(idx_root))
    with pytest.raises(MissingIndexError, match=str(idx_root)):
        _sampler_cuts(cfg)
    create_jsonl_index(nemo_path, output_path=index_file_path(nemo_path, str(idx_root)))
    assert _sampler_cuts(cfg).is_indexed


@pytest.mark.unit
def test_standalone_tar_reader_keeps_auto_building_by_default(nemo_tarred_paths):
    # The standalone reader's default is unchanged: it builds a missing index. Only the dataloader adapters
    # pass auto_create_index=False.
    _, tar = nemo_tarred_paths
    idx = tar.with_name(tar.name + ".idx")
    reader = IndexedTarMemberReader(tar)
    assert idx.exists()
    assert len(reader) == 4
    name, payload = reader[0]
    assert name == "0.wav" and payload[:4] == b"RIFF"


@pytest.mark.unit
@pytest.mark.parametrize("adjacent", [True, False])
def test_tar_reader_auto_create_index_false_requires_prebuilt_index(nemo_tarred_paths, tmp_path, adjacent):
    _, tar = nemo_tarred_paths
    idx = tar.with_name(tar.name + ".idx") if adjacent else tmp_path / "elsewhere" / "audio_0.tar.idx"
    idx.parent.mkdir(exist_ok=True)
    with pytest.raises(MissingIndexError):
        IndexedTarMemberReader(tar, idx_path=idx, auto_create_index=False)
    assert not idx.exists()
    create_nemo_tar_index(tar, idx)
    reader = IndexedTarMemberReader(tar, idx_path=idx, auto_create_index=False)
    assert [reader[i][0] for i in range(len(reader))] == [f"{i}.wav" for i in range(4)]


@pytest.mark.unit
@pytest.mark.parametrize("form", ["scalar", "list", "weighted"])
def test_metadata_only_shar_reads_prebuilt_indexes(shar_dir, form):
    from nemo.collections.common.data.lhotse.cutset import read_cutset_from_config

    shar_path = {"scalar": str(shar_dir), "list": [str(shar_dir)], "weighted": [[str(shar_dir), 1.0]]}[form]
    cfg = OmegaConf.create(
        {"shar_path": shar_path, "metadata_only": True, "indexed": True, "force_finite": True, "shard_seed": 0}
    )
    with pytest.raises(MissingIndexError):
        read_cutset_from_config(cfg)

    for f in shar_dir.glob("cuts.*.jsonl"):
        create_jsonl_index(f)
    cuts, _ = read_cutset_from_config(cfg)
    assert sorted(c.id for c in cuts) == sorted(c.id for c in CutSet.from_shar(in_dir=shar_dir))
    assert not list(shar_dir.glob("*.idx.idx"))


@pytest.mark.unit
@pytest.mark.parametrize("indexed", ["omitted", None])
def test_cuts_path_with_indexes_root_requires_prebuilt_index(lhotse_path, tmp_path, indexed):
    # Lhotse reads indexed when indexed is unset and an index path is given.
    from nemo.collections.common.data.lhotse.cutset import read_cutset_from_config

    idx_root = tmp_path / "idx_root"
    cfg = {"cuts_path": str(lhotse_path), "indexes_root": str(idx_root)}
    if indexed != "omitted":
        cfg["indexed"] = indexed
    cfg = OmegaConf.create(cfg)
    with pytest.raises(MissingIndexError):
        read_cutset_from_config(cfg)
    assert not idx_root.exists() and not lhotse_path.with_name(lhotse_path.name + ".idx").exists()

    create_jsonl_index(lhotse_path, output_path=index_file_path(lhotse_path, str(idx_root)))
    cuts, _ = read_cutset_from_config(cfg)
    assert cuts.is_indexed and len(cuts) == 20


@pytest.mark.unit
def test_cuts_path_indexed_false_streams_without_index(lhotse_path, tmp_path):
    from nemo.collections.common.data.lhotse.cutset import read_cutset_from_config

    idx_root = tmp_path / "idx_root"
    cfg = OmegaConf.create({"cuts_path": str(lhotse_path), "indexes_root": str(idx_root), "indexed": False})
    cuts, _ = read_cutset_from_config(cfg)
    assert not cuts.is_indexed and len(list(cuts)) == 20
    assert not idx_root.exists()
