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

import os
import tarfile
from io import BytesIO

import pytest

from nemo.collections.common.data.lhotse import indexed_adapters


def test_remote_path_is_preserved_without_optional_mirror_resolver(monkeypatch):
    monkeypatch.setattr(indexed_adapters, "_resolve_s3_to_local_mirror", None)

    remote_path = "s3://bucket/audio.tar"
    assert indexed_adapters._resolve_data_path(remote_path) == remote_path


def test_create_tar_index_uses_unique_tmp_and_cleans_up_on_error(tmp_path, monkeypatch):
    tar_path = tmp_path / "audio.tar"
    with tarfile.open(tar_path, "w") as tar:
        payload = b"abc"
        info = tarfile.TarInfo(name="a.wav")
        info.size = len(payload)
        tar.addfile(info, BytesIO(payload))

    idx_path = tmp_path / "audio.idx"
    seen_tmp = []

    def fail_replace(src, dst):
        seen_tmp.append(src)
        raise OSError("replace failed")

    monkeypatch.setattr(indexed_adapters.os, "replace", fail_replace)

    for _ in range(2):
        with pytest.raises(OSError, match="replace failed"):
            indexed_adapters.create_tar_index(tar_path, idx_path)

    assert len(seen_tmp) == 2
    assert seen_tmp[0] != seen_tmp[1]
    assert not any(os.path.exists(p) for p in seen_tmp)
    assert not idx_path.exists()
