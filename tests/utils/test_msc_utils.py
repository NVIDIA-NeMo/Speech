# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

from pathlib import Path
from unittest import mock

import pytest
from nemo.utils.msc_utils import is_multistorageclient_url


def test_is_multistorageclient_url_with_msc_not_installed():
    with mock.patch("nemo.utils.msc_utils.HAVE_MSC", False):
        assert not is_multistorageclient_url("/tmp/path/to/data.bin")
        assert not is_multistorageclient_url(Path("/tmp/path/to/data.bin"))

        with pytest.raises(ValueError):
            is_multistorageclient_url("msc://profile/path/to/data.bin")


def test_is_multistorageclient_url_with_msc_installed():
    with mock.patch("nemo.utils.msc_utils.HAVE_MSC", True):
        assert is_multistorageclient_url("msc://profile/path/to/data.bin")
        assert not is_multistorageclient_url("/tmp/path/to/data.bin")


def test_make_nemo_file_from_folder_with_multistorageclient_tar_closed_before_upload(
    tmp_path, monkeypatch
):
    """msc.upload_file must be called after the tarfile context has closed and flushed end-of-archive blocks (#16723)."""
    import os
    import tarfile

    from nemo.core.connectors import save_restore_connector

    src = tmp_path / "src"
    src.mkdir()
    (src / "model_config.yaml").write_text("target: dummy\n")
    (src / "model_weights.ckpt").write_bytes(b"x" * 1024 * 1024)

    uploaded_files = []

    class MockMSC:
        @staticmethod
        def upload_file(remote_url, local_path):
            assert os.path.exists(local_path)
            with tarfile.open(local_path, "r:") as tar:
                members = tar.getmembers()
                assert len(members) >= 2
                member_names = {os.path.basename(m.name) for m in members}
                assert {"model_config.yaml", "model_weights.ckpt"}.issubset(
                    member_names
                )
            uploaded_files.append((remote_url, os.path.getsize(local_path)))

    monkeypatch.setattr(
        save_restore_connector,
        "import_multistorageclient",
        lambda: MockMSC,
    )

    save_restore_connector.SaveRestoreConnector._make_nemo_file_from_folder_with_multistorageclient(
        "msc://bucket/model.nemo", str(src)
    )

    assert len(uploaded_files) == 1
    assert uploaded_files[0][0] == "msc://bucket/model.nemo"
    assert uploaded_files[0][1] > 1024 * 1024
