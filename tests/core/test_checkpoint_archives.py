# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint extraction keeps bounded copies and native tar validation."""

import io
import shutil
import tarfile
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from nemo.core.connectors import save_restore_connector
from nemo.core.connectors.save_restore_connector import SaveRestoreConnector

COPY_BUFFER_SIZE = 1024 * 1024


@pytest.mark.unit
@pytest.mark.parametrize('mode', ['w:', 'w:gz'])
@pytest.mark.parametrize('remote', [False, True])
def test_checkpoint_extraction_uses_bounded_large_copies(tmp_path, monkeypatch, mode, remote):
    source = tmp_path / 'model.nemo'
    payload = _archive(source, mode)
    if remote:
        client = SimpleNamespace(
            os=SimpleNamespace(path=SimpleNamespace(exists=lambda path: True)),
            download_file=lambda source_path, destination: shutil.copyfile(source, destination),
        )
        monkeypatch.setattr(save_restore_connector, 'is_multistorageclient_url', lambda path: True)
        monkeypatch.setattr(save_restore_connector, 'import_multistorageclient', lambda: client)
        source_path = 'msc://checkpoint/model.nemo'
    else:
        source_path = str(source)
    with patch.object(tarfile, 'copyfileobj', wraps=tarfile.copyfileobj) as copy:
        SaveRestoreConnector._unpack_nemo_file(source_path, str(tmp_path / 'output'))
    assert (tmp_path / 'output/model_weights.ckpt').read_bytes() == payload
    assert (tmp_path / 'output/model_config.yaml').read_bytes() == b'model: {}\n'
    payload_copies = [call for call in copy.call_args_list if len(call.args) >= 5]
    assert len(payload_copies) == 2
    assert all(call.args[4] == COPY_BUFFER_SIZE for call in payload_copies)


@pytest.mark.unit
@pytest.mark.parametrize('mode', ['w:', 'w:gz'])
@pytest.mark.parametrize('selection', ['tarinfo', 'names', 'empty'])
def test_checkpoint_extraction_preserves_member_selection(tmp_path, mode, selection):
    source = tmp_path / 'model.nemo'
    _archive(source, mode)
    members = SaveRestoreConnector._filtered_tar_info(str(source), lambda name: name.endswith('.yaml'))
    if selection == 'names':
        members = [member.name for member in members]
    elif selection == 'empty':
        members = []
    destination = tmp_path / 'output'
    SaveRestoreConnector._unpack_nemo_file(str(source), str(destination), members)
    assert not (destination / 'model_weights.ckpt').exists()
    assert (destination / 'model_config.yaml').exists() == (selection != 'empty')


@pytest.mark.unit
@pytest.mark.parametrize('remaining', [1024, COPY_BUFFER_SIZE + 512])
def test_truncated_checkpoint_still_raises_and_closes_archive(tmp_path, remaining):
    source = tmp_path / 'truncated.nemo'
    payload = b'a' * (2 * COPY_BUFFER_SIZE + 1)
    with tarfile.open(source, 'w:') as archive:
        member = tarfile.TarInfo('model_weights.ckpt')
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))
    members = SaveRestoreConnector._filtered_tar_info(str(source))
    with source.open('r+b') as stream:
        stream.truncate(members[0].offset_data + remaining)
    with pytest.raises(tarfile.ReadError, match='unexpected end of data'):
        with SaveRestoreConnector._tar_open(str(source)) as archive:
            SaveRestoreConnector._safe_extract(archive, str(tmp_path / 'output'), members)
    assert archive.closed


@pytest.mark.unit
@pytest.mark.parametrize('kind', ['parent', 'absolute', 'symlink', 'hardlink'])
def test_checkpoint_extraction_keeps_unsafe_members_out(tmp_path, kind):
    source = tmp_path / 'unsafe.nemo'
    outside = tmp_path / 'outside'
    names = {'parent': '../outside', 'absolute': str(outside), 'symlink': 'link', 'hardlink': 'link'}
    with tarfile.open(source, 'w:') as archive:
        member = tarfile.TarInfo(names[kind])
        if kind in ('symlink', 'hardlink'):
            member.type = tarfile.SYMTYPE if kind == 'symlink' else tarfile.LNKTYPE
            member.linkname = str(outside)
        archive.addfile(member)
        member = tarfile.TarInfo('safe.txt')
        member.size = 2
        archive.addfile(member, io.BytesIO(b'ok'))
    destination = tmp_path / 'output'
    SaveRestoreConnector._unpack_nemo_file(str(source), str(destination))
    assert (destination / 'safe.txt').read_bytes() == b'ok'
    assert not outside.exists()
    assert sorted(path.name for path in destination.iterdir()) == ['safe.txt']


@pytest.mark.unit
def test_checkpoint_extraction_keeps_sparse_extent_semantics(tmp_path):
    source = tmp_path / 'sparse.nemo'
    with tarfile.open(source, 'w:') as archive:
        member = tarfile.TarInfo('model_weights.ckpt')
        member.size = 5
        archive.addfile(member, io.BytesIO(b'abcde'))
    with SaveRestoreConnector._tar_open(str(source)) as archive:
        member = archive.getmember('model_weights.ckpt')
        # Exercise the native sparse copy path without relying on a platform tar executable.
        member.sparse = [(2, 3), (10, 2)]
        member.size = 16
        SaveRestoreConnector._safe_extract(archive, str(tmp_path / 'output'), [member])
    assert (tmp_path / 'output/model_weights.ckpt').read_bytes() == b'\0\0abc' + b'\0' * 5 + b'de' + b'\0' * 4


@pytest.mark.unit
def test_checkpoint_extraction_keeps_special_file_rejection(tmp_path):
    source = tmp_path / 'fifo.nemo'
    with tarfile.open(source, 'w:') as archive:
        member = tarfile.TarInfo('fifo')
        member.type = tarfile.FIFOTYPE
        archive.addfile(member)
    with pytest.raises(tarfile.SpecialFileError):
        SaveRestoreConnector._unpack_nemo_file(str(source), str(tmp_path / 'output'))
    assert not (tmp_path / 'output/fifo').exists()


def _archive(path, mode):
    payload = bytes(range(256)) * (COPY_BUFFER_SIZE // 256 + 3)
    with tarfile.open(path, mode) as archive:
        for name, data in [('model_config.yaml', b'model: {}\n'), ('model_weights.ckpt', payload)]:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return payload
