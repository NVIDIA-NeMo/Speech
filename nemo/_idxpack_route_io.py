# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared source identities and indexed manifest I/O for native-tar routes."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

try:
    from lhotse.audio.source import resolve_s3_to_local_mirror as _resolve_s3_to_local_mirror
except ImportError:
    _resolve_s3_to_local_mirror = None

_URL_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
_SUPPORTED_REMOTE_RANGE_SCHEMES = frozenset({"ais", "s3"})
_OFFSET_PATTERN = re.compile(r"^(?P<stem>.+)(?P<sub>-sub\d+)(?P<ext>\.\w+)?$")
_MANIFEST_BATCH_BYTES = 64 << 20


def indexed_source_metadata(
    path: str | Path,
    *,
    is_remote_path=None,
    remote_object_identity=None,
    remote_reader=None,
    supported_remote_range_schemes=_SUPPORTED_REMOTE_RANGE_SCHEMES,
) -> dict:
    """Return source size and a mutation-sensitive local/remote identity.

    Remote ``ais://`` and ``s3://`` sources fail closed unless AIStore exposes
    a stable version, ETag, checksum, or an equivalent identity supplied by
    the range-reader backend. Size alone is not an identity because an object
    may be replaced in place with another object of the same size.
    """
    if is_remote_path is None:
        is_remote_path = _is_remote_path
    if remote_object_identity is None:
        remote_object_identity = _remote_object_identity
    path = os.fspath(path)
    if not is_remote_path(path):
        stat = Path(path).stat()
        return {
            "path": path,
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "object_identity": None,
        }
    scheme = urlsplit(path).scheme.lower()
    if scheme not in supported_remote_range_schemes:
        raise ValueError(
            f"Unsupported remote range-read scheme {scheme!r} for {path!r}; "
            f"supported schemes are {sorted(supported_remote_range_schemes)}"
        )
    if remote_reader is None:
        from lhotse.ais import AISRangeReader

        remote_reader = AISRangeReader
    with remote_reader(path) as source:
        size = int(source.size)
        object_identity = remote_object_identity(source)
    if not object_identity:
        raise ValueError(
            f"Remote indexed source {path!r} has no stable object identity; "
            "size-only validation cannot detect same-size replacement. Require "
            "an AIStore/S3 version, ETag, checksum, or a sealed catalog backend "
            "that exposes one of those identities."
        )
    return {
        "path": path,
        "size_bytes": size,
        "mtime_ns": 0,
        "object_identity": object_identity,
    }


def manifest_entry_is_explicitly_skipped(data: Mapping, *, mapping_type=Mapping) -> bool:
    """Return whether a manifest row carries a truthy canonical skip marker."""
    if bool(data.get("_skipme", False)):
        return True
    custom = data.get("custom")
    return isinstance(custom, mapping_type) and bool(custom.get("_skipme", False))


def nemo_tar_audio_member_name(audio_filepath: str, *, offset_pattern=_OFFSET_PATTERN) -> str:
    """Normalize a NeMo tarred-manifest audio path to its actual tar member."""
    if not isinstance(audio_filepath, str) or not audio_filepath:
        raise ValueError(f"audio_filepath must be a non-empty string, got {audio_filepath!r}")
    match = offset_pattern.match(audio_filepath)
    if match is None:
        return audio_filepath
    return match.group("stem") + (match.group("ext") or "")


def _is_remote_path(path, *, url_pattern=_URL_RE) -> bool:
    """True if *path* is a URL/URI (s3://, ais://, http(s)://, gs://, …)."""
    return bool(url_pattern.match(str(path)))


def _resolve_data_path(path: str, *, resolve_s3_to_local_mirror=_resolve_s3_to_local_mirror) -> str:
    """Resolve an S3 identity to its configured local mirror when available."""
    read_path = str(path)
    if read_path.startswith("s3://") and resolve_s3_to_local_mirror is not None:
        read_path = resolve_s3_to_local_mirror(read_path)
    return read_path


def _open_data_path(path: str, *, resolve_data_path=None, is_remote_path=None):
    """
    Return a seekable file-like for *path*, suitable for the indexed
    tar readers' ``self._fh`` slot.

    Local paths get a regular ``open(path, "rb")``. URL/URI paths return an
    :class:`lhotse.ais.AISRangeReader` (imported from lhotse to keep the
    seekable-AIS wrapper as a single source of truth shared with
    :func:`lhotse.indexing._open_for_indexed_read`). Other URL schemes
    (``http://``, ``gs://``, …) currently fall through to ``AISRangeReader``
    as well — the aistore SDK is the only seekable remote backend lhotse
    exposes today; if a future backend gains a seekable wrapper, dispatch
    here.
    """
    if resolve_data_path is None:
        resolve_data_path = _resolve_data_path
    if is_remote_path is None:
        is_remote_path = _is_remote_path
    read_path = resolve_data_path(path)
    if is_remote_path(read_path):
        from lhotse.ais import AISRangeReader

        return AISRangeReader(read_path)
    return open(read_path, "rb")


def _remote_object_identity(source) -> str | None:
    direct = getattr(source, "object_identity", None)
    if direct:
        return str(direct)

    obj = getattr(source, "_obj", None)
    if obj is None:
        return None
    attributes = None
    head_v2 = getattr(obj, "head_v2", None)
    if head_v2 is not None:
        try:
            attributes = head_v2("size,version,checksum,etag")
        except Exception:  # noqa: BLE001 - V2 metadata is optional; cached V1 properties remain authoritative.
            attributes = None
    if attributes is None:
        attributes = getattr(obj, "props_cached", None)

    version = getattr(attributes, "obj_version", "") if attributes is not None else ""
    if version:
        return f"version:{version}"
    etag = getattr(attributes, "etag", "") if attributes is not None else ""
    if etag:
        return f"etag:{etag}"
    checksum = getattr(attributes, "checksum_value", "") if attributes is not None else ""
    if checksum:
        checksum_type = getattr(attributes, "checksum_type", "") or "backend"
        return f"checksum:{checksum_type}:{checksum}"
    return None


def _iter_indexed_manifest_rows(
    path: str,
    index_path: str | Path,
    *,
    open_data_path=None,
    read_index=None,
    decode_json_line=None,
    batch_bytes=_MANIFEST_BATCH_BYTES,
    mapping_type=Mapping,
):
    if open_data_path is None:
        open_data_path = _open_data_path
    if read_index is None:
        from lhotse.indexing import read_index
    if decode_json_line is None:
        from lhotse.serialization import decode_json_line
    offsets = read_index(index_path)
    if len(offsets) < 1 or int(offsets[0]) != 0:
        raise ValueError(f"Native NeMo manifest index must begin at byte zero: {index_path}")
    if len(offsets) > 1 and (offsets[1:] <= offsets[:-1]).any():
        raise ValueError(f"Native NeMo manifest index must contain strictly increasing offsets: {index_path}")

    row_index = 0
    row_count = len(offsets) - 1
    with open_data_path(path) as source:
        while row_index < row_count:
            batch_start = int(offsets[row_index])
            batch_end_index = row_index + 1
            while batch_end_index < row_count and int(offsets[batch_end_index + 1]) - batch_start <= batch_bytes:
                batch_end_index += 1
            batch_end = int(offsets[batch_end_index])
            source.seek(batch_start)
            raw = source.read(batch_end - batch_start)
            if len(raw) != batch_end - batch_start:
                raise EOFError(
                    f"Short indexed manifest read from {path!r}: requested "
                    f"[{batch_start}, {batch_end}), received {len(raw)} bytes"
                )
            while row_index < batch_end_index:
                start = int(offsets[row_index]) - batch_start
                end = int(offsets[row_index + 1]) - batch_start
                try:
                    encoded = raw[start:end].decode("utf-8")
                    data = decode_json_line(encoded)
                except (UnicodeDecodeError, json.JSONDecodeError) as ex:
                    raise ValueError(f"Malformed JSON at indexed row {row_index} in {path!r}: {ex}") from ex
                if not isinstance(data, mapping_type):
                    raise ValueError(
                        f"Native NeMo indexed row {row_index} in {path!r} must be a JSON object, "
                        f"got {type(data).__name__}"
                    )
                yield data
                row_index += 1


def _source_identity(path: str, *, resolve_data_path=None, source_metadata=None):
    if resolve_data_path is None:
        resolve_data_path = _resolve_data_path
    if source_metadata is None:
        source_metadata = indexed_source_metadata
    resolved_path = resolve_data_path(path)
    metadata = source_metadata(resolved_path)
    if metadata.get("object_identity") is None:
        stat = Path(resolved_path).stat()
        return {**metadata, "device": stat.st_dev, "inode": stat.st_ino}
    return metadata
