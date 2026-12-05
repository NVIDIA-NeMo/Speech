#!/usr/bin/env python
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

from __future__ import annotations

import json
from collections.abc import Mapping
from itertools import zip_longest
from pathlib import Path
from types import SimpleNamespace

from lhotse.index_pack import IndexPack
from lhotse.indexing import index_file_path
from lhotse.serialization import decode_json_line as _decode_json_line

from nemo import _idxpack_route_io as _route_io

_MANIFEST_REUSE_BATCH_BYTES = 64 << 20
_NATIVE_TAR_ROUTE_REUSE_WORKER_PACK = None


class _RouteSignatureMismatch(ValueError):
    pass


def _summary_counts(**counts):
    return tuple(
        counts[name]
        for name in (
            "records_checked",
            "jsonl_collections_checked",
            "skip_marker_records",
            "top_level_skip_marker_records",
            "custom_skip_marker_records",
            "errors",
            "errors_reported",
        )
    )


def _resolve_local_sidecar(path: str, indexes_root) -> Path:
    idx_path = index_file_path(path, indexes_root)
    if _route_io._is_remote_path(idx_path):
        raise ValueError(
            "Index-pack conversion requires local .idx sidecars; " f"resolved {path} to remote sidecar {idx_path}."
        )
    return Path(idx_path)


def _native_tar_routing_signature(
    data: Mapping, *, path: str, row_index: int, skip_marker=None, member_name=None
) -> tuple:
    manifest_entry_is_explicitly_skipped = skip_marker or _route_io.manifest_entry_is_explicitly_skipped
    nemo_tar_audio_member_name = member_name or _route_io.nemo_tar_audio_member_name
    if not isinstance(data, Mapping):
        raise ValueError(
            f"Native-tar manifest row {row_index} in {path!r} must be a JSON object, " f"got {type(data).__name__}"
        )
    top_level_marker = bool(data.get("_skipme", False))
    custom = data.get("custom")
    custom_marker = isinstance(custom, Mapping) and bool(custom.get("_skipme", False))
    if manifest_entry_is_explicitly_skipped(data):
        return "skip", top_level_marker, custom_marker
    try:
        audio_filepath = data["audio_filepath"]
    except KeyError as error:
        raise ValueError(f"Native-tar manifest row {row_index} in {path!r} is missing audio_filepath") from error
    return "audio", nemo_tar_audio_member_name(audio_filepath)


def _iter_packed_manifest_shard_rows(
    collection, shard_index: int, *, open_data_path=None, decode_line=None, batch_bytes=_MANIFEST_REUSE_BATCH_BYTES
):
    _open_data_path = open_data_path or _route_io._open_data_path
    decode_json_line = decode_line or _decode_json_line
    _MANIFEST_REUSE_BATCH_BYTES = batch_bytes
    path = collection.path_for_shard(shard_index)
    row_count = collection.shard_length(shard_index)
    row_index = 0
    with _open_data_path(path) as source:
        while row_index < row_count:
            first = collection.locate_in_shard(shard_index, row_index)
            batch_start = first.start
            batch_end_index = row_index + 1
            batch_end = first.end
            while batch_end_index < row_count:
                candidate = collection.locate_in_shard(shard_index, batch_end_index)
                if candidate.path != path:
                    raise ValueError("Packed manifest shard changed paths within one shard")
                if candidate.end - batch_start > _MANIFEST_REUSE_BATCH_BYTES:
                    break
                batch_end_index += 1
                batch_end = candidate.end
            source.seek(batch_start)
            raw = source.read(batch_end - batch_start)
            if len(raw) != batch_end - batch_start:
                raise EOFError(
                    f"Short packed manifest read from {path!r}: requested "
                    f"[{batch_start}, {batch_end}), received {len(raw)} bytes"
                )
            while row_index < batch_end_index:
                location = collection.locate_in_shard(shard_index, row_index)
                try:
                    data = decode_json_line(
                        raw[location.start - batch_start : location.end - batch_start].decode("utf-8")
                    )
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    raise ValueError(f"Malformed JSON at packed row {row_index} in {path!r}: {error}") from error
                yield data
                row_index += 1


def _compare_native_tar_route_signatures(
    source_manifest_collection,
    source_route_collection,
    source_spec,
    target_spec,
    *,
    indexes_root,
    source_identity=None,
    resolve_sidecar=None,
    packed_rows=None,
    indexed_rows=None,
    routing_signature=None,
    mismatch_type=_RouteSignatureMismatch,
    summary_factory=_summary_counts,
):
    _source_identity = source_identity or _route_io._source_identity
    _resolve_local_sidecar = resolve_sidecar or globals()["_resolve_local_sidecar"]
    _iter_packed_manifest_shard_rows = packed_rows or globals()["_iter_packed_manifest_shard_rows"]
    _iter_indexed_manifest_rows = indexed_rows or _route_io._iter_indexed_manifest_rows
    _native_tar_routing_signature = routing_signature or globals()["_native_tar_routing_signature"]
    NativeTarRouteSignatureMismatch = mismatch_type
    IndexPackRecordValidationSummary = summary_factory
    if source_spec.tar_paths != target_spec.tar_paths:
        raise ValueError("Native-tar route reuse requires exact ordered tar paths")
    if len(source_spec.manifest_paths) != len(target_spec.manifest_paths):
        raise ValueError(
            "Native-tar route reuse manifest shard count changed: "
            f"source={len(source_spec.manifest_paths)}, target={len(target_spec.manifest_paths)}"
        )

    records_checked = 0
    skip_marker_records = 0
    top_level_skip_marker_records = 0
    custom_skip_marker_records = 0
    missing = object()
    for shard_index, (source_manifest_path, target_manifest_path) in enumerate(
        zip(source_spec.manifest_paths, target_spec.manifest_paths, strict=True)
    ):
        source_size = source_manifest_collection.source_size_for_shard(shard_index)
        current_source_size = int(_source_identity(source_manifest_path)["size_bytes"])
        if source_size != current_source_size:
            raise ValueError(
                f"Authenticated source manifest size changed at shard {shard_index}: "
                f"packed={source_size}, current={current_source_size}, path={source_manifest_path!r}"
            )
        target_index_path = _resolve_local_sidecar(target_manifest_path, indexes_root)
        source_rows = _iter_packed_manifest_shard_rows(source_manifest_collection, shard_index)
        target_rows = _iter_indexed_manifest_rows(target_manifest_path, target_index_path)
        route_rows = source_route_collection.shard_length(shard_index)
        shard_records_checked = 0
        for row_index, (source_data, target_data) in enumerate(
            zip_longest(source_rows, target_rows, fillvalue=missing)
        ):
            if source_data is missing or target_data is missing:
                raise NativeTarRouteSignatureMismatch(
                    f"Native-tar route reuse row count changed at shard {shard_index}: "
                    f"source_route_rows={route_rows}, mismatch_at={row_index}"
                )
            source_signature = _native_tar_routing_signature(
                source_data, path=source_manifest_path, row_index=row_index
            )
            target_signature = _native_tar_routing_signature(
                target_data, path=target_manifest_path, row_index=row_index
            )
            if source_signature != target_signature:
                raise NativeTarRouteSignatureMismatch(
                    f"Native-tar routing signature changed at shard={shard_index} row={row_index}: "
                    f"source={source_signature!r}, target={target_signature!r}, "
                    f"source_manifest={source_manifest_path!r}, target_manifest={target_manifest_path!r}"
                )
            top_level_marker = bool(target_data.get("_skipme", False))
            custom = target_data.get("custom")
            custom_marker = isinstance(custom, Mapping) and bool(custom.get("_skipme", False))
            skip_marker_records += int(top_level_marker or custom_marker)
            top_level_skip_marker_records += int(top_level_marker)
            custom_skip_marker_records += int(custom_marker)
            records_checked += 1
            shard_records_checked += 1
        if shard_records_checked != route_rows:
            raise ValueError(
                f"Native-tar route reuse did not validate every source route row at shard {shard_index}: "
                f"checked={shard_records_checked}, route_rows={route_rows}"
            )

    return IndexPackRecordValidationSummary(
        records_checked=records_checked,
        jsonl_collections_checked=1,
        skip_marker_records=skip_marker_records,
        top_level_skip_marker_records=top_level_skip_marker_records,
        custom_skip_marker_records=custom_skip_marker_records,
        errors=0,
        errors_reported=0,
    )


def _copy_packed_array_shards(collection, output_paths: tuple[Path, ...]) -> None:
    if not collection.is_array or collection.value_dtype != "uint32":
        raise ValueError("Only packed uint32 array collections can be reused")
    if collection.sequence_count != len(output_paths):
        raise ValueError(
            f"Packed array shard count changed during reuse: {collection.sequence_count} != {len(output_paths)}"
        )
    pack = collection.pack
    pack._ensure_open()
    with pack.path.open("rb") as source:
        for shard_index, output_path in enumerate(output_paths):
            segment_id, _ = pack._sequence(collection.sequence_start + shard_index)
            segment = pack._segment(segment_id)
            expected_size = collection.shard_length(shard_index) * 4
            if segment[6] != expected_size:
                raise ValueError(
                    f"Packed route payload size mismatch at shard {shard_index}: {segment[6]} != {expected_size}"
                )
            pack.verify_segment(segment_id)
            source.seek(segment[1])
            remaining = expected_size
            with output_path.open("xb") as output:
                while remaining:
                    chunk = source.read(min(8 * 1024 * 1024, remaining))
                    if not chunk:
                        raise EOFError(
                            f"Short source-pack route read at shard {shard_index}: {remaining} bytes remain"
                        )
                    output.write(chunk)
                    remaining -= len(chunk)


def initialize_route_reuse_worker(source_pack_path: str) -> None:
    global _NATIVE_TAR_ROUTE_REUSE_WORKER_PACK
    _NATIVE_TAR_ROUTE_REUSE_WORKER_PACK = IndexPack(source_pack_path)
    _NATIVE_TAR_ROUTE_REUSE_WORKER_PACK._ensure_open()


def reuse_route_worker(task):
    """Reuse authenticated routes without loading training modules."""
    if _NATIVE_TAR_ROUTE_REUSE_WORKER_PACK is None:
        raise RuntimeError("Native-tar route reuse worker was not initialized")
    (
        map_index,
        manifest_key,
        route_key,
        source_manifest_paths,
        source_tar_paths,
        target_manifest_paths,
        target_tar_paths,
        indexes_root,
        output_paths,
    ) = task
    source_pack = _NATIVE_TAR_ROUTE_REUSE_WORKER_PACK
    source_manifest = source_pack.collection(manifest_key)
    source_route = source_pack.collection(route_key)
    paths = tuple(Path(path) for path in output_paths)
    source_spec = SimpleNamespace(manifest_paths=source_manifest_paths, tar_paths=source_tar_paths)
    target_spec = SimpleNamespace(manifest_paths=target_manifest_paths, tar_paths=target_tar_paths)
    try:
        summary = _compare_native_tar_route_signatures(
            source_manifest,
            source_route,
            source_spec,
            target_spec,
            indexes_root=indexes_root,
        )
    except _RouteSignatureMismatch as error:
        if any(path.exists() for path in paths):
            raise RuntimeError("Native-tar route mismatch left a partial reused array") from error
        return map_index, None, str(error)
    _copy_packed_array_shards(source_route, paths)
    return map_index, summary, None
