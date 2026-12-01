# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bound native connector bookkeeping without unlinking unread publications."""
from __future__ import annotations

import os
from functools import wraps
from typing import Any


def install_sender_metadata_cleanup(adapter: Any) -> None:
    """Prune consumed SHM identities and unused stage-zero receive tombstones.

    Args:
        adapter: The initialized native stage-zero chunk adapter.
    """
    connector = getattr(adapter, "connector", None)
    if getattr(connector, "stage_id", None) != 0:
        return
    # Keep imports local: CFG pairing/layout utilities can be imported without
    # the optional serving runtime. Only this native compatibility hook needs it.
    from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector

    if isinstance(connector, SharedMemoryConnector) and not isinstance(connector._pending_keys, _PendingSHMKeys):
        connector._pending_keys = _PendingSHMKeys(connector._pending_keys)
    cleanup = getattr(adapter, "cleanup_receiver", None)
    cancelled = getattr(adapter, "_cancelled_load_reqs", None)
    if cleanup is None or cancelled is None or getattr(adapter, "_easymagpie_sender_metadata_cleanup", False):
        return

    @wraps(cleanup)
    def cleanup_receiver(request_id: str) -> None:
        """Run native receiver cleanup, then drop the request's cancelled-load tombstone.

        Args:
            request_id: Internal request ID whose receiver state is reclaimed.
        """
        try:
            return cleanup(request_id)
        finally:
            # Stage zero has no upstream receiver or pending receive tasks.
            cancelled.discard(request_id)

    adapter.cleanup_receiver = cleanup_receiver
    adapter._easymagpie_sender_metadata_cleanup = True


def install_committed_token_dedup(adapter: Any) -> None:
    """Make the stage-zero sender judge "already sent" by committed tokens, not computed tokens.

    vLLM-Omni's ``save_async`` skips a callback while ``num_computed_tokens - num_output_placeholders`` is below the
    watermark of the last send. A preemption resets ``num_computed_tokens`` to zero, so the frame of a step that was
    in flight at preemption time is dropped and Stage 1 never receives it. The committed token count
    (``Request.num_tokens``: prompt plus committed outputs) is not reset by preemption and is monotonic within a
    segment, so it gives the same decisions as the native basis without preemption and keeps the in-flight frame
    with it. Streaming segment stops clear the outputs and the native watermark together, so the basis restarts
    with the watermark.

    Args:
        adapter: The initialized native chunk adapter. Adapters of later stages are left unchanged.
    """
    connector = getattr(adapter, "connector", None)
    if getattr(connector, "stage_id", None) != 0 or getattr(adapter, "_easymagpie_committed_token_dedup", False):
        return

    def committed_tokens(request: Any) -> int:
        """Return the committed token count of a request.

        Args:
            request: Engine request whose output is being enqueued.

        Returns:
            Prompt plus committed output tokens, unaffected by preemption.
        """
        return int(request.num_tokens)

    adapter._confirmed_num_computed_tokens = committed_tokens
    adapter._easymagpie_committed_token_dedup = True


class _PendingSHMKeys(set[str]):
    """Retain outstanding native keys, rather than every publication ever made.

    Native put/add runs on the sole save thread after the new SHM write. Before
    each add, forget only older keys whose SHM object AND lockfile are absent.
    No resource is unlinked here. Between publications the set cannot grow; at
    each publication it contains the observed outstanding resources plus the new
    key. It is not a hard bound on unread data or an acknowledgement protocol.
    """

    def add(self, key: str) -> None:
        """Forget older keys whose SHM resources are both absent, then record the new key.

        Args:
            key: SHM key of the new publication.
        """
        self.difference_update(previous for previous in tuple(self) if _publication_absent(previous))
        super().add(key)


def _publication_absent(key: str) -> bool:
    """Observe exact native POSIX names; keep entries on any uncertain result.

    Args:
        key: SHM key of an earlier publication.

    Returns:
        True only if the key is a safe name and neither its SHM object nor its lockfile exists.
    """
    if not isinstance(key, str) or not key or "/" in key or key in {".", ".."}:
        return False
    for path in (f"/dev/shm/{key}", f"/dev/shm/shm_{key}_lockfile.lock"):
        try:
            os.stat(path)
        except FileNotFoundError:
            continue
        except OSError:
            return False
        return False
    return True
