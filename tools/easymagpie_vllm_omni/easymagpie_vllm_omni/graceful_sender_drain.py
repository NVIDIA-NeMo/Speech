# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drain admitted codec payloads before graceful terminal cleanup."""
from threading import RLock
from types import MethodType


def bind_graceful_sender_drain(adapter):
    if adapter is None or getattr(adapter, '_easymagpie_graceful_drain_bound', False):
        return False
    if not all(hasattr(adapter, name) for name in ('_admit_save', '_sender_state_lock', '_sender_tokens')):
        return False
    from vllm.v1.request import RequestStatus

    aborts = {
        getattr(RequestStatus, name, None) for name in ('FINISHED_ABORTED', 'FINISHED_ERROR', 'FINISHED_IGNORED')
    }
    drains = {}
    lifecycle = RLock()
    original_admit = adapter._admit_save
    original_cleanup = adapter.cleanup_sender
    original_finish = adapter.finish_requests

    def admit(self, *args, **kwargs):
        request = kwargs.get('request', args[1] if len(args) > 1 else None)
        if request is None:
            return original_admit(*args, **kwargs)
        rid = request.external_req_id
        with lifecycle:
            with self._sender_state_lock:
                token = self._sender_tokens.get(rid)
                draining = token is not None and drains.get(rid) is token
            if draining:
                # Preserve the native admission fence for external-id reuse.
                # Existing FIFO tasks remain live; newly arriving work must
                # not join a generation already closing.
                self.record_send_failure(request.request_id, 'previous sender generation is still draining')
                return None
            task = original_admit(*args, **kwargs)
            if task is not None and task['is_finished'] and getattr(request, 'status', None) not in aborts:
                with self._sender_state_lock:
                    token = task['sender_token']
                    if self._sender_tokens.get(rid) is token and not token.cancelled:
                        drains[rid] = token
            return task

    def cleanup(self, rid):
        with lifecycle:
            with self._sender_state_lock:
                token = self._sender_tokens.get(rid)
                if token is not None and drains.get(rid) is token and token.terminal_pending and not token.cancelled:
                    # Native cleanup marks the generation cancelled here, which
                    # drops older admitted chunks before the terminal's FIFO put.
                    # Defer reclamation without cancelling that earlier audio.
                    token.cleanup_deferred = True
                    return
                drains.pop(rid, None)
            return original_cleanup(rid)

    def finish(self, request_ids, finished_status, requests=None):
        if finished_status in aborts:
            if request_ids is None:
                ids = tuple((requests or {}).keys())
            elif isinstance(request_ids, str):
                ids = (request_ids,)
            else:
                ids = tuple(request_ids)
                request_ids = ids
            with lifecycle:
                for rid in ids:
                    request = (requests or {}).get(rid)
                    external = getattr(request, 'external_req_id', None) or self.request_ids_mapping.get(rid, rid)
                    drains.pop(external, None)
                return original_finish(request_ids, finished_status, requests)
        return original_finish(request_ids, finished_status, requests)

    adapter._admit_save = MethodType(admit, adapter)
    adapter.cleanup_sender = MethodType(cleanup, adapter)
    adapter.finish_requests = MethodType(finish, adapter)
    adapter._easymagpie_graceful_drain_bound = True
    return True
