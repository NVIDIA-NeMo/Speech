# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""EasyMagpie state kept on the Stage-0 chunk transfer adapter."""
from __future__ import annotations

import logging
from functools import wraps
from typing import Any

logger = logging.getLogger(__name__)

_STREAM_STATE = (
    "_emp_frame_buffer",
    "_emp_frame_buffer_base",
    "_emp_seen_frames",
    "_emp_request_speech_delay",
    "_emp_emitted_frames",
    "_emp_emitted_chunks",
)


def install_stream_state_release(adapter: Any) -> None:
    """Release a request's codec stream state when the adapter reclaims its sender state.

    A request that ends without a terminal chunk, such as an aborted one, otherwise keeps its
    buffered frames for the lifetime of the process.

    Args:
        adapter: Stage-0 chunk transfer adapter.
    """
    clear = getattr(adapter, "_clear_sender_state_locked", None)
    if clear is None or getattr(adapter, "_easymagpie_stream_state_release", False):
        return

    @wraps(clear)
    def clear_sender_state(external_req_id: str) -> None:
        clear(external_req_id)
        for name in _STREAM_STATE:
            state = getattr(adapter, name, None)
            if state is not None:
                state.pop(external_req_id, None)

    adapter._clear_sender_state_locked = clear_sender_state
    adapter._easymagpie_stream_state_release = True


def install_committed_token_dedup(adapter: Any) -> None:
    """Make the stage-zero sender judge "already sent" by committed tokens, not computed tokens.

    vLLM-Omni skips a save while ``num_computed_tokens - num_output_placeholders`` is below the watermark of the last
    send. A preemption resets ``num_computed_tokens`` to zero, so the frame of a step that was in flight at preemption
    time is dropped and Stage 1 never receives it. The committed token count (``Request.num_tokens``: prompt plus
    committed outputs) is not reset by preemption and is monotonic within a segment, so it gives the same decisions as
    the native basis without preemption and keeps the in-flight frame with it. Streaming segment stops clear the
    native watermark, so the basis restarts with the watermark.

    The Stage-0 schedulers of both profiles install it: ``EasyMagpieARAsyncScheduler`` and, for CFG,
    ``CFGPairingTransferFilter``.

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


def patch_sender_terminal_drain() -> None:
    """Send the chunks queued ahead of a request's terminal when the request finishes.

    vLLM-Omni 0.32 cancels a sender generation in ``cleanup_sender`` even while its terminal chunk is queued, and the
    save loop then drops every queued non-terminal chunk of that generation. A parked stream ended by its final input
    update loses its codec tail that way. With this patch such a generation retires instead: it admits no new chunk and
    reports no active sender, but sends everything it admitted, and is reclaimed after its terminal.
    """
    from vllm_omni.distributed.omni_connectors.transfer_adapter.chunk_transfer_adapter import OmniChunkTransferAdapter

    cleanup = OmniChunkTransferAdapter.cleanup_sender
    if getattr(cleanup, "_easymagpie_patched", False):
        return
    admit = OmniChunkTransferAdapter._admit_save
    has_active_sender = OmniChunkTransferAdapter.has_active_sender

    @wraps(cleanup)
    def cleanup_sender(self, external_req_id: str) -> None:
        with self._sender_state_lock:
            sender_token = self._sender_tokens.get(external_req_id)
            if sender_token is not None and sender_token.terminal_pending:
                # The terminal task runs the deferred cleanup after its put.
                sender_token.cleanup_deferred = True
                sender_token._easymagpie_retiring = True
                return
        cleanup(self, external_req_id)

    @wraps(admit)
    def admit_save(self, multimodal_output=None, request=None, *args, **kwargs):
        if request is not None and _is_retiring(self, request.external_req_id):
            reason = "previous sender generation is still draining"
            logger.error("Cannot enqueue %s: %s", request.external_req_id, reason)
            self.record_send_failure(request.request_id, reason)
            return None
        return admit(self, multimodal_output, request, *args, **kwargs)

    @wraps(has_active_sender)
    def active_sender(self, external_req_id: str) -> bool:
        return has_active_sender(self, external_req_id) and not _is_retiring(self, external_req_id)

    cleanup_sender._easymagpie_patched = True
    OmniChunkTransferAdapter.cleanup_sender = cleanup_sender
    OmniChunkTransferAdapter._admit_save = admit_save
    OmniChunkTransferAdapter.has_active_sender = active_sender


def _is_retiring(adapter: Any, external_req_id: str) -> bool:
    """Whether the request's sender generation finished and only drains its queued chunks."""
    with adapter._sender_state_lock:
        sender_token = adapter._sender_tokens.get(external_req_id)
        return sender_token is not None and getattr(sender_token, "_easymagpie_retiring", False)
