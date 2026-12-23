# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for EasyMagpie state kept on the Stage-0 chunk transfer adapter."""
from __future__ import annotations

from types import SimpleNamespace

from easymagpie_vllm_omni.connector_lifecycle import install_stream_state_release


def test_stream_state_is_released_with_the_sender_state() -> None:
    """Reclaiming a request's sender state also drops its buffered codec stream state."""
    cleared = []
    adapter = SimpleNamespace(
        _clear_sender_state_locked=cleared.append,
        _emp_frame_buffer={"gone": [1], "live": [2]},
        _emp_seen_frames={"gone": 3},
    )

    install_stream_state_release(adapter)
    install_stream_state_release(adapter)  # a second install must not stack another wrapper
    adapter._clear_sender_state_locked("gone")

    assert cleared == ["gone"]
    assert adapter._emp_frame_buffer == {"live": [2]}
    assert adapter._emp_seen_frames == {}


def test_adapter_without_sender_state_is_left_alone() -> None:
    """An adapter without the reclaim hook, such as a test fixture, is not patched."""
    adapter = SimpleNamespace()

    install_stream_state_release(adapter)

    assert not vars(adapter)


def test_plugin_installs_the_sender_terminal_drain_once() -> None:
    """Plugin registration patches the Stage-0 sender for every profile, and a repeat does not stack wrappers."""
    import vllm_plugin_easymagpie_omni
    from vllm_omni.distributed.omni_connectors.transfer_adapter.chunk_transfer_adapter import OmniChunkTransferAdapter

    vllm_plugin_easymagpie_omni._register_streaming_compatibility()
    patched = OmniChunkTransferAdapter.cleanup_sender
    vllm_plugin_easymagpie_omni._register_streaming_compatibility()

    assert getattr(patched, "_easymagpie_patched", False)
    assert OmniChunkTransferAdapter.cleanup_sender is patched
