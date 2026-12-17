# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-pass status parsing must retain closed-task cleanup and public records."""
import json
import struct
from unittest.mock import Mock

import pytest
from test_chunk_timestamp_head import case  # noqa: F401


pytestmark = pytest.mark.unit


@pytest.mark.parametrize('closed', [False, True])
def test_binary_callback_keeps_closed_task_and_decodes_once(case, monkeypatch, closed):
    wire = case.decode.__module__
    import sys

    module = sys.modules[wire]
    envelope = dict(
        packet=dict(_chunk_head_task=7, valid_codec_frames=1, audio_eos=False), blank=True, gpu_frame_status=True
    )
    encoded = json.dumps(envelope).encode()
    raw = (
        struct.pack('<II', (1 << 31) | (4 + len(encoded) + 20), len(encoded))
        + encoded
        + struct.pack('<fIIII', 0.25, 1, 0, int(closed), 0)
    )
    expected = case.decode(raw)
    loads = Mock(wraps=module.json.loads)
    monkeypatch.setattr(module.json, 'loads', loads)
    tasks = []
    actual = case.decode(raw, packet_callback=lambda packet: tasks.append(packet['_chunk_head_task']))
    assert actual == expected
    assert tasks == [7]
    assert loads.call_count == 1
