# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast host packing must match the previous float32 wire exactly."""
import struct
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from test_chunk_timestamp_head import case

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('width', [2, 17, 65])
@pytest.mark.parametrize('size', ['empty', 'one', 'full'])
def test_fused_materialization_keeps_exact_posterior_bytes(case, monkeypatch, width, size):
    c = case
    nt = {'empty': 0, 'one': 1, 'full': width - 1}[size]
    values = torch.arange(1, width + 1, dtype=torch.float32)[None] / (width * (width + 1) / 2)
    c.head._forward = lambda *args: values.clone()
    order = []
    monkeypatch.setattr(
        torch.cuda, 'Event', lambda: NS(record=lambda _: None, synchronize=lambda: order.append('copy_done'))
    )

    def run(fused):
        if fused:
            c.head.fusion_cache = NS(
                run=Mock(return_value=values.clone()), complete=lambda: order.append('retire'), stats={}
            )
        else:
            c.head.fusion_cache = None
        window = c.module.ChunkWindow(
            torch.ones(1, 1, 3, width),
            torch.ones(1, 1),
            torch.zeros(1, 5, dtype=torch.long),
            torch.zeros(1, width - 1, dtype=torch.long),
            0,
            0,
            False,
        )
        packet = c.head.enqueue(
            'a',
            dict(frame_step=0, token_indices=list(range(nt)), valid_codec_frames=1, audio_eos=True),
            NS(_chunk_window=window),
        )
        raw = c.module._encode(packet, struct.pack('<f', 0.0))
        output = NS(
            req_ids=['a'],
            sampled_token_ids=[[0]],
            multimodal_outputs=[dict(alignment=torch.frombuffer(bytearray(raw), dtype=torch.uint8))],
        )
        result = c.head.materialize(output).multimodal_outputs[0]['alignment']
        return result.numpy().tobytes()

    expected = run(False)
    order.clear()
    actual = run(True)
    assert actual == expected
    assert order == ['copy_done', 'retire']
    c.head.fusion_cache.run.assert_called_once()


def test_cpu_packing_releases_gpu_capture_lock(case, monkeypatch):
    from test_chunk_timestamp_head import emit

    class CaptureLock:
        held = False

        def __enter__(self):
            assert not self.held
            self.held = True

        def __exit__(self, *args):
            self.held = False

    lock = CaptureLock()
    monkeypatch.setattr(case.module, 'GPU_CAPTURE_LOCK', lock)
    numpy = torch.Tensor.numpy

    def unlocked_numpy(tensor):
        assert not lock.held, 'CPU byte packing blocks GPU submission'
        return numpy(tensor)

    def synchronized():
        assert lock.held, 'Release is permitted only after D2H completion'

    monkeypatch.setattr(torch.Tensor, 'numpy', unlocked_numpy)
    monkeypatch.setattr(torch.cuda, 'Event', lambda: NS(record=lambda _: None, synchronize=synchronized))
    assert emit(case, eos=True)
