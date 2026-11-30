# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks that the channels-last codec convolution matches ``nn.Conv1d`` and returns a packed-layout view."""
import pytest
import torch
from easymagpie_vllm_omni.codec.packed import channels_last_conv_enabled, conv1d_channels_last


@pytest.mark.parametrize(
    ("batch", "frames", "history", "channels_in", "channels_out", "kernel"),
    [(4, 8, 6, 32, 32, 7), (3, 6, 6, 16, 24, 7), (5, 8, 2, 8, 8, 3), (2, 1, 6, 16, 16, 7), (6, 8, 0, 16, 8, 1)],
)
def test_matches_conv1d_and_output_is_contiguous(batch, frames, history, channels_in, channels_out, kernel):
    torch.manual_seed(0)
    conv = torch.nn.Conv1d(channels_in, channels_out, kernel)
    joined = torch.randn(batch, history + frames, channels_in)
    weight4 = conv.weight.detach().unsqueeze(2).contiguous(memory_format=torch.channels_last)

    reference = conv(joined.transpose(1, 2)).transpose(1, 2).contiguous()
    actual = conv1d_channels_last(joined, weight4, conv.bias)

    assert actual.shape == reference.shape == (batch, frames, channels_out)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-5)
    assert actual.reshape(-1, channels_out).data_ptr() == actual.data_ptr()  # packing the rows is a view, not a copy


def test_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv("EASYMAGPIE_VLLM_CODEC_CHANNELS_LAST", raising=False)
    assert not channels_last_conv_enabled()
    monkeypatch.setenv("EASYMAGPIE_VLLM_CODEC_CHANNELS_LAST", "1")
    assert channels_last_conv_enabled()
