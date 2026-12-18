# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep waveform sample counts authoritative for native timestamp clocks."""
from types import SimpleNamespace

import pytest
import torch

from nemo.collections.tts.models.nemotron_tts.v2.base import NemotronTTSBase

pytestmark = pytest.mark.unit


class _Session:
    def snapshots(self, *, finalize, audio_lengths):
        self.finalize = finalize
        if isinstance(audio_lengths, torch.Tensor):
            return audio_lengths.detach().cpu().tolist()
        return audio_lengths


@pytest.mark.parametrize('rate', [16000, 24000, 32000, 48000])
@pytest.mark.parametrize('dtype', [torch.int32, torch.int64])
def test_sample_clock_is_exact_for_every_codec_length_through_the_generation_cap(rate, dtype):
    # The real Portuguese failure was 588800 samples: 18.4 s. A CUDA FP32
    # division yielded 18.400001526 s, exceeding the 1 us clock-consistency
    # guard. Cover every 80 ms boundary, including short/long mixed lengths.
    samples = torch.arange(2251, dtype=dtype) * (rate * 80 // 1000)
    session = _Session()
    model = SimpleNamespace(output_sample_rate=rate)
    state = SimpleNamespace(timestamp_session=session)
    result = NemotronTTSBase.get_timestamps(model, state, finalize=True, audio_lengths=samples)
    assert result == [length / rate for length in samples.tolist()]
    assert session.finalize is True


def test_streaming_snapshot_without_final_waveform_length_keeps_session_clock():
    session = _Session()
    model = SimpleNamespace(output_sample_rate=32000)
    state = SimpleNamespace(timestamp_session=session)
    assert NemotronTTSBase.get_timestamps(model, state) is None
    assert session.finalize is False


def test_disabled_timestamp_session_does_not_copy_audio_lengths():
    assert (
        NemotronTTSBase.get_timestamps(
            SimpleNamespace(), SimpleNamespace(timestamp_session=None), audio_lengths=object()
        )
        is None
    )


def test_decoder_padding_is_explicit_without_changing_audio_or_observed_word_bounds():
    class Session:
        def snapshots(self, **kwargs):
            return [dict(audio_duration_seconds=value) for value in kwargs['audio_lengths']]

    model = SimpleNamespace(output_sample_rate=32000, sample_rate=32000, codec_model_samples_per_frame=2560)
    result = NemotronTTSBase.get_timestamps(
        model,
        SimpleNamespace(timestamp_session=Session()),
        finalize=True,
        audio_lengths=torch.tensor([10240, 10240, 10240, 20480]),
        audio_content_codec_frames=torch.tensor([0, 1, 3, 8]),
    )
    assert [item.get('decoder_padding_interval') for item in result] == [
        dict(start=0.0, end=0.32),
        dict(start=0.08, end=0.32),
        dict(start=0.24, end=0.32),
        None,
    ]
