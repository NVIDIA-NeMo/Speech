# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from types import SimpleNamespace

import pytest
import torch
from easymagpie_vllm_omni.codec.model import EasyMagpieCodecForConditionalGeneration
from easymagpie_vllm_omni.codec.packed import PackedFiniteScalarDequantizer


def _payload(frames: int, codebooks: int = 16) -> dict:
    return {"codes": {"audio": torch.arange(frames * codebooks).view(frames, codebooks)}}


def test_payload_codes_skips_active_but_unscheduled_requests():
    model = SimpleNamespace(config=SimpleNamespace(num_stacked_codebooks=16))
    infos = [_payload(2), _payload(4), _payload(1)]
    spans = [(0, 2), (2, 2), (2, 3)]

    codes, frame_counts = EasyMagpieCodecForConditionalGeneration._payload_codes(
        model, infos, torch.device("cpu"), spans
    )

    assert codes.shape == (3, 16)
    assert frame_counts == [2, 1]
    assert torch.equal(codes[:2], infos[0]["codes"]["audio"])
    assert torch.equal(codes[2:], infos[2]["codes"]["audio"])


def test_payload_codes_rejects_scheduled_frame_mismatch():
    model = SimpleNamespace(config=SimpleNamespace(num_stacked_codebooks=16))

    with pytest.raises(ValueError, match="scheduled 1 placeholders.*2 frames"):
        EasyMagpieCodecForConditionalGeneration._payload_codes(model, [_payload(2)], torch.device("cpu"), [(0, 1)])


class _FakeCodec(torch.nn.Module):
    def __init__(self, samples_per_frame: int) -> None:
        super().__init__()
        self.samples_per_frame = samples_per_frame

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        return torch.arange(codes.shape[0] * self.samples_per_frame, dtype=torch.float32, device=codes.device)


def _codec_model(frame_stacking_factor: int) -> EasyMagpieCodecForConditionalGeneration:
    model = EasyMagpieCodecForConditionalGeneration.__new__(EasyMagpieCodecForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        num_stacked_codebooks=2 * frame_stacking_factor,
        frame_stacking_factor=frame_stacking_factor,
        codebook_size=1024,
        samples_per_codec_frame=3,
        samples_per_frame=3 * frame_stacking_factor,
        output_sample_rate=22050,
    )
    model.vllm_config = SimpleNamespace(device_config=SimpleNamespace(device=torch.device("cpu")))
    model.codec = _FakeCodec(model.config.samples_per_frame)
    return model


@pytest.mark.parametrize(
    ("terminal_row", "expected_samples"),
    [
        ([3, 1025, 103, 1025], 9),
        ([1025, 3, 1025, 103], 6),
    ],
)
def test_forward_trims_terminal_control_subframes(terminal_row, expected_samples):
    model = _codec_model(frame_stacking_factor=2)
    info = {"codes": {"audio": torch.tensor([[1, 2, 101, 102], terminal_row])}}

    output = model.forward(
        input_ids=torch.zeros(2, dtype=torch.long),
        runtime_additional_information=[info],
        request_token_spans=[(0, 2)],
    )

    audio = output.multimodal_outputs["model_outputs"][0]
    torch.testing.assert_close(audio, torch.arange(expected_samples, dtype=torch.float32))


@pytest.mark.parametrize("frame_stacking_factor", [1, 2])
def test_forward_resolves_connector_audio_lengths_before_transferring_codes(frame_stacking_factor):
    model = _codec_model(frame_stacking_factor)
    valid = torch.arange(model.config.num_stacked_codebooks)
    terminal = valid.clone()
    terminal[-1] = model.config.codebook_size
    stacked = torch.stack([valid, terminal])
    # Meta can execute the fake decoder but exposes no scalar values after transfer.
    output = model.forward(
        input_ids=torch.empty(4, dtype=torch.long, device="meta"),
        runtime_additional_information=[
            {"codes": {"audio": stacked.T.flatten().tolist()}},
            {},
            {"codes": {"audio": stacked}},
        ],
        request_token_spans=[(0, 2), (2, 2), (2, 4)],
    )

    expected_samples = 3 * (2 * frame_stacking_factor - 1)
    audio = output.multimodal_outputs["model_outputs"]
    assert len(audio) == 2
    assert all(chunk.is_meta and chunk.numel() == expected_samples for chunk in audio)


def test_load_weights_ignores_derived_dequantizer_tensors_and_maps_decoder_weights():
    model = _codec_model(frame_stacking_factor=1)
    model.codec.dequantizer = PackedFiniteScalarDequantizer(SimpleNamespace(num_levels_per_group=[2], codebook_size=2))
    model.codec.audio_decoder = torch.nn.Linear(2, 2, bias=False)
    expected_table = model.codec.dequantizer.table.clone()
    decoder_weight = torch.full((2, 2), 3.0)

    loaded = model.load_weights(
        [
            ("codec.dequantizer.levels", torch.tensor([4])),
            ("codec.dequantizer.table", torch.zeros_like(expected_table)),
            ("audio_decoder.weight", decoder_weight),
        ]
    )

    assert loaded == {"codec.audio_decoder.weight"}
    torch.testing.assert_close(model.codec.dequantizer.table, expected_table)
    torch.testing.assert_close(model.codec.audio_decoder.weight, decoder_weight)
