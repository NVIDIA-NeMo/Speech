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
"""``perception.normalize_output``: unit L2 norm of the perception output embeddings."""

import pytest
import torch
from omegaconf import OmegaConf

from nemo.collections.asr.parts.packed_sequence import unpack_encoder_output
from nemo.collections.speechlm2.modules.perception import AudioPerceptionModule, unit_l2_normalize
from tests.collections.speechlm2.test_perception_packed_sequence import _make_waveform_perception


def _perception(normalize_output):
    perception = AudioPerceptionModule.__new__(AudioPerceptionModule)
    torch.nn.Module.__init__(perception)
    perception.proj = torch.nn.Linear(3, 6)
    perception.normalize_output = normalize_output
    return perception


def test_normalized_output_has_unit_norm_and_bounded_values():
    out = _perception(True)._project(torch.randn(2, 7, 3) * 100)

    torch.testing.assert_close(out.norm(dim=-1), torch.ones(2, 7))
    assert out.abs().max() <= 1.0


def test_normalization_depends_on_the_input_only():
    perception = _perception(True)
    x = torch.randn(4, 3)
    # The same frame gives the same output alone or in a batch with other frames, at any input scale of the frame.
    torch.testing.assert_close(perception._project(x)[1], perception._project(x[1:2])[0])
    torch.testing.assert_close(unit_l2_normalize(x * 1e3), unit_l2_normalize(x))


def test_disabled_normalization_is_the_plain_projection():
    perception = _perception(False)
    x = torch.randn(4, 3)

    torch.testing.assert_close(perception._project(x), perception.proj(x))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_unit_l2_normalize_scale_extremes(dtype):
    finfo = torch.finfo(dtype)
    rows = torch.randn(6, 64, dtype=torch.float64)
    scales = [finfo.tiny / 64, finfo.tiny * 1e3, 1e-20, 1.0, 1e20, finfo.max / 1e3]  # first row is subnormal
    x = torch.stack([(r / r.abs().max()) * s for r, s in zip(rows, scales)]).to(dtype)
    assert x[0].abs().max() < finfo.tiny
    x = torch.cat([x, torch.zeros(1, 64, dtype=dtype)])
    x.requires_grad_(True)
    y = unit_l2_normalize(x)
    assert y.dtype == dtype and torch.isfinite(y).all()
    norms = y[:-1].double().norm(dim=-1)
    atol = 2**-8 if dtype == torch.bfloat16 else 10 * finfo.eps
    torch.testing.assert_close(norms, torch.ones_like(norms), rtol=0, atol=atol)
    assert torch.equal(y[-1], torch.zeros_like(y[-1]))  # zero row -> zero, not NaN
    y.double().sum().backward()
    # The gradient scales with 1 / norm, so it can overflow for the tiniest rows; it is finite for ordinary rows.
    assert torch.isfinite(x.grad[-4:]).all()
    assert torch.equal(x.grad[-1], torch.zeros_like(x.grad[-1]))


def test_unit_l2_normalize_gradient_is_the_tangent_projection():
    x = torch.randn(5, 16, dtype=torch.float64, requires_grad=True)
    g = torch.randn(5, 16, dtype=torch.float64)
    (unit_l2_normalize(x) * g).sum().backward()
    xd = x.detach()
    u = xd / xd.norm(dim=-1, keepdim=True)
    expected = (g - (g * u).sum(-1, keepdim=True) * u) / xd.norm(dim=-1, keepdim=True)
    torch.testing.assert_close(x.grad, expected, rtol=1e-12, atol=1e-12)


def test_normalize_output_applies_to_padded_and_packed_forward():
    torch.manual_seed(5)
    perception = _make_waveform_perception("transformer")
    perception.normalize_output = True
    lengths = torch.tensor([4096, 1200])
    audios = torch.randn(2, int(lengths.max()))
    audios.masked_fill_(torch.arange(audios.shape[1])[None, :] >= lengths[:, None], 0.0)
    packed = torch.cat([row[: int(length)] for row, length in zip(audios, lengths)])
    cu_seqlens = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])

    with torch.no_grad():
        padded, out_lengths = perception(input_signal=audios, input_signal_length=lengths)
        packed_out = perception.forward_sequence_packed(
            input_signal=packed, input_signal_length=lengths, input_signal_cu_seqlens=cu_seqlens
        )

    valid = torch.arange(padded.shape[1])[None, :] < out_lengths[:, None]
    torch.testing.assert_close(padded[valid].norm(dim=-1), torch.ones(int(valid.sum())))
    torch.testing.assert_close(packed_out.data.norm(dim=-1), torch.ones(packed_out.data.shape[0]))
    restored = unpack_encoder_output(packed_out, total_length=padded.shape[1])
    torch.testing.assert_close(restored[valid], padded[valid], rtol=2e-5, atol=3e-6)


def _configured_perception(normalize_output):
    """A real, tiny AudioPerceptionModule built from its config (``None`` omits the option)."""
    cfg = {
        "preprocessor": {
            "_target_": "nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
            "features": 16,
            "dither": 0.0,
            "pad_to": 0,
        },
        "encoder": {
            "_target_": "nemo.collections.asr.modules.ConformerEncoder",
            "feat_in": 16,
            "n_layers": 1,
            "d_model": 16,
            "n_heads": 2,
            "subsampling_factor": 4,
            "subsampling_conv_channels": 8,
            "ff_expansion_factor": 2,
            "dropout": 0.0,
            "dropout_pre_encoder": 0.0,
            "dropout_emb": 0.0,
            "dropout_att": 0.0,
        },
        "modality_adapter": {
            "_target_": "nemo.collections.speechlm2.modules.perception.IdentityConnector",
            "d_model": 16,
        },
        "output_dim": 8,
    }
    if normalize_output is not None:
        cfg["normalize_output"] = normalize_output
    torch.manual_seed(0)
    return AudioPerceptionModule(OmegaConf.create(cfg)).eval()


@pytest.mark.parametrize("normalize_output", [None, False, True])
def test_normalize_output_is_read_from_the_config(normalize_output):
    perception = _configured_perception(normalize_output)
    assert perception.normalize_output is bool(normalize_output)
    audio = torch.randn(2, 16000)
    lengths = torch.tensor([16000, 9000])
    with torch.no_grad():
        out, out_lengths = perception(input_signal=audio, input_signal_length=lengths)
        plain = perception.proj(
            perception.modality_adapter(
                audio_signal=perception.encoder(
                    audio_signal=perception.preprocessor(input_signal=audio, length=lengths)[0],
                    length=perception.preprocessor(input_signal=audio, length=lengths)[1],
                )[0],
                length=out_lengths,
            )[0].transpose(1, 2)
        )
    valid = torch.arange(out.shape[1])[None, :] < out_lengths[:, None]
    if normalize_output:
        torch.testing.assert_close(out[valid].norm(dim=-1), torch.ones(int(valid.sum())))
        torch.testing.assert_close(out[valid], torch.nn.functional.normalize(plain[valid], dim=-1))
    else:
        torch.testing.assert_close(out, plain)


def test_unit_l2_normalize_keeps_nan_rows_non_finite():
    x = torch.tensor([[float("nan"), 3.0, 4.0], [0.0, 0.0, 0.0], [3.0, 0.0, 4.0]], requires_grad=True)
    y = unit_l2_normalize(x)
    assert not torch.isfinite(y[0]).all()  # a numerical failure stays visible
    assert torch.equal(y[1], torch.zeros(3))
    torch.testing.assert_close(y[2], torch.tensor([0.6, 0.0, 0.8]))
    y[1:].sum().backward()
    assert torch.equal(x.grad[1], torch.zeros(3))
