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

import convert_codec as converter
import pytest
from easymagpie_vllm_omni.codec.encoder_config import EasyMagpieCodecEncoderConfig


def _valid_decoder_config() -> dict:
    return {
        "_target_": "nemo.collections.tts.modules.audio_codec_modules.ResNetDecoder",
        "is_causal": True,
        "activation": "half_snake",
    }


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("_target_", "some.OtherDecoder", "ResNetDecoder"),
        ("is_causal", False, "causal"),
        ("activation", "snake", "half_snake"),
    ],
)
def test_validate_decoder_config_rejects_unsupported_codec(field, value, message):
    config = _valid_decoder_config()
    config[field] = value

    with pytest.raises(ValueError, match=message):
        converter.validate_decoder_config(config)


def _valid_encoder_config() -> dict:
    return {
        "_target_": "nemo.collections.tts.modules.audio_codec_modules.MultiResolutionSTFTEncoder",
        "out_dim": 4,
        "resolutions": [[8, 2, 8], [16, 4, 16]],
        "resolution_filter_list": [4, 6],
        "down_sample_filter_list": [8],
        "down_sample_rate_list": [2],
        "activation": "lrelu",
        "pad_mode": "replicate",
    }


def _valid_quantizer_config() -> dict:
    return {
        "_target_": "nemo.collections.tts.modules.audio_codec_modules.GroupFiniteScalarQuantizer",
        "num_groups": 1,
        "num_levels_per_group": [4, 4, 4, 4],
    }


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("_target_", "some.OtherEncoder", "MultiResolutionSTFTEncoder"),
        ("activation", "snake", "lrelu"),
        ("pad_mode", "reflect", "replicate"),
    ],
)
def test_validate_encoder_config_rejects_unsupported_encoder(field, value, message):
    config = _valid_encoder_config()
    config[field] = value

    with pytest.raises(ValueError, match=message):
        converter.validate_encoder_config(config, _valid_quantizer_config())


def test_validate_encoder_config_rejects_unsupported_quantizer():
    quantizer = _valid_quantizer_config()
    quantizer["_target_"] = "some.OtherQuantizer"

    with pytest.raises(ValueError, match="GroupFiniteScalarQuantizer"):
        converter.validate_encoder_config(_valid_encoder_config(), quantizer)


@pytest.mark.parametrize("semantic_codec", [None, {}])
def test_build_encoder_config_captures_codec_and_target_fsq_layouts(semantic_codec):
    nemo_config = {
        "sample_rate": 16000,
        "samples_per_frame": 8,
        "audio_encoder": _valid_encoder_config(),
        "vector_quantizer": _valid_quantizer_config(),
        "semantic_codec": semantic_codec,
    }
    args = SimpleNamespace(
        num_codebooks=2,
        num_levels_per_group=[4, 4],
        frame_stacking_factor=2,
    )

    config = converter.build_encoder_config(nemo_config, args)

    assert isinstance(config, EasyMagpieCodecEncoderConfig)
    assert config.original_num_codebooks == 1
    assert config.original_num_levels_per_group == [4, 4, 4, 4]
    assert config.num_codebooks == 2
    assert config.num_levels_per_group == [4, 4]
    assert config.num_stacked_codebooks == 4
    assert config.semantic_encoder is None


def test_build_encoder_config_preserves_both_hybrid_branches(tmp_path):
    config = {
        "sample_rate": 32000,
        "samples_per_frame": 8,
        "audio_encoder": dict(_valid_encoder_config(), out_dim=3),
        "vector_quantizer": _valid_quantizer_config(),
        "semantic_codec": {
            "sample_rate": 16000,
            "samples_per_frame": 4,
            "audio_encoder": dict(
                _valid_encoder_config(), out_dim=1, resolutions=[[8, 2, 8]], resolution_filter_list=[4]
            ),
        },
    }
    args = SimpleNamespace(num_codebooks=2, num_levels_per_group=[4, 4], frame_stacking_factor=1)

    converted = converter.build_encoder_config(config, args)
    path = tmp_path / "codec_encoder.json"
    converted.to_json_file(path, use_diff=False)
    restored = EasyMagpieCodecEncoderConfig.from_json_file(path)

    assert restored.output_dim == 3
    assert restored.semantic_encoder.output_dim == 1
    assert restored.semantic_encoder.sample_rate == 16000
    assert restored.semantic_encoder.samples_per_frame == 4

    config["semantic_codec"]["sample_rate"] = 8000
    with pytest.raises(ValueError, match="frame rate"):
        converter.build_encoder_config(config, args)
