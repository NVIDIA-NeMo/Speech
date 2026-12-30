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

import importlib
from types import SimpleNamespace

import convert_codec as converter
import pytest
import torch
from easymagpie_vllm_omni.codec.encoder import EasyMagpieCodecEncoder
from easymagpie_vllm_omni.codec.encoder_config import EasyMagpieCodecEncoderConfig
from omegaconf import OmegaConf
from safetensors.torch import load_file

from nemo.collections.tts.models import AudioCodecModel
from nemo.collections.tts.modules.audio_codec_modules import GroupFiniteScalarQuantizer, VectorQuantizerIndexConverter


def _warm_librosa_numba_cache() -> None:
    """Compile librosa's lazy Numba ufuncs at OPT=0 because --confcutdir skips tests/collections/tts/conftest.py."""
    try:
        import numba
    except ImportError:
        return

    prev_opt = numba.config.OPT
    numba.config.OPT = type(prev_opt)(0)
    try:
        importlib.import_module("librosa.core.audio")
        importlib.import_module("librosa.util.utils")
    finally:
        numba.config.OPT = prev_opt


_warm_librosa_numba_cache()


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


@torch.inference_mode()
def test_hybrid_codec_archive_exports_both_encoders_with_speech_parity(tmp_path, monkeypatch):
    def codec_config(sample_rate, samples_per_frame, out_dim, upsample_rates):
        losses = "nemo.collections.tts.losses.audio_codec_loss."
        return {
            "sample_rate": sample_rate,
            "samples_per_frame": samples_per_frame,
            "audio_encoder": dict(_valid_encoder_config(), out_dim=out_dim),
            "audio_decoder": dict(
                _valid_decoder_config(),
                input_dim=out_dim,
                input_filters=4,
                hidden_filters=4,
                n_hidden_layers=1,
                pre_up_sample_rates=[2],
                pre_up_sample_filters=[4],
                resblock_up_sample_rates=upsample_rates,
                resblock_up_sample_filters=[4] * len(upsample_rates),
            ),
            "loss_resolutions": [[16, 4, 16]],
            "mel_loss_dims": [4],
            "commit_loss_scale": 0.0,
            "generator_loss": {"_target_": losses + "GeneratorSquaredLoss"},
            "discriminator_loss": {"_target_": losses + "DiscriminatorSquaredLoss"},
        }

    acoustic = codec_config(32000, 8, 3, [2, 2])
    acoustic["audio_decoder"]["input_dim"] = 4
    acoustic["vector_quantizer"] = _valid_quantizer_config()
    semantic = codec_config(16000, 4, 1, [2])
    semantic["audio_encoder"].update(resolutions=[[8, 2, 8]], resolution_filter_list=[4])
    acoustic["semantic_codec"] = semantic

    torch.manual_seed(37)
    speech_codec = AudioCodecModel(cfg=OmegaConf.create(acoustic)).eval()
    archive = tmp_path / "hybrid.nemo"
    speech_codec.save_to(str(archive))
    args = SimpleNamespace(
        codec=archive,
        output=tmp_path / "codec_native",
        encoder_output=tmp_path / "codec_encoder.safetensors",
        num_codebooks=2,
        num_levels_per_group=[4, 4],
        frame_stacking_factor=1,
    )
    monkeypatch.setattr(converter, "parse_args", lambda: args)

    converter.main()

    config = EasyMagpieCodecEncoderConfig.from_json_file(args.encoder_output.with_suffix(".json"))
    restored = EasyMagpieCodecEncoder(config).eval()
    branches = torch.nn.ModuleDict(
        {"audio_encoder": restored.audio_encoder, "semantic_audio_encoder": restored.semantic_audio_encoder}
    )
    branches.load_state_dict(load_file(args.encoder_output), strict=True)

    waveforms = torch.randn(2, 64)
    lengths = torch.tensor([63, 41])
    waveforms.masked_fill_(torch.arange(64)[None, :] >= lengths[:, None], 0)
    native_codes, native_lengths = speech_codec.encode(audio=waveforms, audio_len=lengths)
    target_quantizer = GroupFiniteScalarQuantizer(
        num_groups=args.num_codebooks, num_levels_per_group=args.num_levels_per_group
    )
    repack = VectorQuantizerIndexConverter(speech_codec.vector_quantizer, target_quantizer)
    expected_codes = repack.convert_original_to_new(native_codes, native_lengths)

    codes, code_lengths = restored.encode(waveforms, lengths)

    assert code_lengths.tolist() == native_lengths.tolist() == [8, 6]
    torch.testing.assert_close(codes, expected_codes.to(dtype=codes.dtype), rtol=0, atol=0)
