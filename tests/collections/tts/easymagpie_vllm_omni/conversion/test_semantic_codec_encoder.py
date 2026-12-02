# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for the v2 codec's semantic plus acoustic encoder."""
from types import SimpleNamespace

import pytest
import torch
from convert_codec import build_encoder_config
from easymagpie_vllm_omni.codec.encoder import EasyMagpieCodecEncoder
from easymagpie_vllm_omni.codec.weight_conversion import convert_encoder_state_dict


def _codec_config():
    encoder = "nemo.collections.tts.modules.audio_codec_modules.MultiResolutionSTFTEncoder"
    quantizer = "nemo.collections.tts.modules.audio_codec_modules.GroupFiniteScalarQuantizer"
    return {
        "sample_rate": 16000,
        "samples_per_frame": 8,
        "audio_encoder": {
            "_target_": encoder,
            "out_dim": 2,
            "resolutions": [[8, 2, 8], [16, 4, 16]],
            "resolution_filter_list": [4, 6],
            "down_sample_filter_list": [8],
            "down_sample_rate_list": [2],
            "pad_mode": "replicate",
        },
        "vector_quantizer": {"_target_": quantizer, "num_groups": 2, "num_levels_per_group": [4, 4]},
        "semantic_codec": {
            "sample_rate": 8000,
            "samples_per_frame": 4,
            "audio_encoder": {
                "_target_": encoder,
                "out_dim": 2,
                "resolutions": [[8, 2, 8]],
                "resolution_filter_list": [4],
                "down_sample_filter_list": [4],
                "down_sample_rate_list": [2],
                "pad_mode": "replicate",
            },
            "vector_quantizer": {"_target_": quantizer, "num_groups": 1, "num_levels_per_group": [4, 4]},
        },
    }


def _args():
    return SimpleNamespace(num_codebooks=2, num_levels_per_group=[4, 4], frame_stacking_factor=1)


def test_semantic_channels_contribute_to_the_complete_fsq_layout():
    config = build_encoder_config(_codec_config(), _args())
    assert config.output_dim == 2
    assert config.semantic_encoder_config["output_dim"] == 2
    assert config.semantic_encoder_config["sample_rate"] == 8000


@torch.inference_mode()
def test_semantic_encoder_matches_native_channel_order_resampling_and_codes():
    from hydra.utils import instantiate

    from nemo.collections.audio.parts.utils.transforms import resample
    from nemo.collections.tts.modules.audio_codec_modules import GroupFiniteScalarQuantizer

    torch.manual_seed(17)
    source = _codec_config()
    native_main = instantiate(source["audio_encoder"]).eval()
    native_semantic = instantiate(source["semantic_codec"]["audio_encoder"]).eval()
    state = {"audio_encoder." + k: v for k, v in native_main.state_dict().items()}
    state.update({"semantic_codec.audio_encoder." + k: v for k, v in native_semantic.state_dict().items()})
    config = build_encoder_config(source, _args())
    config.embedding_dim = 4
    config.reference_speaker_encoder_n_heads = 2
    config.reference_speaker_encoder_d_ffn = 8
    actual = EasyMagpieCodecEncoder(config).eval()
    converted = convert_encoder_state_dict(state)
    for prefix, module in [
        ("audio_encoder.", actual.audio_encoder),
        ("semantic_audio_encoder.", actual.semantic_audio_encoder),
    ]:
        module.load_state_dict(
            {k[len(prefix) :]: v for k, v in converted.items() if k.startswith(prefix)}, strict=True
        )
    audio = torch.randn(2, 64)
    lengths = torch.tensor([64, 48])
    audio[1, 48:] = 0
    main, main_lens = native_main(audio=audio, audio_len=lengths)
    semantic, semantic_lens = native_semantic(audio=resample(audio, 16000, 8000), audio_len=lengths // 2)
    torch.testing.assert_close(main_lens, semantic_lens)
    native_fsq = GroupFiniteScalarQuantizer(num_groups=2, num_levels_per_group=[4, 4])
    expected = native_fsq.encode(inputs=torch.cat([semantic, main], dim=1), input_len=main_lens).permute(1, 0, 2)
    codes, code_lens = actual.encode(audio, lengths)
    torch.testing.assert_close(code_lens, main_lens)
    torch.testing.assert_close(codes, expected, rtol=0, atol=0)


def test_semantic_and_acoustic_frame_rates_must_match():
    source = _codec_config()
    source["semantic_codec"]["sample_rate"] = 12000
    with pytest.raises(ValueError, match="semantic.*frame"):
        build_encoder_config(source, _args())
