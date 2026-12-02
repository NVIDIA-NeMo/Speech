# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Previous speech must be distinct from both the speaker and the user channel."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from easymagpie_vllm_omni.codec.encoder import EasyMagpieCodecEncoderOutput
from easymagpie_vllm_omni.config import EasyMagpieOmniArch
from easymagpie_vllm_omni.easymagpie import EasyMagpieTTSForConditionalGeneration
from easymagpie_vllm_omni.longform import build_longform_prompt, split_sentences
from easymagpie_vllm_omni.multimodal import _infer_audio_output_kinds
from torch import nn


def test_regular_architecture_does_not_enable_longform_from_checkpoint_capability():
    from easymagpie_vllm_omni.config import EasyMagpieOmniArch as RegularArch

    regular = RegularArch.from_hf_config(
        SimpleNamespace(use_multiturn_dataset=True, condition_on_user_speech=True, use_user_speaking_token=True)
    )
    assert regular.longform is False


def _arch():
    return EasyMagpieOmniArch(
        codec_encoder_bundled=True,
        use_multiturn_dataset=True,
        condition_on_user_speech=True,
        use_user_speaking_token=True,
        use_user_speaking_end_token=True,
        longform=True,
        acoustic_predictor_type="acoustic_codes_predictor",
        frame_stacking_factor=1,
        streaming_speech_delay=5,
        streaming_phonemes_delay=3,
        codec_silence_codes=[0] * 8,
        codec_input_sample_rate=16000,
    )


def test_longform_architecture_loads_exported_config_and_preserves_validation():
    arch = EasyMagpieOmniArch.from_hf_config(SimpleNamespace())
    assert not arch.longform
    with pytest.raises(ValueError, match="text_vocab_size must be positive"):
        EasyMagpieOmniArch.from_hf_config(SimpleNamespace(text_vocab_size=0))


def test_previous_audio_does_not_replace_the_fixed_speaker_or_user_audio():
    arch = _arch()
    silence = (np.zeros(6400, dtype=np.float32), 16000)
    history = (np.ones(8000, dtype=np.float32), 16000)
    first = build_longform_prompt(
        "First sentence.", arch=arch, speaker_id="megan", conditioning_rows=7, user_audio=silence
    )
    second = build_longform_prompt(
        "Second sentence.",
        arch=arch,
        speaker_id="megan",
        conditioning_rows=7,
        user_audio=silence,
        previous_audio=history,
    )
    assert first["mm_processor_kwargs"]["audio_roles"] == ["user"]
    assert second["mm_processor_kwargs"]["audio_roles"] == ["previous", "user"]
    assert second["additional_information"]["speaker_id"] == "megan"
    assert second["additional_information"]["context_text"] == "[EN]"
    assert second["additional_information"]["audio_warmup_steps"] == arch.user_audio_warmup_prefill_steps
    assert second["multi_modal_data"]["audio"][0][0] is history[0]
    assert second["multi_modal_data"]["audio"][1][0] is silence[0]
    assert second["prompt_token_ids"] == [0] * 7 + [1, 1]
    assert "global_request_id" not in first["additional_information"]
    assert "global_request_id" not in second["additional_information"]


@pytest.mark.parametrize("samples,value", [(6399, 0), (6400, 1)])
def test_longform_user_audio_must_be_exactly_point_four_seconds_of_silence(samples, value):
    with pytest.raises(ValueError, match="0.4 seconds of silence"):
        build_longform_prompt(
            "Hello.",
            arch=_arch(),
            speaker_id="megan",
            conditioning_rows=7,
            user_audio=(np.full(samples, value, dtype=np.float32), 16000),
        )


def test_audio_roles_are_explicit_and_legacy_inference_is_unchanged():
    assert _infer_audio_output_kinds([1, 0, 1], 2, 1) == [1, 0]
    assert _infer_audio_output_kinds([0, 1, 1], 2, 1, ["previous", "user"]) == [2, 0]
    assert _infer_audio_output_kinds([1, 0, 1, 1], 3, 1, ["reference", "previous", "user"]) == [1, 2, 0]
    with pytest.raises(ValueError, match="final user"):
        _infer_audio_output_kinds([0, 1], 1, 1, ["previous"])
    with pytest.raises(ValueError, match="cannot repeat"):
        _infer_audio_output_kinds([1, 1], 2, 1, ["previous", "previous"])


def test_sentence_only_policy_preserves_commas_long_sentences_and_abbreviations():
    text = "Dr. Smith, from the U.S. Geological Survey, measured 3.14 units. Then he left!"
    assert split_sentences(text) == [text.split(" Then")[0], "Then he left!"]
    long = " ".join(["word"] * 80) + ", still the same sentence."
    assert split_sentences(long) == [long]


class _Codec(nn.Module):
    def forward(self, audio, lengths, **kwargs):
        count = audio.shape[0]
        return EasyMagpieCodecEncoderOutput(
            acoustic_codes=torch.tensor([[[1], [2]]]).expand(count, -1, -1),
            acoustic_lens=torch.ones(count, dtype=torch.long),
            reference_speaker_embeddings=torch.full((count, 3, 2), 9.0),
            reference_speaker_embedding_lens=torch.full((count,), 3),
        )


def test_previous_audio_embeddings_have_bos_but_no_speaker_or_user_profile():
    model = EasyMagpieTTSForConditionalGeneration.__new__(EasyMagpieTTSForConditionalGeneration)
    nn.Module.__init__(model)
    model.arch = SimpleNamespace(
        audio_bos_id=51,
        audio_user_speaking_id=37,
        codec_samples_per_row=1280,
        ensure_reference_audio_available=lambda: None,
        require_user_audio_prefill=lambda: None,
        require_previous_audio_prefill=lambda: None,
    )
    model.speech_delay = 5
    model.num_codebooks = 2
    model.codec_encoder = _Codec()
    model.code_predictor = SimpleNamespace(embed_audio_frame=lambda codes: codes.float())
    model._combined_embeddings = torch.zeros(1, 2)
    previous, user = model.embed_multimodal(
        audio_values=[torch.ones(100), torch.zeros(6400)],
        audio_lens=torch.tensor([100, 6400]),
        audio_output_kinds=torch.tensor([2, 0]),
    )
    torch.testing.assert_close(previous, torch.tensor([[51.0, 51.0], [1.0, 2.0]]))
    torch.testing.assert_close(user, torch.tensor([[37.0, 37.0], [38.0, 39.0]]))
