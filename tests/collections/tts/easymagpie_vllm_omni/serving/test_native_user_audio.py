# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Native v2 user audio has cropped edge frames and one autoregressive warmup row."""
import numpy as np
import pytest
import torch
from easymagpie_vllm_omni.codec.encoder import EasyMagpieCodecEncoderOutput
from easymagpie_vllm_omni.config import EasyMagpieOmniArch
from easymagpie_vllm_omni.easymagpie import EasyMagpieTTSForConditionalGeneration
from easymagpie_vllm_omni.longform import build_longform_prompt
from torch import nn


def _arch():
    return EasyMagpieOmniArch(
        codec_encoder_bundled=True,
        use_multiturn_dataset=True,
        condition_on_user_speech=True,
        use_user_speaking_token=True,
        use_user_speaking_end_token=True,
        longform=True,
        acoustic_predictor_type="acoustic_codes_predictor",
        use_codec_latent_audio_embedding=True,
        num_audio_codebooks=2,
        codebook_size=16,
        frame_stacking_factor=1,
        codec_num_levels_per_group=[4, 4],
        codec_silence_codes=[3, 4],
        codec_input_sample_rate=32000,
        codec_samples_per_frame=2560,
        streaming_speech_delay=5,
        streaming_phonemes_delay=3,
    )


def _model():
    model = EasyMagpieTTSForConditionalGeneration.__new__(EasyMagpieTTSForConditionalGeneration)
    nn.Module.__init__(model)
    model.arch = _arch()
    model.num_codebooks = 2
    model.speech_delay = 5
    model.embedding_dim = 2
    model.code_predictor = type("Predictor", (), {"embed_audio_frame": staticmethod(lambda codes: codes.float())})()
    return model


def test_native_user_rows_match_the_training_edge_crop_and_shift():
    model = _model()
    codes = torch.tensor([[1, 6], [2, 7], [3, 8], [4, 9], [5, 10]])
    actual = model._build_native_user_audio_rows(codes)
    torch.testing.assert_close(actual, torch.tensor([[16, 16], [23, 28], [24, 29], [25, 30], [21, 21]]).float())


def test_native_user_and_previous_audio_placeholder_counts():
    arch = _arch()
    arch.validate()
    assert arch.user_audio_num_rows(12800) == 9
    assert arch.previous_audio_num_rows(32000) == 23
    prompt = build_longform_prompt(
        "Hello.",
        arch=arch,
        speaker_id="megan",
        conditioning_rows=7,
        user_audio=(np.zeros(12800, dtype=np.float32), 32000),
    )
    assert prompt["additional_information"]["audio_warmup_steps"] == 4


def test_native_prefill_leaves_the_final_user_row_for_phoneme_feedback():
    model = _model()
    model.has_phoneme = False
    model.text_embedding = nn.Embedding(16, 2)
    with torch.no_grad():
        model.text_embedding.weight.copy_(torch.arange(16)[:, None].expand(16, 2))
    result = model._build_user_audio_prefill_chunk(
        conditioning=torch.zeros(2, 2),
        input_embeds=torch.zeros(11, 2),
        text_tokens=[1, 2, 3, 4, 5],
        offset=0,
        span_len=11,
        prompt_len=11,
    )
    torch.testing.assert_close(result[:7], torch.zeros(7, 2))
    torch.testing.assert_close(result[7:], torch.tensor([[1, 1], [2, 2], [3, 3], [4, 4]]).float())


def test_last_user_row_is_decoded_without_predicting_agent_audio():
    model = _model()
    model.has_phoneme = False
    model._prepared_decode_updates = {}
    model._combined_embeddings = torch.zeros(1, 2)
    model._dec_text_tokens = torch.zeros(1, dtype=torch.long)
    model._dec_text_mask = torch.zeros(1)
    model._dec_audio_codes = torch.zeros(1, 2, dtype=torch.long)
    model._dec_audio_valid = torch.zeros(1, dtype=torch.long)
    ids = torch.zeros(1, dtype=torch.long)
    info = dict(decode_offset=4, text_tokens=[1, 2, 3, 4, 5, 6], user_audio_prefilled=True)
    _, embeds, update = model._preprocess_decode(ids, 0, torch.device("cpu"), info)
    torch.testing.assert_close(embeds, torch.tensor([[21, 21]]).float())
    assert model._dec_audio_valid.item() == 0
    assert model._dec_text_tokens.item() == 5
    assert update["decode_offset"] == 5
    info.update(update)
    _, embeds, _ = model._preprocess_decode(ids, 0, torch.device("cpu"), info)
    assert model._dec_audio_valid.item() == 1
    assert model._dec_audio_codes.tolist() == [[22, 22]]
    assert not embeds.count_nonzero()


@pytest.mark.parametrize("temperature", [-1, float("inf"), float("nan")])
def test_invalid_audio_temperature_is_rejected(temperature):
    with pytest.raises(ValueError, match="temperature"):
        build_longform_prompt(
            "Hello.",
            arch=_arch(),
            speaker_id="megan",
            conditioning_rows=7,
            user_audio=(np.zeros(12800, dtype=np.float32), 32000),
            temperature=temperature,
        )


def test_native_user_audio_is_encoded_at_its_own_length():
    model = _model()
    model._combined_embeddings = torch.zeros(1, 2)
    calls = []

    class Codec(nn.Module):
        def forward(self, audio, lengths, **kwargs):
            calls.append((tuple(audio.shape), lengths.tolist()))
            frames = torch.div(lengths + 2559, 2560, rounding_mode="floor")
            return EasyMagpieCodecEncoderOutput(
                acoustic_codes=torch.zeros(audio.shape[0], 2, int(frames.max()), dtype=torch.long),
                acoustic_lens=frames,
                reference_speaker_embeddings=torch.zeros(audio.shape[0], 1, 2),
                reference_speaker_embedding_lens=torch.ones(audio.shape[0], dtype=torch.long),
            )

    model.codec_encoder = Codec()
    rows = model.embed_multimodal(
        audio_values=[torch.zeros(16000), torch.zeros(12800)],
        audio_lens=torch.tensor([16000, 12800]),
        audio_output_kinds=torch.tensor([2, 0]),
    )
    assert calls == [((1, 16000), [16000]), ((1, 12800), [12800])]
    assert [len(row) for row in rows] == [17, 9]


def test_previous_tokens_and_waveform_are_mutually_exclusive():
    with pytest.raises(ValueError, match="either"):
        build_longform_prompt(
            "Hello.",
            arch=_arch(),
            speaker_id="megan",
            conditioning_rows=7,
            user_audio=(np.zeros(12800, dtype=np.float32), 32000),
            previous_audio=(np.zeros(12800, dtype=np.float32), 32000),
            previous_audio_tokens=[[1, 2]],
        )


@pytest.mark.parametrize(
    "tokens", [[], [[1]], [[1.0, 2.0]], [[1, -1]], [[16, 1]], [[17, 1]], [[17, 17]], [[17, 17], [1, 2]]]
)
def test_invalid_previous_tokens_are_rejected(tokens):
    from easymagpie_vllm_omni.longform import _normalize_previous_audio_tokens

    with pytest.raises(ValueError, match="previous_audio_tokens"):
        _normalize_previous_audio_tokens(tokens, _arch())


def test_optional_terminal_eos_preserves_every_generated_speech_token():
    from easymagpie_vllm_omni.longform import _normalize_previous_audio_tokens

    arch = _arch()
    speech = [[1, 2], [5, 6]]
    expected = np.array(speech + [[3, 4]])
    np.testing.assert_array_equal(_normalize_previous_audio_tokens(speech, arch), expected)
    np.testing.assert_array_equal(_normalize_previous_audio_tokens(speech + [[17, 17]], arch), expected)
    prompt = build_longform_prompt(
        "Hello.",
        arch=arch,
        speaker_id="megan",
        conditioning_rows=7,
        user_audio=(np.zeros(12800, dtype=np.float32), 32000),
        previous_audio_tokens=speech,
    )
    assert prompt["mm_processor_kwargs"]["audio_roles"] == ["user"]
    assert prompt["prompt_token_ids"] == [0] * (7 + 3 + 10) + [1]
    assert prompt["additional_information"]["previous_audio_tokens"] == speech


def test_previous_token_history_uses_the_same_native_prefix_and_user_boundary():
    model = _model()
    speech_and_tail = torch.tensor([[1, 2], [5, 6], [3, 4]])
    history = model._build_previous_audio_rows(speech_and_tail)
    assert history.shape == (13, 2)
    torch.testing.assert_close(history[:5], torch.zeros(5, 2))
    torch.testing.assert_close(history[10], torch.tensor([22.0, 22.0]))
    torch.testing.assert_close(history[11:], speech_and_tail[:2].float())


def test_previous_tokens_cannot_enable_longform_on_a_regular_deployment():
    arch = _arch()
    arch.longform = False
    with pytest.raises(RuntimeError, match="longform=true"):
        build_longform_prompt(
            "Hello.",
            arch=arch,
            speaker_id="megan",
            conditioning_rows=7,
            user_audio=(np.zeros(12800, dtype=np.float32), 32000),
            previous_audio_tokens=[[1, 2]],
        )


def test_chunked_previous_token_rows_use_user_prefill_before_the_audio_marker_arrives():
    model = _model()
    kwargs = dict(
        input_ids=torch.zeros(3, dtype=torch.long), offset=7, conditioning_len=7, prompt_len=29, legacy_prompt_len=11
    )
    assert model._is_user_audio_prefill_chunk(**kwargs)
    model.arch.longform = False
    assert not model._is_user_audio_prefill_chunk(**kwargs)
