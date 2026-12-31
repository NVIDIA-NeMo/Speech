# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode preparation without host scalar reads, and the masks of the unconditional CFG row."""
from types import SimpleNamespace
from typing import Any, Sequence

import pytest
import torch
from easymagpie_vllm_omni.cfg_pairing import CFG_PAIR_METADATA_KEY
from easymagpie_vllm_omni.easymagpie import EasyMagpieTTSForConditionalGeneration as Model
from torch import nn
from torch.profiler import ProfilerActivity, profile


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("ended", [0, 1])
@pytest.mark.parametrize("per_request_sampling", [False, True])
def test_decode_preparation_does_not_read_device_scalars(
    device: str,
    ended: int,
    per_request_sampling: bool,
) -> None:
    """Verify decode preparation issues no host scalar reads or stream synchronizations.

    Args:
        device: Device holding the model buffers and request feedback.
        ended: Phoneme EOS bit of the first request.
        per_request_sampling: Whether the model stages acoustic sampling settings per row.
    """
    model = _model(device, per_request_sampling=per_request_sampling)
    infos = [_info(device, phonemes=[1, 2, ended]), _info(device, phonemes=[9, 2, 0])]
    ids = torch.zeros(3, dtype=torch.long, device=device)[:2]
    model.preprocess_decode_batch(input_ids=ids, req_infos=infos)
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        model.preprocess_decode_batch(input_ids=ids, req_infos=infos)
        model.preprocess(ids[1:], None, _omni_is_prefill=False, **infos[1])
    keys = {event.key for event in prof.key_averages()}
    assert "aten::item" not in keys
    assert "aten::_local_scalar_dense" not in keys
    if device == "cuda":
        assert "cudaStreamSynchronize" not in keys
    assert model._dec_phoneme_state.tolist()[:2] == [[1, 2, ended], [9, 2, 0]]
    assert model._dec_phoneme_valid.tolist()[:2] == [2, 2]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("offset", [0, 1, 2, 4])
def test_text_and_audio_delay_and_fallback(
    device: str,
    offset: int,
) -> None:
    """Verify text masking past the buffered tokens and delayed audio BOS fallback without feedback.

    Args:
        device: Device holding the model buffers and request feedback.
        offset: Decode offset of the step being prepared.
    """
    model = _model(device)
    model.has_phoneme = False
    model.speech_delay = 1
    info = dict(decode_offset=offset, text_tokens=[4, 5, 6])
    ids = torch.zeros(1, dtype=torch.long, device=device)
    _, _, (update,) = model.preprocess_decode_batch(input_ids=ids, req_infos=[info])
    assert update == {"decode_offset": offset + 1}
    assert model._dec_text_mask[0].item() == (offset < 3)
    if offset < 3:
        assert model._dec_text_tokens[0].item() == info["text_tokens"][offset]
    assert model._dec_audio_valid[0].item() == (offset >= 1)
    if offset >= 1:
        assert model._dec_audio_codes[0].tolist() == [7, 7]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("entry", ["preprocess", "preprocess_decode_batch"])
def test_private_decode_masks_text_and_phonemes(device: str, entry: str) -> None:
    """Verify the unconditional CFG decode row feeds audio only, next to an unmasked conditional row.

    Args:
        device: Device holding the model buffers and request feedback.
        entry: Model hook that prepares the decode rows.
    """
    model = _model(device, per_request_sampling=True)
    model.arch.cfg_capability = {"version": 1}
    infos = [
        dict(_info(device, phonemes=[9, 2, 0]), use_cfg=True, **{CFG_PAIR_METADATA_KEY: {"branch": branch}})
        for branch in ("unconditional", "conditional")
    ]
    ids = torch.zeros(2, dtype=torch.long, device=device)
    if entry == "preprocess":
        for row, info in enumerate(infos):
            model.preprocess(ids[row : row + 1], None, _omni_is_prefill=False, **info)
    else:
        model.preprocess_decode_batch(input_ids=ids, req_infos=infos)
    assert model._dec_text_mask.tolist()[:2] == [0, 1]
    assert model._dec_phoneme_valid.tolist()[:2] == [0, 2]
    assert model._dec_audio_valid.tolist()[:2] == [1, 1]
    assert model._cfg_scale.tolist()[:2] == [2.5, 2.5]
    combined = torch.zeros(2, 4, device=device)
    model._assemble_decode_embeddings(combined, slice(0, 2))
    # Audio feeds 1.0 per channel, text 10.0 and phonemes 100.0: the private row carries audio only.
    assert combined[:, 0].tolist() == [1.0, 111.0]


def _model(device: str, per_request_sampling: bool = False) -> Model:
    """Build a minimal phoneme-enabled model with three-row decode buffers.

    Skips the test when CUDA is requested but unavailable.

    Args:
        device: Device for the model buffers.
        per_request_sampling: Whether the model stages acoustic sampling settings per row, as the CFG profiles do.

    Returns:
        An uninitialized model with stubbed architecture and zeroed decode buffers.
    """
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = object.__new__(Model)
    nn.Module.__init__(model)
    model.has_phoneme = True
    model.phonemes_delay = model.speech_delay = 0
    model.phoneme_eos_id, model.phoneme_bos_id, model.arch = (
        9,
        8,
        SimpleNamespace(phoneme_stacking_factor=2, audio_bos_id=7, use_user_speaking_end_token=False),
    )
    model.num_codebooks, model.embedding_dim = 2, 4
    model._combined_embeddings = torch.zeros(3, 4, device=device)
    for name, shape in [
        ("text_tokens", (3,)),
        ("text_mask", (3,)),
        ("phoneme_state", (3, 3)),
        ("phoneme_valid", (3,)),
        ("audio_codes", (3, 2)),
        ("audio_valid", (3,)),
    ]:
        setattr(model, "_dec_" + name, torch.zeros(shape, dtype=torch.long, device=device))
    if per_request_sampling:
        model.use_fixed_acoustic_sampling = True
        model._acoustic_temperature = torch.full((3,), 0.7, device=device)
        model._acoustic_top_k = torch.full((3,), 80, dtype=torch.long, device=device)
        model._cfg_scale = torch.ones(3, device=device)
    model.code_predictor = SimpleNamespace(
        embed_audio_frame=lambda codes: torch.ones(codes.shape[0], 4, device=codes.device)
    )
    model.text_embedding = lambda tokens: torch.full((tokens.shape[0], 4), 10.0, device=tokens.device)
    model._embed_phoneme = lambda tokens: torch.full((tokens.shape[0], 4), 100.0, device=tokens.device)
    return model


def _info(
    device: str,
    phonemes: Sequence[int] = (1, 2, 0),
) -> dict[str, Any]:
    """Build decode-step request information with phoneme and audio feedback.

    Args:
        device: Device for the feedback tensors.
        phonemes: Last stacked phoneme tokens fed back to the request, followed by its EOS bit.

    Returns:
        Request information at decode offset 2 with three buffered text tokens.
    """
    return dict(
        decode_offset=2,
        text_tokens=[3, 4, 5],
        gpu_state=dict(
            last_phoneme_token=torch.tensor([phonemes], device=device),
            last_audio_codes=torch.tensor([[4, 5]], device=device),
        ),
    )
