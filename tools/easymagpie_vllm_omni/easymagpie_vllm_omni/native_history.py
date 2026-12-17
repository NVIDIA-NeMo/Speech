# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""One historical AGENT turn packed like native multiturn training."""
import torch


def build_native_history_prefill(model, conditioning, info):
    """Return backbone inputs, teacher-forced ACP targets, and current-text start.

    Audio codes are finalized model-domain speech frames, with no generated
    warmup or terminal EOS. The two neutral boundary slots, shifted EOS, USER
    profile, and cropped USER encoder frames follow native training packing.
    """
    arch = model.arch
    arch.require_native_history_prefill()
    if model.speech_delay != 5 or model.phonemes_delay != 3 or arch.phoneme_stacking_factor != 1:
        raise ValueError("Native previous-turn history requires speech/phoneme delays 5/3 and one phoneme stack")
    device = conditioning.device
    codes = torch.as_tensor(info['previous_audio_tokens'], device=device)
    if codes.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("previous_audio_tokens must contain integer model-domain codes")
    codes = codes.long()
    if codes.ndim != 2 or codes.shape[1] != model.num_codebooks or not codes.shape[0]:
        raise ValueError("previous_audio_tokens must be nonempty [speech frames, codebooks]")
    if bool(((codes < 0) | (codes >= arch.codebook_size)).any()):
        raise ValueError("Historical speech codes must exclude warmup and all control tokens, including EOS")
    user = torch.as_tensor(arch.user_silence_codes, device=device, dtype=torch.long)
    if user.shape != (5, model.num_codebooks) or bool(((user < 0) | (user >= arch.codebook_size)).any()):
        raise ValueError("Native continuation requires the exported five-frame encoding of exact 0.4s USER silence")
    phones = torch.as_tensor(info['previous_phoneme_tokens'], device=device)
    if phones.numel() and phones.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("previous_phoneme_tokens must contain integer actual predictions")
    phones = phones.long()
    if phones.ndim != 1 or bool(((phones < 0) | (phones >= arch.phoneme_vocab_size)).any()):
        raise ValueError("previous_phoneme_tokens must be the actual flat finalized prediction sequence")
    count = codes.shape[0]
    current_start = count + 6
    length = current_start + 4
    width = model.embedding_dim
    text = torch.zeros((length, width), device=device, dtype=torch.float32)
    previous_ids = model._encode_text_stream(info['previous_text'])
    previous_ids = previous_ids[:length]
    if previous_ids:
        text[: len(previous_ids)] = model.text_embedding(torch.tensor(previous_ids, device=device)).float()
    # The native dataset's interruption marker closes the preceding AGENT
    # supervision at N-1. It is removed from the text channel before embedding.
    text[count - 1].zero_()
    current_ids = model._encode_text_stream(info['text'])
    prefix = current_ids[:4]
    if prefix:
        text[current_start : current_start + len(prefix)] = model.text_embedding(
            torch.tensor(prefix, device=device)
        ).float()
    audio = torch.zeros_like(text)
    inputs = torch.full(
        (length - 5, model.num_codebooks), arch.audio_user_speaking_id, device=device, dtype=torch.long
    )
    inputs[0].fill_(arch.audio_bos_id)
    inputs[1 : count + 1] = codes
    inputs[count + 1].fill_(arch.audio_eos_id)
    audio[5:] = model.code_predictor.embed_audio_frame(inputs).float()
    phoneme = torch.zeros_like(text)
    previous_phones = torch.cat(
        (phones.new_tensor([model.phoneme_bos_id]), phones, phones.new_tensor([model.phoneme_eos_id]))
    )[:current_start]
    if previous_phones.numel():
        phoneme[3 : 3 + len(previous_phones)] = model.phoneme_embeddings[0](previous_phones).float()
    # Only BOS is known for the current target. The last prefill row predicts
    # phoneme 1; the next decode row predicts phoneme 2 without producing speech.
    bos = phones.new_tensor([model.phoneme_bos_id])
    phoneme[current_start + 3] = model.phoneme_embeddings[0](bos)[0].float()
    user_channel = torch.zeros_like(text)
    user_channel[count + 7 : count + 10] = model.code_predictor.embed_audio_frame(user[1:-1]).float()
    combined = text + audio
    combined = combined + phoneme
    combined = combined + user_channel
    combined = torch.cat((conditioning.float(), combined), dim=0).to(conditioning.dtype)
    teacher = torch.full((combined.shape[0], model.num_codebooks), arch.mask_token_id, device=device, dtype=torch.long)
    at = len(conditioning) + 5
    teacher[at : at + count] = codes
    teacher[at + count].fill_(arch.audio_eos_id)
    return combined, teacher, len(conditioning) + current_start, current_ids
