# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare integer decode channels without temporary GPU feedback stacks.

Owned feedback is read directly through pointer metadata. Any input aliasing a
mutable destination buffer is cloned before launch, preserving reorder safety.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_pointer(
    META,
    TEXT,
    TMASK,
    AUDIO,
    AVALID,
    PHONE,
    PVALID,
    EOUT,
    A: tl.constexpr,
    P: tl.constexpr,
    ABOS: tl.constexpr,
    PBOS: tl.constexpr,
    PEOS: tl.constexpr,
    HAS_P: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    physical = tl.load(META + row * 9)
    token = tl.load(META + row * 9 + 1)
    text_valid = tl.load(META + row * 9 + 2)
    audio_mode = tl.load(META + row * 9 + 3)
    phone_mode = tl.load(META + row * 9 + 4)
    audio_pointer = tl.load(META + row * 9 + 5).to(tl.pointer_type(tl.int64))
    old = tl.load(TEXT + physical)
    tl.store(TEXT + physical, tl.where(text_valid != 0, token, old))
    tl.store(TMASK + physical, text_valid)
    tl.store(AVALID + physical, (audio_mode > 0).to(tl.int64))
    x = tl.arange(0, B)
    feedback = tl.load(audio_pointer + x, (x < A) & (audio_mode == 2), 0)
    own = tl.load(AUDIO + physical * A + x, x < A, 0)
    codes = tl.where(audio_mode == 1, ABOS, tl.where(audio_mode == 2, feedback, own))
    tl.store(AUDIO + physical * A + x, codes, x < A)
    if HAS_P:
        phone_pointer = tl.load(META + row * 9 + 6).to(tl.pointer_type(tl.int64))
        end_address = tl.load(META + row * 9 + 7)
        end_constant = tl.load(META + row * 9 + 8) != 0
        previous = (tl.load(end_address.to(tl.pointer_type(tl.uint8)), end_address != 0, 0) != 0) | end_constant
        predicted = tl.load(phone_pointer + x, (x < P) & (phone_mode == 2), 0)
        own_phone = tl.load(PHONE + physical * P + x, x < P, 0)
        phonemes = tl.where(phone_mode == 1, PBOS, tl.where(phone_mode == 2, predicted, own_phone))
        tl.store(PHONE + physical * P + x, phonemes, x < P)
        tl.store(PVALID + physical, ((phone_mode > 0) & (~previous)).to(tl.int64))
        ended = previous | ((phone_mode == 2) & (tl.sum(((phonemes == PEOS) & (x < P)).to(tl.int32), 0) > 0))
        tl.store(EOUT + row, ended)


def prepare_decode_channels(model, metadata, audio, phonemes, ended_flags):
    """Return device row indices and sticky EOS, without reading GPU predicates."""
    device = model._dec_audio_codes.device
    destinations = [
        getattr(model, n, None)
        for n in (
            '_dec_text_tokens',
            '_dec_text_mask',
            '_dec_audio_codes',
            '_dec_audio_valid',
            '_dec_phoneme_tokens',
            '_dec_phoneme_valid',
        )
    ]
    ranges = [
        (t.data_ptr(), t.data_ptr() + t.numel() * t.element_size())
        for t in destinations
        if isinstance(t, torch.Tensor)
    ]
    held = []
    stream = torch.cuda.current_stream(device)

    def owned_pointer(t):
        begin = t.data_ptr()
        end = begin + t.numel() * t.element_size()
        if any(begin < stop and end > start for start, stop in ranges):
            t = t.clone()
            held.append(t)
        # Raw pointer arguments bypass normal tensor argument handling. Keep
        # feedback allocated on an async producer stream alive on this stream.
        t.record_stream(stream)
        return t.data_ptr()

    rows = []
    for index, meta in enumerate(metadata):
        ap = owned_pointer(audio[index]) if meta[3] == 2 else 0
        pp = ep = ec = 0
        if model.has_phoneme:
            if meta[4] == 2:
                pp = owned_pointer(phonemes[index])
            ended = ended_flags[index]
            if isinstance(ended, torch.Tensor):
                ep = owned_pointer(ended)
            else:
                ec = int(bool(ended))
        rows.append(tuple(meta) + (ap, pp, ep, ec))
    source = torch.tensor(rows, dtype=torch.long, pin_memory=True)
    meta = source.to(device, non_blocking=True)
    ended = torch.empty(len(rows), dtype=torch.bool, device=device)
    p = model.arch.phoneme_stacking_factor if model.has_phoneme else 1
    _prepare_pointer[(len(rows),)](
        meta,
        model._dec_text_tokens,
        model._dec_text_mask,
        model._dec_audio_codes,
        model._dec_audio_valid,
        model._dec_phoneme_tokens if model.has_phoneme else model._dec_audio_codes,
        model._dec_phoneme_valid if model.has_phoneme else model._dec_audio_valid,
        ended,
        A=model.num_codebooks,
        P=p,
        ABOS=model.arch.audio_bos_id,
        PBOS=model.phoneme_bos_id if model.has_phoneme else -1,
        PEOS=model.phoneme_eos_id if model.has_phoneme else -1,
        HAS_P=model.has_phoneme,
        B=triton.next_power_of_2(max(model.num_codebooks, p)),
        num_warps=4,
    )
    return meta[:, 0], ended
