# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sample decode rows in mixed batches while retaining all original RNG draws."""
import torch
import triton
import triton.language as tl
from easymagpie_vllm_omni.fused_acoustic_sampling import _inverse_float32


@triton.jit
def _sanitize_selected(IN, ROWS, OUT, C: tl.constexpr, V: tl.constexpr, S: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    source = tl.load(ROWS + (row // C) * S)
    value = tl.load(IN + (source * C + row % C) * V + x, x < V, 0).to(tl.float32)
    value = tl.where(value != value, 0.0, tl.minimum(tl.maximum(value, -100.0), 100.0))
    tl.store(OUT + row * V + x, value, x < V)


def sanitize_selected_logits(logits, rows):
    _, channels, vocab = logits.shape
    output = torch.empty((rows.numel(), channels, vocab), device=logits.device, dtype=logits.dtype)
    _sanitize_selected[(rows.numel() * channels, triton.cdiv(vocab, 512))](
        logits, rows, output, C=channels, V=vocab, S=rows.stride(0), BLOCK=512
    )
    return output


@triton.jit
def _sample_selected(
    VALUES,
    IDS,
    NOISE,
    PREDICT,
    CODES,
    ROWS,
    K: tl.constexpr,
    C: tl.constexpr,
    Q: tl.constexpr,
    OFFSET: tl.constexpr,
    NB: tl.constexpr,
    NC: tl.constexpr,
    RS: tl.constexpr,
    INVERSE: tl.constexpr,
    CODEBOOK: tl.constexpr,
    EOS: tl.constexpr,
    MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    b = tl.load(ROWS + (row // C) * RS)
    c = row % C
    k = tl.arange(0, BLOCK)
    value = tl.load(VALUES + row * K + k, k < K, 0)
    divided = (value.to(tl.float32) * INVERSE).to(value.dtype).to(tl.float32)
    noise = tl.load(NOISE + b * NB + c * NC + k, k < K, 0)
    scores = tl.where(k < K, divided + noise, -float('inf'))
    pick = tl.argmax(scores, axis=0, tie_break_left=True)
    code = tl.load(IDS + row * K + pick)
    code = tl.where(code == CODEBOOK, EOS, code)
    code = tl.where(tl.load(PREDICT + b), code, MASK)
    tl.store(CODES + b * Q + OFFSET + c, code)


def sample_selected_topk(values, indices, noise, predict, codes, rows, offset, temperature, codebook, eos, mask):
    batch, channels, k = values.shape
    _sample_selected[(batch * channels,)](
        values,
        indices,
        noise,
        predict,
        codes,
        rows,
        K=k,
        C=channels,
        Q=codes.shape[1],
        OFFSET=offset,
        NB=noise.stride(0),
        NC=noise.stride(1),
        RS=rows.stride(0),
        INVERSE=_inverse_float32(float(temperature)),
        CODEBOOK=codebook,
        EOS=eos,
        MASK=mask,
        BLOCK=triton.next_power_of_2(k),
        num_warps=4,
        enable_fp_fusion=False,
    )
    # Unselected rows retain their initialized MASK values. The next predictor
    # block still receives every row and advances every native attention cache.
    return codes[:, offset : offset + channels]


@torch.no_grad()
def warm_selected_sampling(predictor):
    device = predictor.blocks[0].codebook_projection.weight.device
    dtype = predictor.blocks[0].codebook_projection.weight.dtype
    if device.type != 'cuda':
        return
    predict = torch.tensor([False, True], device=device)
    noise = torch.zeros((2, predictor.num_codebooks, predictor._sample_top_k), device=device)
    codes = torch.full((2, predictor.num_codebooks), predictor.arch.mask_token_id, device=device, dtype=torch.long)
    for index_dtype in [torch.int32, torch.int64]:
        rows = torch.tensor([1], device=device, dtype=index_dtype)
        offset = 0
        for block in predictor.blocks:
            logits = torch.zeros((2, block.num_codes, predictor.arch.codebook_size + 1), device=device, dtype=dtype)
            values, indices = torch.topk(sanitize_selected_logits(logits, rows), predictor._sample_top_k, dim=-1)
            sample_selected_topk(
                values,
                indices,
                noise[:, offset : offset + block.num_codes],
                predict,
                codes,
                rows,
                offset,
                max(float(predictor.temperature), 1e-4),
                predictor.arch.codebook_size,
                predictor.arch.audio_eos_id,
                predictor.arch.mask_token_id,
            )
            offset += block.num_codes
    print('SELECTED_SAMPLING_KERNELS_PREWARMED', offset, flush=True)
