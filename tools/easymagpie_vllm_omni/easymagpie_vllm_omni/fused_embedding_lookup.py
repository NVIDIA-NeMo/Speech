# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Startup-validated exact-value table for one fixed-weight FSQ predictor channel."""
import torch
import triton
import triton.language as tl


@triton.jit
def _lookup(
    TABLE,
    CODES,
    OUT,
    H: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
    CHANNEL: tl.constexpr,
    S: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    code = tl.load(CODES + row * S)
    # FSQ decoding is periodic for negative ordinary IDs; special IDs clamp.
    ordinary = (code & (C - 1)) if C & (C - 1) == 0 else ((code % C) + C) % C
    code = tl.where(code < C, ordinary, tl.minimum(code, N - 1))
    value = tl.load(TABLE + (CHANNEL * N + code) * H + col, col < H, 0)
    tl.store(OUT + row * H + col, value, col < H)


def lookup_codebook(table, codes, channel, codebook):
    out = torch.empty((codes.shape[0], table.shape[2]), dtype=table.dtype, device=table.device)
    _lookup[(codes.shape[0], triton.cdiv(table.shape[2], 256))](
        table,
        codes,
        out,
        H=table.shape[2],
        N=table.shape[1],
        C=codebook,
        CHANNEL=channel,
        S=codes.stride(0),
        BLOCK=256,
        num_warps=4,
    )
    return out


@torch.no_grad()
def validate_lookup(embedder, table, batch_sizes=range(1, 33)):
    """Validate fixed-weight values at startup, outside the generation path."""
    count = table.shape[1]
    for batch in batch_sizes:
        for channel in range(table.shape[0]):
            counter = torch.zeros((), dtype=torch.long, device=table.device)
            offset = torch.zeros((), dtype=torch.long, device=table.device)
            base = torch.arange(batch, device=table.device)

            def compare():
                codes = ((base + offset) % count).unsqueeze(-1)
                offset.add_(batch)
                expected = embedder._embed_codebooks_original(codes, (channel,))
                actual = lookup_codebook(table, codes, channel, embedder.codebook_size)
                counter.add_((expected.view(torch.int16) != actual.view(torch.int16)).sum())

            for _ in range(2):
                compare()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                compare()
            counter.zero_()
            offset.zero_()
            for _ in range(triton.cdiv(count, batch)):
                graph.replay()
            if int(counter.cpu()):
                return False
    return True
