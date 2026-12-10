# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Batched passive attention evidence and composed routes; no future frames.

All states belong to individual requests. Only the execution grid is shared.
The learned encoder and CPU lattice are unchanged.
"""
import torch
import triton
import triton.language as tl

ROW = 18  # meta,text,phones,weights,path,mix,route0,route1,out,nk,nt,np,3*(q,k)


@triton.jit
def _qk(
    TABLE,
    SCORE,
    ROW: tl.constexpr,
    NK: tl.constexpr,
    H: tl.constexpr,
    KV: tl.constexpr,
    D: tl.constexpr,
    DTYPE: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
):
    tile, head, request_layer = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    request, layer = request_layer // 3, request_layer % 3
    row = TABLE + request * ROW
    meta = tl.load(row).to(tl.pointer_type(tl.int64))
    position, capacity = tl.load(meta), tl.load(row + 9)
    x = tile * BK + tl.arange(0, BK)
    if tile * BK <= position and tile * BK < capacity:
        q = tl.load(row + 12 + layer * 2).to(tl.pointer_type(DTYPE))
        k = tl.load(row + 13 + layer * 2).to(tl.pointer_type(DTYPE))
        d = tl.arange(0, BD)
        query = tl.load(q + head * D + d, d < D, 0).to(tl.float32)
        key = tl.load(
            k + x[:, None] * KV * D + (head // (H // KV)) * D + d[None, :],
            (x[:, None] < capacity) & (x[:, None] <= position) & (d[None, :] < D),
            0,
        ).to(tl.float32)
        value = tl.sum(key * query[None, :], 1) * (D**-0.5)
        value = tl.where((x < capacity) & (x <= position), value, -float('inf'))
    else:
        value = tl.full((BK,), -float('inf'), tl.float32)
    tl.store(SCORE + (request_layer * H + head) * NK + x, value, x < NK)


@triton.jit
def _softmax(SCORE, PROB, NK: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    x = tl.arange(0, B)
    values = tl.load(SCORE + row * NK + x, x < NK, -float('inf'))
    p = tl.exp(values - tl.max(values, 0))
    p = p / tl.sum(p, 0)
    tl.store(PROB + row * NK + x, p, x < NK)


@triton.jit
def _extract(
    TABLE,
    PROB,
    TEXT_ROUTE,
    PHONE_ROUTE,
    ROW: tl.constexpr,
    NK: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    HT: tl.constexpr,
    NT: tl.constexpr,
    NP: tl.constexpr,
    BT: tl.constexpr,
    BP: tl.constexpr,
):
    request_layer, item = tl.program_id(0), tl.program_id(1)
    request, layer = request_layer // 3, request_layer % 3
    row = TABLE + request * ROW
    meta = tl.load(row).to(tl.pointer_type(tl.int64))
    text = tl.load(row + 1).to(tl.pointer_type(tl.int64))
    phones = tl.load(row + 2).to(tl.pointer_type(tl.int64))
    weights = tl.load(row + 3).to(tl.pointer_type(tl.float32))
    out = tl.load(row + 8).to(tl.pointer_type(tl.float32))
    ntcap, npcap = tl.load(row + 10), tl.load(row + 11)
    nt, np, pindex, flag = tl.load(meta + 1), tl.load(meta + 2), tl.load(meta + 3), tl.load(meta + 4)
    t = tl.arange(0, BT)
    text_position = tl.load(text + t, t < ntcap, 0)
    if item < H:
        lexical = tl.load(PROB + (request_layer * H + item) * NK + text_position, t < ntcap, 0.0)
        lexical = tl.where(t < nt, lexical, 0.0)
        channel = layer * H + item
        tl.store(out + channel * (ntcap + 1) + t, lexical, t < ntcap)
        tl.store(out + channel * (ntcap + 1) + ntcap, tl.maximum(0.0, 1.0 - tl.sum(lexical, 0)))
    else:
        route = item - H
        h = tl.arange(0, HT)
        if layer < 2:
            lexical = tl.load(
                PROB + (request_layer * H + h[:, None]) * NK + text_position[None, :],
                (h[:, None] < H) & (t[None, :] < ntcap),
                0.0,
            )
            lexical = tl.where(t[None, :] < nt, lexical, 0.0)
            w = tl.load(weights + layer * 2 * R * H + route * H + h, h < H, 0.0)
            direct = tl.sum(lexical * w[:, None], 0)
            if layer == 0:
                target = tl.load(row + 6).to(tl.pointer_type(tl.float32))
                tl.store(
                    target + (route * npcap + pindex) * ntcap + t, direct, (t < ntcap) & (flag != 0) & (pindex < npcap)
                )
            else:
                tl.store(TEXT_ROUTE + (request * R + route) * NT + t, direct, t < ntcap)
        if layer > 0:
            p = tl.arange(0, BP)
            phone_position = tl.load(phones + p, p < npcap, 0)
            values = tl.load(
                PROB + (request_layer * H + h[:, None]) * NK + phone_position[None, :],
                (h[:, None] < H) & (p[None, :] < npcap),
                0.0,
            )
            values = tl.where(p[None, :] < np, values, 0.0)
            w = tl.load(weights + (layer * 2 + 1) * R * H + route * H + h, h < H, 0.0)
            aggregate = tl.sum(values * w[:, None], 0)
            tl.store(PHONE_ROUTE + ((request * 2 + layer - 1) * R + route) * NP + p, aggregate, p < npcap)


@triton.jit
def _compose(
    TABLE,
    PHONE_ROUTE,
    ROW: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    NP: tl.constexpr,
    BP: tl.constexpr,
    BT: tl.constexpr,
    LAYER: tl.constexpr,
):
    request, route, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = TABLE + request * ROW
    nt, np = tl.load(row + 10), tl.load(row + 11)
    out = tl.load(row + 8).to(tl.pointer_type(tl.float32))
    first = tl.load(row + 6).to(tl.pointer_type(tl.float32))
    p, t = tl.arange(0, BP), tile * BT + tl.arange(0, BT)
    lower = tl.load(first + (route * np + p[:, None]) * nt + t[None, :], (p[:, None] < np) & (t[None, :] < nt), 0.0)
    if LAYER == 2:
        second = tl.load(row + 7).to(tl.pointer_type(tl.float32))
        mix = tl.load(row + 5).to(tl.pointer_type(tl.float32))
        other = tl.load(
            second + (route * np + p[:, None]) * nt + t[None, :], (p[:, None] < np) & (t[None, :] < nt), 0.0
        )
        lower = lower * tl.load(mix + route * 2) + other * tl.load(mix + route * 2 + 1)
    weights = tl.load(PHONE_ROUTE + ((request * 2 + LAYER - 1) * R + route) * NP + p, p < np, 0.0)
    indirect = tl.sum(weights[:, None] * lower, 0)
    channel = 3 * H + (LAYER - 1) * R + route
    tl.store(out + channel * (nt + 1) + t, indirect, t < nt)


@triton.jit
def _finish(
    TABLE,
    TEXT_ROUTE,
    ROW: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    NT: tl.constexpr,
    BT: tl.constexpr,
    LAYER: tl.constexpr,
):
    request, route = tl.program_id(0), tl.program_id(1)
    row = TABLE + request * ROW
    meta = tl.load(row).to(tl.pointer_type(tl.int64))
    nt, np = tl.load(row + 10), tl.load(row + 11)
    out = tl.load(row + 8).to(tl.pointer_type(tl.float32))
    channel = 3 * H + (LAYER - 1) * R + route
    t = tl.arange(0, BT)
    indirect = tl.load(out + channel * (nt + 1) + t, t < nt, 0.0)
    tl.store(out + channel * (nt + 1) + nt, tl.maximum(0.0, 1.0 - tl.sum(indirect, 0)))
    if LAYER == 1:
        target = tl.load(row + 7).to(tl.pointer_type(tl.float32))
        gate = tl.load(tl.load(row + 4).to(tl.pointer_type(tl.float32)) + route)
        direct = tl.load(TEXT_ROUTE + (request * R + route) * NT + t, t < nt, 0.0)
        value = (1.0 - gate) * direct + gate * indirect
        index, flag = tl.load(meta + 3), tl.load(meta + 4)
        tl.store(target + (route * np + index) * nt + t, value, (t < nt) & (flag != 0) & (index < np))


def supported(head, queries):
    return (
        head.use_attention_composition
        and head.num_layers == 3
        and head.num_channels == 3 * head.num_heads + 2 * head.composition_num_routes
        and all(q.size(0) == 1 and q.stride(1) == q.size(2) and q.stride(2) == 1 for q in queries)
        and queries[0].dtype in (torch.bfloat16, torch.float16, torch.float32)
    )


def _row(graph, stream):
    if not hasattr(graph, '_evidence_table_row'):
        tensors = [
            graph.meta,
            graph.text,
            graph.phonemes,
            graph.weights,
            graph.path_weights,
            graph.layer_weights[0],
            *graph.routes,
            graph.output,
        ]
        row = [v.data_ptr() for v in tensors]
        row += [graph.k[0].size(0), graph.text.numel(), graph.phonemes.numel()]
        for q, k in zip(graph.q, graph.k):
            row += [q.data_ptr(), k.data_ptr()]
        assert len(row) == ROW
        graph._evidence_table_row = row, tensors + [*graph.q, *graph.k], {}
    row, tensors, streams = graph._evidence_table_row
    if stream.cuda_stream not in streams:
        for value in tensors:
            value.record_stream(stream)
        streams[stream.cuda_stream] = stream
    return row


def run(entries, shared_table=None):
    if not entries:
        return
    graphs = [entry[0] for entry in entries]
    head = graphs[0].head
    h = head.num_heads
    routes = head.composition_num_routes
    device = graphs[0].meta.device
    stream = torch.cuda.current_stream(device)
    nk = max(g.k[0].size(0) for g in graphs)
    nt = max(g.text.numel() for g in graphs)
    np = max(g.phonemes.numel() for g in graphs)
    dim = graphs[0].q[0].size(-1)
    kv = graphs[0].k[0].size(1)
    batch = len(graphs)
    if shared_table is None:
        table = torch.tensor([_row(g, stream) for g in graphs], dtype=torch.int64, pin_memory=True).to(
            device, non_blocking=True
        )
        row_width = ROW
    else:
        shared, row_width, _, offset = shared_table
        table = shared[offset:]
    score = torch.empty(batch, 3, h, nk, device=device, dtype=torch.float32)
    prob = torch.empty_like(score)
    text_route = torch.empty(batch, routes, nt, device=device, dtype=torch.float32)
    phone_route = torch.empty(batch, 2, routes, np, device=device, dtype=torch.float32)
    dtype = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}[graphs[0].q[0].dtype]
    _qk[(triton.cdiv(nk, 64), h, batch * 3)](
        table,
        score,
        ROW=row_width,
        NK=nk,
        H=h,
        KV=kv,
        D=dim,
        DTYPE=dtype,
        BK=64,
        BD=triton.next_power_of_2(dim),
        num_warps=4,
    )
    _softmax[(batch * 3 * h,)](score, prob, NK=nk, B=triton.next_power_of_2(nk), num_warps=4)
    _extract[(batch * 3, h + routes)](
        table,
        prob,
        text_route,
        phone_route,
        ROW=row_width,
        NK=nk,
        H=h,
        R=routes,
        HT=triton.next_power_of_2(h),
        NT=nt,
        NP=np,
        BT=triton.next_power_of_2(nt),
        BP=triton.next_power_of_2(np),
        num_warps=8 if max(nt, np) > 256 else 4,
        enable_fp_fusion=False,
    )
    for layer in (1, 2):
        _compose[(batch, routes, triton.cdiv(nt, 16))](
            table,
            phone_route,
            ROW=row_width,
            H=h,
            R=routes,
            NP=np,
            BP=triton.next_power_of_2(np),
            BT=16,
            LAYER=layer,
            num_warps=8 if np > 256 else 4,
            enable_fp_fusion=False,
        )
        _finish[(batch, routes)](
            table,
            text_route,
            ROW=row_width,
            H=h,
            R=routes,
            NT=nt,
            BT=triton.next_power_of_2(nt),
            LAYER=layer,
            num_warps=4,
            enable_fp_fusion=False,
        )
