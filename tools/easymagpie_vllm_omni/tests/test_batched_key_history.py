# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact current-forward K copies across mixed layouts and request reordering."""
import random
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('triton')
from easymagpie_vllm_omni.batched_key_history import copy_key_history


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_batched_history_is_exact():
    torch.manual_seed(982)
    rng = random.Random(2844)
    checked = 0
    fused = 0
    legacy = 0
    for dtype in [torch.bfloat16, torch.float16, torch.float32]:
        for batch in [1, 4, 13, 32]:
            states = {
                i: SimpleNamespace(
                    keys=tuple(torch.zeros(256, 4, 128, device='cuda', dtype=dtype) for _ in range(3)), key_length=0
                )
                for i in range(batch)
            }
            refs = {
                i: SimpleNamespace(keys=tuple(torch.zeros_like(k) for k in st.keys), key_length=0)
                for i, st in states.items()
            }
            for step in range(32):
                order = list(range(batch))
                rng.shuffle(order)
                lengths = [rng.choice([1, 1, 1, 3, 8]) for _ in order]
                for i, n in zip(order, lengths):
                    if states[i].key_length + n > 256:
                        for st in [states[i], refs[i]]:
                            for k in st.keys:
                                k.zero_()
                            st.key_length = 0
                total = sum(lengths) + batch
                # Three distinct source layouts: packed QKV, contiguous, strided D.
                a = torch.randn(total, 20, 128, device='cuda', dtype=dtype)[:, 12:16, :]
                b = torch.randn(total, 4, 128, device='cuda', dtype=dtype)
                c = torch.randn(total, 4, 256, device='cuda', dtype=dtype)[:, :, ::2]
                sources = [a, b, c]
                active = []
                start = 0
                for physical, (i, n) in enumerate(zip(order, lengths)):
                    active.append((physical, (i, start, n, states[i].key_length, step == 0, 0, True)))
                    start += n + 1
                for _, (i, start, n, offset, *_) in active:
                    for stored, current in zip(refs[i].keys, sources):
                        stored[offset : offset + n].copy_(current[start : start + n])
                    refs[i].key_length += n
                sampling = torch.cuda.get_rng_state()
                used = copy_key_history(active, states, sources, 256)
                assert torch.equal(sampling, torch.cuda.get_rng_state())
                if used:
                    fused += 1
                else:
                    legacy += 1
                    for _, (i, start, n, offset, *_) in active:
                        for stored, current in zip(states[i].keys, sources):
                            stored[offset : offset + n].copy_(current[start : start + n])
                        states[i].key_length += n
                for i in order:
                    assert states[i].key_length == refs[i].key_length
                    for x, y in zip(states[i].keys, refs[i].keys):
                        assert torch.equal(x, y), (dtype, batch, step, i)
                    checked += 1
            if batch >= 4:
                before = states[order[0]].key_length
                repeated = [active[0]] * 4
                assert not copy_key_history(repeated, states, sources, 256)
                assert states[order[0]].key_length == before
