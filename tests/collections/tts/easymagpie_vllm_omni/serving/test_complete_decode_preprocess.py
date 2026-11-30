# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the complete-batch decode preprocess hook: it finishes only pure prepared decode batches."""
from types import SimpleNamespace

import numpy as np
import torch
from easymagpie_vllm_omni.runner import EasyMagpieGPUARModelRunner


def make_runner(count=3, enabled=True, prepared_rows=None, starts=None):
    prepared_rows = range(count) if prepared_rows is None else prepared_rows
    stored = []
    model = SimpleNamespace(
        _complete_decode_preprocess_enabled=enabled,
        _prepared_decode_updates={row: {"decode_offset": row + 10} for row in prepared_rows},
    )
    runner = SimpleNamespace(
        model=model,
        get_model=lambda: model,
        input_batch=SimpleNamespace(req_ids=[f"r{i}" for i in range(count)]),
        query_start_loc=SimpleNamespace(cpu=torch.arange(count + 1) if starts is None else torch.tensor(starts)),
        _update_intermediate_buffer=lambda req_id, update: stored.append((req_id, update)),
    )
    return runner, model, stored


def call(runner, embeds, counts):
    return EasyMagpieGPUARModelRunner._try_complete_decode_preprocess(
        runner, torch.zeros(4, dtype=torch.long), embeds, counts
    )


def test_pure_prepared_decode_batch_is_finished_in_one_step():
    runner, model, stored = make_runner()
    embeds = torch.ones(4, 8)
    assert call(runner, embeds, np.ones(3, dtype=np.int32))
    assert embeds[:3].eq(0).all() and embeds[3].eq(1).all()  # only decode rows are zeroed
    assert stored == [("r0", {"decode_offset": 10}), ("r1", {"decode_offset": 11}), ("r2", {"decode_offset": 12})]
    assert model._prepared_decode_updates == {}


def test_declines_without_touching_anything():
    cases = {
        "disabled": make_runner(enabled=False),
        "prefill_row": make_runner(),
        "unprepared_row": make_runner(prepared_rows=[0, 1]),
        "not_row_ordered": make_runner(starts=[0, 2, 3, 4]),
    }
    for name, (runner, model, stored) in cases.items():
        embeds = torch.ones(4, 8)
        counts = np.array([1, 5, 1], dtype=np.int32) if name == "prefill_row" else np.ones(3, dtype=np.int32)
        before = dict(model._prepared_decode_updates)
        assert not call(runner, embeds, counts), name
        assert embeds.eq(1).all() and not stored and model._prepared_decode_updates == before, name


def test_declines_without_embedding_buffer():
    runner, model, stored = make_runner()
    assert not call(runner, None, np.ones(3, dtype=np.int32))
    assert not stored and len(model._prepared_decode_updates) == 3
