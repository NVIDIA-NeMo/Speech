# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datetime
import io
import json
import os
import pickle
import random
import time
from collections import Counter
from fractions import Fraction
from itertools import chain
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from hydra import compose, initialize_config_dir
from lhotse.indexing import create_jsonl_index
from omegaconf import OmegaConf
from torch.utils.data import IterableDataset, get_worker_info
from torch.utils.data._utils.pin_memory import pin_memory

from nemo.collections.common.data.lhotse.broadcasting import BroadcastingDataLoader
from nemo.collections.common.data.lhotse.dataloader import (
    get_lhotse_dataloader_from_config,
    get_lhotse_sampler_from_config,
    make_structured_with_schema_warnings,
)
from nemo.collections.common.data.lhotse.finite_epoch import EpochPlan, Source, assign_packs, repetitions
from nemo.collections.common.data.lhotse.finite_worker import PackRefs, Read, WorkerStatus
from nemo.collections.common.data.lhotse.stateful_rng import StatefulRandomMixin
from nemo.collections.speechlm2.data.salm_dataset import SALMDataset

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("value", ["-1/3", "inf", "nan", "1/0", True, None])
def test_invalid_repetitions(value):
    with pytest.raises(ValueError, match="repetitions"):
        repetitions(value)


def test_windows_and_pass_continuity():
    sources = [
        Source((i,), n, repetitions(r), str(i))
        for i, (n, r) in enumerate([(113, 0.5), (2, "1/3"), (3, "1.25"), (7, 0), (1013, 1)])
    ]
    visits = [Counter() for _ in sources]
    for e in range(12):
        plan = EpochPlan(sources, e, 123)
        assert plan.windows == 100
        seen = Counter()
        start = 0
        for w in range(1, plan.windows + 1):
            stop = sum(plan.boundaries(w))
            for slot, row in plan.references(start, stop):
                seen[slot] += 1
                visits[slot][row] += 1
            for j, q in enumerate(plan.quotas):
                assert abs(seen[j] * plan.windows - w * q) < plan.windows
            start = stop
        assert [seen[j] for j in range(len(sources))] == plan.quotas
        # Compare every prefix with uninterrupted per-source passes, including partial passes.
        for slot, source in enumerate(sources):
            count = source.start(e + 1)
            assert visits[slot] == Counter(plan.row(slot, i) for i in range(count))
            passes = count // source.size
            assert all(passes <= visits[slot][row] <= passes + 1 for row in range(source.size))


def test_large_plan_is_lazy():
    p = EpochPlan([Source((i,), 10**9, Fraction(1), str(i)) for i in range(1000)], 0, 33)
    assert len(list(p.references(0, 32))) == 32
    assert len(p._ends) == 2
    assert len(p._orders) <= 32


@pytest.mark.parametrize("ranks,workers", [(1, 4), (3, 1), (17, 4)])
def test_adversarial_drift_and_tail(ranks, workers):
    rng = random.Random(42)
    slots = ranks * workers
    assigned = [0] * slots
    for count in [slots] * 500 + [rng.randrange(slots)]:
        packs = [range(rng.choice([1, 2, 512, 1024])) for _ in range(count)]
        old = assigned.copy()
        order = assign_packs(packs, assigned, ranks)
        assert Counter(map(id, packs)) == Counter(id(p) for p in order if p is not None)
        assert len(order) % ranks == 0 and all(order[:-ranks])
        for i, pack in enumerate(order):
            old[i] += len(pack) if pack is not None else 0
            assert max(old) - min(old) <= 2048
        assert old == assigned
        if count == slots:
            assert max(assigned) - min(assigned) <= 1024


@pytest.mark.parametrize("workers", [0, 2])
def test_resume_and_epoch_boundary(tmp_path, workers):
    cfg = _config(tmp_path, workers=workers)
    dl = _loader(cfg)
    it = iter(dl)
    prefix = [next(it) for _ in range(5)]
    assert dl.epoch_state.progress.steps == 5
    assert dl.epoch_state.progress.examples == sum(map(len, prefix))
    state = dl.state_dict()
    rest = list(dl)
    assert sorted(map(int, chain.from_iterable(prefix + rest))) == list(range(97))
    resumed = _loader(cfg)
    resumed.load_state_dict(state)
    assert list(resumed) == rest
    assert resumed.epoch_state.progress.examples == 97
    second = list(dl)
    assert second != prefix + rest
    assert list(resumed) == second
    assert sorted(map(int, chain.from_iterable(second))) == list(range(97))


@pytest.mark.parametrize("n,workers", [(1, 0), (7, 1), (101, 2)])
def test_dp_tail_and_resume(tmp_path, n, workers):
    cfg = _config(tmp_path, n=n, workers=workers)
    cfg.update(batch_output_tokens=36, quadratic_factor=500)
    _run_dp(tmp_path, 3, _dp_check, cfg, n)


def test_nested_blend_fractional_continuation(tmp_path):
    cfg = _config(tmp_path, n=5)
    child = cfg["input_cfg"][0]["input_cfg"][0]
    other = dict(child, repetitions=0)
    path = tmp_path / "child.yaml"
    path.write_text(json.dumps([child, other]))
    cfg["input_cfg"] = [{"type": "group", "input_cfg": str(path)}]
    dl = _loader(cfg)
    runs = [list(chain.from_iterable(dl)) for _ in range(4)]
    assert list(map(len, runs)) == [2, 3, 2, 3]
    for j in [0, 2]:
        assert sorted(map(int, runs[j] + runs[j + 1])) == list(range(5))


def test_fractional_visits_match_fast_groundtruth_and_full_validation(tmp_path):
    cfg = _config(tmp_path, n=10)
    cfg["input_cfg"][0]["repetitions"] = 1  # The leaf requests half a pass.
    fast = _loader(dict(cfg, metadata_only=True))
    full = _loader(dict(cfg, metadata_only=False))
    visits = []
    for _ in range(2):
        expected = list(chain.from_iterable(fast))
        assert len(expected) == 5
        assert list(chain.from_iterable(full)) == expected
        visits.extend(expected)
    assert sorted(map(int, visits)) == list(range(10))


def test_skip_zero_quota_and_filtered(tmp_path):
    cfg = _config(tmp_path, n=1)
    cfg["input_cfg"][0]["repetitions"] = "1/500000"
    dl = _loader(cfg)
    assert list(dl) == [["0"]]
    assert dl.epoch_state.plan.epoch == 999999
    cfg["max_tokens"] = 1
    dl = _loader(cfg)
    assert list(dl) == []
    assert dl.epoch_state.rejected == {(0, "filter"): 1}


@pytest.mark.parametrize(
    "overrides",
    [
        {"weight": 0.2},
        {"force_finite": False},
        {"reweight_temperature": 1},
        {"repetitions": -1},
        {"indexed": False},
        {"max_open_streams": 3},
        {"shuffle": False},
        {"shard_seed": "randomized"},
        {"force_map_dataset": True},
        {"force_iterable_dataset": False},
        {"slice_length": 1},
        {"sampling_mode": "weighted"},
        {"blend_windows_per_epoch": 5},
        {"packed_batch_balance_window": 2},
    ],
)
def test_reject_conflicting_nested_options(tmp_path, overrides):
    cfg = _config(tmp_path)
    cfg["input_cfg"][0]["input_cfg"][0].update(overrides)
    with pytest.raises(ValueError):
        _loader(cfg)


def test_invalid_resume(tmp_path):
    cfg = _config(tmp_path)
    dl = _loader(cfg)
    next(iter(dl))
    state = dl.state_dict()
    cfg["input_cfg"][0]["repetitions"] = 3
    dl = _loader(cfg)
    with pytest.raises(ValueError, match="Incompatible finite"):
        dl.load_state_dict(state)


@pytest.mark.parametrize("workers", [0, 2])
def test_full_audio_batches_and_resume(tmp_path, workers):
    wav = tmp_path / "audio.wav"
    sf.write(wav, np.arange(3200, dtype=np.float32) / 3200, 16000)
    path = tmp_path / "data.jsonl"
    with path.open("w") as f:
        for i in range(27):
            turns = [
                {"from": "User", "type": "audio", "duration": 0.2, "value": str(wav)},
                {"from": "Assistant", "type": "text", "value": "response" * (1 + i % 6)},
            ]
            print(json.dumps({"id": str(i), "conversations": turns}), file=f)
    create_jsonl_index(path)
    cfg = _config(tmp_path, workers=workers)
    cfg["audio_token_estimator"] = {
        "preprocessor": {"n_fft": 512, "hop_length": 160, "stft_pad_amount": 256},
        "subsampling": {"type": "feature_stacking", "factor": 8},
    }
    cfg["fault_tolerant_audio_loading"] = False
    cfg["token_equivalent_duration"] = 0.08
    tok = _CharTokenizer()
    tok.pad = tok.unk_id = 0
    ds = SALMDataset(tok, pack_audio=True, pack_sequences=True, batch_tokens=145, strict_audio_loading=True)

    def build():
        return get_lhotse_dataloader_from_config(cfg, 0, 1, ds, tok)

    loader = build()
    it = iter(loader)
    first = next(it)
    assert first["input_ids"].ndim == 1 and first["loss_mask"].any()
    assert first["audio_lens"].tolist() == [3200] * len(first["conversations"])
    assert 0 < first["packing_efficiency"] <= 1
    state = loader.state_dict()
    expected = next(it)
    loader = build()
    loader.load_state_dict(state)
    restored = next(iter(loader))
    assert [c.id for c in restored["conversations"]] == [c.id for c in expected["conversations"]]
    for k, v in expected.items():
        if torch.is_tensor(v):
            assert torch.equal(v, restored[k]), k


@pytest.mark.parametrize("workers", [0, 2])
def test_resume_at_end(tmp_path, workers):
    cfg = _config(tmp_path, n=6, workers=workers)
    dl = _loader(cfg)
    first = list(dl)
    state = dl.state_dict()
    second = list(dl)
    other = _loader(cfg)
    other.load_state_dict(state)
    assert list(other) == second != first


def test_stateless_packed_blend_and_rare_repetitions(tmp_path):
    cfg = _config(tmp_path, n=13)
    cfg.update(use_stateful_dataloader=False)
    cfg["input_cfg"][0]["repetitions"] = 1
    entry = cfg["input_cfg"][0]["input_cfg"][0]
    cfg["input_cfg"] = [dict(entry, repetitions="1/3"), dict(entry, repetitions=2)]
    dl = _loader(cfg)
    counts = Counter(chain.from_iterable(chain.from_iterable(list(dl) for _ in range(3))))
    assert counts == Counter({str(i): 7 for i in range(13)})


def test_restore_matches_during_first_round_and_prefetch(tmp_path):
    cfg = _config(tmp_path, n=50, workers=3)
    loader = _loader(cfg)
    it = iter(loader)
    first = next(it)
    state = loader.state_dict()
    assert loader.epoch_state.progress.steps == 1
    assert loader.epoch_state.progress.examples == len(first)
    rest = list(it)
    loader.load_state_dict(state)
    assert list(loader) == rest
    assert loader.epoch_state.progress.examples == 50


def test_restore_during_overlapped_refill(tmp_path):
    cfg = _config(tmp_path, n=133, workers=3)
    cfg.update(batch_tokens=60, packed_batch_balance_window=4, prefetch_factor=1)

    def fresh():
        return get_lhotse_dataloader_from_config(cfg, 0, 1, _RandomIds(), _CharTokenizer())

    loader = fresh()
    it = iter(loader)
    # Three initial packs, then three of the four rounds and one batch of the last.
    prefix = [next(it) for _ in range(13)]
    state = loader.state_dict()
    assert loader.epoch_state.progress.steps == len(prefix)
    assert loader.epoch_state.progress.examples == sum(len(ids) for ids, _ in prefix)
    assert len(loader.epoch_state.pending) == 2 + 12
    rest = list(it)
    resumed = fresh()
    resumed.load_state_dict(state)
    assert list(resumed) == rest
    assert sorted(int(i) for ids, _ in prefix + rest for i in ids) == list(range(133))


def test_early_refill_preserves_requests_and_delivered_cursor(tmp_path):
    cfg = _config(tmp_path, n=330, workers=2)
    cfg.update(batch_tokens=300, packing_buffer_size=6, packed_batch_balance_window=6)

    def fresh(prefetch):
        return get_lhotse_dataloader_from_config(
            dict(cfg, prefetch_factor=prefetch), 0, 1, _RandomIds(), _CharTokenizer()
        )

    def run(prefetch):
        loader = fresh(prefetch)
        reads = []
        send = loader._inner._send

        def record(commands):
            if isinstance(commands[0], Read):
                reads.append((loader.epoch_state.step, commands))
            send(commands)

        loader._inner._send = record
        try:
            batches = []
            for batch in loader:
                batches.append((batch, loader.state_dict()))
                if prefetch == 4 and len(batches) in (10, 11):
                    # Model a consumer that gives the workers time to finish.
                    _wait_for_refill(loader)
        finally:
            loader.close()
        return batches, reads

    reference, late = run(2)
    actual, early = run(4)
    assert actual == reference
    assert [cmd for _, cmd in early] == [cmd for _, cmd in late]
    # Two workers can cover two successive refills with earlier deliveries.
    assert [step for step, cmd in early if 10 <= step <= 12 and not cmd[0].first] == [10, 11]
    assert [step for step, cmd in late if 10 <= step <= 12 and not cmd[0].first] == [12, 12]
    for i in (11, 12):
        resumed = fresh(4)
        resumed.load_state_dict(actual[i - 1][1])
        assert list(resumed) == [batch for batch, _ in reference[i:]]
        resumed.close()


def test_slow_tokenizer_does_not_hold_up_decoded_batches(tmp_path):
    cfg = _refill_config(tmp_path, n=1500, workers=4, marked_row=850)
    cfg.update(
        shuffle=False, batch_tokens=300, packing_buffer_size=64, packed_batch_balance_window=8, prefetch_factor=4
    )
    tokenizer = _SlowTokenizer()
    loader = get_lhotse_dataloader_from_config(cfg, 0, 1, _Ids(), tokenizer)
    stream = iter(loader)
    try:
        # Four initial packs, then six rounds of four packs. Workers are
        # already tokenizing the next group, which fits in a single read.
        for _ in range(28):
            next(stream)
        assert tokenizer.waiting.wait(5)
        for _ in range(4):
            next(stream)
        assert not tokenizer.timed_out.is_set()
        tokenizer.release.set()
        next(stream)
    finally:
        tokenizer.release.set()
        loader.close()


def test_pending_worker_defers_refill_across_ranks(tmp_path):
    cfg = _refill_config(tmp_path, n=500, workers=2, marked_row=212)
    cfg.update(
        shuffle=False, batch_tokens=300, packing_buffer_size=6, packed_batch_balance_window=6, prefetch_factor=4
    )
    _run_dp(tmp_path, 2, _dp_pending_worker, cfg)


@pytest.mark.parametrize("factors", [(4, 4), (4, 2)])
def test_refill_failure_reaches_all_ranks_at_the_same_delivery(tmp_path, factors):
    cfg = _refill_config(tmp_path, n=330, workers=2, marked_row=246)
    cfg.update(shuffle=False, batch_tokens=300, packing_buffer_size=6, packed_batch_balance_window=6)
    _run_dp(tmp_path, 2, _dp_refill_failure, cfg, factors)


def test_invalid_topology_is_reported_before_dispatch(tmp_path):
    cfg = _config(tmp_path)
    _run_dp(tmp_path, 2, _dp_disagreement, cfg)


@pytest.mark.parametrize("workers", [0, 2])
def test_prefetched_payloads_are_excluded_from_checkpoint(tmp_path, workers):
    cfg = _config(tmp_path, n=133, workers=workers)
    cfg.update(batch_tokens=60, prefetch_factor=4)
    loader = _loader(cfg)
    next(iter(loader))
    assert any(loader.epoch_state.pools) or loader.epoch_state.pending
    state = loader.state_dict()
    # Save only references and lengths, including for work already prefetched.
    data = pickle.dumps(state)
    assert b"reply" not in data and b"NeMoMultimodalConversation" not in data
    expected = list(loader)
    cfg["prefetch_factor"] = 1
    restored = _loader(cfg)
    restored.load_state_dict(pickle.loads(data))
    assert list(restored) == expected


def test_empty_tail_never_recycles_a_previous_pack(tmp_path):
    class DroppedAudio:
        def __getitem__(self, cuts):
            return None

    cfg = _config(tmp_path, n=2)
    cfg.update(packing_buffer_size=1, fault_tolerant_audio_loading=True)
    loader = get_lhotse_dataloader_from_config(cfg, 0, 1, DroppedAudio(), _CharTokenizer())
    assert list(loader) == [None, None]
    assert loader.epoch_state.padding == 0
    assert loader.epoch_state.progress.examples == 2


@pytest.mark.parametrize("stateful", [True, False])
def test_native_iterable_in_the_requested_worker_pool(tmp_path, stateful):
    cfg = _config(tmp_path, n=73, workers=3)
    cfg.update(use_stateful_dataloader=stateful, batch_tokens=90)
    del cfg["force_iterable_dataset"]
    loader = get_lhotse_dataloader_from_config(cfg, 0, 1, _WorkerIds(), _WorkerOnlyTokenizer())
    assert isinstance(loader.dataset, IterableDataset)
    assert loader.num_workers == 3
    first = list(loader)
    assert len({pid for pid, _, _ in first}) == 3
    assert all(pid != os.getpid() and worker == i % 3 for i, (pid, worker, _) in enumerate(first))
    assert sorted(int(i) for _, _, ids in first for i in ids) == list(range(73))
    assert {pid for pid, _, _ in first} == {pid for pid, _, _ in loader}


def test_no_silent_map_fallback(tmp_path):
    cfg = _config(tmp_path)
    cfg.update(force_iterable_dataset=False, force_map_dataset=True)
    with pytest.raises(ValueError, match="iterable"):
        _loader(cfg)


@pytest.mark.parametrize("n,workers,prefetch", [(13, 4, 4), (67, 3, 1), (73, 0, None)])
def test_chained_serialized_resumes_including_both_sides_of_stop(tmp_path, n, workers, prefetch):
    cfg = _config(tmp_path, n=n, workers=workers)
    cfg.update(prefetch_factor=prefetch, batch_tokens=90, packing_buffer_size=7)

    def fresh():
        return get_lhotse_dataloader_from_config(cfg, 0, 1, _RandomIds(), _CharTokenizer())

    def restore(old):
        packet = io.BytesIO()
        torch.save(old.state_dict(), packet)
        packet.seek(0)
        old.close()
        new = fresh()
        new.load_state_dict(torch.load(packet, weights_only=True))
        return new

    loader = fresh()
    try:
        expected = [list(loader) for _ in range(3)]
    finally:
        loader.close()
    loader = restore(fresh())
    try:
        for epoch, batches in enumerate(expected):
            # Cover every resume position (first batch, mid-epoch, pre-stop, and post-stop across
            # epoch boundaries) while avoiding redundant multi-worker pool restarts on every epoch.
            if workers == 0:
                resume_steps = (0, len(batches) // 2, len(batches) - 1)
                resume_after_stop = True
            elif epoch == 0:
                resume_steps = (0, len(batches) - 1)
                resume_after_stop = True
            elif epoch == 1:
                resume_steps = (len(batches) // 2,)
                resume_after_stop = True
            else:
                resume_steps = ()
                resume_after_stop = False
            it = iter(loader)
            for i, batch in enumerate(batches):
                assert next(it) == batch
                assert (loader.epoch_state.progress.epoch, loader.epoch_state.progress.steps) == (epoch, i + 1)
                if i in resume_steps:
                    loader = restore(loader)
                    it = iter(loader)
            assert next(it, None) is None
            if resume_after_stop:
                loader = restore(loader)
            assert loader.epoch_state.ended
    finally:
        loader.close()


@pytest.mark.parametrize("workers", [0, 3])
def test_restore_partial_filters_and_zero_step_epochs(tmp_path, workers):
    cfg = _config(tmp_path, n=55, workers=workers)
    cfg.update(batch_tokens=60, max_tokens=36)
    reference = _loader(cfg)
    it = iter(reference)
    first = next(it)
    state = reference.state_dict()
    expected = list(it)
    count = len(first) + sum(map(len, expected))
    assert 0 < count < 55
    resumed = _loader(cfg)
    resumed.load_state_dict(state)
    assert list(resumed) == expected
    assert reference.epoch_state.rejected == resumed.epoch_state.rejected
    assert sum(resumed.epoch_state.rejected.values()) == 55 - count
    # Exercise repeated all-rejected epochs, including a restored boundary.
    cfg["max_tokens"] = 1
    loader = _loader(cfg)
    for epoch in range(3):
        assert list(loader) == []
        assert loader.epoch_state.progress.epoch == epoch
        assert sum(loader.epoch_state.rejected.values()) == 55
        state = loader.state_dict()
        loader = _loader(cfg)
        loader.load_state_dict(state)


def test_many_partial_intervals_have_no_missing_ids(tmp_path):
    cfg = _config(tmp_path, n=31, workers=3)
    cfg["input_cfg"][0]["repetitions"] = "2/7"
    loader = _loader(cfg)
    actual = []
    for i in range(14):
        actual.extend(chain.from_iterable(loader))
        assert len(actual) == ((i + 1) * 31) // 7
        if i in (1, 2, 5, 7, 10):
            state = loader.state_dict()
            loader = _loader(cfg)
            loader.load_state_dict(state)
    assert Counter(actual) == Counter({str(i): 2 for i in range(31)})


@pytest.mark.parametrize("stateful", [True, False])
def test_partial_iterators_cannot_drop_or_replay_prefetch(tmp_path, stateful):
    cfg = _config(tmp_path, n=87, workers=3)
    cfg.update(batch_tokens=60, use_stateful_dataloader=stateful)
    expected = list(_loader(cfg))
    loader = _loader(cfg)
    stale = iter(loader)
    assert next(stale) == expected[0]
    for i in range(1, 8):
        assert next(iter(loader)) == expected[i]
    checkpoint = loader.state_dict()
    assert next(stale) == expected[8]
    loader.load_state_dict(checkpoint)
    assert next(stale, None) is None
    assert list(loader) == expected[8:]


def test_dp_adversarial_worker_lengths(tmp_path):
    n = 1237
    path = tmp_path / "data.jsonl"
    with path.open("w") as f:
        for i in range(n):
            # Long contiguous runs, then rank-sized alternating ranges. A
            # static partition would give some workers many more batches.
            length = 1 if i < 400 or (i >= 800 and i // 16 % 3) else 175
            turns = [
                {"from": "User", "type": "text", "value": "x" * length},
                {"from": "Assistant", "type": "text", "value": "y"},
            ]
            print(json.dumps({"id": str(i), "conversations": turns}), file=f)
    create_jsonl_index(path)
    cfg = _config(tmp_path, n=n, workers=3)
    cfg.update(shuffle=False, packing_buffer_size=16, batch_tokens=210)
    _run_dp(tmp_path, 3, _dp_check, cfg, n)


def test_dp_delivers_worker_failures_to_all_ranks(tmp_path):
    cfg = _config(tmp_path, workers=2)
    _run_dp(tmp_path, 2, _dp_failure, cfg)


def test_only_outlying_packs_are_reassigned():
    before = [0, 3, 4, 10, 6, 5]
    packs = [range(n) for n in (1, 5, 4, 10, 2, 3)]
    order = assign_packs(packs, before, ranks=3)
    assert order == [packs[i] for i in [3, 1, 2, 0, 4, 5]]
    assert before == [10, 8, 8, 11, 8, 8]


def test_packed_row_references_survive_pinning():
    # PyTorch turns plain tuples into lists during recursive pinning.
    # The references used as cache keys must stay hashable, also at EOF.
    rows = [(23, 2**40, 24, 24, 7), (0, 0, 10, 10, 4)]
    packed = PackRefs.encode(rows)
    assert len(packed) == 2
    assert set(pin_memory([packed])[0]) == {(23, 2**40), (0, 0)}


def test_restore_unstarted_in_process_collator(tmp_path):
    loader = get_lhotse_dataloader_from_config(_config(tmp_path), 0, 1, _RandomIds(), _CharTokenizer())
    start = loader.state_dict()
    expected = list(loader)
    loader.load_state_dict(start)
    assert list(loader) == expected


def test_reject_finite_subconfig(tmp_path):
    child = _config(tmp_path)
    child["input_cfg"][0]["repetitions"] = 0
    cfg = dict(multi_config=True, seed=9, shard_seed=42, shuffle=False, force_finite=True, indexed=True, a=child)
    with pytest.raises(ValueError, match="multi_config"):
        _loader(cfg)


@pytest.mark.parametrize("option", ["sampling_mode", "repetitions", "blend_windows_per_epoch"])
def test_multi_config_rejects_finite_options(tmp_path, option):
    cfg = dict(multi_config=True, seed=9, shard_seed=42, shuffle=False, a=_config(tmp_path))
    cfg[option] = "finite_epochs" if option == "sampling_mode" else 1
    with pytest.raises(ValueError, match="multi_config"):
        _loader(cfg)


def test_reject_finite_sampler_only(tmp_path):
    cfg = make_structured_with_schema_warnings(_config(tmp_path))
    with pytest.raises(ValueError, match="finite_epochs"):
        get_lhotse_sampler_from_config(cfg, 0, 1, _CharTokenizer())


def test_indexed_default_for_stateful_loader(tmp_path):
    cfg = _config(tmp_path)
    del cfg["indexed"]
    assert len(list(chain.from_iterable(_loader(cfg)))) == 97


def test_moving_index_root_preserves_resume(tmp_path):
    cfg = _config(tmp_path)
    loader = _loader(cfg)
    next(iter(loader))
    state = loader.state_dict()
    cfg["index_pack_root"] = str(tmp_path / "relocated")
    restored = _loader(cfg)
    restored.load_state_dict(state)
    assert list(restored) == list(loader)


def test_indexed_skip_does_not_mask_unrelated_failures(tmp_path, monkeypatch):
    path = tmp_path / "text.jsonl"
    path.write_text('{"no_text": true}\n')
    create_jsonl_index(path)
    cfg = _config(tmp_path)
    cfg["input_cfg"] = [{"type": "txt_jsonl", "paths": [str(path)], "language": "en"}]
    loader = _loader(cfg)
    assert list(loader) == []
    assert loader.epoch_state.rejected == {(0, "skipped"): 1}

    def fail_read(*args):
        raise IndexError("invalid row offset")

    monkeypatch.setattr(type(loader.dataset.root), "__getitem__", fail_read)
    with pytest.raises(IndexError, match="invalid row offset"):
        list(loader)


def test_resume_detects_changed_source_settings(tmp_path):
    cfg = _config(tmp_path)
    state = _loader(cfg).state_dict()
    cfg["input_cfg"][0]["input_cfg"][0]["text_field"] = "another_column"
    with pytest.raises(ValueError, match="Incompatible finite"):
        _loader(cfg).load_state_dict(state)


def test_per_rank_restore_without_torchdata(tmp_path):
    cfg = _config(tmp_path, n=65, workers=2)
    cfg.update(use_stateful_dataloader=False, shuffle=False)
    _run_dp(tmp_path, 2, _dp_restart, cfg)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("drop_last", True),
        ("use_bucketing", True),
        ("bucket_batch_size", [1, 2]),
        ("bucket_duration_bins", [1.0, 2.0]),
        ("force_finite", False),
        ("indexed", False),
        ("pretokenize", False),
        ("use_multimodal_sampling", False),
        ("use_packed_sequence_sampling", False),
        ("noise_path", "noise.jsonl"),
        ("perturb_speed", True),
        ("concatenate_samples", True),
        ("cut_text_into_windows_tokens", 2),
        ("truncate_duration", 2.0),
        ("max_open_streams", 2),
        ("reweight_temperature", 1.0),
        ("packing_buffer_size", 0),
        ("packed_batch_balance_window", 0),
        ("batch_tokens", 0),
        ("blend_windows_per_epoch", 0),
        ("batch_size", 2),
        ("seed", "trng"),
        ("shard_seed", "randomized"),
        ("sampling_mode", "unsupported"),
        ("repetitions", 2),
        ("weight", 0.3),
    ],
)
def test_incompatible_loader_options(tmp_path, option, value):
    cfg = _config(tmp_path)
    cfg[option] = value
    with pytest.raises(ValueError, match=option):
        _loader(cfg)


def test_example_configuration(tmp_path):
    configs = Path(__file__).resolve().parents[3] / "examples" / "speechlm2" / "conf"
    with initialize_config_dir(version_base=None, config_dir=str(configs)):
        recipe = compose(config_name="salm_finite_epochs")
    OmegaConf.resolve(recipe)
    assert not OmegaConf.missing_keys(recipe)
    assert recipe.model.packed_sequences
    assert recipe.trainer.limit_train_batches == 1.0
    cfg = recipe.data.train_ds
    # Exercise the composed loader with local indexed fixtures and a small tokenizer.
    path = _config(tmp_path, n=5)["input_cfg"][0]["input_cfg"][0]["manifest_filepath"]
    cfg.prompt_format = "llama2"
    cfg.num_workers = 0
    for leaf in [cfg.input_cfg[0], *cfg.input_cfg[1].input_cfg]:
        leaf.manifest_filepath = path
    loader = _loader(cfg)
    assert len(list(chain.from_iterable(loader))) == 5 + 2 + 7
    assert len(list(chain.from_iterable(loader))) == 5 + 3 + 8


@pytest.mark.parametrize("mode,default", [("weighted", 1), ("finite_epochs", 4)])
def test_balance_window_defaults(tmp_path, mode, default):
    cfg = _config(tmp_path)
    cfg.pop("packed_batch_balance_window")
    cfg["sampling_mode"] = mode
    assert make_structured_with_schema_warnings(cfg).packed_batch_balance_window == default
    cfg["packed_batch_balance_window"] = 2
    assert make_structured_with_schema_warnings(cfg).packed_batch_balance_window == 2


def test_weighted_loader_rejects_finite_options(tmp_path):
    cfg = _config(tmp_path)
    cfg.update(sampling_mode="weighted", blend_windows_per_epoch=10)
    with pytest.raises(ValueError, match="blend_windows_per_epoch"):
        _loader(cfg)


def test_require_opt_in_for_repetitions(tmp_path):
    cfg = _config(tmp_path)
    del cfg["sampling_mode"]
    with pytest.raises(ValueError, match="repetitions"):
        _loader(cfg)


def test_reject_all_disabled(tmp_path):
    cfg = _config(tmp_path)
    cfg["input_cfg"][0]["repetitions"] = 0
    with pytest.raises(ValueError, match="positive repetition"):
        _loader(cfg)


class _CharTokenizer:
    bos = bos_id = 1
    eos = eos_id = 2
    pad_id = 0

    def text_to_ids(self, text):
        return list(map(ord, text))


class _Ids:
    def __getitem__(self, cuts):
        return [c.id for c in cuts]


class _RandomIds(StatefulRandomMixin):
    def __getitem__(self, cuts):
        return tuple(c.id for c in cuts), self.rng.random()


def _config(directory, n=97, workers=0):
    path = directory / "data.jsonl"
    if not path.exists():
        with path.open("w") as f:
            for i in range(n):
                turns = [
                    {"from": "User", "type": "text", "value": "x" * (1 + i % 11)},
                    {"from": "Assistant", "type": "text", "value": "reply" * (1 + i % 3)},
                ]
                print(json.dumps({"id": str(i), "conversations": turns}), file=f)
        create_jsonl_index(path)
    leaf = {"type": "multimodal_conversation", "manifest_filepath": str(path), "repetitions": "1/2"}
    return {
        "input_cfg": [{"type": "group", "input_cfg": [leaf], "repetitions": 2}],
        "audio_locator_tag": "[audio]",
        "sampling_mode": "finite_epochs",
        "indexed": True,
        "use_stateful_dataloader": True,
        "force_iterable_dataset": True,
        "prompt_format": "llama2",
        "measure_total_length": True,
        "batch_tokens": 145,
        "use_multimodal_sampling": True,
        "use_packed_sequence_sampling": True,
        "packing_buffer_size": 11,
        "num_workers": workers,
        "prefetch_factor": 3,
        "packed_batch_balance_window": 4,
        "seed": 1337,
        "shard_seed": 42,
    }


def _loader(config, rank=0, world=1):
    return get_lhotse_dataloader_from_config(config, rank, world, _Ids(), _CharTokenizer())


def _run_dp(tmp_path, world, check, *args):
    def run(rank):
        dist.init_process_group(
            "gloo",
            init_method=f"file://{tmp_path}/store",
            rank=rank,
            world_size=world,
            timeout=datetime.timedelta(seconds=30),
        )
        try:
            check(rank, world, *args)
        finally:
            dist.destroy_process_group()

    mp.start_processes(run, nprocs=world, start_method="fork")


def _dp_check(rank, world, cfg, n):
    loader = _loader(cfg, rank, world)
    it = iter(loader)
    first = next(it)
    state = loader.state_dict()
    rest = list(it)
    batches = [first, *rest]
    resumed = _loader(cfg, rank, world)
    resumed.load_state_dict(state)
    assert list(resumed) == rest
    assert resumed.epoch_state.progress.examples == n
    assert not any(loader.epoch_state.pools) and not any(resumed.epoch_state.pools)
    gathered = [None] * world
    dist.all_gather_object(gathered, batches)
    assert len(set(map(len, gathered))) == 1
    slots = [0] * (world * max(1, cfg["num_workers"]))
    ids = []
    largest = 0
    for i, step in enumerate(zip(*gathered)):
        assert any(isinstance(pack, list) for pack in step)
        for j, pack in enumerate(step):
            if pack is None:
                assert i == len(batches) - 1
                continue
            ids.extend(pack)
            assert 0 < len(pack) <= cfg["packing_buffer_size"]
            slots[(i * world + j) % len(slots)] += len(pack)
            largest = max(largest, len(pack))
        assert max(slots) - min(slots) <= 2 * largest
        if (i + 1) % max(1, cfg["num_workers"]) == 0 and all(isinstance(p, list) for p in step):
            assert max(slots) - min(slots) <= largest
    assert sorted(map(int, ids)) == list(range(n))
    assert slots == loader.epoch_state.assigned
    assert loader.epoch_state.is_padding == (batches[-1] is None)
    assert resumed.epoch_state.is_padding == loader.epoch_state.is_padding


def _dp_disagreement(rank, world, cfg):
    cfg["shard_seed"] = 42 + rank
    with pytest.raises(ValueError, match="Different finite epoch configurations"):
        _loader(cfg, rank, world)


class _WorkerOnlyTokenizer(_CharTokenizer):
    def text_to_ids(self, text):
        assert get_worker_info() is not None, "Tokenization ran in the trainer"
        return super().text_to_ids(text)


class _WorkerIds:
    def __getitem__(self, cuts):
        return os.getpid(), get_worker_info().id, tuple(c.id for c in cuts)


class _RaiseOnRankZero:
    def __init__(self, rank):
        self.rank = rank

    def __getitem__(self, cuts):
        if self.rank == 0:
            raise IndexError("deliberate worker lookup failure")
        return [c.id for c in cuts]


def _refill_config(tmp_path, n, workers, marked_row):
    path = tmp_path / "data.jsonl"
    with path.open("w") as stream:
        for i in range(n):
            turns = [
                {"from": "User", "type": "text", "value": "marked row" if i == marked_row else "x"},
                {"from": "Assistant", "type": "text", "value": "answer"},
            ]
            print(json.dumps({"id": str(i), "conversations": turns}), file=stream)
    create_jsonl_index(path)
    return _config(tmp_path, workers=workers)


class _SlowTokenizer(_CharTokenizer):
    def __init__(self):
        self.waiting = mp.Event()
        self.release = mp.Event()
        self.timed_out = mp.Event()

    def text_to_ids(self, text):
        if "marked row" in text:
            self.waiting.set()
            if not self.release.wait(5):
                self.timed_out.set()
        return super().text_to_ids(text)


def _wait_for_refill(loader):
    deadline = time.monotonic() + 5
    while max(loader.dataset.read_status[:]) == WorkerStatus.PENDING:
        assert time.monotonic() < deadline
        time.sleep(0.001)
    assert max(loader.dataset.read_status[:]) == WorkerStatus.REFILL


def _dp_pending_worker(rank, world, cfg):
    tokenizer = _SlowTokenizer()
    loader = get_lhotse_dataloader_from_config(cfg, rank, world, _Ids(), tokenizer)
    stream = iter(loader)
    try:
        for _ in range(10):
            next(stream)
        if rank == 1:
            assert tokenizer.waiting.wait(5)
        else:
            _wait_for_refill(loader)

        # The existing delivery vote is enough to keep both ranks on the same schedule.
        with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as votes:
            next(stream)
            next(stream)
            assert votes.call_count == 2
        assert not tokenizer.timed_out.is_set()
        state = loader.state_dict()
        tokenizer.release.set()
        rest = list(stream)
        loader.load_state_dict(state)
        assert list(loader) == rest
    finally:
        tokenizer.release.set()
        loader.close()


class _FailingTokenizer(_CharTokenizer):
    def text_to_ids(self, text):
        if "marked row" in text:
            raise ValueError("Cannot tokenize this row")
        return super().text_to_ids(text)


def _dp_refill_failure(rank, world, cfg, factors):
    loader = get_lhotse_dataloader_from_config(
        dict(cfg, prefetch_factor=factors[rank]), rank, world, _Ids(), _FailingTokenizer()
    )
    # The failing row belongs to the next group. The penultimate round
    # must still arrive on both ranks, even when only one worker fails.
    stream = iter(loader)
    for _ in range(12):
        assert len(next(stream)) == 6
    state = loader.state_dict()
    with pytest.raises(RuntimeError, match="failed reading global range"):
        next(stream)
    assert loader.state_dict() == state


def _dp_failure(rank, world, cfg):
    loader = get_lhotse_dataloader_from_config(cfg, rank, world, _RaiseOnRankZero(rank), _CharTokenizer())
    with pytest.raises(RuntimeError, match="failed during delivery"):
        next(iter(loader))
    assert loader.epoch_state.step == 0
    statuses = [None] * world
    dist.all_gather_object(statuses, loader.epoch_state.step)
    assert statuses == [0] * world


def _dp_restart(rank, world, cfg):
    loader = BroadcastingDataLoader(source=_loader(cfg, rank, world), device_mesh=None)
    stream = iter(loader)
    next(stream)
    checkpoint = [loader.state_dict()]
    dist.broadcast_object_list(checkpoint, src=0)
    expected = list(stream)
    other = BroadcastingDataLoader(source=_loader(cfg, rank, world), device_mesh=None)
    other.load_state_dict(checkpoint[0])
    assert list(other) == expected
    for _ in range(3):
        baseline = list(loader)
        assert list(other) == baseline
        counts = [None] * world
        dist.all_gather_object(counts, len(baseline))
        assert len(set(counts)) == 1
