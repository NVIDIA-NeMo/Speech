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


"""Worker-local sampling, packing and collation for finite indexed epochs."""

from __future__ import annotations

import multiprocessing
import queue
import struct
from collections import Counter
from dataclasses import dataclass
from enum import IntEnum
from typing import NamedTuple

import torch
from lhotse import CutSet
from lhotse.lazy import resolve_iterator_source

from nemo.collections.common.data.lhotse.finite_epoch import EpochPlan, sources_from_graph
from nemo.collections.common.data.lhotse.indexed_adapters import SkippedIndexedRow
from nemo.collections.common.data.lhotse.packed_sequence_sampler import measure_packed_example, select_packed_indices
from nemo.collections.common.data.lhotse.stateful_rng import _is_stateful

# Only these integer tuples leave the worker during scheduling. Audio is decoded
# after assignment. The checkpoint never contains cuts, prompts or waveforms.
Ref = tuple[int, int]
Row = tuple[int, int, int, int, int]
Pack = tuple[Ref, ...]
_REFERENCE = struct.Struct("<IQ")


class WorkerStatus(IntEnum):
    """A refill can start only if all workers are ready and at least one needs more rows."""

    READY = 0
    REFILL = 1
    PENDING = 2
    FAILED = 3


class FiniteIterableDataset(torch.utils.data.IterableDataset):
    """Read disjoint ranges and collate assigned packs without entering collectives in workers."""

    def __init__(self, cuts, constraint, config, dataset):
        self.root = resolve_iterator_source(cuts)
        self.sources = sources_from_graph(self.root)
        self.constraint = constraint
        self.pool_size = config.packing_buffer_size
        self.config = config
        self.dataset = dataset
        self.stateful = _is_stateful(dataset)
        self.inboxes = self.closed = self.read_status = None

    def plan(self, epoch):
        cfg = self.config
        return EpochPlan(self.sources, epoch, cfg.shard_seed, cfg.blend_windows_per_epoch, cfg.shuffle)

    def read_eligible(self, slot, row, rejected):
        try:
            return self.root[self.sources[slot].token(row)]
        except SkippedIndexedRow:
            rejected[slot, "skipped"] += 1
        except RuntimeError as exc:
            # Lhotse 2.0.1 reports predicate rejections as RuntimeError on indexed reads.
            if str(exc) != "LazyFilter received a graph restore token that does not satisfy its predicate.":
                raise
            rejected[slot, "filter"] += 1
        return None

    def open(self, *, overlap_refills=False):
        if self.config.num_workers:
            ctx = multiprocessing.get_context()
            self.inboxes = [ctx.Queue() for _ in range(self.config.num_workers)]
            self.closed = ctx.RawValue("b", 0)
            if overlap_refills:
                self.read_status = ctx.Array("b", self.config.num_workers)
        else:
            self.inboxes = [queue.SimpleQueue()]

    def close(self):
        if self.closed is not None:
            self.closed.value = 1
            for inbox in self.inboxes:
                inbox.cancel_join_thread()
                inbox.close()
        self.inboxes = self.closed = self.read_status = None

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker = info.id if info is not None else 0
        inbox = self.inboxes[worker]
        parent = multiprocessing.parent_process() if info is not None else None
        sampler = None
        while self.closed is None or not self.closed.value:
            try:
                command = inbox.get(timeout=0.25)
            except queue.Empty:
                if parent is not None and not parent.is_alive():
                    return
                continue
            if isinstance(command, Start):
                sampler = _WorkerSampler(self, command)
                if command.state is not None:
                    self.dataset.load_state_dict(command.state)
            elif isinstance(command, Read):
                reply = sampler.propose(command, worker, self.closed)
                if self.read_status is not None and reply is not None:
                    self.read_status[worker] = WorkerStatus.REFILL if reply.needed else WorkerStatus.READY
                yield reply
            elif isinstance(command, Merge):
                yield sampler.merge(command.rows)
            elif isinstance(command, Deliver):
                for refs in command.packs:
                    if self.closed is not None and self.closed.value:
                        return
                    # Align the PyTorch cursor when resuming inside a round.
                    # None denotes a no-label DP tail slot.
                    if refs == ():
                        yield Batch(worker, None, None)
                        continue
                    data = sampler.materialize(refs, self.dataset)
                    state = self.dataset.state_dict() if self.stateful else None
                    yield Batch(worker, data, state)
            else:
                raise TypeError(f"Unexpected finite iterable command {type(command)}")


@dataclass
class Start:
    epoch: int
    pool: tuple[Row, ...]
    state: dict | None


@dataclass
class Read:
    start: int
    stop: int
    count: int
    first: bool
    drain: bool


@dataclass
class Proposal:
    worker: int
    packs: list[tuple[int, PackRefs]]
    pool: tuple[Row, ...]
    rejected: Counter
    tail: list[Row]
    needed: int


@dataclass
class Merge:
    rows: list[Row]


@dataclass
class Deliver:
    packs: list[Pack | None]


class Batch(NamedTuple):
    worker: int
    data: object
    state: dict | None


@dataclass(frozen=True)
class PackRefs:
    """Keep remote packs opaque. Only the assigned rank expands row tuples."""

    data: bytes

    @classmethod
    def encode(cls, rows):
        return cls(b"".join(_REFERENCE.pack(row[0], row[1]) for row in rows))

    def __len__(self):
        return len(self.data) // _REFERENCE.size

    def __iter__(self):
        return _REFERENCE.iter_unpack(self.data)


class _WorkerSampler:
    """Keep one worker's tokenized candidates across refills and blending windows."""

    def __init__(self, dataset, start):
        self.dataset = dataset
        self.constraint = dataset.constraint
        self.pool_size = dataset.pool_size
        self.plan = dataset.plan(start.epoch)
        self.pool = list(start.pool)
        self.cache = {}

    def propose(self, request, worker, closed):
        if request.first:
            # Discard any cuts whose pack was delivered by another worker.
            self.cache = {r[:2]: self.cache[r[:2]] for r in self.pool if r[:2] in self.cache}
        rejected = Counter()
        for slot, row in self.plan.references(request.start, request.stop):
            if closed is not None and closed.value:
                return None
            self._measure(slot, row, rejected)
        packs, tail = [], []
        while len(packs) < request.count and self.pool:
            if not request.drain and len(self.pool) < self.pool_size:
                break
            pack = self._pop(self.pool)
            if request.drain and not self.pool and len(pack) < self.pool_size:
                # Pool the final residual across workers before deciding whether
                # there is a partial global step. Never pad a worker's own shard.
                tail = pack
                break
            packs.append((sum(r[2] ** 2 for r in pack), PackRefs.encode(pack)))
        missing = request.count - len(packs)
        needed = 0
        if missing and not request.drain:
            # Always make progress, including when every input in a range
            # was filtered. Bound extra lookahead by one packing buffer.
            estimate = sum(len(p) for _, p in packs) // max(1, len(packs))
            extra = min(self.pool_size, max(32, (missing - 1) * estimate))
            needed = self.pool_size - len(self.pool) + extra
        return Proposal(worker, packs, tuple(self.pool), rejected, tail, needed)

    def merge(self, rows):
        """Repack only the measured residuals. This requires no graph reads."""
        packs = []
        while rows:
            packs.append(PackRefs.encode(self._pop(rows)))
        return packs

    def materialize(self, refs, dataset):
        if refs is None:
            return None
        cuts = CutSet.from_cuts(self._lookup(ref) for ref in refs)
        self.constraint.reset()
        for cut in cuts:
            self.constraint.add(cut)
        if self.constraint.exceeded():
            raise RuntimeError("Materialized finite pack exceeded a cap. Check for nondeterministic transforms.")
        return dataset[cuts]

    def _measure(self, slot, row, rejected):
        cut = self.dataset.read_eligible(slot, row, rejected)
        if cut is None:
            return
        self.cache[slot, row] = cut
        self.pool.append((slot, row, *measure_packed_example(self.constraint, cut)))

    def _pop(self, pool):
        candidates = pool[: self.pool_size]
        chosen = select_packed_indices(self.constraint, [r[2:] for r in candidates])
        selected = set(chosen)
        pool[: len(candidates)] = [r for i, r in enumerate(candidates) if i not in selected]
        return [candidates[i] for i in chosen]

    def _lookup(self, ref):
        cut = self.cache.pop(ref, None)
        if cut is not None:
            return cut
        slot, row = ref
        return self.dataset.root[self.plan.sources[slot].token(row)]
