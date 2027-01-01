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

"""Coordinate finite epochs across worker-local iterable samplers and DP ranks."""

from __future__ import annotations

import hashlib
import time
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import accumulate, chain, islice

import torch
import torch.distributed as dist
from lhotse.dataset import make_worker_init_fn

from nemo.collections.common.data.lhotse.finite_epoch import assign_packs, source_identity
from nemo.collections.common.data.lhotse.finite_worker import (
    Batch,
    Deliver,
    FiniteIterableDataset,
    Merge,
    Proposal,
    Read,
    Start,
    WorkerStatus,
)
from nemo.utils import logging


class FiniteDataLoader(torch.utils.data.DataLoader):
    """Pack finite indexed blends with equal step counts across data-parallel ranks.

    A second iterator continues the current epoch. After exhaustion, a new
    iterator starts the next epoch. Checkpoints track only delivered batches.
    """

    def __init__(self, config, cuts, constraint, dataset, rank, world, group):
        if world > 1 and (
            not dist.is_initialized() or dist.get_world_size(group) != world or dist.get_rank(group) != rank
        ):
            raise ValueError("finite_epochs needs the matching data-parallel source group")
        started = time.monotonic()
        workers = FiniteIterableDataset(cuts, constraint, config, dataset)
        self.epoch_state = _EpochState(workers, rank, world, group)
        self.planning_seconds = time.monotonic() - started
        super().__init__(
            dataset=workers,
            batch_size=None,
            num_workers=config.num_workers,
            worker_init_fn=make_worker_init_fn(rank=rank, world_size=world, seed=config.seed),
            pin_memory=config.pin_memory,
            prefetch_factor=config.prefetch_factor if config.num_workers else None,
            collate_fn=_identity,
            generator=torch.Generator().manual_seed(config.seed),
        )
        logging.info(
            "Finite iterable loader: dataset=%s rank=%d/%d workers=%d sources=%d visits=%d plan=%.3fs",
            type(workers).__name__,
            rank,
            world,
            self.num_workers,
            len(workers.sources),
            self.epoch_state.plan.total,
            self.planning_seconds,
        )
        self._reader = None
        self._generation = 0
        self._prefetched = None
        self._buffer = deque()

    def __iter__(self):
        # An interrupted Python iterator may still be held by the caller
        # across load_state_dict. It must never consume the restored stream.
        return self._iterate(self._generation)

    def state_dict(self):
        return self.epoch_state.state_dict()

    def load_state_dict(self, state):
        self.close()
        self.epoch_state.load_state_dict(state)

    def close(self):
        self._generation += 1
        self._prefetched = None
        self._buffer.clear()
        self.dataset.close()
        self._reader = None

    def __del__(self):
        if getattr(self, "_reader", None) is not None:
            self.close()

    def _iterate(self, generation):
        s = self.epoch_state
        try:
            while generation == self._generation:
                # Only new or restored groups need dispatch. A fresh Python
                # iterator mid-group continues reading the outstanding batches.
                dispatch = self._reader is None or s.ended
                if dispatch:
                    self._start_epoch()
                while not s.pending and not s.drained:
                    self._prepare()
                    dispatch = True
                if not s.pending:
                    s.finish()
                    self._generation += 1
                    return
                if not dispatch and self._prefetched is not None and len(s.pending) == s.workers:
                    if self._prefetched.failure is not None:
                        raise self._prefetched.failure
                    self._buffer_pending(len(s.pending))
                    self._prepare()
                    dispatch = True
                yield self._deliver(dispatch)
        except Exception:
            self.close()
            raise

    def _start_epoch(self):
        s = self.epoch_state
        s.start_epoch()
        if not s.pending and s.drained:
            return  # Restored immediately after the last yield.
        with self._worker_phase("worker startup"):
            if self._reader is None:
                self.dataset.open(overlap_refills=s.overlap_refills)
                self._reader = super().__iter__()
            self._send([Start(s.plan.epoch, pool, rng) for pool, rng in zip(s.pools, s.dataset_states)])

    def _initial_read(self):
        # Predict the first range from prior deliveries plus this group's
        # pending packs. Recomputing after a restart yields identical ranges
        # regardless of how far PyTorch had prefetched.
        s = self.epoch_state
        steps = s.step + len(s.pending)
        issued = sum(s.assigned) + sum(sum(sizes) for _, sizes in s.pending)
        group_size = self.dataset.config.packed_batch_balance_window if steps else 1
        per_pack = issued // max(1, steps * s.world)
        pool_size = self.dataset.pool_size
        # Leave slack for filtering and pack-size variance without reading beyond three pools.
        target = pool_size + min(2 * pool_size, (group_size - 1) * per_pack * 3 // 2)
        requests, stop = s.requests(
            s.position, [max(0, target - n) for n in s.sizes], [group_size] * s.slots, first=True
        )
        return requests, _PackGroup(s, group_size, stop)

    def _buffer_pending(self, count):
        # The reader returns all decoded batches before the next sampling proposals.
        remaining = count - len(self._buffer)
        if remaining:
            with self._worker_phase("prefetch"):
                self._buffer.extend(next(self._reader) for _ in range(remaining))

    def _advance_refill(self, group):
        # Give each additional read a training step to finish. Publish the group
        # only at the usual final round so checkpoints describe the same cursor.
        try:
            # The current batch has already left the reader.
            self._buffer_pending(len(self.epoch_state.pending) - 1)
            requests = self._read_round(group, None)
            if requests is not None:
                with self._worker_phase("refill"):
                    self._send(requests)
        except Exception as exc:
            # Defer only failures shared across ranks. Collective failures must
            # escape immediately, before the next training step starts.
            if self.epoch_state.world > 1 and not isinstance(exc, _WorkerFailure):
                raise
            group.failure = exc

    def _read_round(self, group, requests):
        s = self.epoch_state
        results = self._propose(group, requests)
        needs = []
        for i, (packs, rejected, tail, need, size) in enumerate(results):
            group.proposals[i].extend(packs)
            group.rejected.update(rejected)
            group.tails.extend(tail)
            group.sizes[i] = size
            needs.append(need)
        group.ready = not any(needs)
        if group.ready:
            return None
        remaining = [group.count - len(p) for p in group.proposals]
        requests, group.position = s.requests(group.position, needs, remaining, first=False)
        return requests

    def _prepare(self):
        s = self.epoch_state
        if self._prefetched is None:
            requests, group = self._initial_read()
        else:
            group = self._prefetched
            self._prefetched = None
            requests = None
        while not group.ready:
            requests = self._read_round(group, requests)
        s.position, s.pools, s.sizes = group.position, group.pools, group.sizes
        s.rejected.update(group.rejected)
        s.tails.extend(group.tails)
        for packs in group.proposals:
            packs.sort(key=lambda pair: pair[0])
        ready = [packs[j][1] for j in range(group.count) for packs in group.proposals if j < len(packs)]
        if s.drained and s.tails:
            # Each rank's first worker repacks the same measured residuals.
            with self._worker_phase("final packing"):
                self._send([Merge(s.tails if i == 0 else []) for i in range(s.workers)])
                for _ in range(s.workers):
                    ready.extend(next(self._reader))
            s.tails = []
        s.assign(ready)

    def _propose(self, group, requests):
        s = self.epoch_state
        local = []
        failure = None
        try:
            if requests is not None:
                self._send(requests)
            for worker in range(s.workers):
                reply = next(self._reader)
                if not isinstance(reply, Proposal) or reply.worker != worker:
                    raise RuntimeError("Out-of-order worker proposal")
                group.pools[worker] = reply.pool
                local.append((reply.packs, reply.rejected, reply.tail, reply.needed, len(reply.pool)))
        except Exception as exc:
            if s.world == 1:
                raise
            failure = exc
        replies = s.gather(local if failure is None else None)
        if None in replies:
            raise _WorkerFailure(f"Finite worker failed reading global range ending at {group.position}") from failure
        # Flatten worker-major, rank-minor, matching PyTorch's round robin.
        return [replies[r][w] for w in range(s.workers) for r in range(s.world)]

    def _deliver(self, dispatch):
        s = self.epoch_state
        poll = None
        if not dispatch and s.overlap_refills and s.workers < len(s.pending) <= 2 * s.workers:
            poll = self._prefetched
        with self._worker_phase("delivery", poll):
            if dispatch:
                # Realign the worker cursor without collating skipped slots.
                begin = s.step % s.workers
                unsent = islice(s.pending, len(self._buffer), None)
                refs = [()] * begin + [pack for pack, _ in unsent]
                refs.extend([()] * (-len(refs) % s.workers))
                self._send([Deliver(refs[i :: s.workers]) for i in range(s.workers)])
                # Queue only one future read per worker. Its proposals and
                # position are speculative until _prepare consumes them.
                if self.num_workers and not s.drained:
                    requests, self._prefetched = self._initial_read()
                    self._send(requests)
                for _ in range(begin):
                    next(self._reader)
            if not self._buffer and self._prefetched is not None and self._prefetched.failure is not None:
                raise self._prefetched.failure
            batch = self._buffer.popleft() if self._buffer else next(self._reader)
            if not isinstance(batch, Batch) or batch.worker != s.step % s.workers:
                raise RuntimeError("Unexpected finite iterable worker order")
            if len(s.pending) == 1:
                for _ in range(-(s.step + 1) % s.workers):
                    next(self._reader)
        if poll is not None and poll.can_refill and poll.failure is None:
            self._advance_refill(poll)
        s.commit(batch)
        return batch.data

    def _send(self, commands):
        if self.dataset.read_status is not None and isinstance(commands[0], Read):
            self.dataset.read_status[:] = [WorkerStatus.PENDING] * len(commands)
        for inbox, command in zip(self.dataset.inboxes, commands, strict=True):
            inbox.put(command)

    @contextmanager
    def _worker_phase(self, phase, poll=None):
        s = self.epoch_state
        failure = None
        try:
            yield
        except Exception as exc:
            if s.world == 1:
                raise
            failure = exc
        # Share readiness in the existing failure vote. A pending worker on
        # any rank takes precedence over a refill elsewhere.
        status = WorkerStatus.READY if poll is None else max(self.dataset.read_status[:])
        if s.world > 1:
            device = "cuda" if dist.get_backend(s.group) == "nccl" else "cpu"
            vote = torch.tensor(
                WorkerStatus.FAILED if failure is not None else status, device=device, dtype=torch.int32
            )
            dist.all_reduce(vote, op=dist.ReduceOp.MAX, group=s.group)
            status = vote.item()
            if status == WorkerStatus.FAILED:
                raise _WorkerFailure(
                    f"Finite worker failed during {phase} at epoch {s.plan.epoch}, step {s.step}"
                ) from failure
        if poll is not None:
            poll.can_refill = status == WorkerStatus.REFILL


@dataclass(frozen=True)
class EpochProgress:
    epoch: int
    steps: int
    examples: int
    total_visits: int


def validate_finite_config(config):
    """Require an indexed graph with one deterministic output per eligible visit."""
    for name in (
        "indexed",
        "force_finite",
        "force_iterable_dataset",
        "use_multimodal_sampling",
        "use_packed_sequence_sampling",
        "pretokenize",
    ):
        if not config[name]:
            raise ValueError(f"finite_epochs requires {name}=true")
    if not isinstance(config.seed, int) or not isinstance(config.shard_seed, int):
        raise ValueError("finite_epochs requires integer seed and shard_seed")
    for name in ("batch_tokens", "packing_buffer_size", "blend_windows_per_epoch", "packed_batch_balance_window"):
        if config[name] is None or config[name] <= 0:
            raise ValueError(f"finite_epochs requires a positive {name}")
    for name in (
        "multi_config",
        "force_map_dataset",
        "drop_last",
        "use_bucketing",
        "perturb_speed",
        "concatenate_samples",
        "lowpass_enabled",
        "clipping_enabled",
        "rir_enabled",
        "compression_enabled",
    ):
        if config[name]:
            raise ValueError(f"finite_epochs does not support {name}")
    for name in (
        "bucket_batch_size",
        "bucket_duration_bins",
        "batch_duration",
        "noise_path",
        "slice_length",
        "reweight_temperature",
        "max_open_streams",
        "sampler_weights",
        "cut_text_into_windows_tokens",
        "cut_into_windows_duration",
        "truncate_duration",
    ):
        if config[name] is not None:
            raise ValueError(f"finite_epochs does not support {name}")
    if config.pad_min_duration is not None and config.pad_direction == "random":
        raise ValueError("finite_epochs requires deterministic pad_direction")


class _WorkerFailure(RuntimeError):
    """A worker error reported to every data-parallel source rank."""


class _PackGroup:
    """Proposals in flight. No row references or worker state enter the live cursor until assignment."""

    def __init__(self, state, count, position):
        self.count = count
        self.position = position
        self.pools = [()] * state.workers
        self.sizes = [0] * state.slots
        self.proposals = [[] for _ in range(state.slots)]
        self.rejected = Counter()
        self.tails = []
        self.ready = False
        self.can_refill = False
        self.failure = None


class _EpochState:
    """Small, replicated DP ledger. All graph reads and packing happen inside the workers."""

    def __init__(self, dataset, rank, world, group):
        self.dataset = dataset
        self.rank, self.world, self.group = rank, world, group
        config = dataset.config
        self.workers = max(1, config.num_workers)
        self.slots = self.workers * world
        signature = (dataset.sources, source_identity(config), world)
        self.signature = hashlib.sha256(repr(signature).encode()).hexdigest()
        # Two decoded rounds and one proposal must fit in each worker's prefetch queue.
        # The prefetch factor can differ by rank, but the collective order must agree.
        signatures, overlap = zip(*self.gather((self.signature, (config.prefetch_factor or 0) >= 3)))
        self.overlap_refills = all(overlap)
        if len(set(signatures)) != 1:
            raise ValueError("Different finite epoch configurations or source inventories on DP ranks")
        self.dataset_states = [None] * self.workers
        if not config.num_workers and dataset.stateful:
            # The in-process collator may have advanced before restoring an unstarted checkpoint.
            self.dataset_states[0] = dataset.dataset.state_dict()
        self.reset(0)

    @property
    def progress(self):
        return EpochProgress(self.plan.epoch, self.step, sum(self.assigned), self.plan.total)

    @property
    def is_padding(self):
        """Whether this rank had no assigned pack on the most recent step."""
        return self.rank >= self.world - self.padding

    @property
    def drained(self):
        return self.position == self.plan.total and not any(self.sizes)

    def gather(self, value):
        if self.world == 1:
            return [value]
        replies = [None] * self.world
        dist.all_gather_object(replies, value, group=self.group)
        return replies

    def reset(self, epoch):
        self.plan = self.dataset.plan(epoch)
        self.assigned = [0] * self.slots
        self.pools = [()] * self.workers
        self.sizes = [0] * self.slots
        self.carry = []
        self.tails = []
        self.pending = deque()
        self.rejected = Counter()
        self.position = self.step = self.padding = 0
        self.ended = False

    def start_epoch(self):
        if self.ended:
            self.reset(self.plan.epoch + 1)
        if not self.plan.total:
            nxt = min(
                ((s.start(self.plan.epoch) + 1) * s.repeat.denominator - 1) // (s.size * s.repeat.numerator)
                for s in self.plan.sources
                if s.repeat
            )
            logging.info("Skipping zero-quota epochs [%d, %d)", self.plan.epoch, nxt)
            self.reset(nxt)

    def state_dict(self):
        # Pools describe the end of the group. Pending packs bridge back to the last delivery.
        return {
            "version": 1,
            "rank": self.rank,
            "signature": self.signature,
            "epoch": self.plan.epoch,
            "position": self.position,
            "step": self.step,
            "padding": self.padding,
            "assigned": self.assigned.copy(),
            "pools": self.pools.copy(),
            "sizes": self.sizes.copy(),
            "carry": self.carry.copy(),
            "tails": self.tails.copy(),
            "pending": list(self.pending),
            "rejected": dict(self.rejected),
            "ended": self.ended,
            "dataset_states": self.dataset_states.copy(),
        }

    def load_state_dict(self, state):
        if state.get("version") != 1 or state.get("signature") != self.signature or state.get("rank") != self.rank:
            raise ValueError("Incompatible finite epoch checkpoint (blend, configuration or DP topology changed)")
        self.plan = self.dataset.plan(state["epoch"])
        self.position, self.step, self.padding = state["position"], state["step"], state["padding"]
        self.assigned = list(state["assigned"])
        self.pools = list(state["pools"])
        self.sizes = list(state["sizes"])
        self.carry = list(state["carry"])
        self.tails = list(state["tails"])
        self.pending = deque(state["pending"])
        self.rejected = Counter(state["rejected"])
        self.ended = state["ended"]
        self.dataset_states = list(state["dataset_states"])

    def requests(self, position, needs, counts, *, first):
        """Split the next global range proportionally, materializing only local worker requests.

        A short final range uses the same rounded boundary on each side of a split.
        Only consuming the proposals commits the new global position.
        """
        offsets = list(accumulate(needs, initial=0))
        available = self.plan.total - position
        requested = offsets[-1]
        if requested > available:
            offsets = [n * available // requested for n in offsets]
        stop = position + offsets[-1]
        requests = [
            Read(position + offsets[i], position + offsets[i + 1], counts[i], first, stop == self.plan.total)
            for i in range(self.rank, self.slots, self.world)
        ]
        return requests, stop

    def assign(self, packs):
        """Keep the originating worker whenever doing so satisfies the drift bound."""
        self.carry.extend(packs)
        counts = self.assigned.copy()
        if self.pending:
            # One complete worker round may already be decoded but not yet
            # delivered. Balance against its totals without committing it.
            sizes = chain.from_iterable(sizes for _, sizes in self.pending)
            counts = [n + k for n, k in zip(counts, sizes, strict=True)]
        consumed = 0
        for i in range(0, len(self.carry), self.slots):
            group = self.carry[i : i + self.slots]
            if len(group) < self.slots and not self.drained:
                break
            order = assign_packs(group, counts, self.world)
            consumed += len(group)
            for start in range(0, len(order), self.world):
                step = order[start : start + self.world]
                local_pack = step[self.rank]
                refs = tuple(local_pack) if local_pack is not None else None
                self.pending.append((refs, tuple(len(p) if p else 0 for p in step)))
        # Use only primitive types in torch.load(weights_only=True) snapshots.
        self.carry = [tuple(pack) for pack in self.carry[consumed:]]

    def commit(self, batch):
        _, sizes = self.pending.popleft()
        slot = self.step % self.workers
        self.dataset_states[slot] = batch.state
        for rank, size in enumerate(sizes):
            self.assigned[slot * self.world + rank] += size
        self.padding += sizes.count(0)
        self.step += 1

    def finish(self):
        if sum(self.assigned) + sum(self.rejected.values()) != self.plan.total or self.padding >= self.world:
            raise RuntimeError("Finite epoch ended without accounting for every source visit")
        self.ended = True
        logging.info(
            "Finite epoch %d: visits=%d rejected=%d steps=%d padding=%d",
            self.plan.epoch,
            self.position,
            sum(self.rejected.values()),
            self.step,
            self.padding,
        )


def _identity(item):
    return item
