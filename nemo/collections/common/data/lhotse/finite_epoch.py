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

"""Finite indexed blends. Address disjoint worker ranges in one lazy global order."""

from __future__ import annotations

import hashlib
import json
import random
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate

from lhotse.indexing import LazyShuffledRange
from lhotse.lazy import LazyIteratorChain, LazyIteratorMultiplexer, LazyRepeater, resolve_iterator_source
from omegaconf import OmegaConf


class EpochPlan:
    """Address shuffled blend windows lazily. Source passes continue across epoch boundaries."""

    def __init__(self, sources, epoch, seed, windows=100, shuffle=True):
        if windows < 1 or epoch < 0:
            raise ValueError("Expected positive blend_windows_per_epoch and a nonnegative epoch")
        self.sources = sources
        self.epoch = epoch
        self.seed = seed
        self.shuffle = shuffle
        self.starts = [s.start(epoch) for s in sources]
        self.quotas = [s.start(epoch + 1) - start for s, start in zip(sources, self.starts)]
        self.total = sum(self.quotas)
        self.windows = min(windows, self.total)
        # Shuffling the labels of a singleton blend adds no source entropy.
        self._mix = self.shuffle and sum(q > 0 for q in self.quotas) > 1
        rng = random.Random(_seed(seed, epoch, "phase"))
        self.phase = [rng.randrange(self.windows or 1) for _ in sources]
        self._orders = {}
        self._ends = [0]
        self._window = -1

    def boundaries(self, w):
        return [(w * q + u) // self.windows for q, u in zip(self.quotas, self.phase)]

    def row(self, slot, absolute):
        """Map a visit into the source's current pass, including partial passes across epochs."""
        source = self.sources[slot]
        pass_id, offset = divmod(absolute, source.size)
        if not self.shuffle:
            return offset
        cached = self._orders.get(slot)
        if cached is None or cached[0] != pass_id:
            seed = _seed(self.seed, source.identity, source.path, pass_id)
            cached = self._orders[slot] = (pass_id, LazyShuffledRange(source.size, seed=seed))
        return cached[1][offset]

    def references(self, start, stop):
        while start < stop:
            offset = self._seek(start)
            end = min(stop, self._ends[self._window + 1])
            for i in range(offset, offset + end - start):
                index = self._labels[i] if self._mix else i
                slot = bisect_right(self._prefix, index)
                within_source = index - (self._prefix[slot - 1] if slot else 0)
                yield slot, self.row(slot, self._base[slot] + within_source)
            start = end

    def _seek(self, position):
        if not 0 <= position < self.total:
            raise IndexError(position)
        while self._ends[-1] <= position:
            self._ends.append(sum(self.boundaries(len(self._ends))))
        w = bisect_right(self._ends, position) - 1
        if w != self._window:
            self._window = w
            before = self.boundaries(w)
            self._base = [s + n for s, n in zip(self.starts, before)]
            self._prefix = list(accumulate(b - a for a, b in zip(before, self.boundaries(w + 1))))
            if self._mix:
                self._labels = LazyShuffledRange(self._prefix[-1], seed=_seed(self.seed, self.epoch, w, "mix"))
        return position - self._ends[w]


@dataclass(frozen=True)
class Source:
    """One logical source, including any physical shards below its graph path."""

    path: tuple[int, ...]
    size: int
    repeat: Fraction
    identity: str

    def start(self, epoch: int) -> int:
        return (epoch * self.size * self.repeat.numerator) // self.repeat.denominator

    def token(self, index):
        for branch in reversed(self.path):
            index = (branch, index)
        return index


def repetitions(value) -> Fraction:
    """Parse decimal or rational factors without floating point accumulation."""
    try:
        result = Fraction(str(value))
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"Expected nonnegative finite repetitions, got {value!r}") from None
    if result < 0:
        raise ValueError(f"Expected nonnegative finite repetitions, got {value!r}")
    return result


def source_identity(item, *, for_shuffle: bool = False) -> str:
    """Fingerprint a resolved source independently of YAML nesting and sidecar locations."""
    settings = OmegaConf.to_container(item, resolve=True)
    if for_shuffle:
        # Match full-mode row order without changing existing training seeds.
        settings["metadata_only"] = False
    for key in (
        "input_cfg",
        "repetitions",
        "indexes_root",
        "index_pack_root",
        "index_pack_max_open_files",
        "prefetch_factor",
        "pin_memory",
    ):
        settings.pop(key, None)
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()


def sources_from_graph(root) -> list[Source]:
    """Follow unary transforms and mux branches, counting rows before filtering."""
    result = []

    def visit(node, path, repeat, identity):
        node = resolve_iterator_source(node)
        repeat *= getattr(node, "_epoch_repetitions", 1)
        identity += getattr(node, "_epoch_identity", "")
        if isinstance(node, LazyRepeater):
            raise TypeError(f"finite_epochs cannot use a repeating source at {path}")
        children = list(node.iter_children()) if hasattr(node, "iter_children") else []
        if isinstance(node, LazyIteratorMultiplexer):
            for i, child in enumerate(children):
                visit(child, (*path, i), repeat, identity)
        elif not children or isinstance(node, LazyIteratorChain):
            if not getattr(node, "is_indexed", False) or not getattr(node, "has_constant_time_access", False):
                raise ValueError(f"finite_epochs needs indexed random access at {path} ({type(node).__name__})")
            size = len(node)
            if repeat and size == 0:
                raise ValueError(f"Empty enabled source at {path}")
            result.append(Source(path, size, repeat, identity))
        elif len(children) == 1:
            visit(children[0], path, repeat, identity)
        else:
            raise ValueError(f"Unsupported multi-input transform {type(node).__name__} at {path}")

    visit(root, (), Fraction(1), "")
    if not any(s.repeat for s in result):
        raise ValueError("finite_epochs needs at least one positive repetition factor")
    return result


def assign_packs(packs, assigned, ranks):
    """Assign at most one round of whole packs, preserving worker locality.

    Let B bound the previous slot spread and every current pack size. If
    tentative totals at the extremes differ by more than B, swap their
    packs. Each new total lies within B of *both* old extremes (the change
    in either the previous count or pack size is at most B). Neither slot
    ever needs another move this round. Thus a single outside-in pass
    bounds full rounds and keeps all other workers' tokenized cuts local.
    """
    if len(packs) > len(assigned) or len(assigned) % ranks:
        raise ValueError("Expected at most one worker round and a whole number of DP steps")
    order = list(packs)
    if len(packs) == len(assigned):
        totals = [a + len(p) for a, p in zip(assigned, packs)]
        bound = max(max(assigned) - min(assigned), max(map(len, packs)))
        if max(totals) - min(totals) > bound:
            indices = sorted(range(len(order)), key=totals.__getitem__)
            for lo, hi in zip(indices, reversed(indices)):
                if totals[hi] - totals[lo] <= bound:
                    break
                order[lo], order[hi] = order[hi], order[lo]
                totals[lo] = assigned[lo] + len(order[lo])
                totals[hi] = assigned[hi] + len(order[hi])
        assigned[:] = totals
    else:
        # A partial final round can add at most one pack to any slot.
        # Only its very last DP step needs no-label participants.
        for i, pack in enumerate(order):
            assigned[i] += len(pack)
        order.extend([None] * (-len(order) % ranks))
    return order


def _seed(*parts):
    return int.from_bytes(hashlib.blake2s(repr(parts).encode(), digest_size=4).digest(), "little")
