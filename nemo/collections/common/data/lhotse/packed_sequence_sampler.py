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

import math
import random
from collections import deque
from collections.abc import Sequence
from itertools import islice
from typing import Any

import torch
from lhotse import CutSet
from lhotse.dataset import DynamicBucketingSampler, DynamicCutSampler
from lhotse.dataset.dataloading import resolve_seed
from lhotse.dataset.sampling.dynamic import DurationBatcher, Filter
from lhotse.dataset.sampling.dynamic_bucketing import BucketSelectionState, DynamicBucketer
from lhotse.lazy import get_graph_origin, resolve_iterator_source

from nemo.collections.common.data.lhotse.sampling import MultimodalSamplingConstraint
from nemo.utils import logging


def _select_best_fit_indices(lengths: Sequence[int], capacity: int, max_items: int | None = None) -> list[int]:
    """Select an exact best-fit subset, preferring earlier items on ties."""
    if capacity < 0:
        raise ValueError(f"capacity must be non-negative (got {capacity})")
    if any(length < 0 for length in lengths):
        raise ValueError("lengths must be non-negative")
    if not lengths or capacity == 0 or max_items == 0:
        return []

    if max_items is None or max_items >= len(lengths):
        # Empty and oversized items are never selected, and a common divisor only scales the search.
        candidates = [index for index, length in enumerate(lengths) if 0 < length <= capacity]
        if not candidates:
            return []
        divisor = math.gcd(*(lengths[index] for index in candidates))
        lengths = [int(lengths[index]) // divisor for index in candidates]
        capacity = int(capacity) // divisor

        # A window of a few example lengths decides most pools at a fraction of the cost of the full search below.
        selected = None
        window = max(lengths)
        while selected is None and window < capacity:
            selected = _select_within_window(lengths, capacity, window)
            window *= 4

        if selected is None:
            # Prefix reachability makes reconstruction deterministic: when the
            # target was already reachable without the current (later) item, skip
            # it. Consequently equal-quality solutions favor earlier candidates.
            mask = (1 << (capacity + 1)) - 1
            prefixes = [1]
            for length in lengths:
                reachable = prefixes[-1]
                prefixes.append(reachable | ((reachable << length) & mask))

            target = prefixes[-1].bit_length() - 1
            selected = []
            for index in range(len(lengths) - 1, -1, -1):
                if (prefixes[index] >> target) & 1:
                    continue
                selected.append(index)
                target -= lengths[index]
            selected.reverse()
        return [candidates[position] for position in selected]

    max_items = min(max_items, len(lengths))
    if max_items < 0:
        raise ValueError(f"max_items must be non-negative (got {max_items})")

    # Count-aware reachability is only needed when batch_size is configured.
    mask = (1 << (capacity + 1)) - 1
    layers = [1] + [0] * max_items
    prefixes = [tuple(layers)]
    for item_index, length in enumerate(lengths):
        for count in range(min(max_items, item_index + 1), 0, -1):
            layers[count] |= (layers[count - 1] << length) & mask
        prefixes.append(tuple(layers))

    reachable = 0
    for layer in layers:
        reachable |= layer
    target = reachable.bit_length() - 1
    # Prefer fewer examples when token utilization ties, then earlier examples.
    count = next(count for count, layer in enumerate(layers) if (layer >> target) & 1)
    selected = []
    for index in range(len(lengths) - 1, -1, -1):
        if (prefixes[index][count] >> target) & 1:
            continue
        selected.append(index)
        target -= lengths[index]
        count -= 1
    selected.reverse()
    return selected


def _select_within_window(lengths: Sequence[int], capacity: int, window: int) -> list[int] | None:
    """Best-fit selection as in the full search, or ``None`` when ``window`` is too small to decide.

    Tracks the totals that a prefix leaves out, up to ``window``, instead of the totals it reaches.
    ``lengths`` are positive and at most ``capacity``.
    """
    mask = (1 << (window + 1)) - 1
    prefixes = [1]
    excess = -capacity
    for length in lengths:
        prefixes.append(prefixes[-1] | ((prefixes[-1] << length) & mask))
        excess += length
        if excess > window:
            return None
        if excess >= 0 and (prefixes[-1] >> excess) & 1:
            break
    else:
        excess = max(excess, 0)
        left_out = prefixes[-1] >> excess
        if not left_out:
            return None
        excess += (left_out & -left_out).bit_length() - 1
    selected = []
    for index in range(len(prefixes) - 2, -1, -1):
        # As in the full search, a later item is left out whenever the earlier ones allow it.
        if excess >= lengths[index] and (prefixes[index] >> (excess - lengths[index])) & 1:
            excess -= lengths[index]
        else:
            selected.append(index)
    selected.reverse()
    return selected


def _fit_output_cap(
    tail: Sequence[int],
    budget_lengths: Sequence[int],
    output_lengths: Sequence[int],
    *,
    batch_tokens: int,
    output_cap: int,
    max_items: int | None,
) -> list[int]:
    """Keep the best-fit tail selection of a pool within the output-token cap.

    ``budget_lengths`` and ``output_lengths`` cover the whole pool with the anchor at index 0;
    ``tail`` indexes the pool without the anchor, as ``_select_best_fit_indices`` returns it.
    The best fit stays exact for ``batch_tokens``:
    the selected items with the largest output lengths are dropped until the cap holds,
    then the remaining candidates are backfilled first-fit under both limits.
    The anchor is never dropped; an anchor above the cap raises.
    """
    if output_lengths[0] > output_cap:
        raise ValueError(
            f"An individual example's output tokens ({output_lengths[0]}) exceed batch_output_tokens={output_cap}; "
            "filter it with max_tokens or raise the cap."
        )
    budget_capacity = batch_tokens - budget_lengths[0]
    output_capacity = output_cap - output_lengths[0]
    budget_lengths = budget_lengths[1:]
    output_lengths = output_lengths[1:]
    kept = list(tail)
    total_output = sum(output_lengths[index] for index in kept)
    while kept and total_output > output_capacity:
        # on ties the later candidate goes, so the selection keeps favoring earlier examples
        largest = max(reversed(kept), key=lambda index: output_lengths[index])
        kept.remove(largest)
        total_output -= output_lengths[largest]
    chosen = set(kept)
    total_budget = sum(budget_lengths[index] for index in kept)
    for index, (budget, output) in enumerate(zip(budget_lengths, output_lengths)):
        if index in chosen:
            continue
        if max_items is not None and len(kept) >= max_items:
            break
        if total_budget + budget <= budget_capacity and total_output + output <= output_capacity:
            kept.append(index)
            chosen.add(index)
            total_budget += budget
            total_output += output
    return sorted(kept)


class ExactTokenBatcher(DurationBatcher):
    """Bounded-lookahead best-fit batching for padding-free sequences.

    ``packing_buffer_size <= 0`` disables the pool, see :class:`PackedSequenceDynamicCutSampler`.
    """

    def __init__(self, *args, packing_buffer_size: int, balance_window: int = 1, **kwargs):
        super().__init__(*args, **kwargs)
        _check_constraint(self.constraint)
        _check_packing_buffer_size(packing_buffer_size, self.constraint)
        self.packing_buffer_size = packing_buffer_size
        self.balance_window = balance_window
        self.pending_batches = deque()
        self._source_exhausted = False
        self._warned_small_pool = False

    def __iter__(self):
        batches = super().__iter__()
        if self.balance_window == 1:
            yield from batches
            return
        while True:
            if not self.pending_batches:
                self.pending_batches.extend(sorted(islice(batches, self.balance_window), key=self._attention_cost))
                if not self.pending_batches:
                    return
            yield self.pending_batches.popleft()

    def _attention_cost(self, batch) -> int:
        examples = batch[0] if isinstance(batch, tuple) else batch
        return sum(self._measure_integer_length(example) ** 2 for example in examples)

    @staticmethod
    def _detuplify(examples):
        if isinstance(examples[0], tuple):
            if len(examples[0]) == 1:
                return CutSet.from_cuts(example[0] for example in examples)
            tuple_of_example_lists = list(zip(*examples))
            return tuple(CutSet.from_cuts(items) for items in tuple_of_example_lists)
        return CutSet.from_cuts(examples)

    @staticmethod
    def _measured_example(example_or_tuple):
        return example_or_tuple[0] if isinstance(example_or_tuple, tuple) else example_or_tuple

    def _fill_packing_buffer(self, size: int) -> None:
        while len(self.reuse_cuts_buffer) < size and not self._source_exhausted:
            try:
                self.reuse_cuts_buffer.append(next(self.cuts_iter))
            except StopIteration:
                self._source_exhausted = True

    def _measure_integer_length(self, example_or_tuple) -> int:
        length = self.constraint.measure_length(self._measured_example(example_or_tuple))
        integer_length = int(length)
        if integer_length != length:
            raise ValueError("Packed sequence sampling requires integer token lengths, " f"but measured {length!r}.")
        if integer_length <= 0:
            raise ValueError("Packed sequence sampling requires positive token lengths, " f"but measured {length!r}.")
        return integer_length

    def _measure_budget_length(self, example_or_tuple) -> int:
        return self.constraint.measure_packing_length(self._measured_example(example_or_tuple))

    def _limits(self) -> tuple[int, int | None]:
        batch_tokens = self.constraint.batch_tokens
        max_examples = self.constraint.batch_size
        batch_tokens = int(batch_tokens)
        if batch_tokens <= 0:
            raise ValueError(f"batch_tokens must be positive (got {batch_tokens})")
        if max_examples is not None:
            max_examples = int(max_examples)
            if max_examples <= 0:
                raise ValueError(f"batch_size must be positive or null (got {max_examples})")
        return batch_tokens, max_examples

    def _discard(self, examples) -> None:
        try:
            self.diagnostics.discard(examples)
        except AttributeError:
            self.diagnostics.discard(examples[0])

    def _collect_batch(self):
        # without a pool there is no lookahead: the batch reads on while the examples fit
        fill_in_order = self.packing_buffer_size <= 0
        self._fill_packing_buffer(1 if fill_in_order else self.packing_buffer_size)
        if not self.reuse_cuts_buffer:
            raise StopIteration()

        pool = list(self.reuse_cuts_buffer)
        raw_lengths = [self._measure_integer_length(example) for example in pool]
        budget_lengths = [self._measure_budget_length(example) for example in pool]
        batch_tokens, max_examples = self._limits()

        anchor_length = raw_lengths[0]
        anchor_budget = budget_lengths[0]
        if anchor_length > batch_tokens:
            raise ValueError(
                f"An individual example ({anchor_length} tokens) exceeds "
                f"batch_tokens={batch_tokens}. Set max_tokens less than or equal "
                "to batch_tokens so it is filtered before batching."
            )
        if anchor_budget > batch_tokens:
            raise ValueError(
                f"An individual example's effective packed budget ({anchor_budget} tokens) exceeds "
                f"batch_tokens={batch_tokens}; increase batch_tokens or quadratic_factor."
            )

        if fill_in_order:
            examples = self._take_examples_in_order()
        else:
            remaining_items = None if max_examples is None else max_examples - 1
            tail_indices = _select_best_fit_indices(
                budget_lengths[1:],
                batch_tokens - anchor_budget,
                max_items=remaining_items,
            )
            if self.constraint.batch_output_tokens is not None:
                output_lengths = [self.constraint.measure_output_length(self._measured_example(ex)) for ex in pool]
                tail_indices = _fit_output_cap(
                    tail_indices,
                    budget_lengths,
                    output_lengths,
                    batch_tokens=batch_tokens,
                    output_cap=self.constraint.batch_output_tokens,
                    max_items=remaining_items,
                )
            selected_indices = {0, *(index + 1 for index in tail_indices)}
            examples = [example for index, example in enumerate(pool) if index in selected_indices]
            deferred = [example for index, example in enumerate(pool) if index not in selected_indices]
            self.reuse_cuts_buffer.clear()
            self.reuse_cuts_buffer.extend(deferred)

        self.constraint.reset()
        for example in examples:
            self.constraint.add(self._measured_example(example))
        if self.constraint.exceeded():
            raise AssertionError("Packed batch exceeded its configured constraint.")

        is_final_batch = self._source_exhausted and not self.reuse_cuts_buffer
        if is_final_batch and self.drop_last and not self.constraint.close_to_exceeding():
            self._discard(examples)
            raise StopIteration()

        if (
            not fill_in_order
            and not self._warned_small_pool
            and len(examples) == self.packing_buffer_size
            and not self.constraint.close_to_exceeding()
        ):
            # the whole pool went into a batch with room left: read one example ahead to tell the end of the data
            self._fill_packing_buffer(1)
            if self.reuse_cuts_buffer:
                self._warned_small_pool = True
                logging.warning(
                    f"A packed batch took all packing_buffer_size={self.packing_buffer_size} pooled examples "
                    f"and fills {sum(budget_lengths)} of batch_tokens={batch_tokens}: the pool limits the batch. "
                    "Increase packing_buffer_size, or set it to 0 to fill batches in reading order."
                )

        return self._detuplify(examples)

    def _take_examples_in_order(self) -> list:
        self.constraint.reset()
        examples = []
        while True:
            self._fill_packing_buffer(1)
            if not self.reuse_cuts_buffer:
                break
            self._measure_integer_length(self.reuse_cuts_buffer[0])
            measured = self._measured_example(self.reuse_cuts_buffer[0])
            if self.constraint.would_exceed(measured):
                if examples:
                    break
                # the token cap was checked for the first example before, so this is the output-token cap
                raise ValueError(
                    f"An individual example's output tokens ({self.constraint.measure_output_length(measured)}) "
                    f"exceed batch_output_tokens={self.constraint.batch_output_tokens}; "
                    "filter it with max_tokens or raise the cap."
                )
            self.constraint.add(measured)
            examples.append(self.reuse_cuts_buffer.popleft())
        return examples


class PackedSequenceDynamicBucketer(DynamicBucketer):
    """Dynamic bucketer that best-fit packs a bounded pool in one bucket.

    ``buffer_size`` remains the global occupancy across all buckets, while
    ``packing_buffer_size`` bounds the subset-sum lookahead inside the bucket
    selected for the next batch. The oldest item is always the anchor, which
    guarantees that best-fit backfilling cannot starve a difficult example.

    This class intentionally extends Lhotse's bucketer rather than copying its
    queue/checkpoint implementation. Its iteration loop mirrors the small
    commit/refill portion of :class:`DynamicBucketer` because upstream does not
    expose a hook for replacing ``DurationBatcher``.
    """

    def __init__(self, *args, packing_buffer_size: int, **kwargs):
        super().__init__(*args, **kwargs)
        _check_constraint(self.constraint)
        if packing_buffer_size <= 0:
            raise ValueError(f"packing_buffer_size must be positive (got {packing_buffer_size})")
        self.packing_buffer_size = packing_buffer_size

    @staticmethod
    def _measured_example(example_or_tuple):
        return example_or_tuple[0] if isinstance(example_or_tuple, tuple) else example_or_tuple

    @staticmethod
    def _detuplify(examples):
        if isinstance(examples[0], tuple):
            if len(examples[0]) == 1:
                return CutSet.from_cuts(example[0] for example in examples)
            tuple_of_example_lists = list(zip(*examples))
            return tuple(CutSet.from_cuts(items) for items in tuple_of_example_lists)
        return CutSet.from_cuts(examples)

    def _measure_integer_length(self, example_or_tuple) -> int:
        length = self.constraint.measure_length(self._measured_example(example_or_tuple))
        integer_length = int(length)
        if integer_length != length:
            raise ValueError("Packed sequence sampling requires integer token lengths, " f"but measured {length!r}.")
        if integer_length <= 0:
            raise ValueError("Packed sequence sampling requires positive token lengths, " f"but measured {length!r}.")
        return integer_length

    def _measure_budget_length(self, example_or_tuple) -> int:
        return self.constraint.measure_packing_length(self._measured_example(example_or_tuple))

    def _limits(self, anchor_length: int | None = None) -> tuple[int, int | None]:
        batch_tokens = self.constraint.batch_tokens
        max_examples = self.constraint.batch_size
        if anchor_length is not None:
            bucket_max_examples = self.constraint.max_examples_for_length(anchor_length)
            if bucket_max_examples is not None:
                max_examples = bucket_max_examples if max_examples is None else min(max_examples, bucket_max_examples)
        batch_tokens = int(batch_tokens)
        if batch_tokens <= 0:
            raise ValueError(f"batch_tokens must be positive (got {batch_tokens})")
        if max_examples is not None:
            max_examples = int(max_examples)
            if max_examples <= 0:
                raise ValueError(f"batch_size must be positive or null (got {max_examples})")
        return batch_tokens, max_examples

    def _plan_batch(self, bucket, *, randomize_tail: bool) -> tuple[list[int], list[Any]]:
        with bucket.mutex:
            bucket_size = len(bucket.queue)
            if bucket_size == 0:
                raise StopIteration()
            if randomize_tail:
                # random.sample(range(...), k) is O(k) in the bounded
                # lookahead size instead of shuffling the whole bucket.
                tail_indices = self.rng.sample(
                    range(1, bucket_size),
                    k=min(self.packing_buffer_size - 1, bucket_size - 1),
                )
                candidate_indices = [0, *tail_indices]
                candidates = [bucket.queue[index] for index in candidate_indices]
            else:
                candidates = list(islice(bucket.queue, self.packing_buffer_size))
                candidate_indices = list(range(len(candidates)))

        # Preserve a FIFO anchor for starvation resistance. In shuffle mode,
        # draw the remaining lookahead candidates from the whole bucket; the
        # deterministic prefix is retained as a fullness fallback below.
        raw_lengths = [self._measure_integer_length(example) for example in candidates]
        budget_lengths = [self._measure_budget_length(example) for example in candidates]
        batch_tokens, max_examples = self._limits(raw_lengths[0])
        if raw_lengths[0] > batch_tokens:
            raise ValueError(
                f"An individual example ({raw_lengths[0]} tokens) exceeds "
                f"batch_tokens={batch_tokens}. Set max_tokens less than or equal "
                "to batch_tokens so it is filtered before batching."
            )
        if budget_lengths[0] > batch_tokens:
            raise ValueError(
                f"An individual example's effective packed budget ({budget_lengths[0]} tokens) exceeds "
                f"batch_tokens={batch_tokens}; increase batch_tokens or quadratic_factor."
            )

        remaining_items = None if max_examples is None else max_examples - 1
        tail_selection = _select_best_fit_indices(
            budget_lengths[1:],
            batch_tokens - budget_lengths[0],
            max_items=remaining_items,
        )
        if self.constraint.batch_output_tokens is not None:
            output_lengths = [self.constraint.measure_output_length(self._measured_example(ex)) for ex in candidates]
            tail_selection = _fit_output_cap(
                tail_selection,
                budget_lengths,
                output_lengths,
                batch_tokens=batch_tokens,
                output_cap=self.constraint.batch_output_tokens,
                max_items=remaining_items,
            )
        selected_positions = [0, *(index + 1 for index in tail_selection)]
        selected_indices = [candidate_indices[position] for position in selected_positions]
        examples = [candidates[position] for position in selected_positions]
        return selected_indices, examples

    def _batch_is_full(self, examples) -> bool:
        constraint = self.constraint.copy()
        constraint.reset()
        for example in examples:
            constraint.add(self._measured_example(example))
        if constraint.exceeded():
            raise AssertionError("Best-fit packed batch exceeded its configured constraint.")
        return constraint.close_to_exceeding()

    def _is_ready(self, bucket) -> bool:
        if bucket.qsize() == 0:
            return False
        _, examples = self._plan_batch(bucket, randomize_tail=False)
        return self._batch_is_full(examples)

    def _collect_packed_batch(self, bucket) -> tuple[list[int], Any]:
        selected_indices, examples = self._plan_batch(bucket, randomize_tail=self.shuffle)
        if self.shuffle and not self._batch_is_full(examples):
            # Bucket selection established readiness from its deterministic
            # prefix. A random bounded pool may be unusually sparse; fall back
            # to that prefix instead of emitting an avoidably partial batch.
            fallback_indices, fallback_examples = self._plan_batch(bucket, randomize_tail=False)
            if self._batch_is_full(fallback_examples):
                selected_indices, examples = fallback_indices, fallback_examples
        return selected_indices, self._detuplify(examples)

    def __iter__(self):
        self.cuts_iter = iter(self.cuts)
        if self._saved_state is not None:
            state = self._restore_from_saved_state()
            self._selection_state = state
            if self.concurrent:
                # Indexed restore reconstructs the buffered queues and resumes
                # the source after them. Restart the producer so restored
                # buffers continue to replenish as they are consumed.
                self._source_exhausted = False
                self._start_data_producer_thread()
                self._maybe_wait_for_producer()
        else:
            if self.concurrent:
                self._source_exhausted = False
                self._start_data_producer_thread()
                self._maybe_wait_for_producer()
            else:
                self._collect_cuts_in_buckets(self.buffer_size)
            state = BucketSelectionState(
                bucket_rng=self.bucket_rng,
                num_buckets=len(self.buckets),
                world_size=self.world_size,
            )
            self._selection_state = state

        try:
            while True:
                sampling_bucket = self._select_bucket(self._selection_state)
                selected_indices, batch = self._collect_packed_batch(sampling_bucket)
                # Commit arbitrary queue removals before yielding so state_dict
                # always describes the next batch, including indexed O(1) resume.
                with sampling_bucket.mutex:
                    for index in sorted(selected_indices, reverse=True):
                        del sampling_bucket.queue[index]
                batch_size = len(selected_indices)
                stop_after_yield = False
                if self.concurrent:
                    try:
                        self._maybe_wait_for_producer()
                    except StopIteration:
                        stop_after_yield = True
                else:
                    try:
                        self._collect_cuts_in_buckets(batch_size)
                    except StopIteration:
                        stop_after_yield = True
                yield batch
                if stop_after_yield:
                    break
        except StopIteration:
            pass
        finally:
            if self.concurrent and self._producer_thread is not None:
                if self._producer_thread.is_alive():
                    self._source_exhausted = True
                    self._producer_thread.join()
                self._producer_thread = None
            self.cuts_iter = None


class PackedSequenceDynamicBucketingSampler(DynamicBucketingSampler):
    """DynamicBucketingSampler with bounded best-fit packed batches.

    The subclass relies on the parent sampler's iterator initialization and
    checkpoint fields because Lhotse currently hardcodes its bucketer class.
    Bucket queues, RNG, synchronized bucket selection, filters, tuple inputs,
    and indexed graph tokens are all still owned by upstream Lhotse.
    """

    def __init__(self, *args, packing_buffer_size: int = 128, **kwargs):
        if packing_buffer_size <= 0:
            raise ValueError(f"packing_buffer_size must be positive (got {packing_buffer_size})")
        super().__init__(*args, **kwargs)
        _check_constraint(self.constraint)
        self.packing_buffer_size = packing_buffer_size

    def state_dict(self) -> dict[str, Any]:
        # Lhotse disables concurrent bucketing for the indexed inputs that can be
        # checkpointed, so no producer thread mutates the queues being saved.
        state = super().state_dict()
        state["packing_buffer_size"] = self.packing_buffer_size
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        packing_buffer_size = state_dict.pop("packing_buffer_size", self.packing_buffer_size)
        if packing_buffer_size <= 0:
            raise ValueError(f"Restored packing_buffer_size must be positive (got {packing_buffer_size})")
        self.packing_buffer_size = packing_buffer_size
        super().load_state_dict(state_dict)

    def _initialize_epoch_iterator(self) -> None:
        # Lhotse's __iter__ and checkpoint restore both build the epoch here; the
        # restore then loads the saved bucket queues into this packed bucketer.
        seed = resolve_seed(self.seed)
        self.rng = random.Random(seed + self.epoch)
        if self.sync_buckets:
            bucket_rng_seed = 1234
            worker_info = torch.utils.data.get_worker_info()
            if worker_info is not None:
                bucket_rng_seed += worker_info.id
            bucket_rng = random.Random(bucket_rng_seed)
        else:
            bucket_rng = None
        restore_sources = [resolve_iterator_source(source) for source in self.cuts]
        source_iterators = [iter(source) for source in restore_sources]
        filtered_examples = Filter(
            iterator=zip(*source_iterators),
            predicate=lambda examples: all(self._filter_fn(example) for example in examples),
            diagnostics=self.diagnostics,
        )
        self._bucketer = PackedSequenceDynamicBucketer(
            filtered_examples,
            duration_bins=self.duration_bins,
            world_size=self.world_size,
            max_duration=self.max_duration,
            max_cuts=self.max_cuts,
            constraint=self.constraint,
            drop_last=self.drop_last,
            buffer_size=self.buffer_size,
            quadratic_duration=self.quadratic_duration,
            shuffle=self.shuffle,
            rng=self.rng,
            bucket_rng=bucket_rng,
            concurrent=self.concurrent,
            diagnostics=self.diagnostics,
            restore_sources=restore_sources,
            packing_buffer_size=self.packing_buffer_size,
        )
        self.cuts_iter = iter(self._bucketer)


class PackedSequenceDynamicCutSampler(DynamicCutSampler):
    """Dynamic sampler with one bounded best-fit pool and an exact token cap.

    ``packing_buffer_size`` controls the post-filter best-fit pool. The parent
    reservoir shuffler is intentionally disabled because indexed data sources
    already provide an O(1)-memory Feistel permutation. Consequently,
    ``shuffle_buffer_size`` retains its parent-class meaning but has no effect
    on packing lookahead in this sampler.

    ``packing_buffer_size <= 0`` disables the pool: each batch is then filled
    in reading order and closed before the first example that would exceed a cap.

    ``balance_window`` sorts consecutive, already-packed batches by estimated
    attention work. Each rank or worker orders its own stream independently.
    """

    def __init__(
        self,
        *args,
        shuffle: bool = False,
        packing_buffer_size: int = 128,
        shuffle_buffer_size: int = 20000,
        balance_window: int = 1,
        **kwargs,
    ):
        if packing_buffer_size is None:
            raise ValueError("packing_buffer_size must be an integer, 0 or less to disable the pool (got None)")
        # Consume the public `shuffle` argument for config compatibility, but
        # do not allocate DynamicCutSampler's second, reservoir-style buffer.
        del shuffle
        super().__init__(
            *args,
            shuffle=False,
            shuffle_buffer_size=shuffle_buffer_size,
            **kwargs,
        )
        _check_constraint(self.constraint)
        _check_packing_buffer_size(packing_buffer_size, self.constraint)
        if type(balance_window) is not int or balance_window < 1:
            raise ValueError("balance_window must be a positive integer.")
        if balance_window > 1 and self.world_size != 1:
            raise ValueError("Packed batch ordering requires independent per-rank sampler streams.")
        self.packing_buffer_size = packing_buffer_size
        self.balance_window = balance_window
        self._batcher = None
        self._restored_packing_buffer_tokens = []
        self._restored_legacy_examples = []
        self._restored_batch_tokens = []
        self._restored_source_exhausted = False
        self._inject_restored_packing_buffer = False

    @staticmethod
    def _capture_cut_tokens(buffer) -> list[tuple[Any, ...]]:
        saved = []
        for example_or_tuple in buffer:
            examples = example_or_tuple if isinstance(example_or_tuple, tuple) else (example_or_tuple,)
            tokens = tuple(get_graph_origin(example) for example in examples)
            if any(token is None for token in tokens):
                raise RuntimeError(
                    "PackedSequenceDynamicCutSampler could not checkpoint buffered examples: "
                    "an example is missing graph-origin metadata."
                )
            saved.append(tokens)
        return saved

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["packing_buffer_size"] = self.packing_buffer_size
        if self._batcher is not None:
            state["packing_buffer_tokens"] = self._capture_cut_tokens(self._batcher.reuse_cuts_buffer)
        else:
            state["packing_buffer_tokens"] = list(self._restored_packing_buffer_tokens)
        if self.balance_window > 1:
            state["balance_window"] = self.balance_window
            if self._batcher is None:
                state["balanced_batch_tokens"] = list(self._restored_batch_tokens)
                state["balanced_source_exhausted"] = self._restored_source_exhausted
            else:
                ready_batches = []
                for batch in self._batcher.pending_batches:
                    cut_sets = batch if isinstance(batch, tuple) else (batch,)
                    ready_batches.append(self._capture_cut_tokens(zip(*cut_sets, strict=True)))
                state["balanced_batch_tokens"] = ready_batches
                state["balanced_source_exhausted"] = self._batcher._source_exhausted
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict.pop("balance_window", 1) != self.balance_window:
            raise ValueError("A packed sampler must resume with its original balance_window.")
        if self.balance_window > 1:
            ready_batches = state_dict.pop("balanced_batch_tokens", None)
            if ready_batches is None:
                raise ValueError("The packed sampler checkpoint is missing the pending ordered batches.")
            self._restored_batch_tokens = list(ready_batches)
            self._restored_source_exhausted = state_dict.pop("balanced_source_exhausted", False)
        packing_buffer_size = state_dict.pop("packing_buffer_size", self.packing_buffer_size)
        if packing_buffer_size is None:
            raise ValueError("Restored packing_buffer_size must be an integer (got None)")
        _check_packing_buffer_size(packing_buffer_size, self.constraint)
        if packing_buffer_size != self.packing_buffer_size:
            logging.warning(
                f"The sampler state was saved with packing_buffer_size={packing_buffer_size}; "
                f"it replaces the configured packing_buffer_size={self.packing_buffer_size}."
            )
        self.packing_buffer_size = packing_buffer_size
        tokens = state_dict.pop("packing_buffer_tokens", None)
        self._restored_packing_buffer_tokens = [] if tokens is None else list(tokens)
        # Read checkpoints created by the previous one-candidate implementation.
        self._restored_legacy_examples = list(state_dict.pop("deferred_examples", []))
        self._batcher = None
        super().load_state_dict(state_dict)

    def allow_iter_to_reset_state(self):
        super().allow_iter_to_reset_state()
        self._clear_restored_buffers()

    def _clear_restored_buffers(self):
        self._restored_packing_buffer_tokens = []
        self._restored_legacy_examples = []
        self._restored_batch_tokens = []
        self._restored_source_exhausted = False

    def _restore_iteration_state(self, pending: dict[str, Any]) -> None:
        # Restored sources resume after every buffered candidate; rebuild the
        # packing pool from the saved graph tokens before the first batch.
        self._inject_restored_packing_buffer = True
        try:
            super()._restore_iteration_state(pending)
        finally:
            self._inject_restored_packing_buffer = False
        self._clear_restored_buffers()

    def _restore_cut_tokens(self, saved_tokens) -> list[tuple[Any, ...]]:
        active_sources = [resolve_iterator_source(source) for source in self._active_cuts or ()]
        restored = []
        for tokens in saved_tokens:
            if len(tokens) != len(active_sources):
                raise RuntimeError(
                    "Packed sampler checkpoint source count does not match the active source graph: "
                    f"{len(tokens)} != {len(active_sources)}."
                )
            restored.append(tuple(source[token] for source, token in zip(active_sources, tokens, strict=True)))
        return restored

    def _initialize_epoch_iterator(self) -> None:
        source_iterators = [iter(resolve_iterator_source(source)) for source in self._active_cuts]
        filtered_examples = Filter(
            iterator=zip(*source_iterators),
            predicate=lambda examples: all(self._filter_fn(example) for example in examples),
            diagnostics=self.diagnostics,
        )
        self._batcher = ExactTokenBatcher(
            filtered_examples,
            max_duration=self.max_duration,
            max_cuts=self.max_cuts,
            constraint=self.constraint,
            drop_last=self.drop_last,
            quadratic_duration=self.quadratic_duration,
            diagnostics=self.diagnostics,
            packing_buffer_size=self.packing_buffer_size,
            balance_window=self.balance_window,
        )
        if self._inject_restored_packing_buffer:
            self._batcher.reuse_cuts_buffer.extend(self._restore_cut_tokens(self._restored_packing_buffer_tokens))
            self._batcher.reuse_cuts_buffer.extend(self._restored_legacy_examples)
            self._batcher.pending_batches.extend(
                self._batcher._detuplify(self._restore_cut_tokens(tokens)) for tokens in self._restored_batch_tokens
            )
            # Do not advance an exhausted iterator twice across an epoch boundary.
            self._batcher._source_exhausted = self._restored_source_exhausted
        self.cuts_iter = iter(self._batcher)


def _check_constraint(constraint: Any) -> None:
    if not isinstance(constraint, MultimodalSamplingConstraint):
        raise TypeError(
            "Packed sequence sampling (use_packed_sequence_sampling) requires a MultimodalSamplingConstraint "
            f"(use_multimodal_sampling), got {type(constraint).__name__}"
        )
    if not constraint.use_packed_sequence_sampling or constraint.batch_tokens is None:
        raise ValueError(
            "Packed sequence sampling requires use_packed_sequence_sampling=True and batch_tokens "
            f"(got use_packed_sequence_sampling={constraint.use_packed_sequence_sampling}, "
            f"batch_tokens={constraint.batch_tokens})"
        )


def _check_packing_buffer_size(packing_buffer_size: int, constraint: MultimodalSamplingConstraint) -> None:
    if packing_buffer_size <= 0 and constraint.bucket_duration_bins is not None:
        raise ValueError(
            f"packing_buffer_size={packing_buffer_size} disables the pool and fills batches in reading order; "
            f"that requires no per-bucket caps (got bucket_duration_bins={constraint.bucket_duration_bins})"
        )
