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


"""Opt-in map-style loading for a finite, deterministic global cut schedule."""

import torch
import torch.distributed as dist
from lhotse import CutSet

from nemo.collections.common.data.lhotse.audio_loading import configure_dataset_audio_loading


class ElasticCutLoader:
    """Load an ordered cut sequence with a portable optimizer-step cursor.

    Supply a deterministic indexable sequence, an ordinary Lhotse dataset and
    an immutable schedule ID covering the source, transforms, order and seed.
    Each rank iterates its own loader. Call commit_step on all ranks after
    successful optimization, including all accumulated microbatches. Save the
    returned state alongside that same model step. Prefetch never commits data.

    The requested global batch size is a target. The last two batches may be
    rebalanced to keep every rank active. With a rank-local mean loss per
    example, multiply by loss_scale before DDP averages the gradients.
    """

    def __init__(
        self,
        cuts,
        dataset,
        *,
        schedule_id: str,
        global_batch_size: int,
        rank: int = 0,
        world_size: int = 1,
        num_workers: int = 0,
        prefetch_factor: int | None = None,
        pin_memory: bool = False,
        mono_downmix: bool | None = None,
        dp_group=None,
    ):
        if not isinstance(schedule_id, str) or not schedule_id:
            raise ValueError("A nonempty schedule_id is required")
        if not 0 <= rank < world_size or global_batch_size < world_size:
            raise ValueError("Invalid rank or global batch size smaller than world size")
        if not hasattr(cuts, "__getitem__"):
            raise TypeError("Expected an indexable cut sequence")
        self.schedule_id = schedule_id
        self.size = len(cuts)
        self.rank = rank
        self.world_size = world_size
        self.global_batch_size = global_batch_size
        self.dp_group = dp_group
        self.dataset = _ScheduledDataset(cuts, configure_dataset_audio_loading(dataset, False, mono_downmix))
        self.options = dict(num_workers=num_workers, prefetch_factor=prefetch_factor, pin_memory=pin_memory)
        self._committed = self._delivered = self._generation = 0
        self.loss_scale = 1.0

    def state_dict(self) -> dict:
        """Return only the prefix that contributed to successful optimizer steps."""
        return dict(
            version=1,
            schedule=self.schedule_id,
            size=self.size,
            global_batch_size=self.global_batch_size,
            next_position=self._committed,
        )

    def load_state_dict(self, state: dict) -> None:
        """Restore the same schedule on any compatible worker and rank counts."""
        if not isinstance(state, dict) or state.get("schedule") != self.schedule_id:
            raise ValueError("Cannot restore a different cut schedule")
        position = state.get("next_position")
        if type(position) is not int or not 0 <= position <= self.size:
            raise ValueError("Invalid checkpoint position")
        if state != dict(self.state_dict(), next_position=position):
            raise ValueError("Incompatible schedule version, size or global batch size")
        self._validate_tail(position)
        self._generation += 1
        self._committed = self._delivered = position

    def commit_step(self) -> None:
        """Acknowledge all batches delivered since the previous successful step."""
        if dist.is_initialized() and self.world_size > 1:
            # One fixed-size collective for the minimum and maximum cursor.
            bounds = torch.tensor([self._delivered, -self._delivered], device=self._device())
            dist.all_reduce(bounds, op=dist.ReduceOp.MAX, group=self.dp_group)
            if bounds.sum().item() != 0:
                raise RuntimeError("Data-parallel ranks disagree about the delivered position")
        if self._delivered <= self._committed:
            raise RuntimeError("No new batch to commit")
        self._committed = self._delivered

    def _validate_tail(self, start):
        if 0 < self.size - start < self.world_size:
            raise ValueError("Fewer remaining examples than ranks. Resume with fewer data-parallel ranks.")

    def _device(self):
        return "cuda" if dist.get_backend(self.dp_group) == "nccl" else "cpu"

    def _agree(self, state):
        if dist.is_initialized():
            size = dist.get_world_size(self.dp_group)
            values = [None] * size
            dist.all_gather_object(values, (self.rank, self.world_size, state), group=self.dp_group)
            if any(value != (rank, size, state) for rank, value in enumerate(values)):
                raise RuntimeError("Data-parallel ranks disagree about the group, cut schedule or committed position")

    def _batches(self, start):
        self._validate_tail(start)
        while start < self.size:
            end = min(self.size, start + self.global_batch_size)
            if 0 < self.size - end < self.world_size:
                end = self.size - self.world_size if self.size - start >= 2 * self.world_size else self.size
            yield range(start, end)
            start = end

    def __len__(self):
        self._validate_tail(self._committed)
        remaining = self.size - self._committed
        batches, tail = divmod(remaining, self.global_batch_size)
        return batches + int(
            bool(tail) and (tail >= self.world_size or self.global_batch_size + tail >= 2 * self.world_size)
        )

    def __iter__(self):
        self._agree(self.state_dict())
        self._generation += 1
        generation = self._generation
        start = self._delivered = self._committed
        local = _RankBatches(self._batches(start), self.rank, self.world_size)
        iterator = iter(
            torch.utils.data.DataLoader(
                self.dataset,
                sampler=local,
                batch_size=None,
                collate_fn=_identity,
                generator=torch.Generator().manual_seed(start),
                **self.options,
            )
        )
        for batch in self._batches(start):
            if generation != self._generation:
                raise RuntimeError("Cannot continue an invalidated loader iterator")
            error = None
            try:
                data = next(iterator)
            except Exception as exc:
                error = exc
            # An I/O failure must reach every rank before any model collective.
            if dist.is_initialized() and self.world_size > 1:
                failed = torch.tensor(int(error is not None), device=self._device())
                dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=self.dp_group)
                if failed.item() and error is None:
                    raise RuntimeError("Another data-parallel rank failed to load the batch")
            if error is not None:
                raise RuntimeError(f"Failed to load global positions [{batch.start}, {batch.stop})") from error
            self._delivered = batch.stop
            self.loss_scale = len(local.assign(batch)) * self.world_size / len(batch)
            yield data


class _RankBatches:
    def __init__(self, batches, rank, world_size):
        self.batches = batches
        self.rank = rank
        self.world_size = world_size

    def assign(self, batch):
        size, extra = divmod(len(batch), self.world_size)
        first = batch.start + self.rank * size + min(self.rank, extra)
        return range(first, first + size + int(self.rank < extra))

    def __iter__(self):
        return (self.assign(batch) for batch in self.batches)


class _ScheduledDataset:
    def __init__(self, cuts, dataset):
        self.cuts = cuts
        self.dataset = dataset

    def __getitem__(self, positions):
        return self.dataset[CutSet.from_cuts(self.cuts[i] for i in positions)]


def _identity(item):
    return item
