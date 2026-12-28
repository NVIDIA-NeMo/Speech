# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Node-local exchange of independent packed ASR chunks."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from itertools import accumulate
from typing import Callable

import torch
import torch.distributed as dist
from torch import Tensor

from nemo.collections.asr.parts.packed_sequence import PackedEncoderActivations, lengths_to_cu_seqlens


class PackedChunkBalance:
    """Plan an ASR chunk exchange from host audio lengths while the frontend runs.

    The control group must cover the same ordered ranks as the exchange group. It
    uses Gloo so planning can run concurrently with GPU collectives. The caller
    owns both groups and closes this planner before destroying the control group.
    """

    def __init__(
        self,
        exchange_group: dist.ProcessGroup,
        control_group: dist.ProcessGroup,
        frames_from_samples: Callable[[Tensor], Tensor],
        max_chunk_frames: int,
    ) -> None:
        if max_chunk_frames <= 0:
            raise ValueError("ASR chunk size must be positive.")
        if dist.get_process_group_ranks(control_group) != dist.get_process_group_ranks(exchange_group):
            raise ValueError("The ASR chunk control and exchange groups must contain identical ordered ranks.")
        self.exchange_group = exchange_group
        self._control_group = control_group
        self._frames_from_samples = frames_from_samples
        self._max_chunk_frames = max_chunk_frames
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-chunks")
        self._pending = None

    def start(self, audio_lengths: Tensor | None) -> None:
        """Begin planning one step. Pass no lengths for an audio-free rank."""
        if self._pending is not None:
            raise RuntimeError("Finish the previous ASR chunk plan before starting another.")
        self._pending = self._executor.submit(self._plan, audio_lengths)

    def finish(self) -> "_ChunkExchange | None":
        """Consume the pending plan."""
        if self._pending is None:
            raise RuntimeError("Start the ASR chunk plan before encoding.")
        return self._take_plan()

    def clear(self) -> None:
        """Drain planning when the audio encoder did not run."""
        if self._pending is not None:
            self._take_plan()

    def close(self) -> None:
        """Release the planning worker."""
        try:
            self.clear()
        finally:
            self._executor.shutdown()

    def _take_plan(self) -> "_ChunkExchange | None":
        pending, self._pending = self._pending, None
        return pending.result()

    def _plan(self, audio_lengths: Tensor | None) -> "_ChunkExchange | None":
        local = []
        if audio_lengths is not None and audio_lengths.device.type == "cpu" and audio_lengths.ndim == 1:
            for frames in self._frames_from_samples(audio_lengths).tolist():
                if frames <= 0:
                    local = []
                    break
                full, tail = divmod(frames, self._max_chunk_frames)
                local.extend([self._max_chunk_frames] * full)
                if tail:
                    local.append(tail)

        lengths = [None] * dist.get_world_size(self._control_group)
        dist.all_gather_object(lengths, local, group=self._control_group)
        # Leave shards with dummy audio on the ordinary ASR path.
        if not all(lengths):
            return None
        destinations = _balanced_destinations(lengths, self._max_chunk_frames)
        if all(all(owner == source for owner in row) for source, row in enumerate(destinations)):
            return None
        return _ChunkExchange.create(lengths, destinations, self.exchange_group)


@dataclass(frozen=True)
class _ChunkExchange:
    group: dist.ProcessGroup
    input_lengths: tuple[int, ...]
    output_lengths: tuple[int, ...]
    send_sizes: tuple[int, ...]
    receive_sizes: tuple[int, ...]
    order: Tensor
    inverse: Tensor

    @classmethod
    def create(
        cls, lengths: list[list[int]], destinations: list[list[int]], group: dist.ProcessGroup
    ) -> "_ChunkExchange":
        rank = dist.get_rank(group)
        offsets = tuple(accumulate(lengths[rank], initial=0))
        send_sizes, receive_sizes, new_lengths, indices = [], [], [], []
        for peer, (peer_lengths, owners) in enumerate(zip(lengths, destinations, strict=True)):
            sends = [i for i, owner in enumerate(destinations[rank]) if owner == peer]
            receives = [size for size, owner in zip(peer_lengths, owners, strict=True) if owner == rank]
            indices.extend(torch.arange(offsets[i], offsets[i + 1]) for i in sends)
            send_sizes.append(sum(lengths[rank][i] for i in sends))
            receive_sizes.append(sum(receives))
            new_lengths.extend(receives)
        order = torch.cat(indices)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel())
        return cls(
            group, tuple(lengths[rank]), tuple(new_lengths), tuple(send_sizes), tuple(receive_sizes), order, inverse
        )

    def apply(
        self, chunks: PackedEncoderActivations, encode: Callable[[PackedEncoderActivations], PackedEncoderActivations]
    ) -> Tensor:
        """Encode the exchanged chunks and return output rows in their original order."""
        device = chunks.data.device
        expected_lengths = torch.tensor(self.input_lengths, dtype=chunks.lengths.dtype, device=device)
        matching = torch.zeros((), dtype=torch.int32, device=device)
        if chunks.lengths.numel() == len(self.input_lengths):
            matching = torch.all(chunks.lengths == expected_lengths).to(dtype=matching.dtype)
        dist.all_reduce(matching, op=dist.ReduceOp.MIN, group=self.group)
        if not matching.item():
            # The estimated frontend layout need not match the actual one.
            return encode(chunks).data

        exchange = replace(self, order=self.order.to(device=device), inverse=self.inverse.to(device=device))
        lengths = torch.tensor(self.output_lengths, dtype=torch.int64, device=device)
        moved = PackedEncoderActivations.from_validated(
            exchange._move(chunks.data, reverse=False),
            lengths,
            lengths_to_cu_seqlens(lengths),
            max(self.output_lengths),
        )
        return exchange._move(encode(moved).data, reverse=True)

    def _move(self, data: Tensor, *, reverse: bool) -> Tensor:
        # Every rank whose encoder participates needs the matching backward exchange.
        if torch.is_grad_enabled() and not data.requires_grad:
            data = data.detach().requires_grad_()
        return _ExchangeRows.apply(data, self, reverse)

    def _exchange(self, data: Tensor, reverse: bool) -> Tensor:
        if reverse:
            packed, send_sizes, receive_sizes = data.contiguous(), self.receive_sizes, self.send_sizes
        else:
            packed, send_sizes, receive_sizes = data.index_select(0, self.order), self.send_sizes, self.receive_sizes
        returned = data.new_empty((sum(receive_sizes), *data.shape[1:]))
        dist.all_to_all_single(returned, packed, receive_sizes, send_sizes, group=self.group)
        return returned.index_select(0, self.inverse) if reverse else returned


class _ExchangeRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, data, exchange, reverse):
        ctx.exchange = exchange
        ctx.reverse = reverse
        return exchange._exchange(data, reverse)

    @staticmethod
    def backward(ctx, gradient):
        return ctx.exchange._exchange(gradient, not ctx.reverse), None, None


def _balanced_destinations(lengths: list[list[int]], chunk_frames: int) -> list[list[int]]:
    """Assign whole chunks by a linear-plus-quadratic estimate of encoder work."""
    cost = partial(_chunk_cost, chunk_frames=chunk_frames)
    costs = [[cost(length) for length in row] for row in lengths]
    totals = [sum(row) for row in costs]
    remaining = [sorted(range(len(row)), key=lambda index: (row[index], -index)) for row in costs]
    destinations = [[rank] * len(row) for rank, row in enumerate(lengths)]
    tolerance = cost(max(1, 8 * chunk_frames // 15))
    while True:
        donor = max(range(len(totals)), key=totals.__getitem__)
        receiver = min(range(len(totals)), key=totals.__getitem__)
        gap = totals[donor] - totals[receiver]
        if gap <= tolerance:
            return destinations
        for index in reversed(remaining[donor]):
            moved_cost = costs[donor][index]
            if moved_cost <= gap // 2:
                break
        else:
            return destinations
        remaining[donor].remove(index)
        destinations[donor][index] = receiver
        totals[donor] -= moved_cost
        totals[receiver] += moved_cost


def _chunk_cost(length: int, *, chunk_frames: int) -> int:
    return length * (10 * chunk_frames + length)
