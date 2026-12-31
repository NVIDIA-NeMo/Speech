# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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
"""Balance the vocabulary projection across contiguous context-parallel blocks."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.distributed import ProcessGroup
from torch.distributed.nn.functional import all_to_all_single


@dataclass
class CPLossPlan:
    """One pack's supervised rows in loss order. All ranks share the original shifted targets."""

    group: ProcessGroup
    local_rows: Tensor
    targets: Tensor
    send: list[int]
    receive: list[int]

    @classmethod
    def from_labels(cls, labels: Tensor, group: ProcessGroup) -> "CPLossPlan | None":
        """Plan from the global flat labels before CP sharding. Keep already balanced packs local."""
        size, rank = group.size(), group.rank()
        if labels.ndim != 1 or labels.numel() % size:
            raise ValueError("Loss balancing needs a flat label vector divisible by the CP size")
        valid = labels != -100
        block = labels.numel() // size
        counts = valid.view(size, block).sum(1).tolist()
        if max(counts) - min(counts) <= 1:
            return None

        # Leave remainder rows on the busiest ranks to minimize transfers.
        q, remainder = divmod(sum(counts), size)
        quota = [q] * size
        for i in sorted(range(size), key=counts.__getitem__, reverse=True)[:remainder]:
            quota[i] += 1

        # Surplus rows and empty slots form two equal-length streams in rank order.
        # Their intersections give the split sizes for one variable all-to-all.
        send = [0] * size
        receive = [0] * size
        rows = torch.nonzero_static(valid, size=sum(counts)).flatten().split(counts)
        assigned = [rows[rank][: quota[rank]]]
        need = [max(t - n, 0) for t, n in zip(quota, counts)]
        dst = 0
        for src, n in enumerate(counts):
            start = quota[src]
            while start < n:
                while not need[dst]:
                    dst += 1
                take = min(n - start, need[dst])
                if src == rank:
                    send[dst] = take
                if dst == rank:
                    receive[src] = take
                    assigned.append(rows[src][start : start + take])
                need[dst] -= take
                start += take

        targets = labels.index_select(0, torch.cat(assigned)).long()
        return cls(group, rows[rank] - rank * block, targets, send, receive)

    def distribute(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        """Return paired hidden rows [supervised, hidden] and targets [supervised] for fused CE.

        Every CP rank participates, including ranks with no transfers. Autograd reverses
        the exchange so gradients reach the decoder rows that produced the predictions.
        """
        selected = hidden.reshape(-1, hidden.size(-1)).index_select(0, self.local_rows)
        keep = selected.size(0) - sum(self.send)
        incoming = selected.new_empty((sum(self.receive), selected.size(1)))
        received = all_to_all_single(incoming, selected[keep:], self.receive, self.send, self.group)
        values = torch.cat((selected[:keep], received))
        if not self.targets.numel():
            # Fused CE requires a nonempty sequence even when this rank has no labels.
            return torch.nn.functional.pad(values, (0, 0, 0, 1)), self.targets.new_full((1,), -100)
        return values, self.targets
