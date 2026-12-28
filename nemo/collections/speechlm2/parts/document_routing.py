# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whole-pack training document routing for SALM."""

import socket
from contextlib import ExitStack
from datetime import timedelta
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from lightning import Callback

if TYPE_CHECKING:
    from nemo_automodel.components.models.dory.routing import PackedDocumentRouter

_CONTROL_TIMEOUT = timedelta(minutes=5)


class RoutedLossGradient(torch.autograd.Function):
    """Keep the decoder's inverse exchange in the loss graph on every destination."""

    @staticmethod
    def forward(ctx, loss, hidden, num_supervised):
        ctx.empty_destination = (hidden.shape, hidden.dtype, hidden.device) if num_supervised == 0 else None
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        grad_hidden = None
        if ctx.empty_destination is not None:
            shape, dtype, device = ctx.empty_destination
            grad_hidden = torch.zeros(shape, dtype=dtype, device=device)
        return grad_loss, grad_hidden, None


class DocumentRoutingCleanup(Callback):
    """Release routing resources if Lightning interrupts a fit."""

    def on_exception(self, trainer, pl_module, exception) -> None:
        pl_module._close_document_routing()


class DocumentRouting:
    """Own the training router and its control groups."""

    def __init__(self, router: "PackedDocumentRouter", resources: ExitStack, node_group, packed_positions: int):
        self.router = router
        self.node_group = node_group
        self._resources = resources
        self._packed_positions = packed_positions

    @classmethod
    def create(
        cls,
        node_group: dist.ProcessGroup,
        dp_group: dist.ProcessGroup | None,
        *,
        packed_positions: int,
        timeout: timedelta | None = None,
    ) -> "DocumentRouting":
        from nemo_automodel.components.models.dory.routing import PackedDocumentRouter

        if not dist.is_initialized() or dp_group is None or node_group is None:
            raise ValueError("Document routing requires an initialized FSDP2 data-parallel mesh.")
        dp_ranks = dist.get_process_group_ranks(dp_group)
        if dp_ranks != list(range(dist.get_world_size())):
            raise ValueError("Document routing requires data parallelism across the training world.")
        if dist.get_backend(dp_group) != "nccl" or dist.get_backend(node_group) != "nccl":
            raise ValueError("Document routing requires NCCL data and shard groups.")
        node_ranks = dist.get_process_group_ranks(node_group)
        control_timeout = min(timeout, _CONTROL_TIMEOUT) if timeout is not None else _CONTROL_TIMEOUT
        with ExitStack() as resources:
            admission_group = dist.new_group(ranks=dp_ranks, backend="gloo", timeout=control_timeout)
            resources.callback(dist.destroy_process_group, admission_group)
            placements = [None] * len(dp_ranks)
            dist.all_gather_object(placements, (socket.gethostname(), tuple(node_ranks)), group=admission_group)
            for rank, (hostname, shard_ranks) in enumerate(placements):
                if rank not in shard_ranks or any(placements[peer] != (hostname, shard_ranks) for peer in shard_ranks):
                    raise ValueError("Document routing requires each FSDP2 shard group to lie within one host.")

            # These groups are disjoint: each rank joins its own shard's control group.
            node_control_group = dist.new_group(
                ranks=node_ranks, backend="gloo", timeout=control_timeout, use_local_synchronization=True
            )
            resources.callback(dist.destroy_process_group, node_control_group)
            router = PackedDocumentRouter(
                node_group=node_group,
                node_control_group=node_control_group,
                data_group=dp_group,
                admission_group=admission_group,
                packed_positions=packed_positions,
            )
            resources.callback(router.close)
            return cls(router, resources.pop_all(), node_group, packed_positions)

    def stage(self, inputs, *, step: int, num_loops: int) -> None:
        from nemo_automodel.components.models.dory.routing import PackedRoutingMetadata

        targets = inputs["target_ids"]
        metadata = None
        if targets.numel() == self._packed_positions:
            offsets = inputs["llm_kwargs"]["cu_seqlens"].long()
            supervised_prefix = torch.cat((targets.new_zeros(1), targets.ne(-100).cumsum(0)))
            lengths = offsets.diff()
            counts = supervised_prefix[offsets].diff()
            num_tokens, *values = torch.cat((inputs["num_tokens"].reshape(1), lengths, counts)).tolist()
            if num_tokens == self._packed_positions:
                docs = lengths.numel()
                metadata = PackedRoutingMetadata(lengths=tuple(values[:docs]), supervised_counts=tuple(values[docs:]))
        self.router.stage(metadata, step=step, num_loops=num_loops)

    def close(self) -> None:
        self._resources.close()
