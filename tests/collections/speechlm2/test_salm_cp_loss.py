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
"""Check supervised CP redistribution and its adjoint against unsharded cross-entropy."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nemo.collections.speechlm2.parts.cp_loss import CPLossPlan


def _compare(group, counts):
    size, rank = group.size(), group.rank()
    block = 8
    torch.manual_seed(37)
    x = torch.randn(size * block, 5)
    weight = torch.randn(13, 5, requires_grad=True)
    targets = torch.randint(0, weight.size(0), (size, block))
    targets[torch.arange(block) < block - torch.tensor(counts)[:, None]] = -100
    targets = targets.flatten()
    local = x.chunk(size)[rank].clone().requires_grad_()
    reference = x.clone().requires_grad_()
    ref_weight = weight.detach().clone().requires_grad_()
    denom = max(1, sum(counts))
    expected = torch.nn.functional.cross_entropy(reference @ ref_weight.T, targets, reduction="sum") / denom
    expected.backward()

    plan = CPLossPlan.from_labels(targets, group)
    if max(counts) - min(counts) <= 1:
        assert plan is None
        hidden, labels = local, targets.chunk(size)[rank]
    else:
        assert plan is not None
        hidden, labels = plan.distribute(local)
        assert not (sum(plan.send) and sum(plan.receive))
        assert sum(plan.send) == max(0, counts[rank] - int((labels != -100).sum()))

    n = int((labels != -100).sum())
    assert sum(counts) // size <= n <= (sum(counts) + size - 1) // size
    actual = torch.nn.functional.cross_entropy(hidden @ weight.T, labels, reduction="sum") / denom
    actual.backward()
    dist.all_reduce(actual.detach(), group=group)
    dist.all_reduce(weight.grad, group=group)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(local.grad, reference.grad.chunk(size)[rank])
    torch.testing.assert_close(weight.grad, ref_weight.grad)
    torch.testing.assert_close(weight.grad.norm(), ref_weight.grad.norm())
    torch.optim.SGD([weight, ref_weight], lr=0.01).step()
    torch.testing.assert_close(weight, ref_weight)


def _worker(rank, url):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=url, world_size=4, rank=rank, timeout=timedelta(seconds=60))
    try:
        for counts in ([0, 0, 0, 8], [0, 6, 5, 5], [7, 6, 0, 2], [0, 2, 0, 0], [2, 1, 1, 2], [0, 0, 0, 0]):
            _compare(dist.group.WORLD, counts)
        mesh = dist.init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "cp"))
        _compare(mesh["cp"].get_group(), [0, 7] if rank < 2 else [2, 2])
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
def test_supervised_rows_and_gradients_match_unsharded_loss(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4)


@pytest.mark.unit
def test_supervision_plan_rejects_unequal_blocks():
    from unittest.mock import Mock

    group = Mock()
    group.size.return_value = 2
    with pytest.raises(ValueError, match="divisible"):
        CPLossPlan.from_labels(torch.arange(5), group)
