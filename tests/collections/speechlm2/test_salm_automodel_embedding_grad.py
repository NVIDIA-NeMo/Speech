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

"""SALMAutomodel reads the text embedding outside the LLM's forward; its gradient must still reach every rank."""

import socket
import types
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nemo.collections.speechlm2.models.salm_automodel import SALMAutomodel

VOCAB, HIDDEN, WORLD = 8, 4, 2


class _TinyLLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(VOCAB, HIDDEN)
        self.proj = torch.nn.Linear(HIDDEN, 1)

    def forward(self, embeds):
        return self.proj(embeds)


def _ids(rank: int) -> torch.Tensor:
    # every rank embeds different tokens, as in data-parallel training
    return torch.tensor([[rank, rank + 2, rank + 4]])


def _loss(model, embeds):
    return model(embeds).pow(2).sum()


def _reference_grads():
    # the gradient of the sum of all ranks' losses, on one unsharded model
    torch.manual_seed(0)
    model = _TinyLLM()
    for rank in range(WORLD):
        _loss(model, model.embed(_ids(rank))).backward()
    return model.embed.weight.grad, model.proj.weight.grad


def _run(rank, port):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    try:
        expected_embed, expected_proj = _reference_grads()
        torch.manual_seed(0)
        model = _TinyLLM()
        mesh = init_device_mesh("cpu", (WORLD,))
        fully_shard(model, mesh=mesh)
        host = SimpleNamespace(embed_tokens=model.embed, _get_moe_dp_group=lambda: dist.group.WORLD)
        host._embed_tokens = types.MethodType(SALMAutomodel._embed_tokens, host)

        # each rank scales its loss by the world size; FSDP2 averages gradients back over the ranks
        (_loss(model, host._embed_tokens(_ids(rank))) * WORLD).backward()

        torch.testing.assert_close(model.proj.weight.grad.full_tensor(), expected_proj)
        torch.testing.assert_close(model.embed.weight.grad.full_tensor(), expected_embed)
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
def test_embedding_gradient_is_reduced_across_data_parallel_ranks():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_run, args=(port,), nprocs=WORLD, join=True)


def _run_mismatched_mesh(rank, port):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Replicate, distribute_tensor

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=1)
    try:
        # a weight whose mesh does not match the data-parallel ranks, e.g. sharded for tensor parallelism
        mesh = init_device_mesh("cpu", (1,))
        weight = torch.nn.Parameter(distribute_tensor(torch.randn(VOCAB, HIDDEN), mesh, [Replicate()]))
        two_ranks = SimpleNamespace(size=lambda: 2)
        host = SimpleNamespace(embed_tokens=SimpleNamespace(weight=weight), _get_moe_dp_group=lambda: two_ranks)
        host._embed_tokens = types.MethodType(SALMAutomodel._embed_tokens, host)

        with pytest.raises(NotImplementedError, match="data-parallel ranks only"):
            host._embed_tokens(_ids(0))
        # a frozen embedding or a forward without gradients needs no reduction
        with torch.no_grad():
            assert host._embed_tokens(_ids(0)).shape == (1, 3, HIDDEN)
        weight.requires_grad_(False)
        assert host._embed_tokens(_ids(0)).shape == (1, 3, HIDDEN)
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
def test_trainable_embedding_with_a_mismatched_mesh_raises():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_run_mismatched_mesh, args=(port,), nprocs=1, join=True)
