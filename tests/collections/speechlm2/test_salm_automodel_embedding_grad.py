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

from nemo.collections.speechlm2.models.salm import replace_placeholders_and_build_targets
from nemo.collections.speechlm2.models.salm_automodel import SALMAutomodel, _keep_text_embedding_grad
from nemo.collections.speechlm2.parts.packed_sequences import prepare_packed_llm_inputs

VOCAB, HIDDEN, WORLD = 8, 4, 2
PAD, AUDIO = 6, 7  # padding and audio placeholder token IDs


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


def _host(embed_tokens, dp_group) -> SimpleNamespace:
    """The parts of SALMAutomodel that ``_embed_tokens`` uses."""
    host = SimpleNamespace(embed_tokens=embed_tokens, _get_moe_dp_group=lambda: dp_group, _weight_compute_dtype=None)
    host._in_compute_dtype = types.MethodType(SALMAutomodel._in_compute_dtype, host)
    host._gather_embedding_weight = types.MethodType(SALMAutomodel._gather_embedding_weight, host)
    host._embed_tokens = types.MethodType(SALMAutomodel._embed_tokens, host)
    return host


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
        host = _host(model.embed, dist.group.WORLD)

        # each rank scales its loss by the world size; FSDP2 averages gradients back over the ranks
        (_loss(model, host._embed_tokens(_ids(rank))) * WORLD).backward()

        torch.testing.assert_close(model.proj.weight.grad.full_tensor(), expected_proj)
        torch.testing.assert_close(model.embed.weight.grad.full_tensor(), expected_embed)
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
def test_embedding_gradient_is_reduced_across_data_parallel_ranks(speechlm2_cpu_mp_start_method):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.start_processes(_run, args=(port,), nprocs=WORLD, join=True, start_method=speechlm2_cpu_mp_start_method)


def _audio(rank: int) -> torch.Tensor:
    return torch.full((3, HIDDEN), 0.5 + rank)


def _batch(rank: int) -> torch.Tensor:
    # rank 0 has only an audio placeholder (no text embedding survives the replacement); rank 1 has only text
    return torch.tensor([[AUDIO]]) if rank == 0 else _ids(rank)


def _input_embeds(host, rank: int, packed: bool) -> torch.Tensor:
    """Build the LLM input embeddings the way SALMAutomodel.prepare_inputs does, in its dense or packed path."""
    input_ids, audio = _batch(rank), [_audio(rank)] if rank == 0 else []
    if packed:
        text_embs = []

        def embed_tokens(ids):
            text_embs.append(host._embed_tokens(ids))
            return text_embs[-1]

        ans = prepare_packed_llm_inputs(
            input_ids=input_ids,
            text_embs=None,
            audio_embs=audio,
            target_ids=input_ids,
            padding_id=PAD,
            placeholder_id=AUDIO,
            embed_tokens=embed_tokens,
        )
        return _keep_text_embedding_grad(ans["input_embeds"], text_embs)
    text_embs = host._embed_tokens(torch.where(input_ids == AUDIO, 0, input_ids))
    embeds, _, _ = replace_placeholders_and_build_targets(
        input_ids=input_ids,
        embeds=text_embs,
        padding_id=PAD,
        placeholder_id=AUDIO,
        replacements=audio,
        target_ids=input_ids,
        padding_side="right",
    )
    return _keep_text_embedding_grad(embeds, [text_embs])


def _run_audio_only_rank(rank, port, packed):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    try:
        torch.manual_seed(0)
        reference = _TinyLLM()
        _loss(reference, _audio(0)).backward()
        _loss(reference, reference.embed(_ids(1))).backward()

        torch.manual_seed(0)
        model = _TinyLLM()
        fully_shard(model, mesh=init_device_mesh("cpu", (WORLD,)))
        host = _host(model.embed, dist.group.WORLD)

        # without the zero-weight dependency, rank 0 would skip the embedding's gradient reduction and stall rank 1
        (_loss(model, _input_embeds(host, rank, packed)) * WORLD).backward()

        torch.testing.assert_close(model.embed.weight.grad.full_tensor(), reference.embed.weight.grad)
        torch.testing.assert_close(model.proj.weight.grad.full_tensor(), reference.proj.weight.grad)
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
@pytest.mark.parametrize("packed", [False, True], ids=["dense", "packed"])
def test_a_rank_with_only_audio_still_joins_the_embedding_gradient_reduction(packed, speechlm2_cpu_mp_start_method):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.start_processes(
        _run_audio_only_rank, args=(port, packed), nprocs=WORLD, join=True, start_method=speechlm2_cpu_mp_start_method
    )


def _run_tensor_parallel(rank, port, style):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import Replicate
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2 * WORLD)
    try:
        expected_embed, expected_proj = _reference_grads()
        torch.manual_seed(0)
        model = _TinyLLM()
        mesh = init_device_mesh("cpu", (WORLD, 2), mesh_dim_names=("dp", "tp"))
        plan = RowwiseParallel(input_layouts=Replicate()) if style == "rowwise" else ColwiseParallel()
        parallelize_module(model, mesh["tp"], {"embed": plan})
        fully_shard(model, mesh=mesh["dp"])
        host = _host(model.embed, mesh["dp"].get_group())
        dp_rank = mesh["dp"].get_local_rank()

        # the two tensor-parallel ranks of a data-parallel rank embed the same tokens
        (_loss(model, host._embed_tokens(_ids(dp_rank))) * WORLD).backward()

        torch.testing.assert_close(model.embed.weight.grad.full_tensor(), expected_embed)
        torch.testing.assert_close(model.proj.weight.grad.full_tensor(), expected_proj)
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
@pytest.mark.parametrize("style", ["rowwise", "colwise"])
def test_embedding_gradient_with_tensor_parallelism(style, speechlm2_cpu_mp_start_method):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.start_processes(
        _run_tensor_parallel,
        args=(port, style),
        nprocs=2 * WORLD,
        join=True,
        start_method=speechlm2_cpu_mp_start_method,
    )


def _run_mismatched_mesh(rank, port):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Replicate, distribute_tensor

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=1)
    try:
        # a weight whose mesh does not match the data-parallel ranks, e.g. sharded for tensor parallelism
        mesh = init_device_mesh("cpu", (1,))
        weight = torch.nn.Parameter(distribute_tensor(torch.randn(VOCAB, HIDDEN), mesh, [Replicate()]))
        two_ranks = SimpleNamespace(size=lambda: 2)
        host = _host(SimpleNamespace(weight=weight), two_ranks)

        with pytest.raises(NotImplementedError, match="sharded over all data-parallel ranks"):
            host._embed_tokens(_ids(0))
        # a frozen embedding or a forward without gradients needs no reduction
        with torch.no_grad():
            assert host._embed_tokens(_ids(0)).shape == (1, 3, HIDDEN)
        weight.requires_grad_(False)
        assert host._embed_tokens(_ids(0)).shape == (1, 3, HIDDEN)
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
def test_trainable_embedding_with_a_mismatched_mesh_raises(speechlm2_cpu_mp_start_method):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.start_processes(
        _run_mismatched_mesh, args=(port,), nprocs=1, join=True, start_method=speechlm2_cpu_mp_start_method
    )
