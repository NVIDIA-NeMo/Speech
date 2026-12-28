# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from nemo.collections.speechlm2.models.salm_automodel import SALMAutomodel
from nemo.collections.speechlm2.parts.document_routing import DocumentRouting
from nemo.collections.speechlm2.parts.packed_sequences import prepare_packed_llm_inputs

loop_schedule = pytest.importorskip("nemo_automodel.components.training.loop_schedule")


class _SwappedRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows):
        return _swap_rows(rows)

    @staticmethod
    def backward(ctx, gradient):
        return _swap_rows(gradient)


class _DestinationPlan:
    def __init__(self, rank):
        self.destination_supervised = 2 * rank

    def move_labels(self, targets):
        return _swap_rows(targets)


class _LoopedDecoder(torch.nn.Module, loop_schedule.LoopScheduled):
    def __init__(self, rank):
        super().__init__()
        self.rank = rank
        self.lm_head = torch.nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.eye(3))
        self.loop_schedule = Mock(return_value=2)
        self.route = False
        self.count_reduced = False
        self.step = None
        self.num_loops = None

    def forward(self, *, inputs_embeds, compute_logits, output_hidden_states, num_loops, **kwargs):
        assert not compute_logits and output_hidden_states
        self.step = kwargs.get("document_routing_step")
        self.num_loops = num_loops
        assert self.count_reduced == (self.step is not None)
        self.count_reduced = False
        if not self.route:
            return {"logits": None, "hidden_states": (inputs_embeds,)}
        return {
            "logits": None,
            "hidden_states": (_SwappedRows.apply(inputs_embeds),),
            "document_routing_plan": _DestinationPlan(self.rank),
        }


def test_stage_uses_real_expanded_lengths_and_shifted_supervision():
    pytest.importorskip("nemo_automodel.components.models.dory.routing")
    packed_kwargs = dict(
        input_ids=torch.tensor([3, 7, 2, 1, 3, 2]),
        text_cu_seqlens=torch.tensor([0, 4, 6]),
        text_embs=None,
        embed_tokens=lambda ids: torch.ones(ids.numel(), 3),
        audio_embs=[torch.ones(2, 3)],
        target_ids=torch.tensor([-100, -100, 2, 1, -100, 2]),
        padding_id=0,
        placeholder_id=7,
        device_mesh=None,
    )
    router = Mock()
    routing = DocumentRouting(router, ExitStack(), None, packed_positions=7)
    inputs = prepare_packed_llm_inputs(**packed_kwargs)
    routing.stage(inputs, step=11, num_loops=2)
    (metadata,) = router.stage.call_args.args
    assert router.stage.call_args.kwargs == {"step": 11, "num_loops": 2}
    assert metadata.lengths == (5, 2)
    assert metadata.supervised_counts == (2, 1)

    padded = prepare_packed_llm_inputs(**packed_kwargs, token_alignment=8)
    DocumentRouting(router, ExitStack(), None, packed_positions=8).stage(padded, step=12, num_loops=2)
    router.stage.assert_called_with(None, step=12, num_loops=2)
    DocumentRouting(router, ExitStack(), None, packed_positions=8).stage(inputs, step=13, num_loops=2)
    router.stage.assert_called_with(None, step=13, num_loops=2)


@pytest.mark.parametrize(
    ("timeout", "expected"),
    [(timedelta(seconds=2), timedelta(seconds=2)), (timedelta(minutes=60), timedelta(minutes=5))],
)
def test_control_groups_use_a_bounded_timeout_and_close_after_router(monkeypatch, timeout, expected):
    routing_module = pytest.importorskip("nemo_automodel.components.models.dory.routing")
    groups = Mock()
    groups.new_group.side_effect = ("admission", "node")

    def gather(output, local, group):
        output[:] = [local] * len(output)

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: [0, 1])
    monkeypatch.setattr(dist, "get_backend", lambda group: "nccl")
    monkeypatch.setattr(dist, "new_group", groups.new_group)
    monkeypatch.setattr(dist, "destroy_process_group", groups.destroy)
    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(routing_module, "PackedDocumentRouter", groups.router)

    routing = DocumentRouting.create("shard", "dp", packed_positions=98304, timeout=timeout)
    routing.close()
    expected_calls = [
        call.new_group(ranks=[0, 1], backend="gloo", timeout=expected),
        call.new_group(ranks=[0, 1], backend="gloo", timeout=expected, use_local_synchronization=True),
        call.router(
            node_group="shard",
            node_control_group="node",
            data_group="dp",
            admission_group="admission",
            packed_positions=98304,
        ),
        call.router().close(),
        call.destroy("node"),
        call.destroy("admission"),
    ]
    assert groups.mock_calls == expected_calls


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_zero_destination_labels_still_complete_backward(tmp_path):
    mp.spawn(_check_training_backward, args=(str(tmp_path / "init"),), nprocs=2, join=True)


def _swap_rows(rows):
    empty = rows[:0]
    outgoing = [empty, rows] if dist.get_rank() == 0 else [rows, empty]
    result = torch.empty_like(rows)
    lengths = [part.shape[0] for part in outgoing]
    dist.all_to_all_single(result, rows.contiguous(), lengths, lengths)
    return result


def _tiny_ce(hidden, targets, weight, *, grad_reduce_group):
    if (targets == -100).all():
        # Deliberately model a kernel returning a zero with no hidden dependency.
        return weight[:0].sum()
    return F.cross_entropy(hidden @ weight.T, targets, reduction="sum", ignore_index=-100)


def _check_training_backward(rank, init_file):
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=f"file://{init_file}", timeout=timedelta(seconds=20)
    )
    try:
        tokenizer = Mock(pad=0)
        with patch("nemo.collections.speechlm2.models.salm_automodel.AutoTokenizer", return_value=tokenizer):
            model = SALMAutomodel({"audio_locator_tag": "<audio>", "pretrained_llm": "unused"})
        model.llm = _LoopedDecoder(rank)
        model.perception = SimpleNamespace(preprocessor=torch.nn.Identity(), encoder=torch.nn.Identity())
        model._fused_linear_cross_entropy = _tiny_ce
        model._get_moe_dp_group = lambda include_cp=True: dist.group.WORLD
        model._log_training_batch_debug = Mock()
        model._record_training_stats = Mock()
        model.log = Mock()
        model.log_dict = Mock()

        def reduce_supervised_tokens(frames, group):
            result = SALMAutomodel._reduce_supervised_tokens(frames, group)
            model.llm.count_reduced = True
            return result

        model._reduce_supervised_tokens = reduce_supervised_tokens
        router = Mock(node_group=SimpleNamespace(rank=lambda: rank, size=lambda: 8))
        targets = torch.tensor([1, 2] if rank == 0 else [-100, -100])
        values = torch.eye(3)[:2] + rank
        reference = values.clone().requires_grad_()
        reference_head = torch.eye(3).requires_grad_()
        reference_loss = F.cross_entropy(reference @ reference_head.T, targets, ignore_index=-100, reduction="sum")
        reference_loss.backward()
        dist.all_reduce(reference_head.grad)

        for routing_enabled, routed in [(False, False), (True, False), (True, True)]:
            model.zero_grad(set_to_none=True)
            model._document_routing = router if routing_enabled else None
            model.llm.route = routed
            model.llm.count_reduced = False
            hidden = values.clone().requires_grad_()
            model.prepare_inputs = lambda batch: {
                "input_embeds": hidden,
                "target_ids": targets,
                "attention_mask": None,
            }
            batch = {"input_ids": torch.tensor([1, 2])}
            with patch("nemo.collections.speechlm2.models.salm_automodel.read_batch", return_value=(batch, 0)):
                result = model.training_step(iter(()))
            assert result["num_frames_global"] == 2
            assert result["num_frames"] == 2 * (1 - rank)
            expected_local_display = result["loss"].detach() / 2
            torch.testing.assert_close(model.log.call_args_list[-1].args[1], expected_local_display)
            assert model.llm.num_loops == 2
            assert model.llm.loop_schedule.call_args.args[1:] == (rank, 8 if routing_enabled else 2)
            if routing_enabled:
                assert model.llm.step == router.stage.call_args.kwargs["step"]
                assert model.llm.num_loops == router.stage.call_args.kwargs["num_loops"]
            result["loss"].backward()
            if hidden.grad is not None or routed:
                torch.testing.assert_close(hidden.grad, reference.grad)
            dist.all_reduce(model.llm.lm_head.weight.grad)
            torch.testing.assert_close(model.llm.lm_head.weight.grad, reference_head.grad)
            global_loss = result["loss"].detach().clone()
            dist.all_reduce(global_loss)
            expected_loss = reference_loss.detach().clone()
            dist.all_reduce(expected_loss)
            torch.testing.assert_close(global_loss, expected_loss)
    finally:
        dist.destroy_process_group()
