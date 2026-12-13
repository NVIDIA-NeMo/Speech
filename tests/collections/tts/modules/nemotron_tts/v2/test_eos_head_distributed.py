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

"""Two CPU ranks exercise EOS masking, backward and count reductions, not throughput."""

import importlib.util
import json
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

_PATH = Path(__file__).resolve().parents[6] / 'nemo/collections/tts/modules/nemotron_tts/v2/eos_head.py'
_SPEC = importlib.util.spec_from_file_location('nemotron_tts_eos_head_distributed', _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
EOSHead = _MODULE.EOSHead
compute_eos_head_loss = _MODULE.compute_eos_head_loss

_METRIC_KEYS = (
    'loss_sum',
    'positive_loss_sum',
    'negative_loss_sum',
    'valid_frames',
    'positive_frames',
    'negative_frames',
    'true_positives',
    'false_positives',
    'false_negatives',
)


@pytest.mark.unit
@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason='CPU Gloo is unavailable')
def test_two_rank_all_ignored_backward_and_global_metrics(tmp_path):
    """One all-ignored rank must participate in two consecutive DDP backwards."""
    report_path = tmp_path / 'ddp_eos_result.json'
    mp.spawn(
        _run_two_rank,
        args=(str(tmp_path / 'gloo_store'), str(report_path)),
        nprocs=2,
        join=True,
    )
    report = json.loads(report_path.read_text())
    assert report['world_size'] == 2
    assert report['iterations'] == 2
    assert report['backend'] == 'gloo'
    assert report['all_ignored_rank'] == 1
    for iteration in report['results']:
        assert iteration['valid_frames'] == 5
        assert iteration['true_positives'] == 1
        assert iteration['false_positives'] == 2
        assert iteration['false_negatives'] == 1
        assert iteration['precision'] == pytest.approx(1 / 3)
        assert iteration['recall'] == pytest.approx(1 / 2)
        assert iteration['f1'] == pytest.approx(0.4)


def _run_two_rank(rank, store_path, report_path):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    store = dist.FileStore(store_path, 2)
    store.set_timeout(timedelta(seconds=60))
    dist.init_process_group(backend='gloo', store=store, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        head = EOSHead(4, hidden_dim=3, initial_probability=0.5)
        with torch.no_grad():
            head.projection[0].weight.copy_(torch.eye(3, 4))
            head.projection[0].bias.zero_()
            head.projection[-1].weight.copy_(torch.tensor([[1.0, 0.0, 0.0]]))
            head.projection[-1].bias.zero_()
        model = torch.nn.parallel.DistributedDataParallel(head, find_unused_parameters=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
        valid_hidden = torch.tensor(
            [
                [[2.0, 0.0, -1.0, -1.0], [3.0, -1.0, 0.0, -2.0], [0.0, 1.0, 2.0, -3.0]],
                [[-3.0, 0.0, 1.0, 2.0], [-2.0, 2.0, 1.0, -1.0], [1.0, -1.0, 0.0, 0.0]],
            ]
        )
        valid_targets = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        valid_mask = torch.tensor([[True, True, False], [True, True, True]])
        positive_weight = 3.0  # Fixed across ranks and iterations, never estimated per rank.
        results = []
        for iteration in range(2):
            optimizer.zero_grad(set_to_none=True)
            reference = EOSHead(4, hidden_dim=3)
            reference.load_state_dict(model.module.state_dict(), strict=True)
            reference_logits = reference(valid_hidden)
            positive = valid_mask & valid_targets.bool()
            negative = valid_mask & ~valid_targets.bool()
            expected_positive_sum = F.softplus(-reference_logits[positive]).sum()
            expected_negative_sum = F.softplus(reference_logits[negative]).sum()
            expected_sum = positive_weight * expected_positive_sum + expected_negative_sum
            reference_loss = expected_sum / valid_mask.sum()
            reference_loss.backward()

            if rank == 0:
                hidden, targets, mask = valid_hidden, valid_targets, valid_mask
            else:
                hidden = -valid_hidden
                targets = torch.full_like(valid_targets, -100.0)
                mask = torch.zeros_like(valid_mask)
            logits = model(hidden)
            loss, metrics = compute_eos_head_loss(logits, targets, mask, pos_weight=positive_weight)
            if rank == 1:
                assert loss.item() == 0.0
                assert all(value.item() == 0 for value in metrics.values())
            loss.backward()
            # DDP averages rank means: rank1 contributes connected zero, not a
            # second valid batch. This deliberately differs from the global
            # count-weighted diagnostic mean checked below.
            for (_, parameter), (_, expected_parameter) in zip(
                model.module.named_parameters(), reference.named_parameters()
            ):
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
                torch.testing.assert_close(parameter.grad, expected_parameter.grad / 2, rtol=1e-5, atol=2e-7)

            reduced = torch.stack([metrics[key].to(torch.float64) for key in _METRIC_KEYS])
            dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
            global_metrics = dict(zip(_METRIC_KEYS, reduced))
            torch.testing.assert_close(global_metrics['loss_sum'].float(), expected_sum.detach())
            torch.testing.assert_close(global_metrics['positive_loss_sum'].float(), expected_positive_sum.detach())
            torch.testing.assert_close(global_metrics['negative_loss_sum'].float(), expected_negative_sum.detach())
            assert global_metrics['positive_frames'].item() == 2
            assert global_metrics['negative_frames'].item() == 3
            global_loss = global_metrics['loss_sum'] / global_metrics['valid_frames']
            torch.testing.assert_close(global_loss.float(), reference_loss.detach())
            mean_rank_loss = loss.detach().clone()
            dist.all_reduce(mean_rank_loss, op=dist.ReduceOp.SUM)
            mean_rank_loss /= 2
            torch.testing.assert_close(mean_rank_loss, reference_loss.detach() / 2)
            tp = global_metrics['true_positives'].item()
            fp = global_metrics['false_positives'].item()
            fn = global_metrics['false_negatives'].item()
            results.append(
                dict(
                    iteration=iteration,
                    valid_frames=int(global_metrics['valid_frames'].item()),
                    true_positives=int(tp),
                    false_positives=int(fp),
                    false_negatives=int(fn),
                    precision=tp / max(tp + fp, 1),
                    recall=tp / max(tp + fn, 1),
                    f1=2 * tp / max(2 * tp + fp + fn, 1),
                    global_loss=global_loss.item(),
                    mean_rank_loss=mean_rank_loss.item(),
                )
            )
            optimizer.step()
        if rank == 0:
            Path(report_path).write_text(
                json.dumps(dict(world_size=2, iterations=2, backend='gloo', all_ignored_rank=1, results=results))
            )
    finally:
        dist.destroy_process_group()
