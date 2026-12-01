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
"""
Measure ``dp_balanced_packing`` against ordinary packed sampling on the same input and hard caps.

For every data-parallel world size and mode, the script builds one Lhotse dataloader per rank through
``get_lhotse_dataloader_from_config`` (indexed JSONL input, ``num_workers=0``) and reports:

* ``retained``: examples emitted in the steps that every rank reaches, out of the input. Ranks of ordinary packing
  may end at different steps; synchronous training stops at the shortest rank, so only those steps count.
* ``sampler ms/step``: measured wall time per step of one rank's dataloader iteration (sampling and collation).
  With DP-balanced packing every rank packs the whole global step, so this grows with the world size.
* ``compute s`` and ``tokens/s``: measured CPU wall time of one transformer layer (causal attention per document and
  an MLP over all tokens) on every rank's batch. A step lasts as long as its slowest rank, so ``compute s`` sums the
  per-step maximum, and ``tokens/s`` divides the retained tokens by it plus the sampler time.
* ``rank imbalance``: the mean over steps of the slowest rank's compute time divided by the mean rank's.

The ranks run one after another in this process, so the numbers measure the per-rank work, not a distributed run
or GPU kernels. ``--dp-balance-quadratic-factor`` defaults to the ratio of per-token MLP work to per-token-pair
attention work of the measured layer, which is what the balancing cost ``n + n^2 / q`` assumes.

Example::

    python scripts/dataloading/benchmark_dp_balanced_packing.py --world-sizes 2 8 --num-examples 4000
"""

import argparse
import json
import math
import random
import tempfile
import time
from pathlib import Path

import torch
from lhotse import CutSet
from lhotse.dataset.iterable_dataset import IdentityDataset
from lhotse.indexing import create_jsonl_index
from lhotse.testing.dummies import dummy_cut

from nemo.collections.common.data.lhotse.dataloader import get_lhotse_dataloader_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--world-sizes", type=int, nargs="+", default=[2, 8])
    parser.add_argument("--num-examples", type=int, default=4000)
    parser.add_argument("--batch-tokens", type=int, default=4096)
    parser.add_argument("--long-fraction", type=float, default=0.05, help="Fraction of long documents.")
    parser.add_argument("--dp-balance-quadratic-factor", type=float, default=None)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=None, help="Measure the layer on at most this many steps.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, default=None, help="Also write the rows to this JSON file.")
    args = parser.parse_args()
    rows = run_benchmark(
        world_sizes=args.world_sizes,
        num_examples=args.num_examples,
        batch_tokens=args.batch_tokens,
        long_fraction=args.long_fraction,
        quadratic_factor=args.dp_balance_quadratic_factor,
        hidden=args.hidden,
        heads=args.heads,
        max_steps=args.max_steps,
        threads=args.threads,
        seed=args.seed,
    )
    print(format_rows(rows))
    if args.json is not None:
        args.json.write_text(json.dumps(rows, indent=2))


def run_benchmark(
    world_sizes,
    num_examples: int,
    batch_tokens: int,
    long_fraction: float = 0.05,
    quadratic_factor: float | None = None,
    hidden: int = 512,
    heads: int = 8,
    max_steps: int | None = None,
    threads: int = 4,
    seed: int = 0,
) -> list[dict]:
    """Return one result row per world size and mode (off, token-balanced, cost-balanced)."""
    torch.set_num_threads(threads)
    if quadratic_factor is None:
        # MLP multiply-adds per token (8 * hidden^2) over causal attention multiply-adds per token pair (~hidden).
        quadratic_factor = 8.0 * hidden
    layer = _Layer(batch_tokens, hidden, heads, seed)
    modes = [("off", False, None), ("dp, tokens", True, None), (f"dp, q={quadratic_factor:g}", True, quadratic_factor)]
    rows = []
    with tempfile.TemporaryDirectory() as workdir:
        cuts_path = _write_input(Path(workdir), num_examples, batch_tokens, long_fraction, seed)
        for world in world_sizes:
            for name, balanced, factor in modes:
                config = _config(cuts_path, batch_tokens, seed, balanced, factor)
                rows.append(_measure(config, world, name, num_examples, layer, max_steps))
    return rows


def format_rows(rows: list[dict]) -> str:
    """Format the result rows as a Markdown table."""
    header = "| world | mode | steps | retained | sampler ms/step | compute s | tokens/s | rank imbalance |"
    lines = [header, "|" + "---|" * 8]
    for r in rows:
        lines.append(
            f"| {r['world']} | {r['mode']} | {r['steps']} | {r['retained']}/{r['examples']} | "
            f"{1000 * r['sampler_s_per_step']:.2f} | {r['compute_s']:.2f} | {r['tokens_per_s']:.0f} | "
            f"{r['rank_imbalance']:.3f} |"
        )
    return "\n".join(lines)


class _Layer:
    """One pre-allocated transformer layer: causal attention per document, then an MLP over all tokens."""

    def __init__(self, max_tokens: int, hidden: int, heads: int, seed: int):
        generator = torch.Generator().manual_seed(seed)
        self.heads, self.head_dim = heads, hidden // heads
        self.qkv = torch.randn(3, heads, max_tokens, self.head_dim, generator=generator)
        self.x = torch.randn(max_tokens, hidden, generator=generator)
        self.w1 = torch.randn(hidden, 4 * hidden, generator=generator) / math.sqrt(hidden)
        self.w2 = torch.randn(4 * hidden, hidden, generator=generator) / math.sqrt(4 * hidden)
        self([max_tokens // 2, max_tokens // 4])  # warm-up

    @torch.inference_mode()
    def __call__(self, lengths: list[int]) -> float:
        start = time.perf_counter()
        for n in lengths:
            q, k, v = (t[:, :n].unsqueeze(0) for t in self.qkv)
            torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.nn.functional.gelu(self.x[: sum(lengths)] @ self.w1) @ self.w2
        return time.perf_counter() - start


def _write_input(workdir: Path, num_examples: int, batch_tokens: int, long_fraction: float, seed: int) -> str:
    # One token per second of a dummy cut: mostly short documents and a few long ones.
    rng = random.Random(seed)
    lengths = [
        (
            rng.randint(batch_tokens // 3, batch_tokens)
            if rng.random() < long_fraction
            else rng.randint(16, min(512, batch_tokens // 4))
        )
        for _ in range(num_examples)
    ]
    path = workdir / "cuts.jsonl"
    CutSet.from_cuts(dummy_cut(i, duration=float(n)) for i, n in enumerate(lengths)).to_file(path)
    create_jsonl_index(path)
    return str(path)


def _config(cuts_path: str, batch_tokens: int, seed: int, balanced: bool, factor: float | None) -> dict:
    return {
        "cuts_path": cuts_path,
        "indexed": True,
        "force_finite": True,
        "force_iterable_dataset": True,
        "num_workers": 0,
        "seed": seed,
        "shard_seed": seed,
        "use_multimodal_sampling": True,
        "pretokenize": False,
        "batch_tokens": batch_tokens,
        "token_equivalent_duration": 1.0,
        "audio_token_estimator": {
            "preprocessor": {"n_fft": 16000, "hop_length": 16000, "stft_pad_amount": 8000},
            "subsampling": [],
        },
        "use_packed_sequence_sampling": True,
        "use_bucketing": False,
        "measure_total_length": False,
        "packing_buffer_size": 1024,
        "dp_balanced_packing": balanced,
        "dp_balance_quadratic_factor": factor,
    }


def _measure(config: dict, world: int, mode: str, examples: int, layer: _Layer, max_steps: int | None) -> dict:
    streams, sampler_seconds = [], []
    for rank in range(world):
        loader = get_lhotse_dataloader_from_config(
            dict(config), global_rank=rank, world_size=world, dataset=IdentityDataset(), tokenizer=object()
        )
        start = time.perf_counter()
        streams.append([[int(cut.duration) for cut in batch] for batch in loader])
        sampler_seconds.append(time.perf_counter() - start)
    steps = min(len(stream) for stream in streams)
    measured = steps if max_steps is None else min(steps, max_steps)
    compute, ratios = 0.0, []
    for step in range(measured):
        times = [layer(stream[step]) for stream in streams]
        compute += max(times)
        ratios.append(max(times) / (sum(times) / len(times)))
    tokens = sum(sum(stream[step]) for stream in streams for step in range(measured))
    sampler_per_step = sum(s / max(len(stream), 1) for s, stream in zip(sampler_seconds, streams)) / world
    return {
        "world": world,
        "mode": mode,
        "steps": steps,
        "examples": examples,
        "retained": sum(len(stream[step]) for stream in streams for step in range(steps)),
        "sampler_s_per_step": sampler_per_step,
        "compute_s": compute,
        "tokens_per_s": tokens / (compute + sampler_per_step * measured) if measured else 0.0,
        "rank_imbalance": sum(ratios) / len(ratios) if ratios else 0.0,
    }


if __name__ == "__main__":
    main()
