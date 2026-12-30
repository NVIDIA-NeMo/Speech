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
"""Consolidate per-rank validator JSONLs and emit PASS/FAIL on Q1..Q5.

Layout the per-rank entry writes:

    {output_dir}/
        baseline/run0/rank_NNN.jsonl
        baseline/run0/state_rank_NNN.pt
        baseline/run0/throughput_rank_NNN.json
        baseline/run1/rank_NNN.jsonl            # if --num-determinism-runs >= 2
        resumed/run0/rank_NNN.jsonl             # phase=resumed
        groundtruth/cuts.jsonl                  # phase=groundtruth (single-rank)
        pre_validation.json                     # written by pre_validation.py

This module is the post-iteration aggregator. Exit code: 0 if all checks
pass, 1 if any check fails, 2 if there's a structural problem
(no JSONLs, missing groundtruth, etc.).
"""

import json
import logging
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import click

LOG = logging.getLogger(__name__)


PASS = "PASS"
FAIL = "FAIL"
WARN = "WARN"
SKIP = "SKIP"


@dataclass
class QResult:
    q_id: str
    status: str
    tag: str | None = None
    detail: str = ""
    extra: dict = field(default_factory=dict)


@dataclass
class ValidationReport:
    questions: list[QResult]
    throughput: dict

    def to_dict(self):
        return {
            "questions": {
                q.q_id: {"status": q.status, "tag": q.tag, "detail": q.detail, **q.extra} for q in self.questions
            },
            "throughput": self.throughput,
        }

    @property
    def all_passed(self) -> bool:
        return all(q.status != FAIL for q in self.questions)


# --------------------------------------------------------------------------- #
# Public API.
# --------------------------------------------------------------------------- #


def consolidate(output_dir: Path, *, checkpoint_at: int, num_determinism_runs: int) -> ValidationReport:
    """Read every artifact under ``output_dir`` and produce a ValidationReport."""
    baseline = _load_phase(output_dir / "baseline" / "run0")
    groundtruth = output_dir / "groundtruth" / "cuts.jsonl"
    if baseline and baseline[0].get("finite_epoch"):
        questions = _check_finite_epoch(baseline, groundtruth)
    else:
        questions = [
            _q1_no_duplication(baseline),
            _q2_no_skipping(baseline, groundtruth),
            _q3_partition_correctness(baseline),
        ]
    questions.append(
        _q4_exact_resume(
            baseline,
            _load_phase(output_dir / "resumed" / "run0"),
            checkpoint_at=checkpoint_at,
        )
    )
    if num_determinism_runs >= 2:
        run1 = _load_phase(output_dir / "baseline" / "run1")
        questions.append(_q5_determinism(baseline, run1))
    else:
        questions.append(QResult("Q5", SKIP, detail="num_determinism_runs < 2"))

    throughput = _collect_throughput(output_dir / "baseline" / "run0")
    return ValidationReport(questions=questions, throughput=throughput)


# --------------------------------------------------------------------------- #
# Question implementations.
# --------------------------------------------------------------------------- #


def _check_finite_epoch(rows: list[dict], groundtruth: Path) -> list[QResult]:
    """A row may be scheduled on multiple ranks or more than once per epoch."""
    if groundtruth.exists():
        with groundtruth.open() as stream:
            expected = Counter(cut for line in stream for cut in json.loads(line)["cut_ids"])
        actual = Counter(cut for row in rows for cut in row["cut_ids"])
        extra = (actual - expected).total()
        missing = (expected - actual).total()
        q1 = QResult("Q1", FAIL if extra else PASS, detail=f"{extra} excess visits")
        q2 = QResult("Q2", FAIL if missing else PASS, detail=f"{missing} missing visits")
    else:
        q1, q2 = (QResult(q, SKIP, detail="finite visit counts require groundtruth") for q in ("Q1", "Q2"))

    world = rows[0]["world_size"]
    steps = max(row["step"] for row in rows) + 1
    cells = {(row["rank"], row["step"]) for row in rows}
    synced = len(rows) == len(cells) == world * steps and all(
        row["world_size"] == world and 0 <= row["rank"] < world and row["step"] >= 0 for row in rows
    )
    q3 = QResult(
        "Q3", PASS if synced else FAIL, detail=f"expected one batch per rank for {world} ranks and {steps} steps"
    )
    return [q1, q2, q3]


def _q1_no_duplication(rows: list[dict]) -> QResult:
    """Q1: no validation identity appears twice within phase 1. Tag ``partition-rank-leak``
    if cross-rank, ``partition-worker-leak`` if within one rank."""
    if not rows:
        return QResult("Q1", SKIP, detail="no baseline rows loaded")
    # Map cut_id -> set of (rank, worker) tuples that saw it.
    sightings: dict[str, set[tuple[int, int]]] = defaultdict(set)
    occurrences: Counter[str] = Counter()
    for r in rows:
        for cid in r["cut_ids"]:
            sightings[cid].add((r["rank"], r["worker_id"]))
            occurrences[cid] += 1
    dup_cross_rank: list[str] = []
    dup_within_rank: list[str] = []
    dup_within_worker: list[str] = []
    for cid, seen in sightings.items():
        if len(seen) == 1:
            if occurrences[cid] > 1:
                dup_within_worker.append(cid)
            continue
        ranks = {rank for rank, _ in seen}
        if len(ranks) > 1:
            dup_cross_rank.append(cid)
        else:
            dup_within_rank.append(cid)
    if dup_cross_rank:
        return QResult(
            "Q1",
            FAIL,
            tag="partition-rank-leak",
            detail=f"{len(dup_cross_rank)} validation identity/identities appeared on multiple ranks",
            extra={"examples": dup_cross_rank[:5]},
        )
    if dup_within_rank:
        return QResult(
            "Q1",
            FAIL,
            tag="partition-worker-leak",
            detail=f"{len(dup_within_rank)} validation identity/identities seen by multiple workers within one rank",
            extra={"examples": dup_within_rank[:5]},
        )
    if dup_within_worker:
        return QResult(
            "Q1",
            FAIL,
            tag="duplicate-within-worker",
            detail=f"{len(dup_within_worker)} validation identity/identities repeated within one rank/worker",
            extra={"examples": dup_within_worker[:5]},
        )
    return QResult("Q1", PASS, detail=f"{len(sightings)} distinct cuts, no duplicates")


def _q2_no_skipping(rows: list[dict], groundtruth_path: Path) -> QResult:
    """Q2: yielded ID set equals the ground-truth set (force_finite mode)."""
    if not rows:
        return QResult("Q2", SKIP, detail="no baseline rows loaded")
    if not groundtruth_path.exists():
        return QResult("Q2", SKIP, detail=f"groundtruth file missing: {groundtruth_path}")
    expected: set[str] = set()
    with open(groundtruth_path) as f:
        for line in f:
            obj = json.loads(line)
            expected.update(obj.get("cut_ids", []))
    yielded: set[str] = set()
    for r in rows:
        yielded.update(r["cut_ids"])
    missing = expected - yielded
    unexpected = yielded - expected
    if missing:
        return QResult(
            "Q2",
            FAIL,
            tag="skip",
            detail=f"{len(missing)} of {len(expected)} expected validation identities never yielded",
            extra={"missing_examples": list(missing)[:5], "unexpected_count": len(unexpected)},
        )
    if unexpected:
        return QResult(
            "Q2",
            FAIL,
            tag="id-collision",
            detail=f"{len(unexpected)} validation identities yielded but not in ground truth",
            extra={"unexpected_examples": list(unexpected)[:5]},
        )
    return QResult("Q2", PASS, detail=f"yielded ({len(yielded)}) == ground truth ({len(expected)})")


def _q3_partition_correctness(rows: list[dict]) -> QResult:
    """Q3: per-rank cut sets are pairwise disjoint."""
    if not rows:
        return QResult("Q3", SKIP, detail="no baseline rows loaded")
    per_rank: dict[int, set[str]] = defaultdict(set)
    for r in rows:
        per_rank[r["rank"]].update(r["cut_ids"])
    grand_union = set()
    for s in per_rank.values():
        grand_union.update(s)
    sum_distinct = sum(len(s) for s in per_rank.values())
    if sum_distinct == len(grand_union):
        return QResult("Q3", PASS, detail=f"{len(per_rank)} ranks, |union|={len(grand_union)}")
    overlap = sum_distinct - len(grand_union)
    # Detect broadcast vs partial overlap.
    n_ranks = max(len(per_rank), 1)
    ratio = sum_distinct / max(len(grand_union), 1)
    tag = "partition-rank-leak"
    if ratio >= n_ranks - 0.5:
        detail = (
            f"FULL BROADCAST: each validation identity appears on ~{ratio:.1f}/{n_ranks} ranks " f"(overlap={overlap})"
        )
    else:
        detail = (
            f"PARTIAL OVERLAP: per-rank distinct sums to {sum_distinct} but |union|={len(grand_union)} "
            f"(overlap={overlap})"
        )
    return QResult("Q3", FAIL, tag=tag, detail=detail)


def _q4_exact_resume(baseline: list[dict], resumed: list[dict], *, checkpoint_at: int) -> QResult:
    """Q4: ordered per-(rank, step) cut IDs exactly match the baseline tail.

    The validator saves ``state_dict()`` AFTER yielding baseline step
    ``checkpoint_at``; StatefulDataLoader's state points at the NEXT
    element, so resumed[0] should equal baseline[checkpoint_at + 1].

    Coverage must also be exact: missing or extra resumed cells fail even when
    every cell in the overlapping window matches."""
    base_by_key = {(r["rank"], r["step"]): list(r["cut_ids"]) for r in baseline}
    res_by_key = {(r["rank"], r["step"]): list(r["cut_ids"]) for r in resumed}
    expected_resumed = {
        (rank, baseline_step - checkpoint_at - 1): cut_ids
        for (rank, baseline_step), cut_ids in base_by_key.items()
        if baseline_step > checkpoint_at
    }
    missing_keys = sorted(expected_resumed.keys() - res_by_key.keys())
    extra_keys = sorted(res_by_key.keys() - expected_resumed.keys())
    if missing_keys or extra_keys:
        return QResult(
            "Q4",
            FAIL,
            tag="resume-length-mismatch",
            detail=(
                "resumed coverage does not exactly match the baseline tail: "
                f"{len(missing_keys)} missing, {len(extra_keys)} extra cell(s)"
            ),
            extra={
                "expected_cells": len(expected_resumed),
                "resumed_cells": len(res_by_key),
                "missing_examples": missing_keys[:5],
                "extra_examples": extra_keys[:5],
            },
        )
    divergences: list[dict] = []
    for (rank, resumed_step), expected_cut_ids in sorted(expected_resumed.items()):
        actual_cut_ids = res_by_key[(rank, resumed_step)]
        if expected_cut_ids != actual_cut_ids:
            divergences.append(
                {
                    "rank": rank,
                    "step": resumed_step,
                    "baseline_step": resumed_step + checkpoint_at + 1,
                    "expected_cut_ids": expected_cut_ids[:5],
                    "actual_cut_ids": actual_cut_ids[:5],
                }
            )
    if divergences:
        return QResult(
            "Q4",
            FAIL,
            tag="resume-rng-divergence",
            detail=f"{len(divergences)}/{len(expected_resumed)} cell(s) diverge after resume",
            extra={"examples": divergences[:5]},
        )
    return QResult(
        "Q4",
        PASS,
        detail=f"{len(expected_resumed)} cell(s) exactly match the ordered baseline tail",
    )


def _q5_determinism(run0: list[dict], run1: list[dict]) -> QResult:
    """Q5: independent baseline runs produce identical ordered batches."""
    if not run1:
        return QResult("Q5", SKIP, detail="run1 missing")
    a = {(r["rank"], r["step"]): list(r["cut_ids"]) for r in run0}
    b = {(r["rank"], r["step"]): list(r["cut_ids"]) for r in run1}
    if a.keys() != b.keys():
        only_a = list(a.keys() - b.keys())[:3]
        only_b = list(b.keys() - a.keys())[:3]
        return QResult(
            "Q5",
            FAIL,
            tag="non-determinism",
            detail="run0/run1 step coverage differs",
            extra={"only_in_run0": only_a, "only_in_run1": only_b},
        )
    divergences: list[dict] = []
    for k, va in a.items():
        vb = b[k]
        if va != vb:
            divergences.append({"rank": k[0], "step": k[1], "run0_cut_ids": va[:5], "run1_cut_ids": vb[:5]})
    if divergences:
        return QResult(
            "Q5",
            FAIL,
            tag="non-determinism",
            detail=f"{len(divergences)} cell(s) differ between determinism runs",
            extra={"examples": divergences[:5]},
        )
    return QResult("Q5", PASS, detail="run0 == run1 across all (rank, step) cells")


# --------------------------------------------------------------------------- #
# Throughput summary (v1 minimal: t_total only).
# --------------------------------------------------------------------------- #


def _collect_throughput(run_dir: Path) -> dict:
    files = sorted(run_dir.glob("throughput_rank_*.json"))
    if not files:
        return {"available": False}
    aggregates = [json.loads(f.read_text()) for f in files]
    p50s = [a["p50_ms"] for a in aggregates if a.get("p50_ms") is not None]
    p95s = [a["p95_ms"] for a in aggregates if a.get("p95_ms") is not None]
    num_workers = aggregates[0].get("num_workers")
    p50 = statistics.median(p50s) if p50s else None
    p95 = max(p95s) if p95s else None
    out = {
        "available": True,
        "num_workers": num_workers,
        "num_ranks": len(aggregates),
        "p50_ms_median": p50,
        "p95_ms_max": p95,
        "batches_per_s_per_rank": (1000.0 / p50) if p50 else None,
        "t_first_batch_ms_max": max((a.get("t_first_batch_ms") or 0) for a in aggregates) or None,
    }
    if p50 and num_workers:
        out["t_gpu_min_for_overlap_ms"] = p50 / num_workers
    return out


# --------------------------------------------------------------------------- #
# IO helpers.
# --------------------------------------------------------------------------- #


def _load_phase(phase_dir: Path) -> list[dict]:
    """Load every ``rank_*.jsonl`` under ``phase_dir`` into a flat list of rows."""
    if not phase_dir.exists():
        return []
    rows: list[dict] = []
    for f in sorted(phase_dir.glob("rank_*.jsonl")):
        with open(f) as fp:
            for line in fp:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


# --------------------------------------------------------------------------- #
# CLI.
# --------------------------------------------------------------------------- #


@click.command(help=__doc__)
@click.option(
    "--output-dir", required=True, type=click.Path(exists=True), help="Directory written by validate_dataloader.py."
)
@click.option(
    "--checkpoint-at",
    type=int,
    default=0,
    show_default=True,
    help="Step index at which the baseline saved state. Must match the baseline run.",
)
@click.option(
    "--num-determinism-runs",
    type=int,
    default=1,
    show_default=True,
    help="If >= 2, compares baseline/run0 vs baseline/run1 for Q5.",
)
@click.option("-v", "--verbose", is_flag=True, default=False)
def cli(output_dir: str, checkpoint_at: int, num_determinism_runs: int, verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="[%(asctime)s %(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    out_dir = Path(output_dir)
    report = consolidate(out_dir, checkpoint_at=checkpoint_at, num_determinism_runs=num_determinism_runs)

    print(f"\n=== validation report ({len(report.questions)} questions) ===")
    for q in report.questions:
        marker = {PASS: "  PASS", WARN: "  WARN", FAIL: "  FAIL", SKIP: "  skip"}[q.status]
        tag = f" [{q.tag}]" if q.tag else ""
        print(f"{marker}  {q.q_id}{tag}: {q.detail}")
    if report.throughput.get("available"):
        t = report.throughput
        print(
            f"\nthroughput: p50={t['p50_ms_median']:.1f}ms p95={t['p95_ms_max']:.1f}ms "
            f"=> {t['batches_per_s_per_rank']:.2f} batches/s/rank "
            f"(num_workers={t['num_workers']}, T_gpu_min={t.get('t_gpu_min_for_overlap_ms', 0):.1f}ms)"
        )
    else:
        print("\nthroughput: <not collected>")
    (out_dir / "validation_report.json").write_text(json.dumps(report.to_dict(), indent=2))
    print(f"wrote {out_dir / 'validation_report.json'}")
    sys.exit(0 if report.all_passed else 1)


if __name__ == "__main__":
    cli()
