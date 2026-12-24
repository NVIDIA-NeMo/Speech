# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evaluate decoded EasyMagpie v2 timestamps on held-out recordings."""

import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path

import lightning.pytorch as pl
import torch
from omegaconf import OmegaConf, open_dict

from nemo.collections.tts.models.nemotron_tts.v2.composed_timestamp_model import ComposedTimestampModel
from nemo.collections.tts.modules.nemotron_tts.v2.nemotron_refined_teacher import NemotronRefinedTimestampAligner
from nemo.collections.tts.modules.nemotron_tts.v2.timestamp_evaluation import (
    evaluate_timestamp_batch,
    summarize_timestamp_evaluation,
)
from nemo.collections.tts.parts.utils.magpie_timestamp_checkpoint import (
    load_checkpoint_config,
    positive_int,
    restore_checkpoint,
)
from nemo.utils import logging


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog="Optional overrides: model.key=value.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, help="Override the Nemotron snapshot stored in the checkpoint.")
    parser.add_argument("--max-batches", type=positive_int, help="Maximum number of batches per validation loader.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args, overrides = parser.parse_known_args(argv)
    if args.checkpoint.suffix != ".nemo":
        parser.error("--checkpoint must be a .nemo file.")
    if any(not arg.startswith("model.") or "=" not in arg for arg in overrides):
        parser.error("Overrides must be model.key=value.")
    model_overrides = OmegaConf.from_dotlist(overrides).get("model", {})
    if "alignment_heads" in model_overrides.get("composed_timestamps", {}):
        parser.error("Alignment heads must come from the checkpoint.")
    return args, model_overrides


def main(argv=None):
    args, model_overrides = parse_args(argv)
    torch.multiprocessing.set_start_method("spawn", force=True)
    pl.seed_everything(args.seed, workers=True)
    cfg = load_checkpoint_config(args.checkpoint, model_overrides, require_heads=True)
    if cfg.get("validation_ds") is None:
        raise ValueError("Configure model.validation_ds with held-out audio for timestamp evaluation.")
    if args.teacher is not None:
        with open_dict(cfg):
            cfg.composed_timestamps = OmegaConf.merge(
                cfg.composed_timestamps, {"teacher": {"snapshot_path": str(args.teacher.resolve())}}
            )
    if not OmegaConf.select(cfg, "composed_timestamps.teacher.snapshot_path"):
        raise ValueError("Provide --teacher with the Nemotron 3.5 snapshot directory.")
    device = torch.device(args.device)
    trainer = pl.Trainer(accelerator=args.device, devices=1, logger=False, enable_checkpointing=False)
    model = restore_checkpoint(ComposedTimestampModel, args.checkpoint, cfg, trainer)
    model.to(device).eval()
    model.setup_multiple_validation_data(val_data_config=cfg.validation_ds)
    loaders = model.val_dataloader()
    if not isinstance(loaders, (list, tuple)):
        loaders = [loaders]
    teacher = NemotronRefinedTimestampAligner(cfg.composed_timestamps.teacher).to(device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "turns.jsonl"
    rejected = Counter()
    with (
        records_path.open("w") as handle,
        torch.no_grad(),
        torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
    ):
        for loader_index, loader in enumerate(loaders):
            for batch_index, batch in enumerate(islice(loader, args.max_batches)):
                batch = model.transfer_batch_to_device(batch, device, loader_index)
                records, skipped = evaluate_timestamp_batch(model, teacher, batch)
                rejected.update(skipped)
                for record in records:
                    handle.write(json.dumps({"loader": loader_index, "batch": batch_index, **record}) + "\n")
                if (batch_index + 1) % 20 == 0:
                    logging.info(f"Timestamp evaluation processed {batch_index + 1} batches in loader {loader_index}.")

    with records_path.open() as handle:
        metrics = summarize_timestamp_evaluation(json.loads(line) for line in handle)
    metrics["prediction_rejections"] = dict(rejected)
    metrics_text = json.dumps(metrics, indent=2)
    (args.output_dir / "metrics.json").write_text(metrics_text + "\n")
    print(metrics_text)
    if not metrics["reference_words"]:
        raise RuntimeError("Timestamp evaluation found zero valid teacher reference intervals.")


if __name__ == "__main__":
    main()
