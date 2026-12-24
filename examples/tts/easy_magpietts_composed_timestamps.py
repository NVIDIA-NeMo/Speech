# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fit an EasyMagpie v2 timestamp readout on the checkpoint's selected heads."""

from pathlib import Path

import lightning.pytorch as pl
import torch
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf, open_dict

from nemo.collections.tts.models.nemotron_tts.v2.composed_timestamp_model import ComposedTimestampModel
from nemo.collections.tts.parts.utils.magpie_timestamp_checkpoint import (
    checkpoint_parser,
    load_checkpoint_config,
    parse_checkpoint_args,
    positive_int,
    restore_checkpoint,
    save_checkpoint,
)


def parse_args(argv=None):
    parser = checkpoint_parser(__doc__)
    parser.add_argument("--teacher", type=Path, help="Nemotron 3.5 snapshot directory.")
    parser.add_argument(
        "--save-every", type=positive_int, default=1000, help="Updates between saves to the output .nemo."
    )
    return parse_checkpoint_args(parser, argv)


class SaveTimestampCheckpoint(pl.Callback):
    def __init__(self, path, interval):
        self.path = path
        self.interval = interval
        self.last_step = None

    def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
        step = trainer.global_step
        if step and step % self.interval == 0 and step != self.last_step:
            save_checkpoint(trainer, model, self.path)
            self.last_step = step

    def on_train_end(self, trainer, model):
        if trainer.global_step and trainer.global_step != self.last_step:
            save_checkpoint(trainer, model, self.path)

    def on_fit_end(self, trainer, model):
        if trainer.global_step == 0:
            raise RuntimeError("Timestamp fitting finished without a supervised optimizer update.")


def main(argv=None):
    args, overrides = parse_args(argv)
    torch.multiprocessing.set_start_method("spawn", force=True)
    pl.seed_everything(args.seed, workers=True)
    cfg = load_checkpoint_config(args.checkpoint, overrides.get("model", {}), require_heads=True)
    if args.teacher is not None:
        with open_dict(cfg):
            cfg.composed_timestamps = OmegaConf.merge(
                cfg.composed_timestamps, {"teacher": {"snapshot_path": str(args.teacher.resolve())}}
            )
    if not OmegaConf.select(cfg, "composed_timestamps.teacher.snapshot_path"):
        raise ValueError("Provide --teacher with the Nemotron 3.5 snapshot directory.")

    trainer_cfg = OmegaConf.merge(
        dict(
            devices=1,
            max_steps=10000,
            val_check_interval=2000,
            check_val_every_n_epoch=None,
            limit_val_batches=16,
            limit_train_batches=250,
            precision="bf16-mixed",
            use_distributed_sampler=False,
            enable_checkpointing=False,
            log_every_n_steps=10,
        ),
        overrides.get("trainer", {}),
    )
    logger = (
        CSVLogger(save_dir=args.output.parent, name=f"{args.output.stem}_metrics")
        if trainer_cfg.pop("logger", True)
        else False
    )
    trainer = pl.Trainer(
        **trainer_cfg, logger=logger, callbacks=[SaveTimestampCheckpoint(args.output, args.save_every)]
    )
    model = restore_checkpoint(ComposedTimestampModel, args.checkpoint, cfg, trainer)
    trainer.fit(model)


if __name__ == "__main__":
    main()
