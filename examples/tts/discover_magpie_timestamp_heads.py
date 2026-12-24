# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score and select backbone heads for EasyMagpie v2 timestamps."""

import argparse
import json

import lightning.pytorch as pl
import torch
from omegaconf import OmegaConf, open_dict

from nemo.collections.tts.models.nemotron_tts.v2.composed_timestamp_model import (
    PHONEME_AUDIO,
    TEXT_PHONEME,
    ComposedTimestampModel,
    TimestampHeadDiscovery,
)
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
    for source in ("text", "audio"):
        groups = parser.add_mutually_exclusive_group(required=True)
        groups.add_argument(f"--{source}-head-count", type=positive_int)
        groups.add_argument(f"--{source}-heads", type=_head_pairs)
    parser.add_argument("--batches-per-phase", type=positive_int, default=16)
    parser.add_argument("--min-turns", type=positive_int, default=16)
    return parse_checkpoint_args(parser, argv)


class SaveDiscoveredHeads(pl.Callback):
    def __init__(self, path, validation_ds, batches_per_phase):
        self.path = path
        self.validation_ds = validation_ds
        self.batches_per_phase = batches_per_phase

    def on_predict_end(self, trainer, model):
        # Spawned workers own the predictions and must publish the result before they exit.
        missing = {TEXT_PHONEME, PHONEME_AUDIO}.difference(model.alignment_heads)
        if missing:
            raise RuntimeError(
                f"Discovery did not select {', '.join(sorted(missing))}. "
                f"Provide at least {2 * self.batches_per_phase} batches on each rank."
            )
        selected = {phase: [list(pair) for pair in pairs] for phase, pairs in model.alignment_heads.items()}
        with open_dict(model.cfg):
            model.cfg.validation_ds = self.validation_ds
            model.cfg.target = f"{ComposedTimestampModel.__module__}.{ComposedTimestampModel.__name__}"
            model.cfg.composed_timestamps = OmegaConf.merge(
                model.cfg.composed_timestamps, {"alignment_heads": selected}
            )
        model.readout = model.make_readout(selected[PHONEME_AUDIO])
        save_checkpoint(trainer, model, self.path)
        if trainer.is_global_zero:
            print(json.dumps({"alignment_heads": selected}, indent=2))


def main(argv=None):
    args, overrides = parse_args(argv)
    torch.multiprocessing.set_start_method("spawn", force=True)
    pl.seed_everything(args.seed, workers=True)
    cfg = load_checkpoint_config(args.checkpoint, overrides.get("model", {}))
    trainer_cfg = OmegaConf.merge(
        dict(
            devices=1,
            precision="bf16-mixed",
            use_distributed_sampler=False,
            enable_checkpointing=False,
            logger=False,
        ),
        overrides.get("trainer", {}),
        {"limit_predict_batches": 2 * args.batches_per_phase},
    )
    callback = SaveDiscoveredHeads(args.output, cfg.get("validation_ds"), args.batches_per_phase)
    trainer = pl.Trainer(**trainer_cfg, callbacks=[callback])
    with open_dict(cfg):
        cfg.validation_ds = None
        cfg.composed_timestamps = cfg.get("composed_timestamps", {})
    model = restore_checkpoint(TimestampHeadDiscovery, args.checkpoint, cfg, trainer, omit_readout=True)
    choices = {
        TEXT_PHONEME: args.text_heads or args.text_head_count,
        PHONEME_AUDIO: args.audio_heads or args.audio_head_count,
    }
    for phase, choice in choices.items():
        if isinstance(choice, int):
            if choice > len(model.candidate_heads):
                raise ValueError(f"{phase} head count exceeds the {len(model.candidate_heads)} candidate heads.")
        elif len(set(choice)) != len(choice) or not set(choice).issubset(model.candidate_heads):
            raise ValueError(f"{phase} needs distinct layer:head pairs from the checkpoint's attention layers.")
    model.configure_discovery(choices, args.batches_per_phase, args.min_turns)
    previous_output = args.output.stat().st_ino if args.output.exists() else None
    trainer.predict(model, return_predictions=False)
    if not args.output.is_file() or args.output.stat().st_ino == previous_output:
        raise RuntimeError("Discovery did not publish a checkpoint. Check that the input has enough batches.")


def _head_pairs(value):
    try:
        pairs = [tuple(map(int, pair.split(":"))) for pair in value.split(",")]
        if any(len(pair) != 2 for pair in pairs):
            raise ValueError
        return pairs
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected comma-separated layer:head pairs, for example 5:5,5:7.") from error


if __name__ == "__main__":
    main()
