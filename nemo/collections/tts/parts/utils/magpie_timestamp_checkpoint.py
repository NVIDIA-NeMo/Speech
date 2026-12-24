# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared checkpoint I/O for EasyMagpie v2 timestamp discovery and fitting."""

import argparse
from pathlib import Path
from uuid import uuid4

import torch
from omegaconf import OmegaConf, open_dict

from nemo.collections.tts.models.nemotron_tts.v2.model import NemotronTTSModel
from nemo.core.connectors.save_restore_connector import SaveRestoreConnector


def checkpoint_parser(description):
    parser = argparse.ArgumentParser(
        description=description, epilog="Optional overrides: model.key=value trainer.key=value."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def parse_checkpoint_args(parser, argv):
    args, overrides = parser.parse_known_args(argv)
    if args.checkpoint.suffix != ".nemo" or args.output.suffix != ".nemo":
        parser.error("--checkpoint and --output must be .nemo files.")
    if any(not arg.startswith(("model.", "trainer.")) or "=" not in arg for arg in overrides):
        parser.error("Overrides must be model.key=value or trainer.key=value.")
    overrides = OmegaConf.from_dotlist(overrides)
    settings = OmegaConf.select(overrides, "model.composed_timestamps")
    if OmegaConf.is_dict(settings) and "alignment_heads" in settings:
        parser.error("Select alignment heads with the discovery script. Training reads them from the checkpoint.")
    args.output = args.output.resolve()
    return args, overrides


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return value


def load_checkpoint_config(checkpoint, model_overrides, *, require_heads=False):
    cfg = NemotronTTSModel.restore_from(str(checkpoint), return_config=True)
    if not cfg.get("phoneme_tokenizer"):
        raise ValueError("Timestamp alignment requires a checkpoint with a phoneme stream.")
    if require_heads and not OmegaConf.select(cfg, "composed_timestamps.alignment_heads"):
        raise ValueError("The checkpoint is missing alignment heads. Run timestamp discovery first.")
    # Use the checkpoint's architecture with explicit data and local asset path overrides.
    model_overrides = OmegaConf.create(model_overrides)
    cfg = OmegaConf.merge(cfg, model_overrides)
    # An explicit validation manifest set selects the held-out datasets for this run.
    if (validation_meta := OmegaConf.select(model_overrides, "validation_ds.dataset.dataset_meta")) is not None:
        with open_dict(cfg.validation_ds.dataset):
            cfg.validation_ds.dataset.dataset_meta = validation_meta
    with open_dict(cfg):
        cfg.partial_phoneme_text_prob = 0.0
        cfg.activation_checkpointing = False
        cfg.run_val_inference = False
        cfg.use_utmos = False
    if (settings := cfg.get("composed_timestamps")) is not None:
        with open_dict(settings):
            settings.pop("discovery", None)
    # Build the native loaders once Lightning has established the process rank.
    for dataset_name in ("train_ds", "validation_ds"):
        if (dataset := cfg.get(dataset_name)) is not None:
            with open_dict(dataset):
                dataset.defer_setup = True
    return cfg


def restore_checkpoint(model_class, checkpoint, cfg, trainer, *, omit_readout=False):
    with open_dict(cfg):
        cfg.target = f"{model_class.__module__}.{model_class.__name__}"
    return model_class.restore_from(
        str(checkpoint),
        override_config_path=cfg,
        map_location=torch.device("cpu"),
        trainer=trainer,
        save_restore_connector=_TimestampCheckpointConnector(omit_readout=omit_readout),
    )


def save_checkpoint(trainer, model, output):
    if trainer.is_global_zero:
        output.parent.mkdir(parents=True, exist_ok=True)
        temp = str(output.with_name(f".{output.stem}-{uuid4().hex}.nemo"))
    else:
        temp = None
    temp = Path(trainer.strategy.broadcast(temp))
    try:
        model.save_to(str(temp))
        if trainer.is_global_zero:
            temp.replace(output)
    finally:
        if trainer.is_global_zero:
            temp.unlink(missing_ok=True)
    trainer.strategy.barrier()


class _TimestampCheckpointConnector(SaveRestoreConnector):
    """Preserve the frozen weights' checkpoint precision when saving the readout."""

    def __init__(self, *, omit_readout=False):
        super().__init__()
        self.omit_readout = omit_readout
        self.frozen_dtypes = {}

    def modify_state_dict(self, conf, state_dict):
        state_dict = super().modify_state_dict(conf, state_dict)
        for key in list(state_dict):
            if key.startswith("readout."):
                if self.omit_readout:
                    del state_dict[key]
            elif isinstance(state_dict[key], torch.Tensor) and state_dict[key].is_floating_point():
                self.frozen_dtypes[key] = state_dict[key].dtype
        return state_dict

    def _save_state_dict_to_disk(self, state_dict, filepath):
        for key, dtype in self.frozen_dtypes.items():
            if state_dict[key].dtype != dtype:
                state_dict[key] = state_dict[key].to(device="cpu", dtype=dtype)
        super()._save_state_dict_to_disk(state_dict, filepath)
