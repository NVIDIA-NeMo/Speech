# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import tarfile
from pathlib import Path

import yaml

MODEL_TYPE = "nemo_rnnt_translation"
MODEL_ARCH = "NeMoRNNTForTranslation"


def prepare_model(checkpoint: Path, model_dir: Path) -> None:
    """Expose the local .nemo archive as an Omni model directory without copying weights."""
    checkpoint = checkpoint.resolve(strict=True)
    with tarfile.open(checkpoint) as archive:
        config = yaml.safe_load(_read_member(archive, "model_config.yaml"))
        tokenizer = _read_member(archive, config["tokenizer"]["model_path"].removeprefix("nemo:"))
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "tokenizer.model").write_bytes(tokenizer)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": MODEL_TYPE,
                "architectures": [MODEL_ARCH],
                "checkpoint": str(checkpoint),
                "hidden_size": config["encoder"]["d_model"],
                "num_attention_heads": config["encoder"]["n_heads"],
                "num_hidden_layers": config["encoder"]["n_layers"],
                "vocab_size": config["decoder"]["vocab_size"],
                "max_position_embeddings": 32,
            },
            indent=2,
        )
        + "\n"
    )


def restore_model(checkpoint: str):
    """Restore all weights strictly, using public NeMo inference equivalents for legacy training options."""
    from omegaconf import open_dict

    from nemo.collections.asr.models import EncDecRNNTBPEModel

    config = EncDecRNNTBPEModel.restore_from(checkpoint, return_config=True)
    with open_dict(config):
        config.joint.pop("turbo_kernel", None)
        if config.loss.loss_name == "turbo_rnnt":
            config.loss = {"loss_name": "pytorch"}
    model = EncDecRNNTBPEModel.restore_from(checkpoint, override_config_path=config, map_location="cpu", strict=True)
    model.freeze()
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
    return model


def _read_member(archive: tarfile.TarFile, name: str) -> bytes:
    member = archive.extractfile(name if name in archive.getnames() else f"./{name}")
    if member is None:
        raise ValueError(f"{name} is missing from the NeMo checkpoint")
    with member:
        return member.read()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=prepare_model.__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    prepare_model(args.checkpoint, args.model_dir)
