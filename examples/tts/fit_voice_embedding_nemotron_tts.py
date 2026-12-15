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

"""Fit one speaker's voice embedding on a frozen NemotronTTS checkpoint.

Each validation saves the embedding as a step-numbered .pt file for inference.
"""

import argparse
import hashlib
import json
import math
import tarfile
from pathlib import Path

import lightning.pytorch as pl
import torch
from omegaconf import OmegaConf

from nemo.collections.tts.models.easy_magpietts import EasyMagpieTTSModel


def hash_file(path):
    """Compute the source checkpoint's SHA-256 in chunks so it need not fit in memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 23), b""):
            digest.update(chunk)
    return digest.hexdigest()


def backbone_digest(model):
    """Hash frozen parameters and buffers in a stable order for comparison before and after fitting."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if name == "voice_embedding":
            continue
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


class VoiceModel(EasyMagpieTTSModel):
    """Condition the pretrained speech model on one learned context sequence per speaker."""

    def prepare_context_tensors(self, context_text_tokens, context_text_tokens_lens, **kwargs):
        """Pair each utterance's text context with the shared voice embedding."""
        batch = len(context_text_tokens)
        # Expand [context positions, embedding width] to a batch view of the same trainable tensor.
        embedding = self.voice_embedding.unsqueeze(0).expand(batch, -1, -1)
        return super().prepare_context_tensors(
            context_text_tokens=context_text_tokens,
            context_text_tokens_lens=context_text_tokens_lens,
            precomputed_context_audio_embedding=embedding,
            precomputed_context_audio_embedding_lens=context_text_tokens_lens.new_full((batch,), embedding.shape[1]),
            training_mode=kwargs.get("training_mode"),
            dropout_conditional_input=False,
        )

    def configure_optimizers(self):
        """Give Adam only the voice embedding so each update is confined to that tensor."""
        return torch.optim.Adam([self.voice_embedding], lr=self.cfg.optim.lr)


class ExportVoice(pl.Callback):
    """Save per-step voice embeddings in the format used by NemotronTTS inference."""

    def __init__(self, output, name, base_hash):
        """Associate exports in the output directory with a voice key and source checkpoint digest."""
        self.output = output
        self.name = name
        self.base_hash = base_hash

    def on_validation_end(self, trainer, model):
        """Export the current embedding and record its validation loss for later selection."""
        if trainer.sanity_checking:
            return
        step = trainer.global_step
        loss = float(trainer.callback_metrics["val_loss"])
        tensor = model.voice_embedding.detach().float().cpu()
        if not math.isfinite(loss) or not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite embedding or validation loss at step {step}")
        path = self.output / f"step{step}.pt"
        # Finish the temporary file before making this step visible to readers and the validation log.
        torch.save(
            {
                "checkpoint_sha256": self.base_hash,
                "step": step,
                "val_loss": loss,
                "audio_embeddings": {self.name: {"embedding": tensor}},
            },
            path.with_suffix(".tmp"),
        )
        path.with_suffix(".tmp").replace(path)
        with (self.output / "validation.jsonl").open("a") as f:
            print(json.dumps(dict(step=step, loss=loss, file=path.name)), file=f)


def main():
    """Restore the checkpoint, fit one voice embedding and verify the frozen model state."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, help="Pretrained NemotronTTS .nemo checkpoint to freeze.")
    p.add_argument("--codec", type=Path, required=True, help="Audio codec .nemo file paired with the checkpoint.")
    p.add_argument(
        "--tokenizer", type=Path, required=True, help="IPA phoneme tokenizer JSON paired with the checkpoint."
    )
    p.add_argument(
        "--input-cfg", type=Path, required=True, help="Lhotse input YAML for this speaker's training shards."
    )
    p.add_argument("--validation-manifest", type=Path, required=True, help="NeMo JSONL manifest for validation.")
    p.add_argument("--output", type=Path, required=True, help="New directory for step*.pt embeddings and fit logs.")
    p.add_argument("--voice", required=True, help="Voice key used to retrieve the saved embedding at inference.")
    p.add_argument("--language", required=True, help="Language code of the validation utterances, e.g. en.")
    p.add_argument(
        "--config-name",
        default="easy_magpietts_finetuning",
        help="YAML config name in conf/magpietts (default: %(default)s).",
    )
    p.add_argument("--context-length", type=int, default=64, help="Learned context positions (default: %(default)s).")
    p.add_argument("--batch-size", type=int, default=4, help="Training utterances per batch (default: %(default)s).")
    p.add_argument(
        "--init-std",
        type=float,
        default=0.02,
        help="Standard deviation for Gaussian embedding initialization (default: %(default)s).",
    )
    p.add_argument(
        "--seed", type=int, help="Override the seed for training, data sampling and embedding initialization."
    )
    p.add_argument("--max-steps", type=int, default=20000, help="Number of optimizer steps (default: %(default)s).")
    p.add_argument(
        "--validate-every", type=int, default=250, help="Steps between validation runs (default: %(default)s)."
    )
    p.add_argument(
        "--learning-rate",
        type=float,
        default=0.01,
        help="Adam learning rate for the embedding (default: %(default)s).",
    )
    a = p.parse_args()
    if not (0 < a.validate_every <= a.max_steps) or not (math.isfinite(a.learning_rate) and a.learning_rate > 0):
        p.error("Set a positive learning rate and a validation interval within the training budget.")
    if min(a.context_length, a.batch_size) < 1 or not (math.isfinite(a.init_std) and a.init_std > 0):
        p.error("Context length, batch size and initialization standard deviation must be positive.")
    config_dir = Path(__file__).resolve().parent / "conf" / "magpietts"
    config_path = config_dir / (a.config_name.removesuffix(".yaml") + ".yaml")
    if not config_path.is_file():
        p.error(f"Config file does not exist: {config_path}")
    recipe = OmegaConf.load(config_path)
    dataset = recipe.model.train_ds.dataset
    if a.seed is not None:
        dataset.seed = a.seed
    if not 0 <= dataset.seed < 2**32:
        p.error("The seed must be an unsigned 32-bit integer.")
    seed = pl.seed_everything(dataset.seed, workers=True)

    # Batch by utterance count. The embedding recipe applies neither the CER nor the context-similarity filter.
    train = dataset.tts_data
    train.batch_size = a.batch_size
    train.batch_duration = None
    train.quadratic_duration = None
    train.min_context_speaker_similarity = None
    train.max_cer = None
    train.input_cfg = str(a.input_cfg.resolve())
    val = recipe.model.validation_ds.dataset.dataset_meta.val
    val.manifest_path, val.language = str(a.validation_manifest.resolve()), a.language

    a.output.mkdir(parents=True, exist_ok=False)
    base_hash = hash_file(a.checkpoint)
    with tarfile.open(a.checkpoint) as archive:
        members = {m.name.removeprefix("./"): m for m in archive if m.isfile()}
        cfg = OmegaConf.create(archive.extractfile(members["model_config.yaml"]).read().decode())
        # Resolve dataloader references in the recipe before attaching them to the checkpoint's architecture.
        cfg.train_ds = OmegaConf.to_container(recipe.model.train_ds, resolve=True, throw_on_missing=True)
        cfg.validation_ds = OmegaConf.to_container(recipe.model.validation_ds, resolve=True, throw_on_missing=True)
        cfg.codecmodel_path = str(a.codec.resolve())
        cfg.phoneme_tokenizer.tokenizer_path = str(a.tokenizer.resolve())
        cfg.optim = {"_target_": "torch.optim.Adam", "lr": a.learning_rate}
        cfg.cfg_unconditional_prob = 0
        cfg.run_val_inference = False
        cfg.use_multilingual_asr = False
        cfg.use_utmos = False
        trainer = pl.Trainer(
            accelerator="gpu",
            devices=1,
            precision=recipe.trainer.precision,
            max_steps=a.max_steps,
            max_epochs=-1,
            check_val_every_n_epoch=None,
            val_check_interval=a.validate_every,
            gradient_clip_val=recipe.trainer.gradient_clip_val,
            num_sanity_val_steps=0,
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=False,
            default_root_dir=str(a.output),
            callbacks=[ExportVoice(a.output, a.voice, base_hash)],
        )
        model = VoiceModel(cfg=cfg, trainer=trainer)
        # Verify the pretrained tensors before registering the new speaker-specific parameter.
        state = torch.load(archive.extractfile(members["model_weights.ckpt"]), map_location="cpu", weights_only=True)
        expected = model.state_dict()
        if state.keys() != expected.keys():
            raise ValueError(
                f"Weight keys differ: missing={expected.keys()-state.keys()}, extra={state.keys()-expected.keys()}"
            )
        model.load_state_dict(state, strict=True)
        for name, value in model.state_dict().items():
            if value.shape != state[name].shape or not torch.equal(value.cpu(), state[name].to(value.dtype)):
                raise ValueError(f"Checkpoint weight mismatch: {name}")
        del expected, state
    model.requires_grad_(False)
    # Register the embedding after freezing so only the shared voice tensor receives gradients.
    model.voice_embedding = torch.nn.Parameter(
        torch.randn(a.context_length, cfg.embedding_dim, generator=torch.Generator().manual_seed(seed)) * a.init_std
    )
    initial = model.voice_embedding.detach().clone()
    before = backbone_digest(model)
    trainer.fit(model)
    after = backbone_digest(model)
    changed = not torch.equal(initial, model.voice_embedding.detach().cpu())
    if before != after or not changed or trainer.global_step != a.max_steps:
        raise RuntimeError("Frozen backbone, embedding update or training-step verification failed")
    (a.output / "verified.json").write_text(
        json.dumps(
            dict(
                checkpoint_sha256=base_hash,
                backbone_before=before,
                backbone_after=after,
                embedding_updated=changed,
                steps=trainer.global_step,
                shape=list(initial.shape),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
