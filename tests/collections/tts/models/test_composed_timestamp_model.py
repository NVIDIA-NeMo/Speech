# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from types import SimpleNamespace

import lightning.pytorch as pl
import pytest
import torch
from torch.utils.data import DataLoader

from nemo.collections.tts.models.nemotron_tts.v2.composed_timestamp_model import (
    FIT_REJECTIONS,
    ComposedTimestampModel,
    FrozenTimestampBackbone,
)
from nemo.collections.tts.modules.nemotron_tts.v2.nemotron_refined_teacher import (
    timestamp_unit_spans,
    validate_teacher_units,
)


@pytest.mark.unit
def test_turns_exclude_phoneme_pad_including_a_pad_only_turn():
    def tokenize(text, **kwargs):
        return {"input_ids": [5], "offset_mapping": [(0, len(text))]}

    model = SimpleNamespace(
        tokenizer=SimpleNamespace(tokenizers={"text": tokenize}),
        text_conditioning_tokenizer_name="text",
        phoneme_tokenizer=SimpleNamespace(pad=0, bos_token_id=3072),
        pad_id=0,
        bos_id=21,
        eos_id=22,
        timestamp_frame_seconds=0.02,
        timestamp_turn_metadata=lambda batch: batch["timestamp_turns"],
        sample_rate=100,
        codebook_size=10,
    )
    capture = SimpleNamespace(
        embeddings=torch.zeros(2, 8, 1),
        lengths=torch.tensor([8, 8]),
        text_delay=torch.tensor([0, 0]),
        audio_delay=torch.tensor([1, 1]),
        phoneme_delay=torch.tensor([1, 1]),
        audio_lengths=torch.tensor([6, 6]),
        phoneme_lengths=torch.tensor([6, 6]),
        phonemes=torch.tensor([[[3072, 17, 0, 19, 3073, 0]], [[3072, 0, 0, 0, 3073, 0]]]),
        audio_codes=torch.ones(2, 1, 6, dtype=torch.long),
        agent_mask=None,
    )
    info = dict(
        text="well-known",
        start=0.0,
        end=0.12,
        start_frame=0,
        end_frame=6,
        text_token_start=0,
        text_token_end=1,
        language="en",
    )
    batch = dict(
        text=torch.tensor([[5], [5]]),
        text_lens=torch.tensor([1, 1]),
        audio=torch.zeros(2, 12),
        audio_lens=torch.tensor([12, 12]),
        timestamp_turns=[[info], [info]],
    )
    rejected = Counter()
    turns = list(FrozenTimestampBackbone._turns(model, batch, capture, {}, rejected))
    assert len(turns) == 1
    assert turns[0][1].phonemes.tolist() == [2, 4]
    assert turns[0][4]["timestamp_units"] == ["well-known"]
    assert rejected == {"no_phonemes": 1}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        ("well-known well-known", "en", [("well-known", 0, 10), ("well-known", 11, 21)]),
        ("中文，中文", "zh", [("中", 0, 1), ("文", 1, 2), ("中", 3, 4), ("文", 4, 5)]),
        ("か\u3099日本", "ja", [("が", 0, 2), ("日", 2, 3), ("本", 3, 4)]),
        ("<ignoredtag>tag", "en", [("tag", 12, 15)]),
    ],
)
def test_teacher_segmentation_preserves_source_spans(text, language, expected):
    assert timestamp_unit_spans(text, language) == expected
    info = {"timestamp_units": [word for word, _, _ in expected], "language": language}
    validate_teacher_units(info, [{"word": word} for word in info["timestamp_units"]])


@pytest.mark.unit
def test_teacher_unit_mismatch_raises():
    with pytest.raises(RuntimeError, match="Teacher alignment units differ"):
        validate_teacher_units({"timestamp_units": ["well-known"], "language": "en"}, [{"word": "well"}])


@pytest.mark.unit
def test_empty_supervision_raises_with_rejections():
    def reject_all(batch, capture, qk, rejected):
        rejected["no_phonemes"] += 2
        return ()

    model = SimpleNamespace(
        reader_heads=[(0, 0)],
        audio_heads=[(0, 1)],
        readout=torch.nn.Linear(1, 1),
        device=torch.device("cpu"),
        _capture=lambda batch, layers: (None, {}),
        _alignment_layers=lambda: {0},
        _turns=reject_all,
        _log_coverage=lambda *args: None,
    )
    with pytest.raises(RuntimeError, match="training batch received zero supervised frames.*no_phonemes=2"):
        ComposedTimestampModel._supervised_step(model, {}, validation=False)

    model._validation_totals = torch.zeros(4 + len(FIT_REJECTIONS))
    model.trainer = SimpleNamespace(sanity_checking=False)
    model.log = lambda *args, **kwargs: pytest.fail("An empty validation pass must not emit NLL.")
    ComposedTimestampModel._supervised_step(model, {}, validation=True)
    with pytest.raises(RuntimeError, match="validation received zero supervised frames.*no_phonemes=2"):
        ComposedTimestampModel.on_validation_epoch_end(model)


@pytest.mark.unit
def test_lightning_accepts_multiple_timestamp_validation_loaders():
    class ValidationModel(pl.LightningModule):
        validation_step = ComposedTimestampModel.validation_step
        on_validation_epoch_start = ComposedTimestampModel.on_validation_epoch_start
        on_validation_epoch_end = ComposedTimestampModel.on_validation_epoch_end
        _log_coverage = ComposedTimestampModel._log_coverage

        def _supervised_step(self, batch, *, validation):
            self._validation_totals[:4] += torch.tensor([2 * batch.item(), batch.item(), 1, 3 * batch.item()])

    model = ValidationModel()
    trainer = pl.Trainer(
        accelerator="cpu", devices=1, logger=False, enable_checkpointing=False, enable_progress_bar=False
    )
    trainer.validate(model, dataloaders=[DataLoader([1]), DataLoader([2])], verbose=False)
    assert trainer.callback_metrics["val/aligned_frames"] == 3
    assert trainer.callback_metrics["val/tuned_nll"] == 2
    assert trainer.callback_metrics["val/unadapted_nll"] == 3
