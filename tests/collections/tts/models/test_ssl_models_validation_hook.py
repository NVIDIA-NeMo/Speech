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

"""SSL TTS models log mean validation metrics and clear their batch outputs after each epoch."""

import pytest
import torch
from omegaconf import OmegaConf

from nemo.collections.tts.models.fastpitch_ssl import FastPitchModel_SSL
from nemo.collections.tts.models.ssl_tts import SSLDisentangler


@pytest.mark.unit
def test_fastpitch_ssl_validation_epochs(monkeypatch):
    decoder = torch.nn.Identity()
    decoder.d_model = 4
    monkeypatch.setattr("nemo.collections.tts.models.fastpitch_ssl.safe_instantiate", lambda cfg: decoder)
    cfg = OmegaConf.create(
        {
            "output_fft": {},
            "content_emb_indim": 2,
            "content_emb_outdim": 2,
            "speaker_emb_indim": 2,
            "speaker_emb_outdim": 2,
            "symbols_embedding_dim": 4,
            "pitch_embedding_kernel_size": 3,
            "n_mel_channels": 2,
            "pitch_conditioning": False,
        }
    )
    model = FastPitchModel_SSL(cfg)
    monkeypatch.setattr(model, "forward", lambda **kwargs: (torch.zeros(1, 2, 2), None, None, None, None, None))
    batch = {
        "content_embedding": torch.zeros(1, 2, 2),
        "speaker_embedding": torch.zeros(1, 2),
        "encoded_len": torch.tensor([2]),
        "mel_len": torch.tensor([2]),
        "pitch_contour": None,
        "dataset_id": None,
        "duration": torch.ones(1, 2),
    }

    for targets in ((1.0, 3.0), (2.0, 4.0)):
        batches = [dict(batch, mel_spectrogram=torch.full((1, 2, 2), value)) for value in targets]
        mean_squared_error = sum(value**2 for value in targets) / len(targets)
        _check_epoch(model, batches, {"v_loss": mean_squared_error, "v_mel_loss": mean_squared_error})


@pytest.mark.unit
def test_ssl_disentangler_validation_epochs(monkeypatch):
    cfg = OmegaConf.create(
        {
            "preprocessor": {"_target_": "torch.nn.Identity", "sample_rate": 16000, "n_fft": 256, "features": 8},
            "encoder": {"_target_": "torch.nn.Identity", "d_model": 4},
            "downstream_heads": {
                "task_names": ["speaker_verification", "content"],
                "speaker_embed_size": 2,
                "num_speakers": 2,
                "content_embed_size": 2,
            },
        }
    )
    model = SSLDisentangler(cfg)
    signal = {"audio": torch.zeros(1, 16), "audio_lens": torch.tensor([16])}
    logits = torch.tensor([[0.5, 0.0]])
    # A single CTC frame makes the target loss exactly its negative log probability.
    log_probs = torch.full((1, 1, model.content_linear.out_features), -torch.inf)
    log_probs[0, 0, :2] = torch.tensor([0.75, 0.25]).log()
    monkeypatch.setattr(model, "forward", lambda **kwargs: (logits, None, None, log_probs, torch.tensor([1])))

    for labels in ((0, 1), (1, 1)):
        batches = [
            {
                "sv": dict(signal, speaker_id=torch.tensor([label])),
                "content": dict(signal, text=torch.tensor([[label]]), text_lens=torch.tensor([1])),
            }
            for label in labels
        ]
        sv_loss = sum(model.sv_loss(logits=logits, labels=batch["sv"]["speaker_id"]) for batch in batches) / 2
        ctc_loss = -log_probs[0, 0, list(labels)].mean()
        expected = {
            "val_loss": sv_loss + ctc_loss,
            "sv_loss": sv_loss,
            "val_ctc_loss": ctc_loss,
            "val_content_loss": ctc_loss,
            "accuracy_sv": 100.0 * labels.count(0) / 2,
            "cer": labels.count(1) / 2,
        }
        _check_epoch(model, batches, expected)


def _check_epoch(model, batches, expected):
    logged = {}
    model.log = logged.__setitem__
    for batch_idx, batch in enumerate(batches):
        model.validation_step(batch, batch_idx)
        assert len(model.validation_step_outputs) == batch_idx + 1

    model.on_validation_epoch_end()

    assert model.validation_step_outputs == []
    for name, value in expected.items():
        torch.testing.assert_close(logged[name], torch.as_tensor(value))
