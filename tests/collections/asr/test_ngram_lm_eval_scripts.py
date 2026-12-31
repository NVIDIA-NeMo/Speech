# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

import re
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from scripts.asr_language_modeling.ngram_lm import (
    eval_beamsearch_ngram_ctc,
    eval_beamsearch_ngram_transducer,
    eval_wfst_decoding_ctc,
)

import nemo.collections.asr as nemo_asr
from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis

REFERENCES = ["go", "go", "go"]
TRANSCRIPTS = ["go", "go", "stop"]
OUTPUTS = [torch.tensor([[0.1, 0.9], [0.8, 0.2]]), torch.tensor([[0.3, 0.7]] * 2), torch.tensor([[0.6, 0.4]] * 2)]
EXPECTED_WER_CER = "33.33%/50.00%"


class StubASRModel(torch.nn.Module):
    """Returns fixed outputs, counts inference calls and records what the decoder receives."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.device = torch.device("cpu")
        self.cfg = OmegaConf.create({"decoding": {}})
        self.encoder = SimpleNamespace(freeze=lambda: None)
        self.decoding = SimpleNamespace(
            ctc_decoder_predictions_tensor=self.decode_ctc, rnnt_decoder_predictions_tensor=self.decode_rnnt
        )
        self.inference_calls = 0
        self.decoder_inputs = []

    def change_decoding_strategy(self, decoding_cfg):
        pass

    def transcribe(self, audio, batch_size, return_hypotheses=False):
        self.inference_calls += 1
        return [Hypothesis(score=0.0, y_sequence=y, text=text) for y, text in zip(OUTPUTS, TRANSCRIPTS)]

    def _setup_transcribe_dataloader(self, config):
        return [(torch.zeros(len(OUTPUTS), 1), torch.ones(len(OUTPUTS)))]

    def forward(self, input_signal, input_signal_length):
        self.inference_calls += 1
        return torch.stack(OUTPUTS), torch.tensor([output.shape[-1] for output in OUTPUTS])

    def decode_ctc(self, decoder_outputs, decoder_lengths, return_hypotheses=False):
        if decoder_outputs.ndim == 2:  # greedy token ids of one utterance
            index = next(i for i, y in enumerate(OUTPUTS) if torch.equal(y.argmax(dim=1), decoder_outputs[0]))
            return [Hypothesis(score=0.0, y_sequence=[], text=TRANSCRIPTS[index])]
        self.decoder_inputs.append(decoder_outputs)
        return [[Hypothesis(score=0.0, y_sequence=[], text=text)] for text in TRANSCRIPTS]

    def decode_rnnt(self, encoder_output, encoded_lengths, return_hypotheses=False):
        self.decoder_inputs.append(encoder_output)
        return [Hypothesis(score=0.0, y_sequence=[], text=text) for text in TRANSCRIPTS]


@pytest.fixture
def model(monkeypatch):
    stub = StubASRModel()
    monkeypatch.setattr(nemo_asr.models.ASRModel, "restore_from", lambda *args, **kwargs: stub)
    return stub


@pytest.fixture
def common_args(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("\n".join(f'{{"audio_filepath": "{i}.wav", "text": "{t}"}}' for i, t in enumerate(REFERENCES)))
    return {"nemo_model_file": "stub.nemo", "input_manifest": str(manifest), "device": "cpu"}


def run_twice(script, cfg, monkeypatch) -> list[str]:
    """Runs a script without and then with a cache file, and returns the error rates it logs."""
    messages = []
    monkeypatch.setattr(script.logging, "info", messages.append)
    script.main(cfg)
    script.main(cfg)
    matches = [re.match(r"(?!Oracle).*WER/CER.* = (\S+)$", message) for message in messages]
    return [match.group(1) for match in matches if match]


@pytest.mark.unit
def test_ctc_eval_reuses_cached_transcripts(model, common_args, tmp_path, monkeypatch):
    cfg = eval_beamsearch_ngram_ctc.EvalBeamSearchNGramConfig(
        **common_args, decoding_mode="greedy", hyps_cache_file=str(tmp_path / "cache")
    )

    assert run_twice(eval_beamsearch_ngram_ctc, cfg, monkeypatch) == [EXPECTED_WER_CER] * 2
    assert model.inference_calls == 1


@pytest.mark.unit
def test_transducer_greedy_eval_reuses_cached_encoder_outputs(model, common_args, tmp_path, monkeypatch):
    cfg = eval_beamsearch_ngram_transducer.EvalBeamSearchNGramConfig(
        **common_args, decoding_strategy="greedy_batch", probs_cache_file=str(tmp_path / "cache")
    )

    assert run_twice(eval_beamsearch_ngram_transducer, cfg, monkeypatch) == [EXPECTED_WER_CER] * 2
    assert model.inference_calls == 1
    for decoder_input in model.decoder_inputs:
        torch.testing.assert_close(decoder_input, torch.stack(OUTPUTS))


@pytest.mark.unit
def test_wfst_eval_reuses_cached_log_probabilities(model, common_args, tmp_path, monkeypatch):
    arpa_file = tmp_path / "lm.arpa"
    arpa_file.touch()
    cfg = eval_wfst_decoding_ctc.EvalWFSTNGramConfig(
        **common_args, arpa_model_file=str(arpa_file), probs_cache_file=str(tmp_path / "cache")
    )

    # Each run logs one greedy and one beam search result.
    assert run_twice(eval_wfst_decoding_ctc, cfg, monkeypatch) == [EXPECTED_WER_CER] * 4
    assert model.inference_calls == 1
    assert len(model.decoder_inputs) == 2
    for decoder_input in model.decoder_inputs:
        torch.testing.assert_close(decoder_input, torch.stack(OUTPUTS))
