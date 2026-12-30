# SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

import copy
import json
import math
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from nemo.collections.asr.models import ASRModel, EncDecMultiTaskModel
from nemo.collections.asr.parts.submodules.ctc_decoding import CTCDecodingConfig
from nemo.collections.asr.parts.submodules.ctc_greedy_decoding import GreedyCTCInferConfig
from nemo.collections.asr.parts.submodules.multitask_decoding import MultiTaskDecodingConfig
from nemo.collections.asr.parts.submodules.multitask_greedy_decoding import AEDGreedyInferConfig
from nemo.collections.asr.parts.submodules.rnnt_decoding import RNNTDecodingConfig
from nemo.collections.asr.parts.submodules.rnnt_greedy_decoding import GreedyBatchedRNNTInferConfig
from nemo.collections.asr.parts.utils.asr_confidence_benchmarking_utils import run_confidence_benchmark
from nemo.collections.asr.parts.utils.asr_confidence_utils import ConfidenceConfig, get_confidence_measure_bank

SYNTHETIC_TOKEN_LOGIT = 12.0


@pytest.fixture(scope="module")
def audio_and_texts(test_data_dir):
    # get filenames and reference texts from manifest
    filepaths = []
    reference_texts = []
    manifest = Path(test_data_dir) / Path("asr/an4_val.json")
    with open(manifest, 'r') as f:
        for line in f:
            item = json.loads(line)
            # alaptev: maybe fix those paths in the manifest?
            audio_file = Path(item['audio_filepath'].replace("/data/", "/.data/"))
            filepaths.append(str(audio_file.absolute()))
            reference_texts.append(item['text'])
    return filepaths, reference_texts


@pytest.fixture
def confidence_model(request, model_name):
    fixtures = {"ctc": "tiny_ctc_bpe_model", "rnnt": "tiny_rnnt_bpe_model"}
    model = request.getfixturevalue(fixtures[model_name])
    orig_decoding_cfg = copy.deepcopy(model.cfg.decoding)
    try:
        yield model
    finally:
        model.change_decoding_strategy(orig_decoding_cfg)


class TestASRConfidenceBenchmark:
    @pytest.mark.integration
    @pytest.mark.parametrize('model_name', ("ctc", "rnnt"))
    @pytest.mark.parametrize('target_level', ("token", "word"))
    @pytest.mark.gpu
    def test_run_confidence_benchmark(self, model_name, target_level, audio_and_texts, confidence_model):
        model = confidence_model
        assert isinstance(model, ASRModel)
        filepaths, _ = audio_and_texts
        sample_filepaths = filepaths[:2]
        # Model deterministically emits "yes" for every utterance, yielding 1 correct and 1 incorrect sample.
        sample_references = ["yes", "no"]
        confidence_cfg = (
            ConfidenceConfig(preserve_frame_confidence=True, preserve_token_confidence=True)
            if target_level == "token"
            else ConfidenceConfig(preserve_frame_confidence=True, preserve_word_confidence=True)
        )
        model.change_decoding_strategy(
            RNNTDecodingConfig(
                fused_batch_size=-1,
                strategy="greedy_batch",
                confidence_cfg=confidence_cfg,
                greedy=GreedyBatchedRNNTInferConfig(loop_labels=False, max_symbols_per_step=1),
            )
            if model_name == "rnnt"
            else CTCDecodingConfig(confidence_cfg=confidence_cfg)
        )
        expected_metrics = _expected_50_50_benchmark_metrics(
            num_classes=model.tokenizer.vocab_size + 1,
            token_logit=SYNTHETIC_TOKEN_LOGIT,
            confidence_cfg=confidence_cfg,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                metrics = run_confidence_benchmark(
                    model,
                    target_level,
                    sample_filepaths,
                    sample_references,
                    batch_size=2,
                    num_workers=0,
                    plot_dir=tmpdir,
                )[target_level]
                assert np.allclose(np.array(metrics), expected_metrics, atol=1e-4)
                assert len(list(Path(tmpdir).glob("*.png"))) == 7
            finally:
                plt.close("all")

    @pytest.mark.integration
    @pytest.mark.parametrize('model_name', ("ctc", "rnnt"))
    @pytest.mark.gpu
    def test_deprecated_config_args(self, model_name, confidence_model):
        assert ConfidenceConfig().method_cfg.alpha == 0.33, "default `alpha` is supposed to be 0.33"
        model = confidence_model
        assert isinstance(model, ASRModel)

        conf = OmegaConf.create({"temperature": 0.5})
        test_args_main = {"method_cfg": conf}
        test_args_greedy = {"confidence_method_cfg": conf}
        confidence_cfg = ConfidenceConfig(preserve_word_confidence=True, **test_args_main)
        model.change_decoding_strategy(
            RNNTDecodingConfig(fused_batch_size=-1, strategy="greedy", confidence_cfg=confidence_cfg)
            if model_name == "rnnt"
            else CTCDecodingConfig(confidence_cfg=confidence_cfg)
        )
        assert model.cfg.decoding.confidence_cfg.method_cfg.alpha == 0.5
        model.change_decoding_strategy(
            RNNTDecodingConfig(
                fused_batch_size=-1,
                strategy="greedy",
                greedy=GreedyBatchedRNNTInferConfig(preserve_frame_confidence=True, **test_args_greedy),
            )
            if model_name == "rnnt"
            else CTCDecodingConfig(greedy=GreedyCTCInferConfig(preserve_frame_confidence=True, **test_args_greedy))
        )
        assert model.cfg.decoding.greedy.confidence_method_cfg.alpha == 0.5

    @pytest.mark.integration
    @pytest.mark.gpu
    def test_aed_multitask_model_confidence(self, tiny_canary2_model, test_data_dir):
        """Test token and word confidence for AED multitask models (Canary)."""
        model = tiny_canary2_model
        assert isinstance(model, EncDecMultiTaskModel)

        audio_file = Path(test_data_dir) / "asr" / "train" / "an4" / "wav" / "an46-mmap-b.wav"
        orig_decoding_cfg = copy.deepcopy(model.cfg.decoding)
        try:
            # Configure decoding with confidence
            decode_cfg = MultiTaskDecodingConfig(
                strategy='greedy',
                greedy=AEDGreedyInferConfig(preserve_token_confidence=True),
                confidence_cfg=ConfidenceConfig(preserve_token_confidence=True, preserve_word_confidence=True),
            )
            model.change_decoding_strategy(decode_cfg)

            hypotheses = model.transcribe(
                audio=str(audio_file),
                batch_size=1,
                return_hypotheses=True,
            )

            assert len(hypotheses) == 1
            hyp = hypotheses[0]

            # Verify text is present
            assert isinstance(hyp.text, str)
            assert len(hyp.text) > 0

            # Verify y_sequence is present
            assert hyp.y_sequence is not None
            assert len(hyp.y_sequence) > 0

            # Verify token confidence is present and has correct length
            assert hyp.token_confidence is not None
            assert len(hyp.token_confidence) == len(hyp.y_sequence)

            # Verify word confidence is present
            assert hyp.word_confidence is not None
            assert len(hyp.word_confidence) > 0

            # Verify confidence values are in valid range [0, 1]
            for conf in hyp.token_confidence:
                assert 0.0 <= conf <= 1.0, f"Token confidence {conf} not in valid range [0, 1]"
            for conf in hyp.word_confidence:
                assert 0.0 <= conf <= 1.0, f"Word confidence {conf} not in valid range [0, 1]"
        finally:
            model.change_decoding_strategy(orig_decoding_cfg)


def _expected_50_50_benchmark_metrics(
    num_classes: int, token_logit: float, confidence_cfg: ConfidenceConfig
) -> np.ndarray:
    """Analytical ``[auc_roc, auc_pr, auc_nt, nce, ece, auc_yc, std_yc, max_yc]`` for 1 right + 1 wrong."""
    logits = torch.zeros(1, num_classes)
    logits[0, 0] = token_logit
    log_probs = torch.log_softmax(logits, dim=-1)
    measure_name = f"entropy_{confidence_cfg.method_cfg.entropy_type}_{confidence_cfg.method_cfg.entropy_norm}"
    measure_fn = get_confidence_measure_bank()[measure_name]
    expected_conf = float(measure_fn(log_probs, v=num_classes, t=confidence_cfg.method_cfg.alpha)[0])
    expected_ece = abs(0.5 - expected_conf)
    expected_nce = 1.0 + math.log(expected_conf * (1.0 - expected_conf)) / (2.0 * math.log(2.0))
    return np.array([0.5, 0.5, 0.5, expected_nce, expected_ece, 0.0, 0.0, 0.0])
