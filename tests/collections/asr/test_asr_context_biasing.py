# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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


import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from lightning.pytorch import Trainer

from nemo.collections.asr.models import EncDecCTCModelBPE
from nemo.collections.asr.parts import context_biasing
from nemo.collections.asr.parts.context_biasing.ctc_based_word_spotter import WSHyp, find_best_hyps
from nemo.collections.asr.parts.utils import rnnt_utils


@pytest.fixture(scope="module")
def conformer_ctc_bpe_model():
    model = EncDecCTCModelBPE.from_pretrained(model_name="stt_en_conformer_ctc_small")
    model.set_trainer(Trainer(devices=1, accelerator="cpu"))
    model = model.eval()
    return model


class TestContextGraphCTC:
    @pytest.mark.unit
    def test_graph_building(self):
        context_biasing_list = [["gpu", [['▁g', 'p', 'u'], ['▁g', '▁p', '▁u']]]]
        context_graph = context_biasing.ContextGraphCTC(blank_id=1024)
        context_graph.add_to_graph(context_biasing_list)
        assert context_graph.num_nodes == 8
        assert context_graph.blank_token == 1024
        assert not context_graph.root.next['▁g'].is_end
        assert context_graph.root.next['▁g'].next['p'].next['u'].is_end
        assert context_graph.root.next['▁g'].next['p'].next['u'].word == 'gpu'
        assert context_graph.root.next['▁g'].next['▁p'].next['▁u'].is_end
        assert context_graph.root.next['▁g'].next['▁p'].next['▁u'].word == 'gpu'


@pytest.mark.gpu
class TestCTCWordSpotter:
    @pytest.mark.unit
    @pytest.mark.with_downloads
    def test_run_word_spotter(self, test_data_dir, conformer_ctc_bpe_model):
        asr_model = conformer_ctc_bpe_model
        audio_file_path = os.path.join(test_data_dir, "asr/test/an4/wav/cen3-mjwl-b.wav")
        target_text = "nineteen"
        target_tokenization = asr_model.tokenizer.text_to_ids(target_text)
        ctc_logprobs = (
            asr_model.transcribe([audio_file_path], batch_size=1, return_hypotheses=True)[0].alignments.cpu().numpy()
        )
        context_biasing_list = [[target_text, [target_tokenization]]]
        context_graph = context_biasing.ContextGraphCTC(blank_id=asr_model.decoding.blank_id)
        context_graph.add_to_graph(context_biasing_list)

        # without context biasing
        ws_results = context_biasing.run_word_spotter(
            ctc_logprobs,
            context_graph,
            asr_model,
            blank_idx=asr_model.decoding.blank_id,
            beam_threshold=5.0,
            cb_weight=0.0,
            ctc_ali_token_weight=0.6,
        )
        assert len(ws_results) == 0

        # with context biasing
        ws_results = context_biasing.run_word_spotter(
            ctc_logprobs,
            context_graph,
            asr_model,
            blank_idx=asr_model.decoding.blank_id,
            beam_threshold=5.0,
            cb_weight=3.0,
            ctc_ali_token_weight=0.6,
        )
        assert len(ws_results) == 1
        assert ws_results[0].word == target_text
        assert ws_results[0].start_frame == 9
        assert ws_results[0].end_frame == 19
        torch.testing.assert_close(ws_results[0].score, 8.9967, atol=1e-3, rtol=1e-4)


class TestOverlappingHyps:
    @pytest.mark.unit
    @pytest.mark.parametrize(
        "spotted_words, expected_words",
        [
            # the last hyp overlaps with two hyps and must be better than both of them
            pytest.param(
                [("deep learning", 10.0, 0, 10), ("rate", 3.0, 18, 18), ("learning rate", 6.0, 8, 19)],
                ["deep learning", "rate"],
                id="worse_than_first_overlapping_hyp",
            ),
            pytest.param(
                [("deep", 2.0, 0, 2), ("learning rate", 10.0, 8, 18), ("keep learning rate", 6.0, 0, 19)],
                ["deep", "learning rate"],
                id="worse_than_second_overlapping_hyp",
            ),
            pytest.param(
                [("deep", 2.0, 0, 2), ("learning", 3.0, 8, 10), ("deep learning", 6.0, 0, 11)],
                ["deep learning"],
                id="better_than_both_overlapping_hyps",
            ),
            # "control" covers less than 10% of "traffic control", but it is completely inside of it
            pytest.param(
                [("traffic control", 12.0, 0, 20), ("control", 3.0, 20, 20)],
                ["traffic control"],
                id="short_hyp_inside_long_hyp",
            ),
            pytest.param([("gpu", 3.0, 0, 4), ("cpu", 5.0, 0, 5)], ["cpu"], id="better_than_overlapping_hyp"),
            pytest.param([("gpu", 5.0, 0, 4), ("cpu", 3.0, 0, 5)], ["gpu"], id="worse_than_overlapping_hyp"),
            pytest.param([("gpu", 3.0, 0, 4), ("cpu", 5.0, 5, 9)], ["gpu", "cpu"], id="no_overlap"),
            pytest.param(
                [("traffic", 3.0, 0, 19), ("control", 5.0, 19, 38)],
                ["traffic", "control"],
                id="overlap_below_threshold",
            ),
        ],
    )
    def test_find_best_hyps(self, spotted_words, expected_words):
        best_hyps = find_best_hyps([WSHyp(*spotted_word) for spotted_word in spotted_words])
        assert [hyp.word for hyp in best_hyps] == expected_words

    @pytest.mark.unit
    def test_last_word_of_phrase_is_not_repeated(self):
        vocabulary = ["▁traffic", "▁control"]
        blank_idx = len(vocabulary)
        asr_model = SimpleNamespace(tokenizer=SimpleNamespace(ids_to_tokens=lambda ids: [vocabulary[i] for i in ids]))

        # "traffic" is said in the first frame and "control" in the last one
        preds = np.full(12, blank_idx)
        preds[0], preds[-1] = 0, 1
        logprobs = np.full((len(preds), len(vocabulary) + 1), np.log(1e-4))
        logprobs[np.arange(len(preds)), preds] = np.log(0.9998)

        context_graph = context_biasing.ContextGraphCTC(blank_id=blank_idx)
        context_graph.add_to_graph([["traffic control", [[0, 1]]], ["control", [[1]]]])
        ws_results = context_biasing.run_word_spotter(logprobs, context_graph, asr_model, blank_idx=blank_idx)
        pred_text, raw_text = context_biasing.merge_alignment_with_ws_hyps(
            preds, asr_model, ws_results, decoder_type="ctc", blank_idx=blank_idx
        )
        assert raw_text == "traffic control"
        assert pred_text == "traffic control"


class TestContextBiasingUtils:
    @pytest.mark.unit
    @pytest.mark.with_downloads
    @pytest.mark.gpu
    def test_merge_alignment_with_ws_hyps(self, conformer_ctc_bpe_model):
        asr_model = conformer_ctc_bpe_model
        blank_idx = asr_model.decoding.blank_id
        ws_results = [WSHyp(word="gpu", score=6.0, start_frame=0, end_frame=2)]

        # ctc argmax predictions
        preds = np.array([120, 29, blank_idx, blank_idx])
        pred_text, raw_text = context_biasing.merge_alignment_with_ws_hyps(
            preds,
            asr_model,
            ws_results,
            decoder_type="ctc",
            blank_idx=blank_idx,
        )
        assert raw_text == "gp"
        assert pred_text == "gpu"

        # rnnt token predictions
        preds = rnnt_utils.Hypothesis(
            y_sequence=torch.tensor([120, 29]),
            score=0.0,
            timestamp=torch.tensor([0, 1, 2, 3]),
        )
        pred_text, raw_text = context_biasing.merge_alignment_with_ws_hyps(
            preds,
            asr_model,
            ws_results,
            decoder_type="rnnt",
            blank_idx=blank_idx,
        )
        assert raw_text == "gp"
        assert pred_text == "gpu"

        # rnnt empty token predictions
        preds = rnnt_utils.Hypothesis(
            y_sequence=[],
            score=0.0,
            timestamp=[],
        )
        pred_text, raw_text = context_biasing.merge_alignment_with_ws_hyps(
            preds,
            asr_model,
            ws_results,
            decoder_type="rnnt",
            blank_idx=blank_idx,
        )
        assert raw_text == ""
        assert pred_text == "gpu"

    @pytest.mark.unit
    def test_compute_fscore(self):
        recog_manifest = """{"audio_filepath": "test.wav", "duration": 1.0, "text": "a new gpu for nvidia", "pred_text": "a new gpu for invidia"}\n"""
        context_words = ["gpu", "cpu", "nvidia"]
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8') as f:
            f.write(recog_manifest)
            f.seek(0)
            fscore_stats = context_biasing.compute_fscore(f.name, context_words)
            assert (round(fscore_stats[0], 4), round(fscore_stats[1], 4), round(fscore_stats[2], 4)) == (
                1.0,
                0.5,
                0.6667,
            )

    @pytest.mark.unit
    def test_compute_fscore_case_insensitive(self):
        recog_manifest = """{"audio_filepath": "test.wav", "duration": 1.0, "text": "a new gpu for nvidia.", "pred_text": "a new GPU, for invidia"}\n"""
        context_words = ["gpu", "cpu", "NVIDIA"]
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8') as f:
            f.write(recog_manifest)
            f.seek(0)
            fscore_stats = context_biasing.compute_fscore(f.name, context_words)
            assert (round(fscore_stats[0], 4), round(fscore_stats[1], 4), round(fscore_stats[2], 4)) == (
                1.0,
                0.5,
                0.6667,
            )
