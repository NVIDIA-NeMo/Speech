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
import os
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Optional

import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from nemo.collections.asr.models import ASRModel
from nemo.collections.asr.modules import RNNTDecoder, RNNTJoint
from nemo.collections.asr.parts.context_biasing import BoostingTreeModelConfig, GPUBoostingTreeModel
from nemo.collections.asr.parts.mixins import mixins
from nemo.collections.asr.parts.submodules import rnnt_beam_decoding
from nemo.collections.asr.parts.submodules import rnnt_greedy_decoding as greedy_decode
from nemo.collections.asr.parts.submodules import tdt_beam_decoding
from nemo.collections.asr.parts.submodules.ngram_lm import NGramGPULanguageModel
from nemo.collections.asr.parts.submodules.rnnt_decoding import RNNTBPEDecoding, RNNTDecoding, RNNTDecodingConfig
from nemo.collections.asr.parts.utils import rnnt_utils
from nemo.core.classes.common import Serialization
from nemo.core.utils import numba_utils
from nemo.core.utils.numba_utils import __NUMBA_MINIMUM_VERSION__
from tests.collections.asr.decoding.test_timestamps import BaseTimestampsTest
from tests.collections.asr.decoding.utils import load_audio

CHECKPOINTS_PATH = Path("/home/TestData/asr")
NUMBA_RNNT_LOSS_AVAILABLE = numba_utils.numba_cpu_is_supported(
    __NUMBA_MINIMUM_VERSION__
) or numba_utils.numba_cuda_is_supported(__NUMBA_MINIMUM_VERSION__)


def char_vocabulary():
    return [' ', 'a', 'b', 'c', 'd', 'e', 'f', '.']


@pytest.fixture()
@lru_cache(maxsize=8)
def tmp_tokenizer(test_data_dir):
    cfg = DictConfig({'dir': os.path.join(test_data_dir, "asr", "tokenizers", "an4_wpe_128"), 'type': 'wpe'})

    class _TmpASRBPE(mixins.ASRBPEMixin):
        def register_artifact(self, _, vocab_path):
            return vocab_path

    asrbpe = _TmpASRBPE()
    asrbpe._setup_tokenizer(cfg)
    return asrbpe.tokenizer


@lru_cache(maxsize=2)
def get_rnnt_decoder(vocab_size, decoder_output_size=4):
    prednet_cfg = {'pred_hidden': decoder_output_size, 'pred_rnn_layers': 1}
    torch.manual_seed(0)
    decoder = RNNTDecoder(prednet=prednet_cfg, vocab_size=vocab_size)
    decoder.freeze()
    return decoder


@lru_cache(maxsize=2)
def get_rnnt_joint(
    vocab_size,
    vocabulary=None,
    encoder_output_size=4,
    decoder_output_size=4,
    joint_output_shape=4,
    num_extra_outputs=0,
):
    jointnet_cfg = {
        'encoder_hidden': encoder_output_size,
        'pred_hidden': decoder_output_size,
        'joint_hidden': joint_output_shape,
        'activation': 'relu',
    }
    torch.manual_seed(0)
    joint = RNNTJoint(jointnet_cfg, vocab_size, vocabulary=vocabulary, num_extra_outputs=num_extra_outputs)
    joint.freeze()
    return joint


@lru_cache(maxsize=4)
def get_model_encoder_output(data_dir, model_name):
    checkpoint_path = CHECKPOINTS_PATH / f"{model_name.split('/')[-1]}.nemo"
    if checkpoint_path.is_file():
        model = ASRModel.restore_from(str(checkpoint_path), map_location='cpu')  # type: ASRModel
    else:
        model = ASRModel.from_pretrained(model_name, map_location='cpu')  # type: ASRModel
    _disable_encoder_triton_subsampling(model)
    encoded, encoded_len = _encode_an4_sample(model, data_dir)
    return model, encoded, encoded_len


@pytest.fixture(scope="module")
def _rnnt_small_encoder_output(_stt_en_conformer_transducer_small_raw, test_data_dir):
    model = _stt_en_conformer_transducer_small_raw
    encoded, encoded_len = _encode_an4_sample(model, test_data_dir)
    return model, encoded, encoded_len


def decode_text_from_greedy_hypotheses(hyps, decoding):
    decoded_hyps = decoding.decode_hypothesis(hyps)  # type: List[str]

    return decoded_hyps


def decode_text_from_nbest_hypotheses(hyps, decoding):
    hypotheses = []
    all_hypotheses = []

    for nbest_hyp in hyps:  # type: rnnt_utils.NBestHypotheses
        n_hyps = nbest_hyp.n_best_hypotheses  # Extract all hypotheses for this sample
        decoded_hyps = decoding.decode_hypothesis(n_hyps)  # type: List[str]

        hypotheses.append(decoded_hyps[0])  # best hypothesis
        all_hypotheses.append(decoded_hyps)

    return hypotheses, all_hypotheses


def check_beam_decoding(test_data_dir, beam_config):
    beam_size = beam_config.pop("beam_size", 1)
    model, encoded, encoded_len = get_model_encoder_output(test_data_dir, 'nvidia/parakeet-tdt_ctc-110m')

    model_config = model.to_config_dict()
    durations = list(model_config["model_defaults"]["tdt_durations"])

    beam = tdt_beam_decoding.BeamTDTInfer(
        model.decoder,
        model.joint,
        beam_size=beam_size,
        return_best_hypothesis=False,
        durations=durations,
        **beam_config,
    )

    enc_out = encoded
    enc_len = encoded_len

    with torch.no_grad():
        hyps: rnnt_utils.Hypothesis = beam(encoder_output=enc_out, encoded_lengths=enc_len)[0]
        _, all_hyps = decode_text_from_nbest_hypotheses(hyps, model.decoding)
        all_hyps = all_hyps[0]

        print("Beam search algorithm :", beam_config['search_type'])
        for idx, hyp_ in enumerate(all_hyps):
            print("Hyp index", idx + 1, "text :", hyp_.text)

            assert len(hyp_.timestamp) > 0
            print("Timesteps", hyp_.timestamp)
            print()


def check_tdt_greedy_decoding(
    test_data_dir,
    use_cuda_graph_decoder: bool,
    lm_path: Optional[str | Path] = None,
    boosting_tree: Optional[BoostingTreeModelConfig] = None,
    enable_per_stream_biasing: bool = False,
):
    model, encoded, encoded_len = get_model_encoder_output(test_data_dir, 'nvidia/parakeet-tdt_ctc-110m')

    model_config = model.to_config_dict()

    fusion_models, fusion_models_alpha = None, None
    if lm_path or boosting_tree:
        fusion_models = []
        fusion_models_alpha = []

    if lm_path:
        fusion_models.append(NGramGPULanguageModel.from_file(lm_path=lm_path, vocab_size=model.decoder.blank_idx))
        fusion_models_alpha.append(0.5)
    if boosting_tree:
        fusion_models.append(GPUBoostingTreeModel.from_config(boosting_tree, tokenizer=model.tokenizer))
        fusion_models_alpha.append(0.5)

    decoding_algo = greedy_decode.GreedyBatchedTDTInfer(
        model.decoder,
        model.joint,
        blank_index=model.decoder.blank_idx,
        durations=list(model_config["model_defaults"]["tdt_durations"]),
        max_symbols_per_step=10,
        preserve_alignments=False,
        preserve_frame_confidence=False,
        use_cuda_graph_decoder=use_cuda_graph_decoder,
        fusion_models=fusion_models,
        fusion_models_alpha=fusion_models_alpha,
        enable_per_stream_biasing=enable_per_stream_biasing,
    )

    enc_out = encoded
    enc_len = encoded_len

    with torch.no_grad():
        hyps: rnnt_utils.Hypothesis = decoding_algo(encoder_output=enc_out, encoded_lengths=enc_len)[0]
        all_hyps = decode_text_from_greedy_hypotheses(hyps, model.decoding)

        print("Decoding result")
        for idx, hyp_ in enumerate(all_hyps):
            print(f"Hyp index {idx + 1} | text : {hyp_.text}")
            assert len(hyp_.timestamp) > 0
            print("Timesteps", hyp_.timestamp)
            print()


class TestRNNTDecoding:
    @pytest.mark.unit
    def test_constructor(self):
        cfg = RNNTDecodingConfig()
        vocab = char_vocabulary()
        decoder = get_rnnt_decoder(vocab_size=len(vocab))
        joint = get_rnnt_joint(vocab_size=len(vocab))
        decoding = RNNTDecoding(decoding_cfg=cfg, decoder=decoder, joint=joint, vocabulary=vocab)
        assert decoding is not None

    @pytest.mark.unit
    def test_constructor_subword(self, tmp_tokenizer):
        cfg = RNNTDecodingConfig()
        vocab = tmp_tokenizer.vocab
        decoder = get_rnnt_decoder(vocab_size=len(vocab))
        joint = get_rnnt_joint(vocab_size=len(vocab))
        decoding = RNNTBPEDecoding(decoding_cfg=cfg, decoder=decoder, joint=joint, tokenizer=tmp_tokenizer)
        assert decoding is not None

    @pytest.mark.skipif(
        not NUMBA_RNNT_LOSS_AVAILABLE,
        reason='RNNTLoss has not been compiled with appropriate numba version.',
    )
    @pytest.mark.with_downloads
    @pytest.mark.unit
    def test_greedy_decoding_preserve_alignments(self, _rnnt_small_encoder_output):
        model, encoded, encoded_len = _rnnt_small_encoder_output

        beam = greedy_decode.GreedyRNNTInfer(
            model.decoder,
            model.joint,
            blank_index=model.joint.num_classes_with_blank - 1,
            max_symbols_per_step=5,
            preserve_alignments=True,
        )

        enc_out = encoded
        enc_len = encoded_len

        with torch.no_grad():
            hyps = beam(encoder_output=enc_out, encoded_lengths=enc_len)[0]  # type: rnnt_utils.Hypothesis
            hyp = decode_text_from_greedy_hypotheses(hyps, model.decoding)
            hyp = hyp[0]

            assert hyp.alignments is not None

            # Use the following commented print statements to check
            # the alignment of other algorithms compared to the default
            print("Text", hyp.text)
            for t in range(len(hyp.alignments)):
                t_u = []
                for u in range(len(hyp.alignments[t])):
                    logp, label = hyp.alignments[t][u]
                    assert torch.is_tensor(logp)
                    assert torch.is_tensor(label)

                    t_u.append(int(label))

                print(f"Tokens at timestamp {t} = {t_u}")
            print()

    @pytest.mark.skipif(
        not NUMBA_RNNT_LOSS_AVAILABLE,
        reason='RNNTLoss has not been compiled with appropriate numba version.',
    )
    @pytest.mark.with_downloads
    @pytest.mark.unit
    @pytest.mark.parametrize("loop_labels", [True, False])
    def test_batched_greedy_decoding_preserve_alignments(self, _rnnt_small_encoder_output, loop_labels: bool):
        """Test batched greedy decoding using non-batched decoding as a reference"""
        model, encoded, encoded_len = _rnnt_small_encoder_output

        search_algo = greedy_decode.GreedyBatchedRNNTInfer(
            model.decoder,
            model.joint,
            blank_index=model.joint.num_classes_with_blank - 1,
            max_symbols_per_step=5,
            preserve_alignments=True,
            loop_labels=loop_labels,
        )

        etalon_search_algo = greedy_decode.GreedyRNNTInfer(
            model.decoder,
            model.joint,
            blank_index=model.joint.num_classes_with_blank - 1,
            max_symbols_per_step=5,
            preserve_alignments=True,
        )

        enc_out = encoded
        enc_len = encoded_len

        with torch.no_grad():
            hyps: list[rnnt_utils.Hypothesis] = search_algo(encoder_output=enc_out, encoded_lengths=enc_len)[0]
            hyp = decode_text_from_greedy_hypotheses(hyps, model.decoding)[0]
            etalon_hyps: list[rnnt_utils.Hypothesis] = etalon_search_algo(
                encoder_output=enc_out, encoded_lengths=enc_len
            )[0]
            etalon_hyp = decode_text_from_greedy_hypotheses(etalon_hyps, model.decoding)[0]

            assert hyp.alignments is not None
            assert etalon_hyp.alignments is not None

            assert hyp.text == etalon_hyp.text
            assert len(hyp.alignments) == len(etalon_hyp.alignments)

            for t in range(len(hyp.alignments)):
                t_u = []
                for u in range(len(hyp.alignments[t])):
                    logp, label = hyp.alignments[t][u]
                    assert torch.is_tensor(logp)
                    assert torch.is_tensor(label)
                    etalon_logp, etalon_label = etalon_hyp.alignments[t][u]
                    assert label == etalon_label
                    assert torch.allclose(logp, etalon_logp, atol=1e-4, rtol=1e-4)

                    t_u.append(int(label))

    @pytest.mark.skipif(
        not NUMBA_RNNT_LOSS_AVAILABLE,
        reason='RNNTLoss has not been compiled with appropriate numba version.',
    )
    @pytest.mark.with_downloads
    @pytest.mark.unit
    @pytest.mark.parametrize(
        "beam_config",
        [
            {"search_type": "greedy"},
            {
                "search_type": "default",
                "beam_size": 2,
            },
            {
                "search_type": "alsd",
                "alsd_max_target_len": 0.5,
                "beam_size": 2,
            },
            {
                "search_type": "tsd",
                "tsd_max_sym_exp_per_step": 3,
                "beam_size": 2,
            },
            {"search_type": "maes", "maes_num_steps": 2, "maes_expansion_beta": 2, "beam_size": 2},
            {"search_type": "maes", "maes_num_steps": 3, "maes_expansion_beta": 1, "beam_size": 2},
        ],
    )
    def test_rnnt_beam_decoding_preserve_alignments(self, _rnnt_small_encoder_output, beam_config):
        beam_size = beam_config.pop("beam_size", 1)
        model, encoded, encoded_len = _rnnt_small_encoder_output
        beam = rnnt_beam_decoding.BeamRNNTInfer(
            model.decoder,
            model.joint,
            beam_size=beam_size,
            return_best_hypothesis=False,
            preserve_alignments=True,
            **beam_config,
        )

        enc_out = encoded
        enc_len = encoded_len
        blank_id = torch.tensor(model.joint.num_classes_with_blank - 1, dtype=torch.int32)

        with torch.no_grad():
            hyps = beam(encoder_output=enc_out, encoded_lengths=enc_len)[0]  # type: rnnt_utils.Hypothesis
            hyp, all_hyps = decode_text_from_nbest_hypotheses(hyps, model.decoding)
            hyp = hyp[0]  # best hypothesis
            all_hyps = all_hyps[0]

            assert hyp.alignments is not None

            if beam_config['search_type'] == 'alsd':
                assert len(all_hyps) <= int(beam_config['alsd_max_target_len'] * float(enc_len[0]))

            print("Beam search algorithm :", beam_config['search_type'])
            # Use the following commented print statements to check
            # the alignment of other algorithms compared to the default
            for idx, hyp_ in enumerate(all_hyps):  # type: (int, rnnt_utils.Hypothesis)
                print("Hyp index", idx + 1, "text :", hyp_.text)

                # Alignment length (T) must match audio length (T)
                # NOTE: increase length threshold to two to prevent intermittent failures when a word is split into subwords
                assert abs(len(hyp_.alignments) - enc_len[0]) <= 2  # 1

                for t in range(len(hyp_.alignments)):
                    t_u = []
                    for u in range(len(hyp_.alignments[t])):
                        logp, label = hyp_.alignments[t][u]
                        assert torch.is_tensor(logp)
                        assert torch.is_tensor(label)

                        t_u.append(int(label))

                    # Blank token must be the last token in the current
                    if len(t_u) > 1:
                        assert t_u[-1] == blank_id

                        # No blank token should be present in the current timestamp other than at the end
                        for token in t_u[:-1]:
                            assert token != blank_id

                    print(f"Tokens at timestamp {t} = {t_u}")
                print()

                assert len(hyp_.timestamp) > 0
                print("Timesteps", hyp_.timestamp)
                print()

    @pytest.mark.skipif(
        not NUMBA_RNNT_LOSS_AVAILABLE,
        reason='RNNTLoss has not been compiled with appropriate numba version.',
    )
    @pytest.mark.with_downloads
    @pytest.mark.unit
    @pytest.mark.parametrize(
        "model_name, decoding_strategy",
        [
            ("stt_en_conformer_transducer_small", "greedy"),
            ("stt_en_conformer_transducer_small", "greedy_batch"),
            ("stt_en_conformer_transducer_small", "beam"),
            # ("stt_en_conformer_transducer_small", "tsd"),
            ("stt_en_conformer_transducer_small", "alsd"),
            ("nvidia/parakeet-tdt_ctc-110m", "greedy"),
            ("nvidia/parakeet-tdt_ctc-110m", "greedy_batch"),
        ],
    )
    def test_subword_decoding_compute_timestamps(self, request, test_data_dir, decoding_strategy, model_name):

        if model_name == "stt_en_conformer_transducer_small":
            model, encoded, encoded_len = request.getfixturevalue("_rnnt_small_encoder_output")
        else:
            model, encoded, encoded_len = get_model_encoder_output(test_data_dir, model_name)

        cfg = DictConfig(model.cfg.decoding)
        cfg['strategy'] = decoding_strategy
        cfg['preserve_alignments'] = True
        cfg['compute_timestamps'] = True

        decoding = RNNTBPEDecoding(
            decoding_cfg=cfg, decoder=model.decoder, joint=model.joint, tokenizer=model.tokenizer
        )

        hyps = decoding.rnnt_decoder_predictions_tensor(encoded, encoded_len, return_hypotheses=True)
        if isinstance(hyps[0], list):
            BaseTimestampsTest.check_subword_timestamps(hyps[0][0], decoding)
        else:
            BaseTimestampsTest.check_subword_timestamps(hyps[0], decoding)

    @pytest.mark.skipif(
        not NUMBA_RNNT_LOSS_AVAILABLE,
        reason='RNNTLoss has not been compiled with appropriate numba version.',
    )
    @pytest.mark.with_downloads
    @pytest.mark.unit
    @pytest.mark.parametrize(
        "model_name, decoding_strategy",
        [
            ("stt_en_conformer_transducer_small", "greedy"),
            ("stt_en_conformer_transducer_small", "greedy_batch"),
            ("stt_en_conformer_transducer_small", "beam"),
            # ("stt_en_conformer_transducer_small", "tsd"),
            ("stt_en_conformer_transducer_small", "alsd"),
            ("nvidia/parakeet-tdt_ctc-110m", "greedy"),
            ("nvidia/parakeet-tdt_ctc-110m", "greedy_batch"),
        ],
    )
    def test_char_decoding_compute_timestamps(self, request, test_data_dir, decoding_strategy, model_name):

        if model_name == "stt_en_conformer_transducer_small":
            model, encoded, encoded_len = request.getfixturevalue("_rnnt_small_encoder_output")
        else:
            model, encoded, encoded_len = get_model_encoder_output(test_data_dir, model_name)

        cfg = DictConfig(model.cfg.decoding)
        cfg['strategy'] = decoding_strategy
        cfg['preserve_alignments'] = True
        cfg['compute_timestamps'] = True

        vocab = [t[0] for t in model.tokenizer.vocab]

        decoding = RNNTDecoding(decoding_cfg=cfg, decoder=model.decoder, joint=model.joint, vocabulary=vocab)

        hyps = decoding.rnnt_decoder_predictions_tensor(encoded, encoded_len, return_hypotheses=True)

        if isinstance(hyps[0], list):
            BaseTimestampsTest.check_char_timestamps(hyps[0][0], decoding)
        else:
            BaseTimestampsTest.check_char_timestamps(hyps[0], decoding)

    @pytest.mark.skipif(
        not NUMBA_RNNT_LOSS_AVAILABLE,
        reason='RNNTLoss has not been compiled with appropriate numba version.',
    )
    @pytest.mark.with_downloads
    @pytest.mark.unit
    @pytest.mark.parametrize("use_cuda_graph_decoder", [True, False])
    @pytest.mark.parametrize("use_lm", [True, False])
    @pytest.mark.parametrize("use_boosting_tree", [True, False])
    @pytest.mark.parametrize("enable_per_stream_biasing", [True, False])
    def test_tdt_greedy_decoding(
        self,
        test_data_dir,
        use_cuda_graph_decoder: bool,
        use_lm: bool,
        use_boosting_tree: bool,
        enable_per_stream_biasing: bool,
    ):
        kenlm_model_path = Path(test_data_dir) / "asr/kenlm_ngram_lm/parakeet-tdt_ctc-110m-libri-1024.kenlm.tmp.arpa"
        boosting_tree = BoostingTreeModelConfig(key_phrases_list=["hello", "nvidia"]) if use_boosting_tree else None
        check_tdt_greedy_decoding(
            test_data_dir,
            use_cuda_graph_decoder=use_cuda_graph_decoder,
            lm_path=kenlm_model_path if use_lm else None,
            boosting_tree=boosting_tree,
            enable_per_stream_biasing=enable_per_stream_biasing,
        )

    @pytest.mark.unit
    @pytest.mark.parametrize("max_symbols_per_step", [1, 10])
    def test_tdt_greedy_batched_token_duration_is_batch_invariant(self, max_symbols_per_step: int):
        """Decoding an utterance alone must give the same token durations as decoding it in a batch.

        `token_duration` is turned into the TDT end timestamp by `RNNTDecoding._compute_offsets_tdt`
        (`end_offset = start_offset + token_duration`), so a batch-dependent duration means
        batch-dependent end timestamps.
        """
        vocab = char_vocabulary()[:3]
        durations = [0, 1, 2, 4]
        decoder = get_rnnt_decoder(vocab_size=len(vocab))
        joint = get_rnnt_joint(vocab_size=len(vocab), num_extra_outputs=len(durations))

        generator = torch.Generator().manual_seed(37)
        encoder_output = torch.randn(4, 4, 12, generator=generator)
        encoded_lengths = torch.tensor([12, 4, 9, 5], dtype=torch.int32)

        def decode(encoder_output, encoded_lengths):
            decoding_algo = greedy_decode.GreedyBatchedTDTInfer(
                decoder,
                joint,
                blank_index=len(vocab),
                durations=durations,
                max_symbols_per_step=max_symbols_per_step,
                include_duration=True,
                use_cuda_graph_decoder=False,
            )
            with torch.no_grad():
                return decoding_algo(encoder_output=encoder_output, encoded_lengths=encoded_lengths)[0]

        batched_hyps = decode(encoder_output, encoded_lengths)

        for i, batched_hyp in enumerate(batched_hyps):
            length = encoded_lengths[i : i + 1]
            alone_hyp = decode(encoder_output[i : i + 1, :, : int(length)], length)[0]

            assert torch.equal(alone_hyp.y_sequence, batched_hyp.y_sequence), f"tokens differ for utterance {i}"
            assert torch.equal(alone_hyp.timestamp, batched_hyp.timestamp), f"timestamps differ for utterance {i}"
            assert torch.equal(
                alone_hyp.token_duration, batched_hyp.token_duration
            ), f"token durations differ for utterance {i}: {alone_hyp.token_duration} vs {batched_hyp.token_duration}"

    @pytest.mark.skipif(
        not NUMBA_RNNT_LOSS_AVAILABLE,
        reason='RNNTLoss has not been compiled with appropriate numba version.',
    )
    @pytest.mark.with_downloads
    @pytest.mark.unit
    @pytest.mark.parametrize(
        "beam_config",
        [
            {
                "search_type": "default",
                "beam_size": 2,
            },
            {"search_type": "maes", "maes_num_steps": 2, "maes_expansion_beta": 2, "beam_size": 2},
            {"search_type": "maes", "maes_num_steps": 2, "maes_expansion_beta": 1, "beam_size": 4},
        ],
    )
    def test_tdt_beam_decoding(self, test_data_dir, beam_config):
        check_beam_decoding(test_data_dir, beam_config)

    @pytest.mark.skipif(
        not NUMBA_RNNT_LOSS_AVAILABLE,
        reason='RNNTLoss has not been compiled with appropriate numba version.',
    )
    @pytest.mark.with_downloads
    @pytest.mark.unit
    @pytest.mark.parametrize(
        "beam_config",
        [
            {
                "search_type": "maes",
                "maes_num_steps": 2,
                "maes_expansion_beta": 1,
                "beam_size": 4,
                "ngram_lm_alpha": 0.3,
            },
        ],
    )
    def test_tdt_beam_decoding_with_kenlm(self, test_data_dir, beam_config):
        # skipping if kenlm is not installed
        pytest.importorskip("kenlm", reason="Skipping test because 'kenlm' is not installed.")

        kenlm_model_path = os.path.join(
            test_data_dir, "asr", "kenlm_ngram_lm", "parakeet-tdt_ctc-110m-libri-1024.kenlm.tmp.arpa"
        )
        beam_config["ngram_lm_model"] = kenlm_model_path
        check_beam_decoding(test_data_dir, beam_config)


class TestRNNTTimestamps(BaseTimestampsTest):
    """RNNT-specific timestamp tests that inherit from BaseTimestampsTest"""

    def _convert_offsets(self, offsets):
        result = copy.deepcopy(offsets)
        for offset in result:
            offset['char'] = [offset['char']]
        return result

    @property
    def char_offsets_chars(self):
        return self._convert_offsets(super().char_offsets_chars)

    @property
    def char_offsets_wpe(self):
        return self._convert_offsets(super().char_offsets_wpe)

    @property
    def char_offsets_bpe(self):
        return self._convert_offsets(super().char_offsets_bpe)

    @property
    def encoded_char_offsets_bpe(self):
        return self._convert_offsets(super().encoded_char_offsets_bpe)

    @cached_property
    def decoding_char(self):
        cfg = RNNTDecodingConfig()
        vocab = char_vocabulary()
        decoder = get_rnnt_decoder(vocab_size=len(vocab))
        joint = get_rnnt_joint(vocab_size=len(vocab))
        decoding = RNNTDecoding(decoding_cfg=cfg, decoder=decoder, joint=joint, vocabulary=vocab)
        return decoding

    @cached_property
    def decoding_subword_wpe(self):
        cfg = RNNTDecodingConfig()
        vocab = self.tmp_tokenizer.vocab
        decoder = get_rnnt_decoder(vocab_size=len(vocab))
        joint = get_rnnt_joint(vocab_size=len(vocab))
        decoding = RNNTBPEDecoding(decoding_cfg=cfg, decoder=decoder, joint=joint, tokenizer=self.tmp_tokenizer)
        return decoding

    @cached_property
    def decoding_subword_bpe(self):
        vocab = self.bpe_tokenizer.vocab
        cfg = RNNTDecodingConfig()
        decoder = get_rnnt_decoder(vocab_size=len(vocab))
        joint = get_rnnt_joint(vocab_size=len(vocab))
        decoding = RNNTBPEDecoding(decoding_cfg=cfg, decoder=decoder, joint=joint, tokenizer=self.bpe_tokenizer)
        return decoding

    @pytest.mark.unit
    def test_word_offsets_subword_wpe(self, tmp_tokenizer):
        self.tmp_tokenizer = tmp_tokenizer
        super().test_word_offsets_subword_wpe()

    @pytest.mark.unit
    def test_word_offsets_subword_wpe_other_delimiter(self, tmp_tokenizer):
        self.tmp_tokenizer = tmp_tokenizer
        super().test_word_offsets_subword_wpe_other_delimiter()


@pytest.mark.unit
@pytest.mark.with_downloads
def test_transcribe_timestamps_no_decoder_reinstantiation(stt_en_fastconformer_transducer_large, test_data_dir):
    """
    Test that calling transcribe with timestamps=True multiple times
    does not reinstantiate the decoder.

    Regression test for the fix that avoids calling change_decoding_strategy()
    when compute_timestamps is already set to the desired value.
    """
    model = stt_en_fastconformer_transducer_large
    audio_file = os.path.join(test_data_dir, "asr/test/an4/wav/cen3-mjwl-b.wav")

    # First call - may change decoding strategy
    _ = model.transcribe(audio_file, timestamps=True)

    # Get reference to decoding algorithm after first call
    decoding_after_first_call = model.decoding.decoding

    # Second call - should NOT reinstantiate decoder
    _ = model.transcribe(audio_file, timestamps=True)

    # Verify decoder is the same object (not reinstantiated)
    assert model.decoding.decoding is decoding_after_first_call, (
        "Decoder was reinstantiated on second transcribe call with timestamps=True. "
        "This indicates change_decoding_strategy() was called unnecessarily."
    )


def make_tdt_tensor_decoder(
    token: int = 0,
    duration: int = 0,
    device: str = "cpu",
    graphs: bool = False,
    blank_on_feature: bool = False,
    **kwargs,
) -> greedy_decode.GreedyBatchedTDTInfer:
    """A greedy TDT decoder whose joint always emits ``token`` with the duration at index ``duration`` of [0, 1, 3].

    With ``blank_on_feature``, a frame whose first encoder feature is positive emits the blank instead.
    ``kwargs`` are further options of the decoder, such as ``preserve_alignments``.
    The networks come from config dictionaries, so that the decoder artifact can serialize them.
    """
    decoder = Serialization.from_config_dict(
        OmegaConf.create(
            {
                "_target_": "nemo.collections.asr.modules.RNNTDecoder",
                "prednet": {"pred_hidden": 8, "pred_rnn_layers": 1},
                "vocab_size": 2,
            }
        )
    ).to(device)
    joint = Serialization.from_config_dict(
        OmegaConf.create(
            {
                "_target_": "nemo.collections.asr.modules.RNNTJoint",
                "jointnet": {"encoder_hidden": 4, "pred_hidden": 8, "joint_hidden": 8, "activation": "relu"},
                "num_classes": 2,
                "num_extra_outputs": 3,
                "log_softmax": False,
            }
        )
    ).to(device)
    with torch.no_grad():
        for parameter in joint.parameters():
            parameter.zero_()
        joint.joint_net[-1].bias[token] = 10
        joint.joint_net[-1].bias[3 + duration] = 10
        if blank_on_feature:
            joint.enc.weight[0, 0] = 1
            joint.joint_net[-1].weight[2, 0] = 20
    return greedy_decode.GreedyBatchedTDTInfer(
        decoder.eval(),
        joint.eval(),
        blank_index=2,
        durations=[0, 1, 3],
        max_symbols_per_step=2,
        include_duration=True,
        use_cuda_graph_decoder=graphs,
        **kwargs,
    )


class TestGreedyBatchedTDTInferTensors:
    """The tensor interface ``decode_tensors`` that the TDT serving examples call."""

    @pytest.mark.unit
    @pytest.mark.parametrize("token,duration,expected", [(0, 0, [8, 4, 0]), (2, 0, [0, 0, 0]), (1, 2, [2, 1, 0])])
    def test_complete_loop(self, token, duration, expected):
        infer = make_tdt_tensor_decoder(token, duration)
        result = infer.decode_tensors(torch.randn(3, 4, 4), torch.tensor([4, 2, 0]))
        assert result.lengths.tolist() == expected
        for b, length in enumerate(expected):
            assert result.tokens[b, :length].tolist() == [token] * length
            assert result.tokens[b, length:].eq(-1).all()
            if length:
                timestamps = (
                    [t for t in range([4, 2, 0][b]) for _ in range(2)]
                    if duration == 0
                    else list(range(0, [4, 2, 0][b], 3))
                )
                assert result.timestamps[b, :length].tolist() == timestamps
                assert result.durations[b, :length].tolist() == [[0, 1, 3][duration]] * length
        snapshot = tuple(t.clone() for t in result)
        infer.decode_tensors(torch.randn(1, 4, 2), torch.tensor([1]))
        for value, saved in zip(result, snapshot):
            torch.testing.assert_close(value, saved, rtol=0, atol=0)

    @pytest.mark.unit
    def test_matches_forward_hypotheses(self):
        infer = make_tdt_tensor_decoder(1, 2)
        encoded, lengths = torch.randn(2, 4, 7), torch.tensor([7, 3])
        result = infer.decode_tensors(encoded, lengths)
        hypotheses = infer(encoder_output=encoded, encoded_lengths=lengths)[0]
        for b, hypothesis in enumerate(hypotheses):
            count = result.lengths[b].item()
            assert hypothesis.y_sequence.tolist() == result.tokens[b, :count].tolist()
            assert list(hypothesis.timestamp) == result.timestamps[b, :count].tolist()
            assert list(hypothesis.token_duration) == result.durations[b, :count].tolist()

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "options",
        [
            {"preserve_alignments": True},
            {"preserve_frame_confidence": True},
            {"preserve_frame_confidence": True, "exclude_blank_from_confidence": True},
        ],
    )
    @pytest.mark.parametrize("blank_only", [True, False])
    def test_recorded_blank_steps_are_no_tokens(self, options, blank_only):
        # every step advances one frame; in the mixed case the frames with a positive first feature emit the blank
        infer = make_tdt_tensor_decoder(2 if blank_only else 1, 1, blank_on_feature=True, **options)
        encoded, lengths = torch.zeros(2, 4, 6), torch.tensor([6, 3])
        encoded[0, 0, [0, 2, 3]] = 1
        encoded[1, 0, 1] = 1
        result = infer.decode_tensors(encoded, lengths)
        expected = [[], []] if blank_only else [[1, 4, 5], [0, 2]]
        assert result.lengths.tolist() == [len(frames) for frames in expected]
        assert result.tokens.shape[1] == max(1, max(len(frames) for frames in expected))
        hypotheses = infer(encoder_output=encoded, encoded_lengths=lengths)[0]
        for b, (hypothesis, frames) in enumerate(zip(hypotheses, expected)):
            count = len(frames)
            assert result.tokens[b, :count].tolist() == hypothesis.y_sequence.tolist() == [1] * count
            assert result.timestamps[b, :count].tolist() == list(hypothesis.timestamp) == frames
            assert result.durations[b, :count].tolist() == list(hypothesis.token_duration) == [1] * count
            assert result.tokens[b, count:].eq(-1).all()
            assert result.timestamps[b, count:].eq(-1).all()
            assert result.durations[b, count:].eq(0).all()

    @pytest.mark.unit
    @pytest.mark.run_only_on("GPU")
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
    def test_recorded_blank_steps_with_graphs_and_smaller_batch(self):
        infer = make_tdt_tensor_decoder(
            1, 1, device="cuda", graphs=True, blank_on_feature=True, preserve_alignments=True
        )
        # the graph keeps the hypotheses of the largest batch; the second batch is smaller
        for blank_frames in ([[0, 2, 3], [1], [], [0, 1, 2, 3, 4, 5]], [[5], [0, 4]]):
            encoded = torch.zeros(len(blank_frames), 4, 6, device="cuda")
            for b, frames in enumerate(blank_frames):
                encoded[b, 0, frames] = 1
            lengths = torch.full([len(blank_frames)], 6, device="cuda")
            result = infer.decode_tensors(encoded, lengths)
            hypotheses = infer(encoder_output=encoded, encoded_lengths=lengths)[0]
            for b, (hypothesis, frames) in enumerate(zip(hypotheses, blank_frames)):
                expected = [frame for frame in range(6) if frame not in frames]
                count = result.lengths[b].item()
                assert result.tokens[b, :count].tolist() == hypothesis.y_sequence.tolist() == [1] * len(expected)
                assert result.timestamps[b, :count].tolist() == list(hypothesis.timestamp) == expected
                assert result.tokens[b, count:].eq(-1).all()
        assert infer.decoding_computer.cuda_graphs_mode is not None

    @pytest.mark.unit
    @pytest.mark.parametrize("lengths", [[-1, 2], [5, 2]])
    def test_reject_invalid_lengths(self, lengths):
        with pytest.raises(ValueError, match="Encoded lengths"):
            make_tdt_tensor_decoder().decode_tensors(torch.randn(2, 4, 4), torch.tensor(lengths))

    @pytest.mark.unit
    def test_requires_label_looping_with_durations(self):
        infer = make_tdt_tensor_decoder()
        without_durations = greedy_decode.GreedyBatchedTDTInfer(
            infer.decoder, infer.joint, blank_index=2, durations=[0, 1, 3], max_symbols_per_step=2
        )
        with pytest.raises(ValueError, match="include_duration"):
            without_durations.decode_tensors(torch.randn(1, 4, 4), torch.tensor([4]))
        no_pad = RNNTDecoder(prednet={"pred_hidden": 8, "pred_rnn_layers": 1}, vocab_size=2, blank_as_pad=False)
        without_computer = greedy_decode.GreedyBatchedTDTInfer(
            no_pad, infer.joint, blank_index=2, durations=[0, 1, 3], max_symbols_per_step=2, include_duration=True
        )
        assert without_computer.decoding_computer is None
        with pytest.raises(ValueError, match="blank_as_pad"):
            without_computer.decode_tensors(torch.randn(1, 4, 4), torch.tensor([4]))

    @pytest.mark.unit
    @pytest.mark.run_only_on("GPU")
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
    def test_graph_reuse_and_batch_changes(self):
        infer = make_tdt_tensor_decoder(device="cuda", graphs=True)
        for lengths in ([4, 2, 0], [1], [0, 0], [5, 3, 2, 1]):
            encoded = torch.randn(len(lengths), 4, max(1, max(lengths)), device="cuda")
            out = infer.decode_tensors(encoded, torch.tensor(lengths))
            assert out.lengths.tolist() == [2 * length for length in lengths]
        assert infer.decoding_computer.cuda_graphs_mode is not None

    @pytest.mark.unit
    @pytest.mark.run_only_on("GPU")
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
    @pytest.mark.parametrize("force_partial", [False, True])
    def test_graph_replay_after_another_instance_captures(self, force_partial):
        first = make_tdt_tensor_decoder(device="cuda", graphs=True)
        second = make_tdt_tensor_decoder(token=1, device="cuda", graphs=True)
        if force_partial:
            for infer in (first, second):
                computer = infer.decoding_computer
                computer.force_cuda_graphs_mode(computer.CudaGraphsMode.NO_WHILE_LOOPS)

        def check(infer, frames, token):
            lengths = torch.tensor([frames, frames // 2], device="cuda")
            result = infer.decode_tensors(torch.randn(2, 4, frames, device="cuda"), lengths)
            assert result.lengths.tolist() == [2 * frames, 2 * (frames // 2)]
            for batch, count in enumerate(result.lengths.tolist()):
                assert result.tokens[batch, :count].tolist() == [token] * count
            return result

        check(first, 4, 0)
        computer = first.decoding_computer
        if force_partial:
            assert computer.cuda_graphs_mode is computer.CudaGraphsMode.NO_WHILE_LOOPS
        saved = check(first, 400, 0)
        snapshot = tuple(value.clone() for value in saved)
        check(second, 4, 1)
        torch.cuda.empty_cache()
        check(first, 4, 0)
        check(second, 450, 1)
        torch.cuda.empty_cache()
        check(first, 400, 0)
        for value, expected in zip(saved, snapshot):
            torch.testing.assert_close(value, expected, atol=0, rtol=0)


def _disable_encoder_triton_subsampling(model: ASRModel) -> None:
    conv = getattr(getattr(getattr(model, "encoder", None), "pre_encode", None), "conv", None)
    if hasattr(conv, "fuse_triton"):
        conv.fuse_triton = False


def _encode_an4_sample(model: ASRModel, data_dir: str) -> tuple[torch.Tensor, torch.Tensor]:
    audio_filepath = os.path.join(data_dir, 'asr', 'test', 'an4', 'wav', 'cen3-fjlp-b.wav')
    audio, _ = load_audio(audio_filepath, target_sr=16000)
    with torch.no_grad():
        model.to(device='cpu')
        model.preprocessor.featurizer.dither = 0.0
        model.preprocessor.featurizer.pad_to = 0
        model.eval()
        input_signal = audio.unsqueeze(0)
        input_signal_length = torch.tensor([len(audio)], dtype=torch.int32)
        encoded, encoded_len = model(input_signal=input_signal, input_signal_length=input_signal_length)
    return encoded, encoded_len
