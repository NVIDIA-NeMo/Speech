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

import pytest
import torch
from omegaconf import DictConfig
from tokenizers.models import BPE
from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizer
from transformers.convert_slow_tokenizer import SentencePieceExtractor

from nemo.collections.asr.models.rnnt_bpe_models import EncDecRNNTBPEModel
from nemo.collections.common.tokenizers.sentencepiece_tokenizer import create_spt_model


@pytest.fixture(scope="module")
def cuda_default_device():
    """
    Use CUDA as torch's default device for one test module, then restore the previous default.

    ``torch.set_default_device`` is process-wide. Calling it at import time leaks into every other module collected
    in the same pytest session (pytest imports all modules before running any test), which makes device-agnostic tests
    elsewhere run on CUDA and fail with device mismatches. Opt a module in with
    ``pytestmark = pytest.mark.usefixtures("cuda_default_device")``, and request this fixture explicitly from
    module-scoped fixtures that build models or tensors, so that they are created on CUDA too.
    """
    if not torch.cuda.is_available():
        yield
        return
    previous = torch.get_default_device()
    torch.set_default_device("cuda")
    try:
        yield
    finally:
        torch.set_default_device(previous)


@pytest.fixture(scope="module")
def salm_asr_decoder_checkpoints(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    """Create small real checkpoints for SALM adapter training and generation tests."""
    checkpoint_dir = tmp_path_factory.mktemp("salm_asr_decoder")
    llm_path = checkpoint_dir / "llm"
    asr_path = checkpoint_dir / "asr.nemo"
    durations = [0, 1, 2, 3, 4]
    audio_locator_tag = "<|audioplaceholder|>"
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(0)
        corpus = checkpoint_dir / "corpus.txt"
        corpus.write_text("Repeat after me: Some text transcription. [INST] [/INST] >> <<\n")
        tokenizer_model = checkpoint_dir / "tokenizer.model"
        create_spt_model(
            str(corpus),
            vocab_size=128,
            sample_size=-1,
            do_lower_case=False,
            tokenizer_type="bpe",
            output_dir=str(checkpoint_dir),
            bos=True,
            eos=True,
        )
        tokenizer = LlamaTokenizer(
            **SentencePieceExtractor(str(tokenizer_model)).extract(BPE), legacy=True, add_prefix_space=True
        )
        tokenizer.add_special_tokens({"additional_special_tokens": [audio_locator_tag]})
        tokenizer.save_pretrained(llm_path)
        LlamaForCausalLM(
            LlamaConfig(
                vocab_size=len(tokenizer),
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=1024,
                bos_token_id=tokenizer.bos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.unk_token_id,
            )
        ).save_pretrained(llm_path)
        asr_cfg = DictConfig(
            {
                "sample_rate": 16000,
                "preprocessor": {
                    "_target_": "nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
                    "sample_rate": 16000,
                    "features": 8,
                    "n_fft": 256,
                    "window_size": 0.016,
                    "window_stride": 0.01,
                    "dither": 0.0,
                    "pad_to": 0,
                },
                "encoder": {
                    "_target_": "nemo.collections.asr.modules.ConformerEncoder",
                    "feat_in": 8,
                    "n_layers": 5,
                    "d_model": 8,
                    "n_heads": 2,
                    "subsampling": "dw_striding",
                    "subsampling_factor": 8,
                    "subsampling_conv_channels": 8,
                    "ff_expansion_factor": 2,
                    "conv_kernel_size": 3,
                    "dropout": 0.0,
                    "dropout_pre_encoder": 0.0,
                    "dropout_att": 0.0,
                },
                "model_defaults": {"enc_hidden": 8, "pred_hidden": 8, "tdt_durations": durations},
                "tokenizer": {"dir": str(checkpoint_dir), "type": "bpe"},
                "decoder": {
                    "_target_": "nemo.collections.asr.modules.RNNTDecoder",
                    "prednet": {"pred_hidden": 8, "pred_rnn_layers": 1},
                },
                "joint": {
                    "_target_": "nemo.collections.asr.modules.RNNTJoint",
                    "num_extra_outputs": len(durations),
                    "jointnet": {"joint_hidden": 8, "activation": "relu"},
                },
                "decoding": {
                    "strategy": "greedy_batch",
                    "model_type": "tdt",
                    "durations": durations,
                    "greedy": {"max_symbols": 5, "use_cuda_graph_decoder": False},
                },
                "loss": {"loss_name": "tdt", "tdt_kwargs": {"durations": durations, "sigma": 0.02}},
            }
        )
        EncDecRNNTBPEModel(asr_cfg).save_to(str(asr_path))
    return str(llm_path), str(asr_path)
