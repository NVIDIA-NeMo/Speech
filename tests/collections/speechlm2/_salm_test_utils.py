# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small real language-model inputs for SpeechLM2 integration tests."""

from pathlib import Path

import torch
from omegaconf import DictConfig
from tokenizers.models import BPE
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, LlamaTokenizer
from transformers.convert_slow_tokenizer import SentencePieceExtractor

from nemo.collections.asr.models.rnnt_bpe_models import EncDecRNNTBPEModel


def create_salm_asr_checkpoints(checkpoint_dir: Path, test_data_dir: str, asr_num_layers: int) -> tuple[Path, Path]:
    """Save a small Llama and ASR checkpoint while preserving the caller's CPU RNG.

    Args:
        checkpoint_dir: Destination for the real Hugging Face and NeMo checkpoints.
        test_data_dir: Repository test assets containing the Llama and ASR tokenizers.
        asr_num_layers: Number of Conformer layers needed by the feature-extraction test.

    Returns:
        Paths to the Llama directory and ASR checkpoint.
    """
    llm_path = checkpoint_dir / "llm"
    asr_path = checkpoint_dir / "asr.nemo"
    durations = [0, 1, 2, 3, 4]
    # Exercise real checkpoint loading and inference without loading billion-parameter models.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(0)
        tokenizer_model = Path(test_data_dir) / "multimodal/tiny-neva/tokenizer_add_special.model"
        tokenizer = LlamaTokenizer(
            **SentencePieceExtractor(str(tokenizer_model)).extract(BPE), legacy=True, add_prefix_space=True
        )
        tokenizer.add_special_tokens({"additional_special_tokens": ["<|audioplaceholder|>"]})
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
                    "n_layers": asr_num_layers,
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
                "tokenizer": {"dir": str(Path(test_data_dir) / "asr/tokenizers/an4_spe_128"), "type": "bpe"},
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
    return llm_path, asr_path


def create_duplex_llm_config(config_dir: Path, tokenizer_source: str) -> Path:
    """Save a small Llama architecture while retaining the original duplex tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True)
    config = LlamaConfig(
        vocab_size=max(tokenizer.get_vocab().values()) + 1,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    config.save_pretrained(config_dir)
    return config_dir
