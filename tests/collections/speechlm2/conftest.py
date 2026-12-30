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

import copy
import os
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Callable

import pytest
import torch
from omegaconf import DictConfig
from tokenizers.models import BPE
from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizer, Qwen3Config, Qwen3ForCausalLM
from transformers.convert_slow_tokenizer import SentencePieceExtractor

from nemo.collections.asr.models import EncDecSpeakerLabelModel
from nemo.collections.asr.models.rnnt_bpe_models import EncDecRNNTBPEModel
from nemo.collections.common.tokenizers.sentencepiece_tokenizer import create_spt_model
from nemo.collections.tts.models import AudioCodecModel

_MAX_CPU_TEST_THREADS = 4


@pytest.fixture(scope="session", autouse=True)
def _cap_cpu_torch_threads(request):
    """Avoid OpenMP/BLAS thread oversubscription on many-core CI hosts when OMP_NUM_THREADS is unset."""
    is_cpu_run = not torch.cuda.is_available() or bool(getattr(request.config.option, "cpu", False))
    if not is_cpu_run or os.environ.get("OMP_NUM_THREADS") is not None:
        yield
        return
    previous = torch.get_num_threads()
    if previous <= _MAX_CPU_TEST_THREADS:
        yield
        return
    torch.set_num_threads(_MAX_CPU_TEST_THREADS)
    with ExitStack() as stack:
        with suppress(ImportError):
            import threadpoolctl

            stack.enter_context(threadpoolctl.threadpool_limits(limits=_MAX_CPU_TEST_THREADS))
        try:
            yield
        finally:
            torch.set_num_threads(previous)


@pytest.fixture
def disable_triton_autotune_benchmarking(monkeypatch):
    """Select the smallest valid Triton autotune config without benchmarking all candidates."""
    try:
        from triton.compiler.errors import CompileTimeAssertionFailure
        from triton.runtime.autotuner import Autotuner
        from triton.runtime.errors import OutOfResources, PTXASError
    except ImportError:
        return

    monkeypatch.setattr(
        Autotuner,
        "run",
        _build_fast_autotuner_run((OutOfResources, CompileTimeAssertionFailure, PTXASError)),
    )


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


@pytest.fixture(scope="session")
def speechlm2_tiny_llama_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Create a tiny real LlamaForCausalLM + BPE tokenizer checkpoint for offline speechlm2 tests."""
    checkpoint_dir = tmp_path_factory.mktemp("speechlm2_tiny_llama")
    llm_path = checkpoint_dir / "llm"
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(0)
        tokenizer = _build_bpe_llama_tokenizer(
            checkpoint_dir,
            corpus_text=("hi hello ok okay Repeat after me: Some text transcription. [INST] [/INST] >> <<\n") * 5,
            additional_special_tokens=["<|audioplaceholder|>", "<SPECIAL_12>"],
        )
        tokenizer.save_pretrained(llm_path)
        LlamaForCausalLM(
            LlamaConfig(
                vocab_size=len(tokenizer),
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=512,
                bos_token_id=tokenizer.bos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.unk_token_id,
            )
        ).save_pretrained(llm_path)
    return str(llm_path)


@pytest.fixture(scope="session")
def speechlm2_tiny_qwen3_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Create a tiny real Qwen3ForCausalLM + tokenizer checkpoint for offline SALMAutomodel tests."""
    checkpoint_dir = tmp_path_factory.mktemp("speechlm2_tiny_qwen3")
    llm_path = checkpoint_dir / "qwen3"
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(0)
        tokenizer = _build_bpe_llama_tokenizer(
            checkpoint_dir,
            corpus_text=("hi hello ok okay Repeat after me: Some text transcription.\n") * 5,
            additional_special_tokens=["<|audioplaceholder|>", "<|im_start|>", "<|im_end|>"],
        )
        tokenizer.save_pretrained(llm_path)
        Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=len(tokenizer),
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=512,
                bos_token_id=tokenizer.bos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.unk_token_id,
            )
        ).save_pretrained(llm_path)
    return str(llm_path)


@pytest.fixture(scope="session")
def speechlm2_tiny_eartts_tokenizer(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Create a tiny fast BPE tokenizer matching EAR-TTS special tokens and multi-token alignment."""
    checkpoint_dir = tmp_path_factory.mktemp("speechlm2_tiny_eartts_tok")
    tok_path = checkpoint_dir / "tokenizer"
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(0)
        tokenizer = _build_bpe_llama_tokenizer(
            checkpoint_dir,
            corpus_text=("hi hello ok ay Repeat after me: Some text transcription.\n") * 5,
            additional_special_tokens=["<SPECIAL_12>"],
        )
        tokenizer.save_pretrained(tok_path)
    return str(tok_path)


@pytest.fixture(scope="session")
def speechlm2_tiny_audio_codec_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Create a tiny 22.05kHz, 8-codebook AudioCodecModel .nemo checkpoint for offline S2S tests."""
    checkpoint_dir = tmp_path_factory.mktemp("speechlm2_tiny_codec")
    codec_path = checkpoint_dir / "audio_codec.nemo"
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(0)
        _build_tiny_audio_codec_model().save_to(str(codec_path))
    return str(codec_path)


@pytest.fixture(scope="session")
def speechlm2_tiny_scoring_asr_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Create a tiny EncDecRNNTBPEModel .nemo checkpoint (with Triton disabled) for offline ASRBLEU scoring."""
    checkpoint_dir = tmp_path_factory.mktemp("speechlm2_tiny_scoring_asr")
    asr_path = checkpoint_dir / "scoring_asr.nemo"
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(0)
        _build_tiny_scoring_asr_model(checkpoint_dir).save_to(str(asr_path))
    return str(asr_path)


@pytest.fixture(scope="session")
def speechlm2_tiny_speaker_encoder_factory() -> Callable[[], EncDecSpeakerLabelModel]:
    """Return a factory for a tiny EncDecSpeakerLabelModel used by offline SECS scoring tests."""
    return _build_tiny_speaker_encoder


def _build_bpe_llama_tokenizer(
    work_dir: Path,
    corpus_text: str,
    additional_special_tokens: list[str],
    vocab_size: int = 128,
) -> LlamaTokenizer:
    corpus = work_dir / "corpus.txt"
    corpus.write_text(corpus_text)
    create_spt_model(
        str(corpus),
        vocab_size=vocab_size,
        sample_size=-1,
        do_lower_case=False,
        tokenizer_type="bpe",
        output_dir=str(work_dir),
        bos=True,
        eos=True,
    )
    tokenizer = LlamaTokenizer(
        **SentencePieceExtractor(str(work_dir / "tokenizer.model")).extract(BPE),
        legacy=True,
        add_prefix_space=True,
    )
    if additional_special_tokens:
        tokenizer.add_special_tokens({"additional_special_tokens": additional_special_tokens})
    return tokenizer


def _build_tiny_audio_codec_model() -> AudioCodecModel:
    codec_cfg = DictConfig(
        {
            "sample_rate": 22050,
            "samples_per_frame": 1024,
            "loss_resolutions": [[32, 8, 32]],
            "mel_loss_dims": [5],
            "commit_loss_scale": 0.0,
            "audio_encoder": {
                "_target_": "nemo.collections.tts.modules.audio_codec_modules.HiFiGANEncoder",
                "down_sample_rates": [2, 2, 4, 8, 8],
                "encoded_dim": 16,
                "base_channels": 4,
                "activation": "lrelu",
                "resblock_kernel_sizes": [3],
                "resblock_dilation_sizes": [1],
            },
            "audio_decoder": {
                "_target_": "nemo.collections.tts.modules.audio_codec_modules.HiFiGANDecoder",
                "up_sample_rates": [8, 8, 4, 2, 2],
                "input_dim": 16,
                "base_channels": 32,
                "resblock_kernel_sizes": [3],
                "resblock_dilation_sizes": [1],
            },
            "vector_quantizer": {
                "_target_": "nemo.collections.tts.modules.audio_codec_modules.GroupFiniteScalarQuantizer",
                "num_groups": 8,
                "num_levels_per_group": [3, 3],
            },
            "discriminator": {
                "_target_": "nemo.collections.tts.modules.audio_codec_modules.Discriminator",
                "discriminators": [
                    {
                        "_target_": "nemo.collections.tts.modules.encodec_modules.MultiResolutionDiscriminatorSTFT",
                        "resolutions": [[64, 16, 64]],
                    }
                ],
            },
            "generator_loss": {"_target_": "nemo.collections.tts.losses.audio_codec_loss.GeneratorSquaredLoss"},
            "discriminator_loss": {
                "_target_": "nemo.collections.tts.losses.audio_codec_loss.DiscriminatorSquaredLoss",
            },
        }
    )
    return AudioCodecModel(codec_cfg)


def _build_tiny_scoring_asr_model(work_dir: Path) -> EncDecRNNTBPEModel:
    durations = [0, 1, 2, 3, 4]
    corpus = work_dir / "asr_corpus.txt"
    corpus.write_text(("hi hello ok okay transcription\n") * 5)
    create_spt_model(
        str(corpus),
        vocab_size=64,
        sample_size=-1,
        do_lower_case=False,
        tokenizer_type="bpe",
        output_dir=str(work_dir),
        bos=True,
        eos=True,
    )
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
                "n_layers": 1,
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
                "use_triton": False,
            },
            "model_defaults": {"enc_hidden": 8, "pred_hidden": 8, "tdt_durations": durations},
            "tokenizer": {"dir": str(work_dir), "type": "bpe"},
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
    return EncDecRNNTBPEModel(asr_cfg)


def _build_tiny_speaker_encoder() -> EncDecSpeakerLabelModel:
    se_cfg = DictConfig(
        {
            "preprocessor": {
                "_target_": "nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
                "sample_rate": 16000,
                "features": 16,
                "n_fft": 256,
                "window_size": 0.016,
                "window_stride": 0.01,
                "dither": 0.0,
            },
            "encoder": {
                "_target_": "nemo.collections.asr.modules.ConvASREncoder",
                "feat_in": 16,
                "activation": "relu",
                "conv_mask": True,
                "jasper": [
                    {
                        "filters": 16,
                        "repeat": 1,
                        "kernel": [1],
                        "stride": [1],
                        "dilation": [1],
                        "dropout": 0.0,
                        "residual": False,
                        "separable": False,
                    }
                ],
            },
            "decoder": {
                "_target_": "nemo.collections.asr.modules.SpeakerDecoder",
                "feat_in": 16,
                "num_classes": 2,
                "pool_mode": "attention",
                "emb_sizes": 16,
            },
        }
    )
    return EncDecSpeakerLabelModel(cfg=se_cfg).eval()


def _build_fast_autotuner_run(retry_errors: tuple[type[BaseException], ...]) -> Callable:
    def _run_first_valid_config(self, *args, **kwargs):
        self.nargs = dict(zip(self.arg_names, args))
        if len(self.configs) > 1:
            all_args = {**self.nargs, **kwargs}
            _args = {k: v for k, v in all_args.items() if k in self.arg_names}
            key = [_args[k] for k in self.keys if k in _args]
            for _, arg in _args.items():
                if hasattr(arg, "dtype"):
                    key.append(str(arg.dtype))
            key = tuple(key)
            if key not in self.cache:
                pruned = list(self.prune_configs(kwargs))
                smallest = min(
                    pruned,
                    key=lambda cfg: (
                        cfg.num_stages,
                        cfg.num_warps,
                        sum(v for v in cfg.kwargs.values() if isinstance(v, int)),
                    ),
                )
                fast_cfg = copy.copy(smallest)
                fast_cfg.num_stages = 1
                last_err = None
                for cfg in (fast_cfg, *pruned):
                    full_nargs = {**self.nargs, **kwargs, **cfg.all_kwargs()}
                    if cfg.pre_hook is not None:
                        cfg.pre_hook(full_nargs)
                    if self.pre_hook is not None:
                        self.pre_hook(full_nargs, reset_only=True)
                    try:
                        ret = self.fn.run(*args, **kwargs, **cfg.all_kwargs())
                    except retry_errors as err:
                        last_err = err
                        continue
                    self.cache[key] = cfg
                    self.best_config = cfg
                    self.nargs = None
                    return ret
                self.nargs = None
                raise last_err
            config = self.cache[key]
        else:
            config = self.configs[0]
        self.best_config = config
        if config.pre_hook is not None:
            full_nargs = {**self.nargs, **kwargs, **config.all_kwargs()}
            config.pre_hook(full_nargs)
        ret = self.fn.run(*args, **kwargs, **config.all_kwargs())
        self.nargs = None
        return ret

    return _run_first_valid_config
