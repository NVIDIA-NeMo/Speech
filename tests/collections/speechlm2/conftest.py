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

import importlib
import multiprocessing.forkserver as _mp_forkserver
import os
import sys
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Callable

import pytest
import torch
import torch.multiprocessing as mp
from omegaconf import DictConfig
from tokenizers.models import BPE
from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizer, Qwen3Config, Qwen3ForCausalLM
from transformers.convert_slow_tokenizer import SentencePieceExtractor

from nemo.collections.asr.models import EncDecSpeakerLabelModel
from nemo.collections.asr.models.rnnt_bpe_models import EncDecRNNTBPEModel
from nemo.collections.common.tokenizers.sentencepiece_tokenizer import create_spt_model
from nemo.collections.tts.models import AudioCodecModel

_MAX_CPU_TEST_THREADS = 4
_SPEECHLM2_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
_CPU_FORKSERVER_PRELOAD_ENV = "_NEMO_SPEECHLM2_CPU_FORKSERVER"
_CPU_FORKSERVER_PRELOADED_MODULES: set[str] = set()

if os.environ.get(_CPU_FORKSERVER_PRELOAD_ENV) == "1":
    # Pre-initialize single-threaded CPU execution and the PyTorch FakeTensor CUDA guard
    # inside the clean forkserver process before forking workers.
    torch.set_num_threads(1)
    torch._C._ensureCUDADeviceGuardSet()

# SpeechLM2 test files whose fixtures or bodies instantiate FilterbankFeatures/AudioCodecModel
# and would otherwise pay a ~14s cold librosa Numba JIT spike on the first test in a CI shard.
_LIBROSA_WARMUP_FILES = frozenset(
    {
        "test_duplex_s2s.py",
        "test_duplex_s2s_speech_decoder.py",
        "test_force_align.py",
        "test_perception_packed_sequence_fsdp2_distributed.py",
        "test_salm.py",
        "test_salm_asr_decoder.py",
        "test_salm_asr_decoder_multilayerproj.py",
        "test_salm_automodel.py",
        "test_salm_automodel_pee.py",
    }
)

# Map (test_filename, test_originalname_or_None) -> preload module for the shared CPU forkserver.
_CPU_FORKSERVER_TRIGGERS: dict[tuple[str, str | None], str] = {
    (
        "test_perception_packed_sequence_fsdp2_distributed.py",
        "test_balanced_transformer_pee_with_parallel_subgroups",
    ): "tests.collections.speechlm2.test_perception_packed_sequence_fsdp2_distributed",
    (
        "test_salm_automodel_embedding_grad.py",
        None,
    ): "tests.collections.speechlm2.test_salm_automodel_embedding_grad",
    (
        "test_salm_automodel_param_storage_dtype.py",
        "test_compute_dtype_cast_on_dp_and_tp_sharded_weights",
    ): "tests.collections.speechlm2.test_salm_automodel_param_storage_dtype",
    (
        "test_salm_automodel_param_storage_dtype.py",
        "test_lm_head_weight_is_gathered_in_storage_dtype_then_cast",
    ): "tests.collections.speechlm2.test_salm_automodel_param_storage_dtype",
    (
        "test_vllm_ctc_timestamps.py",
        "test_the_search_worker_process_returns_what_the_server_process_would",
    ): "nemo.collections.speechlm2.vllm.salm.ctc_timestamps",
}

_MODULE_PRELOAD_TARGETS: dict[str, str] = {
    "tests.collections.speechlm2.test_vllm_ctc_timestamps": "nemo.collections.speechlm2.vllm.salm.ctc_timestamps",
}


def _noop_forkserver_worker() -> None:
    return None


def _warm_librosa_numba_cache() -> None:
    """Compile librosa's lazy Numba ufuncs at OPT=0 so cold CI containers avoid a ~14s spike on the first test."""
    try:
        import numba
    except ImportError:
        return

    prev_opt = numba.config.OPT
    numba.config.OPT = type(prev_opt)(0)
    try:
        importlib.import_module("librosa.core.audio")
        importlib.import_module("librosa.util.utils")
    finally:
        numba.config.OPT = prev_opt


def _ensure_cpu_forkserver(preload_modules: list[str]) -> bool:
    """Start one clean single-threaded CPU forkserver with the given modules preloaded."""
    if "forkserver" not in mp.get_all_start_methods():
        return False
    if _mp_forkserver._forkserver._forkserver_pid is not None:
        return all(mod in _CPU_FORKSERVER_PRELOADED_MODULES for mod in preload_modules)
    unique_modules = list(dict.fromkeys([__name__, *preload_modules]))
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload(unique_modules)
    env_overrides = {
        _CPU_FORKSERVER_PRELOAD_ENV: "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    previous = {key: os.environ.get(key) for key in env_overrides}
    os.environ.update(env_overrides)
    try:
        _mp_forkserver.ensure_running()
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    proc = ctx.Process(target=_noop_forkserver_worker)
    proc.start()
    proc.join()
    if proc.exitcode == 0:
        _CPU_FORKSERVER_PRELOADED_MODULES.update(unique_modules)
        return True
    return False


def pytest_collection_finish(session) -> None:
    """Warm librosa Numba ufuncs and start a shared CPU forkserver once per shard before test timing begins."""
    if session.config.option.collectonly:
        return
    speechlm2_items = [
        item for item in session.items if os.path.abspath(str(item.path)).startswith(_SPEECHLM2_TEST_DIR)
    ]
    if not speechlm2_items:
        return
    speechlm2_filenames = {os.path.basename(str(item.path)) for item in speechlm2_items}
    if (
        "librosa" in sys.modules
        and "librosa.util.utils" not in sys.modules
        and (len(speechlm2_filenames) > 1 or bool(speechlm2_filenames & _LIBROSA_WARMUP_FILES))
    ):
        _warm_librosa_numba_cache()

    preload_modules: list[str] = []
    for item in speechlm2_items:
        filename = os.path.basename(str(item.path))
        func_name = getattr(item, "originalname", item.name)
        target = _CPU_FORKSERVER_TRIGGERS.get((filename, func_name)) or _CPU_FORKSERVER_TRIGGERS.get((filename, None))
        if target is not None and target not in preload_modules:
            preload_modules.append(target)
    if preload_modules:
        _ensure_cpu_forkserver(preload_modules)


@pytest.fixture(scope="module")
def speechlm2_cpu_mp_start_method(request) -> str:
    """Return 'forkserver' when the shared single-threaded CPU forkserver is preloaded for this module, else 'spawn'."""
    target = _MODULE_PRELOAD_TARGETS.get(request.module.__name__, request.module.__name__)
    if target in _CPU_FORKSERVER_PRELOADED_MODULES:
        return "forkserver"
    if _ensure_cpu_forkserver([target]):
        return "forkserver"
    return "spawn"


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
