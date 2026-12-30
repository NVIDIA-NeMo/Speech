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

import importlib
import multiprocessing.forkserver as _mp_forkserver
import os
import random
import sys
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Type

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
from omegaconf import DictConfig

from nemo.collections.asr.models import ASRModel
from nemo.utils.tar_utils import safe_extract

_ASR_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
_MAX_CPU_TEST_THREADS = 4
_ASR_FORKSERVER_ENV = "_NEMO_ASR_CPU_FORKSERVER"
_ASR_FORKSERVER_READY = False
_ASR_FORKSERVER_PRELOAD_MODULES = {
    "test_packed_chunk_balance.py": "tests.collections.asr.test_packed_chunk_balance",
    "test_parallel_expert_encoder.py": "tests.collections.asr.test_parallel_expert_encoder",
}

if os.environ.get(_ASR_FORKSERVER_ENV) == "1":
    # Pre-initialize single-threaded CPU execution and the PyTorch CUDA device guard inside the
    # clean forkserver process before forking distributed CPU workers.
    torch.set_num_threads(1)
    torch._C._ensureCUDADeviceGuardSet()


def _noop_forkserver_worker():
    return None


def _warm_librosa_numba_cache() -> None:
    """Compile librosa's lazy Numba ufuncs at OPT=0 so cold CI shards avoid a ~15s spike on the first test."""
    try:
        import numba
    except ImportError:
        return

    prev_opt = numba.config.OPT
    numba.config.OPT = type(prev_opt)(0)
    try:
        importlib.import_module("librosa.core.audio")
        importlib.import_module("librosa.filters")
        importlib.import_module("librosa.util.utils")
    finally:
        numba.config.OPT = prev_opt


def _start_cpu_forkserver(preload_modules: list[str]) -> bool:
    """Start a clean single-threaded forkserver with worker modules preloaded once per CPU shard."""
    global _ASR_FORKSERVER_READY
    if _ASR_FORKSERVER_READY:
        return True
    if "forkserver" not in mp.get_all_start_methods():
        return False
    if _mp_forkserver._forkserver._forkserver_pid is not None:
        return False
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload([__name__, *preload_modules])
    env_overrides = {
        _ASR_FORKSERVER_ENV: "1",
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
    _ASR_FORKSERVER_READY = proc.exitcode == 0
    return _ASR_FORKSERVER_READY


def asr_cpu_mp_start_method() -> str:
    """Return ``'forkserver'`` when the preloaded ASR CPU forkserver is ready, otherwise ``'spawn'``."""
    return "forkserver" if _ASR_FORKSERVER_READY else "spawn"


def pytest_collection_finish(session):
    """Pre-warm librosa Numba ufuncs (OPT=0) and CPU distributed forkserver before test timing begins."""
    if session.config.option.collectonly:
        return
    asr_items = [item for item in session.items if os.path.abspath(str(item.path)).startswith(_ASR_TEST_DIR)]
    if not asr_items:
        return

    if "librosa.util.utils" not in sys.modules:
        uses_librosa = "librosa" in sys.modules or any(
            item.path.name == "test_decoding_utils.py" and "librosa" in item.name for item in asr_items
        )
        if uses_librosa:
            _warm_librosa_numba_cache()

    is_cpu_run = not torch.cuda.is_available() or bool(getattr(session.config.option, "cpu", False))
    if is_cpu_run:
        needed_preload = sorted(
            {
                _ASR_FORKSERVER_PRELOAD_MODULES[item.path.name]
                for item in asr_items
                if (
                    item.path.name == "test_packed_chunk_balance.py"
                    and "test_chunk_exchange_preserves_results_and_gradients_across_shards" in item.name
                )
                or (
                    item.path.name == "test_parallel_expert_encoder.py"
                    and "test_packed_high_resolution_head_trains_under_ddp_with_an_empty_rank" in item.name
                )
            }
        )
        if needed_preload:
            _start_cpu_forkserver(needed_preload)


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


class RNNTTestHelper:
    @staticmethod
    def wrap_and_call(fn, acts, labels, device, input_lengths=None, target_lengths=None):
        if not torch.is_tensor(acts):
            acts = torch.FloatTensor(acts)

        if 'cuda' in device:
            acts = acts.cuda()

        if not acts.requires_grad:
            acts.requires_grad = True

        labels = torch.LongTensor(labels)

        if input_lengths is None:
            lengths = [acts.shape[1]] * acts.shape[0]
            lengths = torch.LongTensor(lengths)
        else:
            lengths = input_lengths

        if target_lengths is None:
            label_lengths = [len(l) for l in labels]
            label_lengths = torch.LongTensor(label_lengths)
        else:
            label_lengths = target_lengths

        if 'cuda' in device:
            labels = labels.cuda()
            lengths = lengths.cuda()
            label_lengths = label_lengths.cuda()

        costs = fn(acts, labels, lengths, label_lengths)
        cost = torch.sum(costs)
        cost.backward()

        if 'cuda' in device:
            torch.cuda.synchronize()

        if acts.grad is not None:
            grad = acts.grad.data.cpu().numpy()
        else:
            grad = None

        return costs.data.cpu().numpy(), grad


@dataclass
class RnntLossSampleData:
    vocab_size: int
    blank_id: int

    logits: torch.Tensor
    targets: torch.Tensor
    input_lengths: torch.Tensor
    target_lengths: torch.Tensor

    expected_cost: Optional[torch.Tensor] = None
    expected_grads: Optional[torch.Tensor] = None

    @classmethod
    def get_sample_small(cls) -> "RnntLossSampleData":
        activations = np.array(
            [
                [
                    [[0.1, 0.6, 0.1, 0.1, 0.1], [0.1, 0.1, 0.6, 0.1, 0.1], [0.1, 0.1, 0.2, 0.8, 0.1]],
                    [[0.1, 0.6, 0.1, 0.1, 0.1], [0.1, 0.1, 0.2, 0.1, 0.1], [0.7, 0.1, 0.2, 0.1, 0.1]],
                ]
            ]
        )
        labels = np.asarray([[1, 2]])

        expected_cost = [4.495666]
        expected_grads = np.array(
            [
                [
                    [
                        [-0.13116688, -0.3999269, 0.17703125, 0.17703125, 0.17703125],
                        [-0.18572757, 0.12247056, -0.18168412, 0.12247056, 0.12247056],
                        [-0.32091254, 0.06269141, 0.06928472, 0.12624499, 0.06269141],
                    ],
                    [
                        [0.05456069, -0.21824276, 0.05456069, 0.05456069, 0.05456069],
                        [0.12073959, 0.12073959, -0.48295835, 0.12073959, 0.12073959],
                        [-0.6925882, 0.16871116, 0.18645467, 0.16871116, 0.16871116],
                    ],
                ]
            ]
        )
        return RnntLossSampleData(
            vocab_size=3,
            blank_id=0,
            logits=torch.from_numpy(activations).to(torch.float32),
            targets=torch.from_numpy(labels),
            input_lengths=torch.tensor([2]),
            target_lengths=torch.tensor([2]),
            expected_cost=torch.tensor(expected_cost).to(torch.float32),
            expected_grads=torch.from_numpy(expected_grads),
        )

    @classmethod
    def get_sample_small_blank_last(cls) -> "RnntLossSampleData":
        activations = np.array(
            [
                [
                    [[0.0, 1.0, 3.0], [0.0, 2.0, 3.0], [1.0, 1.0, 3.0], [2.0, 3.0, 2.0]],
                    [[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [2.0, 2.0, 0.0]],
                    [[0.0, 2.0, 5.0], [0.0, 3.0, 5.0], [1.0, 2.0, 5.0], [2.0, 4.0, 4.0]],
                    [[0.0, 3.0, 4.0], [0.0, 4.0, 4.0], [1.0, 3.0, 4.0], [2.0, 5.0, 3.0]],
                    [[2.0, 2.0, 1.0], [2.0, 3.0, 1.0], [3.0, 2.0, 1.0], [4.0, 4.0, 0.0]],
                ]
            ]
        )
        labels = np.array([[0, 1, 0]])

        expected_cost = [6.789285182952881]
        expected_grads = np.array(
            [
                [
                    [
                        [-0.03551076725125313, 0.11419519782066345, -0.07868456840515137],
                        [0.0027224558871239424, 0.00704305712133646, -0.009765520691871643],
                        [0.0013856772566214204, 0.0013924005907028913, -0.0027780719101428986],
                        [1.4249643527364242e-06, 3.873454716085689e-06, -5.298420546751004e-06],
                    ],
                    [
                        [-0.1934257447719574, 0.19551163911819458, -0.0020859241485595703],
                        [0.07043898105621338, 0.05738453567028046, -0.12782356142997742],
                        [0.061031512916088104, 0.02286236733198166, -0.08389391005039215],
                        [0.0005252412520349026, 0.0005252412520349026, -0.0010504829697310925],
                    ],
                    [
                        [-0.007841046899557114, 0.025142310187220573, -0.017301201820373535],
                        [0.0019501042552292347, 0.0005148053169250488, -0.0024650096893310547],
                        [0.0027856370434165, 0.008609085343778133, -0.01139475405216217],
                        [9.526080975774676e-05, 0.0007038871408440173, -0.000799147819634527],
                    ],
                    [
                        [-0.01533521432429552, 0.1386115401983261, -0.12327653169631958],
                        [0.002850571647286415, -0.006693005561828613, 0.003842458128929138],
                        [0.009236274287104607, 0.08995233476161957, -0.0991886705160141],
                        [0.0001865450612967834, 0.0037468576338142157, -0.003933403175324202],
                    ],
                    [
                        [-0.2888762652873993, 0.211185485124588, 0.07769080251455307],
                        [0.15952755510807037, -0.2182144820690155, 0.05868690833449364],
                        [-0.3332723379135132, 0.2436419129371643, 0.0896308496594429],
                        [0.4954628646373749, 0.4954628646373749, -0.9909257292747498],
                    ],
                ]
            ]
        )
        return RnntLossSampleData(
            vocab_size=3,
            blank_id=2,
            logits=torch.from_numpy(activations).to(torch.float32),
            targets=torch.from_numpy(labels),
            input_lengths=torch.tensor([5]),
            target_lengths=torch.tensor([3]),
            expected_cost=torch.tensor(expected_cost).to(torch.float32),
            expected_grads=torch.from_numpy(expected_grads),
        )

    @classmethod
    def get_sample_medium(cls) -> "RnntLossSampleData":
        # minibatch x T x U x alphabet_size
        activations = [
            [
                [
                    [0.06535690384862791, 0.7875301411923206, 0.08159176605666074],
                    [0.5297155426466327, 0.7506749639230854, 0.7541348379087998],
                    [0.6097641124736383, 0.8681404965673826, 0.6225318186056529],
                ],
                [
                    [0.6685222872103057, 0.8580392805336061, 0.16453892311765583],
                    [0.989779515236694, 0.944298460961015, 0.6031678586829663],
                    [0.9467833543605416, 0.666202507295747, 0.28688179752461884],
                ],
                [
                    [0.09418426230195986, 0.3666735970751962, 0.736168049462793],
                    [0.1666804425271342, 0.7141542198635192, 0.3993997272216727],
                    [0.5359823524146038, 0.29182076440286386, 0.6126422611507932],
                ],
                [
                    [0.3242405528768486, 0.8007644367291621, 0.5241057606558068],
                    [0.779194617063042, 0.18331417220174862, 0.113745182072432],
                    [0.24022162381327106, 0.3394695622533106, 0.1341595066017014],
                ],
            ],
            [
                [
                    [0.5055615569388828, 0.051597282072282646, 0.6402903936686337],
                    [0.43073311517251, 0.8294731834714112, 0.1774668847323424],
                    [0.3207001991262245, 0.04288308912457006, 0.30280282975568984],
                ],
                [
                    [0.6751777088333762, 0.569537369330242, 0.5584738347504452],
                    [0.08313242153985256, 0.06016544344162322, 0.10795752845152584],
                    [0.7486153608562472, 0.943918041459349, 0.4863558118797222],
                ],
                [
                    [0.4181986264486809, 0.6524078485043804, 0.024242983423721887],
                    [0.13458171554507403, 0.3663418070512402, 0.2958297395361563],
                    [0.9236695822497084, 0.6899291482654177, 0.7418981733448822],
                ],
                [
                    [0.25000547599982104, 0.6034295486281007, 0.9872887878887768],
                    [0.5926057265215715, 0.8846724004467684, 0.5434495396894328],
                    [0.6607698886038497, 0.3771277082495921, 0.3580209022231813],
                ],
            ],
        ]

        expected_cost = [4.2806528590890736, 3.9384369822503591]
        expected_grads = [
            [
                [
                    [-1.86843902e-01, -6.25548810e-02, 2.49398798e-01],
                    [-2.03376666e-01, 2.02399328e-01, 9.77333169e-04],
                    [-1.41016081e-01, 7.91234672e-02, 6.18926100e-02],
                ],
                [
                    [-1.15517676e-02, -8.12802389e-02, 9.28319991e-02],
                    [-1.54257029e-01, 2.29432687e-01, -7.51756504e-02],
                    [-2.46593088e-01, 1.46404594e-01, 1.00188486e-01],
                ],
                [
                    [-1.29182907e-02, -6.15932420e-02, 7.45115355e-02],
                    [-5.59857301e-02, 2.19830811e-01, -1.63845062e-01],
                    [-4.97626871e-01, 2.09239945e-01, 2.88386941e-01],
                ],
                [
                    [1.36048580e-02, -3.02196294e-02, 1.66147724e-02],
                    [1.13924511e-01, 6.27811998e-02, -1.76705718e-01],
                    [-6.67078257e-01, 3.67658824e-01, 2.99419403e-01],
                ],
            ],
            [
                [
                    [-3.56343776e-01, -5.53474613e-02, 4.11691219e-01],
                    [-9.69219357e-02, 2.94591039e-02, 6.74628317e-02],
                    [-6.35175705e-02, 2.76544970e-02, 3.58630717e-02],
                ],
                [
                    [-1.54499024e-01, -7.39420280e-02, 2.28441030e-01],
                    [-1.66789949e-01, -8.78955179e-05, 1.66877866e-01],
                    [-1.72369644e-01, 1.05565332e-01, 6.68043196e-02],
                ],
                [
                    [2.38748826e-02, -1.18255816e-01, 9.43809375e-02],
                    [-1.04707085e-01, -1.08934477e-01, 2.13641584e-01],
                    [-3.69844258e-01, 1.80118099e-01, 1.89726159e-01],
                ],
                [
                    [2.57137045e-02, -7.94617534e-02, 5.37480488e-02],
                    [1.22328237e-01, -2.38788679e-01, 1.16460443e-01],
                    [-5.98686993e-01, 3.02203178e-01, 2.96483815e-01],
                ],
            ],
        ]
        activations = np.array(activations)
        labels = np.array([[1, 2], [1, 1]])
        expected_grads = np.array(expected_grads)

        return RnntLossSampleData(
            vocab_size=3,
            blank_id=0,
            logits=torch.from_numpy(activations).to(torch.float32),
            targets=torch.from_numpy(labels),
            input_lengths=torch.tensor([4, 4]),
            target_lengths=torch.tensor([2, 2]),
            expected_cost=torch.tensor(expected_cost).to(torch.float32),
            expected_grads=torch.from_numpy(expected_grads),
        )

    @classmethod
    def get_sample_small_random(cls, blank_first: bool, device=torch.device("cpu")) -> "RnntLossSampleData":
        vocab_size = 4
        blank_id = 0 if blank_first else vocab_size - 1
        num_frames = 4
        text_len = 2
        if blank_first:
            text = np.asarray([1, 3])
        else:
            text = np.asarray([0, 2])

        targets = torch.from_numpy(text).unsqueeze(0).to(device)
        logits = torch.rand([1, num_frames, text_len + 1, vocab_size], requires_grad=True, device=device)
        input_lengths = torch.tensor([num_frames], device=device)
        target_lengths = torch.tensor([text_len], device=device)
        return RnntLossSampleData(
            vocab_size=vocab_size,
            blank_id=blank_id,
            logits=logits,
            targets=targets,
            input_lengths=input_lengths,
            target_lengths=target_lengths,
        )

    @classmethod
    def get_sample_medium_random_var_size(cls, blank_first: bool, device=torch.device("cpu")) -> "RnntLossSampleData":
        vocab_size = 32
        blank_id = 0 if blank_first else vocab_size - 1
        num_frames = 32
        text_len = 27
        min_symbol = 1 if blank_first else 0
        max_symbol = vocab_size if blank_first else vocab_size - 1
        batch_size = 4

        rs = np.random.RandomState(2021)
        text = rs.randint(min_symbol, max_symbol, size=(batch_size, text_len))
        targets = torch.from_numpy(text).to(device)

        logits = torch.rand([batch_size, num_frames, text_len + 1, vocab_size], requires_grad=True, device=device)
        input_lengths = torch.tensor([num_frames, num_frames // 2, text_len, text_len // 2], device=device).long()
        target_lengths = torch.tensor([text_len, text_len - 1, text_len - 3, text_len - 10], device=device)
        return RnntLossSampleData(
            vocab_size=vocab_size,
            blank_id=blank_id,
            logits=logits,
            targets=targets,
            input_lengths=input_lengths,
            target_lengths=target_lengths,
        )


@pytest.fixture(scope="session")
def an4_tokenizer(test_data_dir):
    from nemo.collections.common.tokenizers.sentencepiece_tokenizer import SentencePieceTokenizer

    return SentencePieceTokenizer(str(Path(test_data_dir) / "asr/tokenizers/an4_spe_128/tokenizer.model"))


@pytest.fixture(scope="session")
def rnnt_test_helper() -> Type[RNNTTestHelper]:
    return RNNTTestHelper


@pytest.fixture(scope="session")
def rnn_loss_sample_data() -> Type[RnntLossSampleData]:
    return RnntLossSampleData


@pytest.fixture(scope='session')
def fast_conformer_transducer_model():
    return ASRModel.from_pretrained("stt_en_fastconformer_transducer_large")


@pytest.fixture(scope='session')
def fast_conformer_ctc_model():
    return ASRModel.from_pretrained("stt_en_fastconformer_ctc_large")


@pytest.fixture(scope='session')
def fast_conformer_hybrid_model():
    return ASRModel.from_pretrained("parakeet-tdt_ctc-110m")


@pytest.fixture(scope='session')
def canary_1b_flash():
    return ASRModel.restore_from("/home/TestData/asr/canary/models/canary-1b-flash_HF_20250318.nemo")


@pytest.fixture(scope='session')
def canary_1b_v2():
    return ASRModel.restore_from("/home/TestData/asr/canary/models/canary-1b-v2_20250809.nemo")


@pytest.fixture(scope='session')
def hybrid_rnnt_ctc_bpe_model_with_prompt():
    return ASRModel.restore_from("/home/TestData/asr/hybrid_rnnt_ctc_bpe_model_with_prompt.nemo")


@pytest.fixture()
def cache_aware_model_cfg():
    return DictConfig(
        {
            'preprocessor': {
                '_target_': 'nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor',
                'features': '${encoder.feat_in}',
                'normalize': None,
                'dither': 0.0,
                'pad_to': 0,
            },
            'encoder': {
                '_target_': 'nemo.collections.asr.modules.ConformerEncoder',
                'feat_in': 80,
                'n_layers': 2,
                'd_model': 64,
                'n_heads': 4,
                'subsampling_factor': 8,
                'subsampling_conv_channels': 32,
                'causal_downsampling': True,
                'att_context_size': [16, 3],
                'att_context_style': 'chunked_limited',
                'conv_kernel_size': 5,
                'conv_context_size': 'causal',
                'conv_norm_type': 'layer_norm',
                'dropout': 0.0,
                'dropout_pre_encoder': 0.0,
                'dropout_emb': 0.0,
                'dropout_att': 0.0,
            },
            'decoder': {
                '_target_': 'nemo.collections.asr.modules.ConvASRDecoder',
                'feat_in': '${encoder.d_model}',
                'num_classes': 1,
                'vocabulary': ['a'],
            },
        }
    )


@pytest.fixture
def restore_global_rng_state():
    """Restore the global ``random``, ``np.random`` and ``torch`` generators after a test that seeds them."""
    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    yield
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.set_rng_state(torch_state)


@pytest.fixture(scope="session")
def tiny_bpe_tokenizer_dir(tmp_path_factory) -> str:
    """Session-scoped 48-token SentencePiece BPE tokenizer built offline in <0.05s."""
    from nemo.collections.common.tokenizers.sentencepiece_tokenizer import create_spt_model

    tok_dir = tmp_path_factory.mktemp("tiny_bpe_tokenizer")
    corpus_path = tok_dir / "corpus.txt"
    corpus_path.write_text("\n".join(["yes no stop start hello world . ? !"] * 40))
    create_spt_model(
        data_file=str(corpus_path),
        vocab_size=48,
        sample_size=-1,
        do_lower_case=False,
        tokenizer_type="bpe",
        output_dir=str(tok_dir),
        character_coverage=1.0,
    )
    return str(tok_dir)


@pytest.fixture(scope="session")
def tiny_canary2_tokenizer_dir(tmp_path_factory) -> str:
    """Session-scoped CanaryBPETokenizer-compatible SentencePiece BPE tokenizer built offline in <0.05s."""
    from nemo.collections.common.tokenizers.canary_tokenizer import DEFAULT_TOKENS
    from nemo.collections.common.tokenizers.sentencepiece_tokenizer import create_spt_model

    tok_dir = tmp_path_factory.mktemp("tiny_canary2_tokenizer")
    corpus_path = tok_dir / "corpus.txt"
    corpus_path.write_text("\n".join(["yes no stop start hello world . ? !"] * 40))
    special_tokens = (
        list(DEFAULT_TOKENS)
        + [
            "<|startofcontext|>",
            "<|emo:undefined|>",
            "<|en|>",
            "<|de|>",
            "<|itn|>",
            "<|noitn|>",
            "<|timestamp|>",
            "<|notimestamp|>",
            "<|diarize|>",
            "<|nodiarize|>",
        ]
        + [f"<|{i}|>" for i in range(16)]
    )
    create_spt_model(
        data_file=str(corpus_path),
        vocab_size=len(special_tokens) + 48,
        sample_size=-1,
        do_lower_case=False,
        tokenizer_type="bpe",
        output_dir=str(tok_dir),
        character_coverage=1.0,
        user_defined_symbols=special_tokens,
    )
    return str(tok_dir)


@pytest.fixture(scope="session")
def tiny_ctc_bpe_model(request, tiny_bpe_tokenizer_dir):
    """Tiny deterministic 1-layer CTC BPE model emitting ``'yes'`` with exact logit 12.0."""
    return _build_tiny_ctc_bpe_model(
        tiny_bpe_tokenizer_dir, token_text="yes", token_logit=12.0, device=_tiny_target_device(request)
    )


@pytest.fixture(scope="session")
def tiny_rnnt_bpe_model(request, tiny_bpe_tokenizer_dir):
    """Tiny deterministic 1-layer RNNT BPE model emitting ``'yes'`` once with exact logit 12.0."""
    return _build_tiny_rnnt_bpe_model(
        tiny_bpe_tokenizer_dir,
        token_text="yes",
        token_logit=12.0,
        blank_after_logit=24.0,
        device=_tiny_target_device(request),
    )


@pytest.fixture(scope="session")
def tiny_hybrid_rnnt_ctc_bpe_model_with_prompt(request, tiny_bpe_tokenizer_dir):
    """Tiny deterministic 1-layer hybrid RNNT-CTC BPE model with language prompts."""
    return _build_tiny_hybrid_rnnt_ctc_prompt_model(tiny_bpe_tokenizer_dir, device=_tiny_target_device(request))


@pytest.fixture(scope="session")
def tiny_hybrid_tdt_ctc_bpe_model(request, tiny_bpe_tokenizer_dir):
    """Tiny deterministic 1-layer hybrid TDT-CTC BPE model emitting ``'yes'`` on both TDT and CTC heads."""
    return _build_tiny_hybrid_tdt_ctc_bpe_model(tiny_bpe_tokenizer_dir, device=_tiny_target_device(request))


@pytest.fixture(scope="session")
def tiny_canary2_model(request, tiny_canary2_tokenizer_dir):
    """Tiny deterministic Canary2 AED model emitting ``'yes. no'`` with a tiny CTC timestamps model attached."""
    target_device = _tiny_target_device(request)
    model = _build_tiny_canary2_model(tiny_canary2_tokenizer_dir, emit_text="yes. no", device=target_device)
    model.timestamps_asr_model = _build_tiny_ctc_bpe_model(
        tiny_canary2_tokenizer_dir, token_text="yes", token_logit=6.0, device=target_device
    )
    return model


@pytest.fixture(scope="session")
def tiny_canary2_flash_model(request, tiny_canary2_tokenizer_dir):
    """Tiny deterministic Canary2-Flash AED model emitting native timestamp tokens ``'<|2|> yes <|4|>'``."""
    return _build_tiny_canary2_model(
        tiny_canary2_tokenizer_dir, emit_text="<|2|> yes <|4|>", device=_tiny_target_device(request)
    )


@pytest.fixture(scope="session")
def tiny_canary2_with_timestamps_nemo_path(tmp_path_factory, tiny_canary2_tokenizer_dir) -> Path:
    """Path to a tiny ``.nemo`` archive bundling a Canary2 AED model and an embedded CTC timestamps ASR model."""
    return _build_tiny_canary2_timestamps_nemo(
        tmp_path_factory.mktemp("tiny_canary2_timestamps_nemo"), tiny_canary2_tokenizer_dir
    )


def _tiny_target_device(request) -> torch.device:
    return torch.device("cpu" if request.config.getoption("--cpu") or not torch.cuda.is_available() else "cuda")


def _tiny_preprocessor_cfg() -> dict:
    return {
        "_target_": "nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
        "sample_rate": 16000,
        "window_stride": 0.01,
        "features": 16,
        "dither": 0.0,
    }


def _tiny_conformer_encoder_cfg() -> dict:
    return {
        "_target_": "nemo.collections.asr.modules.ConformerEncoder",
        "feat_in": 16,
        "n_layers": 1,
        "d_model": 16,
        "n_heads": 2,
        "subsampling": "striding",
        "subsampling_factor": 4,
        "subsampling_conv_channels": 8,
        "ff_expansion_factor": 2,
        "conv_kernel_size": 3,
        "dropout": 0.0,
        "dropout_pre_encoder": 0.0,
        "dropout_att": 0.0,
    }


def _tiny_empty_validation_ds_cfg() -> dict:
    return {"manifest_filepath": None, "sample_rate": 16000, "shuffle": False, "use_start_end_token": False}


def _configure_rnnt_emit_once(model, token_id: int, token_logit: float, blank_after_logit: float) -> None:
    """Make an RNNT decoder + joint emit ``token_id`` once at ``u=0`` and ``blank`` on every step ``u>=1``."""
    blank_id = model.tokenizer.vocab_size
    with torch.no_grad():
        for param in model.decoder.parameters():
            param.zero_()
        for param in model.joint.parameters():
            param.zero_()
        emb = model.decoder.prediction["embed"]
        emb.weight[:, 0] = 10.0
        if emb.padding_idx is not None:
            emb.weight[emb.padding_idx].zero_()
        lstm = model.decoder.prediction["dec_rnn"].lstm
        hidden_size = lstm.hidden_size
        # PyTorch LSTM gate layout: i (0:H), f (H:2H), g (2H:3H), o (3H:4H).
        lstm.weight_ih_l0[0, 0] = 1.0
        lstm.weight_ih_l0[2 * hidden_size, 0] = 1.0
        lstm.weight_ih_l0[3 * hidden_size, 0] = 1.0
        lstm.weight_hh_l0[hidden_size, 0] = 10.0
        lstm.bias_hh_l0[hidden_size] = 5.0
        lstm.bias_hh_l0[3 * hidden_size] = 5.0
        model.joint.pred.weight[0, 0] = 1.0
        model.joint.joint_net[-1].weight[blank_id, 0] = blank_after_logit
        model.joint.joint_net[-1].bias[token_id] = token_logit


def _build_tiny_ctc_bpe_model(tokenizer_dir: str, token_text: str, token_logit: float, device: torch.device):
    from nemo.collections.asr.models import EncDecCTCModelBPE

    cfg = DictConfig(
        {
            "target": "nemo.collections.asr.models.ctc_bpe_models.EncDecCTCModelBPE",
            "sample_rate": 16000,
            "preprocessor": _tiny_preprocessor_cfg(),
            "encoder": _tiny_conformer_encoder_cfg(),
            "decoder": {
                "_target_": "nemo.collections.asr.modules.ConvASRDecoder",
                "feat_in": 16,
                "num_classes": -1,
                "vocabulary": None,
            },
            "tokenizer": {"dir": tokenizer_dir, "type": "bpe"},
            "decoding": {"strategy": "greedy_batch"},
            "validation_ds": _tiny_empty_validation_ds_cfg(),
        }
    )
    model = EncDecCTCModelBPE(cfg=cfg).eval()
    token_id = model.tokenizer.text_to_ids(token_text)[0]
    with torch.no_grad():
        model.decoder.decoder_layers[0].weight.zero_()
        model.decoder.decoder_layers[0].bias.zero_()
        model.decoder.decoder_layers[0].bias[token_id] = token_logit
    return model.to(device)


def _build_tiny_rnnt_bpe_model(
    tokenizer_dir: str,
    token_text: str,
    token_logit: float,
    blank_after_logit: float,
    device: torch.device,
):
    from nemo.collections.asr.models import EncDecRNNTBPEModel

    cfg = DictConfig(
        {
            "sample_rate": 16000,
            "preprocessor": _tiny_preprocessor_cfg(),
            "model_defaults": {"enc_hidden": 16, "pred_hidden": 16},
            "encoder": _tiny_conformer_encoder_cfg(),
            "decoder": {
                "_target_": "nemo.collections.asr.modules.RNNTDecoder",
                "prednet": {"pred_hidden": 16, "pred_rnn_layers": 1},
            },
            "joint": {
                "_target_": "nemo.collections.asr.modules.RNNTJoint",
                "jointnet": {"joint_hidden": 16, "activation": "relu"},
            },
            "tokenizer": {"dir": tokenizer_dir, "type": "bpe"},
            "decoding": {
                "strategy": "greedy_batch",
                "greedy": {"max_symbols": 1},
                "beam": {"beam_size": 4, "return_best_hypothesis": True},
            },
            "loss": {"loss_name": "default"},
            "validation_ds": _tiny_empty_validation_ds_cfg(),
        }
    )
    model = EncDecRNNTBPEModel(cfg=cfg).eval()
    token_id = model.tokenizer.text_to_ids(token_text)[0]
    _configure_rnnt_emit_once(model, token_id, token_logit=token_logit, blank_after_logit=blank_after_logit)
    return model.to(device)


def _build_tiny_hybrid_rnnt_ctc_prompt_model(tokenizer_dir: str, device: torch.device):
    from nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models_prompt import EncDecHybridRNNTCTCBPEModelWithPrompt
    from nemo.collections.asr.parts.submodules.ctc_decoding import CTCBPEDecodingConfig

    cfg = DictConfig(
        {
            "sample_rate": 16000,
            "subsampling_factor": 4,
            "preprocessor": _tiny_preprocessor_cfg(),
            "model_defaults": {
                "enc_hidden": 16,
                "pred_hidden": 16,
                "initialize_prompt_feature": True,
                "num_prompts": 4,
                "prompt_dictionary": {"en-US": 0, "es-ES": 1, "auto": 2},
            },
            "encoder": _tiny_conformer_encoder_cfg(),
            "decoder": {
                "_target_": "nemo.collections.asr.modules.RNNTDecoder",
                "prednet": {"pred_hidden": 16, "pred_rnn_layers": 1},
            },
            "joint": {
                "_target_": "nemo.collections.asr.modules.RNNTJoint",
                "jointnet": {"joint_hidden": 16, "activation": "relu"},
            },
            "tokenizer": {"dir": tokenizer_dir, "type": "bpe"},
            "decoding": {
                "strategy": "greedy_batch",
                "greedy": {"max_symbols": 1},
                "beam": {"beam_size": 4, "return_best_hypothesis": True},
            },
            "loss": {"loss_name": "default"},
            "aux_ctc": {
                "ctc_loss_weight": 0.1,
                "decoder": {
                    "_target_": "nemo.collections.asr.modules.ConvASRDecoder",
                    "feat_in": 16,
                    "num_classes": -2,
                    "vocabulary": None,
                },
                "decoding": DictConfig(CTCBPEDecodingConfig),
            },
            "validation_ds": _tiny_empty_validation_ds_cfg(),
        }
    )
    model = EncDecHybridRNNTCTCBPEModelWithPrompt(cfg=cfg).eval()
    yes_id = model.tokenizer.text_to_ids("yes")[0]
    _configure_rnnt_emit_once(model, yes_id, token_logit=6.0, blank_after_logit=16.0)
    return model.to(device)


def _build_tiny_hybrid_tdt_ctc_bpe_model(tokenizer_dir: str, device: torch.device):
    from nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models import EncDecHybridRNNTCTCBPEModel
    from nemo.collections.asr.parts.submodules.ctc_decoding import CTCBPEDecodingConfig

    durations = [0, 1, 2, 3, 4]
    cfg = DictConfig(
        {
            "sample_rate": 16000,
            "preprocessor": _tiny_preprocessor_cfg(),
            "model_defaults": {"enc_hidden": 16, "pred_hidden": 16, "tdt_durations": durations},
            "encoder": _tiny_conformer_encoder_cfg(),
            "decoder": {
                "_target_": "nemo.collections.asr.modules.RNNTDecoder",
                "prednet": {"pred_hidden": 16, "pred_rnn_layers": 1},
            },
            "joint": {
                "_target_": "nemo.collections.asr.modules.RNNTJoint",
                "num_extra_outputs": len(durations),
                "jointnet": {"joint_hidden": 16, "activation": "relu"},
            },
            "tokenizer": {"dir": tokenizer_dir, "type": "bpe"},
            "decoding": {
                "strategy": "greedy_batch",
                "model_type": "tdt",
                "durations": durations,
                "greedy": {"max_symbols": 1},
            },
            "loss": {"loss_name": "tdt", "tdt_kwargs": {"durations": durations, "sigma": 0.02}},
            "aux_ctc": {
                "ctc_loss_weight": 0.3,
                "decoder": {
                    "_target_": "nemo.collections.asr.modules.ConvASRDecoder",
                    "feat_in": 16,
                    "num_classes": -2,
                    "vocabulary": None,
                },
                "decoding": DictConfig(CTCBPEDecodingConfig),
            },
            "validation_ds": _tiny_empty_validation_ds_cfg(),
        }
    )
    model = EncDecHybridRNNTCTCBPEModel(cfg=cfg).eval()
    yes_id = model.tokenizer.text_to_ids("yes")[0]
    _configure_rnnt_emit_once(model, yes_id, token_logit=12.0, blank_after_logit=24.0)
    with torch.no_grad():
        # TDT duration logits sit right after blank_id; bias duration=1 (index 1 in [0, 1, 2, 3, 4]).
        duration_offset = model.tokenizer.vocab_size + 1
        model.joint.joint_net[-1].bias[duration_offset + 1] = 10.0
        model.ctc_decoder.decoder_layers[0].weight.zero_()
        model.ctc_decoder.decoder_layers[0].bias.zero_()
        model.ctc_decoder.decoder_layers[0].bias[yes_id] = 12.0
    return model.to(device)


def _configure_aed_deterministic_sequence(model, emit_text: str) -> None:
    """Configure a tiny pre-LN AED decoder with tied output weights to emit ``emit_text`` + EOS deterministically.

    Leaves cross-attention ``query_net`` and ``key_net`` untouched so ``return_xattn_scores=True`` still computes
    genuine attention maps over encoder frames.
    """
    prompt_ids = model.prompt.encode_dialog(model.prompt.get_default_dialog_slots())["context_ids"]
    prompt_len = len(prompt_ids)
    seq = model.tokenizer.text_to_ids(emit_text) + [model.tokenizer.eos_id]
    with torch.no_grad():
        for layer in model.transf_decoder._decoder.layers:
            layer.first_sub_layer.out_projection.weight.zero_()
            layer.first_sub_layer.out_projection.bias.zero_()
            layer.second_sub_layer.out_projection.weight.zero_()
            layer.second_sub_layer.out_projection.bias.zero_()
            layer.third_sub_layer.dense_out.weight.zero_()
            layer.third_sub_layer.dense_out.bias.zero_()
        model.transf_decoder._decoder.final_layer_norm.weight.fill_(1.0)
        model.transf_decoder._decoder.final_layer_norm.bias.zero_()
        emb = model.transf_decoder._embedding.token_embedding.weight
        pos = model.transf_decoder._embedding.position_embedding.weight
        emb.zero_()
        pos.zero_()
        model.log_softmax.mlp.layer0.bias.zero_()
        unique_ids = list(dict.fromkeys(seq))
        assert len(unique_ids) * 2 <= emb.shape[1]
        for idx, tid in enumerate(unique_ids):
            emb[tid, 2 * idx] = 1.0
            emb[tid, 2 * idx + 1] = -1.0
        for step, tid in enumerate(seq):
            idx = unique_ids.index(tid)
            pos[prompt_len - 1 + step, 2 * idx] = 20.0
            pos[prompt_len - 1 + step, 2 * idx + 1] = -20.0


def _build_tiny_canary2_model(tokenizer_dir: str, emit_text: str, device: torch.device):
    from nemo.collections.asr.models.aed_multitask_models import EncDecMultiTaskModel
    from nemo.utils import AppState

    cfg = DictConfig(
        {
            "prompt_format": "canary2",
            "prompt_defaults": [
                {
                    "role": "user",
                    "slots": {
                        "source_lang": "<|en|>",
                        "target_lang": "<|en|>",
                        "pnc": "<|pnc|>",
                        "itn": "<|noitn|>",
                        "timestamp": "<|notimestamp|>",
                        "diarize": "<|nodiarize|>",
                        "emotion": "<|emo:undefined|>",
                        "decodercontext": "",
                    },
                }
            ],
            "sample_rate": 16000,
            "preprocessor": _tiny_preprocessor_cfg(),
            "model_defaults": {"asr_enc_hidden": 16, "lm_enc_hidden": 16, "lm_dec_hidden": 16},
            "encoder": _tiny_conformer_encoder_cfg(),
            "transf_decoder": {
                "_target_": "nemo.collections.asr.modules.transformer.get_nemo_transformer",
                "model_name": None,
                "pretrained": False,
                "encoder": None,
                "pre_ln_final_layer_norm": True,
                "config_dict": {
                    "max_sequence_length": 128,
                    "num_token_types": 0,
                    "hidden_size": 16,
                    "inner_size": 32,
                    "num_layers": 1,
                    "num_attention_heads": 2,
                    "pre_ln": True,
                    "learn_positional_encodings": True,
                    "vocab_size": None,
                },
            },
            "head": {
                "_target_": "nemo.collections.asr.parts.submodules.token_classifier.TokenClassifier",
                "num_layers": 1,
                "activation": "relu",
                "log_softmax": True,
                "hidden_size": 16,
                "num_classes": None,
            },
            "tokenizer": {
                "dir": tokenizer_dir,
                "type": "bpe",
                "custom_tokenizer": {
                    "_target_": "nemo.collections.common.tokenizers.canary_tokenizer.CanaryBPETokenizer",
                    "model_path": str(Path(tokenizer_dir) / "tokenizer.model"),
                },
            },
            "decoding": {"strategy": "beam", "beam": {"beam_size": 1}},
            "loss": {
                "_target_": "nemo.collections.common.losses.smoothed_cross_entropy.SmoothedCrossEntropyLoss",
                "label_smoothing": 0.0,
            },
        }
    )
    # Guard against stale AppState.model_restore_path left by an earlier restore_from test in the same session.
    app_state = AppState()
    prev_restore_path = app_state.model_restore_path
    app_state.model_restore_path = None
    try:
        model = EncDecMultiTaskModel(cfg=cfg).eval()
    finally:
        app_state.model_restore_path = prev_restore_path
    _configure_aed_deterministic_sequence(model, emit_text)
    return model.to(device)


def _build_tiny_canary2_timestamps_nemo(work_dir: Path, tokenizer_dir: str) -> Path:
    import tarfile

    cpu = torch.device("cpu")
    aed_model = _build_tiny_canary2_model(tokenizer_dir, emit_text="yes. no", device=cpu)
    ts_model = _build_tiny_ctc_bpe_model(tokenizer_dir, token_text="yes", token_logit=6.0, device=cpu)

    aed_nemo = work_dir / "aed.nemo"
    ts_nemo = work_dir / "ts.nemo"
    bundled_nemo = work_dir / "canary2_with_timestamps.nemo"
    aed_model.save_to(str(aed_nemo))
    ts_model.save_to(str(ts_nemo))

    aed_extract = work_dir / "aed_extracted"
    ts_extract = work_dir / "ts_extracted"
    with tarfile.open(aed_nemo, "r") as tf:
        safe_extract(tf, str(aed_extract))
    with tarfile.open(ts_nemo, "r") as tf:
        safe_extract(tf, str(ts_extract))

    with tarfile.open(bundled_nemo, "w") as out_tf:
        for item in sorted(aed_extract.iterdir()):
            out_tf.add(item, arcname=f"./{item.name}")
        for item in sorted(ts_extract.iterdir()):
            if item.name == "model_config.yaml":
                out_tf.add(item, arcname="./timestamps_asr_model_config.yaml")
            elif item.name == "model_weights.ckpt":
                out_tf.add(item, arcname="./timestamps_asr_model_weights.ckpt")
            elif not (aed_extract / item.name).exists():
                out_tf.add(item, arcname=f"./{item.name}")
    return bundled_nemo
