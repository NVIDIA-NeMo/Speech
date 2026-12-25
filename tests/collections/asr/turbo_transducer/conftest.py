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

import pytest

from nemo.core.utils.optional_libs import TRITON_AVAILABLE

if TRITON_AVAILABLE:
    import triton
    from triton.runtime.autotuner import Autotuner

    from nemo.collections.asr.parts.turbo_transducer import (
        rnnt_joint_fused_vocab_consistency_triton,
        rnnt_joint_fused_vocab_triton,
        rnnt_joint_two_stage_triton,
    )
    from nemo.collections.asr.parts.turbo_transducer.utils_triton import TENSOR_DESCRIPTORS_AVAILABLE

# Tile size (rows, hidden, vocab) of the kernel config used in tests, see `small_kernel_configs`
TEST_BLOCK_SIZE = 16


@pytest.fixture(scope="session", autouse=True)
def small_kernel_configs():
    """
    Compile the fused Joint kernels with a single small-tile config instead of the production configs.

    Triton autotuning compiles and benchmarks every production config (up to 10 per kernel, large tiles) for each
    new combination of `tl.constexpr` arguments (hidden dim, vocab size, precision flags, pruning range, ...).
    Without the Triton disk cache it takes from 10 seconds up to several minutes per combination, while the tests
    use dozens of them. With a single config Triton skips benchmarking, and a kernel with small tiles compiles in
    0.3-0.6 seconds.
    Small tiles also split the small test tensors into several tiles along every dimension, so the tile boundaries
    are covered without large inputs.

    The production configs are covered by the tests requesting the `production_kernel_configs` fixture.
    They are slow without the cache, marked `nightly` and skipped unless `--nightly` is passed.
    """
    with pytest.MonkeyPatch.context() as monkeypatch:
        _set_kernel_configs(monkeypatch, production=False)
        yield


@pytest.fixture
def production_kernel_configs(small_kernel_configs, monkeypatch):
    """Restore the production kernel configs for a test; returns the autotuned Triton kernels by name"""
    _set_kernel_configs(monkeypatch, production=True)
    return _get_autotuned_kernels()


@pytest.fixture
def multi_warp_pair_blocks(small_kernel_configs, monkeypatch):
    """Triton 3.7's masked label load regression occurs with 32+ rows and two or more warps."""
    for kernel in (
        rnnt_joint_fused_vocab_consistency_triton._rnnt_joint_fused_vocab_consistency_bwd_triton_kernel,
        rnnt_joint_fused_vocab_consistency_triton._rnnt_joint_fused_vocab_consistency_bwd_grad_logits_triton_kernel,
    ):
        config = kernel.configs[0]
        assert config.num_warps >= 2
        monkeypatch.setitem(config.kwargs, "PAIR_BLOCK", 32)


# Production configs by the name of the kernel, stored by `small_kernel_configs` before the first replacement
_PRODUCTION_CONFIGS = {}


def _set_kernel_configs(monkeypatch: pytest.MonkeyPatch, production: bool):
    for name, kernel in _get_autotuned_kernels().items():
        production_configs = _PRODUCTION_CONFIGS.setdefault(name, kernel.configs)
        configs = production_configs if production else [_make_small_triton_config(production_configs[0])]
        monkeypatch.setattr(kernel, "configs", configs)


def _get_autotuned_kernels() -> dict:
    """All autotuned Triton kernels of the fused Joint modules: `{kernel name: autotuner}`"""
    if not TRITON_AVAILABLE:
        return {}
    return {
        name: kernel
        for module in (
            rnnt_joint_fused_vocab_triton,
            rnnt_joint_fused_vocab_consistency_triton,
            rnnt_joint_two_stage_triton,
        )
        for name, kernel in vars(module).items()
        if isinstance(kernel, Autotuner)
    }


def _make_small_triton_config(production_config):
    """
    Copy of the config with all tile sizes (`*_BLOCK` meta-parameters) replaced by the small test tile size.
    The kernels that support tensor descriptors use them if the descriptors are allowed for the call
    (compute capability 9.0+, see `can_use_tensor_descriptors`), and pointers with explicit masks otherwise.
    """
    kwargs = {
        name: TEST_BLOCK_SIZE if name.endswith("_BLOCK") else value for name, value in production_config.kwargs.items()
    }
    if "TENSOR_DESCRIPTORS" in kwargs:
        kwargs["TENSOR_DESCRIPTORS"] = TENSOR_DESCRIPTORS_AVAILABLE
    return triton.Config(kwargs, num_warps=4, num_stages=2)
