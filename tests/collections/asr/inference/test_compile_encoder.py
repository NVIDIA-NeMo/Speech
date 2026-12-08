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
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from nemo.collections.asr.inference.factory.base_builder import BaseBuilder
from nemo.collections.asr.inference.model_wrappers.cache_aware_ctc_inference_wrapper import (
    CacheAwareCTCInferenceWrapper,
)
from nemo.collections.asr.inference.model_wrappers.cache_aware_rnnt_inference_wrapper import (
    CacheAwareRNNTInferenceWrapper,
)
from nemo.collections.asr.inference.model_wrappers.ctc_inference_wrapper import CTCInferenceWrapper
from nemo.collections.asr.inference.model_wrappers.rnnt_inference_wrapper import RNNTInferenceWrapper
from nemo.collections.asr.inference.utils.pipeline_utils import compile_encoder_body
from nemo.collections.asr.modules.conformer_encoder import ConformerEncoder
from nemo.collections.asr.modules.transformer_encoder import StreamingTransformerEncoder
from nemo.collections.asr.parts.mixins.streaming import StreamingEncoder

BUFFERED = [CTCInferenceWrapper, RNNTInferenceWrapper]
CACHE_AWARE = [CacheAwareCTCInferenceWrapper, CacheAwareRNNTInferenceWrapper]
MISSING_MODEL = "/nonexistent/model.nemo"  # loading it fails, so an error raised before the load is told apart


@pytest.mark.unit
@pytest.mark.parametrize("wrapper_class", BUFFERED + CACHE_AWARE)
@pytest.mark.parametrize(
    "option", [{"compile_cache_dir": "/unused/cache"}, {"compile_kwargs": {"mode": "max-autotune"}}]
)
def test_compile_option_without_compile_is_an_error_before_the_model_is_loaded(wrapper_class, option):
    with pytest.raises(ValueError, match=next(iter(option))):
        wrapper_class(model_name=MISSING_MODEL, decoding_cfg=None, device="cpu", compute_dtype="float32", **option)


class _BreakingEncoder(torch.nn.Module):
    cache_aware_stream_step = StreamingEncoder.cache_aware_stream_step

    def forward_internal(self, audio_signal, length, bypass_pre_encode=False):
        doubled = audio_signal * 2
        torch._dynamo.graph_break()
        return doubled + 1, length


@pytest.mark.unit
def test_compile_kwargs_take_effect_in_the_real_compile_of_the_encoder_body():
    audio, length = torch.ones(2, 3, 4), torch.tensor([4, 4])

    torch._dynamo.reset()
    split = _BreakingEncoder()
    compile_encoder_body(split, {"backend": "eager"})
    out, out_length = split.forward_internal(audio, length)
    assert torch.equal(out, torch.full((2, 3, 4), 3.0)) and out_length is length

    torch._dynamo.reset()  # the frames compiled above would be reused, since both encoders share the code
    single = _BreakingEncoder()
    compile_encoder_body(single, {"backend": "eager", "fullgraph": True})
    with pytest.raises(torch._dynamo.exc.Unsupported):
        single.forward_internal(audio, length)


@pytest.mark.unit
def test_encoder_without_a_body_cannot_be_compiled():
    with pytest.raises(ValueError, match="has no forward_internal"):
        compile_encoder_body(object())


@pytest.mark.unit
def test_only_an_encoder_whose_streaming_step_runs_the_body_can_have_it_compiled():
    # built without __init__: only the class decides, and no weights are needed
    transformer = object.__new__(getattr(StreamingTransformerEncoder, "__wrapped__", StreamingTransformerEncoder))
    eager_body = transformer.forward_internal
    with pytest.raises(ValueError, match="streaming step of StreamingTransformerEncoder"):
        compile_encoder_body(transformer)
    assert transformer.forward_internal == eager_body

    conformer = object.__new__(getattr(ConformerEncoder, "__wrapped__", ConformerEncoder))
    eager_body = conformer.forward_internal
    compile_encoder_body(conformer)
    assert conformer.forward_internal != eager_body


@pytest.mark.unit
@pytest.mark.parametrize("wrapper_class", CACHE_AWARE)
def test_compile_and_encoder_cuda_graphs_cannot_be_combined(wrapper_class):
    graph_calls = []
    encoder = SimpleNamespace(set_streaming_cuda_graphs=lambda enabled: graph_calls.append(enabled))
    wrapper = object.__new__(wrapper_class)  # the guard reads two attributes, so no model is loaded
    wrapper.compile_encoder, wrapper.asr_model = True, SimpleNamespace(encoder=encoder)

    with pytest.raises(ValueError, match="cannot be combined"):
        wrapper.set_streaming_cuda_graphs(enabled=True)
    wrapper.set_streaming_cuda_graphs(enabled=False)

    assert graph_calls == [False]


def _builder_cfg(decoding_type, pipeline_type, **asr_cfg):
    asr = {"model_name": "m", "device": "cpu", "device_id": 0, "compute_dtype": "float32", "use_amp": False}
    return OmegaConf.create(
        {"asr_decoding_type": decoding_type, "pipeline_type": pipeline_type, "asr": {**asr, **asr_cfg}}
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "decoding_type, pipeline_type, wrapper_name",
    [
        ("ctc", "buffered", "CTCInferenceWrapper"),
        ("rnnt", "buffered", "RNNTInferenceWrapper"),
        ("ctc", "cache_aware", "CacheAwareCTCInferenceWrapper"),
        ("rnnt", "cache_aware", "CacheAwareRNNTInferenceWrapper"),
    ],
)
def test_builder_passes_the_compile_options_to_every_wrapper(monkeypatch, decoding_type, pipeline_type, wrapper_name):
    seen = {}

    class _Wrapper:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(f"nemo.collections.asr.inference.factory.base_builder.{wrapper_name}", _Wrapper)
    compile_kwargs = {"mode": "max-autotune", "options": {"epilogue_fusion": True}}
    cfg = _builder_cfg(
        decoding_type,
        pipeline_type,
        compile_encoder=True,
        compile_cache_dir="/some/dir",
        compile_kwargs=compile_kwargs,
    )

    BaseBuilder._build_asr(cfg, decoding_cfg=None)

    assert seen["compile_encoder"] is True and seen["compile_cache_dir"] == "/some/dir"
    # plain containers, since torch.compile does not take an OmegaConf node as options
    assert seen["compile_kwargs"] == {"mode": "max-autotune", "options": {"epilogue_fusion": True}}
    assert type(seen["compile_kwargs"]) is dict and type(seen["compile_kwargs"]["options"]) is dict


@pytest.mark.unit
def test_builder_leaves_the_options_out_when_compile_is_off(monkeypatch):
    seen = {}

    class _Wrapper:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr("nemo.collections.asr.inference.factory.base_builder.CTCInferenceWrapper", _Wrapper)

    # compile_kwargs alone is not an error: the cache-aware configs ship it with compile_encoder off
    BaseBuilder._build_asr(_builder_cfg("ctc", "buffered", compile_kwargs={"dynamic": True}), decoding_cfg=None)

    assert not {"compile_encoder", "compile_cache_dir", "compile_kwargs"} & set(seen)


CONFIG_DIR = os.path.join(os.path.dirname(__file__), *[".."] * 4, "examples", "asr", "conf", "asr_streaming_inference")


@pytest.mark.unit
@pytest.mark.parametrize(
    "config_name, wrapper_name, expected",
    [
        ("cache_aware_ctc.yaml", "CacheAwareCTCInferenceWrapper", {"dynamic": True}),
        ("cache_aware_rnnt.yaml", "CacheAwareRNNTInferenceWrapper", {"dynamic": True}),
        ("buffered_ctc.yaml", "CTCInferenceWrapper", None),
        ("buffered_rnnt.yaml", "RNNTInferenceWrapper", None),
    ],
)
def test_shipped_configs_compile_the_cache_aware_encoder_for_a_changing_batch(
    monkeypatch, config_name, wrapper_name, expected
):
    seen = {}
    monkeypatch.setattr(
        f"nemo.collections.asr.inference.factory.base_builder.{wrapper_name}", lambda **kwargs: seen.update(kwargs)
    )
    cfg = OmegaConf.load(os.path.join(CONFIG_DIR, config_name))
    cfg.asr.compile_encoder = True

    BaseBuilder._build_asr(cfg, decoding_cfg=None)

    assert seen.get("compile_kwargs") == expected


@pytest.mark.unit
def test_builder_rejects_compile_for_the_salm_pipeline():
    cfg = _builder_cfg("salm", "buffered", compile_encoder=True)

    with pytest.raises(ValueError, match="SALM"):
        BaseBuilder._build_asr(cfg, decoding_cfg=None)


def _record_wrappers(monkeypatch):
    built = []
    for name in ["CTCInferenceWrapper", "CacheAwareCTCInferenceWrapper", "CacheAwareRNNTInferenceWrapper"]:
        monkeypatch.setattr(
            f"nemo.collections.asr.inference.factory.base_builder.{name}",
            lambda name=name, **kwargs: built.append((name, kwargs.get("compile_encoder", False))),
        )
    return built


@pytest.mark.unit
@pytest.mark.parametrize("decoding_type", ["ctc", "rnnt"])
def test_builder_rejects_compile_with_encoder_cuda_graphs_before_the_model_is_built(monkeypatch, decoding_type):
    built = _record_wrappers(monkeypatch)
    cfg = _builder_cfg(decoding_type, "cache_aware", compile_encoder=True, use_cuda_graphs=True)

    with pytest.raises(ValueError, match="asr.use_cuda_graphs cannot be combined"):
        BaseBuilder._build_asr(cfg, decoding_cfg=None)

    assert built == []


@pytest.mark.unit
def test_builder_accepts_each_of_compile_and_encoder_cuda_graphs_alone(monkeypatch):
    built = _record_wrappers(monkeypatch)

    BaseBuilder._build_asr(_builder_cfg("ctc", "cache_aware", compile_encoder=True), decoding_cfg=None)
    BaseBuilder._build_asr(_builder_cfg("rnnt", "cache_aware", use_cuda_graphs=True), decoding_cfg=None)
    # the buffered pipelines have no encoder CUDA-graph step, so the flag does not conflict there
    cfg = _builder_cfg("ctc", "buffered", compile_encoder=True, use_cuda_graphs=True)
    BaseBuilder._build_asr(cfg, decoding_cfg=None)

    assert built == [
        ("CacheAwareCTCInferenceWrapper", True),
        ("CacheAwareRNNTInferenceWrapper", False),
        ("CTCInferenceWrapper", True),
    ]


_COMPILE_TWICE = """
import sys, torch
from nemo.collections.asr.inference.utils.pipeline_utils import set_compile_cache_dir
from torch._dynamo.utils import counters
set_compile_cache_dir(sys.argv[1])
torch.manual_seed(0)
module = torch.compile(torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.GELU()).cuda())
module(torch.randn(8, 64, device="cuda"))
print(counters["inductor"]["fxgraph_cache_hit"], counters["inductor"]["fxgraph_cache_miss"])
"""


@pytest.mark.gpu
@pytest.mark.run_only_on("GPU")
def test_second_process_reuses_the_compiled_artifacts_from_the_cache_dir(tmp_path):
    def run():
        out = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(_COMPILE_TWICE), str(tmp_path / "cache")],
            capture_output=True,
            text=True,
            check=True,
        )
        return [int(v) for v in out.stdout.split()[-2:]]

    first_hits, first_misses = run()
    second_hits, second_misses = run()

    assert (first_hits, first_misses) == (0, 1)
    assert (second_hits, second_misses) == (1, 0)
