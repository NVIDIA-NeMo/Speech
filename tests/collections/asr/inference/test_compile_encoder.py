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
from nemo.collections.asr.parts.preprocessing.segment import AudioSegment
from nemo.collections.asr.parts.submodules.ctc_decoding import CTCDecodingConfig

BUFFERED = [CTCInferenceWrapper, RNNTInferenceWrapper]
CACHE_AWARE = [CacheAwareCTCInferenceWrapper, CacheAwareRNNTInferenceWrapper]


class _Encoder:
    cache_aware_stream_step = StreamingEncoder.cache_aware_stream_step

    def forward_internal(self, audio_signal, length, bypass_pre_encode=False, **kwargs):
        return ("eager", audio_signal, length, bypass_pre_encode, kwargs)


def _fake_model(encoder):
    vocab = SimpleNamespace(vocabulary=["a", "b"])
    return SimpleNamespace(_cfg={}, tokenizer=None, encoder=encoder, ctc_decoder=vocab, joint=vocab)


def _build(wrapper_class, events, **kwargs):
    """Runs the real ASRInferenceWrapper.__init__ of the class with a fake model and a recording post init."""

    class _Wrapper(wrapper_class):
        @staticmethod
        def load_model(model_name, map_location):
            events.append("load_model")
            return _fake_model(_Encoder())

        def set_dither_to_zero(self):
            pass

        def __post_init__(self):
            events.append("post_init")

    _Wrapper.__abstractmethods__ = frozenset()
    return _Wrapper(model_name="m", decoding_cfg=None, device="cpu", compute_dtype="float32", **kwargs)


EVENTS = []


@pytest.fixture
def compile_calls(monkeypatch):
    calls = []
    EVENTS.clear()

    def fake_compile(target, **kwargs):
        EVENTS.append("compile")
        calls.append({"target": target, "kwargs": kwargs, "cache_dir": os.environ.get("TORCHINDUCTOR_CACHE_DIR")})
        return target

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    return calls


@pytest.mark.unit
@pytest.mark.parametrize("wrapper_class", BUFFERED)
def test_buffered_wrappers_compile_the_whole_encoder_after_the_post_init(compile_calls, tmp_path, wrapper_class):
    wrapper = _build(wrapper_class, EVENTS, compile_encoder=True, compile_cache_dir=str(tmp_path / "cache"))

    assert EVENTS == ["load_model", "post_init", "compile"]
    assert len(compile_calls) == 1
    assert compile_calls[0]["target"] is wrapper.asr_model.encoder
    assert compile_calls[0]["cache_dir"] == str(tmp_path / "cache")  # already set when the compile starts
    assert os.path.isdir(tmp_path / "cache")


@pytest.mark.unit
@pytest.mark.parametrize("wrapper_class", CACHE_AWARE)
def test_cache_aware_wrappers_compile_the_encoder_body(compile_calls, tmp_path, wrapper_class):
    wrapper = _build(wrapper_class, EVENTS, compile_encoder=True, compile_cache_dir=str(tmp_path / "cache"))

    assert EVENTS == ["load_model", "post_init", "compile"]
    assert len(compile_calls) == 1
    assert compile_calls[0]["target"].__func__ is _Encoder.forward_internal  # the body, not the whole encoder
    assert compile_calls[0]["kwargs"] == {}  # nothing is added in the code, dynamic comes from the config
    assert compile_calls[0]["cache_dir"] == str(tmp_path / "cache")
    assert isinstance(wrapper.asr_model.encoder, _Encoder)


@pytest.mark.unit
@pytest.mark.parametrize("wrapper_class", BUFFERED + CACHE_AWARE)
def test_nothing_is_compiled_or_configured_unless_requested(compile_calls, wrapper_class):
    wrapper = _build(wrapper_class, [], compile_encoder=False)

    assert compile_calls == []
    assert "TORCHINDUCTOR_CACHE_DIR" not in os.environ
    assert isinstance(wrapper.asr_model.encoder, _Encoder)


@pytest.mark.unit
@pytest.mark.parametrize("wrapper_class", BUFFERED + CACHE_AWARE)
def test_cache_dir_without_compile_is_an_error_before_the_model_is_loaded(compile_calls, tmp_path, wrapper_class):
    events = []
    with pytest.raises(ValueError, match="compile_cache_dir"):
        _build(wrapper_class, events, compile_encoder=False, compile_cache_dir=str(tmp_path))

    assert events == []


@pytest.mark.unit
def test_compiled_cache_aware_body_pins_the_feature_length_and_passes_the_cache_through(monkeypatch, compile_calls):
    pinned = []
    monkeypatch.setattr(torch._dynamo, "mark_static", lambda tensor, dim: pinned.append((tensor, dim)))
    wrapper = _build(CacheAwareCTCInferenceWrapper, [], compile_encoder=True)
    audio, embeddings = torch.zeros(3, 80, 17), torch.zeros(3, 17, 64)
    length, cache = torch.tensor([17, 17, 17]), torch.ones(2)

    out = wrapper.asr_model.encoder.forward_internal(audio, length, cache_last_time=cache)
    wrapper.asr_model.encoder.forward_internal(embeddings, length, bypass_pre_encode=True)

    assert out[0] == "eager" and out[1] is audio and out[2] is length
    assert out[3] is False and out[4] == {"cache_last_time": cache}
    # only the call that still runs the pre-encoder carries features, so only that one is pinned, on the time axis
    assert [(t is audio, dim) for t, dim in pinned] == [(True, 2)]


@pytest.mark.unit
@pytest.mark.parametrize("wrapper_class", BUFFERED)
def test_buffered_wrappers_pass_the_compile_kwargs_unchanged(compile_calls, wrapper_class):
    kwargs = {"mode": "max-autotune", "fullgraph": True}
    _build(wrapper_class, EVENTS, compile_encoder=True, compile_kwargs=kwargs)

    assert [call["kwargs"] for call in compile_calls] == [{"mode": "max-autotune", "fullgraph": True}]


@pytest.mark.unit
@pytest.mark.parametrize("wrapper_class", CACHE_AWARE)
def test_cache_aware_wrappers_pass_the_compile_kwargs_unchanged(compile_calls, wrapper_class):
    kwargs = {"dynamic": True, "mode": "reduce-overhead"}
    _build(wrapper_class, EVENTS, compile_encoder=True, compile_kwargs=kwargs)

    assert [call["kwargs"] for call in compile_calls] == [{"dynamic": True, "mode": "reduce-overhead"}]


@pytest.mark.unit
@pytest.mark.parametrize("wrapper_class", BUFFERED + CACHE_AWARE)
def test_compile_kwargs_without_compile_is_an_error_before_the_model_is_loaded(compile_calls, wrapper_class):
    events = []
    with pytest.raises(ValueError, match="compile_kwargs"):
        _build(wrapper_class, events, compile_encoder=False, compile_kwargs={"mode": "max-autotune"})

    assert events == []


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
@pytest.mark.parametrize("wrapper_class", CACHE_AWARE)
def test_cache_aware_encoder_without_a_body_cannot_be_compiled(compile_calls, wrapper_class):
    class _Wrapper(wrapper_class):
        @staticmethod
        def load_model(model_name, map_location):
            return _fake_model(object())

        def set_dither_to_zero(self):
            pass

        def __post_init__(self):
            pass

    _Wrapper.__abstractmethods__ = frozenset()
    with pytest.raises(ValueError, match="forward_internal"):
        _Wrapper(model_name="m", decoding_cfg=None, device="cpu", compute_dtype="float32", compile_encoder=True)


@pytest.mark.unit
def test_only_an_encoder_whose_streaming_step_runs_the_body_can_have_it_compiled(compile_calls):
    # built without __init__: only the class decides, and no weights are needed
    transformer = object.__new__(getattr(StreamingTransformerEncoder, "__wrapped__", StreamingTransformerEncoder))
    eager_body = transformer.forward_internal
    with pytest.raises(ValueError, match="streaming step of StreamingTransformerEncoder"):
        compile_encoder_body(transformer)
    assert compile_calls == [] and transformer.forward_internal == eager_body

    conformer = object.__new__(getattr(ConformerEncoder, "__wrapped__", ConformerEncoder))
    eager_body = conformer.forward_internal
    compile_encoder_body(conformer)
    assert [call["target"] for call in compile_calls] == [eager_body]
    assert conformer.forward_internal != eager_body


@pytest.mark.unit
@pytest.mark.parametrize("wrapper_class", CACHE_AWARE)
def test_compile_and_encoder_cuda_graphs_cannot_be_combined(compile_calls, wrapper_class):
    wrapper = _build(wrapper_class, [], compile_encoder=True)
    graph_calls = []
    wrapper.asr_model.encoder.set_streaming_cuda_graphs = lambda enabled: graph_calls.append(enabled)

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


AN4_TRANSCRIPTS = {"an392-mjwl-b.wav": "repeat", "an402-mdms2-b.wav": "no"}


def _greedy_ctc_text(wrapper, log_probs):
    ids = torch.unique_consecutive(log_probs.argmax(dim=-1))
    return wrapper.tokenizer.ids_to_text([int(i) for i in ids if i != wrapper.get_blank_id()])


@pytest.mark.with_downloads
@pytest.mark.run_only_on('GPU')
@pytest.mark.unit
def test_compiled_buffered_ctc_encoder_runs_and_matches_eager_on_real_audio(test_data_dir):
    graph_runs = []

    def recording_inductor(graph_module, example_inputs):
        compiled = torch._dynamo.lookup_backend("inductor")(graph_module, example_inputs)

        def run(*args):
            graph_runs.append(len(args))
            return compiled(*args)

        return run

    def build(**kwargs):
        return CTCInferenceWrapper(
            model_name="stt_en_conformer_ctc_small",
            decoding_cfg=CTCDecodingConfig(),
            device="cuda",
            compute_dtype="float32",
            use_amp=False,
            **kwargs,
        )

    eager = build()
    compiled = build(compile_encoder=True, compile_kwargs={"backend": recording_inductor})

    wav_dir = os.path.join(test_data_dir, "asr", "test", "an4", "wav")
    audio = [
        torch.tensor(AudioSegment.from_file(os.path.join(wav_dir, name), target_sr=16000).samples)
        for name in AN4_TRANSCRIPTS
    ]
    signal = torch.nn.utils.rnn.pad_sequence(audio, batch_first=True).cuda()
    lengths = torch.tensor([len(samples) for samples in audio]).cuda()
    with torch.no_grad():
        features, feature_lengths = eager.asr_model.preprocessor(input_signal=signal, length=lengths)

    # two streams, then one: the batch of a streaming step shrinks when a stream ends
    for batch_size in (2, 1):
        runs_before = len(graph_runs)
        eager_log_probs = eager.get_logprobs(features[:batch_size], feature_lengths[:batch_size])
        compiled_log_probs = compiled.get_logprobs(features[:batch_size], feature_lengths[:batch_size])

        assert len(graph_runs) > runs_before  # the compiled graph ran, the eager encoder was not used instead
        assert compiled_log_probs.shape == eager_log_probs.shape
        # fused float32 kernels differ from eager in the last digits
        torch.testing.assert_close(compiled_log_probs, eager_log_probs, atol=1e-2, rtol=0)
        texts = [_greedy_ctc_text(compiled, log_probs) for log_probs in compiled_log_probs]
        assert texts == list(AN4_TRANSCRIPTS.values())[:batch_size]
