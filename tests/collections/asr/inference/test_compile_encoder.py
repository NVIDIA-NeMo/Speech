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
from nemo.collections.asr.inference.utils.context_manager import CacheAwareContext
from nemo.collections.asr.inference.utils.pipeline_utils import compile_encoder_body
from nemo.collections.asr.modules.conformer_encoder import ConformerEncoder
from nemo.collections.asr.modules.transformer_encoder import StreamingTransformerEncoder
from nemo.collections.asr.parts.mixins.streaming import StreamingEncoder
from nemo.collections.asr.parts.preprocessing.segment import AudioSegment
from nemo.collections.asr.parts.submodules.ctc_decoding import CTCDecodingConfig
from nemo.collections.asr.parts.submodules.rnnt_decoding import RNNTDecodingConfig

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


AN4_TRANSCRIPTS = {
    "an392-mjwl-b.wav": "repeat",
    "an402-mdms2-b.wav": "no",
    "cen3-fjlp-b.wav": "one fifty",
    "cen3-mjwl-b.wav": "nineteen",
}
GRAPH_RUNS = []


def _recording_inductor(graph_module, example_inputs):
    """The inductor backend, counting the runs of the compiled graph in GRAPH_RUNS."""
    compiled = torch._dynamo.lookup_backend("inductor")(graph_module, example_inputs)

    def run(*args):
        GRAPH_RUNS.append(len(args))
        return compiled(*args)

    return run


def _eager_and_compiled(wrapper_class, model_name, decoding_cfg, **compile_kwargs):
    kwargs = dict(
        model_name=model_name, decoding_cfg=decoding_cfg, device="cuda", compute_dtype="float32", use_amp=False
    )
    compile_kwargs["backend"] = _recording_inductor
    return wrapper_class(**kwargs), wrapper_class(**kwargs, compile_encoder=True, compile_kwargs=compile_kwargs)


def _an4_features(wrapper, test_data_dir, names):
    wav_dir = os.path.join(test_data_dir, "asr", "test", "an4", "wav")
    audio = [
        torch.tensor(AudioSegment.from_file(os.path.join(wav_dir, name), target_sr=16000).samples) for name in names
    ]
    signal = torch.nn.utils.rnn.pad_sequence(audio, batch_first=True).cuda()
    lengths = torch.tensor([len(samples) for samples in audio]).cuda()
    with torch.no_grad():
        return wrapper.asr_model.preprocessor(input_signal=signal, length=lengths)


def _greedy_ctc_text(wrapper, token_ids):
    ids = torch.unique_consecutive(torch.as_tensor(token_ids))
    return wrapper.tokenizer.ids_to_text([int(i) for i in ids if i != wrapper.get_blank_id()])


def _graph_runs(call):
    """Runs call and returns its result with the number of compiled-graph runs it caused."""
    runs_before = len(GRAPH_RUNS)
    result = call()
    return result, len(GRAPH_RUNS) - runs_before


@pytest.mark.with_downloads
@pytest.mark.run_only_on('GPU')
@pytest.mark.unit
def test_compiled_buffered_ctc_encoder_runs_and_matches_eager_on_real_audio(test_data_dir):
    names = ["an392-mjwl-b.wav", "an402-mdms2-b.wav"]
    eager, compiled = _eager_and_compiled(CTCInferenceWrapper, "stt_en_conformer_ctc_small", CTCDecodingConfig())
    features, feature_lengths = _an4_features(eager, test_data_dir, names)

    # two streams, then one: the batch of a streaming step shrinks when a stream ends
    for batch_size in (2, 1):
        batch = features[:batch_size], feature_lengths[:batch_size]
        eager_log_probs, eager_runs = _graph_runs(lambda: eager.get_logprobs(*batch))
        log_probs, compiled_runs = _graph_runs(lambda: compiled.get_logprobs(*batch))

        assert eager_runs == 0 and compiled_runs > 0  # only the wrapper asked to compile runs a compiled graph
        assert log_probs.shape == eager_log_probs.shape
        # fused float32 kernels differ from eager in the last digits
        torch.testing.assert_close(log_probs, eager_log_probs, atol=1e-2, rtol=0)
        texts = [_greedy_ctc_text(compiled, stream_log_probs.argmax(dim=-1)) for stream_log_probs in log_probs]
        assert texts == [AN4_TRANSCRIPTS[name] for name in names[:batch_size]]


@pytest.mark.with_downloads
@pytest.mark.run_only_on('GPU')
@pytest.mark.unit
def test_compiled_buffered_rnnt_encoder_runs_and_matches_eager_on_real_audio(test_data_dir):
    names = ["an392-mjwl-b.wav", "an402-mdms2-b.wav"]
    eager, compiled = _eager_and_compiled(
        RNNTInferenceWrapper, "stt_en_conformer_transducer_small", RNNTDecodingConfig()
    )
    features, feature_lengths = _an4_features(eager, test_data_dir, names)

    for batch_size in (2, 1):
        batch = features[:batch_size], feature_lengths[:batch_size]
        (eager_encoded, eager_lengths), eager_runs = _graph_runs(lambda: eager.encode(*batch))
        (encoded, encoded_lengths), compiled_runs = _graph_runs(lambda: compiled.encode(*batch))

        assert eager_runs == 0 and compiled_runs > 0
        assert encoded_lengths.tolist() == eager_lengths.tolist()
        torch.testing.assert_close(encoded, eager_encoded, atol=1e-4, rtol=0)
        hypotheses = compiled.decode(encoded, encoded_lengths, partial_hypotheses=None)
        texts = [compiled.tokenizer.ids_to_text(hypothesis.y_sequence.tolist()) for hypothesis in hypotheses]
        assert texts == [AN4_TRANSCRIPTS[name] for name in names[:batch_size]]


CACHE_AWARE_MODEL = "stt_en_fastconformer_hybrid_large_streaming_80ms"
CACHE_AWARE_AUDIO = ["cen3-fjlp-b.wav", "cen3-mjwl-b.wav"]  # the second one is shorter, so its stream ends first


def _cache_aware_wrappers(wrapper_class, decoding_cfg):
    eager, compiled = _eager_and_compiled(wrapper_class, CACHE_AWARE_MODEL, decoding_cfg, dynamic=True)
    # the compiled body runs the subsampling with PyTorch kernels, eager with a fused one of lower precision
    eager.asr_model.encoder.pre_encode.conv.fuse_triton = False
    return eager, compiled


def _cache_aware_steps(wrapper, features, feature_lengths):
    """Yields the active streams and their chunk for every streaming step, all chunks of the steady-state size."""
    streaming_cfg = wrapper.asr_model.encoder.streaming_cfg
    left, shift = streaming_cfg.pre_encode_cache_size[1], streaming_cfg.shift_size[1]
    chunk_size = streaming_cfg.chunk_size[1] + left
    # three more steps of silence per stream flush the frames the encoder holds back for their right context
    num_steps = [-(-int(length) // shift) + 3 for length in feature_lengths]
    features = torch.nn.functional.pad(features, (left, chunk_size + 3 * shift))
    for step in range(max(num_steps)):
        active = [stream for stream, steps in enumerate(num_steps) if step < steps]
        chunk = features[active, :, step * shift : step * shift + chunk_size]
        yield active, chunk, torch.full((len(active),), chunk_size, device=chunk.device)


def _keep_streams(context, hypotheses, kept):
    context = CacheAwareContext(
        context.cache_last_channel[:, kept], context.cache_last_time[:, kept], context.cache_last_channel_len[kept]
    )
    return context, None if hypotheses is None else [hypotheses[stream] for stream in kept]


def _assert_same_caches(context, eager_context):
    assert context.cache_last_channel_len.tolist() == eager_context.cache_last_channel_len.tolist()
    # the convolution cache holds activations up to about 35, the attention cache up to about 2
    torch.testing.assert_close(context.cache_last_channel, eager_context.cache_last_channel, atol=5e-4, rtol=0)
    torch.testing.assert_close(context.cache_last_time, eager_context.cache_last_time, atol=2e-2, rtol=0)


@pytest.mark.with_downloads
@pytest.mark.run_only_on('GPU')
@pytest.mark.timeout(900)
@pytest.mark.unit
def test_compiled_cache_aware_ctc_encoder_keeps_the_caches_of_eager_on_real_audio(test_data_dir):
    eager, compiled = _cache_aware_wrappers(CacheAwareCTCInferenceWrapper, CTCDecodingConfig())
    features, feature_lengths = _an4_features(eager, test_data_dir, CACHE_AWARE_AUDIO)
    contexts = [CacheAwareContext(*wrapper.get_initial_cache_state(batch_size=2)) for wrapper in (eager, compiled)]
    token_ids, batch_sizes, previous = [[], []], [], [0, 1]

    for active, chunk, chunk_lengths in _cache_aware_steps(eager, features, feature_lengths):
        kept = [previous.index(stream) for stream in active]
        contexts = [_keep_streams(context, None, kept)[0] for context in contexts]
        step = dict(drop_extra_pre_encoded=eager.drop_extra_pre_encoded, keep_all_outputs=False)
        (eager_log_probs, _, contexts[0]), eager_runs = _graph_runs(
            lambda: eager.stream_step(chunk, chunk_lengths, context=contexts[0], **step)
        )
        (log_probs, _, contexts[1]), compiled_runs = _graph_runs(
            lambda: compiled.stream_step(chunk, chunk_lengths, context=contexts[1], **step)
        )

        assert eager_runs == 0 and compiled_runs > 0
        assert log_probs.shape == eager_log_probs.shape
        torch.testing.assert_close(log_probs, eager_log_probs, atol=2e-2, rtol=0)
        _assert_same_caches(contexts[1], contexts[0])
        for stream, stream_log_probs in zip(active, log_probs):
            token_ids[stream] += stream_log_probs.argmax(dim=-1).tolist()
        batch_sizes.append(len(active))
        previous = active

    assert batch_sizes[0] == 2 and batch_sizes[-1] == 1 and len(batch_sizes) > 4  # two streams shrink to one
    assert [_greedy_ctc_text(compiled, ids) for ids in token_ids] == [AN4_TRANSCRIPTS[n] for n in CACHE_AWARE_AUDIO]


@pytest.mark.with_downloads
@pytest.mark.run_only_on('GPU')
@pytest.mark.timeout(900)
@pytest.mark.unit
def test_compiled_cache_aware_rnnt_encoder_keeps_the_caches_of_eager_on_real_audio(test_data_dir):
    eager, compiled = _cache_aware_wrappers(CacheAwareRNNTInferenceWrapper, RNNTDecodingConfig())
    features, feature_lengths = _an4_features(eager, test_data_dir, CACHE_AWARE_AUDIO)
    contexts = [CacheAwareContext(*wrapper.get_initial_cache_state(batch_size=2)) for wrapper in (eager, compiled)]
    hypotheses, texts, batch_sizes, previous = [None, None], [None, None], [], [0, 1]

    for active, chunk, chunk_lengths in _cache_aware_steps(eager, features, feature_lengths):
        kept = [previous.index(stream) for stream in active]
        (contexts[0], hypotheses[0]), (contexts[1], hypotheses[1]) = (
            _keep_streams(context, stream_hypotheses, kept) for context, stream_hypotheses in zip(contexts, hypotheses)
        )
        step = dict(drop_extra_pre_encoded=eager.drop_extra_pre_encoded, keep_all_outputs=False)
        (hypotheses[0], contexts[0]), eager_runs = _graph_runs(
            lambda: eager.stream_step(
                chunk, chunk_lengths, context=contexts[0], previous_hypotheses=hypotheses[0], **step
            )
        )
        (hypotheses[1], contexts[1]), compiled_runs = _graph_runs(
            lambda: compiled.stream_step(
                chunk, chunk_lengths, context=contexts[1], previous_hypotheses=hypotheses[1], **step
            )
        )

        assert eager_runs == 0 and compiled_runs > 0
        _assert_same_caches(contexts[1], contexts[0])
        for stream, hypothesis in zip(active, hypotheses[1]):
            texts[stream] = compiled.tokenizer.ids_to_text(hypothesis.y_sequence.tolist())
        batch_sizes.append(len(active))
        previous = active

    assert batch_sizes[0] == 2 and batch_sizes[-1] == 1 and len(batch_sizes) > 4
    assert texts == [AN4_TRANSCRIPTS[name] for name in CACHE_AWARE_AUDIO]
