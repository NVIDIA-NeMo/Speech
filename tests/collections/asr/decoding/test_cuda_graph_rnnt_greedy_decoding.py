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
import contextlib
import copy
import gc
import glob
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Callable

import lightning.pytorch as ptl
import pytest
import torch
from kaldialign import edit_distance
from omegaconf import DictConfig, open_dict

from nemo.core.config.pytorch_lightning import TrainerConfig
from nemo.core.utils.cuda_python_utils import (
    create_conditional_node_mempool,
    skip_cuda_python_test_if_cuda_graphs_conditional_nodes_not_supported,
    use_conditional_node_mempool,
)
from nemo.core.utils.optional_libs import TRITON_AVAILABLE

# These tests move the model to CUDA before calling transcribe(), so avoid forking DataLoader workers afterwards.
CUDA_GRAPH_TRANSCRIBE_NUM_WORKERS = 0


def test_forced_full_graph_compile_does_not_fallback():
    from nemo.collections.asr.parts.submodules.transducer_decoding.rnnt_label_looping import (
        GreedyBatchedRNNTLabelLoopingComputer,
    )

    accelerator_error = getattr(torch, "AcceleratorError", RuntimeError)
    computer = GreedyBatchedRNNTLabelLoopingComputer.__new__(GreedyBatchedRNNTLabelLoopingComputer)
    computer.cuda_graphs_allow_fallback = False

    with pytest.raises(RuntimeError, match="Full CUDA graph decoding failed"):
        computer._raise_or_warn_no_while_loop_cuda_graphs(accelerator_error("CUDA error: invalid argument"))


def test_conditional_node_restores_previous_stream_on_body_error(monkeypatch):
    from nemo.core.utils import cuda_python_utils

    if not cuda_python_utils.CUDA_PYTHON_AVAILABLE:
        pytest.skip("cuda-python is required to test with_conditional_node")

    class FakeStream:
        def __init__(self, name):
            self.name = name
            self.cuda_stream = name

    class FakeTorchCuda:
        def __init__(self):
            self.parent_stream = FakeStream("parent")
            self.body_stream = FakeStream("body")
            self.current = self.parent_stream
            self.set_calls = []

        def current_stream(self, device=None):
            return self.current

        def Stream(self, device=None):
            return self.body_stream

        def set_stream(self, stream):
            self.current = stream
            self.set_calls.append(stream)

    class FakeCudart:
        cudaStreamCaptureStatus = types.SimpleNamespace(cudaStreamCaptureStatusActive="active")
        cudaStreamUpdateCaptureDependenciesFlags = types.SimpleNamespace(cudaStreamSetCaptureDependencies="set")
        cudaStreamCaptureMode = types.SimpleNamespace(cudaStreamCaptureModeThreadLocal="thread_local")

        def __init__(self):
            self.ended_streams = []

        def cudaStreamGetCaptureInfo(self, stream):
            return ("active", None, "graph", ["dependency"])

        def cudaStreamUpdateCaptureDependencies(self, *args):
            return ()

        def cudaStreamBeginCaptureToGraph(self, *args):
            return ()

        def cudaStreamEndCapture(self, stream):
            self.ended_streams.append(stream)
            return ()

    class FakeCuda:
        CUgraphNodeType = types.SimpleNamespace(CU_GRAPH_NODE_TYPE_CONDITIONAL="conditional")
        CUgraphConditionalNodeType = types.SimpleNamespace(CU_GRAPH_COND_TYPE_WHILE="while")

        class CUgraphNodeParams:
            def __init__(self):
                self.conditional = types.SimpleNamespace(phGraph_out=["body_graph"])

        def cuGraphAddNode(self, *args):
            return ("node",)

        def cuCtxGetCurrent(self):
            return ("ctx",)

        def cuLaunchKernel(self, *args):
            return ()

    fake_torch_cuda = FakeTorchCuda()
    fake_cudart = FakeCudart()
    fake_args = types.SimpleNamespace(ctypes=types.SimpleNamespace(data=1234))
    fake_handle = types.SimpleNamespace(getPtr=lambda: 5678)

    monkeypatch.setattr(cuda_python_utils, "cu_call", lambda result: result)
    monkeypatch.setattr(cuda_python_utils, "cuda", FakeCuda())
    monkeypatch.setattr(cuda_python_utils, "cudart", fake_cudart)
    monkeypatch.setattr(cuda_python_utils, "cuda_python_version", "13.0.0")
    monkeypatch.setattr(cuda_python_utils.torch, "cuda", fake_torch_cuda)

    with pytest.raises(RuntimeError, match="body failed"):
        with cuda_python_utils.with_conditional_node("kernel", fake_args, fake_handle, device="cuda"):
            assert fake_torch_cuda.current_stream(device="cuda") is fake_torch_cuda.body_stream
            raise RuntimeError("body failed")

    assert fake_torch_cuda.current_stream(device="cuda") is fake_torch_cuda.parent_stream
    assert fake_torch_cuda.set_calls == [fake_torch_cuda.body_stream, fake_torch_cuda.parent_stream]
    assert fake_cudart.ended_streams == ["body"]


EXPANDABLE_SEGMENTS_ALLOCATOR_SETTINGS: dict[str, object] = {
    "expandable_segments": True,
    "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:256,garbage_collection_threshold:0.6,expandable_segments:True",
}


def _record_mempool_events(
    monkeypatch: pytest.MonkeyPatch, allocator_settings: dict[str, object], rejects_expandable_segments: bool
) -> list[tuple]:
    """Replace the allocator and the memory pool with fakes that append what happens to the returned list."""
    from nemo.core.utils import cuda_python_utils

    events: list[tuple] = []

    @contextlib.contextmanager
    def fake_use_mem_pool(pool, device=None):
        events.append(("enter_pool", pool, device))
        try:
            yield
        finally:
            events.append(("exit_pool",))

    def fake_snapshot() -> dict[str, object]:
        events.append(("snapshot",))
        return {"allocator_settings": allocator_settings}

    monkeypatch.setattr(cuda_python_utils, "_MEMPOOL_REJECTS_EXPANDABLE_SEGMENTS", rejects_expandable_segments)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", fake_use_mem_pool)
    monkeypatch.setattr(torch.cuda.memory, "_snapshot", fake_snapshot)
    monkeypatch.setattr(torch.cuda.memory, "_set_allocator_settings", lambda s: events.append(("set_settings", s)))
    return events


@pytest.mark.parametrize(
    "torch_version, rejects_expandable_segments",
    [("2.7.0", True), ("2.7.1+cu126", True), ("2.8.0", False), ("2.8.0a0+git0123456", False), ("2.13.0+cu130", False)],
)
def test_torch_mempool_expandable_segments_gate(torch_version: str, rejects_expandable_segments: bool) -> None:
    from nemo.core.utils import cuda_python_utils

    assert cuda_python_utils._torch_mempool_rejects_expandable_segments(torch_version) is rejects_expandable_segments


def test_conditional_node_mempool_turns_expandable_segments_off_on_torch_2_7(monkeypatch: pytest.MonkeyPatch) -> None:
    from nemo.core.utils import cuda_python_utils

    events = _record_mempool_events(
        monkeypatch, EXPANDABLE_SEGMENTS_ALLOCATOR_SETTINGS, rejects_expandable_segments=True
    )
    configured = EXPANDABLE_SEGMENTS_ALLOCATOR_SETTINGS["PYTORCH_CUDA_ALLOC_CONF"]

    with cuda_python_utils.use_conditional_node_mempool("pool", "cuda:0"):
        events.append(("body",))

    # Expandable segments are off before the pool is active and on again after it. The other options keep their values
    # because the settings are appended to and restored verbatim, not rebuilt from the one option.
    assert events == [
        ("snapshot",),
        ("set_settings", f"{configured},expandable_segments:False"),
        ("enter_pool", "pool", "cuda:0"),
        ("body",),
        ("exit_pool",),
        ("set_settings", configured),
    ]


def test_conditional_node_mempool_restores_expandable_segments_when_the_body_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nemo.core.utils import cuda_python_utils

    events = _record_mempool_events(
        monkeypatch, EXPANDABLE_SEGMENTS_ALLOCATOR_SETTINGS, rejects_expandable_segments=True
    )

    with pytest.raises(RuntimeError, match="capture failed"):
        with cuda_python_utils.use_conditional_node_mempool("pool", "cuda:0"):
            raise RuntimeError("capture failed")

    assert events[-2:] == [
        ("exit_pool",),
        ("set_settings", EXPANDABLE_SEGMENTS_ALLOCATOR_SETTINGS["PYTORCH_CUDA_ALLOC_CONF"]),
    ]


def test_conditional_node_mempool_keeps_regular_segments_on_torch_2_7(monkeypatch: pytest.MonkeyPatch) -> None:
    from nemo.core.utils import cuda_python_utils

    settings = {"expandable_segments": False, "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:256"}
    events = _record_mempool_events(monkeypatch, settings, rejects_expandable_segments=True)

    with cuda_python_utils.use_conditional_node_mempool("pool", "cuda:0"):
        pass

    assert events == [("snapshot",), ("enter_pool", "pool", "cuda:0"), ("exit_pool",)]


def test_conditional_node_mempool_does_not_touch_the_allocator_on_torch_2_8(monkeypatch: pytest.MonkeyPatch) -> None:
    from nemo.core.utils import cuda_python_utils

    events = _record_mempool_events(
        monkeypatch, EXPANDABLE_SEGMENTS_ALLOCATOR_SETTINGS, rejects_expandable_segments=False
    )

    with cuda_python_utils.use_conditional_node_mempool("pool", "cuda:0"):
        pass

    assert events == [("enter_pool", "pool", "cuda:0"), ("exit_pool",)]


@pytest.mark.unit
@pytest.mark.skipif(not torch.cuda.is_available(), reason="MemPool needs CUDA")
@pytest.mark.gpu
def test_conditional_node_mempool_left_for_gc_does_not_abort_forked_child() -> None:
    """A DataLoader worker forked while a dropped decoder still awaits GC must survive the GC of its pool."""
    device = torch.device("cuda", torch.cuda.current_device())
    gc.disable()  # the pool must still await collection when the process forks
    try:
        decoder_state = {"pool": create_conditional_node_mempool(device)}
        decoder_state["self"] = decoder_state
        with use_conditional_node_mempool(decoder_state["pool"], device):
            torch.ones(1024, device=device)  # a temporary, as in a capture, leaves a cached block in the pool
        del decoder_state
        pid = os.fork()
        if pid == 0:
            exit_code = 1
            try:
                gc.collect()
                exit_code = 0
            finally:
                os._exit(exit_code)
    finally:
        gc.enable()
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    gc.collect()


@pytest.mark.unit
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA decoder can run only on CUDA")
@pytest.mark.parametrize(
    "decoder_kind",
    [
        "rnnt_label_looping",
        "tdt_label_looping",
        "rnnt_frame_looping",
        "rnnt_malsd",
        "tdt_malsd",
        "ctc_greedy_ngram_lm",
        "ctc_beam",
    ],
)
@pytest.mark.gpu
def test_full_graph_memory_survives_empty_cache(
    decoder_kind: str, test_data_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Memory allocated while capturing a full graph must stay mapped as long as the graph can be replayed."""
    skip_cuda_python_test_if_cuda_graphs_conditional_nodes_not_supported()
    decode = _full_graph_decode_fn(decoder_kind, test_data_dir)

    def trace_length() -> int:
        return len(torch.cuda.memory._snapshot()["device_traces"][torch.cuda.current_device()])

    capture_bounds = []
    capture_begin, capture_end = torch.cuda.CUDAGraph.capture_begin, torch.cuda.CUDAGraph.capture_end

    def recording_capture_begin(graph: torch.cuda.CUDAGraph, *args, **kwargs) -> None:
        capture_bounds.append(trace_length())
        capture_begin(graph, *args, **kwargs)

    def recording_capture_end(graph: torch.cuda.CUDAGraph) -> None:
        capture_end(graph)
        capture_bounds.append(trace_length())

    monkeypatch.setattr(torch.cuda.CUDAGraph, "capture_begin", recording_capture_begin)
    monkeypatch.setattr(torch.cuda.CUDAGraph, "capture_end", recording_capture_end)

    torch.cuda.memory._record_memory_history(max_entries=100_000)
    try:
        with torch.inference_mode():
            expected = decode()
        torch.cuda.synchronize()
        traces = torch.cuda.memory._snapshot()["device_traces"][torch.cuda.current_device()]
    finally:
        torch.cuda.memory._record_memory_history(enabled=None)
    captured = [
        entry["addr"]
        for begin, end in zip(capture_bounds[::2], capture_bounds[1::2])
        for entry in traces[begin:end]
        if entry["action"] == "alloc"
    ]
    assert captured, "decoding did not capture a CUDA graph"

    torch.cuda.empty_cache()
    segments = torch.cuda.memory._snapshot()["segments"]
    released = [
        address
        for address in captured
        if not any(segment["address"] <= address < segment["address"] + segment["total_size"] for segment in segments)
    ]
    if released:
        # A graph left alive over released memory can crash CUDA graph captures in later tests.
        del decode
        gc.collect()
    assert not released, f"empty_cache() released {len(released)} of {len(captured)} allocations the graph uses"

    with torch.inference_mode():
        actual = decode()
    assert len(actual) == len(expected)
    assert all(torch.equal(output, expected_output) for output, expected_output in zip(actual, expected))


@pytest.mark.with_downloads
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA decoder can run only on CUDA")
@pytest.mark.parametrize(
    ("model_name", "batch_size", "enable_bfloat16"),
    [
        ("stt_en_fastconformer_transducer_large", 8, False),
        ("stt_en_fastconformer_transducer_large", 8, True),
    ],
)
@pytest.mark.parametrize("loop_labels", [False, True])
@pytest.mark.gpu
def test_cuda_graph_rnnt_greedy_decoder(
    model_name, batch_size, enable_bfloat16, loop_labels: bool, request, audio_filepaths
):
    if not loop_labels:
        skip_cuda_python_test_if_cuda_graphs_conditional_nodes_not_supported()
    if enable_bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("bfloat16 is not supported")

    device = torch.device("cuda")
    nemo_model = request.getfixturevalue(model_name).to(device)
    decoding_config = copy.deepcopy(nemo_model.cfg.decoding)

    with open_dict(decoding_config):
        decoding_config["greedy"]["max_symbols"] = 5
        decoding_config["greedy"]["loop_labels"] = loop_labels
        decoding_config["greedy"]["use_cuda_graph_decoder"] = False

    nemo_model.change_decoding_strategy(decoding_config)

    with torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=enable_bfloat16):
        actual_hypotheses = nemo_model.transcribe(
            audio_filepaths, batch_size=batch_size, num_workers=CUDA_GRAPH_TRANSCRIBE_NUM_WORKERS
        )

    actual_transcripts = [hyp.text for hyp in actual_hypotheses]
    actual_y_sequences = [hyp.y_sequence for hyp in actual_hypotheses]

    decoding_config["greedy"]["use_cuda_graph_decoder"] = True

    nemo_model.change_decoding_strategy(decoding_config)

    with torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=enable_bfloat16):
        fast_hypotheses = nemo_model.transcribe(
            audio_filepaths, batch_size=batch_size, num_workers=CUDA_GRAPH_TRANSCRIBE_NUM_WORKERS
        )

    fast_transcripts = [hyp.text for hyp in fast_hypotheses]
    fast_y_sequences = [hyp.y_sequence for hyp in fast_hypotheses]

    total_dist = sum(
        edit_distance(r.split(), h.split())['total'] for r, h in zip(actual_transcripts, fast_transcripts)
    )
    total_words = sum(len(r.split()) for r in actual_transcripts)
    wer = total_dist / total_words if total_words > 0 else 0.0
    y_sequence_eq = [torch.equal(act_y, fast_y) for (act_y, fast_y) in zip(actual_y_sequences, fast_y_sequences)]

    assert wer <= 1e-3, "Cuda graph greedy decoder should match original decoder implementation."
    assert all(y_sequence_eq), "Cuda graph greedy decoder should match original decoder implementation."

    for actual, fast in zip(actual_transcripts, fast_transcripts):
        if actual != fast:
            print("erroneous samples:")
            print("Original transcript:", actual)
            print("New transcript:", fast)


@pytest.mark.with_downloads
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA decoder can run only on CUDA")
@pytest.mark.parametrize("force_mode", ["no_graphs", "no_while_loops", "full_graph"])
@pytest.mark.parametrize("enable_bfloat16", [False, True])
@pytest.mark.gpu
def test_loop_labels_cuda_graph_rnnt_greedy_decoder_forced_mode(
    stt_en_fastconformer_transducer_large, force_mode: str, enable_bfloat16: bool, audio_filepaths
):
    """
    Testing Label-Looping algorithm with CUDA graphs in forced mode.
    This test guarantees that we check that the fallback behavior is working.
    NB: Since it is impossible to directly debug CUDA graphs, when making changes,
    start testing and debugging the code with forced "no_graphs" mode.
    """
    if enable_bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("bfloat16 is not supported")

    if force_mode == "full_graph":
        skip_cuda_python_test_if_cuda_graphs_conditional_nodes_not_supported()

    batch_size = 16
    device = torch.device("cuda")
    nemo_model = stt_en_fastconformer_transducer_large.to(device)
    decoding_config = copy.deepcopy(nemo_model.cfg.decoding)

    with open_dict(decoding_config):
        decoding_config["greedy"]["max_symbols"] = 5
        decoding_config["greedy"]["loop_labels"] = True
        decoding_config["greedy"]["use_cuda_graph_decoder"] = False
        # test that alignments and confidence do not introduce failures
        decoding_config["greedy"]["preserve_alignments"] = True
        decoding_config["greedy"]["preserve_frame_confidence"] = True

    nemo_model.change_decoding_strategy(decoding_config)

    with torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=enable_bfloat16):
        actual_hypotheses = nemo_model.transcribe(
            audio_filepaths, batch_size=batch_size, num_workers=CUDA_GRAPH_TRANSCRIBE_NUM_WORKERS
        )
    actual_transcripts = [hyp.text for hyp in actual_hypotheses]

    # transcribe with use implementation with cuda graphs
    decoding_config["greedy"]["use_cuda_graph_decoder"] = True
    nemo_model.change_decoding_strategy(decoding_config)
    backup_cuda_graph_mode = nemo_model.decoding.decoding.decoding_computer.cuda_graphs_mode
    try:
        nemo_model.decoding.decoding.decoding_computer.force_cuda_graphs_mode(mode=force_mode)

        with torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=enable_bfloat16):
            fast_hypotheses = nemo_model.transcribe(
                audio_filepaths, batch_size=batch_size, num_workers=CUDA_GRAPH_TRANSCRIBE_NUM_WORKERS
            )
        fast_transcripts = [hyp.text for hyp in fast_hypotheses]

        total_dist = sum(
            edit_distance(r.split(), h.split())['total'] for r, h in zip(actual_transcripts, fast_transcripts)
        )
        total_words = sum(len(r.split()) for r in actual_transcripts)
        wer = total_dist / total_words if total_words > 0 else 0.0

        assert wer <= 1e-3, "Cuda graph greedy decoder should match original decoder implementation."

        for actual, fast in zip(actual_transcripts, fast_transcripts):
            if actual != fast:
                print("erroneous samples:")
                print("Original transcript:", actual)
                print("New transcript:", fast)
    finally:
        nemo_model.decoding.decoding.decoding_computer.force_cuda_graphs_mode(mode=backup_cuda_graph_mode)


@pytest.mark.with_downloads
@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
    reason="Test requires CUDA device with bf16 support",
)
@pytest.mark.parametrize("is_tdt", [False, True])
@pytest.mark.gpu
def test_loop_labels_cuda_graph_ddp_mixed_precision(
    request,
    tmp_path_factory,
    an4_train_manifest_corrected,
    is_tdt: bool,
):
    """CUDA graphs with DDP and mixed precision have bugs. We need to test that validation works with these settings."""
    batch_size = 16
    model = request.getfixturevalue(
        "stt_en_fastconformer_tdt_large" if is_tdt else "stt_en_fastconformer_transducer_large"
    )

    # instantiate trainer with bf16 mixed precision
    trainer_cfg = TrainerConfig(devices=[0], accelerator="cuda", strategy="ddp", max_epochs=1, precision="bf16-mixed")
    trainer = ptl.Trainer(**DictConfig(trainer_cfg))

    # setup validation data
    val_ds_cfg = model.cfg.validation_ds
    with open_dict(val_ds_cfg):
        val_ds_cfg.manifest_filepath = [str(an4_train_manifest_corrected)]
        val_ds_cfg.batch_size = batch_size
        val_ds_cfg.is_tarred = False
        val_ds_cfg.use_lhotse = False
        if is_tdt:
            # TDT model has config with missing mandatory values, this results in errors when setting up validation data
            # we set all the mandatory values to dummy values
            model.cfg.train_ds.tarred_audio_filepaths = None
            model.cfg.train_ds.manifest_filepath = None
            model.cfg.test_ds.manifest_filepath = None
            model.cfg.tokenizer.dir = None

    model.setup_multiple_validation_data(val_ds_cfg)

    # validate using trainer
    val_results = trainer.validate(model)
    wer = val_results[0]["val_wer"]

    # explicitly free resources, then test conditions
    trainer._teardown()
    # teardown from the trainer is not enough, and problem with CPU will still exist, related issue:
    # https://github.com/Lightning-AI/pytorch-lightning/issues/18803)
    # solution is to destroy torch process group explicitly
    torch.distributed.destroy_process_group()

    assert wer <= 0.1, f"WER is too high: {wer}"


@pytest.mark.with_downloads
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="Test requires 2 GPUs")
@pytest.mark.parametrize("loop_labels", [False, True])
@pytest.mark.gpu
def test_change_devices(loop_labels: bool, stt_en_fastconformer_transducer_large, audio_filepaths):
    if not loop_labels:
        skip_cuda_python_test_if_cuda_graphs_conditional_nodes_not_supported()

    first_device = torch.device("cuda:0")
    second_device = torch.device("cuda:1")

    batch_size = 8

    nemo_model = stt_en_fastconformer_transducer_large.to(second_device)
    decoding_config = copy.deepcopy(nemo_model.cfg.decoding)

    with open_dict(decoding_config):
        decoding_config["greedy"]["max_symbols"] = 5
        decoding_config["greedy"]["loop_labels"] = loop_labels
        decoding_config["greedy"]["use_cuda_graph_decoder"] = True

    nemo_model.change_decoding_strategy(decoding_config)

    # Test that the model can run successfully when it is first
    # initialized on second_device and then transferred to
    # true_device
    nemo_model.to(first_device)
    with torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=True):
        second_device_hypotheses = nemo_model.transcribe(
            audio_filepaths, batch_size=batch_size, num_workers=CUDA_GRAPH_TRANSCRIBE_NUM_WORKERS
        )
    second_device_transcripts = [hyp.text for hyp in second_device_hypotheses]

    # Test that the model can run successfully back on second_device
    # after having been first run on first_device. Because the
    # decoder's data structures are lazily initialized, this activates
    # slightly different code than the first case (where the decoder
    # has not run at all), so we want to exercise both cases.
    nemo_model.to(second_device)

    with torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=True):
        first_device_hypotheses = nemo_model.transcribe(
            audio_filepaths, batch_size=batch_size, num_workers=CUDA_GRAPH_TRANSCRIBE_NUM_WORKERS
        )
    first_device_transcripts = [hyp.text for hyp in first_device_hypotheses]
    # Sanity check: The device we run on should not change execution
    # output.
    assert first_device_transcripts == second_device_transcripts


@pytest.fixture(scope="module")
def audio_filepaths(test_data_dir):
    # glob excludes the archive's hidden ._*.wav metadata files.
    paths = glob.glob(os.path.join(test_data_dir, "asr/test/an4/wav/*.wav"))
    assert paths, "No AN4 test audio found"
    return paths


@pytest.mark.unit
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="Test requires 2 GPUs")
@pytest.mark.gpu
def test_cuda_graph_setup_on_second_gpu_leaves_first_gpu_untouched():
    # a CUDA context lives as long as its process: only a fresh process can show that none was created, and one
    # process runs every configuration because importing NeMo takes longer than decoding
    result = subprocess.run([sys.executable, "-c", _GRAPHS_ON_SECOND_GPU_SCRIPT], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.splitlines()[-1])
    # configurations after the first one that opens a context on cuda:0 are masked by it
    assert report["first_configuration_with_context_on_cuda0"] is None, report
    assert report["current_device"] == 0, report
    assert report["differs_from_eager"] == [], report
    assert report["warmup_streams"] == {"rnnt_label_looping": ["cuda:1"], "tdt_label_looping": ["cuda:1"]}, report


_GRAPHS_ON_TWO_GPUS_SCRIPT = """
import json
import torch
from nemo.collections.common.parts.optional_cuda_graphs import capture_cuda_graph

replayed = {}
# cuda:1 first: the first capture of a process used to fix the GPU every later capture ran on
for device in ("cuda:1", "cuda:0"):
    static_input = torch.zeros(4, device=device)
    graph, output = capture_cuda_graph(lambda: static_input * 2, device=device)
    static_input.fill_(5)
    graph.replay()
    torch.cuda.synchronize(device)
    replayed[device] = output.tolist()
print(json.dumps(replayed))
"""


@pytest.mark.unit
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="Test requires 2 GPUs")
@pytest.mark.gpu
def test_graphs_captured_on_two_gpus_in_one_process_replay_on_their_own_device():
    # a fresh process: PyTorch creates its default capture stream at the first capture, on the GPU that is current then
    result = subprocess.run([sys.executable, "-c", _GRAPHS_ON_TWO_GPUS_SCRIPT], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    # 5 * 2 on both GPUs: a graph captured on the wrong GPU records nothing and replays as zeros
    assert json.loads(result.stdout.splitlines()[-1]) == {"cuda:1": [10.0] * 4, "cuda:0": [10.0] * 4}


def _full_graph_decode_fn(decoder_kind: str, test_data_dir: str) -> Callable[[], list[torch.Tensor]]:
    """Build a decoder in full-graph mode and return a function that decodes the same random inputs on every call."""
    from nemo.collections.asr.modules import RNNTDecoder, RNNTJoint
    from nemo.collections.asr.parts.submodules.ctc_batched_beam_decoding import BatchedBeamCTCComputer
    from nemo.collections.asr.parts.submodules.ctc_greedy_decoding import GreedyBatchedCTCInfer
    from nemo.collections.asr.parts.submodules.cuda_graph_rnnt_greedy_decoding import RNNTGreedyDecodeCudaGraph
    from nemo.collections.asr.parts.submodules.rnnt_greedy_decoding import GreedyBatchedRNNTInfer
    from nemo.collections.asr.parts.submodules.rnnt_malsd_batched_computer import ModifiedALSDBatchedRNNTComputer
    from nemo.collections.asr.parts.submodules.tdt_malsd_batched_computer import ModifiedALSDBatchedTDTComputer
    from nemo.collections.asr.parts.submodules.transducer_decoding.rnnt_label_looping import (
        GreedyBatchedRNNTLabelLoopingComputer,
    )
    from nemo.collections.asr.parts.submodules.transducer_decoding.tdt_label_looping import (
        GreedyBatchedTDTLabelLoopingComputer,
    )

    torch.manual_seed(0)
    lengths = torch.tensor([16, 5, 11, 8], device="cuda")

    if decoder_kind == "ctc_greedy_ngram_lm":
        if not TRITON_AVAILABLE:
            pytest.skip("Triton is required for CUDA-graph N-gram LM decoding")
        lm_vocab_size = 1024
        lm_path = Path(test_data_dir) / "asr/kenlm_ngram_lm/parakeet-tdt_ctc-110m-libri-1024.kenlm.tmp.arpa"
        ctc_greedy = GreedyBatchedCTCInfer(
            blank_id=lm_vocab_size, ngram_lm_model=str(lm_path), ngram_lm_alpha=0.2, allow_cuda_graphs=True
        )
        ctc_greedy.force_cuda_graphs_mode(mode="full_graph")
        log_probs = torch.randn(4, 16, lm_vocab_size + 1, device="cuda").log_softmax(dim=-1)

        def decode_ctc_greedy() -> list[torch.Tensor]:
            (hyps,) = ctc_greedy(decoder_output=log_probs, decoder_lengths=lengths)
            return [torch.as_tensor(hyp.y_sequence).clone() for hyp in hyps]

        return decode_ctc_greedy

    vocab_size, hidden_size, durations = 5, 8, [0, 1, 2, 4]
    if decoder_kind == "ctc_beam":
        ctc_beam = BatchedBeamCTCComputer(blank_index=vocab_size, beam_size=4, allow_cuda_graphs=True)
        ctc_beam.force_cuda_graphs_mode(mode="full_graph")
        log_probs = torch.randn(4, 16, vocab_size + 1, device="cuda").log_softmax(dim=-1)

        def decode_ctc_beam() -> list[torch.Tensor]:
            hyps = ctc_beam(log_probs, lengths)
            return [hyps.scores.clone(), hyps.transcript_wb.clone()]

        return decode_ctc_beam

    decoder = RNNTDecoder(prednet={"pred_hidden": hidden_size, "pred_rnn_layers": 1}, vocab_size=vocab_size)
    joint = RNNTJoint(
        jointnet={
            "encoder_hidden": hidden_size,
            "pred_hidden": hidden_size,
            "joint_hidden": hidden_size,
            "activation": "relu",
        },
        num_classes=vocab_size,
        num_extra_outputs=len(durations) if decoder_kind.startswith("tdt") else 0,
    )
    decoder, joint = decoder.cuda().eval(), joint.cuda().eval()
    encoder_output = torch.randn(4, 16, hidden_size, device="cuda")

    if decoder_kind == "rnnt_frame_looping":
        frame_looping = GreedyBatchedRNNTInfer(
            decoder_model=decoder,
            joint_model=joint,
            blank_index=vocab_size,
            max_symbols_per_step=10,
            loop_labels=False,
            use_cuda_graph_decoder=True,
        )
        assert isinstance(frame_looping._greedy_decode, RNNTGreedyDecodeCudaGraph)

        def decode_frame_looping() -> list[torch.Tensor]:
            (hyps,) = frame_looping(encoder_output=encoder_output.transpose(1, 2), encoded_lengths=lengths)
            return [torch.as_tensor(hyp.y_sequence).clone() for hyp in hyps]

        return decode_frame_looping

    common = dict(decoder=decoder, joint=joint, blank_index=vocab_size, max_symbols_per_step=10)
    if decoder_kind == "rnnt_label_looping":
        computer = GreedyBatchedRNNTLabelLoopingComputer(**common)
    elif decoder_kind == "tdt_label_looping":
        computer = GreedyBatchedTDTLabelLoopingComputer(durations=durations, **common)
    elif decoder_kind == "rnnt_malsd":
        computer = ModifiedALSDBatchedRNNTComputer(beam_size=4, allow_cuda_graphs=True, **common)
    else:
        computer = ModifiedALSDBatchedTDTComputer(durations=durations, beam_size=4, allow_cuda_graphs=True, **common)
    computer.force_cuda_graphs_mode(mode="full_graph")

    def decode_transducer() -> list[torch.Tensor]:
        hyps, _ = computer(encoder_output, lengths)
        if decoder_kind.endswith("malsd"):
            return [hyps.scores.clone(), hyps.transcript_wb.clone()]
        return [hyps.transcript.clone(), hyps.current_lengths.clone()]

    return decode_transducer


# Sets up the CUDA graphs of every decoder and encoder step on cuda:1, each configuration after the previous one, and
# reports the first one that leaves a CUDA context on cuda:0, with the configurations whose output differs from eager.
_GRAPHS_ON_SECOND_GPU_SCRIPT = """
import json
import os
import tempfile
import types

import torch

from nemo.collections.asr.modules import RNNTDecoder, RNNTJoint
from nemo.collections.asr.modules.conformer_encoder import ConformerEncoder
from nemo.collections.asr.parts.submodules.ctc_batched_beam_decoding import BatchedBeamCTCComputer
from nemo.collections.asr.parts.submodules.ctc_greedy_decoding import GreedyBatchedCTCInfer
from nemo.collections.asr.parts.submodules.rnnt_greedy_decoding import GreedyBatchedRNNTInfer
from nemo.collections.asr.parts.submodules.rnnt_malsd_batched_computer import ModifiedALSDBatchedRNNTComputer
from nemo.collections.asr.parts.submodules.tdt_malsd_batched_computer import ModifiedALSDBatchedTDTComputer
from nemo.collections.asr.parts.submodules.transducer_decoding.rnnt_label_looping import (
    GreedyBatchedRNNTLabelLoopingComputer,
)
from nemo.collections.asr.parts.submodules.transducer_decoding.tdt_label_looping import (
    GreedyBatchedTDTLabelLoopingComputer,
)
from nemo.collections.asr.modules.online_encoder_graphs import _ASRWindowGraphs, _StreamingStepGraphs
from nemo.collections.common.parts.optional_cuda_graphs import capture_cuda_graph

torch.manual_seed(0)
device = torch.device("cuda:1")
vocab_size, hidden_size, durations = 5, 8, [0, 1, 2, 4]
lengths = torch.tensor([16, 5, 11, 8], device=device)
encoder_output = torch.randn(4, 16, hidden_size, device=device)
log_probs = torch.randn(4, 16, vocab_size + 1, device=device).log_softmax(dim=-1)
joint_config = dict(encoder_hidden=hidden_size, pred_hidden=hidden_size, joint_hidden=hidden_size, activation="relu")
decoder = RNNTDecoder(prednet={"pred_hidden": hidden_size, "pred_rnn_layers": 1}, vocab_size=vocab_size)
joint = RNNTJoint(jointnet=joint_config, num_classes=vocab_size)
tdt_joint = RNNTJoint(jointnet=joint_config, num_classes=vocab_size, num_extra_outputs=len(durations))
decoder, joint, tdt_joint = decoder.to(device).eval(), joint.to(device).eval(), tdt_joint.to(device).eval()


def tiny_arpa():
    tokens = [chr(100 + i) for i in range(vocab_size)]
    lines = ["\\\\data\\\\", f"ngram 1={vocab_size + 3}", "ngram 2=2", "", "\\\\1-grams:"]
    lines += ["-1.0\\t<unk>\\t0", "0\\t<s>\\t-0.5", "-1.0\\t</s>\\t0"] + [f"-1.2\\t{t}\\t-0.3" for t in tokens]
    lines += ["", "\\\\2-grams:", f"-0.5\\t{tokens[0]} {tokens[1]}", f"-0.6\\t{tokens[1]} {tokens[2]}", "", "\\\\end\\\\", ""]
    path = os.path.join(tempfile.mkdtemp(), "tiny.arpa")
    with open(path, "w") as f:
        f.write("\\n".join(lines))
    return path


def transducer(computer_class, joint_model, mode, **kwargs):
    computer = computer_class(
        decoder=decoder, joint=joint_model, blank_index=vocab_size, max_symbols_per_step=10, **kwargs
    )
    if mode == "no_graphs":
        computer.force_cuda_graphs_mode(mode="no_graphs")
    elif mode != "default":
        computer.force_cuda_graphs_mode(mode=mode)
    return computer


def decode_label_looping(mode):
    return transducer(GreedyBatchedRNNTLabelLoopingComputer, joint, mode)(encoder_output, lengths)[0].transcript


def decode_tdt_label_looping(mode):
    computer = transducer(GreedyBatchedTDTLabelLoopingComputer, tdt_joint, mode, durations=durations)
    return computer(encoder_output, lengths)[0].transcript


def decode_rnnt_malsd(mode):
    computer = transducer(ModifiedALSDBatchedRNNTComputer, joint, mode, beam_size=4, allow_cuda_graphs=True)
    return computer(encoder_output, lengths)[0].transcript_wb


def decode_tdt_malsd(mode):
    computer = transducer(
        ModifiedALSDBatchedTDTComputer, tdt_joint, mode, durations=durations, beam_size=4, allow_cuda_graphs=True
    )
    return computer(encoder_output, lengths)[0].transcript_wb


def warmup_stream_devices(computer_class, joint_model, **kwargs):
    computer = transducer(computer_class, joint_model, "no_while_loops", **kwargs)
    computer(encoder_output, lengths)
    created, make_stream = [], torch.cuda.Stream

    def recording_stream(*args, **kwargs):
        stream = make_stream(*args, **kwargs)
        # torch wraps its existing streams in the same class, with a stream_id: only new streams count
        if "stream_id" not in kwargs:
            created.append(stream)
        return stream

    torch.cuda.Stream = recording_stream
    try:
        computer._warmup_for_cuda_graphs()
    finally:
        torch.cuda.Stream = make_stream
    return [str(stream.device) for stream in created]


def decode_ctc_beam(mode):
    computer = BatchedBeamCTCComputer(blank_index=vocab_size, beam_size=4, allow_cuda_graphs=True)
    if mode != "default":
        computer.force_cuda_graphs_mode(mode=mode)
    return computer(log_probs, lengths).transcript_wb


lm_path = tiny_arpa()


def decode_ctc_greedy_lm(mode):
    computer = GreedyBatchedCTCInfer(
        blank_id=vocab_size, ngram_lm_model=lm_path, ngram_lm_alpha=0.2, allow_cuda_graphs=mode != "no_graphs"
    )
    if mode not in ("default", "no_graphs"):
        computer.force_cuda_graphs_mode(mode=mode)
    (hyps,) = computer(decoder_output=log_probs, decoder_lengths=lengths)
    return [torch.as_tensor(hyp.y_sequence) for hyp in hyps]


def decode_rnnt_frame_looping(mode):
    computer = GreedyBatchedRNNTInfer(
        decoder_model=decoder,
        joint_model=joint,
        blank_index=vocab_size,
        max_symbols_per_step=10,
        loop_labels=False,
        use_cuda_graph_decoder=mode != "no_graphs",
    )
    (hyps,) = computer(encoder_output=encoder_output.transpose(1, 2), encoded_lengths=lengths)
    return [torch.as_tensor(hyp.y_sequence) for hyp in hyps]


def stream_encoder(mode):
    torch.manual_seed(1)
    encoder = ConformerEncoder(
        feat_in=80,
        n_layers=2,
        d_model=64,
        n_heads=4,
        ff_expansion_factor=2,
        subsampling="dw_striding",
        subsampling_factor=8,
        subsampling_conv_channels=32,
        causal_downsampling=True,
        self_attention_model="rel_pos",
        att_context_size=[[8, 1], [8, 0]],
        att_context_style="chunked_limited",
        conv_kernel_size=5,
        conv_context_size="causal",
    )
    encoder = encoder.to(device).eval()
    encoder.setup_streaming_params()
    chunk_length = encoder.streaming_cfg.chunk_size[1] + encoder.streaming_cfg.pre_encode_cache_size[1]
    chunks = [torch.randn(2, 80, chunk_length, device=device) for _ in range(6)]
    lengths_in_chunk = torch.full((2,), chunk_length, dtype=torch.int64, device=device)
    if mode != "no_graphs":
        encoder.set_streaming_cuda_graphs(enabled=True, warmup_steps=2)
    cache_channel, cache_time, cache_length = encoder.get_initial_cache_state(batch_size=2)
    outputs = []
    for chunk in chunks:
        out = encoder.cache_aware_stream_step(
            processed_signal=chunk,
            processed_signal_length=lengths_in_chunk,
            cache_last_channel=cache_channel,
            cache_last_time=cache_time,
            cache_last_channel_len=cache_length,
            keep_all_outputs=False,
            drop_extra_pre_encoded=encoder.streaming_cfg.drop_extra_pre_encoded,
        )
        outputs.append(out[0].clone())
        _, _, cache_channel, cache_time, cache_length = out
    return outputs


def replay_captured_graph(mode):
    x, out = torch.ones(8, device=device), torch.zeros(8, device=device)
    if mode == "no_graphs":
        return x * 2
    graph, _ = capture_cuda_graph(lambda: out.copy_(x * 2), device=device)
    x.fill_(5.0)
    out.zero_()
    graph.replay()
    return out / 5


class ScaleEncoder(torch.nn.Module):
    def forward(self, audio_signal, length):
        return audio_signal * 2, length


def replay_online_asr_window_graph(mode):
    first = torch.arange(72.0, device=device).view(3, 4, 6)
    second = first.flip(0) / 3
    window_lengths = torch.full((3,), 6, device=device)
    if mode == "no_graphs":
        return second
    cache = _ASRWindowGraphs()
    cache(ScaleEncoder(), first, window_lengths, capture_now=True)
    assert len(cache.graphs) == 1, "the graph was not captured: the encoder ran eagerly"
    return cache(ScaleEncoder(), second, window_lengths) / 2


def replay_online_streaming_step_graph(mode):
    first = torch.arange(30.0, device=device).view(2, 5, 3)
    second = first.flip(0) / 3
    chunk_lengths = torch.full((2,), 5, device=device)

    def step(state, chunk, chunk_length):
        state.spkcache = state.spkcache + 1
        return state, chunk * 2

    if mode == "no_graphs":
        return second
    state = types.SimpleNamespace(spkcache=torch.zeros(2, 4, device=device), spkcache_compressed=False)
    cache = _StreamingStepGraphs()
    cache(step, state, first, chunk_lengths, extra_key=(), capture_now=True)
    assert len(cache.graphs) == 1, "the graph was not captured: the step ran eagerly"
    return cache(step, state, second, chunk_lengths, extra_key=())[1] / 2


def cannot_compile_conditional_nodes(error):
    while error is not None:
        if "UNSUPPORTED_PTX_VERSION" in str(error):
            return True
        error = error.__cause__ or error.__context__
    return False


def same(first, second):
    if isinstance(first, torch.Tensor):
        return torch.equal(first.cpu(), second.cpu())
    return len(first) == len(second) and all(same(a, b) for a, b in zip(first, second))


# the CTC decoders run without while loops: the full graph needs conditional nodes, which not every driver compiles
# (the frame-looping decoder always needs them, so it is last: a failed capture can leave the device busy)
configurations = [
    (name, fn, modes)
    for name, fn, modes in [
        ("rnnt_label_looping", decode_label_looping, ["default", "no_while_loops"]),
        ("tdt_label_looping", decode_tdt_label_looping, ["default", "no_while_loops"]),
        ("rnnt_malsd", decode_rnnt_malsd, ["default", "no_while_loops"]),
        ("tdt_malsd", decode_tdt_malsd, ["default", "no_while_loops"]),
        ("ctc_beam", decode_ctc_beam, ["no_while_loops"]),
        ("ctc_greedy_ngram_lm", decode_ctc_greedy_lm, ["no_while_loops"]),
        ("streaming_encoder", stream_encoder, ["graphs"]),
        ("capture_cuda_graph", replay_captured_graph, ["graphs"]),
        ("online_asr_window_graphs", replay_online_asr_window_graph, ["graphs"]),
        ("online_streaming_step_graphs", replay_online_streaming_step_graph, ["graphs"]),
        ("rnnt_frame_looping", decode_rnnt_frame_looping, ["graphs"]),
    ]
]
first_with_context, differs, not_run = None, [], {}
with torch.inference_mode():
    for name, fn, modes in configurations:
        for mode in modes:
            label = f"{name}/{mode}"
            try:
                with_graphs = fn(mode)
                graphs_ran = True
            except Exception as e:
                # only the frame-looping graph, and only for a driver that cannot compile conditional nodes
                if name != "rnnt_frame_looping" or not cannot_compile_conditional_nodes(e):
                    raise
                with_graphs, graphs_ran, not_run[label] = None, False, type(e).__name__
            if first_with_context is None and torch._C._cuda_hasPrimaryContext(0):
                first_with_context = label
            if graphs_ran and not same(with_graphs, fn("no_graphs")):
                differs.append(label)
# the warmup runs last: with cuda:0 current, leaving its stream block opens a context there whatever the stream's device
with torch.inference_mode():
    warmup_streams = dict(
        rnnt_label_looping=warmup_stream_devices(GreedyBatchedRNNTLabelLoopingComputer, joint),
        tdt_label_looping=warmup_stream_devices(GreedyBatchedTDTLabelLoopingComputer, tdt_joint, durations=durations),
    )
print(
    json.dumps(
        dict(
            first_configuration_with_context_on_cuda0=first_with_context,
            current_device=torch.cuda.current_device(),
            differs_from_eager=differs,
            warmup_streams=warmup_streams,
            not_run=not_run,
        )
    )
)
"""
