# SPDX-FileCopyrightText: Copyright (c) 2027, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

"""Decoders that capture CUDA graphs must follow the model weights when these move or change."""

import gc

import pytest
import torch

from nemo.collections.asr.modules import RNNTDecoder, RNNTJoint
from nemo.collections.asr.parts.submodules.cuda_graph_rnnt_greedy_decoding import RNNTGreedyDecodeCudaGraph
from nemo.collections.asr.parts.submodules.rnnt_beam_decoding import BeamBatchedRNNTInfer
from nemo.collections.asr.parts.submodules.rnnt_greedy_decoding import GreedyBatchedRNNTInfer, GreedyBatchedTDTInfer
from nemo.collections.asr.parts.submodules.tdt_beam_decoding import BeamBatchedTDTInfer
from nemo.collections.asr.parts.utils.rnnt_utils import batched_hyps_to_hypotheses
from nemo.core.utils.cuda_python_utils import skip_cuda_python_test_if_cuda_graphs_conditional_nodes_not_supported

VOCAB_SIZE = 16
HIDDEN = 32
DURATIONS = [0, 1, 2]


def make_modules(num_extra_outputs: int, seed: int = 0, device="cuda") -> torch.nn.ModuleDict:
    torch.manual_seed(seed)
    decoder = RNNTDecoder(prednet={"pred_hidden": HIDDEN, "pred_rnn_layers": 1}, vocab_size=VOCAB_SIZE)
    joint = RNNTJoint(
        {"encoder_hidden": HIDDEN, "pred_hidden": HIDDEN, "joint_hidden": HIDDEN, "activation": "relu"},
        num_classes=VOCAB_SIZE,
        num_extra_outputs=num_extra_outputs,
    )
    modules = torch.nn.ModuleDict({"decoder": decoder, "joint": joint})
    with torch.no_grad():
        for param in modules.parameters():
            param.mul_(4.0)  # make the outputs depend on the weights, not on rounding
    return modules.to(device).eval()


def make_decoding(name: str, modules: torch.nn.ModuleDict):
    args = {"decoder_model": modules["decoder"], "joint_model": modules["joint"], "blank_index": VOCAB_SIZE}
    if name == "greedy_rnnt":
        return GreedyBatchedRNNTInfer(**args, max_symbols_per_step=3)
    if name == "greedy_rnnt_loop_frames":
        return GreedyBatchedRNNTInfer(**args, max_symbols_per_step=3, loop_labels=False)
    if name == "greedy_tdt":
        return GreedyBatchedTDTInfer(**args, durations=DURATIONS, max_symbols_per_step=3)
    beam_args = {"blank_index": VOCAB_SIZE, "beam_size": 2, "max_symbols_per_step": 3, "allow_cuda_graphs": True}
    if name == "beam_rnnt":
        return BeamBatchedRNNTInfer(modules["decoder"], modules["joint"], **beam_args)
    return BeamBatchedTDTInfer(modules["decoder"], modules["joint"], durations=DURATIONS, **beam_args)


def move_weights(modules):
    """Move the weights to CPU and back; zero the old memory, as another allocation could do."""
    old_weights = [param.data for param in modules.parameters()]
    modules.cpu().cuda()
    for weight in old_weights:
        weight.zero_()


def convert_weights(modules):
    modules.half()


def load_weights(modules):
    num_extra_outputs = modules["joint"].num_extra_outputs
    device = next(modules.parameters()).device
    modules.load_state_dict(make_modules(num_extra_outputs, seed=1, device=device).state_dict())


def load_inference_weights(modules):
    """Load into inference tensors, which have no version counter (see ``make_inference_weights``)."""
    with torch.inference_mode():
        load_weights(modules)


def make_inference_weights(modules):
    with torch.inference_mode():
        modules.double().float()
    assert all(param.is_inference() for param in modules.parameters())


def assign_transposed_weight(modules):
    """Replace a weight by a view of its own memory: the address, the dtype and the version stay the same."""
    weight = modules["joint"].pred.weight
    before = (weight.data_ptr(), weight.dtype, weight._version)
    modules.load_state_dict({"joint.pred.weight": weight.detach().T}, strict=False, assign=True)
    weight = modules["joint"].pred.weight
    assert (weight.data_ptr(), weight.dtype, weight._version) == before


def decode(decoding, encoded, encoded_len):
    dtype = next(decoding.joint.parameters()).dtype
    with torch.inference_mode():
        hyps = decoding(encoder_output=encoded.to(dtype), encoded_lengths=encoded_len)[0]
    return [torch.as_tensor(hyp.y_sequence).tolist() for hyp in hyps]


def count_captures(decoding, monkeypatch) -> list:
    """Return a list that grows with each call that captures the graphs of ``decoding``."""
    is_frame_looping = isinstance(getattr(decoding, "_greedy_decode", None), RNNTGreedyDecodeCudaGraph)
    computer = decoding._greedy_decode if is_frame_looping else decoding.decoding_computer
    name = "_reinitialize" if is_frame_looping else "_graph_reinitialize"
    capture, calls = getattr(computer, name), []

    def counted(*args, **kwargs):
        capture(*args, **kwargs)
        graph = computer.graph if is_frame_looping else computer.full_graph
        assert graph is not None, "decoding must use CUDA graphs"
        calls.append(graph)

    monkeypatch.setattr(computer, name, counted)
    return calls


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs require a CUDA device")
@pytest.mark.parametrize(
    "change_weights", [move_weights, convert_weights, load_weights, load_inference_weights, assign_transposed_weight]
)
@pytest.mark.parametrize("name", ["greedy_rnnt", "greedy_rnnt_loop_frames", "greedy_tdt", "beam_rnnt", "beam_tdt"])
def test_decoding_follows_changed_weights(name, change_weights, monkeypatch):
    skip_cuda_python_test_if_cuda_graphs_conditional_nodes_not_supported()
    modules = make_modules(num_extra_outputs=len(DURATIONS) if "tdt" in name else 0)
    if change_weights is load_inference_weights:
        make_inference_weights(modules)
    encoded = torch.randn(4, HIDDEN, 20, device="cuda")
    encoded_len = torch.tensor([20, 15, 10, 5], device="cuda")

    decoding = make_decoding(name, modules)
    captures = count_captures(decoding, monkeypatch)
    decode(decoding, encoded, encoded_len)
    assert len(captures) == 1
    decode(decoding, encoded, encoded_len)
    assert len(captures) == 1, "unchanged weights must not trigger another capture"
    change_weights(modules)

    expected = decode(make_decoding(name, modules), encoded, encoded_len)
    assert any(expected)
    assert decode(decoding, encoded, encoded_len) == expected
    assert len(captures) == 2


@pytest.mark.unit
@pytest.mark.parametrize("change_weights", [load_weights, load_inference_weights, assign_transposed_weight])
@pytest.mark.parametrize("name", ["greedy_rnnt", "greedy_tdt", "beam_rnnt", "beam_tdt"])
def test_decoding_without_graphs_follows_loaded_weights(name, change_weights):
    """The decoder output after the start symbol is kept between calls without CUDA graphs too."""
    modules = make_modules(num_extra_outputs=len(DURATIONS) if "tdt" in name else 0, device="cpu")
    if change_weights is load_inference_weights:
        make_inference_weights(modules)
    torch.manual_seed(1)
    encoded = torch.randn(4, 20, HIDDEN)
    encoded_len = torch.tensor([20, 15, 10, 5])

    def make_computer():
        computer = make_decoding(name, modules).decoding_computer
        computer.force_cuda_graphs_mode("no_graphs")
        return computer

    def run(computer):
        # called directly: on CPU, the decoders use another implementation, which keeps nothing between calls
        impl = computer.modified_alsd_cuda_graphs if "beam" in name else computer.cuda_graphs_impl
        with torch.inference_mode():
            hyps = impl(encoded, encoded_len)[0]
            hyps = hyps.to_hyps_list() if "beam" in name else batched_hyps_to_hypotheses(hyps, batch_size=4)
        return [torch.as_tensor(hyp.y_sequence).tolist() for hyp in hyps]

    computer = make_computer()
    before = run(computer)
    change_weights(modules)

    expected = run(make_computer())
    assert expected != before
    assert run(computer) == expected


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs require a CUDA device")
@pytest.mark.parametrize("name", ["greedy_rnnt", "greedy_rnnt_loop_frames", "greedy_tdt", "beam_rnnt", "beam_tdt"])
def test_garbage_is_not_collected_during_capture(name, monkeypatch):
    """Destroying an unreachable graph while another one is captured aborts the process."""
    skip_cuda_python_test_if_cuda_graphs_conditional_nodes_not_supported()
    decoding = make_decoding(name, make_modules(num_extra_outputs=len(DURATIONS) if "tdt" in name else 0))
    enter, gc_enabled = torch.cuda.graph.__enter__, []

    def checked_enter(self):
        gc_enabled.append(gc.isenabled())
        return enter(self)

    monkeypatch.setattr(torch.cuda.graph, "__enter__", checked_enter)
    decode(decoding, torch.randn(2, HIDDEN, 5, device="cuda"), torch.tensor([5, 3], device="cuda"))
    assert gc_enabled and not any(gc_enabled)
    assert gc.isenabled()
