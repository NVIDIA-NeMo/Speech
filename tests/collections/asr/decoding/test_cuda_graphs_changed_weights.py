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

import pytest
import torch

from nemo.collections.asr.modules import RNNTDecoder, RNNTJoint
from nemo.collections.asr.parts.submodules.rnnt_beam_decoding import BeamBatchedRNNTInfer
from nemo.collections.asr.parts.submodules.rnnt_greedy_decoding import GreedyBatchedRNNTInfer, GreedyBatchedTDTInfer
from nemo.collections.asr.parts.submodules.tdt_beam_decoding import BeamBatchedTDTInfer
from nemo.collections.common.parts.optional_cuda_graphs import get_weights_fingerprint
from nemo.core.utils.cuda_python_utils import skip_cuda_python_test_if_cuda_graphs_conditional_nodes_not_supported

VOCAB_SIZE = 16
HIDDEN = 32
DURATIONS = [0, 1, 2]


def make_modules(num_extra_outputs: int, seed: int = 0) -> torch.nn.ModuleDict:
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
    return modules.cuda().eval()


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
    modules.load_state_dict(make_modules(num_extra_outputs, seed=1).state_dict())


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs require a CUDA device")
@pytest.mark.parametrize("change_weights", [move_weights, convert_weights, load_weights])
@pytest.mark.parametrize("name", ["greedy_rnnt", "greedy_rnnt_loop_frames", "greedy_tdt", "beam_rnnt", "beam_tdt"])
def test_decoding_follows_changed_weights(name, change_weights):
    skip_cuda_python_test_if_cuda_graphs_conditional_nodes_not_supported()
    modules = make_modules(num_extra_outputs=len(DURATIONS) if "tdt" in name else 0)
    encoded = torch.randn(4, HIDDEN, 20, device="cuda")
    encoded_len = torch.tensor([20, 15, 10, 5], device="cuda")

    def decode(decoding):
        dtype = next(modules.parameters()).dtype
        with torch.inference_mode():
            hyps = decoding(encoder_output=encoded.to(dtype), encoded_lengths=encoded_len)[0]
        return [torch.as_tensor(hyp.y_sequence).tolist() for hyp in hyps]

    decoding = make_decoding(name, modules)
    decode(decoding)  # captures the graphs
    fingerprint = get_weights_fingerprint(modules)
    decode(decoding)
    assert get_weights_fingerprint(modules) == fingerprint, "decoding must not trigger another capture"
    change_weights(modules)

    expected = decode(make_decoding(name, modules))
    assert any(expected)
    assert decode(decoding) == expected
