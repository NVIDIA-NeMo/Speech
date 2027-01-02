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
import copy
from types import SimpleNamespace

import torch
import torch.nn as nn

from nemo.collections.common.parts.optional_cuda_graphs import WithOptionalCudaGraphs, get_weights_fingerprint


class MockClassWithCudaGraphs(WithOptionalCudaGraphs):
    def __init__(self):
        super().__init__()
        self.cuda_graphs_used = True

    def disable_cuda_graphs(self) -> bool:
        cuda_graphs_were_used = self.cuda_graphs_used
        self.cuda_graphs_used = False
        return cuda_graphs_were_used != self.cuda_graphs_used

    def maybe_enable_cuda_graphs(self) -> bool:
        cuda_graphs_were_used = self.cuda_graphs_used
        self.cuda_graphs_used = True
        return cuda_graphs_were_used != self.cuda_graphs_used


class MockModuleWithCudaGraphs(MockClassWithCudaGraphs, nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 20)

    def forward(self, x):
        return self.linear(x)


class MockModuleWithCudaGraphsByPath(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 20)
        self.decoding = SimpleNamespace(decoding=MockClassWithCudaGraphs())

    def forward(self, x):
        return self.linear(x)


class TestWithOptionalCudaGraphs:
    def test_module_toggle_cuda_graphs(self):
        module_with_graphs = MockModuleWithCudaGraphs()
        assert module_with_graphs.cuda_graphs_used
        WithOptionalCudaGraphs.disable_cuda_graphs_recursive(module_with_graphs)
        assert not module_with_graphs.cuda_graphs_used
        WithOptionalCudaGraphs.enable_cuda_graphs_recursive(module_with_graphs)
        assert module_with_graphs.cuda_graphs_used

    def test_module_toggle_cuda_graphs_by_path(self):
        module_with_graphs_by_path = MockModuleWithCudaGraphsByPath()
        assert module_with_graphs_by_path.decoding.decoding.cuda_graphs_used
        WithOptionalCudaGraphs.disable_cuda_graphs_recursive(
            module_with_graphs_by_path, attribute_path="decoding.decoding"
        )
        assert not module_with_graphs_by_path.decoding.decoding.cuda_graphs_used
        WithOptionalCudaGraphs.enable_cuda_graphs_recursive(
            module_with_graphs_by_path, attribute_path="decoding.decoding"
        )
        assert module_with_graphs_by_path.decoding.decoding.cuda_graphs_used


def test_weights_fingerprint_follows_weights():
    module = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2)).eval()
    fingerprints = [get_weights_fingerprint(module)]

    module(torch.ones(1, 2))
    module.to("cpu")
    assert get_weights_fingerprint(module) == fingerprints[0]

    module.load_state_dict(module.state_dict())
    fingerprints.append(get_weights_fingerprint(module))
    module[0].weight.data = module[0].weight.data.clone()
    fingerprints.append(get_weights_fingerprint(module))
    module[0].weight.data = module[0].weight.data.T
    fingerprints.append(get_weights_fingerprint(module))
    with torch.inference_mode():
        module.half()
        fingerprints.append(get_weights_fingerprint(module))
        module.load_state_dict({k: v.clone() for k, v in module.state_dict().items()})  # no version counter
    fingerprints.append(get_weights_fingerprint(module))

    module = copy.deepcopy(nn.Sequential(nn.Linear(2, 2)))
    for _ in range(2):  # the second time, the version counters are the same before and after
        module[0].load_state_dict(module[0].state_dict(), assign=True)
        fingerprints.append(get_weights_fingerprint(module))
    module = copy.deepcopy(module)
    fingerprints.append(get_weights_fingerprint(module))
    module.load_state_dict(module.state_dict())
    fingerprints.append(get_weights_fingerprint(module))
    assert len(set(fingerprints)) == len(fingerprints)
