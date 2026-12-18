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

import pytest
import torch

from nemo.core.optim.adafactor import Adafactor


@pytest.mark.unit
def test_manual_learning_rate_scales_each_parameter_independently() -> None:
    first = torch.nn.Parameter(torch.tensor([2.0], device='cpu'))
    second = torch.nn.Parameter(torch.tensor([4.0], device='cpu'))
    optimizer = Adafactor([first, second], lr=0.125, relative_step=False, scale_parameter=True, weight_decay=0.5)
    first.grad = torch.ones_like(first)
    second.grad = torch.ones_like(second)

    optimizer.step()

    torch.testing.assert_close(first, first.new_tensor([1.5]))
    torch.testing.assert_close(second, second.new_tensor([2.5]))
    assert optimizer.param_groups[0]['lr'] == 0.125
