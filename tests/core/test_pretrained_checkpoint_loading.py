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

from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf

from tests.core.test_save_restore import MockModel


@pytest.mark.unit
@pytest.mark.parametrize("multiple", [False, True])
def test_pretrained_lightning_checkpoint_is_weights_only(tmp_path, multiple):
    source = MockModel(OmegaConf.create({}))
    checkpoint = tmp_path / "model.ckpt"
    torch.save({"state_dict": source.state_dict(), "hyper_parameters": OmegaConf.create({"width": 10})}, checkpoint)
    initialization = {"encoder": {"path": str(checkpoint)}} if multiple else str(checkpoint)
    cfg = OmegaConf.create({"init_from_ptl_ckpt": initialization})
    restored = MockModel(OmegaConf.create({}))
    with patch("torch.load", wraps=torch.load) as load:
        restored.maybe_init_from_pretrained_checkpoint(cfg)
    assert load.call_count == 1
    assert load.call_args.kwargs["weights_only"] is True
    for name, expected in source.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], expected)
