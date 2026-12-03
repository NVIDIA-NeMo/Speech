# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Packaging for the trained EasyMagpie v2 timestamp readout."""

import math
from pathlib import Path

import torch
from safetensors.torch import save_file

ADAPTER_FILE = Path("timestamps") / "adapter.safetensors"
ADAPTER_SHAPES = {
    "query_projection.weight": (16, 128),
    "key_projection.weight": (16, 128),
    "blank_gate.0.weight": (24, 260),
    "blank_gate.0.bias": (24,),
    "blank_gate.2.weight": (1, 24),
    "blank_gate.2.bias": (1,),
}
READER_LAYER = 5
READER_HEADS = (3, 4, 5, 10, 11)
ALIGNMENT_LAYER = 12


def export_timestamp_adapter(source: str | Path, destination: str | Path, config: dict) -> None:
    """Validate a joint adapter checkpoint and add its sidecar and config flag."""
    validate_timestamp_architecture(config)
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if checkpoint.get("mode") != "joint" or checkpoint.get("rank") != 16:
        raise ValueError("Expected the rank-16 joint EasyMagpie v2 timestamp checkpoint.")
    parameters = checkpoint["state_dict"]
    if {name: tuple(weight.shape) for name, weight in parameters.items()} != ADAPTER_SHAPES:
        raise ValueError("Unexpected EasyMagpie v2 timestamp parameter names or dimensions.")
    if any(not weight.is_floating_point() or not torch.isfinite(weight).all() for weight in parameters.values()):
        raise ValueError("Timestamp parameters must be finite floating point tensors.")
    prior = float(checkpoint["blank_prior"])
    if not math.isfinite(prior) or prior <= 0:
        raise ValueError("Expected positive, finite timestamp blank odds.")
    target = Path(destination) / ADAPTER_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: weight.float().contiguous() for name, weight in parameters.items()}, target)
    config.update(enable_word_timestamps=True, timestamp_blank_prior=prior)


def validate_timestamp_architecture(config: dict) -> None:
    """The shipped adapter selects two fixed attention layers and fixed GQA heads."""
    pattern = config.get("hybrid_override_pattern") or ""
    if (
        config.get("acoustic_predictor_type") != "acoustic_codes_predictor"
        or int(config.get("num_attention_heads", 0)) != 12
        or int(config.get("num_key_value_heads", 0)) != 4
        or int(config.get("head_dim") or 0) != 128
        or len(pattern) <= ALIGNMENT_LAYER
        or pattern[READER_LAYER] != "*"
        or pattern[ALIGNMENT_LAYER] != "*"
    ):
        raise ValueError(
            "The timestamp adapter requires the EasyMagpie v2 12Q/4KV backbone with L5 and L12 attention."
        )
