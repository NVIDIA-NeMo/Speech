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

from pathlib import Path

import torch
from safetensors.torch import save_file

ADAPTER_FILE = Path("timestamps") / "adapter.safetensors"
TIMESTAMP_OUTPUT_KEY = "easymagpie_alignment"


def export_timestamp_adapter(parameters: dict, heads: dict, destination: str | Path, config: dict) -> None:
    """Validate extracted NeMo readout weights and publish the optional sidecar."""
    if not isinstance(heads, dict) or set(heads) != {"text_phoneme", "phoneme_audio"}:
        raise ValueError("The NeMo checkpoint must contain the selected timestamp heads.")
    audio_heads = heads["phoneme_audio"]
    if not isinstance(audio_heads, (list, tuple)) or len(audio_heads) != 1:
        raise ValueError("The vLLM timestamp readout requires one phoneme-audio attention head.")
    heads = {**heads, "phoneme_audio": audio_heads[0]}
    head_dim, _, _ = validate_timestamp_architecture(config, heads)
    rank = parameters.get("query_projection.weight", torch.empty(0)).shape[0]
    blank_width = parameters.get("blank_gate.0.bias", torch.empty(0)).numel()
    shapes = {
        "query_projection.weight": (rank, head_dim),
        "key_projection.weight": (rank, head_dim),
        "blank_gate.0.weight": (blank_width, 2 * head_dim + 4),
        "blank_gate.0.bias": (blank_width,),
        "blank_gate.2.weight": (1, blank_width),
        "blank_gate.2.bias": (1,),
    }
    if min(rank, blank_width) < 1 or {name: tuple(weight.shape) for name, weight in parameters.items()} != shapes:
        raise ValueError("Unexpected EasyMagpie v2 timestamp parameter names or dimensions.")
    if any(not weight.is_floating_point() or not torch.isfinite(weight).all() for weight in parameters.values()):
        raise ValueError("Timestamp parameters must be finite floating point tensors.")
    target = Path(destination) / ADAPTER_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: weight.float().contiguous() for name, weight in parameters.items()}, target)
    config.update(enable_word_timestamps=True, timestamp_blank_prior=0.367, timestamp_alignment_heads=heads)


def validate_timestamp_architecture(config: dict, heads: dict) -> tuple[int, int, int]:
    """Validate zero-based trained query-head indices against the converted GQA backbone."""
    layer_types = config.get("layers_block_type")
    if layer_types is None:
        attention_layers = {
            layer for layer, kind in enumerate(config.get("hybrid_override_pattern") or "") if kind == "*"
        }
    else:
        attention_layers = {layer for layer, kind in enumerate(layer_types) if kind == "full_attention"}
    q_heads = int(config.get("num_attention_heads") or 0)
    kv_heads = int(config.get("num_key_value_heads") or 0)
    head_dim = int(config.get("head_dim") or (int(config.get("hidden_size") or 0) // max(q_heads, 1)))
    if config.get("model_type") != "nemotron_h" or min(head_dim, q_heads, kv_heads) < 1:
        raise ValueError("Timestamp adapters require an EasyMagpie v2 backbone with known attention dimensions.")
    if q_heads % kv_heads:
        raise ValueError("The timestamp adapter requires an integral query-to-key head ratio.")
    if not isinstance(heads, dict) or set(heads) != {"text_phoneme", "phoneme_audio"}:
        raise ValueError("Timestamp adapter metadata needs text_phoneme and phoneme_audio head selections.")
    readers = heads["text_phoneme"]
    if not isinstance(readers, (list, tuple)) or not readers:
        raise ValueError("Select at least one text–phoneme head.")
    for pair in (*readers, heads["phoneme_audio"]):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(type(index) is not int for index in pair):
            raise ValueError("Each timestamp head must be a zero-based [layer, query_head] pair.")
        layer, head = pair
        if layer not in attention_layers or not 0 <= head < q_heads:
            raise ValueError(f"Timestamp head ({layer}, {head}) is outside the converted backbone attention layout.")
    if len(set(map(tuple, readers))) != len(readers):
        raise ValueError("Each text–phoneme head can be selected once.")
    return head_dim, q_heads, kv_heads
