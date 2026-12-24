# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from easymagpie_vllm_omni.timestamp_weights import ADAPTER_FILE, export_timestamp_adapter
from easymagpie_vllm_omni.timestamps import TIMESTAMP_ROW_WIDTH, TimestampReadout, WordTimestampLattice, timestamp_text


def test_export_preserves_discovered_head_pairs_and_readout(tmp_path):
    model = TimestampReadout(0.367, head_dim=4, rank=2)
    config = {
        "model_type": "nemotron_h",
        "layers_block_type": ["full_attention", "full_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
    }
    heads = {"text_phoneme": [[0, 3]], "phoneme_audio": [[1, 1]]}
    export_timestamp_adapter(model.state_dict(), heads, tmp_path, config)
    assert (tmp_path / ADAPTER_FILE).is_file()
    assert config["enable_word_timestamps"]
    assert config["timestamp_alignment_heads"] == {"text_phoneme": [[0, 3]], "phoneme_audio": [1, 1]}


def test_streaming_reader_keeps_the_training_word_units():
    class Tokenizer:
        enabled = False

        def base_tokenizer(self, text, **kwargs):
            return {"input_ids": [7, 8, 9], "offset_mapping": [(0, 4), (4, 10), (11, 16)]}

    ids, words, ownership = timestamp_text(Tokenizer(), "well-known stays")
    assert ids == [7, 8, 9]
    assert words == ["well-known", "stays"]
    assert ownership == [0, 0, 1.0, 1, 0, 1.0, 2, 1, 1.0]


def test_lattice_can_complete_repeated_words_and_handle_duplicate_deltas():
    lattice = WordTimestampLattice(["go", "go"], frame_ms=80, stacking=2)
    rows = torch.zeros(3, TIMESTAMP_ROW_WIDTH)
    rows[:, :2] = torch.tensor([[0, 2], [1, 2], [2, 1]])
    rows[0, 3] = 1
    rows[1, 2] = 1
    rows[2, 4] = 1
    lattice.observe(rows[:2])
    lattice.observe(rows)
    assert lattice.reaches_final_word
    assert lattice.snapshot(final=True) == [
        {"word": "go", "start_ms": 0, "end_ms": 80},
        {"word": "go", "start_ms": 160, "end_ms": 200},
    ]
