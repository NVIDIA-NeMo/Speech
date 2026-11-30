# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the routing contracts of the uniform-group codec dispatch."""
from types import SimpleNamespace

import torch
from easymagpie_vllm_omni.codec.uniform_groups import CodecUniformGroups


def mixed_metadata():
    """Two single-frame decode rows followed by three two-frame prefill rows."""
    return SimpleNamespace(
        num_reqs=5,
        num_decodes=2,
        num_decode_tokens=2,
        num_prefills=3,
        num_prefill_tokens=6,
        state_indices_tensor_d=torch.tensor([[8], [3]], dtype=torch.int32),
        state_indices_tensor_p=torch.tensor([9, 1, 7], dtype=torch.int32),
        has_initial_states_p=torch.tensor([False, True, False]),
        query_start_loc_p=torch.tensor([0, 2, 4, 6], dtype=torch.int32),
        query_start_loc_d=torch.tensor([0, 1, 2], dtype=torch.int32),
        codec_uniform=False,
        codec_prefill_uniform=False,
        codec_max_query_len=2,
    )


def test_grouping_preserves_shuffled_pages_and_per_request_initial_flags():
    metadata = mixed_metadata()
    old_pages = metadata.state_indices_tensor_p.clone()
    old_initial = metadata.has_initial_states_p.clone()

    grouped = CodecUniformGroups._group_metadata(metadata, [4, 2, 3], 2, torch.device("cpu"))

    assert grouped.state_indices_tensor_p.tolist() == [7, 9, 1]
    assert grouped.has_initial_states_p.tolist() == [False, False, True]
    assert grouped.query_start_loc_p.tolist() == [0, 2, 4, 6]
    assert grouped.num_prefills == 3 and grouped.num_decodes == 0
    assert grouped.codec_uniform and grouped.codec_prefill_uniform and grouped.codec_max_query_len == 2
    # The source metadata is untouched: other layers and the fallback path still read it.
    assert torch.equal(metadata.state_indices_tensor_p, old_pages)
    assert torch.equal(metadata.has_initial_states_p, old_initial)
    assert metadata.num_decodes == 2 and not metadata.codec_uniform


def test_decode_rows_become_one_frame_groups_that_keep_their_history():
    metadata = mixed_metadata()

    grouped = CodecUniformGroups._group_metadata(metadata, [1, 0], 1, torch.device("cpu"))

    assert grouped.state_indices_tensor_p.tolist() == [3, 8]
    assert grouped.has_initial_states_p.tolist() == [True, True]  # decode rows never reset their state page
    assert grouped.query_start_loc_p.tolist() == [0, 1, 2]
    assert grouped.num_prefill_tokens == 2
    assert metadata.state_indices_tensor_d.tolist() == [[8], [3]]


def test_group_compatibility_rejects_wrong_decode_frame_and_request_counts():
    metadata = mixed_metadata()

    assert CodecUniformGroups._compatible(metadata, [1, 1, 2, 2, 2])
    assert CodecUniformGroups._compatible(metadata, [1, 1, 2, 2, 2])
    assert not CodecUniformGroups._compatible(metadata, [2, 1, 2, 2, 1])  # a decode row with two frames
    assert not CodecUniformGroups._compatible(metadata, [1, 1, 2, 4])  # wrong request count
    assert not CodecUniformGroups._compatible(metadata, [1, 1, 2, 2, 3])  # frames do not add up to the prefill tokens
    assert not CodecUniformGroups._compatible(None, [1])
