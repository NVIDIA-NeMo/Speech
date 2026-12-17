# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reuse pointer descriptors for fixed observer-owned query/key buffers."""


def channel_pointers(index, graph, queries, keys):
    reusable = isinstance(queries, tuple) and isinstance(keys, tuple)
    old = getattr(index, 'readout_channel_layout', None)
    if reusable and old is not None and old[0] is graph and old[1] is queries and old[2] is keys:
        return old[3]
    values = tuple((q.data_ptr(), q.stride(0) * q.element_size(), k.data_ptr()) for q, k in zip(queries, keys))
    if reusable:
        # Strong ownership lasts only as long as this request's phoneme index;
        # a free/reused graph cannot retain another request's key allocation.
        index.readout_channel_layout = (graph, queries, keys, values)
    return values
