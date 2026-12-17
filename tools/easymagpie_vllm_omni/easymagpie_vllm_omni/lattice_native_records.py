# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native CPU record publication; original lattice scores and schema are retained."""
import numpy as np
from easymagpie_vllm_omni.native_lattice import load_native_lattice


def pool_words(adapter, decoder, probabilities, indices, total, owners):
    mass = np.zeros(adapter.lattice.count, dtype=np.float64)
    if probabilities.flags.c_contiguous:
        load_native_lattice().pool_words(
            probabilities,
            total,
            indices,
            decoder.registrations,
            owners,
            decoder._unknown_offsets,
            mass,
            len(decoder.offsets),
        )
        return mass
    for probability, index in zip(probabilities / total, indices):
        token = int(decoder.registrations[int(index)]['input_token_index'])
        if token >= len(decoder.offsets) or token in decoder._unknown_offsets:
            raise ValueError('Original-score lattice requires lossless offsets for every consumed text token')
        found = owners[token]
        for owner in found:
            mass[owner] += probability / len(found)
    return mass


def publish_tokens(adapter, decoder, spans, owners, now):
    return load_native_lattice().publish_tokens(adapter, decoder, spans, owners, now)


def characters(decoder, changed_inputs=None):
    indices = (
        range(len(decoder.text))
        if changed_inputs is None
        else sorted({index for token in changed_inputs for index in decoder._token_characters.get(token, [])})
    )
    return load_native_lattice().character_records(decoder, list(indices))
