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

"""Activation checkpointing and speaker targets in the perception modules."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper

from nemo.collections.speechlm2.modules.perception import (
    AudioPerceptionModule,
    AudioTranscriptionPerceptionModule,
    _set_encoder_activation_checkpointing,
)


class _FakeConvSubsampling(nn.Module):
    """Stand-in for ``ConvSubsampling``/``StackingSubsampling``: non-Linear, so
    the helper should wrap it."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size=1)

    def forward(self, x, lengths):  # pragma: no cover — forward not exercised
        return x, lengths


class _FakeConformerLayer(nn.Module):
    def __init__(self, dim: int = 4):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x):  # pragma: no cover — forward not exercised
        return self.linear(x)


class _FakeConformerEncoder(nn.Module):
    """Mimics just the shape the helper inspects: ``.pre_encode`` and
    ``.layers``. Good enough to test wrapping without pulling the real
    ``ConformerEncoder``, which needs heavy deps."""

    def __init__(self, num_layers: int = 3, pre_encode: nn.Module | None = None):
        super().__init__()
        if pre_encode is None:
            pre_encode = _FakeConvSubsampling()
        self.pre_encode = pre_encode
        self.layers = nn.ModuleList([_FakeConformerLayer() for _ in range(num_layers)])


class _FakePreprocessor(nn.Module):
    def forward(self, input_signal, length):
        return input_signal, length


class _FakeUnsupportedEncoder(nn.Module):
    def forward(self, audio_signal, length):
        return audio_signal, length


class _FakeIdentityAdapter(nn.Module):
    def forward(self, audio_signal, length):
        return audio_signal, length


# ---------------------------------------------------------------------------
# _set_encoder_activation_checkpointing
# ---------------------------------------------------------------------------


class TestSetEncoderActivationCheckpointing:
    def test_noop_when_disabled(self):
        encoder = _FakeConformerEncoder(num_layers=3)
        original_pre_encode = encoder.pre_encode
        original_layers = [encoder.layers[i] for i in range(len(encoder.layers))]

        _set_encoder_activation_checkpointing(encoder, enabled=False)

        # Nothing should be wrapped.
        assert encoder.pre_encode is original_pre_encode
        assert not isinstance(encoder.pre_encode, CheckpointWrapper)
        for i, layer in enumerate(original_layers):
            assert encoder.layers[i] is layer
            assert not isinstance(encoder.layers[i], CheckpointWrapper)

    def test_wraps_pre_encode_and_all_layers_when_enabled(self):
        encoder = _FakeConformerEncoder(num_layers=4)

        _set_encoder_activation_checkpointing(encoder, enabled=True)

        assert isinstance(encoder.pre_encode, CheckpointWrapper)
        assert len(encoder.layers) == 4
        for layer in encoder.layers:
            assert isinstance(layer, CheckpointWrapper)

    def test_skips_linear_pre_encode(self):
        """``ConformerEncoder.forward`` dispatches on ``isinstance(pre_encode,
        nn.Linear)`` — wrapping would hide the type and route the call to the
        wrong branch. The helper must leave Linear pre_encode untouched even
        when ``enabled=True``."""
        encoder = _FakeConformerEncoder(num_layers=2, pre_encode=nn.Linear(8, 8))

        _set_encoder_activation_checkpointing(encoder, enabled=True)

        # Linear pre_encode unchanged …
        assert isinstance(encoder.pre_encode, nn.Linear)
        assert not isinstance(encoder.pre_encode, CheckpointWrapper)
        # … but layers are still wrapped.
        for layer in encoder.layers:
            assert isinstance(layer, CheckpointWrapper)

    def test_noop_when_encoder_has_no_pre_encode(self):
        """Graceful degradation: a non-Conformer encoder with ``.layers`` but
        no ``.pre_encode`` should still have its layers wrapped."""

        class EncoderNoPreEncode(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([_FakeConformerLayer() for _ in range(2)])

        encoder = EncoderNoPreEncode()
        _set_encoder_activation_checkpointing(encoder, enabled=True)
        for layer in encoder.layers:
            assert isinstance(layer, CheckpointWrapper)

    def test_noop_when_encoder_has_no_layers(self):
        """Graceful degradation: an encoder with ``.pre_encode`` but no
        ``.layers`` should still have its pre_encode wrapped."""

        class EncoderNoLayers(nn.Module):
            def __init__(self):
                super().__init__()
                self.pre_encode = _FakeConvSubsampling()

        encoder = EncoderNoLayers()
        _set_encoder_activation_checkpointing(encoder, enabled=True)
        assert isinstance(encoder.pre_encode, CheckpointWrapper)

    def test_noop_when_encoder_has_neither(self):
        """Foreign architecture with no recognisable structure: helper is a
        no-op and does not raise."""

        class UnrelatedEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.something = nn.Linear(4, 4)

        encoder = UnrelatedEncoder()
        _set_encoder_activation_checkpointing(encoder, enabled=True)  # must not raise
        assert not isinstance(encoder.something, CheckpointWrapper)


# ---------------------------------------------------------------------------
# set_activation_checkpointing method bindings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module", [AudioPerceptionModule, AudioTranscriptionPerceptionModule])
def test_perception_activation_checkpointing(module):
    perception = SimpleNamespace(encoder=_FakeConformerEncoder(num_layers=2))
    encoder = perception.encoder
    pre_encode = encoder.pre_encode
    layers = list(encoder.layers)

    module.set_activation_checkpointing(perception, enabled=False)
    assert encoder.pre_encode is pre_encode
    assert list(encoder.layers) == layers

    module.set_activation_checkpointing(perception, enabled=True)
    assert isinstance(encoder.pre_encode, CheckpointWrapper)
    assert len(encoder.layers) == len(layers)
    assert all(isinstance(layer, CheckpointWrapper) for layer in encoder.layers)


class TestAudioPerceptionSpeakerTargets:
    def test_raises_when_spk_targets_are_passed_to_unsupported_encoder(self):
        module = AudioPerceptionModule.__new__(AudioPerceptionModule)
        nn.Module.__init__(module)
        module.preprocessor = _FakePreprocessor()
        module.encoder = _FakeUnsupportedEncoder()
        module.modality_adapter = _FakeIdentityAdapter()
        module.proj = nn.Identity()
        module.spec_augmentation = None

        with pytest.raises(ValueError, match="spk_targets.*does not support"):
            module(
                input_signal=torch.zeros(1, 2, 4),
                input_signal_length=torch.tensor([4]),
                spk_targets=torch.zeros(1, 4, 2),
            )
