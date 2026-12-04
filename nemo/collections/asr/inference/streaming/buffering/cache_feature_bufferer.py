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


import math
from queue import Queue

import torch
from omegaconf import DictConfig
from torch import Tensor

from nemo.collections.asr.inference.streaming.buffering.stacked_audio_bufferer import StackedAudioBufferer
from nemo.collections.asr.inference.streaming.framing.request import Frame
from nemo.collections.asr.inference.utils.constants import LOG_MEL_ZERO
from nemo.collections.asr.models import ASRModel


class BatchedCacheFeatureBufferer:
    """
    Batched cache feature bufferer class
    Buffers feature chunks from multiple audio streams and manages their storage.
    Maintains a tensor of shape (num_slots, n_feat, feature_buffer_len), where each slot
    corresponds to a single audio stream. The number of slots equals the number of
    active (or open) audio streams.
    """

    def __init__(
        self,
        num_slots: int,
        sample_rate: int,
        buffer_size_in_secs: float,
        chunk_size_in_secs: float,
        preprocessor_cfg: DictConfig,
        device: torch.device,
        fill_value: float = LOG_MEL_ZERO,
    ):
        """
        Args:
            num_slots (int): number of slots, where each slot contains feature buffer for a single audio stream
            sample_rate (int): sample rate
            buffer_size_in_secs (float): buffer size in seconds
            chunk_size_in_secs (float): chunk size in seconds
            preprocessor_cfg (DictConfig): preprocessor configuration
            device (torch.device): device
            fill_value (float): fill value for the feature buffer
        """
        if buffer_size_in_secs < chunk_size_in_secs:
            raise ValueError(
                f"Buffer size ({buffer_size_in_secs}s) should be no less than chunk size ({chunk_size_in_secs}s)"
            )

        self.num_slots = num_slots
        self.sample_rate = sample_rate
        self.buffer_size_in_secs = buffer_size_in_secs
        self.chunk_size_in_secs = chunk_size_in_secs
        self.preprocessor_cfg = preprocessor_cfg
        self.device = device

        self.is_buffer_size_equal_to_chunk_size = math.isclose(self.buffer_size_in_secs, self.chunk_size_in_secs)
        self.plus_one = 0 if self.is_buffer_size_equal_to_chunk_size else 1

        if hasattr(preprocessor_cfg, 'log') and preprocessor_cfg.log:
            self.ZERO_LEVEL_SPEC_DB_VAL = LOG_MEL_ZERO  # Log-Mel spectrogram value for zero signals
        else:
            self.ZERO_LEVEL_SPEC_DB_VAL = fill_value  # Custom fill value for the feature buffer

        self.n_feat = preprocessor_cfg.features
        self.timestep_duration = preprocessor_cfg.window_stride
        self.n_chunk_look_back = int(self.timestep_duration * self.sample_rate)
        self.chunk_size = int(self.chunk_size_in_secs * self.sample_rate)
        self.extended_chunk_size = self.n_chunk_look_back + self.chunk_size
        # Only the last samples of the audio buffer reach the preprocessor, so only those are kept:
        # the chunk with the look back for the first feature, or the whole buffer when it is as long as the chunk
        audio_buffer_size = int(self.buffer_size_in_secs * self.sample_rate)
        if not self.is_buffer_size_equal_to_chunk_size:
            audio_buffer_size = min(audio_buffer_size, self.extended_chunk_size)
        self.audio_bufferer = StackedAudioBufferer(
            sample_rate=self.sample_rate,
            buffer_size_in_secs=self.buffer_size_in_secs,
            device=self.device,
            num_slots=self.num_slots,
            buffer_size=audio_buffer_size,
        )

        self.feature_buffer_len = int(buffer_size_in_secs / self.timestep_duration)
        self.feature_chunk_len = int(chunk_size_in_secs / self.timestep_duration)
        self.feature_buffer = torch.full(
            [self.num_slots, self.n_feat, self.feature_buffer_len],
            self.ZERO_LEVEL_SPEC_DB_VAL,
            dtype=torch.float32,
            device=self.device,
        )

        self.preprocessor = ASRModel.from_config_dict(preprocessor_cfg)
        self.preprocessor.to(self.device)
        self.preprocessor.eval()  # disable ditcher in inference

        self.streamidx2slotidx, self.slotidx2streamidx = {}, {}
        self.available_slots = Queue(self.num_slots)
        for i in range(self.num_slots):
            self.available_slots.put(i)

    def free_slots(self, slot_ids: list[int]) -> None:
        """
        Free the slots for the given slot_ids
        Args:
            slot_ids (list[int]): list of slot ids
        """
        for slot_id in slot_ids:
            if slot_id not in self.slotidx2streamidx:
                continue
            self.available_slots.put(slot_id)
            stream_id = self.slotidx2streamidx[slot_id]
            del self.slotidx2streamidx[slot_id], self.streamidx2slotidx[stream_id]

    def free_stream(self, stream_id: int) -> None:
        """
        Free the slot held by stream_id if any.

        Idempotent: a no-op when the stream has no mapped slot (for example after an
        is_last free in update()). Safe to call from delete_state().
        Args:
            stream_id (int): stream id whose slot should be returned to the free pool
        """
        slot_idx = self.streamidx2slotidx.get(stream_id)
        if slot_idx is not None:
            self.free_slots([slot_idx])

    def rm_stream(self, stream_id: int) -> None:
        """
        Free the slot of the given stream
        Args:
            stream_id (int): stream id
        """
        self.free_stream(stream_id)

    def reset(self) -> None:
        """
        Clear all stream-to-slot mappings and restore every slot to the free pool.

        Also refills the feature buffer and zeroes the audio buffer of every slot in place,
        under inference mode so buffers filled inside inference mode can be reset from outside it.
        Used by cache-aware pipeline session open/close/reset.
        """
        self.streamidx2slotidx.clear()
        self.slotidx2streamidx.clear()
        self.available_slots = Queue(self.num_slots)
        for i in range(self.num_slots):
            self.available_slots.put(i)
        with torch.inference_mode():
            self.feature_buffer.fill_(self.ZERO_LEVEL_SPEC_DB_VAL)
            self.audio_bufferer.reset_slots(list(range(self.num_slots)))

    def reset_slots(self, slot_ids: list[int]) -> None:
        """
        Reset the slots for the given slot_ids
        Args:
            slot_ids (list[int]): list of slot ids
        """
        slot_ids_tensor = torch.tensor(slot_ids, device=self.device, dtype=torch.long)
        self.feature_buffer.index_fill_(0, slot_ids_tensor, self.ZERO_LEVEL_SPEC_DB_VAL)
        # the audio history goes with the features
        self.audio_bufferer.reset_slots(slot_ids)

    def preprocess(
        self, audio_buffers: Tensor, right_paddings: Tensor, expected_feat_len: int
    ) -> tuple[Tensor, Tensor]:
        """
        Preprocess the audio buffers with the given right paddings and expected feature length
        Args:
            audio_buffers (Tensor): audio buffers, shape (B, T)
            right_paddings (Tensor): right paddings: right paddings are not zero for last frames
            expected_feat_len (int): expected feature length
        Returns:
            tuple[Tensor, Tensor]: features and right paddings
        """
        signals = audio_buffers.to(self.device)  # B x T
        signals_len = torch.tensor([signals.shape[1]] * signals.shape[0], device=self.device, dtype=torch.long)  # B
        signals_len = signals_len - right_paddings.long()
        features, feature_lens = self.preprocessor(input_signal=signals, length=signals_len)
        if features.shape[2] > expected_feat_len:
            features = features[:, :, :expected_feat_len]  # B x F x T
            feature_lens = feature_lens.clamp(max=expected_feat_len)
        right_padding = (features.shape[2] - feature_lens).clamp(min=0).to(torch.long)
        return features, right_padding

    def _update_feature_buffer(self, slot_ids: Tensor, feat_chunk: Tensor) -> Tensor:
        """
        Shift the buffers of `slot_ids` left by the chunk length and append the new feature chunk.

        The whole batch is shifted with one gather, one concatenation and one scatter instead of three
        copies per slot; every slot of a batch holds one distinct stream and every chunk has the same
        length, so this moves exactly the same data as the per-slot loop did.
        Args:
            slot_ids (Tensor): slot indices of the batch, shape (B,).
            feat_chunk (Tensor): feature chunk of shape (B, F, T).
        Returns:
            (Tensor) the updated feature buffers of the batch, shape (B, F, feature_buffer_len).
        """
        chunk_len = feat_chunk.shape[-1]
        if chunk_len > self.feature_buffer_len:
            raise ValueError(f"feat_chunk ({chunk_len}) longer than buffer ({self.feature_buffer_len})")

        buffers = self.feature_buffer.index_select(0, slot_ids)
        buffers = torch.cat([buffers[:, :, chunk_len:], feat_chunk], dim=2)
        self.feature_buffer.index_copy_(0, slot_ids, buffers)
        return buffers

    def update(self, frames: list[Frame]) -> tuple[Tensor, Tensor]:
        """
        Update the feature bufferers with the new frames.

        The buffers and the right paddings stay batched: unbinding them here only to have the caller
        stack them again costs a copy per stream, and reading the paddings back to Python costs a
        device synchronization on every step.
        Args:
            frames (list[Frame]): list of frames with length equal to batch size
        Returns:
            tuple[Tensor, Tensor]: feature buffers of shape (B, F, T) and right paddings of shape (B,)
        """
        # if there are no frames, return empty batches
        if len(frames) == 0:
            return torch.empty(0, device=self.device), torch.empty(0, dtype=torch.long, device=self.device)

        # if the stream_id is new, we need to assign a slot to it
        slot_ids, slots_to_reset, slots_to_free = [], [], []
        for frame in frames:
            stream_id = frame.stream_id
            slot_idx = self.streamidx2slotidx.get(stream_id, None)
            if stream_id not in self.streamidx2slotidx:
                if self.available_slots.empty():
                    raise RuntimeError("No free slots available")
                slot_idx = self.available_slots.get()
                self.streamidx2slotidx[stream_id] = slot_idx
                self.slotidx2streamidx[slot_idx] = stream_id
                slots_to_reset.append(slot_idx)

            slot_ids.append(slot_idx)
            if frame.is_last:
                slots_to_free.append(slot_idx)

        # reset the slots for the new stream_ids
        if len(slots_to_reset) > 0:
            self.reset_slots(slots_to_reset)

        # one transfer for the whole batch instead of a scalar copy per stream
        right_paddings = torch.tensor(
            [frame.size - frame.valid_size for frame in frames], dtype=torch.long, device=self.device
        )
        audio_buffers, _ = self.audio_bufferer.update_slots(slot_ids, frames)

        features, right_paddings = self.preprocess(
            audio_buffers=audio_buffers,
            right_paddings=right_paddings,
            expected_feat_len=self.feature_chunk_len + self.plus_one,
        )
        slot_ids_tensor = torch.tensor(slot_ids, device=self.device, dtype=torch.long)
        buffers = self._update_feature_buffer(
            slot_ids=slot_ids_tensor, feat_chunk=features[:, :, -self.feature_chunk_len :]
        )
        if len(slots_to_free) > 0:
            self.free_slots(slots_to_free)

        return buffers, right_paddings
