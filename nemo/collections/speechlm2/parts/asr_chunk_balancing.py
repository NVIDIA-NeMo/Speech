# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Manage a packed ASR chunk planner through Lightning's training lifecycle."""

import socket
from contextlib import contextmanager
from datetime import timedelta

import torch
import torch.distributed as dist
from lightning import Callback

from nemo.collections.asr.parts.packed_chunk_balance import PackedChunkBalance
from nemo.collections.speechlm2.parts.cp_helpers import cp_audio_range, get_cp_mesh


class ASRChunkBalancing(Callback):
    """Stage host lengths for a packed audio encoder and clean up its planner."""

    def __init__(self):
        self._encoder = None
        self._planner = None
        self._control_group = None
        self._cp_size = 1
        self._cp_rank = 0

    def setup_perception(self, perception, device_mesh, fsdp_mesh, *, sequence_packed: bool) -> None:
        """Attach to an encoder whose chunks are independent during training.

        The final FSDP mesh axis is the exchange domain. A TP axis is never
        included in this mesh, while CP ranks share the sharded weights when CP
        is active. The host length plan follows the CP audio slice before
        estimating post-stacking layouts.
        """
        from nemo.collections.asr.modules.audio_preprocessing import AudioToMelSpectrogramPreprocessor
        from nemo.collections.asr.modules.parallel_expert_encoder import ParallelExpertEncoder
        from nemo.collections.asr.modules.transformer_encoder import TransformerEncoder
        from nemo.collections.asr.parts.submodules.subsampling import FeatureStacking

        encoder = perception.encoder
        preprocessor = perception.preprocessor
        if (
            not sequence_packed
            or not isinstance(encoder, ParallelExpertEncoder)
            or not isinstance(preprocessor, AudioToMelSpectrogramPreprocessor)
        ):
            raise ValueError("ASR chunk balancing requires a packed ParallelExpertEncoder with a log-mel frontend.")
        stack = getattr(encoder.asr_encoder, "pre_encode", None)
        stack = getattr(stack, "_checkpoint_wrapped_module", stack)
        chunk_frames = encoder._chunk_size_tokens(encoder.chunk_size_seconds)
        if (
            type(encoder.asr_encoder) is not getattr(TransformerEncoder, "__wrapped__", TransformerEncoder)
            or not isinstance(stack, FeatureStacking)
            or chunk_frames is None
            or not encoder.asr_encoder.supports_sequence_packed_output
            or encoder.asr_encoder.sync_max_audio_length
        ):
            raise ValueError(
                "ASR chunk balancing requires a packed TransformerEncoder with post-stacking chunking "
                "and sync_max_audio_length=False."
            )
        if fsdp_mesh is None:
            return
        shard_dim = fsdp_mesh.ndim - 1
        if fsdp_mesh.size(shard_dim) <= 1:
            return

        group = fsdp_mesh.get_group(shard_dim)
        ranks = dist.get_process_group_ranks(group)
        placements = [None] * dist.get_world_size()
        dist.all_gather_object(placements, (socket.gethostname(), ranks))
        for rank, (host, peers) in enumerate(placements):
            if rank not in peers or any(placements[peer] != (host, peers) for peer in peers):
                raise ValueError("ASR chunk balancing requires disjoint FSDP shard groups confined to one host each.")
        control = dist.new_group(
            ranks=ranks, backend="gloo", timeout=timedelta(minutes=5), use_local_synchronization=True
        )

        def frames_from_samples(lengths: torch.Tensor) -> torch.Tensor:
            return stack.compute_num_out_frames(preprocessor.featurizer.get_seq_len(lengths))

        try:
            self._planner = PackedChunkBalance(group, control, frames_from_samples, chunk_frames)
        except BaseException:
            dist.destroy_process_group(control)
            raise
        self._control_group = control
        self._encoder = encoder
        _, self._cp_size, self._cp_rank = get_cp_mesh(device_mesh)

    @contextmanager
    def stage_batches(self, dataloader_iter):
        """Plan before device transfer and drain an unused plan at step exit."""
        if self._planner is None:
            yield dataloader_iter
            return
        with self._encoder.balance_asr_chunks(self._planner):
            try:
                yield map(self._stage_batch, dataloader_iter)
            finally:
                self._planner.clear()

    def _stage_batch(self, item):
        batch = item[0]
        lengths = batch.get("audio_lens") if batch is not None else None
        # The asynchronous planner consumes host lengths even when NCCL delivers the batch on CUDA.
        if lengths is not None:
            lengths = lengths.cpu()
        if self._cp_size > 1 and lengths is not None and lengths.numel():
            rows = cp_audio_range(len(lengths), self._cp_size, self._cp_rank)
            local = lengths[rows.start : rows.stop]
            padding = len(rows) - len(local)
            lengths = torch.cat((local, lengths.min().expand(padding))) if padding else local
        self._planner.start(lengths)
        return item

    def close(self) -> None:
        planner, self._planner = self._planner, None
        group, self._control_group = self._control_group, None
        self._encoder = None
        if planner is not None:
            try:
                planner.close()
            finally:
                if dist.is_initialized():
                    dist.destroy_process_group(group)

    def on_train_end(self, trainer, pl_module):
        self.close()

    def on_fit_end(self, trainer, pl_module):
        self.close()

    def on_exception(self, trainer, pl_module, exception):
        self.close()
