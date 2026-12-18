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
from contextlib import contextmanager
from typing import Callable

import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from nemo.collections.asr.parts.packed_sequence import split_packed_data


def encode_audio_with_optional_chunking(
    perception: Callable,
    input_signal: Tensor,
    input_signal_length: Tensor,
    *,
    input_signal_cu_seqlens: Tensor | None = None,
    chunk_size_seconds: float | None,
    sampling_rate: int,
    spk_targets: Tensor | None = None,
    spk_target_lengths: Tensor | None = None,
    spk_target_cu_seqlens: Tensor | None = None,
    chunk_batch_size: int | None = None,
    sync_group=None,
    return_dummy_loss: bool = False,
    sequence_packed: bool = False,
) -> list[Tensor] | tuple[list[Tensor], Tensor | None]:
    """Encode audio rows, splitting long rows into time chunks before the perception forward.

    If ``chunk_size_seconds`` is ``None`` or every audio in the batch is shorter than the
    requested chunk size, ``perception`` is called once on the full batch and the
    per-row embeddings are returned unpadded. Otherwise the long rows are split into
    contiguous time chunks, all chunks for the batch are encoded in a single forward
    pass, and the per-row embeddings are concatenated back together in time order.

    Args:
        perception: Callable returning ``(audio_embs, audio_emb_lens)`` for a batched
            input, accepting ``input_signal=Tensor`` and ``input_signal_length=Tensor``.
        input_signal: Padded audio batch with shape ``(B, T)``, or contiguous
            waveform samples ``(sum(input_signal_length),)`` when
            ``input_signal_cu_seqlens`` is provided.
        input_signal_length: Per-row valid sample counts with shape ``(B,)`` (int64).
        input_signal_cu_seqlens: Optional cumulative sample offsets for packed
            one-dimensional ``input_signal``.
        chunk_size_seconds: Target chunk length in seconds; ``None`` disables chunking.
        sampling_rate: Audio sampling rate, used to convert ``chunk_size_seconds`` to samples.
        spk_targets: Optional speaker-activity targets with shape ``(B, T_spk, N)``.
            When present, targets are forwarded to ``perception`` and split to match
            audio chunks.
        spk_target_lengths: Optional valid speaker-target frame counts with shape
            ``(B,)``. Required for exact slicing of padded, mixed-length target batches.
        spk_target_cu_seqlens: Optional cumulative row offsets ``(B + 1,)``.
            When provided, ``spk_targets`` must be flat ``(sum(T_spk), N)``;
            it is materialized only at the perception boundary that still
            requires a dense speaker-target batch.
        chunk_batch_size: Optional maximum number of time chunks to send through
            ``perception`` in one forward. When unset, all chunks are encoded in
            the historical single forward.
        sync_group: Optional process group whose ranks must execute the same
            number of ``perception`` forwards. Used with ``chunk_batch_size`` for
            FSDP-sharded perception modules.
        return_dummy_loss: When ``True``, also return a zero-valued tensor that
            keeps dummy perception forwards attached to autograd.
        sequence_packed: Call ``perception.forward_sequence_packed`` and preserve
            compact token-major activations through the encoder. Defaults to ``False``
            for checkpoint and behavior compatibility.

    Returns:
        List of length ``B`` of fp32 embedding tensors with shape ``(T_emb_i, D)`` and
        row-specific lengths (no batch padding). For chunked rows the per-chunk
        embeddings are concatenated along the time axis to recover a single tensor per
        original audio row.
    """
    _validate_chunk_config(chunk_size_seconds, chunk_batch_size)
    spk_targets, spk_target_lengths = materialize_packed_spk_targets(
        spk_targets,
        spk_target_lengths,
        spk_target_cu_seqlens,
    )
    packed_audio_rows = None
    if input_signal_cu_seqlens is not None:
        if input_signal.ndim != 1:
            raise ValueError(f"Packed input_signal must be 1D, got shape {tuple(input_signal.shape)}.")
        packed_audio_rows = list(split_packed_data(input_signal, input_signal_length, input_signal_cu_seqlens))
    if packed_audio_rows is not None and not sequence_packed:
        input_signal = pad_sequence(packed_audio_rows, batch_first=True)
        input_signal_cu_seqlens = None
        packed_audio_rows = None
        if spk_targets is not None and spk_target_lengths is not None:
            # A CP rank gets targets padded to the whole batch; cut them to these rows, like the audio.
            spk_targets = spk_targets[:, : int(spk_target_lengths.max().item())]

    if input_signal_length.numel() == 0:
        dummy_loss = _run_dummy_chunk_forwards(
            perception,
            input_signal,
            input_signal_length,
            chunk_size_seconds=chunk_size_seconds,
            sampling_rate=sampling_rate,
            chunk_batch_size=chunk_batch_size,
            sync_group=sync_group,
            sequence_packed=sequence_packed,
        )
        return _maybe_return_dummy_loss([], dummy_loss, return_dummy_loss)

    chunk_size_samples = _get_chunk_size_samples(chunk_size_seconds, sampling_rate)
    perception_kwargs = {"input_signal": input_signal, "input_signal_length": input_signal_length}
    if input_signal_cu_seqlens is not None:
        perception_kwargs["input_signal_cu_seqlens"] = input_signal_cu_seqlens
    if spk_targets is not None:
        perception_kwargs["spk_targets"] = spk_targets
    if chunk_size_samples is None or input_signal_length.numel() == 0:
        ans = _encode_perception_unpadded(perception, perception_kwargs, sequence_packed=sequence_packed)
        return _maybe_return_dummy_loss(ans, None, return_dummy_loss)

    min_chunk_size_samples = _get_min_chunk_size_samples(perception)
    chunk_size_samples = max(chunk_size_samples, min_chunk_size_samples)
    spk_target_stride = (
        _get_spk_target_stride(perception) if spk_targets is not None and spk_target_lengths is not None else None
    )
    if spk_target_stride is not None and chunk_size_samples % spk_target_stride != 0:
        raise ValueError(
            f"encoder_chunk_size_seconds={chunk_size_seconds} produces a chunk size of "
            f"{chunk_size_samples} samples at sampling_rate={sampling_rate}, but speaker-target "
            f"chunking requires an exact multiple of the {spk_target_stride}-sample target stride."
        )
    input_signal_lengths = input_signal_length.tolist()
    if max(input_signal_lengths) <= chunk_size_samples and chunk_batch_size is None:
        ans = _encode_perception_unpadded(perception, perception_kwargs, sequence_packed=sequence_packed)
        return _maybe_return_dummy_loss(ans, None, return_dummy_loss)

    chunks, chunk_lens, chunks_per_audio, chunk_spans = _split_audio_into_chunks(
        input_signal=packed_audio_rows if packed_audio_rows is not None else input_signal,
        input_signal_lengths=input_signal_lengths,
        chunk_size_samples=chunk_size_samples,
        min_chunk_size_samples=min_chunk_size_samples,
    )
    if input_signal_cu_seqlens is None:
        chunked_signal = pad_sequence(chunks, batch_first=True)
        chunked_cu_seqlens = None
    else:
        chunked_signal, chunked_cu_seqlens = _pack_audio_rows(chunks)
    chunked_lens = torch.as_tensor(chunk_lens, device=input_signal_length.device, dtype=input_signal_length.dtype)
    # Absolute start time (seconds) of each chunk within its source audio.
    # RoTE (when enabled) uses this so a chunked long audio keeps a continuous time index across chunk boundaries.
    chunk_start_samples = [begin for _, begin, _ in chunk_spans]
    time_offset = torch.as_tensor(chunk_start_samples, device=input_signal_length.device, dtype=torch.float32)
    time_offset = time_offset / float(sampling_rate)
    chunked_spk_targets = _split_spk_targets_into_chunks(
        spk_targets,
        input_signal_lengths,
        chunk_spans,
        spk_target_lengths=spk_target_lengths,
        spk_target_stride=spk_target_stride,
    )
    chunked_perception_kwargs = {
        "input_signal": chunked_signal,
        "input_signal_length": chunked_lens,
        "time_offset": time_offset,
    }
    if chunked_cu_seqlens is not None:
        chunked_perception_kwargs["input_signal_cu_seqlens"] = chunked_cu_seqlens
    if chunked_spk_targets is not None:
        chunked_perception_kwargs["spk_targets"] = chunked_spk_targets
    if chunk_batch_size is None:
        chunked_embs = _encode_perception_unpadded(
            perception, chunked_perception_kwargs, sequence_packed=sequence_packed
        )
        ans = _recombine_chunked_audio_embedding_list(chunked_embs, chunks_per_audio)
        return _maybe_return_dummy_loss(ans, None, return_dummy_loss)

    chunked_embs, dummy_loss = _encode_chunk_microbatches(
        perception,
        chunked_perception_kwargs,
        chunk_batch_size=chunk_batch_size,
        sync_group=sync_group,
        sequence_packed=sequence_packed,
    )
    ans = _recombine_chunked_audio_embedding_list(chunked_embs, chunks_per_audio)
    return _maybe_return_dummy_loss(ans, dummy_loss, return_dummy_loss)


def materialize_packed_spk_targets(
    spk_targets: Tensor | None,
    spk_target_lengths: Tensor | None,
    spk_target_cu_seqlens: Tensor | None,
) -> tuple[Tensor | None, Tensor | None]:
    """Normalize padded or flat speaker targets to the perception API's dense form."""
    if spk_target_cu_seqlens is None:
        if spk_targets is not None and spk_targets.ndim != 3:
            raise ValueError(
                "Padded spk_targets must have shape [B, T, N]; flat [T_total, N] targets require "
                f"spk_target_cu_seqlens, got shape {tuple(spk_targets.shape)}."
            )
        return spk_targets, spk_target_lengths
    if spk_targets is None:
        raise ValueError("spk_target_cu_seqlens was provided without spk_targets")
    if spk_targets.ndim != 2:
        raise ValueError("Packed spk_targets must have shape [T_total, N], " f"got {tuple(spk_targets.shape)}.")
    if spk_target_cu_seqlens.ndim != 1 or spk_target_cu_seqlens.numel() < 2:
        raise ValueError(
            "spk_target_cu_seqlens must have shape [B + 1], " f"got {tuple(spk_target_cu_seqlens.shape)}."
        )
    offsets = spk_target_cu_seqlens.to(dtype=torch.long)
    if int(offsets[0].item()) != 0 or int(offsets[-1].item()) != spk_targets.shape[0]:
        raise ValueError(
            "spk_target_cu_seqlens must start at 0 and end at the flat target length, "
            f"got endpoints ({int(offsets[0].item())}, {int(offsets[-1].item())}) "
            f"for {spk_targets.shape[0]} frames."
        )
    packed_lengths = offsets.diff()
    if bool((packed_lengths < 0).any()):
        raise ValueError(f"Packed speaker-target lengths must be non-negative, got {packed_lengths.tolist()}.")
    if spk_target_lengths is not None:
        expected_lengths = spk_target_lengths.to(device=packed_lengths.device, dtype=packed_lengths.dtype)
        if not torch.equal(expected_lengths, packed_lengths):
            raise ValueError(
                "spk_target_length and spk_target_cu_seqlens disagree: "
                f"{expected_lengths.tolist()} vs {packed_lengths.tolist()}."
            )
    else:
        spk_target_lengths = packed_lengths
    rows = list(torch.split(spk_targets, packed_lengths.tolist(), dim=0))
    missing_rttm_rows = torch.stack([(row == -1.0).all() for row in rows])
    padded_targets = pad_sequence(rows, batch_first=True)
    # Explicit RTTM rows need zero padding to represent silence, while an all--1
    # row is a sentinel requesting the embedded diarizer. Preserve that sentinel
    # across dense materialization so mixed target lengths cannot change routing.
    padded_targets = torch.where(
        missing_rttm_rows[:, None, None],
        torch.full_like(padded_targets, -1.0),
        padded_targets,
    )
    return padded_targets, spk_target_lengths


def _maybe_return_dummy_loss(
    audio_embs: list[Tensor],
    dummy_loss: Tensor | None,
    return_dummy_loss: bool,
) -> list[Tensor] | tuple[list[Tensor], Tensor | None]:
    return (audio_embs, dummy_loss) if return_dummy_loss else audio_embs


def _validate_chunk_config(chunk_size_seconds: float | None, chunk_batch_size: int | None) -> None:
    if chunk_batch_size is None:
        return
    if chunk_size_seconds is None:
        raise ValueError("encoder_chunk_batch_size requires encoder_chunk_size_seconds to be set.")
    if int(chunk_batch_size) != chunk_batch_size or int(chunk_batch_size) <= 0:
        raise ValueError(f"encoder_chunk_batch_size must be a positive integer when set, got {chunk_batch_size}.")


@contextmanager
def _preserve_module_buffers(module: Callable):
    if not isinstance(module, torch.nn.Module):
        yield
        return

    buffers = [(buffer, buffer.detach().clone(), buffer._version) for buffer in module.buffers()]
    try:
        yield
    finally:
        with torch.no_grad():
            for buffer, value, version in buffers:
                # A blind copy bumps the autograd version even for immutable
                # buffers. PEE's [n_spk, d_model] diarization kernel is saved by
                # matmul in every real microbatch, so copying it after a synced
                # dummy forward makes the eventual backward fail with an
                # in-place-modification error. Restore only buffers the dummy
                # forward actually mutated.
                if buffer._version != version:
                    buffer.copy_(value)


def _encode_chunk_microbatches(
    perception: Callable,
    chunked_perception_kwargs: dict[str, Tensor],
    *,
    chunk_batch_size: int,
    sync_group=None,
    sequence_packed: bool = False,
) -> tuple[list[Tensor], Tensor | None]:
    """Encode chunks in smaller forwards while keeping FSDP ranks synchronized."""
    input_signal = chunked_perception_kwargs["input_signal"]
    num_chunks = int(chunked_perception_kwargs["input_signal_length"].numel())
    local_microbatches = (num_chunks + chunk_batch_size - 1) // chunk_batch_size
    total_microbatches = _sync_max_count(local_microbatches, input_signal.device, sync_group)

    chunked_embs: list[Tensor] = []
    dummy_loss = None
    for microbatch_idx in range(total_microbatches):
        start = microbatch_idx * chunk_batch_size
        end = min(start + chunk_batch_size, num_chunks)
        if start < end:
            mb_kwargs = _slice_perception_kwargs(chunked_perception_kwargs, start, end)
            chunked_embs.extend(_encode_perception_unpadded(perception, mb_kwargs, sequence_packed=sequence_packed))
            continue

        dummy_kwargs = _slice_perception_kwargs(chunked_perception_kwargs, 0, 1)
        with _preserve_module_buffers(perception):
            mb_embs = _encode_perception_unpadded(perception, dummy_kwargs, sequence_packed=sequence_packed)
        zero = sum(emb.float().sum() for emb in mb_embs) * 0.0
        dummy_loss = zero if dummy_loss is None else dummy_loss + zero

    return chunked_embs, dummy_loss


def _slice_perception_kwargs(perception_kwargs: dict[str, Tensor], start: int, end: int) -> dict[str, Tensor]:
    cu_seqlens = perception_kwargs.get("input_signal_cu_seqlens")
    if cu_seqlens is None:
        return {name: value[start:end] for name, value in perception_kwargs.items()}

    sample_start = int(cu_seqlens[start].item())
    sample_end = int(cu_seqlens[end].item())
    sliced = {}
    for name, value in perception_kwargs.items():
        if name == "input_signal":
            sliced[name] = value[sample_start:sample_end]
        elif name == "input_signal_cu_seqlens":
            sliced[name] = value[start : end + 1] - sample_start
        else:
            sliced[name] = value[start:end]
    return sliced


def _sync_max_count(local_count: int, device: torch.device, sync_group=None) -> int:
    if sync_group is None or not (dist.is_available() and dist.is_initialized()):
        return local_count
    count = torch.tensor(local_count, dtype=torch.int32, device=device)
    dist.all_reduce(count, op=dist.ReduceOp.MAX, group=sync_group)
    return int(count.item())


def _run_dummy_chunk_forwards(
    perception: Callable,
    input_signal: Tensor,
    input_signal_length: Tensor,
    *,
    chunk_size_seconds: float | None,
    sampling_rate: int,
    chunk_batch_size: int | None,
    sync_group=None,
    sequence_packed: bool = False,
) -> Tensor | None:
    """Run synced zero-valued perception forwards for audio-free ranks."""
    if chunk_batch_size is None or sync_group is None or not (dist.is_available() and dist.is_initialized()):
        return None

    total_microbatches = _sync_max_count(0, input_signal.device, sync_group)
    if total_microbatches == 0:
        return None

    chunk_size_samples = _get_chunk_size_samples(chunk_size_seconds, sampling_rate)
    if chunk_size_samples is None:
        dummy_len = max(_get_min_chunk_size_samples(perception), int(sampling_rate))
    else:
        dummy_len = max(chunk_size_samples, _get_min_chunk_size_samples(perception))
    dummy_audio = torch.zeros(1, dummy_len, dtype=input_signal.dtype, device=input_signal.device)
    dummy_lens = torch.full((1,), dummy_len, dtype=input_signal_length.dtype, device=input_signal_length.device)
    dummy_loss = None
    for _ in range(total_microbatches):
        with _preserve_module_buffers(perception):
            dummy_embs = _encode_perception_unpadded(
                perception,
                {"input_signal": dummy_audio, "input_signal_length": dummy_lens},
                sequence_packed=sequence_packed,
            )
        zero = sum(emb.float().sum() for emb in dummy_embs) * 0.0
        dummy_loss = zero if dummy_loss is None else dummy_loss + zero
    return dummy_loss


def _get_chunk_size_samples(chunk_size_seconds: float | None, sampling_rate: int) -> int | None:
    """Convert a chunk size in seconds to a positive integer sample count, or ``None``.

    Returns ``None`` when ``chunk_size_seconds`` is ``None`` (chunking disabled). Raises
    ``ValueError`` if a non-positive value is provided.
    """
    if chunk_size_seconds is None:
        return None
    chunk_size_seconds = float(chunk_size_seconds)
    if chunk_size_seconds <= 0.0:
        raise ValueError("encoder_chunk_size_seconds must be positive when set.")
    return max(1, int(round(chunk_size_seconds * sampling_rate)))


def _get_min_chunk_size_samples(perception: Callable) -> int:
    """Return the minimum chunk size (in samples) that yields at least 2 feature frames.

    The audio preprocessor applies per-feature normalization, which breaks on inputs
    that produce a single feature frame. We probe
    ``perception.preprocessor.featurizer.get_seq_len`` to find the smallest sample count
    that maps to ``>= 2`` frames; if that is not available we fall back to
    ``2 * hop_length`` (or ``1`` when the hop length is also unknown).
    """
    featurizer = getattr(getattr(perception, "preprocessor", None), "featurizer", None)
    hop_length = getattr(featurizer, "hop_length", None)
    if hop_length is None:
        return 1

    hop_length = max(1, int(hop_length))
    get_seq_len = getattr(featurizer, "get_seq_len", None)
    if get_seq_len is None:
        return 2 * hop_length

    samples = hop_length
    for _ in range(16):
        seq_len = get_seq_len(torch.tensor(samples, dtype=torch.float32, device="cpu"))
        if int(seq_len.item()) >= 2:
            return samples
        samples += hop_length
    return max(samples, 2 * hop_length)


def _get_spk_target_stride(perception: Callable) -> int:
    """Derive waveform samples per speaker target from the mounted encoder.

    ``multispeaker_cfg.subsampling_factor`` must describe the same encoder
    subsampling exposed here (8 for Canary-v2). Combining it with the
    preprocessor's mel hop avoids passing duplicate stride metadata in batches.
    """
    featurizer = getattr(getattr(perception, "preprocessor", None), "featurizer", None)
    encoder = getattr(perception, "encoder", None)
    hop_length = getattr(featurizer, "hop_length", None)
    subsampling_factor = getattr(encoder, "subsampling_factor", None)
    if hop_length is None or subsampling_factor is None:
        raise ValueError(
            "Exact speaker-target chunking requires perception.preprocessor.featurizer.hop_length "
            "and perception.encoder.subsampling_factor."
        )
    stride = int(hop_length) * int(subsampling_factor)
    if stride <= 0:
        raise ValueError(
            f"Speaker-target stride must be positive, got hop_length={hop_length} "
            f"and subsampling_factor={subsampling_factor}."
        )
    return stride


def _split_audio_into_chunks(
    input_signal: Tensor | list[Tensor],
    input_signal_lengths: list[int],
    chunk_size_samples: int,
    min_chunk_size_samples: int,
) -> tuple[list[Tensor], list[int], list[int], list[tuple[int, int, int]]]:
    """Split each row of ``input_signal`` into contiguous chunks of up to ``chunk_size_samples`` samples.

    A tail chunk shorter than ``min_chunk_size_samples`` is folded into the previous
    chunk to avoid producing a chunk that the audio preprocessor cannot normalize, so
    the final chunk of an audio row may exceed ``chunk_size_samples`` by a small
    remainder. Empty rows (``audio_len == 0``) produce a single zero-length chunk so
    that ``chunks_per_audio`` stays aligned with the input batch.

    Args:
        input_signal: ``(B, T)`` audio batch or a list of exact waveform views.
        input_signal_lengths: Per-row valid sample counts (length ``B``).
        chunk_size_samples: Target chunk length in samples.
        min_chunk_size_samples: Minimum chunk length below which a tail chunk is folded
            into its predecessor.

    Returns:
        A tuple ``(chunks, chunk_lens, chunks_per_audio, chunk_spans)`` where ``chunks`` is
        a flat list of 1D audio tensors across the whole batch, ``chunk_lens`` holds the
        sample count of each chunk (parallel to ``chunks``), ``chunks_per_audio`` holds the
        number of chunks produced for each original input row (length ``B``), and
        ``chunk_spans`` stores ``(audio_idx, begin_sample, end_sample)`` for each chunk.
        RoTE derives each chunk's absolute start time from ``chunk_spans[i][1]``.
    """
    chunks, chunk_lens, chunks_per_audio, chunk_spans = [], [], [], []
    for audio_idx, (audio, audio_len) in enumerate(zip(input_signal, input_signal_lengths)):
        if audio_len == 0:
            chunks.append(audio[:0])
            chunk_lens.append(0)
            chunks_per_audio.append(1)
            chunk_spans.append((audio_idx, 0, 0))
            continue

        spans = []
        for begin in range(0, audio_len, chunk_size_samples):
            end = min(begin + chunk_size_samples, audio_len)
            spans.append((begin, end))
        # A tiny tail chunk can produce a single feature frame, which breaks
        # per-feature normalization in the audio preprocessor. Fold that tail
        # into the previous chunk; this preserves all samples and only lets the
        # final chunk exceed the requested chunk size by a small remainder.
        if len(spans) > 1 and spans[-1][1] - spans[-1][0] < min_chunk_size_samples:
            spans[-2] = (spans[-2][0], spans[-1][1])
            spans.pop()

        for begin, end in spans:
            chunks.append(audio[begin:end])
            chunk_lens.append(end - begin)
            chunk_spans.append((audio_idx, begin, end))
        chunks_per_audio.append(len(spans))
    return chunks, chunk_lens, chunks_per_audio, chunk_spans


def _split_spk_targets_into_chunks(
    spk_targets: Tensor | None,
    input_signal_lengths: list[int],
    chunk_spans: list[tuple[int, int, int]],
    *,
    spk_target_lengths: Tensor | None = None,
    spk_target_stride: int | None = None,
) -> Tensor | None:
    """Slice speaker-activity targets to match previously computed audio chunks.

    Args:
        spk_targets: Optional speaker-activity targets with shape ``(B, T_spk, N)``.
        input_signal_lengths: Per-row audio lengths in samples, used to map sample
            spans to proportional speaker-target frame spans.
        chunk_spans: Flat list of ``(audio_idx, begin_sample, end_sample)`` entries,
            parallel to the chunks emitted by :func:`_split_audio_into_chunks`.
        spk_target_lengths: Optional valid target-frame counts with shape ``(B,)``.
            When omitted, each row is assumed to use the full padded target length
            for backward compatibility. Values above the available padded target
            length are bounded to it.
        spk_target_stride: Number of input time units per target frame. When
            provided, chunk boundaries use this fixed frame grid instead of a
            proportional approximation. Together with ``spk_target_lengths``,
            it also bounds serialized target tails to the audio-derived grid.

    Returns:
        A padded tensor of chunk-level speaker targets with shape
        ``(num_chunks, max_chunk_target_len, N)``, or ``None`` when ``spk_targets``
        is ``None``.
    """
    if spk_targets is None:
        return None
    if spk_targets.shape[0] != len(input_signal_lengths):
        raise ValueError(
            f"spk_targets batch size ({spk_targets.shape[0]}) must match input_signal batch size "
            f"({len(input_signal_lengths)})."
        )

    max_target_len = spk_targets.shape[1]
    if spk_target_lengths is None:
        target_lengths = [max_target_len] * len(input_signal_lengths)
    else:
        if spk_target_lengths.numel() != len(input_signal_lengths):
            raise ValueError(
                f"spk_target_lengths size ({spk_target_lengths.numel()}) must match input_signal batch size "
                f"({len(input_signal_lengths)})."
            )
        target_lengths = [int(length) for length in spk_target_lengths.tolist()]
        if any(length < 0 for length in target_lengths):
            raise ValueError(f"spk_target_lengths values must be non-negative, got {target_lengths}.")
        # The target tensor is the hard upper bound on available activity frames.
        # Audio-derived length metadata can exceed it slightly because of duration
        # rounding, resampling, or augmentation. Use every available frame instead
        # of aborting an otherwise valid training batch.
        target_lengths = [min(length, max_target_len) for length in target_lengths]
    if spk_target_stride is not None and spk_target_stride <= 0:
        raise ValueError(f"spk_target_stride must be positive, got {spk_target_stride}.")
    if spk_target_stride is not None and spk_target_lengths is not None:
        # SALM speaker targets already live on the ASR output grid. Their
        # serialized lengths can overrun the waveform-derived grid after
        # duration rounding, resampling, or augmentation; forwarding that
        # tail makes a dense PEE batch look like high-resolution Sortformer
        # output and triggers an erroneous second downsampling. Bound every
        # row to the last grid frame that can be supported by its audio.
        audio_grid_lengths = [
            (audio_len + spk_target_stride - 1) // spk_target_stride for audio_len in input_signal_lengths
        ]
        target_lengths = [
            min(target_len, audio_grid_len) for target_len, audio_grid_len in zip(target_lengths, audio_grid_lengths)
        ]

    target_chunks = []
    for audio_idx, begin, end in chunk_spans:
        audio_len = input_signal_lengths[audio_idx]
        target_len = target_lengths[audio_idx]
        if audio_len == 0 or target_len == 0:
            target_chunks.append(spk_targets[audio_idx, :0])
            continue
        if spk_target_stride is None:
            target_begin = round(begin * target_len / audio_len)
            target_end = round(end * target_len / audio_len)
        else:
            target_begin = round(begin / spk_target_stride)
            target_end = target_len if end == audio_len else round(end / spk_target_stride)
        target_begin = min(max(target_begin, 0), target_len)
        target_end = min(max(target_end, target_begin), target_len)
        if end > begin and target_end == target_begin:
            target_end = min(target_begin + 1, target_len)
        target_chunks.append(spk_targets[audio_idx, target_begin:target_end])

    max_len = max(chunk.shape[0] for chunk in target_chunks)
    padded = spk_targets.new_zeros(len(target_chunks), max_len, spk_targets.shape[-1])
    for idx, chunk in enumerate(target_chunks):
        chunk_len = chunk.shape[0]
        padded[idx, :chunk_len] = chunk
        if 0 < chunk_len < max_len:
            padded[idx, chunk_len:] = chunk[-1]
    return padded


def _unpad_audio_embeddings(audio_embs: Tensor, audio_emb_lens: Tensor) -> list[Tensor]:
    """Slice a padded ``(B, T_max, D)`` embedding tensor into a list of per-row ``(T_i, D)`` tensors."""
    return [emb[:emblen] for emb, emblen in zip(audio_embs, audio_emb_lens)]


def _encode_perception_unpadded(
    perception: Callable,
    perception_kwargs: dict[str, Tensor],
    *,
    sequence_packed: bool,
) -> list[Tensor]:
    if not sequence_packed:
        audio_embs, audio_emb_lens = perception(**perception_kwargs)
        return _unpad_audio_embeddings(audio_embs, audio_emb_lens)
    if not bool(getattr(perception, 'supports_sequence_packed_output', False)):
        # an encoder that has a packed forward but not for its configuration says why
        reason = getattr(getattr(perception, 'encoder', None), 'sequence_packed_unsupported_reason', None)
        reason = reason() if callable(reason) else None
        raise ValueError(
            "packed_encoder_sequences=true, but the mounted perception stack does not support native packed output. "
            "Use TransformerEncoder/ParallelExpertEncoder with IdentityConnector and rote=null."
            + (f" {reason}" if reason else "")
        )
    packed = perception.forward_sequence_packed(**perception_kwargs)
    # One split instead of per-utterance slices: the backward of each slice materializes a zero-filled gradient of
    # the whole packed tensor, so slicing costs O(batch_size * T_total) in backward. The pieces are only read here.
    return list(packed.data.split(packed.lengths.tolist()))


def _recombine_chunked_audio_embeddings(
    chunked_embs: Tensor,
    chunked_emb_lens: Tensor,
    chunks_per_audio: list[int],
) -> list[Tensor]:
    """Concatenate per-chunk embeddings back into one ``(T_emb_i, D)`` tensor per original audio row.

    ``chunked_embs`` and ``chunked_emb_lens`` are produced by a single batched
    ``perception`` forward over all chunks; ``chunks_per_audio`` indicates how many
    consecutive entries belong to each original row.
    """
    audio_embs = []
    chunk_idx = 0
    for num_chunks in chunks_per_audio:
        parts = [chunked_embs[i, : chunked_emb_lens[i]] for i in range(chunk_idx, chunk_idx + num_chunks)]
        audio_embs.append(parts[0] if len(parts) == 1 else torch.cat(parts, dim=0))
        chunk_idx += num_chunks
    return audio_embs


def _recombine_chunked_audio_embedding_list(
    chunked_embs: list[Tensor],
    chunks_per_audio: list[int],
) -> list[Tensor]:
    """Concatenate an unpadded list of per-chunk embeddings back to original audio rows."""
    audio_embs = []
    chunk_idx = 0
    for num_chunks in chunks_per_audio:
        parts = chunked_embs[chunk_idx : chunk_idx + num_chunks]
        audio_embs.append(parts[0] if len(parts) == 1 else torch.cat(parts, dim=0))
        chunk_idx += num_chunks
    return audio_embs


def _pack_audio_rows(rows: list[Tensor]) -> tuple[Tensor, Tensor]:
    lengths = torch.tensor([row.numel() for row in rows], dtype=torch.long, device=rows[0].device)
    cu_seqlens = torch.cat([lengths.new_zeros(1), lengths.cumsum(dim=0)])
    return torch.cat(rows), cu_seqlens
