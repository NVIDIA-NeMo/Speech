# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Token-flat encoder activations and conversions for sequence-packed ASR execution."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils._pytree import GetAttrKey, register_pytree_node

from nemo.utils import logging, logging_mode

__all__ = [
    "PackedCapacity",
    "PackedEncoderActivations",
    "PackedSlotLayout",
    "forward_padded_fallback",
    "lengths_to_cu_seqlens",
    "pack_encoder_output",
    "packed_encoder_position_ids",
    "packed_row_utterances",
    "packed_sequence_ids",
    "packed_slot_layout",
    "split_packed_data",
    "split_encoder_output",
    "unpack_encoder_output",
    "utterance_of_rows",
    "zero_slack_rows",
]


@dataclass(frozen=True)
class PackedCapacity:
    """Fixed sizes of a packed waveform batch, for buffers whose shapes never change (CUDA-graph capture).

    Args:
        num_utterances: slots for utterances, at least the utterances of any batch (unused slots have length zero).
        samples: rows of the waveform buffer, at least the samples of any batch.
        max_samples: samples of the longest utterance any batch may hold.
    """

    num_utterances: int
    samples: int
    max_samples: int

    def __post_init__(self) -> None:
        if self.num_utterances < 1 or self.samples < 1 or not 1 <= self.max_samples <= self.samples:
            raise ValueError(f"capacities must be positive with max_samples <= samples, got {self}.")

    def check(self, lengths: Tensor, *, min_samples: int = 1) -> None:
        """Raise unless a batch whose utterances have these sample counts fits the capacities.

        The bounded forward checks nothing about its content, so the code that fills the buffers calls this.
        It copies the lengths to the CPU, so it runs outside a CUDA graph capture.

        Args:
            lengths: samples per utterance, shape ``(B,)`` in an integer dtype; zero marks an unused slot.
            min_samples: the fewest samples of an utterance in use,
                the caller's bound for an utterance that still gives an encoder frame.
        """
        if not isinstance(lengths, Tensor):
            raise TypeError(f"lengths must be a tensor, got {type(lengths).__name__}.")
        if isinstance(min_samples, bool) or not isinstance(min_samples, int):
            raise TypeError(f"min_samples must be an int, got {type(min_samples).__name__}.")
        if min_samples < 0:
            raise ValueError(f"min_samples must not be negative, got {min_samples}.")
        if lengths.ndim != 1 or lengths.dtype == torch.bool or lengths.is_floating_point() or lengths.is_complex():
            raise ValueError(f"lengths must be integers of shape (B,), got {lengths.dtype} {tuple(lengths.shape)}.")
        host_lengths = lengths.tolist()
        if len(host_lengths) > self.num_utterances:
            raise ValueError(f"{len(host_lengths)} utterances exceed the capacity of {self.num_utterances}.")
        if host_lengths and (min(host_lengths) < 0 or max(host_lengths) > self.max_samples):
            raise ValueError(
                f"the utterances have {min(host_lengths)} to {max(host_lengths)} samples, "
                f"outside [0, max_samples={self.max_samples}]."
            )
        if any(0 < length < min_samples for length in host_lengths):
            shortest = min(length for length in host_lengths if length > 0)
            raise ValueError(f"an utterance has {shortest} samples, fewer than min_samples={min_samples}.")
        if sum(host_lengths) > self.samples:
            raise ValueError(f"{sum(host_lengths)} samples exceed the capacity of {self.samples}.")


@dataclass(frozen=True)
class PackedEncoderActivations:
    """An ASR encoder batch stored without inter-utterance padding.

    Args:
        data: Valid encoder states concatenated in batch order, shape ``(T_total, D)``.
        lengths: Per-utterance token counts, shape ``(B,)`` and dtype ``int64``.
        cu_seqlens: Cumulative token counts, shape ``(B + 1,)`` and dtype ``int32``.
        max_seqlen: Largest value in ``lengths`` (zero for an empty batch).
        padding_value: Value to use when a downstream frame-stacking operation
            needs to complete the final partial group. A scalar applies to the
            whole batch; a ``(B, D)`` tensor supports sequence-specific normalized
            feature padding. Encoder outputs use zero.
        padded_length: Optional dense time dimension associated with the packed
            data. Frontends preserve it solely for dense-compatible augmentation
            RNG ranges; packed kernels continue to use ``max_seqlen``.
        bounded: Capacity mode: ``data`` holds a fixed number of rows of which the first
            ``cu_seqlens[-1]`` are the valid tokens and the rest is slack, ``max_seqlen`` is an
            upper bound of the lengths and unused utterance slots have length zero.
            The kernels copy nothing of the batch from the GPU to the CPU,
            so a step that runs on kernels only can be captured as a CUDA graph;
            per-utterance kernels read the lengths and never touch the slack rows,
            row-wise kernels compute on them and their consumers mask them.
            The paths without a kernel do copy lengths or row counts to the CPU, as their docstrings say
            (``packed_attention``, the reference attention of ``TransformerEncoder.forward_sequence_packed``,
            ``CTCLoss.forward_packed``, ``unpack_encoder_output``).

    The representation deliberately has an ASR-specific name rather than reusing
    :class:`torch.nn.utils.rnn.PackedSequence`: the latter stores sort/unsort metadata
    for recurrent networks and has a different layout contract.
    """

    data: Tensor
    lengths: Tensor
    cu_seqlens: Tensor
    max_seqlen: int
    padding_value: float | Tensor = 0.0
    padded_length: int | None = None
    bounded: bool = False

    def __post_init__(self) -> None:
        _validate_packed_encoder_activations(self)

    @classmethod
    def from_validated(
        cls,
        data: Tensor,
        lengths: Tensor,
        cu_seqlens: Tensor,
        max_seqlen: int,
        padding_value: float | Tensor = 0.0,
        padded_length: int | None = None,
        bounded: bool = False,
    ) -> "PackedEncoderActivations":
        """Construct without validation from metadata that a validating constructor already checked.

        The encoder stages build their outputs with it:
        the validation of the public constructor compares ``cu_seqlens`` with ``lengths`` on the device
        and reads the token count back, host synchronizations the hot path and a CUDA-graph capture cannot afford.
        """
        return _new_packed_encoder_activations(
            data, lengths, cu_seqlens, max_seqlen, padding_value, padded_length, bounded
        )

    @property
    def total_valid(self) -> Tensor:
        """Number of valid tokens as a device scalar (``cu_seqlens[-1]``), the content of a bounded batch."""

        return self.cu_seqlens[-1]

    def valid_rows(self) -> Tensor:
        """Boolean mask of the rows that hold valid tokens, shape ``(T_total,)``."""

        return torch.arange(self.data.shape[0], device=self.data.device) < self.cu_seqlens[-1].to(torch.int64)

    @property
    def batch_size(self) -> int:
        """Number of utterances represented by this output."""

        return int(self.lengths.numel())

    @property
    def total_tokens(self) -> int:
        """Number of rows of ``data``: the valid tokens, or the capacity of a bounded batch."""

        return int(self.data.shape[0])

    def with_data(self, data: Tensor) -> "PackedEncoderActivations":
        """Reuse validated sequence metadata with replacement token data.

        Internal encoder stages use this to avoid revalidating unchanged CUDA
        offsets (and synchronizing the host) after every projection or fusion.
        """
        if data.ndim != 2 or data.shape[0] != self.total_tokens:
            raise ValueError(f"replacement data must have shape ({self.total_tokens}, D), got {tuple(data.shape)}.")
        if data.device != self.data.device:
            raise ValueError(f"replacement data must be on {self.data.device}, got {data.device}.")
        return _new_packed_encoder_activations(
            data,
            self.lengths,
            self.cu_seqlens,
            self.max_seqlen,
            padding_value=self.padding_value,
            padded_length=self.padded_length,
            bounded=self.bounded,
        )

    def detach(self) -> "PackedEncoderActivations":
        """Detach the token data from the autograd graph, keeping the sequence metadata."""
        return self.with_data(self.data.detach())

    def cpu(self) -> "PackedEncoderActivations":
        """Move the token data and the sequence metadata to the CPU."""
        padding_value = self.padding_value.cpu() if isinstance(self.padding_value, Tensor) else self.padding_value
        return _new_packed_encoder_activations(
            self.data.cpu(),
            self.lengths.cpu(),
            self.cu_seqlens.cpu(),
            self.max_seqlen,
            padding_value=padding_value,
            padded_length=self.padded_length,
            bounded=self.bounded,
        )


@dataclass(frozen=True)
class PackedSlotLayout:
    """A gapped time axis on which a convolution runs over all packed utterances at once.

    Every utterance owns a slot of ``slot_lengths[i]`` frames starting at ``slot_offsets[i]``:
    its valid frames first, zeros after them.
    The caller chooses the alignment of the slot starts and the number of empty frames after the valid ones
    so that a convolution never reads a neighbouring utterance:
    the frames it reads beyond an utterance are zeros, like the masked padding of a padded batch,
    and a strided convolution keeps its phase per utterance.

    Args:
        slot_offsets: first slot of every utterance, shape ``(B,)``.
        slot_lengths: slot count of every utterance, shape ``(B,)``.
        total_slots: sum of ``slot_lengths``.
        token_slots: slot index of every packed token, shape ``(T_total,)``.
        lengths: valid frames of every utterance, shape ``(B,)``; ``packed_slot_layout`` sets it,
            a layout built without it leaves its consumers to derive it from the slots.
        sequence_ids: utterance index of every packed token, shape ``(T_total,)``; set and optional as ``lengths``.
    """

    slot_offsets: Tensor
    slot_lengths: Tensor
    total_slots: int
    token_slots: Tensor
    lengths: Tensor | None = None
    sequence_ids: Tensor | None = None
    token_valid: Tensor | None = None

    def scatter(self, data: Tensor) -> Tensor:
        """Place token-flat data ``(T_total, ...)`` into its slots; every other slot is zero."""
        slots = data.new_zeros((self.total_slots,) + tuple(data.shape[1:]))
        return slots.index_copy(0, self.token_slots, data)

    def gather(self, slots: Tensor) -> Tensor:
        """Read the valid frames back from slot-major data ``(total_slots, ...)``."""
        return slots.index_select(0, self.token_slots)


def _packed_encoder_activations_flatten(packed: PackedEncoderActivations):
    values = [
        packed.data,
        packed.lengths,
        packed.cu_seqlens,
        packed.max_seqlen,
        packed.padding_value,
        packed.padded_length,
        packed.bounded,
    ]
    return values, None


def _packed_encoder_activations_flatten_with_keys(packed: PackedEncoderActivations):
    values, context = _packed_encoder_activations_flatten(packed)
    names = (
        "data",
        "lengths",
        "cu_seqlens",
        "max_seqlen",
        "padding_value",
        "padded_length",
        "bounded",
    )
    keyed_values = [(GetAttrKey(name), value) for name, value in zip(names, values, strict=True)]
    return keyed_values, context


def _packed_encoder_activations_unflatten(values, context):
    del context
    # Pytree transforms may temporarily replace every leaf with a sentinel. In
    # particular, torch.utils.checkpoint._infer_device_type maps all leaves to
    # None merely to inspect CUDA tensors. Re-running public-constructor
    # validation on that transient object would reject the transform itself.
    # Real PackedEncoderActivations still enter through the validating public
    # constructor; pytree reconstruction preserves already-validated metadata.
    return _new_packed_encoder_activations(*values)


# FSDP2 discovers tensors that need post-forward/pre-backward hooks by walking
# the output pytree. Register this container so gradients from ``data`` reach
# the optimizer-owned sharded parameters when a custom packed forward is used.
# Use a validation-free unflatten function because generic pytree transforms
# are allowed to replace leaves with temporary non-domain values.
register_pytree_node(
    PackedEncoderActivations,
    _packed_encoder_activations_flatten,
    _packed_encoder_activations_unflatten,
    serialized_type_name="nemo.collections.asr.parts.packed_sequence.PackedEncoderActivations",
    flatten_with_keys_fn=_packed_encoder_activations_flatten_with_keys,
)


def pack_encoder_output(padded: Tensor, lengths: Tensor) -> PackedEncoderActivations:
    """Compact valid prefixes from a channels-last encoder batch.

    Args:
        padded: Encoder states with shape ``(B, T, D)``.
        lengths: Valid prefix lengths with shape ``(B,)``.

    Returns:
        A :class:`PackedEncoderActivations` whose data has shape ``(sum(lengths), D)``.
    """

    if padded.ndim != 3:
        raise ValueError(f"padded must have shape (B, T, D), got {tuple(padded.shape)}.")
    lengths, max_seqlen = _normalize_lengths(
        lengths, batch_size=padded.shape[0], max_length=padded.shape[1], device=padded.device
    )
    mask = _length_mask(lengths, padded.shape[1])
    data = padded[mask]
    cu_seqlens = lengths_to_cu_seqlens(lengths)
    return _new_packed_encoder_activations(data, lengths, cu_seqlens, max_seqlen, padded_length=padded.shape[1])


def unpack_encoder_output(packed: PackedEncoderActivations, *, total_length: int | None = None) -> Tensor:
    """Restore a packed encoder output to channels-last ``(B, T, D)`` form.

    ``total_length`` defaults to ``packed.max_seqlen``. A larger value is useful at
    legacy boundaries that must preserve an externally chosen padded width.
    For a bounded batch the number of valid rows is copied to the CPU, to leave the slack rows out.
    """

    if total_length is None:
        total_length = packed.max_seqlen
    if int(total_length) != total_length or total_length < packed.max_seqlen:
        raise ValueError(f"total_length must be an integer >= max_seqlen ({packed.max_seqlen}), got {total_length}.")
    total_length = int(total_length)
    if isinstance(packed.padding_value, Tensor):
        padding = packed.padding_value.to(device=packed.data.device, dtype=packed.data.dtype)
        output = padding.unsqueeze(1).expand(-1, total_length, -1).clone()
    else:
        output = packed.data.new_full((packed.batch_size, total_length, packed.data.shape[-1]), packed.padding_value)
    if packed.total_tokens:
        data = packed.data
        if packed.bounded:
            # the slack rows of a bounded batch are not tokens (the row count is copied to the CPU)
            data = data[: int(packed.cu_seqlens[-1].item())]
        output[_length_mask(packed.lengths, total_length)] = data
    return output


def forward_padded_fallback(
    encoder: nn.Module, features: PackedEncoderActivations, *, allowed: bool
) -> PackedEncoderActivations:
    """Run an encoder without a sequence-packed form on the padded batch and re-pack its output.

    The padded forward computes the padding that the packed layout exists to avoid, so it is never taken silently:
    with ``allowed=False`` it raises, and otherwise it logs one warning per encoder class and reason.
    Both name ``allow_padded_fallback``, the option of the encoders that call this, which is off by default.

    Args:
        encoder: an encoder with the padded ``forward(audio_signal, length)`` contract,
            ``(B, D, T)`` features in and ``(B, D', T')`` states out.
        features: packed features, data of shape ``(T_total, D)``.
        allowed: whether the padded forward may run.

    Returns:
        The encoder states as ``PackedEncoderActivations`` with data of shape ``(T'_total, D')``.

    Raises:
        NotImplementedError: when ``allowed`` is False, with the encoder's ``sequence_packed_unsupported_reason()``.
    """
    reason = getattr(encoder, "sequence_packed_unsupported_reason", None)
    reason = reason() if callable(reason) else None
    # the fixed prefix keeps the class name inside the key that logging_mode.ONCE deduplicates on
    unsupported = f"Padded fallback: {type(encoder).__name__} has no sequence-packed form" + (
        f" in this configuration: {reason}" if reason else "."
    )
    if not allowed:
        raise NotImplementedError(
            f"{unsupported} Running it on the padded batch would cost the padded frames "
            "that sequence-packed execution avoids; set allow_padded_fallback=True to allow that "
            "(the option of ParallelExpertEncoder, in SpeechLM2 configs under pe_encoder_overrides or inside "
            "pe_encoder_config, and of the speaker_encoder section)."
        )
    logging.warning(
        f"{unsupported} It runs on the padded batch and is re-packed (allow_padded_fallback=True), "
        "which costs the padded frames that sequence-packed execution avoids.",
        mode=logging_mode.ONCE,
    )
    padded = unpack_encoder_output(features, total_length=features.padded_length).transpose(1, 2)
    encoded, encoded_lengths = encoder(audio_signal=padded, length=features.lengths)
    return pack_encoder_output(encoded.transpose(1, 2), encoded_lengths)


def split_encoder_output(packed: PackedEncoderActivations) -> tuple[Tensor, ...]:
    """Return one unpadded ``(T_i, D)`` view per utterance."""

    offsets = packed.cu_seqlens.tolist()
    return tuple(packed.data[offsets[i] : offsets[i + 1]] for i in range(packed.batch_size))


def utterance_of_rows(rows: Tensor, cu_seqlens: Tensor) -> Tensor:
    """The utterance of every row index in ``rows``, for boundaries ``cu_seqlens`` that start at zero.

    A row at or after the last boundary gets the number of utterances.
    """

    # the whole boundaries minus one for the leading zero, not cu_seqlens[1:]:
    # Inductor of PyTorch 2.12 cannot lower bucketize on a slice of a computed tensor
    return torch.bucketize(rows, cu_seqlens, right=True) - 1


def packed_sequence_ids(packed: PackedEncoderActivations) -> Tensor:
    """Return the utterance index of every packed token."""

    if packed.total_tokens == 0:
        return packed.lengths.new_empty((0,))
    token_indices = torch.arange(packed.total_tokens, device=packed.data.device, dtype=torch.int64)
    return utterance_of_rows(token_indices, packed.cu_seqlens)


def packed_row_utterances(packed: PackedEncoderActivations) -> tuple[Tensor, Tensor | None]:
    """The utterance of every row, and for a bounded batch the mask of the rows that hold tokens.

    The rows after the valid tokens of a bounded batch belong to no utterance:
    they get the last utterance's index, which keeps every lookup in range, and the mask leaves them out.
    """

    sequence_ids = packed_sequence_ids(packed)
    if not packed.bounded:
        return sequence_ids, None
    return sequence_ids.clamp(max=max(packed.batch_size - 1, 0)), sequence_ids < packed.batch_size


def packed_encoder_position_ids(packed: PackedEncoderActivations) -> Tensor:
    """Return zero-based positions for every packed token, resetting per utterance.

    The rows after the valid tokens of a bounded batch get position zero, which keeps every position table in range.
    """

    if packed.total_tokens == 0:
        return packed.lengths.new_empty((0,))
    token_indices = torch.arange(packed.total_tokens, device=packed.data.device, dtype=torch.int64)
    positions = token_indices - packed.cu_seqlens[packed_sequence_ids(packed)]
    return torch.where(packed.valid_rows(), positions, 0) if packed.bounded else positions


def zero_slack_rows(data: Tensor, cu_seqlens: Tensor) -> Tensor:
    """Floating-point ``data`` of shape ``(T_total, ...)`` with the rows after the valid tokens set to zero.

    By selection, whose backward gives those rows no gradient, so a non-finite value there reaches no parameter.
    """

    valid = torch.arange(data.shape[0], device=data.device) < cu_seqlens[-1]
    return torch.where(valid.view(-1, *([1] * (data.ndim - 1))), data, 0.0)


def packed_slot_layout(packed: PackedEncoderActivations, *, alignment: int = 1, gap: int = 0) -> PackedSlotLayout:
    """Lay the utterances of ``packed`` out on one gapped time axis.

    Args:
        packed: the packed activations whose lengths define the utterances.
        alignment: every slot starts at a multiple of this.
        gap: empty frames after the valid frames of every utterance.

    Returns:
        The layout; an utterance with ``L`` valid frames gets ``ceil((L + gap) / alignment) * alignment`` slots.
    """

    if alignment < 1:
        raise ValueError(f"alignment must be positive, got {alignment}.")
    if gap < 0:
        raise ValueError(f"gap must be non-negative, got {gap}.")
    slot_lengths = torch.div(packed.lengths + (gap + alignment - 1), alignment, rounding_mode="floor") * alignment
    slot_offsets = torch.cumsum(slot_lengths, dim=0) - slot_lengths
    sequence_ids, token_valid = packed_row_utterances(packed)
    token_slots = slot_offsets[sequence_ids] + packed_encoder_position_ids(packed)
    if packed.bounded:
        # the slots of any batch fit the capacity rows plus the rounding of every utterance;
        # the last slot of one extra aligned block at the end takes the slack rows, which no utterance reads
        total_slots = packed.total_tokens + packed.batch_size * (gap + alignment - 1) + alignment
        token_slots = torch.where(token_valid, token_slots, total_slots - 1)
        return PackedSlotLayout(slot_offsets, slot_lengths, total_slots, token_slots, token_valid=token_valid)
    total_slots = int(slot_lengths.sum().item())
    return PackedSlotLayout(slot_offsets, slot_lengths, total_slots, token_slots, packed.lengths, sequence_ids)


def split_packed_data(data: Tensor, lengths: Tensor, cu_seqlens: Tensor) -> tuple[Tensor, ...]:
    """Validate packed leading-dimension metadata and return one view per sequence.

    This lower-level representation is useful before encoder features exist, such as
    for concatenated waveform samples. Unlike :class:`PackedEncoderActivations`, it allows
    any data rank and integer offset dtype.
    """

    if data.ndim == 0:
        raise ValueError("packed data must have at least one dimension.")
    if lengths.ndim != 1:
        raise ValueError(f"lengths must be 1D, got shape {tuple(lengths.shape)}.")
    if lengths.dtype == torch.bool or lengths.is_floating_point() or lengths.is_complex():
        raise TypeError(f"lengths must have an integer dtype, got {lengths.dtype}.")
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() != lengths.numel() + 1:
        raise ValueError(f"cu_seqlens must have shape ({lengths.numel() + 1},), got {tuple(cu_seqlens.shape)}.")
    if cu_seqlens.dtype == torch.bool or cu_seqlens.is_floating_point() or cu_seqlens.is_complex():
        raise TypeError(f"cu_seqlens must have an integer dtype, got {cu_seqlens.dtype}.")
    if data.device != lengths.device or data.device != cu_seqlens.device:
        raise ValueError("data, lengths, and cu_seqlens must be on the same device.")

    offsets = cu_seqlens.to(torch.int64)
    if not torch.equal(offsets[1:] - offsets[:-1], lengths.to(torch.int64)):
        raise ValueError("Differences in cu_seqlens must equal lengths.")
    host_offsets = offsets.detach().cpu().tolist()
    if host_offsets[0] != 0:
        raise ValueError("cu_seqlens must start at zero.")
    if any(end < begin for begin, end in zip(host_offsets, host_offsets[1:])):
        raise ValueError("cu_seqlens must be non-decreasing.")
    if host_offsets[-1] != data.shape[0]:
        raise ValueError(f"data has {data.shape[0]} entries, but cu_seqlens ends at {host_offsets[-1]}.")
    return tuple(data[begin:end] for begin, end in zip(host_offsets, host_offsets[1:]))


def _length_mask(lengths: Tensor, total_length: int) -> Tensor:
    positions = torch.arange(total_length, device=lengths.device)
    return positions.unsqueeze(0) < lengths.unsqueeze(1)


def lengths_to_cu_seqlens(lengths: Tensor) -> Tensor:
    """The cumulative token counts ``(B + 1,)`` in int32 that the variable-length kernels take, from ``lengths``."""
    return torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=lengths.device),
            lengths.cumsum(dim=0, dtype=torch.int32),
        ]
    ).contiguous()


def _normalize_lengths(lengths: Tensor, *, batch_size: int, max_length: int, device: torch.device):
    if lengths.ndim != 1 or lengths.numel() != batch_size:
        raise ValueError(f"lengths must have shape ({batch_size},), got {tuple(lengths.shape)}.")
    if lengths.device != device:
        raise ValueError(f"lengths must be on {device}, got {lengths.device}.")
    if lengths.dtype == torch.bool or lengths.is_floating_point() or lengths.is_complex():
        raise TypeError(f"lengths must have an integer dtype, got {lengths.dtype}.")
    lengths = lengths.to(torch.int64)
    # Varlen kernels need a host max length. Validate the same host copy so the
    # hot packing path pays one device synchronization rather than one per check.
    host_lengths = lengths.detach().to(device="cpu")
    if bool(((host_lengths < 0) | (host_lengths > max_length)).any()):
        raise ValueError(f"lengths must be between 0 and padded time {max_length}, got {host_lengths.tolist()}.")
    max_seqlen = int(host_lengths.max()) if host_lengths.numel() else 0
    return lengths, max_seqlen


def _validate_packed_encoder_activations(packed: PackedEncoderActivations) -> None:
    if packed.data.ndim != 2:
        raise ValueError(f"data must have shape (T_total, D), got {tuple(packed.data.shape)}.")
    if packed.lengths.ndim != 1 or packed.lengths.dtype != torch.int64:
        raise ValueError(f"lengths must be 1D int64, got shape={tuple(packed.lengths.shape)}, {packed.lengths.dtype}.")
    if packed.cu_seqlens.ndim != 1 or packed.cu_seqlens.dtype != torch.int32:
        raise ValueError(
            "cu_seqlens must be 1D int32, got " f"shape={tuple(packed.cu_seqlens.shape)}, {packed.cu_seqlens.dtype}."
        )
    if not packed.cu_seqlens.is_contiguous():
        raise ValueError("cu_seqlens must be contiguous for variable-length attention kernels.")
    if packed.data.device != packed.lengths.device or packed.data.device != packed.cu_seqlens.device:
        raise ValueError("data, lengths, and cu_seqlens must be on the same device.")
    if packed.cu_seqlens.numel() != packed.lengths.numel() + 1:
        raise ValueError("cu_seqlens must have exactly batch_size + 1 entries.")
    if packed.bounded:
        # nothing is copied to the CPU: the lengths stay on the GPU by design
        max_seqlen = packed.max_seqlen
        if not isinstance(max_seqlen, int) or isinstance(max_seqlen, bool):
            raise TypeError(f"max_seqlen must be an int for a bounded batch, got {type(max_seqlen).__name__}.")
        if not 0 <= max_seqlen <= torch.iinfo(torch.int32).max:
            raise ValueError(f"max_seqlen must be a bound in [0, 2**31 - 1], got {max_seqlen}.")
        if isinstance(packed.padding_value, Tensor) and packed.padding_value.shape != (
            packed.batch_size,
            packed.data.shape[1],
        ):
            raise ValueError("tensor padding_value must have shape (batch_size, D).")
        return
    expected = lengths_to_cu_seqlens(packed.lengths)
    if not torch.equal(packed.cu_seqlens, expected):
        raise ValueError("cu_seqlens must start at zero and have differences equal to lengths.")
    if packed.data.shape[0] != int(expected[-1].item()):
        raise ValueError(f"data has {packed.data.shape[0]} tokens, but cu_seqlens ends at {int(expected[-1].item())}.")
    expected_max = int(packed.lengths.max().item()) if packed.lengths.numel() else 0
    if int(packed.max_seqlen) != packed.max_seqlen or packed.max_seqlen != expected_max:
        raise ValueError(f"max_seqlen must equal max(lengths)={expected_max}, got {packed.max_seqlen}.")
    if isinstance(packed.padding_value, Tensor):
        expected_shape = (packed.batch_size, packed.data.shape[1])
        if packed.padding_value.shape != expected_shape:
            raise ValueError(
                f"tensor padding_value must have shape {expected_shape}, got {tuple(packed.padding_value.shape)}."
            )
        if packed.padding_value.device != packed.data.device:
            raise ValueError(
                f"tensor padding_value must be on {packed.data.device}, got {packed.padding_value.device}."
            )
    if packed.padded_length is not None and (
        int(packed.padded_length) != packed.padded_length or packed.padded_length < packed.max_seqlen
    ):
        raise ValueError(
            f"padded_length must be an integer >= max_seqlen ({packed.max_seqlen}), got {packed.padded_length}."
        )


def _new_packed_encoder_activations(
    data, lengths, cu_seqlens, max_seqlen, padding_value=0.0, padded_length=None, bounded=False
):
    """Construct from metadata that a public constructor already validated."""
    packed = object.__new__(PackedEncoderActivations)
    object.__setattr__(packed, "data", data)
    object.__setattr__(packed, "lengths", lengths)
    object.__setattr__(packed, "cu_seqlens", cu_seqlens)
    object.__setattr__(packed, "max_seqlen", max_seqlen)
    object.__setattr__(packed, "padding_value", padding_value)
    object.__setattr__(packed, "padded_length", padded_length)
    object.__setattr__(packed, "bounded", bounded)
    return packed
