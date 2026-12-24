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
# pylint: disable=C0116
import math
import operator
from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from numbers import Real
from typing import Any, Sequence

import numpy as np
from lhotse.custom import CustomFieldMixin
from lhotse.cut import Cut, MixedCut, MonoCut
from lhotse.dataset import SamplingConstraint, TokenConstraint
from lhotse.dataset.sampling.dynamic_bucketing import FixedBucketBatchSizeConstraint
from lhotse.utils import ifnone

from nemo.collections.common.data.lhotse.audio_token_estimator import AudioTokenEstimator
from nemo.collections.common.data.lhotse.text_adapters import (
    Formattable,
    NeMoMultimodalConversation,
    measure_formattable_length,
)


@dataclass
class MultimodalSamplingConstraint(SamplingConstraint):
    """
    Sampling strategy that customizes Lhotse samplers to measure sequence lengths as token counts.
    It provides a unified interface for audio and text examples - audio duration is converted to
    an equivalent token count.
    """

    # How many seconds of audio is a text token worth; balances audio to text ratio in a mini-batch.
    # Generally set this to frame_shift * total_subsampling_factor of your audio encoder.
    token_equivalent_duration: float | None = None

    # Optional sample-exact description of the audio preprocessor, encoder
    # subsampling, and SALM encoder chunking policy. This supersedes the
    # duration-based approximation above when provided.
    audio_token_estimator: AudioTokenEstimator | None = None

    # Defines maximum batch size (may be lower than that if batch_length is also specified).
    batch_size: int | None = None

    # Defines the total number of tokens in a mini-batch.
    # Setting this enables dynamic batch sizes.
    # We will use ``token_equivalent_duration`` to convert audio examples to token sizes.
    batch_tokens: int | None = None

    # A second cap of a packed batch: the total number of output tokens
    # (the supervision tokens of cuts, the answer tokens of prompted examples), enforced besides batch_tokens.
    # Packed sequence sampling only.
    batch_output_tokens: int | None = None

    # When specified, this value is inversely proportional to the penalty we assign
    # to longer examples when measuring their length/duration;
    # i.e. large quadratic factor is a small penalty, small quadratic factor is a large penalty.
    # Tweaking this helps equalize the GPU memory usage for dynamic batch sizes when using bucketing.
    quadratic_factor: float | None = None

    # Packed encoder batches allocate and compute by the sum of example lengths
    # rather than batch_size * longest_length. Opt in to padding-free accounting
    # so heterogeneous non-bucketing batches can fill batch_tokens.
    use_packed_sequence_sampling: bool = False

    # When False (default), we only consider the input part of the example to determine its length,
    # e.g. for a Cut that means its audio duration converted to tokens, for text that means len(context_ids), etc.
    # When True, we consider the sum of input and output lengths together (useful mostly for decoder-only models).
    measure_total_length: bool = False

    # Optional per-bucket example-count caps. With packed sampling these are
    # enforced in addition to the exact aggregate token cap.
    bucket_duration_bins: Sequence[float] | None = None
    bucket_batch_size: Sequence[int] | None = None
    _active_bucket: int | None = dataclass_field(init=False, default=None, repr=False)

    _internal = None

    def __post_init__(self):
        has_bucket_bins = self.bucket_duration_bins is not None
        has_bucket_sizes = self.bucket_batch_size is not None
        if has_bucket_bins != has_bucket_sizes:
            raise ValueError("bucket_duration_bins and bucket_batch_size must be configured together")
        if has_bucket_bins:
            if not self.use_packed_sequence_sampling:
                raise ValueError("Per-bucket caps on MultimodalSamplingConstraint require packed sampling")
            if self.batch_tokens is None:
                raise ValueError("Packed per-bucket caps require batch_tokens")
            if any(isinstance(boundary, Sequence) for boundary in self.bucket_duration_bins):
                raise ValueError(
                    "Packed per-bucket caps require one-dimensional token bins; "
                    "two-dimensional fixed buckets retain the regular padded sampler"
                )
            if list(self.bucket_duration_bins) != sorted(self.bucket_duration_bins):
                raise ValueError("bucket_duration_bins must be sorted ascendingly")
            if len(self.bucket_duration_bins) != len(self.bucket_batch_size):
                raise ValueError("bucket_duration_bins and bucket_batch_size must have equal lengths")
            if not self.bucket_batch_size or any(int(size) <= 0 for size in self.bucket_batch_size):
                raise ValueError("bucket_batch_size values must be positive")
        if self.batch_output_tokens is not None and not self.use_packed_sequence_sampling:
            raise ValueError("batch_output_tokens requires use_packed_sequence_sampling=True")
        if self.use_packed_sequence_sampling:
            self._internal = PackedTokenConstraint(
                batch_tokens=self.batch_tokens,
                batch_output_tokens=self.batch_output_tokens,
                max_examples=self.batch_size,
                quadratic_length=self.quadratic_factor,
            )
        else:
            self._internal = TokenConstraint(
                max_tokens=self.batch_tokens,
                max_examples=self.batch_size,
                quadratic_length=self.quadratic_factor,
            )

    def max_examples_for_length(self, num_tokens: int) -> int | None:
        """Return the combined global and per-bucket example cap."""
        if self.bucket_duration_bins is None:
            return self.batch_size
        bucket_idx = self.select_bucket(self.bucket_duration_bins, example_len=num_tokens)
        if bucket_idx >= len(self.bucket_duration_bins):
            raise ValueError(
                f"Example length {num_tokens} exceeds the highest bucket boundary " f"{self.bucket_duration_bins[-1]}"
            )
        bucket_limit = int(self.bucket_batch_size[bucket_idx])
        return bucket_limit if self.batch_size is None else min(int(self.batch_size), bucket_limit)

    def _activate_bucket(self, num_tokens: int) -> None:
        if self.bucket_duration_bins is None:
            return
        bucket_idx = self.select_bucket(self.bucket_duration_bins, example_len=num_tokens)
        if bucket_idx >= len(self.bucket_duration_bins):
            raise ValueError(
                f"Example length {num_tokens} exceeds the highest bucket boundary " f"{self.bucket_duration_bins[-1]}"
            )
        if self._active_bucket is not None and self._active_bucket != bucket_idx:
            raise AssertionError("Packed per-bucket constraints cannot mix buckets in one batch")
        self._active_bucket = bucket_idx
        self._internal.max_examples = self.max_examples_for_length(num_tokens)

    def add(self, example: Any) -> None:
        num_tokens = self.measure_length(example)
        self._activate_bucket(num_tokens)
        example.num_tokens = num_tokens
        if self.batch_output_tokens is not None:
            example.num_output_tokens = self.measure_output_length(example)
        self._internal.add(example)

    def exceeded(self) -> bool:
        return self._internal.exceeded()

    def close_to_exceeding(self) -> bool:
        return self._internal.close_to_exceeding()

    def would_exceed(self, example: Any) -> bool:
        """Return whether adding ``example`` would exceed a packed batch limit."""
        if not self.use_packed_sequence_sampling:
            raise RuntimeError("would_exceed() is only valid for packed sequence sampling")
        num_tokens = self.measure_length(example)
        self._activate_bucket(num_tokens)
        if self._internal.max_examples is not None and self._internal.num_examples + 1 > self._internal.max_examples:
            return True
        if (
            self.batch_output_tokens is not None
            and self._internal.current_output + self.measure_output_length(example) > self.batch_output_tokens
        ):
            return True
        return (
            self._internal.batch_tokens is not None
            and self._internal.current + self._internal.budget_length(num_tokens) > self._internal.batch_tokens
        )

    def reached_limit(self) -> bool:
        """Return whether the current packed batch exactly reached a limit."""
        if not self.use_packed_sequence_sampling:
            raise RuntimeError("reached_limit() is only valid for packed sequence sampling")
        if self._internal.max_examples is not None and self._internal.num_examples >= self._internal.max_examples:
            return True
        if self.batch_output_tokens is not None and self._internal.current_output >= self.batch_output_tokens:
            return True
        return self._internal.batch_tokens is not None and self._internal.current >= self._internal.batch_tokens

    def measure_output_length(self, example: Any) -> int:
        """Count the output tokens of one example for the ``batch_output_tokens`` cap.

        Args:
            example: a cut tokenized with a prompt format, which contributes its ``answer_ids``;
                a cut tokenized without one, whose supervisions contribute their ``tokens``;
                or a prompt-formatted text example, which contributes its answer length.

        Returns:
            The output token count.

        Raises:
            ValueError: for an untokenized example, since the cap cannot be enforced without the tokens.
        """
        if isinstance(example, Cut):
            if example.has_custom("answer_ids"):
                return len(example.answer_ids)
            if any(s.has_custom("tokens") for s in example.supervisions):
                return sum(len(s.tokens) for s in example.supervisions if s.has_custom("tokens"))
            raise ValueError(
                f"batch_output_tokens needs tokenized examples, but cut {example.id!r} has neither answer_ids "
                "(a tokenizer with prompt_format) nor supervision tokens (a tokenizer with pretokenize=True)."
            )
        if isinstance(example, Formattable):
            length = measure_formattable_length(example, "output", audio_token_estimator=self.audio_token_estimator)
            if length is None:
                raise ValueError(
                    f"batch_output_tokens needs the output length of every example, "
                    f"but a {type(example).__name__} example has none."
                )
            return int(length)
        raise RuntimeError(f"Unsupported example type: {type(example)}")

    def measure_packing_length(self, example: Any) -> int:
        """Measure one example against the packed batch's effective token budget."""
        if not self.use_packed_sequence_sampling:
            raise RuntimeError("measure_packing_length() is only valid for packed sequence sampling")
        return self._internal.budget_length(self.measure_length(example))

    def reset(self) -> None:
        self._internal.reset()
        self._active_bucket = None
        self._internal.max_examples = self.batch_size

    def measure_length(self, example: Any) -> float:
        if isinstance(example, Cut):
            audio_len_in_tokens = self._measure_audio(example)
            if self.measure_total_length:
                # Total length of a Cut (audio+text example) is counted as the sum of:
                # * num_tokens in each supervision segment ("utterance") in the Cut
                # * num_frames of audio (frame=token) given a token-equivalent-duration (basically a frame shift)
                text_tokens = 0
                for s in example.supervisions:
                    if s.has_custom("tokens"):
                        text_tokens += len(s.tokens)
                return audio_len_in_tokens + text_tokens
            else:
                return audio_len_in_tokens
        elif isinstance(example, Formattable):
            try:
                if (
                    self.use_packed_sequence_sampling
                    and isinstance(example, NeMoMultimodalConversation)
                    and example.has_audio_turns
                    and self.audio_token_estimator is None
                ):
                    raise ValueError(
                        "Exact packed sequence sampling with audio requires audio_token_estimator metadata that "
                        "matches the model's preprocessor, subsampling, and encoder chunking configuration. "
                        "token_equivalent_duration is only an approximation and cannot enforce a hard model-token cap."
                    )
                mode = "total" if self.measure_total_length else "input"
                return measure_formattable_length(
                    example,
                    mode,
                    audio_token_estimator=self.audio_token_estimator,
                )
            except (AttributeError, AssertionError) as e:
                raise RuntimeError(
                    "Couldn't determine the length of a text example; "
                    "have you provided both prompt_format and tokenizer when instantiating the dataloader?"
                ) from e
        raise RuntimeError(f"Unsupported example type: {type(example)}")

    def _measure_audio(self, example: Cut) -> int:
        if self.audio_token_estimator is not None:
            return self.audio_token_estimator.estimate_cut(example)
        if self.use_packed_sequence_sampling:
            raise ValueError(
                "Exact packed sequence sampling with audio requires audio_token_estimator metadata that matches "
                "the model's preprocessor, subsampling, and encoder chunking configuration. "
                "token_equivalent_duration is only an approximation and cannot enforce a hard model-token cap."
            )
        return math.ceil(example.duration / self.token_equivalent_duration)


@dataclass
class PackedTokenConstraint(SamplingConstraint):
    """Token constraint for batches that remain packed through the model.

    Generic TokenConstraint budgets padded work as num_examples times the
    longest example. For THD/packed execution, useful work and activation
    storage instead scale with the sum of per-example lengths. ``batch_tokens``
    remains a hard raw-token cap, while the optional example-count and
    quadratic-compute limits preserve the public ``batch_size`` and
    ``quadratic_factor`` configuration semantics. Candidate-aware batching
    enforces all configured limits; the current mean remains only as an
    end-of-stream fullness heuristic for drop-last behavior.
    """

    batch_tokens: int | None = None
    max_examples: int | None = None
    current: int = 0
    num_examples: int = 0
    quadratic_length: float | None = None
    # a second cap over the examples' ``num_output_tokens``, see MultimodalSamplingConstraint.batch_output_tokens
    batch_output_tokens: int | None = None
    current_output: int = 0

    def __post_init__(self) -> None:
        if self.batch_tokens is not None and self.batch_tokens <= 0:
            raise ValueError(f"batch_tokens must be positive or null (got {self.batch_tokens})")
        if self.batch_output_tokens is not None and self.batch_output_tokens <= 0:
            raise ValueError(f"batch_output_tokens must be positive or null (got {self.batch_output_tokens})")
        if self.max_examples is not None and self.max_examples <= 0:
            raise ValueError(f"batch_size must be positive or null (got {self.max_examples})")
        if self.quadratic_length is not None and self.quadratic_length <= 0:
            raise ValueError(f"quadratic_factor must be positive or null (got {self.quadratic_length})")

    def budget_length(self, size: float) -> int:
        """Return the conservative integral cost used by exact subset packing."""
        if self.quadratic_length is None:
            return math.ceil(size)
        return math.ceil(size + size**2 / self.quadratic_length)

    def add(self, example: Any) -> None:
        self.current += self.budget_length(self.measure_length(example))
        if self.batch_output_tokens is not None:
            self.current_output += int(example.num_output_tokens)
        self.num_examples += 1

    def exceeded(self) -> bool:
        if self.max_examples is not None and self.num_examples > self.max_examples:
            return True
        if self.batch_output_tokens is not None and self.current_output > self.batch_output_tokens:
            return True
        return self.batch_tokens is not None and self.current > self.batch_tokens

    def close_to_exceeding(self) -> bool:
        if self.max_examples is not None and self.num_examples >= self.max_examples:
            return True
        if self.num_examples == 0:
            return False
        if self.batch_output_tokens is not None:
            mean_output = self.current_output / self.num_examples
            if self.current_output + mean_output > self.batch_output_tokens:
                return True
        if self.batch_tokens is None:
            return False
        mean_length = self.current / self.num_examples
        return self.current + mean_length > self.batch_tokens

    def reset(self) -> None:
        self.current = 0
        self.current_output = 0
        self.num_examples = 0

    def measure_length(self, example: Any) -> float:
        return example.num_tokens


@dataclass
class FixedBucketBatchSizeConstraint2D(FixedBucketBatchSizeConstraint):
    """
    Sampling strategy that customizes Lhotse samplers to support 2D bucket selection (it also supports 1D).
    It is intended only for audio examples (i.e., Lhotse Cut objects).

    When ``strict_2d`` is set, we only consider sub-buckets for a single bucket that is the best match.
    When set to ``False``, we'll promote an example to buckets with larger 1st dim if they can accommodate the 2nd dim.

    When ``max_ratio`` is set, it discards the examples that exceed a specific output-to-input length ratio.
    ``max_ratio`` must be a list with the same length as the number of buckets.
    ``max_ratio`` is only applied when ``strict_2d`` is set to ``True``.
    """

    strict_2d: bool = True
    max_ratio: list[float] | None = None

    def __post_init__(self):
        if isinstance(self.max_seq_len_buckets[0], Sequence):
            self.max_seq_len_buckets = np.asarray(self.max_seq_len_buckets)
        if self.max_ratio is not None:
            assert isinstance(self.max_ratio, Sequence), f"self.max_ratio must be a list, but we got: {self.max_ratio}"
            assert len(self.max_ratio) == len(
                self.max_seq_len_buckets
            ), f"{len(self.max_ratio)=} != {len(self.max_seq_len_buckets)=}"

    @property
    def bucketing_2d_enabled(self) -> bool:
        return isinstance(self.max_seq_len_buckets, np.ndarray)

    def measure_length(self, example: Cut) -> tuple[float, float] | float:
        if self.bucketing_2d_enabled:
            return example.duration, _measure_tokens(example)
        else:
            return example.duration

    def select_bucket(self, buckets: Any, example: Any = None, example_len: Any = None) -> int:
        if example_len is None:
            example_len = self.measure_length(example)
        return find_smallest_bucket(
            self.max_seq_len_buckets,
            example_len,
            strict=self.strict_2d,
            max_ratio=self.max_ratio,
        )


def find_smallest_bucket(
    buckets: np.ndarray,
    example_lens: float | Sequence[float],
    strict: bool = True,
    max_ratio: Sequence[float] | None = None,
) -> int | None:
    """
    Find the smallest bucket that fits a given example.
    Each bucket and ``example_lens`` are floats (1-D bucketing)
    or tuples of (dim0, dim1, dim2, ...) (N-D bucketing, typically 2-D).
    Assumes the buckets have been sorted ascendingly.
    Returns a tuple of (smallest_bin, bin_idx), or (None, None) if no bucket fits the example.
    """
    # 1D bucketing - binary search.
    if isinstance(example_lens, (float, int)):  # 1-D
        idx = bisect_left(buckets, example_lens)
        if idx == len(buckets):
            return None
        return idx

    # 2D bucketing 'strict' mode: only consider sub-buckets for the specific bucket that matches this example.
    # E.g. for buckets = [(10, 5), (10, 10), (20, 12), (20, 18)]
    #      and example_lens = (8, 11)
    #      we will return None because we only consider the first two buckets based on dim0 (=8).
    if strict:
        # Find the first 2D bucket that accepts this example
        dim0_begin = bisect_left(buckets[:, 0], example_lens[0])
        if dim0_begin == buckets.shape[0]:
            return None
        # Find the last 2D bucket that accepts this example
        dim0_end = dim0_begin
        while dim0_end < buckets.shape[0] and buckets[dim0_end, 0] == buckets[dim0_begin, 0]:
            dim0_end += 1
        # Find the smallest 2D bucket in this range that accepts this example
        dim1_begin = bisect_left(buckets[dim0_begin:dim0_end, 1], example_lens[1])
        if dim1_begin == dim0_end - dim0_begin:
            return None
        fit_idx = dim0_begin + dim1_begin
        # Apply max_ratio (token-per-second/token-per-token) filtering if requested
        if max_ratio is not None and example_lens[1] / example_lens[0] > max_ratio[fit_idx]:
            return None
        return fit_idx

    # 2D bucketing 'lenient' mode - linear search (as 2nd dim may not be growing monotonically).
    # E.g. for buckets = [(10, 5), (10, 10), (20, 12), (20, 18)]
    #      and example_lens = (8, 11)
    #      we will return bucket_idx=2 because (20, 12) fits (8, 11) at the cost of more padding.
    does_fit = np.all(np.asarray(example_lens) <= buckets, axis=1)
    min_fit_idx = np.argmax(does_fit)
    if min_fit_idx or does_fit[min_fit_idx]:
        return min_fit_idx.item()
    else:
        return None


@dataclass
class MultimodalFixedBucketBatchSizeConstraint2D(FixedBucketBatchSizeConstraint2D):
    """
    Sampling strategy that customizes Lhotse samplers to support both multimodal sampling and 2D bucket selection.
    It combines the capabilities of :class:`FixedBucketBatchSizeConstraint2D` and :class:`MultimodalSamplingConstraint`
    """

    # How many seconds of audio is a text token worth; balances audio to text ratio in a mini-batch.
    # Generally set this to frame_shift * total_subsampling_factor of your audio encoder.
    token_equivalent_duration: float | None = None

    # Optional sample-exact audio length estimator. Bucketing remains backward
    # compatible with token_equivalent_duration when this is unset.
    audio_token_estimator: AudioTokenEstimator | None = None

    # When False (default), we only consider the input part of the example to determine its length,
    # e.g. for a Cut that means its audio duration converted to tokens, for text that means len(context_ids), etc.
    # When True, we consider the sum of input and output lengths together (useful mostly for decoder-only models).
    measure_total_length: bool = False

    def measure_length(self, example: Any) -> float | tuple[float, float]:
        if isinstance(example, Cut):
            # Total length of a Cut (audio+text example) is counted as the sum of:
            # * num_tokens in each supervision segment ("utterance") in the Cut
            # * num_frames of audio (frame=token) given a token-equivalent-duration (basically a frame shift)
            audio_len_in_tokens = (
                self.audio_token_estimator.estimate_cut(example)
                if self.audio_token_estimator is not None
                else math.ceil(example.duration / self.token_equivalent_duration)
            )
            text_tokens = _measure_tokens(example)

            if self.bucketing_2d_enabled:
                return audio_len_in_tokens, text_tokens

            else:
                if self.measure_total_length:
                    return audio_len_in_tokens + text_tokens
                else:
                    return audio_len_in_tokens

        elif isinstance(example, Formattable):
            if self.bucketing_2d_enabled:
                return (
                    measure_formattable_length(
                        example,
                        "input",
                        audio_token_estimator=self.audio_token_estimator,
                    ),
                    measure_formattable_length(
                        example,
                        "output",
                        audio_token_estimator=self.audio_token_estimator,
                    ),
                )
            else:
                return measure_formattable_length(
                    example,
                    "total" if self.measure_total_length else "input",
                    audio_token_estimator=self.audio_token_estimator,
                )

        raise RuntimeError(f"Unsupported example type: {type(example)}")


class DurationFilter:
    """
    Callable, returns ``True`` if a cut's duration is in range [d_min, d_max] and ``False`` otherwise.
    Acts as a pass-through for objects of other type than Cut.
    """

    def __init__(self, d_min: float | None, d_max: float | None) -> None:
        self.d_min = ifnone(d_min, -1)
        self.d_max = ifnone(d_max, float("inf"))

    def __call__(self, example) -> bool:
        if isinstance(example, Cut):
            return self.d_min <= example.duration <= self.d_max
        elif isinstance(example, NeMoMultimodalConversation):
            if example.is_text_only:
                return True  # does not apply to text
            tot_dur = sum(c.duration for c in example.list_cuts())
            return self.d_min <= tot_dur <= self.d_max
        else:
            return True  # does not apply to text etc.


class ValidationStatusFilter:
    """
    Callable, returns ``True`` if a cut's validation status is equal to keep and ``False`` otherwise.
    Acts as a pass-through for objects of other type than Cut.
    """

    def __init__(self, keep: str = "pass") -> None:
        self.keep = keep

    def __call__(self, example) -> bool:
        if (
            isinstance(example, MonoCut)
            and example.has_custom("validation_status")
            and example.validation_status != self.keep
        ):
            return False
        else:
            return True


_MISSING = object()

_CUSTOM_FIELD_OPERATORS = {
    "eq": operator.eq,
    "neq": operator.ne,
    "gt": operator.gt,
    "ge": operator.ge,
    "lt": operator.lt,
    "le": operator.le,
    "in": lambda value, choices: value in choices,
}
_CUSTOM_FIELD_ORDER_OPERATORS = ("gt", "ge", "lt", "le")


def _is_custom_field_scalar(value: Any) -> bool:
    # NaN equals nothing and orders with nothing, so no cut that has the field could meet the condition.
    return isinstance(value, (bool, int, float, str)) and not (isinstance(value, float) and math.isnan(value))


class CustomFieldFilter:
    """
    Callable, returns ``True`` if the custom fields of an example meet all given conditions and ``False`` otherwise.
    Applies to cuts and to the text and conversation examples, which carry custom fields the same way,
    and acts as a pass-through for objects that cannot carry custom fields.

    Compared to the ``_skipme`` key of a NeMo manifest row, which makes the reader drop the row before a cut is built:
    this filter selects in the config and leaves the manifests unchanged, for any source type,
    but it sees the cut after the reader built it, so the reader's work for a rejected example is spent.
    :class:`ValidationStatusFilter` applies the same equality rule to the fixed field ``validation_status``,
    but to mono cuts only, and the dataloader applies it later, after padding, so the two can select differently.

    Args:
        conditions: maps the name of a custom field (a key of ``example.custom``) to its condition.
            A condition is a mapping of operators to operands, all of which must hold:
            ``eq`` and ``neq`` (a bool, a number or a string), ``gt``, ``ge``, ``lt`` and ``le`` (a number),
            ``in`` (a list of bools, numbers or strings),
            and optionally ``keep_if_missing`` (default ``True``), whether an example without the field passes.
            A bool, a number or a string in place of the mapping stands for ``{"eq": value}``.
            A value that is not a number fails ``gt``, ``ge``, ``lt`` and ``le``,
            and a value that is not a bool, a number, a string or ``None`` (a list, say) fails every operator.
            ``None`` or an empty mapping disables the filter.

    Example::

        >>> keep = CustomFieldFilter({"verified": True, "snr": {"gt": 5.0, "le": 10.5}, "quality": {"in": ["high"]}})
        >>> cuts = cuts.filter(keep)
    """

    def __init__(self, conditions: Mapping[str, Any] | None) -> None:
        conditions = ifnone(conditions, {})
        if not isinstance(conditions, Mapping):
            raise ValueError(f"custom_field_filter must map field names to conditions, got {conditions!r}.")
        self.conditions = [self._parse_condition(name, condition) for name, condition in conditions.items()]

    @staticmethod
    def _parse_condition(name: Any, condition: Any) -> tuple[str, bool, list[tuple[str, Any]]]:
        if not isinstance(name, str) or not name:
            raise ValueError(f"custom_field_filter: a field name must be a non-empty string, got {name!r}.")
        prefix = f"custom_field_filter: the condition for field {name!r}"
        if name == "keep_if_missing" and isinstance(condition, bool):
            raise ValueError(
                "custom_field_filter: keep_if_missing is set per field, inside the condition of the field, "
                "e.g. {snr: {gt: 5.0, keep_if_missing: false}}."
            )
        if _is_custom_field_scalar(condition):
            return name, True, [("eq", condition)]
        if not isinstance(condition, Mapping) or len(condition) == 0:
            raise ValueError(
                f"{prefix} must be a bool, a number or a string (the value to keep), "
                f"or a non-empty mapping of operators ({', '.join(_CUSTOM_FIELD_OPERATORS)}) to operands, "
                f"optionally with keep_if_missing, got {condition!r}."
            )
        keep_if_missing = True
        checks = []
        for key, operand in condition.items():
            if key == "keep_if_missing":
                if not isinstance(operand, bool):
                    raise ValueError(f"{prefix}: keep_if_missing must be a bool, got {operand!r}.")
                keep_if_missing = operand
            elif key not in _CUSTOM_FIELD_OPERATORS:
                raise ValueError(
                    f"{prefix} has the unknown key {key!r}, "
                    f"expected one of {', '.join(_CUSTOM_FIELD_OPERATORS)}, keep_if_missing."
                )
            elif key == "in":
                if isinstance(operand, str) or not isinstance(operand, Sequence) or len(operand) == 0:
                    raise ValueError(f"{prefix}: the operand of 'in' must be a non-empty list, got {operand!r}.")
                operand = tuple(operand)
                if not all(_is_custom_field_scalar(choice) for choice in operand):
                    raise ValueError(
                        f"{prefix}: the operand of 'in' must hold bools, numbers or strings, got {operand!r}."
                    )
                checks.append((key, operand))
            elif key in _CUSTOM_FIELD_ORDER_OPERATORS:
                if isinstance(operand, (bool, str)) or not _is_custom_field_scalar(operand):
                    raise ValueError(f"{prefix}: the operand of {key!r} must be a number, got {operand!r}.")
                checks.append((key, operand))
            else:
                if not _is_custom_field_scalar(operand):
                    raise ValueError(
                        f"{prefix}: the operand of {key!r} must be a bool, a number or a string, got {operand!r}."
                    )
                checks.append((key, operand))
        return name, keep_if_missing, checks

    def __call__(self, example) -> bool:
        if isinstance(example, MixedCut):
            # As attribute access on a mixed cut resolves a custom field: the first unmuted data track that has it.
            # The merged `cut.custom` mapping differs: there a later track overrides an earlier one.
            customs = [
                track.cut.custom
                for track in example.tracks
                if isinstance(track.cut, CustomFieldMixin) and not track.mute
            ]
        elif isinstance(example, CustomFieldMixin):
            customs = [example.custom]
        else:
            return True
        for name, keep_if_missing, checks in self.conditions:
            # Read the custom mapping itself: attribute access would return
            # the attribute of the cut for a field named like one (``id``, ``channel``).
            value = next((custom[name] for custom in customs if custom is not None and name in custom), _MISSING)
            if value is _MISSING:
                if not keep_if_missing:
                    return False
                continue
            for key, operand in checks:
                if key in _CUSTOM_FIELD_ORDER_OPERATORS:
                    # Only a number orders with the numeric operand, not None or a string.
                    if not isinstance(value, (Real, np.bool_)):
                        return False
                elif value is not None and not isinstance(value, (Real, np.bool_, str)):
                    # A list, a mapping or an array equals no operand.
                    return False
                if not _CUSTOM_FIELD_OPERATORS[key](value, operand):
                    return False
        return True


class EmptyTextFilter:
    """Reject audio cuts with missing or non-string transcripts.

    Check every supervision, including user turns. Empty and whitespace-only
    strings are valid: multiturn non-speech events may have no spoken words.
    Non-null normalized text must also be a string; null normalized text uses
    the raw-text fallback. Non-audio examples pass through.
    """

    def __call__(self, example) -> bool:
        if not isinstance(example, Cut):
            return True
        if not example.supervisions:
            return False
        for supervision in example.supervisions:
            if not isinstance(supervision.text, str):
                return False
            normalized = getattr(supervision, "normalized_text", None)
            if normalized is not None and not isinstance(normalized, str):
                return False
        return True


class SupervisionCustomFilter:
    """Check configured custom-field values on the first supervision, skipping missing fields.

    Values must be scalars with exactly matching types: bool values do not match
    integers or strings. Non-audio examples and cuts without supervisions pass
    through. A null or empty ``supervision_filters`` mapping disables filtering.
    """

    def __init__(self, required: Mapping | None = None):
        if required is None:
            required = {}
        if not isinstance(required, Mapping) or any(
            not isinstance(key, str) or type(value) not in (bool, int, float, str, type(None))
            for key, value in required.items()
        ):
            raise ValueError("supervision_filters must map string custom-field names to scalar values.")
        self.required = dict(required)

    def __call__(self, example) -> bool:
        if not self.required or not isinstance(example, Cut) or not example.supervisions:
            return True
        custom = example.supervisions[0].custom or {}
        return all(
            key not in custom or (type(custom[key]) is type(expected) and custom[key] == expected)
            for key, expected in self.required.items()
        )


class CERFilter:
    """
    Callable, returns ``True`` if a cut's CER is less than max_cer and ``False`` otherwise.
    Acts as a pass-through for objects of other type than Cut.
    """

    def __init__(self, max_cer: float | None) -> None:
        self.max_cer = ifnone(max_cer, float("inf"))

    def __call__(self, example) -> bool:
        if (
            isinstance(example, MonoCut)
            and len(example.supervisions) > 0
            and example.supervisions[0].has_custom("cer")
        ):
            return example.supervisions[0].cer <= self.max_cer
        else:
            return True


class SpeakerFilter:
    """
    Callable, returns ``False`` if any supervision in a cut belongs to an excluded speaker.
    Checks configured supervision attributes/custom fields.
    Acts as a pass-through for objects of other type than Cut.
    """

    def __init__(
        self,
        excluded_speaker_ids: Sequence[str] | None = None,
        speaker_fields: Sequence[str] = None,
    ) -> None:
        self.excluded_speaker_ids = set(ifnone(excluded_speaker_ids, ()))
        self.enabled = len(self.excluded_speaker_ids) > 0
        if self.enabled and speaker_fields is None:
            raise ValueError(
                "SpeakerFilter requires speaker_fields when excluded_speaker_ids is set. "
                "Example: speaker_filter_fields=[speaker_id]"
            )
        self.speaker_fields = tuple(ifnone(speaker_fields, ()))

    def __call__(self, example) -> bool:
        if not self.enabled or not isinstance(example, Cut):
            return True

        excluded_speaker_ids = self.excluded_speaker_ids

        for supervision in example.supervisions:
            for field in self.speaker_fields:
                if supervision.has_custom(field):
                    speaker_id = getattr(supervision, field)
                else:
                    speaker_id = getattr(supervision, field, None)

                # Support the TTS speaker ID format:
                # | Language:en Dataset:<dataset_name> Speaker:<speaker_id> |
                if isinstance(speaker_id, str) and "Speaker:" in speaker_id:
                    speaker_id = speaker_id.rsplit("Speaker:", maxsplit=1)[-1].split("|", maxsplit=1)[0].strip()

                if speaker_id in excluded_speaker_ids:
                    return False
        return True


class ContextSpeakerSimilarityFilter:
    """
    Callable, returns ``True`` if a cut's context speaker similarity is greater than min_context_speaker_similarity and ``False`` otherwise.
    Acts as a pass-through for objects of other type than Cut.
    """

    def __init__(self, min_context_speaker_similarity: float | None) -> None:
        self.min_context_speaker_similarity = ifnone(min_context_speaker_similarity, -1)

    def __call__(self, example) -> bool:
        if (
            isinstance(example, MonoCut)
            and len(example.supervisions) > 0
            and example.supervisions[0].has_custom("context_speaker_similarity")
            and example.supervisions[0].context_speaker_similarity is not None
        ):
            return example.supervisions[0].context_speaker_similarity >= self.min_context_speaker_similarity
        else:
            return True


class TokenCountFilter:
    """
    Callable, returns ``True`` if an example's number of tokens is in range [t_min, t_max] and ``False`` otherwise.

    It is only applicable to data types that derive from class ``Formattable`` and lhotse ``Cut`` objects.
    Acts as a passthrough for Cuts.
    Raises exception if a non-Formattable and non-Cut data are provided.

    The ``measure_total_length`` option allows to select whether we should filter on context_ids length (=False)
    or input_ids length (=True).
    The difference is that for decoder-only models, we collapse input and output into a single sequence,
    so we should measure the example length using input_ids (measure_total_length=True).
    However, for models which have separate inputs and outputs such as encoder-decoder models,
    we want to measure the input lengths only here (measure_total_length=False),
    and enable ``TokenPerTokenFilter`` for additional filtering on the output sequence length.
    """

    def __init__(
        self,
        t_min: float | None,
        t_max: float | None,
        measure_total_length: bool,
        audio_token_estimator: AudioTokenEstimator | None = None,
    ) -> None:
        self.t_min = ifnone(t_min, -1)
        self.t_max = ifnone(t_max, float("inf"))
        self.measure_total_length = measure_total_length
        self.audio_token_estimator = audio_token_estimator
        self.enabled = self.t_min > 0 or self.t_max < float("inf")

    def __call__(self, example) -> bool:
        if not self.enabled or isinstance(example, Cut):
            return True  # does not apply to Cuts
        assert isinstance(example, Formattable), (
            f"TokenCountFilter can only be applied to data examples that derive Formattable class. "
            f"Formattable objects define properties input_length, output_length, and total_length that "
            f"allow us to select the right sequence length for filtering. We got: {example}"
        )
        try:
            length = measure_formattable_length(
                example,
                "total" if self.measure_total_length else "input",
                audio_token_estimator=self.audio_token_estimator,
            )
        except (AttributeError, AssertionError) as e:
            raise RuntimeError(
                f"Cannot measure token count for example: {example} "
                f"-- did you forget to apply prompt formatting? If instantiating Lhotse dataloader, "
                f"make sure you provided 'prompt_format' option and passed the tokenizer."
            ) from e
        return self.t_min <= length <= self.t_max


class TokenPerSecondFilter:
    """
    Callable, returns ``True`` if a cut's num_tokens (sum of len(tokens) for each supervision)
    is in range [tps_min, tps_max] and ``False`` otherwise.
    Acts as a pass-through for objects of other type than Cut.
    """

    def __init__(self, tps_min: float | None, tps_max: float | None) -> None:
        self.tps_min = ifnone(tps_min, -1)
        if isinstance(tps_max, Sequence):
            tps_max = float("inf")  # filtering handled in bucketing filter
        self.tps_max = ifnone(tps_max, float("inf"))
        assert tps_min <= tps_max, f"{tps_min=} {tps_max=}"
        self.enabled = tps_min > 0 or tps_max < float("inf")

    def __call__(self, example) -> bool:
        if not isinstance(example, Cut) or not self.enabled:
            return True  # pass-through for non-audio examples.
        tps = _measure_tps(example)
        return self.tps_min <= tps <= self.tps_max


class TokenPerTokenFilter:
    """
    Callable, returns ``True`` if a cut's num_tokens (sum of len(tokens) for each supervision)
    is in range [tps_min, tps_max] and ``False`` otherwise.
    Acts as a pass-through for audio examples (Cuts).
    """

    def __init__(self, tpt_min: float | None, tpt_max: float | None) -> None:
        self.tpt_min = ifnone(tpt_min, -1)
        if isinstance(tpt_max, Sequence):
            tpt_max = float("inf")  # filtering handled in bucketing filter
        self.tpt_max = ifnone(tpt_max, float("inf"))
        assert tpt_min <= tpt_max, f"{tpt_min=} {tpt_max=}"
        self.enabled = tpt_min > 0 or tpt_max < float("inf")

    def __call__(self, example) -> bool:
        if isinstance(example, Cut) or not self.enabled:
            return True  # pass-through for non-text examples.
        tpt = example.answer_ids.shape[0] / example.context_ids.shape[0]
        return self.tpt_min <= tpt <= self.tpt_max


class DurationTokenBinsFilter:
    """
    Callable, returns ``True`` if a cut fits one of the ``(max duration, max tokens)`` bins and ``False`` otherwise.
    The rule is the one of strict 2D bucketing, applied without bucketing:
    the bins with the smallest maximum duration that covers the cut's duration are the candidates,
    and the cut is kept if its number of tokens fits one of them.
    Acts as a pass-through for objects of other type than Cut.

    Args:
        bins: the ``(max duration in seconds, max number of tokens)`` pairs, sorted ascendingly,
            in the format of two-dimensional ``bucket_duration_bins`` for audio.
        max_tps: optional maximum number of tokens per second for every bin, as strict 2D bucketing applies it:
            a cut above the limit of the smallest bin that fits it is discarded.
    """

    def __init__(self, bins: Sequence[Sequence[float]], max_tps: Sequence[float] | None = None) -> None:
        try:
            pairs = [tuple(bin_) for bin_ in bins]
        except TypeError:
            pairs = []
        is_valid = bool(pairs) and all(
            len(pair) == 2
            and all(isinstance(bound, Real) and not isinstance(bound, bool) and math.isfinite(bound) for bound in pair)
            and pair[0] > 0
            and pair[1] >= 0
            for pair in pairs
        )
        if not is_valid or pairs != sorted(pairs):
            raise ValueError(
                "filter_duration_bins must be a non-empty, ascendingly sorted list of [max_duration, max_tokens] pairs "
                f"of finite numbers with max_duration > 0 and max_tokens >= 0 (got {bins!r}); "
                "for a duration limit alone use max_duration"
            )
        if max_tps is not None and len(max_tps) != len(pairs):
            raise ValueError(
                "A max_tps list needs one value per bin of filter_duration_bins "
                f"(got {len(max_tps)} values for {len(pairs)} bins)"
            )
        self.bins = np.asarray(pairs)
        self.max_tps = None if max_tps is None else list(max_tps)

    def __call__(self, example) -> bool:
        if not isinstance(example, Cut):
            return True  # pass-through for examples other than cuts.
        example_lens = (example.duration, _measure_tokens(example))
        return find_smallest_bucket(self.bins, example_lens, strict=True, max_ratio=self.max_tps) is not None


class BucketingFilter:
    """
    Filters out examples that did not fit into any of the buckets.
    Intended mainly for 2D bucketing. This filter is only active when
    the constraint passed to it is of type ``FixedBucketBatchSizeConstraint2D``,
    and is otherwise disabled.
    """

    def __init__(self, sampling_constraint: SamplingConstraint) -> None:
        self.constraint = sampling_constraint
        self.buckets = getattr(
            self.constraint,
            "max_seq_len_buckets",
            getattr(self.constraint, "bucket_duration_bins", None),
        )
        self.enabled = isinstance(self.constraint, FixedBucketBatchSizeConstraint2D) or self.buckets is not None

    def __call__(self, example) -> bool:
        if not self.enabled:
            return True
        bucket_idx = self.constraint.select_bucket(self.buckets, example)
        return bucket_idx is not None and bucket_idx < len(self.buckets)


def _measure_tokens(cut: Cut) -> int:
    if hasattr(cut, "input_ids"):
        return len(cut.input_ids)  # tokenized with prompt formatter
    supervisions_with_tokens = [s for s in cut.supervisions if hasattr(s, "tokens")]
    assert len(supervisions_with_tokens) > 0, (
        "Cannot measure the number of tokens with untokenized supervisions. "
        "Did you forget to provide the tokenizer argument to get_lhotse_dataloader_from_config() method?"
    )
    return sum(len(s.tokens) for s in supervisions_with_tokens)


def _measure_tps(cut: Cut) -> float:
    num_tokens = _measure_tokens(cut)
    return num_tokens / cut.duration
