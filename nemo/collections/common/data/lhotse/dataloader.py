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
import os
import random
import warnings
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from typing import Any, List, Optional, Sequence, Tuple, Union

import lhotse
import numpy as np
import torch
from lhotse import CutSet, RecordingSet
from lhotse.augmentation import AudioTransform
from lhotse.cut import Cut, MixedCut, MonoCut, PaddingCut
from lhotse.dataset import (
    ClippingTransform,
    Compress,
    CutConcatenate,
    DynamicBucketingSampler,
    DynamicCutSampler,
    LowpassUsingResampling,
    ReverbWithImpulseResponse,
    RoundRobinSampler,
    ZipSampler,
    make_worker_init_fn,
)
from lhotse.dataset.dataloading import resolve_seed
from lhotse.dataset.sampling.base import CutSampler, SamplingConstraint, TimeConstraint, has_graph_restorable_sources
from lhotse.lazy import (
    IteratorNode,
    LazyFlattener,
    LazyInfiniteApproximateMultiplexer,
    LazyIteratorMultiplexer,
    supports_graph_restore,
)
from lhotse.utils import fastcopy, fix_random_seed
from omegaconf import DictConfig, OmegaConf

from nemo.collections.common.data.lhotse.audio_loading import configure_dataset_audio_loading
from nemo.collections.common.data.lhotse.audio_token_estimator import AudioTokenEstimator
from nemo.collections.common.data.lhotse.cutset import (
    IncompleteConfigError,
    guess_parse_cutset,
    read_cutset_from_config,
)
from nemo.collections.common.data.lhotse.finite_loader import FiniteDataLoader, validate_finite_config
from nemo.collections.common.data.lhotse.packed_sequence_sampler import (
    PackedSequenceDynamicBucketingSampler,
    PackedSequenceDynamicCutSampler,
)
from nemo.collections.common.data.lhotse.sampling import (
    BucketingFilter,
    CERFilter,
    ContextSpeakerSimilarityFilter,
    CustomFieldFilter,
    DurationFilter,
    DurationTokenBinsFilter,
    FixedBucketBatchSizeConstraint2D,
    MultimodalFixedBucketBatchSizeConstraint2D,
    MultimodalSamplingConstraint,
    SpeakerFilter,
    TokenCountFilter,
    TokenPerSecondFilter,
    TokenPerTokenFilter,
    ValidationStatusFilter,
)
from nemo.collections.common.data.lhotse.stateful_rng import (
    StatefulIterableDatasetWrapper,
    configure_dataset_checkpointed_rng,
)
from nemo.collections.common.data.prompt_fn import apply_prompt_format_fn
from nemo.collections.common.prompts import PromptFormatter
from nemo.collections.common.tokenizers.aggregate_tokenizer import TokenizerWrapper
from nemo.utils import logging

# Candidates considered by packed best-fit batching when packing_buffer_size is unset.
# Smaller buffers find fewer exact fits and leave more of each token budget empty.
DEFAULT_PACKING_BUFFER_SIZE = 1024


@dataclass
class LhotseDataLoadingConfig:
    """
    Structured config used for OmegaConf schema validation.
    It's also a single source of truth for reading default option values.
    The options not supported anymore but present, e.g., in old configs,
    will be emitted in a DeprecationWarning and ignored.
    """

    # 1. Data inputs.
    #   a. "Classic" NeMo input path fields.
    input_cfg: Any = None  # TODO(pzelasko): typing
    manifest_filepath: Any = None  # str | list[list[str | float]] | None = None
    tarred_audio_filepaths: Any = None  # str | list[list[str]] | None = None
    #   b. Lhotse CutSet manifest / Lhotse Shar tar dir paths.
    cuts_path: str | None = None
    shar_path: Any = None  # str | list[str | tuple[str, float | int]] | None = None
    #  Enable this to support dataloading from JSON manifests that reference subsets of audio tar files.
    skip_missing_manifest_entries: bool = False
    # Continue past unreadable, missing, or corrupted audio payloads. Disable for fail-fast diagnostics.
    # This is independent of skip_missing_manifest_entries, which only handles tar members absent from JSONL.
    fault_tolerant_audio_loading: bool = True
    tarred_random_access: bool = False  # deprecated, replaced by: skip_missing_manifest_entries
    # 2. Batch size.
    #   a. Existing NeMo options.
    batch_size: int | None = None
    #   b. Lhotse dynamic batch sizes.
    batch_duration: float | None = None
    quadratic_duration: float | None = None
    #   c. Lhotse bucketing.
    use_bucketing: bool = False
    bucket_batch_size: list[int] | None = None
    num_buckets: int = 30
    num_cuts_for_bins_estimate: int = 10000
    bucket_duration_bins: Any = None  # list[float] | list[list[float]] | None = None
    bucket_buffer_size: int = 10000
    # Number of candidates considered by packed best-fit batching, with or
    # without bucketing. This is independent of bucket_buffer_size, which caps
    # total occupancy across all buckets.
    # Explicit legacy shuffle_buffer_size values are copied here during schema
    # merge; otherwise packed sampling uses DEFAULT_PACKING_BUFFER_SIZE candidates.
    # Without bucketing, 0 or less disables the pool: each batch is then filled in reading order.
    packing_buffer_size: int | None = None
    packed_batch_balance_window: int = 1
    concurrent_bucketing: bool = True  # fetches data in a background thread
    bucketing_2d_strict_mode: bool = True  # reduces padding by discarding significant outliers
    #   d. Other Lhotse sampling options.
    # Reservoir size for ordinary (non-packed) dynamic sampling.
    shuffle_buffer_size: int | None = 10000
    drop_last: bool = False
    shard_seed: int | str = "trng"
    max_open_streams: int | None = None
    cuda_expandable_segments: bool = True
    # Temperature for re-weighting datasets. 1 is a neutral value. Lower temperature over-samples smaller datasets, and vice versa.
    # Can be a scalar (broadcast to all levels) or a list whose length must exactly match the input_cfg nesting depth.
    # A list length mismatch raises ValueError.
    reweight_temperature: Any = None  # float | int | list[float] | None = None
    # e. Multi-config related options.
    #    Setting multi_config=True will scan the config for keys with DictConfig values,
    #    create a separate sampler for each, and fuse the samplers according to sampler_fusion.
    multi_config: bool = False
    sampler_fusion: str = "round_robin"  # round_robin | randomized_round_robin | zip
    sampler_weights: dict[str, float] | None = None  # only applicable to randomized_round_robin

    # 2.1 Multimodal sampling override options
    pretokenize: bool = True  # should we apply tokenizer before data sampling
    prompt_format: str | None = None  # when provided, we'll apply the prompt in addition to the tokenizer
    use_multimodal_sampling: bool = False
    audio_locator_tag: str | None = None  # global audio placeholder token, propagates to datasets in input_cfg
    token_equivalent_duration: float | None = None
    # Sample-exact audio-to-model-token length arithmetic. When set, this
    # supersedes token_equivalent_duration for constraints and token filters.
    audio_token_estimator: Any = None
    batch_tokens: int | None = None
    # A second cap of a packed batch on its total output tokens
    # (the supervision tokens of cuts, the answer tokens of prompted examples), besides batch_tokens.
    # Packed sequence sampling only.
    batch_output_tokens: int | None = None
    # Use sum-of-lengths rather than padded batch-size-times-maximum accounting.
    # Enable this when the encoder consumes packed sequences.
    use_packed_sequence_sampling: bool = False
    quadratic_factor: float | None = None
    # Text pretraining data is usually very long, so we split it into smaller chunks.
    # When provided, the text tokens will be cut into windows of this size.
    cut_text_into_windows_tokens: int | None = None

    # 2.2 Filters on sequence lengths.
    #   * Speech input
    min_duration: float | None = -1
    max_duration: float | None = float("inf")
    min_tps: int = -1  # allowed tokens per second (audio-only)
    max_tps: Any = float("inf")  # float | list[float]
    # Keeps the cuts that fit one of these (max duration, max tokens) bins under the rule of strict 2D bucketing,
    # without bucketing by them; the format of two-dimensional bucket_duration_bins for audio.
    # A max_tps list is applied per bin as 2D bucketing applies it.
    filter_duration_bins: Any = None  # list[list[float]] | None = None
    #   * Text input
    min_tokens: int | None = None
    max_tokens: int | None = None
    # When true, combine context+answer lengths into a total length; otherwise report context length.
    # For 2D bucketing it's always false, as we report a tuple of (context_len, answer_len).
    measure_total_length: bool = True
    min_tpt: int = -1  # allowed tokens per token (text-only)
    max_tpt: Any = float("inf")  # float | list[float]

    # 2.3 Filters on CER and/or cosine speaker similarity of the context audio serving for TTS use cases.
    max_cer: float | None = float("inf")
    min_context_speaker_similarity: float | None = -1
    excluded_speaker_ids: Any = None
    speaker_filter_fields: list[str] | None = None

    # 2.4 Filters on validation status. If the validation status is not "pass", the cut will be filtered out.
    keep: str = "pass"

    # 2.5 Filter on custom fields of a cut (``cut.custom``; for NeMo manifests, the additional keys
    # of a row, plus the tags of input_cfg).
    # Maps a field name to its condition: a value to keep, e.g. {verified: true},
    # or operators with operands (eq, neq, gt, ge, lt, le, in), e.g. {snr: {gt: 5.0, le: 10.5}}.
    # A cut is kept when all conditions hold. A cut without the field is kept,
    # unless the condition sets keep_if_missing: false.
    # Unlike ``_skipme`` in a NeMo manifest row, which the reader applies before it builds the cut,
    # this selects per config and after the reader; see docs/source/dataloaders.rst for when to use which.
    custom_field_filter: dict[str, Any] | None = None

    # 3. Supported existing NeMo options.
    shuffle: bool = False
    sample_rate: int = 16000
    # Trusted source rate for lazy NeMo tarred rows that omit sampling_rate.
    # This is distinct from sample_rate, which is the model's target rate.
    input_sampling_rate: int | None = None
    seed: int | str = 0
    num_workers: int = 0
    # Number of batches each worker prefetches; None leaves PyTorch's default.
    prefetch_factor: int | None = None
    pin_memory: bool = False
    # Channel index, name of a custom cut field that holds the index, or 'average' to average all channels.
    # A custom field named 'average' takes precedence over averaging.
    # 'average' raises an error for cuts that mix multi-channel audio at a given SNR.
    channel_selector: int | str | None = None

    # 4. Optional Lhotse data augmentation.
    #   a. On-the-fly noise/audio mixing.
    noise_path: Any | None = (
        None  # str | dict where dict can have any of keys:
        # manifest_filepath, tarred_audio_filepaths, cuts_path, shar_path
    )
    noise_snr: tuple[float, float] = (10.0, 20.0)
    noise_mix_prob: float = 0.5
    #   b. On-the-fly 3-way speed perturbation.
    perturb_speed: bool = False
    #   c. Cut concatenation (glue together multiple utterances into a single one)
    concatenate_samples: bool = False
    concatenate_gap_seconds: float = 0.1
    concatenate_duration_factor: float = 1.0
    concatenate_merge_supervisions: bool = True
    db_norm: Optional[float] = -25.0  # from CodeSwitchingDataset
    #   d. On-the-fly cut truncation or window slicing
    #       I) truncate: select one chunk of a fixed duration for each cut
    truncate_duration: Optional[float] = None  # set this to enable
    truncate_offset_type: str = "random"  # "random" | "start" (fixed) | "end" (fixed, counted back)
    #       II) cut_into_windows: convert each cut to smaller cut using a sliding window
    #           (define hop for overlapping windows)
    cut_into_windows_duration: Optional[float] = None  # set this to enable
    cut_into_windows_hop: Optional[float] = None
    #       III) common options
    keep_excessive_supervisions: bool = (
        True  # when a cut is truncated in the middle of a supervision, should we keep them.
    )
    #   e. RIR augmentation (synthetic RIR if rir_path is None)
    #   at the moment supports only Lhotse recording manifests:
    #   e.g. https://github.com/lhotse-speech/lhotse/blob/master/lhotse/recipes/rir_noise.py
    rir_enabled: bool = False
    rir_path: str | None = None  # str, must point to a lhotse RecordingSet manifest
    rir_prob: float = 0.5
    #   f. Padding to a minimum duration. Examples shorter than this will be padded, others are unaffected.
    pad_min_duration: Optional[float] = None
    pad_direction: str = "right"  # "right" | "left" | "both" | "random"
    #   g. Bandwidth limitation via back-and-forth resampling
    lowpass_enabled: bool = False
    lowpass_frequencies_interval: Tuple[float, float] = (3500.0, 8000.0)
    lowpass_prob: float = 0.5
    #   h. Lossy compression augmentation (opus, mp3, vorbis, gsm)
    #   implemented via soundfile, so compression level is specified via number in [0.0, 1.0]
    #   0.0 denotes the highest bitrate and denotes the lowest bitrate for a given codec
    #   overall, parameters mirror lhotse interface
    compression_enabled: bool = False
    compression_prob: float = 0.5
    compression_level_interval: Tuple[float, float] = (0.8, 0.99)
    compression_codecs: Tuple[str] = ("opus",)
    compression_codec_weights: Optional[List[float]] = None
    compression_enable_for_custom_fields: bool = False
    #   i. Clipping/saturation augmentation
    clipping_enabled: bool = False
    clipping_gain_db: Tuple[float, float] = (0.0, 24.0)
    clipping_normalize: bool = True
    clipping_oversampling: Optional[int] = 2
    clipping_prob_hard: float = 0.5
    clipping_prob: float = 0.5

    # 5. Other Lhotse options.
    text_field: str = "text"  # key to read the transcript from
    lang_field: str = "lang"  # key to read the language tag from
    # Enables iteration of NeMo non-tarred manifests that don't have a "sampling_rate" key without performing any I/O.
    # Note that this will not allow actual dataloading; it's only for manifest iteration as Lhotse objects.
    metadata_only: bool = False
    # Forces the resulting CutSet to be finite, so that the iteration will end after a full single epoch.
    # Do not turn this on unless you're sure that you know what you're doing.
    # With weighted sampling, finite inputs can leave DP ranks with different step counts.
    force_finite: bool = False
    # Opt-in global epochs for indexed, packed multimodal blends. Source factors
    # are specified with repetitions on individual input_cfg entries.
    sampling_mode: str = "weighted"
    blend_windows_per_epoch: int = 100
    # The following two options may be used to override auto-detection of appropriate PyTorch dataset flavor
    #   for your data types. PyTorch DataLoader uses two objects to yield data: dataset and sampler.
    # *Map-dataset flavor.* There is one sampler per GPU that lives in the training loop process;
    #   it selects the examples to be prepared by map-dataset class.
    #   Each batch selection determined by the sampler is then passed by the dataloader
    #   to one of its worker processes to be processed by the dataset class.
    # *Iterable-dataset flavor.* Each dataloading worker has its own sampler replica instead;
    #   the sampler must have the logic for either data deduplication or unique order shuffling to avoid
    #   duplicated data across workers and GPUs. Lhotse relies on unique order shuffling.
    # The default settings are:
    # * use iterable dataset for tarred audio data.
    # * use iterable dataset for any text data.
    # * use map dataset for non-tarred audio data (we might change this in the future)
    force_map_dataset: bool = False
    force_iterable_dataset: bool = False
    # Force the dataloader to slice each data source.
    # This may improve sampling randomness for large-scale runs with many dataset sources and large shards
    # at the cost of some IO redundancy.
    # The slicing is achieved with a randomly-selected offset K used to skip the first K examples,
    # and reading them consecutively for ``slice_length`` iterations.
    # The first K examples will actually be read and then discarded, incurring the IO cost, due to
    # our support of object stores and gzipped files that generally don't have indexes of byte offsets per line.
    slice_length: Optional[int] = None
    # Read every source through its pre-built ``.idx`` index (O(1) random access, exact resume).
    # Cascades to nested ``input_cfg`` entries. ``False`` = stream.
    # ``None`` (unset) = ``True`` with ``use_stateful_dataloader``; otherwise auto-detected per source
    #   (a ``lhotse`` ``cuts_path`` uses its .idx if present, other types stream).
    indexed: Optional[bool] = None
    # When set, ``.idx`` sidecars are read from a mirror under this root that
    # preserves the data files' directory structure (URL schemes are stripped,
    # leading separators dropped). Use this to keep indexes on a fast local
    # disk while the data lives on shared / object storage. Cascades through
    # ``read_dataset_config`` to every nested ``input_cfg`` entry.
    indexes_root: Optional[str] = None
    # Root containing dataset-level .idxpack files. Individual outer input_cfg
    # entries declare ``index_pack`` relative to this directory and propagate
    # that pack to every nested leaf.
    index_pack_root: Optional[str] = None
    # Bounded number of source descriptors shared by all readers in one pack.
    index_pack_max_open_files: int = 32
    # Explicitly set on an owning input_cfg entry, normally relative to
    # index_pack_root. Declaring a pack is strict: missing packs are errors.
    index_pack: Optional[str] = None
    # One-based JSONL rows approved for deterministic exclusion from indexed
    # ShareGPT datasets. The line-set digest is computed over the canonical
    # compact JSON list plus a trailing newline. The audit digest binds the
    # exception to an external immutable approval artifact.
    excluded_manifest_lines: Any = None
    excluded_manifest_lines_sha256: Optional[str] = None
    approved_exclusion_audit_sha256: Optional[str] = None

    # When True, build the dataloader with ``torchdata.stateful_dataloader.StatefulDataLoader``
    # instead of ``torch.utils.data.DataLoader``. Combined with a checkpointable lhotse sampler
    # (DynamicBucketingSampler / DynamicCutSampler), this enables exact resume from the next batch
    # within the current epoch via the standard PyTorch state_dict / load_state_dict protocol.
    use_stateful_dataloader: bool = False


def resolve_excluded_speaker_ids(excluded_speaker_ids):
    """Normalize ``excluded_speaker_ids`` from a dataloader config for :class:`SpeakerFilter`.

    Training configs may specify held-out speakers inline or in an external YAML file when the
    exclusion list is large. This helper accepts those Hydra/OmegaConf forms and returns a plain
    list of speaker ID strings so training data can be filtered and test speakers are not leaked
    into the training set.

    Args:
        excluded_speaker_ids: Speaker IDs to exclude. May be ``None``, a list of strings, a path to
            a YAML file, or an OmegaConf/DictConfig value. If loading from YAML yields a dict, the
            value under the ``excluded_speaker_ids`` key is used.

    Returns:
        A list of speaker ID strings, or ``None`` if no exclusions are configured.
    """
    if excluded_speaker_ids is None:
        return None

    if isinstance(excluded_speaker_ids, str):
        excluded_speaker_ids = OmegaConf.load(excluded_speaker_ids)

    excluded_speaker_ids = OmegaConf.to_container(excluded_speaker_ids, resolve=True)

    if isinstance(excluded_speaker_ids, dict):
        excluded_speaker_ids = excluded_speaker_ids["excluded_speaker_ids"]

    return excluded_speaker_ids


def determine_use_iterable_dataset(use_iterable_dataset: bool, config: DictConfig) -> bool:
    """Determine whether to use iterable dataset for a given configuration."""
    assert not (
        config.force_map_dataset and config.force_iterable_dataset
    ), "Conflicting options: force_map_dataset=True and force_iterable_dataset=True"
    use_iterable_dataset = (use_iterable_dataset or config.force_iterable_dataset) and not config.force_map_dataset
    return use_iterable_dataset


def _build_dataloader(
    use_stateful_dataloader: bool,
    *,
    dp_rank: Optional[int] = None,
    dp_world_size: Optional[int] = None,
    dp_group: Optional[Any] = None,
    **kwargs,
) -> torch.utils.data.DataLoader:
    """
    Construct a DataLoader, optionally using ``torchdata.stateful_dataloader.StatefulDataLoader``
    so that resume picks up at the exact next batch via ``state_dict()`` / ``load_state_dict()``.

    A stateful loader is always wrapped in :class:`_PerRankStatefulDataLoader`
    (``dp_world_size=1`` by default). The wrapper all-gathers each rank's
    local state at save time and scatters back the right entry at load time,
    so Lightning's automatic ``FitLoop`` save-and-restore of
    ``CombinedLoader._state_dicts()`` doesn't broadcast rank-0's iterator
    state to every rank (which would corrupt per-shard partitioning — see
    the 2026-05-14 post-mortem). It also rejects a resume with a different ``num_workers``.
    """
    if use_stateful_dataloader:
        return _PerRankStatefulDataLoader(
            dp_rank=dp_rank if dp_rank is not None else 0,
            dp_world_size=dp_world_size if dp_world_size is not None else 1,
            dp_group=dp_group,
            **kwargs,
        )
    return torch.utils.data.DataLoader(**kwargs)


class _PerRankStatefulDataLoader:
    """``StatefulDataLoader`` whose ``state_dict`` is a per-rank list.

    Why this exists: Lightning's ``FitLoop`` saves dataloader state via
    ``CombinedLoader._state_dicts()`` → ``loader.state_dict()`` (collective
    across ranks but only rank 0's return value is persisted to meta.pt),
    then on resume calls ``loader.load_state_dict(state)`` on EVERY rank with
    that single rank-0-only state. Per-shard partitioning (``shard_id =
    dp_rank * num_workers + worker_id`` inside lhotse's
    ``PartitionedIndexedIterator``) then desynchronises — rank 28 worker 0
    loads rank 0 worker 0's ``shard_id=0`` while its own current shard_id is
    112, the iterator's first ``iterate()`` call raises ValueError, and the
    rest of the ranks get SIGTERMed via ``srun --kill-on-bad-exit=1``. (See
    ``agent-debug-workspace/0909-en-only-id2-4node-postfix/DIAGNOSIS_ORD_vs_IAD.md``.)

    Each per-rank entry also records ``num_workers``. ``StatefulDataLoader`` needs the same
    ``num_workers`` on resume, so ``load_state_dict`` checks it and raises a clear error.

    The fix turns ``state_dict()`` into a per-rank gather and
    ``load_state_dict(state)`` into a per-rank scatter. The serialised payload
    on disk becomes a list of N tagged state dicts (one per DP rank); on
    every rank, the wrapper picks ``per_rank[self._dp_rank]``. This works
    whether the call comes from Lightning's automatic FitLoop path OR from
    our DataModule.load_state_dict override, because both go through this
    one method.

    Delegate iteration to either torchdata's ``StatefulDataLoader`` or the
    finite loader. Both expose checkpoint methods and Lightning attributes.
    """

    def __init__(
        self,
        *,
        dp_rank: int,
        dp_world_size: int,
        dp_group: Optional[Any] = None,
        inner_loader=None,
        **kwargs,
    ) -> None:
        self._dp_rank = int(dp_rank)
        self._dp_world_size = int(dp_world_size)
        self._dp_group = dp_group
        self._num_workers = int(kwargs.get("num_workers", 0) if inner_loader is None else inner_loader.num_workers)
        if inner_loader is None:
            from torchdata.stateful_dataloader import StatefulDataLoader

            inner_loader = StatefulDataLoader(**kwargs)
        self._inner = inner_loader
        self._live_iter = None

    def state_dict(self) -> dict:
        local_state = self._inner.state_dict()
        tagged = {
            "dp_rank": self._dp_rank,
            "dp_world_size": self._dp_world_size,
            "num_workers": self._num_workers,
            "state": local_state,
        }
        if self._dp_world_size <= 1 or not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            per_rank = [tagged]
        else:
            per_rank: List[Optional[dict]] = [None] * self._dp_world_size
            torch.distributed.all_gather_object(per_rank, tagged, group=self._dp_group)
        return {"train_dataloader_per_rank": per_rank}

    def load_state_dict(self, state_dict: dict) -> None:
        if not state_dict:
            return
        self._live_iter = None  # the next iter() resumes from the loaded state
        if "train_dataloader_per_rank" not in state_dict and self._dp_world_size == 1:
            # Older single-GPU checkpoints hold a bare ``StatefulDataLoader`` state. It is safe to load with one rank.
            self._check_num_workers(_stateful_dataloader_state_num_workers(state_dict))
            self._inner.load_state_dict(state_dict)
            return
        # Multi-rank runs accept only the per-rank format from ``state_dict()``. Anything else (a bare
        # inner state, a rank-0-only payload, an old DataModule key) fails here, not with wrong data later.
        if "train_dataloader_per_rank" not in state_dict:
            raise RuntimeError(
                "PerRankStatefulDataLoader.load_state_dict: state must use "
                "the per-rank wire format (top-level key "
                "'train_dataloader_per_rank'); got keys "
                f"{sorted(state_dict.keys())}. This dataloader only supports "
                "states produced by its own state_dict()."
            )
        per_rank = state_dict["train_dataloader_per_rank"]
        if not isinstance(per_rank, list) or len(per_rank) != self._dp_world_size:
            raise RuntimeError(
                f"PerRankStatefulDataLoader: state has dp_world_size="
                f"{len(per_rank) if isinstance(per_rank, list) else 'unknown'} "
                f"but the current run has dp_world_size={self._dp_world_size}."
            )
        entry = per_rank[self._dp_rank]
        if (
            not isinstance(entry, dict)
            or "state" not in entry
            or "dp_rank" not in entry
            or "dp_world_size" not in entry
        ):
            raise RuntimeError(
                f"PerRankStatefulDataLoader: malformed per-rank entry at index "
                f"{self._dp_rank}: expected keys {{'dp_rank', 'dp_world_size', "
                f"'state'}}, got {list(entry.keys()) if isinstance(entry, dict) else type(entry).__name__}."
            )
        saved_rank, saved_world = entry["dp_rank"], entry["dp_world_size"]
        if saved_rank != self._dp_rank or saved_world != self._dp_world_size:
            raise RuntimeError(
                f"PerRankStatefulDataLoader: state tagged (dp_rank={saved_rank}, "
                f"dp_world_size={saved_world}) loaded on (dp_rank={self._dp_rank}, "
                f"dp_world_size={self._dp_world_size})."
            )
        # Older entries have no ``num_workers``; infer it from the inner state.
        saved_num_workers = entry.get("num_workers", _stateful_dataloader_state_num_workers(entry["state"]))
        self._check_num_workers(saved_num_workers)
        self._inner.load_state_dict(entry["state"])

    def _check_num_workers(self, saved_num_workers: Optional[int]) -> None:
        if saved_num_workers is not None and saved_num_workers != self._num_workers:
            raise RuntimeError(
                f"Cannot resume the stateful dataloader: the checkpoint used num_workers={saved_num_workers}, "
                f"this run uses num_workers={self._num_workers}. Set num_workers={saved_num_workers} to resume."
            )

    # Forward everything else to the inner StatefulDataLoader so Lightning's
    # iterator-management, ``flattened``-discovery and friends keep working.
    def __getattr__(self, name: str) -> Any:
        # ``__getattr__`` only fires when normal attribute lookup fails, so the
        # explicit attributes (``_inner``, ``_dp_rank``, ...) are reached
        # directly without bouncing through here. Unpickling looks up dunder
        # hooks before ``_inner`` is set; forwarding those would recurse forever.
        if name == "_inner" or (name.startswith("__") and name.endswith("__")):
            raise AttributeError(name)
        return getattr(self._inner, name)

    def __iter__(self):
        # Lightning calls iter() at every epoch boundary, including those set by ``limit_train_batches``.
        # Restarting an iterable stream would drop the batches the workers already prefetched,
        # so keep one stream until it ends. Map-style loaders start a new sampler epoch as usual.
        if isinstance(self._inner, FiniteDataLoader) or not isinstance(
            self._inner.dataset, torch.utils.data.IterableDataset
        ):
            return iter(self._inner)
        if self._live_iter is None:
            self._live_iter = self._stream()
        return self._live_iter

    def _stream(self):
        yield from self._inner
        self._live_iter = None

    def __len__(self):
        return len(self._inner)


def _stateful_dataloader_state_num_workers(state: Any) -> Optional[int]:
    """Return ``num_workers`` from a ``StatefulDataLoader.state_dict()``, or ``None`` if unknown."""
    if not isinstance(state, dict):
        return None
    snapshot = state.get("_snapshot")
    if isinstance(snapshot, dict):
        main_snapshot = snapshot.get("_main_snapshot")
        if isinstance(main_snapshot, dict) and isinstance(main_snapshot.get("_num_workers"), int):
            return main_snapshot["_num_workers"]
        worker_snapshots = snapshot.get("_worker_snapshots")
        if isinstance(worker_snapshots, dict):
            return len(worker_snapshots)
        return None
    if "_num_yielded" in state:
        return 0
    return None


def _maybe_init_main_process_for_iterable(num_workers: int, global_rank: int, world_size: int, seed: int) -> None:
    """When ``num_workers == 0`` the iterable-path sampler runs in the main training
    process; PyTorch's DataLoader never invokes ``worker_init_fn`` in that case.
    Call it eagerly so env vars (``RANK``/``WORLD_SIZE``/``LHOTSE_PROCESS_SEED``) and
    the per-process random seed are set before any iterator is consumed — required so
    ``get_worker_partition`` returns the correct DP-rank shard inside lhotse's lazy
    indexed iterators (e.g. ``LazyShuffledRange``)."""
    if num_workers == 0:
        from lhotse.dataset.dataloading import worker_init_fn

        worker_init_fn(0, rank=global_rank, world_size=world_size, seed=seed)


def get_lhotse_dataloader_from_config(
    config: Union[dict, DictConfig],
    global_rank: int,
    world_size: int,
    dataset: torch.utils.data.Dataset,
    tokenizer=None,
    dp_group: Optional[Any] = None,
) -> torch.utils.data.DataLoader:
    """
    Set up a Lhotse training dataloader.

    Expects a typical NeMo dataset configuration format, with additional fields: "use_lhotse=True".
    Some fields in the original NeMo configuration may be ignored.

    The ``dataset`` parameter should be an instance of a Lhotse-compatible PyTorch Dataset class.
    It only needs to define the following method ``__getitem__(self, cuts: CutSet) -> Dict[str, torch.Tensor]``.
    This dataset is not expected to hold a reference to any actual data; it may be interpreted as a function
    mapping a Lhotse CutSet into a mini-batch of tensors.

    For an example, see: :class:`nemo.collections.asr.data.audio_to_text_lhotse.LhotseSpeechToTextBpeDataset`,
    which is constructed from just a tokenizer and essentially loads and collates audio and tokenizes the transcript.

    The ``tokenizer`` is used both for audio and text datasets for on-the-fly tokenization.
    This allows us to stratify the bucketing by the count of input/output tokens (depending on modality).
    If "prompt_format" is additionally provided in the config, we will also apply a prompt formatter.
    Note that ``tokenizer`` can be any tokenizer type (e.g. both SentencePiece and Aggregate tokenizers work).
    """
    if not isinstance(config, DictConfig):
        config = OmegaConf.create(config)

    # Providing default value because we haven't filled the config defaults yet.
    maybe_set_cuda_expandable_segments(enabled=config.get("cuda_expandable_segments", True))

    if config.get("multi_config", False):
        return get_lhotse_dataloader_from_multi_config(
            top_level_config=config,
            global_rank=global_rank,
            world_size=world_size,
            dataset=dataset,
            tokenizer=tokenizer,
            dp_group=dp_group,
        )
    else:
        return get_lhotse_dataloader_from_single_config(
            config=config,
            global_rank=global_rank,
            world_size=world_size,
            dataset=dataset,
            tokenizer=tokenizer,
            dp_group=dp_group,
        )


def get_lhotse_dataloader_from_single_config(
    config: DictConfig,
    global_rank: int,
    world_size: int,
    dataset: torch.utils.data.Dataset,
    tokenizer=None,
    dp_group: Optional[Any] = None,
) -> torch.utils.data.DataLoader:
    """
    Set up a Lhotse training dataloader.

    Expects a typical NeMo dataset configuration format, with additional fields: "use_lhotse=True".
    Some fields in the original NeMo configuration may be ignored.

    The ``dataset`` parameter should be an instance of a Lhotse-compatible PyTorch Dataset class.
    It only needs to define the following method ``__getitem__(self, cuts: CutSet) -> Dict[str, torch.Tensor]``.
    This dataset is not expected to hold a reference to any actual data; it may be interpreted as a function
    mapping a Lhotse CutSet into a mini-batch of tensors.

    For an example, see: :class:`nemo.collections.asr.data.audio_to_text_lhotse.LhotseSpeechToTextBpeDataset`,
    which is constructed from just a tokenizer and essentially loads and collates audio and tokenizes the transcript.

    The ``tokenizer`` is used when text-only datasets are included in dataloading.
    In these cases we will tokenize ``TextExample``s before sampling mini-batches so that
    we can account for their number of tokens.
    Note: this behaviour might eventually be extended to audio datasets too.

    Note that ``tokenizer`` can be any tokenizer type (e.g. both SentencePiece and Aggregate tokenizers work).
    """
    logging.info("We will be using a Lhotse DataLoader.")
    config = make_structured_with_schema_warnings(config)
    dataset = configure_dataset_audio_loading(dataset, config.fault_tolerant_audio_loading)
    dataset = configure_dataset_checkpointed_rng(
        dataset, config.use_stateful_dataloader or config.sampling_mode == "finite_epochs", rank=global_rank
    )

    # First, resolve the random seed in case a string value was provided.
    config.seed = resolve_seed(config.seed)
    fix_random_seed(config.seed)

    if config.sampling_mode == "finite_epochs":
        cuts, constraint, _, _ = prepare_lhotse_sampling(config, tokenizer)
        _maybe_init_main_process_for_iterable(config.num_workers, global_rank, world_size, config.seed)
        loader = FiniteDataLoader(config, cuts, constraint, dataset, global_rank, world_size, dp_group)
        # Every finite loader has a cursor. Lightning restores the same checkpoint on every rank.
        return _PerRankStatefulDataLoader(
            dp_rank=global_rank, dp_world_size=world_size, dp_group=dp_group, inner_loader=loader
        )

    sampler, use_iterable_dataset = get_lhotse_sampler_from_config(
        config=config, global_rank=global_rank, world_size=world_size, tokenizer=tokenizer
    )

    # 4. Creating dataloader.
    if use_iterable_dataset:
        # Wrapper here is necessary when using NeMo tarred data or Lhotse Shar data,
        # because then I/O happens upon sampler iteration. Normally, the sampler resides
        # in the training loop process, but when we use iterable dataset, we can move it to
        # the dataloading worker process.
        # We use lhotse's own worker_init_fn which leverages information such as rank, world_size,
        # worker_id, etc. to set a different random seed for each (node, worker) combination.
        # This together with infinite datasets removes the need to split data across nodes/workers.
        _maybe_init_main_process_for_iterable(config.num_workers, global_rank, world_size, config.seed)
        dloader_kwargs = dict(
            dataset=StatefulIterableDatasetWrapper(dataset=dataset, sampler=sampler),
            worker_init_fn=make_worker_init_fn(rank=global_rank, world_size=world_size, seed=config.seed),
            persistent_workers=config.num_workers > 0,  # helps Lhotse Shar maintain shuffling state
        )
    else:
        # For non-tarred data, the sampler resides in the training loop process and
        # reads only light-weight JSON objects; it samples mini-batches and passes
        # the meta-data to Dataset, which performs the actual I/O inside its __getitem__ method.
        dloader_kwargs = dict(dataset=dataset, sampler=sampler)
    if config.prefetch_factor is not None and global_rank == 0:
        logging.info(
            "Lhotse DataLoader: num_workers=%s prefetch_factor=%s", config.num_workers, config.prefetch_factor
        )
    dloader = _build_dataloader(
        use_stateful_dataloader=config.use_stateful_dataloader,
        dp_rank=global_rank,
        dp_world_size=world_size,
        dp_group=dp_group,
        **dloader_kwargs,
        batch_size=None,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        **({"prefetch_factor": config.prefetch_factor} if config.prefetch_factor is not None else {}),
    )

    return dloader


def get_lhotse_dataloader_from_multi_config(
    top_level_config: DictConfig,
    global_rank: int,
    world_size: int,
    dataset: torch.utils.data.Dataset,
    tokenizer=None,
    dp_group: Optional[Any] = None,
) -> torch.utils.data.DataLoader:
    """
    Set up a Lhotse training dataloder.

    It works similarly to :func:`get_lhotse_dataloader_from_config`, except that
    you can provide multiple configs to set up different sampling, batching, and
    augmentation settings for every dataset and decide how to merge them.

    The expected format is that the ``configs`` is a dict of group name -> actual config.

    The first config is treated as a "main" config that determines the RNG, CUDA allocator,
    and sampler fusion settings.
    """

    if top_level_config.get("sampling_mode", "weighted") != "weighted":
        raise ValueError("multi_config only supports weighted sampling")
    for name in ("repetitions", "blend_windows_per_epoch"):
        if name in top_level_config:
            raise ValueError(f"multi_config does not support {name}")

    def gather_shared_opts():
        """
        In multi-config setting, the top-level config defines several attributes that overwrite
        the ones present in sub-configs.
        """
        assert all(k in top_level_config for k in ["seed", "shard_seed", "shuffle"]), (
            "In a multi-config setting (multi_config=True), the top-level namespace (typically train_ds)"
            "must define at least 'seed', 'shard_seed', and 'shuffle' keys that will be "
            "shared by all sub-configs."
        )
        overwriting_opts = [
            "seed",
            "shard_seed",
            "num_workers",
            "prefetch_factor",
            "pin_memory",
            "shuffle",
            "sampler_fusion",
            "sampler_weights",
            "multi_config",
            "metadata_only",
            "force_finite",
            "use_stateful_dataloader",
            "fault_tolerant_audio_loading",
            # Indexed dataloading flags must propagate too — otherwise a
            # top-level ``indexed: true`` / ``indexes_root: /tmp/idx`` on the
            # train_ds namespace silently fails to reach sub-configs, and the
            # underlying readers fall back to streaming.
            "indexed",
            "indexes_root",
            "index_pack_root",
            "index_pack_max_open_files",
        ]
        defaults = OmegaConf.structured(LhotseDataLoadingConfig)
        top_level_config["seed"] = resolve_seed(top_level_config["seed"])
        return OmegaConf.create({k: top_level_config.get(k, defaults[k]) for k in overwriting_opts})

    if top_level_config.get("custom_field_filter") is not None:
        raise ValueError(
            "custom_field_filter is not shared by the sub-configs of a multi_config setup; "
            "set it in each sub-config it should apply to."
        )
    if top_level_config.get("filter_duration_bins") is not None:
        raise ValueError(
            "filter_duration_bins is not shared by the sub-configs of a multi_config setup; "
            "set it in each sub-config it should apply to."
        )
    if top_level_config.get("packed_batch_balance_window", 1) != 1:
        raise ValueError("Set packed_batch_balance_window in each sub-config it should apply to.")
    # read through the schema, which converts the value as it does for a sub-config
    parent_schema = OmegaConf.structured(LhotseDataLoadingConfig)
    parent_schema.packing_buffer_size = top_level_config.get("packing_buffer_size")
    parent_packing_buffer_size = parent_schema.packing_buffer_size
    if parent_packing_buffer_size is not None and parent_packing_buffer_size <= 0:
        raise ValueError(
            f"packing_buffer_size={parent_packing_buffer_size} is not shared by the sub-configs of a multi_config "
            "setup; set it in each sub-config that should fill its batches in reading order."
        )

    shared_opts = gather_shared_opts()
    dataset = configure_dataset_audio_loading(dataset, shared_opts.fault_tolerant_audio_loading)
    dataset = configure_dataset_checkpointed_rng(dataset, shared_opts.use_stateful_dataloader, rank=global_rank)
    fix_random_seed(shared_opts.seed)

    configs = {
        name: c
        for name, c in top_level_config.items()
        if isinstance(c, DictConfig) and name not in ("sampler_weights",)  # exclude dict opts
    }

    source_samplers, source_use_iterable_dataset = {}, []
    for name, config in configs.items():
        if config.get("sampling_mode", "weighted") != "weighted":
            raise ValueError(f"multi_config only supports weighted sampling, including sub-config {name!r}")
        try:
            expanded_config = make_structured_with_schema_warnings(config)
            for k, v in shared_opts.items():
                if k == "indexed" and v is None:
                    continue  # unset at the top level: keep the sub-config's own value
                expanded_config[k] = v
            s, t = get_lhotse_sampler_from_config(
                config=expanded_config, global_rank=global_rank, world_size=world_size, tokenizer=tokenizer
            )
        except IncompleteConfigError as e:
            raise IncompleteConfigError(
                "Cannot create a sampler for one of the sub-configs in a multi_config setup."
                f"The problematic config is under key={name} and has the following contents: {config}"
            ) from e
        source_samplers[name] = s
        source_use_iterable_dataset.append(t)

    assert all(st == source_use_iterable_dataset[0] for st in source_use_iterable_dataset[1:]), (
        "When using multiple input_cfg sources ensure they are all tarred or non-tarred (can't mix). "
        "You can provide force_iterable_dataset=True to each namespace to fix."
    )
    use_iterable_dataset = all(source_use_iterable_dataset)
    if shared_opts.sampler_fusion == "zip":
        sampler = ZipSampler(*source_samplers.values())
    elif shared_opts.sampler_fusion == "round_robin":
        sampler = RoundRobinSampler(*source_samplers.values())
    elif shared_opts.sampler_fusion == "randomized_round_robin":
        _samplers, _weights = [], []
        for key in source_samplers.keys():
            _samplers.append(source_samplers[key])
            if shared_opts.sampler_weights is not None:
                _weights.append(shared_opts.sampler_weights[key])
        sampler = RoundRobinSampler(
            *_samplers,
            randomize=_weights if len(_weights) > 0 else True,
            seed=shared_opts.seed,
        )
    else:
        raise RuntimeError(f"Unsupported sampler fusion strategy: {shared_opts.sampler_fusion}")

    # 4. Creating dataloader.
    if use_iterable_dataset:
        # Wrapper here is necessary when using NeMo tarred data or Lhotse Shar data,
        # because then I/O happens upon sampler iteration. Normally, the sampler resides
        # in the training loop process, but when we use iterable dataset, we can move it to
        # the dataloading worker process.
        # We use lhotse's own worker_init_fn which leverages information such as rank, world_size,
        # worker_id, etc. to set a different random seed for each (node, worker) combination.
        # This together with infinite datasets removes the need to split data across nodes/workers.
        _maybe_init_main_process_for_iterable(shared_opts.num_workers, global_rank, world_size, shared_opts.seed)
        dloader_kwargs = dict(
            dataset=StatefulIterableDatasetWrapper(dataset=dataset, sampler=sampler),
            worker_init_fn=make_worker_init_fn(rank=global_rank, world_size=world_size, seed=shared_opts.seed),
            persistent_workers=shared_opts.num_workers > 0,  # helps Lhotse Shar maintain shuffling state
        )
    else:
        # For non-tarred data, the sampler resides in the training loop process and
        # reads only light-weight JSON objects; it samples mini-batches and passes
        # the meta-data to Dataset, which performs the actual I/O inside its __getitem__ method.
        dloader_kwargs = dict(dataset=dataset, sampler=sampler)
    if shared_opts.prefetch_factor is not None and global_rank == 0:
        logging.info(
            "Lhotse DataLoader: num_workers=%s prefetch_factor=%s",
            shared_opts.num_workers,
            shared_opts.prefetch_factor,
        )
    dloader = _build_dataloader(
        use_stateful_dataloader=shared_opts.use_stateful_dataloader,
        dp_rank=global_rank,
        dp_world_size=world_size,
        dp_group=dp_group,
        **dloader_kwargs,
        batch_size=None,
        num_workers=shared_opts.num_workers,
        pin_memory=shared_opts.pin_memory,
        **({"prefetch_factor": shared_opts.prefetch_factor} if shared_opts.prefetch_factor is not None else {}),
    )

    return dloader


def prepare_lhotse_sampling(config, tokenizer=None):
    """Return transformed cuts, their constraint, the dataset flavor and the original graph for seed validation."""
    # 1. Load a manifest as a Lhotse CutSet.
    cuts, use_iterable_dataset = read_cutset_from_config(config)
    use_iterable_dataset = determine_use_iterable_dataset(use_iterable_dataset, config)
    source_cuts = cuts

    # Custom field filtering comes first, so that rejected cuts are not tokenized.
    if config.custom_field_filter:
        cuts = cuts.filter(CustomFieldFilter(config.custom_field_filter))

    # Map-style + StatefulDataLoader requires shard_seed to be a fixed integer:
    #   * On the map path, cross-rank de-duplication is by ``rank/world_size``
    #     index slicing (passed below to DynamicBucketingSampler/DynamicCutSampler),
    #     NOT by per-rank seed differentiation. ``shard_seed="randomized"`` is
    #     iterable-path machinery that injects worker-PID-derived seeding;
    #     across resume boundaries the new process has a different PID, so the
    #     freshly-initialised sampler RNG diverges from the saved snapshot.
    #     ``StatefulDataLoader.load_state_dict`` overrides that init RNG state
    #     in practice, but it's a footgun: any RNG draw before the first
    #     ``__iter__`` (e.g. shuffle of shards in the parent process) is lost.
    # If the user sets ``shard_seed="randomized"`` AND ``force_map_dataset=True``
    # AND ``use_stateful_dataloader=True``, warn loudly and auto-overwrite with
    # the fixed ``seed`` integer so resume semantics stay clean.
    if (
        getattr(config, "force_map_dataset", False)
        and getattr(config, "use_stateful_dataloader", False)
        and isinstance(config.get("shard_seed"), str)
        and str(config.shard_seed).lower() == "randomized"
    ):
        fixed_seed = int(config.seed)
        logging.warning(
            "shard_seed=%r is incompatible with force_map_dataset=True + "
            "use_stateful_dataloader=True (the map path doesn't need per-rank "
            "seed differentiation; cross-rank de-dup is by index slicing). "
            "Auto-overriding shard_seed -> %d (the value of `seed`) for "
            "deterministic StatefulDataLoader resume. Pin shard_seed to an "
            "integer in your YAML to silence this warning.",
            config.shard_seed,
            fixed_seed,
        )
        config.shard_seed = fixed_seed

    _auto_detect_bucketing_and_validate_batch_size(config)
    audio_token_estimator = AudioTokenEstimator.from_config(
        config.audio_token_estimator,
        sample_rate=config.sample_rate,
    )

    # Apply channel selector
    if config.channel_selector is not None:
        logging.info('Using channel selector %s.', config.channel_selector)
        cuts = cuts.map(partial(_select_channel, channel_selector=config.channel_selector))

    # Resample as a safeguard; it's a no-op when SR is already OK
    cuts = cuts.map(partial(resample, sampling_rate=config.sample_rate), apply_fn=None)

    if config.use_multimodal_sampling:
        assert tokenizer is not None, (
            "You must pass a tokenizer to `get_lhotse_dataloader_from_config` in order to"
            "read text-only datasets (enabled via use_multimodal_dataloading)"
        )

    if tokenizer is not None and config.pretokenize:
        if not use_iterable_dataset:
            logging.warning(
                "You are using a non-tarred dataset and requested tokenization during data sampling "
                "(pretokenize=True). This will cause the tokenization to happen in the main (GPU) process,"
                "possibly impacting the training speed if your tokenizer is very large."
                "If the impact is noticable, set pretokenize=False in dataloader config."
                "(note: that will disable token-per-second filtering and 2D bucketing features)"
            )

        if config.use_multimodal_sampling and config.cut_text_into_windows_tokens is not None:
            cuts = CutSet(
                LazyFlattener(
                    cuts.map(
                        partial(
                            _cut_text_into_windows,
                            num_tokens=config.cut_text_into_windows_tokens,
                            tokenizer=tokenizer,
                        ),
                        apply_fn=None,
                    )
                )
            )

        if config.prompt_format is not None:
            cuts = cuts.map(
                partial(tokenize_with_prompt, tokenizer=tokenizer, prompt_format=config.prompt_format), apply_fn=None
            )
        else:
            if not isinstance(tokenizer, TokenizerWrapper):
                tokenizer = TokenizerWrapper(tokenizer)
            cuts = cuts.map(partial(tokenize, tokenizer=tokenizer), apply_fn=None)

    # 2. Optional augmentations.
    # 2.a. Noise mixing.
    if config.noise_path is not None:
        # With use_stateful_dataloader, the noise shards are shuffled with the data's shard_seed (unless noise_path
        # sets its own), so the noise order, and therefore the mixed audio, is reproducible and replayed exactly on
        # resume. Without it, the noise keeps its own default shard_seed, as before.
        # A stateful loader also reads the noise once: the mixer draws indexed noise by random index, and only finite
        # indexed noise lets Lhotse checkpoint the mixed cuts.
        noise_shard_seed = config.shard_seed if config.use_stateful_dataloader else None
        if config.use_stateful_dataloader and _sets_max_open_streams(config.noise_path):
            raise ValueError(_STATEFUL_NOISE_BLEND_ERROR)
        noise = guess_parse_cutset(
            config.noise_path,
            shard_seed=noise_shard_seed,
            force_finite=config.use_stateful_dataloader,
            use_stateful_dataloader=config.use_stateful_dataloader,
        )
        if config.use_stateful_dataloader and _has_multiplexer(noise):
            raise ValueError(_STATEFUL_NOISE_BLEND_ERROR)
        # make sure the noise is resampled to the same sample rate as the audio cuts
        noise = _mixable_noise(noise.resample(config.sample_rate))
        # preserve_id="left": a noisy cut keeps its source cut's ID. Otherwise Lhotse draws the ID from a
        # process-global UUID stream that isn't part of the dataloader state, so IDs (and any per-cut seed
        # derived from them) would differ between an uninterrupted run and a resumed one.
        cuts = cuts.mix(
            cuts=noise,
            snr=tuple(config.noise_snr),
            mix_prob=config.noise_mix_prob,
            seed=config.shard_seed,
            random_mix_offset=True,
            preserve_id="left",
        )

    # 2.b. On-the-fly speed perturbation.
    #    mux here ensures it's uniformly distributed throughout sampling,
    #    and applying it here (before sampler/dataset) ensures optimal
    #    bucket allocation.
    if config.perturb_speed:
        cuts = CutSet.mux(
            cuts,
            cuts.perturb_speed(0.9),
            cuts.perturb_speed(1.1),
        )

    # 2.d: truncation/slicing
    if config.truncate_duration is not None:
        cuts = cuts.truncate(
            max_duration=config.truncate_duration,
            offset_type=config.truncate_offset_type,
            keep_excessive_supervisions=config.keep_excessive_supervisions,
        )
    if config.cut_into_windows_duration is not None:
        cuts = cuts.cut_into_windows(
            duration=config.cut_into_windows_duration,
            hop=config.cut_into_windows_hop,
            keep_excessive_supervisions=config.keep_excessive_supervisions,
        )

    if config.pad_min_duration is not None:
        cuts = cuts.pad(duration=config.pad_min_duration, direction=config.pad_direction, preserve_id=True)

    # Duration filtering, same as native NeMo dataloaders.
    # We can filter after the augmentations because they are applied only when calling load_audio().
    cuts = cuts.filter(DurationFilter(config.min_duration, config.max_duration))
    cuts = cuts.filter(
        TokenCountFilter(
            config.min_tokens,
            config.max_tokens,
            measure_total_length=config.measure_total_length,
            audio_token_estimator=audio_token_estimator,
        )
    )

    # validation status filtering
    cuts = cuts.filter(ValidationStatusFilter(config.keep))
    # Exclude cuts that contain known test speakers.
    cuts = cuts.filter(
        SpeakerFilter(
            resolve_excluded_speaker_ids(config.excluded_speaker_ids), speaker_fields=config.speaker_filter_fields
        )
    )
    # CER filtering, same as native NeMo dataloaders.
    cuts = cuts.filter(CERFilter(config.max_cer))
    # Context speaker similarity filtering, same as native NeMo dataloaders.
    cuts = cuts.filter(ContextSpeakerSimilarityFilter(config.min_context_speaker_similarity))

    if tokenizer is not None and config.pretokenize:
        cuts = cuts.filter(TokenPerSecondFilter(config.min_tps, config.max_tps))
        cuts = cuts.filter(TokenPerTokenFilter(config.min_tpt, config.max_tpt))
    if config.filter_duration_bins is not None:
        cuts = cuts.filter(
            DurationTokenBinsFilter(
                config.filter_duration_bins,
                max_tps=config.max_tps if isinstance(config.max_tps, Sequence) else None,
            )
        )

    # Select the strategy customizing Lhotse sampler behaviour.
    # Provides support for dynamic batch sizes, multimodal dataloading, 2D bucketing, etc.
    bucket_duration_bins = determine_bucket_duration_bins(config)
    cuts, constraint = determine_sampling_constraint(
        cuts,
        bucket_duration_bins,
        config,
        audio_token_estimator=audio_token_estimator,
    )

    return cuts, constraint, use_iterable_dataset, source_cuts


def get_lhotse_sampler_from_config(config, global_rank, world_size, tokenizer=None) -> tuple[CutSampler, bool]:
    """Create a CutSampler from a dataloader config."""
    if config.get("sampling_mode", "weighted") != "weighted":
        raise ValueError("finite_epochs needs get_lhotse_dataloader_from_config to coordinate workers and ranks")
    cuts, constraint, use_iterable_dataset, source_cuts = prepare_lhotse_sampling(config, tokenizer)

    # 3. The sampler.
    balance_window = config.get("packed_batch_balance_window", 1)
    if type(balance_window) is not int or balance_window < 1:
        raise ValueError("packed_batch_balance_window must be a positive integer.")
    if balance_window > 1 and (config.use_bucketing or not config.use_packed_sequence_sampling):
        raise ValueError("packed_batch_balance_window requires packed non-bucketed sampling.")
    if (
        config.use_bucketing
        and config.use_packed_sequence_sampling
        and config.packing_buffer_size is not None
        and config.packing_buffer_size <= 0
    ):
        raise ValueError(
            f"packing_buffer_size={config.packing_buffer_size} fills packed batches in reading order, "
            "which is not available with bucketing; set a positive size or disable bucketing."
        )
    if config.use_bucketing:
        # Bucketing. Some differences from NeMo's native bucketing:
        #    - we can tweak the number of buckets and bucket duration bins using the configuration
        #    - batch size is dynamic and configurable via a single param: max_duration (config: batch_duration)
        #    - quadratic_duration introduces a penalty to balance batch sizes for quadratic time complexity models
        use_exact_packed_sampler = config.use_packed_sequence_sampling and isinstance(
            constraint, MultimodalSamplingConstraint
        )
        sampler_cls = PackedSequenceDynamicBucketingSampler if use_exact_packed_sampler else DynamicBucketingSampler
        logging.info(
            f"Creating a Lhotse {sampler_cls.__name__} "
            f"(max_batch_duration={config.batch_duration} max_batch_size={config.batch_size})"
        )
        sampler_kwargs = {}
        if use_exact_packed_sampler:
            packing_buffer_size = config.packing_buffer_size
            if packing_buffer_size is None:
                packing_buffer_size = DEFAULT_PACKING_BUFFER_SIZE
            sampler_kwargs["packing_buffer_size"] = packing_buffer_size
        else:
            sampler_kwargs["shuffle_buffer_size"] = config.shuffle_buffer_size
        # Determine the bucket duration bins
        sampler = sampler_cls(
            cuts,
            constraint=constraint,
            shuffle=config.shuffle,
            drop_last=config.drop_last,
            seed=config.shard_seed,
            num_buckets=config.num_buckets,
            duration_bins=determine_bucket_duration_bins(config),
            num_cuts_for_bins_estimate=config.num_cuts_for_bins_estimate,
            buffer_size=config.bucket_buffer_size,
            concurrent=config.concurrent_bucketing,
            rank=0 if use_iterable_dataset else global_rank,
            world_size=1 if use_iterable_dataset else world_size,
            **sampler_kwargs,
        )
    else:
        # Non-bucketing sampler, similar to original NeMo dataloading without bucketing,
        # but we also use batch_duration instead of batch_size here.
        # Recommended for dev/test.
        sampler_cls = PackedSequenceDynamicCutSampler if config.use_packed_sequence_sampling else DynamicCutSampler
        logging.info(
            f"Creating a Lhotse {sampler_cls.__name__} (bucketing is disabled, "
            f"max_batch_duration={config.batch_duration} max_batch_size={config.batch_size})"
        )
        sampler_kwargs = {}
        if config.use_packed_sequence_sampling:
            packing_buffer_size = config.packing_buffer_size
            if packing_buffer_size is None:
                packing_buffer_size = DEFAULT_PACKING_BUFFER_SIZE
            sampler_kwargs["packing_buffer_size"] = packing_buffer_size
            sampler_kwargs["balance_window"] = balance_window
        else:
            sampler_kwargs["shuffle_buffer_size"] = config.shuffle_buffer_size
        sampler = sampler_cls(
            cuts,
            constraint=constraint,
            shuffle=config.shuffle,
            drop_last=config.drop_last,
            seed=config.shard_seed,
            rank=0 if use_iterable_dataset else global_rank,
            world_size=1 if use_iterable_dataset else world_size,
            **sampler_kwargs,
        )

    if config.use_stateful_dataloader:
        _require_restorable_sources(sampler.cuts)

    if use_iterable_dataset:
        # Validate after sampler selection: whether the sampler shuffles depends on the selected class
        # (e.g. PackedSequenceDynamicCutSampler never shuffles), not only on ``config.shuffle``.
        _validate_iterable_shard_seed(
            config, source_cuts, world_size, sampler_shuffles=bool(getattr(sampler, "shuffle", False))
        )
        _validate_indexed_blend_shard_seed(config, sampler.cuts, world_size)

    if config.concatenate_samples:
        # Cut concatenation will produce longer samples out of shorter samples
        # by gluing them together from the shortest to longest not to exceed a duration
        # of longest_cut * duration_factor (greedy knapsack algorithm for minimizing padding).
        # Useful e.g. for simulated code-switching in multilingual setups.
        # We follow concatenation by ``merge_supervisions`` which creates a single supervision
        # object with texts joined by a whitespace so that "regular" dataset classes don't
        # have to add a special support for multi-supervision cuts.
        sampler = sampler.map(
            CutConcatenate(
                gap=config.concatenate_gap_seconds,
                duration_factor=config.concatenate_duration_factor,
            )
        )
        if config.db_norm is not None:
            sampler = sampler.map(partial(_normalize_loudness, db_norm=config.db_norm))
        if config.concatenate_merge_supervisions:
            sampler = sampler.map(_merge_supervisions)

    if config.lowpass_enabled:
        if lhotse.get_current_resampling_backend() != "libsox":
            logging.warning(
                "Lowpass augmentation works best with libsox backend. Consider setting resamping backend in Lhotse to libsox."
            )
        sampler = sampler.map(
            LowpassUsingResampling(
                frequencies_interval=OmegaConf.to_container(config.lowpass_frequencies_interval),
                p=config.lowpass_prob,
                seed=config.shard_seed,
            )
        )

    if config.clipping_enabled:
        sampler = sampler.map(
            ClippingTransform(
                gain_db=OmegaConf.to_container(config.clipping_gain_db),
                normalize=config.clipping_normalize,
                p=config.clipping_prob,
                p_hard=config.clipping_prob_hard,
                oversampling=config.clipping_oversampling,
                seed=config.shard_seed,
            )
        )

    if config.rir_enabled:
        sampler = sampler.map(
            ReverbWithImpulseResponse(
                rir_recordings=RecordingSet.from_file(config.rir_path) if config.rir_path is not None else None,
                p=config.rir_prob,
                randgen=random.Random(config.seed),
            )
        )

    if config.compression_enabled:
        sampler = sampler.map(
            Compress(
                codecs=OmegaConf.to_container(config.compression_codecs),
                p=config.compression_prob,
                compression_level=OmegaConf.to_container(config.compression_level_interval),
                codec_weights=(
                    OmegaConf.to_container(config.compression_codec_weights)
                    if config.compression_codec_weights
                    else config.compression_codec_weights
                ),
                compress_custom_fields=config.compression_enable_for_custom_fields,
                seed=config.shard_seed,
            )
        )

    return sampler, use_iterable_dataset


def determine_sampling_constraint(
    cuts: CutSet,
    bucket_duration_bins,
    config,
    *,
    audio_token_estimator: AudioTokenEstimator | None = None,
) -> tuple[CutSet, SamplingConstraint]:
    """
    Select an appropriate sampling strategy (constraint) for Lhotse samplers based on the configuration.
    Sampling constraint affects the batch size (static/dynamic) and bucketing behaviour (1D/2D).
    It is the appropriate customization point to introduce support of other modalities,
    as it defines a method for example sequence length measurement (audio duration, text tokens, etc.).

    Some constraints apply extra filter on ``cuts`` which is why we accept and return the ``CutSet``.

    Lhotse's default is :class:`TimeConstraint` for regular audio data, other available options are
    multimodal constraints (joint text + audio) and their 2D bucketing extensions.
    """
    if config.use_multimodal_sampling:
        if config.bucket_batch_size is not None:
            assert (
                bucket_duration_bins is not None
            ), "Cannot use bucket_batch_size option if bucket_duration_bins are not provided."
            packed_1d_buckets = (
                config.use_packed_sequence_sampling
                and bool(bucket_duration_bins)
                and not isinstance(bucket_duration_bins[0], Sequence)
            )
            if packed_1d_buckets:
                constraint = MultimodalSamplingConstraint(
                    token_equivalent_duration=config.token_equivalent_duration,
                    audio_token_estimator=audio_token_estimator,
                    batch_size=config.batch_size,
                    batch_tokens=config.batch_tokens,
                    batch_output_tokens=config.batch_output_tokens,
                    bucket_duration_bins=bucket_duration_bins,
                    bucket_batch_size=config.bucket_batch_size,
                    quadratic_factor=config.quadratic_factor,
                    measure_total_length=config.measure_total_length,
                    use_packed_sequence_sampling=True,
                )
            else:
                constraint = MultimodalFixedBucketBatchSizeConstraint2D(
                    max_seq_len_buckets=bucket_duration_bins,
                    batch_sizes=config.bucket_batch_size,
                    token_equivalent_duration=config.token_equivalent_duration,
                    audio_token_estimator=audio_token_estimator,
                    strict_2d=config.bucketing_2d_strict_mode,
                    max_ratio=config.max_tpt if isinstance(config.max_tpt, Sequence) else None,
                    measure_total_length=config.measure_total_length,
                )
            cuts = cuts.filter(BucketingFilter(constraint))
        else:
            constraint = MultimodalSamplingConstraint(
                token_equivalent_duration=config.token_equivalent_duration,
                audio_token_estimator=audio_token_estimator,
                batch_size=config.batch_size,
                batch_tokens=config.batch_tokens,
                batch_output_tokens=config.batch_output_tokens,
                quadratic_factor=config.quadratic_factor,
                measure_total_length=config.measure_total_length,
                use_packed_sequence_sampling=config.use_packed_sequence_sampling,
            )
    else:
        if config.bucket_batch_size is not None:
            assert (
                bucket_duration_bins is not None
            ), "Cannot use bucket_batch_size option if bucket_duration_bins are not provided."
            constraint = FixedBucketBatchSizeConstraint2D(
                max_seq_len_buckets=bucket_duration_bins,
                batch_sizes=config.bucket_batch_size,
                strict_2d=config.bucketing_2d_strict_mode,
                max_ratio=config.max_tps if isinstance(config.max_tps, Sequence) else None,
            )
            cuts = cuts.filter(BucketingFilter(constraint))
        else:
            constraint = TimeConstraint(
                max_cuts=config.batch_size,
                max_duration=config.batch_duration,
                quadratic_duration=config.quadratic_duration,
            )
    if config.batch_output_tokens is not None and not isinstance(constraint, MultimodalSamplingConstraint):
        raise ValueError(
            f"batch_output_tokens={config.batch_output_tokens} requires packed sequence sampling "
            "(use_multimodal_sampling=True and use_packed_sequence_sampling=True, no two-dimensional buckets), "
            f"but this configuration selects {type(constraint).__name__}."
        )
    return cuts, constraint


def _auto_detect_bucketing_and_validate_batch_size(config) -> None:
    """
    Auto-enable ``use_bucketing`` when bucketing params are set, and validate
    that at least one valid batch size combination is configured.
    """
    # Auto-detect use_bucketing when bucketing params are set.
    use_bucketing = bool(config.get("use_bucketing", False))
    bucket_batch_size = config.get("bucket_batch_size")
    bucket_duration_bins = config.get("bucket_duration_bins")
    batch_size = config.get("batch_size")
    batch_duration = config.get("batch_duration")
    use_multimodal_sampling = bool(config.get("use_multimodal_sampling", False))
    batch_tokens = config.get("batch_tokens")

    if not use_bucketing:
        if bucket_batch_size is not None:
            logging.info("Auto-enabling use_bucketing=True because bucket_batch_size is set.")
            config.use_bucketing = True
        elif bucket_duration_bins is not None:
            logging.info("Auto-enabling use_bucketing=True because bucket_duration_bins is set.")
            config.use_bucketing = True

    # Validate that at least one valid batch size combination is configured.
    has_batch_size = batch_size is not None
    has_batch_duration = not use_multimodal_sampling and batch_duration is not None
    has_bucket_config = bucket_duration_bins is not None and bucket_batch_size is not None
    has_batch_tokens = use_multimodal_sampling and batch_tokens is not None
    if not (has_batch_size or has_batch_duration or has_bucket_config or has_batch_tokens):
        raise ValueError(
            "Batch size is not configured. Please set one of the following:\n"
            "  1. batch_size\n"
            "  2. batch_duration (when use_multimodal_sampling=False)\n"
            "  3. bucket_duration_bins and bucket_batch_size (enables bucketing)\n"
            "  4. batch_tokens (when use_multimodal_sampling=True)"
        )
    if config.get("use_packed_sequence_sampling", False) and has_batch_size:
        raise ValueError(
            f"batch_size={batch_size} cannot be combined with use_packed_sequence_sampling=True: "
            "a packed batch is limited by batch_tokens. Set batch_size=null."
        )


def determine_bucket_duration_bins(config):
    """
    Returns appropriate bucket bins based on configuration.
    If user provided them explicitly, we just pass them along;
    otherwise, we try to create provisional bins when min/max duration is available.
    We might return None if it's impossible to determine the bins without computing data statistics,
    in which case it will be automatically done at the start of training (but may take a few minutes).
    """
    if config.bucket_duration_bins is not None:
        # Bucket duration bins are provided: just use them.
        ans = OmegaConf.to_container(config.bucket_duration_bins)
        if isinstance(ans[0], Sequence):
            # 2D bucketing. Ensure we're using tuples for correct behaviour of '<' operator
            # between the bucket bin tuples and the output of measure_length.
            ans = [tuple(item) for item in ans]
        return ans
    # Bucket duration bins are not set.
    if config.use_multimodal_sampling:
        # For multimodal sampling it's currently impossible to define a linspace over durations
        # because the buckets are counted in the number of tokens.
        # The bins will be auto-estimated by lhotse at the cost of a slight lag in the training start.
        return None
    elif config.max_duration is not None and config.max_duration < float("inf"):
        # If max duration is provided, we can use that to compute uniformly distant bucket bins.
        # This is not optimal but should be close enough for users who didn't want to estimate these up-front.
        begin = config.min_duration if config.min_duration is not None and config.min_duration > 0 else 0.0
        end = config.max_duration
        return np.linspace(begin, end, config.num_buckets + 1)[1:-1].tolist()
    else:
        # If we don't know max_duration, we can't guess a reasonable estimate of the upper bound of
        # durations.
        # The bins will be auto-estimated by lhotse at the cost of a slight lag in the training start.
        return None


def make_structured_with_schema_warnings(config: Union[DictConfig, dict]) -> DictConfig:
    """
    Checks the schema and fills missing default option values.
    Warns the user if any of the fields are not supported by the current schema
    but does not raise exceptions.
    """
    default = OmegaConf.structured(LhotseDataLoadingConfig)
    if not isinstance(config, DictConfig):
        config = DictConfig(config)

    # Remove unsupported keys and warn about them.
    supported_keys = set(OmegaConf.to_container(default).keys())
    received_keys = set(OmegaConf.to_container(config).keys())
    legacy_packing_buffer_size = None
    if "packing_buffer_size" not in received_keys and "shuffle_buffer_size" in received_keys:
        legacy_packing_buffer_size = config.shuffle_buffer_size
    if "repetitions" in received_keys:
        raise ValueError("Set repetitions on input_cfg entries, not on the dataloader")
    unsupported_keys = received_keys - supported_keys
    unsupported_keys.discard("use_lhotse")
    if unsupported_keys:
        logging.warning(
            f"The following configuration keys are ignored by Lhotse dataloader: {','.join(unsupported_keys)}",
        )
    config = OmegaConf.masked_copy(config, list(supported_keys))

    config = OmegaConf.merge(default, config)
    if config.sampling_mode == "finite_epochs":
        for key in ("force_iterable_dataset", "force_finite", "shuffle"):
            if key not in received_keys:
                config[key] = True
        if "packed_batch_balance_window" not in received_keys:
            config.packed_batch_balance_window = 4
        if "shard_seed" not in received_keys:
            config.shard_seed = config.seed
        if config.indexed is None and config.use_stateful_dataloader:
            config.indexed = True
        if "weight" in received_keys:
            raise ValueError("finite_epochs does not accept weight")
    elif config.sampling_mode != "weighted":
        raise ValueError(f"Unknown sampling_mode={config.sampling_mode!r}")
    elif config.blend_windows_per_epoch != default.blend_windows_per_epoch:
        raise ValueError("blend_windows_per_epoch requires sampling_mode=finite_epochs")
    if legacy_packing_buffer_size is not None:
        # the assignment converts the value by the schema
        config.packing_buffer_size = legacy_packing_buffer_size
        if config.packing_buffer_size > 0:
            logging.info(
                "Treating explicitly configured shuffle_buffer_size=%s as packing_buffer_size for compatibility.",
                legacy_packing_buffer_size,
            )
        else:
            # A non-positive packing_buffer_size selects another batching rule, which the legacy option never meant.
            config.packing_buffer_size = None

    if config.sampling_mode == "finite_epochs":
        if config.packing_buffer_size is None:
            config.packing_buffer_size = DEFAULT_PACKING_BUFFER_SIZE
        validate_finite_config(config)

    if config.get("tarred_random_access", False):
        logging.warning(
            "Option 'tarred_random_access' is deprecated and replaced with 'skip_missing_manifest_entries'.",
        )
        config.skip_missing_manifest_entries = True
    if config.skip_missing_manifest_entries:
        logging.warning(
            "Note: skip_missing_manifest_entries is set to True. "
            "Sequential tar members without corresponding JSONL entries will be skipped. "
            "Malformed manifest rows and audio loading failures are governed separately."
        )
    if not config.fault_tolerant_audio_loading:
        logging.warning(
            "Note: fault_tolerant_audio_loading is set to False. "
            "Audio I/O and decoder failures will stop dataloading instead of dropping bad examples."
        )

    return config


def tokenize(example, tokenizer):
    """Return the text in the example according to the provided tokenizer."""
    if isinstance(example, Cut):
        for s in example.supervisions:
            if s.text is not None:
                s.tokens = np.asarray(tokenizer(s.text, s.language))
    elif hasattr(example, "tokenize") and callable(example.tokenize):
        example = example.tokenize(tokenizer)
    else:
        raise RuntimeError(f"Unsupported type of example: {type(example)}")
    return example


def tokenize_with_prompt(example, tokenizer, prompt_format: str | PromptFormatter, **prompt_kwargs):
    """Tokenize the example with the provided tokenizer and prompt format."""
    if isinstance(prompt_format, str):
        prompt_format = PromptFormatter.resolve(prompt_format)(tokenizer)
    encoded = apply_prompt_format_fn(example, prompt_format, **prompt_kwargs)
    for key, value in encoded.items():
        setattr(example, key, value)
    return example


# The helper callables below exist to avoid passing lambdas into lhotse CutSet map/filter methods.
# Lambdas are not serializable across processes by pickle.
# Note: lhotse offers LHOTSE_DILL_ENABLED=1 and ``lhotse.lazy.set_dill_enabled(True)``
# to support pickling lambdas if its ever truly necessary.


def _normalize_loudness(cuts: CutSet, db_norm: float) -> CutSet:
    return cuts.normalize_loudness(target=db_norm, mix_first=False)


def _merge_supervisions(cuts: CutSet) -> CutSet:
    return cuts.merge_supervisions()


def maybe_set_cuda_expandable_segments(enabled: bool):
    """
    Configures PyTorch memory allocator to expand existing allocated segments
    instead of re-allocating them when tensor shape grows.
    This can help speed up the training when sequence length and/or batch size change often,
    and makes GPU more robust towards OOM.

    See here for more details:
    pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf
    """
    if enabled and torch.cuda.is_available():
        if (
            (value := os.environ.get("PYTORCH_CUDA_ALLOC_CONF")) is not None
            and len(value) > 0
            and "expandable_segments:True" not in value
        ):
            warnings.warn(
                "You have set PYTORCH_CUDA_ALLOC_CONF without expandable_segments:True option. "
                "We're setting that option anyway. To disable it, set cuda_expandable_segments=False "
                "in NeMo dataloader configuration."
            )

        try:
            torch.cuda.memory._set_allocator_settings("expandable_segments:True")
        except RuntimeError:
            logging.info(
                "Failed to set expandable_segments:True for PyTorch CUDA allocator. "
                "You may get training speed improvements if you enable this "
            )


def resample(example, sampling_rate):
    from nemo.collections.common.data.lhotse.text_adapters import NeMoMultimodalConversation

    if isinstance(example, Cut):
        return example.resample(sampling_rate)
    elif isinstance(example, NeMoMultimodalConversation):
        for turn in example.turns:
            if hasattr(turn, "cut"):
                turn.cut = turn.cut.resample(sampling_rate)
        return example
    else:
        return example


def _select_channel(cut, channel_selector: int | str) -> Cut:
    if isinstance(channel_selector, int):
        channel_idx = channel_selector
    elif isinstance(channel_selector, str):
        if channel_selector in (cut.custom or {}):
            channel_idx = cut.custom[channel_selector]
        elif channel_selector == "average":
            return _average_channels(cut)
        else:
            raise ValueError(f"Channel selector {channel_selector} not found in cut.custom")

    if channel_idx >= cut.num_channels:
        raise ValueError(
            f"Channel index {channel_idx} is larger than the actual number of channels {cut.num_channels}"
        )

    if cut.num_channels == 1:
        # one channel available and channel_idx==0
        return cut
    else:
        # with_channels only defined on MultiCut
        return cut.with_channels(channel_idx)


def _average_channels(cut: Cut) -> Cut:
    """Return a mono cut whose audio is the average of the channels of ``cut``, computed when the audio is loaded."""
    if isinstance(cut, MixedCut):
        if any(t.snr is not None for t in cut.tracks):
            # Averaging a track changes its energy, and with it the gains that give the requested SNR.
            if cut.num_channels > 1:
                raise ValueError(
                    f"Channel selector 'average' does not support multi-channel cuts mixed at a given SNR: {cut.id}"
                )
            return cut
        return fastcopy(cut, tracks=[fastcopy(t, cut=_average_channels(t.cut)) for t in cut.tracks])
    if isinstance(cut, PaddingCut):
        return cut
    recording = cut.recording
    # A recording declared as mono is averaged too: a NeMo manifest without ``num_channels`` declares any file as mono.
    if cut.num_channels == 1 and (recording is None or recording.num_channels > 1):
        return cut

    selected = {cut.channel} if isinstance(cut.channel, int) else set(cut.channel)
    # Without the other channels, ``recording`` on its own gives the same average as the cut.
    sources = [s for s in recording.sources if selected.intersection(s.channels)]
    is_selected = [c in selected for s in sources for c in s.channels]
    transforms = [*(recording.transforms or []), AverageChannels()]
    if not all(is_selected):
        transforms.insert(0, SelectChannels([idx for idx, keep in enumerate(is_selected) if keep]))
    return MonoCut(
        id=cut.id,
        start=cut.start,
        duration=cut.duration,
        channel=0,
        supervisions=[fastcopy(s, channel=0) for s in cut.supervisions],
        features=cut.features if cut.num_channels == 1 else None,
        recording=fastcopy(
            recording,
            # All channels share ID 0, so that loading channel 0 loads every channel to average.
            sources=[fastcopy(s, channels=[0] * len(s.channels)) for s in sources],
            channel_ids=[0],
            transforms=transforms,
        ),
        custom=cut.custom,
    )


@dataclass
class SelectChannels(AudioTransform):
    """Lhotse audio transform that keeps the channels at the given positions."""

    positions: list[int]

    def __call__(self, samples: np.ndarray, sampling_rate: int) -> np.ndarray:
        return samples[self.positions]

    def reverse_timestamps(
        self, offset: float, duration: float | None, sampling_rate: int
    ) -> tuple[float, float | None]:
        return offset, duration


@dataclass
class AverageChannels(AudioTransform):
    """Lhotse audio transform that averages all channels into one."""

    def __call__(self, samples: np.ndarray, sampling_rate: int) -> np.ndarray:
        return samples.mean(axis=0, keepdims=True)

    def reverse_timestamps(
        self, offset: float, duration: float | None, sampling_rate: int
    ) -> tuple[float, float | None]:
        return offset, duration


def _cut_text_into_windows(cut, num_tokens: int, tokenizer) -> list:
    """Split cut.text into chunks of num_tokens, creating new cuts with copied attributes from the original cut.

    This only applies to pretraining data without chat template.

    Args:
        cut: TextExample, the cut object containing text to split
        num_tokens: The number of tokens per chunk
        tokenizer: The tokenizer to use to convert tokens to text

    Returns:
        list: A list of new cut objects, each containing a chunk of tokens
    """
    tokens = tokenizer.text_to_ids(cut.text)
    ans = []
    for i in range(0, len(tokens), num_tokens):
        new_cut = type(cut)(
            text=tokenizer.ids_to_text(tokens[i : i + num_tokens]),
            language=cut.language,
            custom=deepcopy(cut.custom),
        )
        ans.append(new_cut)
    return ans


def _require_restorable_sources(sources) -> None:
    """Raise, naming the parts that aren't indexed, unless every input is indexed (so the sampler can be
    checkpointed). Runs before workers start, not at the first checkpoint save."""
    if has_graph_restorable_sources(sources):
        return
    # Lowest parts that aren't indexed: a streaming reader, or a node over indexed inputs (e.g. the noise mixer).
    blockers = sorted(
        {
            type(n).__name__
            for n, children in _iter_cut_graph(sources)
            if not _is_restorable(n) and all(_is_restorable(c) for c in children)
        }
    )
    hint = ""
    if "LazyCutMixer" in blockers:
        hint = " LazyCutMixer is not indexed because noise_path is not indexed."
    raise ValueError(
        f"use_stateful_dataloader=True requires indexed lazy inputs, but {', '.join(blockers) or 'the input'} "
        f"is not indexed.{hint} Set indexed: true and build indexes for every source, including noise_path, with "
        "scripts/dataloading/build_indexes.py, or set use_stateful_dataloader: false for non-resumable streaming."
    )


def _validate_indexed_blend_shard_seed(config: DictConfig, cuts, world_size: int) -> None:
    """Reject shard_seed='randomized' for a blend of indexed sources read by more than one iterable shard.

    Lhotse rejects it too, but only once iteration starts and in its own terms.
    """
    num_shards = world_size * max(config.num_workers, 1)
    if num_shards <= 1 or not any(
        isinstance(n, LazyIteratorMultiplexer) and n.seed == "randomized" and n.is_indexed
        for n, _ in _iter_cut_graph(cuts if isinstance(cuts, (list, tuple)) else [cuts])
    ):
        return
    raise ValueError(
        f"shard_seed='randomized' skews the weights of a blend of indexed sources read by {num_shards} shards "
        f"(world_size={world_size} x num_workers={config.num_workers}). Set an integer shard_seed "
        f"(e.g. 'shard_seed: {config.seed}'). It doesn't duplicate data: each shard reads its own slice of "
        "every index."
    )


def _validate_iterable_shard_seed(config: DictConfig, cuts: CutSet, world_size: int, sampler_shuffles: bool) -> None:
    """Reject integer shard seeds that make every worker of a non-indexed iterable pipeline yield the same stream.

    On the iterable path the sampler runs independently in every dataloading worker on every rank. Non-indexed
    sources (NeMo tarred, Lhotse Shar, Parquet, plain JSONL streams) yield different streams per worker only when
    something on their path is shuffled with a per-worker seed (``"trng"`` or ``"randomized"``). When the order is
    instead fixed by an integer seed, every worker yields the same stream and each batch is seen
    ``num_workers * world_size`` times. Indexed sources partition indices by ``(rank, worker_id)`` and are safe.

    The check inspects the resolved reader graph, so per-source ``shard_seed``/``shuffle`` overrides in ``input_cfg``
    are honoured: a source that shuffles its own shards (or draws random per-shard slices via ``slice_length``) with
    ``shard_seed: randomized`` is accepted under a loader with an integer ``shard_seed``, while every other active
    non-indexed source in the same blend is still checked. Zero-weight blend members are skipped because they never
    contribute examples. ``sampler_shuffles`` is the effective shuffle setting of the selected sampler.
    """
    num_shards = max(int(config.get("num_workers", 0) or 0), 1) * max(int(world_size), 1)
    if num_shards <= 1:
        return
    shard_seed = config.get("shard_seed")
    # The sampler shuffles with the loader-level shard_seed; it de-duplicates workers only with a per-worker seed.
    sampler_randomizes = sampler_shuffles and isinstance(shard_seed, str)
    offending = _find_fixed_order_sources(
        cuts,
        randomized=sampler_randomizes,
        int_seed_origin=f"loader shard_seed={shard_seed}" if _is_int_seed(shard_seed) else None,
        found=[],
    )
    if not offending:
        return
    raise ValueError(
        f"shard_seed={shard_seed} with num_workers={config.get('num_workers', 0)} and world_size={world_size}: "
        f"non-indexed iterable source(s) ordered by an integer seed ({', '.join(sorted(set(offending)))}) would make "
        f"each of the {num_shards} dataloading workers yield the identical data stream, duplicating each batch. "
        "Either use shard_seed='randomized' (deterministic and different in each worker/rank) or 'trng' for those "
        "sources (at the loader level, or per source together with shuffle: true), or make every source indexed "
        "(indexed: true, with .idx files built by scripts/dataloading/build_indexes.py), which partitions data across "
        "workers and ranks and accepts an integer shard_seed."
    )


def _is_int_seed(seed) -> bool:
    return isinstance(seed, int) and not isinstance(seed, bool)


def _find_fixed_order_sources(node, randomized: bool, int_seed_origin: Optional[str], found: list) -> list:
    """Collect non-indexed leaf readers whose order is fixed by an integer seed and never per-worker randomized.

    ``randomized`` / ``int_seed_origin`` describe the nodes above ``node``: a node that shuffles its sources or shards
    (``shuffle_shards`` / ``shuffle_iters``) or selects random per-shard slices (``slice_length``) with a string seed
    randomizes everything below it per worker, and one that does so with an integer seed fixes their order
    (``int_seed_origin`` names the nearest such node). Multiplexers only interleave sources, so they don't count, and
    their zero-weight sources are skipped because they are never sampled. Returns the ``int_seed_origin`` of every
    offending leaf.

    A ``slice_length`` that covers a whole shard draws no offset; detecting that would require reading every shard
    manifest, so such a source is conservatively treated as randomized (the check may miss it, but never rejects a
    randomized source).
    """
    node = _unwrap_cut_graph_node(node)
    if getattr(node, "is_indexed", False):
        return found
    seed = getattr(node, "shard_seed", getattr(node, "seed", None))
    shuffles = any(getattr(node, attr, False) is True for attr in ("shuffle_shards", "shuffle_iters"))
    slices = getattr(node, "slice_length", None) is not None
    if shuffles or slices:
        randomized = randomized or isinstance(seed, str)
        if _is_int_seed(seed):
            int_seed_origin = f"{type(node).__name__}(seed={seed})"
    children = _cut_graph_children(node)
    weights = getattr(node, "weights", None)
    if isinstance(weights, (list, tuple)) and len(weights) == len(children):
        children = [c for c, w in zip(children, weights) if w > 0]
    children = [c for c in children if isinstance(c, (IteratorNode, CutSet))]
    if children:
        for child in children:
            _find_fixed_order_sources(child, randomized=randomized, int_seed_origin=int_seed_origin, found=found)
    elif int_seed_origin is not None and not randomized:
        found.append(int_seed_origin)
    return found


def _iter_cut_graph(roots):
    """Yield ``(node, children)`` for each node of the lazy-iterator graph below ``roots``, depth-first.

    ``CutSet`` wrappers are unwrapped. A node without children is a data reader.
    """
    stack = list(reversed(list(roots)))
    while stack:
        node = _unwrap_cut_graph_node(stack.pop())
        children = [_unwrap_cut_graph_node(c) for c in _cut_graph_children(node)]
        yield node, children
        stack.extend(reversed(children))


def _unwrap_cut_graph_node(node):
    """Return the lazy iterator behind a ``CutSet`` (its ``.data``), or ``node`` itself."""
    if hasattr(node, "data") and not callable(getattr(node, "data")):
        return node.data
    return node


def _cut_graph_children(node) -> list:
    """A node's ``sources`` (blends, chains) or its ``source`` (filters, mappers, mixers). A mixer's noise isn't
    a child."""
    if not isinstance(node, IteratorNode):
        return []
    sources = getattr(node, "sources", None)
    if isinstance(sources, (list, tuple)) and sources:
        return list(sources)
    source = getattr(node, "source", None)
    return [source] if source is not None and not callable(source) else []


def _is_restorable(node) -> bool:
    return bool(getattr(node, "has_constant_time_access", False))


_STATEFUL_NOISE_BLEND_ERROR = (
    "use_stateful_dataloader=True supports noise_path with a single indexed noise source: Lhotse cannot checkpoint "
    "noise mixing from a blend of sources (several shar_path entries or input_cfg entries, or max_open_streams). "
    "Merge the noise into one indexed manifest or Shar, or set use_stateful_dataloader: false."
)


def _sets_max_open_streams(noise_path) -> bool:
    return isinstance(noise_path, (dict, DictConfig)) and noise_path.get("max_open_streams") is not None


def _has_multiplexer(cuts) -> bool:
    """Whether a CutSet graph interleaves more than one source. Concatenated shards of one source are not a blend."""
    return any(
        isinstance(n, (LazyIteratorMultiplexer, LazyInfiniteApproximateMultiplexer)) and len(children) > 1
        for n, children in _iter_cut_graph([cuts])
    )


def _mixable_noise(noise: CutSet) -> CutSet:
    """
    Make a noise CutSet usable by ``CutSet.mix``.

    Lhotse's ``LazyCutMixer`` samples indexed, graph-restorable noise by index, which needs the noise length. Tarred
    and Shar noise is repeated indefinitely by default (and blends may be weighted or stream-bounded), so such a noise
    CutSet can have no length, and mixing then fails on the first batch with "... is an infinite iterator". Only
    that case is changed: the noise is mixed as a stream, which keeps the configured repetition, weights and
    ``max_open_streams``. Every other noise CutSet is returned unchanged, whatever ``use_stateful_dataloader`` is.
    """
    if not noise.is_lazy or not (
        getattr(noise.data, "is_indexed", False) and supports_graph_restore(noise.data, require_length=True)
    ):
        return noise
    try:
        len(noise.data)
    except TypeError:
        return CutSet(_StreamingNoise(noise.data))
    return noise


class _StreamingNoise(IteratorNode):
    """Iterates over an (infinite) indexed CutSet graph without exposing its random access to ``LazyCutMixer``."""

    def __init__(self, source):
        self.source = source

    def __iter__(self):
        yield from self.source
