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

import itertools
import math
import random
import tracemalloc
from copy import deepcopy
from itertools import islice
from types import SimpleNamespace

import pytest
from lhotse import CutSet, SupervisionSegment
from lhotse.dataset import DynamicBucketingSampler, DynamicCutSampler
from lhotse.dataset.iterable_dataset import IdentityDataset, IterableDatasetWrapper
from lhotse.indexing import create_jsonl_index
from lhotse.lazy import LazyIndexedManifestIterator
from lhotse.testing.dummies import dummy_cut
from lhotse.utils import fastcopy
from omegaconf import OmegaConf

from nemo.collections.common.data.lhotse.audio_token_estimator import AudioTokenEstimator
from nemo.collections.common.data.lhotse.dataloader import (
    _auto_detect_bucketing_and_validate_batch_size,
    get_lhotse_dataloader_from_config,
    get_lhotse_sampler_from_config,
    make_structured_with_schema_warnings,
    tokenize_with_prompt,
)
from nemo.collections.common.data.lhotse.packed_sequence_sampler import (
    PackedSequenceDynamicBucketingSampler,
    PackedSequenceDynamicCutSampler,
    _fit_output_cap,
    _select_best_fit_indices,
)
from nemo.collections.common.data.lhotse.sampling import MultimodalSamplingConstraint, PackedTokenConstraint
from nemo.collections.common.tokenizers.sentencepiece_tokenizer import SentencePieceTokenizer, create_spt_model


def _make_cuts(durations=(7.0, 4.0, 6.0, 3.0)):
    return CutSet.from_cuts(dummy_cut(index, duration=duration) for index, duration in enumerate(durations))


def _make_cuts_with_tokens(durations, token_counts):
    """Cuts whose single supervision carries ``token_counts[i]`` tokens in its ``tokens`` custom field."""
    cuts = []
    for index, (duration, count) in enumerate(zip(durations, token_counts)):
        cut = dummy_cut(index, duration=duration)
        supervision = SupervisionSegment(
            id=f"sup-{index}",
            recording_id=cut.recording_id,
            start=0.0,
            duration=duration,
            custom={"tokens": list(range(count))},
        )
        cuts.append(fastcopy(cut, supervisions=[supervision]))
    return CutSet.from_cuts(cuts)


def _make_sampler(
    *cuts,
    batch_tokens=10,
    batch_size=None,
    quadratic_factor=None,
    packing_buffer_size=4,
    batch_output_tokens=None,
):
    return PackedSequenceDynamicCutSampler(
        *cuts,
        constraint=MultimodalSamplingConstraint(
            token_equivalent_duration=1.0,
            audio_token_estimator=AudioTokenEstimator.from_config(
                {
                    "preprocessor": {
                        "n_fft": 16000,
                        "hop_length": 16000,
                        "stft_pad_amount": 8000,
                    },
                    "subsampling": [],
                },
                sample_rate=16000,
            ),
            batch_size=batch_size,
            batch_tokens=batch_tokens,
            batch_output_tokens=batch_output_tokens,
            quadratic_factor=quadratic_factor,
            measure_total_length=False,
            use_packed_sequence_sampling=True,
        ),
        # PackedSequenceDynamicCutSampler consumes this value but deliberately
        # passes shuffle=False to its DynamicCutSampler parent.
        shuffle=True,
        packing_buffer_size=packing_buffer_size,
        seed=0,
    )


def _make_bucketed_sampler(
    *cuts,
    batch_tokens=10,
    batch_size=None,
    quadratic_factor=None,
    packing_buffer_size=4,
    buffer_size=32,
    shuffle=False,
    drop_last=False,
    seed=0,
    duration_bins=(100,),
    bucket_batch_size=None,
    concurrent=False,
    batch_output_tokens=None,
):
    return PackedSequenceDynamicBucketingSampler(
        *cuts,
        constraint=MultimodalSamplingConstraint(
            token_equivalent_duration=1.0,
            audio_token_estimator=AudioTokenEstimator.from_config(
                {
                    "preprocessor": {
                        "n_fft": 16000,
                        "hop_length": 16000,
                        "stft_pad_amount": 8000,
                    },
                    "subsampling": [],
                },
                sample_rate=16000,
            ),
            batch_size=batch_size,
            batch_tokens=batch_tokens,
            batch_output_tokens=batch_output_tokens,
            quadratic_factor=quadratic_factor,
            measure_total_length=False,
            use_packed_sequence_sampling=True,
            bucket_duration_bins=list(duration_bins) if bucket_batch_size is not None else None,
            bucket_batch_size=bucket_batch_size,
        ),
        duration_bins=list(duration_bins),
        buffer_size=buffer_size,
        packing_buffer_size=packing_buffer_size,
        concurrent=concurrent,
        shuffle=shuffle,
        drop_last=drop_last,
        seed=seed,
    )


def _drain(iterator):
    batches = []
    while True:
        try:
            batches.append(next(iterator))
        except StopIteration:
            return batches


def _batch_ids(batches):
    return [[cut.id for cut in batch] for batch in batches]


@pytest.mark.parametrize(
    ("packed", "sampler_type"),
    [(False, DynamicCutSampler), (True, PackedSequenceDynamicCutSampler)],
)
def test_packed_sequence_config_flag_selects_exact_sampler(tmp_path, packed, sampler_type):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts().to_file(cuts_path)
    config = make_structured_with_schema_warnings(
        OmegaConf.create(
            {
                "cuts_path": str(cuts_path),
                "force_finite": True,
                "shuffle": True,
                "shuffle_buffer_size": 4,
                "packing_buffer_size": 7,
                "num_workers": 0,
                "use_multimodal_sampling": True,
                "pretokenize": False,
                "batch_tokens": 10,
                "token_equivalent_duration": 1.0,
                "audio_token_estimator": {
                    "preprocessor": {
                        "n_fft": 16000,
                        "hop_length": 16000,
                        "stft_pad_amount": 8000,
                    },
                    "subsampling": [],
                },
                "use_packed_sequence_sampling": packed,
                "measure_total_length": False,
                "seed": 0,
                "shard_seed": 0,
            }
        )
    )

    sampler, _ = get_lhotse_sampler_from_config(
        config,
        global_rank=0,
        world_size=1,
        tokenizer=object(),
    )

    assert type(sampler) is sampler_type
    if packed:
        assert sampler.packing_buffer_size == 7
    else:
        assert sampler.shuffle_buffer_size == 4
    assert sampler.shuffle is not packed


def test_packing_buffer_size_defaults_to_1024_when_unset(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts().to_file(cuts_path)
    config = make_structured_with_schema_warnings(
        OmegaConf.create(
            {
                "cuts_path": str(cuts_path),
                "force_finite": True,
                "num_workers": 0,
                "use_multimodal_sampling": True,
                "pretokenize": False,
                "batch_tokens": 10,
                "token_equivalent_duration": 1.0,
                "audio_token_estimator": {
                    "preprocessor": {"n_fft": 16000, "hop_length": 16000, "stft_pad_amount": 8000},
                    "subsampling": [],
                },
                "use_packed_sequence_sampling": True,
                "measure_total_length": False,
                "seed": 0,
                "shard_seed": 0,
            }
        )
    )

    sampler, _ = get_lhotse_sampler_from_config(config, global_rank=0, world_size=1, tokenizer=object())

    assert type(sampler) is PackedSequenceDynamicCutSampler
    assert sampler.packing_buffer_size == 1024


def test_packing_buffer_legacy_alias_accepts_structured_input():
    legacy_config = OmegaConf.create({"shuffle_buffer_size": 7})
    OmegaConf.set_struct(legacy_config, True)

    config = make_structured_with_schema_warnings(legacy_config)

    assert "packing_buffer_size" not in legacy_config
    assert config.shuffle_buffer_size == 7
    assert config.packing_buffer_size == 7


def test_packed_sequence_bucketing_config_selects_exact_bucketed_sampler(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts().to_file(cuts_path)
    raw_config = OmegaConf.create(
        {
            "cuts_path": str(cuts_path),
            "force_finite": True,
            "shuffle": False,
            "num_workers": 0,
            "use_bucketing": True,
            "num_buckets": 2,
            "bucket_duration_bins": [100],
            "bucket_buffer_size": 17,
            "packing_buffer_size": 3,
            "concurrent_bucketing": False,
            "use_multimodal_sampling": True,
            "pretokenize": False,
            "batch_tokens": 10,
            "token_equivalent_duration": 1.0,
            "audio_token_estimator": {
                "preprocessor": {
                    "n_fft": 16000,
                    "hop_length": 16000,
                    "stft_pad_amount": 8000,
                },
                "subsampling": [],
            },
            "use_packed_sequence_sampling": True,
            "measure_total_length": False,
            "seed": 0,
            "shard_seed": 0,
        }
    )
    config = make_structured_with_schema_warnings(deepcopy(raw_config))

    sampler, _ = get_lhotse_sampler_from_config(config, global_rank=0, world_size=1, tokenizer=object())

    assert type(sampler) is PackedSequenceDynamicBucketingSampler
    assert sampler.buffer_size == 17
    assert sampler.packing_buffer_size == 3

    legacy_raw_config = deepcopy(raw_config)
    del legacy_raw_config["packing_buffer_size"]
    legacy_raw_config.shuffle_buffer_size = 5
    legacy_config = make_structured_with_schema_warnings(legacy_raw_config)
    legacy_sampler, _ = get_lhotse_sampler_from_config(
        legacy_config,
        global_rank=0,
        world_size=1,
        tokenizer=object(),
    )
    assert legacy_sampler.packing_buffer_size == 5


def test_best_fit_subset_is_exact_and_prefers_earlier_candidates():
    assert _select_best_fit_indices([6, 6, 3], capacity=6) == [0]
    assert _select_best_fit_indices([5, 3, 2], capacity=5) == [0]
    assert _select_best_fit_indices([4, 3, 2], capacity=5) == [1, 2]
    assert _select_best_fit_indices([3, 2, 2], capacity=4, max_items=1) == [0]


def _best_fit_by_enumeration(lengths, capacity, max_items=None):
    """The best-fit rule over all subsets: the largest total, then later items left out first."""
    largest_size = len(lengths) if max_items is None else min(max_items, len(lengths))
    subsets = [
        subset
        for size in range(largest_size + 1)
        for subset in itertools.combinations(range(len(lengths)), size)
        if sum(lengths[index] for index in subset) <= capacity
    ]

    def total(subset):
        return sum(lengths[index] for index in subset)

    def lateness(subset):
        return sum(1 << index for index in subset)

    if max_items is not None and max_items < len(lengths):
        # An item limit below the number of items prefers fewer items before earlier ones.
        return list(min(subsets, key=lambda subset: (-total(subset), len(subset), lateness(subset))))
    return list(min(subsets, key=lambda subset: (-total(subset), lateness(subset))))


def test_best_fit_subset_matches_enumeration():
    rng = random.Random(0)
    for _ in range(300):
        lengths = [rng.randint(0, 12) * rng.choice((1, 1, 160)) for _ in range(rng.randint(0, 9))]
        capacity = rng.choice((0, rng.randint(0, 40), rng.randint(0, 4000), sum(lengths) + 1))
        for max_items in (None, 0, 1, 2, len(lengths)):
            expected = _best_fit_by_enumeration(lengths, capacity, max_items)
            assert _select_best_fit_indices(lengths, capacity, max_items=max_items) == expected
    # No prefix of these items reaches a total near the capacity with few items left out.
    lengths = [10] + [7] * 12
    assert _select_best_fit_indices(lengths, capacity=55) == _best_fit_by_enumeration(lengths, capacity=55)


@pytest.mark.parametrize("grid, capacity", [(1, 8_000_000), (160, 8_000_037)], ids=["samples", "10ms-grid"])
def test_best_fit_subset_memory_stays_small_for_sample_budgets(grid, capacity):
    # 64 utterances of 0.1 to 40 s at 16 kHz, 500 s of audio per batch.
    rng = random.Random(0)
    lengths = [rng.randint(1_600 // grid, 640_000 // grid) * grid for _ in range(64)]

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    before = tracemalloc.get_traced_memory()[0]
    selected = _select_best_fit_indices(lengths, capacity)
    peak = tracemalloc.get_traced_memory()[1] - before
    if not was_tracing:
        tracemalloc.stop()

    assert sum(lengths[index] for index in selected) == capacity - capacity % grid
    assert peak < 16 * 2**20


def test_packed_fixed_bucket_config_selects_packed_sampler_and_preserves_caps(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts().to_file(cuts_path)
    config = make_structured_with_schema_warnings(
        OmegaConf.create(
            {
                "cuts_path": str(cuts_path),
                "force_finite": True,
                "shuffle": False,
                "num_workers": 0,
                "use_bucketing": True,
                "bucket_duration_bins": [5, 10],
                "bucket_batch_size": [2, 1],
                "concurrent_bucketing": False,
                "use_multimodal_sampling": True,
                "pretokenize": False,
                "batch_tokens": 10,
                "token_equivalent_duration": 1.0,
                "use_packed_sequence_sampling": True,
                "seed": 0,
                "shard_seed": 0,
            }
        )
    )

    sampler, _ = get_lhotse_sampler_from_config(config, global_rank=0, world_size=1, tokenizer=object())

    assert type(sampler) is PackedSequenceDynamicBucketingSampler
    assert sampler.constraint.max_examples_for_length(4) == 2
    assert sampler.constraint.max_examples_for_length(7) == 1
    assert sampler.constraint._internal.batch_tokens == 10
    assert sampler.constraint.bucket_duration_bins == [5, 10]
    assert sampler.constraint.bucket_batch_size == [2, 1]


def test_packed_fixed_bucket_config_requires_exact_token_budget(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts().to_file(cuts_path)
    config = make_structured_with_schema_warnings(
        OmegaConf.create(
            {
                "cuts_path": str(cuts_path),
                "bucket_duration_bins": [5, 10],
                "bucket_batch_size": [2, 1],
                "use_multimodal_sampling": True,
                "pretokenize": False,
                "token_equivalent_duration": 1.0,
                "use_packed_sequence_sampling": True,
            }
        )
    )

    with pytest.raises(ValueError, match="Packed per-bucket caps require batch_tokens"):
        get_lhotse_sampler_from_config(config, global_rank=0, world_size=1, tokenizer=object())


def test_packed_two_dimensional_fixed_buckets_preserve_legacy_sampler(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts().to_file(cuts_path)
    config = make_structured_with_schema_warnings(
        OmegaConf.create(
            {
                "cuts_path": str(cuts_path),
                "bucket_duration_bins": [[5, 10], [10, 20]],
                "bucket_batch_size": [2, 1],
                "use_multimodal_sampling": True,
                "pretokenize": False,
                "batch_tokens": 10,
                "token_equivalent_duration": 1.0,
                "use_packed_sequence_sampling": True,
            }
        )
    )

    sampler, _ = get_lhotse_sampler_from_config(config, global_rank=0, world_size=1, tokenizer=object())

    assert type(sampler) is DynamicBucketingSampler


def test_packed_fixed_buckets_filter_examples_above_highest_boundary(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((4.0, 11.0)).to_file(cuts_path)
    config = make_structured_with_schema_warnings(
        OmegaConf.create(
            {
                "cuts_path": str(cuts_path),
                "force_finite": True,
                "shuffle": False,
                "num_workers": 0,
                "use_bucketing": True,
                "bucket_duration_bins": [5, 10],
                "bucket_batch_size": [2, 1],
                "concurrent_bucketing": False,
                "use_multimodal_sampling": True,
                "pretokenize": False,
                "batch_tokens": 12,
                "token_equivalent_duration": 1.0,
                "audio_token_estimator": {
                    "preprocessor": {
                        "n_fft": 16000,
                        "hop_length": 16000,
                        "stft_pad_amount": 8000,
                    },
                    "subsampling": [],
                },
                "use_packed_sequence_sampling": True,
                "seed": 0,
                "shard_seed": 0,
            }
        )
    )
    sampler, _ = get_lhotse_sampler_from_config(config, global_rank=0, world_size=1, tokenizer=object())
    batches = list(sampler)

    assert _batch_ids(batches) == [["dummy-mono-cut-0000"]]


def test_packed_fixed_bucket_caps_intersect_global_batch_size(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((3.0, 2.0)).to_file(cuts_path)

    batches = list(
        _make_bucketed_sampler(
            CutSet.from_jsonl_lazy(cuts_path),
            batch_tokens=10,
            batch_size=1,
            duration_bins=(5,),
            bucket_batch_size=(2,),
        )
    )

    assert [len(batch) for batch in batches] == [1, 1]


def test_bucketed_packed_sampler_enforces_per_bucket_example_caps(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((7.0, 4.0, 6.0, 3.0)).to_file(cuts_path)

    batches = list(
        _make_bucketed_sampler(
            CutSet.from_jsonl_lazy(cuts_path),
            batch_tokens=10,
            packing_buffer_size=4,
            buffer_size=4,
            duration_bins=(5, 10),
            bucket_batch_size=(2, 1),
        )
    )

    assert sorted(cut.id for batch in batches for cut in batch) == [
        "dummy-mono-cut-0000",
        "dummy-mono-cut-0001",
        "dummy-mono-cut-0002",
        "dummy-mono-cut-0003",
    ]
    for batch in batches:
        bucket_index = 0 if max(cut.num_tokens for cut in batch) <= 5 else 1
        assert len(batch) <= (2, 1)[bucket_index]
    assert any(len(batch) == 2 for batch in batches)


def test_bucketed_packed_sampler_best_fits_beyond_prefix_and_enforces_cap(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts().to_file(cuts_path)

    batches = list(_make_bucketed_sampler(CutSet.from_jsonl_lazy(cuts_path), buffer_size=4))

    # A prefix batcher stops at the first 7-token example; best-fit packing
    # reaches past the non-fitting 4/6-token candidates for the 3-token item.
    assert _batch_ids(batches) == [
        ["dummy-mono-cut-0000", "dummy-mono-cut-0003"],
        ["dummy-mono-cut-0001", "dummy-mono-cut-0002"],
    ]
    assert [sum(cut.num_tokens for cut in batch) for batch in batches] == [10, 10]


def test_bucketed_packed_sampler_anchor_emits_every_example_without_starvation(
    tmp_path,
):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((6.0, 6.0, 4.0, 4.0, 4.0, 4.0)).to_file(cuts_path)

    batches = list(
        _make_bucketed_sampler(
            CutSet.from_jsonl_lazy(cuts_path),
            packing_buffer_size=4,
            buffer_size=6,
        )
    )

    assert _batch_ids(batches)[:2] == [
        ["dummy-mono-cut-0000", "dummy-mono-cut-0002"],
        ["dummy-mono-cut-0001", "dummy-mono-cut-0003"],
    ]
    assert sorted(cut_id for batch in _batch_ids(batches) for cut_id in batch) == [
        f"dummy-mono-cut-{index:04d}" for index in range(6)
    ]
    assert all(sum(cut.num_tokens for cut in batch) <= 10 for batch in batches)


def test_bucketed_packed_sampler_never_mixes_selected_buckets(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((2.0, 6.0, 2.0, 6.0, 2.0, 6.0, 2.0, 6.0)).to_file(cuts_path)
    short_ids = {f"dummy-mono-cut-{index:04d}" for index in (0, 2, 4, 6)}
    long_ids = {f"dummy-mono-cut-{index:04d}" for index in (1, 3, 5, 7)}

    batches = list(
        _make_bucketed_sampler(
            CutSet.from_jsonl_lazy(cuts_path),
            buffer_size=8,
            duration_bins=(4,),
        )
    )

    assert sorted(cut.id for batch in batches for cut in batch) == sorted(short_ids | long_ids)
    for batch in batches:
        batch_ids = {cut.id for cut in batch}
        assert batch_ids <= short_ids or batch_ids <= long_ids


def test_bucketed_packed_sampler_tuple_inputs(tmp_path):
    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"
    _make_cuts().to_file(first_path)
    _make_cuts((1.0, 1.0, 1.0, 1.0)).to_file(second_path)

    batches = list(
        _make_bucketed_sampler(
            CutSet.from_jsonl_lazy(first_path),
            CutSet.from_jsonl_lazy(second_path),
            buffer_size=4,
        )
    )

    assert all(isinstance(batch, tuple) and len(batch) == 2 for batch in batches)
    assert [_batch_ids([left]) for left, _ in batches] == [
        [["dummy-mono-cut-0000", "dummy-mono-cut-0003"]],
        [["dummy-mono-cut-0001", "dummy-mono-cut-0002"]],
    ]
    assert [[cut.id for cut in right] for _, right in batches] == [
        ["dummy-mono-cut-0000", "dummy-mono-cut-0003"],
        ["dummy-mono-cut-0001", "dummy-mono-cut-0002"],
    ]


def test_bucketed_packed_sampler_shuffle_is_deterministic_for_seed(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((6.0, 5.0, 4.0, 3.0, 2.0, 4.0, 3.0, 2.0)).to_file(cuts_path)

    def sample():
        return _batch_ids(
            list(
                _make_bucketed_sampler(
                    CutSet.from_jsonl_lazy(cuts_path),
                    packing_buffer_size=4,
                    buffer_size=8,
                    shuffle=True,
                    seed=31,
                )
            )
        )

    assert sample() == sample()


@pytest.mark.parametrize(
    ("drop_last", "expected_ids"),
    [
        (False, [0, 1, 2, 3]),
        (True, [0, 1]),
    ],
)
def test_bucketed_packed_sampler_finite_drop_last(tmp_path, drop_last, expected_ids):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((5.0, 5.0, 2.0, 2.0)).to_file(cuts_path)

    batches = list(
        _make_bucketed_sampler(
            CutSet.from_jsonl_lazy(cuts_path),
            buffer_size=4,
            drop_last=drop_last,
        )
    )

    assert [cut.id for batch in batches for cut in batch] == [f"dummy-mono-cut-{index:04d}" for index in expected_ids]


def test_bucketed_packed_sampler_indexed_resume_preserves_arbitrary_queue_removals(
    tmp_path,
):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts().to_file(cuts_path)
    create_jsonl_index(cuts_path)

    def make_source():
        return CutSet(LazyIndexedManifestIterator(cuts_path))

    sampler = _make_bucketed_sampler(make_source(), buffer_size=4)
    iterator = iter(sampler)
    assert _batch_ids([next(iterator)]) == [["dummy-mono-cut-0000", "dummy-mono-cut-0003"]]
    state = sampler.state_dict()
    assert state["packing_buffer_size"] == 4
    assert state["bucketer_state"]["bucket_tokens"][0] == [[1], [2]]
    expected_remaining = _batch_ids(_drain(iterator))

    resumed = _make_bucketed_sampler(make_source(), buffer_size=4, packing_buffer_size=1)
    resumed.load_state_dict(deepcopy(state))
    actual_remaining = _batch_ids(_drain(iter(resumed)))

    assert resumed.packing_buffer_size == 4
    assert actual_remaining == expected_remaining == [["dummy-mono-cut-0001", "dummy-mono-cut-0002"]]


def test_bucketed_packed_sampler_indexed_input_disables_concurrency_and_resumes_exactly(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((5.0,) * 20).to_file(cuts_path)
    create_jsonl_index(cuts_path)

    def make_sampler():
        return _make_bucketed_sampler(
            CutSet(LazyIndexedManifestIterator(cuts_path)),
            buffer_size=8,
            packing_buffer_size=4,
            concurrent=True,
        )

    sampler = make_sampler()
    # Lhotse turns concurrent bucketing off for checkpointable (indexed) inputs.
    assert not sampler.concurrent
    iterator = iter(sampler)
    next(iterator)
    assert sampler._bucketer._producer_thread is None
    state = sampler.state_dict()
    expected_remaining = _batch_ids(_drain(iterator))

    resumed = make_sampler()
    resumed.load_state_dict(deepcopy(state))
    actual_remaining = _batch_ids(_drain(iter(resumed)))

    assert actual_remaining == expected_remaining
    assert resumed._bucketer._producer_thread is None


def test_packed_sequence_sampler_backfills_and_enforces_exact_token_cap(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts().to_file(cuts_path)

    batches = list(_make_sampler(CutSet.from_jsonl_lazy(cuts_path)))

    assert _batch_ids(batches) == [
        ["dummy-mono-cut-0000", "dummy-mono-cut-0003"],
        ["dummy-mono-cut-0001", "dummy-mono-cut-0002"],
    ]
    assert [sum(cut.num_tokens for cut in batch) for batch in batches] == [10, 10]
    assert all(sum(cut.num_tokens for cut in batch) <= 10 for batch in batches)


def test_packed_sequence_sampler_enforces_output_token_cap(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts_with_tokens((7.0, 4.0, 6.0, 3.0), (8, 2, 2, 2)).to_file(cuts_path)

    # the best fit on the audio budget pairs the anchor with the last cut, which the output cap forbids
    batches = list(_make_sampler(CutSet.from_jsonl_lazy(cuts_path), batch_output_tokens=9))
    assert _batch_ids(batches) == [
        ["dummy-mono-cut-0000"],
        ["dummy-mono-cut-0001", "dummy-mono-cut-0002"],
        ["dummy-mono-cut-0003"],
    ]
    assert all(sum(cut.num_output_tokens for cut in batch) <= 9 for batch in batches)
    assert all(sum(cut.num_tokens for cut in batch) <= 10 for batch in batches)

    without_cap = list(_make_sampler(CutSet.from_jsonl_lazy(cuts_path)))
    assert _batch_ids(without_cap)[0] == ["dummy-mono-cut-0000", "dummy-mono-cut-0003"]


def test_packed_sequence_sampler_backfills_within_output_cap(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts_with_tokens((5.0, 5.0, 3.0, 2.0), (6, 6, 1, 1)).to_file(cuts_path)

    batches = list(_make_sampler(CutSet.from_jsonl_lazy(cuts_path), batch_output_tokens=8))

    # the exact fit [0, 1] has 12 output tokens; cut 1 is dropped and the two small cuts fill both budgets exactly
    assert _batch_ids(batches) == [
        ["dummy-mono-cut-0000", "dummy-mono-cut-0002", "dummy-mono-cut-0003"],
        ["dummy-mono-cut-0001"],
    ]
    assert [sum(cut.num_tokens for cut in batch) for batch in batches] == [10, 5]
    assert [sum(cut.num_output_tokens for cut in batch) for batch in batches] == [8, 6]


def test_bucketed_packed_sampler_enforces_output_token_cap(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts_with_tokens((7.0, 4.0, 6.0, 3.0), (8, 2, 2, 2)).to_file(cuts_path)

    batches = _drain(iter(_make_bucketed_sampler(CutSet.from_jsonl_lazy(cuts_path), batch_output_tokens=9)))

    assert _batch_ids(batches) == [
        ["dummy-mono-cut-0000"],
        ["dummy-mono-cut-0001", "dummy-mono-cut-0002"],
        ["dummy-mono-cut-0003"],
    ]


def test_packed_sequence_sampler_rejects_single_example_over_output_cap(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts_with_tokens((4.0, 4.0), (12, 2)).to_file(cuts_path)

    with pytest.raises(ValueError, match="output tokens.*exceed batch_output_tokens=10"):
        list(_make_sampler(CutSet.from_jsonl_lazy(cuts_path), batch_output_tokens=10))


def test_fit_output_cap_drops_largest_then_backfills():
    # the anchor at index 0 leaves 10 budget and 8 output tokens for the tail
    budgets, outputs = [4, 5, 5, 3, 2], [2, 6, 6, 1, 1]
    caps = dict(batch_tokens=14, output_cap=10)
    # the later of two equally large outputs is dropped, then the small candidates fill both budgets
    assert _fit_output_cap([0, 1], budgets, outputs, max_items=None, **caps) == [0, 2, 3]
    assert _fit_output_cap([0, 1], budgets, outputs, max_items=2, **caps) == [0, 2]
    assert _fit_output_cap([0], [4, 5, 3], [2, 4, 4], batch_tokens=14, output_cap=22, max_items=None) == [0, 1]
    with pytest.raises(ValueError, match="exceed batch_output_tokens=5"):
        _fit_output_cap([], [4], [6], batch_tokens=14, output_cap=5, max_items=None)


def test_packed_token_constraint_tracks_output_tokens():
    constraint = PackedTokenConstraint(batch_tokens=100, batch_output_tokens=10)
    example = SimpleNamespace(num_tokens=5, num_output_tokens=6)
    constraint.add(example)
    assert not constraint.exceeded() and constraint.close_to_exceeding()
    constraint.add(example)
    assert constraint.exceeded()
    constraint.reset()
    assert constraint.current_output == 0 and not constraint.exceeded()
    with pytest.raises(ValueError, match="batch_output_tokens"):
        PackedTokenConstraint(batch_tokens=100, batch_output_tokens=0)
    with pytest.raises(ValueError, match="requires use_packed_sequence_sampling"):
        MultimodalSamplingConstraint(token_equivalent_duration=1.0, batch_tokens=10, batch_output_tokens=5)


def test_packed_sequence_config_accepts_output_token_cap(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts().to_file(cuts_path)
    config = make_structured_with_schema_warnings(
        OmegaConf.create(
            {
                "cuts_path": str(cuts_path),
                "force_finite": True,
                "shuffle": False,
                "num_workers": 0,
                "use_multimodal_sampling": True,
                "pretokenize": False,
                "batch_tokens": 10,
                "batch_output_tokens": 20,
                "token_equivalent_duration": 1.0,
                "audio_token_estimator": {
                    "preprocessor": {"n_fft": 16000, "hop_length": 16000, "stft_pad_amount": 8000},
                    "subsampling": [],
                },
                "use_packed_sequence_sampling": True,
                "measure_total_length": False,
                "seed": 0,
                "shard_seed": 0,
            }
        )
    )

    sampler, _ = get_lhotse_sampler_from_config(config, global_rank=0, world_size=1, tokenizer=object())

    assert sampler.constraint.batch_output_tokens == 20
    assert sampler.constraint._internal.batch_output_tokens == 20


def _make_cuts_with_text(durations, texts):
    """Cuts whose single supervision carries ``texts[i]``, for tokenization with a prompt format."""
    cuts = []
    for index, (duration, text) in enumerate(zip(durations, texts)):
        cut = dummy_cut(index, duration=duration)
        supervision = SupervisionSegment(
            id=f"sup-{index}", recording_id=cut.recording_id, start=0.0, duration=duration, text=text
        )
        cuts.append(fastcopy(cut, supervisions=[supervision]))
    return CutSet.from_cuts(cuts)


@pytest.fixture(scope="module")
def plain_tokenizer(tmp_path_factory):
    tmpdir = tmp_path_factory.mktemp("packed_sampler_tokenizer")
    text_path = tmpdir / "text.txt"
    text_path.write_text("a short answer\na much longer answer with many more words in it\n" * 4)
    create_spt_model(
        str(text_path),
        vocab_size=64,
        sample_size=-1,
        do_lower_case=False,
        output_dir=str(tmpdir),
        remove_extra_whitespaces=True,
        bos=True,
        eos=True,
    )
    return SentencePieceTokenizer(str(tmpdir / "tokenizer.model"))


def _prompted_packed_config(cuts_path, *, batch_output_tokens, bucketing):
    options = {
        "cuts_path": str(cuts_path),
        "force_finite": True,
        "shuffle": False,
        "num_workers": 0,
        "use_multimodal_sampling": True,
        "pretokenize": True,
        "prompt_format": "plain",
        "batch_tokens": 10,
        "batch_output_tokens": batch_output_tokens,
        "token_equivalent_duration": 1.0,
        "audio_token_estimator": {
            "preprocessor": {"n_fft": 16000, "hop_length": 16000, "stft_pad_amount": 8000},
            "subsampling": [],
        },
        "use_packed_sequence_sampling": True,
        "measure_total_length": False,
        "seed": 0,
        "shard_seed": 0,
    }
    if bucketing:
        options.update(
            {"use_bucketing": True, "num_buckets": 2, "bucket_duration_bins": [100], "concurrent_bucketing": False}
        )
    return make_structured_with_schema_warnings(OmegaConf.create(options))


@pytest.mark.parametrize("bucketing", [False, True])
def test_output_token_cap_counts_prompted_answer_tokens(tmp_path, plain_tokenizer, bucketing):
    durations = (7.0, 4.0, 6.0, 3.0)
    long_answer = "a much longer answer with many more words in it " * 3
    texts = (long_answer, "a short answer", "a short answer", long_answer)
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts_with_text(durations, texts).to_file(cuts_path)
    # the answer lengths the prompt formatter produces: the cuts the audio budget would pair (0 and 3) exceed the cap
    answer_lengths = [
        len(tokenize_with_prompt(cut, plain_tokenizer, "plain").answer_ids)
        for cut in _make_cuts_with_text(durations, texts)
    ]
    cap = answer_lengths[0] + answer_lengths[3] - 1
    assert answer_lengths[1] + answer_lengths[2] <= cap

    config = _prompted_packed_config(cuts_path, batch_output_tokens=cap, bucketing=bucketing)
    sampler, _ = get_lhotse_sampler_from_config(config, global_rank=0, world_size=1, tokenizer=plain_tokenizer)
    batches = _drain(iter(sampler))

    assert sorted(cut.id for batch in batches for cut in batch) == sorted(f"dummy-mono-cut-{i:04d}" for i in range(4))
    assert all(sum(len(cut.answer_ids) for cut in batch) <= cap for batch in batches)
    assert all(sum(cut.num_tokens for cut in batch) <= 10 for batch in batches)
    assert not any({"dummy-mono-cut-0000", "dummy-mono-cut-0003"} <= set(cut.id for cut in batch) for batch in batches)


def test_output_token_cap_rejects_untokenized_cuts(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts().to_file(cuts_path)
    with pytest.raises(ValueError, match="batch_output_tokens needs tokenized examples"):
        list(_make_sampler(CutSet.from_jsonl_lazy(cuts_path), batch_output_tokens=9))


def test_packed_sequence_sampler_squeezes_around_large_next_candidate(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((9.0, 12.0, 4.0, 3.0)).to_file(cuts_path)

    batches = list(
        _make_sampler(
            CutSet.from_jsonl_lazy(cuts_path),
            batch_tokens=16,
            packing_buffer_size=4,
        )
    )

    assert _batch_ids(batches) == [
        [
            "dummy-mono-cut-0000",
            "dummy-mono-cut-0002",
            "dummy-mono-cut-0003",
        ],
        ["dummy-mono-cut-0001"],
    ]
    assert [sum(cut.num_tokens for cut in batch) for batch in batches] == [16, 12]


def test_packed_sequence_sampler_anchor_prevents_starvation(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((6.0, 6.0, 4.0, 4.0, 4.0, 4.0)).to_file(cuts_path)

    batches = list(
        _make_sampler(
            CutSet.from_jsonl_lazy(cuts_path),
            batch_tokens=10,
            packing_buffer_size=4,
        )
    )

    # Candidate 1 cannot fit beside candidate 0, but becomes the mandatory
    # anchor in the very next batch rather than being perpetually bypassed.
    assert _batch_ids(batches)[:2] == [
        ["dummy-mono-cut-0000", "dummy-mono-cut-0002"],
        ["dummy-mono-cut-0001", "dummy-mono-cut-0003"],
    ]
    assert sorted(cut_id for batch in _batch_ids(batches) for cut_id in batch) == [
        f"dummy-mono-cut-{index:04d}" for index in range(6)
    ]


def test_packed_sequence_sampler_preserves_batch_size_cap(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((2.0, 2.0, 2.0, 2.0)).to_file(cuts_path)

    batches = list(_make_sampler(CutSet.from_jsonl_lazy(cuts_path), batch_size=2))

    assert [len(batch) for batch in batches] == [2, 2]


def test_packed_sequence_sampler_preserves_quadratic_factor(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((5.0, 5.0)).to_file(cuts_path)

    batches = list(
        _make_sampler(
            CutSet.from_jsonl_lazy(cuts_path),
            quadratic_factor=10,
            packing_buffer_size=2,
        )
    )

    assert [len(batch) for batch in batches] == [1, 1]


def test_packed_sequence_validation_accepts_raw_config_without_optional_bucket_keys():
    config = OmegaConf.create(
        {
            "use_bucketing": False,
            "use_multimodal_sampling": True,
            "use_packed_sequence_sampling": True,
            "batch_tokens": 65536,
        }
    )

    _auto_detect_bucketing_and_validate_batch_size(config)

    assert config.use_bucketing is False


def test_packed_sequence_config_accepts_batch_size_cap(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts().to_file(cuts_path)
    config = make_structured_with_schema_warnings(
        OmegaConf.create(
            {
                "cuts_path": str(cuts_path),
                "force_finite": True,
                "num_workers": 0,
                "use_multimodal_sampling": True,
                "pretokenize": False,
                "batch_size": 2,
                "batch_tokens": 10,
                "token_equivalent_duration": 1.0,
                "audio_token_estimator": {
                    "preprocessor": {
                        "n_fft": 16000,
                        "hop_length": 16000,
                        "stft_pad_amount": 8000,
                    },
                    "subsampling": [],
                },
                "use_packed_sequence_sampling": True,
            }
        )
    )

    sampler, _ = get_lhotse_sampler_from_config(
        config,
        global_rank=0,
        world_size=1,
        tokenizer=object(),
    )

    assert all(len(batch) <= 2 for batch in sampler)


def test_packed_sequence_sampler_resume_preserves_packing_buffer(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts().to_file(cuts_path)
    create_jsonl_index(cuts_path)

    def make_source():
        return CutSet(LazyIndexedManifestIterator(cuts_path))

    sampler = _make_sampler(make_source())
    iterator = iter(sampler)
    assert _batch_ids([next(iterator)]) == [["dummy-mono-cut-0000", "dummy-mono-cut-0003"]]
    state = sampler.state_dict()
    assert state["packing_buffer_size"] == 4
    assert state["packing_buffer_tokens"] == [(1,), (2,)]
    expected_remaining = _batch_ids(_drain(iterator))

    resumed = _make_sampler(make_source(), packing_buffer_size=1)
    resumed.load_state_dict(deepcopy(state))
    actual_remaining = _batch_ids(_drain(iter(resumed)))

    assert resumed.packing_buffer_size == 4
    assert actual_remaining == expected_remaining == [["dummy-mono-cut-0001", "dummy-mono-cut-0002"]]


def test_packed_sequence_sampler_streaming_input_cannot_be_checkpointed(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts().to_file(cuts_path)
    sampler = _make_sampler(CutSet.from_jsonl_lazy(cuts_path))
    next(iter(sampler))
    with pytest.raises(RuntimeError, match="checkpointing requires indexed lazy inputs"):
        sampler.state_dict()


@pytest.mark.parametrize("make_sampler", [_make_sampler, _make_bucketed_sampler], ids=["packed", "bucketed"])
def test_indexed_packed_sampler_pending_roundtrip_and_next_epoch(tmp_path, make_sampler):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((7.0, 4.0, 6.0, 3.0) * 20).to_file(cuts_path)
    create_jsonl_index(cuts_path)

    def make():
        return make_sampler(CutSet(LazyIndexedManifestIterator(cuts_path)), packing_buffer_size=8)

    original = make()
    iterator = iter(original)
    prefix = _batch_ids([next(iterator) for _ in range(3)])
    checkpoint = deepcopy(original.state_dict())
    expected = _batch_ids(_drain(iterator))
    assert prefix and expected

    # A loaded state saved again before its first batch keeps the pending continuation.
    pending = make()
    pending.load_state_dict(deepcopy(checkpoint))
    checkpoint_again = deepcopy(pending.state_dict())
    resumed = make()
    resumed.load_state_dict(checkpoint_again)
    assert _batch_ids(_drain(iter(resumed))) == expected

    original.set_epoch(1)
    resumed.set_epoch(1)
    assert _batch_ids(_drain(iter(resumed))) == _batch_ids(_drain(iter(original)))


def test_packed_sequence_sampler_indexed_state_contains_only_origin_tokens(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts().to_file(cuts_path)
    create_jsonl_index(cuts_path)
    sampler = _make_sampler(CutSet(LazyIndexedManifestIterator(cuts_path)))
    iterator = iter(sampler)
    next(iterator)

    live_buffer = list(sampler._batcher.reuse_cuts_buffer)
    state = sampler.state_dict()

    assert state["packing_buffer_tokens"] == [(1,), (2,)]
    assert all(
        isinstance(token, int) for candidate_tokens in state["packing_buffer_tokens"] for token in candidate_tokens
    )
    live_buffer[0][0].custom["mutated_after_snapshot"] = True
    assert state["packing_buffer_tokens"] == [(1,), (2,)]


def test_packed_sequence_sampler_indexed_tuple_source_resume(tmp_path):
    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"
    _make_cuts().to_file(first_path)
    _make_cuts((1.0, 1.0, 1.0, 1.0)).to_file(second_path)
    create_jsonl_index(first_path)
    create_jsonl_index(second_path)

    def make_sources():
        return (
            CutSet(LazyIndexedManifestIterator(first_path)),
            CutSet(LazyIndexedManifestIterator(second_path)),
        )

    sampler = _make_sampler(*make_sources())
    iterator = iter(sampler)
    first_batch = next(iterator)
    assert isinstance(first_batch, tuple)
    assert _batch_ids([first_batch[0]]) == [["dummy-mono-cut-0000", "dummy-mono-cut-0003"]]
    state = sampler.state_dict()
    assert state["packing_buffer_tokens"] == [(1, 1), (2, 2)]
    expected = [(_batch_ids([left]), _batch_ids([right])) for left, right in _drain(iterator)]

    resumed = _make_sampler(*make_sources())
    resumed.load_state_dict(deepcopy(state))
    actual = [(_batch_ids([left]), _batch_ids([right])) for left, right in _drain(iter(resumed))]

    assert actual == expected


def test_packed_sequence_sampler_multiworker_stateful_resume(tmp_path):
    stateful_dataloader = pytest.importorskip("torchdata.stateful_dataloader")
    StatefulDataLoader = stateful_dataloader.StatefulDataLoader
    cuts_path = tmp_path / "cuts.jsonl"
    CutSet.from_cuts(dummy_cut(index, duration=[7.0, 4.0, 6.0, 3.0][index % 4]) for index in range(160)).to_file(
        cuts_path
    )
    create_jsonl_index(cuts_path)

    def make_loader():
        source = CutSet(LazyIndexedManifestIterator(cuts_path))
        wrapper = IterableDatasetWrapper(
            IdentityDataset(),
            _make_sampler(source, packing_buffer_size=16),
        )
        return StatefulDataLoader(
            wrapper,
            batch_size=None,
            num_workers=2,
            persistent_workers=True,
            snapshot_every_n_steps=1,
            timeout=10,
        )

    def consume(loader):
        return _batch_ids(list(loader))

    full = make_loader()
    expected = consume(full)
    full._iterator._shutdown_workers()

    partial = make_loader()
    iterator = iter(partial)
    prefix = _batch_ids([next(iterator) for _ in range(24)])
    state = partial.state_dict()
    partial._iterator._shutdown_workers()

    resumed = make_loader()
    resumed.load_state_dict(deepcopy(state))
    suffix = consume(resumed)
    resumed._iterator._shutdown_workers()

    assert prefix + suffix == expected


def test_packed_sequence_sampler_rejects_single_example_over_budget():
    cuts = CutSet.from_cuts([dummy_cut(0, duration=11.0)])
    with pytest.warns(UserWarning, match="eagerly read CutSet"):
        sampler = _make_sampler(cuts)
    iterator = iter(sampler)
    with pytest.raises(ValueError, match="individual example.*exceeds batch_tokens=10"):
        next(iterator)


def test_packed_sequence_sampler_rejects_invalid_buffer_size():
    with pytest.raises(ValueError, match="positive packing-buffer size"):
        _make_sampler(_make_cuts(), packing_buffer_size=0)


def _make_dp_sampler(cuts, rank, world, quadratic_factor, batch_tokens=100, buffer=64):
    return PackedSequenceDynamicCutSampler(
        cuts,
        constraint=MultimodalSamplingConstraint(
            token_equivalent_duration=1.0,
            audio_token_estimator=AudioTokenEstimator.from_config(
                {"preprocessor": {"n_fft": 16000, "hop_length": 16000, "stft_pad_amount": 8000}, "subsampling": []},
                sample_rate=16000,
            ),
            batch_tokens=batch_tokens,
            measure_total_length=False,
            use_packed_sequence_sampling=True,
        ),
        shuffle=False,
        packing_buffer_size=buffer,
        seed=0,
        dp_rank=rank,
        dp_world_size=world,
        dp_balance_quadratic_factor=quadratic_factor,
    )


def _dp_durations(n=2000, seed=1):

    rng = random.Random(seed)
    # Cap of 100 tokens (1 token per second): mostly short documents and ~3% long ones, like 20-60k-token documents
    # at a 131k-token cap.
    return [
        float(rng.choice([1, 1, 2, 2, 3, 4])) if rng.random() > 0.03 else float(rng.randint(15, 45)) for _ in range(n)
    ]


def _dp_steps(quadratic_factor, world=8, n=2000, seed=1):
    durations = _dp_durations(n, seed)
    streams = [
        list(_make_dp_sampler(_make_cuts(durations), r, world, quadratic_factor, buffer=512)) for r in range(world)
    ]
    assert len({len(s) for s in streams}) == 1  # lockstep: every rank yields the same number of steps
    return list(zip(*streams))


def _bin_cost(batch, quadratic_factor=55.0):
    return sum(c.duration + c.duration**2 / quadratic_factor for c in batch)


@pytest.mark.parametrize("quadratic_factor", [None, 55.0])
def test_dp_balanced_packing_partitions_one_global_step_per_rank(quadratic_factor):
    seen = set()
    for step in _dp_steps(quadratic_factor):
        ids = [{c.id for c in batch} for batch in step]
        assert all(ids)  # every rank gets data
        assert sum(len(i) for i in ids) == len(set().union(*ids))  # disjoint bins within a step
        assert all(sum(c.duration for c in batch) <= 100 for batch in step)  # token cap (1 token per second)
        step_ids = set().union(*ids)
        assert not step_ids & seen  # no example is used twice
        seen |= step_ids
    assert len(seen) > 1800


def test_dp_balanced_packing_fills_every_rank_to_the_token_cap():
    # Without the cost re-balancing, every rank's bin is filled to (nearly) the full token budget, so the per-rank
    # token totals of a step differ by a few tokens at most (the end of the finite stream excepted).
    steps = _dp_steps(None)[:-2]
    totals = [[sum(c.duration for c in batch) for batch in step] for step in steps]
    assert min(min(t) for t in totals) >= 95
    assert sum(max(t) - min(t) for t in totals) / len(totals) <= 2


def test_dp_balanced_packing_balances_the_per_rank_compute_cost():
    # The step lasts as long as its costliest rank: the cost re-balancing brings the max / mean per-rank cost of a
    # step close to 1 (it is ~1.1 for token-balanced bins when long documents are present).
    def imbalance(steps):
        ratios = [max(map(_bin_cost, step)) / (sum(map(_bin_cost, step)) / len(step)) for step in steps]
        return sum(ratios) / len(ratios)

    plain, balanced = imbalance(_dp_steps(None)[:-2]), imbalance(_dp_steps(55.0)[:-2])
    assert balanced < 1.05 < plain


def test_dp_balanced_packing_raises_tokens_per_modeled_step_cost():
    # A cost-model proxy, not a throughput measurement: tokens divided by the summed cost of each step's costliest
    # rank under the same cost model (n + n^2 / 55 per document) that the balancing optimizes.
    def tokens_per_modeled_cost(steps):
        tokens = sum(c.duration for step in steps for batch in step for c in batch)
        return tokens / sum(max(map(_bin_cost, step)) for step in steps)

    plain, balanced = tokens_per_modeled_cost(_dp_steps(None)), tokens_per_modeled_cost(_dp_steps(55.0))
    assert balanced > 1.08 * plain


def test_dp_balanced_packing_grows_pool_beyond_buffer_size():
    # A tiny packing_buffer_size cannot hold world * batch_tokens; the pool must grow instead of ending the stream.
    durations = [5.0] * 400
    world = 4
    streams = [list(_make_dp_sampler(_make_cuts(durations), r, world, None, buffer=8)) for r in range(world)]
    assert len(streams[0]) >= 4 and len({len(s) for s in streams}) == 1
    assert all(sum(c.duration for c in batch) == 100 for step in zip(*streams) for batch in step)


def test_dp_balanced_packing_resume_reproduces_the_remaining_batches(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts(_dp_durations(n=2000)).to_file(cuts_path)
    create_jsonl_index(cuts_path)

    def make_source():
        return CutSet(LazyIndexedManifestIterator(cuts_path))

    world, consumed = 4, 3
    expected, resumed = [], []
    for rank in range(world):
        sampler = _make_dp_sampler(make_source(), rank, world, 55.0, buffer=128)
        iterator = iter(sampler)
        for _ in range(consumed):
            next(iterator)
        state = sampler.state_dict()
        expected.append(_batch_ids(_drain(iterator)))

        restored = _make_dp_sampler(make_source(), rank, world, 55.0, buffer=128)
        restored.load_state_dict(deepcopy(state))
        resumed.append(_batch_ids(_drain(iter(restored))))

    assert resumed == expected
    assert len({len(r) for r in resumed}) == 1 and len(resumed[0]) > 0  # ranks stay in lockstep after resume
    for step in zip(*resumed):  # and keep disjoint bins
        ids = [set(batch) for batch in step]
        assert sum(map(len, ids)) == len(set().union(*ids))


def _dp_config(tmp_path, **overrides):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts().to_file(cuts_path)
    options = {
        "cuts_path": str(cuts_path),
        "force_finite": True,
        "force_iterable_dataset": True,
        "num_workers": 0,
        "use_multimodal_sampling": True,
        "pretokenize": False,
        "batch_tokens": 10,
        "token_equivalent_duration": 1.0,
        "audio_token_estimator": {
            "preprocessor": {"n_fft": 16000, "hop_length": 16000, "stft_pad_amount": 8000},
            "subsampling": [],
        },
        "use_packed_sequence_sampling": True,
        "use_bucketing": False,
        "measure_total_length": False,
        "seed": 0,
        "shard_seed": 0,
        "dp_balanced_packing": True,
        "dp_balance_quadratic_factor": 1000.0,
    }
    options.update(overrides)
    return make_structured_with_schema_warnings(OmegaConf.create(options))


def test_dp_balanced_packing_config_passes_the_dp_rank_to_the_sampler(tmp_path):
    # An integer shard_seed on a non-indexed source is accepted on 8 ranks: the replicated stream is intended.
    sampler, use_iterable_dataset = get_lhotse_sampler_from_config(
        _dp_config(tmp_path), global_rank=3, world_size=8, tokenizer=object()
    )

    assert use_iterable_dataset
    assert type(sampler) is PackedSequenceDynamicCutSampler
    assert (sampler.dp_rank, sampler.dp_world_size, sampler.dp_balance_quadratic_factor) == (3, 8, 1000.0)
    # The data stream itself is replicated: the sampler does not shard it by rank.
    assert (sampler.rank, sampler.world_size) == (0, 1)


def test_dp_balanced_packing_is_off_by_default(tmp_path):
    sampler, _ = get_lhotse_sampler_from_config(
        _dp_config(tmp_path, dp_balanced_packing=False, shard_seed="randomized"),
        global_rank=3,
        world_size=8,
        tokenizer=object(),
    )

    assert (sampler.dp_rank, sampler.dp_world_size) == (0, 1)


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"force_iterable_dataset": False, "force_map_dataset": True}, "requires an iterable dataset"),
        ({"use_packed_sequence_sampling": False}, "requires use_packed_sequence_sampling"),
    ],
)
def test_dp_balanced_packing_rejects_unsupported_configs(tmp_path, overrides, match):
    with pytest.raises(ValueError, match=match):
        get_lhotse_sampler_from_config(
            _dp_config(tmp_path, **overrides), global_rank=0, world_size=2, tokenizer=object()
        )


def test_dp_balanced_packing_rejects_invalid_rank():
    with pytest.raises(ValueError, match="dp_rank must be in"):
        _make_dp_sampler(_make_cuts(), rank=2, world=2, quadratic_factor=None)


def test_dp_balanced_packing_rejects_resume_with_a_different_world_size(tmp_path):
    cuts = CutSet(LazyIndexedManifestIterator(_write_uniform_cuts(tmp_path / "cuts.jsonl", 400, index=True)))
    sampler = _make_dp_sampler(cuts, rank=0, world=4, quadratic_factor=None)
    iterator = iter(sampler)
    next(iterator)
    state = sampler.state_dict()
    assert state["dp_world_size"] == 4

    with pytest.raises(ValueError, match="dp_world_size=4 with dp_world_size=2"):
        _make_dp_sampler(cuts, rank=0, world=2, quadratic_factor=None).load_state_dict(state)


def test_dp_balanced_packing_dataloader_gives_each_rank_its_own_bin_of_a_shared_stream(tmp_path, monkeypatch):
    import os

    from nemo.collections.common.data.lhotse.dataloader import get_lhotse_dataloader_from_config

    for name in ("RANK", "WORLD_SIZE", "LHOTSE_PROCESS_SEED"):
        monkeypatch.delenv(name, raising=False)

    cuts_path = tmp_path / "stream.jsonl"
    _make_cuts([1.0, 2.0, 3.0, 4.0, 5.0] * 20).to_file(cuts_path)
    config = OmegaConf.to_container(_dp_config(tmp_path, cuts_path=str(cuts_path), batch_tokens=20, shuffle=True))
    world = 3
    streams = []
    for rank in range(world):
        loader = get_lhotse_dataloader_from_config(
            config, global_rank=rank, world_size=world, dataset=IdentityDataset(), tokenizer=object()
        )
        # The data stream is replicated: every rank's (main-process) iterator is seeded and partitioned as rank 0 of 1.
        assert (os.environ["RANK"], os.environ["WORLD_SIZE"], os.environ["LHOTSE_PROCESS_SEED"]) == ("0", "1", "0")
        streams.append([[cut.id for cut in batch] for batch in loader])

    assert len({len(s) for s in streams}) == 1 and len(streams[0]) >= 5  # lockstep
    seen = set()
    for step in zip(*streams):
        ids = [set(batch) for batch in step]
        assert all(ids) and sum(map(len, ids)) == len(set().union(*ids))  # disjoint bins of one shared step
        assert not set().union(*ids) & seen
        seen |= set().union(*ids)


@pytest.mark.parametrize("num_workers", [0, 2])
def test_dp_balanced_packing_stateful_dataloader_resumes_every_rank(tmp_path, _clean_worker_env, num_workers):
    pytest.importorskip("torchdata.stateful_dataloader")
    cuts_path = tmp_path / "stream.jsonl"
    _make_cuts(_dp_durations(n=1000)).to_file(cuts_path)
    create_jsonl_index(cuts_path)
    config = OmegaConf.to_container(
        _dp_config(
            tmp_path,
            cuts_path=str(cuts_path),
            batch_tokens=100,
            indexed=True,
            use_stateful_dataloader=True,
            num_workers=num_workers,
        )
    )
    world, consumed = 2, 4

    def make_loader(rank):
        return get_lhotse_dataloader_from_config(
            deepcopy(config), global_rank=rank, world_size=world, dataset=IdentityDataset(), tokenizer=object()
        )

    expected = [_batch_ids(list(make_loader(rank))) for rank in range(world)]
    prefixes, per_rank = [], []
    for rank in range(world):
        loader = make_loader(rank)
        iterator = iter(loader)
        prefixes.append(_batch_ids([next(iterator) for _ in range(consumed)]))
        # Without torch.distributed, each rank's state holds only its own entry: gather them by hand.
        per_rank.extend(deepcopy(loader.state_dict()["train_dataloader_per_rank"]))
        del iterator, loader
    resumed = []
    for rank in range(world):
        loader = make_loader(rank)
        loader.load_state_dict({"train_dataloader_per_rank": per_rank})
        resumed.append(prefixes[rank] + _batch_ids(list(loader)))

    assert resumed == expected
    _assert_shared_stream_steps(resumed)


def _cut_index(cut):
    return int(cut.id.rsplit("-", 1)[-1])


def _assert_shared_stream_steps(streams):
    """Every rank yields the same number of batches, and each step's batches are disjoint and never repeated."""
    assert len({len(stream) for stream in streams}) == 1  # lockstep
    seen = set()
    for step in zip(*streams):
        ids = [set(batch) for batch in step]
        assert all(ids)
        union = set().union(*ids)
        assert sum(map(len, ids)) == len(union)
        assert not union & seen
        seen |= union
    return seen


def _load_rank_streams(config, world, dataset=None, key=lambda cut: cut.id):
    from nemo.collections.common.data.lhotse.dataloader import get_lhotse_dataloader_from_config

    streams = []
    for rank in range(world):
        loader = get_lhotse_dataloader_from_config(
            deepcopy(config),
            global_rank=rank,
            world_size=world,
            dataset=dataset if dataset is not None else IdentityDataset(),
            tokenizer=object(),
        )
        streams.append([[key(cut) for cut in batch] for batch in loader])
    return streams


@pytest.fixture
def _clean_worker_env(monkeypatch):
    from lhotse.dataset.dataloading import LHOTSE_PROCESS_SEED, LHOTSE_USE_WORKER_PARTITION

    for name in ("RANK", "WORLD_SIZE", LHOTSE_PROCESS_SEED, LHOTSE_USE_WORKER_PARTITION):
        monkeypatch.delenv(name, raising=False)


def _write_uniform_cuts(path, count, begin=0, duration=5.0, index=False):
    CutSet.from_cuts(dummy_cut(begin + i, duration=duration) for i in range(count)).to_file(path)
    if index:
        create_jsonl_index(path)
    return str(path)


def _two_source_dp_config(tmp_path, **overrides):
    first = _write_uniform_cuts(tmp_path / "first.jsonl", 150)
    second = _write_uniform_cuts(tmp_path / "second.jsonl", 150, begin=1000)
    config = OmegaConf.to_container(_dp_config(tmp_path, dp_balance_quadratic_factor=None))
    del config["cuts_path"]
    config["input_cfg"] = [
        {"type": "lhotse", "cuts_path": first, "weight": 1.0},
        {"type": "lhotse", "cuts_path": second, "weight": 1.0},
    ]
    config.update(overrides)
    return config


@pytest.mark.parametrize(
    "overrides",
    [
        {"shard_seed": "trng"},
        {"shard_seed": "randomized"},  # without workers, "randomized" reads the rank-local global RNG
        {"shard_seed": "randomized", "num_workers": 2, "nested_shard_seed": "trng"},
        {"shard_seed": 7, "nested_shard_seed": "trng"},
    ],
)
def test_dp_balanced_packing_rejects_rank_divergent_stream_seeds(tmp_path, _clean_worker_env, overrides):
    overrides = dict(overrides)
    nested = overrides.pop("nested_shard_seed", None)
    config = _two_source_dp_config(tmp_path, **overrides)
    if nested is not None:
        # The nested group's blend of both sources is seeded with the nested value.
        config["input_cfg"] = [{"type": "group", "shard_seed": nested, "input_cfg": config["input_cfg"]}]
    with pytest.raises(ValueError, match="dp_balanced_packing requires shard_seed"):
        _load_rank_streams(config, world=3)


def test_dp_balanced_packing_with_the_default_shard_seed_is_rejected(tmp_path, _clean_worker_env):
    config = _two_source_dp_config(tmp_path)
    del config["shard_seed"]  # the default is "trng"
    with pytest.raises(ValueError, match="dp_balanced_packing requires shard_seed"):
        _load_rank_streams(config, world=3)


@pytest.mark.parametrize("shard_seed, num_workers", [(7, 0), ("randomized", 2)])
def test_dp_balanced_packing_two_source_blend_gives_disjoint_bins(
    tmp_path, _clean_worker_env, shard_seed, num_workers
):
    config = _two_source_dp_config(tmp_path, shard_seed=shard_seed, num_workers=num_workers)
    streams = _load_rank_streams(config, world=3)
    if num_workers == 0:
        seen = _assert_shared_stream_steps(streams)
        assert len(seen) == 300  # every example of both sources exactly once
    else:
        # Non-indexed sources are read whole by every worker; each worker's steps still split one shared stream.
        assert len({len(stream) for stream in streams}) == 1
        for step in zip(*streams):
            ids = [set(batch) for batch in step]
            assert all(ids) and sum(map(len, ids)) == len(set().union(*ids))


def _multi_config(tmp_path, sampler_fusion, num_workers, top=None, children=None):
    child = {
        "use_multimodal_sampling": True,
        "pretokenize": False,
        "batch_tokens": 10,
        "token_equivalent_duration": 1.0,
        "audio_token_estimator": {
            "preprocessor": {"n_fft": 16000, "hop_length": 16000, "stft_pad_amount": 8000},
            "subsampling": [],
        },
        "use_packed_sequence_sampling": True,
        "use_bucketing": False,
        "measure_total_length": False,
        "force_iterable_dataset": True,
    }
    config = {
        "multi_config": True,
        "seed": 0,
        "shard_seed": 0,
        "shuffle": False,
        "indexed": True,
        "force_finite": True,
        "num_workers": num_workers,
        "sampler_fusion": sampler_fusion,
        "a": {**child, "cuts_path": _write_uniform_cuts(tmp_path / "a.jsonl", 150, index=True)},
        "b": {**child, "cuts_path": _write_uniform_cuts(tmp_path / "b.jsonl", 150, begin=1000, index=True)},
    }
    if sampler_fusion == "randomized_round_robin":
        config["sampler_weights"] = {"a": 1.0, "b": 1.0}
    config.update(top or {})
    for name, options in (children or {}).items():
        config[name].update(options)
    return config


@pytest.mark.parametrize("num_workers", [0, 2])
@pytest.mark.parametrize("sampler_fusion", ["round_robin", "randomized_round_robin", "zip"])
def test_dp_balanced_packing_multi_config_uses_the_top_level_options(
    tmp_path, _clean_worker_env, sampler_fusion, num_workers
):
    from nemo.collections.common.data.lhotse.dataloader import get_lhotse_dataloader_from_config

    config = _multi_config(
        tmp_path,
        sampler_fusion,
        num_workers,
        top={"dp_balanced_packing": True, "dp_balance_quadratic_factor": 55.0},
    )
    world = 3
    loader = get_lhotse_dataloader_from_config(
        deepcopy(config), global_rank=2, world_size=world, dataset=IdentityDataset(), tokenizer=object()
    )
    for sampler in loader.dataset.sampler.samplers:
        assert (sampler.dp_rank, sampler.dp_world_size, sampler.dp_balance_quadratic_factor) == (2, world, 55.0)

    seen = _assert_shared_stream_steps(_load_rank_streams(config, world))
    # The indexed sources are partitioned by dataloading worker only, never a second time by rank.
    assert seen == {f"dummy-mono-cut-{i:04d}" for i in [*range(150), *range(1000, 1150)]}


@pytest.mark.parametrize(
    "top, child",
    [
        ({}, {"dp_balanced_packing": True}),
        ({"dp_balanced_packing": True}, {"dp_balanced_packing": False}),
        ({"dp_balanced_packing": True}, {"dp_balance_quadratic_factor": 55.0}),
    ],
)
def test_dp_balanced_packing_multi_config_rejects_conflicting_sub_configs(tmp_path, _clean_worker_env, top, child):
    from nemo.collections.common.data.lhotse.dataloader import get_lhotse_dataloader_from_config

    config = _multi_config(tmp_path, "round_robin", 0, top=top, children={"a": child})
    with pytest.raises(ValueError, match="conflicts with the loader-wide value"):
        get_lhotse_dataloader_from_config(
            config, global_rank=0, world_size=2, dataset=IdentityDataset(), tokenizer=object()
        )


@pytest.mark.parametrize("dp_balance_quadratic_factor", [None, 1000.0])
@pytest.mark.parametrize("cap", ["quadratic_factor", "batch_output_tokens"])
def test_dp_balanced_packing_enforces_effective_and_output_token_caps(
    tmp_path, _clean_worker_env, cap, dp_balance_quadratic_factor
):
    cuts_path = tmp_path / "caps.jsonl"
    # Six 5-token examples, each with 6 output tokens: any pair breaks either cap below, so every bin is a singleton.
    _make_cuts_with_tokens([5.0] * 6, [6] * 6).to_file(cuts_path)
    overrides = {"quadratic_factor": 10.0} if cap == "quadratic_factor" else {"batch_output_tokens": 8}
    config = OmegaConf.to_container(
        _dp_config(
            tmp_path, cuts_path=str(cuts_path), dp_balance_quadratic_factor=dp_balance_quadratic_factor, **overrides
        )
    )
    streams = _load_rank_streams(config, world=2, key=lambda cut: cut)

    ids = _assert_shared_stream_steps([[[cut.id for cut in batch] for batch in stream] for stream in streams])
    assert len(ids) == 6
    for batch in (batch for stream in streams for batch in stream):
        assert sum(math.ceil(c.duration + c.duration**2 / 10.0) for c in batch) <= 10 or cap != "quadratic_factor"
        assert sum(len(c.supervisions[0].tokens) for c in batch) <= 8 or cap != "batch_output_tokens"
        assert len(batch) == 1


@pytest.mark.parametrize(
    "durations, drop_last, expected_ids",
    [
        ([1.0] * 4, False, 4),  # a partial last step still gives every rank a batch
        ([1.0] * 4, True, 0),  # with drop_last, a partial last step is dropped on every rank
        ([5.0] * 8, True, 8),  # full last steps are kept
    ],
)
def test_dp_balanced_packing_finite_tail(tmp_path, _clean_worker_env, durations, drop_last, expected_ids):
    cuts_path = tmp_path / "tail.jsonl"
    _make_cuts(durations).to_file(cuts_path)
    config = OmegaConf.to_container(_dp_config(tmp_path, cuts_path=str(cuts_path), drop_last=drop_last))

    streams = _load_rank_streams(config, world=2)

    seen = _assert_shared_stream_steps(streams)
    assert len(seen) == expected_ids


@pytest.mark.parametrize("dp_balance_quadratic_factor", [None, 55.0, 72000.0])
@pytest.mark.parametrize(
    "durations, expected_ids",
    [
        ([1.0, 1.0, 4.0], 3),  # the cost target defers the 4-token example; it must join the last step
        ([1.0, 1.0, 6.0, 3.0], 4),
        ([1.0, 1.0, 10.0], 3),  # fits only after re-partitioning the last step: [10] and [1, 1]
        ([5.0, 6.0, 2.0, 4.0, 3.0], 5),  # the token partition [5, 2, 3] / [6, 4] keeps all five
        ([6.0, 5.0, 4.0, 3.0, 2.0], 5),  # only best-fit decreasing places all five: [6, 4] / [5, 3, 2]
        ([3.0, 8.0, 3.0, 7.0, 3.0], 5),  # the token plan [3, 7] / [8] leaves [3, 3] for one more step
        ([10.0, 10.0, 10.0], 2),  # the third example fits in no bin of the last step and is dropped
    ],
)
def test_dp_balanced_packing_finite_tail_keeps_examples_that_fit(
    tmp_path, _clean_worker_env, durations, expected_ids, dp_balance_quadratic_factor
):
    cuts_path = tmp_path / "tail.jsonl"
    _make_cuts(durations).to_file(cuts_path)
    config = OmegaConf.to_container(
        _dp_config(tmp_path, cuts_path=str(cuts_path), dp_balance_quadratic_factor=dp_balance_quadratic_factor)
    )

    streams = _load_rank_streams(config, world=2, key=lambda cut: cut)

    seen = _assert_shared_stream_steps([[[cut.id for cut in batch] for batch in stream] for stream in streams])
    assert len(seen) == expected_ids
    assert all(sum(cut.duration for cut in batch) <= 10 for stream in streams for batch in stream)


@pytest.mark.parametrize(
    "output_tokens, expected_ids",
    [
        ([6, 1, 3], 3),  # the remainder joins the bin whose output tokens leave room for it
        ([6, 6, 3], 2),  # any pair exceeds batch_output_tokens=8, so the remainder is dropped
    ],
)
def test_dp_balanced_packing_finite_tail_respects_the_output_token_cap(
    tmp_path, _clean_worker_env, output_tokens, expected_ids
):
    cuts_path = tmp_path / "tail.jsonl"
    _make_cuts_with_tokens([1.0, 1.0, 4.0], output_tokens).to_file(cuts_path)
    config = OmegaConf.to_container(
        _dp_config(tmp_path, cuts_path=str(cuts_path), batch_output_tokens=8, dp_balance_quadratic_factor=55.0)
    )

    streams = _load_rank_streams(config, world=2, key=lambda cut: cut)

    seen = _assert_shared_stream_steps([[[cut.id for cut in batch] for batch in stream] for stream in streams])
    assert len(seen) == expected_ids
    for batch in (batch for stream in streams for batch in stream):
        assert sum(len(cut.supervisions[0].tokens) for cut in batch) <= 8
        assert sum(cut.duration for cut in batch) <= 10


@pytest.mark.parametrize("drop_last", [False, True])
def test_dp_balanced_packing_fewer_examples_than_ranks_stops_every_rank(drop_last):
    world = 4
    streams, discarded = [], []
    for rank in range(world):
        sampler = _make_dp_sampler(_make_cuts([1.0, 2.0, 3.0]), rank, world, 55.0)
        sampler.drop_last = drop_last
        streams.append(list(sampler))
        discarded.append(sampler.diagnostics.discarded_cuts)
    assert streams == [[]] * world
    assert discarded == [3] * world


@pytest.mark.parametrize("quadratic_factor", [55.0, 72000.0])
def test_dp_balanced_packing_never_starves_the_oldest_example(quadratic_factor):
    # A continuing stream where cost balancing prefers 6+3 pairs: the leading 1-token example must not be deferred.
    durations = [1.0] + [6.0, 3.0] * 400
    world, steps = 2, 100
    streams = [
        list(
            islice(
                _make_dp_sampler(_make_cuts(durations), rank, world, quadratic_factor, batch_tokens=10, buffer=8),
                steps,
            )
        )
        for rank in range(world)
    ]
    assert [len(stream) for stream in streams] == [steps] * world
    emitted = set()
    for step in zip(*streams):
        indices = [{_cut_index(cut) for cut in batch} for batch in step]
        union = set().union(*indices)
        assert sum(map(len, indices)) == len(union) and not union & emitted
        assert all(sum(cut.duration for cut in batch) <= 10 for batch in step)
        # Bounded waiting: the oldest example not yet emitted is emitted in this step.
        assert min(set(range(len(durations))) - emitted) in union
        emitted |= union


@pytest.mark.parametrize(
    "overrides",
    [
        {"use_packed_sequence_sampling": False, "use_bucketing": True, "num_buckets": 2},
        {"use_bucketing": True, "num_buckets": 2},
        {"bucket_duration_bins": [5, 10]},  # enables bucketing indirectly
        {"use_bucketing": True, "num_buckets": 2, "use_multimodal_sampling": False, "batch_duration": 10.0},
    ],
)
def test_dp_balanced_packing_rejects_bucketing(tmp_path, overrides):
    with pytest.raises(ValueError, match="requires use_bucketing=false"):
        get_lhotse_sampler_from_config(
            _dp_config(tmp_path, **overrides), global_rank=0, world_size=3, tokenizer=object()
        )


class _GlobalRngDrawingDataset(IdentityDataset):
    """Draws from the global RNG once per cut of the rank's own bin, like datasets without checkpointed RNG."""

    def __getitem__(self, cuts):
        for _ in cuts:
            random.random()
        return super().__getitem__(cuts)


def test_dp_balanced_packing_rejects_random_truncation(tmp_path):
    with pytest.raises(ValueError, match="truncate_offset_type='random'"):
        get_lhotse_sampler_from_config(
            _dp_config(tmp_path, truncate_duration=3.0, truncate_offset_type="random"),
            global_rank=0,
            world_size=3,
            tokenizer=object(),
        )


def test_dp_balanced_packing_fixed_truncation_keeps_a_shared_stream(tmp_path, _clean_worker_env):
    cuts_path = tmp_path / "long.jsonl"
    _make_cuts([8.0, 7.0, 6.0, 8.0, 5.0] * 12).to_file(cuts_path)
    config = OmegaConf.to_container(
        _dp_config(tmp_path, cuts_path=str(cuts_path), truncate_duration=3.0, truncate_offset_type="start")
    )
    streams = _load_rank_streams(config, world=3, dataset=_GlobalRngDrawingDataset(), key=lambda c: c.recording_id)
    assert len(_assert_shared_stream_steps(streams)) == 60


def test_dp_balanced_packing_documented_example_builds(tmp_path, _clean_worker_env):
    from nemo.collections.common.data.lhotse.dataloader import get_lhotse_dataloader_from_config

    # The train_ds example of dp_balanced_packing in docs/source/dataloaders.rst, with small sizes and test inputs.
    input_cfg = tmp_path / "input_cfg.yaml"
    OmegaConf.save(
        [{"type": "lhotse", "cuts_path": _write_uniform_cuts(tmp_path / "cuts.jsonl", 40), "weight": 1.0}], input_cfg
    )
    config = {
        "input_cfg": str(input_cfg),
        "force_iterable_dataset": True,
        "num_workers": 4,
        "seed": 42,
        "shard_seed": "randomized",
        "use_multimodal_sampling": True,
        "audio_token_estimator": {
            "preprocessor": {"n_fft": 16000, "hop_length": 16000, "stft_pad_amount": 8000},
            "subsampling": [],
        },
        "use_packed_sequence_sampling": True,
        "use_bucketing": False,
        "batch_tokens": 64,
        "max_tokens": 64,
        "packing_buffer_size": 1024,
        "dp_balanced_packing": True,
        "dp_balance_quadratic_factor": 72000,
    }
    for rank in range(2):
        loader = get_lhotse_dataloader_from_config(
            config, global_rank=rank, world_size=2, dataset=IdentityDataset(), tokenizer=object()
        )
        sampler = loader.dataset.sampler
        assert (sampler.dp_rank, sampler.dp_world_size, sampler.dp_balance_quadratic_factor) == (rank, 2, 72000)


def test_dp_balanced_packing_benchmark_reports_measured_and_retained_numbers(_clean_worker_env):
    from scripts.dataloading.benchmark_dp_balanced_packing import format_rows, run_benchmark

    rows = run_benchmark(world_sizes=[2], num_examples=40, batch_tokens=256, hidden=32, heads=2, threads=1)

    assert [row["mode"] for row in rows] == ["off", "dp, tokens", "dp, q=256"]
    for row in rows:
        assert 0 < row["retained"] <= row["examples"] == 40
        assert row["steps"] > 0 and row["compute_s"] > 0 and row["tokens_per_s"] > 0 and row["sampler_s_per_step"] > 0
    assert all(row["retained"] == 40 for row in rows[1:])  # DP-balanced packing keeps every example here
    assert format_rows(rows).count("\n") == len(rows) + 1


@pytest.mark.parametrize("use_bucketing", [False, True])
def test_stateful_streaming_inputs_rejected_before_worker_start(tmp_path, use_bucketing):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts().to_file(cuts_path)
    config = {
        "cuts_path": str(cuts_path),
        "batch_size": 2,
        "use_bucketing": use_bucketing,
        "bucket_duration_bins": [5.0] if use_bucketing else None,
        "num_buckets": 2,
        "indexed": False,
        "use_stateful_dataloader": True,
        "num_workers": 0,
        "shard_seed": 0,
        "seed": 0,
    }
    with pytest.raises(ValueError, match="use_stateful_dataloader.*indexed"):
        get_lhotse_dataloader_from_config(config, global_rank=0, world_size=1, dataset=IdentityDataset())
