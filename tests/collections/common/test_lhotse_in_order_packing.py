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

import math
import random
from copy import deepcopy

import pytest
from lhotse import CutSet, SupervisionSegment
from lhotse.dataset.iterable_dataset import IdentityDataset
from lhotse.dataset.sampling.base import TimeConstraint
from lhotse.indexing import create_jsonl_index
from lhotse.lazy import LazyIndexedManifestIterator
from lhotse.testing.dummies import dummy_cut
from lhotse.utils import fastcopy
from omegaconf import OmegaConf

from nemo.collections.common.data.lhotse import packed_sequence_sampler
from nemo.collections.common.data.lhotse.audio_token_estimator import AudioTokenEstimator
from nemo.collections.common.data.lhotse.dataloader import (
    get_lhotse_dataloader_from_config,
    get_lhotse_sampler_from_config,
    make_structured_with_schema_warnings,
)
from nemo.collections.common.data.lhotse.packed_sequence_sampler import PackedSequenceDynamicCutSampler
from nemo.collections.common.data.lhotse.sampling import MultimodalSamplingConstraint
from nemo.collections.common.tokenizers.sentencepiece_tokenizer import SentencePieceTokenizer, create_spt_model

SAMPLE_RATE = 16000
# one token per second of audio
SECONDS_ESTIMATOR = {
    "preprocessor": {"n_fft": SAMPLE_RATE, "hop_length": SAMPLE_RATE, "stft_pad_amount": SAMPLE_RATE // 2},
    "subsampling": [],
}
# one token per audio sample
SAMPLES_ESTIMATOR = {"preprocessor": {"n_fft": 2, "hop_length": 1, "stft_pad_amount": 1}, "subsampling": []}


def _make_cuts(durations, token_counts=None):
    """Cuts in the given order; with ``token_counts``, each carries that many supervision tokens."""
    cuts = []
    for index, duration in enumerate(durations):
        cut = dummy_cut(index, duration=duration)
        if token_counts is not None:
            supervision = SupervisionSegment(
                id=f"sup-{index}",
                recording_id=cut.recording_id,
                start=0.0,
                duration=duration,
                custom={"tokens": list(range(token_counts[index]))},
            )
            cut = fastcopy(cut, supervisions=[supervision])
        cuts.append(cut)
    return CutSet.from_cuts(cuts)


def _make_sampler(
    *cuts,
    batch_tokens=10,
    batch_output_tokens=None,
    batch_size=None,
    quadratic_factor=None,
    packing_buffer_size=0,
    drop_last=False,
    estimator=SECONDS_ESTIMATOR,
):
    return PackedSequenceDynamicCutSampler(
        *cuts,
        constraint=MultimodalSamplingConstraint(
            audio_token_estimator=AudioTokenEstimator.from_config(estimator, sample_rate=SAMPLE_RATE),
            batch_size=batch_size,
            batch_tokens=batch_tokens,
            batch_output_tokens=batch_output_tokens,
            quadratic_factor=quadratic_factor,
            measure_total_length=False,
            use_packed_sequence_sampling=True,
        ),
        packing_buffer_size=packing_buffer_size,
        drop_last=drop_last,
        seed=0,
    )


def _in_order_batches(
    lengths, output_lengths, *, batch_tokens, batch_output_tokens, batch_size, quadratic_factor=None
):
    """Reference rule: fill in reading order, close the batch before the first example over a limit."""
    batches = []
    current = []
    total = total_output = 0
    for index, (length, output_length) in enumerate(zip(lengths, output_lengths)):
        if quadratic_factor is not None:
            length = math.ceil(length + length**2 / quadratic_factor)
        over_limit = (
            (batch_size is not None and len(current) >= batch_size)
            or total + length > batch_tokens
            or (batch_output_tokens is not None and total_output + output_length > batch_output_tokens)
        )
        if current and over_limit:
            batches.append(current)
            current = []
            total = total_output = 0
        current.append(index)
        total += length
        total_output += output_length
    if current:
        batches.append(current)
    return batches


def _drain(iterator):
    """Read a running sampler to its end; ``list()`` would restart it."""
    batches = []
    while True:
        try:
            batches.append(next(iterator))
        except StopIteration:
            return batches


def _batch_ids(batches):
    return [[cut.id for cut in batch] for batch in batches]


def _ids(index_batches):
    return [[f"dummy-mono-cut-{index:04d}" for index in batch] for batch in index_batches]


def _config(cuts_path, **overrides):
    return make_structured_with_schema_warnings(
        OmegaConf.create(
            {
                "cuts_path": str(cuts_path),
                "force_finite": True,
                "num_workers": 0,
                "use_multimodal_sampling": True,
                "pretokenize": False,
                "batch_tokens": 10,
                "audio_token_estimator": SECONDS_ESTIMATOR,
                "use_packed_sequence_sampling": True,
                "measure_total_length": False,
                "seed": 0,
                "shard_seed": 0,
                **overrides,
            }
        )
    )


@pytest.mark.unit
def test_in_order_fill_closes_batch_before_first_example_over_budget(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((7.0, 4.0, 6.0, 3.0)).to_file(cuts_path)

    batches = list(_make_sampler(CutSet.from_jsonl_lazy(cuts_path)))

    assert _batch_ids(batches) == _ids([[0], [1, 2], [3]])
    assert [sum(cut.num_tokens for cut in batch) for batch in batches] == [7, 10, 3]


@pytest.mark.unit
def test_best_fit_stays_the_default(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((7.0, 4.0, 6.0, 3.0)).to_file(cuts_path)

    sampler = PackedSequenceDynamicCutSampler(
        CutSet.from_jsonl_lazy(cuts_path),
        constraint=MultimodalSamplingConstraint(
            audio_token_estimator=AudioTokenEstimator.from_config(SECONDS_ESTIMATOR, sample_rate=SAMPLE_RATE),
            batch_tokens=10,
            use_packed_sequence_sampling=True,
        ),
    )

    assert sampler.packing_buffer_size > 0
    assert _batch_ids(list(sampler)) == _ids([[0, 3], [1, 2]])
    explicit = _make_sampler(CutSet.from_jsonl_lazy(cuts_path), packing_buffer_size=4)
    assert _batch_ids(list(explicit)) == _ids([[0, 3], [1, 2]])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("batch_tokens", "batch_output_tokens", "batch_size", "quadratic_factor"),
    [
        (40, None, None, None),
        (40, 25, None, None),
        (40, None, 3, None),
        (40, 25, 3, None),
        (1000, 25, None, None),
        (1000, None, 5, None),
        (80, 25, 5, 30.0),
    ],
)
@pytest.mark.parametrize("packing_buffer_size", [0, -1])
def test_in_order_fill_matches_in_order_reference(
    tmp_path, batch_tokens, batch_output_tokens, batch_size, quadratic_factor, packing_buffer_size
):
    rng = random.Random(7)
    durations = [float(rng.randint(1, 23)) for _ in range(61)]
    token_counts = [rng.randint(1, 13) for _ in durations]
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts(durations, token_counts).to_file(cuts_path)
    limits = dict(
        batch_tokens=batch_tokens,
        batch_output_tokens=batch_output_tokens,
        batch_size=batch_size,
        quadratic_factor=quadratic_factor,
    )

    batches = list(_make_sampler(CutSet.from_jsonl_lazy(cuts_path), packing_buffer_size=packing_buffer_size, **limits))

    expected = _in_order_batches([int(duration) for duration in durations], token_counts, **limits)
    assert _batch_ids(batches) == _ids(expected)
    # every example once, in reading order
    assert [cut.id for batch in batches for cut in batch] == [f"dummy-mono-cut-{i:04d}" for i in range(61)]


@pytest.mark.unit
def test_in_order_fill_at_sample_budgets(tmp_path):
    # budgets in audio samples and target tokens
    rng = random.Random(11)
    durations = [rng.randint(1600, 640000) / SAMPLE_RATE for _ in range(400)]
    token_counts = [max(1, int(duration * rng.uniform(2.0, 8.0))) for duration in durations]
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts(durations, token_counts).to_file(cuts_path)
    limits = dict(batch_tokens=20_000_000, batch_output_tokens=5_000, batch_size=45)

    batches = list(_make_sampler(CutSet.from_jsonl_lazy(cuts_path), estimator=SAMPLES_ESTIMATOR, **limits))

    samples = [cut.num_samples for cut in CutSet.from_jsonl_lazy(cuts_path)]
    expected = _in_order_batches(samples, token_counts, **limits)
    assert len(expected) > 3
    assert _batch_ids(batches) == _ids(expected)
    # the example cap closes some batches, a token budget the others
    assert {len(batch) == 45 for batch in batches[:-1]} == {True, False}
    assert all(sum(cut.num_tokens for cut in batch) <= 20_000_000 for batch in batches)
    assert all(sum(cut.num_output_tokens for cut in batch) <= 5_000 for batch in batches)


@pytest.mark.unit
def test_in_order_fill_fills_a_budget_exactly(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((6.0, 4.0, 5.0, 5.0, 1.0), (3, 3, 2, 4, 1)).to_file(cuts_path)

    batches = list(_make_sampler(CutSet.from_jsonl_lazy(cuts_path), batch_output_tokens=6))

    # an example that reaches a limit exactly still fits
    assert _batch_ids(batches) == _ids([[0, 1], [2, 3], [4]])
    assert [sum(cut.num_tokens for cut in batch) for batch in batches] == [10, 10, 1]
    assert [sum(cut.num_output_tokens for cut in batch) for batch in batches] == [6, 6, 1]


@pytest.mark.unit
def test_in_order_fill_tuple_inputs(tmp_path):
    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"
    _make_cuts((7.0, 4.0, 6.0, 3.0)).to_file(first_path)
    _make_cuts((1.0, 1.0, 1.0, 1.0)).to_file(second_path)

    batches = list(_make_sampler(CutSet.from_jsonl_lazy(first_path), CutSet.from_jsonl_lazy(second_path)))

    # the first cut set is the measured one
    assert [[cut.id for cut in first] for first, _ in batches] == _ids([[0], [1, 2], [3]])
    assert [[cut.id for cut in second] for _, second in batches] == _ids([[0], [1, 2], [3]])


@pytest.mark.unit
@pytest.mark.parametrize(("drop_last", "num_batches"), [(False, 3), (True, 2)])
def test_in_order_fill_drop_last(tmp_path, drop_last, num_batches):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((5.0, 5.0, 4.0, 4.0, 5.0, 1.0)).to_file(cuts_path)

    batches = list(_make_sampler(CutSet.from_jsonl_lazy(cuts_path), drop_last=drop_last))

    assert _batch_ids(batches) == _ids([[0, 1], [2, 3], [4, 5]][:num_batches])


@pytest.mark.unit
def test_in_order_fill_rejects_single_example_over_budget(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((4.0, 11.0, 4.0)).to_file(cuts_path)
    iterator = iter(_make_sampler(CutSet.from_jsonl_lazy(cuts_path)))

    assert _batch_ids([next(iterator)]) == _ids([[0]])
    with pytest.raises(ValueError, match="individual example.*exceeds batch_tokens=10"):
        next(iterator)


@pytest.mark.unit
def test_in_order_fill_rejects_single_example_over_output_cap(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((4.0, 4.0), (2, 12)).to_file(cuts_path)
    iterator = iter(_make_sampler(CutSet.from_jsonl_lazy(cuts_path), batch_output_tokens=10))

    assert _batch_ids([next(iterator)]) == _ids([[0]])
    with pytest.raises(ValueError, match="output tokens.*exceed batch_output_tokens=10"):
        next(iterator)


@pytest.mark.unit
def test_in_order_fill_resume_keeps_the_deferred_example(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((7.0, 4.0, 6.0, 3.0, 2.0)).to_file(cuts_path)
    create_jsonl_index(cuts_path)

    def make_source():
        return CutSet(LazyIndexedManifestIterator(cuts_path))

    sampler = _make_sampler(make_source())
    iterator = iter(sampler)
    assert _batch_ids([next(iterator)]) == _ids([[0]])
    state = sampler.state_dict()
    # the example that closed the first batch is the only buffered one
    assert state["packing_buffer_tokens"] == [(1,)]
    remaining = _batch_ids(_drain(iterator))

    resumed = _make_sampler(make_source())
    resumed.load_state_dict(deepcopy(state))

    assert _batch_ids(_drain(iter(resumed))) == remaining == _ids([[1, 2], [3, 4]])


@pytest.mark.unit
@pytest.mark.parametrize(("saved_size", "other_size"), [(0, 4), (4, 0)])
def test_resume_continues_with_the_saved_buffer_size(tmp_path, monkeypatch, saved_size, other_size):
    messages = []
    monkeypatch.setattr(packed_sequence_sampler.logging, "warning", messages.append)
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((7.0, 4.0, 6.0, 3.0, 2.0, 5.0)).to_file(cuts_path)
    create_jsonl_index(cuts_path)

    def make_source():
        return CutSet(LazyIndexedManifestIterator(cuts_path))

    sampler = _make_sampler(make_source(), packing_buffer_size=saved_size)
    iterator = iter(sampler)
    assert _batch_ids([next(iterator)]) == _ids([[0] if saved_size == 0 else [0, 3]])
    state = sampler.state_dict()
    remaining = _batch_ids(_drain(iterator))

    # the saved buffer size replaces the configured one, as it does between two pool sizes
    resumed = _make_sampler(make_source(), packing_buffer_size=other_size)
    resumed.load_state_dict(deepcopy(state))

    assert resumed.packing_buffer_size == saved_size
    assert _batch_ids(_drain(iter(resumed))) == remaining
    assert len(messages) == 1
    assert f"saved with packing_buffer_size={saved_size}" in messages[0]


@pytest.mark.unit
def test_buffer_that_limits_the_batch_warns_once(tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(packed_sequence_sampler.logging, "warning", messages.append)
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((1.0,) * 12).to_file(cuts_path)

    # ten of these examples fit a batch, the pool holds three
    batches = list(_make_sampler(CutSet.from_jsonl_lazy(cuts_path), packing_buffer_size=3))
    assert [len(batch) for batch in batches] == [3, 3, 3, 3]
    assert len(messages) == 1
    assert "took all packing_buffer_size=3 pooled examples and fills 3 of batch_tokens=10" in messages[0]

    # no warning: a pool larger than a batch, a batch closed by the example cap or by the output cap,
    # a batch without room for another example of its size, and the end of the data
    messages.clear()
    list(_make_sampler(CutSet.from_jsonl_lazy(cuts_path), packing_buffer_size=11))
    list(_make_sampler(CutSet.from_jsonl_lazy(cuts_path), packing_buffer_size=3, batch_size=3))
    list(_make_sampler(_make_cuts((1.0,) * 12, (2,) * 12), packing_buffer_size=3, batch_output_tokens=6))
    list(_make_sampler(_make_cuts((3.0,) * 12), packing_buffer_size=3))
    assert _batch_ids(list(_make_sampler(_make_cuts((1.0,) * 3), packing_buffer_size=3))) == _ids([[0, 1, 2]])
    assert messages == []


@pytest.mark.unit
def test_resume_rejects_a_saved_size_that_the_constraint_does_not_support(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((7.0, 4.0, 6.0, 3.0)).to_file(cuts_path)
    create_jsonl_index(cuts_path)
    state = _make_sampler(CutSet(LazyIndexedManifestIterator(cuts_path))).state_dict()
    assert state["packing_buffer_size"] == 0

    resumed = PackedSequenceDynamicCutSampler(
        CutSet(LazyIndexedManifestIterator(cuts_path)),
        constraint=MultimodalSamplingConstraint(
            audio_token_estimator=AudioTokenEstimator.from_config(SECONDS_ESTIMATOR, sample_rate=SAMPLE_RATE),
            batch_tokens=10,
            use_packed_sequence_sampling=True,
            bucket_duration_bins=[5, 10],
            bucket_batch_size=[3, 2],
        ),
        packing_buffer_size=4,
    )
    with pytest.raises(ValueError, match="packing_buffer_size=0 disables the pool"):
        resumed.load_state_dict(state)


@pytest.mark.unit
@pytest.mark.parametrize("length", [0, 2.5])
def test_in_order_fill_rejects_invalid_length_of_a_later_example(tmp_path, length):
    class Constraint(MultimodalSamplingConstraint):
        def measure_length(self, example):
            return length if example.id == "dummy-mono-cut-0001" else 3

    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((3.0, 3.0, 3.0)).to_file(cuts_path)
    sampler = PackedSequenceDynamicCutSampler(
        CutSet.from_jsonl_lazy(cuts_path),
        constraint=Constraint(token_equivalent_duration=1.0, batch_tokens=10, use_packed_sequence_sampling=True),
        packing_buffer_size=0,
    )

    with pytest.raises(ValueError, match="Packed sequence sampling requires (positive|integer) token lengths"):
        list(sampler)


@pytest.mark.unit
@pytest.mark.parametrize(
    "constraint, message",
    [
        (
            MultimodalSamplingConstraint(token_equivalent_duration=1.0, batch_tokens=10),
            "requires use_packed_sequence_sampling=True",
        ),
        (
            MultimodalSamplingConstraint(
                audio_token_estimator=AudioTokenEstimator.from_config(SECONDS_ESTIMATOR, sample_rate=SAMPLE_RATE),
                batch_tokens=10,
                use_packed_sequence_sampling=True,
                bucket_duration_bins=[5, 10],
                bucket_batch_size=[3, 2],
            ),
            "packing_buffer_size=0 disables the pool.*requires no per-bucket caps",
        ),
    ],
)
def test_in_order_fill_rejects_unsupported_constraints(constraint, message):
    with pytest.raises(ValueError, match=message):
        PackedSequenceDynamicCutSampler(_make_cuts((1.0,)), constraint=constraint, packing_buffer_size=0)


@pytest.mark.unit
def test_in_order_fill_rejects_other_constraint_types():
    with pytest.raises(TypeError, match="requires a MultimodalSamplingConstraint .*, got TimeConstraint"):
        PackedSequenceDynamicCutSampler(
            _make_cuts((1.0,)), constraint=TimeConstraint(max_duration=10.0), packing_buffer_size=0
        )


@pytest.mark.unit
@pytest.mark.parametrize("size", [0, -1])
def test_legacy_shuffle_buffer_size_does_not_select_in_order_fill(tmp_path, size):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((7.0, 4.0, 6.0, 3.0)).to_file(cuts_path)

    config = _config(cuts_path, shuffle_buffer_size=size)

    assert config.packing_buffer_size is None
    sampler, _ = get_lhotse_sampler_from_config(config, global_rank=0, world_size=1, tokenizer=object())
    assert _batch_ids(list(sampler)) == _ids([[0, 3], [1, 2]])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("size", "use_packed_sequence_sampling"),
    [
        ("7", True),
        ("7", False),
        ("${oc.env:NEMO_TEST_LEGACY_BUFFER_SIZE,7}", True),
        ("${oc.env:NEMO_TEST_LEGACY_BUFFER_SIZE,7}", False),
        # without packed sampling, the sampler itself reads the option and cannot resolve this key
        ("${legacy_size}", True),
    ],
)
def test_legacy_shuffle_buffer_size_is_read_as_the_schema_converts_it(
    tmp_path, monkeypatch, size, use_packed_sequence_sampling
):
    monkeypatch.delenv("NEMO_TEST_LEGACY_BUFFER_SIZE", raising=False)
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((7.0, 4.0, 6.0, 3.0)).to_file(cuts_path)

    # `legacy_size` is a key outside the schema, which an interpolation may still point to
    config = _config(
        cuts_path,
        shuffle_buffer_size=size,
        legacy_size=7,
        use_packed_sequence_sampling=use_packed_sequence_sampling,
    )

    assert config.packing_buffer_size == 7
    sampler, _ = get_lhotse_sampler_from_config(config, global_rank=0, world_size=1, tokenizer=object())
    assert len(list(sampler)) > 0


@pytest.mark.unit
def test_in_order_fill_through_dataloader_with_tokenized_output_cap(tmp_path):
    text_path = tmp_path / "text.txt"
    text_path.write_text("a short answer\na much longer answer with many more words in it\n" * 4)
    create_spt_model(
        str(text_path),
        vocab_size=64,
        sample_size=-1,
        do_lower_case=False,
        output_dir=str(tmp_path),
        remove_extra_whitespaces=True,
        bos=True,
        eos=True,
    )
    tokenizer = SentencePieceTokenizer(str(tmp_path / "tokenizer.model"))
    long_answer = "a much longer answer with many more words in it " * 3
    texts = ("a short answer", long_answer, "a short answer", "a short answer", long_answer)
    cuts = []
    for index, text in enumerate(texts):
        cut = dummy_cut(index, duration=2.0)
        supervision = SupervisionSegment(
            id=f"sup-{index}", recording_id=cut.recording_id, start=0.0, duration=2.0, text=text
        )
        cuts.append(fastcopy(cut, supervisions=[supervision]))
    cuts_path = tmp_path / "cuts.jsonl"
    CutSet.from_cuts(cuts).to_file(cuts_path)

    def make_dataloader(batch_output_tokens):
        return get_lhotse_dataloader_from_config(
            _config(cuts_path, packing_buffer_size=0, pretokenize=True, batch_output_tokens=batch_output_tokens),
            global_rank=0,
            world_size=1,
            dataset=IdentityDataset(),
            tokenizer=tokenizer,
        )

    # the audio budget admits all five cuts; the token counts are the ones the dataloader's tokenization produces
    (everything,) = list(make_dataloader(10_000))
    output_lengths = [cut.num_output_tokens for cut in everything]
    cap = output_lengths[0] + output_lengths[1]

    batches = list(make_dataloader(cap))

    expected = _in_order_batches([2] * 5, output_lengths, batch_tokens=10, batch_output_tokens=cap, batch_size=None)
    assert len(expected) > 1
    assert _batch_ids(batches) == _ids(expected)


@pytest.mark.unit
def test_in_order_fill_from_config(tmp_path):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((7.0, 4.0, 6.0, 3.0)).to_file(cuts_path)

    sampler, _ = get_lhotse_sampler_from_config(
        _config(cuts_path, packing_buffer_size=0), global_rank=0, world_size=1, tokenizer=object()
    )

    assert type(sampler) is PackedSequenceDynamicCutSampler
    assert sampler.packing_buffer_size == 0
    assert _batch_ids(list(sampler)) == _ids([[0], [1, 2], [3]])

    default, _ = get_lhotse_sampler_from_config(_config(cuts_path), global_rank=0, world_size=1, tokenizer=object())
    assert default.packing_buffer_size > 0
    assert _batch_ids(list(default)) == _ids([[0, 3], [1, 2]])


@pytest.mark.unit
@pytest.mark.parametrize("size", [0, -1])
@pytest.mark.parametrize(
    "bucketing",
    [
        {"use_bucketing": True, "bucket_duration_bins": [5.0]},
        {"bucket_duration_bins": [5.0]},
        {"use_bucketing": True, "bucket_duration_bins": [[5, 5], [10, 10]], "bucket_batch_size": [2, 2]},
        {"bucket_duration_bins": [[5, 5], [10, 10]], "bucket_batch_size": [2, 2]},
    ],
)
def test_in_order_fill_is_rejected_with_bucketing(tmp_path, size, bucketing):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((7.0, 4.0, 6.0, 3.0)).to_file(cuts_path)

    with pytest.raises(ValueError, match=f"packing_buffer_size={size} fills.*not available with bucketing"):
        get_lhotse_sampler_from_config(
            _config(cuts_path, packing_buffer_size=size, **bucketing),
            global_rank=0,
            world_size=1,
            tokenizer=object(),
        )


def _multi_config(cuts_path, parent, first, second):
    return {
        "multi_config": True,
        "seed": 0,
        "shard_seed": 0,
        "shuffle": False,
        "num_workers": 0,
        **parent,
        "first": OmegaConf.to_container(_config(cuts_path, **first)),
        "second": OmegaConf.to_container(_config(cuts_path, **second)),
    }


@pytest.mark.unit
@pytest.mark.parametrize("size", [0, -1, "0"])
def test_parent_level_in_order_fill_is_rejected_in_multi_config(tmp_path, size):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((7.0, 4.0, 6.0, 3.0)).to_file(cuts_path)

    with pytest.raises(ValueError, match=f"packing_buffer_size={size} is not shared by the sub-configs"):
        get_lhotse_dataloader_from_config(
            _multi_config(cuts_path, {"packing_buffer_size": size}, {}, {}),
            global_rank=0,
            world_size=1,
            dataset=IdentityDataset(),
            tokenizer=object(),
        )


@pytest.mark.unit
@pytest.mark.parametrize("parent", [{}, {"packing_buffer_size": None}, {"packing_buffer_size": "4"}])
def test_multi_config_children_keep_their_own_buffer_size(tmp_path, parent):
    cuts_path = tmp_path / "cuts.jsonl"
    _make_cuts((7.0, 4.0, 6.0, 3.0)).to_file(cuts_path)

    dataloader = get_lhotse_dataloader_from_config(
        _multi_config(cuts_path, parent, {"packing_buffer_size": 0}, {"packing_buffer_size": 4}),
        global_rank=0,
        world_size=1,
        dataset=IdentityDataset(),
        tokenizer=object(),
    )

    # the in-order child starts with [0], the best-fit child with [0, 3]
    first_batches = sorted([cut.id for cut in batch] for batch in list(dataloader)[:2])
    assert first_batches == sorted(_ids([[0], [0, 3]]))
