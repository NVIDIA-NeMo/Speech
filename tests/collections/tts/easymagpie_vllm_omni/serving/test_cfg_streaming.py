# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Paired incremental text against the pinned synchronous engine scheduler."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pytest
from easymagpie_vllm_omni.cfg_pairing import CFGPairingTransferFilter
from test_cfg_concurrency import _batch_output, _guided, _mixed_scheduler, _plain
from test_cfg_scheduler import _request
from test_stage_processors import _native_sender
from vllm.v1.engine import FinishReason
from vllm.v1.request import RequestStatus
from vllm_omni.engine.serialization import deserialize_additional_information, serialize_additional_information

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm_omni.request import OmniRequest


def test_registered_speaker_cfg_stream_waits_and_resumes_both_histories() -> None:
    """Verify registered speaker CFG stream waits and resumes both histories."""
    scheduler = _mixed_scheduler()
    scheduler.add_request(_chunk(initial=True))
    pair = next(iter(scheduler.cfg_pairs.values()))
    first = scheduler.schedule()
    assert first.num_scheduled_tokens == dict.fromkeys(pair.physical_ids, 3)
    scheduler.update_from_output(first, _batch_output(first))
    second = scheduler.schedule()
    scheduler.update_from_output(second, _batch_output(second))
    assert all(scheduler.requests[rid].status == RequestStatus.WAITING_FOR_STREAMING_REQ for rid in pair.physical_ids)
    assert not scheduler.schedule().num_scheduled_tokens

    scheduler.add_request(_chunk())
    resumed = scheduler.schedule()
    assert resumed.num_scheduled_tokens == dict.fromkeys(pair.physical_ids, 1)
    for rid in pair.physical_ids:
        info = deserialize_additional_information(scheduler.requests[rid].additional_information)
        assert info["text_token"] == [4, 5]
        assert info["text_token_start"] == 2
        assert info["_cfg_pair"] == pair.metadata(rid)["_cfg_pair"]
    scheduler.update_from_output(resumed, _batch_output(resumed))
    assert all(scheduler.requests[rid].num_computed_tokens == 5 for rid in pair.physical_ids)


@pytest.mark.parametrize("queued", [False, True])
def test_stream_final_sentinel_completes_both_branches_and_allows_reuse(queued: bool) -> None:
    """Verify stream final sentinel completes both branches and allows reuse.

    Args:
        queued: Whether the final update arrives while a segment is queued.
    """
    scheduler = _mixed_scheduler()
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    scheduler.add_request(_chunk(initial=True))
    pair = next(iter(scheduler.cfg_pairs.values()))
    if queued:
        scheduler.add_request(_chunk())
        final = _chunk()
        final.resumable = False
        scheduler.add_request(final)
    for _ in range(4 if queued else 2):
        step = scheduler.schedule()
        outputs = scheduler.update_from_output(step, _batch_output(step))
    if not queued:
        final = _chunk()
        final.resumable = False
        scheduler.add_request(final)
    assert not scheduler.requests and not scheduler.cfg_pairs
    assert not scheduler._cfg_streams
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free
    assert all(not o.request_id.startswith("__") for o in outputs[0].outputs)
    if queued:
        assert all(not o.is_segment_finished for o in outputs[0].outputs)
    assert set(pair.physical_ids) <= scheduler.schedule().finished_req_ids
    scheduler.add_request(_chunk(initial=True))
    assert len(scheduler.schedule().num_scheduled_tokens) == 2


def test_final_sentinel_for_parked_stream_queues_one_public_terminal_chunk() -> None:
    """The codec sender admits the terminal chunk of a stream parked after a resumed segment.

    The sender drops a chunk that belongs to a segment it has already closed, and never sees the private branch.
    """
    scheduler = _mixed_scheduler()
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    sender, _ = _native_sender()
    adapter = CFGPairingTransferFilter(sender)
    scheduler.add_request(_chunk(initial=True))
    for segment in range(2):
        if segment:
            scheduler.add_request(_chunk())
        for _ in range(2):
            step = scheduler.schedule()
            # Attach the sender for results only: scheduling then needs no receiving connector.
            scheduler.chunk_transfer_adapter = adapter
            scheduler.update_from_output(step, _batch_output(step))
            scheduler.chunk_transfer_adapter = None
    assert all(r.status == RequestStatus.WAITING_FOR_STREAMING_REQ for r in scheduler.requests.values())
    sender._pending_save_reqs.clear()
    scheduler.chunk_transfer_adapter = adapter
    final = _chunk()
    final.resumable = False
    scheduler.add_request(final)
    queued = [
        (task["request"].request_id, task["multimodal_output"], task["is_finished"])
        for task in sender._pending_save_reqs
    ]
    assert queued == [("stream", None, True)]
    assert not scheduler.requests and not scheduler.cfg_pairs and not scheduler._cfg_streams
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free


def test_final_sentinel_queued_during_the_last_segment_ends_the_stream_with_one_public_terminal_chunk() -> None:
    """A stream whose final sentinel is already queued ends at its segment limit instead of pausing there.

    The codec sender then gets the terminal chunk from the stream's last step, the order the server produces.
    """
    scheduler = _mixed_scheduler()
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    sender, _ = _native_sender()
    adapter = CFGPairingTransferFilter(sender)
    scheduler.add_request(_chunk(initial=True))
    final = _chunk()
    final.resumable = False
    scheduler.add_request(final)
    for _ in range(2):
        step = scheduler.schedule()
        # Attach the sender for results only: scheduling then needs no receiving connector.
        scheduler.chunk_transfer_adapter = adapter
        outputs = scheduler.update_from_output(step, _batch_output(step))
        scheduler.chunk_transfer_adapter = None
    assert all(not output.is_segment_finished for output in outputs[0].outputs)
    queued = [(task["request"].request_id, task["is_finished"]) for task in sender._pending_save_reqs]
    assert queued[-1] == ("stream", True)
    assert [finished for _, finished in queued].count(True) == 1
    assert not scheduler.requests and not scheduler.cfg_pairs and not scheduler._cfg_streams
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free


def test_acoustic_tail_limit_ends_the_stream_with_one_public_terminal_chunk_before_the_final_sentinel() -> None:
    """A stream whose acoustic tail stops at its limit ends there, although the final sentinel has not arrived.

    The codec sender gets no segment end for the tail: the terminal chunk comes from the tail's last step. A stream
    paused there would send the terminal chunk after a segment end, and the last stage would drop its audio. The
    final sentinel then arrives late and is dropped.
    """
    scheduler = _mixed_scheduler()
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    sender, _ = _native_sender()
    adapter = CFGPairingTransferFilter(sender)
    scheduler.add_request(_chunk(initial=True))
    for tail in (False, True):
        if tail:
            scheduler.add_request(_tail())
            sender._pending_save_reqs.clear()
        for _ in range(2):
            step = scheduler.schedule()
            # Attach the sender for results only: scheduling then needs no receiving connector.
            scheduler.chunk_transfer_adapter = adapter
            outputs = scheduler.update_from_output(step, _batch_output(step))
            scheduler.chunk_transfer_adapter = None
    assert [(output.request_id, output.is_segment_finished) for output in outputs[0].outputs] == [("stream", False)]
    assert outputs[0].outputs[0].finish_reason is not None
    queued = [
        (task["request"].request_id, task["is_segment_finished"], task["is_finished"])
        for task in sender._pending_save_reqs
    ]
    assert queued == [("stream", False, True)]
    assert not scheduler.requests and not scheduler.cfg_pairs and not scheduler._cfg_streams
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free
    scheduler.add_request(_request("stream", prompt=[0], info={}, resumable=False))
    assert not scheduler.requests and not scheduler._cfg_streams


def test_parked_stream_is_not_unfinished_engine_work() -> None:
    """A parked pair waits for input without keeping the engine busy; new text makes it work again."""
    scheduler = _mixed_scheduler()
    scheduler.add_request(_chunk(initial=True))
    for _ in range(2):
        step = scheduler.schedule()
        scheduler.update_from_output(step, _batch_output(step))
    assert not scheduler.schedule().num_scheduled_tokens
    assert scheduler.num_waiting_for_streaming_input == 2
    assert scheduler.get_num_unfinished_requests() == 0
    scheduler.add_request(_chunk())
    assert scheduler.num_waiting_for_streaming_input == 0
    assert scheduler.get_num_unfinished_requests() == 2
    assert len(scheduler.schedule().num_scheduled_tokens) == 2


def test_stream_history_may_fill_the_model_exactly() -> None:
    """A stream bounded by the whole model history runs to its last frame without a context-overflow end."""
    scheduler = _mixed_scheduler(num_blocks=256)
    first = _chunk(initial=True)
    info = deserialize_additional_information(first.additional_information)
    limit = scheduler.max_model_len - first.num_prompt_tokens
    first.additional_information = serialize_additional_information({**info, "max_stream_tokens": limit})
    scheduler.add_request(first)
    segments = [2] * (limit // 2) + [1] * (limit % 2)
    for index, size in enumerate(segments):
        if index:
            update = _chunk()
            update.additional_information = serialize_additional_information(
                {"text_token": [10 + index] * size, "text_token_start": 2 * index}
            )
            update.max_tokens = update.sampling_params.max_tokens = size
            scheduler.add_request(update)
        for _ in range(size):
            step = scheduler.schedule()
            assert len(step.num_scheduled_tokens) == 2
            outputs = scheduler.update_from_output(step, _batch_output(step))
            assert [o.finish_reason for o in outputs[0].outputs if o.finish_reason is FinishReason.ERROR] == []
    assert scheduler._cfg_streams["stream"].submitted_tokens == limit
    assert all(r.status == RequestStatus.WAITING_FOR_STREAMING_REQ for r in scheduler.requests.values())


@pytest.mark.parametrize("queued", [False, True])
def test_acoustic_eos_ends_paired_stream_and_drops_pending_text(queued: bool) -> None:
    """An acoustic EOS ends the utterance, as in NeMo streaming and complete-text synthesis.

    Args:
        queued: Whether the next text segment was already queued when EOS arrived.
    """
    scheduler = _mixed_scheduler()
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    scheduler.add_request(_chunk(initial=True))
    pair = scheduler.cfg_pairs["stream"]
    if queued:
        scheduler.add_request(_chunk())
    step = scheduler.schedule()
    outputs = scheduler.update_from_output(step, _batch_output(step, stopped={"stream"}))
    public = [(o.request_id, o.new_token_ids, o.finish_reason, o.is_segment_finished) for o in outputs[0].outputs]
    assert public == [("stream", [1], FinishReason.STOP, False)]
    assert not scheduler.requests and not scheduler.cfg_pairs and not scheduler._cfg_streams
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free
    # Text racing the end of the utterance is dropped: it neither resumes nor raises.
    if not queued:
        scheduler.add_request(_chunk())
    final = _chunk()
    final.resumable = False
    scheduler.add_request(final)
    assert not scheduler.requests and not scheduler._cfg_streams
    assert set(pair.physical_ids) <= scheduler.schedule().finished_req_ids
    scheduler.add_request(_chunk(initial=True))
    assert len(scheduler.schedule().num_scheduled_tokens) == 2


def test_acoustic_eos_on_the_segment_limit_still_ends_the_stream() -> None:
    """vLLM reports a length stop when EOS lands on a segment's last frame; the utterance still ends."""
    scheduler = _mixed_scheduler()
    scheduler.add_request(_chunk(initial=True))
    scheduler.add_request(_chunk())
    first = scheduler.schedule()
    scheduler.update_from_output(first, _batch_output(first))
    last = scheduler.schedule()
    outputs = scheduler.update_from_output(last, _batch_output(last, stopped={"stream"}))
    public = outputs[0].outputs[0]
    assert public.new_token_ids == [1] and public.finish_reason is not None and not public.is_segment_finished
    assert not scheduler.requests and not scheduler.cfg_pairs and not scheduler._cfg_streams


def test_stream_abort_while_waiting_and_late_output_preserves_other_request() -> None:
    """Verify stream abort while waiting and late output preserves other request."""
    scheduler = _mixed_scheduler()
    scheduler.add_request(_chunk(initial=True))
    scheduler.add_request(_plain("plain"))
    for _ in range(2):
        step = scheduler.schedule()
        scheduler.update_from_output(step, _batch_output(step))
    aborted = scheduler.finish_requests("stream", RequestStatus.FINISHED_ABORTED)
    assert [(request.request_id, request.client_index) for request in aborted] == [("stream", 0)]
    scheduler.update_from_output(step, _batch_output(step))
    assert set(scheduler.requests) == {"plain"}
    assert not scheduler._cfg_streams
    # A late continuation cannot resurrect a stream. It is dropped rather than raised:
    # an exception from add_request is fatal for the engine core on a disconnect race.
    scheduler.add_request(_chunk())
    assert set(scheduler.requests) == {"plain"}
    assert not scheduler._cfg_streams and not scheduler.cfg_pairs


@pytest.mark.parametrize(
    "transport_metadata",
    [{}, {"global_request_id": ["stream"]}, {"global_request_id": ["stream"], "omni_final_stage_id": 1}],
)
@pytest.mark.parametrize("parked", [False, True])
@pytest.mark.parametrize("status", [RequestStatus.FINISHED_ABORTED, RequestStatus.FINISHED_STOPPED])
def test_late_empty_final_sentinel_after_stream_cleanup_preserves_other_request(
    parked: bool,
    status: RequestStatus,
    transport_metadata: dict[str, Any],
) -> None:
    """Verify late empty final sentinel after stream cleanup preserves other request.

    Args:
        parked: Whether the stream is waiting for another input chunk.
        status: Final request status to exercise.
        transport_metadata: Routing fields attached to the final input sentinel.
    """
    scheduler = _mixed_scheduler()
    scheduler.add_request(_chunk(initial=True))
    if parked:
        for _ in range(2):
            step = scheduler.schedule()
            scheduler.update_from_output(step, _batch_output(step))
    scheduler.finish_requests("stream", status)
    scheduler.add_request(_plain("survivor"))
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    # AsyncOmni sends this empty non-resumable sentinel in its input iterator's
    # finally block, which can race the abort triggered by a segment timeout.
    # The live engine injects this routing identity even into an otherwise
    # empty final prompt. It must not turn the sentinel into synthesis input.
    terminal = _request("stream", info=transport_metadata, prompt=[0], resumable=False)
    scheduler.add_request(terminal)
    assert set(scheduler.requests) == {"survivor"}
    assert not scheduler._cfg_streams and not scheduler.cfg_pairs
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free
    step = scheduler.schedule()
    assert set(step.num_scheduled_tokens) == {"survivor"}
    scheduler.update_from_output(step, _batch_output(step))


@pytest.mark.parametrize("synthesis_info", [{"speaker_id": "eng"}, {"text_token": [4]}, {"use_cfg": True}])
def test_placeholder_input_for_unknown_request_is_dropped_and_logged(
    synthesis_info: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A placeholder-prompt request for an unknown ID is stream leftover, never a fresh synthesis.

    Raising from ``add_request`` kills the engine core, so it is dropped with a log line instead.

    Args:
        synthesis_info: Non-routing fields that a fresh synthesis would carry.
        caplog: Log capture fixture.
    """
    scheduler = _mixed_scheduler()
    scheduler.add_request(_plain("survivor"))
    request = _request(
        "orphan",
        info={"global_request_id": ["orphan"], "omni_final_stage_id": 1, **synthesis_info},
        prompt=[0],
        resumable=False,
    )
    with caplog.at_level(logging.INFO, logger="easymagpie_vllm_omni.cfg_scheduler"):
        scheduler.add_request(request)
    assert set(scheduler.requests) == {"survivor"}
    assert not scheduler._cfg_streams
    assert any("Dropping late input" in r.getMessage() and "orphan" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("info", [{"text_token": [4, 5]}, {"text_token": [4, 5], "text_token_start": 0}])
def test_late_final_update_without_text_offset_after_stream_cleanup_is_dropped(info: dict[str, Any]) -> None:
    """A final update carrying text but no positive offset for a removed stream must not kill the engine.

    Args:
        info: Final-update metadata without a continuation offset.
    """
    scheduler = _mixed_scheduler()
    scheduler.add_request(_chunk(initial=True))
    scheduler.finish_requests("stream", RequestStatus.FINISHED_ABORTED)
    scheduler.add_request(_plain("survivor"))
    scheduler.add_request(_request("stream", info=dict(info), prompt=[0], resumable=False))
    assert set(scheduler.requests) == {"survivor"}
    assert not scheduler._cfg_streams and not scheduler.cfg_pairs
    step = scheduler.schedule()
    assert set(step.num_scheduled_tokens) == {"survivor"}


def test_fresh_request_with_full_prompt_is_still_validated() -> None:
    """Only single-placeholder leftovers are dropped; an invalid fresh stream still fails validation."""
    scheduler = _mixed_scheduler()
    request = _request("fresh", info={"text_token": [4], "text_token_start": 0}, prompt=[0, 0, 0], resumable=True)
    with pytest.raises(ValueError):
        scheduler.add_request(request)
    assert not scheduler.requests


def test_duplicate_stream_chunk_does_not_queue_or_advance_histories() -> None:
    """Verify duplicate stream chunk does not queue or advance histories."""
    scheduler = _mixed_scheduler()
    scheduler.add_request(_chunk(initial=True))
    scheduler.add_request(_chunk())
    scheduler.add_request(_chunk())
    assert all(len(r.streaming_queue) == 1 for r in scheduler.requests.values())
    assert scheduler._cfg_streams["stream"].text_tokens == [2, 3, 4, 5]


def test_resume_keeps_parked_blocks_while_fresh_admission_is_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify a resumed stream keeps its parked blocks and runs while fresh admission is blocked.

    Args:
        monkeypatch: Fixture for replacing dependencies during the test.
    """
    scheduler = _mixed_scheduler()
    scheduler.add_request(_chunk(initial=True))
    for _ in range(2):
        step = scheduler.schedule()
        scheduler.update_from_output(step, _batch_output(step))
    blocks = {rid: scheduler.kv_cache_manager.get_blocks(rid) for rid in scheduler.requests}
    allocate = scheduler.kv_cache_manager.allocate_slots

    def only_decode(
        request: OmniRequest,
        num_new_tokens: int,
        *args: Any,
        **kwargs: Any,
    ) -> KVCacheBlocks | None:
        """Allow one-token growth while rejecting fresh prompt allocations.

        Args:
            request: Incoming engine request.
            num_new_tokens: Number of new token slots to allocate.
            *args: Additional positional arguments forwarded to the base API or accepted by the test double.
            **kwargs: Additional keyword arguments forwarded to the base API or accepted by the test double.

        Returns:
            Allocated cache blocks for one token, or None when a fresh allocation is rejected.
        """
        return allocate(request, num_new_tokens, *args, **kwargs) if num_new_tokens == 1 else None

    monkeypatch.setattr(scheduler.kv_cache_manager, "allocate_slots", only_decode)
    scheduler.add_request(_chunk())
    step = scheduler.schedule()
    assert len(step.num_scheduled_tokens) == 2
    assert all(scheduler.kv_cache_manager.get_blocks(rid) == value for rid, value in blocks.items())


def test_parked_pair_keeps_both_sequence_slots() -> None:
    """A parked pair counts against the active-request limit, as stock vLLM counts parked sessions.

    New requests get only the slots the pair leaves free, and the pair resumes without waiting for a slot.
    """
    scheduler = _mixed_scheduler(max_num_seqs=3)
    scheduler.add_request(_chunk(initial=True))
    for _ in range(2):
        step = scheduler.schedule()
        scheduler.update_from_output(step, _batch_output(step))
    scheduler.add_request(_plain("plain-a"))
    scheduler.add_request(_plain("plain-b"))
    step = scheduler.schedule()
    assert set(step.num_scheduled_tokens) == {"plain-a"}
    scheduler.update_from_output(step, _batch_output(step))
    scheduler.add_request(_chunk())
    step = scheduler.schedule()
    assert "stream" in step.num_scheduled_tokens and "plain-b" not in step.num_scheduled_tokens
    assert len(step.num_scheduled_tokens) == 3


@pytest.mark.parametrize(
    "info",
    [
        {"text_token": [9], "text_token_start": 1},
        {"text_token": [9], "text_token_start": 5},
        {"text_token": [4]},
        {"text_token": [4], "text_token_start": 2, "use_cfg": False},
        {"text_token": [4], "text_token_start": 2, "cfg_scale": 1.0},
        {"text_token": [4], "text_token_start": 2, "speaker_id": "other"},
        {"text_token": [4], "text_token_start": 2, "_cfg_pair": {}},
    ],
)
def test_invalid_stream_update_is_atomic_and_preserves_pair(info: dict[str, Any]) -> None:
    """Verify invalid stream update is atomic and preserves pair.

    Args:
        info: Additional request metadata.
    """
    scheduler = _mixed_scheduler()
    scheduler.add_request(_chunk(initial=True))
    update = _chunk()
    update.additional_information = serialize_additional_information(info)
    with pytest.raises(ValueError):
        scheduler.add_request(update)
    assert len(scheduler.requests) == 2
    assert all(not r.streaming_queue for r in scheduler.requests.values())
    assert scheduler._cfg_streams["stream"].submitted_tokens == 2


@pytest.mark.parametrize("bound", [None, 0, -1, True, 5000])
def test_stream_requires_feasible_explicit_history_bound(bound: object) -> None:
    """Verify stream requires feasible explicit history bound.

    Args:
        bound: Generation bound to validate, including malformed values.
    """
    scheduler = _mixed_scheduler()
    request = _chunk(initial=True)
    info = deserialize_additional_information(request.additional_information)
    info["max_stream_tokens"] = bound
    request.additional_information = serialize_additional_information(info)
    with pytest.raises(ValueError, match="max_stream_tokens"):
        scheduler.add_request(request)
    assert not scheduler.requests


def test_initial_stream_rejects_a_caller_supplied_boundary() -> None:
    """A caller cannot supply the prompt boundary that the model records at the initial prefill."""
    scheduler = _mixed_scheduler()
    request = _chunk(initial=True)
    info = deserialize_additional_information(request.additional_information)
    info["text_stream_context_len"] = 0
    request.additional_information = serialize_additional_information(info)
    with pytest.raises(ValueError, match="Streaming prompt boundary is reserved"):
        scheduler.add_request(request)
    assert not scheduler.requests


@pytest.mark.parametrize("initial", [False, True])
def test_stream_text_buffer_is_bounded_by_segment_generation_limit(initial: bool) -> None:
    """Verify stream text buffer is bounded by segment generation limit.

    Args:
        initial: Whether this is the initial text chunk.
    """
    scheduler = _mixed_scheduler()
    if not initial:
        scheduler.add_request(_chunk(initial=True))
    request = _chunk(initial=initial)
    info = deserialize_additional_information(request.additional_information)
    info["text_token"] = list(range(100))
    request.additional_information = serialize_additional_information(info)
    with pytest.raises(ValueError, match="text.*generation limit"):
        scheduler.add_request(request)


def test_stream_generation_bound_holds_while_a_newer_pair_is_preempted_under_pressure() -> None:
    """Verify only the newer pairs are preempted, whole, while a stream consumes text up to its generation bound.

    Like stock admission, a stream's continuation waits for blocks instead of preempting running pairs.
    """
    scheduler = _mixed_scheduler(max_num_seqs=6, num_blocks=17)
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    scheduler.add_request(_chunk(initial=True))
    scheduler.add_request(_guided("waiting"))
    scheduler.add_request(_guided("late"))
    stream_ids = set(scheduler.cfg_pairs["stream"].physical_ids)
    pairs = {name: set(scheduler.cfg_pairs[name].physical_ids) for name in ("waiting", "late")}
    preempted: set[str] = set()
    for i in range(6):
        if i:
            update = _chunk()
            update.additional_information = serialize_additional_information(
                {"text_token": [10 + i, 20 + i], "text_token_start": i * 2}
            )
            scheduler.add_request(update)
        for _ in range(2):
            step = scheduler.schedule()
            assert not stream_ids & set(step.preempted_req_ids)
            preempted |= set(step.preempted_req_ids)
            scheduler.update_from_output(step, _batch_output(step))
        assert all(_stale_outputs(r) == 0 for r in scheduler.requests.values())
    newer = pairs["waiting"] | pairs["late"]
    assert preempted and preempted <= newer, "pressure must preempt only the newer pairs"
    for ids in pairs.values():
        assert len(preempted & ids) in (0, 2), "a pair was split"
    update = _chunk()
    update.additional_information = serialize_additional_information({"text_token": [], "text_token_start": 12})
    with pytest.raises(ValueError, match="max_stream_tokens"):
        scheduler.add_request(update)
    scheduler.finish_requests("stream", RequestStatus.FINISHED_ABORTED)
    for _ in range(30):
        if not scheduler.requests:
            break
        step = scheduler.schedule()
        scheduler.update_from_output(step, _batch_output(step))
    assert not scheduler.requests and not scheduler.cfg_pairs
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free


def _chunk(
    *,
    initial: bool = False,
    request_id: str = "stream",
) -> OmniRequest:
    """Build an initial or resumed text chunk for paired streaming tests.

    Args:
        initial: Whether this is the initial text chunk.
        request_id: Public request identity.

    Returns:
        The configured initial or resumed OmniRequest.
    """
    info = {"text_token": [2, 3] if initial else [4, 5], "text_token_start": 0 if initial else 2}
    if initial:
        info.update(speaker_id="eng", use_cfg=True, cfg_scale=2.5, temperature=0.7, top_k=80, max_stream_tokens=12)
    request = _request(request_id, info=info, prompt=None if initial else [0], resumable=True)
    request.max_tokens = request.sampling_params.max_tokens = 2
    return request


def _tail(
    *,
    request_id: str = "stream",
    max_tokens: int = 2,
) -> OmniRequest:
    """Build the acoustic tail of a paired stream: an update without text.

    Args:
        request_id: Public request identity.
        max_tokens: Frames the tail may generate.

    Returns:
        The configured tail update.
    """
    request = _request(request_id, info={"text_token": []}, prompt=[0], resumable=True)
    request.max_tokens = request.sampling_params.max_tokens = max_tokens
    return request


@pytest.mark.parametrize("status", [RequestStatus.FINISHED_ABORTED, RequestStatus.FINISHED_STOPPED])
def test_late_continuation_chunk_after_stream_cleanup_is_dropped(status: RequestStatus) -> None:
    """A disconnect can race the input iterator; a late text update for a removed stream must not raise.

    Args:
        status: Final request status of the removed stream.
    """
    scheduler = _mixed_scheduler()
    scheduler.add_request(_chunk(initial=True))
    scheduler.finish_requests("stream", status)
    scheduler.add_request(_plain("survivor"))
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    scheduler.add_request(_chunk())
    assert set(scheduler.requests) == {"survivor"}
    assert not scheduler._cfg_streams and not scheduler.cfg_pairs
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free
    step = scheduler.schedule()
    assert set(step.num_scheduled_tokens) == {"survivor"}
    scheduler.update_from_output(step, _batch_output(step))


@pytest.mark.parametrize("status", [RequestStatus.FINISHED_ABORTED, RequestStatus.FINISHED_STOPPED])
def test_late_final_update_with_tokens_after_stream_cleanup_is_dropped(status: RequestStatus) -> None:
    """A final non-resumable update that still carries text for a removed stream must not raise.

    Args:
        status: Final request status of the removed stream.
    """
    scheduler = _mixed_scheduler()
    scheduler.add_request(_chunk(initial=True))
    scheduler.finish_requests("stream", status)
    scheduler.add_request(_plain("survivor"))
    scheduler.add_request(
        _request("stream", info={"text_token": [4, 5], "text_token_start": 2}, prompt=[0], resumable=False)
    )
    assert set(scheduler.requests) == {"survivor"}
    assert not scheduler._cfg_streams and not scheduler.cfg_pairs


@pytest.mark.parametrize(
    "info",
    [
        {"text_token": [4, 5]},
        {"text_token_start": 0},
        {"global_request_id": ["stream"], "omni_final_stage_id": 1, "text_token": [4]},
    ],
)
def test_late_resumable_placeholder_update_for_removed_stream_is_dropped(info: dict[str, Any]) -> None:
    """A resumable placeholder-prompt update is stream tail even without a text offset; it must not raise.

    Args:
        info: Request metadata shapes observed on disconnect races.
    """
    scheduler = _mixed_scheduler()
    scheduler.add_request(_chunk(initial=True))
    scheduler.finish_requests("stream", RequestStatus.FINISHED_ABORTED)
    scheduler.add_request(_plain("survivor"))
    scheduler.add_request(_request("stream", info=dict(info), prompt=[0], resumable=True))
    assert set(scheduler.requests) == {"survivor"}
    assert not scheduler._cfg_streams and not scheduler.cfg_pairs


def _stale_outputs(request: OmniRequest) -> int:
    """Count the outputs the scheduler would still drop for a request.

    Args:
        request: Physical engine request.

    Returns:
        Pending stale outputs recorded by the engine scheduler or by Omni.
    """
    return request.num_stale_output_tokens + getattr(request, "async_tokens_to_discard", 0)
