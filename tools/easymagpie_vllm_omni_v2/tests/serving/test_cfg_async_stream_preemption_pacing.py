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
"""Incremental async CFG streams under forced preemption, paced the way the server paces them: no stream is lost.

The server (``serving_stream.EasyMagpieInputStream``) submits a stream's next input only after Stage 0 reported the
previous segment finished, as an output carrying a ``finish_reason``. It stops waiting only when the Stage-1 audio of
the stream ends, which needs the Stage-0 sender's terminal payload. It never looks at scheduler state. A stream whose
segment end is never reported, or whose terminal payload never reaches Stage 1, therefore hangs the server even if
the scheduler itself is consistent. The other stream tests feed the next segment by peeking at the scheduler status
and cannot see that.

Here several streams run under the native two-deep batch queue with the real CFG sender filter. Each stream's inputs
have the server's shape: a first text chunk, the remaining text coalesced with EOS (or EOS alone), the acoustic tail,
then the final sentinel. Every input is delivered only after the completion of the previous one, a random number of
steps later. The server sends the final sentinel right after the tail; it reaches Stage 0 at once or a few steps
later, so also after a short tail has stopped at its limit. After an acoustic EOS the server still delivers its next
input, which arrives late. Pairs are preempted at random, so also with a step in flight and on a segment-ending step.

GPU origin: R5 Part B6.6 (async CFG compiled, incremental, 64 blocks, c16) lost one stream in 112: Stage 0 reported
two segment completions, then none; no audio reached the client, and the server timed out waiting.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import pytest
from easymagpie_vllm_omni.cfg_pairing import CFGPairingTransferFilter, is_cfg_hidden_id
from test_cfg_async_scheduler import async_scheduler
from test_cfg_scheduler import _request
from test_sender_dedup import _adapter
from vllm.v1.outputs import ModelRunnerOutput

# Largest stream bound (max_stream_tokens): a full stream history is 3 prompt tokens + 16. The pool holds every
# stream's full history at once (6 pairs need at most 120 blocks), so parked streams never exhaust it; preemption is
# forced instead. Half of the streams have a smaller bound that leaves a tail of 1 to 3 frames.
_BOUND = 16
_SHORT_TAILS = (1, 2, 3)
_TEXT_EOS = 9
_ACOUSTIC_EOS = 1  # the test requests' engine stop token
_STREAMS = 6
_AMPLE_POOL = 128
_FORCE_RATES = (0.05, 0.15, 0.3)
_EOS_RATES = (0.0, 0.05)
_SENTINEL_DELAYS = (0, 4)
_SEEDS = range(40)


@pytest.mark.parametrize("seed", _SEEDS)
@pytest.mark.parametrize("sentinel_delay", _SENTINEL_DELAYS)
@pytest.mark.parametrize("eos_rate", _EOS_RATES)
@pytest.mark.parametrize("force_rate", _FORCE_RATES)
def test_paced_streams_with_forced_preemptions_all_end_with_every_frame_and_one_terminal_payload(
    monkeypatch: pytest.MonkeyPatch, force_rate: float, eos_rate: float, sentinel_delay: int, seed: int
) -> None:
    """Every stream ends; each input is reported finished once; every frame and one terminal payload reach Stage 1.

    The acoustic tail never ends with a segment boundary: Stage 1 would take it for the stream's end and drop the
    audio of the terminal payload that follows.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
        force_rate: Probability that a running stream's growth is reported impossible in a step.
        eos_rate: Probability that a stream samples acoustic EOS in a step.
        sentinel_delay: Largest number of steps the final sentinel takes to reach Stage 0 after the tail.
        seed: Workload seed (stream shapes, arrivals, server delays, EOS and forced preemptions).
    """
    run = _run(monkeypatch, seed, _AMPLE_POOL, force_rate=force_rate, eos_rate=eos_rate, sentinel_delay=sentinel_delay)

    for stream in run.streams.values():
        context = f"{stream.name}: {stream.log}"
        assert not stream.duplicate_completions, context
        if stream.acoustic_eos:
            # The input the server sent after the EOS completion arrives late and is dropped, unanswered.
            assert stream.completions in (stream.inputs_sent, stream.inputs_sent - 1), context
        else:
            assert stream.completions == stream.inputs_sent, context
            assert stream.tokens == stream.expected_tokens, context
        assert len(stream.frames) == stream.tokens, f"frames lost or duplicated: {context}"
        assert len(set(stream.frames)) == len(stream.frames), f"a frame reached Stage 1 twice: {context}"
        assert stream.terminal_payloads == 1, context
        assert not stream.boundaries_after_tail, f"the stream paused after its acoustic tail: {context}"
    assert run.free_after == run.free_before, "blocks leaked"
    assert not run.scheduler._cfg_retiring and not run.scheduler.requests


def test_paced_streams_coverage_includes_preemption_with_steps_in_flight_at_segment_ends_and_eos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Coverage guard: forced preemption hits streams with a step in flight, also on a segment-ending step; EOS fires.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
    """
    runs = [_run(monkeypatch, seed, _AMPLE_POOL, force_rate=0.15, eos_rate=0.05) for seed in range(20)]

    assert sum(bool(run.preempted) for run in runs) >= 15
    assert sum(run.preempted_in_flight for run in runs) >= 20
    assert sum(run.preempted_at_segment_end for run in runs) >= 5, "too few preemptions on a segment-ending step"
    assert sum(stream.acoustic_eos for run in runs for stream in run.streams.values()) >= 10


def test_paced_streams_coverage_includes_tails_that_stop_before_the_final_sentinel_arrives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Coverage guard: with a delayed final sentinel, acoustic tails stop at their limit before it arrives.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
    """
    runs = [_run(monkeypatch, seed, _AMPLE_POOL, force_rate=0.15, sentinel_delay=4) for seed in range(20)]
    streams = [stream for run in runs for stream in run.streams.values()]

    assert sum(stream.tail_stopped_before_sentinel for stream in streams) >= 20
    assert sum(not stream.tail_stopped_before_sentinel for stream in streams) >= 20


# ---------------------------------------------------------------- helpers


@dataclass
class _Stream:
    """One server-side stream: its remaining inputs, what Stage 0 reported and what Stage 1 received for it."""

    name: str
    initial: Any
    inputs: list[Any]
    expected_tokens: int
    inputs_sent: int = 0
    completions: int = 0
    duplicate_completions: int = 0
    tokens: int = 0
    frames: list[str] = field(default_factory=list)
    terminal_payloads: int = 0
    acoustic_eos: bool = False
    deliver_at: int | None = None
    close_at: int | None = None
    closed: bool = False
    sentinel_at: int | None = None
    sentinel_sent: bool = False
    tail_delivered: bool = False
    tail_stopped_before_sentinel: bool = False
    boundaries_after_tail: int = 0
    log: list[str] = field(default_factory=list)


@dataclass
class _Run:
    """What one paced scenario did."""

    scheduler: Any
    adapter: Any
    streams: dict[str, _Stream]
    free_before: int
    free_after: int = 0
    preempted: set[str] = field(default_factory=set)
    preempted_in_flight: int = 0
    preempted_at_segment_end: int = 0


def _run(
    monkeypatch: pytest.MonkeyPatch,
    seed: int,
    num_blocks: int,
    *,
    force_rate: float = 0.0,
    eos_rate: float = 0.0,
    sentinel_delay: int = 0,
    limit: int = 2000,
) -> _Run:
    """Run paced streams to completion under the native queue; fail with each stuck stream's state.

    Args:
        monkeypatch: Fixture used to build the async scheduler.
        seed: Workload seed.
        num_blocks: Pool size.
        force_rate: Probability, per pre-pass look at a running stream, of reporting its growth as larger than the
            pool. The pre-pass then preempts the newest unit, as the bench's forced preemption does.
        eos_rate: Probability that a stream's scheduled step samples acoustic EOS.
        sentinel_delay: Largest number of iterations the final sentinel takes to reach Stage 0 after the tail; the
            delay of each stream is drawn from 0 to this bound.
        limit: Iteration bound.

    Returns:
        The finished run.
    """
    rng = random.Random(seed)
    model_rng = random.Random(seed + 1_000_003)
    transport_rng = random.Random(seed + 2_000_003)
    scheduler = async_scheduler(monkeypatch, max_num_seqs=12, num_blocks=num_blocks)
    adapter = _adapter()
    # vLLM-Omni 0.32 reads it on a session update; Stage 0 receives no chunks.
    adapter.receives_chunks = False
    scheduler.chunk_transfer_adapter = CFGPairingTransferFilter(adapter)
    run = _Run(scheduler, adapter, {}, scheduler.kv_cache_manager.block_pool.get_num_free_blocks())
    if force_rate:
        original = scheduler._growth_blocks

        def growth_blocks(request: Any) -> int:
            """Report a running public branch's growth as impossible at random, else the real growth."""
            if not is_cfg_hidden_id(request.request_id) and model_rng.random() < force_rate:
                return scheduler.kv_cache_manager.block_pool.num_gpu_blocks
            return original(request)

        scheduler._growth_blocks = growth_blocks
    for i in range(_STREAMS):
        stream = _plan(rng, f"s{i}", transport_rng.choice((None, *_SHORT_TAILS, None, None)))
        run.streams[stream.name] = stream
    arrivals = {name: rng.randrange(0, 12) for name in run.streams}
    pending: deque = deque()
    seen_tasks = 0

    def consume(index: int) -> None:
        nonlocal seen_tasks
        older, output = pending.popleft()
        for client in scheduler.update_from_output(older, output).values():
            for public in client.outputs:
                stream = run.streams.get(public.request_id)
                if stream is None:
                    continue
                stream.tokens += len(public.new_token_ids)
                if public.finish_reason is None or stream.closed:
                    continue
                stream.completions += 1
                stream.log.append(f"{index}: completion {stream.completions} of {stream.inputs_sent}")
                if stream.tail_delivered:
                    # The server has sent everything and paces nothing more.
                    stream.tail_stopped_before_sentinel |= not stream.sentinel_sent
                    continue
                if stream.deliver_at is not None:
                    stream.duplicate_completions += 1
                    stream.log.append(f"{index}: duplicate completion while a delivery is pending")
                # The server wakes on the completion and submits the next input a little later.
                stream.deliver_at = index + 1 + rng.randrange(0, 3)
        tasks = list(adapter._pending_save_reqs)
        for task in tasks[seen_tasks:]:
            stream = run.streams.get(task["request"].request_id)
            if stream is None or "_easymagpie_retire_sender" in task:
                continue  # the sender-retirement marker queued at finish carries no payload
            if stream.terminal_payloads:
                stream.log.append(f"{index}: payload after the terminal one")
            if task.get("multimodal_output"):
                stream.frames.append(task["multimodal_output"]["frame"])
            if task["is_segment_finished"] and stream.tail_delivered:
                stream.boundaries_after_tail += 1
                stream.log.append(f"{index}: segment boundary after the acoustic tail")
            if task["is_finished"]:
                stream.terminal_payloads += 1
                stream.log.append(f"{index}: terminal payload")
                # Stage 1 flushes the stream; when its audio ends, the server stops feeding input.
                stream.close_at = index + 1 + rng.randrange(0, 3)
        seen_tasks = len(tasks)

    for index in range(limit):
        for name, at in arrivals.items():
            if at == index:
                stream = run.streams[name]
                scheduler.add_request(stream.initial)
                stream.inputs_sent = 1
                stream.log.append(f"{index}: initial")
        for stream in run.streams.values():
            if stream.close_at is not None and stream.close_at <= index:
                _close(scheduler, stream, index)
            if stream.deliver_at is not None and stream.deliver_at <= index:
                stream.deliver_at = None
                _deliver(scheduler, stream, index, transport_rng.randint(0, sentinel_delay))
            if stream.sentinel_at is not None and stream.sentinel_at <= index:
                _send_sentinel(scheduler, stream, index)
        if (
            index > max(arrivals.values())
            and all(stream.closed for stream in run.streams.values())
            and not scheduler.requests
            and not pending
            and not scheduler._cfg_retiring
        ):
            break
        step = scheduler.schedule()
        for rid in step.preempted_req_ids or ():
            if is_cfg_hidden_id(rid):
                continue
            request = scheduler.requests[rid]
            # vLLM 0.27+ turns the placeholders of a victim's in-flight steps into stale output.
            in_flight = request.num_stale_output_tokens
            run.preempted.add(rid)
            run.preempted_in_flight += bool(in_flight)
            run.preempted_at_segment_end += bool(in_flight and request.num_output_tokens + 1 >= request.max_tokens)
            run.streams[rid].log.append(
                f"{index}: preempted (outputs {request.num_output_tokens}/{request.max_tokens}, in flight {in_flight})"
            )
        output = _execute(scheduler, step, run, model_rng, eos_rate, index)
        pending.append((step, output))
        if len(pending) >= 2:
            consume(index)
        if index > max(arrivals.values()) and not scheduler.requests:
            # Nothing left to schedule: apply the remaining results (retirement fences need the empty steps).
            while pending:
                consume(index)
    else:
        raise AssertionError("streams did not finish:\n" + _describe_stuck(run))
    run.free_after = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    return run


def _execute(scheduler: Any, step: Any, run: _Run, rng: random.Random, eos_rate: float, index: int) -> Any:
    """Build the runner output of a step at schedule time: one sampled token and one Stage-1 frame per history.

    A frame is labelled by the absolute position of the row that sampled it, which is unique within a session,
    including recompute spans. Both branches of a pair get the same frame label; the sender drops the private one.

    Args:
        scheduler: Async CFG scheduler.
        step: Schedule output.
        run: The run, for the EOS log.
        rng: Model random source.
        eos_rate: Probability that a public stream row samples acoustic EOS.
        index: Current iteration, for the log.

    Returns:
        The runner output.
    """
    computed = {new.req_id: new.num_computed_tokens for new in step.scheduled_new_reqs}
    cached = step.scheduled_cached_reqs
    computed.update({rid: cached.num_computed_tokens[i] for i, rid in enumerate(cached.req_ids)})
    ids = list(reversed(step.num_scheduled_tokens))
    tokens, frames = [], []
    for rid in ids:
        public = rid if not is_cfg_hidden_id(rid) else _public_of(scheduler, rid)
        stream = run.streams.get(public)
        eos = stream is not None and rid == public and rng.random() < eos_rate
        if eos:
            stream.acoustic_eos = True
            stream.log.append(f"{index}: samples acoustic EOS")
        tokens.append([_ACOUSTIC_EOS if eos else 0])
        frames.append({"frame": f"{public}@{computed[rid] + step.num_scheduled_tokens[rid] - 1}"})
    output = ModelRunnerOutput(
        req_ids=ids, req_id_to_index={rid: i for i, rid in enumerate(ids)}, sampled_token_ids=tokens
    )
    output.inter_stage_outputs = frames
    return output


def _public_of(scheduler: Any, rid: str) -> str:
    """Return the public identity of a private CFG branch.

    Args:
        scheduler: Async CFG scheduler.
        rid: Private branch identity.

    Returns:
        The public request identity of its pair.
    """
    return next(pair.conditional_id for pair in scheduler.cfg_pairs.values() if pair.unconditional_id == rid)


def _plan(rng: random.Random, name: str, tail: int | None) -> _Stream:
    """Plan one stream's inputs in the server's shape, with every text token available at once (no send delay).

    The first input is the client's first text chunk. When it finishes, the server coalesces all text queued since,
    with EOS appended if the client already sent ``input.done``; otherwise EOS follows alone. Then the acoustic tail
    takes the remaining budget. Some streams model a slower client: the remaining text arrives in several segments.

    Args:
        rng: Random source.
        name: Public request identity.
        tail: Frames of the acoustic tail, or None for the tail of the largest stream bound.

    Returns:
        The planned stream.
    """
    text = [30 + rng.randrange(0, 40) for _ in range(rng.randint(2, 9))]
    first = min(len(text), rng.randint(1, 5))
    segments: list[list[int]] = []
    rest = text[first:]
    while rest:
        size = len(rest) if rng.random() < 0.6 else rng.randint(1, len(rest))
        segments.append(rest[:size])
        rest = rest[size:]
    if segments and rng.random() < 0.7:
        segments[-1] = segments[-1] + [_TEXT_EOS]  # input.done was queued with the last text
    else:
        segments.append([_TEXT_EOS])
    submitted = first + sum(len(tokens) for tokens in segments)
    bound = _BOUND if tail is None else submitted + tail
    initial = _request(
        name,
        info={
            "text_token": text[:first],
            "text_token_start": 0,
            "speaker_id": "eng",
            "use_cfg": True,
            "cfg_scale": 2.5,
            "temperature": 0.7,
            "top_k": 80,
            "max_stream_tokens": bound,
        },
        resumable=True,
    )
    initial.max_tokens = initial.sampling_params.max_tokens = first
    inputs, start = [], first
    for tokens in segments:
        inputs.append(_update(name, {"text_token": tokens, "text_token_start": start}, len(tokens)))
        start += len(tokens)
    inputs.append(_update(name, {"text_token": []}, bound - submitted))
    expected = first + sum(update.max_tokens for update in inputs)
    return _Stream(name, initial, inputs, expected)


def _update(name: str, info: dict[str, Any], max_tokens: int) -> Any:
    """Build a stream continuation.

    Args:
        name: Public request identity.
        info: Update metadata.
        max_tokens: Frames the segment generates.

    Returns:
        The update request.
    """
    update = _request(name, info=info, prompt=[0], resumable=True)
    update.max_tokens = update.sampling_params.max_tokens = max_tokens
    return update


def _deliver(scheduler: Any, stream: _Stream, index: int, sentinel_delay: int) -> None:
    """Submit the stream's next input as the server does; the final sentinel follows the acoustic tail.

    Args:
        scheduler: Async CFG scheduler.
        stream: Stream whose previous input was reported finished.
        index: Current iteration, for the log.
        sentinel_delay: Iterations the final sentinel takes to reach Stage 0 after the tail; 0 delivers it at once.
    """
    if stream.closed or not stream.inputs:
        return
    scheduler.add_request(stream.inputs.pop(0))
    stream.inputs_sent += 1
    stream.log.append(f"{index}: input {stream.inputs_sent}")
    if not stream.inputs:
        stream.tail_delivered = True
        stream.sentinel_at = index + sentinel_delay
        if not sentinel_delay:
            _send_sentinel(scheduler, stream, index)


def _send_sentinel(scheduler: Any, stream: _Stream, index: int) -> None:
    """Deliver the final sentinel of a stream to Stage 0, once.

    Args:
        scheduler: Async CFG scheduler.
        stream: Stream whose input iterator is exhausted.
        index: Current iteration, for the log.
    """
    stream.sentinel_at = None
    if stream.sentinel_sent:
        return
    late = stream.name not in scheduler.requests
    scheduler.add_request(_request(stream.name, prompt=[0], info={}))
    stream.sentinel_sent = True
    stream.log.append(f"{index}: final sentinel{' (late)' if late else ''}")


def _close(scheduler: Any, stream: _Stream, index: int) -> None:
    """End the server side of a stream after its Stage-1 audio ended: the input iterator returns.

    Exhausting the iterator still sends the final sentinel, which arrives late if the stream already ended.

    Args:
        scheduler: Async CFG scheduler.
        stream: Stream whose terminal payload reached Stage 1.
        index: Current iteration, for the log.
    """
    stream.close_at = None
    stream.deliver_at = None
    stream.closed = True
    stream.log.append(f"{index}: audio ended, input closed")
    _send_sentinel(scheduler, stream, index)


def _describe_stuck(run: _Run) -> str:
    """Describe every unfinished stream: the server's view and both physical histories.

    Args:
        run: The run that did not finish.

    Returns:
        One block per stuck stream.
    """
    scheduler = run.scheduler
    waiting = {r.request_id for r in scheduler.waiting}
    running = {r.request_id for r in scheduler.running}
    lines = []
    for stream in run.streams.values():
        if stream.closed and stream.name not in scheduler.requests:
            continue
        lines.append(
            f"{stream.name}: sent {stream.inputs_sent}, completions {stream.completions}, "
            f"deliver_at {stream.deliver_at}, closed {stream.closed}, sentinel {stream.sentinel_sent}, tokens "
            f"{stream.tokens}/{stream.expected_tokens}, frames {len(stream.frames)}, terminal "
            f"{stream.terminal_payloads}, acoustic EOS {stream.acoustic_eos}"
        )
        pair = scheduler.cfg_pairs.get(stream.name)
        for rid in pair.physical_ids if pair else (stream.name,):
            request = scheduler.requests.get(rid)
            if request is None:
                lines.append(f"  {rid}: gone")
                continue
            steps = sum(rid in record.counts for record in scheduler._cfg_steps)
            lines.append(
                f"  {rid}: {request.status.name}, waiting {rid in waiting}, running {rid in running}, "
                f"computed {request.num_computed_tokens}, tokens {request.num_tokens}, outputs "
                f"{request.num_output_tokens}/{request.max_tokens}, placeholders {request.num_output_placeholders}, "
                f"steps {steps}, queued updates {len(request.streaming_queue or ())}"
            )
        lines.extend(f"    {entry}" for entry in stream.log[-14:])
    return "\n".join(lines)
