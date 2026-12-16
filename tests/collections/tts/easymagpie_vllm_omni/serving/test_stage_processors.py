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
from __future__ import annotations

import threading
from collections import defaultdict, deque
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import torch
from easymagpie_vllm_omni.config import NO_AUDIO_FRAME
from easymagpie_vllm_omni.stage_processors import _filter_audio_codes, talker2code2wav_async_chunk

if TYPE_CHECKING:
    from vllm_omni.data_entry_keys import OmniPayloadStruct
    from vllm_omni.distributed.omni_connectors.transfer_adapter.chunk_transfer_adapter import OmniChunkTransferAdapter


class _Request:
    external_req_id = "request-0"

    def __init__(self):
        self.finished = False
        self.resumable = True
        self.output_token_ids = []

    def is_finished(self):
        return self.finished


def _manager():
    return SimpleNamespace(
        config=SimpleNamespace(hf_config=SimpleNamespace(streaming_speech_delay=2)),
        connector=SimpleNamespace(
            config={
                "extra": {
                    "codec_chunk_frames": 2,
                }
            }
        ),
        code_prompt_token_ids=defaultdict(list),
    )


def _output(value: int):
    return {"audio_codes": torch.tensor([[value, value + 100]], dtype=torch.long)}


def test_async_codec_state_stays_continuous_across_resumable_segments():
    manager = _manager()
    request = _Request()

    # Warm-up is counted over the whole request, including segment boundaries.
    request.output_token_ids = [0]
    assert talker2code2wav_async_chunk(manager, _output(1), request) is None
    request.output_token_ids = [0, 0]
    request.finished = True
    warmup_flush = talker2code2wav_async_chunk(manager, _output(2), request, is_finished=True)
    assert warmup_flush.codes.audio.numel() == 0
    assert not bool(warmup_flush.meta.finished)

    # The processor retains its emission position across a segment stop.
    request.finished = False
    request.output_token_ids = [0]
    assert talker2code2wav_async_chunk(manager, _output(3), request) is None
    request.output_token_ids = [0, 0]
    request.finished = True
    first = talker2code2wav_async_chunk(manager, _output(4), request, is_finished=True)
    assert not bool(first.meta.finished)
    torch.testing.assert_close(first.codes.audio, torch.tensor([[3, 103], [4, 104]]))
    assert first.meta.left_context_size == 0

    request.finished = False
    request.output_token_ids = [0]
    assert talker2code2wav_async_chunk(manager, _output(5), request) is None
    request.output_token_ids = [0, 0]
    second = talker2code2wav_async_chunk(manager, _output(6), request)
    torch.testing.assert_close(second.codes.audio, torch.tensor([[5, 105], [6, 106]]))
    assert second.meta.left_context_size == 0

    # Repeated segment flushes at the same length must not duplicate audio.
    request.finished = True
    assert talker2code2wav_async_chunk(manager, None, request, is_finished=True) is None

    # Terminal completion releases the request-persistent state.
    request.resumable = False
    assert talker2code2wav_async_chunk(manager, None, request, is_finished=True) is None
    assert request.external_req_id not in manager._emp_seen_frames
    assert request.external_req_id not in manager._emp_request_speech_delay
    assert request.external_req_id not in manager._emp_emitted_frames
    assert request.external_req_id not in manager._emp_emitted_chunks
    assert request.external_req_id not in manager._emp_frame_buffer_base
    assert request.external_req_id not in manager._emp_frame_buffer


def test_resumable_segment_stop_does_not_flush_partial_codec_chunk():
    manager = _manager()
    manager.config.hf_config.streaming_speech_delay = 0
    manager.connector.config["extra"].update({"codec_chunk_frames": 4})
    request = _Request()

    assert talker2code2wav_async_chunk(manager, _output(1), request) is None
    request.finished = True
    assert talker2code2wav_async_chunk(manager, _output(2), request, is_finished=True) is None

    request.finished = False
    assert talker2code2wav_async_chunk(manager, _output(3), request) is None
    full = talker2code2wav_async_chunk(manager, _output(4), request)
    assert full is not None
    torch.testing.assert_close(full.codes.audio, torch.tensor([[1, 101], [2, 102], [3, 103], [4, 104]]))


def test_dialogue_turn_boundary_flushes_and_resets_codec_state():
    manager = _manager()
    manager.config.hf_config.streaming_speech_delay = 0
    manager.connector.config["extra"]["codec_chunk_frames"] = 4
    request = _Request()
    request.additional_information = {"reset_codec_on_segment": True}

    assert talker2code2wav_async_chunk(manager, _output(1), request) is None
    request.finished = True
    turn = talker2code2wav_async_chunk(manager, _output(2), request, is_finished=True)

    torch.testing.assert_close(turn.codes.audio, torch.tensor([[1, 101], [2, 102]]))
    assert turn.meta.codec_streaming is False
    assert request.external_req_id not in manager._emp_seen_frames
    assert request.external_req_id not in manager._emp_request_speech_delay
    assert request.external_req_id not in manager._emp_emitted_frames
    assert request.external_req_id not in manager._emp_emitted_chunks
    assert request.external_req_id not in manager._emp_frame_buffer_base
    assert request.external_req_id not in manager._emp_frame_buffer

    # A second response starts with fresh delay and chunk accounting even
    # though vLLM keeps the same resumable request ID for the dialogue.
    request.finished = False
    request.additional_information = {"reset_codec_on_segment": True}
    assert talker2code2wav_async_chunk(manager, _output(3), request) is None
    assert manager._emp_seen_frames[request.external_req_id] == 1


def test_async_codec_drops_only_warmup_not_moved_into_prefill():
    manager = _manager()
    manager.config.hf_config = SimpleNamespace(
        streaming_phonemes_delay=3,
        streaming_speech_delay=5,
    )
    manager.connector.config["extra"]["codec_chunk_frames"] = 1
    request = _Request()
    request.additional_information = {"text_prefill_num": 4}

    # The prefill callback carries no generated acoustic frame and must not
    # consume the one remaining warm-up slot.
    assert (
        talker2code2wav_async_chunk(
            manager,
            {"audio_codes": torch.full((1, 2), NO_AUDIO_FRAME, dtype=torch.long)},
            request,
        )
        is None
    )
    assert manager._emp_seen_frames[request.external_req_id] == 0

    assert talker2code2wav_async_chunk(manager, _output(1), request) is None
    first_audio = talker2code2wav_async_chunk(manager, _output(2), request)
    torch.testing.assert_close(first_audio.codes.audio, torch.tensor([[2, 102]]))


def test_async_codec_preserves_all_zero_acoustic_frame():
    manager = _manager()
    manager.config.hf_config = SimpleNamespace(streaming_speech_delay=0)
    manager.connector.config["extra"]["codec_chunk_frames"] = 1
    request = _Request()

    output = talker2code2wav_async_chunk(manager, {"audio_codes": torch.zeros(1, 2, dtype=torch.long)}, request)

    torch.testing.assert_close(output.codes.audio, torch.zeros(1, 2, dtype=torch.long))


def test_async_codec_forwards_terminal_audio_eos_row():
    manager = _manager()
    manager.config.hf_config = SimpleNamespace(
        streaming_speech_delay=0,
        forced_audio_eos_id=1025,
        codebook_size=1024,
    )
    manager.connector.config["extra"]["codec_chunk_frames"] = 4
    request = _Request()
    request.resumable = False

    assert talker2code2wav_async_chunk(manager, _output(1), request) is None
    assert talker2code2wav_async_chunk(manager, _output(2), request) is None

    request.finished = True
    terminal = talker2code2wav_async_chunk(
        manager,
        {"audio_codes": torch.tensor([[1025, 777]], dtype=torch.long)},
        request,
        is_finished=True,
    )

    assert bool(terminal.meta.finished)
    torch.testing.assert_close(terminal.codes.audio, torch.tensor([[1, 101], [2, 102], [1025, 777]]))


def test_forced_terminal_flushes_short_codec_tail_before_request_status_changes():
    manager = _manager()
    manager.config.hf_config.streaming_speech_delay = 0
    manager.connector.config["extra"]["codec_chunk_frames"] = 4
    request = _Request()

    assert talker2code2wav_async_chunk(manager, _output(1), request) is None
    request.resumable = False
    terminal = talker2code2wav_async_chunk(manager, None, request, is_finished=True)

    assert bool(terminal.meta.finished)
    torch.testing.assert_close(terminal.codes.audio, torch.tensor([[1, 101]]))
    assert request.external_req_id not in manager._emp_frame_buffer


def test_async_codec_buffer_drops_emitted_rows():
    manager = _manager()
    manager.config.hf_config.streaming_speech_delay = 0
    request = _Request()

    last = None
    for value in range(1, 11):
        last = talker2code2wav_async_chunk(manager, _output(value), request)

    assert last is not None
    torch.testing.assert_close(last.codes.audio, torch.tensor([[9, 109], [10, 110]]))
    assert last.meta.left_context_size == 0
    buffer = manager._emp_frame_buffer[request.external_req_id]
    assert buffer == []
    assert manager._emp_frame_buffer_base[request.external_req_id] == 10
    assert manager._emp_emitted_frames[request.external_req_id] == 10
    assert request.external_req_id not in manager.code_prompt_token_ids


def test_async_codec_uses_configured_startup_chunk_ramp():
    manager = _manager()
    manager.config.hf_config.streaming_speech_delay = 0
    manager.connector.config["extra"].update({"codec_chunk_frames": 4, "codec_startup_chunk_frames": [1, 2]})
    request = _Request()

    first = talker2code2wav_async_chunk(manager, _output(1), request)
    assert first is not None
    torch.testing.assert_close(first.codes.audio, torch.tensor([[1, 101]]))

    assert talker2code2wav_async_chunk(manager, _output(2), request) is None
    second = talker2code2wav_async_chunk(manager, _output(3), request)
    assert second is not None
    torch.testing.assert_close(second.codes.audio, torch.tensor([[2, 102], [3, 103]]))
    assert second.meta.left_context_size == 0

    for value in range(4, 7):
        assert talker2code2wav_async_chunk(manager, _output(value), request) is None
    steady = talker2code2wav_async_chunk(manager, _output(7), request)
    assert steady is not None
    torch.testing.assert_close(
        steady.codes.audio,
        torch.tensor([[4, 104], [5, 105], [6, 106], [7, 107]]),
    )
    assert steady.meta.left_context_size == 0
    assert manager._emp_emitted_chunks[request.external_req_id] == 3


def test_async_codec_allows_larger_first_chunk_than_steady_state():
    manager = _manager()
    manager.config.hf_config.streaming_speech_delay = 0
    manager.connector.config["extra"].update({"codec_chunk_frames": 4, "codec_startup_chunk_frames": [5]})
    request = _Request()

    for value in range(1, 5):
        assert talker2code2wav_async_chunk(manager, _output(value), request) is None
    first = talker2code2wav_async_chunk(manager, _output(5), request)
    assert first is not None
    torch.testing.assert_close(first.codes.audio, torch.tensor([[1, 101], [2, 102], [3, 103], [4, 104], [5, 105]]))


def test_async_codec_rejects_invalid_startup_chunk_ramp():
    manager = _manager()
    manager.config.hf_config.streaming_speech_delay = 0
    manager.connector.config["extra"].update({"codec_chunk_frames": 4, "codec_startup_chunk_frames": [1, 0]})
    with pytest.raises(ValueError, match="codec_startup_chunk_frames"):
        talker2code2wav_async_chunk(manager, _output(1), _Request())


def test_stateful_codec_emits_only_new_time_major_rows():
    manager = _manager()
    manager.config.hf_config.streaming_speech_delay = 0
    manager.connector.config["extra"].update({"codec_chunk_frames": 2})
    request = _Request()

    assert talker2code2wav_async_chunk(manager, _output(1), request) is None
    first = talker2code2wav_async_chunk(manager, _output(2), request)
    assert first.codes.audio.shape == (2, 2)
    torch.testing.assert_close(first.codes.audio, torch.tensor([[1, 101], [2, 102]]))
    assert first.meta.left_context_size == 0
    assert manager._emp_frame_buffer[request.external_req_id] == []

    assert talker2code2wav_async_chunk(manager, _output(3), request) is None
    second = talker2code2wav_async_chunk(manager, _output(4), request)
    assert second.codes.audio.shape == (2, 2)
    torch.testing.assert_close(second.codes.audio, torch.tensor([[3, 103], [4, 104]]))
    assert manager._emp_frame_buffer_base[request.external_req_id] == 4


def test_filter_drops_only_no_audio_sentinel_rows():
    frames = torch.tensor(
        [[NO_AUDIO_FRAME, NO_AUDIO_FRAME], [0, 0], [2048, 3000], [4097, 1]],
        dtype=torch.long,
    )

    filtered = _filter_audio_codes(frames)

    torch.testing.assert_close(filtered, frames[1:])


def test_filter_rejects_malformed_stage0_codes():
    with pytest.raises(ValueError, match=r"\[frames, codebooks\]"):
        _filter_audio_codes(torch.zeros(2, dtype=torch.long))


@pytest.mark.parametrize("slow_sender", [False, True])
def test_queued_codec_frames_use_the_request_status_captured_at_admission(slow_sender: bool) -> None:
    """A slow sender must not flush old frames using the request's later status.

    Args:
        slow_sender: Whether every frame is sent only after the request has finished.
    """
    sender, payloads = _native_sender()
    request = _stream_request()
    request.resumable = False
    for value in range(1, 8):
        request.finished = value == 7
        request.num_computed_tokens = value
        sender.save_async(_output(value), request)
        if not slow_sender:
            _drain(sender)
    _drain(sender)

    actual = torch.cat([payload.codes.audio.reshape(-1, 2) for payload in payloads])
    torch.testing.assert_close(actual, torch.tensor([[value, value + 100] for value in range(1, 8)]))
    assert [bool(payload.meta.finished) for payload in payloads] == [False, True]
    _assert_stream_state_released(sender, request.external_req_id)


def test_direct_codec_call_without_finish_flag_infers_live_request_status() -> None:
    """Verify a direct call without a finish flag flushes on the live request status and clears state."""
    manager = _manager()
    manager.config.hf_config.streaming_speech_delay = 0
    request = _Request()
    request.resumable = False
    assert talker2code2wav_async_chunk(manager, _output(1), request) is None
    request.finished = True
    output = talker2code2wav_async_chunk(manager, None, request)
    torch.testing.assert_close(output.codes.audio, torch.tensor([[1, 101]]))
    assert bool(output.meta.finished)
    assert request.external_req_id not in manager._emp_seen_frames


@pytest.mark.parametrize("cfg_filter", [False, True])
@pytest.mark.parametrize("frames", [0, 2, 4, 6])
@pytest.mark.parametrize("delayed_sender", [False, True])
def test_parked_stream_forced_terminal_flushes_codec_tail(cfg_filter: bool, frames: int, delayed_sender: bool) -> None:
    """The terminal that ends a parked stream carries the buffered codec tail and releases the stream state.

    Args:
        cfg_filter: Whether the scheduler reaches the sender through the CFG transfer filter.
        frames: Number of codec frames saved before the stream parks.
        delayed_sender: Whether queued sends are drained only after the terminal is admitted.
    """
    from easymagpie_vllm_omni.cfg_pairing import CFGPairingTransferFilter
    from vllm.v1.request import RequestStatus

    sender, payloads = _native_sender()
    transfer = CFGPairingTransferFilter(sender) if cfg_filter else sender
    session = _stream_request()
    session._omni_segment_generation = 0
    for value in range(1, frames + 1):
        session.num_computed_tokens = session.num_tokens = value
        transfer.save_async(_output(value), session, is_segment_finished=value == frames)
    if not delayed_sender:
        _drain(sender)

    # Omni ends a parked session this way when the final input update arrives.
    session.resumable = False
    session._omni_segment_generation = 1
    transfer.save_async(None, session, is_segment_finished=False, force_request_finished=True)
    transfer.finish_requests(session.request_id, RequestStatus.FINISHED_STOPPED, {session.request_id: session})
    _drain(sender)

    audio = [p.codes.audio for p in payloads if p.codes is not None and p.codes.audio is not None]
    actual = torch.cat([a.reshape(-1, 2) for a in audio]) if audio else torch.empty((0, 2), dtype=torch.long)
    expected = torch.tensor([[value, value + 100] for value in range(1, frames + 1)], dtype=torch.long).reshape(-1, 2)
    torch.testing.assert_close(actual, expected)
    assert sum(bool(p.meta.finished) for p in payloads) == 1
    assert bool(payloads[-1].meta.finished)
    _assert_stream_state_released(sender, session.external_req_id)


@pytest.mark.parametrize("status", ["FINISHED_STOPPED", "FINISHED_ABORTED"])
def test_finished_stream_drains_its_queued_tail_and_admits_nothing_new(status: str) -> None:
    """A stream finished while its terminal is queued sends its queued frames, and admits nothing until reclaimed.

    Args:
        status: Finish status passed to ``finish_requests``.
    """
    from vllm.v1.request import RequestStatus

    sender, payloads = _native_sender()
    session = _stream_request()
    session._omni_segment_generation = 0
    for value in (1, 2):
        session.num_computed_tokens = value
        sender.save_async(_output(value), session, is_segment_finished=value == 2)
    session.resumable = False
    session._omni_segment_generation = 1
    sender.save_async(None, session, is_segment_finished=False, force_request_finished=True)
    sender.finish_requests(session.request_id, RequestStatus[status], {session.request_id: session})

    # A request reusing the external id while the old generation drains is rejected loudly.
    reuse = _stream_request()
    reuse.request_id = "request-1-internal"
    reuse._omni_segment_generation = 1
    reuse.num_computed_tokens = 1
    assert not sender.has_active_sender(session.external_req_id)
    sender.save_async(_output(9), reuse)
    assert sender.collect_failed_send_request_ids() == {
        reuse.request_id: "previous sender generation is still draining"
    }

    _drain(sender)
    audio = torch.cat(
        [p.codes.audio.reshape(-1, 2) for p in payloads if p.codes is not None and p.codes.audio is not None]
    )
    torch.testing.assert_close(audio, torch.tensor([[1, 101], [2, 102]]))
    assert [bool(p.meta.finished) for p in payloads][-1]
    _assert_stream_state_released(sender, session.external_req_id)

    # Once the terminal is sent and the generation reclaimed, the external id is free again.
    sender.save_async(_output(3), reuse)
    assert session.external_req_id in sender._sender_tokens


@pytest.mark.parametrize("queued", [False, True])
def test_cfg_abort_releases_stream_state_and_preserves_a_fresh_generation(queued: bool) -> None:
    """An aborted CFG stream leaves no sender state behind and does not affect a fresh request.

    Args:
        queued: Whether the aborted request's frame is still queued when the abort arrives.
    """
    from easymagpie_vllm_omni.cfg_pairing import CFGPairingTransferFilter
    from vllm.v1.request import RequestStatus

    sender, payloads = _native_sender()
    transfer = CFGPairingTransferFilter(sender)
    request = _stream_request()
    request.num_computed_tokens = request.num_tokens = 1
    transfer.save_async(_output(1), request)
    if not queued:
        _drain(sender)
        assert request.external_req_id in sender._emp_frame_buffer
    transfer.finish_requests([request.request_id], RequestStatus.FINISHED_ABORTED, {request.request_id: request})
    fresh = _stream_request()
    fresh.request_id = "fresh-internal"
    fresh.external_req_id = "fresh-external"
    fresh.num_computed_tokens = fresh.num_tokens = 1
    transfer.save_async(_output(2), fresh)
    _drain(sender)

    _assert_stream_state_released(sender, request.external_req_id)
    torch.testing.assert_close(sender._emp_frame_buffer[fresh.external_req_id][0], torch.tensor([2, 102]))
    assert not payloads  # an abort does not publish a terminal


def test_cfg_transfer_filter_never_sends_a_private_branch() -> None:
    """A private CFG branch reaches the sender through neither save path nor through finish."""
    from easymagpie_vllm_omni.cfg_pairing import CFGPair, CFGPairingTransferFilter
    from vllm.v1.request import RequestStatus

    sender, payloads = _native_sender()
    transfer = CFGPairingTransferFilter(sender)
    pair = CFGPair.create("public")
    hidden = _stream_request()
    hidden.request_id = hidden.external_req_id = pair.unconditional_id
    hidden.num_computed_tokens = 1

    transfer.save_async(_output(1), hidden, is_segment_finished=True, new_token_ids=[1], segment_generation=0)
    transfer.save_async(None, hidden, is_segment_finished=False, force_request_finished=True)
    transfer.save_async_batch([{"multimodal_output": _output(1), "request": hidden}])
    transfer.finish_requests(None, RequestStatus.FINISHED_ABORTED, {hidden.request_id: hidden})

    assert not sender._pending_save_reqs and not sender._sender_tokens and not payloads


def _stream_request() -> _Request:
    """Build a live resumable Stage-0 request with the fields the native sender reads."""
    from vllm.v1.request import RequestStatus

    request = _Request()
    request.request_id = "request-0-internal"
    request.status = RequestStatus.RUNNING
    # The CFG sender judges "already sent" by committed tokens (prompt + outputs), like a real request's num_tokens.
    request.num_computed_tokens = request.num_tokens = 0
    return request


def _drain(sender: OmniChunkTransferAdapter) -> None:
    """Send every queued task on the calling thread."""
    while sender._pending_save_reqs:
        sender._send_single_request(sender._pending_save_reqs.popleft())


def _assert_stream_state_released(sender: OmniChunkTransferAdapter, external_req_id: str) -> None:
    """Assert that the sender holds no per-request state for the stream."""
    for name in (
        "put_req_chunk",
        "code_prompt_token_ids",
        "requests_num_chunks_sent",
        "_sender_tokens",
        "_emp_frame_buffer",
        "_emp_frame_buffer_base",
        "_emp_seen_frames",
        "_emp_request_speech_delay",
        "_emp_emitted_frames",
        "_emp_emitted_chunks",
    ):
        assert external_req_id not in getattr(sender, name, {}), name


def _native_sender() -> tuple[OmniChunkTransferAdapter, list[OmniPayloadStruct]]:
    """Build a native chunk transfer adapter whose connector records published payloads.

    The adapter has its real save admission, sender and sender cleanup, with the plugin's sender patch, and no receiver
    or background thread.

    Returns:
        The sender and the list receiving every payload it publishes.
    """
    from easymagpie_vllm_omni.connector_lifecycle import patch_sender_terminal_drain
    from vllm_omni.distributed.omni_connectors.transfer_adapter.chunk_transfer_adapter import OmniChunkTransferAdapter

    patch_sender_terminal_drain()
    payloads = []

    def put(**kwargs: Any) -> tuple[bool, int, None]:
        payloads.append(kwargs["data"])
        return True, 0, None

    sender = object.__new__(OmniChunkTransferAdapter)
    sender.config = SimpleNamespace(hf_config=SimpleNamespace(streaming_speech_delay=0))
    sender.connector = SimpleNamespace(stage_id=0, config={"extra": {"codec_chunk_frames": 4}}, put=put)
    sender.custom_process_next_stage_input_func = talker2code2wav_async_chunk
    sender.custom_process_next_stage_input_batch_func = None
    sender._processor_accepts_step_tokens = {}
    sender._sender_state_lock = threading.Lock()
    sender._sender_tokens = {}
    sender._segment_generation = defaultdict(int)
    sender.code_prompt_token_ids = defaultdict(list)
    sender.put_req_chunk = defaultdict(int)
    sender.ramp_chunk_count = defaultdict(int)
    sender.requests_num_chunks_sent = defaultdict(int)
    sender._adaptive_states = {}
    sender.request_payload = {}
    sender.request_ids_mapping = {}
    sender.requests_origin_status = {}
    sender._pending_streaming_prefills = {}
    sender.waiting_for_chunk_waiting_requests = deque()
    sender.waiting_for_chunk_running_requests = deque()
    sender._held_non_active = deque()
    sender._pending_save_reqs = deque()
    sender._save_cond = threading.Condition()
    sender.cleanup_receiver = lambda request_id: None
    sender._send_failure_lock = threading.Lock()
    sender._send_failures = {}
    return sender, payloads
