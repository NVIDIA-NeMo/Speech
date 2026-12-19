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
"""Streaming scheduler that propagates EasyMagpie request metadata.

Configure it on a single-stage deployment with::

    "scheduler_cls": "easymagpie_vllm_omni.scheduler.EasyMagpieARAsyncScheduler"
"""
from __future__ import annotations

import copy
import importlib.util
import inspect
import os
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from types import MethodType

import torch
from vllm.v1.request import Request, RequestStatus, StreamingUpdate
from vllm_omni.core.sched.omni_ar_scheduler import OmniARAsyncScheduler
from vllm_omni.core.sched.omni_generation_scheduler import OmniGenerationScheduler
from vllm_omni.distributed.omni_connectors.transfer_adapter.chunk_transfer_adapter import OmniChunkTransferAdapter

# vLLM-Omni 0.34 (Model Runner V2) ships without the EasyMagpie runtime patch. Phase admission then uses the Omni
# scheduler's own per-step hooks: ``_should_defer_waiting_admission`` hides the waiting queues for a decode step, and
# ``_begin_seeded_isolation`` / ``_finish_seeded_isolation`` bracket the upstream ``schedule()`` call, so ineligible
# running requests are set aside for exactly that call.
_PHASE_HOOKS_EMULATED = importlib.util.find_spec("vllm_omni.worker.gpu_ar_model_runner") is None


def _omni_corrects_segment_stop() -> bool:
    """True when vLLM-Omni's own segment-stop handler already discards the in-flight async tokens and rolls back.

    vLLM-Omni 0.24 hardcoded ``async_tokens_to_discard = 1`` and never rolled ``num_computed_tokens`` back, which the
    stop correction below repairs. vLLM-Omni 0.26 discards exactly the outstanding tokens and rolls back by the same
    amount, so applying the correction again subtracts that count twice and the resumed request regenerates positions it
    had already produced (repeated words at chunk boundaries). ``EASYMAGPIE_SEGMENT_STOP_CORRECTION`` forces the
    behaviour: ``on`` always applies the correction, ``off`` never does, ``auto`` (default) detects it from the source.
    """
    mode = os.environ.get("EASYMAGPIE_SEGMENT_STOP_CORRECTION", "auto").lower()
    if mode == "on":
        return False
    if mode == "off":
        return True
    try:
        return "outstanding_async_tokens" in inspect.getsource(OmniARAsyncScheduler.update_from_output)
    except (OSError, TypeError):
        return False


class TalkerFirstAudioPriority:
    """Opt-in talker decode policy that lets starting streams reach their first audio sooner.

    While at least one decoding stream has fewer than ``frames`` output frames, a decode step skips
    streams whose generated audio is more than ``lead_s`` seconds ahead of wall-clock time since
    their arrival. Starting streams then run in smaller, faster steps. A skipped stream becomes
    eligible again as soon as its lead falls to the margin, so it never drops below real time.
    With ``max_consecutive > 0`` every run of that many priority steps is followed by one
    unrestricted step, which bounds the throughput cost under steady arrivals.

    Only meaningful with phase admission: prefill eligibility is never changed.
    """

    def __init__(
        self,
        frames: int = 4,
        lead_s: float = 1.0,
        frames_per_second: float = 12.5,
        max_consecutive: int = 0,
        clock: Callable[[], float] = time.time,
    ):
        if frames < 1:
            raise ValueError("first-audio priority frames must be >= 1")
        if lead_s < 0:
            raise ValueError("first-audio priority lead must be >= 0 s")
        if frames_per_second <= 0:
            raise ValueError("talker frames per second must be > 0")
        if max_consecutive < 0:
            raise ValueError("first-audio priority max consecutive steps must be >= 0")
        self.frames = frames
        self.lead_s = lead_s
        self.frames_per_second = frames_per_second
        self.max_consecutive = max_consecutive
        self.clock = clock
        self.active = False
        self.consecutive = 0
        self.now = 0.0
        self.counts = Counter()

    @classmethod
    def from_env(cls) -> TalkerFirstAudioPriority | None:
        """Build the policy from ``EASYMAGPIE_TALKER_FIRST_AUDIO_*``; ``None`` unless enabled."""
        if os.environ.get("EASYMAGPIE_TALKER_FIRST_AUDIO_PRIORITY", "0") != "1":
            return None
        return cls(
            frames=int(os.environ.get("EASYMAGPIE_TALKER_FIRST_AUDIO_FRAMES", "4")),
            lead_s=float(os.environ.get("EASYMAGPIE_TALKER_FIRST_AUDIO_LEAD_S", "1.0")),
            frames_per_second=float(os.environ.get("EASYMAGPIE_TALKER_FRAMES_PER_SECOND", "12.5")),
            max_consecutive=int(os.environ.get("EASYMAGPIE_TALKER_FIRST_AUDIO_MAX_CONSECUTIVE", "0")),
        )

    def select(self, decoding: Iterable[Request]) -> bool:
        """Decide whether the next step is a priority step; ``decoding`` are the decode requests with work."""
        starting = any(request.num_output_tokens < self.frames for request in decoding)
        self.now = self.clock()
        if not starting:
            self.active = False
            self.consecutive = 0
        elif self.max_consecutive and self.consecutive >= self.max_consecutive:
            self.active = False
            self.consecutive = 0
            self.counts["forced_full_steps"] += 1
        else:
            self.active = True
            self.consecutive += 1
            self.counts["priority_steps"] += 1
        return self.active

    def defers(self, request: Request) -> bool:
        """Whether a decode request sits out the current priority step."""
        if not self.active or request.num_output_tokens < self.frames:
            return False
        lead = request.num_output_tokens / self.frames_per_second - (self.now - request.arrival_time)
        if lead > self.lead_s:
            self.counts["deferred_requests"] += 1
            return True
        return False

    def status(self) -> dict:
        return {
            "enabled": True,
            "frames": self.frames,
            "lead_s": self.lead_s,
            "max_consecutive": self.max_consecutive,
            "counts": dict(self.counts),
        }


class EasyMagpieARAsyncScheduler(OmniARAsyncScheduler):
    """Forward each chunk's token limit and additional information.

    This class also works around a bug in vLLM-Omni's async segment-stop
    handling that deadlocks paced streaming sessions. On a resumable segment
    stop, ``OmniARScheduler.update_from_output`` does::

        request.async_tokens_to_discard = 1        # hardcoded
        request.num_output_placeholders = 0

    i.e. it assumes exactly one async token is in flight and, unlike omni's own
    *resume* path, it never rolls ``num_computed_tokens`` back for the tokens it
    is about to discard. Combined with vLLM 0.24's async accounting (a discarded
    token returns early from ``AsyncScheduler._update_request_with_output``
    without decrementing ``num_output_placeholders``) this leaves the re-admitted
    session in an unschedulable state:

    * a leaked placeholder (``placeholders>0`` with ``num_computed==num_tokens``)
      permanently trips the scheduler's async skip-optimisation, or
    * ``num_computed_tokens == num_tokens`` with ``placeholders==0`` yields
      ``num_new_tokens==0``.

    Either way the request is never scheduled again and paced clients hang.

    The fix mirrors omni's resume path: snapshot the *true* number of in-flight
    async tokens at the moment of the stop, then after ``update_from_output`` set
    ``async_tokens_to_discard`` to that count (0 when nothing is in flight, so no
    spurious discard) and roll ``num_computed_tokens`` back by the same amount.

    TODO(upstream): fix ``OmniARScheduler.update_from_output`` directly so the
    segment-stop branch uses ``async_tokens_to_discard = num_output_placeholders``
    and ``num_computed_tokens -= num_output_placeholders`` (matching the resume
    branch), then drop this override.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Opt-in v1 admission policy: separate prefill and decode steps so cold prefills do not stall running streams.
        self.phase_admission_enabled = os.environ.get("EASYMAGPIE_PHASE_ADMISSION", "0") == "1"
        self.phase_admission_phase = "mixed"
        self.phase_admission_force_decode = False
        self.phase_admission_throttled = False
        self.phase_admission_counts = Counter()
        self._phase_hidden_running = None
        if (
            self.phase_admission_enabled
            and not _PHASE_HOOKS_EMULATED
            and getattr(self, "_easymagpie_phase_hooks_version", None) != 1
        ):
            raise RuntimeError("phase admission requires the version-1 scheduler eligibility hooks")
        self.admission_decode_fence = None
        if os.environ.get("EASYMAGPIE_ADMISSION_DECODE_FENCE", "0") == "1":
            from .admission_fence import AdmissionDecodeFence

            self.admission_decode_fence = AdmissionDecodeFence(self)
        self.first_audio_priority = TalkerFirstAudioPriority.from_env() if self.phase_admission_enabled else None

    def schedule(self, throttle_prefills: bool = False):
        return self._schedule_admission(throttle_prefills)

    def _schedule_admission(self, throttle_prefills: bool = False):
        if not getattr(self, "phase_admission_enabled", False):
            return super().schedule(throttle_prefills)
        self.phase_admission_throttled = throttle_prefills
        fence = getattr(self, "admission_decode_fence", None)
        try:
            output = super().schedule(throttle_prefills)
        except BaseException:
            if fence is not None:
                fence.clear("schedule_errors")
            raise
        phase = self.phase_admission_phase
        self.phase_admission_counts[f"{phase}_steps"] += 1
        self.phase_admission_counts[f"{phase}_requests"] += len(output.num_scheduled_tokens)
        self.phase_admission_counts[f"{phase}_tokens"] += output.total_num_scheduled_tokens
        if not output.num_scheduled_tokens:
            self.phase_admission_counts[f"{phase}_empty_steps"] += 1
        # An admission attempt cannot indefinitely prevent existing streams from decoding.
        self.phase_admission_force_decode = phase == "prefill"
        if fence is not None:
            fence.after_schedule(self, output)
        return output

    def _should_defer_waiting_admission(self) -> bool:
        parent_defer = self._select_admission_phase()
        if _PHASE_HOOKS_EMULATED and getattr(self, "phase_admission_enabled", False):
            # A decode step admits nothing (the patched ``_can_schedule_waiting_requests`` on 0.26).
            return parent_defer or self.phase_admission_phase == "decode"
        return parent_defer

    def _begin_seeded_isolation(self):
        step = super()._begin_seeded_isolation()
        self._phase_hidden_running = None
        if not (_PHASE_HOOKS_EMULATED and getattr(self, "phase_admission_enabled", False)):
            return step
        if self.phase_admission_phase == "mixed":
            return step
        # The patched ``_is_running_request_eligible`` on 0.26: ineligible running requests sit out this step.
        hidden = [request for request in self.running if not self._phase_running_eligible(request)]
        if hidden:
            hidden_ids = {id(request) for request in hidden}
            order = list(self.running)
            self.running = [request for request in self.running if id(request) not in hidden_ids]
            self._phase_hidden_running = (order, hidden)
            # Hidden requests still hold slots: keep admission capacity unchanged.
            step.limit = max(0, step.limit - len(hidden))
        return step

    def _finish_seeded_isolation(self, step, *, scheduled_any: bool) -> None:
        hidden = self._phase_hidden_running
        if hidden is not None:
            self._phase_hidden_running = None
            order, hidden_requests = hidden
            current = self.running
            keep = {id(request) for request in current} | {id(request) for request in hidden_requests}
            original = {id(request) for request in order}
            # Original order for surviving and hidden requests, then any request admitted this step.
            self.running = [request for request in order if id(request) in keep] + [
                request for request in current if id(request) not in original
            ]
        super()._finish_seeded_isolation(step, scheduled_any=scheduled_any)

    def _select_admission_phase(self) -> bool:
        parent_defer = super()._should_defer_waiting_admission()
        if not getattr(self, "phase_admission_enabled", False):
            return parent_defer
        self.phase_admission_phase = "mixed"
        unsupported = (
            self.phase_admission_throttled
            or self.num_spec_tokens != 0
            or self.num_sampled_tokens_per_step != 1
            or self.parallel_config.pipeline_parallel_size != 1
            or self.connector is not None
            or self.ec_connector is not None
            or self.vllm_config.model_config.stage_id != 0
        )
        if unsupported:
            self.phase_admission_counts["unsupported_fallback_steps"] += 1
            fence = getattr(self, "admission_decode_fence", None)
            if fence is not None:
                fence.clear("released_unsupported")
            return parent_defer

        def has_work(request):
            return (
                request.status == RequestStatus.RUNNING
                and self.current_step + 1 >= request.next_decode_eligible_step
                and request.num_tokens_with_spec + request.num_output_placeholders > request.num_computed_tokens
                and not (
                    request.num_output_placeholders > 0
                    and request.num_computed_tokens + 2 - request.num_output_placeholders
                    >= request.num_prompt_tokens + request.max_tokens
                )
            )

        running_prefill = False
        running_decode = False
        for request in self.running:
            if has_work(request):
                if self._phase_request_is_prefill(request):
                    running_prefill = True
                else:
                    running_decode = True
        admission_space = len(self.running) + self.num_waiting_for_streaming_input < self.max_num_running_reqs
        waiting_prefill = admission_space and bool(self.waiting or getattr(self, "skipped_waiting", None) or getattr(self, "kv_holding_waiting", None)) and not parent_defer
        fence = getattr(self, "admission_decode_fence", None)
        fence_decode = fence.select(self, has_work, waiting_prefill) if fence is not None else False
        priority = getattr(self, "first_audio_priority", None)
        if priority is not None:
            priority.select(r for r in self.running if has_work(r) and not self._phase_request_is_prefill(r))
        if running_decode and (self.phase_admission_force_decode or fence_decode):
            self.phase_admission_phase = "decode"
        elif running_prefill or waiting_prefill:
            self.phase_admission_phase = "prefill"
        else:
            self.phase_admission_phase = "decode"
        return parent_defer

    def _phase_request_is_prefill(self, request: Request) -> bool:
        pending_tokens = request.num_tokens_with_spec + request.num_output_placeholders - request.num_computed_tokens
        return request.is_prefill_chunk or pending_tokens > 1

    def _is_running_request_eligible(self, request: Request) -> bool:
        return self._phase_running_eligible(request)

    def _phase_running_eligible(self, request: Request) -> bool:
        phase = getattr(self, "phase_admission_phase", "mixed")
        if not getattr(self, "phase_admission_enabled", False) or phase == "mixed":
            return True
        is_prefill = self._phase_request_is_prefill(request)
        if is_prefill != (phase == "prefill"):
            return False
        priority = getattr(self, "first_audio_priority", None)
        return is_prefill or priority is None or not priority.defers(request)

    def _can_schedule_waiting_requests(self) -> bool:
        return not getattr(self, "phase_admission_enabled", False) or self.phase_admission_phase != "decode"

    def phase_admission_status(self) -> dict:
        return {
            "enabled": self.phase_admission_enabled,
            "phase": self.phase_admission_phase,
            "force_decode_next": self.phase_admission_force_decode,
            "counts": dict(self.phase_admission_counts),
            "decode_fence": (
                self.admission_decode_fence.status()
                if getattr(self, "admission_decode_fence", None) is not None
                else {"enabled": False}
            ),
            "first_audio_priority": (
                self.first_audio_priority.status()
                if getattr(self, "first_audio_priority", None) is not None
                else {"enabled": False}
            ),
        }

    def add_request(self, request: Request) -> None:
        session = self.requests.get(request.request_id)
        if (
            session is not None
            and session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
            and session.resumable
            and not request.resumable
            and self.chunk_transfer_adapter is not None
        ):
            # TODO(vLLM/vLLM-Omni upstream): a final non-resumable update
            # received while the existing session is already waiting is turned
            # directly into FINISHED_ABORTED by Scheduler.add_request(). That
            # bypasses the Stage-0 output path, so async-chunk never publishes
            # its terminal payload and every downstream stage waits forever.
            # Upstream must publish terminal connector state before freeing the
            # waiting session; remove this bridge once it does. A shallow copy
            # lets the sender observe a terminal Request without mutating the
            # live session before vLLM performs its normal final-update cleanup.
            terminal_request = copy.copy(session)
            terminal_request.resumable = False
            terminal_request.status = RequestStatus.FINISHED_STOPPED
            self.chunk_transfer_adapter.save_async(
                multimodal_output=None,
                request=terminal_request,
                is_segment_finished=False,
            )

        super().add_request(request)

    _omni_corrects_stop = _omni_corrects_segment_stop()

    def _update_request_with_output(self, request: Request, new_token_ids):
        new_token_ids, stopped = super()._update_request_with_output(request, new_token_ids)
        if stopped:
            # After super() has decremented the placeholder for the stopping
            # token, ``num_output_placeholders`` is the number of *other* async
            # tokens still in flight for this request — the value omni's stop
            # handler should have used but overwrites with a hardcoded 1. Record
            # it so update_from_output can restore the correct accounting. Only
            # tracked while inside update_from_output, so there is no per-step
            # cost beyond the (rare) segment stops themselves.
            pending = getattr(self, "_emp_stopped_this_step", None)
            if pending is not None:
                pending.append((request, request.num_output_placeholders))
        return new_token_ids, stopped

    def update_from_output(self, scheduler_output, model_runner_output):
        self._emp_stopped_this_step = []
        try:
            outputs = super().update_from_output(scheduler_output, model_runner_output)
            for request, snap in self._emp_stopped_this_step:
                # Only correct resumable stops where omni actually armed a discard, and only when omni has not already
                # corrected the accounting itself (0.26): doing both would roll the request back twice.
                if not self._omni_corrects_stop and getattr(request, "async_tokens_to_discard", 0) > 0:
                    request.async_tokens_to_discard = snap
                    if snap > 0:
                        request.num_computed_tokens -= snap
                request_id = getattr(request, "request_id", None)
                if request_id is not None and not getattr(request, "resumable", False):
                    _set_segment_finished(outputs, request_id, False)
        finally:
            self._emp_stopped_this_step = None
        return outputs

    def _handle_stopped_request(self, request: Request) -> bool:
        # The input engine queues ``None`` after the final StreamingInput but
        # leaves the existing session's ``resumable`` flag set. Clear it before
        # the base handler consumes the sentinel so the chunk-transfer adapter
        # emits a true terminal payload and releases request-persistent codec
        # state. An empty queue still means "waiting for more websocket input".
        streaming_queue = getattr(request, "streaming_queue", None)
        if getattr(request, "resumable", False) and streaming_queue and streaming_queue[0] is None:
            request.resumable = False
        return super()._handle_stopped_request(request)

    def _update_request_as_session(self, session: Request, update: StreamingUpdate) -> None:
        super()._update_request_as_session(session, update)
        if update.additional_information is not None:
            session.additional_information = update.additional_information

        # Defensive guard: if a resumed session has every token already computed
        # (``num_computed_tokens >= num_tokens``), the upstream scheduler computes
        # ``num_new_tokens == 0`` and trips ``assert num_new_tokens > 0``. Roll
        # back one token so there is always something to recompute and sample from
        # — the same "recompute the last token" corrective vLLM applies on a full
        # prompt cache hit (see Scheduler._update_waiting_for_remote_kv).
        if session.num_computed_tokens >= session.num_tokens:
            session.num_computed_tokens = session.num_tokens - 1


def _codec_payload_frames(info, num_quantizers: int) -> int:
    """Return the number of time-major acoustic rows in a connector payload."""
    codes = info.get("codes", {}) if isinstance(info, dict) else {}
    audio = codes.get("audio") if isinstance(codes, dict) else None
    if not isinstance(audio, torch.Tensor) or audio.numel() == 0:
        return 0
    if audio.ndim == 2:
        return int(audio.shape[0])
    if audio.ndim == 1 and audio.numel() % num_quantizers == 0:
        return int(audio.numel() // num_quantizers)
    raise ValueError(f"invalid native codec payload shape: {tuple(audio.shape)}")


def _set_segment_finished(outputs, request_id: str, value: bool) -> None:
    """Set the streaming-boundary bit on one scheduler output."""
    if not isinstance(outputs, dict):
        return
    for client_outputs in outputs.values():
        for output in getattr(client_outputs, "outputs", ()):
            if getattr(output, "request_id", None) == request_id:
                output.is_segment_finished = value


def _payload_audio(info):
    """The acoustic-code tensor held in a request's connector payload, or ``None``."""
    codes = info.get("codes") if isinstance(info, dict) else None
    audio = codes.get("audio") if isinstance(codes, dict) else None
    return audio if isinstance(audio, torch.Tensor) else None


def _replace_token_ids(tokens, values: list[int]) -> None:
    """Replace a request's token ids in place (``list`` before vLLM 0.34, ``array``-backed ``TokenBuffer`` after)."""
    del tokens[:]
    tokens.extend(values)


def _poll_native_codec_chunk_unlocked(adapter: OmniChunkTransferAdapter, entry) -> bool:
    """Receive a chunk without resetting the vLLM state-cache position.

    ``entry`` is the request (vLLM-Omni <= 0.26) or the adapter's ``_LoadEntry`` wrapping it (0.34).
    """
    request: Request = getattr(entry, "request", entry)
    audio_before_poll = _payload_audio(getattr(request, "additional_information", None))
    old_num_computed_tokens = request.num_computed_tokens
    # Async-chunk prewarm may install one unscheduled placeholder before the
    # first real payload. Only tokens with materialized state are retained.
    old_prompt = list(request.prompt_token_ids or [])[:old_num_computed_tokens]
    old_all_token_ids = list(request._all_token_ids)[:old_num_computed_tokens]

    received = OmniChunkTransferAdapter._poll_single_request(adapter, entry)
    if not received:
        segment_boundary_received = request.request_id in adapter.segment_finished_requests
        request.prompt_token_ids = old_prompt
        _replace_token_ids(request._all_token_ids, old_all_token_ids)
        request.num_prompt_tokens = len(old_prompt)
        request.num_computed_tokens = old_num_computed_tokens
        request.update_block_hashes()

        # TODO(vLLM-Omni upstream): `_poll_single_request()` consumes an empty
        # `is_segment_finished` payload, records the boundary, and then returns
        # False before publishing scheduler readiness through
        # `_finished_load_reqs`. This leaves Stage 1 parked in
        # WAITING_FOR_CHUNK forever. Upstream should treat
        # `payload_segment_finished` like `payload_finished` in its early-return
        # condition; remove this private-state bridge once that fix is available.
        if segment_boundary_received:
            adapter._finished_load_reqs.add(request.request_id)
        return segment_boundary_received

    # vLLM-Omni 0.26 merges a received payload into ``additional_information`` and skips the ``codes`` entry when the
    # payload carries no codes (a segment-boundary marker, or an empty terminal payload), so the previous chunk's codes
    # stay in place. Counting frames from that field would schedule the previous chunk a second time (about 0.5 s of
    # repeated audio per request). Only codes delivered by this poll, a new tensor, count as frames.
    audio_after_poll = _payload_audio(request.additional_information)
    delivered_new_codes = audio_after_poll is not None and audio_after_poll is not audio_before_poll
    frames = (
        _codec_payload_frames(request.additional_information, adapter._easymagpie_num_quantizers)
        if delivered_new_codes
        else 0
    )
    placeholders = [0] * frames
    request.prompt_token_ids = old_prompt + placeholders
    _replace_token_ids(request._all_token_ids, old_all_token_ids + placeholders)
    request.num_prompt_tokens = len(request.prompt_token_ids)
    request.num_computed_tokens = old_num_computed_tokens
    request.update_block_hashes()
    return True


# Same switch as ``codec.packed.OWNED_CODEC_STATE``: on vLLM-Omni 0.34 (MRV2) the codec model owns its per-stream state
# and every chunk replaces the Stage-1 prompt; on 0.26 one append-only request carries vLLM-managed state pages.
_CHUNK_REPLACEMENT = importlib.util.find_spec("vllm_omni.worker.gpu_generation_model_runner") is None


def _poll_replacing_codec_chunk(adapter: OmniChunkTransferAdapter, entry) -> bool:
    """vLLM-Omni 0.34: schedule exactly the frames this poll delivered, one placeholder per frame.

    Upstream schedules a 2-D code payload as one placeholder, and a payload without codes (a segment boundary or an
    empty terminal chunk) leaves the previous chunk's codes in ``additional_information``. Replace the prompt with one
    placeholder per new frame, and clear stale codes so a boundary step decodes nothing.
    """
    request: Request = entry.request
    audio_before_poll = _payload_audio(getattr(request, "additional_information", None))
    received = OmniChunkTransferAdapter._poll_single_request(adapter, entry)
    if not received:
        return False
    info = request.additional_information
    audio_after_poll = _payload_audio(info)
    if audio_after_poll is not None and audio_after_poll is not audio_before_poll:
        frames = _codec_payload_frames(info, adapter._easymagpie_num_quantizers)
        if frames:
            request.prompt_token_ids = [0] * frames
            adapter._refresh_generation_chunk_prefill_state(request)
            request.num_computed_tokens = 0
            return True
    if audio_after_poll is not None and audio_after_poll.numel():
        info["codes"] = {**info["codes"], "audio": audio_after_poll.new_empty((0, adapter._easymagpie_num_quantizers))}
    return True


def _poll_native_codec_chunk(adapter: OmniChunkTransferAdapter, entry) -> bool:
    """Publish connector readiness only after the request payload is coherent."""
    with adapter._easymagpie_chunk_lock:
        if _CHUNK_REPLACEMENT:
            return _poll_replacing_codec_chunk(adapter, entry)
        return _poll_native_codec_chunk_unlocked(adapter, entry)


def _codec_segment_resets_state(request: Request) -> bool:
    """Whether the completed Stage-1 segment is a dialogue utterance boundary."""
    payload = getattr(request, "additional_information", None)
    if payload is None:
        payload = getattr(request, "model_intermediate_buffer", None)
    meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
    codec_streaming = meta.get("codec_streaming") if isinstance(meta, dict) else None
    if isinstance(codec_streaming, torch.Tensor):
        return codec_streaming.numel() == 1 and not bool(codec_streaming.item())
    return codec_streaming is False


def _first_chunk_waiting(request: Request) -> bool:
    """A waiting Stage-1 request whose first codec chunk has arrived and was never decoded."""
    return len(request.prompt_token_ids or ()) > 0 and request.num_computed_tokens == 0


def split_for_first_chunk_priority(
    waiting_queue, running_queue: list[Request], deferred_last_step: bool
) -> tuple[list[Request], list[Request]]:
    """Return ``(kept_running, deferred_running)`` for one codec step.

    When a new stream's first chunk is ready, ongoing streams (``num_computed_tokens > 0``)
    sit out one step so the first chunk is decoded in a small batch. Ongoing streams are
    never deferred on two consecutive steps, so they cannot starve under steady arrivals.
    """
    running = list(running_queue)
    if deferred_last_step or not any(_first_chunk_waiting(r) for r in waiting_queue):
        return running, []
    kept = [r for r in running if r.num_computed_tokens == 0]
    deferred = [r for r in running if r.num_computed_tokens != 0]
    return kept, deferred


class EasyMagpieCodecScheduler(OmniGenerationScheduler):
    """Keep each Stage-1 stream on one append-only native vLLM request."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        adapter = self.chunk_transfer_adapter
        if adapter is None:
            raise ValueError("the native EasyMagpie codec requires async_chunk")
        config = self.vllm_config.model_config.hf_config
        num_quantizers = int(getattr(config, "num_stacked_codebooks", 0))
        if num_quantizers <= 0:
            raise ValueError("native EasyMagpie codec config has no stacked codebooks")
        adapter._easymagpie_chunk_lock = threading.Lock()
        adapter._easymagpie_num_quantizers = num_quantizers
        adapter._poll_single_request = MethodType(_poll_native_codec_chunk, adapter)
        self._easymagpie_reset_on_update: set[str] = set()
        # Opt-in: decode first chunks of new streams in a codec step of their own. Ongoing streams
        # already have audio buffered at the client, so one skipped step is not audible, while a
        # first chunk batched with many 8-frame chunks takes 2-3x longer (TTFA).
        self._first_chunk_priority = os.environ.get("EASYMAGPIE_CODEC_FIRST_CHUNK_PRIORITY", "0") == "1"
        self._deferred_running: list[Request] = []
        self._deferred_last_step = False
        if self._first_chunk_priority:
            process_pending_chunks = adapter.process_pending_chunks

            def process_then_prioritize(waiting_queue, running_queue, **kwargs):
                process_pending_chunks(waiting_queue, running_queue, **kwargs)
                kept, deferred = split_for_first_chunk_priority(
                    waiting_queue, running_queue, self._deferred_last_step
                )
                self._deferred_last_step = bool(deferred)
                if deferred:
                    running_queue[:] = kept
                    self._deferred_running = deferred

            adapter.process_pending_chunks = process_then_prioritize

    def add_request(self, request: Request) -> None:
        # The terminal text update also prewarms Stage 1. Wait for the
        # connector's terminal chunk so queued audio can drain first.
        if not request.resumable and request.request_id in self.requests:
            return
        super().add_request(request)

    def _update_request_as_session(self, session: Request, update: StreamingUpdate) -> None:
        """Resume a text chunk, or reset Stage 1 for a new dialogue reply.

        Every incremental text update prewarms downstream stages again. vLLM
        turns the duplicate Stage-1 request into a streaming update, but the
        generation scheduler's default handler replaces its prompt and resets
        ``num_computed_tokens``. For the native codec the update carries no new
        codec input; it only signals that another upstream segment is coming.
        Keep the append-only prompt position and vLLM-managed codec state intact.
        """
        reset_on_update = getattr(self, "_easymagpie_reset_on_update", set())
        if _CHUNK_REPLACEMENT:
            # Chunks replace the prompt; the codec model keeps the stream's state by request id.
            # TODO(0.34 port): a dialogue reply (``reset_on_update``) must reset the model-owned codec state.
            reset_on_update.discard(session.request_id)
            return super()._update_request_as_session(session, update)
        if session.request_id in reset_on_update:
            reset_on_update.discard(session.request_id)
            self.chunk_transfer_adapter.segment_finished_requests.discard(session.request_id)
            return super()._update_request_as_session(session, update)

        prompt_token_ids = session.prompt_token_ids
        all_token_ids = list(session._all_token_ids)
        num_prompt_tokens = session.num_prompt_tokens
        num_computed_tokens = session.num_computed_tokens
        additional_information = session.additional_information

        super()._update_request_as_session(session, update)

        session.prompt_token_ids = prompt_token_ids
        _replace_token_ids(session._all_token_ids, all_token_ids)
        session.num_prompt_tokens = num_prompt_tokens
        session.num_computed_tokens = num_computed_tokens
        session.additional_information = additional_information
        session.update_block_hashes()

    def _handle_stopped_request(self, request: Request) -> bool:
        adapter = self.chunk_transfer_adapter
        segment_boundary = request.request_id in adapter.segment_finished_requests
        reset_codec = _codec_segment_resets_state(request)
        if reset_codec:
            # Arm the reset before the base handler consumes a queued update;
            # it calls our _update_request_as_session override synchronously.
            self._easymagpie_reset_on_update.add(request.request_id)

        finished = super()._handle_stopped_request(request)
        if finished:
            self._easymagpie_reset_on_update.discard(request.request_id)
        else:
            if reset_codec and request.request_id in self._easymagpie_reset_on_update:
                # The connector can supply the next reply before a deferred prewarm
                # update is consumed. Clear the completed reply before polling again.
                with adapter._easymagpie_chunk_lock:
                    self._release_replaced_streaming_prompt_cache(request)
                    request.prompt_token_ids = []
                    request._all_token_ids.clear()
                    request._output_token_ids.clear()
                    request.block_hashes.clear()
                    request.num_prompt_tokens = 0
                    request.num_computed_tokens = 0
                    self._easymagpie_reset_on_update.discard(request.request_id)
            segment_requests = getattr(self, "_easymagpie_segment_requests", None)
            if segment_requests is not None:
                segment_requests.add(request.request_id)
            if not reset_codec and request.num_computed_tokens > 0:
                stopped_sessions = getattr(self, "_easymagpie_stopped_sessions", None)
                if stopped_sessions is not None:
                    stopped_sessions.append(request)

        if segment_boundary:
            # TODO(vLLM-Omni upstream): metadata-only boundaries become ready
            # without scheduling tokens, so the adapter never consumes these
            # readiness entries. Clear them exactly when Stage 1 consumes the
            # boundary; otherwise the next turn schedules its prewarm token
            # against the previous codec payload.
            adapter.segment_finished_requests.discard(request.request_id)
            adapter._finished_load_reqs.discard(request.request_id)
            adapter.requests_with_ready_chunks.discard(request.request_id)
        return finished

    def _resume_codec_after_segment(self, session: Request) -> None:
        """Keep a resumable codec request on the worker's cached-request path."""
        # A metadata-only boundary can arrive before the first codec payload.
        # No worker-side request/cache exists until a model step is scheduled;
        # leave this cold session on the new-request path instead of issuing a
        # cached-request update for a state the codec worker has never created.
        # With chunk replacement (0.34) the codec state lives in the model, so the new-request path is correct.
        if _CHUNK_REPLACEMENT or session.num_computed_tokens == 0:
            return

        waiting_for_input = session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
        if session in self.waiting:
            self.waiting.remove_requests((session,))
        if session in self.kv_holding_waiting:
            self.kv_holding_waiting.remove_requests((session,))
        self.deferred_waiting.discard(session)
        if waiting_for_input:
            self.num_waiting_for_streaming_input -= 1

        session.status = RequestStatus.RUNNING
        if session not in self.running:
            self.running.append(session)
        self.chunk_transfer_adapter.segment_finished_requests.discard(session.request_id)

    def update_from_output(self, scheduler_output, model_runner_output):
        # A segment finish must reach the output processor, but Stage 1 must not
        # be re-admitted through the generation scheduler's ``scheduled_new``
        # path afterward. That path recreates the worker batch row, losing the
        # codec's recurrent cache even when ``num_computed_tokens`` is retained.
        # Move resumable sessions with decoded frames back to ``running`` after the base method
        # has emitted the finish and removed them. Their next codec frames are
        # then scheduled as cached tokens against the same state pages.
        self._easymagpie_stopped_sessions = []
        self._easymagpie_segment_requests = set()
        try:
            outputs = super().update_from_output(scheduler_output, model_runner_output)
            for request_id in self._easymagpie_segment_requests:
                _set_segment_finished(outputs, request_id, True)
            for session in self._easymagpie_stopped_sessions:
                self._resume_codec_after_segment(session)
        finally:
            self._easymagpie_stopped_sessions = None
            self._easymagpie_segment_requests = None
        return outputs

    def schedule(self, *args, **kwargs):
        with self.chunk_transfer_adapter._easymagpie_chunk_lock:
            try:
                return super().schedule(*args, **kwargs)
            finally:
                if self._deferred_running:
                    # Ongoing streams resume next step, ahead of the newly admitted ones.
                    self.running[:0] = [r for r in self._deferred_running if r not in self.running]
                    self._deferred_running = []
