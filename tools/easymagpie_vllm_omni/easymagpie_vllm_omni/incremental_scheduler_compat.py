# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned Omni 0.34 session-extension compatibility for EasyMagpie only.

Preserves the installed Omni method except its unrelated MiniCPM window branch,
whose unconditional import requires a KV-cache API absent from vLLM 0.35.
Does not patch installed packages or other model schedulers.
"""
from __future__ import annotations

from dataclasses import replace

from vllm.v1.request import Request, RequestStatus, StreamingUpdate
from vllm_omni.core.sched.omni_ar_scheduler import (
    EngineCoreEventType,
    OmniARScheduler,
    _streaming_update_replaces_prompt,
    perf_chunk_from_buffer,
    set_request_perf_chunk,
)


def update_easymagpie_session(self, session: Request, update: StreamingUpdate) -> None:
    """Apply the next streaming update to a persistent session.

    Stage 0 uses upstream prompt extension. A MiniCPM Talker preserves its
    accumulated prompt while it fits, then rebuilds a bounded window and
    re-enters admission. Other downstream stages retain their existing
    replacement or connector-polling behavior.

    Discards the last sampled output token from the prior input chunk at
    stage 0.
    """
    req_id = session.request_id
    set_request_perf_chunk(session, perf_chunk_from_buffer(getattr(update, "model_intermediate_buffer", None)))
    self._new_prompt_len_snapshot[req_id] = len(update.prompt_token_ids)
    outstanding_async_tokens = getattr(session, "num_output_placeholders", 0)
    # Use the same confirmed span that upstream preserves when extending
    # a session. The segment output list is cleared on a resumable stop,
    # and, for an already queued append, can still include its terminator.
    confirmed_end = session.num_computed_tokens - outstanding_async_tokens
    segment_output_ids = list(session._all_token_ids[session.num_prompt_tokens : confirmed_end])
    completed_terminator = (
        session._all_token_ids[confirmed_end]
        if session.num_prompt_tokens <= confirmed_end < len(session._all_token_ids)
        else None
    )
    # Seed the stale share in SCHEDULED-token units (see the segment-stop
    # site in update_from_output): num_in_flight_tokens matches what each
    # pre-replacement frame will drain, so the counter reaches exactly
    # zero and the new segment's frames are never swallowed. This also
    # covers an in-flight prefill chunk, which carries no placeholders
    # but must still have its late output dropped. Assign, never
    # accumulate: update_from_output fences the same in-flight tokens when
    # a resumable stop applies a queued update through this helper.
    in_flight_tokens = int(getattr(session, "num_in_flight_tokens", 0) or 0)
    if in_flight_tokens > 0:
        session.drop_stale_output = True
        session.num_stale_output_tokens = in_flight_tokens
    if outstanding_async_tokens > 0:
        # Async scheduling may already have sampled the previous
        # segment's next token. Drop that late token instead of
        # appending it to the new streaming segment.
        session.async_tokens_to_discard = 1
        session.num_computed_tokens -= session.num_output_placeholders
        session.num_output_placeholders = 0
    # Clear stale drafts unconditionally, not only under
    # async scheduling. With async off -- which the K-step vehicle
    # requires -- a draft proposed before the segment boundary survived
    # into the next segment's prefill; the runner discards prefill rows
    # that are not the final chunk, so that row produced no token
    # forever and the request either tripped a negative num_new_tokens
    # or livelocked until it timed out.
    session.spec_token_ids = []
    stage_id = self.vllm_config.model_config.stage_id

    update_infos = (
        getattr(update, "model_intermediate_buffer", None),
        getattr(update, "additional_information", None),
    )
    if self.chunk_transfer_adapter and self.chunk_transfer_adapter.receives_chunks:
        self.chunk_transfer_adapter.requests_num_chunks_sent.pop(session.external_req_id, None)
        if stage_id != 0:
            session._omni_segment_generation = int(getattr(session, "_omni_segment_generation", 0) or 0) + 1
            # Downstream async-chunk stages receive real payloads from the
            # connector. This update only resumes polling for the next segment.
            self.chunk_transfer_adapter.segment_finished_requests.discard(session.request_id)
            # Do not replace prompt/additional_information here; the next
            # upstream chunk will populate them in chunk transfer adapter.
            session.arrival_time = update.arrival_time
            session.sampling_params = update.sampling_params
            if session.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                self.num_waiting_for_streaming_input -= 1
            session.status = RequestStatus.WAITING
            self.deferred_waiting.discard(session)
            if session in self.kv_holding_waiting:
                self.kv_holding_waiting.remove_requests((session,))
                self._enqueue_waiting_request(session)

            if self.log_stats:
                session.record_event(EngineCoreEventType.QUEUED)
            return
    # EasyMagpie does not use MiniCPM duplex/window replacement.
    streaming_prompt_payload = next(
        (
            info
            for info in update_infos
            if isinstance(info, dict)
            and isinstance(info.get("meta"), dict)
            and "next_stage_prompt_len" in info["meta"]
        ),
        None,
    )
    chunk_transfer_adapter = self.chunk_transfer_adapter
    update_streaming_prompt = getattr(
        chunk_transfer_adapter,
        "update_streaming_prompt_for_condition",
        None,
    )
    native_prompt = bool(getattr(self, "_native_data_plane", False))
    if stage_id != 0 and streaming_prompt_payload is not None and (callable(update_streaming_prompt) or native_prompt):
        mm_feature_base = session.num_computed_tokens
        try:
            if callable(update_streaming_prompt):
                replaced = update_streaming_prompt(streaming_prompt_payload, session, update_prompt=True)
            else:
                replaced = self._update_native_streaming_prompt(session, streaming_prompt_payload)
        except ValueError as exc:
            # This streaming update has already been dequeued. Report the
            # permanent contract failure so the next scheduling pass
            # finishes only this request instead of crashing EngineCore.
            if chunk_transfer_adapter is not None:
                chunk_transfer_adapter.record_receive_failure(req_id, str(exc))
            else:
                self._streaming_context_overflow[req_id] = (session.client_index, str(exc))
                if not session.is_finished():
                    self.finish_requests((req_id,), RequestStatus.FINISHED_ERROR)
            return
        if replaced is not None:
            if replaced:
                # The window recipe needs the old prompt and confirmed
                # codec ids, so it runs before their KV/encoder state is
                # released. The rebuilt prompt is then admitted from zero.
                self._release_replaced_streaming_prompt_cache(session)
                self._reset_streaming_session_replacement_state(session)
            else:
                session._omni_segment_generation = int(getattr(session, "_omni_segment_generation", 0) or 0) + 1
                if update.mm_features:
                    # Match upstream streaming-session extension semantics.
                    # The helper has already appended this condition, so use
                    # the pre-append confirmed length as the MM offset base.
                    for mm_feature in update.mm_features:
                        mm_feature.mm_position = replace(
                            mm_feature.mm_position,
                            offset=mm_feature.mm_position.offset + mm_feature_base,
                        )
                    session.mm_features.extend(update.mm_features)
            self._finish_streaming_session_update(session, update)
            return
    if _streaming_update_replaces_prompt(update_infos):
        self._release_replaced_streaming_prompt_cache(session)
        self._replace_streaming_session(session, update)
        return
    if self._streaming_update_overflows(session, update):
        return
    session._omni_segment_generation = int(getattr(session, "_omni_segment_generation", 0) or 0) + 1
    # The pin truncates at ``num_tokens - 1`` and asserts that
    # ``num_computed_tokens`` does not pass that index. Omni still keeps
    # every computed token: when the computed span already includes the
    # final token, append a sentinel so the truncation drops the copy
    # and the ``hash_block_size`` slice stays in range.
    if session.num_computed_tokens >= session.num_tokens and session._all_token_ids:
        session._all_token_ids.append(session._all_token_ids[-1])
    if session.num_tokens > 0 and session.num_computed_tokens > session.num_tokens - 1:
        session.num_computed_tokens = session.num_tokens - 1
    super(OmniARScheduler, self)._update_request_as_session(session, update)
    if hasattr(update, "model_intermediate_buffer"):
        session.model_intermediate_buffer = update.model_intermediate_buffer
