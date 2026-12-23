# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Synchronous V2 CFG/conditional scheduling with paired cache ownership."""
from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from easymagpie_vllm_omni.cfg import AcousticSamplingSettings
from easymagpie_vllm_omni.cfg_graph import supports_cfg_graphs
from easymagpie_vllm_omni.cfg_pairing import (
    CFG_PAIR_METADATA_KEY,
    CFGPair,
    CFGPairingError,
    CFGPairingTransferFilter,
    filter_cfg_outputs,
    is_cfg_hidden_id,
)
from easymagpie_vllm_omni.config import EasyMagpieOmniArch
from easymagpie_vllm_omni.stream_policy import end_stream_at_terminal_stop, is_late_stream_input
from vllm.v1.core.sched.request_queue import create_request_queue
from vllm.v1.request import RequestStatus
from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.engine.serialization import deserialize_additional_information, serialize_additional_information
from vllm_omni.request import OmniRequest

if TYPE_CHECKING:
    from collections.abc import Iterable

    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.sched.request_queue import RequestQueue
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request, StreamingUpdate

logger = logging.getLogger(__name__)


class _CFGHistoryScheduler(OmniARScheduler):
    """Allocate real engine histories for two branches and expose one logical output.

    Shared cache ownership, feedback, and cleanup for CFG synthesis. The concrete
    scheduler supplies unit admission, unit preemption and streaming admission.
    """

    def __init__(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Initialize _CFGHistoryScheduler state.

        Args:
            *args: Positional arguments forwarded to the base scheduler implementation.
            **kwargs: Keyword arguments forwarded to the base scheduler implementation.
        """
        super().__init__(*args, **kwargs)
        self._validate_config(self.vllm_config)
        self.cfg_pairs: dict[str, CFGPair] = {}
        self._cfg_step_pending = False
        self._cfg_stock_scheduling = False
        if self.chunk_transfer_adapter is not None:
            self.chunk_transfer_adapter = CFGPairingTransferFilter(self.chunk_transfer_adapter)

    def _validate_config(self, config: VllmConfig) -> None:
        """Validate that the engine configuration supports paired CFG histories.

        Args:
            config: Engine configuration to validate.

        Raises:
            ValueError: If the configuration cannot safely support paired histories.
        """
        validate_cfg_config(config)

    def add_request(self, request: OmniRequest) -> None:
        """Admit a logical request and allocate its physical CFG histories.

        Args:
            request: Incoming engine request.

        Raises:
            CFGPairingError: If the input or engine state violates the supported contract.
            ValueError: If the input or engine state violates the supported contract.
        """
        info = deserialize_additional_information(request.additional_information)
        settings = AcousticSamplingSettings.from_info(info)
        _validate_cfg_request(request, info, self.max_num_scheduled_tokens)
        if request.request_id in self.requests:
            raise ValueError("Duplicate logical request ID")
        if settings.use_cfg:
            arch = EasyMagpieOmniArch.from_hf_config(self.vllm_config.model_config.hf_config)
            if arch.cfg_capability is None:
                raise ValueError(
                    "CFG requires cfg_capability and cfg_context_embedding; reconvert the NeMo checkpoint"
                )
            if not request.resumable and (info.get("text_token") or not (info.get("text") or info.get("text_tokens"))):
                raise ValueError("Initial CFG synthesis requires complete target text")
        if not settings.use_cfg:
            super().add_request(request)
            return
        pair = CFGPair.create(request.request_id)
        # Construct fresh Requests: shallow-copying a Request aliases token lists,
        # status/events, and other mutable state even if its request_id is changed.
        shadow = OmniRequest(
            request_id=pair.unconditional_id,
            external_req_id=pair.unconditional_id,
            client_index=request.client_index,
            prompt_token_ids=list(request.prompt_token_ids),
            sampling_params=copy.deepcopy(request.sampling_params),
            pooling_params=None,
            arrival_time=request.arrival_time,
            priority=request.priority,
            cache_salt=pair.unconditional_id,
            resumable=request.resumable,
            additional_information=serialize_additional_information({**info, **pair.metadata(pair.unconditional_id)}),
        )
        if hasattr(request, "_cfg_history_bound"):
            shadow._cfg_history_bound = request._cfg_history_bound
        self._validate_pair_fits_pool([request, shadow])
        original_info = request.additional_information
        request.additional_information = serialize_additional_information(
            {**info, **pair.metadata(pair.conditional_id)}
        )
        self.cfg_pairs[pair.conditional_id] = pair
        try:
            super().add_request(request)
            super().add_request(shadow)
        except Exception:
            self.finish_requests(pair.physical_ids, RequestStatus.FINISHED_ABORTED)
            request.additional_information = original_info
            raise

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        """Schedule whole logical units while keeping paired histories aligned.

        Args:
            throttle_prefills: Forwarded to the base scheduler to defer prefills.

        Returns:
            Scheduled requests, token counts, and cache-block assignments.

        Raises:
            CFGPairingError: If the input or engine state violates the supported contract.
        """
        if self._cfg_step_pending:
            raise CFGPairingError("CFG pairing requires synchronous output before the next step")
        try:
            waiting = self.waiting
            # Cache pressure on the running units is resolved before the stock scheduler runs, one whole unit at a
            # time, so it never preempts half a pair. Stock admits nothing in a step that preempted.
            preempted = self._preempt_units_for_growth()
            try:
                self.waiting = create_request_queue(self.policy) if preempted else self._admit_waiting_units()
                self._cfg_stock_scheduling = True
                return super().schedule(throttle_prefills)
            finally:
                self._cfg_stock_scheduling = False
                self._restore_admission_queue(waiting)
        except Exception:
            # The stock scheduler may have admitted only the first branch or
            # preempted one before our validation hook. Neither may reach forward.
            self.finish_requests(None, RequestStatus.FINISHED_ABORTED)
            raise

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        """Validate pair alignment before advancing computed-token counters.

        Args:
            scheduler_output: Scheduled physical requests and token counts for this step.

        Raises:
            CFGPairingError: If the input or engine state violates the supported contract.
        """
        for pair in self.cfg_pairs.values():
            pair.validate_step(
                scheduler_output.num_scheduled_tokens,
                {rid: self.requests[rid].num_computed_tokens for rid in pair.physical_ids},
            )
        # Validate before the stock hook advances computed-token counters and
        # before metadata/block tables can be sent to a worker.
        super()._update_after_schedule(scheduler_output)
        self._cfg_step_pending = bool(scheduler_output.total_num_scheduled_tokens)

    def _preempt_request(
        self,
        request: Request,
        timestamp: float,
        drop_stale_output: bool = False,
    ) -> None:
        """Preempt a physical history for the whole-unit pre-pass; reject a preemption by the stock scheduler.

        Args:
            request: Running physical history to preempt.
            timestamp: Preemption time.
            drop_stale_output: Whether output of the history's in-flight steps is dropped instead of delivered.

        Raises:
            CFGPairingError: If the stock scheduler preempts, before any state changes.
        """
        if self._cfg_stock_scheduling:
            # The pre-pass resolves cache pressure before the stock scheduler runs, so a stock preemption means the
            # pre-pass mispredicted stock's growth: it could split a pair.
            raise CFGPairingError("CFG scheduling preempted outside the whole-unit pre-pass")
        super()._preempt_request(request, timestamp, drop_stale_output=drop_stale_output)

    def _preempt_units_for_growth(self) -> list[str]:
        """Preempt whole running units until this step's growth fits; the base scheduler never preempts.

        Returns:
            Physical request identities preempted, none by default.
        """
        return []

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        """Apply model outputs and preserve public-only completion accounting.

        Args:
            scheduler_output: Scheduled physical requests and token counts for this step.
            model_runner_output: Sampled tokens and model outputs for the scheduled step.

        Returns:
            Public engine outputs grouped by client index.

        Raises:
            CFGPairingError: If the input or engine state violates the supported contract.
        """
        try:
            for pair in list(self.cfg_pairs.values()):
                if not all(rid in self.requests for rid in pair.physical_ids) or not any(
                    rid in scheduler_output.num_scheduled_tokens for rid in pair.physical_ids
                ):
                    continue
                # The public branch owns the engine continue/stop decision.
                # The model separately shares guided acoustic feedback.
                by_id = model_runner_output.req_id_to_index
                sampled = model_runner_output.sampled_token_ids
                if sampled:
                    copied = list(sampled)
                    copied[by_id[pair.unconditional_id]] = list(sampled[by_id[pair.conditional_id]])
                    model_runner_output = copy.copy(model_runner_output)
                    model_runner_output.sampled_token_ids = copied
            outputs = super().update_from_output(scheduler_output, model_runner_output)
            filter_cfg_outputs(outputs)
            for pair in list(self.cfg_pairs.values()):
                alive = [rid in self.requests for rid in pair.physical_ids]
                if any(alive) and not all(alive):
                    self.finish_requests(pair.physical_ids, RequestStatus.FINISHED_ABORTED)
                    raise CFGPairingError("CFG branch finished without its partner")
                if not any(alive):
                    self.cfg_pairs.pop(pair.conditional_id, None)
            return outputs
        except Exception:
            self.finish_requests(None, RequestStatus.FINISHED_ABORTED)
            raise
        finally:
            self._cfg_step_pending = False

    def finish_requests(
        self,
        request_ids: str | Iterable[str] | None,
        finished_status: RequestStatus,
    ) -> list[Request]:
        """Finish selected requests and release their paired histories.

        Args:
            request_ids: Request identities to finish, or None for all requests.
            finished_status: Terminal status applied to the selected requests.

        Returns:
            Public requests that were finished by this call.
        """
        if request_ids is None:
            ids = list(self.requests)
        elif isinstance(request_ids, str):
            ids = [request_ids]
        else:
            ids = list(request_ids)
        for pair in self.cfg_pairs.values():
            if set(ids).intersection(pair.physical_ids):
                ids = list(dict.fromkeys([*ids, *pair.physical_ids]))
        result = super().finish_requests(ids, finished_status)
        for pair in list(self.cfg_pairs.values()):
            if not any(rid in self.requests for rid in pair.physical_ids):
                self.cfg_pairs.pop(pair.conditional_id, None)
        # Worker-facing finished_req_ids still includes BOTH physical identities.
        # Hide the internal identity only from frontend abort notifications.
        return [request for request in result if not is_cfg_hidden_id(request.request_id)]

    def _restore_admission_queue(self, waiting: RequestQueue) -> None:
        """Return histories the base schedule left unscheduled to the head of the admission queue.

        Args:
            waiting: Admission queue that the admitted units replaced for the base schedule.
        """
        if self.waiting is not waiting:
            # The base loop requeues a skipped history that holds cache blocks on its second queue.
            held = list(self.kv_holding_waiting)
            self.kv_holding_waiting.remove_requests(held)
            for request in reversed([*held, *self.waiting]):
                waiting.prepend_request(request)
            self.waiting = waiting
        # The base schedule counted parked streams among the admitted units only.
        self._resync_streaming_input_counter()


class EasyMagpieCFGScheduler(_CFGHistoryScheduler):
    """FCFS mixed CFG/conditional requests scheduled by stock rules, one logical unit at a time.

    A logical unit needs two sequence slots for CFG and one otherwise. Units are admitted by current need, grow per
    step and, under cache pressure, the newest unit is preempted whole and recomputed later, as stock vLLM does for a
    single request.
    """

    def __init__(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Initialize EasyMagpieCFGScheduler state.

        Args:
            *args: Positional arguments forwarded to the base scheduler implementation.
            **kwargs: Keyword arguments forwarded to the base scheduler implementation.

        Raises:
            ValueError: If the input or engine state violates the supported contract.
        """
        super().__init__(*args, **kwargs)
        if self.policy.value != "fcfs" or self.cache_config.mamba_cache_mode != "none":
            raise ValueError("Mixed CFG scheduling requires FCFS and mamba_cache_mode=none")
        if self.max_num_scheduled_tokens < self.max_num_running_reqs:
            raise ValueError("Mixed CFG token budget must cover every physical decode sequence")
        self._cfg_streams: dict[str, _CFGTextStream] = {}
        self._running_growth = 0

    def add_request(self, request: OmniRequest) -> None:
        """Admit a fresh request or resume a live logical text stream.

        Args:
            request: Incoming engine request.

        Raises:
            ValueError: If the input or engine state violates the supported contract.
        """
        existing = self.requests.get(request.request_id)
        if existing is not None and request.request_id in self._cfg_streams:
            self._add_stream_update(request)
            return
        if is_late_stream_input(request, live=existing is not None):
            # A client disconnect can race the input iterator. A late update or final sentinel for a
            # removed stream carries nothing to synthesize; raising here kills the engine core.
            logger.info(
                "Dropping late input for removed stream %s (resumable=%s, keys=%s)",
                request.request_id,
                request.resumable,
                sorted(deserialize_additional_information(request.additional_information)),
            )
            return
        if not request.resumable:
            # AsyncOmni closes the input iterator with an empty sentinel, even
            # after an input error has aborted and freed the stream. It carries
            # no synthesis input and must not enter fresh-request validation.
            # The engine injects routing IDs even into this empty prompt;
            # routing metadata must not make a late sentinel look like a new
            # synthesis request and crash the engine after timeout cleanup.
            if _is_empty_final_sentinel(request):
                return
            super().add_request(request)
            return
        info = deserialize_additional_information(request.additional_information)
        bound = info.get("max_stream_tokens")
        if type(bound) is not int or not 0 < bound <= self.max_model_len - request.num_prompt_tokens:
            raise ValueError("Streaming requires max_stream_tokens within the model history capacity")
        if request.max_tokens > bound:
            raise ValueError("Streaming segment exceeds max_stream_tokens")
        tokens = info.get("text_token")
        if not tokens or info.get("text_token_start") != 0 or info.get("text") or info.get("text_tokens"):
            raise ValueError("Initial streaming text requires text_token at text_token_start=0")
        warmup = info.get("text_prefill_num", 0)
        if type(warmup) is not int or warmup < 0 or warmup > len(tokens):
            raise ValueError("Streaming text must cover the initial text warmup")
        if request.max_tokens != len(tokens) - warmup + int(warmup > 0):
            raise ValueError("Streaming text must match its segment generation limit")
        if request.request_id in self.requests:
            raise ValueError("Duplicate logical request ID")
        if "text_stream_context_len" in info:
            raise ValueError("Streaming prompt boundary is reserved for the model")
        request._cfg_history_bound = request.num_prompt_tokens + bound
        super().add_request(request)
        self._cfg_streams[request.request_id] = _CFGTextStream(dict(info), list(tokens), bound, request.max_tokens)

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        """Apply model outputs and preserve public-only completion accounting.

        Args:
            scheduler_output: Scheduled physical requests and token counts for this step.
            model_runner_output: Sampled tokens and model outputs for the scheduled step.

        Returns:
            Public engine outputs grouped by client index.
        """
        streams = set(self._cfg_streams)
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        for client_outputs in outputs.values():
            for output in client_outputs.outputs:
                if output.request_id in streams and output.request_id not in self.requests:
                    output.is_segment_finished = False
        self._prune_streams()
        return outputs

    def finish_requests(
        self,
        request_ids: str | Iterable[str] | None,
        finished_status: RequestStatus,
    ) -> list[Request]:
        """Finish selected requests and release their paired histories.

        Args:
            request_ids: Request identities to finish, or None for all requests.
            finished_status: Terminal status applied to the selected requests.

        Returns:
            Public requests that were finished by this call.
        """
        result = super().finish_requests(request_ids, finished_status)
        self._prune_streams()
        return result

    def _add_stream_update(self, request: OmniRequest) -> None:
        """Validate and apply the next text segment to every physical branch.

        Args:
            request: Incoming engine request.

        Raises:
            ValueError: If the input or engine state violates the supported contract.
        """
        stream = self._cfg_streams[request.request_id]
        session = self.requests[request.request_id]
        pair = self.cfg_pairs.get(request.request_id)
        ids = pair.physical_ids if pair else (request.request_id,)
        incoming = deserialize_additional_information(request.additional_information)
        if stream.closed:
            raise ValueError("Cannot update a closed text stream")
        if CFG_PAIR_METADATA_KEY in incoming:
            raise ValueError("CFG branch identity is reserved for the scheduler")
        allowed = {"text_token", "text_token_start"}
        for key, value in incoming.items():
            if key not in allowed and (key not in stream.info or value != stream.info[key]):
                raise ValueError(f"Streaming cannot change request setting {key}")
        if request.mm_features or request.prompt_embeds is not None or request.lora_request is not None:
            raise ValueError("Streaming accepts registered-speaker text updates only")
        if not request.resumable:
            # The engine sends a final sentinel after exhausting its input iterator.
            if session.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                adapter = self._adapter_owing_terminal(session)
                if adapter is not None:
                    # The next stage flushes on a terminal chunk; finishing the public history ends its pair.
                    self._finish_parked_streaming_session(session, adapter)
                else:
                    self.finish_requests(ids, RequestStatus.FINISHED_ABORTED)
            else:
                for rid in ids:
                    self.requests[rid].streaming_queue.append(None)
                stream.closed = True
            return
        if request.prompt_token_ids != [0]:
            raise ValueError("Streaming continuation requires one placeholder token")
        tokens = list(incoming.get("text_token") or [])
        start = incoming.get("text_token_start")
        if tokens:
            if type(start) is not int or start < 0 or start > len(stream.text_tokens):
                raise ValueError("Invalid streaming text_token_start")
            if start < len(stream.text_tokens):
                if stream.text_tokens[start : start + len(tokens)] == tokens:
                    return  # Identical redelivery must not advance either history.
                raise ValueError("Conflicting or partially overlapping streaming text chunk")
        elif stream.tail_submitted:
            raise ValueError("Streaming acoustic tail has already been submitted")
        if tokens and request.max_tokens != len(tokens):
            raise ValueError("Streaming text must match its segment generation limit")
        if stream.submitted_tokens + request.max_tokens > stream.max_tokens:
            raise ValueError("Streaming segments exceed max_stream_tokens")
        if tokens and stream.tail_submitted:
            raise ValueError("Cannot append text after the acoustic tail")
        info = {**stream.info, **incoming}
        updates = []
        for rid in ids:
            physical = OmniRequest(
                request_id=rid,
                external_req_id=self.requests[rid].external_req_id,
                client_index=request.client_index,
                prompt_token_ids=[0],
                sampling_params=copy.deepcopy(request.sampling_params),
                pooling_params=None,
                resumable=True,
                additional_information=serialize_additional_information(
                    {**info, **(pair.metadata(rid) if pair else {})}
                ),
            )
            updates.append(physical)
        try:
            for physical in updates:
                # Bypass duplicate-ID admission: vLLM queues or resumes this update.
                OmniARScheduler.add_request(self, physical)
        except Exception as error:
            self._abort_stream_update(ids, error)
            raise
        stream.text_tokens.extend(tokens)
        stream.submitted_tokens += request.max_tokens
        stream.tail_submitted = not tokens

    def _abort_stream_update(
        self,
        ids: Iterable[str],
        error: Exception,
    ) -> None:
        """Retire both histories after an input update partially fails to apply.

        Args:
            ids: Physical request IDs of the stream histories to abort.
            error: Error raised while applying the update.
        """
        self.finish_requests(ids, RequestStatus.FINISHED_ABORTED)

    def _update_request_as_session(
        self,
        session: Request,
        update: StreamingUpdate,
    ) -> None:
        """Resume a session with the metadata of its new segment.

        Args:
            session: Existing resumable engine request.
            update: Streaming update applied to the session.
        """
        super()._update_request_as_session(session, update)
        session.additional_information = update.additional_information

    def _enqueue_waiting_request(self, request: OmniRequest) -> None:
        """Place the request in the admission queue used for whole logical units.

        A parked stream keeps its cache reservation and its sequence slot.

        Args:
            request: Incoming engine request.
        """
        # The base scheduler queues cache-holding histories separately and schedules them first,
        # which would bypass whole-unit admission. A stream preempted while the step ending its segment was in
        # flight is already queued by the preemption; queue it once.
        if request not in self.waiting:
            self.waiting.add_request(request)

    def _handle_stopped_request(self, request: Request) -> bool:
        """Pause a stream at a text-segment limit; end it at acoustic EOS, the final sentinel or the tail's limit.

        Every CFG stream is one utterance: retained dialogue replies are outside its
        contract. Both branches of a pair receive the public branch's sampled token,
        so they take the same decision.

        Args:
            request: Physical request that stopped on its last sampled token.

        Returns:
            Whether the request has fully completed rather than paused for input.
        """
        end_stream_at_terminal_stop(request, eos_ends_stream=True)
        return super()._handle_stopped_request(request)

    def _prune_streams(self) -> None:
        """Remove text-stream metadata whose engine requests have been freed."""
        for rid in list(self._cfg_streams):
            if rid not in self.requests:
                self._cfg_streams.pop(rid)

    def _history_bound(self, request: OmniRequest) -> int:
        """Return the number of positions a physical history can reach: its prompt plus its generation bound.

        Args:
            request: Physical branch of a CFG pair.

        Returns:
            ``prompt + max_tokens`` capped at ``max_model_len``, or ``prompt + max_stream_tokens`` for a stream.
        """
        return getattr(
            request, "_cfg_history_bound", min(request.num_prompt_tokens + request.max_tokens, self.max_model_len)
        )

    def _validate_pair_fits_pool(self, branches: list[Request]) -> None:
        """Reject a CFG pair whose two bounded histories can never fit in the cache pool together.

        Admission is by need and a pair is preempted and recomputed whole, so a pair larger than the pool could
        never finish. A plain request follows the stock rules and is not checked here.

        Args:
            branches: Both physical branches of the pair.

        Raises:
            ValueError: If the two bounded histories and the watermark exceed the cache pool.
        """
        manager = self.kv_cache_manager
        needed = sum(
            manager.coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=self._history_bound(request),
                new_computed_blocks=manager.empty_kv_cache_blocks.blocks,
                num_encoder_tokens=0,
                total_computed_tokens=0,
                num_local_computed_tokens=0,
                num_tokens_main_model=self._history_bound(request),
            )
            for request in branches
        )
        # get_num_blocks_to_allocate may create empty per-request bookkeeping.
        for request in branches:
            manager.free(request)
        if needed + manager.watermark_blocks > manager.block_pool.num_gpu_blocks - 1:
            raise ValueError("CFG pair's two bounded histories exceed the total cache capacity")

    def _running_token_cost(self) -> int:
        """Estimate the token budget the running histories consume in the next step.

        Returns:
            Number of uncomputed tokens summed over running requests.
        """
        return sum(r.num_tokens - r.num_computed_tokens for r in self.running)

    def _can_schedule_history(self, request: Request) -> bool:
        """Allow subclasses to gate a waiting history before admission.

        Args:
            request: Waiting physical history considered for admission.

        Returns:
            Whether the history may be scheduled; always True here.
        """
        return True

    def _admit_waiting_units(self) -> RequestQueue:
        """Admit complete logical units in FCFS order, each allocated what it needs now.

        This is the stock admission rule at unit granularity: a fresh unit needs its prompt, a preempted one its prompt
        plus everything generated so far, a resumed stream its next rows. Both branches or neither are admitted, and
        the watermark applies once something runs, as in stock.

        Returns:
            Units whose physical histories are allocated for this step.
        """
        admitted = create_request_queue(self.policy)
        # A parked session keeps its model-runner slot, as in the base admission check.
        parked = sum(request.status == RequestStatus.WAITING_FOR_STREAMING_REQ for request in self.waiting)
        slots = self.max_num_active_reqs - len(self.running) - parked
        tokens = self.max_num_scheduled_tokens - self._running_token_cost()
        # Stock grows the running requests first and admits from what is left. Admission allocates up front here, so
        # it must leave the blocks the running units are about to take (the pre-pass guaranteed they exist).
        growth = self._running_growth
        seen = set()
        # A parked stream that continues holds blocks while it waits. Serve such owners before fresh admissions, so
        # a new request waiting for blocks cannot starve the stream whose completion releases them.
        for request in sorted(self.waiting, key=lambda r: r.num_computed_tokens == 0):
            if request.request_id in seen:
                continue
            unit = self._unit_of(request)
            seen.update(r.request_id for r in unit)
            if any(not self._can_schedule_history(r) for r in unit):
                continue
            if any(r.status == RequestStatus.WAITING_FOR_STREAMING_REQ for r in unit):
                continue
            cost = sum(r.num_tokens - r.num_computed_tokens for r in unit)
            if len(unit) > slots or cost > tokens:
                break
            fresh: list[Request] = []
            try:
                for physical in unit:
                    blocks = self.kv_cache_manager.allocate_slots(
                        physical,
                        physical.num_tokens - physical.num_computed_tokens,
                        has_scheduled_reqs=bool(self.running) or len(admitted) > 0 or bool(fresh),
                        reserved_blocks=growth,
                    )
                    if blocks is None:
                        break
                    fresh.append(physical)
            except Exception:
                self._release_unallocated(unit)
                raise
            if len(fresh) != len(unit):
                self._release_unallocated(unit)
                break
            self.waiting.remove_requests(unit)
            for physical in unit:
                admitted.add_request(physical)
            slots -= len(unit)
            tokens -= cost
        return admitted

    def _release_unallocated(self, unit: list[Request]) -> None:
        """Free the blocks of branches that own no computed state, after a unit failed to be admitted.

        A parked stream keeps the blocks of its computed rows, which the failed attempt must not touch.

        Args:
            unit: Physical branches of the logical unit.
        """
        for physical in unit:
            if physical.num_computed_tokens == 0:
                self.kv_cache_manager.free(physical)

    def _preempt_units_for_growth(self) -> list[str]:
        """Preempt whole running units, newest first, until the step's cache growth fits.

        This is the running loop of stock vLLM at unit granularity, run before the stock scheduler: units grow oldest
        first and, when blocks are missing, the newest unit is preempted whole, so no pair is ever split. A preempted
        unit restarts at zero computed tokens at the head of the waiting queue and is recomputed as one unit.

        Returns:
            Physical request identities preempted in this step.

        Raises:
            CFGPairingError: If the recompute of a victim could never fit one step's token budget.
        """
        units: list[list[Request]] = []
        seen: set[str] = set()
        for request in self.running:
            if request.request_id not in seen:
                unit = self._unit_of(request)
                seen.update(r.request_id for r in unit)
                units.append(unit)
        preempted: list[str] = []
        timestamp = time.monotonic()
        consumed = 0
        index = 0
        # Mirrors vllm/v1/core/sched/scheduler.py:659-858 (0.32).
        while index < len(units):
            needed = sum(self._growth_blocks(r) for r in units[index])
            if consumed + needed <= self.kv_cache_manager.block_pool.get_num_free_blocks():
                consumed += needed
                index += 1
                continue
            # Stock stops preempting while connector frees are pending or the victim's blocks cannot be freed now.
            if self.connector is not None and self.connector.has_pending_block_frees():
                break
            victim = units[-1]
            if not all(self._request_blocks_can_be_freed(r) for r in victim):
                break
            units.pop()
            if sum(r.num_tokens for r in victim) > self.max_num_scheduled_tokens:
                raise CFGPairingError("Recompute of a preempted unit would exceed the step token budget")
            for physical in reversed(victim):
                self.running.remove(physical)
                self._preempt_request(physical, timestamp, drop_stale_output=self.requires_kv_delivery)
                preempted.append(physical.request_id)
        self._running_growth = consumed
        return preempted

    def _growth_blocks(self, request: Request) -> int:
        """Count the blocks a running request needs for this step, as stock scheduling and allocation compute it.

        Like stock, first release the blocks the request no longer needs, on the processed-token basis.

        Args:
            request: Running physical request.

        Returns:
            Blocks to allocate; none when stock would not schedule the request this step.
        """
        computed = request.num_computed_tokens
        # Async: no step past a known generation limit (vllm/v1/core/sched/scheduler.py:664-678).
        if (
            request.num_output_placeholders > 0
            and computed + 2 - request.num_output_placeholders >= request.num_prompt_tokens + request.max_tokens
        ):
            return 0
        # scheduler.py:703-721. The token-budget and long-prefill caps can only lower stock's need.
        new_tokens = min(
            request.num_tokens_with_spec + request.num_output_placeholders - computed,
            self.max_model_len - computed - self.num_sampled_tokens_per_step,
        )
        if new_tokens <= 0:
            return 0
        # allocate_slots without prefix hits or external tokens (vllm/v1/core/kv_cache_manager.py:493-571).
        manager = self.kv_cache_manager
        total_computed = min(computed, self.max_model_len)
        manager.coordinator.remove_skipped_blocks(
            request.request_id,
            max(0, total_computed - request.num_in_flight_tokens),
            num_prompt_tokens=request.num_prompt_tokens,
        )
        return manager.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=min(total_computed + new_tokens + self.num_lookahead_tokens, self.max_model_len),
            new_computed_blocks=manager.empty_kv_cache_blocks.blocks,
            num_encoder_tokens=0,
            total_computed_tokens=total_computed,
            num_local_computed_tokens=computed,
            num_tokens_main_model=total_computed + new_tokens,
            prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1),
        )

    def _unit_of(self, request: Request) -> list[Request]:
        """Return the physical branches of the logical unit a request belongs to.

        Args:
            request: Any physical request.

        Returns:
            Both branches of a CFG pair, conditional first, or the request alone.
        """
        pair = self.cfg_pairs.get(request.request_id)
        if pair is None and is_cfg_hidden_id(request.request_id):
            pair = next(p for p in self.cfg_pairs.values() if p.unconditional_id == request.request_id)
        return [self.requests[rid] for rid in pair.physical_ids] if pair else [request]


def validate_cfg_config(config: VllmConfig) -> None:
    """Fail at startup when CFG synthesis execution assumptions do not hold.

    Args:
        config: Engine configuration to validate or inspect.

    Raises:
        ValueError: If execution, model, or cache settings cannot safely support paired histories.
    """
    scheduler, model, cache = config.scheduler_config, config.model_config, config.cache_config
    parallel = config.parallel_config
    compilation = getattr(config, "compilation_config", None)
    decode_graphs = (
        getattr(model.hf_config, "acoustic_predictor_type", None) == "acoustic_codes_predictor"
        and getattr(model.hf_config, "cfg_capability", None) is not None
        and supports_cfg_graphs(compilation)
    )
    if (
        (not model.enforce_eager and not decode_graphs)
        or scheduler.async_scheduling
        or scheduler.enable_chunked_prefill
        or cache.enable_prefix_caching
        or parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or config.speculative_config is not None
    ):
        raise ValueError(
            "CFG synthesis requires eager (or FULL_DECODE_ONLY without compilation / "
            "FULL_AND_PIECEWISE with VLLM_COMPILE), "
            "synchronous, unchunked execution, no prefix cache or TP/PP"
        )
    if scheduler.max_num_seqs < 2 or scheduler.max_num_batched_tokens < 2:
        raise ValueError("CFG synthesis requires capacity for two physical sequences")
    if getattr(model.hf_config, "acoustic_predictor_type", None) != "acoustic_codes_predictor":
        raise ValueError("CFG synthesis requires the V2 acoustic predictor")
    if config.kv_transfer_config is not None or config.ec_transfer_config is not None:
        raise ValueError("CFG synthesis does not support distributed cache transfer")


def _validate_cfg_request(request: Request, info: dict[str, Any], token_budget: int) -> None:
    """Validate registered-speaker text inputs before allocating cache histories.

    Args:
        request: Incoming engine request.
        info: Additional request metadata.
        token_budget: Maximum scheduled tokens per model step.

    Raises:
        ValueError: If request inputs or token budgets are unsupported.
    """
    if "_cfg_pairing_probe" in info:
        raise ValueError("_cfg_pairing_probe is no longer supported; use use_cfg to select guided synthesis")
    settings = AcousticSamplingSettings.from_info(info)
    if CFG_PAIR_METADATA_KEY in info or is_cfg_hidden_id(request.request_id):
        raise ValueError("CFG branch identity is reserved for the scheduler")
    if (
        request.mm_features
        or request.prompt_embeds is not None
        or request.lora_request is not None
        or request.pooling_params is not None
        or request.use_structured_output
        or request.kv_transfer_params
        or not info.get("speaker_id")
    ):
        raise ValueError("CFG synthesis requires known-speaker text input without extra model state")
    if not request.resumable and (info.get("text_token") or not (info.get("text") or info.get("text_tokens"))):
        raise ValueError("CFG scheduling requires complete target text")
    branches = 2 if settings.use_cfg else 1
    if not request.prompt_token_ids or branches * len(request.prompt_token_ids) > token_budget:
        raise ValueError("CFG token budget must fit all branch prompts in one step")


@dataclass
class _CFGTextStream:
    """Track the text history and generation budget of one logical stream.

    Attributes:
        info: Validated metadata shared across the logical stream.
        text_tokens: Accepted cumulative text token IDs.
        max_tokens: Maximum acoustic tokens across every segment.
        submitted_tokens: Acoustic token budget already assigned to segments.
        tail_submitted: Whether the acoustic-tail segment has been submitted.
        closed: Whether the final input sentinel was received.
    """

    info: dict[str, Any]
    text_tokens: list[int]
    max_tokens: int
    submitted_tokens: int
    tail_submitted: bool = False
    closed: bool = False


def _is_empty_final_sentinel(request: OmniRequest) -> bool:
    """Return whether a non-resumable request is the input iterator's empty closing sentinel.

    Args:
        request: Incoming engine request to inspect.

    Returns:
        True if the request has a placeholder prompt and carries only routing metadata.
    """
    info = deserialize_additional_information(request.additional_information)
    return request.prompt_token_ids == [0] and not (info.keys() - {"global_request_id", "omni_final_stage_id"})
