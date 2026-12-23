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
"""Stage-0 worker of the EasyMagpie CFG profiles.

The runner keeps a hidden CFG row aligned with its public row and treats a failed feedback
update as fatal: the worker refuses further work instead of decoding from stale state.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from easymagpie_vllm_omni.cfg_pairing import build_cfg_pairing_layout, is_cfg_hidden_id
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm_omni.utils.device_copy import index_to_device
from vllm_omni.worker.gpu_ar_model_runner import GPUARModelRunner
from vllm_omni.worker.gpu_ar_worker import GPUARWorker

if TYPE_CHECKING:
    import numpy as np
    from vllm.sequence import IntermediateTensors
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import AsyncModelRunnerOutput, ECConnectorOutput, SamplerOutput
    from vllm_omni.outputs import OmniModelRunnerOutput

_FEEDBACK_KEY = "gpu_state"


class EasyMagpieGPUARModelRunner(GPUARModelRunner):
    """Strict, owned EasyMagpie worker feedback and CFG row pairing."""

    def execute_model(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> OmniModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None:
        """Run the base model step unless an earlier feedback failure made the worker unusable.

        Raises:
            RuntimeError: If an earlier feedback update failed.
        """
        self._check_feedback_health()
        return super().execute_model(*args, **kwargs)

    def sample_tokens(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> OmniModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors:
        """Sample tokens with the base runner unless an earlier feedback failure made the worker unusable.

        Raises:
            RuntimeError: If an earlier feedback update failed.
        """
        self._check_feedback_health()
        return super().sample_tokens(*args, **kwargs)

    def _check_feedback_health(self) -> None:
        """Refuse further work after a feedback failure.

        Raises:
            RuntimeError: If an earlier feedback update failed; chained to that failure.
        """
        failure = getattr(self, "_feedback_failure", None)
        if failure is not None:
            raise RuntimeError(
                "EasyMagpie worker is unusable after feedback failure; recreate the engine"
            ) from failure

    def _bookkeeping_sync(
        self,
        scheduler_output: SchedulerOutput,
        sampler_output: SamplerOutput,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[Any, ...]:
        """Copy each public row's sampled token to its hidden CFG row before base bookkeeping.

        Raises:
            RuntimeError: If a hidden row's public partner is missing or their discard masks disagree.
        """
        self._check_feedback_health()
        ids = self.input_batch.req_ids
        indices = {rid: i for i, rid in enumerate(ids)}
        sources, destinations = [], []
        for row, rid in enumerate(ids):
            if not is_cfg_hidden_id(rid):
                continue
            info = getattr(self.requests[rid], "additional_information_cpu", None) or {}
            public = info.get("_cfg_pair", {}).get("logical_id")
            if public not in indices:
                raise RuntimeError(f"CFG partner missing before bookkeeping: {rid}")
            source = indices[public]
            # Discard masks describe sampled request rows, not expanded token rows.
            mask = self.discard_request_mask.np
            if mask[row] != mask[source]:
                raise RuntimeError(f"CFG discard masks disagree: {public}, {rid}")
            if not mask[row]:
                sources.append(source)
                destinations.append(row)
        if destinations:
            tokens = sampler_output.sampled_token_ids
            src = index_to_device(sources, tokens.device)
            dst = index_to_device(destinations, tokens.device)
            tokens.index_copy_(0, dst, tokens.index_select(0, src))
        return super()._bookkeeping_sync(scheduler_output, sampler_output, *args, **kwargs)

    def _process_additional_information_updates(
        self,
        hidden_states: torch.Tensor,
        multimodal_outputs: object,
        num_scheduled_tokens_np: np.ndarray,
        scheduler_output: SchedulerOutput,
        combined_hidden_states: dict[str, torch.Tensor] | None = None,
        combined_multimodal_outputs: dict[str, object] | None = None,
        req_ids_filter: set[str] | None = None,
        req_ids: list[str] | None = None,
        query_start_loc_cpu: object | None = None,
    ) -> None:
        """Postprocess each public request's scheduled span and store its required feedback.

        Feedback does not depend on output routing, so ``req_ids_filter`` is ignored. Any failure
        marks the worker unusable and is annotated with the request, phase, and batch. Without
        strict worker feedback, the base implementation is used.

        Raises:
            RuntimeError: If request state is missing, a span is incomplete, prefix-cache payloads are present,
                or required feedback is missing or invalid.
        """
        if not getattr(self.model, "strict_worker_feedback", False):
            super()._process_additional_information_updates(
                hidden_states,
                multimodal_outputs,
                num_scheduled_tokens_np,
                scheduler_output,
                combined_hidden_states,
                combined_multimodal_outputs,
                req_ids_filter,
                req_ids,
                query_start_loc_cpu,
            )
            return
        self._check_feedback_health()
        ids = list(self.input_batch.req_ids if req_ids is None else req_ids)
        starts = self.query_start_loc.cpu if query_start_loc_cpu is None else query_start_loc_cpu
        starts = starts() if callable(starts) else starts
        request_id, phase = None, "select"
        try:
            for index, request_id in enumerate(ids):
                # Private inputs use the guided model buffers; they never owned a
                # postprocess update. Public feedback is independent of output routing.
                if is_cfg_hidden_id(request_id):
                    continue
                if request_id not in self.requests:
                    raise RuntimeError(f"Feedback request state is missing: {request_id}")
                count = int(num_scheduled_tokens_np[index])
                if count == 0:
                    continue
                phase = f"postprocess span={int(starts[index])}:{int(starts[index]) + count}"
                if combined_hidden_states or combined_multimodal_outputs:
                    raise RuntimeError("EasyMagpie feedback requires scheduled spans, not prefix-cache payloads")
                start = int(starts[index])
                span = hidden_states[start : start + count]
                if span.shape[0] != count:
                    raise RuntimeError("Incomplete scheduled feedback span")
                info = self.model_intermediate_buffer.get(request_id, {})
                update = self.model.postprocess(
                    span,
                    multimodal_outputs=multimodal_outputs,
                    **{k: v for k, v in info.items() if k != "hidden_states"},
                )
                required = ["last_audio_codes"]
                if self.model.has_phoneme:
                    required.append("last_phoneme_token")
                feedback = update.get(_FEEDBACK_KEY) if isinstance(update, dict) else None
                for key in required:
                    value = feedback.get(key) if isinstance(feedback, dict) else None
                    if (
                        not isinstance(value, torch.Tensor)
                        or value.ndim < 1
                        or value.shape[0] != 1
                        or not value.numel()
                    ):
                        raise RuntimeError(f"Missing or invalid required feedback: {key}")
                phase = "store " + ", ".join(required)
                self._update_intermediate_buffer(request_id, update)
        except Exception as error:
            self._feedback_failure = error
            error.add_note(f"EasyMagpie feedback failed for request={request_id!r}, phase={phase}, batch={ids!r}")
            raise

    def _maybe_run_eager_omni_postprocess_before_async_output(
        self,
        *,
        hidden_states: torch.Tensor,
        multimodal_outputs: Any,
        num_scheduled_tokens_np: np.ndarray,
        scheduler_output: SchedulerOutput,
        req_ids_output_copy: list[str],
        query_start_loc_cpu: Any,
    ) -> bool:
        """Commit strict feedback on the main thread, whether or not a request has a downstream consumer.

        Returns:
            Whether feedback was committed for this step.
        """
        if not getattr(self.model, "strict_worker_feedback", False):
            return super()._maybe_run_eager_omni_postprocess_before_async_output(
                hidden_states=hidden_states,
                multimodal_outputs=multimodal_outputs,
                num_scheduled_tokens_np=num_scheduled_tokens_np,
                scheduler_output=scheduler_output,
                req_ids_output_copy=req_ids_output_copy,
                query_start_loc_cpu=query_start_loc_cpu,
            )
        self._process_additional_information_updates(
            hidden_states,
            multimodal_outputs,
            num_scheduled_tokens_np,
            scheduler_output,
            req_ids=req_ids_output_copy,
            query_start_loc_cpu=query_start_loc_cpu,
        )
        return True

    def _build_omni_model_runner_output_from_snapshot(self, **kwargs: Any) -> OmniModelRunnerOutput:
        """Commit strict feedback once for an inline result, then build the base output.

        An async result arrives with the feedback already committed on the main thread.
        """
        if getattr(self.model, "strict_worker_feedback", False) and not kwargs.get(
            "postprocess_already_applied", False
        ):
            self._process_additional_information_updates(
                kwargs["hidden_states"],
                kwargs["multimodal_outputs"],
                kwargs["num_scheduled_tokens_np"],
                kwargs["scheduler_output"],
                req_ids=kwargs["req_ids_output_copy"],
                query_start_loc_cpu=kwargs["query_start_loc_cpu"],
            )
            # This marker belongs to this result invocation, never runner-global.
            kwargs["postprocess_already_applied"] = True
        return super()._build_omni_model_runner_output_from_snapshot(**kwargs)

    def _preprocess(
        self,
        scheduler_output: SchedulerOutput,
        num_input_tokens: int,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        IntermediateTensors | None,
        dict[str, Any],
        ECConnectorOutput | None,
    ]:
        """Stage CFG row ownership for the batch that the model is about to run.

        Args:
            scheduler_output: Scheduled physical requests and token counts for this step.
            num_input_tokens: Padded physical token count used by the model invocation.
            intermediate_tensors: Intermediate tensors supplied by pipeline parallel execution.

        Returns:
            The base runner preprocessing result, with CFG ownership buffers staged in place.
        """
        model = self.get_model()
        if hasattr(model, "use_fixed_acoustic_sampling"):
            model.use_fixed_acoustic_sampling = True
        result = super()._preprocess(scheduler_output, num_input_tokens, intermediate_tensors)
        # Build the mapping from the prepared batch order, using unpadded
        # physical rows and absolute positions.
        model = self.get_model()  # CUDA graph wrappers do not forward attribute assignments.
        request_ids = self.input_batch.req_ids
        graph_buffers = getattr(model, "cfg_graph_buffers", None)
        if not any(is_cfg_hidden_id(rid) for rid in request_ids):
            if hasattr(model, "cfg_pairing_layout"):
                model.cfg_pairing_layout = None
                model.cfg_guidance_layout = None
        else:
            counts = [scheduler_output.num_scheduled_tokens[rid] for rid in request_ids]
            metadata = {
                rid: getattr(self.requests[rid], "additional_information_cpu", None) or {} for rid in request_ids
            }
            model.cfg_pairing_layout = build_cfg_pairing_layout(
                request_ids,
                counts,
                self.input_batch.num_computed_tokens_cpu[: len(request_ids)],
                metadata,
            )
            model.cfg_guidance_layout = (
                model.cfg_pairing_layout if any(info.get("use_cfg") is True for info in metadata.values()) else None
            )
        if graph_buffers is not None:
            actual_tokens = sum(scheduler_output.num_scheduled_tokens[rid] for rid in request_ids)
            graph_buffers.update(model.cfg_guidance_layout, actual_tokens, num_input_tokens)
            # Preprocess writes live rows only. Clear padding which may retain a
            # completed request's audio/phoneme validity from a larger prior batch.
            model._dec_audio_valid[actual_tokens:num_input_tokens].zero_()
            if model.has_phoneme:
                model._dec_phoneme_valid[actual_tokens:num_input_tokens].zero_()
        return result

    def _model_forward(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Run a batch with custom sampling settings outside the CUDA graphs.

        The captured graphs hold the default sampling constants.
        """
        if getattr(self.get_model(), "use_fixed_acoustic_sampling", True):
            return super()._model_forward(*args, **kwargs)
        context = get_forward_context()
        previous_mode = context.cudagraph_runtime_mode
        context.cudagraph_runtime_mode = CUDAGraphMode.NONE
        try:
            return super()._model_forward(*args, **kwargs)
        finally:
            context.cudagraph_runtime_mode = previous_mode

    def _request_needs_downstream_stage_payload(self, req_id: str) -> bool:
        """Whether a request produces a codec payload; a hidden CFG row never does."""
        if is_cfg_hidden_id(req_id):
            return False
        return super()._request_needs_downstream_stage_payload(req_id)


class EasyMagpieGPUARWorker(GPUARWorker):
    """GPU AR worker that constructs :class:`EasyMagpieGPUARModelRunner`."""

    model_runner_cls = EasyMagpieGPUARModelRunner
