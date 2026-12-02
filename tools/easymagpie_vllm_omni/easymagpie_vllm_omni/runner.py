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
"""vLLM-Omni 0.24 streaming-input compatibility classes.

vLLM-Omni 0.24 no longer merges a resumed request's
``additional_information`` into ``model_intermediate_buffer``. Consequently,
per-chunk EasyMagpie ``text_token`` payloads reach the scheduler but not the
model runner. The custom runner restores the merge performed by 0.21 while
preserving model-generated state such as ``decode_offset`` and ``text_tokens``.
"""
from __future__ import annotations

import os
from typing import Any

import torch
from vllm_omni.engine.serialization import deserialize_additional_information
from vllm_omni.worker import gpu_ar_worker
from vllm_omni.worker.gpu_ar_model_runner import GPUARModelRunner
from vllm_omni.worker.gpu_ar_worker import GPUARWorker
from vllm_omni.worker.gpu_generation_worker import GPUGenerationWorker


def merge_streaming_additional_information(
    cached: dict[str, Any],
    incoming: dict[str, Any],
    accumulated_keys: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Merge one streaming chunk without dropping persistent model state."""
    accumulated_keys = accumulated_keys or set()
    merged = dict(cached)

    for key, value in incoming.items():
        if not isinstance(value, dict):
            merged[key] = value
            continue

        old_value = merged.get(key)
        merged_sub = dict(old_value) if isinstance(old_value, dict) else {}
        for subkey, subvalue in value.items():
            if (key, subkey) in accumulated_keys and isinstance(subvalue, torch.Tensor):
                new_tensor = subvalue.detach().to("cpu").contiguous()
                old_tensor = merged_sub.get(subkey)
                merged_sub[subkey] = new_tensor if old_tensor is None else torch.cat((old_tensor, new_tensor), dim=0)
            else:
                merged_sub[subkey] = subvalue
        merged[key] = merged_sub

    meta = dict(merged.get("meta", {}))
    meta["num_processed_tokens"] = 0
    meta["resumable"] = True
    merged["meta"] = meta
    return merged


from vllm.logger import init_logger

logger = init_logger(__name__)


class EasyMagpieGPUARModelRunner(GPUARModelRunner):
    """GPU AR runner that restores streaming chunk metadata propagation."""

    def _maybe_run_batch_preprocess(self, req_ids: list[str], device: torch.device) -> None:
        """Resolve every single-token decode row once, then let the model batch its decode-buffer updates."""
        super()._maybe_run_batch_preprocess(req_ids, device)
        model = self.get_model()
        prepare = getattr(model, "prepare_decode_batch", None)
        if not callable(prepare) or not getattr(model, "_batched_decode_prepare_enabled", False):
            return
        count = len(req_ids)
        counts = getattr(self, "_omni_num_scheduled_tokens_np", None)
        host = self.query_start_loc.cpu
        if counts is None or count == 0 or len(counts) < count or host.numel() < count:
            return
        rows = []
        for index, req_id in enumerate(req_ids):
            request = self.requests.get(req_id)
            prompt = getattr(request, "prompt_token_ids", None)
            if request is None or prompt is None or int(counts[index]) != 1:
                self._cd_skip = getattr(self, "_cd_skip", {})
                self._cd_skip["multi_or_none"] = self._cd_skip.get("multi_or_none", 0) + 1
                continue
            if int(self.input_batch.num_computed_tokens_cpu[index]) < len(prompt):
                self._cd_skip = getattr(self, "_cd_skip", {})
                self._cd_skip["prefill_phase"] = self._cd_skip.get("prefill_phase", 0) + 1
                continue
            rows.append((int(host[index]), self.model_intermediate_buffer.get(req_id, {})))
        prepare(rows, device)

    def _update_intermediate_buffer(self, req_id: str, upd: dict) -> None:
        """Keep the keys the model declares GPU-resident on the device.

        vLLM-Omni 0.26 only honours ``gpu_resident_buffer_keys`` for nested updates; top-level tensors such as
        ``last_audio_codes`` and ``last_phoneme_token`` always took a device-to-host copy here and a host-to-device
        copy again in the next step's preprocess, once per request per step.
        """
        if not isinstance(upd, dict) or not upd:
            return
        request = self.requests.get(req_id)
        if request is None:
            return
        gpu_keys = getattr(getattr(self, "model", None), "gpu_resident_buffer_keys", set())
        top_level_gpu_keys = {key for key in gpu_keys if isinstance(key, str)}
        nested_gpu_keys = {key for key in gpu_keys if isinstance(key, tuple) and len(key) == 2}
        existing = self.model_intermediate_buffer.setdefault(req_id, {})
        for key, value in upd.items():
            if isinstance(value, dict):
                existing_sub = existing.setdefault(key, {})
                resident_qualifiers = {qualifier for type_key, qualifier in nested_gpu_keys if type_key == key}
                for qualifier, subvalue in value.items():
                    self._store_value(existing_sub, qualifier, subvalue, resident_qualifiers)
            else:
                self._store_value(existing, key, value, top_level_gpu_keys)
        request.additional_information_cpu = existing

    def _try_complete_decode_preprocess(self, input_ids, inputs_embeds, counts) -> bool:
        """Finish a pure single-token decode batch without the generic per-request loop.

        Called by the runtime hook after the base runner has prepared metadata and buffers. Applies only when every
        scheduled request is a one-token decode whose update was already resolved by ``prepare_decode_batch``
        (so the model's decode channels are already written). A decode row's embedding is zero and its input id is
        unchanged, so the remaining work is zeroing the embedding rows and storing each request's update. Anything
        else (a prefill row, an ineligible request, a missing prepared update) returns ``False`` untouched and the
        generic loop handles the whole batch.
        """
        model = self.get_model()
        if not getattr(model, "_complete_decode_preprocess_enabled", False):
            return False
        self._complete_decode_attempts = getattr(self, "_complete_decode_attempts", 0) + 1
        reasons = self.__dict__.setdefault("_complete_decode_declines", {})
        req_ids = self.input_batch.req_ids
        count = len(req_ids)
        prepared = getattr(model, "_prepared_decode_updates", None)
        hit = False
        reason = None
        bucket = (
            "rows_1"
            if count <= 1
            else (
                "rows_2_7"
                if count < 8
                else "rows_8_31" if count < 32 else "rows_32_127" if count < 128 else "rows_128p"
            )
        )
        reasons[bucket] = reasons.get(bucket, 0) + 1
        _tk = int(input_ids.shape[0]) if input_ids is not None else -1
        _tb = "tok_" + (
            "none" if _tk < 0 else "1" if _tk <= 1 else "2_15" if _tk < 16 else "16_127" if _tk < 128 else "128p"
        )
        reasons[_tb] = reasons.get(_tb, 0) + 1
        reasons["len_counts_max"] = max(reasons.get("len_counts_max", 0), len(counts))
        reasons["batch_req_max"] = max(reasons.get("batch_req_max", 0), len(self.input_batch.req_ids))
        if inputs_embeds is None:
            reason = "no_embeds"
        elif not count:
            reason = "empty"
        elif not prepared or len(prepared) != count:
            reason = "not_every_row_prepared"
        elif len(counts) < count or inputs_embeds.shape[0] < count or not all(int(n) == 1 for n in counts[:count]):
            reason = "not_all_single_token"
        elif self.query_start_loc.cpu[: count + 1].tolist() != list(range(count + 1)) or not all(
            index in prepared for index in range(count)
        ):
            reason = "row_order"
        if reason is None:
            inputs_embeds[:count].zero_()
            for index, req_id in enumerate(req_ids):
                self._update_intermediate_buffer(req_id, prepared[index])
            model._prepared_decode_updates = {}
            self._complete_decode_hits = getattr(self, "_complete_decode_hits", 0) + 1
            hit = True
        else:
            reasons[reason] = reasons.get(reason, 0) + 1
            if reason == "not_every_row_prepared":
                reasons["rows_total"] = reasons.get("rows_total", 0) + count
                reasons["rows_prepared"] = reasons.get("rows_prepared", 0) + len(prepared or ())
                mixed = sum(1 for n in counts[:count] if int(n) != 1)
                reasons["rows_multi_token"] = reasons.get("rows_multi_token", 0) + mixed
        if count >= 8:
            self._complete_decode_big = getattr(self, "_complete_decode_big", 0) + 1
        if self._complete_decode_attempts % 2000 == 0 or (count >= 8 and self._complete_decode_big % 50 == 0):
            logger.warning(
                "complete decode preprocess: %d/%d steps took the batched path; declines: %s",
                getattr(self, "_complete_decode_hits", 0),
                self._complete_decode_attempts,
                {
                    **reasons,
                    **{"skip_" + k: v for k, v in getattr(self, "_cd_skip", {}).items()},
                    "PDB": dict(getattr(model, "_prepare_decode_stats", {})),
                },
            )
        return hit

    def _preprocess(self, *args, **kwargs):
        try:
            return super()._preprocess(*args, **kwargs)
        finally:
            clear = getattr(getattr(self, "model", None), "clear_decode_batch", None)
            if callable(clear):
                clear()

    def _update_states(self, scheduler_output, *args, **kwargs):
        result = super()._update_states(scheduler_output, *args, **kwargs)
        observer = getattr(getattr(self, 'model', None), '_timestamp_observer', None)
        if observer is not None:
            observer.discard_requests(scheduler_output.finished_req_ids)
        return result

    def _update_streaming_request(self, req_id, new_req_data):
        payload = getattr(new_req_data, "additional_information", None)
        incoming = deserialize_additional_information(payload)
        if isinstance(incoming, dict) and incoming:
            model = getattr(self, "model", None)
            accumulated_keys = getattr(model, "streaming_accumulated_keys", set())
            cached = self.model_intermediate_buffer.get(req_id, {})
            merged = merge_streaming_additional_information(cached, incoming, accumulated_keys)
            self.model_intermediate_buffer[req_id] = merged
            setattr(self.requests[req_id], "additional_information_cpu", merged)

        return super()._update_streaming_request(req_id, new_req_data)


class EasyMagpieLongformGPUARModelRunner(EasyMagpieGPUARModelRunner):
    """Opt-in runner that retains feedback for hidden acoustic CFG companions."""

    def _process_additional_information_updates(
        self,
        hidden_states,
        multimodal_outputs,
        num_scheduled_tokens_np,
        scheduler_output,
        combined_hidden_states=None,
        combined_multimodal_outputs=None,
        req_ids_filter=None,
        req_ids=None,
        query_start_loc_cpu=None,
    ):
        # Omni normally postprocesses only requests that send downstream data.
        # A hidden CFG companion has no codec stage, but still needs its own
        # acoustic feedback to advance the unconditional backbone correctly.
        active = self.input_batch.req_ids if req_ids is None else req_ids
        if req_ids_filter is not None:
            companions = set()
            for req_id in active:
                request = self.requests.get(req_id)
                params = getattr(request, "sampling_params", None)
                extra = getattr(params, "extra_args", None) or {}
                if extra.get("cfg_role") == "uncond":
                    companions.add(req_id)
            if companions:
                req_ids_filter = set(req_ids_filter) | companions
        return super()._process_additional_information_updates(
            hidden_states,
            multimodal_outputs,
            num_scheduled_tokens_np,
            scheduler_output,
            combined_hidden_states=combined_hidden_states,
            combined_multimodal_outputs=combined_multimodal_outputs,
            req_ids_filter=req_ids_filter,
            req_ids=req_ids,
            query_start_loc_cpu=query_start_loc_cpu,
        )


class EasyMagpieGPUARWorker(GPUARWorker):
    """GPU AR worker that constructs :class:`EasyMagpieGPUARModelRunner`."""

    def compile_or_warm_up_model(self):
        """Optionally capture the cold-prefill Mamba graph islands after upstream warmup and cache binding.

        Active only with ``EASYMAGPIE_MAMBA_PREFILL_ISLANDS=1``; capture happens before the engine admits its first
        request, never at request time.
        """
        result = super().compile_or_warm_up_model()
        if os.environ.get("EASYMAGPIE_MAMBA_PREFILL_ISLANDS") == "1":
            from .mamba_prefill_islands import prewarm_model

            status = prewarm_model(self.model_runner.get_model(), self.model_runner)
            self._mamba_prefill_startup_complete = True
            logger.warning(
                "mamba prefill islands: entries=%s frozen=%s startup=%s",
                status.get("entries"),
                status.get("frozen"),
                (status.get("startup") or {}).get("seconds"),
            )
        return result

    def init_device(self):
        # GPUARWorker hardcodes its module-level GPUARModelRunner symbol rather
        # than exposing a runner-class hook. Swap it only while the base method
        # constructs this worker's runner; each worker lives in its own process.
        original_runner_cls = gpu_ar_worker.GPUARModelRunner
        gpu_ar_worker.GPUARModelRunner = EasyMagpieGPUARModelRunner
        try:
            return super().init_device()
        finally:
            gpu_ar_worker.GPUARModelRunner = original_runner_cls


class EasyMagpieLongformGPUARWorker(EasyMagpieGPUARWorker):
    """Dedicated longform worker; regular workers retain their original runner."""

    def init_device(self):
        original_runner_cls = gpu_ar_worker.GPUARModelRunner
        gpu_ar_worker.GPUARModelRunner = EasyMagpieLongformGPUARModelRunner
        try:
            return GPUARWorker.init_device(self)
        finally:
            gpu_ar_worker.GPUARModelRunner = original_runner_cls


class EasyMagpieCodecGPUGenerationWorker(GPUGenerationWorker):
    """Codec worker with two opt-in startup behaviours; otherwise identical to the upstream worker.

    ``EASYMAGPIE_VLLM_CODEC_CUDA_GRAPHS=1`` finishes CUDA-graph capture before the stage accepts traffic.
    ``EASYMAGPIE_CODEC_RELEASE_CACHE=1`` returns PyTorch's cached-but-unused GPU memory to the driver once
    warm-up is done. The startup profiling pass runs the codec at its largest batch (``max_num_batched_tokens``,
    sized for the longest request), and the caching allocator would otherwise keep that peak reserved for the
    life of the process although normal steps are far smaller. Tensors still in use are not affected.
    """

    def compile_or_warm_up_model(self):
        import os

        result = super().compile_or_warm_up_model()
        if os.environ.get("EASYMAGPIE_CODEC_RELEASE_CACHE", "0").lower() in ("1", "true", "yes", "on"):
            gib = float(1 << 30)
            before = (torch.cuda.memory_allocated() / gib, torch.cuda.memory_reserved() / gib)
            torch.cuda.empty_cache()
            after = (torch.cuda.memory_allocated() / gib, torch.cuda.memory_reserved() / gib)
            logger.warning(
                "codec worker released cached GPU memory: allocated %.2f -> %.2f GiB, reserved %.2f -> %.2f GiB",
                before[0],
                after[0],
                before[1],
                after[1],
            )
        if os.environ.get("EASYMAGPIE_VLLM_CODEC_CUDA_GRAPHS", "0").lower() in ("1", "true", "yes", "on"):
            max_batch = int(os.environ.get("EASYMAGPIE_VLLM_CODEC_GRAPH_MAX_BATCH", "32"))
            frames = tuple(int(f) for f in os.environ.get("EASYMAGPIE_VLLM_CODEC_GRAPH_FRAMES", "1,6,8").split(","))
            with torch.inference_mode():
                status = self.model_runner.model.prewarm_codec_graphs(range(1, max_batch + 1), frames)
            logger.info("codec graph prewarm: %s", {k: v for k, v in status.items() if k != "warmed_shapes"})
        return result
