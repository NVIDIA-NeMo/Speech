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
"""vLLM-Omni 0.34 (Model Runner V2) runner and worker classes for EasyMagpie.

Model Runner V2 removes a resumed streaming request and adds it again (``GPUModelRunner.add_requests``), which
replaces its intermediate buffer outright. :class:`EasyMagpieOmniARModelRunner` carries the model-generated
state (``decode_offset``, ``text_tokens``, last codes, ...) across that re-add and merges the new chunk's
``additional_information`` into it, as the vLLM-Omni 0.24-0.26 runner did in ``_update_streaming_request``.
"""
from __future__ import annotations

import os
from typing import Any

import torch
from vllm.logger import init_logger
from vllm_omni.worker.gpu_ar_worker import GPUARWorker
from vllm_omni.worker.gpu_generation_worker import GPUGenerationWorker
from vllm_omni.worker_v2.omni_ar_model_runner import OmniARModelRunner

logger = init_logger(__name__)

# Buffer keys owned by the runner; never carried from the previous chunk.
_RUNNER_OWNED_KEYS = frozenset({"req_id", "sampling_params", "mm_features", "prompt_embeds_cpu"})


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


def trim_padded_payload_rows(value: Any, padded_rows: int, scheduled_rows: int) -> Any:
    """Drop CUDA-graph padding rows from per-token payload tensors (first dim == ``padded_rows``).

    vLLM-Omni slices a per-token multimodal tensor per request only when its first dimension equals the
    hidden-state length or the scheduled token count. The asynchronous output path passes an empty hidden-state
    tensor when ``omni_pooler_payload_include_hidden`` is off, so a graph-padded codes tensor matched neither and
    every request received the whole batch (its last row is a padding row). Padding is always at the tail.
    """
    if padded_rows <= scheduled_rows:
        return value
    if isinstance(value, torch.Tensor):
        if value.dim() > 0 and value.shape[0] == padded_rows:
            return value[:scheduled_rows]
        return value
    if isinstance(value, dict):
        return {key: trim_padded_payload_rows(item, padded_rows, scheduled_rows) for key, item in value.items()}
    return value


class EasyMagpieOmniARModelRunner(OmniARModelRunner):
    """Model Runner V2 AR runner that keeps EasyMagpie request state across streaming-input chunks."""

    def _install_batch_row_map(self) -> None:
        """Before each step's preprocess, give the model every request's row in the flat token batch.

        The decode hook (``preprocess_decode_batch_mrv2``) receives request infos but not their rows, and the
        talker's decode buffers are indexed by row.
        """
        state = getattr(self, "model_state", None)
        model = getattr(self, "model", None)
        if state is None or getattr(state, "_easymagpie_batch_rows", False):
            return
        state._easymagpie_batch_rows = True
        if not callable(getattr(model, "preprocess_decode_batch_mrv2", None)):
            return
        original = state.run_preprocess

        def run_preprocess(input_batch, *args, **kwargs):
            count = int(input_batch.num_reqs)
            model._mrv2_batch_rows = dict(
                zip(list(input_batch.req_ids)[:count], input_batch.query_start_loc_np[:count].tolist(), strict=True)
            )
            try:
                return original(input_batch, *args, **kwargs)
            finally:
                model._mrv2_batch_rows = None

        state.run_preprocess = run_preprocess

    def add_requests(self, scheduler_output) -> None:
        self._install_batch_row_map()
        buffer = getattr(getattr(self, "model_state", None), "intermediate_buffer", None)
        carried: dict[str, dict[str, Any]] = {}
        if buffer is not None:
            for new_req_data in scheduler_output.scheduled_new_reqs:
                index = buffer.req_id_to_index.get(new_req_data.req_id)
                if index is not None and buffer.buffers[index]:
                    carried[new_req_data.req_id] = dict(buffer.buffers[index])
        super().add_requests(scheduler_output)
        if not carried:
            return
        accumulated_keys = getattr(self.model, "streaming_accumulated_keys", set())
        for req_id, cached in carried.items():
            index = buffer.req_id_to_index.get(req_id)
            if index is None:
                continue
            fresh = buffer.buffers[index]
            incoming = {key: value for key, value in fresh.items() if key not in _RUNNER_OWNED_KEYS}
            previous = {key: value for key, value in cached.items() if key not in _RUNNER_OWNED_KEYS}
            merged = merge_streaming_additional_information(previous, incoming, accumulated_keys)
            for key in _RUNNER_OWNED_KEYS:
                if key in fresh:
                    merged[key] = fresh[key]
            buffer.buffers[index] = merged

    @torch.inference_mode()
    def _dummy_sampler_run(self, hidden_states: Any) -> Any:
        """Warm the sampler with the default parameters only.

        The talker's logits are a two-way continue/stop signal (``vocab_size`` 2). vLLM 0.34's second warm-up
        pass uses ``SamplingParams.for_sampler_warmup()`` (``logprobs=5``), and ``topk(5)`` over two logits
        fails. EasyMagpie requests never ask for logprobs, so the default pass covers the kernels they use.
        """
        from vllm.v1.worker.gpu.input_batch import InputBatch

        vocab = int(getattr(self.model_config.hf_config, "vocab_size", 0) or 0)
        if vocab >= 8:
            return super()._dummy_sampler_run(hidden_states)
        num_reqs = hidden_states.shape[0]
        logits = self.model.compute_logits(hidden_states)
        self.sampler(logits, InputBatch.make_dummy(num_reqs, num_reqs, self.input_buffers))
        return None


class EasyMagpieGPUARWorker(GPUARWorker):
    """GPU AR worker that constructs :class:`EasyMagpieGPUARModelRunner`."""

    def compile_or_warm_up_model(self):
        """Optionally capture the cold-prefill Mamba graph islands after upstream warmup and cache binding.

        Active only with ``EASYMAGPIE_MAMBA_PREFILL_ISLANDS=1``; capture happens before the engine admits its first
        request, never at request time.

        vLLM 0.34's JIT kernel warmup samples with ``SamplingParams.for_sampler_warmup()`` (``logprobs=5``), which
        cannot run on the talker's two-token stop vocabulary. Skip that warmup there; CUDA-graph capture still runs.
        """
        kernel_config = getattr(self.vllm_config, "kernel_config", None)
        if kernel_config is not None and int(self.vllm_config.model_config.hf_config.vocab_size) < 8:
            kernel_config.enable_jit_warmup = False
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


EasyMagpieGPUARWorker.model_runner_cls = EasyMagpieOmniARModelRunner


class EasyMagpieCodecGPUGenerationWorker(GPUGenerationWorker):
    """Codec worker with two opt-in startup behaviours; otherwise identical to the upstream worker.

    ``EASYMAGPIE_VLLM_CODEC_CUDA_GRAPHS=1`` finishes CUDA-graph capture before the stage accepts traffic.
    ``EASYMAGPIE_CODEC_CUDNN_BENCHMARK=1`` turns on cuDNN autotuning before the startup profiling pass and graph
    capture. On vLLM-Omni 0.34 / torch 2.14 (cuDNN 9.25) the default heuristic picks a slow algorithm for the codec's
    transposed convolutions (a 1-request codec step 15.8 ms against 1.0 ms on 0.26); autotuning picks the fast one.
    Shapes outside the captured graphs are autotuned once on first use.
    ``EASYMAGPIE_CODEC_RELEASE_CACHE=1`` returns PyTorch's cached-but-unused GPU memory to the driver once
    warm-up is done. The startup profiling pass runs the codec at its largest batch (``max_num_batched_tokens``,
    sized for the longest request), and the caching allocator would otherwise keep that peak reserved for the
    life of the process although normal steps are far smaller. Tensors still in use are not affected.
    """

    def compile_or_warm_up_model(self):
        import os

        if os.environ.get("EASYMAGPIE_CODEC_CUDNN_BENCHMARK", "0").lower() in ("1", "true", "yes", "on"):
            # Before warm-up and capture: the graph cache key includes this flag, so it must not change afterwards.
            torch.backends.cudnn.benchmark = True
            logger.info("codec worker: cudnn.benchmark enabled")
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
            # Largest shapes first: smaller graphs then reuse the shared pool's blocks. Ascending
            # capture grows the pool with every larger shape (measured 16.0 vs 2.4 GiB at 32 x {1,6,8}).
            descending = os.environ.get("EASYMAGPIE_VLLM_CODEC_GRAPH_DESCENDING", "1").lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            reserved_before = torch.cuda.memory_reserved() / float(1 << 30)
            with torch.inference_mode():
                status = self.model_runner.model.prewarm_codec_graphs(
                    range(1, max_batch + 1), frames, descending=descending
                )
            logger.info(
                "codec graph prewarm (descending=%s, reserved %.2f -> %.2f GiB): %s",
                descending,
                reserved_before,
                torch.cuda.memory_reserved() / float(1 << 30),
                {k: v for k, v in status.items() if k != "warmed_shapes"},
            )
        return result
