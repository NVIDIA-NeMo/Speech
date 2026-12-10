# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Preserve native codec history through MRv2 async-chunk input updates."""
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.model_runner import build_slot_mappings_by_layer
from vllm_omni.core.sched.output import OmniCachedRequestData
from vllm_omni.worker_v2.omni_generation_model_runner import OmniGenerationModelRunner


class EasyMagpieCodecModelRunner(OmniGenerationModelRunner):
    def execute_model(self, *args, **kwargs):
        self._codec_attention = None
        try:
            return super().execute_model(*args, **kwargs)
        finally:
            self._codec_attention = None

    def prepare_inputs(self, *args, **kwargs):
        batch = super().prepare_inputs(*args, **kwargs)
        # Generic generation stages intentionally omit attention metadata.
        # This codec owns vLLM state pages, so use the same native preparation
        # as the AR runner. Without it, codec layers take their stateless
        # profiling fallback on every real streaming chunk.
        blocks, slots = self.prepare_attn(batch)
        self.model_state.preprocess_state(batch, blocks, self.kv_cache_config, self.req_states.num_computed_tokens.gpu)
        attention = self.model_state.prepare_attn(
            batch,
            CUDAGraphMode.NONE,
            blocks,
            slots,
            self.attn_groups,
            self.kv_cache_config,
            for_capture=False,
        )
        if not attention:
            raise RuntimeError("Stateful codec generation requires native cache metadata")
        self._codec_attention = (attention, build_slot_mappings_by_layer(slots, self.kv_cache_config))
        return batch

    def _forward_context(self, attn_metadata, vllm_config, **kwargs):
        prepared = getattr(self, '_codec_attention', None)
        if prepared is not None:
            attn_metadata, kwargs['slot_mapping'] = prepared
        return super()._forward_context(attn_metadata, vllm_config, **kwargs)

    def _handle_async_chunk_updates(self, scheduler_output):
        # Omni's generic Code2Wav path treats each payload as an independent
        # prompt and resets GPU num_computed_tokens to zero. EasyMagpie owns
        # causal convolution pages and receives an append-only frame history.
        if not self._retains_state_across_chunks:
            return super()._handle_async_chunk_updates(scheduler_output)
        cached = scheduler_output.scheduled_cached_reqs
        if not isinstance(cached, OmniCachedRequestData) or not cached.prompt_token_ids:
            return
        updated = False
        for req_id, computed in zip(cached.req_ids, cached.num_computed_tokens, strict=True):
            ids = cached.prompt_token_ids.get(req_id)
            if ids is None:
                continue
            index = self.req_states.req_id_to_index.get(req_id)
            if index is None:
                raise RuntimeError(f"Stateful codec continuation has no retained request: {req_id}")
            count = len(ids)
            if not 0 <= computed <= count:
                raise ValueError(f"Invalid codec history: computed={computed}, prompt={count}")
            self.req_states.max_seq_len[index] = count + 1
            self.req_states.prompt_len.np[index] = count
            self.req_states.prefill_len.np[index] = count
            self.req_states.total_len.stage_write_elem(index, count)
            self.req_states.all_token_ids.stage_write(index, 0, ids)
            self.req_states.num_computed_tokens.stage_write_elem(index, computed)
            self.req_states.num_computed_prefill_tokens[index] = computed
            updated = True
        if updated:
            # No model-state remove/add: recurrent history belongs to the
            # session. Native update_requests installs the new payload next.
            with self._staged_writes.deferred():
                self.req_states.apply_staged_writes()
