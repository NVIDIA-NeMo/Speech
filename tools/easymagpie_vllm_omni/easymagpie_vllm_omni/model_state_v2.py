# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""EasyMagpie's native Omni MRv2 lifecycle and batch metadata bridge."""
from vllm_omni.worker_v2.model_states.omni_mamba_hybrid import OmniMambaHybridModelState


class EasyMagpieModelState(OmniMambaHybridModelState):
    def add_request(self, req_index, new_req_data):
        # A resumable StreamingInput may be admitted as scheduled_new while
        # retaining KV/Mamba pages. Replacing its model buffer discards the
        # text cursor, previous codec/phoneme codes and speaker metadata.
        buffer = self.intermediate_buffer
        old_index = buffer.req_id_to_index.get(new_req_data.req_id)
        previous = (
            dict(buffer.buffers[old_index])
            if old_index is not None
            else getattr(self, '_streaming_buffers', {}).pop(new_req_data.req_id, None)
        )
        super().add_request(req_index, new_req_data)
        observer = getattr(self.model, '_timestamp_observer', None)
        head = getattr(observer, 'chunk_head', None)
        if head is not None:
            params = getattr(new_req_data, 'sampling_params', None)
            maximum = getattr(params, 'max_tokens', None)
            prompt = getattr(new_req_data, 'prompt_token_ids', None) or []
            fresh = buffer.buffers[req_index]
            streaming = 'streaming_initial_prompt_len' in fresh or (
                previous is not None and 'streaming_initial_prompt_len' in previous
            )
            if maximum is not None:
                if not streaming:
                    head.register_limit(new_req_data.req_id, min(maximum, observer.max_len - len(prompt)))
                elif 'streaming_initial_prompt_len' in fresh:
                    head.register_limit(new_req_data.req_id, observer.max_len - len(prompt))
                elif fresh.get('text_token') == []:
                    head.register_tail_limit(new_req_data.req_id, maximum)

        if previous is not None and 'streaming_initial_prompt_len' in previous:
            fresh = buffer.buffers[req_index]
            previous.update(fresh)
            buffer.buffers[req_index] = previous

    def remove_request(self, req_index_or_id):
        index = self._resolve_req_index(req_index_or_id)
        if index is not None:
            info = self.intermediate_buffer.buffers[index]
            if 'streaming_initial_prompt_len' in info and not info.get('_easymagpie_streaming_finished'):
                if not hasattr(self, '_streaming_buffers'):
                    self._streaming_buffers = {}
                self._streaming_buffers[info['req_id']] = dict(info)
        return super().remove_request(req_index_or_id)

    def on_requests_finished(self, request_ids):
        # The native runner invokes this only on terminal completion/abort.
        # Resume removes/re-adds a slot without this terminal notification.
        for request_id in request_ids:
            getattr(self, '_streaming_buffers', {}).pop(request_id, None)
            index = self.intermediate_buffer.req_id_to_index.get(request_id)
            if index is not None:
                self.intermediate_buffer.buffers[index]['_easymagpie_streaming_finished'] = True

    def run_preprocess(self, input_batch, model_inputs, req_states=None, mtp_batch_descriptor_dispatcher=None):
        # MRv2 may gather a decode cohort out of a mixed prefill/decode batch.
        # storage_offset then identifies the gathered array, not the backbone
        # row. Carry the actual physical starts with each request's CPU metadata.
        for row in range(input_batch.num_reqs):
            index = int(input_batch.idx_mapping_np[row])
            self.intermediate_buffer.buffers[index]['_easymagpie_batch_start'] = int(
                input_batch.query_start_loc_np[row]
            )
        return super().run_preprocess(input_batch, model_inputs, req_states, mtp_batch_descriptor_dispatcher)
