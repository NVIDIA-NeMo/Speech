# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Finish chunk timestamps in the foreground before publishing each output."""
from vllm_omni.worker_v2.omni_ar_model_runner import OmniARModelRunner


class ChunkTimestampARModelRunner(OmniARModelRunner):
    def execute_model(self, *args, **kwargs):
        from easymagpie_vllm_omni.chunk_timestamp_head import GPU_CAPTURE_LOCK

        with GPU_CAPTURE_LOCK:
            return super().execute_model(*args, **kwargs)

    def sample_tokens(self, *args, **kwargs):
        from easymagpie_vllm_omni.chunk_timestamp_head import GPU_CAPTURE_LOCK

        with GPU_CAPTURE_LOCK:
            return super().sample_tokens(*args, **kwargs)

    def _uses_native_output_materializer(self):
        # Keep the selected foreground path even when an Omni data plane is
        # present. The native owner callback below preserves publication order.
        return False

    def _finalize_native_data_plane_output(self, output):
        observer = getattr(self.get_model(), '_timestamp_observer', None)
        head = getattr(observer, 'chunk_head', None)
        if head is not None:
            output = head.materialize(output)
        return super()._finalize_native_data_plane_output(output)
