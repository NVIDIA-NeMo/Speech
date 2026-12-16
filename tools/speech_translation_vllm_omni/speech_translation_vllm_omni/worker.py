# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from safetensors.torch import load, save
from vllm_omni.worker.gpu_generation_worker import GPUGenerationWorker


class RNNTWorker(GPUGenerationWorker):
    """Run independent buffered windows on an auxiliary Omni stage."""

    @torch.inference_mode()
    def decode_rnnt_window(self, payload: bytes) -> bytes:
        output = self.get_model()(model_intermediate_buffer=[load(payload)])
        return save({key: values[0].cpu().contiguous() for key, values in output.multimodal_outputs.items()})
