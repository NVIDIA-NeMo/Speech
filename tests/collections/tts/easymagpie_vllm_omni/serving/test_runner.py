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
"""Tests for deployment and streaming examples."""
from __future__ import annotations

import json
import yaml

from conftest import EASYMAGPIE_ROOT


def test_deploy_configs_initialize_tokenizer_for_multimodal_profiling():
    for filename in ("easymagpie_lm.yaml", "easymagpie.yaml"):
        deploy = yaml.safe_load((EASYMAGPIE_ROOT / "deploy" / filename).read_text())
        lm_stage = next(stage for stage in deploy["stages"] if stage["stage_id"] == 0)
        assert lm_stage["skip_tokenizer_init"] is False


def test_default_deploy_config_sizes_gpu_memory_explicitly_and_releases_codec_cache():
    deploy = yaml.safe_load((EASYMAGPIE_ROOT / "deploy" / "easymagpie.yaml").read_text())
    stages = {stage["stage_id"]: stage for stage in deploy["stages"]}
    # An explicit KV size per stage: a ratio-based size would fill the GPU (about 70 GB for the pair).
    for stage in stages.values():
        assert stage["kv_cache_memory_bytes"] > 0
        assert stage["gpu_memory_utilization"] < 0.5
    # The codec worker is what releases the startup profiling pass's cached memory.
    assert stages[1]["engine_extras"]["worker_cls"] == "easymagpie_vllm_omni.runner.EasyMagpieCodecGPUGenerationWorker"
    # The single codec stage holds every stream of every talker replica.
    assert stages[0].get("num_replicas", 1) * stages[0]["max_num_seqs"] == stages[1]["max_num_seqs"]


def test_default_deploy_config_starts_with_a_one_frame_codec_chunk():
    deploy = yaml.safe_load((EASYMAGPIE_ROOT / "deploy" / "easymagpie.yaml").read_text())
    extra = deploy["connectors"]["connector_of_shared_memory"]["extra"]
    assert extra["codec_startup_chunk_frames"] == [1, 6]
    assert extra["codec_chunk_frames"] == 8


def test_offline_demo_reuses_one_engine_with_self_contained_requests():
    notebook_path = EASYMAGPIE_ROOT.parents[1] / "tutorials" / "tts" / "easymagpie_vllm_omni" / "offline_demo.ipynb"
    notebook = json.loads(notebook_path.read_text())
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    code = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"] if cell.get("cell_type") == "code")

    assert source.count("AsyncOmni(") == 1
    assert code.count("omni.generate(") == 3
    assert source.count("omni.shutdown()") == 1
    assert code.count("yield StreamingInput(") == 2
    assert "await turn_finished[0].wait()" in code
    assert "await turn_finished[1].wait()" in code
    assert "is_audio_segment_finished(stage_output)" in code
    assert "def finish_reason(" not in code
    assert code.count("\"reset_codec_on_segment\": True") == 2
    assert "arch.ensure_reference_audio_available()" in code
    assert "arch.require_user_audio_prefill()" in code
    assert "arch.codec_input_sample_rate" in code
    assert "read_mono" not in code
    assert "resample" not in code
    assert "MULTITURN_OUT_WAVS = [\"out_multiturn_turn1.wav\", \"out_multiturn_turn2.wav\"]" in source
    assert "SPEAKER_ID = \"eng\"" in source
    assert "an4_clstk/fash/cen5-fash-b.wav" in source
    assert "an4_clstk/ffmm/cen5-ffmm-b.wav" in source
    assert "an4_clstk/fash/an251-fash-b.wav" in source
    assert "an4_clstk/fash/an253-fash-b.wav" in source
    assert "ASSISTANT_TURN_1_TEXT" in source
    assert "ASSISTANT_TURN_2_TEXT" in source
    assert "class MultiturnInput" not in source
