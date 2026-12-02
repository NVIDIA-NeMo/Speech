# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Validate the actual deployment generator's scheduler and codec contracts."""
import importlib.util
import json
from pathlib import Path

import pytest
import yaml


def test_generated_deployment_keeps_codec_context_within_batch_budget(tmp_path):
    script = (
        Path(__file__).resolve().parents[5] / "tools/easymagpie_vllm_omni/scripts" / "prepare_longform_deployment.py"
    )
    spec = importlib.util.spec_from_file_location("prepare_longform_deployment", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = tmp_path / "model"
    model.mkdir()
    silence = list(range(16))
    (model / "config.json").write_text(
        json.dumps(
            dict(
                codec_encoder_bundled=True,
                condition_on_user_speech=True,
                acoustic_predictor_type="acoustic_codes_predictor",
                frame_stacking_factor=1,
                codec_silence_codes=silence,
                num_audio_codebooks=16,
                streaming_speech_delay=5,
            )
        )
    )
    base = script.parents[1] / "deploy/easymagpie_baseline.yaml"
    output = tmp_path / "longform.yaml"
    module.prepare(model, base, output)
    assert yaml.safe_load(base.read_text())["pipeline"] == "easymagpie"
    assert "enable_previous_audio" not in json.loads((model / "config.json").read_text())
    deploy = yaml.safe_load(output.read_text())
    assert deploy["pipeline"] == "easymagpie_longform"
    stages = {stage["stage_id"]: stage for stage in deploy["stages"]}
    for stage in stages.values():
        assert stage["max_num_batched_tokens"] >= stage["max_model_len"]
    assert stages[0]["enforce_eager"] is True
    assert stages[0]["engine_extras"]["worker_cls"] == "easymagpie_vllm_omni.runner.EasyMagpieLongformGPUARWorker"
    assert stages[0]["hf_overrides"]["enable_previous_audio"] is True
    assert stages[0]["hf_overrides"]["easymagpie_audio_eos_policy"] == "majority"
    assert stages[1]["dtype"] == "float32"
    assert stages[1]["hf_overrides"]["include_terminal_eos_frame"] is True
    assert stages[1]["hf_overrides"]["prefix_silence_frames"] == 5
    extra = deploy["connectors"]["connector_of_shared_memory"]["extra"]
    assert extra["codec_warmup_frames"] == 5
    assert extra["codec_silence_codes"] == stages[1]["hf_overrides"]["silence_codes"] == silence
    unsupported = tmp_path / "not_streaming.yaml"
    wrong = yaml.safe_load(base.read_text())
    wrong["async_chunk"] = False
    unsupported.write_text(yaml.safe_dump(wrong))
    with pytest.raises(ValueError, match="async_chunk=true"):
        module.prepare(model, unsupported, tmp_path / "invalid.yaml")
