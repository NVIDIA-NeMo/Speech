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
    assert "longform" not in json.loads((model / "config.json").read_text())
    deploy = yaml.safe_load(output.read_text())
    assert deploy["pipeline"] == "easymagpie"
    stages = {stage["stage_id"]: stage for stage in deploy["stages"]}
    for stage in stages.values():
        assert stage["max_num_batched_tokens"] >= stage["max_model_len"]
    assert stages[0]["enforce_eager"] is True
    assert stages[0]["engine_extras"]["worker_cls"] == "easymagpie_vllm_omni.runner.EasyMagpieGPUARWorker"
    assert stages[0]["hf_overrides"]["longform"] is True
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


def test_predicted_history_deployment_is_encoder_free_and_preserves_fused_schedule(tmp_path):
    script = Path(__file__).resolve().parents[5] / 'tools/easymagpie_vllm_omni/scripts/prepare_longform_deployment.py'
    spec = importlib.util.spec_from_file_location('prepare_predicted_deployment', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = tmp_path / 'model'
    model.mkdir()
    config = dict(
        codec_encoder_bundled=False,
        condition_on_user_speech=True,
        use_multiturn_dataset=True,
        use_user_speaking_token=True,
        use_user_speaking_end_token=True,
        acoustic_predictor_type='acoustic_codes_predictor',
        frame_stacking_factor=1,
        use_codec_latent_audio_embedding=True,
        codec_num_levels_per_group=[4, 4, 8, 8],
        codec_silence_codes=list(range(16)),
        num_audio_codebooks=16,
        streaming_speech_delay=5,
        streaming_phonemes_delay=3,
        user_silence_codes=[[0] * 16 for _ in range(5)],
    )
    (model / 'config.json').write_text(json.dumps(config))
    base = script.parents[1] / 'deploy/easymagpie_fused_timestamps.yaml'
    output = tmp_path / 'predicted.yaml'
    module.prepare(model, base, output, history_mode='predicted')
    original = yaml.safe_load(base.read_text())
    deploy = yaml.safe_load(output.read_text())
    stages = {stage['stage_id']: stage for stage in deploy['stages']}
    assert stages[0]['enable_prefix_caching'] is False
    assert stages[0]['hf_overrides']['easymagpie_audio_eos_policy'] == 'any'
    assert stages[0]['hf_overrides']['easymagpie_cfg_scale'] == 1.0
    assert stages[1]['hf_overrides']['include_terminal_eos_frame'] is False
    before = original['connectors']['connector_of_shared_memory']['extra']
    after = deploy['connectors']['connector_of_shared_memory']['extra']
    assert after['codec_startup_chunk_frames'] == before['codec_startup_chunk_frames'] == [6, 6]
    assert after['codec_chunk_frames'] == before['codec_chunk_frames'] == 8
    assert stages[0]['hf_overrides']['easymagpie_timestamps'] is True
    with pytest.raises(ValueError, match='CFG off'):
        module.prepare(model, base, tmp_path / 'cfg-invalid.yaml', 2.5, history_mode='predicted')
