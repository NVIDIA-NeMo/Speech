# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Create an opt-in v2 continuation deployment from exported native silence codes."""
import argparse
import json
from pathlib import Path

import yaml


def prepare(model: Path, base_config: Path, output: Path, cfg_scale: float = 2.5):
    from easymagpie_vllm_omni.cfg import validate_cfg_scale

    cfg_scale = validate_cfg_scale(cfg_scale)
    config = json.loads((model / "config.json").read_text())
    if not config.get("codec_encoder_bundled") or not config.get("condition_on_user_speech"):
        raise ValueError("longform requires a user-audio-capable checkpoint exported with --bundle-audio-encoders")
    if config.get("acoustic_predictor_type") != "acoustic_codes_predictor" or config["frame_stacking_factor"] != 1:
        raise ValueError("this longform recipe requires the v2 predictor and frame_stacking_factor=1")
    silence = config.get("codec_silence_codes")
    if not silence or len(silence) != config["num_audio_codebooks"]:
        raise ValueError("re-export the model to include its native codec_silence_codes")
    delay = int(config["streaming_speech_delay"])
    deploy = yaml.safe_load(base_config.read_text())
    if not deploy.get("async_chunk", False):
        raise ValueError("longform requires async_chunk=true for native codec warm-up")
    deploy["pipeline"] = "easymagpie_longform"
    deploy["dtype"] = "bfloat16"
    stage0 = next(stage for stage in deploy["stages"] if stage["stage_id"] == 0)
    stage0.update(
        dtype="bfloat16", max_num_seqs=1, max_model_len=4096, max_num_batched_tokens=4096, enforce_eager=True
    )
    stage0.setdefault("engine_extras", {})["worker_cls"] = "easymagpie_vllm_omni.runner.EasyMagpieLongformGPUARWorker"
    stage0.setdefault("hf_overrides", {}).update(
        architectures=["EasyMagpieLongformTTSForConditionalGeneration"],
        enable_previous_audio=True,
        native_v2_user_audio_prefill=True,
        easymagpie_audio_eos_policy="majority",
        easymagpie_cfg_scale=cfg_scale,
    )
    if cfg_scale > 1:
        stage0.update(max_num_seqs=2, async_scheduling=False, enable_chunked_prefill=False)
    stage1 = next(stage for stage in deploy["stages"] if stage["stage_id"] == 1)
    stage1.update(
        dtype="float32", max_num_seqs=1, max_model_len=4096, max_num_batched_tokens=4096, gpu_memory_utilization=0.15
    )
    stage1.setdefault("hf_overrides", {}).update(
        architectures=["EasyMagpieLongformCodecForConditionalGeneration"],
        prefix_silence_frames=delay,
        silence_codes=silence,
        include_terminal_eos_frame=True,
    )
    extra = deploy["connectors"]["connector_of_shared_memory"].setdefault("extra", {})
    extra.update(codec_warmup_frames=delay, codec_silence_codes=silence)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(deploy, sort_keys=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cfg-scale", type=float, default=2.5)
    args = parser.parse_args()
    prepare(args.model, args.base_config, args.out, args.cfg_scale)


if __name__ == "__main__":
    main()
