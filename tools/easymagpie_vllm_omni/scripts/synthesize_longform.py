# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Sentence-only continuation with a fresh vLLM request and previous_audio on every turn."""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import time
import uuid
from pathlib import Path
from types import SimpleNamespace


async def synthesize(args):
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ["EASYMAGPIE_ENABLE_LONGFORM"] = "1"
    import numpy as np
    import soundfile as sf
    import torch
    import vllm_plugin_easymagpie_omni
    import yaml

    vllm_plugin_easymagpie_omni.register()
    from easymagpie_vllm_omni.audio_output import extract_audio_from_stage_output
    from easymagpie_vllm_omni.easymagpie import EasyMagpieTTSForConditionalGeneration
    from easymagpie_vllm_omni.longform import build_longform_prompt, split_sentences
    from easymagpie_vllm_omni.longform_config import EasyMagpieLongformOmniArch as EasyMagpieOmniArch
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm_omni import AsyncOmni

    config = json.loads((args.model / "config.json").read_text())
    deploy = yaml.safe_load(args.deploy_config.read_text())
    if deploy.get("pipeline") != "easymagpie_longform":
        raise ValueError("Use prepare_longform_deployment.py to create a dedicated longform deployment")
    stage0 = next(stage for stage in deploy["stages"] if stage["stage_id"] == 0)
    stage1 = next(stage for stage in deploy["stages"] if stage["stage_id"] == 1)
    config.update(stage0.get("hf_overrides", {}))
    from easymagpie_vllm_omni.cfg import validate_cfg_scale

    cfg_scale = validate_cfg_scale(config.get("easymagpie_cfg_scale", 1.0))
    hf_config = SimpleNamespace(**config)
    arch = EasyMagpieOmniArch.from_hf_config(hf_config)
    arch.require_previous_audio_prefill()
    prefix = deploy["connectors"]["connector_of_shared_memory"]["extra"]
    codec_options = stage1.get("hf_overrides", {})
    if prefix.get("codec_warmup_frames") != codec_options.get("prefix_silence_frames"):
        raise ValueError("sender and decoder codec warm-up frame counts must match")
    if prefix.get("codec_silence_codes") != codec_options.get("silence_codes"):
        raise ValueError("sender and decoder codec silence codes must match")
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=True)
    saved = torch.load(
        args.model / "speaker_embeddings" / f"{args.speaker_id}.pt", map_location="cpu", weights_only=True
    )
    speaker = saved["speaker_encoding"] if isinstance(saved, dict) else saved
    conditioning_rows = EasyMagpieTTSForConditionalGeneration.estimate_prompt_len(
        speaker,
        tokenize=tokenizer.encode,
        context_text=f"[{args.language.upper()}]",
        has_task_embedding=arch.num_task_embeddings > 0,
    )
    sentences = split_sentences(args.text_file.read_text())
    if args.limit is not None:
        sentences = sentences[: args.limit]
    if not sentences:
        raise ValueError("The input contains no sentences")
    stop_id = EasyMagpieTTSForConditionalGeneration.audio_eos_stop_token_id(hf_config)
    sampling = [
        SamplingParams(
            temperature=0.0,
            max_tokens=args.max_tokens,
            detokenize=False,
            stop_token_ids=[stop_id],
            output_kind=RequestOutputKind.DELTA,
        ),
        SamplingParams(
            temperature=0.0,
            max_tokens=args.max_tokens + arch.streaming_speech_delay,
            detokenize=True,
            output_kind=RequestOutputKind.DELTA,
        ),
    ]
    silence = (np.zeros(round(0.4 * arch.codec_input_sample_rate), dtype=np.float32), arch.codec_input_sample_rate)
    args.out.mkdir(parents=True, exist_ok=True)
    engine = AsyncOmni(model=str(args.model), deploy_config=str(args.deploy_config), log_stats=False)
    previous_audio, sample_rate = None, None
    waves, turns, offset = [], [], 0
    try:
        for index, text in enumerate(sentences):
            prompt = build_longform_prompt(
                text,
                arch=arch,
                speaker_id=args.speaker_id,
                conditioning_rows=conditioning_rows,
                user_audio=silence,
                previous_audio=previous_audio,
                language=args.language,
                temperature=args.temperature,
                cfg_scale=cfg_scale,
            )
            request_id = f"longform-{index}-{uuid.uuid4().hex}"
            request_sampling = copy.deepcopy(sampling)
            if cfg_scale > 1:
                info = prompt["additional_information"]
                request_sampling[0].extra_args = {key: info[key] for key in ("cfg_scale", "cfg_role", "cfg_pair_id")}
            started = time.monotonic()
            chunks = []
            async for output in engine.generate(prompt, sampling_params_list=request_sampling, request_id=request_id):
                extracted = extract_audio_from_stage_output(output)
                if extracted is None:
                    continue
                chunk, rate = extracted
                if sample_rate is not None and sample_rate != rate:
                    raise RuntimeError("Codec sample rate changed between chunks or sentences")
                sample_rate = rate
                if np.asarray(chunk).size:
                    chunks.append(np.asarray(chunk))
            if not chunks:
                raise RuntimeError(f"Sentence {index} completed without audio")
            waveform = np.concatenate(chunks).astype(np.float32, copy=False)
            if waveform.ndim != 1 or not np.isfinite(waveform).all():
                raise RuntimeError(f"Sentence {index} produced invalid audio")
            if sample_rate != arch.codec_input_sample_rate:
                raise ValueError("This runner requires matching codec output/input rates for previous_audio")
            path = args.out / f"sentence_{index:03d}.wav"
            sf.write(path, waveform, sample_rate, subtype="PCM_16")
            turns.append(
                dict(
                    sentence=index,
                    text=text,
                    path=str(path),
                    request_id=request_id,
                    previous_audio_sentence=index - 1 if previous_audio is not None else None,
                    user_audio_seconds=0.4,
                    speaker_id=args.speaker_id,
                    language=args.language,
                    temperature=args.temperature,
                    cfg_scale=cfg_scale,
                    start_sample=offset,
                    num_samples=waveform.size,
                    seconds=waveform.size / sample_rate,
                    generation_seconds=time.monotonic() - started,
                )
            )
            offset += waveform.size
            previous_audio = (waveform, sample_rate)
            waves.append(waveform)
            (args.out / "progress.json").write_text(json.dumps(dict(completed=len(turns), total=len(sentences))))
            (args.out / "turns.json").write_text(json.dumps(dict(sample_rate=sample_rate, turns=turns), indent=2))
            print("LONGFORM_SENTENCE_DONE", json.dumps(turns[-1]), flush=True)
        sf.write(args.out / "joined.wav", np.concatenate(waves), sample_rate, subtype="PCM_16")
        (args.out / "progress.json").write_text(
            json.dumps(dict(complete=True, completed=len(turns), total=len(sentences)))
        )
        print("LONGFORM_COMPLETE", len(turns), offset / sample_rate, flush=True)
    finally:
        engine.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--deploy-config", type=Path, required=True)
    parser.add_argument("--text-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--speaker-id", default="megan")
    parser.add_argument("--language", default="en")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-tokens", type=int, default=2250)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    asyncio.run(synthesize(args))


if __name__ == "__main__":
    main()
