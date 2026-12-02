# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Run ordinary known-speaker synthesis before testing continuation changes."""
from __future__ import annotations

import argparse
import asyncio
import copy
import importlib.metadata
import json
import os
import time
import uuid
from pathlib import Path


def build_prompt(text: str, speaker_id: str, language: str, prompt_len: int) -> dict:
    """Use the existing single-turn protocol, with explicit language conditioning."""
    if not text.strip() or not speaker_id.strip() or not language.strip():
        raise ValueError("text, speaker_id and language must be non-empty")
    if prompt_len <= 0:
        raise ValueError("prompt_len must be positive")
    return {
        "prompt_token_ids": [0] * prompt_len,
        "additional_information": {
            "context_text": f"[{language.upper()}]",
            "text": text,
            "temperature": 0.7,
            "top_k": 80,
            "speaker_id": speaker_id,
        },
    }


async def synthesize(args):
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    import numpy as np
    import soundfile as sf
    import vllm_plugin_easymagpie_omni

    vllm_plugin_easymagpie_omni.register()
    from easymagpie_vllm_omni.audio_output import extract_audio_from_stage_output
    from easymagpie_vllm_omni.easymagpie import EasyMagpieTTSForConditionalGeneration
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm_omni import AsyncOmni

    versions = {name: importlib.metadata.version(name) for name in ("vllm", "vllm-omni")}
    if any(version != "0.26.0" for version in versions.values()):
        raise RuntimeError(f"Expected the pinned vLLM 0.26.0 stack, received {versions}")
    config = json.loads((args.model / "config.json").read_text())
    config_type = type("EasyMagpieConfig", (), config)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=True)
    prompt_len = EasyMagpieTTSForConditionalGeneration.get_prompt_len(
        args.speaker_id, str(args.model), tokenize=lambda text: tokenizer.encode(text)
    )
    prompt = build_prompt(args.text, args.speaker_id, args.language, prompt_len)
    stop_id = EasyMagpieTTSForConditionalGeneration.audio_eos_stop_token_id(config_type)
    lm_sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        detokenize=False,
        ignore_eos=False,
        stop_token_ids=[stop_id],
        output_kind=RequestOutputKind.DELTA,
    )
    codec_sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        detokenize=True,
        output_kind=RequestOutputKind.DELTA,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    engine = AsyncOmni(model=str(args.model), deploy_config=str(args.deploy_config), log_stats=False)
    report = dict(versions=versions, engine_load_seconds=time.monotonic() - started, prompt=prompt, outputs=[])
    try:
        for index in range(args.repeat):
            chunks, sample_rate = [], None
            started = time.monotonic()
            async for output in engine.generate(
                copy.deepcopy(prompt),
                sampling_params_list=[lm_sampling, codec_sampling],
                request_id=f"single-turn-baseline-{uuid.uuid4().hex}",
            ):
                extracted = extract_audio_from_stage_output(output)
                if extracted is None:
                    continue
                chunk, rate = extracted
                if sample_rate is not None and rate != sample_rate:
                    raise RuntimeError("Codec sample rate changed within a request")
                sample_rate = rate
                chunks.append(np.asarray(chunk))
            elapsed = time.monotonic() - started
            if not chunks:
                raise RuntimeError("Single-turn synthesis completed without audio")
            audio = np.concatenate(chunks)
            if audio.ndim != 1 or audio.size == 0 or not np.isfinite(audio).all():
                raise RuntimeError("Single-turn synthesis produced invalid audio")
            path = args.out / f"single_turn_{index}.wav"
            sf.write(path, audio, sample_rate, subtype="PCM_16")
            seconds = audio.size / sample_rate
            item = dict(path=str(path), seconds=seconds, generation_seconds=elapsed, rtf=elapsed / seconds)
            report["outputs"].append(item)
            (args.out / "single_turn_report.json").write_text(json.dumps(report, indent=2))
            print("SINGLE_TURN_COMPLETE", json.dumps(item), flush=True)
    finally:
        engine.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--deploy-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--speaker-id", default="megan")
    parser.add_argument("--language", default="en")
    parser.add_argument("--text", default="Hello, this is a regular single-turn speech synthesis test.")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--repeat", type=int, default=2)
    args = parser.parse_args()
    if args.repeat < 1 or args.max_tokens < 1:
        parser.error("--repeat and --max-tokens must be positive")
    asyncio.run(synthesize(args))


if __name__ == "__main__":
    main()
