# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Sentence continuation using finalized predicted codes, text and phonemes."""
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

from easymagpie_vllm_omni.compat_latest import install_omni_runtime_hooks, install_protocol_aliases
from easymagpie_vllm_omni.serving_defaults import configure_supported_runtime

# Spawn re-imports this module before unpickling Omni's worker targets. The
# supported CLI uses the same order; initializing only inside synthesize()
# leaves child processes without the release-pair compatibility bridge.
configure_supported_runtime()
install_protocol_aliases()
install_omni_runtime_hooks()


async def synthesize(args):
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    if args.history_mode == 'waveform':
        os.environ['EASYMAGPIE_ENABLE_LONGFORM'] = '1'
    else:
        # This historical switch installs process-wide paired-CFG hooks. The
        # predicted-code route is unguided and needs only the model override.
        os.environ.pop('EASYMAGPIE_ENABLE_LONGFORM', None)
    import numpy as np
    import soundfile as sf
    import torch
    import vllm_plugin_easymagpie_omni
    import yaml

    configure_supported_runtime(['--deploy-config', str(args.deploy_config)])
    vllm_plugin_easymagpie_omni.register()
    from easymagpie_vllm_omni.audio_output import extract_audio_from_stage_output
    from easymagpie_vllm_omni.config import EasyMagpieOmniArch
    from easymagpie_vllm_omni.easymagpie import EasyMagpieTTSForConditionalGeneration
    from easymagpie_vllm_omni.generation_state import GenerationStateCollector
    from easymagpie_vllm_omni.longform import build_turn_prompt, split_sentences
    from easymagpie_vllm_omni.timestamps import StreamingAlignmentDecoder, unpack_alignment_packets
    from easymagpie_vllm_omni.tokenizer import EasyMagpieTextTokenizer
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm_omni import AsyncOmni

    config = json.loads((args.model / "config.json").read_text())
    deploy = yaml.safe_load(args.deploy_config.read_text())
    if deploy.get("pipeline") != "easymagpie":
        raise ValueError("Use prepare_longform_deployment.py to create a dedicated longform deployment")
    stage0 = next(stage for stage in deploy["stages"] if stage["stage_id"] == 0)
    stage1 = next(stage for stage in deploy["stages"] if stage["stage_id"] == 1)
    config.update(stage0.get("hf_overrides", {}))
    from easymagpie_vllm_omni.cfg import validate_cfg_scale

    cfg_scale = validate_cfg_scale(config.get("easymagpie_cfg_scale", 1.0))
    hf_config = SimpleNamespace(**config)
    arch = EasyMagpieOmniArch.from_hf_config(hf_config)
    predicted_history = args.history_mode == 'predicted'
    if predicted_history:
        arch.require_native_history_prefill()
        if cfg_scale != 1.0:
            raise ValueError('Predicted-code continuation requires CFG off')
    else:
        arch.require_previous_audio_prefill()
    if args.timestamps and not config.get('easymagpie_timestamps'):
        raise ValueError('--timestamps requires a timestamp-enabled deployment')
    prefix = deploy["connectors"]["connector_of_shared_memory"]["extra"]
    codec_options = stage1.get("hf_overrides", {})
    if prefix.get("codec_warmup_frames") != codec_options.get("prefix_silence_frames"):
        raise ValueError("sender and decoder codec warm-up frame counts must match")
    if prefix.get("codec_silence_codes") != codec_options.get("silence_codes"):
        raise ValueError("sender and decoder codec silence codes must match")
    codec_config = json.loads((args.model / 'codec_native' / 'config.json').read_text())
    output_sample_rate = int(codec_config['output_sample_rate'])
    tokenizer = EasyMagpieTextTokenizer.from_pretrained(args.model)
    saved = torch.load(
        args.model / "speaker_embeddings" / f"{args.speaker_id}.pt", map_location="cpu", weights_only=True
    )
    speaker = saved["speaker_encoding"] if isinstance(saved, dict) else saved
    conditioning_rows = EasyMagpieTTSForConditionalGeneration.estimate_prompt_len(
        speaker,
        tokenize=tokenizer.encode_context,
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
    engine = AsyncOmni(
        model=str(args.model),
        deploy_config=str(args.deploy_config),
        log_stats=False,
        stage_init_timeout=args.stage_init_timeout,
        init_timeout=2 * args.stage_init_timeout + 60,
    )
    previous_audio, previous_state, previous_sentence, sample_rate = None, None, None, output_sample_rate
    waves, turns, offset = [], [], 0
    try:
        for index, text in enumerate(sentences):
            history = {}
            if predicted_history and previous_state is not None:
                history = dict(
                    previous_audio_tokens=previous_state['audio_codes'],
                    previous_text=previous_state['text'],
                    previous_phoneme_tokens=previous_state['phoneme_tokens'],
                )
            elif not predicted_history:
                history = dict(user_audio=silence, previous_audio=previous_audio)
            prompt = build_turn_prompt(
                text,
                arch=arch,
                speaker_id=args.speaker_id,
                conditioning_rows=conditioning_rows,
                language=args.language,
                temperature=args.temperature,
                top_k=args.top_k,
                cfg_scale=cfg_scale,
                return_generation_state=predicted_history,
                codec_context='previous_current' if predicted_history else None,
                **history,
            )
            if args.timestamps:
                prompt['additional_information']['return_timestamps'] = True
            request_id = f"longform-{index}-{uuid.uuid4().hex}"
            request_sampling = copy.deepcopy(sampling)
            if cfg_scale > 1:
                info = prompt["additional_information"]
                request_sampling[0].extra_args = {key: info[key] for key in ("cfg_scale", "cfg_role", "cfg_pair_id")}
            started = time.monotonic()
            chunks = []
            state = (
                GenerationStateCollector(
                    codebook_size=arch.codebook_size,
                    phoneme_eos_id=arch.phoneme_eos_id,
                    phoneme_bos_id=arch.phoneme_bos_id,
                    phoneme_pad_id=arch.phoneme_pad_id,
                )
                if predicted_history
                else None
            )
            alignment = (
                StreamingAlignmentDecoder(args.model, tokenizer=tokenizer, text=text) if args.timestamps else None
            )
            async for output in engine.generate(prompt, sampling_params_list=request_sampling, request_id=request_id):
                # Stage-0 predictions can arrive without a Stage-1 waveform.
                # Consume both streams independently; never re-encode a WAV.
                if state is not None:
                    state.update(output)
                if alignment is not None:
                    for packet in unpack_alignment_packets(output):
                        alignment.update(packet)
                extracted = extract_audio_from_stage_output(output)
                if extracted is None:
                    continue
                chunk, rate = extracted
                if sample_rate is not None and sample_rate != rate:
                    raise RuntimeError("Codec sample rate changed between chunks or sentences")
                sample_rate = rate
                if np.asarray(chunk).size:
                    chunks.append(np.asarray(chunk))
            finalized = state.finalize(text) if state is not None else None
            if not chunks and not predicted_history:
                raise RuntimeError(f"Sentence {index} completed without audio")
            waveform = (
                np.concatenate(chunks).astype(np.float32, copy=False) if chunks else np.empty(0, dtype=np.float32)
            )
            if waveform.ndim != 1 or not np.isfinite(waveform).all():
                raise RuntimeError(f"Sentence {index} produced invalid audio")
            if not predicted_history and sample_rate != arch.codec_input_sample_rate:
                raise ValueError("This runner requires matching codec output/input rates for previous_audio")
            path = args.out / f"sentence_{index:03d}.wav"
            sf.write(path, waveform, sample_rate, subtype="PCM_16")
            turns.append(
                dict(
                    sentence=index,
                    text=text,
                    path=str(path),
                    request_id=request_id,
                    previous_audio_sentence=previous_sentence,
                    user_audio_seconds=0.4 if previous_state is not None or not predicted_history else 0.0,
                    history_mode=args.history_mode,
                    history_audio_token_source='predicted' if predicted_history else 'waveform_reencoded',
                    history_codec_reencoding_performed=not predicted_history and previous_audio is not None,
                    codec_context='previous_current' if predicted_history else 'legacy',
                    speaker_id=args.speaker_id,
                    language=args.language,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    cfg_scale=cfg_scale,
                    start_sample=offset,
                    num_samples=waveform.size,
                    seconds=waveform.size / sample_rate,
                    generation_seconds=time.monotonic() - started,
                    stop_reason=finalized['stop_reason'] if finalized else None,
                    missing_eos=not finalized['audio_eos'] if finalized else None,
                    empty=not bool(waveform.size),
                )
            )
            offset += waveform.size
            if finalized is not None:
                (args.out / f'state_{index:03d}.json').write_text(json.dumps(finalized), encoding='utf-8')
                # A time limit does not discard the turn. Retain its finalized
                # speech and insert the normal historical EOS on next prefill.
                # An empty prediction keeps the last nonempty context.
                if finalized['audio_codes']:
                    previous_state, previous_sentence = finalized, index
            else:
                previous_audio, previous_sentence = (waveform, sample_rate), index
            if alignment is not None:
                aligned = alignment.finalize(waveform.size / sample_rate)
                (args.out / f'alignment_{index:03d}.json').write_text(json.dumps(aligned), encoding='utf-8')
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
    parser.add_argument('--top-k', type=int, default=80)
    parser.add_argument('--history-mode', choices=['predicted', 'waveform'], default='predicted')
    parser.add_argument('--timestamps', action='store_true')
    parser.add_argument('--stage-init-timeout', type=int, default=1800, help='Per-stage startup deadline in seconds')
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-tokens", type=int, default=2250)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.top_k < 1 or args.max_tokens < 1 or args.stage_init_timeout < 1:
        parser.error('--top-k, --max-tokens and --stage-init-timeout must be positive')
    asyncio.run(synthesize(args))


if __name__ == "__main__":
    main()
