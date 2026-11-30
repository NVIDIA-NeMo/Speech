# Performance options for vLLM / vLLM-Omni 0.26

The optimization paths below are optional. Their defaults remain disabled. Use the
matching `vllm==0.26.0` and `vllm-omni==0.26.0` runtime, and apply the bundled hooks
with that environment's Python **before starting workers**:

```bash
cd tools/easymagpie_vllm_omni
python scripts/apply_runtime_patches.py --check
python scripts/apply_runtime_patches.py
python scripts/apply_runtime_patches.py --verify
```

The installer checks package versions and source hashes. Reinstalling or upgrading
the runtime requires checking the bundle again. Keep the codec stage in **FP32**;
the deployment configuration documents audible artifacts with FP16 codec decoding.

## Compare the optional paths

Both arms should use the same converted checkpoint, GPU, deployment YAML, engine
seed, sampling settings, speaker, input order, request limits, and warmup policy.
Keep concurrency and codec chunks identical. Use `codec_startup_chunk_frames: [2, 6]`
and `codec_chunk_frames: 8` in both arms when comparing the new deployment defaults.
The shipped benchmark clients do not expose a request-level `--seed` option;
identical engine seeds still do not guarantee identical stochastic outputs when
scheduling changes. Repeat paired runs and compare generated audio lengths too.
The clients also sample input rows randomly; use a single-row input file or a
deterministic driver when exact input parity is required.

Start the baseline server with these options disabled, using a deployment YAML
whose capacity and seed are fixed for both arms:

```bash
EASYMAGPIE_DEPLOY_CONFIG=/path/to/paired.yaml \
EASYMAGPIE_BATCHED_DECODE_PREPARE=0 \
EASYMAGPIE_COMPLETE_DECODE_PREPROCESS=0 \
EASYMAGPIE_SENDER_FASTPATH=0 \
EASYMAGPIE_VLLM_CODEC_UNIFORM_GROUPS=0 \
EASYMAGPIE_VLLM_CODEC_CHANNELS_LAST=0 \
EASYMAGPIE_PHASE_ADMISSION=0 \
EASYMAGPIE_ADMISSION_DECODE_FENCE=0 \
EASYMAGPIE_VLLM_CODEC_CUDA_GRAPHS=0 \
EASYMAGPIE_MAMBA_PREFILL_ISLANDS=0 \
bash scripts/run_server.sh /path/to/converted_model 8091
```

Run the client in another terminal. Stop the server after the baseline measurements,
then restart with the same command/configuration and the following opt-ins set to
`1`: `EASYMAGPIE_BATCHED_DECODE_PREPARE`, `EASYMAGPIE_COMPLETE_DECODE_PREPROCESS`,
`EASYMAGPIE_SENDER_FASTPATH`, `EASYMAGPIE_VLLM_CODEC_UNIFORM_GROUPS`, and
`EASYMAGPIE_VLLM_CODEC_CHANNELS_LAST`. Keep the graph and admission options disabled
for this first comparison. `EASYMAGPIE_CODEC_RELEASE_CACHE=1` optionally releases
unused allocator memory after codec startup profiling; apply the same policy to
both arms when comparing steady-state latency.

Run the same client commands for each arm, changing only the result directory.
Set the HTTP client sample rate to `output_sample_rate` from the converted
`codec/config.json`; otherwise its PCM duration and saved WAV header will be wrong.
The incremental client reads the sample rate from server metadata.

```bash
# Example for a codec with 32 kHz output.
CODEC_OUTPUT_SAMPLE_RATE=32000
python scripts/benchmark_server.py --text-file /path/to/texts.tsv \
    --url http://localhost:8091 --speaker-id eng -n 128 -c 1 32 \
    --max-new-tokens 2048 --sample-rate "$CODEC_OUTPUT_SAMPLE_RATE" \
    --output-dir /path/to/results/baseline

python scripts/benchmark_incremental_server.py --model /path/to/converted_model \
    --text-file /path/to/texts.tsv --url http://localhost:8091 --speaker-id eng \
    --tokens-per-chunk 5 --send-delay-ms 80 -n 128 -c 1 32 \
    --max-new-tokens 2048 --output-dir /path/to/results/baseline_incremental
```

The clients warm up by default. Use the same warmup and input pacing for the
optimized arm. Report TTFA, total latency, throughput, playback gaps, failures, and
audio duration, with multiple runs. Inspect waveforms and CER separately. A kernel
or scheduling speedup alone does not establish preserved speech quality.
The LM-only `benchmark_model.py` assumes 25 frames/s when estimating audio time;
use actual PCM duration for RTF comparisons with 12.5-frame/s checkpoints.

Changing startup chunks from `[6, 6]` to `[2, 6]` removes four frames of initial
buffering: **320 ms at 12.5 frames/s**. Measure that TTFA change separately from
compute improvements. These paired commands compare optional paths within the
0.26 runtime; a comparison with an older runtime needs its own matched environment.

## Dependencies and fallbacks

| Option | Scope and limits |
| --- | --- |
| `EASYMAGPIE_BATCHED_DECODE_PREPARE=1` | Batches eligible single-token decode updates. Requires at least two eligible rows. Timestamp requests, user-audio-prefilled rows, incoming nested metadata, and incompatible feedback use the existing per-request path. |
| `EASYMAGPIE_COMPLETE_DECODE_PREPROCESS=1` | Requires batched preparation and the bundled preprocessing runtime hook. Finishes only wholly prepared, pure single-token decode batches; mixed or incomplete batches fall back. |
| `EASYMAGPIE_SENDER_FASTPATH=1` | Caches connector configuration and avoids redundant CPU conversions. Set before importing worker modules. |
| `EASYMAGPIE_VLLM_CODEC_UNIFORM_GROUPS=1` | Groups mixed chunk lengths without padding, preserving request order and state-page routing. Unsupported metadata falls back to the packed codec. |
| `EASYMAGPIE_VLLM_CODEC_CHANNELS_LAST=1` | Uses channels-last codec convolution layout. Validate waveform tolerances on the target GPU. |
| `EASYMAGPIE_PHASE_ADMISSION=1` | Requires the bundled scheduler hooks. Separates eligible talker prefill/decode phases; unsupported speculation, parallelism, connectors, or stages retain the parent scheduling policy. |
| `EASYMAGPIE_ADMISSION_DECODE_FENCE=1` | Requires phase admission. Protects up to `EASYMAGPIE_ADMISSION_DECODE_FENCE_STEPS` successful decode schedules (default 4) after a qualifying cold prefill. `EASYMAGPIE_ADMISSION_COLD_PROMPT_TOKENS=0` accepts any fully scheduled cold-prompt length; the default is 71. |

Inspect preparation hit/decline counts and scheduler/graph status to confirm a
benchmark actually uses a path. Test timestamp and user-audio requests separately:
the batched preprocessing path intentionally excludes them. Segment stop/resume,
final empty chunks, cancellation, and mixed-length codec batches also need checking
before using an optimized deployment.
Keep `EASYMAGPIE_SEGMENT_STOP_CORRECTION=auto` for runtime-aware stop handling;
forcing the older correction on 0.26 can roll a stopped request back twice.

## Experimental CUDA graphs

Codec CUDA graphs were introduced without a measured speedup claim. They require
their own GPU timing and state/output equivalence checks. Enable uniform groups as
well: without that dispatch path, codec forward does not use the graph manager.
For a deployment with at most 64 streams, this covers the startup and steady chunks:

```bash
export EASYMAGPIE_VLLM_CODEC_UNIFORM_GROUPS=1
export EASYMAGPIE_VLLM_CODEC_CUDA_GRAPHS=1
export EASYMAGPIE_VLLM_CODEC_GRAPH_MAX_BATCH=64
export EASYMAGPIE_VLLM_CODEC_GRAPH_FRAMES=1,2,6,8
```

The state cache must have enough pages. These 256 shapes fit the default
`EASYMAGPIE_VLLM_CODEC_GRAPH_MAX_ENTRIES=256` limit; unwarmed or unsupported shapes
use eager execution. The worker's default
warmup covers only batches 1–32 and frame counts `1,6,8`, so it misses the two-frame
startup chunk and larger batches. Captures finish before service and preserve cache
pages; benchmark graph replays after warmup, including interleaved requests.

`EASYMAGPIE_MAMBA_PREFILL_ISLANDS=1` is a separate, tightly constrained experiment:
14 Mamba layers, pinned runtime source hashes, no prefix caching/speculation, and
tensor/pipeline/data parallel sizes of one. Startup captures batches 1–8 at exactly
`EASYMAGPIE_PREFILL_ISLAND_TOKENS` tokens (default 71). Measure the actual cold
prompt lengths for the checkpoint/voices before setting this; V2 can use 36, but
other lengths fall back. Unsupported startup contracts raise an error. Validate
cache restoration, replay counts, and speech output before enabling this option.
The additional `EASYMAGPIE_VLLM_CODEC_SHARED_METADATA_GUARD` and
`EASYMAGPIE_MAMBA_STATIC_PREFILL_METADATA` opt-ins reduce metadata work; keep them
disabled until their aliasing/routing contracts have been checked on the runtime
being benchmarked.
