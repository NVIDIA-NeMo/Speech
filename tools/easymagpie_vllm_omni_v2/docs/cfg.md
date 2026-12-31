## EasyMagpieTTS — V2 classifier-free guidance (CFG)

For checkpoint conversion, serving-environment setup, and standard synthesis,
see the [main README](../README.md). This guide covers V2 CFG synthesis, cache
pairing, the compiled deployment profile, CUDA graphs, and validation.

### Shared default sampling and per-request fallback

V2 batches using acoustic temperature **0.7**, top-k **80**, and CFG scale
**2.5** (when CFG is enabled) select exactly
`min(80, vocabulary_size)` logits and draw one FP32 Gumbel tensor for the entire
frame before iterating through codebooks. Temperature division happens in the
selected logits' dtype. CFG uses the shared scalar 2.5 before sampling;
conditional-only rows bypass guidance. Both branches still consume the public
branch's sampled feedback.

The runner validates settings on the CPU during each request's preprocessing.
If any request in a batch uses another temperature, top-k, or enabled CFG scale,
the **entire batch** uses the existing per-request sampler and bypasses CUDA
graph replay for that forward. This includes greedy requests. The next batch
can return to the captured default path. Custom values remain supported, with
an eager-execution performance cost. Changing `cfg_scale` while CFG is disabled
does not affect dispatch or apply guidance.

The default path selects exactly k candidates; the per-request sampler includes
all logits tied at the cutoff. The paths also differ in sampling arithmetic and
RNG layout. Eager CFG samples logical prediction rows, while graph execution
samples a fixed physical shape, including private/padded rows, then shares owner
results and masks padding. Seeded audio can differ across samplers, execution
modes, and batch shapes.

### V2 CFG synthesis

[`deploy/easymagpie_cfg_async.yaml`](../deploy/easymagpie_cfg_async.yaml) adds guided synthesis
for known-speaker requests with complete text or bounded incremental text. It is the supported
CFG deployment profile: asynchronous Stage-0 scheduling, a compiled backbone, full decode
CUDA graphs, and an eager codec. It matches the standard `easymagpie.yaml` profile's configured
capacity for 32 logical CFG requests.
[`deploy/easymagpie_cfg.yaml`](../deploy/easymagpie_cfg.yaml) schedules one step at a time with the same
requests, settings, and limits. Use it for debugging; it is slower than the asynchronous profile.
Stage 0 has 64 physical slots because each guided request owns two histories; Stage 1 has
32 slots because only the public branch produces codec input. Guided and
conditional-only requests use the same explicit pipeline, with `use_cfg` selecting
whether the scheduler creates a private branch. Each guided request has separate backbone
attention, Mamba, and temporal acoustic-predictor cache state for its two branches.
Completion and cancellation free both histories.

The batching limits account for both physical CFG branches:

| Setting | Standard `easymagpie.yaml` | Synchronous CFG profile | Async CFG profile |
| --- | --- | --- | --- |
| Stage-0 `max_num_seqs` | 32 | 64 (32 guided logical requests) | 64 |
| Stage-0 `max_num_batched_tokens` | 4096 | 8192 (both branch spans) | 8192 |
| Stage-0 `max_model_len` | 4096 | 4096 per physical history | 4096 |
| Stage-1 `max_num_seqs` | 32 | 32 public streams | 32 |
| Stage-1 `max_num_batched_tokens` / `max_model_len` | 512 / 512 | 2048 / 2048 | 2048 / 2048 |
| Stage-0 async scheduling / chunked prefill | enabled / enabled | disabled / disabled | enabled / disabled |

The codec retains cumulative prompt history across chunks, so its 2048-position capacity must
cover the Stage-0 output bound. Unchunked scheduling also requires its per-step token budget to
be at least that history limit; copying the standard codec's 512-token budget would reject this
configuration. The unchunked CFG restriction remains in force. Thus sequence capacity
and the Stage-0 logical token budget match the baseline, while those execution/history requirements
remain explicit differences. Cache availability can reduce achieved admission.

Selecting the async profile enables both complete-text (HTTP) and incremental (WebSocket) input; no other
switch is needed. For an eager Stage 0, set `enforce_eager: true` and
`compilation_config: {mode: 0, cudagraph_mode: NONE}` on stage 0 of a copy of this profile.

Both CFG profiles require vLLM and vLLM-Omni 0.32.0 and two Stage-0 settings that a copied profile must keep:
`engine_extras.worker_cls: easymagpie_vllm_omni.runner.EasyMagpieGPUARWorker`, and the V1 model runner
(`VLLM_USE_V2_MODEL_RUNNER: "0"` in the async profile's stage `env`).

Raw reference/user audio, retained turns, chunked prefill, and prefix caching
remain unsupported in this CFG path.
Scale 1 numerical parity with conditional-only greedy inference is not established.

CFG requires a V2 checkpoint converted with
`cfg_context_embedding`, `cfg_unk_token_id`, and versioned `cfg_capability` metadata.
The embedding uses NeMo's one-token context CAS setting. Checkpoints without this
metadata support conditional synthesis but require reconversion for CFG. Missing
or malformed embedding weights fail loading when CFG capability is advertised.

For direct `AsyncOmni` calls, load plugins before constructing the engine so the
custom pipeline is registered when Omni resolves the deployment:

```python
from vllm.plugins import load_general_plugins
from vllm_omni import AsyncOmni

load_general_plugins()
omni = AsyncOmni(
    model="/path/to/reconverted_v2", deploy_config="tools/easymagpie_vllm_omni_v2/deploy/easymagpie_cfg_async.yaml"
)
# Add these to an ordinary complete-text known-speaker prompt's additional_information:
prompt["additional_information"].update(use_cfg=True, cfg_scale=2.5, temperature=0.7, top_k=80)
```

`use_cfg` is a strict boolean. `cfg_scale` must be finite; zero and one are valid.
The serving default is 2.5, matching NeMo's high-level inference default (the
low-level streaming API defaults to 1.0). Acoustic temperature is finite, with
values at or below zero selecting actual greedy argmax. `top_k` is a positive
integer. The default sampler selects exactly k logits; the per-request fallback retains
all logits tied at the kth cutoff. V2 acoustic sampling settings
belong to each request and do not affect the engine's dummy continue/stop sampler.

Both branches advance their own temporal caches. The unconditional branch uses
CFG_UNK across the full task/speaker/context span, zeros during target warmup,
and shared audio inputs during decode. Phonemes come from the conditional branch.
Each predictor block combines logits before sanitization and sampling, then feeds
the one sampled code into both branches. Only one logical code stream reaches the codec.
The CFG profile reserves 2048 positions for the codec's cumulative prompt history,
matching the Stage-0 generation budget. Keep those capacities aligned when raising
`max_tokens`; a small codec chunk size does not bound accumulated prompt history.

CPU tests cover export semantics, metadata/weight validation, branch inputs,
logit guidance, cutoff/greedy sampling, shared feedback, and engine bookkeeping.
They do not establish waveform quality, numerical cache parity, or measured CFG overhead.

### Precision shared with standard serving

The CFG profile uses the same precision settings as `deploy/easymagpie.yaml` and `deploy/easymagpie_lm.yaml`:

| Component | Deployment dtype |
| --- | --- |
| Stage-0 talker/backbone and acoustic predictor | `float16` |
| Stage-0 Mamba SSM cache | `float32` |
| Stage-1 codec (two-stage profiles) | `float32` |

Other cache dtype fields remain unspecified, matching the standard profiles and
inheriting the same runtime defaults. FP32 sampling/noise buffers and guidance
intermediate arithmetic remain intentional; model weights and embeddings follow
the configured model dtype. Integer code/index buffers and boolean masks retain
their existing types.

Checkpoint storage dtype is independent of serving dtype. A BF16 export is cast
to FP16 when loaded with the supplied profile. BF16 is not required for CFG or
CUDA graphs.

### Compiled backbone prefill and decode graphs

Both CFG profiles enable
`torch.compile` for the Nemotron-H backbone (`compilation_config.mode: 3`,
`VLLM_COMPILE`) and select `FULL_AND_PIECEWISE` CUDA graphs. They use the standard
non-CFG profile's backbone optimization policy with unchunked paired
scheduling and separate branch caches. During prefill, the outer
EasyMagpie logic and V2 acoustic-predictor cache advancement stay eager; eligible
backbone regions use piecewise graphs, with attention and Mamba operations outside
those graph regions. Decode retains full graph capture and the same persistent
pairing buffers. The codec remains eager FP32.

Fully eager Stage-0 execution remains supported by setting `enforce_eager: true`
and disabling backbone compilation (`compilation_config.mode: 0`) and CUDA graphs
(`compilation_config.cudagraph_mode: NONE`) in a deployment configuration. Decode-only
graph execution also remains supported with mode 0 and `FULL_DECODE_ONLY` when
`enforce_eager: false`. These execution options use the same CFG scheduler.
Custom sampling settings retain the automatic eager fallback described above.

The profile captures physical token counts up to 512, including both branches'
prefill spans, with padding to a configured capture size. Larger prefills use the
compiled backbone without CUDA graph replay. This capture limit is separate from
the request's output-token bound. Full decode capture covers physical batch sizes
through 64 rows, including both branches of all 32 guided logical requests.

```bash
EASYMAGPIE_DEPLOY_CONFIG=tools/easymagpie_vllm_omni_v2/deploy/easymagpie_cfg_async.yaml \
  bash tools/easymagpie_vllm_omni_v2/scripts/run_server.sh /path/to/converted_v2 8091
```

The runner stages owner/partner indices and padding masks into persistent GPU buffers
after request reordering. Captured predictor operations use fixed physical batch
shapes and copy the public sampled frame to both histories. Random draws are fresh
on replay, including draws for unused private/padded rows. Exact seeded sample
sequences and RNG advancement need not match compact eager CFG sampling.
Custom-settings batches retain tensor-valued greedy argmax semantics in the eager
fallback; the tensor sampler may consume unused random draws. CFG scale,
temperature, and top-k remain runtime tensor inputs for those batches.
Default-settings graphs capture the shared constants described above.

Check startup logs for actual graph capture; a successful server launch alone is
insufficient evidence of replay. Report compilation/capture startup costs separately
from warmed-up request timings.

Tests cover configuration guards, dispatch to piecewise prefill/full decode,
fallback beyond the capture range, and cache/graph contracts. CPU tests do not
establish actual GPU replay, waveform quality, or performance.

### HTTP and WebSocket CFG selection

Launch the server with a CFG deployment and a reconverted V2 checkpoint containing
registered speaker embeddings:

```bash
EASYMAGPIE_DEPLOY_CONFIG=tools/easymagpie_vllm_omni_v2/deploy/easymagpie_cfg_async.yaml \
  bash tools/easymagpie_vllm_omni_v2/scripts/run_server.sh /path/to/reconverted_v2 8091
```

The synchronous `deploy/easymagpie_cfg.yaml` accepts the same requests and settings; use it for debugging.

For complete text, send acoustic settings in `extra_params`:

```bash
curl http://localhost:8091/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello from the speech server.","voice":"test_voice_01","response_format":"wav",
       "extra_params":{"use_cfg":true,"cfg_scale":2.5,"temperature":0.7,"top_k":80}}' \
  --output speech.wav
```

For incremental text, connect to `ws://localhost:8091/v1/audio/speech/stream`
and send these JSON messages in order. Receive binary PCM audio concurrently
with sending text; completion is reported by `audio.done` and `session.done`.

```json
{"type":"session.config","voice":"test_voice_01","stream_audio":true,"response_format":"pcm","max_new_tokens":512,"extra_params":{"use_cfg":true,"cfg_scale":2.5,"temperature":0.7,"top_k":80}}
{"type":"input.text","text":"Hello from "}
{"type":"input.text","text":"the speech server."}
{"type":"input.done"}
```

CFG is opt-in: omitting `use_cfg` or setting it to `false` selects conditional-only
inference. Guidance defaults to 2.5, acoustic temperature to 0.7, and top-k to 80.
Settings use the same strict validation as direct backend requests: `use_cfg` must
be a boolean, scale and temperature must be finite numbers, and top-k must be a
positive integer. Nonpositive temperature selects greedy acoustic decoding; scales
zero and one are supported. These are acoustic settings, separate from the engine's
dummy-token sampling settings.

Guided requests require a CFG pipeline (`easymagpie_cfg_async` or `easymagpie_cfg`),
valid V2 capability metadata, and a registered speaker. Unsupported deployments,
older artifacts, and raw-reference CFG requests are rejected before generation.
Incremental sessions require registered speakers for conditional-only inference too.
On both CFG pipelines, `max_new_tokens` bounds the whole stream, including text warmup,
EOS, and acoustic tail, for guided and conditional requests. The bound must fit the
codec history capacity. A guided request whose two bounded histories can never fit the
whole Stage-0 cache together is rejected. A complete-text request whose prompt plus bound
exceeds Stage 0's `max_model_len` is accepted and ends by length at `max_model_len`, as in
the standard pipeline; incremental streams must fit it (see below). Settings are fixed for the session.

An incremental session ends when the model predicts the end of speech or the stream reaches its bound,
also before `input.done`. The server then completes the session; text still queued or sent later is not
synthesized. This applies to the standard pipeline too.

### Incremental text with paired V2 CFG

Use the direct `AsyncOmni.generate()` streaming-input API with the explicit
`easymagpie_cfg_async` pipeline (or the synchronous alternative `easymagpie_cfg`) and a
registered speaker. Speaker embeddings must be
prepared offline with the served checkpoint. HTTP/WebSocket clients can select CFG
through `extra_params` as described above.

[`EasyMagpieInputStream`](../easymagpie_vllm_omni/serving_stream.py) builds the input
iterator, buffers the initial text warmup, assigns absolute `text_token_start`
offsets, appends text EOS, and reserves the remaining budget for the acoustic tail.
Pass `use_cfg=True`, `cfg_scale=2.5`, `temperature=0.7`, `top_k=80`, and `speaker_id`
in its prefill prompt's `additional_information`. Size `prompt_token_ids` for the
registered speaker context **plus** `arch.text_prefill_num`, and pass that same
`text_prefill_num` to the input stream. Feed tokenizer IDs through `put_tokens()`
and call `finish()` when text is complete. For every engine output call
`stream.observe_output(output)` so the next text segment can resume. Run the input
producer and output consumer concurrently; abort the request on disconnect or error.

The stream's `max_new_tokens` becomes the immutable `max_stream_tokens` request
bound. It covers the sum of all segment generation limits, including warmup, text
EOS, and tail; it is not a per-chunk limit. The initial prompt plus that bound must
fit Stage 0's `max_model_len`, and the codec history must cover the bound (2048 in
both supplied CFG profiles). Text that leaves no room for EOS/tail is rejected. Use
the checkpoint's phoneme-BOS warmup; a too-short initial text input cannot start
generation. Requests keep their original CFG mode, scale, speaker, and acoustic
sampling settings throughout the stream.

Both physical histories pause and resume together, using separate engine-managed
cache blocks and one shared acoustic sample. A paused stream keeps the cache blocks of
the history it has computed so far, not a reservation for the rest of its bound, and
resumes before fresh admissions that may be waiting for blocks. A running stream can be
preempted like a complete-text request (see Mixed CFG/conditional admission); audio
already sent to the codec is not sent again. Exact duplicate text chunks are ignored; gaps, conflicts, partial overlaps,
and text after the acoustic tail are rejected. Only the public branch reaches the
codec and frontend. Text chunks belong to one synthesis request; retained dialogue
turns and request-time audio conditioning are outside this contract.

### Mixed CFG/conditional admission

The `easymagpie_cfg_async.yaml` deployment, like its synchronous alternative `easymagpie_cfg.yaml`,
supports mixed CFG/conditional traffic with 64 physical Stage-0 slots and 32 public Stage-1 slots. CFG consumes two physical
slots, conditional-only consumes one, and private branches never transfer codec
payloads. Set `use_cfg=False` for conditional-only direct requests or `use_cfg: false`
in HTTP/WebSocket `extra_params`.

The native codec scheduler bounds active streams by Stage 1's `max_num_seqs`
(or a smaller configured `active_stream_window`). Excess streams wait while
retaining their cached codec state; they must not re-enter as new requests and
replay cumulative frame placeholders against the latest chunk. Downstream
prewarm requests remain empty until their first acoustic payload arrives.
Client concurrency above the active capacity therefore includes queue wait.
The incremental segment watchdog allows 67 seconds, including queue wait;
client deadlines may expire sooner. An empty final input sentinel arriving after
stream cleanup is ignored, including its engine-injected `global_request_id` and
`omni_final_stage_id` routing metadata, so timeout cleanup cannot become a new synthesis request.
When its pending text queue fills, incremental input coalesces small token chunks
so WebSocket reads and heartbeat replies continue during engine queue wait.
The buffer retains capacity for eight 256-token chunks; excess pending input is
rejected with a generation error instead of blocking the receive loop.
`input.done` also completes without waiting for queue space. If the token queue is full,
completion is recorded separately and recognized after pending tokens drain; otherwise
a completion marker wakes a waiting consumer. This avoids hanging error/abort cleanup
when the Stage-0 consumer times out or exits while input is still queued.
Connector completion can arrive before the final downstream prewarm update. A
completed incremental stream ignores those late updates until its input iterator
closes, so a terminal prewarm cannot reopen it and block subsequent requests.
Cancellation also clears this pending terminal tracking.

`EasyMagpieCFGScheduler` admits logical units in FCFS order; the async profile's
`EasyMagpieCFGAsyncScheduler` extends it and keeps the same admission rules. A logical
unit is a guided pair (both physical branches) or one conditional-only request. Units are
scheduled as in standard vLLM, at unit granularity:

- **Admission by current need.** A unit is admitted when slots, the per-step token budget,
  and the cache blocks for its current history (its prompt, or its prompt plus generated
  tokens after preemption) are available. Both branches of a pair are admitted together or
  wait together. The output bound does not reserve cache in advance.
- **Per-step growth.** Running histories allocate cache blocks as they grow.
- **Preemption and recompute.** When the next step's growth does not fit the free cache,
  the newest running units are preempted whole, both branches of a pair together, so a pair
  is never split. Their blocks are freed and they wait at the head of the queue; nothing new
  is admitted in that step. A preempted unit is later recomputed from its prompt and the
  acoustic codes it has generated, which rebuilds the attention, Mamba, and acoustic-predictor
  state of both branches. Frames already sent to the codec are not sent again.

A guided pair whose two bounded histories can never fit the whole cache together is
rejected when it is added, because a pair is recomputed whole and could never finish.
Conditional-only requests follow the standard rules. Both branches run at aligned positions.
Preemption at an unexpected point (outside this whole-unit step) fails loudly instead of
splitting a pair.

Preemption occurs only under cache pressure. A 100-text comparison of forced-preemption outputs with
controls (Whisper CER per text) found no significant difference in eager or compiled mode. The standard
pipeline recomputes a preempted request the same way.

The mixed scheduler requires FCFS, Mamba cache mode `none`, and a token budget
covering every active physical decode sequence. Both profiles keep prefix caching and
chunked prefill disabled, including when CUDA graphs are enabled. The async profile schedules the
next step while the current one runs; the synchronous profile schedules one step at a time.
CPU tests use the real hybrid cache allocator to check pair isolation, independent stopping, queueing under pressure,
abort/late outputs, failure cleanup, and slot reuse. They also check multiple
guided pairs mixed with a conditional predictor row and private connector filtering.
Async scheduler tests also admit two guided pairs with a conditional request within the physical budget.

GPU validation with a reduced cache pool covered forced preemption, cache pressure,
mixed guided and conditional traffic, cancellation, and incremental streams, in eager and compiled
mode. Waveform parity across batch sizes requires separate validation.
