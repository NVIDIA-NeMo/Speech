# V2 streaming attention timestamps

On vLLM 0.35.0 / vLLM-Omni 0.34.0, the native CLI and standard launcher now
default to the fused chunk readout and foreground CPU original-score lattice.
See [the default serving configuration](#default-serving-configuration) and
[chunk extraction details](CHUNK_TIMESTAMPS.md). Older runtimes retain their
explicit legacy entry point. Client timestamp options and schemas are unchanged.

The per-request timestamp API follows NeMo's `AttentionTimestampTracker`, applies the same
causal monotonic decoder, and preserves missing/forced/provisional states.
The acoustic predictor's separate attention layers do not participate.

V2 checkpoints trained with `use_attention_readout=true` export their trained
readout. Timestamp recording automatically uses it, including `causal_encoder`,
context-text conditioning and composed phoneme paths across backbone heads.
Checkpoints without a trained readout use the selected native attention head
(by default, head zero in the middle full-attention layer of the main backbone).
The observer does not modify attention outputs, weights or the acoustic sampler.
Without the opt-in, no attention observations are collected or emitted.
The original model forward and CUDA-graph settings are preserved. Request
bookkeeping and posterior extraction run in the output hook after graph replay.

## Export and enable

Use the regular `scripts/convert_to_vllm.py` export command. V2 exports now
include a SHA256-checked copy of NeMo's standalone alignment runtime and its
settings. Trained readouts also include `attention_readout.safetensors`, its
SHA256 and constructor configuration. These small weights load strictly in
FP32 while the TTS model retains its configured serving precision. Serving
does not import the NeMo package or load the ASR teacher.

Add this field to **stage 0** of the regular deployment YAML:

```yaml
hf_overrides:
  easymagpie_timestamps: true
```

Keep any existing `hf_overrides` fields. Use tensor/pipeline parallel size one
and prefix caching disabled. The existing endpoints support a known speaker
and one spoken response per request; text may arrive incrementally. The trained
readout observes conditional requests when using the existing paired CFG path.
It does not change the configured CFG scale or acoustic sampling. Attended-value
readout adapters are currently unsupported.

For the `causal_encoder_l2_k3_r4` experiment, the readout combines all backbone
heads with four composition routes. Its two kernel-three causal layers consume
the current and four preceding physical decoder positions without future audio.
Context-text pooling excludes speaker/task rows. Consumed phoneme positions and
pre-audio text warmup are observed before audio timestamp packets are emitted.
Each request owns its key history, composition cache and encoder cache; completion
or cancellation releases them. Their memory grows with sequence length and
concurrency; account for this when selecting `max_model_len` and `max_num_seqs`.
The original selected-head observer is retained
for exports without readout weights.

## Complete-text request, streaming response

```bash
curl -N http://127.0.0.1:8091/v1/audio/speech/alignments \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello, how are you?","voice":"eng","response_format":"pcm",
       "extra_params":{"temperature":0.7,"top_k":80}}'
```

The response is `application/x-ndjson`:

- `speech.start` identifies the stream.
- `alignment.delta` publishes observed frame records, native span events and
  changed `token_timestamps` / `character_timestamps` dictionaries.
- `audio.chunk` carries base64 PCM16, its sample rate, and its sample offset.
- `alignment.done` contains complete token/character dictionaries, word spans
  and the frame trace. Input tokens lacking evidence keep null boundaries.
- `speech.done` closes the response. A `type=error` event means the request failed.

The regular audio endpoint's default byte response is unchanged.

For sentence continuation, the same endpoints accept `previous_text`,
`previous_audio_tokens` (finalized predicted speech frames by codebooks), and
`previous_phoneme_tokens` together in `extra_params`. Use an opt-in native
continuation deployment and `codec_context: "previous_current"`. Omit history
on the first request. `return_generation_state: true` adds one final
`generation.state` event with this request's speech codes, actual predicted
phonemes and stop reason; pass that state to the next request without waveform
re-encoding. `/v1/audio/speech` also supports this NDJSON state option without
timestamps. These options do not change its default binary response.

The observer registers only current text positions after historical prefill,
while retaining attention to historical keys in the posterior denominator.
Current-sentence PCM and timestamps restart at zero. The codec's warmup and
previous-sentence prefix, and the terminal speech EOS control event, do not
advance that clock. The same rule applies to fused chunk timestamps. See the
[continuation recipe](README.md#sentence-by-sentence-continuation-v2-opt-in).
This state-return option is available through HTTP and direct Omni calls;
the existing incremental WebSocket protocol is unchanged.

## Incremental WebSocket

Use the existing `/v1/audio/speech/stream` protocol with
`word_timestamps=true` in session configuration. Binary messages remain PCM;
JSON `alignment.delta` messages arrive during generation, followed by
`alignment.done`. Ordinary text may be split across messages. When using
pronunciation-control markers with character timestamps, send each complete
marked span in one `input.text` message. Raw `input.tokens` always retain token
identity; character offsets remain null if the decoded text cannot reproduce
the supplied tokenization losslessly.
The streaming adapter records its initial context length so vLLM-Omni 0.24's
synthetic one-token resume prompts retain the autoregressive decode state.
Runtimes with native terminal-stage tracking retain that lifecycle so input
completion waits for downstream audio; the legacy immediate-close bridge is
only installed on older runtimes.

## Dictionary and clock conventions

`token_timestamps` is keyed by **input-token occurrence index**, not by token ID:
repeated IDs must not overwrite each other. Each record includes `token_id`,
`decoded`, `frame_step`, `frame_end_exclusive`, `time_seconds`, `start`, `end`,
confidence and status. Frame steps count stacked decoder audio observations;
`codec_frame_start/end` in the trace refer to unstacked codec frames. Times are
relative to the first generated audio sample; context and speech-delay warmup
are excluded.

`character_timestamps` uses Unicode character indices and records the character,
its contributing token indices/IDs and its audio interval. Byte-level tokens
that share a Unicode character are retained. **Characters inherit their token
intervals**; this does not estimate independent boundaries inside a BPE token.
Word spans group these character intervals for players and subtitles.

The codec configuration determines resolution. For example, a 12.5 Hz V2 codec
with frame stacking one yields one 80 ms frame per decoder step. These are
attention estimates, not measured ground-truth phonetic boundaries. Forced approximations have zero confidence;
missing evidence has null times. Network arrival time differs from the audio
timeline; use the supplied times to synchronize playback.
The native progress fallback may subdivide one observed frame among crossed
tokens. Those subframe boundaries are forced estimates with zero confidence,
not additional temporal precision. A diffuse attention head can make the
causal decoder stall and then jump; matching NeMo's tracker does not establish
ground-truth word timing. `tracker_settings` records the exact native policy.

For diagnostics, set `extra_params.timestamp_debug=true` on the aligned HTTP
request. Each delta then includes its raw `attention_observation`, allowing an
independent replay through NeMo's tracker without regenerating audio. This is
off by default because posterior arrays increase response size.

## Offline AsyncOmni clients

Stage 0 exposes compact raw observation tensors under `alignment`. Use
`unpack_alignment_packets(output)` and `StreamingAlignmentDecoder.update(...)`
to produce the same online dictionaries. Initialize the decoder with the
converted model path, `EasyMagpieTextTokenizer`, and the supplied text; call
`finalize(audio_duration_seconds)` after consuming audio. Use DELTA output mode
to drain observations instead of retransmitting accumulated history.

The export bundles the exact native path decoder. The selected-head observer
retains that head's key history; the trained readout retains grouped keys from
each backbone attention layer and computes its native alignment evidence in
bounded query chunks. Text-key probabilities preserve their nontext/blank mass.
Readout packets identify `source=attention_readout`, participating backbone
blocks and readout type. The same online token/frame/character interfaces apply.

## Fused GPU readout with the original-score CPU lattice

The fused path supports vLLM **0.35.0** with vLLM-Omni **0.34.0**. Use that
runtime pair in a separate serving environment, install this package with
`python -m pip install -e tools/easymagpie_vllm_omni`, and start it through the
new launcher below. The older 0.26 runtime-patch installer is only for the
legacy launcher; do not apply those patches to the 0.35/0.34 runtime.

Export the trained causal-encoder readout using the existing converter. In the
converted model's `config.json`, select `"timestamp_decoder": "lattice_original_scores"`.
The export must contain `attention_readout_config`, the readout safetensors,
and the bundled NeMo timestamp runtime. The launcher checks these requirements
without changing the model directory.

```bash
bash tools/easymagpie_vllm_omni/scripts/run_server_fused_timestamps.sh /path/to/converted_model 8091
```

This launcher selects the native **CPU** original-score lattice, fused GPU
readout and batched key-history copy, and the existing timestamp API. It keeps
WebSocket compression enabled at its default level. It uses the dedicated
`deploy/easymagpie_fused_timestamps.yaml`: 32 active sequences, BF16 backbone,
FP32 readout/codec, startup chunks of **6, 6** codec frames, then **8** frames.
The model's five-step speech delay remains unchanged. Select GPU zero by
setting `CUDA_VISIBLE_DEVICES=0`, or supply the desired device visibility
before starting the launcher. Request timestamps through the existing
`word_timestamps=true` WebSocket session configuration.

For supported cohorts of four or more, seven GPU kernels compute all-head
attention evidence and composed routes across the current cohort, sharing one
metadata upload. Another kernel copies the current forward's key rows across
requests and the three attention layers. Smaller or unsupported cohorts retain
the original graph/copy path. All causal keys, heads, learned encoder operations,
weights and per-request histories are retained; sampling and codec generation
are unchanged. No waiting is added to fill a batch.

The CPU lattice consumes each available frame immediately with **zero future
audio frames**. Each prefix has a free endpoint. Previously published provisional
boundaries may revise; an active word has no committed end. Token/character
intervals inherit the word interval and do not imply independently trained
subword or phoneme boundaries. Floating-point readout parity uses numerical
tolerance; evaluated same-history word paths match exactly.

The native CPU extension builds once using a C11 compiler and Python headers,
then caches the shared object under `EASYMAGPIE_NATIVE_CACHE` (the launcher
provides a writable default). Keep that cache on a local writable filesystem.
The NumPy lattice remains available when `EASYMAGPIE_LATTICE_BACKEND` is not
`native`; the fused launcher explicitly selects the native backend.

Implementation checks, with no model weights or benchmark corpus required:

```bash
python -m pytest tools/easymagpie_vllm_omni/tests/test_streaming_lattice.py
python -m pytest tools/easymagpie_vllm_omni/tests/test_batched_key_history.py  # CUDA
```

## Default serving configuration

The selected fast approach is the default, including chunked timestamp extraction:

```bash
python -m pip install -e ./tools/easymagpie_vllm_omni
bash tools/easymagpie_vllm_omni/scripts/run_server.sh /path/to/converted_model 8091
```

`run_server_fast.sh` and `run_server_fused_timestamps.sh` are compatible aliases
for the same defaults. The native Python CLI also chooses this deployment when
none is specified:

```bash
VLLM_PLUGINS=easymagpie_omni python -m easymagpie_vllm_omni.cli serve /path/to/converted_model --omni
```

The supported runtime is vLLM **0.35.0** with vLLM-Omni **0.34.0**. Use a converted
checkpoint with the trained causal encoder, `timestamp_decoder=lattice_original_scores`,
and the bundled timestamp runtime. The selected path requires tensor/pipeline
parallelism one, one codec frame per AR step, and no Q/K readout adapters.
The launcher rejects incompatible chunk schedules before starting the engine.

Defaults live in [`serving_defaults.py`](easymagpie_vllm_omni/serving_defaults.py),
which runs before engine/worker imports. Explicit environment values remain
available for fallback and debugging. Defaults are applied only to the supported
native runtime; ordinary plugin discovery for unrelated models does not select
this profile.

| Component | Default |
|---|---|
| Causal timestamp encoder/fusion | Chunked, fused CUDA graphs |
| Timestamp output finalization | Foreground runner callback |
| Alignment decoding | Original-score CPU lattice with native record builders |
| Codec | Existing native decoder, chunks **6/6/8**, uniform groups and CUDA graphs |
| Codec graph warmup | Largest batches first, up to batch 32; eager fallback for other shapes |
| Acoustic sampling | Fused implementation preserving full RNG consumption and unsupported-case fallback |
| Codebook embedding | Validated lookup table, with original computation as fallback |
| Readout metadata | Cohort metadata and retained source-pointer descriptors |
| Query dispatch / selected-row sampling | Native/full-row with timestamps; GPU/selected-row without timestamps |
| WebSocket compression | Enabled with default negotiated parameters; `zlib-ng` backend when available |

`zlib-ng` is a regular package dependency; the old `[fast-inference]` extra remains
an installation-compatible alias. Compression level, window size and context
takeover retain the default protocol settings. Decoded JSON and PCM are unchanged.
Native CPU lattice compilation requires a C compiler on the first use; its cache
is keyed by source hash. Float64 scores, first-index ties, blank probability,
Unicode offsets and public interval records retain the original semantics.

Audio-only serving uses the same fast implementation with observation disabled:

```bash
EASYMAGPIE_FAST_TIMESTAMPS=0 bash tools/easymagpie_vllm_omni/scripts/run_server.sh /path/to/converted_model 8091
```

This selects the shipped no-timestamp deployment and enables its GPU query and
selected-row sampling defaults. Both deployments keep the same backbone/codec
precision, seed and codec chunks. GPU query dispatch and selected-row sampling
retain the original computation for unsupported layouts, CFG and retry paths.

Set `EASYMAGPIE_CHUNK_TIMESTAMP_HEAD=0` for the per-step readout, or
`EASYMAGPIE_CHUNK_FUSION_GRAPH=0` for the chunked Torch gather/forward fallback.
Other retained optimizations have corresponding `EASYMAGPIE_*` flags in the
central defaults module. Restart the service after changing a profile.

The model's five autoregressive speech-delay steps are unchanged. Chunking uses
only each observation's captured current/past inputs and retains every frame.
It needs no extra codec frames beyond the existing audio chunk. The lattice
uses a causal free-endpoint prefix path: boundaries remain provisional and may
revise as new frames arrive. No lookahead does not mean irrevocable timestamps.

Incremental serving continues to request both AR progress and audio terminal
outputs. Audio delivery is immediate for available codec chunks; final cleanup
waits for both stages so the last observations/audio are not lost. Explicit
abort and error paths still cancel normally. No alternate audio codec path or
extra timestamp output worker is selected.

For the older 0.26 setup, use `scripts/run_server_legacy.sh` explicitly. The
supported native defaults do not modify that runtime or its installed files.
