## EasyMagpieTTS — vLLM-Omni two-stage inference

Streaming TTS for **NemotronTTS** (Nemotron-H backbone + architecture-selected
acoustic predictor over a neural audio codec) via [vLLM-Omni](https://github.com/vllm-project/vllm-omni).

EasyMagpieTTS decomposes into an acoustic-token predictor and a stateful neural audio codec:

| Stage | Role |
|-------|------|
| **0 — EasyMagpie LM** | Nemotron-H backbone + v1 local transformer or v2 acoustic predictor with global cache → stacked acoustic codes |
| **1 — Audio codec** | Stateful native vLLM codec → waveform at the converted codec’s `output_sample_rate` |

Model definition and pipeline registration live in
[`easymagpie_vllm_omni/`](easymagpie_vllm_omni/) and
[`vllm_plugin_easymagpie_omni/`](vllm_plugin_easymagpie_omni/).
Deployment knobs are in [`deploy/easymagpie.yaml`](deploy/easymagpie.yaml).

### Default native serving: fused chunk head + CPU lattice

The default is the selected fast vLLM **0.35.0** / vLLM-Omni **0.34.0** approach:

```bash
python -m pip install -e ./tools/easymagpie_vllm_omni
bash tools/easymagpie_vllm_omni/scripts/run_server.sh /path/to/converted_model 8091
```

This selects chunked causal timestamps, the foreground original-score CPU
lattice, the retained codec/sampling optimizations and default WebSocket
compression. Codec chunks stay **6/6/8**, with no additional audio lookahead.
No fast-path environment flags are required. See the [configuration and
fallbacks](TIMESTAMPS.md#default-serving-configuration) and
[extraction details](CHUNK_TIMESTAMPS.md).

The setup below documents the older 0.26 runtime; its launcher is now
`scripts/run_server_legacy.sh`.

### Convert a checkpoint

This step converts the EasyMagpie LM, precomputes the text-embedding lookup,
and saves the tokenizer and optional named-speaker embedding. The Stage-1 codec
decoder is always bundled. By default, the codec encoder and reference-speaker
Transformer are not copied, so the resulting artifact accepts only known
`speaker_id` values.

Pass `--bundle-audio-encoders` only when you intend to package the codec encoder
and reference-speaker Transformer together. This one opt-in enables request-time
raw audio and therefore zero-shot voice cloning; it does not control the decoder.
Run conversion in the **NeMo environment** from the repository root. Prepending
the repository root to `PYTHONPATH` is important when the environment has an
editable NeMo install pointing at a different checkout:

```bash
PYTHONPATH="$PWD" python tools/easymagpie_vllm_omni/scripts/convert_to_vllm.py \
  --nemo_file /path/to/emptts.nemo \
  --codec_model_path /path/to/25fps_spectral_codec.nemo \
  --phoneme_tokenizer_path /path/to/bpe_ipa_tokenizer.json \
  --outdir tools/easymagpie_vllm_omni/converted_model \
  --context_audio /path/to/reference_voice.wav \
  --speaker_name eng
```

### Setup the serving environment

Serving needs a GPU, **vLLM 0.26.0 / vLLM-Omni 0.26.0**, and this package.
Use a separate serving environment so its PyTorch/CUDA dependencies do not
replace the training environment. NeMo is needed only for conversion.

The requirements also pin matching FlashInfer Python and cubin packages; an
older cubin package can fail at import even when `pip check` passes. The cubin
release comes from the official FlashInfer wheel index declared in the requirements.

```bash
cd tools/easymagpie_vllm_omni
python3.12 -m venv .venv-vllm026
source .venv-vllm026/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python scripts/apply_runtime_patches.py --check
python scripts/apply_runtime_patches.py
python scripts/apply_runtime_patches.py --verify
# optionally for notebook
python -m pip install ipykernel
python -m ipykernel install --user \
  --name easymagpie-vllm026 \
  --display-name "Python (easymagpie-vllm026)"
```

The runtime hooks are tied to the exact versions and source hashes in
[`runtime_patches/manifest.json`](runtime_patches/manifest.json). Install them
offline before starting workers; mismatched or partially patched installations
are rejected. `--check` validates without writing, and `--verify` requires the
hooks to be installed. The server launcher runs only `--verify` and does not
modify its runtime. `Dockerfile.ci` installs and verifies the same hooks during
the image build.

See [performance options](PERFORMANCE.md) for the opt-in speedups and their
runtime prerequisites. Their defaults remain disabled.

Mamba's selective-state-update kernel requires shape- and GPU-specific tuning, so an untuned cache can give
suboptimal performance. Reuse the same Triton/vLLM cache directories across launches so repeated runs accumulate
better kernels; for an explicit sweep, run `python scripts/tune_mamba_ssu.py --model converted_model` and restart.

### Repeatable single-turn baseline

Before changing continuation behavior, test the ordinary known-speaker request
with the pinned serving stack. `Dockerfile.baseline` uses the same 0.26.0 image,
requirements, and verified runtime patches as `Dockerfile.ci`, and additionally
installs this package:

```bash
docker build -f tools/easymagpie_vllm_omni/Dockerfile.baseline \
  -t easymagpie-vllm:0.26.0-baseline .
```

Use `deploy/easymagpie_baseline.yaml` for BF16 language-model inference and an
FP32 codec. Its Stage-0 context and batching limits are both 4096. Export the
checkpoint with `--dtype float32`; pass `--bundle-audio-encoders` if the later
continuation experiment will need raw user audio. Export a named speaker with
`--context_audio` and `--speaker_name megan`. Set `--context_audio_duration`
explicitly when the full reference should be used; the conversion default is
five seconds.

Inside the GPU serving environment, run:

```bash
python tools/easymagpie_vllm_omni/scripts/smoke_single_turn.py \
  --model /path/to/converted_model \
  --deploy-config tools/easymagpie_vllm_omni/deploy/easymagpie_baseline.yaml \
  --speaker-id megan --language en --out /path/to/baseline_outputs
```

The runner uses the existing single-turn protocol, with no user audio or
previous-audio input. It performs two fresh requests in one engine, saves each
WAV, and records initialization time, generation time, and RTF in
`single_turn_report.json`. The model's audio-code sampler uses temperature 0.7
and top-k 80; the outer vLLM sampling remains deterministic as in the notebook.
Building the image and passing CPU request tests alone do not validate synthesis:
inspect the generated speech before proceeding to continuation changes.

### Sentence-by-sentence continuation (v2, opt-in)

Export a v2 checkpoint with `--bundle-audio-encoders` and a fixed named speaker,
then create a separate continuation deployment:

```bash
python tools/easymagpie_vllm_omni/scripts/prepare_longform_deployment.py \
  --model /path/to/converted_model \
  --base-config tools/easymagpie_vllm_omni/deploy/easymagpie_baseline.yaml \
  --out /path/to/longform.yaml
python tools/easymagpie_vllm_omni/scripts/synthesize_longform.py \
  --model /path/to/converted_model --deploy-config /path/to/longform.yaml \
  --text-file /path/to/text.txt --speaker-id megan --language en \
  --out /path/to/longform_outputs
```

`build_longform_prompt` accepts separate `user_audio` and `previous_audio`
parameters. User audio is exactly 0.4 seconds of silence. Each subsequent
request receives only the preceding sentence's generated waveform as
`previous_audio`; it is encoded into assistant audio embeddings, independently
of the fixed speaker reference. The prompt explicitly labels audio roles with
`mm_processor_kwargs={"audio_roles": ["previous", "user"]}` (only `"user"`
on the first sentence). The processor and model require
`hf_overrides.longform=true` for this new role; ordinary requests
retain their existing behavior.

Alternatively, pass `previous_audio_tokens` to `build_longform_prompt` instead
of `previous_audio`. It accepts integer, time-major `[frames, codebooks]` codec
indices, with an optional final all-codebook EOS row. Pass the generated speech
frames only, excluding the five codec warm-up frames. This bypasses waveform
re-encoding; the model embeds the codec indices through its existing audio
embedder and reconstructs the same assistant-history prefix. The helper reserves
the corresponding prompt rows and supplies the tokens in
`additional_information.previous_audio_tokens`. Supplying both forms is rejected.
The language, fixed speaker and 0.4-second silent user input are required for
either form. The sentence runner uses waveform history by default.

Longform reuses `pipeline: easymagpie`, its existing model, worker, multimodal
processor, acoustic predictor and codec. The `longform` parameter defaults to
false. Enabling it selects native continuation prefill and history conditioning
inside those same implementations; requests on regular deployments retain their
existing behavior. No parallel longform model or pipeline is registered.
The launcher sets
`EASYMAGPIE_ENABLE_LONGFORM=1` before registering the plugin or creating engines.
Custom direct-API clients must set that variable before importing vLLM and
registering the plugin, and use the generated longform deployment. Use
`EasyMagpieOmniArch` from `config` when building prompts directly.
Run this deployment in its own process: acoustic CFG requires upstream process-wide
scheduler hooks. Regular deployments leave the variable unset and continue
using `pipeline: easymagpie`, their original workers, and their existing model
and codec defaults. Neither converted model files nor base deployment files
are modified by the longform deployment generator.

The runner splits only at sentence endings, preserves commas, includes the
language tag, and uses a fresh request ID and empty model caches each turn.
`longform=true` matches the native v2 blank prefix and
raw-user edge-frame crop. Four target warmup rows are prefetched; the fifth
runs autoregressively with the first predicted phoneme. That non-speech step
is discarded by the sender, while every generated speech frame is retained.
Previous-audio embeddings reconstruct the native audio-only turn prefix,
including its user-speaking boundary; the previous decoded EOS tail is excluded
only from history, without trimming the output waveform.
Raw audio items are encoded independently at their own lengths. The codec's
noncausal replicate padding makes a short user-silence clip's tokens depend on
batch padding when it is encoded together with a longer previous sentence.
The opt-in deployment uses native CFG 2.5, with synchronized conditional and
unconditional requests and guidance applied at every acoustic-code head. Both
histories receive the same sampled codes; phonemes come from the conditional
backbone. The unconditional history drops the reference, target text, phonemes,
and user waveform while retaining audio inputs. Set `--cfg-scale 1` on the
deployment generator for an unguided comparison. Ordinary single-turn requests
retain their existing unguided behavior.

The deployment uses strict-majority EOS: more than half the codebooks
ends the sentence; minority EOS frames are redrawn with EOS forbidden. It uses
eager Stage-0 execution for this retry path. The codec decodes five native
silence-code warmup frames per request and excludes only that decoded prefix;
the final EOS frame is decoded as native silence. There are no fades, filters,
tail cleanup, or generated-speech token trims. `turns.json` records exact join
sample offsets, text, and per-sentence timings; `joined.wav` is a direct
concatenation of generated sentences.

This recipe currently uses one concurrent parent request (two internal model
sequences with CFG) and matching codec input and
output sample rates. The previous waveform must fit the exported raw-audio
duration limit (30 seconds by default); increase `--max-audio-seconds` when
exporting if complete sentences need a longer limit. The serving sampler uses
temperature 0.7 and top-k 80; `--temperature` overrides acoustic sampling for
controlled comparisons. The language model runs in BF16 and the codec in FP32;
native FP32 inference is not numerically identical.

Longform continuation does not guarantee transcript fidelity. In a 65-sentence
75.5k-checkpoint test with the Megan reference, one sentence replayed the
reference recording's words. The same failure was present in the earlier native
continuation output and persisted in lower-temperature vLLM retries. Automated
waveform and same-code codec checks cannot guarantee the absence of perceptible
clicks; listen to the output as well as checking the transcript.

### Quick start — offline synthesis

See the [`offline_demo.ipynb`](../../tutorials/tts/easymagpie_vllm_omni/offline_demo.ipynb) tutorial to check how
`AsyncOmni` is initialized and used.

### Request-time reference and user audio

Every source EasyMagpie NeMo checkpoint contains the codec encoder and
reference-speaker Transformer. They are omitted from converted artifacts by
default and bundled together only with `--bundle-audio-encoders`; the Stage-1
codec decoder is always bundled. Without this explicit opt-in, requests must
select a precomputed embedding by `speaker_id`.

`arch.audio_input_token_id` in `prompt_token_ids` is an audio marker. Each
marker is paired, in order, with one item from `multi_modal_data["audio"]`;
the processor rejects a marker/item count mismatch. A non-final first marker
selects reference conditioning, while a final marker selects user history.
Each item is encoded once into both representations, and its marker selects
which representation is inserted.

Pass each item as `(waveform, sample_rate)`. It must already be mono and match
`arch.codec_input_sample_rate`; the serving path deliberately does not downmix
or resample it.

Each raw audio item is limited to `arch.max_audio_seconds` (30 seconds by
default). Longer inputs are rejected rather than truncated or chunked; set
`--max-audio-seconds` during conversion to change the startup profiling limit.

For a first turn with raw reference audio and user speech, place the reference
marker before context rows and the user marker last:

```python
prompt = {
    "prompt_token_ids": (
        [0] * task_rows
        + [arch.audio_input_token_id]
        + [0] * len(context_token_ids)
        + [arch.audio_input_token_id]
    ),
    "multi_modal_data": {
        "audio": [
            (reference_waveform, reference_sample_rate),
            (user_waveform, user_sample_rate),
        ],
    },
    "additional_information": {
        "context_text": "[EN]",
        "text": response_text,
        "text_prefill_num": arch.text_prefill_num,
        "temperature": 0.7,
        "top_k": 80,
        "reset_codec_on_segment": True,
    },
}
```

A non-final marker is reference conditioning; a final marker is user history.
For reference-only synthesis, replace the final user marker with
`arch.text_prefill_num` zero rows and provide `prefill_text_tokens`. For a
known voice, set `speaker_id`; then a sole final marker is user history. On
later turns of the same Stage-0 request, submit only that final marker and the
new user waveform—the model retains the earlier raw reference conditioning.

User-history prefill additionally requires a checkpoint configured with
`use_multiturn_dataset`, `condition_on_user_speech`, and the user-speaking
tokens. Reference-only raw audio does not require those multiturn features.

Yielding turns as `StreamingInput` items from one async input generator keeps
the Stage-0 causal/Mamba state. A separate `omni.generate(...)` call starts a
new request and must provide `speaker_id` or raw reference conditioning again.
Set `reset_codec_on_segment=True` for each reply so Stage 1 flushes and resets
its response-local codec state.

The OpenAI-compatible speech endpoint accepts request-time reference audio for
zero-shot TTS. The incremental WebSocket endpoint currently accepts text input
with a known `voice` only; use the direct `AsyncOmni` path for multi-turn raw
user-audio history.

### Serve over HTTP and WebSocket

V2 checkpoints with a trained alignment head can also return causal streaming
token/frame and character/time dictionaries. See [TIMESTAMPS.md](TIMESTAMPS.md)
for the opt-in deployment field, streaming response and clock conventions.

```bash
bash ./scripts/run_server_legacy.sh ./converted_model 8091
```

This starts `vllm serve` with the EasyMagpie plugin on port 8091. Two serving
APIs are available:

- `POST /v1/audio/speech` with a complete text input and either a known `voice`
  or one request-time `ref_audio`.
- `WS /v1/audio/speech/stream` with incremental text/token updates and
  asynchronous PCM audio output.

Converted checkpoints with `enable_phoneme_text_input=true` accept inline IPA
spans such as `Turn <bop>lɛft<eop> here`. The markers are syntax only: ordinary
segments use the exported text tokenizer, while span contents use the bundled
IPA tokenizer and the checkpoint's reserved text-token range.

For delayed-stream checkpoints, the adapter folds the known text-led positions
into the causal prefill. The current `phoneme_delay=3`, `speech_delay=5` model
therefore prefills four target positions: text-only positions 0–2 and position
3 with the known phoneme BOS input. Whole-text HTTP requests satisfy this
automatically. Incremental WebSocket input buffers initial updates until at
least `phoneme_delay + 1` tokens are available. Marker strings and IPA spans may
cross `input.text` messages. An unclosed IPA span is rejected at `input.done`;
`input.tokens` remains an exact tokenization bypass and is accepted only when
there is no incomplete text marker or IPA span.

Each `input.text` message must contain only the new text fragment, not the
cumulative text received so far. Fragments may end inside a word: the adapter
buffers unfinished words and retains leading whitespace so BPE tokenization
does not depend on network chunk boundaries. Completed words are released as
their boundaries become known; `input.done` flushes the final fragment. Raw
`input.tokens` updates bypass this text buffering and flush preceding ordinary
text before their ids are appended. Deliberate repeated words are preserved.

For example, send `Thanks for `, then `calling, `, then `we'll get back to you
shortly.`, followed by `input.done`. Append each binary PCM audio message once;
do not replay the accumulated audio buffer on every update.

Query the HTTP endpoint from any OpenAI-compatible client:

```bash
curl -X POST http://localhost:8091/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"This is a TTS service test.","voice":"eng","response_format":"wav","stream":true,"stream_format":"audio"}' \
  --output out.wav
```

See the [`server_request.ipynb`](../../tutorials/tts/easymagpie_vllm_omni/server_request.ipynb) tutorial for examples
of both serving APIs.

For zero-shot TTS, omit `voice` and send `ref_audio` as an HTTP(S) URL, a base64
data URL, or a `file://` URI. Local files must be under the server's
`--allowed-local-media-path`. EasyMagpie does not require `ref_text`. The audio
is downmixed to mono by the HTTP media loader, but it is not resampled: its
sample rate must equal `codec_input_sample_rate` in the converted model.
The model must have been converted with `--bundle-audio-encoders`.

```bash
curl -X POST http://localhost:8091/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "input":"This voice is conditioned from request-time reference audio.",
    "ref_audio":"file:///absolute/path/to/reference.wav",
    "response_format":"wav",
    "stream":true,
    "stream_format":"audio"
  }' \
  --output out_zero_shot.wav
```

### Benchmarks

```bash
# Benchmark acoustic token prediction only (no codec).
python scripts/benchmark_model.py --model ./converted_model -n 128 -c 1 32 \
    [--streaming --tokens-per-chunk 5]

# Benchmark the service's HTTP API with a known speaker.
python scripts/benchmark_server.py --text-file vctk_subset.txt -n 128 -c 1 32 \
    --speaker-id eng

# Benchmark zero-shot synthesis with one request-time reference.
python scripts/benchmark_server.py --text-file vctk_subset.txt -n 128 -c 1 32 \
    --reference-audio /path/to/reference.wav

# Perturb the reference for every request to bypass audio caches.
python scripts/benchmark_server.py --text-file vctk_subset.txt -n 128 -c 1 32 \
    --reference-audio /path/to/reference.wav \
    --randomize-reference-audio

# Benchmark the service's incremental synthesis via its WebSocket API.
python scripts/benchmark_incremental_server.py --model ./converted_model \
    --text-file vctk_subset.txt --tokens-per-chunk 5 -n 128 -c 1 32
```
