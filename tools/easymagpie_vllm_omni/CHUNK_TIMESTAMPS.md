# Chunked causal timestamps

Chunked fused extraction with the **foreground CPU lattice** is the default
on the supported native serving entry points. Run:

```bash
bash tools/easymagpie_vllm_omni/scripts/run_server.sh /path/to/converted_model 8091
```

See [the serving defaults](TIMESTAMPS.md#default-serving-configuration) for
installation, runtime versions, audio-only serving and explicit fallback flags.

## Execution order

1. Attention capture/composition and raw evidence history advance on every AR
   step. Each observation owns its original text/phoneme masks, context,
   physical lexical width, language, numerical branch, and current/past
   receptive-field inputs.
2. The already materialized native status fields identify the existing codec
   boundaries: six accepted frames, another six, then groups of eight. Audio
   EOS and the final generation budget flush partial tails. Temporary text
   segment completion does not flush a chunk.
3. A Triton gather packs independent immutable windows into a fused head CUDA
   graph. Rows cannot read later observations or newly arrived text.
4. The foreground output callback waits for the posterior copy, then the
   existing original-score CPU lattice decodes **every frame in order**.
   Timestamp records are published with their corresponding codec chunks.

[`ChunkTimestampARModelRunner`](easymagpie_vllm_omni/chunk_timestamp_runner.py)
explicitly disables the optional background output materializer and uses the
native foreground finalizer. There is no additional timestamp thread, deferred
lattice pass, progress coalescing, or audio-frame lookahead. Existing native
codec generation, model weights and acoustic sampling semantics are retained.

The head graph cache is bounded to 64 entries and keyed by power-of-two row
bucket, original lexical width, language, and original full/dependency-cone
branch. Padding consists of independent zero rows. Source tensors remain owned
on consuming CUDA streams; evicted graphs remain alive through D2H completion.
Cancellation releases pending windows and discards late status records.

The native CPU extension constructs word spans and character/token deltas with
the original FP64 scores, transitions, prefix traceback, first-index ties,
dictionary order, Unicode coverage and signed-zero timestamps. Public API
records, including unaligned/provisional states and revisions, are unchanged.

## Streaming semantics

The model still has its original five AR speech-delay steps. Timestamp delivery
follows the existing **6/6/8** codec chunks and requires no additional codec
frames. Each frame uses no future audio, including when several already captured
windows run in one head batch. The prefix lattice can revise older provisional
boundaries; it does not promise irrevocable emitted timestamps.

Neural batching preserves the original causal inputs and numerical branch, but
floating-point results are numerically close rather than bitwise identical.
Validation compares the original head on the same windows and checks the public
timestamp dictionary after every prefix, including terminal tails. Generation
parity uses fixed preceding histories; independent concurrent runs can change
stochastic batching histories. No fixed percentage speedup is promised.
