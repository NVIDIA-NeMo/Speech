# Word timestamp evaluation

Timestamp metrics are disabled by default. Enable them for every single-turn and
multiturn dataset selected by the cluster recipe:

```bash
bash /lustre/fsw/portfolios/nemotron/projects/nemotron_speech_tts/users/ecasanova/Nemotron-TTS/recipes/run_all_evals_for_checkpoint_new_runner_with_retries_v2.sh \
  /path/to/checkpoint.nemo 42 --with_timestamp_metrics
```

`WITH_TIMESTAMP_METRICS=true` is equivalent. Use
`--no-with_timestamp_metrics` to disable it explicitly. The optional
`--timestamp_aligner_path DIR` and `--timestamp_aligner_batch_size N` override
`TIMESTAMP_ALIGNER_PATH` and `TIMESTAMP_ALIGNER_BATCH_SIZE` (default 4).
The recipe defaults to the existing cached Nemotron 3.5 Transcribe snapshot.

The recipe selects its isolated timestamp-metrics NeMo checkout only when the
flag is enabled. A `CODE_DIR` override must support the new CLI. Enabled results,
retry state and success markers live under a separate
`TimestampMetrics_LatticeOriginalScores_RawCTC_<reference fingerprint>` directory.
The reference fingerprint includes the resolved snapshot, config and weight-file
identity. Both EOS-head and timestamp namespaces survive detached-monitor restarts.
Existing non-timestamp results do not satisfy timestamp-enabled success markers.

For the native NeMo CLI, use:

```bash
python examples/tts/magpietts_inference.py \
  --model_type easy_magpie --nemo_files /path/to/checkpoint.nemo \
  --codecmodel_path /path/to/codec.nemo --datasets_json_path /path/to/datasets.json \
  --out_dir /path/to/results --run_evaluation --with_timestamp_metrics \
  --timestamp_aligner_path /path/to/Nemotron-3.5-Transcribe-snapshot
```

Without `--run_evaluation`, the flag captures word intervals for later evaluation
but does not run the reference aligner. A V2 checkpoint supporting the timestamp
API and a fast text tokenizer with lossless offsets are required. The trained
readout is used when present; otherwise the checkpoint's native attention
layer/head configuration is used. There is no automatic head search. The saved
timestamp/metric artifacts identify the actual source, layer and head.

## Definitions

Each generated waveform is force-aligned against its actual TTS input IDs/text,
including the selected normalized text. An independent reference is computed for
each cropped multiturn waveform. ASR hypotheses, WER and CER never filter the
timestamp cohort. The ordinary ASR/CER evaluation remains separate.

The prediction uses the original-score word/gap lattice: full text-plus-blank
mass, equal splitting of a token shared by multiple units, skip penalty 2,
float64 recurrence, first-index ties and a free endpoint. It scores the final
causal prefix; earlier provisional boundaries can revise. It does not measure
irrevocable streaming timestamps or publication latency. No fitted time offset
is applied: the native timestamp API already places the five AR warmup/delay
steps outside the saved-audio origin. Crops and partial final frames retain the
saved waveform's clock. Final durations are derived from integer waveform
sample counts using double-precision division; GPU float32 rounding is not
used as the authoritative audio clock. Full posterior rows are discarded after
word decoding.
The native multiturn runner saves the terminal EOS codec step as silence even
though the timestamp API records no attention interval for that step. This
bounded tail (at most one decoder step) stays unassigned and is reported as
`word_alignment.unobserved_audio_tail_seconds`; the last word is never extended
to cover it. Larger gaps still fail validation.
An immediate EOS can leave only that terminal silence and no attention frames.
Such a response reports zero word coverage and unobserved word intervals, rather
than failing evaluation or inventing word boundaries.

The reference uses preserved **raw `ctc_start` and `ctc_end`** values, rather than
the training helper's artificial first-word-zero/next-onset partition.
Evaluation uses NeMo's `nemo.collections.audio.parts.utils.transforms.Resample`
for 16 kHz conversion, with the existing sinc-interpolation settings and an FP32
kernel. It supports CPU/CUDA and requires neither TorchAudio nor an additional
resampling dependency. Each turn is trimmed before resampling and its original
waveform duration still defines the reference clock. The resampler is recorded
in metric sidecars. Reference computation preserves CPU/CUDA RNG states so it
cannot alter later TTS sampling repeats.

| Field | Meaning |
|---|---|
| `timestamp_word_coverage` | Valid predicted word intervals / all requested lexical units, as a ratio in [0,1]. This measures timestamp assignment, not transcription coverage. |
| `timestamp_start_mae_ms` | Mean absolute predicted-minus-reference word-start difference, in milliseconds. |
| `timestamp_end_mae_ms` | Mean absolute word-end difference, in milliseconds. |
| `timestamp_boundary_mae_ms` | Mean absolute error over both boundaries. |

Units follow the aligner's language policy: whitespace words normally, lexical
characters for Chinese/Japanese, and the existing segmenter for Thai.
Punctuation-only units are excluded. Repeated occurrences remain distinct.
Summary JSON/CSV reports only the four metrics above. Counts, signed errors and
reference-failure details remain in per-word/per-file diagnostic artifacts.
Missing predictions remain in the coverage denominator. Reference failures do
not erase prediction coverage, but cannot contribute an invented zero error.
MAE/bias are conditional on valid paired intervals and are NaN when none exist.
Dataset aggregates use word counts/error sums, not an average of utterance MAEs.

Metrics are added to per-file JSON, per-dataset/repeat JSON, and experiment CSV
and confidence-interval CSV columns. A neighboring
`predicted_audio_*.timestamp_metrics.json` stores per-word predictions, raw CTC
references, differences and source metadata. Per-file metric JSON also retains
word-error details if normal audio cleanup is requested. The teacher is released
before the other evaluation models load; enabling metrics adds forced-alignment
compute and timestamp capture cost, without changing sampling settings.

Short codec inputs retain the decoder's existing minimum-length padding. The
export records its `decoder_padding_interval` explicitly, crops it to each
saved turn, and leaves that interval unassigned to words. Unexplained clock
gaps still fail validation; this does not change generated audio or extend
word boundaries into decoder padding.


For interrupted evaluations, `--resume` reuses a repeat only when both its
aggregate and per-file metric JSON files are complete. Partial repeats run
again, and the final per-dataset CSV is rebuilt atomically without duplicate
rows. Resume requires evaluation enabled and output cleanup disabled. It does
not restore the generator RNG state from a previous process.

Multiturn generation ends at the first audio EOS, with or without the optional
EOS head, matching native single-turn inference and the timestamp endpoint.
Unread input words remain uncovered; premature stops remain visible in CER
and word coverage instead of appending audio beyond the timestamp endpoint.
