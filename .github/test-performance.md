# Test performance baseline

## Scope

[The timing inventory](test-performance.csv) lists 100 distinct parameterized pytest
IDs from successful [CI run 47364035176](https://github.com/NVIDIA-NeMo/Speech/actions/runs/47364035176)
at `e8572a10b4c5f7185fc6f167a78355070c37d8cb`. The scan covers 19 unit-job logs
and 71 functional-job logs. Only three functional logs emit pytest durations.
Functional shell-job elapsed times are a separate measurement.

Each row sums emitted setup, call and teardown durations over real device lanes and
pytest sessions. The scan excludes the captured-log replay in `Check result` and
keeps the standard and MTP inference sessions. Concurrent workers contribute separate
observations. Their summed work is not elapsed time. Pytest rounds durations and
omits very small phases. Shared fixture setup is charged to its first consumer.

Source anchors identify work present at `7cf9190a1a6471c4dd1696e80b9755eb2c17a303`.
The changed-source column identifies files that differ from the timing revision.
These categories guide profiling; phase timings do not isolate sub-operation causes.

## Investigation priorities

Counts include only distinct IDs with emitted timings. Additional IDs share a
source-backed workload category, not a proven causal bottleneck.

| Category | Priority | Top 100 IDs | Additional timed IDs | Top 100 phase work, s |
| --- | --- | ---: | ---: | ---: |
| Pretrained ASR transcription confidence and restore | High | 15 | 74 | 914.88 |
| ASR decoding parity graph and attention kernels | Medium | 23 | 827 | 493.24 |
| Duplex and voicechat fixtures and generation | High | 12 | 34 | 432.54 |
| SALM multilayer pretrained fixtures and steps | High | 5 | 1 | 229.61 |
| Functional training resume export fixtures | High | 3 | 22 | 229.18 |
| vLLM inference engine fixtures | High, critical-path-related | 1 | 6 | 217.91 |
| SALM base decoder fixtures and steps | High historically; fixture already changed | 4 | 2 | 196.15 |
| Magpie real synthesis and metric CLI | High | 2 | 2 | 192.62 |
| Distributed compiled dependency forward backward | High | 1 | 1 | 189.93 |
| Trainer subprocesses checkpoint and timer integration | Medium | 7 | 69 | 187.17 |
| Automodel forwards backward and checkpoint IO | Medium | 6 | 47 | 185.20 |
| Data pipelines worker processes and RNG | Medium | 7 | 458 | 116.91 |
| BNR2 batched and single inference | Medium | 3 | 1 | 114.58 |
| Text normalization tokenizer and dataset workers | Medium | 4 | 1 | 93.14 |
| Long waveform attention and subsampling | Medium | 2 | 42 | 78.91 |
| TTS metric model fixtures and scoring | Medium | 2 | 15 | 41.59 |
| Audio loss golden values and model restore | Medium | 1 | 57 | 33.97 |
| Noise coherence statistics and signal processing | Medium | 1 | 60 | 17.56 |
| Repository AST safety scan | Lower | 1 | 0 | 16.79 |

## Shared CI costs

The complete baseline takes 1451 seconds. CPU ASR shard 5 spends 499.756 seconds
pruning Docker data before its image pull. Across the 19 unit jobs, pruning takes
1816.683 seconds of overlapping job time. The test template checks free space
before pruning, but whether a runner meets its threshold requires measurement.

The final inference job waits 684 seconds for a runner. It then spends 149.504
seconds pulling its image. Queue time, build, startup and final aggregation belong
in the end-to-end measurement. They are outside the CSV's test-phase totals.

## SALM decoder fixtures

The base and multilayer ASR decoder tests share small, genuine Hugging Face and
NeMo checkpoints. The multilayer case uses five width-eight Conformer layers,
four intermediate captures and the final encoder output. The connector projects
all five outputs into a width-32 Llama. Both fixtures enforce a three-million
parameter ceiling and retain real checkpoint loading, training and generation.

The existing dataset and generation assertions stay intact. Additional checks
verify finite validation loss and accuracy, final-output parity, and gradients
through every connector input. The repository tokenizer assets are still required.
Small-checkpoint diagnostics do not replace native CPU/GPU CI or measure the
released checkpoints' recognition quality.

## Validation still required

The inventory identifies expensive work, not a completed root-cause profile for
every test. Profile model restore separately from inference, compilation and worker
startup before changing fixtures. Preserve long-context, device, checkpoint and
distributed assertions. The base SALM decoder fixture already uses small local
checkpoints at the source revision; its historical timings do not measure that fixture.

A 30% end-to-end reduction is not established. Compare complete runs with matching
test selection, dependency images, runner resources and cache policy. Record queue,
build, setup, execution and aggregation separately. Repeat matched measurements to
estimate variability. A subset speedup or a reduction in summed phase work does not
satisfy the end-to-end target.
