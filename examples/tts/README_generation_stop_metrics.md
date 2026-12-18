# Regular EOS / decoder-step-limit metric

`eou_stop_fail_rate` is enabled by default in the native V2 evaluation
runner, independently of `--with_timestamp_metrics`. It is written alongside
EOU cutoff/silence/noise and the other regular metrics in per-dataset/repeat
JSON and the experiment / confidence-interval CSV files.

**Definition:** 100 × (generated assistant turns stopped by the decoder-step
limit without an accepted EOS) / (all generated assistant turns).
Values are percentages from 0 to 100. A single-turn utterance counts as one
turn. Each generated multiturn assistant response counts separately; user turns,
speaker context, and audio prefill do not add denominator entries.

| Metric | Meaning |
|---|---|
| `eou_stop_fail_rate` | Percentage of all generated turns ending at the step cap without accepted EOS. |
| `generation_max_steps_count` | Number of such capped turns. |
| `generation_turn_count` | All generated assistant turns in the evaluated set. |
| `generation_status_count` | Turns with known EOS or step-limit termination. |
| `generation_unknown_stop_count` | Turns missing valid termination metadata; normally zero for new V2 runs. |

Per-file rows retain `generation_stop_reason` (`eos`, `max_decoder_steps`, or
`unknown`), `generation_eos_predicted`, `generation_hit_max_decoder_steps`,
`generation_decoder_steps`, and `generation_max_decoder_steps`. The generated
evaluation manifest stores the original `generation_stop` metadata.

Termination comes from the decoder state and loop condition, not audio length,
ASR, or timestamp coverage. EOS accepted on the final allowed step counts as
normal EOS. In a mixed batch, items that finished earlier remain normal EOS
even if another item keeps the shared batch loop running to the limit.
The single-turn step counter describes the loop's existing shared bound, not
the finished item's individual compute time. Multiturn uses a fresh response
counter and captures termination before resetting the reusable streaming state.
It respects the runner's existing requirement that text be exhausted before
EOS ends that response. EOS follows the active stopping configuration
(acoustic EOS by default, or the optional EOS head when explicitly enabled).

All generated turns stay in the denominator. Missing legacy metadata is
reported as unknown and makes the overall percentage NaN, rather than treating
unknowns as success or quietly reporting a percentage on a smaller subset.
Counts remain available. Dataset aggregation sums turns; it does not average
conversation percentages. Ordinary repeat confidence intervals are retained.

The cluster recipe selects the unified validated source for all 37 existing
dataset configurations. Results and retry/success markers use a new
`GenerationStopMetricsV1` suffix, so old evaluations without stop metadata do
not masquerade as complete new results. No additional flag, ASR model, or
per-frame GPU work is required. The implementation records metadata only and
does not change sampling, EOS behavior, codec output, or the step limit.
