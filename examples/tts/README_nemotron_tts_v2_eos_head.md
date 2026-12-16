# Optional binary EOS head for Nemotron-TTS v2

The binary EOS head predicts whether an acoustic frame completes an AGENT
turn. It reads the backbone state used to generate that frame, before the
acoustic predictor conditions on earlier codebooks from the same frame. This
provides a stopping signal independent of within-frame codebook EOS feedback.
It is an experiment; it does not establish a fix for long-form stopping failures.

The head is disabled by default. Enabling it does not require the ASR aligner.
The comparison recipes retain the existing alignment readout and its teacher
because that is part of the comparison base.

## Configuration

```yaml
model:
  use_eos_head: false
  eos_head:
    hidden_dim: 128
    detach_inputs: true
    initial_probability: 0.00625
    loss_weight: 1.0
    pos_weight: 20.0
    use_for_stopping: false
    threshold: 0.5
```

With a 1536-dimensional backbone, LayerNorm followed by
`Linear(1536, 128) -> SiLU -> Linear(128, 1)` has approximately 200k parameters.
The output is one logit per acoustic prediction position.

`detach_inputs=true` allows the EOS head to train while preventing its loss from
updating the TTS backbone. This setting is independent of the alignment
readout's `detach_until_step`: the comparison recipes keep the EOS head detached
after the readout starts updating the backbone at step 10,000. The TTS model
continues training normally with its existing losses.
Detached EOS-head gradients are clipped separately, so they also cannot change
the backbone update through a shared gradient-clipping norm.

## Targets and loss

The head uses the existing packed acoustic targets, valid supervision mask,
and speech-delay handling. Positive labels occur at the existing AGENT EOS
target; other supervised AGENT acoustic frames are negative. USER and padding
positions are excluded. This is a turn-completion label, separate from
word-start or word-end timestamps. Native GT insertion marks all codebooks; EOS detection
retains the existing ANY-target-codebook convention if a partial marker occurs.
Targets come from supervision, not from sampled codec predictions. It does not move EOS, relabel a whole
silence span as positive, or infer new EOS times from audio duration.

The training objective is masked FP32 `BCEWithLogits` with an explicit mean over
valid acoustic positions and positive weight `pos_weight`. `loss_weight` scales
this objective when adding it to the original training loss. The positive
weight of 20 is an initial comparison setting, not a measured optimum.

The final-layer bias starts at the logit of `initial_probability`, here 0.00625,
to reflect the approximate rarity of EOS. The effective positive fraction must
be measured after actual packing/masking; it can differ across data mixtures.
Weighted BCE changes probability calibration, so the configured 0.5 inference
threshold is not automatically the best stopping threshold.

Monitor positive and negative counts, EOS precision/recall, false positives,
and the loss components. Overall binary accuracy is insufficient when positives
are rare. Under DDP, derive precision/recall from globally reduced counts rather
than averaging per-rank ratios, and handle ranks or batches with no positives.

## Native inference is opt-in

Training the head does not activate its stopping behavior. Set both
`model.use_eos_head=true` and `model.eos_head.use_for_stopping=true` to opt in
when loading a checkpoint containing trained head weights.

The native inference integration retains normal codec sampling and native EOS
fallback. A head prediction above `threshold` adds a stopping event; it does not
veto an EOS already produced by the codec. The pilot has no temporal smoothing,
recovery window, or retry policy. A usable threshold must be selected on held-out
autoregressive generations, measuring complete transcripts, premature stops,
failure to stop, and endpoint latency. Teacher-forced recall alone is insufficient.
Forced public EOS IDs are applied inside the acoustic predictor before later
codebooks are conditioned, keeping their caches consistent with emitted EOS.
Normal sampling calls are retained, with no redraw or duplicate cache advance.
Frame-exact EOS-head training and stopping currently require frame stacking 1.

This integration covers native inference. A vLLM integration is a separate change.
Loading an old checkpoint does not supply trained EOS-head weights; inspect the
restoration report before evaluating head-based stopping.

## Comparison recipes

### NeMo evaluation CLI

`examples/tts/magpietts_inference.py` disables EOS-head stopping by default,
including when the checkpoint configuration had enabled it. Keep the trained
head loaded with `use_eos_head=true`; the evaluation controls change its runtime
stopping behavior without changing its weights or the synthesis model.

Add these options to a decoder-only evaluation command:

```bash
# Enable the restored head, retaining native acoustic EOS as another stop signal.
--model_type easy_magpie --eos_head_stopping --eos_head_threshold 0.5

# Disable head-based stopping explicitly (also the default).
--model_type easy_magpie --no-eos_head_stopping
```

Hyphenated aliases `--eos-head-stopping`, `--no-eos-head-stopping`, and
`--eos-head-threshold` are also accepted. Thresholds must be finite and strictly
between zero and one. Enabling the option requires a V2 checkpoint with an enabled
head whose parameters were restored; an initialized auxiliary head without
checkpoint weights is rejected. Both ordinary and multiturn user-audio inference
apply the controls after restoration, to `model.eos_head_config`.

Enabled evaluation identifiers include `EOSHeadTrue_Threshold0.5`, with the selected
threshold, so their audio and metrics do not share the baseline cache. Disabled
evaluation retains the existing output identifier. These controls are for native
NeMo evaluation; they do not enable EOS-head stopping in vLLM.

The project `run_all_evals_for_checkpoint_new_runner_with_retries_v2.sh` runner
accepts the same enable/disable and threshold flags. It also accepts environment
settings `EOS_HEAD_STOPPING=true|false` (default `false`) and `EOS_HEAD_THRESHOLD`
(default `0.5`). Its inference checkout must contain these evaluation controls.

```bash
EOS_HEAD_STOPPING=true EOS_HEAD_THRESHOLD=0.7 bash run_all_evals_for_checkpoint_new_runner_with_retries_v2.sh CHECKPOINT.nemo
```

Enabling stopping does not retrain the head. Compare complete generated speech,
premature cutoffs, missing turn endings, and stop latency when selecting a threshold.

### Training comparisons

Two new recipes are generated from the current reconstructed two-turn and
multiple-turn SFT recipes. Each new filename, experiment name, Slurm job name,
and documented self-call ends with `_binary_eos_head`.

The originals and data YAML files stay unchanged. The existing readout, its
10k-step detachment schedule, checkpoint initialization, data mixture, and
launch settings remain identical to the corresponding base recipe. The new
recipes enable EOS-head training with the settings above and keep head-based
stopping disabled. They select a separate source branch and an immutable commit.

The recipe builder writes only into a new output directory, checks that its
changes can be reversed exactly to the source recipe, and records source/output
SHA-256 hashes. It does not print recipe content because the base recipes can
contain credentials. Example from the isolated handoff directory:

```bash
node build_comparison_recipes.js \
  --base-directory recipe_bases \
  --output-directory recipes_pinned \
  --commit <40-character-implementation-commit>
```

Draft generation uses `--draft` instead of `--commit` and requires an explicit
compatible `NEMO_COMMIT_ID` at launch. Final handoff recipes should be regenerated
with the committed implementation SHA, syntax-checked with `bash -n`, and have
their source hashes checked against the originals. Generating a recipe does not
submit a training run.
