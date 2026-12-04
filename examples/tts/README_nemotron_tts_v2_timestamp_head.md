# Nemotron-TTS V2 timestamp heads

## Learned attention readout

Enable a parallel readout of all main-backbone attention layers and query heads:

```bash
++model.use_attention_readout=true \
++model.attention_readout.detach_inputs=true \
++model.attention_readout.hidden_size=144 \
++model.attention_readout.loss_weight=0.1 \
++model.attention_readout.query_chunk_size=128 \
++model.ctc_timestamp_head.aligner.snapshot_path=/path/to/local/huggingface/snapshot
```

`use_attention_readout` defaults to `false`. The readout combines the attention
probabilities from every main-backbone attention layer and query head. Acoustic
code-predictor layers are excluded. A learned
arithmetic mixture preserves evidence carried by a single head; a small
pointwise residual MLP can refine the mixture. Its output indexes native input
BPE occurrences and a blank class. Prefix, audio-history, and other non-input
keys contribute to blank. Attention is normalized over the complete visible
key sequence before gathering input positions, with causal and padding masks
preserved. The readout does not feed its predictions into synthesis.

`detach_inputs=true` stops the readout loss at its attention inputs. The readout
parameters train, while ordinary TTS losses continue to update the backbone.
Set it to `false` to let the auxiliary loss update the contributing attention
layers as well. This setting differs from freezing the complete TTS model.
For the DDP/BF16-true recipe, detached mode clips readout and TTS gradient
norms separately; readout and lazy ASR initialization preserve the Torch RNG
state so auxiliary initialization does not consume TTS randomness.

The existing frozen Nemotron ASR teacher supplies word intervals for training
and teacher-forced validation. Each interval ends at the next word's start;
the first word includes leading silence and the last word includes trailing
audio. The loss rewards readout probability on the current word's native BPE
span, leaving the distribution among its subwords unrestricted. It does not
claim exact subword timing or create blank labels from those expanded intervals.
Blank remains part of the readout softmax without independent silence labels.
The objective adds `attention_readout.loss_weight * mean_word_span_loss` to
the normal TTS loss. User audio, EOS, invalid mappings, unavailable causal
targets, and dropped text conditioning are excluded. The teacher is shared
with other enabled ASR-dependent objectives and is never needed for inference.
Turns containing inline IPA or failing native-token offset matching skip
readout supervision while retaining their normal TTS losses. The logged
`attention_readout_valid_frames` and `attention_readout_candidate_frames`
counts expose coverage under the `train/` and `val/` metric prefixes.

Teacher-forced validation logs `AttentionReadout/Alignment_<i>` to W&B,
comparing ASR word spans with fused token probabilities and blank. PNG and
JSON copies are saved under `val_audios/attention_readout_step_<step>/`.
Each capture is limited to three turns, 800 frames, and 256 input tokens.

When timestamp recording is enabled with `model.configure_timestamps(enabled=True)`,
the trained readout supplies passive streaming alignment probabilities. The
existing `drain_timestamp_events`, `drain_timestamp_frames`, and final timestamp
outputs remain available. Recording observes the generated stream without
changing audio sampling or applying an attention prior. Future text keys remain
unavailable, and each stream uses its actual cache positions and speech delay.
The readout predicts token occurrences, but word-span supervision leaves exact
boundaries between a word's BPE tokens unconstrained. The streaming monotonic
estimator therefore still produces timestamp estimates. Timestamp accuracy
and probability calibration require separate evaluation.

The separate `_no_AML_attention_readout.sub` recipe starts from
`Nemotron_TTS_v2_FT_stage_from_Slav_ckpt_bf16-true_no_AML.sub`, preserving its
checkpoint, dataset mixture, filtering, and training settings. It enables this
readout with detached inputs and keeps the previous attention losses and
timestamp/CTC student heads disabled. Its experiment, Slurm job, `srun` step,
and launch examples use the `_attention_readout` suffix. The original recipe
and pin remain unchanged. `ATTENTION_READOUT_DETACH_INPUTS`,
`ATTENTION_READOUT_HIDDEN_SIZE`, `ATTENTION_READOUT_LOSS_WEIGHT`, and
`ATTENTION_READOUT_QUERY_CHUNK_SIZE` expose the four readout settings;
`TIMESTAMP_ALIGNER_*` selects and batches the frozen timing teacher.

### Optional Q/K adapters

Enable residual adapters before computing the readout's attention probabilities:

```bash
++model.use_attention_readout=true \
++model.attention_readout.use_qk_adapters=true \
++model.attention_readout.detach_inputs=true \
++model.attention_readout.query_hidden_size=144 \
++model.attention_readout.key_hidden_size=16
```

`use_qk_adapters` defaults to `false`, preserving the original probability
readout and its checkpoint parameter layout. When enabled, every backbone query
head receives independent query and key adapters. Each adapter applies nonaffine
LayerNorm, a bias-free projection, SiLU, and a bias-free output projection whose
weights start at zero. The transformed vectors are residual additions to the
actual Q/K used by the backbone. For the three-layer, 12-head configuration with
128-dimensional heads, query width 144, key width 16, and fusion width 144, the
complete readout has 1,479,926 trainable parameters, compared with 5,366 for
probability fusion alone.

Detachment happens before both the residual and adapter paths. The adapters and
fusion train while normal TTS losses continue updating the backbone. This lets
the readout learn a separate similarity function from the Q/K representations
without sending its loss into synthesis. Setting `detach_inputs=false` permits
that auxiliary gradient to reach the backbone as well. All 36 query heads remain
available to the fusion; the acoustic-code prediction layers remain excluded.

The adapted attention includes all physical keys in its causal softmax, then
gathers input BPE occurrences and pools other keys into blank. The adapters do
not modify synthesis Q/K, values, or cached keys. The existing ASR word-span
targets, coverage metrics, and validation figures are reused. Adapter capacity
does not guarantee recoverable timing, and word-span supervision still leaves
individual subword boundaries unconstrained.

Streaming timestamp recording uses the same adapters with the current query and
visible key cache. It needs no ASR teacher, applies no sampling guidance, and adds
no lookahead; adapter evaluation adds compute that should be profiled for the
deployment workload.

The separate `_no_AML_attention_readout_qk_adapters.sub` comparison recipe enables
the adapters with detached inputs. It retains the previous checkpoint, data
mixture, filtering, phoneme augmentation, precision, and learning rate. It also
passes the activation-checkpointing control to the model and exposes the existing
effective normalized-text preference through `LOAD_NORMALIZED_TEXT_PERCENT=1.0`.
Its three additional controls are `ATTENTION_READOUT_USE_QK_ADAPTERS`,
`ATTENTION_READOUT_QUERY_HIDDEN_SIZE`, and `ATTENTION_READOUT_KEY_HIDDEN_SIZE`.
`VAL_CHECK_INTERVAL` can shorten pilot validation while its production default
remains 10,000 steps. Existing recipes, experiment names, and pins are unchanged.

### Readout with retrieved context

Enable cross-head adapters that use the native attention output (`A @ V`) as
additional query context:

```bash
++model.use_attention_readout=true \
++model.attention_readout.use_attended_values=true \
++model.attention_readout.detach_inputs=true \
++model.attention_readout.query_hidden_size=144 \
++model.attention_readout.key_hidden_size=144
```

`use_attended_values` defaults to `false`. When enabled, it selects residual
adapters whose query input concatenates Q and the native attention output across
all query heads in each backbone attention layer. The key adapters also mix
heads. The existing fuser combines the resulting distributions across layers
and heads. This exposes retrieved information from intermediate positions,
including phoneme-rich history, even when direct speech-to-text attention is
weak. Text, phoneme, and audio channels are summed at each physical position;
this module learns a readout from their representations rather than multiplying
separate channel-specific attention matrices.

The attention output is captured before any alignment prior or output
projection. Detachment covers Q, K, and the retrieved context. All adapter
output projections start at zero. With three backbone attention layers, 12 heads,
128-dimensional heads, and query/key/fusion widths of 144, this readout has
3,323,126 parameters. Setting `use_qk_adapters` is optional for this mode.

The same ASR word-span targets, validation alignment figures, causal masks,
blank handling, and streaming timestamp APIs are reused. No additional temporal
cache or lookahead is required. Inline-phoneme turns without matching native BPE
positions remain excluded from training supervision. Recoverable alignment and
timestamp accuracy must be evaluated for each checkpoint.

### Composed attention paths

Use native backbone attention maps to learn direct and phoneme-mediated routes:

```bash
++model.use_attention_readout=true \
++model.attention_readout.use_attention_composition=true \
++model.attention_readout.use_context_conditioning=true \
++model.attention_readout.detach_inputs=true
```

`use_attention_composition` defaults to `false`. Each layer learns head mixtures
for text evidence and phoneme-associated positions. A later layer's attention to
phoneme positions is matrix-multiplied by the earlier layers' phoneme-to-text
evidence. The three backbone attention layers support direct, two-hop, and
three-hop routes. Their composed maps join the native head maps in the existing
readout fuser and use the same ASR word-span loss and validation figures.

`composition_num_routes` defaults to 4. Each route learns independent head
mixtures and lower-layer path mixtures, allowing several different alignments
to coexist. Set it to 1 for the single-route reference or 8 for a larger route
bank. More routes add small routing/fusion parameter matrices and increase the
composed-map computation and cache approximately in proportion to the route
count; native Q/K attention scores are still computed once per chunk. The fuser
receives `layers * heads + routes * (layers - 1)` evidence channels.

`use_context_conditioning` also defaults to `false`. It pools only the actual
context-text portion of the known speaker/style prefix, using its lengths to
exclude speaker audio, task tokens, and padding. The existing context-text
language tag can then select different head mixtures and composed routes. The
pooled representation is detached before the trainable readout projection; it
does not create a language registry or require a `languages` configuration.
`context_hidden_size` controls this small projection and defaults to 32.

Text, phoneme, and audio embeddings share physical decoder positions. Training
therefore uses the actually consumed phoneme inputs, after stacking and
corruption, with the context prefix and phoneme delay applied once. PAD, BOS,
EOS, dropped channels, and other responses are excluded as intermediates.
Stacks spanning a response boundary are excluded conservatively. Repeat/skip
phoneme-corruption batches use direct-map supervision because their phoneme
ownership can move across response boundaries; the TTS corruption itself is
unchanged.
Composition follows increasing backbone-layer order and preserves the full-key
attention denominator; unexplained probability remains in the blank channel.

Streaming caches earlier-layer phoneme-to-text rows as each valid phoneme input
is consumed, including steps before audio generation. The cache is local to the
timestamp session and resets with each response. Newly registered text keys are
zero-padded in earlier cached rows, so past queries cannot acquire future text.
There is no additional audio lookahead. `use_qk_adapters` and
`use_attended_values` remain optional; the composed paths use native maps even
when those representation adapters are enabled.

### Causal encoder readout

Select a causal temporal encoder to learn from sequences of native and composed
attention evidence:

```bash
++model.use_attention_readout=true \
++model.attention_readout.use_attention_composition=true \
++model.attention_readout.use_context_conditioning=true \
++model.attention_readout.readout_type=causal_encoder \
++model.attention_readout.encoder_layers=2 \
++model.attention_readout.encoder_kernel_size=3 \
++model.attention_readout.detach_inputs=true
```

`readout_type` defaults to `pointwise`, preserving the existing readout. The
`causal_encoder` variant combines evidence from the current and preceding
readout queries. `encoder_layers` and `encoder_kernel_size` control its temporal
capacity, and `hidden_size` controls its width. It reuses the context-text
conditioning, composition routes, ASR word-span loss, and validation figures.

Streaming inference retains the encoder history in the timestamp session and
clears it when the response is reset. It requires no future audio. Use the
existing `drain_timestamp_frames` and `drain_timestamp_events` APIs to consume
incremental results. The ASR teacher supplies training and validation targets;
streaming inference runs the readout from the TTS model's attention evidence.

### Language-conditioned head selection

Enable per-head projections and language-dependent source-head gates in the
retrieved-context readout:

```bash
++model.use_attention_readout=true \
++model.attention_readout.use_attended_values=true \
++model.attention_readout.use_language_conditioning=true \
'++model.attention_readout.languages=[en,pt,es]' \
++model.attention_readout.detach_inputs=true
```

`use_language_conditioning` defaults to `false` and requires either
`use_attended_values=true` or `use_attention_composition=true`. Language gates
select contributions from individual backbone heads
before the cross-head adapter combines their projected features. The projections
are shared across languages; the gates are learned separately for each language.
The fusion also learns language-dependent weights for the readout channels.
These gates and weights operate in the alignment branch.

Training uses each ground-truth turn's language, falling back to its sample's
language. Codes are normalized to lowercase with hyphens; regional codes fall
back to a configured base language, and missing or unrecognized codes use a
shared unknown-language entry. This explicit-language mode retains its configured
registry for checkpoint compatibility. For routing from the existing context
text and its language tag without maintaining that list, use
`use_context_conditioning=true` instead. The `unknown_language_turns` metric
counts supervised readout turns whose language is absent from an explicitly
enabled language registry.

`infer_batch` uses `batch['languages']`. Streaming callers can supply languages
when initializing the batch and update them when the response language changes:

```python
state = model.streaming_init(..., languages=["en", "pt"])
state, audio_codes, phonemes = model.streaming_step(state, next_text_token)
# The update persists for subsequent steps in the same streaming state.
state, audio_codes, phonemes = model.streaming_step(state, next_text_token, languages=["es", "pt"])
events = model.drain_timestamp_events(state)
```

Language routing works with `detach_inputs` and `freeze_tts`. The existing
ASR word-span supervision, alignment figures, and frame/event timestamp APIs
continue to apply.

### Train only the readout

To add alignment to a converged TTS checkpoint, enable the readout and freeze the
existing model with one additional parameter:

```bash
++model.use_attention_readout=true \
++model.attention_readout.freeze_tts=true
```

`freeze_tts` defaults to `false` and works with every readout variant. When
enabled, only the attention readout, including its optional Q/K adapters and
fusion, has trainable parameters. Existing TTS modules stay in evaluation mode
through training-mode changes, keeping dropout disabled and running statistics
fixed. The optimized objective is the weighted readout loss; ordinary TTS losses
remain available as diagnostics. The Q/K configuration above trains 1,479,926
parameters.

Select the converged checkpoint with `pretrained_model` and start a new experiment
when switching from joint SFT, because the optimizer parameter groups change.
The `_no_AML_attention_readout_qk_adapters_frozen_tts.sub` comparison recipe
enables this mode and exposes `ATTENTION_READOUT_FREEZE_TTS`. It preserves the
Q/K-adapter recipe's data, precision, learning rate, and validation cadence.
Existing recipes and their pins remain unchanged.

## ASR word-start attention

Enable sparse attention supervision from the frozen ASR aligner's word onsets:

```bash
++model.use_asr_word_start_attention=true \
++model.asr_word_start_attention.loss_weight=0.1 \
++model.asr_word_start_attention.layers=middle \
'++model.asr_word_start_attention.heads=[0]' \
++model.ctc_timestamp_head.aligner.snapshot_path=/path/to/local/huggingface/snapshot
```

`use_asr_word_start_attention` defaults to `false`. Each word onset supervises
one nearest 80 ms audio query. The loss rewards the sum of attention over that
word's visible input BPE tokens, leaving the distribution within its token
span free. With the optional mask disabled, other query rows and heads retain
ordinary attention. Layer
`middle` selects the main backbone's middle attention layer, excluding the
acoustic-code predictor's layers; the default head is zero.

Onsets use the teacher's `ctc_start`, including the actual first-word onset
after leading silence. The input IDs must match the full-text tokenizer
offsets exactly. BPE pieces spanning words merge their word groups, and
word starts that share an audio query merge their target spans. Unavailable
causal targets, invalid mappings, and unusable audio positions are skipped
and counted. Turn offsets and the speech delay are applied once.

The objective adds `asr_word_start_attention.loss_weight * mean_anchor_loss`
to the TTS loss. It reuses the existing attention hook and ASR teacher;
enabling it adds no trainable parameters. When another ASR-dependent objective
is enabled, the same teacher forward supplies its word timings. The teacher
settings come from `ctc_timestamp_head.aligner`. It runs only to prepare
training and teacher-forced validation targets; inference retains the existing
attention calculation and streaming API.

W&B logs `train/asr_word_start_attention_loss` and
`val/asr_word_start_attention_loss`, alongside anchor and skipped-target counts.

The separate recipe ends in `_asr_word_start_attention.sub`; its experiment,
Slurm job, `srun` step, and launch examples use the same suffix. It enables
this attention loss with both CTC student heads, the binary timestamp head,
and the Glow-TTS attention loss disabled. The source recipes and their pins
remain unchanged. `ASR_WORD_START_ATTENTION_LOSS_WEIGHT`,
`ASR_WORD_START_ATTENTION_LAYERS`, `ASR_WORD_START_ATTENTION_HEADS`, and
`ASR_WORD_START_ATTENTION_QUERY_CHUNK_SIZE` override the new recipe's settings.

### Optional word-band training mask

Enable the separate soft-mask variant with:

```bash
++model.use_asr_word_start_attention=true \
++model.asr_word_start_attention.mask.enabled=true \
++model.asr_word_start_attention.mask.start_band_width=0.5 \
++model.asr_word_start_attention.mask.band_width=1.0 \
++model.asr_word_start_attention.mask.look_back_tokens=1 \
++model.asr_word_start_attention.mask.look_ahead_tokens=1 \
++model.asr_word_start_attention.mask.start_step=0 \
++model.asr_word_start_attention.mask.ramp_steps=1000 \
++model.asr_word_start_attention.mask.prior_anneal_steps=5000 \
++model.asr_word_start_attention.mask.prior_strength=1.0
```

`mask.enabled` defaults to `false`. When enabled, the loss supervises word
bands across the valid audio frames. At a word onset, the plateau contains
that word's full BPE span without additional neighboring tokens; Gaussian
falloff uses `start_band_width`. Interior frames use the whole word span plus
the backward/forward token tolerance and the broader `band_width`. Attention
can distribute freely within each plateau. Leading and trailing audio map
to the first and last word; dropped conditioning, user audio, and EOS frames
are excluded.

The same bands provide a finite Gaussian attention prior during training and
teacher-forced validation.
This favors progression through ASR word order without imposing a strict
forward-only constraint; the causal attention mask still applies. The
existing schedule ramps the word-band loss and prior, then anneals only the
prior. With the defaults above, the ramp finishes at step 1,000 and the prior
reaches zero at step 6,000; the loss remains active. Inference uses ordinary
attention and requires no ASR teacher or guidance.

With a zero training prior, supported CUDA word-band losses use optional
Triton reductions and a first-order Q/K backward pass. The implementation
retains Q/K and row statistics, recomputing score chunks during backward.
Sequence lengths and mask strides are runtime arguments, allowing batches
to reuse compiled shape buckets. CPU execution, missing Triton, active
priors, learnable attention masks, and unsupported shapes use the Torch path.

The existing query chunk control can reduce launch overhead:

```bash
++model.asr_word_start_attention.query_chunk_size=512
```

Its default remains 128. Changing the chunk size preserves the objective;
peak memory and throughput should be checked for the intended batch shapes.

The separate `_asr_word_start_attention_mask.sub` recipe enables this mode
with the timestamp and CTC student heads disabled. Its experiment and Slurm
names use the same suffix. `ASR_WORD_START_ATTENTION_MASK_*` environment
variables expose the eight mask settings above. The attention-only recipe
and its pin remain unchanged.

## CTC and teacher distillation

Enable the CTC head independently of the binary word-end head:

```bash
++model.use_ctc_timestamp_head=true \
++model.use_timestamp_head=false \
++model.ctc_timestamp_head.aligner.snapshot_path=/path/to/local/huggingface/snapshot \
++model.ctc_timestamp_head.loss_weight=0.1 \
++model.ctc_timestamp_head.ctc_weight=1.0 \
++model.ctc_timestamp_head.distillation_weight=1.0
```

`use_ctc_timestamp_head` defaults to `false`. The head uses the frozen ASR
aligner's dedicated SentencePiece tokenizer and blank ID, independently of the
TTS input tokenizer. The tokenizer is packaged with the TTS checkpoint so
inference can decode its predictions without loading the ASR teacher.
Vocabulary size, blank ID, and CTC frame interval are derived from the teacher
artifact and saved in the TTS configuration. By default, `ctc_timestamp_head.aligner`
inherits `timestamp_head.aligner`; it can also be configured directly for a
CTC-only experiment.

Each audio hidden state produces two ordered CTC distributions. With the
12.5 Hz codec and frame stacking factor one, these correspond to successive
40 ms subframes, matching the teacher's 25 Hz CTC output. The teacher's acoustic
encoder operates at 12.5 Hz and its CTC adapter upsamples by two. Both student
predictions are available during the same TTS step; this does not add a future
TTS step or guarantee 40 ms timestamp accuracy.

The objective is
`loss_weight * (ctc_weight * CTC + distillation_weight * KL)`.
The default outer weight is 0.1, with both component weights set to 1.0.
In a fresh-head A100 smoke test on three ground-truth speech samples, the
unweighted objective was approximately 41.8–51.4, adding 4.18–5.14 to the
training loss at this outer weight. This small initialization check is a
starting-point calibration, not a converged-loss target or a quality result.
CTC uses the selected reference transcript encoded with the teacher tokenizer.
Distillation matches the frozen teacher's framewise probabilities, including
blank. The teacher retains its highest-probability nonblank classes
(`distillation_topk`, default 32), blank, and the remaining probability mass as
one other category. KL is exact for this coarsened categorical distribution;
it does not distinguish individual classes in that remaining category.

The student computes projection chunks (`chunk_size`, default 128 audio frames)
and checkpoints their intermediate activations during training. Transcript CTC
uses the unique target classes, blank, and a log-sum-exp other category. This
preserves the full-vocabulary CTC objective and gradients while limiting retained
logit memory. Loss arithmetic uses FP32 when model parameters use BF16-true.

Ground-truth agent turns are processed independently and restored to the
original audio timeline. Padding, user turns, and speech EOS are excluded from
lexical CTC predictions. The existing speech-delay slice is applied once.
The CTC-only teacher path uses its encoder and CTC adapter without forced
alignment search. When both heads are enabled with matching teacher settings,
the teacher pass can provide both kinds of supervision.

During streaming, call `model.drain_ctc_timestamp_frames(state)` after each
`streaming_step()` to retrieve the new subframe token predictions and their
probabilities. `streaming_finalize()` exposes `ctc_timestamp_tokens`,
`ctc_timestamp_probabilities`, and `ctc_timestamp_lens`; batch inference exposes
the corresponding fields. These are lexical CTC predictions. Recovering word
timestamps requires matching their decoded token sequence against the available
input transcript; counting nonblank predictions does not provide recovery after
an insertion or omission. The head is an auxiliary output and does not change
audio sampling.

### Separate CTC head using the TTS input tokenizer

Enable a second output head alongside ASR-tokenizer CTC distillation:

```bash
++model.use_ctc_timestamp_head=true \
++model.use_tts_ctc_head=true \
++model.tts_ctc_head.loss_weight=0.1 \
++model.tts_ctc_head.projection_size=256 \
++model.tts_ctc_head.chunk_size=128
```

`use_tts_ctc_head` defaults to `false`. This head predicts the selected TTS
input text with the native TTS tokenizer and an appended CTC blank class.
Each audio hidden state produces two ordered predictions, as in the existing
CTC head. Its parameters and output vocabulary are independent of the ASR
tokenizer head. Both heads read the same speech-delayed audio-prediction
hidden states, and their predictions remain auxiliary outputs.

The combined objective is
`TTS_loss + ctc_timestamp_head.loss_weight * (CTC_ASR + KL)`
`+ tts_ctc_head.loss_weight * CTC_TTS`.
The comparison recipe starts with outer weight 0.1 for each head. Existing
ASR CTC and distillation component weights remain 1.0. The native head uses
the selected TTS input BPE IDs directly for ordinary CTC, excluding padding
and model control markers. It does not tokenize the transcript again.
Its global CTC supervision is independent of ASR alignment success. With
word-interval supervision disabled, enable the native head alone with
`use_ctc_timestamp_head=false` to avoid loading the ASR teacher.

`train/tts_ctc_loss` and `val/tts_ctc_loss` report the native head's loss.
`val/tts_ctc_cer` evaluates its teacher-forced predictions against the selected
lexical TTS input. When `run_val_inference=true`,
`val/tts_ctc_generated_cer` evaluates its generated CTC stream. These rates
remain separate from the ASR-tokenizer head's `ctc_timestamp` metrics and
from ASR scoring of the generated waveform.

During streaming, retrieve the native head's new frame observations with
`model.drain_ctc_timestamp_frames(state, source='tts')`. Omitting `source`
preserves the existing ASR-tokenizer head behavior. Native predictions are
available from `streaming_finalize()` and batch inference as `tts_ctc_tokens`,
`tts_ctc_probabilities`, and `tts_ctc_lens`.

The separate comparison recipe ends in `_dual_ctc.sub`; its experiment,
Slurm job, `srun` step, and example launch commands use `_dual_ctc` names.
`TTS_CTC_LOSS_WEIGHT`, `TTS_CTC_PROJECTION_SIZE`, and `TTS_CTC_CHUNK_SIZE`
override its native head settings. The vocabulary size follows the TTS
tokenizer, so this head may be larger than the ASR-tokenizer head. Chunked
projection and compact CTC probability aggregation bound retained logits.

### Optional word-interval supervision for native CTC

Use the frozen ASR aligner's word timing to add local supervision to the
native TTS-tokenizer head:

```bash
++model.use_tts_ctc_head=true \
++model.tts_ctc_head.word_interval.enabled=true \
++model.tts_ctc_head.word_interval.weight=1.0 \
++model.tts_ctc_head.word_interval.tolerance_seconds=0.08
```

`word_interval.enabled` defaults to `false`. The native head continues to
learn global CTC over the complete selected input. The additional objective
applies CTC to word-associated input BPE IDs within intervals derived from
the ASR word starts. An interval ends at the following word's start, so
inter-word silence stays with the preceding word; the final interval ends
with the audio. Initial silence belongs to the first word. Each interval
has 80 ms of timing tolerance on either side
by default, clipped to the available utterance. Both native losses use the
same two predictions per audio frame and the speech-delayed hidden states.
Mapping must recover the exact visible input BPE sequence. BPE pieces that
span word boundaries merge the affected words into one local target.
Unmappable turns and intervals too short for a valid CTC path are counted
and skipped for the local loss.

The native head's contribution is
`tts_ctc_head.loss_weight * (CTC_TTS + word_interval.weight * mean_word_CTC)`.
With both heads enabled, the ASR-tokenizer head retains its CTC and
distillation losses. One frozen ASR forward supplies both ASR posteriors and
word alignment. Enabling word-interval supervision with only the native
head also loads the frozen teacher, using `ctc_timestamp_head.aligner`
settings. Local alignment failures do not remove the global CTC target.
The added loss does not change the inference path or the streaming API.

`train/tts_ctc_word_ctc_loss` and `val/tts_ctc_word_ctc_loss` report the local
loss before the configured weights. Each eligible turn averages its
token-normalized word losses; the batch averages those turn losses.
The corresponding `tts_ctc_word_ctc_valid_intervals`,
`tts_ctc_word_ctc_infeasible_intervals`, and
`tts_ctc_word_ctc_skipped_intervals` metrics expose local supervision
coverage. The native head's CER metrics continue to evaluate its decoded
global CTC output.

The separate comparison recipe ends in `_tts_ctc_word_intervals.sub` and
uses the same suffix for its experiment, Slurm job, `srun` step, and launch
examples. It enables native CTC with word-interval supervision and disables
the ASR-tokenizer student head, keeping
the other comparison recipes intact. Override its local supervision with
`TTS_CTC_WORD_INTERVAL_WEIGHT` and
`TTS_CTC_WORD_INTERVAL_TOLERANCE_SECONDS`; their initial values are `1.0`
and `0.08`.

### CTC validation diagnostics

With `use_ctc_timestamp_head=true`, validation reports character error rates
against the exact lexical text selected for TTS, including the chosen raw or
normalized form. Greedy decoding collapses repeated CTC labels before removing
blank; padding and invalid frames do not join separate occurrences or turns.
Both reference and prediction use the existing TTS CER normalization (case,
punctuation, and whitespace), without expanding written numbers into words.

Lexical CTC excludes a terminal speech-EOS marker from its auxiliary interval,
including when packing places EOS in the final codec position. Internal EOS,
user-speech frames, and padded or incomplete turns remain excluded.
Each head logs `trimmed_terminal_eos_turns` and skipped-turn counts by reason under its existing metric prefix.

- `val/ctc_timestamp_cer`: student CTC predictions on teacher-forced GT audio.
- `val/ctc_timestamp_teacher_cer`: the teacher's CTC predictions on the same
  retained frame grid.
- `val/ctc_timestamp_generated_cer`: the generated CTC stream when
  `run_val_inference=true` and one exact input reference is available per sample.

CER is the sum of character insertions, deletions, and substitutions divided
by the total reference characters across batches and distributed ranks. It
can exceed one. Reference-character and evaluated-turn/sample counts are logged
alongside the rates; a rate is omitted when its reference-character count is zero.
Generated CER skips packed multiturn samples whose output cannot be paired
unambiguously with one reference. These metrics evaluate the CTC head; generated
speech ASR CER remains a separate metric.

The first validation batch on rank zero logs up to three
`CTC_Timestamp/Alignment_*` figures and a `CTC_Timestamp/Transcripts` table.
The figures compare teacher and student CTC emissions on the same GT speech,
including blank and prediction confidence. Repeated vocabulary IDs share a
token-identity row; the figure does not assign separate word occurrences.
PNG figures and full frame-level JSON records are also saved under
`val_audios/ctc_timestamps_step_<step>/sample_<sample>_turn_<turn>.*`.

Validation capture reuses the teacher and student projections already computed
for their losses. It retains small token/probability observations rather than
full-vocabulary logits and adds no ASR pass. Training does not capture or decode
these diagnostics.

## Binary word-end head

Enable an auxiliary frame classifier with a frozen Nemotron 3.5 Transcribe
acoustic encoder and CTC timestamp adapter as its teacher:

```bash
python examples/tts/easy_magpietts.py \
  --config-path=conf/magpietts \
  --config-name=easy_magpietts_lhotse_multiturn \
  ++model.model_type=v2 \
  ++model.use_timestamp_head=true \
  ++model.load_cached_codes_if_available=false \
  ++model.timestamp_head.aligner.snapshot_path=/path/to/local/huggingface/snapshot \
  ++model.timestamp_head.loss_weight=0.1
```

The snapshot must contain `config.json` and `model.safetensors` from
`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`. Only its mel frontend,
ASR encoder, and CTC adapter are loaded. The language model and diarization
model are not needed for aligning individual ground-truth speech turns.
The teacher stays frozen in evaluation mode and is excluded from TTS
checkpoints and optimizers. Its checkpoint precision is preserved when the
TTS model uses BF16-true; preprocessing and the CTC adapter use FP32.
Encoder and CTC attention use PyTorch SDPA to avoid compilation for each new
audio shape. The CUDA CTC search reuses kernels across frame and text lengths.

The teacher force-aligns each reference transcript to its ground-truth audio.
The batch layout selects single-turn or multiturn supervision, so multiturn
training can use single-turn validation datasets. Multiturn examples are split
into independent agent turns and the resulting
labels are restored to the original audio timeline, including fractional turn
offsets. The original cut's sample-based frame indices preserve the text/audio
packing clock across resampling. The dataset preserves each complete lexical reference at the same
raw/normalized-text selection used for conditioning, before inline phonemization
or token-channel truncation. Failed teacher alignments do not contribute
interior timestamp supervision. Turns with fewer than two mel frames are skipped
before normalization. Singleturn target waveforms are loaded even when cached
codec codes are available; `audio_16khz` can be speaker-reference audio and is
not used as a target waveform.

The output labels are `NONEND=0` and `END=1`. Each describes one acoustic
prediction frame: 80 ms with the 12.5 Hz codec and a frame stacking factor
of one. A single logit is trained with masked FP32 binary cross entropy.
An `END` marks the boundary shared by the end of one word and the next word's
raw CTC onset. These boundaries round to the nearest frame boundary; an `END`
on zero-based frame `f` marks time `(f + 1) * frame_seconds`, at that frame's end.
The first word begins implicitly at zero. The final aligned endpoint is compared
with the actual speech EOS position. Every eligible speech EOS receives an `END`
target, including when the aligned endpoint is missing or shifted. Interior word
targets remain unchanged. The existing audio-delay slice selects the hidden
state, so the timestamp channel receives the speech delay exactly once.
Multiple word ends in one bin remain a positive binary
target and are counted separately as collisions. A binary head cannot represent
how many words share that frame. Padding and failed teacher turns are excluded
from interior word supervision. Cropping does not invent a word end; an actual
speech EOS remains supervised even when the teacher alignment fails.

Teacher intervals cover the full turn: the first word starts at zero, each
word ends at the following CTC onset, and the final word ends at the exact turn
duration. Leading silence belongs to the first word, pauses to the preceding
word, and trailing silence to the last word. Original CTC emission bounds remain
available in `ctc_start` and `ctc_end` for inspection. These are word occupancy
intervals, rather than measured phonetic offsets.

The small head uses LayerNorm, a 128-unit projection, GELU, and one output.
`timestamp_head.pos_weight` controls BCE positive weighting (default 1.0).
An optional local count penalty adds a squared difference between the sum of
END probabilities and binary END targets in each fully supervised sliding
window. Enable it with:

```bash
++model.timestamp_head.local_count_loss.enabled=true \
++model.timestamp_head.local_count_loss.weight=2.0 \
++model.timestamp_head.local_count_loss.window_size=5
```

It defaults to disabled. Five frames cover 400 ms at 12.5 Hz; weight 2.0 is
a strong initial coefficient to validate, not a tuned optimum. The timestamp
objective is `BCE + weight * local_count_loss`; `timestamp_head.loss_weight`
scales that complete objective. Invalid frames break windows, and speech EOS
can close a window but cannot occur inside one, keeping turns independent.
Sequences shorter than the window retain BCE supervision. Genuine adjacent
ENDs remain valid, and target counts use binary frame labels after collisions.
The penalty is computed in FP32 and adds no inference state or lookahead.
It constrains expected counts, not the number of thresholded END events.
When enabled, `timestamp_bce_loss`, `timestamp_local_count_loss`, and
`timestamp_local_count_loss_weighted` are logged under both `train/` and `val/`.

To supervise word-count progress throughout a turn, enable the cumulative
trajectory loss instead:

```bash
++model.timestamp_head.local_count_loss.enabled=false \
++model.timestamp_head.cumulative_count_loss.enabled=true \
++model.timestamp_head.cumulative_count_loss.weight=32.0 \
++model.timestamp_head.cumulative_count_loss.delta=1.0
```

It defaults to disabled. The head accumulates `sigmoid(logit) - binary_target`
on the existing audio prediction grid and applies Huber loss to the cumulative
error at every supervised frame. Counts start at zero, include speech EOS,
and reset after EOS and across invalid regions. A missed or extra END therefore
affects the remaining trajectory until another error compensates it; a short
timing shift affects only the intervening frames. Genuine adjacent ENDs remain
valid. Each frame's Huber contribution is divided by the length of its valid
region before the FP32 supervised-frame mean. This controls the growth of
cumulative gradients on long turns while preserving raw boundary counts and
the minimum of the objective. Empty supervision receives a differentiable zero.
The loss adds no inference state or lookahead.

Weight 32.0 is a strong starting coefficient for this length-normalized loss,
with Huber delta 1.0 measured in boundary-count units. It requires validation
on generated speech. The complete objective is
`BCE + local_weight * local_count_loss + cumulative_weight * cumulative_count_loss`
for enabled terms, scaled by `timestamp_head.loss_weight`. Both count losses
can be enabled independently. `timestamp_cumulative_count_loss` and
`timestamp_cumulative_count_loss_weighted` are logged under `train/` and `val/`,
along with raw BCE. This constrains expected counts; measure thresholded END
counts and timing on generated audio to establish its effect on duplicates.

`train/timestamp_loss`, `val/timestamp_loss`, supervised-frame accuracy,
valid/invalid turn counts, boundary collisions, and supervised-frame counts
are logged. This is an experimental training target; successful forced
alignment does not establish the accuracy of a newly trained causal head.
Per-class counts and recall help distinguish boundary learning from predicting
only the most frequent class. Training metrics share one distributed reduction.
`timestamp_missing_end_markers` counts turns whose terminal control marker was
overwritten or truncated during packing; their interior word targets remain usable.
`train/timestamp_eos_alignment_missing_count` counts eligible speech EOS positions
without a matching aligned terminal. `train/timestamp_eos_alignment_missing_percent`
reports their percentage using globally reduced missing and total counts.
`train/timestamp_eos_alignment_extra_count` counts aligned terminals away from EOS.
These diagnostics measure target corrections, separately from the head's EOS recall.

`use_timestamp_head` defaults to `false`. The head can coexist with the
existing aligned BPE head and attention loss. Its predictions do not affect
audio sampling or feed tokens back into the decoder.

Limit the teacher's padded acoustic batch with
`timestamp_head.aligner.max_batch_size` (default 8) and
`max_batch_duration` (default 120 seconds). A single turn longer than that
budget retains its full context. `measure_timings=true` synchronizes CUDA
to measure preprocessing, encoder, CTC preparation, and forced alignment;
leave it disabled for normal training.

The teacher batches languages with the same alignment-unit policy and allows
up to `ctc_max_batch_elements=134217728` vocabulary values per decoder call
(512 MiB in FP32). Set a smaller budget to reduce temporary memory.
`use_cuda_alignment=true` uses batched Triton Viterbi search when available,
including the native anchor bands for long turns. CPU execution and unsupported
records retain the existing search. Set `use_cuda_alignment=false`,
`group_languages_by_policy=false`, and `ctc_max_batch_elements=16777216`
to restore the original batching and CPU alignment settings.

The frozen teacher shares its additive attention bias and RoPE position IDs across
layers within each encoder forward. These caches belong to that forward's mask,
so subsequent batches rebuild them for their own lengths and devices. The existing
encoder/CTC precision, full acoustic context, resampling, and word intervals are
preserved. This optimization is automatic and requires no recipe changes.

## Inspect reference-word alignments

Prepare a JSONL manifest with `id`, `audio_filepath`, `text`, and `language`
(`en`, `pt`, or `es`, for example), then run:

```bash
python examples/tts/inspect_nemotron_timestamp_aligner.py \
  --manifest /path/to/samples.jsonl \
  --model-path /path/to/local/huggingface/snapshot \
  --batch-size 8 \
  --output-json /path/to/alignments.json \
  --output-html /path/to/alignments.html
```

The standalone HTML embeds the audio. Clicking a word plays exactly its
aligned interval; full recordings, interval tables, and teacher diagnostics
are also available. An existing result JSON can be rendered again with
`--alignments-json` instead of running the teacher again.

## Validation diagnostics

With W&B enabled, the first validation batch on rank zero logs up to three
valid speech turns:

- `Timestamp/Alignment_*`: ASR word occupancy, the head's cumulative word
  position, and `P(END)` with reference and predicted boundaries.
- `Timestamp/GT_reference_*`: ground-truth speech with clicks at ASR word ends.
- `Timestamp/GT_predicted_*`: the same speech with teacher-forced head clicks.
- `Timestamp/Generated_predicted_*`: generated speech with its own head clicks,
  when `run_val_inference=true`.

Plots, marked WAV copies, and frame-level JSON diagnostics are also saved under
`val_audios/timestamps_step_<step>/`. The JSON includes reference words,
probabilities, supervision masks, and predicted end times. Generated recordings
use their own audio duration and predicted boundary classes.

Clicks are short tapered tones, including a clipped tone at the waveform end
when an END is actually predicted there. The displayed word position follows
the raw boundary count; missing and extra ends remain visible. Word identity
is inferred from reference order. Plots show at most 800 frames and 80 word
positions; audio and JSON retain the complete turn. The existing alignment is
reused, and all capture and rendering is limited to validation examples.

## Passive inference output

For checkpoints trained with the head enabled, `infer_batch()` returns
`predicted_timestamp_classes` and `predicted_timestamp_classes_lens` on the
generated audio decoder grid, including the terminal EOS step when generated.
Streaming state accumulates these classes and
`streaming_finalize()` returns `timestamp_classes` and
`timestamp_classes_lens`. These are predicted boundary classes; word-to-text
assignment and timestamp accuracy must be evaluated separately.

Begin the first word at time zero. Each predicted `END` closes the current word
and opens the next word at the same timestamp. The terminal `END` accompanies
speech EOS and closes the final word at the actual audio duration. This
allows consumers to receive word-end updates during streaming without waiting
for a separate start event or assigning silence its own class.
