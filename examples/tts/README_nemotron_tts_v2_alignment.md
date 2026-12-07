# Nemotron-TTS V2 alignment and streaming timestamps

## Training

Enable a small, jointly trained ST-TTS flow aligner to supervise selected
main-backbone attention heads with its monotonic alignment search (MAS) path.
Its VITS relative-position Transformer learns from detached conditioning-text
embeddings and codec latents. The aligner uses the same BPE input as the backbone.
The flow uses 80 acoustic channels by default. Codec latents with another width
pass through a shared, learnable orthogonal projection before the flow and
codec-reference speaker encoder. Matching widths use an identity mapping.
Speaker conditioning through attentive statistics pooling defaults to enabled;
set `model.aligned_text_aligner.use_speaker_conditioning=false` to disable it.

Add these overrides to the usual V2 training command:

```bash
++model.use_attention_alignment=true \
++model.attention_alignment.layers=middle \
++model.attention_alignment.heads=[0] \
++model.attention_alignment.loss_weight=0.1
```

The middle layer counts full-attention layers in the main backbone. Additional
acoustic-code predictor layers are separate. By default, the aligner starts at
step zero; attention supervision starts at 10,000 steps and ramps over 1,000.
A temporary training prior anneals away over 5,000 steps. `look_back_tokens` and
`look_ahead_tokens` widen the target band for local text-order differences.

To initialize from an existing ST-TTS/relative-Transformer aligner archive:

```bash
++pretrained_model_text_speech_aligner="$ALIGNER_CHECKPOINT" \
++model.attention_alignment.start_step=0 \
++model.attention_alignment.ramp_steps=0
```

This loads only aligner weights and keeps the current architecture and speaker
conditioning configuration. It reuses V2's partial initialization helper: matching
tensors are loaded, overlapping rows are copied when trailing dimensions match,
and missing or incompatible weights retain their current initialization. The
loader logs partial copies and skipped weights. A new codec projection is trained
when the source checkpoint has none. A checkpoint without aligner weights is
rejected. Keep the default warmup when adapting a pretrained aligner to a new
codec. The text encoder, flow, projection, and speaker encoder remain trainable.
Logs include `aligner_nll`, `attention_alignment_loss`, valid-turn/causal-frame
fractions, and the fraction of tokens assigned one frame.

### Readout word-mask loss

For an attention-readout recipe, enable a soft word-band target with:

```bash
++model.attention_readout.word_mask.enabled=true \
++model.attention_readout.word_mask.start_band_width=0.5 \
++model.attention_readout.word_mask.band_width=1.0 \
++model.attention_readout.word_mask.look_back_tokens=1 \
++model.attention_readout.word_mask.look_ahead_tokens=1
```

`word_mask.enabled` defaults to `false`, preserving the strict word-span loss.
This option changes only readout supervision; it adds no forward attention prior
or schedule. With `attention_readout.detach_inputs=true`, the readout learns from
detached evidence while TTS continues training through its own objectives. Keep
`use_attention_alignment=false` and `use_asr_word_start_attention=false` for a
readout-only experiment.

At each ASR-labelled word onset, the flat target band covers that word's full BPE
span. Interior frames widen the band by the configured backward/forward token
counts. Outside this band, target weight falls off as a Gaussian, with standard
deviation `start_band_width` at word onsets and `band_width` elsewhere. Widths and
distances count input BPE occurrences, not seconds or vocabulary IDs.

For band $J_t$, distance $d(i,J_t)$ to its nearest token, and valid frames $V$:

$$
w_{ti}=\exp\!\left(-\frac{d(i,J_t)^2}{2\sigma_t^2}\right),\qquad
L_{\mathrm{readout}}=-\frac{1}{|V|}\sum_{t\in V}
\log\sum_{i\in\mathrm{visible\ text}}p_{ti}w_{ti}.
$$

The Gaussian weights are unnormalized; blank has zero target weight and remains
in the prediction denominator. The existing `attention_readout.loss_weight`
scales this loss. All BPEs inside a word share full target weight, so this does
not impose an ordering among that word's BPEs or guarantee a monotonic path.
Reported accuracy still uses the original word span.

### Readout detachment schedule

To let the alignment loss update the TTS backbone after 10,000 optimizer steps:

```bash
++model.attention_readout.detach_inputs=true \
++model.attention_readout.detach_until_step=10000 \
++model.attention_readout.freeze_tts=false
```

Inputs remain detached while `global_step < 10000` and attach at step 10000.
Gradient clipping switches from separate TTS/readout norms to the joint norm at
the same step. Checkpoint resumes use the restored global step. The
`train/attention_readout_detach_inputs` metric changes from 1 to 0 at the switch.
The default `detach_until_step=null` keeps the configured `detach_inputs` behavior.
An integer schedule requires `detach_inputs=true`, `freeze_tts=false`, and
`blank_alignment.enabled=false`; zero attaches immediately.

### Readout START/CONTINUE head

Add a binary word-onset prediction to the readout with:

```bash
++model.attention_readout.detach_inputs=true \
++model.attention_readout.boundary_head.enabled=true \
++model.attention_readout.boundary_head.projection_size=128 \
++model.attention_readout.boundary_head.pos_weight=3.0 \
++model.attention_readout.boundary_head.loss_weight=0.1
```

`boundary_head.enabled` defaults to `false`. The head reuses `TimestampHead` and
its FP32 weighted binary cross-entropy. It receives posterior-weighted hidden
features from the readout's causal encoder. With a 144-dimensional readout and
a 128-dimensional projection, it adds 18,977 parameters. Its loss is added as
`boundary_head.loss_weight * BCE`, separately from the weighted word-span loss.

START is `1` at each quantized ASR word onset; CONTINUE is `0` on other valid
audio frames, including leading silence. The target uses the same ASR pass,
word-to-BPE mapping, utterance offsets, and speech delay as readout supervision.
EOS is excluded. These differ from the existing TTS timestamp head's word-END
targets, which also mark EOS. Starts sharing one audio frame are merged by the
existing mapper and counted in the readout collision metrics.

With detached inputs, the boundary loss trains the readout and its new head while
TTS trains through its own losses. The word-position distribution remains available
alongside the binary prediction. Validation logs START precision/recall/F1 and
adds a START-probability panel to the readout alignment figure. The head's features
use current and past frames; requesting them retains the causal encoder's existing
streaming cache. No additional lookahead is introduced.

The word-mask loss and boundary head can be enabled independently or together.
For an isolated boundary-head comparison, leave `word_mask.enabled=false`.

### Blank-aware monotonic readout

To supervise word starts, word ends, and intervening silence on the detached
readout, use:

```bash
++model.attention_readout.detach_inputs=true \
++model.attention_readout.word_mask.enabled=false \
++model.attention_readout.blank_alignment.enabled=true \
++model.attention_readout.blank_alignment.boundary_tolerance_frames=1 \
++model.attention_readout.blank_alignment.min_silence_frames=3 \
++model.attention_readout.blank_alignment.monotonic_loss_weight=1.0 \
++model.timestamp_config.blank_threshold=0.5
```

`blank_alignment.enabled` defaults to `false`. This is an alternative to the
word-mask objective and requires detached inputs. It reuses the existing ASR
teacher and the readout's final blank column, adding no prediction parameters.
The START head can be configured independently.

Targets use the teacher's preserved `ctc_start` and `ctc_end`, rather than public
intervals that extend to the next word's start. Starts and ends have a tolerance
band, measured in decoder query positions. Only sufficiently long gaps outside
the guarded word intervals receive confident blank targets; uncertain boundary
frames remain flexible. ASR CTC blank emissions inside a word are not silence
targets. BPEs spanning multiple words retain the existing grouped-word mapping.

The objective combines frame-level word/blank supervision with a CTC forward sum
over ordered word occurrences. Each word emission sums its native BPE span; an
OTHER class retains probability excluded by the time masks. The monotonic term
is normalized by the valid audio-frame count and scaled by
`monotonic_loss_weight`; `attention_readout.loss_weight` scales the combined loss.
Infeasible paths are counted and skipped with a finite, differentiable zero.
The validation figure shows speech spans and explicit blank regions alongside
the predicted alignment; blank precision, recall, and F1 are logged separately.

For timestamp extraction, `timestamp_config.blank_threshold` defaults to `null`,
preserving existing checkpoints. A configured threshold enables explicit blank
decisions from the readout. Enabling `blank_alignment` selects `0.5` when the
setting was omitted; an explicit value, including `null`, is preserved. Blank
frames have `status="blank"`, a null
`token_index`, and `blank_probability`. They close the active span and retain
alignment progress, suppressing forced progress during silence. Frame and event
updates continue through the existing `drain_timestamp_frames` and
`drain_timestamp_events` APIs, including vLLM timestamp packets.

This adds no audio lookahead. A word end is finalized when a following blank or
next-token observation arrives. Boundaries remain estimates at the audio-frame
resolution; monotonic extraction can still miss a word when its evidence is
absent. Evaluate word-boundary timing and missed words as well as the loss.

### Aligned BPE prediction head

Enable the factorized BPE output head independently of attention supervision:

```bash
++model.use_aligned_text_head=true \
++model.use_attention_alignment=false \
++model.aligned_text_loss_weight=1.0
```

Set both feature flags to `true` to train both objectives. They share one acoustic
aligner and MAS path, and the aligner likelihood is included once in the total
loss. Both flags default to `false`. The head predicts the same BPE transcript
used for text conditioning, including whichever raw or normalized input the
data loader selects.

The aligner trains from the first step. The head initially predicts right-padded
text within each valid speech turn, then switches to MAS-repeated BPE targets at
`model.start_aligner_text_head_steps` (default `10000`). Set this to `0` when
starting immediately with a pretrained aligner. Head supervision uses the same
backbone positions and speech delay as audio prediction, including the audio EOS
slot. Training and validation log `aligned_text_loss` and
`aligned_text_curriculum_active`.

The head uses a 128-dimensional projection and computes FP32 cross-entropy in
checkpointed chunks of 128 frames. Configure these with `aligned_text_head_dim`
and `aligned_text_head_chunk_size`. Its predictions are output-only; text tokens
are never fed into the audio generation loop and do not control stopping.
Streaming consumers can read the current prediction from
`state.all_aligned_text_predictions[-1]` when an audio step is emitted.
`streaming_finalize` returns `aligned_text_tokens` and `aligned_text_tokens_lens`;
`infer_batch` exposes `predicted_aligned_text_tokens` and
`predicted_aligned_text_tokens_lens`. These repeated token IDs use the stacked
audio-step grid and are cropped to the generated audio.

With a W&B logger, enabling the head also logs the first three valid turns from
the first validation batch on rank zero. `Aligned_Text/Alignment_0` (and `_1`,
`_2`) shows the MAS teacher beside the head's BPE probabilities, with text on the
horizontal axis and speech time in seconds on the vertical axis. Identical BPE
IDs share probability values across their text occurrences; the prediction panel
does not infer a unique occurrence from the token ID. These are teacher-forced
validation predictions. The caption identifies the current head-target curriculum.

`Aligned_Text/Tokens_0` (and `_1`, `_2`) contains each frame's predicted and target
token IDs/pieces, probability, time interval, and supervision mask. Figures use
max pooling for long turns while tables retain the frame sequence. Diagnostics
are detached and projected in chunks only for these logged examples. Head-disabled
runs and runs without W&B preserve their usual validation computation.

## Training precision

V2 supports `bf16-true` and `16-true` training. The codec, quantizer conversion,
resampling, evaluation models, and acoustic aligner remain in FP32; the backbone
and prediction heads use the requested dtype. Token losses accumulate in FP32.

With the default AdamW optimizer, enable its fused implementation and use an
epsilon representable in FP16:

```bash
trainer.precision=bf16-true \
++model.optim.fused=true \
++model.optim.eps=1e-4
```

Change `trainer.precision` to `16-true` for FP16. AdamW moments follow parameter
precision in these modes. Existing mixed-precision recipes and optimizer defaults
are unchanged.

## Evaluation text selection

Set `load_normalized_text_percent` per dataset in the JSON passed to
`--datasets_json_path`, for both single-turn and multiturn evaluation:

```json
{
  "en_raw": {
    "manifest_path": "/path/to/manifest.json",
    "audio_dir": "/path/to/audio",
    "language": "en",
    "load_normalized_text_percent": 0.0
  }
}
```

Use `0.0` for raw `text`, `1.0` for `normalized_text`, or a probability between
them to sample the input per example/turn. Missing normalized text falls back to
raw text, including missing entries in multiturn lists. Omitting the key defaults
to `1.0` (normalized text) for both single-turn and multiturn evaluation.
Saved evaluation manifests record the selected input separately from the
normalized CER/WER reference. Use distinct dataset names for raw and normalized
runs to keep their output directories separate.

## Multi-GPU evaluation

The shared inference entrypoint supports V1 and V2 checkpoints. Use `torchrun
--standalone --nproc_per_node=8 examples/tts/magpietts_inference.py` with the usual
`--model_type easy_magpie` arguments. Single-turn and multiturn generation shard
samples across GPUs; `--batch_size` is per GPU. Multiturn requires batch size one.
Rank zero merges outputs and runs evaluation. Single-turn outputs retain their
original manifest order, selected input text, and timestamps. Empty shards are
supported. Plain `python` keeps the single-process path.

Use `--codec_decode_batch_size 1` to decode generated codes one sample at a time
while preserving the TTS generation batch size. This reduces peak codec decoder
activation memory for long outputs; each group is cropped to its longest valid
sequence. `0` decodes the full batch, and omitting the option preserves the
checkpoint's setting (default `0`). The shared codec helper supports both V1 and
V2. For the single-node recipe, keep `NODES=1` with the standalone launcher.

## Streaming timestamps

Recording is opt-in and observes one attention head during ordinary generation.
External V2 inference/evaluation accepts `--save_timestamps`; each waveform gets
an adjacent `.timestamps.json`, referenced by `timestamps_filepath` in evaluation
manifests. Native consumers can drain updates after every decoding step:

```python
model.eval()
model.configure_timestamps(enabled=True)
state = model.streaming_init(...)

while not state.finished.all():
    state, audio_codes, phonemes = model.streaming_step(state, next_text_token)
    frames = model.drain_timestamp_frames(state)
    events = model.drain_timestamp_events(state)
    # Deliver audio and consume alignment updates before the next step.

output = model.streaming_finalize(state)
final_events = model.drain_timestamp_events(state)
all_frames = output.timestamps[0]["frames"]
```

Frame records identify `batch_index`, `turn_index`, `frame_index`, `token_index`,
`token_id`, and the backbone `text_key_position`. They contain the audio interval
`[start, end)`, `emitted_at`, instantaneous full-key attention confidence, forced
status, and the covered codec-frame indices. A 25 FPS codec with stacking factor
two produces one shared alignment observation per 80 ms audio step, using current
and past attention. Partial final steps are clipped before publishing records.

Token records retain their observed spans. Missing estimates have null times;
forced approximations have `confidence=0`, with raw scores retained in
`attention_confidence`. Scores are uncalibrated estimates. Saved turn crops rebase
times and codec indices while preserving source indices and actual availability.

The frame and token-event queues drain independently and accept `batch_indices`.
Final output retains frame history by default. A consumer storing its own frames
can set `retain_frame_history=False`. Each stream keeps the configuration selected
at `streaming_init`; `get_timestamp_turn_indices(state)` reads turn metadata cheaply.

```yaml
timestamp_config:
  enabled: false
  retain_frame_history: true
  layer: middle
  head: 0
  method: monotonic
  confirmation_frames: 2
  force_progress: true
  progress_threshold: 0.5
  skip_penalty: 6.0
  min_confidence: 0.0
  min_text_mass: 0.0
  min_margin: 0.0
```

For a new response, call `reset_timestamp_turn(state)` before text warmup.
Response-text warmup through `streaming_step(..., prefill_like_step=True)` also
needs `timestamp_text_warmup=True`. User/profile prefill remains outside the
response token sequence. The external multiturn runner handles these transitions.

`tts.modules.aligner` contains the flow aligner, relative-position Transformer,
codec speaker encoder, MAS, and training/checkpoint helpers.
`tts.modules.attention_alignment` contains attention supervision and streaming
estimation, including `build_token_timestamps` for waveform crops and token labels
and `save_token_timestamps` for adjacent JSON files. Both features default to disabled.
