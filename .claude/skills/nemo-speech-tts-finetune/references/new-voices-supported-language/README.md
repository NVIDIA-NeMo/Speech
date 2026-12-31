# Task: New Voices (One or More) in a Supported Language

Goal: add one or more speaker voices to the NemotronTTS release in a language it speaks (the language table,
`references/new-voices-supported-language/data.md`), from synthetic or real recordings. Follow [Choose the fine-tuning method for new voices](../../SKILL.md#choose-the-fine-tuning-method-for-new-voices) before choosing a training procedure. For embedding-only, follow the [per-voice fitting and selection procedure](embedding-only.md). For full fine-tuning, use the checkpoint training procedure below. Evaluate each custom voice separately.

## Data (with `references/new-voices-supported-language/data.md`), per voice

- **Aim for at least ~1 h of clean speech per voice.** Include examples of difficult text the product will read. With less, see the held-out sizes below.
- Hold out ~100 utterances for validation and ~100 for test per voice, on top of the ~1 h for training. With less
  data, hold out fewer (starting point, not yet validated: ~50 + ~50; ~25 + ~25 below ~30 min of recordings) and tell the user that the test
  numbers are then less precise. Voices that read the same sentences: hold out every voice's validation and test
  sentences from the training data of all voices (`references/new-voices-supported-language/data.md`).
- Difficult sentences like the product's inputs (long numbers, repeated words) help if the user has them; transcripts
  in spoken form (`references/new-voices-supported-language/data.md`).
- **For products that use short replies, aim to include 150–200 short utterances (1–2 words) per voice.**
  - Real recordings: use their own short clips (1–2 words) or record a short list (yes / no / thanks /
    names / numbers / the product's typical replies).
  - Synthetic voices: the user generates them with the same voice.
  - With fewer short clips, use the available recordings and offer the one-word evaluation set.
- Reference clips: training = most similar other clip of the same speaker, ≥ 3 s; utterances of ≥ 3 s below 0.6
  similarity are dropped; validation / test / serving = the clip(s) the user chooses from 5 proposed typical clips or
  adds, else the 5 proposed clips (`references/new-voices-supported-language/data.md`).
- Training data: one input config with one Lhotse group holding all the voices of a language; each voice's share of
  the training steps is its hours ÷ the total hours. One group per voice (equal shares) only when the user asks for it
  (`references/new-voices-supported-language/data.md`).

## Full fine-tuning (with `references/new-voices-supported-language/training.md`)

Train the speaker encoder and the rest of the model together. Restore a supplied encoder along with the other pretrained weights. For a release missing its encoder, initialize one and use two learning rates
(default; `model.optim_param_group_rules`, `references/new-voices-supported-language/setup.md`). Launch with `--config-name=easy_magpietts_finetuning` and the
overrides of `references/new-voices-supported-language/training.md`, with one validation set holding every voice's validation lines (same number per voice).

| Setting | Value | Note |
| --- | --- | --- |
| Rest of the model LR | 5e-6 | pretrained weights: keep the update small |
| New speaker encoder LR | **5e-5** | randomly initialised |
| Learning rates | 5e-6 for pretrained parameters | For a new encoder, add `'+model.optim_param_group_rules.speaker_encoder.param_names=[speaker_encoder.*]'` and `'+model.optim_param_group_rules.speaker_encoder.lr=5e-5'` when the implementation supports per-module rates. |
| `train_shuffle_context_embedding_prob` | 0.1 (config default; keep) | |
| `use_speaker_encoder` | true | restore the released encoder if present; initialize only an absent encoder |
| `cfg_unconditional_prob` | default | keep |
| Checkpoint selection | validation loss, early stopping after 5 checks, 2 lowest-loss checkpoints kept, then the rule of `references/new-voices-supported-language/training.md` | |
| `val_check_interval` | 50–500 steps: about one pass over the training data (total training hours × 3600 / `batch_duration`), rounded down to 50, 100, 200, 250 or 500 (these divide `trainer.limit_train_batches` = 1000, so the checks are evenly spaced); e.g. 50 up to ~2.7 h, 100 at ~2.8–5.5 h, 200 at ~5.6–6.9 h, 250 at ~7–13.8 h, 500 from ~13.9 h | larger intervals space the 2 kept checkpoints further apart and delay early stopping by 5 × the interval; must not exceed `trainer.limit_train_batches` (1000) |
| `max_steps` | 20000 (upper bound) | early stopping ends the run |

Verify all pretrained tensors restore exactly. Any freshly initialized tensors must belong to the explicitly added encoder. Verify the optimizer groups against the chosen learning rates.

Voices in one model:
- A voice with much less data than the others gets a smaller share of the training: tell the user the
  shares before training; if that voice comes out clearly worse, offer to add data for it, to train it alone, or to give every voice the same
  share (one group per voice, `references/new-voices-supported-language/data.md`).
- At inference the voice is chosen only by its reference clip (there is no speaker id).

## Evaluation report (with `references/new-voices-supported-language/evaluation.md`), per voice

There are no pass / fail thresholds: report each number next to its references and let the user judge. Ask at the
start whether the user has a target (e.g. "CER no higher than X", "not worse than the release", a voice similarity
level) and compare with it if they do. Ask also whether to run the hard set and the one-word set, and whether the user has their own texts for them (or recordings). Use the
user's texts as they are, with the number matching of `references/new-voices-supported-language/evaluation.md`; with recordings, evaluate them as
another test set. Otherwise build the sets as `references/new-voices-supported-language/evaluation.md` describes. Default: not run. Every number is
standalone evaluation, 3 repeats, CFG off, for each voice on its own sets and reference clips. Report each model's
number with the ± of the evaluator's CSV (`all_experiment_metrics_with_ci.csv`, a t-interval over the 3 repeats); for
a CER computed outside the evaluator (number matching, Hindi with combining marks), compute the same interval over
the 3 repeats.

| Report | Set | Numbers | References shown next to it |
| --- | --- | --- | --- |
| Voice similarity | ~100 test utterances × 3 repeats, the voice's reference clips | `ssim_pred_gt_avg` | `ssim_gt_context_avg` (how similar two real recordings of the voice are) |
| Intelligibility | same outputs | cumulative CER (`cer_cumulative`) | the real recordings' CER (`cer_gt_audio_cumulative`) and the release's CER on the same set |
| Broken outputs | every set that was run | one line: runaway, empty, silent and far too long outputs (count and %), from the wav files (`references/new-voices-supported-language/evaluation.md`, "Metrics") | 0 expected |
| Regressions (optional) | same outputs | test sentences the release reads correctly in every repeat but the fine-tuned voice misreads in at least one | the release's transcript of each |
| Hard sentences (optional) | ~300 items from ~200 sentences | CER, % repeated, % missing words | the release on the same set |
| One-word inputs (optional) | ~60 words × ≥ 5 items | cumulative CER (`cer_cumulative`) first, then % failed outputs (read wrongly or broken), also after listening | the release on the same set |

**Baseline:** Evaluate the release as shipped on every reported set using the same reference clips, ASR and settings. If the final release is unavailable, record the release comparison as pending and proceed with the custom-voice evaluation. It separates two causes that look the
same in a CER number: errors the release also makes on the same sentences (errors shared with the base model) and errors the fine-tuned voice makes where the release is right (a regression from
fine-tuning). When the release lacks a speaker encoder, report its CER as the baseline. For a release that can condition on reference audio, include its speaker similarity under that condition.

How to read the report (write one line of this next to each number):
- Voice similarity: close to the real recordings' value is good; expressive voices and short clips have low values
  on both sides.
- Intelligibility: the ASR also makes errors on the real recordings; a clone close to their CER and below the
  release is good. Cumulative CER = all character errors ÷ all reference characters over the set and repeats
  (`references/new-voices-supported-language/evaluation.md`, "Metrics"). Use the variation across repeats and listen to the worst items before drawing conclusions. With Whisper, compare numbers only after the number
  matching of `references/new-voices-supported-language/evaluation.md`.
- Broken outputs (always counted; a few seconds on CPU): the ASR hears only the first 30 s of an output, so a runaway
  can hide behind a low CER; count them from the wav files (`references/new-voices-supported-language/evaluation.md`, "Metrics"). Listening to
  each one and looking for the cause is optional, when the user wants the analysis.
- Regressions (optional: when the user wants the analysis, or the CER is above the release's): list each one with the
  release's and the fine-tuned transcript, and the audio to listen to.
- Several voices: one row per voice; tell the user if one voice is clearly worse than the others.
- Hindi: report CER both as the evaluator computes it and with combining marks kept (`references/new-voices-supported-language/evaluation.md`).

## What to try

**Embedding-only.** The selected tensor supplies the custom voice at inference. Changing a reference clip cannot change that tensor.

- **Low speaker similarity.** Verify the voice key, selected embedding and source checkpoint against the ledger. Listen to the training recordings for mixed speakers or inconsistent delivery. If the data needs correction, refit the affected voice on the same frozen checkpoint and select its embedding on validation.
- **Reading errors or broken short replies.** Listen to the failures and check the transcripts and training coverage for the affected patterns. For applications with number readback, check whole phone numbers or codes separately from short replies. After a refit, compare on the same held-out scripts.
- **Shared serving is required.** Keep the shared checkpoint and released voice embeddings fixed. If the custom voice still misses its quality target, report the remaining errors. Consider a dedicated model only if the customer confirms that a separate deployment is acceptable.

**Full fine-tuning.** For a tuned checkpoint using reference audio, use the table below.

| What the report shows | What to try |
| --- | --- |
| Voice similarity far below the real recordings' value | other / longer (≥ 4 s) reference clips; check the training clips are the target speaker; more data |
| CER above the release, or a long regression list | listen to the regressions (ASR error or real mistake?); evaluate the other kept checkpoint; more data; run the optional ASR data check to find bad transcripts |
| Hard sentences worse than the release | more data; offer the user another reference clip (per-clip results, `references/new-voices-supported-language/evaluation.md`) |
| One-word inputs: many failed outputs | add / increase short utterances; if many outputs are silent, also cut long leading silence in the data (`references/new-voices-supported-language/data.md`) |
| Broken outputs | listen to them; check the training clips' trailing silence (≥ ~0.2 s, none over ~1 s) and short utterances; evaluate the other kept checkpoint; more data. |
| One voice clearly worse than the others in a shared model | check that voice's recordings and training coverage; compare with a one-voice model only if a separate deployment is acceptable |
| Training stops very early | check `val_check_interval` and patience; confirm the two LR groups in the log |

Change one thing at a time; record it in the ledger.

More data later: retrain from the release with all the data and the same settings, keeping the validation / test sets
and the reference clips so the two models can be compared; continuing from the fine-tuned model is untested.

## Pitfalls

- Check the names, shapes and restore counts against this checkpoint and the intended optimizer groups.
- Do not change `ignore_phoneme_languages`: new voices use the checkpoint's language routing as is.

## Recipe boundaries

For full fine-tuning, train the encoder and backbone together using the learning rates above. Use customer-provided training data and evaluate with CFG off. Treat other training schedules or additional data sources as separate experiments.
