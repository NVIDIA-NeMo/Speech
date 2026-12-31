---
name: nemo-speech-tts-finetune
description: "Guide NeMo Speech users through fine-tuning NemotronTTS checkpoints, currently for new voices in a language the checkpoint speaks, from data preparation to an evaluated checkpoint or per-voice embedding. Use to prepare TTS fine-tuning data, train and select a checkpoint, export and evaluate it against the real recordings and the release, or diagnose a fine-tuned voice that sounds wrong."
license: Apache-2.0
---

# NeMo Speech TTS Fine-Tuning

Use this skill when a user wants to fine-tune a NemotronTTS checkpoint: prepare data, train, select
and export a checkpoint, evaluate it, and decide what to change next. Also use it to diagnose a fine-tuned model that
sounds wrong (mispronounced words, cut-off or overlong outputs, weak one-word replies).

## Choose the task first

Every task shares the stages below, but hyperparameters, data requirements and evaluation reports are task-specific and
live only in the task file. **Never carry values from one task to another without validation.**

| Task | Status | Task file |
| --- | --- | --- |
| New voices (one or more) in a language the checkpoint already supports | ✅ supported: the release's 12 languages (`references/new-voices-supported-language/data.md`, language table) | `references/new-voices-supported-language/README.md` |

Requests outside these tasks (e.g. a language the checkpoint does not speak) are not covered: say so, and do not
apply this task's values to them. Run the task file's whole evaluation checklist for every language.

Each task is self-contained in its own folder `references/<task>/`: the task file `README.md` (goal, data needs,
method, evaluation report, what to try, pitfalls) and one file per stage (`setup.md`, `data.md`, `training.md`,
`evaluation.md`). Use only the files of the chosen task; tasks share no reference files. A new task is added as one
row here plus its own folder, started as a copy of `references/new-voices-supported-language/` and then changed
freely, and, only if the task needs a different model or training setup, its own config in
`examples/tts/conf/magpietts/`. Changing one task's files never changes another task. When a fix applies to every
task (e.g. the container launcher in `setup.md`), apply it in each task folder and compare the folders' copies (`diff`).

## Choose the fine-tuning method for new voices

Explain both methods in the user's language. Full fine-tuning adapts the model weights and produces a dedicated checkpoint. Embedding-only learns a per-voice tensor with a default length of T=64 context positions and the checkpoint's embedding width. Only that tensor learns, which limits how much it can change pronunciation or delivery.

- **Customer and released voices on one model.** Use embedding-only tuning when both must share a checkpoint or the deployed model weights must stay fixed. Each customer voice adds one learned embedding. The model weights and released voice embeddings stay unchanged.
- **Voice applications with short replies or number readback.** Try embedding-only tuning first. On held-out customer scripts, check that each phone number or verification code is read correctly from start to finish. Listen separately to short replies for clarity and voice quality. If quality falls short and a dedicated checkpoint is acceptable, try full fine-tuning and compare on the same scripts.
- **Voices in a new domain or voices with an expressive style, such as character voices in games or animation.** Use **full fine-tuning** for expressive voices or when minimizing reading errors is the priority. The model weights can adapt to the recordings. Check reading errors on difficult lines and short replies, and listen for voice likeness and expressive delivery. Deploy the tuned checkpoint for the voices in the training data.

If the use case is clear, follow [embedding-only tuning](references/new-voices-supported-language/embedding-only.md) or [full fine-tuning](references/new-voices-supported-language/training.md) as indicated above. A requirement to keep the weights fixed takes precedence for every use case. If the user explicitly requests a method, follow it when compatible with their serving requirement. Clarify any conflict before training.

If the user only provides recordings and asks to fine-tune, explain the trade-offs and ask one question before starting:

> How will you use the new voice: alongside the released voices on one model, in an application that gives short replies or reads back numbers, or in a dedicated model for a different use?

Use the answer to choose the method. Inspect the checkpoint's speaker-encoder setting to determine initialization after choosing the method.

## Defaults common to all tasks

These apply unless the task file says otherwise.

- **Scope: fine-tuning from prepared clips; no segmentation, alignment, transcription, recording or serving.**
  - Input: one audio clip per utterance with its transcript and the voice it belongs to. Data that mixes voices
    without saying which clip is whose goes back to the user to label; the agent may propose a grouping by speaker
    similarity for the user to confirm, and never trains on unlabelled mixed voices.
  - The agent does: the data checks and light fixes of `references/new-voices-supported-language/data.md` (format, silence, text written out, IPA,
    reference clips; listing ASR-check mismatches with suggested corrections for the user to confirm) and every stage
    after them.
  - The agent does not: cut long recordings into utterances, align text to audio, transcribe or re-transcribe audio,
    record or generate new audio (e.g. missing short utterances), or build serving pipelines.
  - For those, tell the user what is needed (e.g. long session recordings: cut them into utterances and align the text
    precisely, for example with NeMo Forced Aligner in `tools/nemo_forced_aligner`) and continue once the data is ready.

- Start from the customer's checkpoint. Inspect the archived architecture, speaker-encoder setting and accompanying voice catalog. Use a compatible release checkout. When comparing methods, initialize both from the same customer checkpoint. If it lacks a speaker encoder, full fine-tuning initializes a new encoder and embedding-only directly learns the voice tensor on the frozen model.
- Full fine-tuning entrypoint `examples/tts/easy_magpietts.py --config-name=easy_magpietts_finetuning` (a standalone
  config for a matching frame-major checkpoint with a pretrained speaker encoder) and per-run overrides;
  `trainer.max_steps`; 1 GPU per run by default (data under ~50 h), more GPUs optional.
- Data as Lhotse Shar with pre-computed codec codes.
- Full fine-tuning checkpoint selection: early stopping on validation loss, 2 lowest-loss checkpoints kept, then the one without broken
  outputs and with the lowest standalone validation cumulative CER (`references/new-voices-supported-language/training.md`).
- Inference and evaluation with **CFG off**, temperature 0.7, top-k 80, predicted phonemes.
- Report final quality from standalone evaluation (`examples/tts/magpietts_inference.py`), never only from
  in-training validation metrics.
- Record every run in a copy of `assets/experiment-ledger-template.md`.

## Core commands and docs

Both training commands require `examples/tts/conf/magpietts/easy_magpietts_finetuning.yaml`.
The config will be added with the model release. Check that it is present before launching training.

| Step | Entry point |
| --- | --- |
| Lhotse Shar | `scripts/magpietts/create_lhotse_shar_from_nemo_manifest.py` |
| Codec codes | `scripts/magpietts/extend_lhotse_shards_with_audio_codes.py` |
| Full fine-tuning | `examples/tts/easy_magpietts.py --config-name=easy_magpietts_finetuning` |
| Embedding-only tuning | `examples/tts/fit_voice_embedding_nemotron_tts.py --config-name=easy_magpietts_finetuning` |
| Evaluation | `examples/tts/magpietts_inference.py` |

Check the repository's own docs before version-sensitive claims: `docs/source/tts/easymagpietts-finetuning.rst` (the
recipe), `docs/source/starthere/install.rst`, `examples/tts/conf/magpietts/easy_magpietts_finetuning.yaml`.

## Instructions

Work in stages. Load only what the current stage needs: the stage's file in the task's folder, then the task file's
section for that stage. Paths below are for the new-voices task; another task has the same files in its own folder.

1. Setup (container, NeMo version, checkpoint, codec, tokenizers, model caches): `references/new-voices-supported-language/setup.md`.
2. Data (quality checks, manifests, IPA / text-channel routing, reference clips, Lhotse Shar, codec codes):
   `references/new-voices-supported-language/data.md`.
3. For full fine-tuning, follow [training and checkpoint selection](references/new-voices-supported-language/training.md). For an additional voice on the frozen model, follow [fitting and selecting the embedding](references/new-voices-supported-language/embedding-only.md).
4. Evaluation (inference settings, metrics, hard / one-word sets): `references/new-voices-supported-language/evaluation.md`.
5. Task-specific choices, evaluation report and iteration: the task file.

A task may add its own stages (for example tokenizer screening or preference optimisation) as
`references/<task>/<stage>.md`, listed in its task file in the order they run.

If the user explicitly asks for parallel / sub-agent work, split by these stages; the main agent integrates the final
commands and the ledger.

## Examples

**User:** "I have 2 hours of recordings of our support agent's voice in English (wav + transcripts). Make the
NemotronTTS release speak in that voice."

**Agent:** “Full fine-tuning adapts the model weights and gives you a separate checkpoint. Embedding-only keeps the released voices on the same model, but only the voice embedding learns. How will you use the new voice: alongside released voices, in an application that gives short replies or reads back numbers, or in a dedicated model for another use?”

Use the answer to select the method, then follow its training and evaluation instructions.

**User:** "The fine-tuned voice says 'Yes.' and 'Thanks.' badly." **Agent:** checks whether the training data has
short utterances; if not, adds 150–200 of them and retrains (`references/new-voices-supported-language/README.md`, "What to try").

**User:** "Fine-tune it for Thai." **Agent:** Thai is not one of the checkpoint's languages; says this task is not
covered and does not apply this task's values.

## Assets

- `assets/experiment-ledger-template.md`.

## Non-Negotiable Pitfalls

Task-specific pitfalls live in the task file. Common to all tasks:

- Check the checkpoint load log: the number of restored tensors must match what the task file expects. Anything else
  means the wrong checkpoint or config.
- Per-module learning rates need a NeMo version that includes commit `d2a01114d` (`model.optim_param_group_rules`,
  PR #16426); older versions silently ignore it. Confirm the number of parameter groups in the log.
  Without that support the task file's one-learning-rate alternative applies: say so to the user.
- **CFG off** at inference and evaluation: `use_cfg=False` (the `do_tts` default is True). If validation inference is
  enabled (`model.run_val_inference=true`), also set `+model.inference_use_cfg_in_val=false` (its default is CFG on).
- IPA with **espeak-ng 1.52.0** and the voice of the language table only (Brazilian Portuguese: `pt-br`); other
  versions or voices produce phonemes the model never saw. Keep espeak-ng's output as written, including the
  `(en)…(<lang>)` language-switch markers it puts on words it reads in another language (`references/new-voices-supported-language/data.md`). Which languages take phonemes and which go through the text
  channel is set by the checkpoint's `ignore_phoneme_languages`.
- Audio mono (the data scripts read only the first channel). Clips end with ≥ ~0.2 s of silence (abrupt endings teach
  the model to cut off the last word); a leading silence longer than ~0.5 s is cut to ~0.2 s.
- Reference clip of a training utterance: the most similar other clip of the same speaker from the training split,
  ≥ 3 s, never the utterance itself; utterances of ≥ 3 s whose best clip is below 0.6 similarity are dropped.
- Save generated audio at `model.output_sample_rate`.
- Machines without internet: the install, the espeak-ng build and the model downloads need it; prepare an image and the
  caches first (`references/new-voices-supported-language/setup.md`).
- If the optional ASR data check is run, use the same ASR model as for the evaluation.
- CER for languages other than English uses Whisper by default and can be inaccurate: tell the user and ask once
  which ASR to use (`references/new-voices-supported-language/evaluation.md`, "ASR for CER"); use the same ASR for every model compared. Hindi: the
  evaluator's CER ignores vowel signs; also report CER with combining marks kept (`references/new-voices-supported-language/evaluation.md`).
- The evaluator's ASR hears at most the first 30 s of an output (Whisper), so an output that runs on to the length
  limit can still score a low CER: count runaway and silent outputs from the audio files on every set, the test set
  included (`references/new-voices-supported-language/evaluation.md`).
- Manifest fields `normalized_text` and `original_text` are not free extra fields: the evaluator uses them as the CER
  reference when present. Do not store other text in them.
- Keep your own files out of `exp_manager.explicit_log_dir`: training moves files already there into `run_0/`.
- Evaluator: `--batch_size 16` (8 if it runs out of memory or the GPU has less than 80 GB) and a new `--out_dir` per
  run (it deletes the generated audio in an existing one); one evaluation per GPU at a time (long outputs on the hard
  set need most of an 80 GB GPU).
- Preflight before long jobs: GPU, CPU / RAM, disk, manifests, a decoded codec sample listened to, model caches on
  persistent storage.
