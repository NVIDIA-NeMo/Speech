# Fit a custom voice embedding

Use this option for shared serving with released voices and as the first trial for voice applications with short replies or number readback. Train one embedding per speaker in a supported language. Use the normal transcript, codec and held-out split checks from [data preparation](data.md). Give each fit only that speaker's training examples.

## Train

Use the checkpoint and model implementation intended for inference. Restore the architecture as archived, including its speaker-encoder setting and local-transformer order, and use the matching codec. If the checkpoint includes a speaker encoder, restore its weights and keep them frozen with the rest of the model. A checkpoint supplied without an encoder can use embedding-only tuning directly.

Check that the model accepts `precomputed_context_audio_embedding`. During fitting, the trainer passes the trainable voice tensor through this input for every utterance. At inference, pass the selected tensor through the same input and omit `context_audio_file_path`. This bypasses reference-audio encoding for the custom voice on either checkpoint architecture. Use a new output directory for each voice.

The training command requires `easy_magpietts_finetuning.yaml`, which will be added with the model release. Use the training command in the [embedding-only recipe](../../../../../docs/source/tts/easymagpietts-finetuning.rst). Supply this speaker's training input config and validation manifest, and use the same voice key for fitting and inference.

The entry point initializes a fixed-length sequence of T=64 context positions by default with the checkpoint's embedding width (1536 for a 1536-wide model). It optimizes only this tensor with Adam. The starting recipe uses learning rate 0.01 for this new tensor, a batch of four utterances, up to 20,000 steps and validation every 250 steps. CFG dropout is disabled during fitting. The script writes a per-step embedding and validation loss and checks that the released backbone is unchanged.

## Select on validation, then evaluate on test

Use the same [checkpoint selection rule](training.md) as full fine-tuning. For embedding-only, compare two saved voice tensors on the same frozen checkpoint.

1. Read `verified.json` in the fit directory. Check the source checkpoint SHA-256, that the embedding changed and that the before/after backbone digests match. From `validation.jsonl`, take the two distinct saved steps with the lowest finite validation losses (earlier step first on a tie). Verify both files exist and that their stored step, loss, source digest and voice key match the fit. Resolve missing or inconsistent evidence before selecting.
2. Use the [standalone evaluator](evaluation.md#standalone-evaluator) with the original `--nemo_files` checkpoint. In the validation dataset entry, set `precomputed_context_audio_embedding_key` to the exact key used for fitting (for example, `studio_narrator`). Run once per candidate with `--precomputed_context_audio_embeddings_path` pointing to that candidate's `.pt`, `--num_repeats 3` and a fresh output directory. Use identical validation utterances, references, ASR and inference settings for both. Verify that all three repeats cover every expected sample.
3. Count broken outputs from the per-file results and generated WAVs. For English also check mean end-of-utterance cutoff rate. Apply the eligibility, fallback and tie-break rules in [training.md](training.md): among eligible candidates choose the lowest three-repeat mean `cer_cumulative`. If neither qualifies, first minimize the number of broken outputs. Break CER ties by validation loss, then earlier step.
4. Set `SELECTED_EMBEDDING_PATH` to the absolute path of the winning `step<step>.pt` in the fit directory. Record both candidates' scores, chosen step, voice key and SHA-256 digests of the checkpoint and selected file in the experiment ledger before reading test results.
5. For test, use the held-out manifest with the same voice key, verify the recorded digests and pass `--precomputed_context_audio_embeddings_path "$SELECTED_EMBEDDING_PATH"` to the same evaluator. Use a fresh output directory and three complete repeats. Report mean cumulative CER and predicted-to-target speaker similarity. Deliver the selected file with its voice key and source checkpoint digest.

## Use the selected custom voices

For one custom voice, use its `SELECTED_EMBEDDING_PATH` directly. To serve **several custom voices** from one table, collect the selected entries under distinct voice keys in `audio_embeddings` and save the combined `.pt` file. Use entries fitted on the same checkpoint. Set `CUSTOM_VOICE_TABLE_PATH` to that saved file:

```bash
# CUSTOM_VOICE_TABLE_PATH points to the .pt file you saved after combining the selected custom voices.
# At inference, load this file once and use a voice key to look up its embedding.
export CUSTOM_VOICE_TABLE_PATH="/path/to/customer_voices.pt"
```

Load the model once and select each custom voice by its key in the combined table:

```python
import os
import torch

custom = torch.load(os.environ["CUSTOM_VOICE_TABLE_PATH"], map_location="cpu", weights_only=True)
# voice_key is the identifier assigned to the requested custom voice during fitting (--voice).
embedding = custom["audio_embeddings"][voice_key]["embedding"]
audio, lengths = model.do_tts(
    transcript=text, context_text=language_context, use_cfg=False,
    precomputed_context_audio_embedding=embedding,
)
```

Use the checkpoint's language context for the custom voice and check that the checkpoint digest matches the selected artifact.

Verify shared serving with a released voice once the final release checkpoint and its matching voice package are available. For a release that supplies voice audio embeddings, use the original released embedding for that check and keep the customer table separate.
