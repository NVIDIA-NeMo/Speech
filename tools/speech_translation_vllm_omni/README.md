# English-to-Spanish speech translation

One vLLM Omni sidecar streams English speech through RNNT, EasyMagpie v2, and the codec. The desktop client sends English audio and receives Spanish audio over WebRTC.

Run the server commands from this directory. The sidecar includes its EasyMagpie runtime and conversion tools.

## 1. Prepare the checkpoint bundle

Use the NeMo training checkout and environment that can restore your EasyMagpie v2 checkpoint. Set `NEMO_CONVERSION_ROOT` to that checkout and use the matching codec and IPA tokenizer.

```bash
export MODEL_DIR=/path/to/speech-translation-model
export NEMO_CONVERSION_ROOT=/path/to/nemo-training-checkout

PYTHONPATH="$NEMO_CONVERSION_ROOT:$PWD${PYTHONPATH:+:$PYTHONPATH}" \
python scripts/convert_to_vllm.py \
  --nemo_file /path/to/easymagpie-v2.nemo \
  --codec_model_path /path/to/codec.nemo \
  --phoneme_tokenizer_path /path/to/ipa_tokenizer.json \
  --outdir "$MODEL_DIR" --dtype bfloat16 --bundle-audio-encoders --max-audio-seconds 5
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  python -m speech_translation_vllm_omni.rnnt.checkpoint /path/to/english-to-spanish-rnnt.nemo "$MODEL_DIR/rnnt"
```

Add `--device cpu` if GPU memory is limited during conversion. Keep the original RNNT archive accessible to the server.

## 2. Start the service

Use a GPU environment with this checkout's NeMo ASR dependencies. The `serve` extra installs the sidecar's matching vLLM and vLLM Omni versions.

```bash
python -m pip install -e '.[serve]'
VLLM_PLUGINS=speech_translation_omni \
  vllm serve "$MODEL_DIR" --omni --deploy-config deploy/speech_translation.yaml \
  --host 127.0.0.1 --port 8093
```

Check startup with `curl -fsS http://127.0.0.1:8093/health`. For a laptop on the LAN or VPN, bind to a reachable interface and allow HTTP and WebRTC UDP traffic from the laptop.

## Desktop client

Copy `scripts/translate_desktop.py` and `requirements-client.txt` to the laptop. Use Python 3.11+ with Tk.

```bash
python -m pip install -r requirements-client.txt
python translate_desktop.py --endpoint http://127.0.0.1:8093
```

The client prefers **BlackHole 2ch** for translation playback when available. Choose the microphone and output, then name and record a reference voice. You can play, discard, or replace the recording before clicking **Start translating**. The client uses Silero VAD to segment speech and reuses the recorded voice across utterances. **First audio** measures from the first outgoing microphone frame to the first decoded Spanish audio frame. The first run downloads the Silero model. To use a local copy, pass `--vad-model /path/to/silero_vad.onnx`.

Clients can also POST multipart `sdp`, `speaker_name`, and `reference_audio` to `/v1/realtime/calls`. Supply a 0.5–5 second mono 16 kHz PCM16 WAV. Later calls can send `speaker_reference_id` from the `X-Speaker-Reference-Id` header in place of the WAV. Re-upload on HTTP 404 with `detail.code` set to `speaker_reference_not_found`.
