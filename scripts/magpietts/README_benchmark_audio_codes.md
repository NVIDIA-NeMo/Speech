# EasyMagpie audio-code microbenchmark

`benchmark_easy_magpietts_audio_codes.py` times the loaded model's real
`_predict_audio_codes` method with local autoregressive sampling. It requires one
CUDA device and local assets. It does not measure end-to-end TTS latency or quality.

Run from the repository root with the repository on `PYTHONPATH` and the normal
Speech inference dependencies available:

```bash
PYTHONPATH=. python scripts/magpietts/benchmark_easy_magpietts_audio_codes.py \
  --checkpoint /data/easy_magpie.nemo --codec /data/codec.nemo \
  --tokenizer /data/phoneme_tokenizer.json --device cuda:0 --batch-size 4 \
  --seed 42 --warmup 20 --iterations 100 --repeats 5 --output /data/report.json
```

The checkpoint must contain an autoregressive local transformer. The defaults are
CFG 2.5, temperature 0.6 and top-k 80. Use `--no-cfg` and `--temperature 0` for
controls. To measure a real tiny model, supply its local `.nemo` checkpoint and
codec with a matching tokenizer, choose its batch size and use `--label tiny`.
Tiny-model results do not represent production-model latency. The script does not
create random replacement models or download assets.

All Hugging Face configs and text tokenizers referenced by the checkpoint must
already be cached or resolve to local directories. The script checks these before
loading model weights, enables offline loading and refuses Python network access.
Missing assets fail the run. The output directory must exist. Choose a fresh report
path for each run. The script refuses to overwrite any existing path, including
input assets, reports, hardlinks, symlinks and directories. A path created during
the run also makes report creation fail without replacing that path. Use only
trusted checkpoint and tensor files.

By default, a seeded FP32 standard-normal tensor supplies one decoder time step.
To replay a captured hidden state, pass `--hidden-states /data/hidden.pt`. Save one
FP32 tensor with shape `[batch_size * 2, T, hidden_dim]` when CFG is enabled or
`[batch_size, T, hidden_dim]` with `--no-cfg`. Only the last time step is consumed.
The script uses a native streaming-state carrier for this method alone; it does
not run the decoder, codec or full streaming lifecycle.

Each repeat receives the same warmup count and restores the same CPU and all-CUDA
RNG states before timing. CUDA synchronization brackets each host-timed block.
Model loading, input preparation, hashing and JSON serialization stay outside
these blocks. The JSON contains every call's code hashes and return-alias result,
per-block RNG digests, raw timings, median and range, asset fingerprints, resolved
model config, source fingerprints and runtime settings.

For comparisons, run the same script and inputs in separate baseline and changed
source processes, serially on the same otherwise-idle GPU. Alternate process order
ABBA across matched rounds. Compare input hashes, output hashes, alias results and
RNG digests before interpreting paired timings. Keep all measurements; an
inconclusive spread does not establish a speedup. The script makes no gain claim.

Run the lightweight script tests without importing NeMo or PyTorch:

```bash
python -m unittest discover -s scripts/magpietts/tests -p 'test_benchmark_easy_magpietts_audio_codes.py' -v
```
