---
name: quantize-speech-llm
description: >-
  Quantize a SALM speech-LLM checkpoint with a NemotronH decoder to FP8 or NVFP4 for vLLM serving with the NeMo
  SpeechLM plugin, including the audio encoder and the MTP draft head, and verify the result. Use to produce a
  quantized checkpoint, audit NVFP4 tensor dimensions and TP-sharded alignment before quantizing or serving, check a
  checkpoint before sharing it, debug a quantized checkpoint that loads but runs slowly or scores or drafts badly, or
  choose between FP8 and NVFP4.
---

# Quantizing a SALM speech LLM for vLLM

Produce an FP8 or NVFP4 checkpoint that vLLM serves with the NeMo SpeechLM plugin, check hardware and tensor-dimension
constraints up front, and prove the quantized checkpoint is as accurate and fast as claimed.

## Reference map

| Need | Where to look |
|---|---|
| Exact CLI commands, requirements and serving flags | `scripts/speechlm2/quantization/README.md` |
| Pipeline architecture, validation and limitations | `docs/source/speechlm2/quantization.rst` |
| Quantization scripts (`export_llm_to_hf.py`, `quantize_decoder.py`, `assemble_checkpoint.py`, `calibrate_activations.py`, `quantize_encoder_mtp_fp8.py`) | `scripts/speechlm2/quantization/` |
| Script unit tests (CPU, no downloads) | `python -m pytest --noconftest tests/collections/speechlm2/test_quantization_scripts.py` |

## 1. What the recipes quantize

| Component | `fp8` | `nvfp4` | Why |
|---|---|---|---|
| Decoder: routed and shared MoE experts, attention projections | FP8 | NVFP4 | Largest compute and weight-bandwidth share; tolerates 4-bit block-16 quantization |
| Decoder: Mamba `in_proj` and `out_proj` | FP8 | FP8 | Precision-sensitive; NVFP4 on Mamba projections drives WER regression |
| Decoder: `lm_head`, Mamba `conv1d`, MoE routers | BF16 | BF16 | Small compute share or high numerical sensitivity |
| Decoder: Mamba `A_log`, `D`, `dt_bias` | FP32 | FP32 | Restored from source in Step 3 because ModelOpt exports them rounded to BF16 |
| KV cache | FP8 (calibrated) | FP8 (`--kv-cache-dtype fp8`) | NVFP4 export declares no KV scheme; serving must pass `--kv-cache-dtype fp8` |
| Audio encoder (`attn.w_qkv`, `attn.out_proj`, `ffn.net.0`, `ffn.net.3`) | FP8 | FP8 | Calibrated on held-out audio; narrow diarizer encoders stay BF16 |
| MTP draft head (router stays BF16) | FP8 | FP8 | Calibrated on the quantized decoder's hidden states |
| CTC timestamp head | BF16 | BF16 | Small projection head; copied byte for byte |

FP8 layers use per-tensor weight scales and static per-tensor input scales. NVFP4 layers use ModelOpt's block-16 E2M1
format: 4-bit values packed two per `uint8` along `K`, one FP8 (`e4m3fn`) scale per 16 elements, and one FP32 global
tensor scale (`4 + 8/16 = 4.50` effective bits per element).

## 2. NVFP4 tensor dimensions, alignment and hardware constraints

Saying "NVFP4 needs dimensions divisible by 16" conflates four separate hardware and kernel rules. For a linear layer
computing `(M, K) @ (N, K)^T`, check the **per-TP-partition** dimensions (`K_part`, `N_part`) against every level of
the ladder below before quantizing or choosing a Tensor Parallelism (`TP`) degree.

### The four-level divisor ladder (Blackwell `SM100` / `SM120` in vLLM)

| Divisor | Axis | Failure mode if violated | Hardware / kernel reason |
|---|---|---|---|
| **`% 16`** | `K_part` | **Hard error** (`scaled_fp4_quant` / loader rejects) | NVFP4 block-16 scaling groups 16 consecutive elements along the reduction axis `K` (`vllm/_custom_ops.py`, `modelopt.py`). |
| **`% 32`** | `K_part`, `N_part` | **Hard error in raw CUTLASS GEMM**; **silent slowdown in vLLM wrapper** | 128-bit (16-byte) vectorized loads fetch `128 / 4 = 32` FP4 elements (`AlignmentA = AlignmentB = 32` in `nvfp4_scaled_mm_*kernels.cu`). For `% 16 == 0` shapes that fail `% 32`, vLLM pads weights at load and runs per-step `.pad().contiguous()` / slice copies (`nvfp4_utils.py`). |
| **`% 64`** (`K`), **`% 128`** (`M`, `N`) | `K_part`, `M`, `N_part` | **No crash; wasted scale memory & tile work** | Blackwell `tcgen05` swizzled scale factors use minimum **`128 x 4`** tiles (4 warps x 32 threads x 4 scales = 512 bytes; `4 x 16 = 64` elements along `K`). `M` and `N_part` round up to multiples of `128`; `K_part // 16` rounds up to multiples of `4`. |
| **`% 128`** (`SM120`), **`% 256`** (`SM100`) | `K_part` (and `128 x 128` in `M, N`) | **No crash; partial MMA tile / wave tail** | Dense `SM120` and MoE kernels use `128 x 128 x 128` MMA tiles (`MmaTileShape`); dense `SM100` uses `K = 256` tiles (`128/256 x 128/256 x 256`). MoE kernels also require **128-byte TMA alignment** on per-expert scale pointers. |

**Architecture rule of thumb:** When designing or adapting modules intended for NVFP4 on Blackwell, make `K_part` and
`N_part` multiples of **128** (256 for `SM100` dense `K` where practical; minimum 64 to avoid scale-tile padding;
never below 32 to avoid runtime padding copies).

### Layout, 3D tensors and Tensor Parallelism (`TP > 1`)

- **Zero-copy `TN` layout:** `nn.Linear(K, N)` stores weights as `(N, K)` row-major, which has the exact same 1D byte
  layout as `(K, N)` column-major `B = W.T` expected by CUTLASS (no transpose needed). Any custom `(K, N)` row-major
  weight must call `.T.contiguous()` before NVFP4 quantization.
- **3D dense vs. 3D MoE tensors:**
  - Dense activations `(B, T, K)` flatten to 2D `(M, K)` with `M = B * T`. `M` does not require `% 16` or `% 32`, but
    `M` rounds up to `128` in scale and MMA tiles (tile quantization: `M = 1` pads `A_sf` `128x` under the default
    `128 x 4` swizzle, and `M = 129` launches 2 tiles at `50.4%` occupancy).
  - MoE weights `(E, N, K)` align and pad **per expert** along `K` and `N`.
- **Check per-TP-partition dimensions, not only unsharded dimensions:** Under `TP > 1`, `RowParallelLinear` shards
  `K` (`K_part = K // tp_size`) and `ColumnParallelLinear` shards `N` (`N_part = N // tp_size`). A dimension cleanly
  divisible by 128 at `TP = 1` can fall off the ladder at higher `TP`:
  - Example: `K = 2688` (`21 x 128`) gives `K_part = 336` at `TP = 8` (`% 16 == 0`, `% 32 == 16` -> triggers runtime
    CUTLASS activation padding on every step).
  - Example: `moe_intermediate_size = 1856` (`58 x 32`) gives `232` at `TP = 8` (`% 16 == 8` -> fails `% 16` on
    `RowParallelLinear` unless using Expert Parallelism or smaller `TP`).

### Pre-flight shape audit (run before Step 2)

Check every quantized linear layer at your target `TP` degree before spending GPU hours on calibration:

```python
import math

def audit_nvfp4_shape(name: str, k: int, n: int, tp: int = 1, sharded_axis: str = "none") -> str:
    if (sharded_axis == "K" and k % tp != 0) or (sharded_axis == "N" and n % tp != 0):
        return f"FAIL (TP shard): {name} dim not divisible by tp={tp}"
    k_part = k // tp if sharded_axis == "K" else k
    n_part = n // tp if sharded_axis == "N" else n
    if k_part % 16 != 0:
        return f"FAIL (%16): {name} K_part={k_part} (tp={tp})"
    if k_part % 32 != 0 or n_part % 32 != 0:
        return f"WARN (runtime pad %32): {name} K_part={k_part}, N_part={n_part} (tp={tp})"
    sf_b_pad = (math.ceil(n_part / 128) * 128) / n_part
    k_sf_ok = (k_part % 64) == 0
    return f"OK: {name} K_part={k_part}, N_part={n_part} (K_sf_pad_free={k_sf_ok}, B_sf_pad={sf_b_pad:.2f}x)"
```

### When clean dimensions still do not speed up NVFP4

Passing `% 32` and `% 128` is necessary, not sufficient:

- **Hardware target:** Native NVFP4 Tensor Cores exist only on Blackwell (`SM100` / `SM120`). On Hopper (`SM90`), use
  `fp8`.
- **Narrow layers and scaling break-even:** Narrow projections (for example a `d_model = 512`, `FFN = 2048` diarizer
  encoder) pass `% 128` cleanly yet can run slower than BF16 under dynamic scaling because per-GEMM amax/quantization
  kernels outweigh the saved GEMM microseconds. Keep narrow sub-modules in BF16 unless measured faster end to end.
- **Non-FP4 Amdahl share and low-batch MoE decode:** Unchanged kernels (Mamba scan, BF16 encoders, norms) cap
  end-to-end speedup even when GEMMs speed up. In low-concurrency MoE decode, splitting a small batch across many
  experts leaves `M_expert << 128`, underutilizing `128 x 128` MMA tiles.

## 3. The governing risk: silent failure

A quantized checkpoint usually loads and answers even when part of it is wrong. vLLM skips its missing-weight check
for quantized models, and a module the quantization config does not describe simply runs in another format.

| Symptom | Actual cause | Caught by |
|---|---|---|
| MTP draft acceptance near zero, WER looks fine | The checkpoint has no MTP head: an LLM-only export dropped `llm.mtp.*` | `assemble_checkpoint.py` copies the head; the plugin refuses MTP without it; Step 6 |
| NVFP4 runs far slower than expected (kernel fallback) | ModelOpt without NVIDIA/Model-Optimizer#2508 wrote unresolvable module names, so vLLM falls back to another kernel path | `assemble_checkpoint.py` refuses such exports |
| NVFP4 runs slower with extra memory allocation every step | `K_part` or `N_part` is divisible by 16 but not 32 (often after `TP` sharding), triggering `nvfp4_utils.py` runtime `.pad().contiguous()` copies | Section 2 pre-flight shape audit |
| Quantized sub-module is slower than BF16 despite `% 128` shapes | Narrow GEMMs fall below dynamic-scaling break-even, or non-FP4 kernels (Mamba scan, BF16 encoder) dominate wall time | Nsight profile; keep narrow modules BF16 |
| NVFP4 KV cache silently BF16 | The NVFP4 export declares no KV cache scheme, and `--kv-cache-dtype auto` keeps BF16 | Serve with `--kv-cache-dtype fp8`; Step 6 log check |
| Audio encoder silently BF16 | Step 5 skipped, or a plugin build without NVIDIA-NeMo/Speech#16341 | Step 6 log line `FP8 audio encoder: N Linears` |
| FP8 activation scales differ from a reference build | Different calibration data or padding side (`hf_ptq.py` pads left) | `quantize_decoder.py` loads calibration data as `hf_ptq.py` does; Section 5 check |
| Mamba numerics differ slightly from the BF16 release | ModelOpt exports the FP32 `A_log`, `D` and `dt_bias` rounded to BF16 | `assemble_checkpoint.py` restores the FP32 values |
| Quantized model looks worse or better than it is | Baseline served by another NeMo build, prompt or decoding setup, or a single noisy run | Step 7 |

The one loud failure: a plugin build without NVIDIA-NeMo/Speech#16344 stops at startup with "no module or parameter
named 'ctc_timestamp'". Assemble with `--skip-ctc-head` for such builds, or serve with #16344.

## 4. Step-by-step quantization procedure

### Step 1: Plan and pre-flight

1. **Choose the recipe.** `fp8` keeps accuracy at BF16 level and serves on SM89 or newer. `nvfp4` gives higher
   throughput and ~3x smaller decoder weights, needs Blackwell (`SM100`/`SM120`), and trades a small accuracy cost
   (larger on some non-English languages than on English).
2. **Audit NVFP4 shapes (for `nvfp4`).** Run the Section 2 shape audit at your target `TP` degree. Confirm every
   NVFP4-targeted linear satisfies `K_part % 32 == 0` and `N_part % 32 == 0` (prefer `% 128`), and verify no narrow
   sub-module is being quantized below scaling break-even.
3. **Check requirements** in `scripts/speechlm2/quantization/README.md`: a ModelOpt build with
   NVIDIA/Model-Optimizer#2508, a GPU with at least 80 GB to quantize, access to the gated calibration dataset for the
   `fp8` default (or `--calib-dataset cnn_dailymail`), vLLM 0.33 and NeMo with #16341 (and #16344 for word timestamps),
   and 1.5x–2x BF16 checkpoint disk headroom.
4. **Pick calibration audio:** a few hundred held-out clips resembling serving traffic. Never use test sets.
5. **Fix the baseline before measuring:** the BF16 checkpoint served by the same NeMo/vLLM build, with the same
   prompts, decoding settings and test sets the quantized model will get.

### Step 2: Quantize the decoder

Run `export_llm_to_hf.py`, then `quantize_decoder.py --recipe fp8|nvfp4`. Confirm the exported `config.json` contains
`quantization_config`. `quantize_decoder.py` reports how many quantizers calibration never reached (it fills them with
the largest range seen); a large count means the calibration texts did not activate many MoE experts.

### Step 3: Assemble

Run `assemble_checkpoint.py --hardlink`. Confirm its output reports the restored FP32 Mamba parameters (three per Mamba
layer) and the copied MTP and CTC head tensors. This checkpoint already serves: decoder quantized, encoder and MTP head
BF16.

### Step 4: Calibrate the encoder and the MTP head

Run `calibrate_activations.py` on the Step 3 checkpoint, passing `--kv-cache-dtype fp8` for NVFP4. The draft head reads
the target model's hidden states, so always calibrate the quantized checkpoint you will serve, not BF16. Confirm ranges
are recorded for every encoder target and for the MTP layers; missing MTP ranges means speculative decoding did not
run.

### Step 5: Write the FP8 encoder and MTP head

Run `quantize_encoder_mtp_fp8.py`. It refuses encoder Linears without a calibrated range, checks that every FP8 weight
has scalar FP32 scales, and verifies that every perception Linear matches `quantization_config`.

### Step 6: Serve and smoke-test

Serve with the flags in `scripts/speechlm2/quantization/README.md` (on SM12x GPUs with cuDNN older than 9.23.1, set
`VLLM_DISABLED_KERNELS=FlashInferFP8ScaledMMLinearKernel`). Verify the startup log contains:

- `FP8 audio encoder: N Linears built from quantization_config`
- `Using fp8 data type to store kv cache` (for NVFP4)

Send a few real audio requests with MTP enabled and compare draft acceptance in the `SpecDecoding` log against BF16 on
the same audio. With #16344 and the CTC middleware, verify timestamp requests return `error: null`.

### Step 7: Evaluate honestly

- Compare against the Step 1 baseline only; a different NeMo/vLLM build, prompt or decoding setup can shift WER more
  than quantization does.
- Report per-dataset and per-language deltas, not only averages; NVFP4 accuracy costs concentrate in specific
  languages and hard conversational subsets.
- Serve each checkpoint at least twice to measure run-to-run batching noise before calling a WER delta real; quantized
  checkpoints can vary more between runs than BF16.
- Measure throughput on otherwise idle GPUs; co-loaded jobs distort RTFx.

## 5. Reproducing a reference build

`quantize_decoder.py` rebuilds reference decoders bit for bit when the ModelOpt build, calibration set, PyTorch and
`transformers` versions and GPU type all match; changing any of them can shift scales. Under matched conditions,
compare decoder tensors by hash to confirm an exact rebuild. Fresh calibration of the audio encoder and MTP head shifts
input scales slightly; verify those by WER and draft acceptance, not byte hashes.
