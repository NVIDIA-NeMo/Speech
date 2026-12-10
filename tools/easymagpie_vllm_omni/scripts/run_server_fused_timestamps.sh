#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
model="${1:?Usage: run_server_fused_timestamps.sh <converted_model> [port]}"
port="${2:-8091}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python - "$model" <<'PY'
import importlib.metadata
import json
import pathlib
import sys

versions = tuple(importlib.metadata.version(name) for name in ('vllm', 'vllm-omni'))
if versions != ('0.35.0', '0.34.0'):
    raise SystemExit('This launcher requires vLLM 0.35.0 and vLLM-Omni 0.34.0; found %s' % (versions,))
model = pathlib.Path(sys.argv[1])
config = json.loads((model / 'config.json').read_text())
if config.get('timestamp_decoder') != 'lattice_original_scores':
    raise SystemExit('Set timestamp_decoder to lattice_original_scores in the converted config.json')
if not config.get('attention_readout_config') or not config.get('timestamp_runtime_file'):
    raise SystemExit('Export the trained causal readout and bundled timestamp runtime first')
PY
export VLLM_PLUGINS=easymagpie_omni
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export EASYMAGPIE_GPU_LATTICE=0
export EASYMAGPIE_LATTICE_BACKEND=native
export EASYMAGPIE_NATIVE_CACHE="${EASYMAGPIE_NATIVE_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/easymagpie/native_lattice}"
export EASYMAGPIE_FAST_LATTICE_PUBLISH=1
export EASYMAGPIE_FUSED_TIMESTAMP_WIRE=1
export EASYMAGPIE_FUSED_DECODE_PREPARE=1
export EASYMAGPIE_BATCHED_DECODE_PREPARE=1
export EASYMAGPIE_INCREMENTAL_PARITY_AUDIT=0
unset EASYMAGPIE_WS_COMPRESSION_LEVEL EASYMAGPIE_WS_COMPRESSION_LEVEL_FILE EASYMAGPIE_WS_COMPRESSION_STATS
unset EASYMAGPIE_TIMESTAMP_PROFILE
exec python -m easymagpie_vllm_omni.cli serve "$model" \
    --deploy-config "$script_dir/../deploy/easymagpie_fused_timestamps.yaml" \
    --host 0.0.0.0 --port "$port" --trust-remote-code --omni \
    --disable-log-stats --disable-uvicorn-access-log --uvicorn-log-level warning
