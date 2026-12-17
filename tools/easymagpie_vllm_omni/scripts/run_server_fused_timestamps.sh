#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
model="${1:?Usage: run_server.sh <converted_model> [port]}"
port="${2:-8091}"
python - <<'PY'
import importlib.metadata

versions = tuple(importlib.metadata.version(name) for name in ('vllm', 'vllm-omni'))
if versions != ('0.35.0', '0.34.0'):
    raise SystemExit('Default serving requires vLLM 0.35.0 / Omni 0.34.0; use run_server_legacy.sh for 0.26')
PY
export VLLM_PLUGINS=easymagpie_omni
export EASYMAGPIE_NATIVE_CACHE="${EASYMAGPIE_NATIVE_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/easymagpie/native_lattice}"
export EASYMAGPIE_INCREMENTAL_PARITY_AUDIT=0
export EASYMAGPIE_CHUNK_HEAD_AUDIT=0
unset EASYMAGPIE_WS_COMPRESSION_LEVEL EASYMAGPIE_WS_COMPRESSION_LEVEL_FILE EASYMAGPIE_WS_COMPRESSION_STATS
unset EASYMAGPIE_TIMESTAMP_PROFILE
# The CLI and spawned workers use the shared serving_defaults.py profile.
exec python -m easymagpie_vllm_omni.cli serve "$model" \
    --host 0.0.0.0 --port "$port" --trust-remote-code --omni \
    --disable-log-stats --disable-uvicorn-access-log --uvicorn-log-level warning
