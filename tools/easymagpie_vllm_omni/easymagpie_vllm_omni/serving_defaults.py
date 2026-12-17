# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selected serving defaults, applied before importing engines or spawning workers."""
from __future__ import annotations

import importlib.metadata
import os
import sys
import sysconfig
from pathlib import Path

SUPPORTED_RUNTIME = ('0.35.0', '0.34.0')


def configure_serving_defaults(environ=None, *, timestamps=True):
    """Select the fast foreground/CPU profile, respecting explicit overrides.

    Timestamp-free serving uses its separately validated query/sampling paths.
    No defaults are changed inside the generation loop.
    """
    env = os.environ if environ is None else environ
    mode = env.setdefault('EASYMAGPIE_FAST_TIMESTAMPS', '1' if timestamps else '0')
    if mode not in ('0', '1'):
        raise ValueError('EASYMAGPIE_FAST_TIMESTAMPS must be 0 or 1')
    enabled = mode == '1'
    defaults = {
        'VLLM_WORKER_MULTIPROC_METHOD': 'spawn',
        'TOKENIZERS_PARALLELISM': 'false',
        'OMP_NUM_THREADS': '4',
        'OPENBLAS_NUM_THREADS': '1',
        'EASYMAGPIE_GPU_LATTICE': '0',
        'EASYMAGPIE_LATTICE_BACKEND': 'native',
        'EASYMAGPIE_FAST_LATTICE_PUBLISH': '1',
        'EASYMAGPIE_NATIVE_LATTICE_RECORDS': '1',
        'EASYMAGPIE_COHORT_READOUT_METADATA': '1',
        'EASYMAGPIE_READOUT_POINTER_CACHE': '1',
        'EASYMAGPIE_FUSED_TIMESTAMP_WIRE': '1',
        'EASYMAGPIE_FUSED_DECODE_PREPARE': '1',
        'EASYMAGPIE_BATCHED_DECODE_PREPARE': '1',
        'EASYMAGPIE_FUSED_ACOUSTIC_SAMPLING': '1',
        'EASYMAGPIE_SENDER_FASTPATH': '1',
        'EASYMAGPIE_VLLM_CODEC_CUDA_GRAPHS': '1',
        'EASYMAGPIE_VLLM_CODEC_UNIFORM_GROUPS': '1',
        'EASYMAGPIE_VLLM_CODEC_SHARED_METADATA_GUARD': '1',
        'EASYMAGPIE_VLLM_CODEC_GRAPH_WARM_DESCENDING': '1',
        'EASYMAGPIE_VLLM_CODEC_GRAPH_MAX_BATCH': '32',
        'EASYMAGPIE_CODEBOOK_EMBEDDING_LOOKUP': '1',
        'EASYMAGPIE_WS_ZLIB_NG': 'auto',
        'EASYMAGPIE_READOUT_GRAPH_CACHE': '512',
        'EASYMAGPIE_CHUNK_TIMESTAMP_HEAD': '1' if enabled else '0',
        'EASYMAGPIE_CHUNK_FUSION_GRAPH': '1' if enabled else '0',
        'EASYMAGPIE_GPU_QUERY_DISPATCH': '0' if enabled else '1',
        'EASYMAGPIE_SELECTED_ACOUSTIC_SAMPLING': '0' if enabled else '1',
    }
    for name, value in defaults.items():
        env.setdefault(name, value)
    return {name: env[name] for name in defaults}


def configure_supported_runtime(argv=None):
    """Apply defaults for the supported native runtime; leave legacy versions alone."""
    try:
        versions = tuple(importlib.metadata.version(name) for name in ('vllm', 'vllm-omni'))
    except importlib.metadata.PackageNotFoundError:
        return False
    if versions != SUPPORTED_RUNTIME:
        return False
    args = sys.argv[1:] if argv is None else argv
    deployment = _deployment_argument(args) or os.environ.get('EASYMAGPIE_DEPLOY_CONFIG')
    timestamps = True
    if deployment and 'EASYMAGPIE_FAST_TIMESTAMPS' not in os.environ:
        import yaml

        config = yaml.safe_load(Path(deployment).read_text())
        stages = config.get('stages', [])
        stage = next((stage for stage in stages if stage.get('stage_id') == 0), {})
        timestamps = bool(stage.get('hf_overrides', {}).get('easymagpie_timestamps', False))
    configure_serving_defaults(timestamps=timestamps)
    return True


def default_deployment():
    """Find the same shipped deployment in an editable installation or wheel."""
    enabled = os.environ.get('EASYMAGPIE_FAST_TIMESTAMPS', '1') == '1'
    filename = 'easymagpie_fused_timestamps.yaml' if enabled else 'easymagpie_fused_no_timestamps.yaml'
    candidates = (
        Path(__file__).resolve().parents[1] / 'deploy' / filename,
        Path(sysconfig.get_path('data')) / 'share' / 'easymagpie_vllm_omni' / 'deploy' / filename,
    )
    for path in candidates:
        if path.is_file():
            return str(path)
    raise FileNotFoundError('Serving deployment not installed; provide --deploy-config explicitly')


def prepare_serve_arguments(argv):
    """Choose the fast deployment when the supported CLI has no explicit config."""
    args = list(argv)
    if not args or args[0] != 'serve' or not configure_supported_runtime(args):
        return args
    if not _deployment_argument(args):
        args.extend(['--deploy-config', os.environ.get('EASYMAGPIE_DEPLOY_CONFIG') or default_deployment()])
    if len(args) > 1 and Path(args[1]).is_dir():
        deployment = _deployment_argument(args)
        if deployment and os.environ.get('EASYMAGPIE_FAST_TIMESTAMPS') == '1':
            validate_timestamp_deployment(args[1], deployment)
    return args


def validate_timestamp_deployment(model_path, deployment_path):
    """Reject a chunk schedule that cannot match the head's existing audio clock."""
    import json

    import yaml

    model = json.loads((Path(model_path) / 'config.json').read_text())
    if model.get('timestamp_decoder') != 'lattice_original_scores':
        raise ValueError('Set timestamp_decoder to lattice_original_scores in the converted config.json')
    readout = model.get('attention_readout_config')
    if not readout or not model.get('timestamp_runtime_file'):
        raise ValueError('Export the trained causal readout and bundled timestamp runtime first')
    if os.environ.get('EASYMAGPIE_CHUNK_TIMESTAMP_HEAD', '1') == '0':
        return
    if readout.get('readout_type') != 'causal_encoder':
        raise ValueError('Chunk timestamps require causal_encoder; use EASYMAGPIE_CHUNK_TIMESTAMP_HEAD=0 for per-step')
    config = yaml.safe_load(Path(deployment_path).read_text())
    schedules = [value.get('extra', {}) for value in config.get('connectors', {}).values()]
    schedules = [value for value in schedules if 'codec_chunk_frames' in value]
    if not schedules or any(
        value.get('codec_chunk_frames') != 8 or value.get('codec_startup_chunk_frames') != [6, 6]
        for value in schedules
    ):
        raise ValueError('Chunk timestamps require codec_startup_chunk_frames=[6, 6] and codec_chunk_frames=8')


def _deployment_argument(args):
    for index, value in enumerate(args):
        if value.startswith('--deploy-config='):
            return value.split('=', 1)[1]
        if value == '--deploy-config' and index + 1 < len(args):
            return args[index + 1]
    return None
