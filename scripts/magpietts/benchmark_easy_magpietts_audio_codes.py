# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in, offline CUDA microbenchmark of the real EasyMagpie audio-code predictor."""

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path


def main(argv=None):
    args = _parse_args(argv)
    assets = _validate_assets(args)
    _require_offline()

    import torch
    from omegaconf import OmegaConf

    import nemo.collections.tts.modules.magpietts_inference.utils as loader_module
    import nemo.collections.tts.modules.magpietts_modules as sampling_module

    device = torch.device(args.device)
    if not torch.cuda.is_available():
        raise RuntimeError('This benchmark requires CUDA; CPU timings are not supported.')
    if device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    torch.cuda.set_device(device)
    cfg = _checkpoint_config(args.checkpoint, OmegaConf)
    _preflight_config(cfg, args, assets)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model, checkpoint_name = loader_module.load_easy_magpie_model(
        loader_module.ModelLoadConfig(
            nemo_file=str(args.checkpoint.resolve()),
            codecmodel_path=str(args.codec),
            phoneme_tokenizer_path=str(args.tokenizer),
            disable_cas_for_context_text=True,
        ),
        device=str(device),
    )
    model.eval().float()
    if model.local_transformer_type != sampling_module.LocalTransformerType.AR:
        raise ValueError('The checkpoint must have an autoregressive local transformer.')
    hidden = _hidden_states(args, model, torch, device)
    state = _prediction_state(args, model, hidden, torch, device)
    input_metadata = _tensor_metadata(hidden)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = _capture_rng(torch)
    source_metadata = _source_metadata(model)
    runtime_metadata = _runtime_metadata(torch, device)
    blocks = []
    with torch.inference_mode():
        for repeat in range(args.repeats):
            _restore_rng(torch, rng)
            for _ in range(args.warmup):
                model._predict_audio_codes(state)
            _restore_rng(torch, rng)
            before_rng = _rng_metadata(rng)
            outputs = [None] * args.iterations
            torch.cuda.synchronize(device)
            start = time.perf_counter_ns()
            for iteration in range(args.iterations):
                outputs[iteration] = model._predict_audio_codes(state)
            torch.cuda.synchronize(device)
            elapsed_ns = time.perf_counter_ns() - start
            after_rng = _rng_metadata(_capture_rng(torch))
            records = [
                {'codes': _tensor_metadata(codes), 'argmax': _tensor_metadata(argmax), 'alias': codes is argmax}
                for codes, argmax in outputs
            ]
            blocks.append(
                {
                    'repeat': repeat,
                    'elapsed_ns': elapsed_ns,
                    'microseconds_per_call': elapsed_ns / args.iterations / 1000,
                    'outputs_sha256': _json_hash(records),
                    'all_returns_alias': all(record['alias'] for record in records),
                    'outputs': records,
                    'rng_before': before_rng,
                    'rng_after': after_rng,
                }
            )
    report = {
        'schema_version': 1,
        'scope': 'Real local-AR _predict_audio_codes only; not end-to-end TTS latency or quality.',
        'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        'checkpoint_name': checkpoint_name,
        'assets': assets,
        'input': input_metadata,
        'input_origin': 'tensor_file' if args.hidden_states else 'seeded_standard_normal',
        'model_config': OmegaConf.to_container(model.cfg, resolve=True),
        'model_mode': {
            'training': model.training,
            'parameter_dtypes': sorted({str(p.dtype) for p in model.parameters()}),
        },
        'sampling': {
            'local_transformer_type': model.local_transformer_type.value,
            'use_cfg': state.config.use_cfg,
            'cfg_scale': state.config.cfg_scale,
            'temperature': state.config.temperature,
            'topk': state.config.topk,
            'use_local_transformer': state.config.use_local_transformer,
        },
        'dimensions': {
            'hidden_dim': model.cfg.hidden_dim,
            'audio_embedding_dim': model.audio_embedding_dim,
            'num_audio_codebooks': model.num_audio_codebooks,
            'frame_stacking_factor': model.frame_stacking_factor,
            'tokens_per_codebook': model.num_all_tokens_per_codebook,
            'global_projection_shape': list(model.final_proj.weight.shape),
        },
        'source': source_metadata,
        'runtime': runtime_metadata,
        'timing': {
            'clock': 'perf_counter_ns, selected-device CUDA synchronization before and after each block',
            'retention': 'One preallocated Python output-list assignment per call; hashes computed after timing.',
            'warmup_per_repeat': args.warmup,
            'iterations_per_repeat': args.iterations,
            'rng_reset': 'Same CPU and all CUDA RNG states before warmup and again before every timed block.',
        },
        'blocks': blocks,
        'summary_microseconds_per_call': _summary([block['microseconds_per_call'] for block in blocks]),
    }
    report_text = json.dumps(report, indent=2, allow_nan=False) + '\n'
    with args.output.open('x') as stream:
        stream.write(report_text)
    print(json.dumps({'output': str(args.output), 'summary': report['summary_microseconds_per_call']}))


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--checkpoint', type=Path, required=True, help='Local .nemo archive, including a real tiny model.'
    )
    parser.add_argument('--codec', type=Path, required=True, help='Local codec .nemo archive.')
    parser.add_argument('--tokenizer', type=Path, required=True, help='Local phoneme-tokenizer JSON.')
    parser.add_argument('--device', default='cuda:0', help='One CUDA device, e.g. cuda:0.')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--iterations', type=int, default=100)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--hidden-states', type=Path, help='Trusted torch.save tensor [B*(2 if CFG else 1), T, H].')
    parser.add_argument('--cfg-scale', type=float, default=2.5)
    parser.add_argument('--no-cfg', action='store_true')
    parser.add_argument('--temperature', type=float, default=0.6)
    parser.add_argument('--topk', type=int, default=80)
    parser.add_argument(
        '--label', default='', help='Process-order or checkpoint-size label; does not alter execution.'
    )
    args = parser.parse_args(argv)
    for name in ('batch_size', 'iterations', 'repeats', 'topk'):
        if getattr(args, name) <= 0:
            parser.error(f'--{name.replace("_", "-")} must be positive')
    if args.warmup < 0 or args.seed < 0 or args.seed >= 2**63:
        parser.error('--warmup must be nonnegative and --seed must be in [0, 2**63)')
    if not math.isfinite(args.temperature) or args.temperature < 0 or not math.isfinite(args.cfg_scale):
        parser.error('--temperature must be finite and nonnegative; --cfg-scale must be finite')
    if args.device != 'cuda' and not (args.device.startswith('cuda:') and args.device[5:].isdigit()):
        parser.error('--device must name one CUDA device')
    return args


def _validate_assets(args):
    if os.path.lexists(args.output):
        raise FileExistsError(f'Output must not overwrite an existing path: {args.output}')
    assets = {}
    for name in ('checkpoint', 'codec', 'tokenizer', 'hidden_states'):
        path = getattr(args, name)
        if path is None:
            continue
        if not path.is_file():
            raise FileNotFoundError(f'--{name.replace("_", "-")} must be a readable local file: {path}')
        assets[name] = _file_metadata(path)
    if not args.output.parent.is_dir():
        raise FileNotFoundError(f'Output directory must exist: {args.output.parent}')
    return assets


def _require_offline():
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    os.environ['NEMO_TRUST_REMOTE_CODE'] = '0'

    def deny_network(event, args):
        if event in ('socket.connect', 'socket.getaddrinfo', 'socket.sendto'):
            raise RuntimeError(f'Network access is disabled for this local-assets benchmark: {event}')

    sys.addaudithook(deny_network)


def _checkpoint_config(path, omega_conf):
    with tarfile.open(path) as archive:
        configs = [member for member in archive.getmembers() if Path(member.name).name == 'model_config.yaml']
        if len(configs) != 1 or not configs[0].isfile():
            raise ValueError('Checkpoint must contain exactly one model_config.yaml regular file.')
        with archive.extractfile(configs[0]) as stream:
            return omega_conf.create(stream.read().decode('utf-8'))


def _preflight_config(cfg, args, assets):
    from omegaconf import OmegaConf
    from transformers import AutoConfig, AutoTokenizer, T5Tokenizer

    from nemo.collections.tts.data.text_to_speech_dataset_lhotse import setup_tokenizers
    from nemo.core.classes.common import safe_instantiate

    if cfg.get('local_transformer_type', 'none').lower() != 'autoregressive':
        raise ValueError('The checkpoint must have an autoregressive local transformer.')
    if cfg.get('decoder_type', 'huggingface') == 'huggingface':
        backend = AutoConfig.from_pretrained(
            cfg.transformer_hf_backend, local_files_only=True, trust_remote_code=False
        )
        assets['decoder_config'] = {'sha256': _json_hash(backend.to_dict()), 'reference': cfg.transformer_hf_backend}
    for name, config in cfg.text_tokenizers.items():
        if config._target_ in ('AutoTokenizer', 'T5Tokenizer'):
            cls = AutoTokenizer if config._target_ == 'AutoTokenizer' else T5Tokenizer
            tokenizer = cls.from_pretrained(config.pretrained_model, local_files_only=True, trust_remote_code=False)
            assets[f'text_tokenizer:{name}'] = {
                'reference': config.pretrained_model,
                'vocabulary_sha256': _json_hash(tokenizer.get_vocab()),
                'special_tokens': tokenizer.special_tokens_map,
            }

    # Local dictionary and tokenizer operands must be present before model/codec weights load.
    def check_paths(node):
        if not hasattr(node, 'items'):
            return
        for key, value in node.items():
            if hasattr(value, 'items'):
                check_paths(value)
            elif key in ('phoneme_dict', 'heteronyms', 'tokenizer_path') and isinstance(value, str):
                path = Path(value)
                if not path.is_file():
                    raise FileNotFoundError(f'Missing local configuration asset {key}: {path}')
                assets[str(path)] = _file_metadata(path)

    check_paths(cfg.text_tokenizers)
    if cfg.get('phoneme_tokenizer') is not None:
        cfg.phoneme_tokenizer.tokenizer_path = str(args.tokenizer)
        check_paths(cfg.phoneme_tokenizer)
        safe_instantiate(cfg.phoneme_tokenizer)
    setup_tokenizers(
        OmegaConf.create(OmegaConf.to_container(cfg.text_tokenizers)), cfg_nemo_version=cfg.get('nemo_version')
    )


def _hidden_states(args, model, torch, device):
    rows = args.batch_size * (1 if args.no_cfg else 2)
    width = model.cfg.hidden_dim
    if args.hidden_states:
        hidden = torch.load(args.hidden_states, map_location='cpu', weights_only=True)
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
            raise ValueError('--hidden-states must contain one rank-three tensor.')
        if hidden.shape[0] != rows or hidden.shape[1] < 1 or hidden.shape[2] != width:
            raise ValueError(f'Expected hidden states [{rows}, T>=1, {width}], got {tuple(hidden.shape)}')
        if hidden.dtype != torch.float32 or not torch.isfinite(hidden).all():
            raise ValueError('Hidden states must contain finite float32 values; no implicit precision conversion.')
    else:
        generator = torch.Generator(device='cpu').manual_seed(args.seed)
        hidden = torch.randn(rows, 1, width, generator=generator, dtype=torch.float32)
    return hidden.to(device).contiguous()


def _prediction_state(args, model, hidden, torch, device):
    from nemo.collections.tts.models.easy_magpietts_inference import StreamingConfig, StreamingState

    batch = args.batch_size
    config = StreamingConfig(
        batch_size=batch,
        device=device,
        training_mode=model.training_modes[0],
        use_cfg=not args.no_cfg,
        cfg_scale=args.cfg_scale,
        use_local_transformer=True,
        temperature=args.temperature,
        topk=args.topk,
        phoneme_input_type='pred',
        phoneme_sampling_method='argmax',
        dummy_context_embedding_unconditional=None,
    )
    # This carrier is valid only for _predict_audio_codes, not streaming_step/finalize.
    lengths = torch.zeros(batch, dtype=torch.long, device=device)
    flags = torch.zeros(batch, dtype=torch.bool, device=device)
    indices = torch.full((batch,), -1, dtype=torch.long, device=device)
    return StreamingState(
        config=config,
        past_key_values=None,
        cache_seq_len=0,
        all_predictions=[],
        all_phoneme_predictions=[],
        context_audio_codes=torch.empty(batch, model.num_audio_codebooks, 0, dtype=torch.long, device=device),
        context_audio_codes_lens=lengths.clone(),
        context_lens=lengths.clone(),
        full_context_embedding=hidden[:, :0, :],
        full_context_lens=lengths.clone(),
        context_position=lengths.clone(),
        text_tokens_seen=lengths.clone(),
        turn_text_tokens_seen=lengths.clone(),
        phoneme_steps=lengths.clone(),
        audio_steps=lengths.clone(),
        phoneme_stream_ended=flags.clone(),
        phoneme_eos_detected=flags.clone(),
        finished=flags.clone(),
        last_hidden=hidden,
        text_finished=flags.clone(),
        last_phoneme_tokens=None,
        last_audio_codes=None,
        audio_prediction_start_idx=indices.clone(),
        audio_prediction_end_idx=indices.clone(),
        phoneme_prediction_start_idx=indices.clone(),
        phoneme_prediction_end_idx=indices.clone(),
    )


def _capture_rng(torch):
    return torch.get_rng_state(), torch.cuda.get_rng_state_all()


def _restore_rng(torch, rng):
    torch.set_rng_state(rng[0])
    torch.cuda.set_rng_state_all(rng[1])


def _rng_metadata(rng):
    return {'cpu': _tensor_metadata(rng[0])['sha256'], 'cuda': [_tensor_metadata(s)['sha256'] for s in rng[1]]}


def _tensor_metadata(tensor):
    tensor = tensor.detach().cpu().contiguous()
    return {'shape': list(tensor.shape), 'dtype': str(tensor.dtype), 'sha256': _bytes_hash(tensor.numpy().tobytes())}


def _file_metadata(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'path': str(path.resolve()), 'size_bytes': path.stat().st_size, 'sha256': digest.hexdigest()}


def _bytes_hash(value):
    return hashlib.sha256(value).hexdigest()


def _json_hash(value):
    return _bytes_hash(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def _summary(values):
    return {'median': statistics.median(values), 'min': min(values), 'max': max(values)}


def _source_metadata(model):
    import inspect

    root = Path(__file__).resolve().parents[2]
    import nemo.collections.tts.modules.magpietts_inference.utils as loader_module
    import nemo.collections.tts.modules.magpietts_modules as sampling_module

    revision = _git_metadata(root, ['rev-parse', 'HEAD'])
    status = _git_metadata(root, ['status', '--porcelain'])
    return {
        'git_head': revision['stdout'].strip() if revision['returncode'] == 0 else None,
        'git_status': status['stdout'] if status['returncode'] == 0 else None,
        'git_observations': {'revision': revision, 'status': status},
        'script': _file_metadata(Path(__file__)),
        'model': _file_metadata(Path(inspect.getfile(type(model)))),
        'predictor': _file_metadata(Path(inspect.getfile(model._predict_audio_codes))),
        'loader': _file_metadata(Path(inspect.getfile(loader_module))),
        'sampling': _file_metadata(Path(inspect.getfile(sampling_module))),
    }


def _git_metadata(root, arguments):
    try:
        result = subprocess.run(['git', '-C', str(root), *arguments], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'returncode': None, 'stdout': '', 'error': str(error)}
    return {'returncode': result.returncode, 'stdout': result.stdout, 'error': result.stderr}


def _runtime_metadata(torch, device):
    properties = torch.cuda.get_device_properties(device)
    return {
        'python': sys.version,
        'platform': platform.platform(),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
        'device': str(device),
        'device_name': properties.name,
        'device_uuid': str(getattr(properties, 'uuid', 'unavailable')),
        'device_total_memory': properties.total_memory,
        'cuda_device_count': torch.cuda.device_count(),
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
    }


if __name__ == '__main__':
    main()
