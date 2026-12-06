# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run with unittest discovery; these tests import neither NeMo nor PyTorch."""

import ast
import builtins
import contextlib
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


class AudioCodeBenchmarkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script = Path(__file__).resolve().parents[1] / 'benchmark_easy_magpietts_audio_codes.py'
        spec = importlib.util.spec_from_file_location('audio_code_benchmark', cls.script)
        cls.benchmark = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.benchmark)

    def test_import_and_help_do_not_load_model_dependencies(self):
        code = (
            'import runpy, sys; '
            f'runpy.run_path({str(self.script)!r}, run_name="benchmark_test"); '
            'assert "torch" not in sys.modules; assert "nemo" not in sys.modules'
        )
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        help_result = subprocess.run([sys.executable, str(self.script), '--help'], capture_output=True, text=True)
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn('--hidden-states', help_result.stdout)

    def test_dependency_modules_use_one_import_style(self):
        tree = ast.parse(self.script.read_text())
        modules = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        from_modules = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        self.assertEqual(modules & from_modules, set())

    def test_production_defaults(self):
        args = self.benchmark._parse_args(_arguments())
        self.assertEqual((args.batch_size, args.cfg_scale, args.temperature, args.topk), (4, 2.5, 0.6, 80))
        self.assertEqual((args.warmup, args.iterations, args.repeats), (20, 100, 5))
        self.assertFalse(args.no_cfg)
        self.assertEqual(args.device, 'cuda:0')

    def test_controls(self):
        args = self.benchmark._parse_args(
            _arguments() + ['--no-cfg', '--temperature', '0', '--batch-size', '2', '--label', 'tiny']
        )
        self.assertTrue(args.no_cfg)
        self.assertEqual(args.temperature, 0)
        self.assertEqual(args.batch_size, 2)
        self.assertEqual(args.label, 'tiny')

    def test_relative_nvidia_checkpoint_is_passed_as_an_existing_absolute_local_file(self) -> None:
        """Relative checkpoint names reach the loader as existing absolute paths."""
        with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
            root = Path('.')
            _local_assets(root)
            checkpoint = root / 'nvidia' / 'local.nemo'
            checkpoint.parent.mkdir()
            (root / 'checkpoint.nemo').rename(checkpoint)
            arguments = _arguments(root)
            arguments[arguments.index('--checkpoint') + 1] = str(checkpoint)
            with _mock_runtime(self.benchmark) as loader:
                self.benchmark.main(arguments)
            loader.assert_called_once()
            loaded_checkpoint = Path(loader.call_args.args[0]['nemo_file'])
            self.assertTrue(loaded_checkpoint.is_absolute())
            self.assertTrue(loaded_checkpoint.is_file())
            self.assertEqual(loaded_checkpoint, checkpoint.resolve())
            self.assertFalse(str(loaded_checkpoint).startswith('nvidia/'))

    def test_invalid_measurement_options(self):
        for option, value in (
            ('--warmup', '-1'),
            ('--iterations', '0'),
            ('--repeats', '0'),
            ('--batch-size', '0'),
            ('--topk', '0'),
            ('--temperature', '-0.1'),
            ('--temperature', 'nan'),
            ('--cfg-scale', 'inf'),
            ('--seed', '-1'),
            ('--device', 'cpu'),
            ('--device', 'cuda:foo'),
        ):
            with self.subTest(option=option, value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    self.benchmark._parse_args(_arguments() + [option, value])

    def test_all_input_assets_are_required_before_runtime_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'checkpoint.nemo'
            checkpoint.write_bytes(b'checkpoint')
            args = self.benchmark._parse_args(_arguments(root))
            with self.assertRaisesRegex(FileNotFoundError, '--codec'):
                self.benchmark._validate_assets(args)
            result = subprocess.run(
                [sys.executable, str(self.script), *_arguments(root)], capture_output=True, text=True
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('--codec', result.stderr)
            self.assertNotIn('import torch', result.stderr)

    def test_asset_hashes_and_output_protection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('checkpoint.nemo', 'codec.nemo', 'tokenizer.json'):
                (root / name).write_bytes(b'local asset')
            args = self.benchmark._parse_args(_arguments(root))
            assets = self.benchmark._validate_assets(args)
            self.assertEqual(set(assets), {'checkpoint', 'codec', 'tokenizer'})
            self.assertEqual(assets['checkpoint']['sha256'], hashlib.sha256(b'local asset').hexdigest())
            self.assertEqual(assets['checkpoint']['size_bytes'], 11)
            args.output = args.checkpoint
            with self.assertRaisesRegex(FileExistsError, 'overwrite'):
                self.benchmark._validate_assets(args)

    def test_main_preserves_dictionary_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _local_assets(root)
            dictionary = root / 'dictionary.txt'
            original = b'word  W ER D\n'
            dictionary.write_bytes(original)
            cfg = {'text_tokenizers': {'g2p': {'phoneme_dict': str(dictionary)}}}

            def preflight_dictionary(config, args, assets):
                path = Path(config['text_tokenizers']['g2p']['phoneme_dict'])
                assets[str(path)] = self.benchmark._file_metadata(path)

            with (
                _mock_runtime(self.benchmark) as loader,
                patch.object(self.benchmark, '_checkpoint_config', return_value=cfg),
                patch.object(self.benchmark, '_preflight_config', side_effect=preflight_dictionary),
            ):
                try:
                    self.benchmark.main(_arguments(root) + ['--output', str(dictionary)])
                except FileExistsError as error:
                    rejection = error
                else:
                    rejection = None
            self.assertEqual(dictionary.read_bytes(), original)
            self.assertIsInstance(rejection, FileExistsError)
            loader.assert_not_called()

    def test_main_preserves_checkpoint_hardlink_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _local_assets(root)
            checkpoint = root / 'checkpoint.nemo'
            original = checkpoint.read_bytes()
            output = root / 'checkpoint-alias.json'
            output.hardlink_to(checkpoint)
            with _mock_runtime(self.benchmark) as loader:
                try:
                    self.benchmark.main(_arguments(root) + ['--output', str(output)])
                except FileExistsError as error:
                    rejection = error
                else:
                    rejection = None
            self.assertEqual(checkpoint.read_bytes(), original)
            self.assertEqual(output.read_bytes(), original)
            self.assertTrue(output.samefile(checkpoint))
            self.assertIsInstance(rejection, FileExistsError)
            loader.assert_not_called()

    def test_existing_outputs_are_rejected_before_asset_reads_and_runtime_imports(self):
        for kind in ('report', 'dictionary', 'hardlink', 'symlink', 'broken_symlink', 'directory'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                _local_assets(root)
                output = root / 'report.json'
                target = root / 'checkpoint.nemo'
                _existing_output(output, target, kind)
                original_import = builtins.__import__

                def import_without_runtime(name, *args, **kwargs):
                    if name.split('.')[0] in ('torch', 'omegaconf', 'nemo'):
                        raise AssertionError('Runtime import before rejection')
                    return original_import(name, *args, **kwargs)

                with (
                    patch.object(self.benchmark, '_file_metadata') as metadata,
                    patch.object(self.benchmark, '_require_offline') as offline,
                    patch('builtins.__import__', side_effect=import_without_runtime),
                ):
                    with self.assertRaisesRegex(FileExistsError, 'overwrite'):
                        self.benchmark.main(_arguments(root))
                metadata.assert_not_called()
                offline.assert_not_called()
                self.assertTrue(output.exists() or output.is_symlink())
                self.assertEqual(target.read_bytes(), b'local asset')
                if output.is_symlink():
                    self.assertEqual(output.readlink(), root / 'missing' if kind == 'broken_symlink' else target)
                elif output.is_file():
                    self.assertEqual(output.read_bytes(), b'local asset' if kind == 'hardlink' else b'existing data')
                else:
                    self.assertEqual(list(output.iterdir()), [])

    def test_late_output_creation_cannot_overwrite_or_remove_existing_paths(self):
        for kind in ('report', 'hardlink', 'symlink', 'broken_symlink', 'directory'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                _local_assets(root)
                output = root / 'report.json'
                target = root / 'checkpoint.nemo'

                def create_output(*args):
                    _existing_output(output, target, kind)
                    return {}

                with _mock_runtime(self.benchmark, runtime_metadata=create_output) as loader:
                    with self.assertRaises(FileExistsError):
                        self.benchmark.main(_arguments(root))
                loader.assert_called_once()
                self.assertTrue(output.exists() or output.is_symlink())
                self.assertEqual(target.read_bytes(), b'local asset')
                if output.is_symlink():
                    self.assertEqual(output.readlink(), root / 'missing' if kind == 'broken_symlink' else target)
                    if kind == 'broken_symlink':
                        self.assertFalse((root / 'missing').exists())
                elif output.is_file():
                    self.assertEqual(output.read_bytes(), b'local asset' if kind == 'hardlink' else b'existing data')
                else:
                    self.assertEqual(list(output.iterdir()), [])

    def test_new_report_is_valid_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _local_assets(root)
            with _mock_runtime(self.benchmark) as loader:
                self.benchmark.main(_arguments(root))
            loader.assert_called_once()
            report = json.loads((root / 'report.json').read_text())
            self.assertEqual(report['schema_version'], 1)
            self.assertEqual(report['assets']['checkpoint']['sha256'], hashlib.sha256(b'local asset').hexdigest())
            self.assertEqual(len(report['blocks']), 1)
            self.assertTrue(report['blocks'][0]['all_returns_alias'])
            self.assertEqual(report['blocks'][0]['rng_before'], report['blocks'][0]['rng_after'])

    def test_optional_hidden_states_must_exist(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('checkpoint.nemo', 'codec.nemo', 'tokenizer.json'):
                (root / name).write_bytes(b'local asset')
            args = self.benchmark._parse_args(_arguments(root) + ['--hidden-states', str(root / 'missing.pt')])
            with self.assertRaisesRegex(FileNotFoundError, '--hidden-states'):
                self.benchmark._validate_assets(args)

    def test_output_parent_must_exist(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('checkpoint.nemo', 'codec.nemo', 'tokenizer.json'):
                (root / name).write_bytes(b'local asset')
            args = self.benchmark._parse_args(_arguments(root))
            args.output = root / 'absent' / 'report.json'
            with self.assertRaisesRegex(FileNotFoundError, 'Output directory'):
                self.benchmark._validate_assets(args)

    def test_report_digest_is_canonical_and_sensitive_to_codes_alias_and_rng(self):
        original = {'codes': [1, 2], 'alias': True, 'rng': 'abc'}
        self.assertEqual(
            self.benchmark._json_hash(original),
            self.benchmark._json_hash({'rng': 'abc', 'alias': True, 'codes': [1, 2]}),
        )
        for key, value in (('codes', [2, 1]), ('alias', False), ('rng', 'def')):
            self.assertNotEqual(
                self.benchmark._json_hash(original), self.benchmark._json_hash({**original, key: value})
            )
        self.assertEqual(json.loads(json.dumps(original)), original)

    def test_summary_keeps_spread(self):
        self.assertEqual(self.benchmark._summary([9, 1, 2, 4, 3]), {'median': 3, 'min': 1, 'max': 9})

    def test_archive_config_is_read_without_extracting_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.nemo'
            content = b'{"hidden_dim": 32}'
            with tarfile.open(path, 'w') as archive:
                member = tarfile.TarInfo('./model_config.yaml')
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))
            self.assertEqual(self.benchmark._checkpoint_config(path, _JsonConfig), {'hidden_dim': 32})
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_archive_requires_one_unambiguous_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.nemo'
            for names in ((), ('a/model_config.yaml', 'b/model_config.yaml')):
                with tarfile.open(path, 'w') as archive:
                    for name in names:
                        member = tarfile.TarInfo(name)
                        member.size = 2
                        archive.addfile(member, io.BytesIO(b'{}'))
                with self.assertRaisesRegex(ValueError, 'exactly one'):
                    self.benchmark._checkpoint_config(path, _JsonConfig)

    def test_timing_brackets_only_real_predictions(self):
        tree = ast.parse(self.script.read_text())
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
        timed_loop = next(
            node for node in ast.walk(main) if isinstance(node, ast.For) and ast.unparse(node.target) == 'iteration'
        )
        self.assertEqual(len(timed_loop.body), 1)
        self.assertEqual(ast.unparse(timed_loop.body[0].value), 'model._predict_audio_codes(state)')
        repeat = next(
            node for node in ast.walk(main) if isinstance(node, ast.For) and ast.unparse(node.target) == 'repeat'
        )
        timed_index = repeat.body.index(timed_loop)
        self.assertEqual(ast.unparse(repeat.body[timed_index - 2]), 'torch.cuda.synchronize(device)')
        self.assertEqual(ast.unparse(repeat.body[timed_index - 1]), 'start = time.perf_counter_ns()')
        self.assertEqual(ast.unparse(repeat.body[timed_index + 1]), 'torch.cuda.synchronize(device)')
        self.assertEqual(ast.unparse(repeat.body[timed_index + 2]), 'elapsed_ns = time.perf_counter_ns() - start')
        restore_indices = [
            i for i, statement in enumerate(repeat.body) if ast.unparse(statement) == '_restore_rng(torch, rng)'
        ]
        warmup_index = next(i for i, statement in enumerate(repeat.body) if isinstance(statement, ast.For))
        self.assertEqual(len(restore_indices), 2)
        self.assertLess(restore_indices[0], warmup_index)
        self.assertGreater(restore_indices[1], warmup_index)
        self.assertLess(restore_indices[1], timed_index - 2)

    def test_offline_guard_is_isolated_and_refuses_network(self):
        code = (
            'import runpy, socket, os; '
            f'm = runpy.run_path({str(self.script)!r}, run_name="benchmark_test"); '
            'm["_require_offline"](); '
            'assert os.environ["HF_HUB_OFFLINE"] == "1"; '
            'socket.getaddrinfo("example.invalid", 443)'
        )
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Network access is disabled', result.stderr)


@contextlib.contextmanager
def _mock_runtime(benchmark, runtime_metadata=None):
    local_ar = SimpleNamespace(value='autoregressive')
    model = Mock(
        cfg=SimpleNamespace(hidden_dim=2),
        local_transformer_type=local_ar,
        training=False,
        audio_embedding_dim=2,
        num_audio_codebooks=1,
        frame_stacking_factor=1,
        num_all_tokens_per_codebook=8,
        final_proj=SimpleNamespace(weight=SimpleNamespace(shape=(2, 2))),
    )
    model.eval.return_value.float.return_value = model
    model.parameters.return_value = []
    codes = object()
    model._predict_audio_codes.return_value = codes, codes
    loader = Mock(return_value=(model, 'local'))
    modules = {
        'torch': SimpleNamespace(
            device=lambda value: SimpleNamespace(index=0),
            cuda=Mock(is_available=Mock(return_value=True)),
            manual_seed=Mock(),
            inference_mode=contextlib.nullcontext,
        ),
        'omegaconf': SimpleNamespace(OmegaConf=SimpleNamespace(to_container=lambda *args, **kwargs: {})),
        'nemo.collections.tts.modules.magpietts_inference.utils': SimpleNamespace(
            ModelLoadConfig=lambda **kwargs: kwargs, load_easy_magpie_model=loader
        ),
        'nemo.collections.tts.modules.magpietts_modules': SimpleNamespace(
            LocalTransformerType=SimpleNamespace(AR=local_ar)
        ),
    }
    # Dotted module imports need the package attributes as well as sys.modules entries.
    for name in tuple(modules):
        parts = name.split('.')
        for index in range(1, len(parts)):
            parent = '.'.join(parts[:index])
            child = '.'.join(parts[: index + 1])
            modules.setdefault(parent, SimpleNamespace())
            modules.setdefault(child, SimpleNamespace())
            setattr(modules[parent], parts[index], modules[child])
    state = SimpleNamespace(
        config=SimpleNamespace(use_cfg=True, cfg_scale=2.5, temperature=0.6, topk=80, use_local_transformer=True)
    )
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.dict(sys.modules, modules))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        replacements = {
            '_require_offline': Mock(),
            '_checkpoint_config': Mock(return_value={}),
            '_preflight_config': Mock(),
            '_hidden_states': Mock(return_value=object()),
            '_prediction_state': Mock(return_value=state),
            '_capture_rng': Mock(return_value=(b'cpu', [b'cuda'])),
            '_restore_rng': Mock(),
            '_rng_metadata': Mock(return_value={'cpu': 'cpu', 'cuda': ['cuda']}),
            '_tensor_metadata': Mock(return_value={'shape': [1], 'dtype': 'float32', 'sha256': 'codes'}),
            '_source_metadata': Mock(return_value={}),
            '_runtime_metadata': Mock(side_effect=runtime_metadata, return_value={}),
        }
        for name, replacement in replacements.items():
            stack.enter_context(patch.object(benchmark, name, replacement))
        parse_args = benchmark._parse_args

        def one_iteration(argv):
            return parse_args(argv + ['--warmup', '0', '--iterations', '1', '--repeats', '1'])

        stack.enter_context(patch.object(benchmark, '_parse_args', side_effect=one_iteration))
        yield loader


def _local_assets(root):
    for name in ('checkpoint.nemo', 'codec.nemo', 'tokenizer.json'):
        (root / name).write_bytes(b'local asset')


def _existing_output(output, target, kind):
    if kind == 'hardlink':
        output.hardlink_to(target)
    elif kind == 'symlink':
        output.symlink_to(target)
    elif kind == 'broken_symlink':
        output.symlink_to(output.parent / 'missing')
    elif kind == 'directory':
        output.mkdir()
    else:
        output.write_bytes(b'existing data')


class _JsonConfig:
    create = staticmethod(json.loads)


def _arguments(root=Path('.')):
    return [
        '--checkpoint',
        str(root / 'checkpoint.nemo'),
        '--codec',
        str(root / 'codec.nemo'),
        '--tokenizer',
        str(root / 'tokenizer.json'),
        '--output',
        str(root / 'report.json'),
    ]


if __name__ == '__main__':
    unittest.main()
