# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run with unittest discovery; these tests import neither NeMo nor PyTorch."""

import ast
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
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                self.benchmark._validate_assets(args)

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
