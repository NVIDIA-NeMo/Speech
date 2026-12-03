# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

WORKFLOW = Path(__file__).parents[1] / 'workflows' / 'secrets-detector.yml'


class SecretsDetectorTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.repo = Path(self.directory.name)
        self.git('init', '-q')
        self.git('config', 'commit.gpgsign', 'false')
        self.git('config', 'user.name', 'Workflow test')
        self.git('config', 'user.email', 'workflow@example.invalid')
        baseline = {
            'version': '1.5.0',
            'plugins_used': [{'name': 'KeywordDetector', 'keyword_exclude': ''}],
            'filters_used': [],
            'results': {},
            'generated_at': '2026-01-01T00:00:00Z',
        }
        (self.repo / '.secrets.baseline').write_text(json.dumps(baseline))
        (self.repo / 'existing.txt').write_text('original\n')
        self.commit()
        self.base = self.git('rev-parse', 'HEAD').strip()
        self.git('update-ref', 'refs/remotes/origin/main', self.base)

    def git(self, *args):
        return subprocess.check_output(['git', *args], cwd=self.repo, text=True)

    def commit(self):
        self.git('add', '.')
        self.git('commit', '-qm', 'fixture')

    def scan(self):
        self.commit()
        head = self.git('rev-parse', 'HEAD').strip()
        self.git('checkout', '--detach', self.base)
        workflow = yaml.safe_load(WORKFLOW.read_text())
        step = next(s for s in workflow['jobs']['main']['steps'] if s.get('name') == 'Run on change-set')
        env = dict(os.environ, BASE_SHA=self.base, HEAD_SHA=head)
        return subprocess.run(
            ['bash', '-e', '-o', 'pipefail', '-c', step['run']], cwd=self.repo, env=env, capture_output=True, text=True
        )

    def test_changed_head_secret_is_rejected_from_base_checkout(self):
        (self.repo / 'new-file.txt').write_text(
            'password = "SyntheticSecretForWorkflow123456789!"\n'  # pragma: allowlist secret
        )
        result = self.scan()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Potential new secret in 'new-file.txt'", result.stdout)

    def test_pr_baseline_cannot_allow_new_secret(self):
        (self.repo / '.secrets.baseline').write_text('{"plugins_used": [], "results": {}}')
        (self.repo / 'secret.txt').write_text(
            'password = "SyntheticSecretForWorkflow123456789!"\n'  # pragma: allowlist secret
        )
        result = self.scan()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Potential new secret in 'secret.txt'", result.stdout)

    def test_hostile_names_renames_and_deletions_are_data(self):
        self.git('mv', 'existing.txt', 'renamed file.txt')
        for name in ['space name.txt', 'line\nbreak.txt', '--plugin=evil.py', '$(touch PWNED).txt']:
            (self.repo / name).write_text('ordinary text\n')
        result = self.scan()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((self.repo / 'PWNED').exists())

    def test_symlink_does_not_read_outside_repository(self):
        external = self.repo.parent / (self.repo.name + '-outside-secret')
        external.write_text('password = "SyntheticSecretForWorkflow123456789!"\n')  # pragma: allowlist secret
        self.addCleanup(external.unlink)
        (self.repo / 'link.txt').symlink_to(external)
        result = self.scan()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_pr_python_configuration_is_not_executed(self):
        sentinel = str(self.repo / 'PWNED')
        (self.repo / 'sitecustomize.py').write_text(f'open({sentinel!r}, "w").write("executed")\n')
        (self.repo / '.secrets.baseline').write_text(
            '{"plugins_used": [{"name": "Evil", "path": "sitecustomize.py"}], "results": {}}'
        )
        result = self.scan()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((self.repo / 'PWNED').exists())

    def test_baselined_secret_with_moved_line_does_not_block(self):
        secret = 'SyntheticSecretForWorkflow123456789!'  # pragma: allowlist secret
        (self.repo / 'existing.txt').write_text(f'password = "{secret}"\n')
        baseline_path = self.repo / '.secrets.baseline'
        baseline = json.loads(baseline_path.read_text())
        baseline['results'] = {
            'existing.txt': [
                {
                    'type': 'Secret Keyword',
                    'hashed_secret': hashlib.sha1(secret.encode()).hexdigest(),
                    'line_number': 1,
                    'is_verified': False,
                }
            ]
        }
        baseline_path.write_text(json.dumps(baseline))
        self.commit()
        self.base = self.git('rev-parse', 'HEAD').strip()
        (self.repo / 'existing.txt').write_text(f'ordinary line\npassword = "{secret}"\n')
        result = self.scan()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads(baseline_path.read_text()), baseline)

    def test_deletion_only_succeeds(self):
        (self.repo / 'existing.txt').unlink()
        result = self.scan()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
