# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest


@pytest.mark.unit
class TestBenchmarkObserver(unittest.TestCase):
    """Exercise the observer with synthetic Python code and no model imports."""

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.script = self.root / 'cli.py'
        self.report = self.root / 'calls.json'
        self.run_observer = runpy.run_path(str(Path(__file__).with_name('_easy_magpietts_benchmark_observer.py')))[
            '_run_with_call_count'
        ]
        self.module = ModuleType('_benchmark_observer_control')
        exec(
            'def target(fail=False):\n    if fail:\n        raise ValueError("prediction failure")\n',
            self.module.__dict__,
        )
        namespace = {}
        exec('def target():\n    return "different code, same name"\n', namespace)
        self.module.other = namespace['target']
        self.module.failure = RuntimeError('CLI failure')
        modules = patch.dict(sys.modules, {self.module.__name__: self.module})
        modules.start()
        self.addCleanup(modules.stop)
        self.code = self.module.target.__code__
        self.original_argv = sys.argv
        self.original_profile = sys.getprofile()
        self.original_trace = sys.gettrace()
        self.tools = [sys.monitoring.get_tool(tool) for tool in range(6)]
        self.events = [sys.monitoring.get_events(tool) for tool in range(6)]
        self.local_events = [sys.monitoring.get_local_events(tool, self.code) for tool in range(6)]

    def tearDown(self) -> None:
        self.assertIs(sys.argv, self.original_argv)
        self.assertIs(sys.getprofile(), self.original_profile)
        self.assertIs(sys.gettrace(), self.original_trace)
        self.assertEqual([sys.monitoring.get_tool(tool) for tool in range(6)], self.tools)
        self.assertEqual([sys.monitoring.get_events(tool) for tool in range(6)], self.events)
        self.assertEqual([sys.monitoring.get_local_events(tool, self.code) for tool in range(6)], self.local_events)

    def test_counts_exact_code_including_raised_calls(self) -> None:
        """Only starts of the selected code count, including a call that raises."""
        self.script.write_text(
            'import sys\n'
            'from _benchmark_observer_control import target, other\n'
            'assert __name__ == "__main__"\n'
            'assert sys.argv[1:] == ["--unchanged", "152"]\n'
            'tool = next(t for t in range(6) if sys.monitoring.get_tool(t) == "easy-magpie-benchmark")\n'
            'assert sys.monitoring.get_events(tool) == 0\n'
            'assert sys.monitoring.get_local_events(tool, target.__code__) == sys.monitoring.events.PY_START\n'
            'assert sys.monitoring.get_local_events(tool, other.__code__) == 0\n'
            'other()\n'
            'target()\n'
            'try:\n    target(True)\nexcept ValueError:\n    pass\n'
            'other()\n'
            'target()\n'
        )
        self.run_observer(self.code, self.report, [str(self.script), '--unchanged', '152'])
        observed = json.loads(self.report.read_text())
        self.assertEqual(observed['calls'], 3)
        self.assertEqual(
            observed['observer'],
            {
                'global_events': 0,
                'local_events': 0,
                'callback_removed': True,
                'tool_released': True,
                'argv_restored': True,
                'profile_unchanged': True,
                'trace_unchanged': True,
            },
        )

    def test_cli_failure_propagates_without_a_success_report(self) -> None:
        """A failed CLI keeps its original exception and releases the observer."""
        self.script.write_text('from _benchmark_observer_control import target, failure\ntarget()\nraise failure\n')
        with self.assertRaises(RuntimeError) as caught:
            self.run_observer(self.code, self.report, [str(self.script)])
        self.assertIs(caught.exception, self.module.failure)
        self.assertFalse(self.report.exists())

    def test_existing_report_is_not_overwritten(self) -> None:
        """The observer creates its count report exclusively."""
        self.script.write_text('from _benchmark_observer_control import target\ntarget()\n')
        self.report.write_text('existing report')
        with self.assertRaises(FileExistsError):
            self.run_observer(self.code, self.report, [str(self.script)])
        self.assertEqual(self.report.read_text(), 'existing report')

    def test_occupied_tool_is_untouched(self) -> None:
        """The observer leaves another tool's callback and local events intact."""
        monitoring = sys.monitoring
        tool = next(tool for tool in range(5, -1, -1) if monitoring.get_tool(tool) is None)
        callback = lambda code, offset: None
        monitoring.use_tool_id(tool, 'occupied-control')
        monitoring.register_callback(tool, monitoring.events.PY_START, callback)
        monitoring.set_local_events(tool, self.module.other.__code__, monitoring.events.PY_START)
        try:
            self.script.write_text('from _benchmark_observer_control import target, other\nother()\ntarget()\n')
            self.run_observer(self.code, self.report, [str(self.script)])
            self.assertEqual(json.loads(self.report.read_text())['calls'], 1)
            self.assertEqual(monitoring.get_tool(tool), 'occupied-control')
            self.assertEqual(monitoring.get_events(tool), 0)
            self.assertEqual(monitoring.get_local_events(tool, self.module.other.__code__), monitoring.events.PY_START)
        finally:
            monitoring.set_local_events(tool, self.module.other.__code__, 0)
            removed_callback = monitoring.register_callback(tool, monitoring.events.PY_START, None)
            monitoring.free_tool_id(tool)
        self.assertIs(removed_callback, callback)

    def test_no_free_tool_fails_without_overwriting(self) -> None:
        """Exhausted tool slots fail before running the CLI."""
        monitoring = sys.monitoring
        tools = [tool for tool in range(6) if monitoring.get_tool(tool) is None]
        try:
            for tool in tools:
                monitoring.use_tool_id(tool, 'occupied-control')
            with self.assertRaisesRegex(RuntimeError, 'No free sys.monitoring tool ID'):
                self.run_observer(self.code, self.report, [str(self.script)])
            for tool in tools:
                self.assertEqual(monitoring.get_tool(tool), 'occupied-control')
            self.assertFalse(self.report.exists())
        finally:
            for tool in tools:
                monitoring.free_tool_id(tool)


if __name__ == '__main__':
    unittest.main()
