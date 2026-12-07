# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Count entries to one Python function while running the benchmark CLI."""

import json
import runpy
import sys
from pathlib import Path
from types import CodeType


def _run_with_call_count(target_code: CodeType, report: Path, argv: list[str]) -> None:
    """Run the CLI without replacing the observed function or existing hooks."""
    monitoring = sys.monitoring
    for tool in range(5, -1, -1):
        try:
            monitoring.use_tool_id(tool, 'easy-magpie-benchmark')
        except ValueError:
            continue
        break
    else:
        raise RuntimeError('No free sys.monitoring tool ID for the benchmark observer.')

    calls = 0
    original_argv = sys.argv
    original_profile = sys.getprofile()
    original_trace = sys.gettrace()

    def count_call(code: CodeType, instruction_offset: int) -> None:
        nonlocal calls
        if code is target_code:
            calls += 1

    try:
        monitoring.set_events(tool, 0)
        monitoring.register_callback(tool, monitoring.events.PY_START, count_call)
        monitoring.set_local_events(tool, target_code, monitoring.events.PY_START)
        sys.argv = argv
        runpy.run_path(argv[0], run_name='__main__')
    finally:
        sys.argv = original_argv
        monitoring.set_local_events(tool, target_code, 0)
        monitoring.set_events(tool, 0)
        removed_callback = monitoring.register_callback(tool, monitoring.events.PY_START, None)
        monitoring.free_tool_id(tool)

    observed = {
        'calls': calls,
        'observer': {
            'global_events': monitoring.get_events(tool),
            'local_events': monitoring.get_local_events(tool, target_code),
            'callback_removed': removed_callback is count_call,
            'tool_released': monitoring.get_tool(tool) is None,
            'argv_restored': sys.argv is original_argv,
            'profile_unchanged': sys.getprofile() is original_profile,
            'trace_unchanged': sys.gettrace() is original_trace,
        },
    }
    with report.open('x') as stream:
        json.dump(observed, stream)
        stream.write('\n')


if __name__ == '__main__':
    from nemo.collections.tts.models.easy_magpietts_inference import EasyMagpieTTSInferenceModel

    _run_with_call_count(EasyMagpieTTSInferenceModel._predict_audio_codes.__code__, Path(sys.argv[1]), sys.argv[2:])
