# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in diagnostics; never enabled in timed production comparisons."""
import cProfile
import functools
import json
import os
import pstats
from pathlib import Path


class Probe:
    def __init__(self, role, cuda=False):
        self.base = Path(os.environ['EASYMAGPIE_TIMESTAMP_PROFILE'])
        self.root, self.phase = self.base, None
        self.role, self.cuda = role, cuda
        self.active = self.done = self.batch_open = False
        self.polls = self.steps = 0
        self.cpu = cProfile.Profile()
        self.trace = None

    def before(self):
        if self.batch_open:
            return
        self.batch_open = True
        if self.active:
            return
        self.polls += 1
        if self.polls % 16 or not (self.base / 'enable').exists():
            return
        phase = (self.base / 'enable').read_text().strip()
        if not phase or phase == self.phase:
            return
        if phase not in ('c1', 'c8'):
            raise ValueError('Unknown timestamp profiling phase')
        self.phase, self.root = phase, self.base / phase
        self.cpu = cProfile.Profile()
        self.steps, self.done, self.trace = 0, False, None
        self.root.mkdir(parents=True, exist_ok=True)
        if self.cuda:
            import torch

            self.trace = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            )
            self.trace.__enter__()
        self.cpu.enable()
        self.active = True

    def after(self):
        self.batch_open = False
        if not self.active:
            return
        self.steps += 1
        if self.steps < int(os.environ.get('EASYMAGPIE_TIMESTAMP_PROFILE_STEPS', '32')):
            return
        self.cpu.disable()
        self.active, self.done = False, True
        prefix = self.root / (self.role + '_' + str(os.getpid()))
        self.cpu.dump_stats(str(prefix) + '.pstats')
        rows = []
        for (filename, line, name), (primitive, calls, own, cumulative, _) in pstats.Stats(self.cpu).stats.items():
            rows.append(
                dict(
                    file=filename,
                    line=line,
                    function=name,
                    calls=calls,
                    self_ms=own * 1000,
                    cumulative_ms=cumulative * 1000,
                )
            )
        rows.sort(key=lambda x: x['cumulative_ms'], reverse=True)
        Path(str(prefix) + '_cpu.json').write_text(json.dumps(dict(steps=self.steps, functions=rows), indent=2))
        if self.trace is not None:
            self.trace.__exit__(None, None, None)
            self.trace.export_chrome_trace(str(prefix) + '_trace.json')
            averages = self.trace.key_averages()
            Path(str(prefix) + '_gpu.txt').write_text(averages.table(sort_by='self_device_time_total', row_limit=70))
            Path(str(prefix) + '_torch_cpu.txt').write_text(
                averages.table(sort_by='self_cpu_time_total', row_limit=70)
            )
        Path(str(prefix) + '_COMPLETE').write_text(str(self.steps))
        print('TIMESTAMP_PROFILE_COMPLETE', str(prefix), self.steps, flush=True)


def install_timestamp_profiling():
    from easymagpie_vllm_omni.timestamp_observer import V2TimestampObserver

    if getattr(V2TimestampObserver, '_diagnostic_profile_installed', False):
        return
    V2TimestampObserver._diagnostic_profile_installed = True
    import torch
    from easymagpie_vllm_omni.fast_readout import FastCausalReadout
    from easymagpie_vllm_omni.readout_graph import ReadoutStepGraphs
    from easymagpie_vllm_omni.timestamps import StreamingAlignmentDecoder

    original_register = V2TimestampObserver.register_query

    @functools.wraps(original_register)
    def register(self, *args, **kwargs):
        info = args[1] if len(args) > 1 else kwargs.get('info', {})
        if info.get('request_id') is not None:
            if not hasattr(self, '_diagnostic_probe'):
                self._diagnostic_probe = Probe('worker', cuda=True)
            self._diagnostic_probe.before()
        return original_register(self, *args, **kwargs)

    V2TimestampObserver.register_query = register

    original_finish = V2TimestampObserver.finish_forward

    @functools.wraps(original_finish)
    def finish(self, *args, **kwargs):
        try:
            with torch.profiler.record_function('timestamps/finish_forward'):
                return original_finish(self, *args, **kwargs)
        finally:
            if hasattr(self, '_diagnostic_probe'):
                self._diagnostic_probe.after()

    V2TimestampObserver.finish_forward = finish

    for cls, method, label in [
        (FastCausalReadout, 'observe', 'timestamps/readout'),
        (ReadoutStepGraphs, 'observe', 'timestamps/readout_step_graph'),
    ]:
        original = getattr(cls, method)

        def decorate(fn, region):
            @functools.wraps(fn)
            def wrapped(*args, **kwargs):
                with torch.profiler.record_function(region):
                    return fn(*args, **kwargs)

            return wrapped

        setattr(cls, method, decorate(original, label))

    frontend = Probe('frontend')
    original_update = StreamingAlignmentDecoder.update

    @functools.wraps(original_update)
    def update(self, *args, **kwargs):
        frontend.before()
        try:
            return original_update(self, *args, **kwargs)
        finally:
            frontend.after()

    StreamingAlignmentDecoder.update = update
