# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact CPU-native acceleration of the original-score streaming lattice."""
import hashlib
import importlib.util
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import numpy as np

_module = None


def load_native_lattice():
    global _module
    if _module is not None:
        return _module
    import fcntl

    source = Path(__file__).with_name('lattice_native.c')
    cache = Path(os.environ['EASYMAGPIE_NATIVE_CACHE'])
    cache.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(source.read_bytes() + str(sysconfig.get_config_var('SOABI')).encode()).hexdigest()[:16]
    name = '_lattice_native_' + digest
    target = cache / (name + sysconfig.get_config_var('EXT_SUFFIX'))
    with (cache / (name + '.lock')).open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            temporary = target.with_suffix(target.suffix + '.building')
            command = [
                os.environ.get('CC', 'cc'),
                '-shared',
                '-fPIC',
                '-O3',
                '-std=c11',
                '-ffp-contract=off',
                '-fno-fast-math',
                '-I' + sysconfig.get_paths()['include'],
                '-DMODULE_NAME=' + name,
                str(source),
                '-o',
                str(temporary),
            ]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError('Native lattice build failed:\n' + result.stderr)
            temporary.replace(target)
    spec = importlib.util.spec_from_file_location(name, target)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    _module = result
    return result


class NativeLatticeOps:
    def __init__(self):
        self.module = load_native_lattice()
        self.addresses = []

    def advance(self, previous, emission, transition, penalty):
        output = np.empty_like(emission)
        back = np.empty(emission.shape, dtype=np.int32)
        self.module.advance(previous, emission, transition, penalty, output, back)
        self.addresses.append(back.ctypes.data)
        return output, back

    def snapshot(self, dp, count, frames):
        path = np.empty(frames, dtype=np.int32)
        first = np.empty(count, dtype=np.int32)
        stop = np.empty(count, dtype=np.int32)
        if frames:
            self.module.snapshot(dp, np.asarray(self.addresses, dtype=np.uintp), path, first, stop)
        else:
            first.fill(-1)
            stop.fill(-1)
        return path, first, stop
