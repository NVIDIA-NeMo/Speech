# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Bootstrap runs while spawn reimports main, before an Omni worker target."""
import importlib.util
import inspect
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_direct_longform_reimport_bootstraps_before_worker_target(monkeypatch):
    package = ModuleType('easymagpie_vllm_omni')
    package.__path__ = [str(ROOT / 'easymagpie_vllm_omni')]
    compatibility = ModuleType(package.__name__ + '.compat_latest')
    defaults = ModuleType(package.__name__ + '.serving_defaults')
    calls = []

    def configure():
        calls.append('profile')

    def aliases():
        assert calls == ['profile']
        calls.append('aliases')

    def runtime_hooks():
        # This is where importing Omni first dereferences its legacy allocator
        # callback. The spawn child must have installed aliases already.
        assert calls == ['profile', 'aliases']
        calls.append('omni')

    defaults.configure_supported_runtime = configure
    compatibility.install_protocol_aliases = aliases
    compatibility.install_omni_runtime_hooks = runtime_hooks
    for module in (package, compatibility, defaults):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    child_main = _load(ROOT / 'scripts/synthesize_longform.py', '__mp_main__')
    assert calls == ['profile', 'aliases', 'omni']
    assert inspect.iscoroutinefunction(child_main.synthesize)


def test_current_allocator_alias_keeps_omni_lifetime_wrapper(monkeypatch):
    compatibility = _load(ROOT / 'easymagpie_vllm_omni/compat_latest.py', 'checked_compat_latest')
    versions = {'vllm': '0.35.0', 'vllm-omni': '0.34.0'}
    monkeypatch.setattr(compatibility.importlib.metadata, 'version', versions.__getitem__)
    events = []

    class Allocator:
        _create_and_map = staticmethod(lambda handle: handle)
        _release_cpu_backup = staticmethod(lambda handle: None)
        _unmap_and_release = staticmethod(lambda handle: events.append(('native', handle)))

    cumem = SimpleNamespace(cumem_available=True, CuMemAllocator=Allocator)
    vllm = ModuleType('vllm')
    allocator_module = ModuleType('vllm.device_allocator')
    allocator_module.cumem = cumem
    torch = ModuleType('torch')
    torch.cuda = SimpleNamespace(is_available=lambda: True)
    for name, module in [('torch', torch), ('vllm', vllm), ('vllm.device_allocator', allocator_module)]:
        monkeypatch.setitem(sys.modules, name, module)
    protocol = ModuleType('vllm.entrypoints.serve.engine.typing')
    monkeypatch.setitem(sys.modules, protocol.__name__, protocol)
    compatibility.install_protocol_aliases()
    original = cumem.unmap_and_release

    def tracked(handle):
        events.append(('omni', handle))
        return original(handle)

    cumem.unmap_and_release = tracked
    compatibility.install_protocol_aliases()
    Allocator._unmap_and_release('allocation')
    assert events == [('omni', 'allocation'), ('native', 'allocation')]
    assert cumem.unmap_and_release is tracked


def test_allocator_bridge_does_not_apply_to_other_release_pairs(monkeypatch):
    compatibility = _load(ROOT / 'easymagpie_vllm_omni/compat_latest.py', 'older_compat_latest')
    monkeypatch.setattr(compatibility.importlib.metadata, 'version', lambda name: '0.34.0')

    def unexpected():
        raise AssertionError('Other versions must retain their native allocator')

    monkeypatch.setattr(compatibility, '_install_allocator_aliases', unexpected)
    compatibility.install_protocol_aliases()
