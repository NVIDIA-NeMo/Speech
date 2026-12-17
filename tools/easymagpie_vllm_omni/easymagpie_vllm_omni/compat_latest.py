# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Narrow compatibility bridge for the current vLLM/Omni release pair."""
from __future__ import annotations

import importlib
import importlib.metadata
import sys
from functools import wraps

_INSTALLING_OMNI_HOOKS = False


def install_protocol_aliases():
    """Bridge protocol and allocator hook migrations for the exact release pair.

    Alias the actual new protocol module and preserve Omni's allocation-lifetime
    tracking through the native class hooks. No installed runtime files change.
    Older supported deployments retain their own imports.

    Direct multiprocessing entrypoints must also call this at module import,
    before spawned workers unpickle an Omni target, rather than only in main().
    """
    try:
        versions = (importlib.metadata.version('vllm'), importlib.metadata.version('vllm-omni'))
    except importlib.metadata.PackageNotFoundError:
        return
    old = 'vllm.entrypoints.serve.engine.typing'
    if versions == ('0.35.0', '0.34.0') and old not in sys.modules:
        sys.modules[old] = importlib.import_module('vllm.entrypoints.serve.engine.types')
    if versions == ('0.35.0', '0.34.0'):
        _install_allocator_aliases()


def _install_allocator_aliases():
    """Retain Omni's swept-allocation tracking across vLLM's hook migration.

    vLLM 0.35 moved these functions onto CuMemAllocator. Omni still wraps the
    module function and uses it during shutdown. Both class and module callers
    must resolve the same wrapped function, or trimmed handles escape tracking.
    """
    import torch

    if not torch.cuda.is_available():
        return
    from vllm.device_allocator import cumem

    if not cumem.cumem_available or hasattr(cumem, 'unmap_and_release'):
        return
    allocator = cumem.CuMemAllocator
    cumem.create_and_map = allocator._create_and_map
    cumem.release_cpu_backup = allocator._release_cpu_backup
    cumem.unmap_and_release = allocator._unmap_and_release

    def unmap_and_release(handle):
        return cumem.unmap_and_release(handle)

    allocator._unmap_and_release = staticmethod(unmap_and_release)


def install_omni_runtime_hooks():
    """Map Omni's engine logging keyword to its renamed native counterpart."""
    global _INSTALLING_OMNI_HOOKS
    versions = (importlib.metadata.version('vllm'), importlib.metadata.version('vllm-omni'))
    if versions != ('0.35.0', '0.34.0') or _INSTALLING_OMNI_HOOKS:
        return
    _INSTALLING_OMNI_HOOKS = True
    try:
        import vllm_omni  # Complete its type registration before importing the engine.
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm.v1.engine.core import EngineCore, EngineCoreProc
        from vllm.v1.engine.core_client import AsyncMPClient
        from vllm.v1.engine.output_processor import OutputProcessor, RequestState

        # Omni schedulers still read the old field name during streaming
        # resume and output processing. Keep both names on the same value.
        for cls in (EngineCore, Scheduler, OutputProcessor):
            if not hasattr(cls, 'log_stats'):
                cls.log_stats = property(
                    lambda self: self.collect_stats,
                    lambda self, value: setattr(self, 'collect_stats', value),
                )

        for cls in (EngineCoreProc, AsyncMPClient, OutputProcessor):
            _rename_statistics_keyword(cls)
        descriptor = RequestState.__dict__['from_new_request']
        if not getattr(descriptor.__func__, '_easymagpie_collect_stats', False):
            original_factory = descriptor.__func__

            @wraps(original_factory)
            def from_new_request(cls, *args, **kwargs):
                if 'log_stats' in kwargs:
                    if 'collect_stats' in kwargs:
                        raise TypeError('Specify only one of log_stats and collect_stats')
                    kwargs['collect_stats'] = kwargs.pop('log_stats')
                return original_factory(cls, *args, **kwargs)

            from_new_request._easymagpie_collect_stats = True
            RequestState.from_new_request = classmethod(from_new_request)
        original_output = RequestState._new_request_output
        if not getattr(original_output, '_easymagpie_cache_counters', False):

            @wraps(original_output)
            def new_request_output(self, *args, **kwargs):
                # Omni 0.34 passed the request's totals implicitly. Preserve
                # those real counters for legacy callers; native callers keep
                # their explicitly supplied per-output accounting unchanged.
                kwargs.setdefault('num_cached_tokens', self.num_cached_tokens)
                kwargs.setdefault('num_cache_creation_tokens', self.num_cache_creation_tokens)
                return original_output(self, *args, **kwargs)

            new_request_output._easymagpie_cache_counters = True
            RequestState._new_request_output = new_request_output
        from easymagpie_vllm_omni.codec_output_lifetime import install_codec_output_lifetime

        install_codec_output_lifetime()
        from easymagpie_vllm_omni.ws_compression import install_ws_compression

        install_ws_compression()
    finally:
        _INSTALLING_OMNI_HOOKS = False


def _rename_statistics_keyword(cls):
    original = cls.__init__
    if getattr(original, '_easymagpie_collect_stats', False):
        return

    @wraps(original)
    def initialize(self, *args, **kwargs):
        if 'log_stats' in kwargs:
            if 'collect_stats' in kwargs:
                raise TypeError('Specify only one of log_stats and collect_stats')
            kwargs['collect_stats'] = kwargs.pop('log_stats')
        return original(self, *args, **kwargs)

    initialize._easymagpie_collect_stats = True
    cls.__init__ = initialize
