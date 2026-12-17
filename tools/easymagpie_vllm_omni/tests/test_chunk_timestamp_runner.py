# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The selected runner must publish timestamps through its foreground finalizer."""
import importlib.util
import os
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytestmark = pytest.mark.unit
PACKAGE = Path(os.environ.get('EASYMAGPIE_TEST_PACKAGE', Path(__file__).resolve().parents[1] / 'easymagpie_vllm_omni'))


@pytest.fixture
def runner(monkeypatch):
    calls = []

    class Base:
        def _uses_native_output_materializer(self):
            return True

        def _finalize_native_data_plane_output(self, output):
            calls.append(('publish', threading.get_ident(), output))
            return output

        def get_model(self):
            return self.model

    for name in (
        'vllm',
        'vllm.v1',
        'vllm.v1.outputs',
        'vllm_omni',
        'vllm_omni.worker_v2',
        'vllm_omni.worker_v2.omni_ar_model_runner',
    ):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules['vllm.v1.outputs'].AsyncModelRunnerOutput = object
    sys.modules['vllm_omni.worker_v2.omni_ar_model_runner'].OmniARModelRunner = Base
    spec = importlib.util.spec_from_file_location('chunk_timestamp_runner', PACKAGE / 'chunk_timestamp_runner.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ChunkTimestampARModelRunner(), calls


def test_stays_foreground_even_when_base_would_use_background_materialization(runner):
    instance, _ = runner
    assert instance._uses_native_output_materializer() is False


def test_timestamps_finish_on_caller_before_publication(runner):
    instance, calls = runner
    original, materialized = object(), object()
    owner = threading.get_ident()

    def materialize(output):
        assert output is original
        calls.append(('head', threading.get_ident(), output))
        return materialized

    instance.model = SimpleNamespace(
        _timestamp_observer=SimpleNamespace(chunk_head=SimpleNamespace(materialize=materialize))
    )
    assert instance._finalize_native_data_plane_output(original) is materialized
    assert calls == [('head', owner, original), ('publish', owner, materialized)]


def test_no_head_keeps_native_output_unchanged(runner):
    instance, calls = runner
    instance.model = SimpleNamespace()
    output = object()
    assert instance._finalize_native_data_plane_output(output) is output
    assert calls == [('publish', threading.get_ident(), output)]


def test_head_failure_does_not_publish_partial_output(runner):
    instance, calls = runner

    def fail(_):
        raise ValueError('invalid clock')

    instance.model = SimpleNamespace(_timestamp_observer=SimpleNamespace(chunk_head=SimpleNamespace(materialize=fail)))
    with pytest.raises(ValueError, match='invalid clock'):
        instance._finalize_native_data_plane_output(object())
    assert not calls
