# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for nemo/collections/common/data/lhotse/broadcasting.py.

Fake-mesh tests run on CPU without a real distributed group — they
exercise the noop short-circuits and the rank-coordinate logic. The
gloo-based multiprocess tests verify the broadcast contract end-to-end
on a 2-rank CPU group.
"""
from __future__ import annotations

import gc
import os
import random
import socket
import sys
import time
import traceback
from multiprocessing.connection import wait
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nemo.collections.common.data.lhotse import broadcasting
from nemo.collections.common.data.lhotse.broadcasting import BroadcastingDataLoader, broadcast_batch, is_dp_source_rank

# ---------------------------------------------------------------------------
# Fake-mesh CPU-only tests (no distributed required).
# ---------------------------------------------------------------------------


class _FakeAxis:
    def __init__(self, size: int, local_rank: int, group=None, ranks=None):
        self._size = size
        self._local_rank = local_rank
        self._group = group
        self.mesh = torch.tensor(range(size) if ranks is None else ranks)

    def size(self) -> int:
        return self._size

    def get_local_rank(self) -> int:
        return self._local_rank

    def get_group(self):
        return self._group


class _FakeMesh:
    """Minimal DeviceMesh stand-in covering ``mesh_dim_names`` + ``__getitem__``."""

    def __init__(self, sizes: dict[str, int], coords: dict[str, int], groups=None, ranks=None):
        assert sizes.keys() == coords.keys()
        self.mesh_dim_names = tuple(sizes.keys())
        self._sizes = sizes
        self._coords = coords
        self._groups = groups or {}
        self._ranks = ranks or {}

    def __getitem__(self, name):
        if isinstance(name, tuple):
            raise NotImplementedError("multi-axis slicing not needed for fake-mesh tests")
        return _FakeAxis(
            self._sizes[name],
            self._coords[name],
            group=self._groups.get(name),
            ranks=self._ranks.get(name),
        )


def test_is_dp_source_rank_none_mesh():
    assert is_dp_source_rank(None) is True


def test_is_dp_source_rank_all_axes_size_one():
    mesh = _FakeMesh({"cp": 1, "tp": 1}, {"cp": 0, "tp": 0})
    assert is_dp_source_rank(mesh) is True


def test_is_dp_source_rank_no_relevant_axes():
    mesh = _FakeMesh({"dp": 2}, {"dp": 1})
    assert is_dp_source_rank(mesh) is True


@pytest.mark.parametrize(
    "coords, expected",
    [
        ({"cp": 0, "tp": 0}, True),
        ({"cp": 1, "tp": 0}, False),
        ({"cp": 0, "tp": 1}, False),
        ({"cp": 1, "tp": 1}, False),
    ],
)
def test_is_dp_source_rank_cp_tp_grid(coords, expected):
    mesh = _FakeMesh({"cp": 2, "tp": 2}, coords)
    assert is_dp_source_rank(mesh) is expected


def test_is_dp_source_rank_only_cp_axis():
    mesh = _FakeMesh({"cp": 4}, {"cp": 3})
    assert is_dp_source_rank(mesh) is False


def test_broadcast_batch_noop_returns_input():
    payload = {"x": torch.arange(4)}
    out = broadcast_batch(payload, None)
    assert out is payload


def test_broadcast_batch_noop_when_axes_size_one():
    mesh = _FakeMesh({"cp": 1, "tp": 1}, {"cp": 0, "tp": 0})
    payload = "anything"
    assert broadcast_batch(payload, mesh) is payload


def test_group_resolution_does_not_cache_by_object_id(monkeypatch):
    group_a = object()
    group_b = object()
    mesh_a = _FakeMesh(
        {"cp": 2},
        {"cp": 0},
        groups={"cp": group_a},
        ranks={"cp": [2, 3]},
    )
    mesh_b = _FakeMesh(
        {"cp": 2},
        {"cp": 0},
        groups={"cp": group_b},
        ranks={"cp": [6, 7]},
    )
    monkeypatch.setattr(broadcasting, "id", lambda _: 1, raising=False)

    assert broadcasting._resolve_group_and_source(mesh_a, ("cp",)) == (group_a, 2)
    assert broadcasting._resolve_group_and_source(mesh_b, ("cp",)) == (group_b, 6)


def test_broadcasting_dataloader_noop_iterates_source():
    real = [{"i": i} for i in range(4)]
    loader = BroadcastingDataLoader(source=real, device_mesh=None)
    assert list(loader) == real


def test_broadcasting_dataloader_noop_with_no_source_is_empty():
    loader = BroadcastingDataLoader(source=None, device_mesh=None)
    assert list(loader) == []


def test_broadcasting_dataloader_noop_state_dict_passthrough():
    class _Stateful:
        def state_dict(self):
            return {"cursor": 5}

        def load_state_dict(self, sd):
            self._restored = sd

        def __iter__(self):
            return iter([])

    src = _Stateful()
    loader = BroadcastingDataLoader(source=src, device_mesh=None)
    assert loader.state_dict() == {"cursor": 5}
    loader.load_state_dict({"cursor": 10})
    assert src._restored == {"cursor": 10}


def test_broadcasting_dataloader_state_dict_empty_when_source_lacks_method():
    loader = BroadcastingDataLoader(source=[1, 2, 3], device_mesh=None)
    assert loader.state_dict() == {}
    loader.load_state_dict({"anything": 1})  # must not raise


def test_broadcasting_dataloader_passes_through_len_when_available():
    loader = BroadcastingDataLoader(source=[1, 2, 3, 4, 5], device_mesh=None)
    assert len(loader) == 5


def test_broadcasting_dataloader_len_raises_when_source_has_no_len():
    class _NoLen:
        def __iter__(self):
            return iter([])

    loader = BroadcastingDataLoader(source=_NoLen(), device_mesh=None)
    with pytest.raises(TypeError):
        len(loader)


# ---------------------------------------------------------------------------
# Distributed (gloo) end-to-end tests for the broadcast contract.
# ---------------------------------------------------------------------------


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _init_gloo(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)


def _build_cp_mesh(world_size: int):
    return torch.distributed.device_mesh.init_device_mesh(
        device_type="cpu",
        mesh_shape=(world_size,),
        mesh_dim_names=("cp",),
    )


def _broadcast_batch_worker(rank: int, world_size: int, port: int, queue: mp.Queue) -> None:
    try:
        _init_gloo(rank, world_size, port)
        mesh = _build_cp_mesh(world_size)
        if is_dp_source_rank(mesh):
            payload: Any = {"tensor": torch.arange(8), "name": "hello"}
        else:
            payload = None
        result = broadcast_batch(payload, mesh)
        if isinstance(result, dict):
            queue.put(("ok", result["tensor"].tolist(), result["name"]))
        else:
            queue.put(("ok", None, None))
    except Exception as e:
        queue.put(("err", repr(e), None))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _broadcasting_loader_worker(rank: int, world_size: int, port: int, queue: mp.Queue) -> None:
    try:
        _init_gloo(rank, world_size, port)
        mesh = _build_cp_mesh(world_size)
        source = [{"i": i} for i in range(3)] if is_dp_source_rank(mesh) else None
        loader = BroadcastingDataLoader(source=source, device_mesh=mesh)
        received = [batch["i"] for batch in loader]
        queue.put(("ok", received))
    except Exception as e:
        queue.put(("err", repr(e)))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class _RaisesAfterOneBatch:
    def __iter__(self):
        yield {"i": 0}
        raise ValueError("source iterator exploded")


class _RaisesOnIteratorCreation:
    def __iter__(self):
        raise ValueError("iterator creation failed")


class _UnpicklableBatch:
    def __reduce__(self):
        raise TypeError("batch is intentionally unpicklable")


def _source_iterator_error_worker(
    rank: int, world_size: int, port: int, queue: mp.Queue, source_type=_RaisesAfterOneBatch
) -> None:
    try:
        _init_gloo(rank, world_size, port)
        mesh = _build_cp_mesh(world_size)
        source = source_type() if is_dp_source_rank(mesh) else None
        loader = BroadcastingDataLoader(source=source, device_mesh=mesh)
        received = []
        try:
            received.extend(batch["i"] for batch in loader)
        except Exception as error:
            queue.put(("err", rank, received, type(error).__name__, str(error)))
        else:
            queue.put(("unexpected-success", rank, received, None, None))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _serialization_error_worker(rank: int, world_size: int, port: int, queue: mp.Queue) -> None:
    try:
        _init_gloo(rank, world_size, port)
        mesh = _build_cp_mesh(world_size)
        source = [_UnpicklableBatch()] if is_dp_source_rank(mesh) else None
        loader = BroadcastingDataLoader(source=source, device_mesh=mesh)
        try:
            list(loader)
        except Exception as error:
            queue.put(("err", rank, type(error).__name__, str(error)))
        else:
            queue.put(("unexpected-success", rank, None, None))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _early_break_worker(rank: int, world_size: int, port: int, queue: mp.Queue) -> None:
    try:
        _init_gloo(rank, world_size, port)
        mesh = _build_cp_mesh(world_size)
        source = [{"i": i} for i in range(3)] if is_dp_source_rank(mesh) else None
        loader = BroadcastingDataLoader(source=source, device_mesh=mesh)
        received = []
        for batch in loader:
            received.append(batch["i"])
            break
        queue.put(("ok", rank, received))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class _BroadcastWorkerState:
    def __init__(self):
        if dist.is_initialized() or torch.cuda.is_initialized():
            raise AssertionError("Broadcast workers must start without distributed or CUDA state")
        self.python_rng = random.getstate()
        self.numpy_rng = np.random.get_state()
        self.torch_rng = torch.get_rng_state()
        self.device = torch.get_default_device()
        self.dtype = torch.get_default_dtype()
        self.threads = torch.get_num_threads()
        self.interop_threads = torch.get_num_interop_threads()
        self.grad_enabled = torch.is_grad_enabled()
        self.inference_mode = torch.is_inference_mode_enabled()
        self.deterministic = torch.are_deterministic_algorithms_enabled()
        self.warn_only = torch.is_deterministic_algorithms_warn_only_enabled()

    def restore(self, environment, directory):
        if dist.is_initialized() or torch.cuda.is_initialized():
            raise AssertionError("Broadcast case leaked distributed or CUDA state")
        if torch.get_num_interop_threads() != self.interop_threads:
            raise AssertionError("Broadcast case changed interop threads")
        if torch.is_inference_mode_enabled() != self.inference_mode:
            raise AssertionError("Broadcast case leaked inference mode")
        os.environ.clear()
        os.environ.update(environment)
        os.chdir(directory)
        random.setstate(self.python_rng)
        np.random.set_state(self.numpy_rng)
        torch.set_rng_state(self.torch_rng)
        if torch.get_default_device() != self.device:
            torch.set_default_device(self.device)
        torch.set_default_dtype(self.dtype)
        if torch.get_num_threads() != self.threads:
            torch.set_num_threads(self.threads)
        torch.set_grad_enabled(self.grad_enabled)
        torch.use_deterministic_algorithms(self.deterministic, warn_only=self.warn_only)


class _BroadcastResult:
    def __init__(self):
        self.values = []

    def put(self, value):
        if self.values:
            raise AssertionError("Duplicate broadcast worker output")
        self.values.append(value)

    def take(self):
        if len(self.values) != 1:
            raise AssertionError("Missing broadcast worker output")
        value = self.values.pop()
        if not isinstance(value, tuple) or not value or not isinstance(value[0], str):
            raise AssertionError(f"Malformed broadcast worker output: {value!r}")
        return value


def _broadcast_worker_loop(rank, world_size, connection):
    sequence = 0
    last_sequence = 0
    try:
        state = _BroadcastWorkerState()
        connection.send(("ready", sequence, rank, None))
        while True:
            request = connection.recv()
            if request is None:
                return
            sequence, target, port, environment, directory = request
            if sequence != last_sequence + 1:
                raise AssertionError("Duplicate or out-of-order broadcast request")
            last_sequence = sequence
            result = _BroadcastResult()
            state.restore(environment, directory)
            target(rank, world_size, port, result)
            gc.collect()
            state.restore(environment, directory)
            connection.send(("result", sequence, rank, result.take()))
    except Exception:
        connection.send(("error", sequence, rank, traceback.format_exc()))
    finally:
        connection.close()


class _BroadcastWorkers:
    """Reuse CPU interpreters, never process groups or results."""

    def __init__(self, context=None, clock=time.monotonic, wait_for=wait):
        self.context = context
        self.clock = clock
        self.wait_for = wait_for
        self.processes = []
        self.connections = []
        self.sequence = 0
        self.ports = set()
        self.closed = False

    def _check_alive(self):
        for rank, process in enumerate(self.processes):
            if not process.is_alive():
                raise AssertionError(f"Broadcast worker {rank} exited: {process.exitcode}")

    def _receive(self, phase, sequence, deadline):
        pending = dict(zip(self.connections, range(len(self.connections))))
        results = {}
        while pending:
            self._check_alive()
            remaining = deadline - self.clock()
            if remaining <= 0:
                raise AssertionError(f"Broadcast workers timed out during {phase}: ranks {list(pending.values())}")
            for connection in self.wait_for(list(pending), timeout=min(remaining, 0.05)):
                rank = pending.pop(connection)
                message = connection.recv()
                if not isinstance(message, tuple) or len(message) != 4:
                    raise AssertionError(f"Malformed broadcast worker envelope: {message!r}")
                kind, case, sender, payload = message
                if type(case) is not int or type(sender) is not int or case != sequence or sender != rank:
                    raise AssertionError(f"Stale or misrouted broadcast worker output: {message!r}")
                if kind == "error":
                    raise AssertionError(f"Broadcast worker {rank} failed:\n{payload}")
                if kind != phase or (phase == "ready" and payload is not None):
                    raise AssertionError(f"Unexpected broadcast worker envelope: {message!r}")
                if phase == "result" and (
                    not isinstance(payload, tuple) or not payload or not isinstance(payload[0], str)
                ):
                    raise AssertionError(f"Malformed broadcast worker output: {payload!r}")
                results[rank] = payload
        self._check_alive()
        if any(connection.poll() for connection in self.connections):
            raise AssertionError("Duplicate broadcast worker output")
        return [results[rank] for rank in range(len(self.connections))]

    def _start(self, world_size, deadline):
        context = self.context if self.context is not None else mp.get_context("spawn")
        for rank in range(world_size):
            parent, child = context.Pipe()
            process = context.Process(target=_broadcast_worker_loop, args=(rank, world_size, child))
            self.connections.append(parent)
            self.processes.append(process)
            try:
                process.start()
            finally:
                child.close()
        self._receive("ready", 0, deadline)

    def run(self, target, world_size: int, timeout: int = 120) -> list:
        if self.closed:
            raise AssertionError("Broadcast workers are closed after a previous failure or teardown")
        if world_size != 2:
            raise AssertionError("Broadcast tests require exactly two CPU ranks")
        deadline = self.clock() + world_size * timeout
        try:
            if not self.processes:
                self._start(world_size, deadline)
            self._check_alive()
            if any(connection.poll() for connection in self.connections):
                raise AssertionError("Unexpected output before broadcast case")
            port = _get_free_port()
            while port in self.ports:
                if self.clock() >= deadline:
                    raise AssertionError("Timed out finding a fresh broadcast port")
                port = _get_free_port()
            self.ports.add(port)
            self.sequence += 1
            request = (self.sequence, target, port, dict(os.environ), os.getcwd())
            for connection in self.connections:
                connection.send(request)
            return self._receive("result", self.sequence, deadline)
        except BaseException:
            self.close(abort=True)
            raise

    def close(self, *, abort=False):
        if self.closed:
            return
        self.closed = True
        forced = False
        shutdown_errors = []
        try:
            if not abort:
                for process, connection in zip(self.processes, self.connections):
                    if process.pid is not None and process.is_alive():
                        try:
                            connection.send(None)
                        except (EOFError, OSError) as error:
                            shutdown_errors.append(error)
            for action in ("terminate", "kill") if abort else (None, "terminate", "kill"):
                alive = [p for p in self.processes if p.pid is not None and p.is_alive()]
                if action is not None:
                    forced = forced or bool(alive)
                    for process in alive:
                        try:
                            getattr(process, action)()
                        except ProcessLookupError as error:
                            shutdown_errors.append(error)
                deadline = self.clock() + 5
                for process in self.processes:
                    if process.pid is not None:
                        process.join(timeout=max(0, deadline - self.clock()))
            if any(p.pid is not None and p.is_alive() for p in self.processes):
                raise AssertionError("Broadcast workers survived cleanup")
            if not abort and (forced or shutdown_errors or any(p.exitcode != 0 for p in self.processes)):
                raise AssertionError("Broadcast workers did not shut down cleanly")
        finally:
            for connection in self.connections:
                connection.close()
            for process in self.processes:
                if process.pid is None or not process.is_alive():
                    process.close()


@pytest.fixture(scope="module")
def _spawn_workers():
    workers = _BroadcastWorkers()
    try:
        yield workers.run
    finally:
        workers.close()


def test_broadcast_batch_dispatches_payload_across_ranks(_spawn_workers):
    results = _spawn_workers(_broadcast_batch_worker, world_size=2)
    assert len(results) == 2, results
    for status, tensor_list, name in results:
        assert status == "ok", results
        assert tensor_list == list(range(8))
        assert name == "hello"


def test_broadcasting_dataloader_iterates_in_lockstep_across_ranks(_spawn_workers):
    results = _spawn_workers(_broadcasting_loader_worker, world_size=2)
    assert len(results) == 2, results
    for status, received in results:
        assert status == "ok", results
        assert received == [0, 1, 2]


def test_broadcasting_dataloader_propagates_source_iterator_error(_spawn_workers):
    results = _spawn_workers(_source_iterator_error_worker, world_size=2, timeout=15)
    assert len(results) == 2, results
    results_by_rank = {result[1]: result for result in results}
    assert results_by_rank[0][:4] == ("err", 0, [0], "ValueError")
    assert "source iterator exploded" in results_by_rank[0][4]
    assert results_by_rank[1][:4] == ("err", 1, [0], "RuntimeError")
    assert "source iterator failed" in results_by_rank[1][4]
    assert "source iterator exploded" in results_by_rank[1][4]


def test_broadcasting_dataloader_propagates_batch_serialization_error(_spawn_workers):
    results = _spawn_workers(_serialization_error_worker, world_size=2, timeout=15)
    assert len(results) == 2, results
    results_by_rank = {result[1]: result for result in results}
    assert results_by_rank[0][:3] == ("err", 0, "TypeError")
    assert "batch is intentionally unpicklable" in results_by_rank[0][3]
    assert results_by_rank[1][:3] == ("err", 1, "RuntimeError")
    assert "batch serialization failed" in results_by_rank[1][3]
    assert "batch is intentionally unpicklable" in results_by_rank[1][3]


def test_broadcasting_dataloader_allows_synchronized_early_break(_spawn_workers):
    results = _spawn_workers(_early_break_worker, world_size=2, timeout=15)
    assert len(results) == 2, results
    for status, _, received in results:
        assert status == "ok", results
        assert received == [0]


def test_broadcasting_dataloader_reports_iterator_creation_failure(monkeypatch):
    class FailingSource:
        def __iter__(self):
            raise ValueError('iterator creation failed')

    mesh = _FakeMesh({'cp': 2}, {'cp': 0}, groups={'cp': object()}, ranks={'cp': [0, 1]})
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    packets = []
    monkeypatch.setattr(broadcasting, '_broadcast_packet', lambda packet, group, src: packets.append(packet))
    with pytest.raises(ValueError, match='iterator creation failed'):
        list(BroadcastingDataLoader(FailingSource(), mesh))
    assert len(packets) == 1
    assert packets[0][0] == 'error'
    assert 'iterator creation failed' in packets[0][1]


def _source_iterator_creation_error_worker(rank, world_size, port, queue):
    _source_iterator_error_worker(rank, world_size, port, queue, source_type=_RaisesOnIteratorCreation)


def test_broadcasting_dataloader_propagates_iterator_creation_error(_spawn_workers):
    results = _spawn_workers(_source_iterator_creation_error_worker, world_size=2, timeout=15)
    assert len(results) == 2, results
    results_by_rank = {result[1]: result for result in results}
    assert results_by_rank[0][:4] == ("err", 0, [], "ValueError")
    assert "iterator creation failed" in results_by_rank[0][4]
    assert results_by_rank[1][:4] == ("err", 1, [], "RuntimeError")
    assert "source iterator creation failed" in results_by_rank[1][4]


class _FakeBroadcastConnection:
    def __init__(self, rank, context):
        self.rank = rank
        self.context = context
        self.inbox = [("ready", 0, rank, None)]
        self.closed = False

    def send(self, request):
        if request is None:
            if self.context.stop_error:
                raise BrokenPipeError("worker disconnected during shutdown")
            if not self.context.ignore_stop:
                self.process.alive = False
                self.process.exitcode = 0
            return
        sequence, target, port, _, _ = request
        self.context.requests.append((self.rank, sequence, target, port))
        message = ("result", sequence, self.rank, ("ok", target.__name__, port))
        self.inbox.extend(self.context.respond(message))

    def poll(self):
        return bool(self.inbox)

    def recv(self):
        return self.inbox.pop(0)

    def close(self):
        self.closed = True


class _FakeBroadcastProcess:
    def __init__(self, connection):
        self.connection = connection
        connection.process = self
        self.pid = None
        self.alive = False
        self.exitcode = None
        self.closed = False

    def start(self):
        self.pid = 100 + self.connection.rank
        self.alive = True

    def is_alive(self):
        return self.alive

    def join(self, timeout):
        assert timeout >= 0

    def terminate(self):
        self.alive = False
        self.exitcode = -15

    def kill(self):
        self.alive = False
        self.exitcode = -9

    def close(self):
        self.closed = True


class _FakeBroadcastContext:
    def __init__(self):
        self.requests = []
        self.connections = []
        self.respond = lambda message: [message]
        self.ignore_stop = False
        self.stop_error = False
        self.now = 0.0

    def Pipe(self):
        connection = _FakeBroadcastConnection(len(self.connections), self)
        self.connections.append(connection)
        return connection, SimpleNamespace(parent=connection, close=lambda: None)

    def Process(self, target, args):
        assert target is _broadcast_worker_loop
        return _FakeBroadcastProcess(args[2].parent)

    def wait(self, connections, timeout):
        ready = [connection for connection in connections if connection.poll()]
        if not ready:
            self.now += timeout
        return ready

    def workers(self):
        return _BroadcastWorkers(context=self, clock=lambda: self.now, wait_for=self.wait)


def test_broadcast_workers_dispatch_only_requested_cases_in_order_with_fresh_ports(monkeypatch):
    context = _FakeBroadcastContext()
    workers = context.workers()
    ports = iter([41001, 41001, 41002])
    monkeypatch.setattr(sys.modules[__name__], "_get_free_port", lambda: next(ports))
    try:
        assert context.connections == []
        assert workers.run(_source_iterator_error_worker, 2) == [
            ("ok", "_source_iterator_error_worker", 41001),
            ("ok", "_source_iterator_error_worker", 41001),
        ]
        assert workers.run(_broadcast_batch_worker, 2) == [
            ("ok", "_broadcast_batch_worker", 41002),
            ("ok", "_broadcast_batch_worker", 41002),
        ]
        assert context.requests == [
            (0, 1, _source_iterator_error_worker, 41001),
            (1, 1, _source_iterator_error_worker, 41001),
            (0, 2, _broadcast_batch_worker, 41002),
            (1, 2, _broadcast_batch_worker, 41002),
        ]
        assert len(workers.processes) == 2
    finally:
        workers.close()
    assert all(p.closed and p.exitcode == 0 for p in workers.processes)
    assert all(c.closed for c in context.connections)


def test_broadcast_workers_fail_closed_when_a_rank_dies():
    context = _FakeBroadcastContext()
    workers = context.workers()
    workers.run(_broadcast_batch_worker, 2)
    workers.processes[0].alive = False
    workers.processes[0].exitcode = 17
    with pytest.raises(AssertionError, match="worker 0 exited: 17"):
        workers.run(_early_break_worker, 2)
    assert len(context.requests) == 2
    assert all(not p.is_alive() and p.closed for p in workers.processes)
    assert all(c.closed for c in context.connections)
    with pytest.raises(AssertionError, match="workers are closed"):
        workers.run(_broadcast_batch_worker, 2)
    workers.close()


@pytest.mark.parametrize("fault", ["missing", "malformed", "stale", "misrouted", "duplicate", "error"])
def test_broadcast_workers_reject_invalid_output_and_clean_up(fault):
    context = _FakeBroadcastContext()

    def respond(message):
        phase, sequence, rank, payload = message
        return {
            "missing": [],
            "malformed": [None],
            "stale": [(phase, sequence - 1, rank, payload)],
            "misrouted": [(phase, sequence, rank + 1, payload)],
            "duplicate": [message, message],
            "error": [("error", sequence, rank, "case failed")],
        }[fault]

    context.respond = respond
    workers = context.workers()
    with pytest.raises(AssertionError):
        workers.run(_broadcast_batch_worker, 2, timeout=0.1)
    assert all(not p.is_alive() and p.closed for p in workers.processes)
    assert all(c.closed for c in context.connections)
    if fault == "missing":
        assert context.now == pytest.approx(0.2)


@pytest.mark.parametrize("stop_error", [False, True])
def test_broadcast_workers_report_forced_cleanup(stop_error):
    context = _FakeBroadcastContext()
    workers = context.workers()
    workers.run(_broadcast_batch_worker, 2)
    context.ignore_stop = True
    context.stop_error = stop_error
    with pytest.raises(AssertionError, match="did not shut down cleanly"):
        workers.close()
    assert all(not p.is_alive() and p.closed for p in workers.processes)
    assert all(c.closed for c in context.connections)


def test_broadcast_result_rejects_missing_duplicate_and_malformed_values():
    result = _BroadcastResult()
    with pytest.raises(AssertionError, match="Missing"):
        result.take()
    result.put(("ok",))
    with pytest.raises(AssertionError, match="Duplicate"):
        result.put(("ok",))
    assert result.take() == ("ok",)
    result.put(None)
    with pytest.raises(AssertionError, match="Malformed"):
        result.take()


@pytest.fixture
def _broadcast_state_dependencies(monkeypatch):
    values = dict(
        python_rng="python-seed",
        numpy_rng="numpy-seed",
        torch_rng="torch-seed",
        device="cpu",
        dtype="float32",
        threads=3,
        interop_threads=4,
        grad_enabled=True,
        inference_mode=False,
        deterministic=False,
        warn_only=True,
        distributed=False,
        cuda=False,
    )

    def getter(key):
        return lambda: values[key]

    def setter(key):
        return lambda value: values.__setitem__(key, value)

    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_initialized=getter("cuda")))
    for field, get_name, set_name in [
        ("torch_rng", "get_rng_state", "set_rng_state"),
        ("device", "get_default_device", "set_default_device"),
        ("dtype", "get_default_dtype", "set_default_dtype"),
        ("threads", "get_num_threads", "set_num_threads"),
        ("interop_threads", "get_num_interop_threads", None),
        ("grad_enabled", "is_grad_enabled", "set_grad_enabled"),
        ("inference_mode", "is_inference_mode_enabled", None),
        ("deterministic", "are_deterministic_algorithms_enabled", None),
        ("warn_only", "is_deterministic_algorithms_warn_only_enabled", None),
    ]:
        setattr(fake_torch, get_name, getter(field))
        if set_name is not None:
            setattr(fake_torch, set_name, setter(field))

    def deterministic(enabled, *, warn_only):
        values.update(deterministic=enabled, warn_only=warn_only)

    fake_torch.use_deterministic_algorithms = deterministic
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "torch", fake_torch)
    monkeypatch.setattr(module, "dist", SimpleNamespace(is_initialized=getter("distributed")))
    monkeypatch.setattr(
        module, "random", SimpleNamespace(getstate=getter("python_rng"), setstate=setter("python_rng"))
    )
    monkeypatch.setattr(
        module,
        "np",
        SimpleNamespace(random=SimpleNamespace(get_state=getter("numpy_rng"), set_state=setter("numpy_rng"))),
    )
    return values


def test_broadcast_worker_state_restores_environment_rng_and_torch_defaults(_broadcast_state_dependencies, tmp_path):
    values = _broadcast_state_dependencies
    expected = dict(values)
    state = _BroadcastWorkerState()
    environment, directory = dict(os.environ), os.getcwd()
    try:
        values.update(
            python_rng="used-python",
            numpy_rng="used-numpy",
            torch_rng="used-torch",
            device="meta",
            dtype="float64",
            threads=1,
            grad_enabled=False,
            deterministic=True,
            warn_only=False,
        )
        os.environ["BROADCAST_WORKER_STATE_TEST"] = "changed"
        os.chdir(tmp_path)
        state.restore(environment, directory)
        assert dict(os.environ) == environment
        assert os.getcwd() == directory
        assert values == expected
    finally:
        os.environ.clear()
        os.environ.update(environment)
        os.chdir(directory)


def test_broadcast_worker_loop_resets_between_requested_cases(monkeypatch):
    events, messages = [], []
    environment, directory = dict(os.environ), os.getcwd()

    class State:
        def restore(self, received_environment, received_directory):
            assert received_environment == environment
            assert received_directory == directory
            events.append("reset")

    def first(rank, world_size, port, result):
        events.append(("first", rank, world_size, port))
        result.put(("first-result",))

    def second(rank, world_size, port, result):
        events.append(("second", rank, world_size, port))
        result.put(("second-result",))

    requests = iter(
        [
            (1, second, 41001, environment, directory),
            (2, first, 41002, environment, directory),
            None,
        ]
    )
    connection = SimpleNamespace(
        recv=lambda: next(requests), send=messages.append, close=lambda: events.append("closed")
    )
    monkeypatch.setattr(sys.modules[__name__], "_BroadcastWorkerState", State)
    monkeypatch.setattr(gc, "collect", lambda: None)
    _broadcast_worker_loop(1, 2, connection)
    assert messages == [
        ("ready", 0, 1, None),
        ("result", 1, 1, ("second-result",)),
        ("result", 2, 1, ("first-result",)),
    ]
    assert events == [
        "reset",
        ("second", 1, 2, 41001),
        "reset",
        "reset",
        ("first", 1, 2, 41002),
        "reset",
        "closed",
    ]


@pytest.mark.parametrize("leak", ["distributed", "cuda", "interop_threads", "inference_mode"])
def test_broadcast_worker_state_rejects_session_leaks(_broadcast_state_dependencies, leak):
    state = _BroadcastWorkerState()
    values = _broadcast_state_dependencies
    values[leak] = values[leak] + 1 if leak == "interop_threads" else True
    with pytest.raises(AssertionError, match="leaked|changed"):
        state.restore(dict(os.environ), os.getcwd())


def test_broadcast_worker_recreates_group_mesh_and_loader_per_request(monkeypatch):
    events, messages, groups, meshes, loaders = [], [], [], [], []
    active = []
    environment, directory = dict(os.environ), os.getcwd()
    module = sys.modules[__name__]

    class State:
        def restore(self, environment, directory):
            assert not active
            os.environ.clear()
            os.environ.update(environment)

    def init_process_group(*, backend, rank, world_size):
        assert backend == "gloo" and rank == 0 and world_size == 2
        assert not active
        group = object()
        groups.append(group)
        active.append(group)
        events.append(("init", os.environ["MASTER_PORT"]))

    def init_device_mesh(*, device_type, mesh_shape, mesh_dim_names):
        assert device_type == "cpu" and mesh_shape == (2,) and mesh_dim_names == ("cp",)
        assert len(active) == 1
        mesh = SimpleNamespace(group=active[0])
        meshes.append(mesh)
        return mesh

    def loader(*, source, device_mesh):
        assert device_mesh.group is active[0]
        loaders.append((source, device_mesh))
        return source

    def destroy_process_group():
        events.append(("destroy", active.pop()))

    requests = iter(
        [
            (1, _early_break_worker, 41001, environment, directory),
            (2, _early_break_worker, 41002, environment, directory),
            None,
        ]
    )
    connection = SimpleNamespace(recv=lambda: next(requests), send=messages.append, close=lambda: None)
    monkeypatch.setattr(module, "_BroadcastWorkerState", State)
    monkeypatch.setattr(dist, "init_process_group", init_process_group)
    monkeypatch.setattr(dist, "is_initialized", lambda: bool(active))
    monkeypatch.setattr(dist, "destroy_process_group", destroy_process_group)
    monkeypatch.setattr(torch.distributed.device_mesh, "init_device_mesh", init_device_mesh)
    monkeypatch.setattr(module, "is_dp_source_rank", lambda mesh: True)
    monkeypatch.setattr(module, "BroadcastingDataLoader", loader)
    monkeypatch.setattr(gc, "collect", lambda: None)
    try:
        _broadcast_worker_loop(0, 2, connection)
    finally:
        os.environ.clear()
        os.environ.update(environment)
    assert messages == [
        ("ready", 0, 0, None),
        ("result", 1, 0, ("ok", 0, [0])),
        ("result", 2, 0, ("ok", 0, [0])),
    ]
    assert events == [("init", "41001"), ("destroy", groups[0]), ("init", "41002"), ("destroy", groups[1])]
    assert groups[0] is not groups[1]
    assert meshes[0] is not meshes[1]
    assert loaders[0][0] is not loaders[1][0]
    assert active == []


@pytest.mark.parametrize("error_type", [RuntimeError, SystemExit, KeyboardInterrupt])
def test_broadcast_worker_loop_reports_errors_but_propagates_process_control(monkeypatch, error_type):
    messages, closed = [], []
    error = error_type("broadcast worker failed")
    environment, directory = dict(os.environ), os.getcwd()

    def target(rank, world_size, port, result):
        raise error

    requests = iter([(1, target, 41001, environment, directory)])
    connection = SimpleNamespace(recv=lambda: next(requests), send=messages.append, close=lambda: closed.append(True))
    state = SimpleNamespace(restore=lambda environment, directory: None)
    monkeypatch.setattr(sys.modules[__name__], "_BroadcastWorkerState", lambda: state)
    if issubclass(error_type, Exception):
        _broadcast_worker_loop(0, 2, connection)
        assert [message[0] for message in messages] == ["ready", "error"]
        assert messages[1][1:3] == (1, 0)
        assert "RuntimeError: broadcast worker failed" in messages[1][3]
    else:
        with pytest.raises(error_type) as caught:
            _broadcast_worker_loop(0, 2, connection)
        assert caught.value is error
        assert messages == [("ready", 0, 0, None)]
    assert closed == [True]
