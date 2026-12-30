# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.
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

"""Shared utilities for per-model functional tests."""

import contextlib
import os
import shutil
import tarfile
import tempfile
import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Iterable, Optional

import torch

_SKIP_RANDOM_INIT_FUNCS = (
    "uniform_",
    "normal_",
    "trunc_normal_",
    "xavier_uniform_",
    "xavier_normal_",
    "kaiming_uniform_",
    "kaiming_normal_",
    "orthogonal_",
    "sparse_",
)


@contextlib.contextmanager
def skip_weight_init():
    """Temporarily no-op expensive random CPU parameter initializers during checkpoint restore.

    Leaves constant/norm initializers (``zeros_``, ``ones_``, ``constant_``, ``eye_``, ``dirac_``)
    and ``PreTrainedModel.tie_weights`` untouched so norm layers, LoRA B weights, tied weights,
    and deterministic buffers remain exact. Use only when all parameters are immediately
    overwritten by a checkpoint load.
    """
    saved_nn = {name: getattr(torch.nn.init, name) for name in _SKIP_RANDOM_INIT_FUNCS if hasattr(torch.nn.init, name)}

    def _noop_init(tensor, *args, **kwargs):
        return tensor

    pretrained_cls = None
    orig_initialize_weights = None
    try:
        from transformers import PreTrainedModel

        if hasattr(PreTrainedModel, "initialize_weights"):
            pretrained_cls = PreTrainedModel
            orig_initialize_weights = PreTrainedModel.initialize_weights
    except ImportError:
        # transformers is optional; leave PreTrainedModel.initialize_weights untouched when unavailable.
        pass

    try:
        for name in saved_nn:
            setattr(torch.nn.init, name, _noop_init)
        if pretrained_cls is not None:
            pretrained_cls.initialize_weights = lambda self: None
        yield
    finally:
        for name, fn in saved_nn.items():
            setattr(torch.nn.init, name, fn)
        if pretrained_cls is not None and orig_initialize_weights is not None:
            pretrained_cls.initialize_weights = orig_initialize_weights


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    """Read up to ``size`` bytes at ``offset``, retrying short reads until EOF."""
    chunks = []
    remaining = size
    pos = offset
    while remaining > 0:
        data = os.pread(fd, remaining, pos)
        if not data:
            break
        chunks.append(data)
        read_len = len(data)
        pos += read_len
        remaining -= read_len
    return b"".join(chunks)


def _pwrite_exact(fd: int, data: bytes, offset: int) -> None:
    """Write all bytes of ``data`` at ``offset``, retrying short writes."""
    view = memoryview(data)
    written = 0
    total = len(view)
    while written < total:
        n = os.pwrite(fd, view[written:], offset + written)
        if n <= 0:
            raise OSError(f"Short pwrite at offset {offset + written}")
        written += n


def stage_file_parallel(
    src_path: str,
    dst_path: str,
    *,
    max_workers: int = 8,
    chunk_size: int = 8 * 1024 * 1024,
) -> str:
    """Copy a large file from slow network storage (e.g. EFS/NFS) to local storage in parallel.

    Using multi-threaded chunked ``os.pread`` / ``os.pwrite`` avoids the severe NFS/EFS
    random page-fault slowdown caused by ``mmap``-backed safetensors loading directly from EFS,
    and leaves the staged local copy hot in the OS page cache.
    """
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    file_size = os.path.getsize(src_path)
    dst_parent = os.path.dirname(os.path.abspath(dst_path))
    os.makedirs(dst_parent, exist_ok=True)

    src_fd = os.open(src_path, os.O_RDONLY)
    dst_fd = -1
    try:
        dst_fd = os.open(dst_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.ftruncate(dst_fd, file_size)
        if file_size == 0:
            return dst_path

        num_chunks = (file_size + chunk_size - 1) // chunk_size
        workers = min(max_workers, num_chunks)

        def _copy_chunk(chunk_idx: int) -> None:
            offset = chunk_idx * chunk_size
            length = min(chunk_size, file_size - offset)
            data = _pread_exact(src_fd, length, offset)
            if len(data) != length:
                raise IOError(f"Expected {length} bytes at offset {offset} from {src_path}, got {len(data)}")
            _pwrite_exact(dst_fd, data, offset)

        if workers == 1:
            for idx in range(num_chunks):
                _copy_chunk(idx)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for _ in pool.map(_copy_chunk, range(num_chunks)):
                    pass
        return dst_path
    except BaseException:
        if dst_fd >= 0:
            os.close(dst_fd)
            dst_fd = -1
        with contextlib.suppress(OSError):
            os.unlink(dst_path)
        raise
    finally:
        os.close(src_fd)
        if dst_fd >= 0:
            os.close(dst_fd)


def extract_nemo_archive(
    archive_path: str,
    extract_dir: str,
    *,
    copybufsize: int = 4 * 1024 * 1024,
) -> str:
    """Single-pass safe extraction of a ``.nemo`` tar archive into ``extract_dir``.

    Peeks the magic header to avoid opening/scanning the archive twice (which doubles
    gzip decompression and NFS traffic) and delegates member validation and extraction to
    ``nemo.utils.tar_utils.safe_extract(..., members=tar, skip_unsafe=True)``.
    """
    from nemo.utils.tar_utils import safe_extract

    os.makedirs(extract_dir, exist_ok=True)
    with open(archive_path, "rb") as fh:
        magic = fh.read(2)

    mode = "r:gz" if magic == b"\x1f\x8b" else "r:"
    try:
        with tarfile.open(archive_path, mode, copybufsize=copybufsize) as tar:
            safe_extract(tar, extract_dir, members=tar, skip_unsafe=True)
    except tarfile.ReadError:
        if mode == "r:*":
            raise
        with tarfile.open(archive_path, "r:*", copybufsize=copybufsize) as tar:
            safe_extract(tar, extract_dir, members=tar, skip_unsafe=True)
    return extract_dir


class NemoArchivePrefetcher:
    """Background prefetcher that extracts ``.nemo`` archives into local temp dirs with bounded lookahead.

    Paths that do not exist on disk are skipped cleanly (``acquire`` returns ``None``), so unit
    tests that mock ``restore_from`` without real checkpoint files continue to work unchanged.
    """

    def __init__(
        self,
        archive_paths: Iterable[str],
        *,
        max_workers: int = 4,
        prefetch: int = 4,
        temp_root: Optional[str] = None,
    ) -> None:
        if max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        if prefetch < 1:
            raise ValueError(f"prefetch must be >= 1, got {prefetch}")

        self._max_workers = max_workers
        self._prefetch = prefetch
        self._owns_root = temp_root is None
        self._root_dir = tempfile.mkdtemp(prefix="nemo_prefetch_") if temp_root is None else temp_root
        os.makedirs(self._root_dir, exist_ok=True)

        self._lock = threading.Lock()
        self._closed = False
        self._counter = 0
        self._pending: deque[str] = deque()
        self._refcounts: dict[str, int] = {}
        self._futures: dict[str, Future] = {}
        self._dirs: dict[str, str] = {}

        for raw_path in archive_paths:
            norm = os.path.abspath(raw_path)
            if not os.path.isfile(norm):
                continue
            if norm not in self._refcounts:
                self._refcounts[norm] = 1
                self._pending.append(norm)
            else:
                self._refcounts[norm] += 1

        self._pool: Optional[ThreadPoolExecutor] = None
        if self._pending:
            # Pre-import safe_extract on the main thread so background worker threads never
            # contend for Python's import lock while the test imports ASRModel / MagpieTTSModel.
            from nemo.utils.tar_utils import safe_extract  # noqa: F401

            self._pool = ThreadPoolExecutor(max_workers=min(max_workers, len(self._pending)))
        self._fill_window()

    def _fill_window(self) -> None:
        if self._pool is None:
            return
        with self._lock:
            while not self._closed and self._pending and len(self._futures) < self._prefetch:
                path = self._pending.popleft()
                self._counter += 1
                out_dir = os.path.join(self._root_dir, f"ckpt_{self._counter}")
                self._dirs[path] = out_dir
                self._futures[path] = self._pool.submit(extract_nemo_archive, path, out_dir)

    def acquire(self, archive_path: str) -> Optional[str]:
        """Return the pre-extracted directory for ``archive_path``, or ``None`` if not tracked."""
        norm = os.path.abspath(archive_path)
        with self._lock:
            if self._closed:
                return None
            future = self._futures.get(norm)
            if future is None and norm in self._pending and self._pool is not None:
                # Out-of-order consumer request: submit immediately.
                self._pending.remove(norm)
                self._counter += 1
                out_dir = os.path.join(self._root_dir, f"ckpt_{self._counter}")
                self._dirs[norm] = out_dir
                future = self._pool.submit(extract_nemo_archive, norm, out_dir)
                self._futures[norm] = future
        if future is None:
            return None
        return future.result()

    def release(self, archive_path: str) -> None:
        """Delete the extracted temp directory for ``archive_path`` once all consumers finish."""
        norm = os.path.abspath(archive_path)
        dir_to_remove = None
        with self._lock:
            if norm not in self._refcounts:
                return
            self._refcounts[norm] -= 1
            if self._refcounts[norm] <= 0:
                self._refcounts.pop(norm, None)
                self._futures.pop(norm, None)
                dir_to_remove = self._dirs.pop(norm, None)
        if dir_to_remove is not None:
            shutil.rmtree(dir_to_remove, ignore_errors=True)
        self._fill_window()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._pending.clear()
            futures = list(self._futures.values())
            self._futures.clear()
            self._refcounts.clear()
            self._dirs.clear()
        for fut in futures:
            fut.cancel()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        if self._owns_root:
            shutil.rmtree(self._root_dir, ignore_errors=True)

    def __enter__(self) -> "NemoArchivePrefetcher":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def restore_from_extracted(
    model_cls,
    filepath: str,
    extracted_dir: Optional[str],
    *,
    map_location,
    strict: bool = True,
    **kwargs,
):
    """Restore a NeMo model from a pre-extracted directory (when available) with fast init."""
    restore_kwargs = dict(kwargs)
    if extracted_dir is not None:
        from nemo.core.connectors.save_restore_connector import SaveRestoreConnector

        connector = SaveRestoreConnector()
        connector.model_extracted_dir = extracted_dir
        restore_kwargs["save_restore_connector"] = connector
    ctx = skip_weight_init() if strict else contextlib.nullcontext()
    with ctx:
        return model_cls.restore_from(filepath, map_location=map_location, strict=strict, **restore_kwargs)


class _MinimalTrainerStub:
    """Provides just enough Trainer-like interface for training_step()."""

    global_step = 0
    log_every_n_steps = 1_000_000  # large value to skip WER computation during test

    # Lightning's log() checks these attributes:
    training = True
    sanity_checking = False
    barebones = False

    @property
    def callback_metrics(self):
        return {}


def prepare_for_training_step(model):
    """Prepare a model for a direct training_step() call without a full Trainer."""
    model.train()

    # Attach minimal trainer stub for models that access self.trainer
    stub = _MinimalTrainerStub()
    model._trainer = stub

    # Suppress Lightning logging (requires active Trainer control flow).
    # We don't need logging in tests — we only care about loss computation.
    model.log = lambda *a, **kw: None
    model.log_dict = lambda *a, **kw: None

    # Many NeMo models access self._optimizer.param_groups[0]['lr'] in training_step
    # to log the learning rate. Provide a minimal stand-in if no optimizer is set.
    if getattr(model, '_optimizer', None) is None:
        model._optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
