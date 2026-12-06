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
"""Helpers for working with PyTorch Lightning's ``training_step``."""
import collections
import math
from typing import Any, Iterator, Tuple

import lightning.pytorch as pl
from lightning.pytorch.loops.fetchers import _DataLoaderIterDataFetcher


def read_batch(dataloader_iter: Iterator, model: pl.LightningModule) -> Tuple[Any, int]:
    """Pull the next batch from a Lightning ``dataloader_iter`` and apply the
    device/precision conversions that ``_PrefetchDataFetcher`` would have
    applied for the default ``training_step(batch, batch_idx)`` signature.

    Use this from a ``training_step(self, dataloader_iter)``-style step. That
    signature makes Lightning select ``_DataLoaderIterDataFetcher`` (no
    prefetch), which is required for bit-identical checkpoint resumption with
    a stateful dataloader: the default ``_PrefetchDataFetcher`` re-primes one
    batch on every iter init (including on resume), advancing the stateful
    dataloader past the saved snapshot point and giving the resumed run a
    one-batch drift versus the continuous run.

    Also checks shutdown conditions before pulling the next batch. Lightning
    still calls timer and preemption callbacks in normal ``dataloader_iter``
    runs, but checking here closes the deadline/preemption window before user
    code advances a stateful iterator. If the time budget is already exhausted
    or preemption was already signaled, the helper saves ``last.ckpt`` and
    exits before another sample is consumed.

    Batches read ahead by :func:`read_ahead_on_partial_accumulation` come first.

    Args:
        dataloader_iter: The iterator passed by Lightning into a
            ``training_step(self, dataloader_iter)`` (an instance of
            ``_DataFetcherWrapper``). Yields ``(batch, batch_idx, dataloader_idx)``.
        model: The ``LightningModule`` whose ``trainer`` carries the precision
            plugin and strategy used to move the batch to device.

    Returns:
        ``(batch, batch_idx)`` — batch is already converted to the right
        precision and moved to the model's device, ready for forward.
    """
    fetcher = getattr(dataloader_iter, "data_fetcher", None)
    read_ahead = getattr(fetcher, _READ_AHEAD_ATTR, None)
    if read_ahead:
        return _serve_read_ahead(fetcher, read_ahead)
    _check_shutdown_before_next_batch(model.trainer)
    return _next_converted_batch(dataloader_iter, model)


def read_ahead_on_partial_accumulation(model: pl.LightningModule) -> None:
    """Make Lightning step the optimizer on the epoch's last batch when gradients are accumulated.

    Call it from ``on_train_batch_start`` of a model whose ``training_step(dataloader_iter)`` reads batches with
    :func:`read_batch`. Without prefetch, Lightning can't see the last batch, so a final partial accumulation never
    gets an optimizer step. Before a batch that doesn't complete an accumulation, this reads that batch and tries the
    next one; :func:`read_batch` then returns them in order.
    """
    trainer = model.trainer
    epoch_loop = trainer.fit_loop.epoch_loop
    fetcher = trainer.fit_loop._data_fetcher
    if (
        trainer.accumulate_grad_batches == 1
        or math.isfinite(trainer.num_training_batches)  # Lightning knows the last batch.
        or not model.automatic_optimization
        or not isinstance(fetcher, _DataLoaderIterDataFetcher)
        or epoch_loop._accumulated_batches_reached()  # Lightning steps after this batch anyway.
    ):
        return
    read_ahead = getattr(fetcher, _READ_AHEAD_ATTR, None)
    if read_ahead is None:
        read_ahead = collections.deque()
        setattr(fetcher, _READ_AHEAD_ATTR, read_ahead)
    current_raw = (fetcher._batch, fetcher._batch_idx, fetcher._dataloader_idx)
    try:
        if not read_ahead:  # The current batch: read it as read_batch would.
            _check_shutdown_before_next_batch(trainer)
            read_ahead.append(_read_with_raw(fetcher, model))
        read_ahead.append(_read_with_raw(fetcher, model))  # The next batch. None left: the current one is last.
    except StopIteration:
        if len(read_ahead) == 1:
            epoch_loop.batch_progress.is_last_batch = True
    fetcher._batch, fetcher._batch_idx, fetcher._dataloader_idx = current_raw


def _check_shutdown_before_next_batch(trainer: pl.Trainer) -> None:
    """Handle pending shutdown before advancing a stateful ``dataloader_iter``.

    Preemption and timer saves wait for the optimizer step, so accumulated gradients aren't lost.
    """
    from nemo.utils.exp_manager import _in_partial_accumulation

    _log_read_batch_shutdown_guards_once(trainer)
    _save_and_exit_if_lightning_received_sigterm(trainer)
    if _in_partial_accumulation(trainer, at_batch_end=False):
        return
    _force_fire_preemption_callback(trainer)
    _force_fire_stateless_timer(trainer)


def _log_read_batch_shutdown_guards_once(trainer: pl.Trainer) -> None:
    """Log the active ``read_batch`` shutdown guards once per trainer."""
    if getattr(trainer, "_nemo_read_batch_shutdown_guards_logged", False):
        return
    setattr(trainer, "_nemo_read_batch_shutdown_guards_logged", True)

    try:
        has_preemption = any(getattr(cb, "preemption_enabled", False) for cb in trainer.callbacks)
        has_sigterm = hasattr(trainer, "received_sigterm")
        has_timer = _has_stateless_timer(trainer)
        from nemo.utils import logging

        logging.info(
            "read_batch shutdown guards active: "
            f"stateless_timer={has_timer} preemption_callback={has_preemption} "
            f"lightning_sigterm_state={has_sigterm}"
        )
    except Exception:
        # This is observability only; never let it affect the training path.
        return


def _force_fire_preemption_callback(trainer: pl.Trainer) -> None:
    """Save and exit if NeMo's preemption callback has observed SIGTERM.

    ``PreemptionCallback.on_train_batch_end`` still handles the normal
    post-batch case. This pre-fetch check covers the ``training_step(
    dataloader_iter)`` path where user code is responsible for advancing the
    stateful iterator and can otherwise enter ``next(dataloader_iter)`` after
    rank 0 already received the preemption signal.
    """
    for cb in trainer.callbacks:
        if not getattr(cb, "preemption_enabled", False):
            continue
        if cb.interrupted:
            from nemo.utils.exp_manager import _save_last_checkpoint_and_exit

            _save_last_checkpoint_and_exit(
                trainer,
                "read_batch observed a pending preemption signal before consuming the next batch",
            )


def _save_and_exit_if_lightning_received_sigterm(trainer: pl.Trainer) -> None:
    """Handle Lightning's own SIGTERM state before consuming a stateful batch."""
    if not getattr(trainer, "received_sigterm", False):
        return

    from nemo.utils.exp_manager import _save_last_checkpoint_and_exit

    _save_last_checkpoint_and_exit(
        trainer,
        "read_batch observed trainer.received_sigterm before consuming the next batch",
    )


def _has_stateless_timer(trainer: pl.Trainer) -> bool:
    """Return whether trainer has NeMo's StatelessTimer callback."""
    from nemo.utils.exp_manager import StatelessTimer

    return any(isinstance(cb, StatelessTimer) for cb in trainer.callbacks)


def _force_fire_stateless_timer(trainer: pl.Trainer) -> None:
    """Invoke ``StatelessTimer._check_time_remaining`` directly.

    Defensive deadline check for Lightning's ``dataloader_iter`` step flavor.
    The standard callback path checks the timer after a batch. This pre-fetch
    check prevents a resumed stateful iterator from being advanced when the
    deadline has already expired before the next batch is requested.

    Idempotent on the time-not-yet-up case (cheap: one ``time_elapsed()``
    check + one comparison). On the time-up case, ``StatelessTimer`` saves a
    ``-last.ckpt`` via ``NeMoModelCheckpoint._save_last_checkpoint`` and
    raises ``_TunerExitException`` to exit Lightning gracefully — that
    exception propagates up through ``read_batch`` → ``training_step`` →
    Lightning's epoch loop, which Lightning treats as a clean stop.
    """
    # Local import to avoid a circular import at module load time
    # (exp_manager imports from various nemo submodules).
    from nemo.utils.exp_manager import StatelessTimer

    for cb in trainer.callbacks:
        if isinstance(cb, StatelessTimer):
            cb._check_time_remaining(trainer)
            return


_READ_AHEAD_ATTR = "_nemo_read_ahead"


def _next_converted_batch(dataloader_iter: Iterator, model: pl.LightningModule) -> Tuple[Any, int]:
    """Pull the next batch and convert it like ``_PrefetchDataFetcher`` would."""
    trainer = model.trainer
    batch, batch_idx, dataloader_idx = next(dataloader_iter)
    batch = trainer.precision_plugin.convert_input(batch)
    batch = model._on_before_batch_transfer(batch, dataloader_idx=dataloader_idx)
    batch = trainer.strategy.batch_to_device(batch, dataloader_idx=dataloader_idx)
    return batch, batch_idx


def _read_with_raw(fetcher: _DataLoaderIterDataFetcher, model: pl.LightningModule) -> tuple:
    """Read one batch ahead, keeping the raw values Lightning shows to ``on_train_batch_end``."""
    batch, batch_idx = _next_converted_batch(fetcher.iterator_wrapper, model)
    return batch, batch_idx, (fetcher._batch, fetcher._batch_idx, fetcher._dataloader_idx)


def _serve_read_ahead(fetcher: _DataLoaderIterDataFetcher, read_ahead: collections.deque) -> Tuple[Any, int]:
    """Return the oldest batch read ahead and show it to Lightning as the current batch."""
    batch, batch_idx, raw = read_ahead.popleft()
    fetcher._batch, fetcher._batch_idx, fetcher._dataloader_idx = raw
    return batch, batch_idx
