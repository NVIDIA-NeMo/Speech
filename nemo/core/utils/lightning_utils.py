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
import inspect
import math
import types
from typing import Any, Iterator, Tuple

import lightning.pytorch as pl
import torch
from lightning.pytorch import LightningDataModule, LightningModule
from lightning.pytorch.loops.fetchers import _DataLoaderIterDataFetcher
from lightning.pytorch.utilities import CombinedLoader
from lightning.pytorch.utilities.data import extract_batch_size
from lightning.pytorch.utilities.exceptions import MisconfigurationException
from lightning.pytorch.utilities.signature_utils import is_param_in_hook_signature


class StatefulTrainStepCallback(pl.Callback):
    """Resume a stateful train dataloader at the next batch, for any ``LightningModule``.

    ``exp_manager`` adds it. See :func:`use_stateful_train_step`.
    """

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        use_stateful_train_step(pl_module)

    def on_train_batch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule, *args: Any) -> None:
        read_ahead_with_stateful_train_step(pl_module)


def use_stateful_train_step(model: pl.LightningModule) -> None:
    """Turn off Lightning's batch prefetch when the train dataloader is stateful.

    With prefetch, a checkpoint's loader state already includes the next batch, so a resumed run skips it.
    Lightning doesn't prefetch for ``training_step(dataloader_iter)``, so this replaces the instance's
    ``training_step`` with such an adapter that calls the model's own ``training_step(batch[, batch_idx])``.
    It also wraps the instance's ``log`` to fill in ``batch_size``, which Lightning requires in that mode.
    Call it before Lightning picks its data fetcher: in ``setup('fit')`` or ``on_fit_start``.
    """
    installed = '_batch_training_step' in model.__dict__
    if installed:  # undo the previous call; this fit may use another loader
        model.training_step = model.__dict__.pop('_batch_training_step')
        del model.log
        _attach_log_to_callbacks(model)
    if not _has_stateful_dataloader(_active_fit_train_dataloaders(model)):
        return
    if is_param_in_hook_signature(model.training_step, "dataloader_iter", explicit=True):
        return
    if not installed:
        from nemo.utils import logging

        logging.info(
            "Stateful train dataloader: turning off batch prefetch so a checkpoint resumes at the next batch."
        )
    model._batch_training_step = model.training_step
    model.training_step = types.MethodType(_training_step_from_dataloader_iter, model)
    model.log = types.MethodType(_log_with_batch_size, model)
    # Same check Lightning uses to decide whether to pass ``batch_idx`` to ``training_step``.
    model._batch_training_step_takes_idx = is_param_in_hook_signature(
        model._batch_training_step, "batch_idx", min_args=2
    )
    model._dataloader_iter_train_batch = None
    model._dataloader_iter_train_batch_size = None
    _attach_log_to_callbacks(model)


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


def read_ahead_with_stateful_train_step(model: pl.LightningModule) -> None:
    """:func:`read_ahead_on_partial_accumulation` for a model with the :func:`use_stateful_train_step` adapter."""
    if '_batch_training_step' in model.__dict__:
        read_ahead_on_partial_accumulation(model)


def read_ahead_on_partial_accumulation(model: pl.LightningModule) -> None:
    """Make Lightning step the optimizer on the epoch's last batch when gradients are accumulated.

    Call it from ``on_train_batch_start`` of a model whose ``training_step(dataloader_iter)`` reads batches with
    :func:`read_batch`. Without prefetch, Lightning can't see the last batch, so a final partial accumulation never
    gets an optimizer step. Before a batch that doesn't complete an accumulation, this reads that batch and tries the
    next one; :func:`read_batch` then returns them in order. Calling it again for the same batch does nothing.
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
    ready = epoch_loop.batch_progress.total.ready
    if getattr(fetcher, _READ_AHEAD_DONE_ATTR, None) == ready:
        return
    setattr(fetcher, _READ_AHEAD_DONE_ATTR, ready)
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


def _training_step_from_dataloader_iter(self: pl.LightningModule, dataloader_iter: Iterator) -> Any:
    """``training_step(dataloader_iter)`` adapter installed by :func:`use_stateful_train_step`.

    Reads one batch per training batch. Repeated calls for the same batch (e.g. LBFGS closures) reuse it.
    """
    counter = self.trainer.fit_loop.epoch_loop.batch_progress.total.ready
    if self._dataloader_iter_train_batch is None or self._dataloader_iter_train_batch[0] != counter:
        try:
            batch, batch_idx = read_batch(dataloader_iter, self)
        except StopIteration:
            # The epoch ended. Lightning already counted this step, so record that it has no batch.
            self._dataloader_iter_train_batch = (counter, None, None)
            raise
        self._dataloader_iter_train_batch = (counter, batch, batch_idx)
        self._dataloader_iter_train_batch_size = None  # inferred lazily by _log_with_batch_size
    _, batch, batch_idx = self._dataloader_iter_train_batch
    if self._batch_training_step_takes_idx:
        return self._batch_training_step(batch, batch_idx)
    return self._batch_training_step(batch)


def _attach_log_to_callbacks(model: pl.LightningModule) -> None:
    """Give callbacks the model's current ``log``; Lightning hands them ``model.log`` before ``setup``."""
    for callback in model.trainer.callbacks:
        callback.log = model.log


def _log_with_batch_size(self: pl.LightningModule, *args, **kwargs) -> None:
    """``LightningModule.log`` that fills in a missing ``batch_size`` during training, installed by
    :func:`use_stateful_train_step`. Lightning can't infer it for ``training_step(dataloader_iter)``.
    """
    trainer = self._trainer
    if trainer is None or not trainer.training:
        return type(self).log(self, *args, **kwargs)
    call = _LIGHTNING_LOG_SIGNATURE.bind(self, *args, **kwargs)
    call.apply_defaults()
    if call.arguments['batch_size'] is None:
        call.arguments['batch_size'] = _inferred_log_batch_size(self, call.arguments)
    return type(self).log(*call.args, **call.kwargs)


def _inferred_log_batch_size(model: pl.LightningModule, log_args: dict) -> int:
    """``batch_size`` for a training ``self.log`` call, inferred as Lightning does.

    Only an epoch mean needs the size of the current batch; other values get 1. Raises if the batch hasn't been
    read yet (e.g. in ``on_train_batch_start``).
    """
    from lightning.pytorch.trainer.connectors.logger_connector.fx_validator import _FxValidator
    from torchmetrics import Metric

    if model._current_fx_name is None or isinstance(log_args['value'], Metric):
        return 1
    _, on_epoch = _FxValidator.check_logging_and_get_default_levels(
        model._current_fx_name, on_step=log_args['on_step'], on_epoch=log_args['on_epoch']
    )
    reduce_fx = log_args['reduce_fx']
    is_mean = reduce_fx is torch.mean or (isinstance(reduce_fx, str) and reduce_fx.lower() in ('mean', 'avg'))
    progress = model.trainer.fit_loop.epoch_loop.batch_progress.total
    within_batch = progress.ready > progress.completed
    if not (on_epoch and is_mean and within_batch):
        return 1
    if model._dataloader_iter_train_batch is None or model._dataloader_iter_train_batch[0] != progress.ready:
        raise MisconfigurationException(
            f"self.log({log_args['name']!r}, ...) in {model._current_fx_name} needs the batch size, "
            "but the batch isn't read yet. Pass batch_size= explicitly."
        )
    if model._dataloader_iter_train_batch[1] is None:  # the epoch ended; no batch to size
        return 1
    if model._dataloader_iter_train_batch_size is None:
        model._dataloader_iter_train_batch_size = extract_batch_size(model._dataloader_iter_train_batch[1])
    return model._dataloader_iter_train_batch_size


_LIGHTNING_LOG_SIGNATURE = inspect.signature(LightningModule.log)


def _active_fit_train_dataloaders(model: pl.LightningModule) -> Any:
    """The train dataloader(s) of the current ``trainer.fit``: the model's own, the datamodule's, or
    ``train_dataloaders=``."""
    source = getattr(model.trainer.fit_loop, '_data_source', None)
    instance = getattr(source, 'instance', None)
    if instance is None or instance is model:
        return model.train_dataloader()
    if isinstance(instance, LightningDataModule):
        # Lightning calls this hook again when it sets up the fit loop; only the loader's type is inspected here.
        return instance.train_dataloader()
    return instance


def _has_stateful_dataloader(dataloaders: Any) -> bool:
    """Whether any of ``dataloaders`` has ``state_dict`` and ``load_state_dict``, as Lightning checks."""
    if dataloaders is None:
        return False
    if not isinstance(dataloaders, CombinedLoader):
        dataloaders = CombinedLoader(dataloaders)
    return any(
        callable(getattr(dl, 'state_dict', None)) and callable(getattr(dl, 'load_state_dict', None))
        for dl in dataloaders.flattened
    )


def _in_partial_accumulation(trainer: pl.Trainer, at_batch_end: bool = True) -> bool:
    """Return True while gradients are accumulated but the optimizer hasn't stepped yet.

    A checkpoint saved then loses those gradients, so shutdown saves wait for the optimizer step.
    Use ``at_batch_end=False`` before the current batch runs.
    """
    accumulate = getattr(trainer, "accumulate_grad_batches", 1)
    if accumulate == 1:
        return False
    epoch_loop = trainer.fit_loop.epoch_loop
    if at_batch_end:
        return epoch_loop._should_accumulate()
    # Did the previous batch end an accumulation?
    return (epoch_loop.batch_progress.current.ready - 1) % accumulate != 0


_READ_AHEAD_ATTR = "_nemo_read_ahead"
_READ_AHEAD_DONE_ATTR = "_nemo_read_ahead_done_at"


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
