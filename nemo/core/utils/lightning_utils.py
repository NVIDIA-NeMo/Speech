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
import inspect
import types
from typing import Any, Iterator, Optional, Tuple

import lightning.pytorch as pl
import torch
from lightning.pytorch import LightningDataModule, LightningModule
from lightning.pytorch.utilities import CombinedLoader
from lightning.pytorch.utilities.data import extract_batch_size
from lightning.pytorch.utilities.exceptions import MisconfigurationException
from lightning.pytorch.utilities.signature_utils import is_param_in_hook_signature


class StatefulTrainStepMixin:
    """Make a ``LightningModule`` resume a stateful train dataloader at the next batch.

    Lightning prefetches one batch, so a checkpoint's loader state already includes the next batch and a resumed run
    skips it. With a stateful train dataloader, ``setup('fit')`` swaps ``training_step(batch, batch_idx)`` for a
    ``training_step(dataloader_iter)`` adapter, which Lightning doesn't prefetch for. The public ``training_step`` is
    unchanged, and models that already take ``dataloader_iter`` are left alone.

    List it before ``LightningModule`` in the base classes. A subclass that overrides ``setup`` must call
    ``self._select_training_step_flavor()`` for ``stage='fit'``.
    """

    def setup(self, stage: Optional[str] = None) -> None:
        """Pick the ``training_step`` flavor for ``trainer.fit``."""
        super().setup(stage)
        if stage == 'fit':
            self._select_training_step_flavor()

    def log(self, *args, **kwargs) -> None:
        """``LightningModule.log`` that fills in a missing ``batch_size`` when ``training_step`` reads its own
        batches; Lightning can't infer it then.
        """
        log = super().log
        trainer = self._trainer
        if not (self._reads_own_train_batches() and trainer is not None and trainer.training):
            return log(*args, **kwargs)
        call = _LIGHTNING_LOG_SIGNATURE.bind(self, *args, **kwargs)
        call.apply_defaults()
        if call.arguments['batch_size'] is None:
            call.arguments['batch_size'] = self._inferred_log_batch_size(call.arguments)
        return log(*call.args[1:], **call.kwargs)

    def _select_training_step_flavor(self) -> None:
        """Turn off Lightning's batch prefetch when the train dataloader is stateful.

        With prefetch, a checkpoint's loader state already includes the next batch, so a resumed run skips it.
        Lightning doesn't prefetch for ``training_step(dataloader_iter)``, so this replaces the instance's
        ``training_step`` with such an adapter that calls the model's own ``training_step(batch[, batch_idx])``.
        Runs in ``setup(stage='fit')``, before Lightning picks its data fetcher.
        """
        self._dataloader_iter_train_batch = None
        self._dataloader_iter_train_batch_size = None
        stateful = _has_stateful_dataloader(self._active_fit_train_dataloaders())
        if stateful == self._reads_own_train_batches():
            return
        if stateful:
            if is_param_in_hook_signature(self.training_step, "dataloader_iter", explicit=True):
                return
            _logging().info(
                "Stateful train dataloader: turning off batch prefetch so a checkpoint resumes at the next batch."
            )
            self._batch_training_step = self.training_step
            # Same check Lightning uses to decide whether to pass ``batch_idx`` to ``training_step``.
            self._batch_training_step_takes_idx = is_param_in_hook_signature(
                self._batch_training_step, "batch_idx", min_args=2
            )
            self.training_step = types.MethodType(_training_step_from_dataloader_iter, self)
        else:
            self.training_step = self.__dict__.pop('_batch_training_step')
            del self._batch_training_step_takes_idx

    def _active_fit_train_dataloaders(self) -> Any:
        """The train dataloader(s) of the current ``trainer.fit``: the model's own, the datamodule's, or
        ``train_dataloaders=``."""
        source = getattr(self.trainer.fit_loop, '_data_source', None)
        instance = getattr(source, 'instance', None)
        if instance is None or instance is self:
            return self.train_dataloader()
        if isinstance(instance, LightningDataModule):
            # Lightning calls this hook again when it sets up the fit loop; only the loader's type is inspected here.
            return instance.train_dataloader()
        return instance

    def _reads_own_train_batches(self) -> bool:
        """Whether ``training_step`` is the adapter installed by :meth:`_select_training_step_flavor`."""
        return '_batch_training_step' in self.__dict__

    def _train_batch_counter(self) -> int:
        """Lightning's running count of training batches."""
        return self.trainer.fit_loop.epoch_loop.batch_progress.total.ready

    def _inferred_log_batch_size(self, log_args: dict) -> int:
        """``batch_size`` for a training ``self.log`` call, inferred as Lightning does.

        Only an epoch mean needs the size of the current batch; other values get 1. Raises if the batch hasn't been
        read yet (e.g. in ``on_train_batch_start``).
        """
        from lightning.pytorch.trainer.connectors.logger_connector.fx_validator import _FxValidator
        from torchmetrics import Metric

        if self._current_fx_name is None or isinstance(log_args['value'], Metric):
            return 1
        _, on_epoch = _FxValidator.check_logging_and_get_default_levels(
            self._current_fx_name, on_step=log_args['on_step'], on_epoch=log_args['on_epoch']
        )
        reduce_fx = log_args['reduce_fx']
        is_mean = reduce_fx is torch.mean or (isinstance(reduce_fx, str) and reduce_fx.lower() in ('mean', 'avg'))
        progress = self.trainer.fit_loop.epoch_loop.batch_progress.total
        within_batch = progress.ready > progress.completed
        if not (on_epoch and is_mean and within_batch):
            return 1
        if self._dataloader_iter_train_batch is None or self._dataloader_iter_train_batch[0] != progress.ready:
            raise MisconfigurationException(
                f"self.log({log_args['name']!r}, ...) in {self._current_fx_name} needs the batch size, "
                "but the batch isn't read yet. Pass batch_size= explicitly."
            )
        if self._dataloader_iter_train_batch_size is None:
            self._dataloader_iter_train_batch_size = extract_batch_size(self._dataloader_iter_train_batch[1])
        return self._dataloader_iter_train_batch_size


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
    trainer = model.trainer
    _check_shutdown_before_next_batch(trainer)
    batch, batch_idx, dataloader_idx = next(dataloader_iter)
    batch = trainer.precision_plugin.convert_input(batch)
    batch = model._on_before_batch_transfer(batch, dataloader_idx=dataloader_idx)
    batch = trainer.strategy.batch_to_device(batch, dataloader_idx=dataloader_idx)
    return batch, batch_idx


def _check_shutdown_before_next_batch(trainer: pl.Trainer) -> None:
    """Handle pending shutdown before advancing a stateful ``dataloader_iter``."""
    _log_read_batch_shutdown_guards_once(trainer)
    _force_fire_preemption_callback(trainer)
    _save_and_exit_if_lightning_received_sigterm(trainer)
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


_LIGHTNING_LOG_SIGNATURE = inspect.signature(LightningModule.log)


def _training_step_from_dataloader_iter(self: StatefulTrainStepMixin, dataloader_iter: Iterator) -> Any:
    """``training_step(dataloader_iter)`` adapter installed by ``StatefulTrainStepMixin``.

    Reads one batch per training batch. Repeated calls for the same batch (e.g. LBFGS closures) reuse it.
    """
    counter = self._train_batch_counter()
    if self._dataloader_iter_train_batch is not None and self._dataloader_iter_train_batch[0] == counter:
        _, batch, batch_idx = self._dataloader_iter_train_batch
    else:
        batch, batch_idx = read_batch(dataloader_iter, self)
        self._dataloader_iter_train_batch = (counter, batch, batch_idx)
        self._dataloader_iter_train_batch_size = None  # inferred lazily by StatefulTrainStepMixin.log
    if self._batch_training_step_takes_idx:
        return self._batch_training_step(batch, batch_idx)
    return self._batch_training_step(batch)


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


def _logging():
    from nemo.utils import logging

    return logging
