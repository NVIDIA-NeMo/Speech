# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
"""Dataloaders that keep an iterable Lhotse stream alive across Lightning epochs.

Depends only on torch, so ``dataloader.py`` and ``_stateful_dataloader.py`` can both import it.
"""

import torch
from torch.utils.data.dataloader import _DatasetKind, _MultiProcessingDataLoaderIter, _SingleProcessDataLoaderIter


class _ContinueIterableStreamMixin:
    """Make ``iter(loader)`` continue the live iterator of an iterable-style dataset.

    Lightning calls ``iter()`` at every epoch boundary, including those set by ``limit_train_batches``. A stock
    ``DataLoader`` with persistent workers then resets its iterator and drops the batches the workers already
    prefetched. Here ``iter()`` returns the live iterator until the consumer has seen it raise ``StopIteration``
    (its ``_finished`` flag). Only then does ``iter()`` start a new pass. Map-style datasets keep the stock
    behavior.
    """

    def __iter__(self):
        iterator = getattr(self, "_iterator", None)
        if (
            self._dataset_kind == _DatasetKind.Iterable
            and iterator is not None
            # StatefulDataLoader created this iterator in state_dict(); its own __iter__ hands it out.
            and not getattr(self, "_initial_iter_for_state_dict", False)
            and not iterator._finished
        ):
            return iterator
        return super().__iter__()


class _LhotseDataLoader(_ContinueIterableStreamMixin, torch.utils.data.DataLoader):
    """``torch.utils.data.DataLoader`` used for Lhotse data when ``use_stateful_dataloader=False``."""

    def _get_iterator(self):
        if self.num_workers == 0:
            return _FinishTrackingSingleProcessIter(self)
        self.check_worker_number_rationality()
        return _FinishTrackingMultiProcessingIter(self)


class _FinishTrackingIterMixin:
    """Record in ``_finished`` that the consumer saw ``StopIteration``, like torchdata's iterators do."""

    _finished = False

    def _reset(self, *args, **kwargs):
        super()._reset(*args, **kwargs)
        self._finished = False

    def __next__(self):
        try:
            return super().__next__()
        except StopIteration:
            self._finished = True
            raise


class _FinishTrackingSingleProcessIter(_FinishTrackingIterMixin, _SingleProcessDataLoaderIter):
    pass


class _FinishTrackingMultiProcessingIter(_FinishTrackingIterMixin, _MultiProcessingDataLoaderIter):
    pass
