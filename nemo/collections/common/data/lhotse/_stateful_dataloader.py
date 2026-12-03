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
"""``StatefulDataLoader`` subclass for Lhotse data.

This module imports torchdata, so ``dataloader.py`` imports it only when ``use_stateful_dataloader=True``.
The class is at module scope so loaders, and models that hold them, can be pickled.
"""

from torchdata.stateful_dataloader import StatefulDataLoader

from nemo.collections.common.data.lhotse._iterable_stream import _ContinueIterableStreamMixin


class LhotseStatefulDataLoader(_ContinueIterableStreamMixin, StatefulDataLoader):
    """``StatefulDataLoader`` that keeps an iterable stream alive across ``iter()`` calls.

    See :class:`~nemo.collections.common.data.lhotse._iterable_stream._ContinueIterableStreamMixin`.
    ``load_state_dict()`` drops the live iterator, so the next ``iter()`` resumes from the loaded state.
    """
