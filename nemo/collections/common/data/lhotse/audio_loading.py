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

"""Shared audio-loading policy helpers for Lhotse-backed NeMo datasets."""

from copy import copy


class LhotseAudioLoadingDatasetMixin:
    """Make a dataset's ``AudioSamples`` failure policy loader-configurable.

    Lhotse returns the surviving cuts as a third value only in fault-tolerant
    mode. ``load_audio_with_cuts`` preserves that stable three-value contract
    for NeMo datasets while allowing strict mode to propagate the original
    audio-loading exception.
    """

    def with_fault_tolerant_audio_loading(self, enabled: bool):
        """Return a shallow dataset copy with an independent audio loader."""
        enabled = bool(enabled)
        dataset = copy(self)
        dataset.load_audio = copy(self.load_audio)
        dataset.load_audio.fault_tolerant = enabled
        if dataset.load_audio.ais_batch_loader is not None:
            dataset.load_audio.ais_batch_loader = copy(dataset.load_audio.ais_batch_loader)
            dataset.load_audio.ais_batch_loader.skip_failed_fetches = enabled
        return dataset

    def with_audio_loading_threads(self, threads: int):
        """Return a shallow dataset copy whose audio loader reads each batch with ``threads`` threads."""
        dataset = copy(self)
        dataset.load_audio = copy(self.load_audio)
        dataset.load_audio.num_workers = threads
        return dataset

    def load_audio_with_cuts(self, cuts):
        """Load audio and always return ``(audio, lengths, surviving_cuts)``."""
        loaded = self.load_audio(cuts)
        if self.load_audio.fault_tolerant:
            return loaded
        audio, audio_lens = loaded
        return audio, audio_lens, cuts


def configure_dataset_audio_loading(dataset, enabled: bool, threads: int = 0):
    """Apply the loader-level audio policy and thread count when the dataset exposes the protocol.

    The failure policy is skipped for datasets without the protocol. A positive ``threads`` value raises an error
    for such datasets instead, so the option never goes unused.
    """
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 0:
        raise ValueError(f"audio_loading_threads must be a non-negative integer (got {threads!r}).")
    configure = getattr(dataset, "with_fault_tolerant_audio_loading", None)
    if callable(configure):
        dataset = configure(enabled)
    if threads > 0:
        configure_threads = getattr(dataset, "with_audio_loading_threads", None)
        if not callable(configure_threads):
            raise ValueError(
                f"audio_loading_threads={threads} is not supported by {type(dataset).__name__}: "
                "the dataset must define with_audio_loading_threads (see LhotseAudioLoadingDatasetMixin)."
            )
        dataset = configure_threads(threads)
    return dataset
