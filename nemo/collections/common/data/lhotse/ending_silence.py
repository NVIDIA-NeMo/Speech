# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recording-adaptive energy checks for the end of single-turn audio."""

from dataclasses import dataclass
from numbers import Real
from typing import Mapping

import numpy as np
from lhotse.audio import AudioLoadingError, DurationMismatchError, Recording
from lhotse.cut import Cut
from scipy.signal import lfilter

from nemo.utils import logging


@dataclass(frozen=True)
class EndingSilenceResult:
    """Decision, seconds and dBFS levels measured after DC removal."""

    keep: bool
    reason: str
    trailing_silence: float = 0.0
    speech_duration: float = 0.0
    speech_db: float = -120.0
    background_db: float = -120.0
    silence_threshold_db: float = -120.0
    endpoint_rms_db: float = -120.0
    required_silence: float = 0.0
    dc_offset: float = 0.0


@dataclass(frozen=True)
class EndingSilenceFeatures:
    """DC-corrected energy reusable across offline parameter sweeps."""

    frame_length: float
    frame_ends: np.ndarray
    energy_db: np.ndarray
    fine_ends: np.ndarray
    fine_power: np.ndarray
    envelope_db: np.ndarray
    dc_offset: float


@dataclass
class EndingSilenceFilter:
    """Require a contiguous quiet ending using one recording-adaptive limit.

    Remove slowly varying DC, estimate speech over the whole cut and background
    from the quietest recent continuous 50 ms, then measure the final quiet run
    against that noise-based limit. The envelope retains 1 ms bursts and uses
    short RMS smoothing. A deep-quiet endpoint may need less quiet time.

    No periodicity or special transient exceptions are used. Non-audio examples
    pass through. The returned waveform is never edited. These acoustic checks
    do not establish transcript correctness or sentence completeness.
    """

    min_silence_duration: float = 0.07
    short_silence_duration: float = 0.02
    min_speech_duration: float = 0.1  # global activity, never a recent-window quota
    min_speech_drop_db: float = 20.0
    frame_length: float = 0.005
    background_lookback: float = 2.0
    endpoint_noise_margin_db: float = 28.0
    quiet_level_db: float = -55.0
    deep_quiet_drop_db: float = 40.0
    fault_tolerant_audio_loading: bool = True
    recording_field: str = "recording"

    def __post_init__(self):
        if not isinstance(self.recording_field, str) or not self.recording_field.strip():
            raise ValueError("ending_silence_filter.recording_field must be a non-empty recording field name.")
        for name in (
            "min_silence_duration",
            "short_silence_duration",
            "min_speech_duration",
            "min_speech_drop_db",
            "frame_length",
            "background_lookback",
            "deep_quiet_drop_db",
        ):
            _validate_number(name, getattr(self, name), positive=True)
        _validate_number("endpoint_noise_margin_db", self.endpoint_noise_margin_db, positive=False)
        if (
            isinstance(self.quiet_level_db, bool)
            or not isinstance(self.quiet_level_db, Real)
            or not np.isfinite(self.quiet_level_db)
            or self.quiet_level_db > 0
        ):
            raise ValueError("ending_silence_filter.quiet_level_db must be finite and at most zero.")
        if self.short_silence_duration > self.min_silence_duration:
            raise ValueError("ending_silence_filter.short_silence_duration must not exceed min_silence_duration.")
        if self.frame_length > min(self.min_silence_duration, self.min_speech_duration):
            raise ValueError("ending_silence_filter.frame_length must not exceed either minimum duration.")
        if self.background_lookback < 0.05:
            raise ValueError("ending_silence_filter.background_lookback must be at least 0.05 seconds.")
        if self.deep_quiet_drop_db <= 10:
            raise ValueError("ending_silence_filter.deep_quiet_drop_db must exceed 10 dB.")

    @classmethod
    def from_config(cls, config: Mapping, *, fault_tolerant_audio_loading: bool = True):
        """Build from the dataset mapping with the loader-wide failure policy."""
        if not isinstance(config, Mapping):
            raise ValueError("ending_silence_filter must be a mapping of parameters, or null to disable it.")
        options = dict(config)
        for name in (
            "speech_lookback",
            "periodicity_threshold",
            "max_transient_duration",
            "background_margin_db",
            "max_speech_drop_db",
        ):
            if name in options:
                options.pop(name)
                logging.warning("ending_silence_filter.%s is ignored by the simplified energy filter.", name)
        options["fault_tolerant_audio_loading"] = fault_tolerant_audio_loading
        return cls(**options)

    def __call__(self, example) -> bool:
        if not isinstance(example, Cut):
            return True
        try:
            if self.recording_field == "recording":
                audio, sampling_rate = example.load_audio(), example.sampling_rate
            else:
                recording = getattr(example, self.recording_field, None)
                if not isinstance(recording, Recording):
                    raise ValueError(
                        f"ending_silence_filter.recording_field={self.recording_field!r} must refer to a "
                        f"Recording on cut {example.id!r}."
                    )
                audio, sampling_rate = example.load_custom(self.recording_field), recording.sampling_rate
        except (AudioLoadingError, DurationMismatchError):
            if not self.fault_tolerant_audio_loading:
                raise
            logging.warning("Ending-silence filter: dropping unreadable cut %s.", example.id)
            return False
        return self.analyze(audio, sampling_rate).keep

    def analyze(self, audio: np.ndarray, sampling_rate: int) -> EndingSilenceResult:
        """Analyze an unmodified (samples,) or (channels, samples) waveform."""
        audio = np.asarray(audio)
        if audio.ndim not in (1, 2) or audio.size == 0 or not np.isfinite(audio).all():
            return EndingSilenceResult(False, "invalid_audio")
        return self.analyze_features(self.extract_features(audio, sampling_rate))

    def extract_features(self, audio: np.ndarray, sampling_rate: int) -> EndingSilenceFeatures:
        """Extract DC-corrected energies without changing the source waveform."""
        audio = np.asarray(audio)
        if audio.ndim not in (1, 2) or audio.size == 0 or not np.isfinite(audio).all():
            raise ValueError("Cannot extract endpoint features from invalid audio.")
        audio = np.atleast_2d(audio).astype(np.float64)
        offset = float(np.abs(audio.mean(axis=-1)).max())
        corrected = dc_block(audio, sampling_rate)
        ends, energy = frame_energy(corrected, sampling_rate, self.frame_length)
        fine_ends, fine_db = frame_energy(corrected, sampling_rate, 0.001)
        fine_power = 10 ** (fine_db / 10)
        return EndingSilenceFeatures(
            frame_length=self.frame_length,
            frame_ends=ends,
            energy_db=energy,
            fine_ends=fine_ends,
            fine_power=fine_power,
            envelope_db=energy_envelope(fine_power, self.frame_length),
            dc_offset=offset,
        )

    def analyze_features(self, features: EndingSilenceFeatures) -> EndingSilenceResult:
        """Apply the same quiet threshold to the entire final energy envelope."""
        if not np.isclose(features.frame_length, self.frame_length, rtol=0, atol=1e-12):
            raise ValueError("Cached ending-silence features use a different frame_length.")
        ends, energy = features.frame_ends, features.energy_db
        duration = float(ends[-1])
        if duration + 1e-9 < self.min_speech_duration + self.short_silence_duration:
            return EndingSilenceResult(False, "too_short", dc_offset=features.dc_offset)
        loud_frames = min(len(energy), max(1, round(1.0 / self.frame_length)))
        loudest_second = np.partition(energy, len(energy) - loud_frames)[-loud_frames:]
        speech = float(np.percentile(loudest_second, 90))
        speech_duration = float(np.diff(np.r_[0.0, ends])[energy >= speech - 10.0].sum())
        recent = features.fine_power[features.fine_ends >= duration - self.background_lookback]
        window = min(len(recent), 50)
        background = _power_db(np.convolve(recent, np.ones(window) / window, mode="valid").min())
        # Avoid letting digital zeros force an arbitrarily low noise limit.
        quiet_limit = min(self.quiet_level_db, speech - (self.deep_quiet_drop_db - 10.0))
        threshold = min(speech - self.min_speech_drop_db, max(background + self.endpoint_noise_margin_db, quiet_limit))
        active = np.flatnonzero(features.envelope_db > threshold)
        trailing = duration - float(features.fine_ends[active[-1]]) if active.size else duration
        endpoint = float(features.envelope_db[features.fine_ends > duration - 0.01 + 1e-9].max())
        # 70 ms at <=30 dB contrast, decreasing linearly to 20 ms at >=40 dB.
        quiet_fraction = np.clip((speech - endpoint - (self.deep_quiet_drop_db - 10.0)) / 10.0, 0.0, 1.0)
        required = float(
            self.min_silence_duration - quiet_fraction * (self.min_silence_duration - self.short_silence_duration)
        )
        measurements = dict(
            trailing_silence=trailing,
            speech_duration=speech_duration,
            speech_db=speech,
            background_db=background,
            silence_threshold_db=threshold,
            endpoint_rms_db=endpoint,
            required_silence=required,
            dc_offset=features.dc_offset,
        )
        if speech <= -119.0 or speech_duration + 1e-9 < self.min_speech_duration:
            return EndingSilenceResult(False, "no_speech", **measurements)
        if trailing + 1e-9 < required:
            reason = "active_endpoint" if trailing < 1e-9 else "insufficient_trailing_silence"
            return EndingSilenceResult(False, reason, **measurements)
        return EndingSilenceResult(True, "speech_to_silence", **measurements)


def dc_block(audio: np.ndarray, sampling_rate: int):
    """Remove a running mean with a 20 Hz DC blocker, initialized at the first sample."""
    if sampling_rate <= 0:
        raise ValueError("sampling_rate must be positive.")
    audio = np.atleast_2d(audio).astype(np.float64)
    pole = np.exp(-2 * np.pi * 20 / sampling_rate)
    return lfilter([1.0, -1.0], [1.0, -pole], audio, axis=-1, zi=-audio[:, :1])[0]


def frame_energy(audio: np.ndarray, sampling_rate: int, frame_length: float = 0.005):
    """Unpadded RMS dBFS frames aligned to the end; use the loudest channel.

    The first frame may be short. Boundaries are rounded independently so
    fractional sample sizes (e.g. 220.5 samples at 22050 Hz) do not drift.
    """
    if sampling_rate <= 0:
        raise ValueError("sampling_rate must be positive.")
    audio = np.atleast_2d(audio).astype(np.float64)
    size = max(1.0, frame_length * sampling_rate)
    samples = audio.shape[-1]
    ends = np.rint(samples - np.arange(int(np.ceil(samples / size))) * size).astype(np.int64)
    ends = ends[ends > 0][::-1]
    starts = np.r_[0, ends[:-1]]
    power = np.add.reduceat(np.square(audio), starts, axis=-1) / (ends - starts)
    return ends / sampling_rate, 10.0 * np.log10(np.maximum(power.max(axis=0), 1e-12))


def energy_envelope(fine_power: np.ndarray, frame_length: float):
    """Short RMS smoothing on 1 ms powers; preserve bursts above that average."""
    window = max(1, round(frame_length / 0.001))
    average = np.convolve(fine_power, np.ones(window), mode="full")[: len(fine_power)]
    average /= np.minimum(np.arange(1, len(fine_power) + 1), window)
    return 10 * np.log10(np.maximum(np.maximum(fine_power, average), 1e-12))


def _power_db(power):
    return float(10.0 * np.log10(max(float(power), 1e-12)))


def _validate_number(name, value, *, positive):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or (value <= 0 if positive else value < 0)
    ):
        requirement = "positive" if positive else "nonnegative"
        raise ValueError(f"ending_silence_filter.{name} must be finite and {requirement}, got {value!r}.")
