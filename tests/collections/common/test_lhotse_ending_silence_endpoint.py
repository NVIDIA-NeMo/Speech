# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Endpoint regressions from the RE-USE listening review."""

import numpy as np
import pytest

from nemo.collections.common.data.lhotse.ending_silence import EndingSilenceFilter


SR = 16000


def tone(duration, amplitude=0.2, frequency=200):
    return amplitude * np.sin(2 * np.pi * frequency * np.arange(round(duration * SR)) / SR)


def reviewed_filter():
    return EndingSilenceFilter()


def test_speech_can_precede_a_long_pause_and_breath():
    rng = np.random.default_rng(42)
    audio = np.r_[tone(0.3), rng.normal(0, 0.004, SR), rng.normal(0, 0.04, SR // 10), np.zeros(SR // 5)]
    assert reviewed_filter().analyze(audio, SR).keep


def test_long_silence_does_not_dilute_the_speech_reference():
    assert reviewed_filter().analyze(np.r_[tone(0.3), np.zeros(10 * SR)], SR).keep


@pytest.mark.parametrize("quiet", [0.05, 0.07])
def test_deep_quiet_allows_shorter_ending(quiet):
    assert reviewed_filter().analyze(np.r_[tone(2), np.zeros(round(quiet * SR))], SR).keep


def test_quiet_voiced_restart_below_coarse_rms_threshold_is_rejected():
    audio = np.r_[tone(2), np.zeros(round(SR * 0.15)), tone(0.04, amplitude=0.02)]
    assert not reviewed_filter().analyze(audio, SR).keep


def test_millisecond_restart_is_not_diluted_into_a_quiet_frame():
    rng = np.random.default_rng(42)
    audio = np.r_[tone(2), np.zeros(round(SR * 0.15)), rng.normal(0, 0.05, 16)]
    assert not reviewed_filter().analyze(audio, SR).keep


@pytest.mark.parametrize("amplitude,keep", [(0.0015, True), (0.015, False)])
def test_submillisecond_activity_is_measured_but_very_low_noise_is_allowed(amplitude, keep):
    audio = np.r_[tone(2), np.zeros(round(SR * 0.15)), np.full(8, amplitude)]
    assert reviewed_filter().analyze(audio, SR).keep == keep


def test_unvoiced_tail_is_compared_to_the_recordings_quiet_floor():
    rng = np.random.default_rng(42)
    audio = np.r_[tone(2), np.zeros(round(SR * 0.15)), rng.normal(0, 0.004, SR // 10)]
    assert not reviewed_filter().analyze(audio, SR).keep


def test_low_stationary_background_and_inaudible_hum_are_allowed():
    rng = np.random.default_rng(42)
    audio = np.r_[tone(1), np.zeros(round(SR * 0.15))]
    audio += rng.normal(0, 0.0001, len(audio)) + tone(len(audio) / SR, amplitude=0.0001, frequency=100)
    assert reviewed_filter().analyze(audio, SR).keep


def test_stereo_periodicity_and_level_are_checked_on_the_same_channel():
    rng = np.random.default_rng(42)
    primary = np.r_[tone(1), np.zeros(round(SR * 0.15))]
    primary += rng.normal(0, 0.002, len(primary))
    inaudible_tone = tone(len(primary) / SR, amplitude=0.00001)
    assert reviewed_filter().analyze(np.stack([primary, inaudible_tone]), SR).keep


def test_tiny_fading_transient_uses_the_same_energy_rule_as_other_endings():
    rng = np.random.default_rng(42)
    audio = np.r_[tone(1), rng.normal(0, 0.0001, SR // 2)]
    burst = rng.normal(0, 0.03, 48) * np.hanning(48)
    audio[-64:-16] += burst
    assert not reviewed_filter().analyze(audio, SR).keep


def test_fading_transient_does_not_excuse_persistent_endpoint_noise():
    rng = np.random.default_rng(42)
    audio = np.r_[tone(2), np.zeros(round(SR * 0.08)), rng.normal(0, 0.003, round(SR * 0.12))]
    audio[-64:-16] += rng.normal(0, 0.03, 48) * np.hanning(48)
    assert not reviewed_filter().analyze(audio, SR).keep


def test_constant_offset_is_removed_before_estimating_speech_and_background():
    audio = np.r_[tone(1, amplitude=0.02), np.zeros(round(SR * 0.15))] + 0.025
    assert reviewed_filter().analyze(audio, SR).keep


def test_running_offset_is_removed_without_editing_input_audio():
    audio = np.r_[tone(1, amplitude=0.02), np.zeros(round(SR * 0.15))]
    audio += 0.02 + 0.005 * np.sin(2 * np.pi * 0.5 * np.arange(len(audio)) / SR)
    original = audio.copy()
    assert reviewed_filter().analyze(audio, SR).keep
    np.testing.assert_array_equal(audio, original)


def test_deep_quiet_can_be_shorter_than_fifty_milliseconds():
    assert reviewed_filter().analyze(np.r_[tone(1), np.zeros(round(SR * 0.04))], SR).keep


def test_low_stationary_background_tone_is_judged_by_energy():
    audio = np.r_[tone(1), np.zeros(round(SR * 0.15))]
    audio += tone(len(audio) / SR, amplitude=0.001, frequency=100)
    assert reviewed_filter().analyze(audio, SR).keep
