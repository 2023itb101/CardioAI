"""Experimental offline record-level filter selection from the observed ECG."""
from dataclasses import dataclass

import numpy as np

from .preprocessing import ECGFilterEngine, validate_signal


@dataclass(frozen=True)
class FilterDecision:
    highpass_hz: float
    lowpass_hz: float
    notch_hz: int | None
    drift_fraction: float
    high_frequency_fraction: float
    mains_fraction: float


def select_filter(samples, sampling_frequency, *, allow_notch=False):
    """Select a full-record filter from fixed Welch power rules.

    These thresholds are engineering hypotheses. Selection has no clean
    reference, annotations, patient IDs, or classifier outputs.
    """
    values = validate_signal(samples)
    baseline = ECGFilterEngine(sampling_frequency)
    frequency, power = baseline.power_spectral_density(values, segment_seconds=8)
    total = float(power.sum())
    if total <= 0:
        return FilterDecision(.5, 40., None, 0., 0., 0.)
    drift = float(power[(frequency > 0) & (frequency < .5)].sum() / total)
    high = float(power[frequency >= 45].sum() / total)
    mains = None
    best = 0.
    for candidate in (50, 60):
        if frequency[-1] < candidate + 3:
            continue
        distance = np.abs(frequency - candidate)
        line_power = float(power[distance <= .5].sum())
        neighbours = float(power[(distance >= 1) & (distance <= 3)].sum())
        fraction = line_power / total
        if fraction >= .08 and line_power >= 4 * neighbours and fraction > best:
            mains, best = candidate, fraction
    if mains is not None:
        high -= best
    return FilterDecision(.75 if drift >= .30 else .5, 30. if high >= .18 else 40.,
                          mains if allow_notch else None, drift, max(0., high), best)


def filter_adaptively(samples, sampling_frequency, *, allow_notch=False):
    decision = select_filter(samples, sampling_frequency, allow_notch=allow_notch)
    engine = ECGFilterEngine(sampling_frequency, decision.highpass_hz,
                             decision.lowpass_hz, decision.notch_hz)
    return engine.filter(samples), decision
