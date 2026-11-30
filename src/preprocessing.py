"""Validated single-channel, offline zero-phase ECG filtering."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import signal


def positive_number(value, name):
    """Accept a finite, positive real scalar (but not a boolean)."""
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f"{name} must be a finite positive number.")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite positive number.")
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number.")
    return value


def validate_signal(samples, minimum_samples=2):
    """Return an independent float64 copy of a finite, real 1-D recording."""
    values = np.asarray(samples)
    if values.ndim != 1:
        raise ValueError("ECG must be a one-dimensional single-channel recording.")
    if values.dtype.kind not in "iuf":
        raise ValueError("ECG samples must be real numbers.")
    values = values.astype(np.float64, copy=True)
    if values.size < minimum_samples:
        raise ValueError(f"Recording needs at least {minimum_samples} samples.")
    if not np.all(np.isfinite(values)):
        raise ValueError("ECG samples must not contain NaN or infinity.")
    return values


@dataclass(frozen=True)
class FilterResult:
    """Filtered samples and wall-clock seconds including input validation."""

    filtered: np.ndarray
    processing_seconds: float


class ECGFilterEngine:
    """Fourth-order high/low-pass Butterworth filters, optionally with a notch.

    Defaults (0.5–40 Hz) target rhythm analysis. This is an offline research
    filter, not continuous real-time processing or a diagnostic bandwidth.
    Sampling frequency and all frequency arguments are in Hz.
    """

    def __init__(self, sampling_frequency=250.0, highpass_cutoff=0.5,
                 lowpass_cutoff=40.0, notch_frequency=None, notch_quality=30.0):
        self.sampling_frequency = positive_number(sampling_frequency, "Sampling frequency")
        self.highpass_cutoff = positive_number(highpass_cutoff, "High-pass cutoff")
        self.lowpass_cutoff = positive_number(lowpass_cutoff, "Low-pass cutoff")
        self.notch_quality = positive_number(notch_quality, "Notch quality factor")
        nyquist = self.sampling_frequency / 2
        if not 0 < self.highpass_cutoff < self.lowpass_cutoff < nyquist:
            raise ValueError("Cutoffs must satisfy 0 < high-pass < low-pass < Nyquist (fs/2).")
        self.notch_frequency = None
        if notch_frequency is not None:
            notch_frequency = positive_number(notch_frequency, "Notch frequency")
            if notch_frequency not in (50.0, 60.0) or notch_frequency >= nyquist:
                raise ValueError("Notch frequency must be 50 or 60 Hz and below Nyquist.")
            self.notch_frequency = notch_frequency

        sections = [
            signal.butter(4, self.highpass_cutoff, btype="highpass",
                          fs=self.sampling_frequency, output="sos"),
            signal.butter(4, self.lowpass_cutoff, btype="lowpass",
                          fs=self.sampling_frequency, output="sos"),
        ]
        if self.notch_frequency is not None:
            b, a = signal.iirnotch(self.notch_frequency, self.notch_quality,
                                   fs=self.sampling_frequency)
            sections.append(signal.tf2sos(b, a))
        self.sos = np.vstack(sections)
        # Match SciPy's default SOS padding formula; reject instead of silently
        # shortening padding for tiny recordings.
        zeros_at_origin = min((self.sos[:, 2] == 0).sum(), (self.sos[:, 5] == 0).sum())
        self.padlen = int(3 * (2 * len(self.sos) + 1 - zeros_at_origin))
        self.minimum_samples = self.padlen + 1

    def filter(self, samples):
        """Filter a full recording; never modify or share memory with the input.

        The minimum length only satisfies numerical padding. Recordings lasting
        several cycles of the high-pass cutoff are preferable for useful results.
        """
        start = perf_counter()
        values = validate_signal(samples, self.minimum_samples)
        filtered = signal.sosfiltfilt(self.sos, values, padlen=self.padlen)
        if not np.all(np.isfinite(filtered)):
            raise ValueError("Filtering produced non-finite values; check signal scale and parameters.")
        return FilterResult(filtered, perf_counter() - start)

    def power_spectral_density(self, samples, segment_seconds=4.0):
        """Welch one-sided PSD in amplitude-unit squared/Hz.

        Use Hann windows, 50% overlap and constant detrending; clip segment
        length to the recording. The DC offset is therefore removed for PSD.
        """
        values = validate_signal(samples)
        duration = positive_number(segment_seconds, "PSD segment duration")
        nperseg = min(len(values), max(2, int(duration * self.sampling_frequency)))
        return signal.welch(values, fs=self.sampling_frequency, window="hann",
                            nperseg=nperseg, noverlap=nperseg // 2,
                            detrend="constant", scaling="density")


def load_ecg_csv(path: str | Path, column=0, skip_header=0):
    """Read one numeric ECG column; sampling frequency is supplied to the engine.

    No missing rows are dropped or interpolated. A multi-column CSV requires an
    explicit column index (default first column). Headers require skip_header.
    """
    for value, name in ((column, "column"), (skip_header, "skip_header")):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer.")
    values = np.genfromtxt(path, delimiter=",", skip_header=skip_header,
                           usecols=(column,), ndmin=1)
    return validate_signal(values)
