"""Fixed-duration heartbeat extraction without moving the ECG sample grid."""

from dataclasses import dataclass

import numpy as np

from .preprocessing import positive_number, validate_signal
from .rpeak_detection import validate_peak_indices


@dataclass
class HeartbeatSegments:
    """Copied windows, retained peak locations and original start/stop samples."""

    heartbeats: np.ndarray
    rpeaks: np.ndarray
    start_samples: np.ndarray
    stop_samples: np.ndarray
    relative_time_seconds: np.ndarray
    pre_samples: int
    post_samples: int
    skipped_boundary_count: int


def segment_heartbeats(samples, rpeaks, sampling_frequency=250, *, pre_ms=200, post_ms=400):
    """Copy windows [peak-pre, peak+post), skipping incomplete boundaries.

    Durations are rounded to the nearest sample, half upward. The R peak lies
    at column pre_samples, with total width pre_samples + post_samples; the
    exact right endpoint is excluded. Windows may overlap. No padding,
    interpolation, normalization, stretching or physiological labelling occurs.
    """
    values = validate_signal(samples)
    fs = positive_number(sampling_frequency, "Sampling frequency")
    pre = int(np.floor(positive_number(pre_ms, "Pre-peak duration") * fs / 1000 + 0.5))
    post = int(np.floor(positive_number(post_ms, "Post-peak duration") * fs / 1000 + 0.5))
    if pre < 1 or post < 1:
        raise ValueError("Both window durations must round to at least one sample.")
    peaks = validate_peak_indices(rpeaks, len(values))
    complete = (peaks >= pre) & (peaks + post <= len(values))
    retained = peaks[complete]
    starts, stops = retained - pre, retained + post
    width = pre + post
    if len(retained):
        heartbeats = np.stack([values[start:stop] for start, stop in zip(starts, stops)])
    else:
        heartbeats = np.empty((0, width), dtype=float)
    return HeartbeatSegments(heartbeats, retained, starts, stops,
                             np.arange(-pre, post) / fs, pre, post, int((~complete).sum()))
