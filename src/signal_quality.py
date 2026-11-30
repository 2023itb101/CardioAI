"""Simple engineering indicators and reference metrics; not clinically validated."""

import numpy as np

from .preprocessing import positive_number, validate_signal


def assess_signal_quality(samples, sampling_frequency, *, flatline_seconds=1.0,
                          flatline_tolerance=1e-6, adc_limits=None,
                          variation_threshold=8.0):
    """Report flat segments, ADC saturation and relative amplitude outliers.

    Tolerance uses the input's amplitude units. A flatline is a run of adjacent
    differences <= tolerance lasting at least flatline_seconds. Variation is
    max absolute deviation from the median / (1.4826 * median absolute deviation).
    If MAD is zero, use IQR/1.349; if both vanish, a nonzero outlier gives infinity.
    These configurable heuristics are flags, not a signal accept/reject decision.
    """
    values = validate_signal(samples)
    fs = positive_number(sampling_frequency, "Sampling frequency")
    duration = positive_number(flatline_seconds, "Flatline duration")
    threshold = positive_number(variation_threshold, "Variation threshold")
    tolerance = float(flatline_tolerance)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Flatline tolerance must be finite and non-negative.")
    longest = run = 0
    for is_flat in np.abs(np.diff(values)) <= tolerance:
        run = run + 1 if is_flat else 0
        longest = max(longest, run)
    flat_duration = longest / fs
    deviation = np.abs(values - np.median(values))
    scale = 1.4826 * float(np.median(deviation))
    if scale == 0:
        lower, upper = np.percentile(values, [25, 75])
        scale = float((upper - lower) / 1.349)
    peak = float(np.max(deviation))
    ratio = peak / scale if scale > 0 else (float("inf") if peak > 0 else 0.0)
    clipping_fraction = None
    if adc_limits is not None:
        limits = np.asarray(adc_limits, dtype=float)
        if limits.shape != (2,) or not np.all(np.isfinite(limits)) or limits[0] >= limits[1]:
            raise ValueError("ADC limits must be two finite increasing values in signal units.")
        clipping_fraction = float(np.mean((values <= limits[0]) | (values >= limits[1])))
    return {
        "flatline_detected": bool(flat_duration >= duration),
        "longest_flatline_seconds": float(flat_duration),
        "clipping_detected": None if clipping_fraction is None else clipping_fraction > 0,
        "clipping_fraction": clipping_fraction,
        "amplitude_variation_ratio": ratio,
        "excessive_amplitude_variation": bool(ratio > threshold),
    }


def reference_metrics(reference, observed):
    """SNR, RMSE and Pearson correlation against a known, aligned reference.

    SNR uses mean(reference**2) / mean((observed-reference)**2), including DC.
    No reference normalization, shift, baseline adjustment or fitting is applied.
    Constant signals have undefined Pearson correlation, returned as NaN.
    """
    reference = validate_signal(reference)
    observed = validate_signal(observed)
    if reference.shape != observed.shape:
        raise ValueError("Reference and observed signals must have the same shape.")
    error_power = float(np.mean((observed - reference) ** 2))
    reference_power = float(np.mean(reference ** 2))
    if error_power == 0:
        snr = float("inf") if reference_power > 0 else float("nan")
    elif reference_power == 0:
        snr = float("-inf")
    else:
        snr = float(10 * np.log10(reference_power / error_power))
    correlation = float("nan")
    if np.std(reference) > 0 and np.std(observed) > 0:
        correlation = float(np.corrcoef(reference, observed)[0, 1])
    return {"snr_db": snr, "rmse": float(np.sqrt(error_power)),
            "pearson_correlation": correlation}
