"""Recording-level RR variability, with explicit caller-validated NN support."""

import numpy as np

from .preprocessing import positive_number
from .rpeak_detection import rr_summary
from .feature_extraction import ordered_peaks


def boolean_mask(mask, length, name):
    """Require genuine booleans so integer labels cannot silently become validity."""
    if mask is None:
        return np.ones(length, dtype=bool)
    values = np.asarray(mask)
    if values.shape != (length,) or values.dtype.kind != "b":
        raise ValueError(f"{name} must be a boolean array with one element per original interval.")
    return values.copy()


def calculate_hrv(rr_intervals_ms, *, recording_duration_seconds=None, valid_mask=None,
                  validated_nn_mask=None, minimum_duration_seconds=300):
    """Descriptive interval statistics, never clinical HRV conclusions.

    NaN intervals remain gaps; infinity and non-positive finite intervals are
    invalid. Optional validity and validated-NN masks refer to the ORIGINAL
    interval sequence. Successive differences require both adjacent entries to
    be accepted: rejected/missing/abnormal intervals are never bridged.

    With no validated_nn_mask: report SDRR and pRR50; SDNN/pNN50 remain NaN.
    Supplying a validated_nn_mask is the caller's explicit assertion that its
    True entries are normal-to-normal intervals, not an automatic classifier.
    The default 300 s duration check is a research reporting flag, not a clinical
    validity test; computable short-record values are retained but flagged.
    """
    intervals = np.asarray(rr_intervals_ms)
    if intervals.ndim != 1 or intervals.dtype.kind not in "iuf":
        raise ValueError("RR intervals must be a real one-dimensional numeric array in ms.")
    intervals = intervals.astype(float, copy=True)
    if np.isinf(intervals).any() or np.any(intervals[np.isfinite(intervals)] <= 0):
        raise ValueError("Finite RR intervals must be positive; infinity is invalid. Use NaN for missing intervals.")
    minimum = positive_number(minimum_duration_seconds, "Minimum reporting duration")
    duration = None if recording_duration_seconds is None else positive_number(recording_duration_seconds, "Recording duration")
    if duration is not None and np.nansum(intervals) / 1000 > duration + 1e-9:
        raise ValueError("Recording duration cannot be shorter than its known RR intervals.")
    valid = np.isfinite(intervals) & boolean_mask(valid_mask, len(intervals), "Validity mask")
    kind = "NN_caller_validated" if validated_nn_mask is not None else "RR_unvalidated"
    if validated_nn_mask is not None:
        valid &= boolean_mask(validated_nn_mask, len(intervals), "Validated NN mask")
    accepted = intervals[valid]
    # Do NOT call np.diff(accepted): that would bridge rejected intervals.
    adjacent = valid[:-1] & valid[1:]
    differences = np.diff(intervals)[adjacent]
    mean = float(np.mean(accepted)) if len(accepted) else np.nan
    sd = float(np.std(accepted, ddof=1)) if len(accepted) >= 2 else np.nan
    rmssd = float(np.sqrt(np.mean(differences ** 2))) if len(differences) else np.nan
    # Subtracting quantized RR values can produce 50.0000000000001 ms for an
    # exact 50 ms grid difference. A tiny numerical tolerance preserves the
    # strict >50 ms definition; this is not physiological threshold tuning.
    p50 = float(100 * np.mean(np.abs(differences) > 50 + 1e-9)) if len(differences) else np.nan
    longest = current = 0.0
    for interval, keep in zip(intervals, valid):
        current = current + interval / 1000 if keep else 0.0
        longest = max(longest, current)
    return {
        "interval_kind": kind, "original_interval_count": len(intervals),
        "accepted_interval_count": len(accepted), "rejected_or_missing_interval_count": int((~valid).sum()),
        "successive_difference_count": len(differences), "mean_rr_ms": mean,
        "average_heart_rate_bpm": 60000 / mean if mean > 0 else np.nan,
        "sdrr_ms": sd if validated_nn_mask is None else np.nan,
        "sdnn_ms": sd if validated_nn_mask is not None else np.nan,
        "rmssd_ms": rmssd,
        "prr50_percent": p50 if validated_nn_mask is None else np.nan,
        "pnn50_percent": p50 if validated_nn_mask is not None else np.nan,
        "recording_duration_seconds": duration,
        "minimum_duration_seconds": minimum,
        "recording_duration_sufficient": None if duration is None else bool(duration >= minimum),
        "accepted_interval_duration_seconds": float(np.sum(accepted) / 1000),
        "longest_contiguous_accepted_seconds": float(longest),
        "contiguous_duration_sufficient": bool(longest >= minimum),
        "status": "insufficient_intervals" if len(accepted) < 2 else (
            "no_adjacent_accepted_intervals" if not len(differences) else "computed_descriptive_only"),
    }


def hrv_from_rpeaks(rpeaks, sampling_frequency, **kwargs):
    """Use full-record detected peaks; no interval interpolation or beat removal.

    Pass recording_duration_seconds for duration reporting. Masks, if supplied,
    must match len(rpeaks)-1 before any rejection. No NN assumption is inferred
    from a regular-looking RR sequence.
    """
    peaks = ordered_peaks(rpeaks)
    _, milliseconds, _ = rr_summary(peaks, sampling_frequency)
    return calculate_hrv(milliseconds, **kwargs)


def hrv_definitions():
    """Units and naming conventions for recording-level measurements."""
    definitions = [
        ("mean_rr_ms", "ms", "Mean accepted intervals, interpreted using interval_kind (RR or caller-validated NN)."),
        ("average_heart_rate_bpm", "beats/min", "60000 / mean accepted interval in ms."),
        ("sdrr_ms", "ms", "Sample SD (ddof=1) of unvalidated RR intervals; missing in NN mode."),
        ("sdnn_ms", "ms", "Sample SD (ddof=1) of caller-validated NN intervals; missing in unvalidated RR mode."),
        ("rmssd_ms", "ms", "RMS of differences between originally adjacent accepted intervals; RR or NN according to interval_kind."),
        ("prr50_percent", "%", "Percentage of eligible originally adjacent RR differences exceeding 50 ms; 1e-9 ms roundoff tolerance."),
        ("pnn50_percent", "%", "Percentage of eligible originally adjacent caller-validated NN differences exceeding 50 ms; missing in RR mode; 1e-9 ms roundoff tolerance."),
    ]
    return [{"column": name, "units": unit, "definition": meaning} for name, unit, meaning in definitions]
