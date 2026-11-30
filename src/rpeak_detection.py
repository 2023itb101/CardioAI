"""NeuroKit R-peak detection, RR summaries and one-to-one beat evaluation.

No automatic polarity selection, artifact correction, ECG cleaning or parameter
tuning is performed. This module is for an offline research prototype.
"""

from dataclasses import dataclass
from time import perf_counter

import neurokit2 as nk
import numpy as np
import wfdb

from .preprocessing import ECGFilterEngine, positive_number, validate_signal

# PhysioNet's standard *beat* annotation table, including unclassifiable and
# learning beats. Rhythm, artifact, waveform and pacemaker-spike markers are not
# beats. These symbols select event times, not labels for a classifier.
BEAT_SYMBOLS = frozenset(("N", "L", "R", "B", "A", "a", "J", "S", "V", "r",
                          "F", "e", "j", "n", "E", "/", "f", "Q", "?"))


def validate_peak_indices(peaks, sample_count=None, *, reject_duplicates=False):
    """Validate integer locations; return an independent sorted unique array."""
    values = np.asarray(peaks)
    if values.ndim != 1:
        raise ValueError("Peak indices must be one-dimensional.")
    if values.size == 0:
        return np.empty(0, dtype=np.int64)
    if values.dtype.kind not in "iu" or np.any(values < 0):
        raise ValueError("Peak indices must be non-negative integers.")
    if np.any(values > np.iinfo(np.int64).max):
        raise ValueError("Peak indices exceed the supported integer range.")
    if sample_count is not None and np.any(values >= sample_count):
        raise ValueError("Peak indices must lie inside the original recording.")
    unique = np.unique(values.astype(np.int64))
    if reject_duplicates and len(unique) != len(values):
        raise ValueError("Duplicate event indices would invalidate one-to-one counts.")
    return unique


def rr_summary(rpeaks, sampling_frequency):
    """RR in seconds/ms, and average heart rate = 60 / mean(RR seconds).

    Fewer than two unique peaks returns empty RR arrays and undefined rate
    (None). No ectopic removal, interpolation, HRV or plausibility clipping.
    """
    fs = positive_number(sampling_frequency, "Sampling frequency")
    peaks = validate_peak_indices(rpeaks)
    seconds = np.diff(peaks) / fs
    rate = float(60 / np.mean(seconds)) if len(seconds) else None
    return seconds, seconds * 1000, rate


@dataclass
class RPeakResult:
    """Locations refer to the same zero-based sample grid as processed_signal."""

    rpeaks: np.ndarray
    rr_seconds: np.ndarray
    rr_milliseconds: np.ndarray
    average_heart_rate_bpm: float | None
    processed_signal: np.ndarray
    preprocessing_applied: bool
    processing_seconds: float
    status: str


def detect_rpeaks(samples, sampling_frequency=250, *, input_kind="raw", filter_raw=False):
    """Call ecg_peaks(method='neurokit', correct_artifacts=False) exactly once.

    Default: detect directly, with NO cleaning. For raw input, filter_raw=True
    applies ECGFilterEngine once (default 0.5–40 Hz, no notch). Already filtered
    input must use input_kind='filtered'; filter_raw=True then raises an error.
    Internal detector gradient smoothing is part of detection, not a second
    call to ECG cleaning. Raw detection is an experimental uncleaned baseline.
    """
    start = perf_counter()
    fs = positive_number(sampling_frequency, "Sampling frequency")
    if int(np.rint(0.1 * fs)) < 1:
        raise ValueError("Sampling frequency is too low for NeuroKit's 100 ms smoothing window.")
    if input_kind not in ("raw", "filtered") or not isinstance(filter_raw, bool):
        raise ValueError("Use input_kind='raw'/'filtered' and a boolean filter_raw.")
    if input_kind == "filtered" and filter_raw:
        raise ValueError("Already filtered input must not be preprocessed twice.")
    values = validate_signal(samples)
    if filter_raw:
        values = ECGFilterEngine(fs).filter(values).filtered
    peaks = np.empty(0, dtype=np.int64)
    if len(values) < max(2, int(np.rint(0.75 * fs))):
        status = "insufficient_samples"
    elif np.ptp(values) == 0:
        status = "no_peaks"
    else:
        _, info = nk.ecg_peaks(values, sampling_rate=fs, method="neurokit", correct_artifacts=False)
        peaks = validate_peak_indices(info["ECG_R_Peaks"], len(values))
        status = "ok" if len(peaks) >= 2 else ("insufficient_peaks" if len(peaks) else "no_peaks")
    seconds, milliseconds, rate = rr_summary(peaks, fs)
    return RPeakResult(peaks, seconds, milliseconds, rate, values, filter_raw,
                       perf_counter() - start, status)


def load_beat_annotations(record_path, sample_count):
    """Load local WFDB atr events; retain only PhysioNet standard beat symbols.

    Reject duplicate/out-of-range beat locations rather than silently dropping
    errors. Returns beat indices and a compact selection audit (no raw ECG).
    """
    if isinstance(sample_count, bool) or not isinstance(sample_count, (int, np.integer)) or sample_count < 2:
        raise ValueError("Sample count must be an integer >= 2.")
    annotation = wfdb.rdann(str(record_path), "atr")
    if len(annotation.sample) != len(annotation.symbol):
        raise ValueError("Annotation samples and symbols have different lengths.")
    keep = np.array([symbol in BEAT_SYMBOLS for symbol in annotation.symbol], dtype=bool)
    peaks = validate_peak_indices(annotation.sample[keep], sample_count, reject_duplicates=True)
    symbols, counts = np.unique(np.asarray(annotation.symbol)[keep], return_counts=True)
    return peaks, {"annotation_file": str(record_path) + ".atr",
                   "total_annotations": len(annotation.sample), "selected_beats": len(peaks),
                   "excluded_nonbeats": int((~keep).sum()),
                   "selected_symbol_counts": {str(symbol): int(count) for symbol, count in zip(symbols, counts)}}


@dataclass
class PeakMatches:
    """Matched sample pairs and unmatched samples; signed error = detected-expert."""

    matched_reference: np.ndarray
    matched_detected: np.ndarray
    unmatched_reference: np.ndarray
    unmatched_detected: np.ndarray
    timing_errors_ms: np.ndarray


def match_rpeaks(reference_peaks, detected_peaks, sampling_frequency, tolerance_ms=150):
    """Linear chronological one-to-one matching, inclusive temporal tolerance.

    Match the earliest feasible pair, otherwise discard the event that is too
    early. This maximizes the number of matches for sorted point events with a
    fixed tolerance. It does not minimize total timing error or reuse events.
    Duplicate inputs are rejected so they cannot disappear from FP/FN counts.
    """
    fs = positive_number(sampling_frequency, "Sampling frequency")
    tolerance = positive_number(tolerance_ms, "Matching tolerance") * fs / 1000
    reference = validate_peak_indices(reference_peaks, reject_duplicates=True)
    detected = validate_peak_indices(detected_peaks, reject_duplicates=True)
    matched_r, matched_d, missing, extra = [], [], [], []
    ri = di = 0
    while ri < len(reference) and di < len(detected):
        difference = int(detected[di]) - int(reference[ri])
        if abs(difference) <= tolerance + 1e-12:
            matched_r.append(reference[ri])
            matched_d.append(detected[di])
            ri += 1
            di += 1
        elif difference < 0:
            extra.append(detected[di])
            di += 1
        else:
            missing.append(reference[ri])
            ri += 1
    missing.extend(reference[ri:])
    extra.extend(detected[di:])
    matched_r = np.asarray(matched_r, dtype=np.int64)
    matched_d = np.asarray(matched_d, dtype=np.int64)
    return PeakMatches(matched_r, matched_d, np.asarray(missing, dtype=np.int64),
                       np.asarray(extra, dtype=np.int64), (matched_d - matched_r) / fs * 1000)


def match_metrics(matches):
    """Event metrics, with zero precision/recall/F1 for zero denominators.

    No matched detections: timing statistics are None. No true-negative count
    is defined because this is point-event detection, not sample classification.
    """
    tp = len(matches.matched_reference)
    fp, fn = len(matches.unmatched_detected), len(matches.unmatched_reference)
    errors = matches.timing_errors_ms
    return {"true_positives": tp, "false_positives": fp, "false_negatives": fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1_score": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "mean_signed_error_ms": float(np.mean(errors)) if tp else None,
            "mean_absolute_error_ms": float(np.mean(np.abs(errors))) if tp else None,
            "median_absolute_error_ms": float(np.median(np.abs(errors))) if tp else None,
            "timing_rmse_ms": float(np.sqrt(np.mean(errors ** 2))) if tp else None,
            "p95_absolute_error_ms": float(np.percentile(np.abs(errors), 95)) if tp else None}
