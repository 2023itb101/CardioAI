"""Traceable offline heartbeat features; no labels, imputation or model fitting."""

import numpy as np
import pandas as pd

from .preprocessing import positive_number, validate_signal
from .rpeak_detection import validate_peak_indices
from .segmentation import HeartbeatSegments, segment_heartbeats

TEMPORAL_FEATURE_COLUMNS = (
    "previous_rr_ms", "next_rr_ms", "previous_next_rr_ratio", "local_mean_rr_ms",
    "local_std_rr_ms", "rr_deviation_ms", "local_heart_rate_bpm",
)
MORPHOLOGY_FEATURE_COLUMNS = (
    "r_amplitude", "amplitude_max", "amplitude_min", "amplitude_peak_to_peak",
    "amplitude_mean", "amplitude_median", "amplitude_std", "amplitude_variance",
    "energy", "rms", "skewness", "kurtosis_excess", "qrs_region_energy",
    "qrs_to_total_energy_ratio",
)
FEATURE_COLUMNS = TEMPORAL_FEATURE_COLUMNS + MORPHOLOGY_FEATURE_COLUMNS
METADATA_COLUMNS = (
    "recording_id", "signal_channel", "rpeak_sample", "rpeak_time_seconds",
    "sampling_frequency_hz", "amplitude_unit", "segment_start_sample",
    "segment_stop_sample", "local_rr_count", "qrs_region_complete",
)


def ordered_peaks(rpeaks, sample_count=None):
    """Reject reordering/duplicates, which could silently misalign feature rows."""
    peaks = validate_peak_indices(rpeaks, sample_count, reject_duplicates=True)
    if not np.array_equal(peaks, np.asarray(rpeaks)):
        raise ValueError("R peaks must already be sorted in strictly increasing order.")
    return peaks


def nonnegative_integer(value, name):
    """Validate a context count without coercing floats or booleans."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return int(value)


def temporal_features(rpeaks, sampling_frequency, *, intervals_before=5,
                      intervals_after=5, minimum_local_intervals=2):
    """Features indexed by every original peak, before boundary windows are skipped.

    RR[j] spans peaks j and j+1. At peak i, context is
    RR[max(0,i-before):min(len(RR),i+after)]. Boundary context is truncated,
    not padded. Local SD uses ddof=1 and needs at least two intervals. Deviation
    is previous RR minus local mean. Missing neighbours remain NaN.
    """
    fs = positive_number(sampling_frequency, "Sampling frequency")
    peaks = ordered_peaks(rpeaks)
    before = nonnegative_integer(intervals_before, "Intervals before")
    after = nonnegative_integer(intervals_after, "Intervals after")
    minimum = nonnegative_integer(minimum_local_intervals, "Minimum local intervals")
    if before + after == 0 or minimum < 1:
        raise ValueError("Use a nonempty local window and minimum_local_intervals >= 1.")
    rr = np.diff(peaks) / fs * 1000
    rows = []
    for i in range(len(peaks)):
        previous = float(rr[i - 1]) if i > 0 else np.nan
        following = float(rr[i]) if i < len(rr) else np.nan
        local = rr[max(0, i - before):min(len(rr), i + after)]
        mean = float(np.mean(local)) if len(local) >= minimum else np.nan
        std = float(np.std(local, ddof=1)) if len(local) >= max(2, minimum) else np.nan
        rows.append({"previous_rr_ms": previous, "next_rr_ms": following,
                     "previous_next_rr_ratio": previous / following if following > 0 else np.nan,
                     "local_mean_rr_ms": mean, "local_std_rr_ms": std,
                     "rr_deviation_ms": previous - mean,
                     "local_heart_rate_bpm": 60000 / mean if mean > 0 else np.nan,
                     "local_rr_count": len(local)})
    return pd.DataFrame(rows, index=pd.Index(peaks, name="rpeak_sample"),
                        columns=[*TEMPORAL_FEATURE_COLUMNS, "local_rr_count"])


def duration_samples(milliseconds, fs, name):
    """Nearest sample, half upward, matching the segmentation convention."""
    count = positive_number(milliseconds, name) * fs / 1000
    if not np.isfinite(count):
        raise ValueError(f"{name} is too large.")
    count = int(np.floor(count + 0.5))
    if count < 1:
        raise ValueError(f"{name} must round to at least one sample.")
    return count


def heartbeat_features(heartbeat, rpeak_offset, sampling_frequency, *, qrs_pre_ms=50, qrs_post_ms=50):
    """Population sample moments and discrete energy in original amplitude units.

    QRS region is a fixed [R-50 ms,R+50 ms) default, not a measured duration.
    Incomplete QRS regions yield NaN energy/ratio, never a clipped substitute.
    Constant segments have undefined skewness/kurtosis; zero energy gives NaN
    ratio. No centering of amplitude/energy, scaling or missing-sample omission.
    """
    values = validate_signal(heartbeat)
    fs = positive_number(sampling_frequency, "Sampling frequency")
    offset = nonnegative_integer(rpeak_offset, "R-peak offset")
    if offset >= len(values):
        raise ValueError("R-peak offset must be inside the segment.")
    pre = duration_samples(qrs_pre_ms, fs, "QRS pre-window")
    post = duration_samples(qrs_post_ms, fs, "QRS post-window")
    complete = offset >= pre and offset + post <= len(values)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            mean = float(np.mean(values))
            # Exact constant samples can still have a rounded mean (e.g. 0.1).
            # Treat their variance as zero rather than amplifying roundoff into
            # a spurious standardized skewness/kurtosis.
            variance = 0.0 if np.all(values == values[0]) else float(np.mean((values - mean) ** 2))
            std = float(np.sqrt(variance))
            if std > 0:
                standardized = (values - mean) / std
                skewness = float(np.mean(standardized ** 3))
                kurtosis = float(np.mean(standardized ** 4) - 3)
            else:
                skewness = kurtosis = np.nan
            energy = float(np.sum(values ** 2))
            qrs_energy = float(np.sum(values[offset - pre:offset + post] ** 2)) if complete else np.nan
            features = {"r_amplitude": float(values[offset]), "amplitude_max": float(np.max(values)),
                        "amplitude_min": float(np.min(values)), "amplitude_peak_to_peak": float(np.ptp(values)),
                        "amplitude_mean": mean, "amplitude_median": float(np.median(values)),
                        "amplitude_std": std, "amplitude_variance": variance, "energy": energy,
                        "rms": float(np.sqrt(energy / len(values))), "skewness": skewness,
                        "kurtosis_excess": kurtosis, "qrs_region_energy": qrs_energy,
                        "qrs_to_total_energy_ratio": qrs_energy / energy if energy > 0 else np.nan}
    except FloatingPointError as error:
        raise ValueError("Amplitude scale is too large for finite feature calculations.") from error
    return features


def extract_heartbeat_features(ecg_samples, sampling_frequency, rpeaks, segmented_heartbeats,
                               recording_id, *, signal_channel="unspecified", amplitude_unit="input_units",
                               pre_ms=200, post_ms=400, intervals_before=5, intervals_after=5,
                               minimum_local_intervals=2, qrs_pre_ms=50, qrs_post_ms=50):
    """Return one row per complete supplied heartbeat, verifying original alignment.

    Pass the existing HeartbeatSegments object to preserve its window geometry.
    A plain 2-D array is also accepted if it contains ALL complete windows in
    original peak order using pre_ms/post_ms. ECG and segments must refer to the
    same processing stage. Non-finite samples/misaligned windows are rejected;
    undefined feature values remain NaN. No annotations enter this pipeline.
    """
    values = validate_signal(ecg_samples)
    fs = positive_number(sampling_frequency, "Sampling frequency")
    for value, name in ((recording_id, "Recording identifier"), (signal_channel, "Signal channel"),
                        (amplitude_unit, "Amplitude unit")):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty string.")
    peaks = ordered_peaks(rpeaks, len(values))
    temporal = temporal_features(peaks, fs, intervals_before=intervals_before, intervals_after=intervals_after,
                                 minimum_local_intervals=minimum_local_intervals)
    if isinstance(segmented_heartbeats, HeartbeatSegments):
        segments = segmented_heartbeats
        beats = np.asarray(segments.heartbeats)
    else:
        segments = segment_heartbeats(values, peaks, fs, pre_ms=pre_ms, post_ms=post_ms)
        beats = np.asarray(segmented_heartbeats)
    pre = nonnegative_integer(segments.pre_samples, "Pre samples")
    post = nonnegative_integer(segments.post_samples, "Post samples")
    if pre < 1 or post < 1:
        raise ValueError("Segment pre/post sample counts must be positive.")
    centers = ordered_peaks(segments.rpeaks, len(values))
    if not np.all(np.isin(centers, peaks)):
        raise ValueError("Segment centers must belong to the full detected peak sequence.")
    if beats.shape != (len(centers), pre + post) or beats.dtype.kind not in "iuf" or not np.isfinite(beats).all():
        raise ValueError("Segments must be a finite real 2-D array matching retained peaks and window width.")
    starts, stops = centers - pre, centers + post
    if np.any(starts < 0) or np.any(stops > len(values)):
        raise ValueError("Incomplete boundary segments must be skipped.")
    if not np.array_equal(starts, segments.start_samples) or not np.array_equal(stops, segments.stop_samples):
        raise ValueError("Segment start/stop indices disagree with their peak centers.")
    if not np.array_equal(np.arange(-pre, post) / fs, segments.relative_time_seconds):
        raise ValueError("Segment time grid disagrees with the supplied sampling frequency.")
    qrs_pre = duration_samples(qrs_pre_ms, fs, "QRS pre-window")
    qrs_post = duration_samples(qrs_post_ms, fs, "QRS post-window")
    rows = []
    for heartbeat, peak, start, stop in zip(beats, centers, starts, stops):
        if not np.array_equal(heartbeat, values[start:stop]):
            raise ValueError("Heartbeat samples are not aligned with the supplied original ECG.")
        context = temporal.loc[peak].to_dict()
        metadata = {"recording_id": recording_id, "signal_channel": signal_channel,
                    "rpeak_sample": int(peak), "rpeak_time_seconds": float(peak / fs),
                    "sampling_frequency_hz": fs, "amplitude_unit": amplitude_unit,
                    "segment_start_sample": int(start), "segment_stop_sample": int(stop),
                    "local_rr_count": int(context.pop("local_rr_count")),
                    "qrs_region_complete": pre >= qrs_pre and post >= qrs_post}
        morphology = heartbeat_features(heartbeat, pre, fs, qrs_pre_ms=qrs_pre_ms, qrs_post_ms=qrs_post_ms)
        rows.append({**metadata, **context, **morphology})
    frame = pd.DataFrame(rows, columns=[*METADATA_COLUMNS, *FEATURE_COLUMNS])
    frame[list(FEATURE_COLUMNS)] = frame[list(FEATURE_COLUMNS)].astype(float)
    frame.attrs["metadata_columns"] = list(METADATA_COLUMNS)
    frame.attrs["feature_columns"] = list(FEATURE_COLUMNS)
    frame.attrs["settings"] = {"intervals_before": intervals_before, "intervals_after": intervals_after,
                               "minimum_local_intervals": minimum_local_intervals,
                               "qrs_pre_ms": qrs_pre_ms, "qrs_post_ms": qrs_post_ms}
    return frame


def feature_definitions(amplitude_unit="input_units"):
    """Machine-readable schema separating provenance from predictive candidates."""
    u = amplitude_unit
    definitions = {
        "previous_rr_ms": ("ms", "Interval from the previous to this detected peak; first peak missing."),
        "next_rr_ms": ("ms", "Interval from this to the next detected peak; last peak missing; requires future samples."),
        "previous_next_rr_ratio": ("dimensionless", "Previous RR / next RR; missing if either neighbour absent."),
        "local_mean_rr_ms": ("ms", "Mean RR in truncated configured previous/future interval context."),
        "local_std_rr_ms": ("ms", "Sample SD (ddof=1) of local RR; requires >=2 and configured minimum."),
        "rr_deviation_ms": ("ms", "Previous RR minus local RR mean; missing if either unavailable."),
        "local_heart_rate_bpm": ("beats/min", "60000 / local mean RR in ms, not average instantaneous rates."),
        "r_amplitude": (u, "Amplitude at detected peak column, not necessarily segment maximum."),
        "amplitude_max": (u, "Maximum sample amplitude in heartbeat window."),
        "amplitude_min": (u, "Minimum sample amplitude in heartbeat window."),
        "amplitude_peak_to_peak": (u, "Maximum minus minimum amplitude."),
        "amplitude_mean": (u, "Arithmetic sample mean."),
        "amplitude_median": (u, "Median sample amplitude."),
        "amplitude_std": (u, "Population sample-amplitude SD (ddof=0)."),
        "amplitude_variance": (f"{u}^2", "Population sample-amplitude variance (ddof=0)."),
        "energy": (f"{u}^2", "Discrete sum of squared amplitudes; depends on sample count/fs; not joules."),
        "rms": (u, "Square root of mean squared amplitude."),
        "skewness": ("dimensionless", "Population standardized third central moment; constant windows missing."),
        "kurtosis_excess": ("dimensionless", "Population standardized fourth central moment minus 3; constant windows missing."),
        "qrs_region_energy": (f"{u}^2", "Discrete squared-amplitude sum in fixed R-centered region, default [-50,+50) ms; not clinical QRS duration."),
        "qrs_to_total_energy_ratio": ("dimensionless", "Fixed-region energy / total energy; missing for zero total or incomplete region."),
    }
    rows = [{"column": column, "role": "metadata", "units": {
        "rpeak_sample": "sample", "rpeak_time_seconds": "s", "sampling_frequency_hz": "Hz",
        "segment_start_sample": "sample", "segment_stop_sample": "sample", "local_rr_count": "interval count",
        "qrs_region_complete": "boolean"}.get(column, "text"),
             "definition": "Provenance/availability only; excluded from FEATURE_COLUMNS."} for column in METADATA_COLUMNS]
    rows.extend({"column": column, "role": "feature", "units": units, "definition": meaning}
                for column, (units, meaning) in definitions.items())
    return pd.DataFrame(rows)
