"""Local offline analysis and compatibility-checked saved-model inference.

No training, downloads, external services or annotation-based predictors.
"""

from dataclasses import dataclass
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .dataset_builder import file_hash, read_primary_record
from .feature_extraction import FEATURE_COLUMNS, extract_heartbeat_features
from .hrv import hrv_from_rpeaks
from .model_training import select_features
from .preprocessing import ECGFilterEngine, positive_number, validate_signal
from .rpeak_detection import detect_rpeaks
from .segmentation import segment_heartbeats
from .signal_quality import assess_signal_quality

MAX_SAMPLES = 2_000_000


@dataclass(frozen=True)
class ECGInput:
    samples: np.ndarray
    sampling_frequency: float
    recording_id: str
    lead: str = "Unknown"
    amplitude_unit: str = "Unknown"
    provenance_confirmed: bool = False
    source: str = "CSV"


def read_csv_table(content, *, header=True, skip_rows=0):
    """Parse local bytes without dropping missing rows or interpolating samples."""
    if not isinstance(content, bytes) or not content:
        raise ValueError("Choose a nonempty UTF-8 comma-separated CSV file.")
    if not isinstance(header, bool) or isinstance(skip_rows, bool) or not isinstance(skip_rows, int) or skip_rows < 0:
        raise ValueError("Header must be boolean and skipped rows a nonnegative integer.")
    if len(content) > 20 * 1024 * 1024:
        raise ValueError("CSV uploads are limited to 20 MiB for local interactive analysis.")
    try:
        table = pd.read_csv(BytesIO(content), header=0 if header else None, skiprows=skip_rows,
                            encoding="utf-8-sig", skip_blank_lines=False, nrows=MAX_SAMPLES + 1)
    except (ValueError, UnicodeError, pd.errors.ParserError) as error:
        raise ValueError("CSV could not be parsed. Check UTF-8 encoding, commas and header selection.") from error
    if table.empty or len(table) > MAX_SAMPLES:
        raise ValueError(f"CSV must contain 1–{MAX_SAMPLES:,} data rows.")
    return table


def csv_input(table, column, sampling_frequency, *, lead="Unknown", amplitude_unit="Unknown", confirmed=False):
    if column not in table.columns or table.columns.duplicated().any():
        raise ValueError("Select one unique ECG column.")
    try:
        samples = pd.to_numeric(table[column], errors="raise").to_numpy(dtype=float)
    except (ValueError, TypeError) as error:
        raise ValueError("Selected ECG column contains nonnumeric values; check the header.") from error
    return ECGInput(validate_signal(samples), positive_number(sampling_frequency, "Sampling frequency"),
                    "uploaded_ecg", lead, amplitude_unit, confirmed, "CSV")


def load_cached_ecg(recording_id, directory="data/mitdb/1.0.0"):
    """Use the existing integrity-checked original-record loader; never download."""
    samples, _, audit = read_primary_record(Path(directory), recording_id)
    if not audit["eligible"]:
        raise ValueError(f"Record {recording_id} excluded: {audit['exclusion_reason']}.")
    return ECGInput(samples, audit["sampling_frequency_hz"], recording_id,
                    audit["selected_channel"], audit["amplitude_unit"], True, "MIT-BIH cache")


def load_selected_model(directory="models"):
    """Only trusted local pipeline files whose recorded hash/schema match."""
    root = Path(directory)
    metadata = json.loads((root / "model_metadata.json").read_text(encoding="utf-8"))
    path = root / "selected_model.joblib"
    if metadata.get("smoke") or metadata.get("selected_model") != "logistic_unweighted":
        raise ValueError("Use the verified full-run selected unweighted Logistic Regression model.")
    if metadata.get("feature_columns") != list(FEATURE_COLUMNS):
        raise ValueError("Saved feature schema does not match the 21-feature engine.")
    if file_hash(path) != metadata["models"]["selected_model"]["sha256"]:
        raise ValueError("Selected model hash differs from its trusted metadata.")
    for package in ("scikit-learn", "numpy", "scipy", "pandas", "joblib"):
        if metadata["software"].get(package) != version(package):
            raise ValueError(f"Model environment mismatch for {package}; use the recorded environment.")
    model = joblib.load(path)
    if (not isinstance(model.named_steps["classifier"], LogisticRegression)
            or model.named_steps["classifier"].class_weight is not None
            or "scaler" not in model.named_steps
            or list(model.named_steps["schema"].feature_names_in_) != list(FEATURE_COLUMNS)
            or list(model.classes_) != [0, 1]):
        raise ValueError("Saved pipeline does not match the selected model contract.")
    return model, metadata


def compatibility_issues(ecg, *, highpass=0.5, lowpass=40.0, notch=None, pre_ms=200, post_ms=400):
    """Strict training-domain checks; no automatic resampling/unit conversion."""
    issues = []
    if ecg.lead != "MLII": issues.append("Classification requires the MLII lead.")
    if ecg.sampling_frequency != 360: issues.append("Classification requires 360 Hz; no resampling is performed.")
    if ecg.amplitude_unit != "mV": issues.append("Classification requires calibrated mV amplitude units.")
    if not ecg.provenance_confirmed: issues.append("Confirm the source is raw, unfiltered ECG with the stated acquisition metadata.")
    if highpass != 0.5 or lowpass != 40 or notch is not None:
        issues.append("Classification requires the trained 0.5–40 Hz filter with notch disabled.")
    if pre_ms != 200 or post_ms != 400:
        issues.append("Classification requires the trained 200 ms before / 400 ms after windows.")
    return issues


def analyze_ecg(ecg, *, highpass=0.5, lowpass=40.0, notch=None, pre_ms=200, post_ms=400, adc_limits=None):
    """Process the full original sample grid once; visualization uses slices later."""
    begin = perf_counter()
    samples = validate_signal(ecg.samples)
    if len(samples) > MAX_SAMPLES:
        raise ValueError(f"Interactive analysis supports at most {MAX_SAMPLES:,} samples.")
    fs = positive_number(ecg.sampling_frequency, "Sampling frequency")
    engine = ECGFilterEngine(fs, highpass, lowpass, notch)
    quality = assess_signal_quality(samples, fs, adc_limits=adc_limits)
    filtered = engine.filter(samples)
    peaks = detect_rpeaks(filtered.filtered, fs, input_kind="filtered", filter_raw=False)
    segments = segment_heartbeats(filtered.filtered, peaks.rpeaks, fs, pre_ms=pre_ms, post_ms=post_ms)
    features = extract_heartbeat_features(filtered.filtered, fs, peaks.rpeaks, segments, ecg.recording_id,
                    signal_channel=ecg.lead, amplitude_unit=ecg.amplitude_unit, pre_ms=pre_ms, post_ms=post_ms)
    frequency, raw_psd = engine.power_spectral_density(samples)
    _, filtered_psd = engine.power_spectral_density(filtered.filtered)
    issues = compatibility_issues(ecg, highpass=highpass, lowpass=lowpass, notch=notch, pre_ms=pre_ms, post_ms=post_ms)
    if len(peaks.rpeaks) < 2:
        issues.append("At least two detected R-peaks are required for heartbeat classification.")
    if features.empty:
        issues.append("No complete heartbeat window is available for classification.")
    return {"raw": samples, "filtered": filtered.filtered, "sampling_frequency": fs,
            "recording_id": ecg.recording_id, "lead": ecg.lead, "amplitude_unit": ecg.amplitude_unit,
            "source": ecg.source, "quality": quality, "rpeaks": peaks.rpeaks,
            "rr_ms": peaks.rr_milliseconds, "detection_status": peaks.status, "segments": segments,
            "features": features, "frequency": frequency, "raw_psd": raw_psd, "filtered_psd": filtered_psd,
            "variability": hrv_from_rpeaks(peaks.rpeaks, fs, recording_duration_seconds=len(samples) / fs),
            "compatibility_issues": issues, "filter_seconds": filtered.processing_seconds,
            "processing_seconds": perf_counter() - begin}


def predict_heartbeats(analysis, model):
    """Apply the unchanged fitted pipeline. No refit, labels or clinical inference."""
    if analysis["compatibility_issues"]:
        raise ValueError(" ".join(analysis["compatibility_issues"]))
    frame = analysis["features"]
    if frame.empty:
        raise ValueError("No heartbeat features to classify.")
    X = select_features(frame)
    result = frame[["recording_id", "rpeak_sample", "rpeak_time_seconds"]].copy()
    result["prediction"] = model.predict(X)
    result["abnormal_score"] = model.predict_proba(X)[:, 1]
    result["predicted_class"] = result.prediction.map({0: "Normal", 1: "Selected abnormal"})
    return result


def waveform_window(analysis, start_seconds, duration_seconds, *, max_points=6000):
    """Bound display data only; filtering/detection remain full-record operations."""
    if not np.isfinite(start_seconds) or start_seconds < 0:
        raise ValueError("Window start must be finite and nonnegative.")
    duration = positive_number(duration_seconds, "Display duration")
    fs = analysis["sampling_frequency"]
    start, stop = int(start_seconds * fs), min(len(analysis["raw"]), int((start_seconds + duration) * fs))
    if start >= stop: raise ValueError("Select an interval inside the recording.")
    step = max(1, int(np.ceil((stop - start) / max_points)))
    indices = np.arange(start, stop, step)
    peaks = analysis["rpeaks"]
    peaks = peaks[(peaks >= start) & (peaks < stop)]
    waveform = pd.DataFrame({"time_seconds": indices / fs, "raw": analysis["raw"][indices], "filtered": analysis["filtered"][indices]})
    markers = pd.DataFrame({"time_seconds": peaks / fs, "amplitude": analysis["filtered"][peaks]})
    return waveform, markers
