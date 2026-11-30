"""Original MIT-BIH acquisition adapter and feature/annotation alignment.

The earlier paired-data loader intentionally permits only 118/119. This module
extends acquisition/metadata validation to the full release without changing
that working loader or any signal-processing engine.
"""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
import wfdb

from .data_split import MITDB_RECORDS, patient_id_for_record
from .dataset_loader import VERSION
from .feature_extraction import FEATURE_COLUMNS, METADATA_COLUMNS, extract_heartbeat_features
from .label_mapping import map_annotation_symbol, exclusion_reason
from .preprocessing import ECGFilterEngine, validate_signal
from .rpeak_detection import BEAT_SYMBOLS, detect_rpeaks, match_rpeaks, match_metrics, validate_peak_indices
from .segmentation import segment_heartbeats

DATASET_METADATA_COLUMNS = (*METADATA_COLUMNS, "patient_id", "source_database", "annotation_index",
                            "annotation_sample", "annotation_symbol", "matching_error_ms")
DATASET_COLUMNS = (*DATASET_METADATA_COLUMNS, *FEATURE_COLUMNS, "class_label")


def file_hash(path):
    """Stream hashes rather than reading a whole raw file into Python text."""
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def acquire_mitdb(cache_directory="data", records=MITDB_RECORDS, *, download=True):
    """Use WFDB for missing original headers/waveforms/atr, reusing local files."""
    records = tuple(records)
    if len(set(records)) != len(records) or not set(records).issubset(MITDB_RECORDS):
        raise ValueError("Use unique original MIT-BIH recording identifiers only.")
    directory = Path(cache_directory) / "mitdb" / VERSION
    files = [f"{record}.{extension}" for record in records for extension in ("hea", "dat", "atr")]
    missing = [name for name in files if not (directory / name).is_file() or (directory / name).stat().st_size == 0]
    if missing:
        if not download:
            raise FileNotFoundError("MIT-BIH cache incomplete. Run .\\.venv\\Scripts\\python.exe build_dataset.py --download-only")
        directory.mkdir(parents=True, exist_ok=True)
        try:
            if wfdb.io.download.get_version("mitdb") != VERSION:
                raise RuntimeError("This experiment requires MIT-BIH version 1.0.0.")
            with redirect_stdout(StringIO()):
                wfdb.dl_files("mitdb", str(directory), missing, overwrite=False)
        except Exception as error:
            raise RuntimeError(f"WFDB acquisition failed ({type(error).__name__}): {error}. Retry locally: .\\.venv\\Scripts\\python.exe build_dataset.py --download-only") from error
    return directory


def read_primary_record(directory, recording_id):
    """Select MLII by name, verify physical units and digital integrity.

    Return (signal, annotation, audit), or (None,None,audit) for a documented
    metadata exclusion. Missing/corrupted data is an error, never a silent lead
    substitution or an unreported exclusion.
    """
    patient = patient_id_for_record(recording_id)
    path = Path(directory) / recording_id
    header = wfdb.rdheader(str(path))
    audit = {"recording_id": recording_id, "patient_id": patient, "eligible": False,
             "channel_names": header.sig_name, "sampling_frequency_hz": float(header.fs),
             "sample_count": header.sig_len, "exclusion_reason": None}
    if header.record_name != recording_id:
        raise ValueError("Header recording identifier does not match requested original record.")
    if not (path.with_suffix(".atr")).is_file():
        raise FileNotFoundError(f"Expert annotations unavailable for {recording_id}.")
    if header.fs != 360 or header.sig_len != 650000:
        audit["exclusion_reason"] = "unexpected_sampling_frequency_or_length"
        return None, None, audit
    if header.sig_name.count("MLII") != 1:
        audit["exclusion_reason"] = "required_MLII_channel_absent_or_ambiguous"
        return None, None, audit
    index = header.sig_name.index("MLII")
    audit.update({"selected_channel": "MLII", "original_channel_index": index, "amplitude_unit": header.units[index]})
    if header.units[index] != "mV":
        audit["exclusion_reason"] = "unexpected_amplitude_unit"
        return None, None, audit
    record = wfdb.rdrecord(str(path), physical=False, channels=[index])
    digital = record.d_signal[:, 0]
    checksum = int(np.sum(digital, dtype=np.int64)) % 65536
    if checksum != record.checksum[0] % 65536 or digital[0] != record.init_value[0]:
        raise ValueError(f"Checksum or initial sample mismatch for {recording_id} MLII.")
    values = validate_signal(record.dac(inplace=False)[:, 0])
    if len(values) != header.sig_len:
        raise ValueError("Decoded length differs from recording header.")
    annotation = wfdb.rdann(str(path), "atr")
    if not len(annotation.sample) or len(annotation.sample) != len(annotation.symbol):
        raise ValueError("Expert annotation file is empty or malformed.")
    if annotation.fs is not None and annotation.fs != header.fs:
        raise ValueError("Annotation sampling frequency disagrees with ECG.")
    beat_mask = np.isin(annotation.symbol, list(BEAT_SYMBOLS))
    validate_peak_indices(annotation.sample[beat_mask], len(values), reject_duplicates=True)
    audit["eligible"] = True
    return values, annotation, audit


def label_feature_rows(features, detected_peaks, annotation, sampling_frequency, recording_id, *, tolerance_ms=150):
    """Match all beats first; attach labels only to matched complete windows."""
    patient = patient_id_for_record(recording_id)
    if features.duplicated("rpeak_sample").any():
        raise ValueError("Duplicate feature/detection rows.")
    if not features.recording_id.eq(recording_id).all():
        raise ValueError("Feature recording identifiers are misaligned.")
    if not features.sampling_frequency_hz.eq(sampling_frequency).all():
        raise ValueError("Features and annotations must use the same sampling frequency.")
    detected = validate_peak_indices(detected_peaks, reject_duplicates=True)
    if not np.all(np.isin(features.rpeak_sample, detected)):
        raise ValueError("Feature centers are absent from the full detection sequence.")
    samples = np.asarray(annotation.sample)
    symbols = np.asarray(annotation.symbol)
    if samples.ndim != 1 or samples.shape != symbols.shape:
        raise ValueError("Annotation samples/symbols are malformed.")
    beat_rows = np.flatnonzero(np.isin(symbols, list(BEAT_SYMBOLS)))
    beats = samples[beat_rows]
    ordered = validate_peak_indices(beats, reject_duplicates=True)
    if not np.array_equal(beats, ordered):
        raise ValueError("Expert beats must be sorted unique integer sample locations.")
    matches = match_rpeaks(beats, detected, sampling_frequency, tolerance_ms)
    positions = np.searchsorted(beats, matches.matched_reference)
    indices = beat_rows[positions]
    labels = [map_annotation_symbol(str(symbols[index])) for index in indices]
    matched = pd.DataFrame({"rpeak_sample": matches.matched_detected, "annotation_index": indices,
                            "annotation_sample": matches.matched_reference,
                            "annotation_symbol": symbols[indices], "matching_error_ms": matches.timing_errors_ms,
                            "class_label": labels})
    included = matched.loc[matched.class_label.notna()].copy()
    result = features.merge(included, on="rpeak_sample", how="inner", validate="one_to_one")
    result["patient_id"], result["source_database"] = patient, "mitdb"
    result["class_label"] = result.class_label.astype(np.int64)
    result = result.reindex(columns=DATASET_COLUMNS).sort_values("rpeak_sample").reset_index(drop=True)
    coverage = []
    for symbol in sorted(set(symbols)):
        rows = np.flatnonzero(symbols == symbol)
        selected = matched.annotation_symbol.eq(symbol)
        retained = result.annotation_symbol.eq(symbol)
        beat = symbol in BEAT_SYMBOLS
        coverage.append({"recording_id": recording_id, "annotation_symbol": str(symbol),
                         "class_label": map_annotation_symbol(str(symbol)), "exclusion_reason": exclusion_reason(str(symbol)),
                         "is_beat": beat, "annotation_count": len(rows),
                         "matched_count": int(selected.sum()), "retained_count": int(retained.sum()),
                         "detection_coverage": float(selected.sum() / len(rows)) if beat else None,
                         "retention_coverage": float(retained.sum() / len(rows)) if beat else None})
    audit = {"recording_id": recording_id, "patient_id": patient, "detected_count": len(detected),
             "expert_beat_count": len(beats), "complete_feature_windows": len(features),
             "unmatched_detections": len(matches.unmatched_detected), "unmatched_expert_beats": len(matches.unmatched_reference),
             "matched_excluded_beats": int(matched.class_label.isna().sum()),
             "included_matches_without_complete_window": len(included) - len(result),
             "retained_supervised_rows": len(result), "detection_metrics_all_beats": match_metrics(matches),
             "coverage_by_symbol": coverage}
    return result, audit


def validate_dataset(frame):
    """Guard label/schema/key integrity while preserving missing feature values."""
    if list(frame.columns) != list(DATASET_COLUMNS):
        raise ValueError("Dataset schema must contain exactly the documented metadata, 21 features and target.")
    if frame.empty:
        return
    if frame[list(DATASET_METADATA_COLUMNS)].isna().any().any():
        raise ValueError("Provenance metadata cannot be missing.")
    if not frame.source_database.eq("mitdb").all() or not frame.signal_channel.eq("MLII").all():
        raise ValueError("Primary data must use original MIT-BIH MLII only.")
    if not frame.amplitude_unit.eq("mV").all() or not frame.sampling_frequency_hz.eq(360).all():
        raise ValueError("Incompatible acquisition units/frequency.")
    if not frame.patient_id.eq(frame.recording_id.map(patient_id_for_record)).all():
        raise ValueError("Subject mapping does not match the documented patient identity.")
    expected = frame.annotation_symbol.map(map_annotation_symbol)
    if expected.isna().any() or not frame.class_label.eq(expected).all():
        raise ValueError("Targets disagree with included expert annotation symbols.")
    for key in ("rpeak_sample", "annotation_index", "annotation_sample"):
        if not pd.api.types.is_integer_dtype(frame[key]) or (frame[key] < 0).any():
            raise ValueError(f"{key} must contain non-negative integer indices.")
        if frame.duplicated(["recording_id", key]).any():
            raise ValueError(f"Duplicate recording/{key} events.")
    expected_error = (frame.rpeak_sample - frame.annotation_sample) / frame.sampling_frequency_hz * 1000
    if not np.allclose(frame.matching_error_ms, expected_error, rtol=0, atol=1e-9):
        raise ValueError("Matching errors disagree with original detected/expert sample indices.")
    if not all(pd.api.types.is_numeric_dtype(frame[column]) for column in FEATURE_COLUMNS):
        raise ValueError("Predictive feature columns must be numeric.")
    if np.isinf(frame[list(FEATURE_COLUMNS)].to_numpy(dtype=float)).any():
        raise ValueError("Feature infinity is invalid; preserve undefined values as NaN.")


def build_record(directory, recording_id, *, tolerance_ms=150):
    """Execute the unchanged full-record pipeline; never use annotations to detect."""
    begin = perf_counter()
    values, annotations, audit = read_primary_record(directory, recording_id)
    if not audit["eligible"]:
        return pd.DataFrame(columns=DATASET_COLUMNS), audit
    filtered = ECGFilterEngine(360).filter(values).filtered
    detection = detect_rpeaks(filtered, 360, input_kind="filtered")
    segments = segment_heartbeats(filtered, detection.rpeaks, 360)
    features = extract_heartbeat_features(filtered, 360, detection.rpeaks, segments, recording_id,
                                          signal_channel="MLII", amplitude_unit="mV")
    labeled, matching = label_feature_rows(features, detection.rpeaks, annotations, 360, recording_id,
                                           tolerance_ms=tolerance_ms)
    validate_dataset(labeled)
    audit.update(matching)
    audit.update({"skipped_boundary_windows": segments.skipped_boundary_count,
                  "pipeline_seconds": perf_counter() - begin})
    return labeled, audit


def build_record_cached(directory, recording_id, intermediate_directory, *, tolerance_ms=150, use_cache=True):
    """Cache derived tables under data/, keyed by source, pipeline code and versions."""
    source = {f"{recording_id}.{ext}": file_hash(Path(directory) / f"{recording_id}.{ext}") for ext in ("hea", "dat", "atr")}
    modules = ("dataset_builder.py", "data_split.py", "label_mapping.py", "preprocessing.py", "rpeak_detection.py",
               "segmentation.py", "feature_extraction.py")
    code = {name: file_hash(Path(__file__).parent / name) for name in modules}
    fingerprint = {"sources": source, "code": code, "tolerance_ms": tolerance_ms, "python": platform.python_version(),
                   "versions": {name: version(name) for name in ("numpy", "pandas", "wfdb", "scipy", "neurokit2")}}
    key = sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    root = Path(intermediate_directory)
    root.mkdir(parents=True, exist_ok=True)
    csv_path, audit_path = root / f"{recording_id}_{key}.csv.gz", root / f"{recording_id}_{key}.json"
    if use_cache and csv_path.exists() and audit_path.exists():
        stored = json.loads(audit_path.read_text(encoding="utf-8"))
        if stored["table_sha256"] == file_hash(csv_path):
            frame = pd.read_csv(csv_path, dtype={"recording_id": str})
            validate_dataset(frame)
            return frame, {**stored["audit"], "cache_hit": True, "cache_key": key}
    frame, audit = build_record(directory, recording_id, tolerance_ms=tolerance_ms)
    frame.to_csv(csv_path, index=False, compression="gzip", na_rep="")
    audit_path.write_text(json.dumps({"fingerprint": fingerprint, "table_sha256": file_hash(csv_path),
                                     "audit": audit}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return frame, {**audit, "cache_hit": False, "cache_key": key}
