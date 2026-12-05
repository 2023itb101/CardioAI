"""Source-reviewed pre-index ECG selection and paired risk comparison."""

from collections import Counter
import json

import numpy as np

from .longitudinal_cohort import LOOKBACK, day, number, read_table, sha256
from .longitudinal_risk import aalen_johansen, calibration_table, censoring_weights, metric_values, outcomes

ANALYSIS_ID = "cardioai-adhf-ecg-augmentation-v1"
ECG_FEATURES = ("ecg_ventricular_rate_bpm", "ecg_pr_ms", "ecg_qrs_ms", "ecg_qt_ms")
REQUIRED_FEATURES = ("ecg_ventricular_rate_bpm", "ecg_qrs_ms")
ECG_SCHEMA = ("patient_id", "record_id", "acquisition_day", "available_day",
              "acquisition_type", "measurement_source", "quality_status", *ECG_FEATURES)
ACQUISITION = "resting_standard_12_lead"
MEASUREMENT_SOURCE = "same_visit_automated_report"
BOOTSTRAP_SEED = 1502
BOOTSTRAP_REPLICATES = 300


def load_ecg_bundle(root, cohort_manifest, *, smoke):
    """Check exact source-mode, release and byte-level bindings before linkage."""
    root = root.resolve()
    paths = [(root / name).resolve() for name in ("ecg_manifest.json", "ecg_measurements.csv")]
    if any(path.parent != root or not path.is_file() for path in paths):
        raise ValueError("Missing local reviewed ECG manifest or measurement table.")
    manifest = json.loads(paths[0].read_text(encoding="utf-8-sig"))
    clinical = json.loads(cohort_manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict) or manifest.get("analysis_id") != ANALYSIS_ID:
        raise ValueError("ECG manifest must reference the frozen augmentation analysis.")
    kind = "synthetic_fixture" if smoke else "approved_source"
    if manifest.get("data_kind") != kind or manifest.get("reviewed") is not True:
        raise ValueError("ECG export requires the correct data mode and explicit review.")
    if (manifest.get("source_release") != clinical["source_release"]
            or manifest.get("cohort_manifest_sha256") != sha256(cohort_manifest)
            or manifest.get("ecg_measurements_sha256") != sha256(paths[1])):
        raise ValueError("ECG release or hashes disagree with the audit inputs.")
    fields = ("access_basis", "linkage_evidence", "acquisition_evidence", "field_unit_mapping",
              "availability_evidence", "quality_mapping")
    if any(not isinstance(manifest.get(key), str) or not manifest[key].strip() for key in fields):
        raise ValueError("Document ECG access, linkage, acquisition, feature units, availability and quality.")
    return read_table(paths[1], ECG_SCHEMA), sha256(paths[0])


def select_ecg(records, measurements):
    """Choose one usable ECG per patient using only acquisition and availability metadata."""
    index_days = {row["patient_id"]: row["index_day"] for row in records}
    if len(index_days) != len(records):
        raise ValueError("Expected one audited baseline per patient.")
    chosen, audit = {}, []
    seen = set()
    for row in measurements:
        patient, record = row["patient_id"], row["record_id"]
        if patient not in index_days or not record or record.strip() != record or record in seen:
            raise ValueError("ECG inventory has foreign patient IDs, missing IDs or duplicate records.")
        seen.add(record)
        acquired = day(row["acquisition_day"], "ECG acquisition_day")
        available = day(row["available_day"], "ECG available_day", optional=True)
        if available is not None and available < acquired:
            raise ValueError("ECG measurement availability precedes acquisition.")
        index = index_days[patient]
        qc = row["quality_status"]
        if qc not in {"accepted", "rejected", "unknown"}:
            raise ValueError("Unsupported ECG quality status.")
        values = {key: number(row[key], key) if row[key] else None for key in ECG_FEATURES}
        if any(value is not None and value <= 0 for value in values.values()):
            raise ValueError("Positive ECG measurements or explicit missing values are required.")
        if acquired > index or (available is not None and available > index):
            reason = "post_index"
        elif available is None:
            reason = "availability_unknown"
        elif acquired < index - LOOKBACK:
            reason = "outside_lookback"
        elif row["acquisition_type"] != ACQUISITION or row["measurement_source"] != MEASUREMENT_SOURCE:
            reason = "unsupported_acquisition_or_source"
        elif qc != "accepted":
            reason = f"quality_{qc}"
        elif any(values[key] is None for key in REQUIRED_FEATURES):
            reason = "missing_required_measurement"
        else:
            reason = "usable_not_selected"
            rank = (acquired, available, record)
            if patient not in chosen or rank > chosen[patient][0]:
                chosen[patient] = rank, values
        audit.append({"patient_id": patient, "record_id": record, "reason": reason})
    for row in audit:
        selected = chosen.get(row["patient_id"])
        if selected is not None and selected[0][2] == row["record_id"]:
            row["reason"] = "selected"
    patient_features = {patient: values for patient, (_, values) in chosen.items()}
    return patient_features, audit


def coverage_summary(assigned, features, record_audit):
    """Report the ECG availability denominator and the outcome mix in each split."""
    metrics = {}
    audited_patients = {row["patient_id"] for row in record_audit}
    for partition, rows in assigned.items():
        covered = [row for row in rows if row["patient_id"] in features]
        patients = {row["patient_id"] for row in rows}
        total, usable = len(rows), len(covered)
        metrics[partition] = {
            "analyzable_patients": total, "with_measurement_records": len(patients & audited_patients),
            "with_usable_ecg": usable, "without_usable_ecg": total - usable,
            "ecg_coverage": usable / total if total else None,
            "outcomes_with_usable_ecg": dict(Counter(row["status"] for row in covered)),
            "outcomes_without_usable_ecg": dict(Counter(row["status"] for row in rows if row["patient_id"] not in features)),
            "missing_features_among_usable": {key: sum(features[row["patient_id"]][key] is None for row in covered)
                                             for key in ECG_FEATURES},
            "ecg_records_by_disposition": dict(Counter(row["reason"] for row in record_audit
                                                       if row["patient_id"] in patients)),
        }
    return metrics


def paired_intervals(days, states, clinical, enriched):
    """Resample the same patients for both estimates and refit IPC weights."""
    draws = {"auc": [], "brier": []}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for _ in range(BOOTSTRAP_REPLICATES):
        pick = rng.integers(len(days), size=len(days))
        try:
            weights, _ = censoring_weights(days[pick], states[pick])
        except ValueError:
            continue
        baseline = metric_values(days[pick], states[pick], clinical[pick], weights)
        candidate = metric_values(days[pick], states[pick], enriched[pick], weights)
        for key, values in draws.items():
            if baseline[key] is not None and candidate[key] is not None:
                values.append(candidate[key] - baseline[key])
    return {key: {"valid_replicates": len(values),
                  "interval_95pct": np.quantile(values, [.025, .975]).tolist()
                  if len(values) >= max(2, .8 * BOOTSTRAP_REPLICATES) else None}
            for key, values in draws.items()}


def compare_risk(rows, development, predictions, *, baseline_key, enriched_key):
    """Use identical rows and censoring weights within a comparison population."""
    days, states = outcomes(rows)
    weights, horizon_survival = censoring_weights(days, states)
    estimates = {name: metric_values(days, states, scores, weights) for name, scores in predictions.items()}
    low, high = estimates[baseline_key], estimates[enriched_key]
    deltas = {key: high[key] - low[key] if high[key] is not None and low[key] is not None else None
              for key in ("auc", "brier", "calibration_gap")}
    calibration = [{"model": name, **row} for name, scores in predictions.items()
                   for row in calibration_table(development[name], scores, days, states)]
    result = {"patients": len(rows), "outcomes": dict(Counter(row["status"] for row in rows)),
              "censoring_survival_at_horizon": horizon_survival, "ipcw_maximum": float(weights.max()),
              "observed_cif": aalen_johansen(days, states), "metrics": estimates,
              "difference": {"candidate": enriched_key, "comparator": baseline_key, **deltas},
              "paired_intervals": paired_intervals(days, states, predictions[baseline_key], predictions[enriched_key])}
    return result, calibration
