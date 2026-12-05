"""Patient-level eligibility and endpoint audit for the locked ADHF protocol."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re

PROTOCOL_ID = "cardioai-adhf-visit5-365d-v1"
HORIZON = 365
LOOKBACK = 30
FEATURES = {"sbp": "mmHg", "dbp": "mmHg", "bmi": "kg/m2",
            "heart_rate": "bpm", "diabetes": "binary", "current_smoker": "binary"}
SCHEMAS = {
    "patients.csv": ("patient_id", "index_day", "age_years", "hf_history",
                     "observation_end_day", "death_day"),
    "events.csv": ("patient_id", "event_id", "event_day", "event_kind"),
    "measurements.csv": ("patient_id", "measurement_id", "measurement_day", "available_day",
                         "feature", "value", "unit"),
    "ecg.csv": ("patient_id", "record_id", "acquisition_day", "available_day",
                "waveform_status", "lead", "sampling_hz", "amplitude_unit"),
}
REQUIRED = ("patients.csv", "events.csv", "measurements.csv")
EVENT_TYPES = {"definite_adhf", "probable_adhf", "indeterminate_adhf"}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_table(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != fields:
            raise ValueError(f"{path.name}: columns must be {', '.join(fields)}")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path.name}: malformed row length")
    return rows


def validate_manifest(manifest, *, smoke=False):
    required = ("source_name", "source_release", "source_url", "access_basis",
                "baseline_mapping", "patient_id_mapping", "endpoint_mapping",
                "surveillance_mapping", "history_mapping", "time_axis_mapping",
                "death_mapping", "feature_availability_mapping", "ecg_linkage_mapping")
    if not isinstance(manifest, dict) or manifest.get("protocol_id") != PROTOCOL_ID:
        raise ValueError("Manifest must name the locked longitudinal protocol")
    if manifest.get("data_kind") != ("synthetic_fixture" if smoke else "approved_source"):
        raise ValueError("Source mode and manifest data_kind disagree")
    if any(not isinstance(manifest.get(key), str) or not manifest[key].strip() for key in required):
        raise ValueError("Manifest is missing source provenance or reviewed mapping evidence")
    if manifest.get("mapping_reviewed") is not True:
        raise ValueError("The source mapping needs an explicit human review declaration")
    if not smoke and not manifest["source_url"].startswith("https://"):
        raise ValueError("Use the official HTTPS source reference")
    hashes = manifest.get("sha256")
    if not isinstance(hashes, dict) or not set(REQUIRED) <= hashes.keys() or not hashes.keys() <= SCHEMAS.keys():
        raise ValueError("File hashes must cover all required tables and optional ECG inventory")
    if any(not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)
           for value in hashes.values()):
        raise ValueError("Invalid SHA-256 declaration")


def grouped(rows, patients, key, *, global_key=False):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        identifier = row[key]
        identity = identifier if global_key else (row["patient_id"], identifier)
        if (row["patient_id"] not in patients or not identifier or identifier != identifier.strip()
                or identity in seen):
            raise ValueError(f"Foreign patient or invalid/duplicate {key}")
        seen.add(identity)
        groups[row["patient_id"]].append(row)
    return groups


def day(value, field, *, optional=False):
    if value == "" and optional:
        return None
    if not re.fullmatch(r"-?[0-9]{1,8}", value or ""):
        raise ValueError(f"{field} must be an integer study-day offset, or blank if optional")
    return int(value)


def number(value, field):
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"{field} requires a finite numeric value") from None
    if not math.isfinite(result):
        raise ValueError(f"{field} requires a finite numeric value")
    return result


def endpoint(patient, events):
    """Keep unresolved, censored and competing outcomes separate from class zero."""
    index = day(patient["index_day"], "index_day")
    end = day(patient["observation_end_day"], "observation_end_day", optional=True)
    death = day(patient["death_day"], "death_day", optional=True)
    age = number(patient["age_years"], "age_years")
    history = patient["hf_history"]
    if history not in {"no_known_hf", "known_hf", "unknown"} or not 0 <= age <= 130:
        raise ValueError("Invalid baseline age or HF history code")
    if death is not None and death < index:
        raise ValueError("Death precedes baseline")
    known, uncertain = [], []
    for row in events:
        event_day = day(row["event_day"], "event_day")
        kind = row["event_kind"]
        if kind not in EVENT_TYPES:
            raise ValueError("Unsupported ADHF event designation")
        if death is not None and event_day > death:
            raise ValueError("An event is dated after recorded death")
        (uncertain if kind == "indeterminate_adhf" else known).append(event_day)

    if age < 18:
        return "excluded_underage", None, None
    if history == "known_hf" or any(value <= index for value in known):
        return "excluded_prior_or_index_hf", None, None
    if history == "unknown" or any(value <= index for value in uncertain):
        return "excluded_uncertain_history", None, None
    if death == index:
        return "excluded_index_death", None, None
    if end is None or end < index:
        return "missing_surveillance", None, None

    horizon = index + HORIZON
    last = min(end, horizon, death if death is not None else horizon)
    first = min((value for value in known if index < value <= last), default=None)
    unresolved = min((value for value in uncertain if index < value <= last), default=None)
    if unresolved is not None and (first is None or unresolved <= first):
        return "indeterminate_event", None, unresolved - index
    if first is not None:
        if first == death:
            return "indeterminate_event_death_order", None, first - index
        return "event", 1, first - index
    if death is not None and index < death <= min(end, horizon):
        return "competing_death", None, death - index
    if end < horizon:
        return "right_censored", None, end - index
    return "event_free", 0, HORIZON


def baseline_measurements(rows, index, counts):
    latest = {}
    for row in rows:
        feature = row["feature"]
        if feature not in FEATURES or row["unit"] != FEATURES[feature]:
            raise ValueError("Measurement outside the approved feature or unit allowlist")
        measured = day(row["measurement_day"], "measurement_day")
        available = day(row["available_day"], "available_day", optional=True)
        value = number(row["value"], "measurement value")
        if row["unit"] == "binary" and value not in (0, 1):
            raise ValueError("Binary measurements must be 0 or 1")
        if available is not None and available < measured:
            raise ValueError("Measurement availability precedes acquisition")
        if measured > index or (available is not None and available > index):
            counts["post_index"] += 1
        elif available is None:
            counts["unknown_availability"] += 1
        elif measured < index - LOOKBACK:
            counts["older_than_lookback"] += 1
        else:
            counts["timely"] += 1
            rank = (measured, available, row["measurement_id"])
            if feature not in latest or rank > latest[feature][0]:
                latest[feature] = rank, value
    return {name: latest[name][1] if name in latest else None for name in FEATURES}


def ecg_metadata(rows, index, counts):
    """Count declared metadata linkage. This step does not decode waveforms."""
    timely = compatible = False
    for row in rows:
        recorded = day(row["acquisition_day"], "acquisition_day")
        available = day(row["available_day"], "available_day", optional=True)
        fs = number(row["sampling_hz"], "sampling_hz") if row["sampling_hz"] else None
        if row["waveform_status"] not in {"linked", "metadata_only", "unknown"} or (fs is not None and fs <= 0):
            raise ValueError("Invalid ECG inventory metadata")
        if available is not None and available < recorded:
            raise ValueError("ECG availability precedes acquisition")
        if row["waveform_status"] != "linked":
            counts["waveform_not_linked"] += 1
        elif available is None:
            counts["unknown_availability"] += 1
        elif recorded > index or available > index or recorded < index - LOOKBACK:
            counts["outside_baseline"] += 1
        else:
            timely = True
            counts["timely_linked_metadata"] += 1
            if (row["lead"], fs, row["amplitude_unit"]) == ("MLII", 360, "mV"):
                compatible = True
                counts["timely_mlii_360_mv_metadata"] += 1
    return timely, compatible


def audit_bundle(root, *, smoke=False):
    root = Path(root).resolve()

    def local_file(name):
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or out-of-bundle file: {name}")
        return path

    manifest = json.loads(local_file("manifest.json").read_text(encoding="utf-8-sig"))
    validate_manifest(manifest, smoke=smoke)
    if (root / "ecg.csv").exists() and "ecg.csv" not in manifest["sha256"]:
        raise ValueError("Optional ECG inventory exists but lacks a manifest hash")
    tables = {}
    for filename, expected in manifest["sha256"].items():
        path = local_file(filename)
        if sha256(path) != expected:
            raise ValueError(f"SHA-256 mismatch: {filename}")
        tables[filename] = read_table(path, SCHEMAS[filename])
    patients = {row["patient_id"]: row for row in tables["patients.csv"]}
    if (not patients or len(patients) != len(tables["patients.csv"])
            or any(not key or key != key.strip() for key in patients)):
        raise ValueError("Require exactly one baseline per unique nonempty patient ID")
    events = grouped(tables["events.csv"], patients, "event_id")
    measurements = grouped(tables["measurements.csv"], patients, "measurement_id")
    ecgs = grouped(tables.get("ecg.csv", []), patients, "record_id", global_key=True)
    records, states, measurement_audit, ecg_audit = [], Counter(), Counter(), Counter()
    for patient_id, patient in sorted(patients.items()):
        index = day(patient["index_day"], "index_day")
        state, label, days = endpoint(patient, events[patient_id])
        features = baseline_measurements(measurements[patient_id], index, measurement_audit)
        linked, signal_match = ecg_metadata(ecgs[patient_id], index, ecg_audit)
        states[state] += 1
        records.append({"patient_id": patient_id, "index_day": index,
                        "status": state, "binary_endpoint": label,
                        "observed_days": days, "age_years": float(patient["age_years"]),
                        "has_timely_linked_ecg_metadata": linked,
                        "has_mlii_360_mv_metadata": signal_match, **features})
    eligible = [row for row in records if not row["status"].startswith("excluded_")]
    assert sum(states.values()) == len(patients)
    assert sum(row["binary_endpoint"] is not None for row in records) == states["event"] + states["event_free"]
    summary = {"protocol_id": PROTOCOL_ID, "horizon_days": HORIZON,
               "status": "fixture_verified" if smoke else "normalized_cohort_audited",
               "real_cohort": not smoke, "patients_audited": len(records),
               "patients_baseline_eligible": len(eligible), "status_counts": dict(sorted(states.items())),
               "binary_endpoint_observed": states["event"] + states["event_free"],
               "feature_missing_among_baseline_eligible": {
                   key: sum(row[key] is None for row in eligible) for key in FEATURES},
               "measurement_rows_by_timing": dict(measurement_audit),
               "ecg_rows_by_status": dict(ecg_audit),
               "eligible_patients_with_timely_linked_ecg_metadata": sum(
                   row["has_timely_linked_ecg_metadata"] for row in eligible),
               "eligible_patients_with_mlii_360_mv_metadata": sum(
                   row["has_mlii_360_mv_metadata"] for row in eligible),
               "ecg_inventory_supplied": "ecg.csv" in tables,
               "waveforms_verified": False, "model_fitted": False,
               "source_tables_sha256": manifest["sha256"]}
    return summary, records
