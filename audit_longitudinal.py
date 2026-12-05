"""Audit source feasibility or a locally approved patient-level data bundle."""

import argparse
import csv
import json
from pathlib import Path
import re

from src.longitudinal_cohort import PROTOCOL_ID, SCHEMAS, audit_bundle, sha256

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "data/longitudinal"
RESULTS = ROOT / "results/longitudinal"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def make_fixture(root):
    root.mkdir(parents=True)
    # Common time axis is a fictional study-day count.
    patient = [
        ("F01", 100, 65, "no_known_hf", 400, ""),    # Observed event before censoring.
        ("F02", 100, 60, "no_known_hf", 465, ""),    # Horizon fully observed.
        ("F03", 100, 65, "no_known_hf", 464, ""),    # Censored one day early.
        ("F04", 100, 77, "no_known_hf", 465, 210),   # Competing death.
        ("F05", 100, 70, "known_hf", 500, ""),
        ("F06", 100, 71, "unknown", 500, ""),
        ("F07", 100, 75, "no_known_hf", 500, 210),   # Event/death same day.
        ("F08", 100, 64, "no_known_hf", 465, ""),    # Unresolved event then confirmed.
        ("F09", 100, 67, "no_known_hf", "", ""),
        ("F10", 100, 63, "no_known_hf", 465, ""),    # Observed event on day 365.
        ("F11", 100, 17, "no_known_hf", 465, ""),
        ("F12", 100, 70, "no_known_hf", 470, ""),    # Event strictly after horizon.
    ]
    events = [("F01", "E01", 230, "definite_adhf"), ("F07", "E02", 210, "probable_adhf"),
              ("F08", "E03", 210, "indeterminate_adhf"), ("F08", "E04", 230, "definite_adhf"),
              ("F10", "E05", 465, "probable_adhf"), ("F12", "E06", 466, "definite_adhf")]
    measures = [("F01", "M01", 91, 92, "sbp", 120, "mmHg"),
                ("F01", "M02", 100, 101, "sbp", 160, "mmHg"),
                ("F02", "M03", 70, 70, "bmi", 24, "kg/m2"),
                ("F02", "M04", 69, 69, "bmi", 29, "kg/m2"),
                ("F03", "M05", 98, "", "diabetes", 1, "binary")]
    ecgs = [("F01", "W01", 91, 92, "linked", "MLII", 360, "mV"),
            ("F02", "W02", 100, 100, "linked", "II", 500, "mV"),
            ("F03", "W03", 100, 101, "linked", "MLII", 360, "mV"),
            ("F04", "W04", 100, 100, "metadata_only", "MLII", 360, "mV")]
    for (name, schema), rows in zip(SCHEMAS.items(), (patient, events, measures, ecgs), strict=True):
        write_csv(root / name, schema, rows)
    manifest = {
        "protocol_id": PROTOCOL_ID, "data_kind": "synthetic_fixture", "mapping_reviewed": True,
        "source_name": "CardioAI deterministic fictional timelines", "source_release": "1",
        "source_url": "local fixture", "access_basis": "Constructed by the test workflow",
        "baseline_mapping": "Fictional Visit 5 completion day", "patient_id_mapping": "Fictional IDs",
        "endpoint_mapping": "Synthetic pre-adjudicated event codes", "surveillance_mapping": "Fixture observation_end_day",
        "history_mapping": "Synthetic known, absent or unknown HF history",
        "time_axis_mapping": "Shared integer study-day offsets", "death_mapping": "Fixture death_day",
        "feature_availability_mapping": "Fixture measured and available days",
        "ecg_linkage_mapping": "Fictional metadata only without any waveform files",
        "sha256": {name: sha256(root / name) for name in SCHEMAS},
    }
    write_json(root / "manifest.json", manifest)


def child_directory(base, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,59}", name):
        raise ValueError("Use a simple run or bundle name")
    path = (base / name).resolve()
    if path.parent != base.resolve():
        raise ValueError("Run or bundle directory escapes the configured root")
    return path


def run(args):
    if not args.smoke and args.bundle is None:
        write_json(RESULTS / "primary_status.json", {
            "protocol_id": PROTOCOL_ID, "status": "blocked_pending_approved_source_and_mapping",
            "preferred_candidate": "ARIC BioLINCC", "patients_audited": None,
            "events_observed": None, "ecg_availability_measured": False, "model_fitted": False,
            "reason": "No approved, harmonized Visit 5 patient bundle was supplied. "
                      "Source access, day-level timelines and baseline ECG delivery remain to be checked.",
        })
        print("Primary cohort blocked: no approved harmonized bundle supplied.")
        return 2

    if args.smoke:
        root = child_directory(LOCAL / "fixtures", args.name)
        output = child_directory(RESULTS / "fixtures", args.name)
        # Fail before writing if either artifact destination already exists.
        if root.exists() or output.exists():
            raise ValueError("Fixture/run already exists; choose a different --name")
        make_fixture(root)
    else:
        root = child_directory(LOCAL / "approved", args.bundle)
        output = child_directory(LOCAL / "private_audits", args.name)
        if output.exists():
            raise ValueError("Audit already exists; choose a different --name")

    summary, records = audit_bundle(root, smoke=args.smoke)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "summary.json", summary)
    if not args.smoke:
        # Restricted row-level data stay in the ignored local storage tree.
        fields = tuple(records[0])
        write_csv(output / "cohort_audit.csv", fields, ([row[key] for key in fields] for row in records))
    print(json.dumps({key: summary[key] for key in ("status", "patients_audited", "status_counts")}))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--bundle", help="Approved normalized bundle under data/longitudinal/approved")
    parser.add_argument("--name", default="m13", help="Unique output identifier")
    args = parser.parse_args()
    try:
        return run(args)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Cohort audit stopped: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
