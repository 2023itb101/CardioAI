"""Build original-record MLII heartbeat labels and a reproducible patient holdout."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from time import perf_counter

import neurokit2 as nk
import numpy as np
import pandas as pd
import scipy
import wfdb

from src.data_split import MITDB_RECORDS, split_patientwise
from src.dataset_builder import (DATASET_COLUMNS, DATASET_METADATA_COLUMNS, acquire_mitdb,
                                 build_record_cached, file_hash, validate_dataset)
from src.feature_extraction import FEATURE_COLUMNS, feature_definitions
from src.label_mapping import label_mapping_manifest


def json_ready(value):
    """Strict JSON: preserve undefined numbers as null, including nested lists."""
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(json_ready(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def class_counts(frame):
    return {str(label): int((frame.class_label == label).sum()) for label in (0, 1)}


def coverage_summary(audits):
    """Keep all observed symbols, including excluded beats and non-beat events."""
    rows = [row for audit in audits for row in audit.get("coverage_by_symbol", [])]
    if not rows:
        return [], []
    frame = pd.DataFrame(rows)
    symbols = []
    for symbol, group in frame.groupby("annotation_symbol", dropna=False, sort=True):
        total, matched, retained = (int(group[column].sum()) for column in ("annotation_count", "matched_count", "retained_count"))
        first = group.iloc[0]
        symbols.append({"annotation_symbol": symbol, "class_label": first.class_label,
                        "exclusion_reason": first.exclusion_reason, "is_beat": bool(first.is_beat),
                        "annotation_count": total, "matched_count": matched, "retained_count": retained,
                        "detection_coverage": matched / total if first.is_beat else None,
                        "retention_coverage": retained / total if first.is_beat else None})
    classes = []
    for label in (0, 1):
        selected = [row for row in symbols if row["class_label"] == label]
        total = sum(row["annotation_count"] for row in selected)
        matched = sum(row["matched_count"] for row in selected)
        retained = sum(row["retained_count"] for row in selected)
        classes.append({"class_label": label, "annotation_count": total, "matched_count": matched,
                        "retained_count": retained, "detection_coverage": matched / total if total else None,
                        "retention_coverage": retained / total if total else None})
    return symbols, classes


def build_dataset(cache_directory="data", output_directory="results/dataset", *, records=MITDB_RECORDS,
                   smoke=False, download=True, use_cache=True):
    started = perf_counter()
    directory = acquire_mitdb(cache_directory, records, download=download)
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    frames, audits = [], []
    for index, record in enumerate(records, start=1):
        frame, audit = build_record_cached(directory, record, Path(cache_directory) / "dataset_cache", use_cache=use_cache)
        audits.append(audit)
        if len(frame):
            frames.append(frame)
        if not audit["eligible"]:
            print(f"Excluded {record}: {audit['exclusion_reason']}.")
        elif index % 8 == 0 or index == len(records) or smoke:
            print(f"Processed {index}/{len(records)} records; {sum(len(part) for part in frames)} supervised beats so far.")
    if not frames:
        raise ValueError("No eligible matched, labeled, complete heartbeat windows were produced.")
    dataset = pd.concat(frames, ignore_index=True).reindex(columns=DATASET_COLUMNS)
    validate_dataset(dataset)
    dataset.to_csv(output / "heartbeat_dataset.csv", index=False, na_rep="")
    write_json(output / "feature_columns.json", list(FEATURE_COLUMNS))
    write_json(output / "label_mapping.json", label_mapping_manifest())
    write_json(output / "dataset_schema.json", {"columns": list(DATASET_COLUMNS),
               "metadata_columns": list(DATASET_METADATA_COLUMNS), "feature_columns": list(FEATURE_COLUMNS),
               "target_column": "class_label", "missing_features": "NaN / blank; no preprocessing before split"})
    feature_definitions("mV").to_csv(output / "feature_definitions.csv", index=False)
    write_json(output / "recording_audit.json", audits)
    symbols, classes = coverage_summary(audits)
    pd.DataFrame(symbols).to_csv(output / "coverage_by_symbol.csv", index=False, na_rep="")
    pd.DataFrame(classes).to_csv(output / "coverage_by_class.csv", index=False, na_rep="")
    if smoke:
        # 118 contains only selected-abnormal target beats; with only 118/119 a
        # two-class patient holdout is infeasible. Smoke verifies generation only.
        manifest = {"mode": "generation_smoke_only", "split_performed": False,
                    "reason": "Smoke tests validate cached-record generation; run full build for the patient-wise holdout."}
    else:
        train, test, manifest = split_patientwise(dataset, test_fraction=0.2, seed=42)
        train.to_csv(output / "train.csv", index=False, na_rep="")
        test.to_csv(output / "test.csv", index=False, na_rep="")
        manifest.update({"mode": "patient_holdout", "split_performed": True,
                         "dataset_sha256": file_hash(output / "heartbeat_dataset.csv"),
                         "train_sha256": file_hash(output / "train.csv"), "test_sha256": file_hash(output / "test.csv")})
    write_json(output / "split_manifest.json", manifest)
    counts = class_counts(dataset)
    eligible = [audit for audit in audits if audit["eligible"]]
    excluded = [audit for audit in audits if not audit["eligible"]]
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "mode": "smoke" if smoke else "full",
        "requested_recording_count": len(records), "eligible_recording_count": len(eligible),
        "excluded_recording_count": len(excluded), "contributing_recording_count": dataset.recording_id.nunique(),
        "eligible_patient_count": len({audit["patient_id"] for audit in eligible}),
        "patient_count": dataset.patient_id.nunique(), "heartbeat_count": len(dataset),
        "class_counts": counts,
        "class_imbalance_ratio_majority_over_minority": max(counts.values()) / min(counts.values()) if min(counts.values()) else None,
        "eligible_records": [audit["recording_id"] for audit in eligible],
        "excluded_records": [{"recording_id": audit["recording_id"], "reason": audit["exclusion_reason"],
                              "channel_names": audit["channel_names"]} for audit in excluded],
        "annotation_symbol_counts_retained": dataset.annotation_symbol.value_counts().sort_index().to_dict(),
        "total_detections": sum(audit.get("detected_count", 0) for audit in eligible),
        "total_expert_beat_annotations": sum(audit.get("expert_beat_count", 0) for audit in eligible),
        "unmatched_detections": sum(audit.get("unmatched_detections", 0) for audit in eligible),
        "unmatched_expert_beats": sum(audit.get("unmatched_expert_beats", 0) for audit in eligible),
        "matched_excluded_beats": sum(audit.get("matched_excluded_beats", 0) for audit in eligible),
        "skipped_boundary_windows": sum(audit.get("skipped_boundary_windows", 0) for audit in eligible),
        "included_matches_without_complete_window": sum(audit.get("included_matches_without_complete_window", 0) for audit in eligible),
        "coverage_by_class": classes, "coverage_by_symbol": symbols,
        "missing_feature_cells_schema_QC_only": int(dataset[list(FEATURE_COLUMNS)].isna().sum().sum()),
        "feature_count": len(FEATURE_COLUMNS), "metadata_column_count": len(DATASET_METADATA_COLUMNS),
        "cache_hits": sum(audit["cache_hit"] for audit in audits),
        "build_elapsed_seconds": perf_counter() - started,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "neurokit2": nk.__version__, "wfdb": wfdb.__version__},
        "methodology": ["Only original mitdb 1.0.0; MLII by name, mV, 360 Hz; no NST derivatives or lead substitution.",
                        "Full-record default filter, no notch, fixed neurokit detector without extra cleaning, default segmentation and unchanged 21-feature definitions.",
                        "All valid beat annotations compete for full-record 150 ms one-to-one matching before symbol exclusions.",
                        "Only matched complete windows with included binary beat labels enter supervised data; excluded/unmatched counts reported.",
                        "Patient groups use documented 48-record/47-subject mapping, with 201/202 together.",
                        "Fixed seed 42; approximately 80:20 patients; only both-class presence checked, no model scores or feature-based split choice.",
                        "No scaling, imputation, oversampling, selection or training; preserve missing features.",
                        "Exploratory feature analysis must use train.csv only; test reporting is descriptive counts."],
        "limitations": ["Heartbeat N-versus-selected-abnormal research labels, not clinical diagnosis or prospective cardiovascular risk.",
                        "Detection/matching and incomplete-window exclusions cause annotation-dependent selection bias; inspect coverage by class/symbol.",
                        "150 ms permits localization error; expert matching is a label attachment protocol, not independent clinical validation.",
                        "Record/patient counts differ; beats are correlated, class prevalence is not population prevalence.",
                        "Offline future-RR/local context and filtered morphology can contain ectopy, artifact and detector errors."],
    }
    write_json(output / "dataset_summary.json", summary)
    source_manifest = [{"file": f"{record}.{ext}", "sha256": file_hash(directory / f"{record}.{ext}"),
                        "bytes": (directory / f"{record}.{ext}").stat().st_size}
                       for record in records for ext in ("hea", "dat", "atr")]
    write_json(output / "source_manifest.json", source_manifest)
    print(f"Saved {len(dataset)} supervised beats from {len(eligible)} eligible records / {dataset.patient_id.nunique()} contributing patients in {output}.")
    if not smoke:
        print(f"Patient holdout: {len(train)} train / {len(test)} test beats; zero patient overlap.")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Generate cached 118/119 only; no patient holdout")
    parser.add_argument("--no-cache", action="store_true", help="Recompute intermediate features/labels")
    args = parser.parse_args()
    records = ("118", "119") if args.smoke else MITDB_RECORDS
    output = args.output_dir or Path("results/dataset/smoke" if args.smoke else "results/dataset")
    try:
        if args.download_only:
            acquire_mitdb(args.cache_dir, records, download=not args.offline)
            print(f"Cached {len(records)} original MIT-BIH recording file sets.")
        else:
            build_dataset(args.cache_dir, output, records=records, smoke=args.smoke,
                           download=not args.offline, use_cache=not args.no_cache)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Dataset build failed: {error}\n")


if __name__ == "__main__":
    main()
