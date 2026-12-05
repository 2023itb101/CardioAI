"""Audit exam-date linkage and outcome support for the public NHEFS ECG study."""
import argparse
from collections import Counter

import numpy as np

from audit_longitudinal import write_json
from recalibrate_nhefs_risk import check_baseline, read_json
from src.longitudinal_cohort import sha256
from src.longitudinal_risk import MIN_CENSOR_SURVIVAL, STATES, SUPPORT, censoring_weights, outcomes
from src.nhefs_cohort import BASE, documented_date, end_state, fetch_sources, index_records, measured, records
from train_nhefs_risk import CACHE, EXPLORATORY_CUTS, OUTPUT, build_timelines, horizon_rows, split_timelines


RESULTS = OUTPUT / "ecg_augmentation"
HORIZON = EXPLORATORY_CUTS[-1]
ECG_SOURCES = {name: BASE + "nhanes1/" + name for name in
               ("DU4140.txt", "DU4140.sas", "nh1ecg.dat", "nh1ecg.sas", "nh1ecg.pdf")}
EXPECTED_ROWS = {"DU4140.txt": 6913, "nh1ecg.dat": 6316}
REQUIRED_FIELDS = ("ECPRATE", "ECPQRS")
LEAD_CODES = {f"{count:02}" for count in range(5, 13)} | {"", "88"}


def ecg_inventory(cache, field_ranges):
    """Read only the source fields needed for this audit and enforce unique IDs."""
    tape = index_records(records(cache, "DU4140.txt", "DU4140.sas", ("SEQN", "N1EK0138")), "SEQN")
    fields = ("SEQN", "ECPSNUM", "ECPLEADS", *field_ranges)
    ecg = index_records(records(cache, "nh1ecg.dat", "nh1ecg.sas", fields), "SEQN")
    if {"DU4140.txt": len(tape), "nh1ecg.dat": len(ecg)} != EXPECTED_ROWS:
        raise ValueError("ECG files differ from their documented release sizes.")
    if any(row["ECPSNUM"] != "1" or row["ECPLEADS"] not in LEAD_CODES for row in ecg.values()):
        raise ValueError("Unexpected NHANES I survey or lead-count code.")
    return tape, ecg


def ecg_availability(timeline, tape, ecg, field_ranges, required_leads):
    """Classify baseline ECG linkage independently of the clinical outcome."""
    participant = timeline["patient_id"]
    if participant not in ecg:
        return "no_processed_ecg_row", None
    if participant not in tape:
        return "no_ecg_exam_date_row", None
    raw_date = tape[participant]["N1EK0138"]
    exam_date = documented_date(raw_date[:2], raw_date[2:4], raw_date[4:])
    if exam_date is None:
        return "invalid_ecg_exam_date", None
    if exam_date != timeline["index"]:
        return "ecg_exam_date_mismatch", None

    report = ecg[participant]
    fields = {}
    for key, bounds in field_ranges.items():
        value = report[key]
        if value in {"", "888"}:
            fields[key] = "missing"
        else:
            fields[key] = "invalid" if measured(value, *bounds) is None else "valid"
    if report["ECPLEADS"] != str(required_leads):
        return "lead_count_below_requirement_or_unknown", fields
    if any(fields[key] != "valid" for key in REQUIRED_FIELDS):
        return "required_ecg_field_unavailable", fields
    return "covered_for_retrospective_research", fields


def outcome_summary(rows):
    counts = Counter(row["status"] for row in rows)
    return {"patients": len(rows), "outcomes": {state: counts[state] for state in STATES},
            "median_observed_days": float(np.median([row["observed_days"] for row in rows])) if rows else None}


def partition_audit(timelines, rows, tape, ecg, plan, partition):
    eligibility, lead_counts = Counter(), Counter()
    fields_matched = {key: Counter() for key in plan["field_ranges"]}
    fields_covered = {key: Counter() for key in plan["field_ranges"]}
    by_id = {row["patient_id"]: row for row in rows}
    covered, uncovered = [], []
    for timeline in timelines:
        row = by_id.get(timeline["patient_id"])
        if row is None:
            continue
        reason, fields = ecg_availability(timeline, tape, ecg, plan["field_ranges"], plan["required_lead_count"])
        eligibility[reason] += 1
        if fields is not None:
            report = ecg[timeline["patient_id"]]
            lead = report["ECPLEADS"]
            lead_counts[lead if lead not in {"", "88"} else "missing"] += 1
            for key, status in fields.items():
                fields_matched[key][status] += 1
        if reason == "covered_for_retrospective_research":
            covered.append(row)
            for key, status in fields.items():
                fields_covered[key][status] += 1
        else:
            uncovered.append(row)

    summary = outcome_summary(covered)
    shortfalls = {state: minimum for state, minimum in SUPPORT[partition].items()
                  if summary["outcomes"][state] < minimum}
    survival = None
    if covered:
        try:
            _, survival = censoring_weights(*outcomes(covered, HORIZON), HORIZON)
        except ValueError:
            # The common censoring estimator rejects partitions below the prespecified floor.
            pass
    return {"baseline_patients": len(timelines), "analyzable_outcomes": len(rows),
            "indeterminate_outcomes": dict(Counter(end_state(row, HORIZON)[0] for row in timelines
                                                   if row["patient_id"] not in by_id)),
            "ecg_eligibility": dict(eligibility), "matched_exam_dates": lead_counts.total(),
            "lead_counts_after_exam_date_match": dict(lead_counts),
            "fields_after_exam_date_match": fields_matched, "fields_among_covered": fields_covered,
            "covered": summary, "uncovered": outcome_summary(uncovered),
            "support_floors_not_met": shortfalls, "covered_censoring_survival": survival}


def run(cache=CACHE):
    plan_path = RESULTS / "analysis_plan.json"
    plan = read_json(plan_path)
    if (plan["horizon_days"] != HORIZON or plan["support_floors"] != SUPPORT
            or plan["minimum_censoring_survival"] != MIN_CENSOR_SURVIVAL):
        raise ValueError("The ECG plan differs from the fixed NHEFS horizon or support criteria.")
    tape, ecg = ecg_inventory(cache, plan["field_ranges"])
    timelines, baseline_inventory = build_timelines(cache)
    train, test = split_timelines(timelines)
    train_rows, train_counts = horizon_rows(train, HORIZON)
    test_rows, test_counts = horizon_rows(test, HORIZON)
    baseline_path = OUTPUT / "cohort_audit.json"
    check_baseline(read_json(baseline_path), baseline_inventory, train_counts, test_counts)
    partitions = {"development": partition_audit(train, train_rows, tape, ecg, plan, "train"),
                  "evaluation": partition_audit(test, test_rows, tape, ecg, plan, "test")}
    report = {
        "analysis_id": plan["analysis_id"], "status": "real_source_feasibility_audited",
        "horizon_days": HORIZON, "model_fits": 0, "index_date_report_availability_verified": False,
        "availability_evidence": plan["linkage"], "measurement_protocol": plan["measurement_protocol"],
        "blocking_prerequisite": "The releases lack evidence that the structured ECG predictors were available by the index date.",
        "retrospective_support_met": all(not part["support_floors_not_met"] and
                                         part["covered_censoring_survival"] is not None for part in partitions.values()),
        "source_rows": EXPECTED_ROWS, "processed_ecg_rows_linked_to_tape_4140": len(tape.keys() & ecg.keys()),
        "source_urls": ECG_SOURCES, "source_sha256": {file: sha256(cache / file) for file in ECG_SOURCES},
        "analysis_plan_sha256": sha256(plan_path), "clinical_baseline_audit_sha256": sha256(baseline_path),
        "partitions": partitions,
    }
    write_json(RESULTS / "cohort_audit.json", report)
    for label, summary in partitions.items():
        print(f"{label}: {summary['covered']['patients']}/{summary['analyzable_outcomes']} with usable archived ECG; "
              f"{summary['covered']['outcomes']['event']} qualifying admissions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Cache missing official CDC source files.")
    args = parser.parse_args()
    try:
        if args.download:
            fetch_sources(CACHE)
            fetch_sources(CACHE, ECG_SOURCES)
        run()
    except (OSError, ValueError) as error:
        parser.exit(2, f"NHEFS ECG audit stopped: {error}\n")


if __name__ == "__main__":
    main()
