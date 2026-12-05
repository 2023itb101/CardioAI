"""Audit public CDC NHEFS and evaluate a historical HF hospitalization model."""
import argparse
from collections import Counter
import json
from pathlib import Path

import joblib
import numpy as np

from audit_longitudinal import write_csv, write_json
from src.longitudinal_cohort import sha256
from src.longitudinal_risk import (
    STATES, SUPPORT, aalen_johansen, bootstrap_intervals, calibration_table,
    censoring_weights, fit_risk_model, metric_values, outcomes,
)
from src.nhefs_cohort import HORIZONS, PREDICTORS, SOURCES, build_timelines, end_state, fetch_sources

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data/longitudinal/nhefs_cdc"
OUTPUT = ROOT / "results/longitudinal/nhefs"
EXPLORATORY_CUTS = (0, 912, 1825, 2737, 3650)


def horizon_rows(timelines, horizon):
    rows, counts = [], Counter()
    for timeline in timelines:
        state, days = end_state(timeline, horizon)
        counts[state] += 1
        if state in STATES:
            rows.append({"patient_id": timeline["patient_id"], "status": state,
                         "observed_days": days, **{key: timeline[key] for key in PREDICTORS}})
    return rows, dict(counts)


def meets_support(counts, partition):
    return all(counts.get(state, 0) >= limit for state, limit in SUPPORT[partition].items())


def split_timelines(timelines):
    train = [row for row in timelines if row["index"].year <= 1973]
    test = [row for row in timelines if row["index"].year > 1973]
    assert not {row["patient_id"] for row in train} & {row["patient_id"] for row in test}
    return train, test


def run(*, first_wave_only=False):
    output = OUTPUT / "first_wave_only" if first_wave_only else OUTPUT
    output.mkdir(exist_ok=True)
    plan_names = ("analysis_plan.json", "exploratory_plan.json", "followup_amendment.json")
    original = json.loads((OUTPUT / "analysis_plan.json").read_text(encoding="utf-8-sig"))
    exploratory = json.loads((OUTPUT / "exploratory_plan.json").read_text(encoding="utf-8-sig"))
    if (tuple(original["horizon_days"]) != HORIZONS or tuple(original["predictors"]) != PREDICTORS
            or tuple(exploratory["cuts_days"]) != EXPLORATORY_CUTS
            or exploratory["horizon_days"] != EXPLORATORY_CUTS[-1]):
        raise ValueError("Saved plan does not match the implemented study")
    timelines, audit = build_timelines(CACHE, first_wave_only=first_wave_only)
    train_timelines, test_timelines = split_timelines(timelines)
    support = {}
    selection = None
    horizons = (*HORIZONS, EXPLORATORY_CUTS[-1]) if first_wave_only else (EXPLORATORY_CUTS[-1],)
    for horizon in horizons:
        train, counts = horizon_rows(train_timelines, horizon)
        support[str(horizon)] = counts
        if meets_support(counts, "train"):
            selection = horizon, train
            break
    summary = {**audit, "development_support": support, "split": "Temporal, not site or external",
               "development_exam_years": [1971, 1972, 1973], "evaluation_exam_years": [1974, 1975],
               "development_baseline_patients": len(train_timelines), "evaluation_baseline_patients": len(test_timelines),
               "official_source_urls": SOURCES,
               "plan_sha256": {name: sha256(OUTPUT / name) for name in plan_names},
               "followup_design": "first_wave_only" if first_wave_only else "consecutive_completed_waves",
               "status": "blocked_development_support", "model_fitted": False}
    if selection is None:
        write_json(output / "cohort_audit.json", summary)
        return 2
    horizon, train = selection
    summary.update(horizon_days=horizon, exploratory=horizon == EXPLORATORY_CUTS[-1],
                   status="development_support_met")
    write_json(output / "cohort_audit.json", summary)
    test, test_counts = horizon_rows(test_timelines, horizon)
    summary["evaluation_support"] = test_counts
    if not meets_support(test_counts, "test"):
        summary["status"] = "blocked_evaluation_support"
        write_json(output / "cohort_audit.json", summary)
        return 2
    train_days, train_states = outcomes(train, horizon)
    test_days, test_states = outcomes(test, horizon)
    try:
        censoring_weights(train_days, train_states, horizon)
        weights, censor_survival = censoring_weights(test_days, test_states, horizon)
    except ValueError as error:
        summary.update(status="blocked_censoring_support", reason=str(error))
        write_json(output / "cohort_audit.json", summary)
        return 2
    cuts = EXPLORATORY_CUTS if horizon == EXPLORATORY_CUTS[-1] else (0, 90, 180, 270, 365)
    if cuts[-1] != horizon:
        cuts = (0, horizon // 4, horizon // 2, 3 * horizon // 4, horizon)
    model = fit_risk_model(train, PREDICTORS, cuts=cuts)
    prediction = model.predict_risk(test)
    constant = np.full(len(test), model.training_incidence)
    metrics = {
        "horizon_days": horizon, "exploratory": summary["exploratory"],
        "endpoint": original["endpoint"], "test_n": len(test),
        "clinical": metric_values(test_days, test_states, prediction, weights, horizon),
        "constant": metric_values(test_days, test_states, constant, weights, horizon),
        "evaluation_cumulative_incidence": aalen_johansen(test_days, test_states, horizon),
        "mean_prediction": float(prediction.mean()), "censor_survival": censor_survival,
        "uncertainty": bootstrap_intervals(test_days, test_states, prediction, constant, horizon=horizon),
    }
    calibration = calibration_table(model.predict_risk(train), prediction, test_days, test_states, horizon)
    columns = tuple("hf_related_admissions" if key == "adhf" else key for key in calibration[0])
    write_csv(output / "calibration.csv", columns, (tuple(row.values()) for row in calibration))
    checkpoint = CACHE.parent / "nhefs_models" / ("first_wave_clinical.joblib" if first_wave_only else "clinical.joblib")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, checkpoint)
    restored = joblib.load(checkpoint)
    if not np.array_equal(restored.predict_risk(test), prediction):
        raise RuntimeError("Reloaded model predictions disagree")
    summary.update(status="real_historical_evaluation_complete", model_fitted=True, train_n=len(train), test_n=len(test),
                   checkpoint_sha256=sha256(checkpoint),
                   missing_predictors={label: {key: sum(row[key] is None for row in rows) for key in PREDICTORS}
                                       for label, rows in (("development", train), ("evaluation", test))})
    write_json(output / "metrics.json", metrics)
    write_json(output / "cohort_audit.json", summary)
    print(json.dumps({key: metrics[key] for key in ("horizon_days", "exploratory", "test_n", "clinical", "constant")}))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Cache any missing public CDC source files.")
    parser.add_argument("--first-wave-only", action="store_true", help="Reproduce the prior feasibility audit separately.")
    args = parser.parse_args()
    if args.download:
        fetch_sources(CACHE)
    try:
        return run(first_wave_only=args.first_wave_only)
    except (OSError, ValueError) as error:
        parser.exit(2, f"NHEFS analysis stopped: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
