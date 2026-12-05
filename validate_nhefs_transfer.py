"""Audit a later independent cohort and evaluate both frozen NHEFS risk estimates."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import joblib
import numpy as np

from audit_longitudinal import LOCAL, child_directory, write_json
from recalibrate_nhefs_risk import CHECKPOINT, HORIZON, read_json
from src.longitudinal_cohort import read_table, sha256
from src.longitudinal_risk import (
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, MIN_CENSOR_SURVIVAL, STATES, SUPPORT,
    ClinicalRiskModel, aalen_johansen, bootstrap_intervals, censoring_weights, metric_values, outcomes,
)
from src.risk_calibration import LogisticCalibration, paired_brier_interval, paired_calibration_bins
from train_nhefs_risk import EXPLORATORY_CUTS, OUTPUT, PREDICTORS


PLAN_ROOT = OUTPUT / "independent_validation"
ANALYSIS_ID = "cardioai-nhefs-aric-visit4-transfer-v1"
SOURCE_URL = "https://biolincc.nhlbi.nih.gov/studies/aric/"
INDEX_YEARS = (1996, 1997, 1998)
FIELDS = ("patient_id", "site_id", "index_year", "latest_predictor_day", "history", "chronology",
          "observed_through_day", "first_hf_admission_day", "death_day", *PREDICTORS)
EVIDENCE = ("release", "access_basis", "cohort_independence", "index_and_history_mapping", "predictor_mapping",
            "admission_and_code_mapping", "death_mapping", "surveillance_mapping")
RANGES = {"female": (0, 1), "sbp": (30, 300), "dbp": (10, 200),
          "heart_rate": (20, 250), "current_smoker": (0, 1)}


def load_frozen_models(plan):
    """Check the trusted local model and mapping before loading either one."""
    root = OUTPUT / "recalibration"
    artifacts = {"clinical_checkpoint": CHECKPOINT, "probability_mapping": root / "mapping.json",
                 "calibration_bins": root / "calibration_bins.csv"}
    hashes = {key: sha256(path) for key, path in artifacts.items()}
    if hashes != plan["frozen_sha256"]:
        raise ValueError("A frozen NHEFS artifact differs from the prespecified fingerprint.")
    mapping = read_json(artifacts["probability_mapping"])
    if mapping["baseline_checkpoint_sha256"] != hashes["clinical_checkpoint"] or mapping["horizon_days"] != HORIZON:
        raise ValueError("The probability mapping and checkpoint do not describe the same model and horizon.")
    recalibration = LogisticCalibration(**mapping["parameters"])
    with artifacts["calibration_bins"].open(encoding="utf-8", newline="") as stream:
        boundaries = [float(row["upper"]) for row in csv.DictReader(stream)]
    if len(boundaries) != 5 or boundaries[-1] != 1 or not np.all(np.diff([0, *boundaries]) > 0):
        raise ValueError("Expected five ordered, frozen NHEFS risk bins.")
    model = joblib.load(artifacts["clinical_checkpoint"])
    if not isinstance(model, ClinicalRiskModel) or model.predictors != PREDICTORS or model.cuts != EXPLORATORY_CUTS:
        raise ValueError("The frozen clinical checkpoint has an unexpected predictor or time-interval schema.")
    return model, recalibration, np.array(boundaries[:-1])


def load_approved_bundle(root):
    """Admit only the ARIC Visit 4 release reviewed for this exact protocol."""
    manifest_path, table = root / "manifest.json", root / "patients.csv"
    if any(path.resolve().parent != root.resolve() or not path.is_file() for path in (manifest_path, table)):
        raise ValueError("The approved bundle requires local manifest.json and patients.csv files.")
    manifest = read_json(manifest_path)
    if (not isinstance(manifest, dict) or manifest.get("analysis_id") != ANALYSIS_ID or manifest.get("source_url") != SOURCE_URL
            or manifest.get("data_kind") != "approved_aric_visit4" or manifest.get("mapping_reviewed") is not True):
        raise ValueError("Require a reviewed ARIC Visit 4 bundle approved for this transfer protocol.")
    if any(not isinstance(manifest.get(key), str) or not manifest[key].strip() for key in EVIDENCE):
        raise ValueError("The source manifest is missing release, permission, independence or mapping evidence.")
    if sha256(table) != manifest.get("patients_sha256"):
        raise ValueError("The patient table checksum differs from the reviewed source manifest.")
    return read_table(table, FIELDS), sha256(manifest_path)


def classify_timeline(row):
    """Return an exclusion reason or the first observed event, capped at the horizon."""
    if row["history"] not in {"absent", "present", "unknown"} or row["chronology"] not in {"verified", "indeterminate"}:
        raise ValueError("Use the specified history and chronology codes.")
    if int(row["index_year"]) not in INDEX_YEARS or not 25 <= int(row["age_years"]) <= 74:
        return "outside_index_population", None
    if row["history"] != "absent":
        return "known_or_unknown_hf_history", None
    available = row["latest_predictor_day"]
    if not available or int(available) > 0:
        return "unverified_or_late_predictors", None
    if row["chronology"] == "indeterminate":
        return "indeterminate_source_chronology", None
    observed = int(row["observed_through_day"]) if row["observed_through_day"] else None
    admission = int(row["first_hf_admission_day"]) if row["first_hf_admission_day"] else None
    death = int(row["death_day"]) if row["death_day"] else None
    if admission is not None and admission <= 0:
        return "qualifying_admission_at_or_before_index", None
    if observed is None or observed <= 0:
        return "no_verified_followup", None
    if death is not None and (death <= 0 or (admission is not None and admission > death)):
        return "inconsistent_death_chronology", None
    end = min(observed, HORIZON)
    if admission is not None and admission <= end:
        if admission == death:
            return "unknown_same_day_admission_death_order", None
        return "event", admission
    if death is not None and death <= end:
        return "competing_death", death
    if end < HORIZON:
        return "right_censored", end
    return "event_free", end


def audit_rows(source_rows):
    """Retain one eligible record per patient and track exclusions and missing inputs."""
    ids = [row["patient_id"].strip() for row in source_rows]
    if len(ids) != len(set(ids)) or any(not identity for identity in ids):
        raise ValueError("Expected one row per patient and nonempty unique identifiers.")
    if any(not row["site_id"].strip() for row in source_rows):
        raise ValueError("The recruitment center field is required for each patient.")
    included, excluded = [], Counter()
    for row in source_rows:
        state, days = classify_timeline(row)
        if days is None:
            excluded[state] += 1
            continue
        predictors = {"age_years": int(row["age_years"])}
        for key, (low, high) in RANGES.items():
            value = float(row[key]) if row[key] else None
            if value is not None and (not low <= value <= high or (key in {"female", "current_smoker"} and value not in {0, 1})):
                raise ValueError(f"Out-of-range value in normalized predictor {key}.")
            predictors[key] = value
        included.append({"site_id": row["site_id"].strip(), "status": state, "observed_days": days, **predictors})
    return included, {"source_patients": len(ids), "exclusions": dict(excluded), **describe(included)}


def describe(rows):
    counts = Counter(row["status"] for row in rows)
    return {"patients": len(rows), "outcomes": {state: counts[state] for state in STATES},
            "median_observed_days": float(np.median([row["observed_days"] for row in rows])) if rows else None,
            "missing_predictors": {key: sum(row[key] is None for row in rows) for key in PREDICTORS}}


def support(rows, summary):
    if any(summary["outcomes"][state] < floor for state, floor in SUPPORT["test"].items()):
        raise ValueError("Outcome counts fall below the prespecified evaluation floors.")
    days, states = outcomes(rows, HORIZON)
    weights, survival = censoring_weights(days, states, HORIZON)
    return days, states, weights, survival


def evaluate(before, after, constant_risk, evaluation):
    """Measure both fixed estimates using the same participants and outcome weights."""
    days, states, weights, survival = evaluation
    constant = np.full(len(days), constant_risk)
    estimates = {}
    for name, scores in (("original", before), ("recalibrated", after)):
        estimates[name] = {**metric_values(days, states, scores, weights, HORIZON),
                           "mean_probability": float(scores.mean()),
                           "uncertainty": bootstrap_intervals(days, states, scores, constant, horizon=HORIZON)}
    return {"censoring_survival": survival, "observed_cif": aalen_johansen(days, states, HORIZON),
            "constant_reference": {"probability": constant_risk, **metric_values(days, states, constant, weights, HORIZON)},
            "estimates": estimates, "difference_recalibrated_minus_original": {
                key: estimates["recalibrated"][key] - estimates["original"][key]
                for key in ("auc", "brier", "calibration_gap")},
            "paired_brier_uncertainty": paired_brier_interval(days, states, before, after, HORIZON)}


def evaluate_subgroups(rows, before, after, constant_risk):
    categories = {"site": [row["site_id"] for row in rows],
                  "age": ["25–64" if row["age_years"] < 65 else "65–74" for row in rows],
                  "recorded_sex": [{0: "male", 1: "female", None: "missing"}[row["female"]] for row in rows]}
    output = {}
    for name, values in categories.items():
        output[name] = {}
        for group in sorted(set(values)):
            mask = np.array([value == group for value in values])
            subset = [row for row, selected in zip(rows, mask, strict=True) if selected]
            summary = describe(subset)
            try:
                evaluation = support(subset, summary)
            except ValueError as error:
                summary["metrics_unavailable"] = str(error)
            else:
                summary.update(evaluate(before[mask], after[mask], constant_risk, evaluation))
            output[name][group] = summary
    return output


def smoke_rows():
    """Create invented timelines for checking the frozen inference and reporting path."""
    rng = np.random.default_rng(1801)
    rows = []
    for index in range(480):
        case = index % 12
        age = rng.integers(52, 75)
        values = (f"fictional-{index}", f"fictional-{index // 240}", str(1996 + index % 3), "0", "absent", "verified",
                  "1800" if case == 0 else "4000", "800" if case in {1, 2, 3} else "",
                  "1000" if case in {4, 5} else "", str(age), str(int(rng.integers(0, 2))),
                  str(rng.integers(100, 180)), str(rng.integers(60, 100)), str(rng.integers(55, 95)),
                  "" if index % 13 == 0 else str(rng.integers(0, 2)))
        rows.append(dict(zip(FIELDS, values, strict=True)))
    return rows


def run(args):
    plan_path = PLAN_ROOT / "analysis_plan.json"
    plan = read_json(plan_path)
    fixed = {"analysis_id": ANALYSIS_ID, "horizon_days": HORIZON, "index_years": list(INDEX_YEARS),
             "predictors": list(PREDICTORS), "support_floors": SUPPORT["test"],
             "minimum_censoring_survival": MIN_CENSOR_SURVIVAL, "bootstrap_seed": BOOTSTRAP_SEED,
             "bootstrap_replicates": BOOTSTRAP_REPLICATES}
    if any(plan.get(key) != expected for key, expected in fixed.items()):
        raise ValueError("Validation settings differ from the prespecified protocol.")
    if args.smoke:
        base = PLAN_ROOT / "fixtures"
    elif args.bundle:
        base = LOCAL / "private_nhefs_transfer_runs"
    else:
        base = PLAN_ROOT / "blocked"
    output = child_directory(base, args.name)
    output.mkdir(exist_ok=False, parents=True)
    status = {"analysis_id": ANALYSIS_ID, "horizon_days": HORIZON, "plan_sha256": sha256(plan_path),
              "mode": "fictional" if args.smoke else "primary", "model_fits": 0, "real_patients_scored": 0}
    try:
        if args.smoke:
            source_rows = smoke_rows()
        elif args.bundle:
            root = child_directory(LOCAL / "approved_nhefs_transfer", args.bundle)
            source_rows, status["manifest_sha256"] = load_approved_bundle(root)
        else:
            raise ValueError("Require an approved ARIC Visit 4 release and reviewed mortality, surveillance, predictor and admission-code mappings.")
        rows, summary = audit_rows(source_rows)
        write_json(output / "cohort_audit.json", summary)
        evaluation = support(rows, summary)
        days, states, _, _ = evaluation
        if any(count == len(rows) for count in summary["missing_predictors"].values()):
            raise ValueError("At least one required predictor is missing for the entire cohort.")
        model, mapping, cuts = load_frozen_models(plan)
        status["frozen_sha256"] = plan["frozen_sha256"]
        before = model.predict_risk(rows)
        after = mapping.predict(before)
        status.update(patients_scored=len(rows), real_patients_scored=0 if args.smoke else len(rows))
        metrics = evaluate(before, after, model.training_incidence, evaluation)
        metrics["mode"] = status["mode"]
        metrics["calibration_bins"] = paired_calibration_bins(None, before, after, days, states, HORIZON, cuts=cuts)
        metrics["subgroups"] = evaluate_subgroups(rows, before, after, model.training_incidence)
        write_json(output / "metrics.json", metrics)
        status["status"] = "fixture_verified" if args.smoke else "independent_validation_complete"
    except (ValueError, OSError, KeyError, TypeError) as error:
        status.update(status="fixture_failed" if args.smoke else "primary_blocked", reason=str(error))
    write_json(output / "status.json", status)
    print(f"{status['status']} | {output.relative_to(Path(__file__).resolve().parent)}")
    if "reason" in status:
        print(status["reason"])
    return 2 if "reason" in status else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Score fictional rows with both frozen versions.")
    mode.add_argument("--bundle", help="Approved and mapped ARIC Visit 4 bundle name.")
    parser.add_argument("--name", required=True, help="Unique run name.")
    try:
        return run(parser.parse_args())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"NHEFS transfer stopped: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
