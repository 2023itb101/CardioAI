"""Run the preregistered clinical ADHF baseline or its fictional smoke workflow."""

import argparse
from importlib.metadata import version
import json
import platform
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import joblib
import numpy as np

from audit_longitudinal import LOCAL, RESULTS, child_directory, write_csv, write_json
from src.longitudinal_cohort import FEATURES, HORIZON, PROTOCOL_ID, SCHEMAS, audit_bundle, read_table, sha256
from src.longitudinal_risk import (
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, CUTS, MIN_CALIBRATION_PATIENTS, MIN_CENSOR_SURVIVAL,
    PREDICTORS, RATE_ALPHA, SUPPORT, aalen_johansen, bootstrap_intervals, calibration_table,
    censoring_weights, fit_clinical_risk, metric_values, outcomes, split_by_site, support_problems,
)

PLAN_ROOT = RESULTS / "risk_baseline"
ANALYSIS_ID = "cardioai-adhf-risk-baseline-v1"
FIXTURE_SEED = 1401
SITE_FIELDS = ("patient_id", "site_id")
SPLIT_FIELDS = (*SITE_FIELDS, "partition", "model_eligible")


def read_json(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object.")
    return data


def check_analysis_plan():
    path = PLAN_ROOT / "analysis_plan.json"
    plan = read_json(path)
    endpoint = read_json(RESULTS / "protocol.json")
    floors = {**SUPPORT, "minimum_censoring_survival_at_horizon": MIN_CENSOR_SURVIVAL,
              "minimum_patients_per_calibration_bin": MIN_CALIBRATION_PATIENTS}
    if (plan["analysis_id"] != ANALYSIS_ID or plan["endpoint_protocol_id"] != PROTOCOL_ID
            or endpoint["protocol_id"] != PROTOCOL_ID or endpoint["horizon_days"] != HORIZON
            or tuple(plan["predictors"]) != PREDICTORS or tuple(endpoint["baseline_predictors"]) != PREDICTORS
            or tuple(plan["model"]["cut_points_days"]) != CUTS or plan["model"]["ridge_alpha"] != RATE_ALPHA
            or plan["support_floors"] != floors
            or plan["metrics"]["bootstrap_seed"] != BOOTSTRAP_SEED
            or plan["metrics"]["bootstrap_replicates"] != BOOTSTRAP_REPLICATES):
        raise ValueError("The estimator or workflow disagrees with the frozen analysis plan.")
    return sha256(path)


def load_design(root, *, smoke):
    paths = {key: (root / name).resolve() for key, name in
             (("design", "risk_design.json"), ("manifest", "manifest.json"), ("sites", "risk_sites.csv"))}
    if any(path.parent != root or not path.is_file() for path in paths.values()):
        raise ValueError("Supply local manifest.json, risk_design.json and risk_sites.csv in the bundle.")
    design = read_json(paths["design"])
    manifest = read_json(paths["manifest"])
    source = urlsplit(manifest.get("source_url", ""))
    if not smoke and (source.scheme, source.netloc, source.path.rstrip("/")) != (
            "https", "biolincc.nhlbi.nih.gov", "/studies/aric"):
        raise ValueError("The primary protocol requires an approved BioLINCC ARIC release.")
    if (design.get("analysis_id") != ANALYSIS_ID or design.get("assignment_reviewed") is not True
            or design.get("cohort_manifest_sha256") != sha256(paths["manifest"])
            or design.get("site_inventory_sha256") != sha256(paths["sites"])):
        raise ValueError("Risk design must be reviewed, versioned and hash-bound to the cohort and site inventory.")
    evidence = ("site_mapping_evidence", "visit_calendar_evidence", "selection_basis")
    if any(not isinstance(design.get(key), str) or not design[key].strip() for key in evidence):
        raise ValueError("Document site mapping, index-calendar provenance and score-blind site selection.")
    holdout = design.get("held_out_sites")
    if (not isinstance(holdout, list) or not holdout
            or any(not isinstance(site, str) or not site or site.strip() != site for site in holdout)
            or len(holdout) != len(set(holdout))):
        raise ValueError("Declare each nonempty held-out site ID exactly once.")
    rows = read_table(paths["sites"], SITE_FIELDS)
    sites = {row["patient_id"]: row["site_id"] for row in rows}
    if len(sites) != len(rows) or any(not site or site.strip() != site for site in sites.values()):
        raise ValueError("Site inventory must have one nonempty site per patient.")
    return sites, set(holdout), sha256(paths["design"])


def make_risk_fixture(root):
    """Create reproducible invented data, including both events and censoring."""
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(FIXTURE_SEED)
    patients, events, measures, sites = [], [], [], []
    units = tuple(FEATURES.values())
    for i in range(1080):
        patient_id = f"fictional-{i:04d}"
        sites.append((patient_id, f"site-{i % 3}"))
        index = 100
        age = int(rng.integers(55, 86))
        sbp = round(float(rng.normal(132, 15)), 1)
        diabetes = int(rng.random() < .25)
        history = "known_hf" if i % 97 == 0 else "no_known_hf"
        rate = .25 * np.exp(.04 * (age - 70) + .023 * (sbp - 132) + .7 * diabetes)
        adhf_day = int(rng.exponential(HORIZON / rate)) + 1
        death_day = int(rng.exponential(HORIZON / (.19 * np.exp(.05 * (age - 70))))) + 1
        end = int(rng.integers(30, HORIZON)) if rng.random() < .19 else HORIZON
        if adhf_day <= min(death_day, end):
            event_kind = "probable_adhf" if i % 2 else "definite_adhf"
            events.append((patient_id, f"event-{i}", index + adhf_day, event_kind))
        patients.append((patient_id, index, age, history, index + end,
                         index + death_day if death_day <= HORIZON else ""))
        values = (sbp, round(float(rng.normal(74, 9)), 1), round(float(rng.normal(27, 4)), 1),
                  int(rng.integers(56, 91)), diabetes, int(rng.random() < .17))
        for j, (feature, value, unit) in enumerate(zip(FEATURES, values, units, strict=True)):
            if (i + j) % 19:
                measures.append((patient_id, f"measure-{i}-{j}", index - 2, index - 1, feature, value, unit))
    for name, rows in (("patients.csv", patients), ("events.csv", events), ("measurements.csv", measures)):
        write_csv(root / name, SCHEMAS[name], rows)
    descriptions = ("baseline_mapping", "patient_id_mapping", "endpoint_mapping", "surveillance_mapping",
                    "history_mapping", "time_axis_mapping", "death_mapping", "feature_availability_mapping",
                    "ecg_linkage_mapping")
    manifest = {"protocol_id": PROTOCOL_ID, "data_kind": "synthetic_fixture", "mapping_reviewed": True,
                "source_name": "Fictional CardioAI risk fixture", "source_release": "1",
                "source_url": "local fixture", "access_basis": "Deterministically generated fictional timelines",
                **dict.fromkeys(descriptions, "Defined by the fictional generator in train_longitudinal_risk.py."),
                "sha256": {name: sha256(root / name) for name in ("patients.csv", "events.csv", "measurements.csv")}}
    write_json(root / "manifest.json", manifest)
    write_csv(root / "risk_sites.csv", SITE_FIELDS, sites)
    write_json(root / "risk_design.json", {
        "analysis_id": ANALYSIS_ID, "assignment_reviewed": True, "held_out_sites": ["site-2"],
        "site_mapping_evidence": "Fictional site membership assigned by generator index.",
        "visit_calendar_evidence": "Fictional common baseline day.",
        "selection_basis": "Reserve fictional site 2 independently of outcomes.",
        "cohort_manifest_sha256": sha256(root / "manifest.json"),
        "site_inventory_sha256": sha256(root / "risk_sites.csv"),
    })


def save_rows(path, rows):
    fields = tuple(rows[0])
    write_csv(path, fields, ([row[key] for key in fields] for row in rows))


def run(args):
    start = perf_counter()
    plan_hash = check_analysis_plan()
    if args.smoke:
        root = child_directory(LOCAL / "risk_fixtures", args.name)
        output = child_directory(PLAN_ROOT / "fixtures", args.name)
        private = child_directory(LOCAL / "risk_fixture_outputs", args.name)
        if any(path.exists() for path in (root, output, private)):
            raise ValueError("Fixture or output exists. Choose a different run name.")
    elif args.bundle:
        root = child_directory(LOCAL / "approved", args.bundle)
        output = private = child_directory(LOCAL / "private_risk_runs", args.name)
    else:
        output = child_directory(PLAN_ROOT / "blocked", args.name)
    output.mkdir(parents=True, exist_ok=False)
    status = {"analysis_id": ANALYSIS_ID, "protocol_id": PROTOCOL_ID, "horizon_days": HORIZON,
              "mode": "fictional_fixture" if args.smoke else "primary",
              "status": "started", "real_cohort_evidence": False, "model_fitted": False,
              "analysis_plan_sha256": plan_hash, "endpoint_protocol_sha256": sha256(RESULTS / "protocol.json"),
              "software": {"python": platform.python_version(), **{name: version(name) for name in
                           ("numpy", "scikit-learn", "scipy", "joblib")}}}
    write_json(output / "status.json", status)
    try:
        if not args.bundle and not args.smoke:
            raise ValueError("No approved, reviewed ARIC Visit 5 bundle and site design were supplied.")
        if args.smoke:
            make_risk_fixture(root)
        if not root.is_dir():
            raise ValueError("The named approved ARIC bundle is missing.")
        sites, held_out, design_hash = load_design(root, smoke=args.smoke)
        cohort, records = audit_bundle(root, smoke=args.smoke)
        assigned, counts, split_manifest = split_by_site(records, sites, held_out)
        status.update(cohort_states_by_partition=counts, patients_audited=cohort["patients_audited"],
                      sites={"train": len(set(sites.values()) - held_out), "test": len(held_out)},
                      risk_design_sha256=design_hash, source_tables_sha256=cohort["source_tables_sha256"])
        problems = support_problems(assigned)
        if problems:
            status["support_failures"] = problems
            raise ValueError("Insufficient outcome support under the frozen site split.")
        days, states = outcomes(assigned["test"])
        try:
            _, train_censor_survival = censoring_weights(*outcomes(assigned["train"]))
        except ValueError as error:
            raise ValueError("Development censoring support does not reach the prespecified day-365 floor.") from error
        weights, test_censor_survival = censoring_weights(days, states)
        private.mkdir(parents=True, exist_ok=not args.smoke)
        save_rows(private / "split_manifest.csv", split_manifest)
        status["split_sha256"] = sha256(private / "split_manifest.csv")
        write_json(output / "status.json", status)

        model = fit_clinical_risk(assigned["train"])
        status["model_fitted"] = True
        scores = model.predict_risk(assigned["test"])
        train_scores = model.predict_risk(assigned["train"])
        comparator = np.full(len(scores), model.training_incidence)
        clinical = metric_values(days, states, scores, weights)
        constant = metric_values(days, states, comparator, weights)
        checkpoint = private / "clinical_baseline.joblib"
        joblib.dump(model, checkpoint)
        reloaded = joblib.load(checkpoint)
        np.testing.assert_array_equal(reloaded.predict_risk(assigned["test"]), scores)
        predictions = [(row["patient_id"], day, state, score, weight) for row, day, state, score, weight in
                       zip(assigned["test"], days, states, scores, weights, strict=True)]
        write_csv(private / "heldout_predictions.csv", ("patient_id", "observed_days", "status", "risk", "ipcw"), predictions)
        bins = calibration_table(train_scores, scores, days, states)
        save_rows(output / "calibration.csv", bins)
        metrics = {"scope": status["mode"], "train_patients": len(train_scores), "test_patients": len(scores),
                   "evaluation_states": {key: int((states == key).sum()) for key in ("event", "competing_death",
                                         "event_free", "right_censored")},
                   "censoring_survival_at_horizon": {"train": train_censor_survival, "test": test_censor_survival},
                   "ipcw_maximum": float(weights.max()),
                   "observed_test_cif": aalen_johansen(days, states), "mean_predicted_cif": float(scores.mean()),
                   "training_aj_constant": model.training_incidence, "clinical": clinical, "constant": constant,
                   "brier_difference_vs_constant": clinical["brier"] - constant["brier"],
                   "bootstrap": {"seed": BOOTSTRAP_SEED, "requested_replicates": BOOTSTRAP_REPLICATES,
                                 "intervals": bootstrap_intervals(days, states, scores, comparator)}}
        write_json(output / "metrics.json", metrics)
        status.update(status="fixture_verified" if args.smoke else "primary_evaluated",
                      real_cohort_evidence=not args.smoke, fixture_seed=FIXTURE_SEED if args.smoke else None,
                      checkpoint_sha256=sha256(checkpoint), checkpoint_prediction_parity=True)
    except (ValueError, OSError, AssertionError, KeyError, TypeError) as error:
        status.update(status="fixture_failed" if args.smoke else "primary_blocked", reason=str(error))
    status["runtime_seconds"] = perf_counter() - start
    write_json(output / "status.json", status)
    print(f"{status['status']} | {output.relative_to(LOCAL.parent.parent)}")
    if "reason" in status:
        print(status["reason"])
    return 0 if status["status"] in ("fixture_verified", "primary_evaluated") else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Use only fictional patient timelines.")
    mode.add_argument("--bundle", help="Reviewed BioLINCC ARIC bundle under data/longitudinal/approved.")
    parser.add_argument("--name", required=True, help="Unique run name.")
    try:
        return run(parser.parse_args())
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"Risk workflow stopped: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
