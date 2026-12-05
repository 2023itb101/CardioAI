"""Compare one development-fitted adjustment with the frozen real NHEFS baseline."""
import argparse
from dataclasses import asdict
import json

import joblib
import numpy as np

from audit_longitudinal import write_csv, write_json
from src.longitudinal_cohort import sha256
from src.longitudinal_risk import aalen_johansen, censoring_weights, metric_values, outcomes
from src.risk_calibration import (
    FOLDS, FOLD_SEED, LogisticCalibration, cross_fitted_predictions,
    fit_logistic_calibration, paired_brier_interval, paired_calibration_bins,
)
from train_nhefs_risk import (
    CACHE, EXPLORATORY_CUTS, OUTPUT, PREDICTORS, build_timelines, horizon_rows, split_timelines,
)

RESULTS = OUTPUT / "recalibration"
CHECKPOINT = CACHE.parent / "nhefs_models/clinical.joblib"
HORIZON = EXPLORATORY_CUTS[-1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_baseline(audit, inventory, train_counts, test_counts):
    """Require the exact input release and original outcome support in both partitions."""
    if (audit["status"] != "real_historical_evaluation_complete"
            or audit["horizon_days"] != HORIZON
            or audit["followup_design"] != "consecutive_completed_waves"
            or audit["source_sha256"] != inventory["source_sha256"]
            or audit["development_support"][str(HORIZON)] != train_counts
            or audit["evaluation_support"] != test_counts):
        raise ValueError("Cached data and outcome counts differ from the original NHEFS run.")


def calibration_plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    supported = [row for row in rows if row["observed_cif"] is not None]
    if not supported:
        raise ValueError("No calibration bins can be plotted.")
    observed = [100 * row["observed_cif"] for row in supported]
    original = [100 * row["mean_original"] for row in supported]
    recalibrated = [100 * row["mean_recalibrated"] for row in supported]
    upper = 1.10 * max(observed + original + recalibrated)

    fig, axes = plt.subplots(figsize=(6.6, 5.3), layout="constrained")
    axes.plot([0, upper], [0, upper], linestyle="--", color="#657481", label="Perfect calibration")
    axes.plot(original, observed, marker="o", color="#26537e", label="Original")
    axes.plot(recalibrated, observed, marker="s", color="#aa5028", label="Recalibrated")
    axes.set(xlim=(0, upper), ylim=(0, upper), xlabel="Mean predicted probability (%)",
             ylabel="Observed cumulative incidence (%)")
    fig.suptitle("NHEFS 10-year HF hospitalization")
    axes.set_title("Historical temporal evaluation with paired risk groups", fontsize=9, color="#485766")
    axes.grid(alpha=.2)
    axes.legend(loc="upper left")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run():
    plan_path = RESULTS / "analysis_plan.json"
    plan = read_json(plan_path)
    if (plan["horizon_days"] != HORIZON or plan["cross_fit"]["folds"] != FOLDS
            or plan["cross_fit"]["seed"] != FOLD_SEED):
        raise ValueError("Recalibration settings differ from the recorded plan.")
    audit_path = OUTPUT / "cohort_audit.json"
    metrics_path = OUTPUT / "metrics.json"
    audit = read_json(audit_path)
    checkpoint_hash = sha256(CHECKPOINT)
    if checkpoint_hash != audit["checkpoint_sha256"]:
        raise ValueError("Saved NHEFS checkpoint does not match the original audit hash.")
    timelines, inventory = build_timelines(CACHE)
    train_timelines, test_timelines = split_timelines(timelines)
    train, train_counts = horizon_rows(train_timelines, HORIZON)
    test, test_counts = horizon_rows(test_timelines, HORIZON)
    check_baseline(audit, inventory, train_counts, test_counts)
    if len(train) != audit["train_n"] or len(test) != audit["test_n"]:
        raise ValueError("Patient counts differ from the original NHEFS run.")

    model = joblib.load(CHECKPOINT)
    if model.predictors != PREDICTORS or model.cuts != EXPLORATORY_CUTS:
        raise ValueError("Unexpected prediction horizon or baseline input schema.")
    train_days, train_states = outcomes(train, HORIZON)
    out_of_fold, folds = cross_fitted_predictions(train, PREDICTORS, EXPLORATORY_CUTS)
    mapping = fit_logistic_calibration(out_of_fold, train_days, train_states, HORIZON)
    parameters = asdict(mapping)

    test_days, test_states = outcomes(test, HORIZON)
    before = model.predict_risk(test)
    after = mapping.predict(before)
    weights, _ = censoring_weights(test_days, test_states, HORIZON)
    frozen_scores = metric_values(test_days, test_states, before, weights, HORIZON)
    baseline = read_json(metrics_path)["clinical"]
    if not all(np.isclose(frozen_scores[key], baseline[key], rtol=0, atol=1e-12) for key in baseline):
        raise ValueError("Original evaluation metrics could not be reproduced.")
    updated_scores = metric_values(test_days, test_states, after, weights, HORIZON)
    if not np.isclose(updated_scores["auc"], frozen_scores["auc"], rtol=0, atol=1e-12):
        raise ValueError("The monotone correction did not retain the original ranking metric.")
    rows = paired_calibration_bins(model.predict_risk(train), before, after, test_days, test_states, HORIZON)
    interval = paired_brier_interval(test_days, test_states, before, after, HORIZON)
    model_file = RESULTS / "mapping.json"
    write_json(model_file, {"equation": "expit(intercept + slope * logit(original_probability))",
                           "parameters": parameters, "baseline_checkpoint_sha256": checkpoint_hash,
                           "horizon_days": HORIZON})
    restored = LogisticCalibration(**read_json(model_file)["parameters"])
    if not np.array_equal(restored.predict(before), after):
        raise RuntimeError("Reloaded mapping changed evaluation predictions.")

    write_csv(RESULTS / "calibration_bins.csv", tuple(rows[0]),
              (tuple(row.values()) for row in rows))
    calibration_plot(rows, RESULTS / "calibration.png")
    metrics = {
        "status": "complete_exploratory_historical_evaluation",
        "horizon_days": HORIZON, "train_n": len(train), "evaluation_n": len(test),
        "evaluation_events": test_counts["event"], "development_folds": folds,
        "evaluation_observed_incidence": aalen_johansen(test_days, test_states, HORIZON),
        "evaluation_mean_original": float(before.mean()),
        "evaluation_mean_recalibrated": float(after.mean()),
        "original": frozen_scores, "recalibrated": updated_scores,
        "brier_difference": updated_scores["brier"] - frozen_scores["brier"],
        "paired_brier_difference_bootstrap": interval,
        "baseline_metrics_reproduced": True, "mapping_reload_exact": True,
        "sha256": {"analysis_plan": sha256(plan_path), "frozen_audit": sha256(audit_path),
                   "frozen_metrics": sha256(metrics_path), "frozen_checkpoint": checkpoint_hash,
                   "mapping": sha256(model_file)},
    }
    write_json(RESULTS / "metrics.json", metrics)
    print(json.dumps({key: metrics[key] for key in ("train_n", "evaluation_n", "original", "recalibrated",
                                                   "brier_difference", "paired_brier_difference_bootstrap")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        run()
    except (OSError, ValueError) as error:
        parser.exit(2, f"NHEFS recalibration stopped: {error}\n")
