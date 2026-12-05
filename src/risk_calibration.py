"""Development-only recalibration for a fixed-horizon competing-risk prediction."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedKFold

from .longitudinal_risk import (
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, calibration_table, censoring_weights,
    fit_risk_model, outcomes,
)

FOLDS = 5
FOLD_SEED = 42


@dataclass(frozen=True)
class LogisticCalibration:
    """Map estimated risk p to expit(intercept + slope * logit(p))."""

    intercept: float
    slope: float

    def __post_init__(self):
        if not np.isfinite([self.intercept, self.slope]).all() or self.slope <= 0:
            raise ValueError("Recalibration requires a finite intercept and a positive slope.")

    def predict(self, scores):
        scores = np.asarray(scores, dtype=float)
        if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError("Expected finite baseline probabilities in [0, 1].")
        return expit(self.intercept + self.slope * logit(scores))


def cross_fitted_predictions(rows, predictors, cuts):
    """Score each development patient exactly once with a model that excluded them."""
    identifiers = [row["patient_id"] for row in rows]
    if len(set(identifiers)) != len(rows):
        raise ValueError("Cross-fitting requires one row per development patient.")
    _, states = outcomes(rows, cuts[-1])
    if np.unique(states, return_counts=True)[1].min() < FOLDS:
        raise ValueError("Each observed outcome state must support five stratified folds.")
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=FOLD_SEED)
    scores = np.full(len(rows), np.nan)
    fold_report = []
    for train_index, valid_index in splitter.split(states, states):
        model = fit_risk_model([rows[i] for i in train_index], predictors, cuts=cuts)
        if np.isfinite(scores[valid_index]).any():
            raise RuntimeError("An out-of-fold patient was scored twice.")
        scores[valid_index] = model.predict_risk([rows[i] for i in valid_index])
        fold_report.append({"train_n": len(train_index), "validation_n": len(valid_index),
                            "validation_events": int((states[valid_index] == "event").sum())})
    if not np.isfinite(scores).all():
        raise RuntimeError("An out-of-fold patient is missing a finite prediction.")
    return scores, fold_report


def fit_logistic_calibration(scores, days, states, horizon):
    """Fit one weighted logit correction. Censored cases have no known binary outcome."""
    scores = np.asarray(scores, dtype=float)
    if (scores.shape != days.shape or not np.isfinite(scores).all()
            or ((scores <= 0) | (scores >= 1)).any()):
        raise ValueError("Fit requires aligned baseline probabilities strictly between 0 and 1.")
    weights, _ = censoring_weights(days, states, horizon)
    known = weights > 0
    target = (states[known] == "event").astype(float)
    weight = weights[known] / weights[known].sum()
    x = logit(scores[known])
    if len(np.unique(target)) != 2 or np.ptp(x) == 0:
        raise ValueError("Recalibration requires both known outcomes and varying scores.")
    design = np.column_stack((np.ones(len(x)), x))

    def loss(parameters):
        eta = design @ parameters
        objective = weight @ (np.logaddexp(0, eta) - target * eta)
        gradient = design.T @ (weight * (expit(eta) - target))
        return objective, gradient

    fit = minimize(loss, [0.0, 1.0], jac=True, method="BFGS", options={"gtol": 1e-9})
    if not fit.success:
        raise ValueError("The prespecified logistic recalibration did not converge.")
    return LogisticCalibration(*map(float, fit.x))


def paired_calibration_bins(train_scores, before, after, days, states, horizon, *, cuts=None):
    """Compare both predictions in the original development-defined risk groups."""
    rows = calibration_table(train_scores, before, days, states, horizon, cuts=cuts)
    groups = np.searchsorted([row["upper"] for row in rows[:-1]], before, side="right")
    for index, row in enumerate(rows):
        row["hf_related_admissions"] = row.pop("adhf")
        row["mean_original"] = row.pop("mean_prediction")
        row["mean_recalibrated"] = float(after[groups == index].mean()) if row["n"] else None
    return rows


def paired_brier_interval(days, states, before, after, horizon, *, replicates=BOOTSTRAP_REPLICATES):
    """Resample evaluation patients in pairs, recomputing censoring weights each time."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    event = states == "event"
    difference = (event - after) ** 2 - (event - before) ** 2
    samples = []
    for _ in range(replicates):
        indices = rng.integers(len(days), size=len(days))
        try:
            weights, _ = censoring_weights(days[indices], states[indices], horizon)
        except ValueError:
            continue
        samples.append(float(np.mean(weights * difference[indices])))
    return {"valid_replicates": len(samples), "requested_replicates": replicates,
            "interval_95pct": np.quantile(samples, [.025, .975]).tolist()
            if len(samples) >= max(2, .8 * replicates) else None}
