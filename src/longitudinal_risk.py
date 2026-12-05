"""Clinical-only, competing-risk baseline for the locked ADHF endpoint."""

from collections import Counter
from dataclasses import dataclass
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .longitudinal_cohort import FEATURES, HORIZON

PREDICTORS = ("age_years", *FEATURES)
STATES = ("event", "competing_death", "right_censored", "event_free")
CUTS = (0, 90, 180, 270, HORIZON)
RATE_ALPHA = 0.1
SUPPORT = {"train": {"event": 50, "competing_death": 20, "event_free": 50},
           "test": {"event": 25, "competing_death": 10, "event_free": 25}}
MIN_CENSOR_SURVIVAL = 0.10
MIN_CALIBRATION_PATIENTS = 20
BOOTSTRAP_SEED = 1402
BOOTSTRAP_REPLICATES = 300


def clinical_matrix(rows, predictors=PREDICTORS):
    """Take only the requested pre-index values from already audited rows."""
    values = np.array([[row[name] for name in predictors] for row in rows], dtype=float)
    if values.ndim != 2 or np.isinf(values).any():
        raise ValueError("Expected baseline predictors with finite values or missing entries.")
    return values


def outcomes(rows, horizon=HORIZON):
    """Use the original audit states and inclusive elapsed days."""
    days = np.array([row["observed_days"] for row in rows])
    states = np.array([row["status"] for row in rows])
    if not len(days) or days.dtype.kind not in "iu" or not np.isin(states, STATES).all():
        raise ValueError("Require analyzable, audited outcome states and integer elapsed days.")
    if (np.any((days < 0) | (days > horizon)) or np.any((states == "event_free") & (days != horizon))
            or np.any((states == "right_censored") & (days == horizon))
            or np.any((days == 0) & (states != "right_censored"))):
        raise ValueError("Outcome state and follow-up day do not agree.")
    return days, states


def split_by_site(records, sites, held_out_sites):
    """Assign entire sites using metadata only and account for all exclusions."""
    identifiers = [row["patient_id"] for row in records]
    if len(set(identifiers)) != len(identifiers) or set(identifiers) != sites.keys():
        raise ValueError("Site mapping must cover each audited patient exactly once.")
    all_sites = set(sites.values())
    if not held_out_sites or not held_out_sites < all_sites:
        raise ValueError("Hold out at least one known site and reserve at least one other for fitting.")
    assigned = {"train": [], "test": []}
    counts = {"train": Counter(), "test": Counter()}
    manifest = []
    for row in records:
        patient = row["patient_id"]
        site = sites[patient]
        partition = "test" if site in held_out_sites else "train"
        state = row["status"]
        include = state in STATES
        if include:
            assigned[partition].append(row)
        counts[partition][state] += 1
        manifest.append({"patient_id": patient, "site_id": site, "partition": partition,
                         "model_eligible": include})
    return assigned, {key: dict(value) for key, value in counts.items()}, manifest


def daily_counts(days, states, horizon=HORIZON):
    """At risk at the start of each elapsed day, including ties that day."""
    end = np.bincount(days, minlength=horizon + 1)
    at_risk = np.cumsum(end[::-1])[::-1]
    counts = {state: np.bincount(days[states == state], minlength=horizon + 1) for state in STATES}
    return at_risk, counts


def aalen_johansen(days, states, horizon=HORIZON):
    """Estimate ADHF cumulative incidence with death as a separate terminal event."""
    at_risk, counts = daily_counts(days, states, horizon)
    denominator = np.maximum(at_risk, 1)
    event_hazard = counts["event"] / denominator
    exit_hazard = (counts["event"] + counts["competing_death"]) / denominator
    survival_before = np.r_[1.0, np.cumprod(1.0 - exit_hazard)[:-1]]
    return float(survival_before @ event_hazard)


def censoring_weights(days, states, horizon=HORIZON):
    """Compute pooled reverse-KM weights with end-of-day censoring."""
    at_risk, counts = daily_counts(days, states, horizon)
    # ADHF, death and known event-free completion are observed through their day.
    censor_risk = at_risk - counts["event"] - counts["competing_death"] - counts["event_free"]
    censor_hazard = counts["right_censored"] / np.maximum(censor_risk, 1)
    survival = np.cumprod(1.0 - censor_hazard)
    horizon_survival = float(survival[horizon])
    if horizon_survival < MIN_CENSOR_SURVIVAL:
        raise ValueError(f"Censoring survival at day {horizon} is below the prespecified floor.")
    survival_before = np.r_[1.0, survival[:-1]]
    weights = np.zeros(len(days))
    terminal = (states == "event") | (states == "competing_death")
    weights[terminal] = 1.0 / survival_before[days[terminal]]
    weights[states == "event_free"] = 1.0 / horizon_survival
    return weights, horizon_survival


def support_problems(assigned):
    problems = []
    for partition, floors in SUPPORT.items():
        counts = Counter(row["status"] for row in assigned[partition])
        for state, minimum in floors.items():
            if counts[state] < minimum:
                problems.append(f"{partition} {state} support {counts[state]} is below {minimum}.")
    return problems


def exposure_table(features, days, states, cuts=CUTS):
    """Expand to one row per interval with positive exposure per patient."""
    limits = np.array(cuts[1:])
    starts = np.array(cuts[:-1])
    overlap = np.clip(days[:, None] - starts, 0, limits - starts)
    people, intervals = np.nonzero(overlap)
    design = np.column_stack((features[people], np.eye(len(limits))[intervals]))
    exposure = overlap[people, intervals] / cuts[-1]
    ends_here = (days[people] > starts[intervals]) & (days[people] <= limits[intervals])
    event = (states[people] == "event") & ends_here
    death = (states[people] == "competing_death") & ends_here
    return design, exposure, event, death


def integrate_rates(event_rate, death_rate, cuts=CUTS):
    """Propagate event-free survival and first-event incidence through each bin."""
    if (event_rate.shape != death_rate.shape or event_rate.ndim != 2
            or event_rate.shape[1] != len(cuts) - 1 or not np.isfinite(event_rate).all()
            or not np.isfinite(death_rate).all() or (event_rate < 0).any() or (death_rate < 0).any()):
        raise ValueError("Need aligned finite nonnegative cause-specific rates for every interval.")
    total = event_rate + death_rate
    mass = -np.expm1(-total * (np.diff(cuts) / cuts[-1]))
    share = np.divide(event_rate, total, out=np.zeros_like(total, dtype=float), where=total > 0)
    survival = np.cumprod(np.column_stack((np.ones(len(total)), 1 - mass)), axis=1)
    return (survival[:, :-1] * share * mass).sum(axis=1)


@dataclass
class ClinicalRiskModel:
    """Fitted baseline transformation, two rates, and the marginal comparator."""

    preprocessor: object
    adhf: PoissonRegressor
    death: PoissonRegressor
    training_incidence: float
    predictors: tuple[str, ...] = PREDICTORS
    cuts: tuple[int, ...] = CUTS

    def predict_risk(self, rows):
        features = self.preprocessor.transform(clinical_matrix(rows, self.predictors))
        intervals = np.eye(len(self.cuts) - 1)
        design = np.column_stack((np.repeat(features, len(intervals), axis=0),
                                  np.tile(intervals, (len(rows), 1))))
        shape = len(rows), len(intervals)
        return integrate_rates(self.adhf.predict(design).reshape(shape), self.death.predict(design).reshape(shape), self.cuts)


def fit_clinical_risk(rows):
    return fit_risk_model(rows, PREDICTORS)


def fit_risk_model(rows, predictors, *, cuts=CUTS):
    """Use the same competing-risk estimator with a prescribed predictor list."""
    if len(cuts) < 2 or cuts[0] != 0 or any(b <= a for a, b in zip(cuts, cuts[1:])):
        raise ValueError("Require strictly increasing risk intervals that start on day zero.")
    days, states = outcomes(rows, cuts[-1])
    values = clinical_matrix(rows, predictors)
    if np.isnan(values).all(axis=0).any():
        raise ValueError("At least one value for every predictor is required in development.")
    if not {"event", "competing_death"} <= set(states):
        raise ValueError("Both event types are required for the competing-risk baseline.")
    preprocessor = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    features = preprocessor.fit_transform(values)
    design, exposure, event, death = exposure_table(features, days, states, cuts)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=ConvergenceWarning)
        try:
            adhf = PoissonRegressor(alpha=RATE_ALPHA, max_iter=500).fit(design, event / exposure, sample_weight=exposure)
            competing = PoissonRegressor(alpha=RATE_ALPHA, max_iter=500).fit(design, death / exposure, sample_weight=exposure)
        except ConvergenceWarning as error:
            raise ValueError("Prespecified competing-risk model did not converge.") from error
    return ClinicalRiskModel(preprocessor, adhf, competing, aalen_johansen(days, states, cuts[-1]), tuple(predictors), tuple(cuts))


def metric_values(days, states, scores, weights, horizon=HORIZON):
    is_event = states == "event"
    scored = weights > 0
    if len(scores) != len(days) or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Require aligned predictions in the unit interval.")
    auc = None
    if len(np.unique(is_event[scored])) == 2:
        auc = float(roc_auc_score(is_event[scored], scores[scored], sample_weight=weights[scored]))
    return {"auc": auc, "brier": float(np.mean(weights * (is_event - scores) ** 2)),
            "calibration_gap": float(scores.mean()) - aalen_johansen(days, states, horizon)}


def calibration_table(train_scores, scores, days, states, horizon=HORIZON, *, cuts=None):
    """Use training quintiles or previously frozen boundaries and suppress unsupported bins."""
    if cuts is None:
        cuts = np.unique(np.quantile(train_scores, [.2, .4, .6, .8]))
        cuts = cuts[(cuts > train_scores.min()) & (cuts < train_scores.max())]
    bounds = [0.0, *cuts.tolist(), 1.0]
    membership = np.searchsorted(cuts, scores, side="right")
    rows = []
    for index, (lower, upper) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        mask = membership == index
        bin_days, bin_states = days[mask], states[mask]
        n = int(mask.sum())
        observed, reason = None, None
        if n < MIN_CALIBRATION_PATIENTS:
            reason = "too_few_patients"
        else:
            try:
                censoring_weights(bin_days, bin_states, horizon)
                observed = aalen_johansen(bin_days, bin_states, horizon)
            except ValueError:
                reason = "insufficient_censoring_survival"
        rows.append({"bin": index + 1, "lower": lower, "upper": upper, "n": n,
                     "adhf": int((bin_states == "event").sum()),
                     "competing_death": int((bin_states == "competing_death").sum()),
                     "right_censored": int((bin_states == "right_censored").sum()),
                     "event_free": int((bin_states == "event_free").sum()),
                     "mean_prediction": float(scores[mask].mean()) if n else None,
                     "observed_cif": observed, "unavailable_reason": reason})
    return rows


def bootstrap_intervals(days, states, scores, comparator, *, replicates=BOOTSTRAP_REPLICATES, horizon=HORIZON):
    """Paired evaluation-patient resamples with fixed predictions."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    quantities = ("auc", "brier", "calibration_gap", "brier_difference_vs_constant")
    samples = {key: [] for key in quantities}
    for _ in range(replicates):
        pick = rng.integers(len(days), size=len(days))
        sample_days, sample_states = days[pick], states[pick]
        try:
            weights, _ = censoring_weights(sample_days, sample_states, horizon)
        except ValueError:
            continue
        model = metric_values(sample_days, sample_states, scores[pick], weights, horizon)
        constant = metric_values(sample_days, sample_states, comparator[pick], weights, horizon)
        model["brier_difference_vs_constant"] = model["brier"] - constant["brier"]
        for key in quantities:
            if model[key] is not None:
                samples[key].append(model[key])
    return {key: {"valid_replicates": len(values),
                  "interval_95pct": np.quantile(values, [.025, .975]).tolist()
                  if len(values) >= max(2, .8 * replicates) else None}
            for key, values in samples.items()}
