"""Verify development-only recalibration, aligned bins and uncertainty."""
import numpy as np
import pytest

import src.risk_calibration as calibration
from recalibrate_nhefs_risk import HORIZON, check_baseline


def test_recalibration_recovers_known_probabilities_and_weights():
    # Groups contain 10% and 40% known cases. Deaths are known non-cases.
    states = np.array((["event"] + ["competing_death"] * 9)
                      + (["event"] * 4 + ["event_free"] * 6)
                      + ["right_censored"])
    days = np.where(states == "right_censored", 0, np.where(states == "event_free", 100, 30))
    scores = np.array([.2] * 10 + [.3] * 10 + [.95])
    fitted = calibration.fit_logistic_calibration(scores, days, states, 100)
    assert fitted.predict([.2, .3]) == pytest.approx([.1, .4], abs=1e-7)
    assert np.all(np.diff(fitted.predict([0, .1, .2, .3, .4, 1])) > 0)
    other = calibration.fit_logistic_calibration(np.r_[scores[:-1], .01], days, states, 100)
    assert fitted == other


def test_recalibration_rejects_reversed_ranking():
    scores = np.array([.2] * 10 + [.3] * 10)
    states = np.array(["event"] * 8 + ["event_free"] * 2 + ["event"] * 4 + ["event_free"] * 6)
    days = np.where(states == "event", 30, 100)
    with pytest.raises(ValueError, match="positive slope"):
        calibration.fit_logistic_calibration(scores, days, states, 100)


def test_cross_fitting_hides_scored_patients_and_is_reproducible(monkeypatch):
    rows = [{"patient_id": str(i), "status": "event" if i % 2 else "event_free",
             "observed_days": 10 if i % 2 else 100} for i in range(30)]
    memberships = []

    def fit(train, predictors, *, cuts):
        seen = {row["patient_id"] for row in train}

        class Model:
            def predict_risk(self, validation):
                validation = {row["patient_id"] for row in validation}
                assert not seen & validation
                memberships.append(validation)
                return np.full(len(validation), .2)

        return Model()

    monkeypatch.setattr(calibration, "fit_risk_model", fit)
    first, folds = calibration.cross_fitted_predictions(rows, (), (0, 100))
    assert len(folds) == 5
    assert sum(len(group) for group in memberships) == len(set.union(*memberships)) == 30
    memberships.clear()
    second, second_folds = calibration.cross_fitted_predictions(rows, (), (0, 100))
    assert np.array_equal(first, second) and folds == second_folds
    with pytest.raises(ValueError, match="one row"):
        calibration.cross_fitted_predictions([*rows, rows[0]], (), (0, 100))


def test_paired_bins_keep_membership_when_probabilities_change():
    original = np.linspace(.01, .2, 100)
    updated = original * 3
    states = np.full(100, "event_free")
    days = np.full(100, 100)
    bins = calibration.paired_calibration_bins(original, original, updated, days, states, 100)
    assert [row["n"] for row in bins] == [20] * 5
    assert bins[-1]["mean_recalibrated"] == pytest.approx(3 * bins[-1]["mean_original"])
    assert bins[-1]["observed_cif"] == 0


def test_paired_bootstrap_zero_difference_is_exact():
    scores = np.linspace(.1, .3, 20)
    states = np.array(["event"] * 10 + ["event_free"] * 10)
    days = np.where(states == "event", 30, 100)
    result = calibration.paired_brier_interval(days, states, scores, scores, 100, replicates=10)
    assert result == {"valid_replicates": 10, "requested_replicates": 10, "interval_95pct": [0, 0]}


def test_check_baseline_rejects_inconsistent_source_or_outcomes():
    audit = {"status": "real_historical_evaluation_complete", "horizon_days": HORIZON,
             "followup_design": "consecutive_completed_waves", "source_sha256": {"test": "hash"},
             "development_support": {str(HORIZON): {"event": 2}}, "evaluation_support": {"event": 1}}
    check_baseline(audit, audit, {"event": 2}, {"event": 1})
    with pytest.raises(ValueError, match="differ"):
        check_baseline(audit, {"source_sha256": {}}, {"event": 2}, {"event": 1})
    with pytest.raises(ValueError, match="differ"):
        check_baseline(audit, audit, {"event": 2}, {"event": 0})
