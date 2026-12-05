"""Exercise the locked longitudinal estimator without participant data."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import train_longitudinal_risk as cli
from src.longitudinal_cohort import audit_bundle, sha256
from src.longitudinal_risk import (
    CUTS, PREDICTORS, aalen_johansen, bootstrap_intervals, calibration_table, censoring_weights,
    exposure_table, fit_clinical_risk, integrate_rates, metric_values, outcomes, split_by_site,
    support_problems,
)


def test_competing_cumulative_incidence_matches_constant_hazard():
    event = np.full((2, len(CUTS) - 1), .23)
    death = np.array([[.12] * (len(CUTS) - 1), [0.] * (len(CUTS) - 1)])
    expected = [(.23 / .35) * (1 - np.exp(-.35)), 1 - np.exp(-.23)]
    np.testing.assert_allclose(integrate_rates(event, death), expected)
    np.testing.assert_array_equal(integrate_rates(event * 0, death * 0), [0, 0])


def test_exposure_counts_partial_intervals_and_boundary_events_once():
    features = np.array([[10.], [20.], [30.], [40.]])
    days = np.array([90, 91, 0, 365])
    states = np.array(["event", "competing_death", "right_censored", "event_free"])
    design, exposure, event, death = exposure_table(features, days, states)
    assert design[:, 0].tolist() == [10, 20, 20, 40, 40, 40, 40]
    np.testing.assert_allclose(exposure * 365, [90, 90, 1, 90, 90, 90, 95])
    assert np.flatnonzero(event).tolist() == [0]
    assert np.flatnonzero(death).tolist() == [2]


def test_aalen_johansen_ipcw_and_tied_end_of_day_censoring():
    days = np.array([0, 20, 20, 20, 60, 365])
    states = np.array(["right_censored", "right_censored", "event", "competing_death", "event", "event_free"])
    weights, horizon = censoring_weights(days, states)
    assert horizon == pytest.approx(5 / 9)
    np.testing.assert_allclose(weights, [0, 0, 1.2, 1.2, 1.8, 1.8])
    assert aalen_johansen(days, states) == pytest.approx(.5)
    perfect = metric_values(days, states, (states == "event").astype(float), weights)
    assert perfect == pytest.approx({"auc": 1, "brier": 0, "calibration_gap": -1 / 6})
    assert metric_values(days, states, np.full(len(days), .5), weights)["brier"] == pytest.approx(.25)


def test_competing_death_contributes_control_to_auc():
    days, states = np.array([30, 100, 365]), np.array(["event", "competing_death", "event_free"])
    weights, _ = censoring_weights(days, states)
    assert metric_values(days, states, np.array([.6, .9, .1]), weights)["auc"] == pytest.approx(.5)


def test_unsupported_censoring_and_undefined_auc():
    days = np.array([200, 210])
    with pytest.raises(ValueError, match="below"):
        censoring_weights(days, np.array(["event", "right_censored"]))
    result = metric_values(np.array([365]), np.array(["event_free"]), np.array([.2]), np.array([1.]))
    assert result["auc"] is None


@pytest.mark.parametrize(("state", "day"), [("event", 0), ("event_free", 100), ("right_censored", 365),
                                             ("missing_surveillance", 10), ("event", 366)])
def test_invalid_outcome_day_rejected(state, day):
    with pytest.raises(ValueError, match="audited outcome|follow-up day"):
        outcomes([{"status": state, "observed_days": day}])


def test_split_enforces_complete_sites_and_keeps_unresolved_visible():
    source = [{"patient_id": "A", "status": "event"}, {"patient_id": "B", "status": "event_free"},
              {"patient_id": "C", "status": "indeterminate_event"}]
    assigned, counts, manifest = split_by_site(source, {"A": "first", "B": "hold", "C": "hold"}, {"hold"})
    assert [row["patient_id"] for row in assigned["test"]] == ["B"]
    assert counts["test"] == {"event_free": 1, "indeterminate_event": 1}
    assert manifest[-1]["partition"] == "test" and not manifest[-1]["model_eligible"]
    assert support_problems(assigned)
    with pytest.raises(ValueError, match="cover"):
        split_by_site(source, {"A": "first", "B": "hold"}, {"hold"})
    with pytest.raises(ValueError, match="known site"):
        split_by_site(source, {"A": "first", "B": "hold", "C": "hold"}, {"made-up"})


def test_calibration_uses_training_cut_points_and_retains_empty_bins():
    train = np.linspace(.1, .5, 100)
    scores = np.full(24, .11)
    bins = calibration_table(train, scores, np.full(24, 365), np.full(24, "event_free"))
    assert bins[0]["upper"] == pytest.approx(.18)
    assert bins[0]["n"] == 24 and bins[0]["observed_cif"] == 0
    assert all(row["n"] == 0 and row["observed_cif"] is None for row in bins[1:])


def test_bootstrap_is_seeded_and_paired_for_identical_risks():
    days = np.tile([100, 250, 365], 12)
    states = np.tile(["event", "competing_death", "event_free"], 12)
    scores = np.tile([.6, .2, .1], 12)
    result = bootstrap_intervals(days, states, scores, scores, replicates=12)
    assert result == bootstrap_intervals(days, states, scores, scores, replicates=12)
    assert result["brier_difference_vs_constant"] == {"valid_replicates": 12, "interval_95pct": [0, 0]}


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("risk-source") / "fictional"
    cli.make_risk_fixture(root)
    return root


def test_fixture_sources_and_training_only_transform(bundle):
    sites, holdout, _ = cli.load_design(bundle, smoke=True)
    _, records = audit_bundle(bundle, smoke=True)
    assigned, _, _ = split_by_site(records, sites, holdout)
    assert not support_problems(assigned)
    model = fit_clinical_risk(assigned["train"])
    medians = model.preprocessor[0].statistics_.copy()
    train_age = np.median([row["age_years"] for row in assigned["train"]])
    assert medians[0] == train_age
    modified = [{**row, **dict.fromkeys(PREDICTORS, None), "age_years": 120} for row in assigned["test"]]
    risk = model.predict_risk(modified)
    assert len(risk) == len(modified) and np.all((risk >= 0) & (risk <= 1))
    np.testing.assert_array_equal(model.preprocessor[0].statistics_, medians)
    assert not set(row["patient_id"] for row in assigned["test"]) & set(row["patient_id"] for row in assigned["train"])
    with pytest.raises(ValueError, match="approved BioLINCC ARIC"):
        cli.load_design(bundle, smoke=False)


def test_design_rejects_modified_site_file(bundle, tmp_path):
    for name in ("risk_design.json", "manifest.json", "risk_sites.csv"):
        (tmp_path / name).write_bytes((bundle / name).read_bytes())
    with (tmp_path / "risk_sites.csv").open("a", encoding="utf-8") as stream:
        stream.write("other,site-2\n")
    with pytest.raises(ValueError, match="hash-bound"):
        cli.load_design(tmp_path, smoke=True)


def test_primary_without_bundle_records_blocked_status(tmp_path, monkeypatch):
    project = tmp_path
    monkeypatch.setattr(cli, "LOCAL", project / "data" / "longitudinal")
    monkeypatch.setattr(cli, "PLAN_ROOT", project / "results" / "risk")
    monkeypatch.setattr(cli, "check_analysis_plan", lambda: "fixture")
    assert cli.run(SimpleNamespace(smoke=False, bundle=None, name="blocked")) == 2
    output = cli.PLAN_ROOT / "blocked" / "blocked"
    status = json.loads((output / "status.json").read_text())
    assert status["status"] == "primary_blocked"
    assert not status["model_fitted"] and not status["real_cohort_evidence"]
    assert not (output / "metrics.json").exists()


def test_disjoint_site_fixture_is_reproducible(bundle, tmp_path):
    second = tmp_path / "second"
    cli.make_risk_fixture(second)
    for path in second.iterdir():
        assert sha256(path) == sha256(bundle / path.name)
