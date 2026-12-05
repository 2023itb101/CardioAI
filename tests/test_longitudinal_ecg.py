"""Check ECG timing, provenance and same-patient comparison without clinical data."""

from types import SimpleNamespace

import numpy as np
import pytest

import train_ecg_augmentation as cli
from audit_longitudinal import write_csv, write_json
from src.longitudinal_cohort import sha256
from src.longitudinal_ecg import (
    ACQUISITION, ANALYSIS_ID, ECG_FEATURES, ECG_SCHEMA, MEASUREMENT_SOURCE,
    compare_risk, coverage_summary, load_ecg_bundle, select_ecg,
)
from src.longitudinal_risk import PREDICTORS, fit_clinical_risk, fit_risk_model


def ecg(record="r1", **changes):
    return {"patient_id": "p1", "record_id": record, "acquisition_day": "90", "available_day": "90",
            "acquisition_type": ACQUISITION, "measurement_source": MEASUREMENT_SOURCE, "quality_status": "accepted",
            "ecg_ventricular_rate_bpm": "68", "ecg_pr_ms": "155", "ecg_qrs_ms": "94", "ecg_qt_ms": "395", **changes}


def patient(patient_id="p1", **changes):
    return {"patient_id": patient_id, "index_day": 100, "observed_days": 365, "status": "event_free", **changes}


def test_choose_latest_usable_record_and_exclude_delayed_or_unverified_sources():
    rows = [
        ecg("cutoff", acquisition_day="70", available_day="70"),
        ecg("too-old", acquisition_day="69", available_day="70"),
        ecg("unknown-date", available_day=""),
        ecg("future-acquisition", acquisition_day="101", available_day="101"),
        ecg("delayed", acquisition_day="99", available_day="101"),
        ecg("later-central", acquisition_day="99", available_day="100", measurement_source="central"),
        ecg("wrong-acquisition", acquisition_day="99", available_day="100", acquisition_type="MLII"),
        ecg("rejected", acquisition_day="99", available_day="100", quality_status="rejected"),
        ecg("unknown-quality", acquisition_day="99", available_day="100", quality_status="unknown"),
        ecg("missing-qrs", acquisition_day="99", available_day="100", ecg_qrs_ms=""),
        ecg("a", acquisition_day="95", available_day="100", ecg_qrs_ms="112"),
        ecg("b", acquisition_day="95", available_day="99", ecg_qrs_ms="111"),
        ecg("c", acquisition_day="95", available_day="100", ecg_pr_ms="", ecg_qrs_ms="115"),
    ]
    features, audit = select_ecg([patient()], rows)
    assert features["p1"]["ecg_qrs_ms"] == 115
    assert features["p1"]["ecg_pr_ms"] is None
    assert {row["record_id"]: row["reason"] for row in audit} == {
        "cutoff": "usable_not_selected", "too-old": "outside_lookback", "unknown-date": "availability_unknown",
        "future-acquisition": "post_index", "delayed": "post_index", "later-central": "unsupported_acquisition_or_source",
        "wrong-acquisition": "unsupported_acquisition_or_source", "rejected": "quality_rejected",
        "unknown-quality": "quality_unknown", "missing-qrs": "missing_required_measurement",
        "a": "usable_not_selected", "b": "usable_not_selected", "c": "selected",
    }
    assert select_ecg([patient()], reversed(rows))[0] == features


@pytest.mark.parametrize(("measurements", "message"), [
    ([ecg(patient_id="foreign")], "foreign"),
    ([ecg(), ecg()], "duplicate"),
    ([ecg(available_day="89")], "precedes"),
    ([ecg(ecg_pr_ms="NaN")], "finite"),
    ([ecg(ecg_qt_ms="0")], "Positive"),
    ([ecg(quality_status="draft")], "quality status"),
])
def test_malformed_rows_fail_closed(measurements, message):
    with pytest.raises(ValueError, match=message):
        select_ecg([patient()], measurements)


def test_coverage_keeps_patient_level_outcomes_and_missingness():
    records = [patient(), patient("p2", status="competing_death", observed_days=90), patient("p3")]
    features, audit = select_ecg(records, [ecg(ecg_pr_ms=""), ecg("r2", patient_id="p2", available_day="130")])
    result = coverage_summary({"train": records[:2], "test": records[2:]}, features, audit)
    assert result["train"]["ecg_coverage"] == .5
    assert result["train"]["outcomes_without_usable_ecg"] == {"competing_death": 1}
    assert result["train"]["missing_features_among_usable"]["ecg_pr_ms"] == 1
    assert result["test"]["ecg_coverage"] == 0 and result["test"]["with_measurement_records"] == 0


def test_export_requires_same_release_manifest_hashes_and_source_mode(tmp_path):
    cohort = tmp_path / "manifest.json"
    write_json(cohort, {"source_release": "r2"})
    table = tmp_path / "ecg_measurements.csv"
    row = ecg()
    write_csv(table, ECG_SCHEMA, [[row[key] for key in ECG_SCHEMA]])
    fields = ("access_basis", "linkage_evidence", "acquisition_evidence", "field_unit_mapping",
              "availability_evidence", "quality_mapping")
    manifest = {"analysis_id": ANALYSIS_ID, "data_kind": "synthetic_fixture", "reviewed": True,
                "source_release": "r2", "cohort_manifest_sha256": sha256(cohort),
                "ecg_measurements_sha256": sha256(table), **dict.fromkeys(fields, "Fixture evidence.")}
    write_json(tmp_path / "ecg_manifest.json", manifest)
    assert load_ecg_bundle(tmp_path, cohort, smoke=True)[0] == [row]
    with pytest.raises(ValueError, match="correct data mode"):
        load_ecg_bundle(tmp_path, cohort, smoke=False)
    write_json(cohort, {"source_release": "different"})
    with pytest.raises(ValueError, match="hashes disagree"):
        load_ecg_bundle(tmp_path, cohort, smoke=True)


def test_routing_keeps_original_estimates_for_every_uncovered_patient():
    rows = [patient("p1"), patient("p2"), patient("p3")]
    full = SimpleNamespace(predict_risk=lambda rows: np.array([.15, .3, .7]))
    clinical = SimpleNamespace(predict_risk=lambda rows: np.array([.5, .4]))

    def predict_ecg(covered_rows):
        assert [row["patient_id"] for row in covered_rows] == ["p1", "p3"]
        return np.array([row["marker"] for row in covered_rows])

    enriched = SimpleNamespace(predict_risk=predict_ecg)
    paired, routed, mask = cli.model_predictions(rows, {"p1": {"marker": .44}, "p3": {"marker": .66}},
                                                full, clinical, enriched)
    np.testing.assert_array_equal(mask, [True, False, True])
    np.testing.assert_array_equal(paired["ecg_paired"], [.44, .66])
    np.testing.assert_array_equal(routed["clinical_routed"], [.5, .3, .4])
    np.testing.assert_array_equal(routed["ecg_routed"], [.44, .3, .66])
    np.testing.assert_array_equal(routed["clinical_all_m14"], [.15, .3, .7])


def test_identical_models_have_zero_paired_difference_with_censoring():
    rows = [patient(f"p{i}", status=state, observed_days=t) for i, (state, t) in enumerate(
        [("event", 70), ("competing_death", 140), ("right_censored", 40), ("event_free", 365)] * 15)]
    estimates = np.tile([.7, .2, .3, .2], 15)
    predictions = {"clinical": estimates, "ecg": estimates.copy()}
    results, calibration = compare_risk(rows, predictions, predictions, baseline_key="clinical", enriched_key="ecg")
    assert results["outcomes"]["right_censored"] == 15
    assert results["difference"]["auc"] == results["difference"]["brier"] == 0
    assert results["paired_intervals"]["brier"]["interval_95pct"] == [0.0, 0.0]
    assert sum(row["n"] for row in calibration if row["model"] == "clinical") == len(rows)


def test_shared_estimator_uses_only_the_locked_predictor_names():
    rows = []
    for i in range(20):
        predictors = {key: float(i + 1) for key in PREDICTORS}
        features = {key: None if i == 1 else float(60 + i) for key in ECG_FEATURES}
        state = "event" if i % 3 == 0 else "competing_death" if i % 3 == 1 else "event_free"
        rows.append(patient(f"p{i}", status=state, observed_days=365 if state == "event_free" else 60 + i,
                            **predictors, **features))
    clinical = fit_clinical_risk(rows)
    augmented = fit_risk_model(rows, (*PREDICTORS, *ECG_FEATURES))
    assert clinical.predictors == PREDICTORS
    assert augmented.predictors == (*PREDICTORS, *ECG_FEATURES)
    assert augmented.preprocessor[0].statistics_[-1] == pytest.approx(70)
    changed = [{**row, "ecg_qrs_ms": 2000} for row in rows]
    np.testing.assert_array_equal(clinical.predict_risk(changed), clinical.predict_risk(rows))


def test_completed_clinical_baseline_required_before_reading_ecg(tmp_path):
    write_json(tmp_path / "status.json", {"analysis_id": "cardioai-adhf-risk-baseline-v1",
                                        "protocol_id": "cardioai-adhf-visit5-365d-v1",
                                        "mode": "primary", "status": "primary_blocked"})
    with pytest.raises(ValueError, match="completed, matching-mode"):
        cli.verify_clinical_baseline(tmp_path, tmp_path, tmp_path, smoke=False)


def test_primary_without_approved_inputs_emits_status_only(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "LOCAL", tmp_path / "data" / "longitudinal")
    monkeypatch.setattr(cli, "PLAN_ROOT", tmp_path / "results" / "ecg")
    monkeypatch.setattr(cli, "check_plan", lambda: "fictional")
    args = SimpleNamespace(bundle=None, smoke=False, name="blocked", clinical_run=None)
    assert cli.run(args) == 2
    output = cli.PLAN_ROOT / "blocked" / "blocked"
    status = cli.baseline.read_json(output / "status.json")
    assert status["status"] == "primary_blocked" and status["comparison_models_fitted"] is False
    assert sorted(path.name for path in output.iterdir()) == ["status.json"]
