"""Check chronology, release safeguards and frozen calibration grouping."""
import numpy as np
import pytest

import validate_nhefs_transfer as transfer
from audit_longitudinal import write_csv, write_json
from src.longitudinal_cohort import sha256
from src.risk_calibration import paired_calibration_bins


@pytest.mark.parametrize(("changes", "expected"), [
    ({"first_hf_admission_day": "3650"}, ("event", 3650)),
    ({"first_hf_admission_day": "3651"}, ("event_free", 3650)),
    ({"first_hf_admission_day": "600", "death_day": "600"}, ("unknown_same_day_admission_death_order", None)),
    ({"first_hf_admission_day": "601", "death_day": "600"}, ("inconsistent_death_chronology", None)),
    ({"death_day": "600"}, ("competing_death", 600)),
    ({"death_day": "600", "observed_through_day": "500"}, ("right_censored", 500)),
    ({"first_hf_admission_day": "0"}, ("qualifying_admission_at_or_before_index", None)),
    ({"latest_predictor_day": "1"}, ("unverified_or_late_predictors", None)),
    ({"history": "unknown"}, ("known_or_unknown_hf_history", None)),
    ({"index_year": "1975"}, ("outside_index_population", None)),
])
def test_classify_timeline(changes, expected):
    row = {**transfer.smoke_rows()[6], **changes}
    assert transfer.classify_timeline(row) == expected


def test_audit_checks_duplicates_and_preserves_missing_predictors():
    first = {**transfer.smoke_rows()[6], "heart_rate": ""}
    with pytest.raises(ValueError, match="unique identifiers"):
        transfer.audit_rows([first, first])
    rows, report = transfer.audit_rows([first])
    assert rows[0]["heart_rate"] is None
    assert report["missing_predictors"]["heart_rate"] == 1
    assert report["outcomes"]["event_free"] == 1


def test_approved_bundle_rejects_unreviewed_mapping_or_modified_table(tmp_path):
    table = tmp_path / "patients.csv"
    rows = transfer.smoke_rows()[:2]
    write_csv(table, transfer.FIELDS, [list(row.values()) for row in rows])
    manifest = {key: "Fictional mapping for the unit test" for key in transfer.EVIDENCE}
    manifest.update(analysis_id=transfer.ANALYSIS_ID, data_kind="approved_aric_visit4", source_url=transfer.SOURCE_URL,
                    mapping_reviewed=False, patients_sha256=sha256(table))
    path = tmp_path / "manifest.json"
    write_json(path, manifest)
    with pytest.raises(ValueError, match="reviewed ARIC Visit 4 bundle"):
        transfer.load_approved_bundle(tmp_path)
    write_json(path, {**manifest, "mapping_reviewed": True})
    assert transfer.load_approved_bundle(tmp_path) == (rows, sha256(path))
    table.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        transfer.load_approved_bundle(tmp_path)


def test_modified_frozen_artifacts_prevent_checkpoint_loading(tmp_path, monkeypatch):
    recalibration = tmp_path / "recalibration"
    recalibration.mkdir()
    checkpoint = tmp_path / "clinical.joblib"
    for path in (checkpoint, recalibration / "mapping.json", recalibration / "calibration_bins.csv"):
        path.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(transfer, "OUTPUT", tmp_path)
    monkeypatch.setattr(transfer, "CHECKPOINT", checkpoint)
    monkeypatch.setattr(transfer.joblib, "load", lambda path: pytest.fail("Unexpected checkpoint load"))
    with pytest.raises(ValueError, match="fingerprint"):
        transfer.load_frozen_models({"frozen_sha256": {}})


def test_calibration_bins_use_original_scores_and_frozen_edges():
    before = np.array([0.02, 0.05, 0.10])
    after = np.array([0.06, 0.07, 0.12])
    days = np.array([100, 3650, 3650])
    states = np.array(["event", "event_free", "event_free"])
    result = paired_calibration_bins(None, before, after, days, states, 3650, cuts=np.array([0.05, 0.15]))
    assert [row["n"] for row in result] == [1, 2, 0]
    assert result[0]["mean_recalibrated"] == 0.06
    assert result[1]["mean_recalibrated"] == pytest.approx(0.095)
    assert result[2]["mean_recalibrated"] is None
