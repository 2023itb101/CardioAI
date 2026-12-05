"""Verify endpoint boundaries, censoring and the local data contract."""
import csv
import json

import pytest

from audit_longitudinal import make_fixture
from probe_longitudinal_demo import summarize
from src.longitudinal_cohort import audit_bundle, endpoint, sha256


def index_patient(**changes):
    return {"index_day": "100", "observation_end_day": "465", "death_day": "",
            "age_years": "65", "hf_history": "no_known_hf", **changes}


def event(day, kind="definite_adhf"):
    return {"event_day": str(day), "event_kind": kind}


@pytest.mark.parametrize("dates, changes, expected", [
    ([event(100)], {}, ("excluded_prior_or_index_hf", None, None)),
    ([event(101)], {}, ("event", 1, 1)),
    ([event(465)], {}, ("event", 1, 365)),
    ([event(466)], {"observation_end_day": "470"}, ("event_free", 0, 365)),
    ([event(300)], {"observation_end_day": "200"}, ("right_censored", None, 100)),
    ([event(210)], {"death_day": "210"}, ("indeterminate_event_death_order", None, 110)),
    ([], {"death_day": "465"}, ("competing_death", None, 365)),
    ([], {"death_day": "260", "observation_end_day": "200"}, ("right_censored", None, 100)),
    ([event(150, "indeterminate_adhf"), event(160)], {}, ("indeterminate_event", None, 50)),
    ([], {"hf_history": "unknown"}, ("excluded_uncertain_history", None, None)),
    ([], {"observation_end_day": ""}, ("missing_surveillance", None, None)),
])
def test_locked_endpoint_states(dates, changes, expected):
    assert endpoint(index_patient(**changes), dates) == expected


def test_implausible_timeline_stops():
    with pytest.raises(ValueError, match="after recorded death"):
        endpoint(index_patient(death_day="120"), [event(130)])


def test_fixture_reconciles_and_blocks_leakage(tmp_path):
    bundle = tmp_path / "fixture"
    make_fixture(bundle)
    report, rows = audit_bundle(bundle, smoke=True)
    by_patient = {row["patient_id"]: row for row in rows}
    assert report["real_cohort"] is False and report["patients_audited"] == 12
    assert report["binary_endpoint_observed"] == 4
    assert sum(report["status_counts"].values()) == 12
    assert by_patient["F01"]["sbp"] == 120
    assert by_patient["F02"]["bmi"] == 24
    assert by_patient["F03"]["diabetes"] is None
    assert report["eligible_patients_with_timely_linked_ecg_metadata"] == 2
    assert report["eligible_patients_with_mlii_360_mv_metadata"] == 1
    with pytest.raises(ValueError, match="data_kind"):
        audit_bundle(bundle)


@pytest.mark.parametrize("tamper", ["hash", "duplicate", "foreign"])
def test_ineligible_bundle_fails_closed(tmp_path, tamper):
    bundle = tmp_path / "fixture"
    make_fixture(bundle)
    path = bundle / "events.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    extra = rows[1].copy()
    if tamper == "foreign":
        extra[0] = "OUT"
    with path.open("a", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(extra)
    if tamper != "hash":
        manifest = bundle / "manifest.json"
        data = json.loads(manifest.read_text())
        data["sha256"]["events.csv"] = sha256(path)
        manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="SHA-256|Foreign patient"):
        audit_bundle(bundle, smoke=True)


def test_public_probe_deduplicates_subjects_without_cross_cohort_labeling():
    summary = summarize([{"subject_id": "1"}, {"subject_id": "2"}],
                        [{"subject_id": "1", "hadm_id": "A"}],
                        [{"subject_id": "1"}, {"subject_id": "1"}, {"subject_id": "3"}])
    assert summary["ecg_inventory_rows"] == 3
    assert summary["ecg_subjects_also_in_clinical_demo"] == 1
    assert summary["ecg_subjects_outside_clinical_demo"] == 1
    assert "outcome" not in summary
