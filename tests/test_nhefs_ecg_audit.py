"""Check Milestone 17 linkage decisions using fictional records."""
from datetime import date

import pytest

from audit_nhefs_ecg import ecg_availability, partition_audit


FIELDS = {"ECPRATE": [40, 136], "ECPPR": [3, 389], "ECPQRS": [71, 203], "ECPQT": [309, 527]}
TIMELINE = {"patient_id": "00001", "index": date(1971, 1, 2)}
REPORT = {"ECPLEADS": "12", "ECPRATE": "075", "ECPPR": "888", "ECPQRS": "092", "ECPQT": "401"}


@pytest.mark.parametrize(("ecg_day", "expected"), [
    ("010271", "covered_for_retrospective_research"),
    ("010371", "ecg_exam_date_mismatch"),
    ("010171", "ecg_exam_date_mismatch"),
    ("023171", "invalid_ecg_exam_date"),
])
def test_ecg_requires_same_patient_and_matching_baseline_exam_date(ecg_day, expected):
    tape = {"00001": {"N1EK0138": ecg_day}}
    actual, _ = ecg_availability(TIMELINE, tape, {"00001": REPORT}, FIELDS, 12)
    assert actual == expected
    unrelated, _ = ecg_availability(TIMELINE, tape, {"00002": REPORT}, FIELDS, 12)
    assert unrelated == "no_processed_ecg_row"


def test_ecg_distinguishes_missing_optional_fields_invalid_required_fields_and_leads():
    tape = {"00001": {"N1EK0138": "010271"}}
    status, fields = ecg_availability(TIMELINE, tape, {"00001": REPORT}, FIELDS, 12)
    assert status == "covered_for_retrospective_research"
    assert fields["ECPPR"] == "missing"
    incomplete = {"00001": {**REPORT, "ECPLEADS": "11"}}
    assert ecg_availability(TIMELINE, tape, incomplete, FIELDS, 12)[0] == "lead_count_below_requirement_or_unknown"
    invalid = {"00001": {**REPORT, "ECPQRS": "204"}}
    status, fields = ecg_availability(TIMELINE, tape, invalid, FIELDS, 12)
    assert status == "required_ecg_field_unavailable"
    assert fields["ECPQRS"] == "invalid"


def test_coverage_audit_retains_uncovered_outcomes_and_applies_support_floors():
    second = {**TIMELINE, "patient_id": "00002"}
    rows = [{"patient_id": "00001", "status": "event", "observed_days": 300},
            {"patient_id": "00002", "status": "right_censored", "observed_days": 600}]
    tape = {"00001": {"N1EK0138": "010271"}}
    plan = {"field_ranges": FIELDS, "required_lead_count": 12}
    summary = partition_audit([TIMELINE, second], rows, tape, {"00001": REPORT}, plan, "train")
    assert summary["matched_exam_dates"] == 1
    assert summary["covered"]["outcomes"]["event"] == 1
    assert summary["uncovered"]["outcomes"]["right_censored"] == 1
    assert summary["support_floors_not_met"]["event"] == 50
    assert summary["fields_among_covered"]["ECPPR"] == {"missing": 1}
