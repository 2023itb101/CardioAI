"""Patient identity, disjoint splits, reproducibility and untouched missingness."""

import numpy as np
import pandas as pd
import pytest

from src.data_split import (MITDB_RECORDS, RECORD_TO_PATIENT, patient_id_for_record,
                            split_patientwise)


def fixture_frame():
    records = ["100", "101", "103", "105", "106", "108", "109", "111", "201", "202"]
    return pd.DataFrame([{"recording_id": record, "patient_id": patient_id_for_record(record),
                          "rpeak_sample": 100 + label * 200, "class_label": label,
                          "unchanged_feature": np.nan if label == 0 else 1.234}
                         for record in records for label in (0, 1)])


def test_verified_identity_mapping():
    assert len(MITDB_RECORDS) == len(RECORD_TO_PATIENT) == 48
    assert len(set(RECORD_TO_PATIENT.values())) == 47
    assert patient_id_for_record("201") == patient_id_for_record("202")
    with pytest.raises(ValueError):
        patient_id_for_record("118e24")
    with pytest.raises(ValueError):
        patient_id_for_record("999")


def test_patient_holdout_and_reproducibility():
    frame = fixture_frame()
    original = frame.copy(deep=True)
    train, test, manifest = split_patientwise(frame)
    again_train, again_test, again_manifest = split_patientwise(frame)
    assert set(train.patient_id).isdisjoint(test.patient_id)
    assert set(train.class_label) == set(test.class_label) == {0, 1}
    assert len(test.patient_id.unique()) == 2  # ceil(9 patients * .2).
    assert len(train) + len(test) == len(frame)
    assert ("201" in set(train.recording_id)) == ("202" in set(train.recording_id))
    assert manifest["patient_overlap"] == [] and manifest["seed"] == 42
    pd.testing.assert_frame_equal(train, again_train)
    pd.testing.assert_frame_equal(test, again_test)
    assert manifest == again_manifest
    pd.testing.assert_frame_equal(frame, original)
    restored = pd.concat([train, test]).sort_values(["recording_id", "rpeak_sample"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(restored, frame.sort_values(["recording_id", "rpeak_sample"]).reset_index(drop=True))


def test_split_ignores_feature_values_and_input_row_order():
    frame = fixture_frame()
    _, _, manifest = split_patientwise(frame)
    changed = frame.sample(frac=1, random_state=11).copy()
    changed["unchanged_feature"] = np.arange(len(changed)) * 1e6
    _, _, second = split_patientwise(changed)
    assert manifest["test_patients"] == second["test_patients"]


def test_infeasible_cached_reference_smoke_cannot_fake_a_split():
    frame = pd.DataFrame([{"recording_id": r, "patient_id": patient_id_for_record(r), "class_label": label}
                          for r, label in (("118", 1), ("119", 0), ("119", 1))])
    with pytest.raises(ValueError, match="at least two patients"):
        split_patientwise(frame)


@pytest.mark.parametrize("fraction", [0, 1, -1, np.nan, True, "0.2"])
def test_invalid_split_fraction(fraction):
    with pytest.raises(ValueError):
        split_patientwise(fixture_frame(), test_fraction=fraction)


def test_wrong_patients_targets_and_duplicate_detections():
    wrong = fixture_frame()
    wrong.loc[wrong.recording_id == "202", "patient_id"] = "incorrect_separate_patient"
    with pytest.raises(ValueError, match="verified"):
        split_patientwise(wrong)
    wrong = fixture_frame()
    wrong.loc[0, "class_label"] = 2
    with pytest.raises(ValueError):
        split_patientwise(wrong)
    wrong = pd.concat([fixture_frame(), fixture_frame().iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        split_patientwise(wrong)
