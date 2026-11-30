"""Verified MIT-BIH subject groups and reproducible patient-wise holdout."""

import numpy as np

MITDB_RECORDS = tuple("100 101 102 103 104 105 106 107 108 109 111 112 113 114 115 116 117 118 119 121 122 123 124 200 201 202 203 205 207 208 209 210 212 213 214 215 217 219 220 221 222 223 228 230 231 232 233 234".split())
PATIENT_SOURCE = "https://physionet.org/physiobank/database/html/mitdbdir/intro.htm"
# The official directory gives 48 recordings from 47 subjects and explicitly
# identifies 201/202 as the shared subject. These are released-dataset group
# keys, not hospital identifiers and not identities inferred from demographics.
RECORD_TO_PATIENT = {record: f"mitdb_subject_{'201_202' if record in ('201', '202') else record}"
                     for record in MITDB_RECORDS}


def patient_id_for_record(recording_id):
    """Allow only the documented original recordings, never NST name prefixes."""
    if recording_id not in RECORD_TO_PATIENT:
        raise ValueError(f"No verified MIT-BIH subject mapping for {recording_id!r}.")
    return RECORD_TO_PATIENT[recording_id]


def split_patientwise(frame, *, test_fraction=0.2, seed=42):
    """First feasible seeded patient permutation, requiring both classes per set.

    Only class presence is a feasibility constraint; no feature values, model
    scores or class-ratio optimization enter split selection. No preprocessing
    or balancing occurs. A split may have very different beat/class proportions
    because patient sizes and pathology differ.
    """
    required = {"recording_id", "patient_id", "class_label"}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError("Nonempty dataset needs recording_id, patient_id and class_label.")
    if isinstance(test_fraction, bool) or not isinstance(test_fraction, (int, float)) or not np.isfinite(test_fraction) or not 0 < test_fraction < 1:
        raise ValueError("Test fraction must be finite and between zero and one.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Seed must be a non-negative integer.")
    if frame[list(required)].isna().any().any() or not set(frame.class_label.unique()).issubset({0, 1}):
        raise ValueError("Patient/record/target metadata must be present, with binary targets.")
    expected = frame.recording_id.map(patient_id_for_record)
    if not (expected == frame.patient_id).all():
        raise ValueError("Patient IDs disagree with verified recording-to-subject mapping.")
    if "rpeak_sample" in frame and frame.duplicated(["recording_id", "rpeak_sample"]).any():
        raise ValueError("Duplicate detected heartbeat keys must not enter a split.")
    patient_classes = frame[["patient_id", "class_label"]].drop_duplicates()
    for label in (0, 1):
        if patient_classes.loc[patient_classes.class_label == label, "patient_id"].nunique() < 2:
            raise ValueError("Each class must occur in at least two patients for a two-class patient holdout.")
    patients = np.array(sorted(frame.patient_id.unique()))
    count = max(1, min(len(patients) - 1, int(np.ceil(len(patients) * test_fraction))))
    generator = np.random.default_rng(seed)
    for attempt in range(1, 10001):
        test_patients = set(generator.permutation(patients)[:count])
        test_mask = frame.patient_id.isin(test_patients)
        if set(frame.loc[test_mask, "class_label"]) == {0, 1} and set(frame.loc[~test_mask, "class_label"]) == {0, 1}:
            break
    else:
        raise ValueError("No feasible split found within 10000 fixed-seed candidates; inspect class support.")
    train, test = frame.loc[~test_mask].copy().reset_index(drop=True), frame.loc[test_mask].copy().reset_index(drop=True)
    assert set(train.patient_id).isdisjoint(test.patient_id)
    manifest = {
        "seed": seed, "requested_test_patient_fraction": test_fraction, "candidate_attempt": attempt,
        "strategy": "First fixed-seed patient permutation satisfying class-presence constraints; no performance/feature selection.",
        "patient_identity_source": PATIENT_SOURCE,
        "patient_identity_definition": "Dataset-derived pseudonymous groups backed by 48 recordings/47 subjects and documented shared 201/202; not hospital IDs.",
        "record_to_patient": RECORD_TO_PATIENT,
        "train_patients": sorted(train.patient_id.unique()), "test_patients": sorted(test.patient_id.unique()),
        "train_records": sorted(train.recording_id.unique()), "test_records": sorted(test.recording_id.unique()),
        "train_rows": len(train), "test_rows": len(test),
        "train_class_counts": {str(k): int(v) for k, v in train.class_label.value_counts().sort_index().items()},
        "test_class_counts": {str(k): int(v) for k, v in test.class_label.value_counts().sort_index().items()},
        "patient_overlap": [], "preprocessing": "No scaling, imputation, resampling, selection or balancing before splitting.",
    }
    return train, test, manifest
