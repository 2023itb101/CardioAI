"""Small, network-free checks for the Semester VIII evaluation protocol."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import wfdb

import validate_external as cli
from src import external_validation as validation
from src.external_cohort import REQUIRED_EVIDENCE, read_external_record, review_manifest
from src.feature_extraction import FEATURE_COLUMNS
from src.inference import ECGInput, analyze_ecg, predict_heartbeats
from src.model_training import FeatureSchema


def annotation_map():
    return {symbol: {"kind": kind, "canonical_symbol": canonical, "meaning": "Known fixture event",
                     "rationale": "Exercise mapping semantics.", "source": "Test fixture documentation."}
            for symbol, kind, canonical in (("normal", "mapped_beat", "N"), ("rbbb", "mapped_beat", "R"),
                                             ("pace", "paced_beat", None), ("unknown", "unknown_beat", None),
                                             ("unmappable", "unmappable_beat", None), ("note", "non_beat", None))}


def event_tables(patient="p1", record="rec"):
    annotations = validation.annotation_events(
        np.array([100, 154, 300, 300, 520, 700]),
        ["pace", "rbbb", "normal", "note", "rbbb", "unknown"], 1200, annotation_map())
    windows = pd.DataFrame({"rpeak_sample": [154, 302, 520, 950],
                            "window_stage": ["scored", "scored", "incomplete_window", "scored"],
                            "prediction": [1, 0, np.nan, 1], "score": [.8, .1, np.nan, .9]})
    return validation.account_events(annotations, windows, record, patient)


def test_competing_excluded_beat_inclusive_tolerance_and_count_conservation():
    events, peaks = event_tables()
    summary = validation.coverage(events, peaks)
    assert list(events.stage) == ["excluded_annotation", "unmatched_expert", "scored", "non_beat",
                                  "incomplete_window", "unmatched_expert"]
    assert events.loc[0, "matching_error_ms"] == pytest.approx(150)
    assert summary["expert_beats"] == 5
    assert summary["matches"] == 3
    assert summary["unmatched_expert"] == 2
    assert summary["unmatched_detections"] == summary["unmatched_scored_positive"] == 1
    assert summary["eligible_abnormal_expert_beats"] == 2
    assert summary["eligible_abnormal_unmatched"] == summary["eligible_abnormal_matched_unscored"] == 1


def test_conditional_classification_and_end_to_end_use_distinct_denominators():
    events, peaks = event_tables()
    events.loc[4, ["stage", "window_stage", "prediction", "score"]] = ["scored", "scored", 1, .8]
    peaks.loc[2, ["window_stage", "prediction", "score"]] = ["scored", 1, .8]
    conditional, coverage = validation.conditional_metrics(events), validation.coverage(events, peaks)
    assert conditional["recall"] == conditional["specificity"] == 1
    assert conditional["recall_denominator"] == 1
    assert coverage["end_to_end_abnormal_capture"] == .5
    assert coverage["eligible_abnormal_expert_beats"] == 2
    assert conditional["f1_denominator"] == 2 and conditional["auroc_abnormal_support"] == 1


def test_absent_class_and_empty_metrics_are_undefined():
    events, _ = event_tables()
    metrics = validation.conditional_metrics(events)
    assert metrics["recall"] is metrics["auroc"] is metrics["average_precision"] is None
    assert metrics["specificity"] == 1 and metrics["precision"] == metrics["f1"] == 0
    empty = validation.conditional_metrics(events.iloc[0:0])
    assert all(empty[key] is None for key in validation.METRICS)
    assert empty["confusion_matrix"] == [[0, 0], [0, 0]]


@pytest.mark.parametrize("canonical", ["Q", "Z", ["N", "R"], None])
def test_mapping_rejects_ambiguous_or_unsupported_target(canonical):
    mapping = annotation_map()
    mapping["rbbb"]["canonical_symbol"] = canonical
    with pytest.raises(ValueError, match="unambiguously"):
        validation.beat_mapping(mapping)


@pytest.mark.parametrize(("samples", "symbols", "message"), [
    ([100], ["R"], "Undocumented code"),
    ([100, 100], ["pace", "rbbb"], "Duplicate"),
    ([201], ["rbbb"], "inside the original recording"),
    ([101, 100], ["normal", "rbbb"], "sorted"),
    ([10.3], ["rbbb"], "integer"),
    ([50], ["note"], "no documented beat"),
])
def test_invalid_annotations(samples, symbols, message):
    with pytest.raises(ValueError, match=message):
        validation.annotation_events(samples, symbols, 200, annotation_map())


def reviewed_manifest():
    return {"protocol_id": "test", "eligibility": "reviewed_eligible", "cohort_id": "hypothetical",
            "release": "1.0", **{key: "Documented fixture evidence" for key in REQUIRED_EVIDENCE},
            "verified_independent": True, "verified_patient_grouping": True, "verified_expert_beat_annotations": True,
            "acquisition": {"lead": "MLII", "sampling_frequency_hz": 360, "amplitude_unit": "mV",
                            "raw_unfiltered": True, "decoding": "wfdb_adc_to_physical"},
            "annotation_extension": "atr", "annotation_mapping": annotation_map(),
            "records": [{"recording_id": "rec", "patient_id": "subject", "loader_development_exposure": False}]}


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("verified_patient_grouping", False, "patient grouping"),
    ("verified_independent", False, "independence"),
    ("cohort_id", "nstdb", "ineligible"),
    ("acquisition", {"lead": "II"}, "raw MLII"),
    ("annotation_mapping", None, "annotation dictionary"),
])
def test_manifest_ineligible(field, value, reason):
    manifest = reviewed_manifest()
    manifest[field] = value
    with pytest.raises(ValueError, match=reason):
        review_manifest(manifest, "test")


def test_patient_grouping_and_development_exposure():
    manifest = reviewed_manifest()
    sibling = {"recording_id": "rec2", "patient_id": "subject", "loader_development_exposure": True,
               "exclusion_reason": "Used while developing the loader."}
    manifest["records"].append(sibling)
    with pytest.raises(ValueError, match="all records of patients"):
        review_manifest(manifest, "test")
    manifest["records"][0]["exclusion_reason"] = "Same patient as rec2."
    assert review_manifest(manifest, "test") is manifest
    manifest["records"].append({"recording_id": "rec3", "loader_development_exposure": False})
    with pytest.raises(ValueError, match="patient_id"):
        review_manifest(manifest, "test")


@pytest.mark.parametrize(("lead", "fs", "units", "message"), [
    ("II", 360, "mV", "explicitly named MLII"),
    ("MLII", 250, "mV", "360 Hz"),
    ("MLII", 360, "uV", "calibrated mV"),
])
def test_wfdb_loader_rejects_incompatible_headers(tmp_path, lead, fs, units, message):
    wfdb.wrsamp("rec", fs=fs, units=[units], sig_name=[lead], p_signal=np.zeros((500, 1)), fmt=["16"],
                adc_gain=[1000], baseline=[0], write_dir=str(tmp_path))
    manifest = reviewed_manifest()
    with pytest.raises(ValueError, match=message):
        read_external_record(tmp_path, manifest["records"][0], manifest, {})


def test_wfdb_loader_preserves_source_grid_and_decodes_calibration(tmp_path):
    manifest = cli.fixture_cohort(tmp_path / "wfdb")
    hashes = {}
    ecg, events = read_external_record(tmp_path / "wfdb", manifest["records"][0], manifest, hashes)
    assert ecg.samples.shape == (3600,)
    assert ecg.samples[330] == pytest.approx(0.999, abs=.002)
    assert list(events.annotation_index) == list(range(9))
    assert events.annotation_sample.iloc[0] == 330
    assert set(hashes) == {"pulse_A.dat", "pulse_A.atr", "pulse_A.hea"}
    with pytest.raises(ValueError, match="matches a frozen benchmark"):
        read_external_record(tmp_path / "wfdb", manifest["records"][0], manifest, {}, set(hashes.values()))


def test_deterministic_patient_groups_include_no_scored_windows():
    left, left_peaks = event_tables("p1", "record1")
    right, right_peaks = event_tables("p1", "record2")
    absent, _ = event_tables("p2", "record3")
    absent.loc[:, "stage"] = np.where(absent.kind.eq("non_beat"), "non_beat", "unmatched_expert")
    absent.loc[:, ["rpeak_sample", "prediction", "score"]] = np.nan
    events = pd.concat([left, right, absent], ignore_index=True)
    peaks = pd.concat([left_peaks, right_peaks], ignore_index=True)
    records = pd.DataFrame({"patient_id": ["p1", "p1", "p2"]})
    pooled, patients, symbols, _ = validation.summarize_groups(events, peaks, records)
    assert pooled["patients"] == 2 and patients[0]["records"] == 2
    assert patients[1]["n_beats"] == 0 and patients[1]["recall"] is None
    assert pooled["patients_supporting"]["accuracy"] == 1
    assert [row["annotation_symbol"] for row in symbols] == sorted(annotation_map().keys() - {"unmappable"})
    missing = validation.bootstrap_patients(events, records.patient_id, replicates=9)
    assert missing["replicates_run"] == 0 and missing["intervals"]["recall"]["reason"]


def test_cluster_bootstrap_is_seeded_and_retains_entire_patient():
    all_events = []
    for i in range(5):
        events, _ = event_tables(f"patient_{i}", f"rec_{i}")
        events.loc[4, ["stage", "window_stage", "prediction", "score"]] = ["scored", "scored", 1, .8]
        all_events.append(events)
    patient_ids = [f"patient_{i}" for i in range(5)]
    events = pd.concat(all_events, ignore_index=True)
    first = validation.bootstrap_patients(events, patient_ids, replicates=16)
    second = validation.bootstrap_patients(events, reversed(patient_ids), replicates=16)
    assert first == second
    assert first["intervals"]["end_to_end_abnormal_capture"]["valid_replicates"] == 16
    assert first["intervals"]["end_to_end_abnormal_capture"]["interval"] == [.5, .5]


@pytest.fixture
def trusted():
    return cli.trusted_model(cli.read_json(cli.PROTOCOL_PATH))


def test_frozen_inference_parity_and_no_fit(tmp_path, monkeypatch, trusted):
    manifest = cli.fixture_cohort(tmp_path / "wfdb")
    ecg, _ = read_external_record(tmp_path / "wfdb", manifest["records"][0], manifest, {})
    dashboard = predict_heartbeats(analyze_ecg(ecg), trusted)

    def forbidden(*args, **kwargs):
        raise AssertionError("fit must never be called")

    monkeypatch.setattr(FeatureSchema, "fit", forbidden)
    for step in [trusted, *trusted.named_steps.values()]:
        monkeypatch.setattr(step, "fit", forbidden)
        monkeypatch.setattr(step, "fit_transform", forbidden, raising=False)
    windows, _, _, _ = validation.frozen_windows(ecg, trusted)
    scored = windows.loc[windows.window_stage.eq("scored")]
    assert scored.rpeak_sample.tolist() == dashboard.rpeak_sample.tolist()
    np.testing.assert_array_equal(scored.prediction, dashboard.prediction)
    np.testing.assert_allclose(scored.score, dashboard.abnormal_score, atol=1e-14, rtol=0)


def test_feature_rejection_keeps_nan_and_rejects_infinity(monkeypatch, trusted):
    monkeypatch.setattr(validation, "detect_rpeaks", lambda *a, **k: SimpleNamespace(
        rpeaks=np.array([1, 300, 660]), status="ok"))
    features = pd.DataFrame(0., columns=FEATURE_COLUMNS, index=[0, 1])
    features["rpeak_sample"] = [300, 660]
    features.loc[0, FEATURE_COLUMNS[0]] = np.nan
    features.loc[1, FEATURE_COLUMNS[0]] = np.inf
    monkeypatch.setattr(validation, "extract_heartbeat_features", lambda *a, **k: features)
    windows, _, _, _ = validation.frozen_windows(ECGInput(np.zeros(1000), 360, "rec", "MLII", "mV", True), trusted)
    assert list(windows.window_stage) == ["incomplete_window", "scored", "feature_contract_rejected"]


def test_no_peaks_and_one_peak_are_explicit(monkeypatch, trusted):
    ecg = ECGInput(np.zeros(1000), 360, "rec", "MLII", "mV", True)
    windows, _, _, status = validation.frozen_windows(ecg, trusted)
    assert windows.empty and status == "no_peaks"
    monkeypatch.setattr(validation, "detect_rpeaks", lambda *a, **k: SimpleNamespace(
        rpeaks=np.array([300]), status="insufficient_peaks"))
    windows, _, _, status = validation.frozen_windows(ecg, trusted)
    assert status == "insufficient_peaks"
    assert windows.window_stage.iloc[0] == "inference_blocked"
    assert windows.score.isna().all()


@pytest.mark.parametrize("supply_manifest", [False, True])
def test_ineligible_or_missing_cohort_has_status_without_results(tmp_path, supply_manifest):
    manifest_path = None
    if supply_manifest:
        manifest_path = tmp_path / "blocked.json"
        cli.write_json(manifest_path, {"protocol_id": cli.read_json(cli.PROTOCOL_PATH)["protocol_id"],
                                       "eligibility": "ineligible"})
    status = cli.run(tmp_path, manifest_path=manifest_path)
    assert status["status"] == "external_blocked"
    assert status["external_evidence"] is False
    assert (tmp_path / "status.json").exists()
    assert not (tmp_path / "metrics.json").exists()


def test_run_name_reuse_refuses_to_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "OUTPUT_ROOT", tmp_path)
    directory = cli.new_run("fixture", "sample")
    protected = directory / "status.json"
    protected.write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError):
        cli.new_run("fixture", "sample")
    assert protected.read_text(encoding="utf-8") == "existing"


def test_missing_planned_record_is_audited_and_blocks_primary(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "CACHE_ROOT", tmp_path / "cache")
    manifest = reviewed_manifest()
    manifest["protocol_id"] = cli.read_json(cli.PROTOCOL_PATH)["protocol_id"]
    manifest_path = tmp_path / "cohort.json"
    cli.write_json(manifest_path, manifest)
    status = cli.run(tmp_path, manifest_path=manifest_path)
    assert status["status"] == "external_blocked" and status["attempted_records"] == 1
    record = cli.read_json(tmp_path / "record_audit.json")[0]
    assert record["recording_id"] == "rec" and record["status"] == "missing_input"
    assert "rec.hea" in record["reason"]
    assert not (tmp_path / "metrics.json").exists()


def test_duplicate_annotation_mapping_keys_are_rejected(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"annotation_mapping":{"R":{"kind":"mapped_beat"},"R":{"kind":"non_beat"}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        cli.read_json(path)
