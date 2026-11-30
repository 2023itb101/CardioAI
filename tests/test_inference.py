"""Offline analysis, acquisition compatibility and persisted prediction equality."""

from dataclasses import replace
import json
from pathlib import Path

import neurokit2 as nk
import numpy as np
import pandas as pd
import pytest

from src import inference as inf
from src.feature_extraction import FEATURE_COLUMNS
from src.model_training import select_features


@pytest.fixture(scope="module")
def ecg():
    signal = nk.ecg_simulate(duration=12, sampling_rate=360, heart_rate=70, random_state=42)
    return inf.ECGInput(signal, 360, "synthetic", "MLII", "mV", True, "test")


@pytest.fixture(scope="module")
def analysis(ecg):
    return inf.analyze_ecg(ecg)


def test_full_pipeline_preserves_grid_samples_and_feature_order(ecg, analysis):
    original = ecg.samples.copy()
    assert len(analysis["filtered"]) == len(ecg.samples)
    assert list(analysis["features"][list(FEATURE_COLUMNS)]) == list(FEATURE_COLUMNS)
    assert not analysis["compatibility_issues"]
    assert len(analysis["rpeaks"]) >= 2
    assert len(analysis["features"]) == len(analysis["segments"].rpeaks)
    np.testing.assert_array_equal(ecg.samples, original)
    assert not np.shares_memory(analysis["raw"], ecg.samples)
    assert analysis["variability"]["interval_kind"] == "RR_unvalidated"


def test_no_second_preprocessing(ecg, monkeypatch):
    original = inf.detect_rpeaks
    calls = []
    def checked(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)
    monkeypatch.setattr(inf, "detect_rpeaks", checked)
    inf.analyze_ecg(ecg)
    assert calls == [{"input_kind": "filtered", "filter_raw": False}]


def test_saved_pipeline_predictions_equal(analysis):
    model, metadata = inf.load_selected_model()
    predicted = inf.predict_heartbeats(analysis, model)
    X = select_features(analysis["features"])
    np.testing.assert_array_equal(predicted.prediction, model.predict(X))
    np.testing.assert_array_equal(predicted.abnormal_score, model.predict_proba(X)[:, 1])
    np.testing.assert_array_equal(predicted.rpeak_sample, analysis["segments"].rpeaks)
    assert metadata["selected_model"] == "logistic_unweighted"
    assert predicted.abnormal_score.between(0, 1).all()


@pytest.mark.parametrize("changes", [{"lead": "Unknown"}, {"lead": "V1"}, {"sampling_frequency": 250},
                                      {"amplitude_unit": "V"}, {"provenance_confirmed": False}])
def test_incompatible_acquisition_refused(ecg, analysis, changes):
    issues = inf.compatibility_issues(replace(ecg, **changes))
    assert issues
    with pytest.raises(ValueError):
        inf.predict_heartbeats({**analysis, "compatibility_issues": issues}, object())


@pytest.mark.parametrize("settings", [{"notch": 50}, {"notch": 60}, {"highpass": 1},
                                      {"lowpass": 35}, {"pre_ms": 100}, {"post_ms": 300}])
def test_incompatible_processing_refused(ecg, settings):
    assert inf.compatibility_issues(ecg, **settings)


def test_csv_column_header_and_missing_values():
    content = b"note\ntime,ecg\n0,1.5\n1,2.5\n2,3.5\n"
    table = inf.read_csv_table(content, header=True, skip_rows=1)
    ecg = inf.csv_input(table, "ecg", 360)
    np.testing.assert_array_equal(ecg.samples, [1.5, 2.5, 3.5])
    assert not ecg.provenance_confirmed
    no_header = inf.read_csv_table(b"1,2\n3,4\n", header=False)
    np.testing.assert_array_equal(inf.csv_input(no_header, 1, 250).samples, [2, 4])
    assert inf.csv_input(no_header, 1, 250).sampling_frequency == 250


@pytest.mark.parametrize("content", [b"", b"\xff\xff", b"ecg\n1\n\n2\n", b"ecg\n1\nNaN\n", b"ecg\n1\ninf\n", b"ecg\n1\nwrong\n"])
def test_invalid_csv_rejected(content):
    with pytest.raises(ValueError):
        table = inf.read_csv_table(content)
        inf.csv_input(table, table.columns[0], 360)


@pytest.mark.parametrize("fs", [0, -1, True, np.nan, np.inf])
def test_invalid_sampling_frequency(fs):
    with pytest.raises(ValueError):
        inf.csv_input(pd.DataFrame({"ecg": [1, 2, 3]}), "ecg", fs)


def test_short_recording_and_flatline(ecg):
    with pytest.raises(ValueError, match="samples"):
        inf.analyze_ecg(replace(ecg, samples=np.zeros(10)))
    flat = inf.analyze_ecg(replace(ecg, samples=np.zeros(3600)))
    assert len(flat["rpeaks"]) == len(flat["features"]) == 0
    assert flat["quality"]["flatline_detected"]
    assert flat["compatibility_issues"]
    with pytest.raises(ValueError): inf.predict_heartbeats(flat, object())


def test_single_peak_safely_refuses_classification(ecg, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(inf, "detect_rpeaks", lambda *a, **k: SimpleNamespace(rpeaks=np.array([1000]), rr_milliseconds=np.array([]), status="insufficient_peaks"))
    analysis = inf.analyze_ecg(ecg)
    assert len(analysis["features"]) == 1
    assert any("two detected" in message for message in analysis["compatibility_issues"])


def test_display_window_is_cheap_and_keeps_original_alignment(analysis, monkeypatch):
    monkeypatch.setattr(inf, "analyze_ecg", lambda *a, **k: pytest.fail("Display must not reprocess"))
    wave, peaks = inf.waveform_window(analysis, 2, 3, max_points=100)
    assert len(wave) <= 100
    assert wave.time_seconds.min() >= 2 and wave.time_seconds.max() < 5
    indices = (wave.time_seconds.to_numpy() * 360).round().astype(int)
    np.testing.assert_array_equal(wave.raw, analysis["raw"][indices])
    assert peaks.time_seconds.between(2, 5, inclusive="left").all()
    with pytest.raises(ValueError): inf.waveform_window(analysis, 10000, 1)


def test_missing_model_and_corrupt_metadata(tmp_path):
    with pytest.raises(FileNotFoundError): inf.load_selected_model(tmp_path)
    metadata = json.loads(Path("models/model_metadata.json").read_text())
    metadata["feature_columns"] = ["patient_id"]
    (tmp_path / "model_metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="schema"): inf.load_selected_model(tmp_path)


def test_model_integrity_and_environment_guard(tmp_path):
    import shutil
    shutil.copyfile("models/selected_model.joblib", tmp_path / "selected_model.joblib")
    metadata = json.loads(Path("models/model_metadata.json").read_text())
    metadata["software"]["scikit-learn"] = "incompatible"
    (tmp_path / "model_metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="environment mismatch"): inf.load_selected_model(tmp_path)
    metadata["software"]["scikit-learn"] = inf.version("scikit-learn")
    (tmp_path / "model_metadata.json").write_text(json.dumps(metadata))
    with (tmp_path / "selected_model.joblib").open("ab") as stream: stream.write(b"changed")
    with pytest.raises(ValueError, match="hash"): inf.load_selected_model(tmp_path)


def test_cached_mlii_and_wrong_lead():
    ecg = inf.load_cached_ecg("114")
    assert ecg.lead == "MLII" and ecg.provenance_confirmed
    assert ecg.sampling_frequency == 360 and len(ecg.samples) == 650000
    with pytest.raises(ValueError, match="excluded"): inf.load_cached_ecg("102")
