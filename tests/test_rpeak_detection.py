"""Known-truth, fixed-parameter tests; no patient-specific parameter tuning."""

from types import SimpleNamespace

import neurokit2 as nk
import numpy as np
import pytest

from benchmark_rpeaks import performance_rows, select_matches, summarize_performance
from src import rpeak_detection as detection


@pytest.mark.parametrize("fs", [100, 250, 360])
def test_valid_synthetic_ecg(fs):
    signal = nk.ecg_simulate(duration=15, sampling_rate=fs, noise=0, heart_rate=70, random_state=42)
    original = signal.copy()
    signal.setflags(write=False)
    result = detection.detect_rpeaks(signal, fs, filter_raw=True)
    assert result.status == "ok"
    assert 14 <= len(result.rpeaks) <= 19
    assert np.all(np.diff(result.rpeaks) > 0)
    assert result.rpeaks.dtype.kind == "i"
    assert 60 < result.average_heart_rate_bpm < 80
    assert result.processing_seconds >= 0
    assert result.preprocessing_applied
    np.testing.assert_array_equal(signal, original)
    np.testing.assert_allclose(result.rr_milliseconds, result.rr_seconds * 1000)


@pytest.mark.parametrize("fs", [0, -1, np.nan, np.inf, True, "250", 1j, 1])
def test_invalid_sampling_frequency(fs):
    with pytest.raises(ValueError):
        detection.detect_rpeaks(np.zeros(1000), fs)


@pytest.mark.parametrize("signal", [[], [1], [1, np.nan], [1, np.inf], np.zeros((50, 2)), [1j] * 50])
def test_invalid_signal(signal):
    with pytest.raises(ValueError):
        detection.detect_rpeaks(signal)


def test_no_peaks_and_short_recordings():
    result = detection.detect_rpeaks(np.zeros(1000))
    assert result.status == "no_peaks"
    assert result.rpeaks.size == result.rr_seconds.size == 0
    assert result.average_heart_rate_bpm is None
    short = detection.detect_rpeaks([0, 1], 250)
    assert short.status == "insufficient_samples"
    assert short.rpeaks.size == 0


def test_sorted_unique_output_and_insufficient_peaks(monkeypatch):
    monkeypatch.setattr(detection.nk, "ecg_peaks", lambda *args, **kwargs: (None, {"ECG_R_Peaks": np.array([700, 200, 200])}))
    result = detection.detect_rpeaks(np.sin(np.arange(1000)), 250)
    np.testing.assert_array_equal(result.rpeaks, [200, 700])
    assert result.average_heart_rate_bpm == 30
    monkeypatch.setattr(detection.nk, "ecg_peaks", lambda *args, **kwargs: (None, {"ECG_R_Peaks": np.array([200])}))
    result = detection.detect_rpeaks(np.sin(np.arange(1000)), 250)
    assert result.status == "insufficient_peaks"
    assert result.rr_seconds.size == 0
    assert result.average_heart_rate_bpm is None


def test_no_unintentional_preprocessing(monkeypatch):
    calls = []

    class Engine:
        def __init__(self, fs):
            assert fs == 250

        def filter(self, values):
            calls.append("filter")
            return SimpleNamespace(filtered=values + 1)

    def peaks(values, **kwargs):
        assert kwargs == {"sampling_rate": 250, "method": "neurokit", "correct_artifacts": False}
        return None, {"ECG_R_Peaks": np.array([200, 400])}

    monkeypatch.setattr(detection, "ECGFilterEngine", Engine)
    monkeypatch.setattr(detection.nk, "ecg_peaks", peaks)
    monkeypatch.setattr(detection.nk, "ecg_clean", lambda *args, **kwargs: pytest.fail("Unexpected cleaning"))
    raw = np.sin(np.arange(1000))
    direct = detection.detect_rpeaks(raw)
    preprocessed = detection.detect_rpeaks(raw, filter_raw=True)
    already = detection.detect_rpeaks(preprocessed.processed_signal, input_kind="filtered")
    assert calls == ["filter"]
    assert not direct.preprocessing_applied and not already.preprocessing_applied
    np.testing.assert_array_equal(preprocessed.processed_signal, raw + 1)
    with pytest.raises(ValueError, match="twice"):
        detection.detect_rpeaks(raw, input_kind="filtered", filter_raw=True)
    with pytest.raises(ValueError):
        detection.detect_rpeaks(raw, input_kind="unknown")


def test_rr_and_average_heart_rate():
    seconds, milliseconds, bpm = detection.rr_summary([100, 350, 475], 250)
    np.testing.assert_array_equal(seconds, [1, 0.5])
    np.testing.assert_array_equal(milliseconds, [1000, 500])
    assert bpm == 80  # 60 / mean(RR), not mean(instantaneous HR) = 90.
    for peaks in ([], [100]):
        seconds, milliseconds, bpm = detection.rr_summary(peaks, 250)
        assert seconds.size == milliseconds.size == 0
        assert bpm is None
    with pytest.raises(ValueError):
        detection.rr_summary([1.5, 2.0], 250)


def test_one_to_one_matches_and_timing_errors():
    matched = detection.match_rpeaks([100, 200, 300], [110, 115, 195, 450], 1000, tolerance_ms=20)
    np.testing.assert_array_equal(matched.matched_reference, [100, 200])
    np.testing.assert_array_equal(matched.matched_detected, [110, 195])
    np.testing.assert_array_equal(matched.timing_errors_ms, [10, -5])
    metrics = detection.match_metrics(matched)
    assert (metrics["true_positives"], metrics["false_positives"], metrics["false_negatives"]) == (2, 2, 1)
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["f1_score"] == pytest.approx(4 / 7)
    assert metrics["mean_signed_error_ms"] == 2.5
    assert metrics["mean_absolute_error_ms"] == 7.5
    assert metrics["timing_rmse_ms"] == pytest.approx(np.sqrt(62.5))


def test_matching_inclusive_tolerance_and_cardinality():
    assert detection.match_metrics(detection.match_rpeaks([100], [154], 360))["true_positives"] == 1
    assert detection.match_metrics(detection.match_rpeaks([100], [155], 360))["true_positives"] == 0
    matched = detection.match_rpeaks([100, 130], [80, 110], 1000, tolerance_ms=30)
    assert len(matched.matched_reference) == 2
    with pytest.raises(ValueError, match="Duplicate"):
        detection.match_rpeaks([100], [100, 100], 250)
    with pytest.raises(ValueError):
        detection.match_rpeaks([100], [100], 250, tolerance_ms=-1)


@pytest.mark.parametrize("reference,detected,expected", [([], [], (0, 0, 0)),
    ([100], [], (0, 0, 1)), ([], [100], (0, 1, 0)), ([100], [200], (0, 1, 1))])
def test_empty_or_unmatched_events(reference, detected, expected):
    metrics = detection.match_metrics(detection.match_rpeaks(reference, detected, 1000, tolerance_ms=20))
    assert tuple(metrics[key] for key in ("true_positives", "false_positives", "false_negatives")) == expected
    assert metrics["precision"] == metrics["recall"] == metrics["f1_score"] == 0
    assert metrics["mean_absolute_error_ms"] is None


def test_matching_count_against_independent_dynamic_program():
    generator = np.random.default_rng(42)
    for _ in range(60):
        reference = np.sort(generator.choice(100, 5, replace=False))
        detected = np.sort(generator.choice(100, 6, replace=False))
        table = np.zeros((6, 7), dtype=int)
        for i in range(1, 6):
            for j in range(1, 7):
                table[i, j] = max(table[i - 1, j], table[i, j - 1])
                if abs(int(reference[i - 1]) - int(detected[j - 1])) <= 15:
                    table[i, j] = max(table[i, j], table[i - 1, j - 1] + 1)
        assert len(detection.match_rpeaks(reference, detected, 1000, 15).matched_reference) == table[-1, -1]


def test_heartbeat_annotation_selection(monkeypatch):
    symbols = sorted(detection.BEAT_SYMBOLS) + ["+", "~", "|", "^", "!", "[", "]", "p", "t", "x"]
    events = SimpleNamespace(sample=np.arange(len(symbols), dtype=int) * 100, symbol=symbols)
    monkeypatch.setattr(detection.wfdb, "rdann", lambda path, annotator: events)
    peaks, audit = detection.load_beat_annotations("fixture", 10000)
    assert len(peaks) == len(detection.BEAT_SYMBOLS) == 19
    assert audit["excluded_nonbeats"] == 10
    events.sample[0] = 10000
    with pytest.raises(ValueError):
        detection.load_beat_annotations("fixture", 10000)


def test_stratification_preserves_full_matching_across_boundary():
    # Reference is before the noisy/quiet boundary, detection just after it.
    matches = detection.match_rpeaks([151190, 160000], [151210, 170000], 360)
    first = {"start_sample": 108000, "stop_sample": 151200}
    second = {"start_sample": 151200, "stop_sample": 194400}
    assert detection.match_metrics(select_matches(matches, [first]))["true_positives"] == 1
    assert detection.match_metrics(select_matches(matches, [second]))["true_positives"] == 0
    rows = performance_rows(matches, 650000, 360, stratify=True)
    full = rows[0]
    for key in ("true_positives", "false_positives", "false_negatives"):
        assert sum(row[key] for row in rows if row["scope"] == "interval") == full[key]
        assert sum(row[key] for row in rows if row["scope"] == "pooled") == full[key]


def test_summary_preserves_negative_f1_and_pools_counts():
    rows = [dict(scope="pooled", interval_type="noisy", nominal_snr_db=-6, record="fixture", channel="MLII",
                 variant="raw", true_positives=8, false_positives=2, false_negatives=2, f1_score=0.8),
            dict(scope="pooled", interval_type="noisy", nominal_snr_db=-6, record="fixture", channel="MLII",
                 variant="filtered", true_positives=6, false_positives=4, false_negatives=4, f1_score=0.6)]
    summary = summarize_performance(rows)
    assert summary["worsened_cases"] == 1 and summary["improved_cases"] == 0
    assert summary["case_changes"][0]["f1_change"] == pytest.approx(-0.2)
    assert summary["noisy_micro_counts"][0]["f1_score"] == 0.8
