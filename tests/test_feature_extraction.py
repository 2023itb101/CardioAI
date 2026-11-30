"""Known numerical values, missingness and original-heartbeat alignment."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from src.feature_extraction import (FEATURE_COLUMNS, METADATA_COLUMNS, extract_heartbeat_features,
                                    feature_definitions, heartbeat_features, temporal_features)
from src.segmentation import segment_heartbeats


def test_known_morphological_values():
    values = heartbeat_features([-1, 0, 1, 2], 2, 10)
    expected = {"r_amplitude": 1, "amplitude_max": 2, "amplitude_min": -1,
                "amplitude_peak_to_peak": 3, "amplitude_mean": 0.5, "amplitude_median": 0.5,
                "amplitude_std": np.sqrt(1.25), "amplitude_variance": 1.25,
                "energy": 6, "rms": np.sqrt(1.5), "skewness": 0, "kurtosis_excess": -1.36,
                "qrs_region_energy": 1, "qrs_to_total_energy_ratio": 1 / 6}
    assert values == pytest.approx(expected)


@pytest.mark.parametrize("amplitude", [0, 2, -2, 0.1, -0.3])
def test_constant_segments_and_zero_energy(amplitude):
    result = heartbeat_features(np.full(100, amplitude), 30, 100)
    assert result["amplitude_std"] == result["amplitude_variance"] == 0
    assert result["energy"] == pytest.approx(100 * amplitude ** 2)
    assert result["rms"] == pytest.approx(abs(amplitude))
    assert np.isnan(result["skewness"]) and np.isnan(result["kurtosis_excess"])
    if amplitude == 0:
        assert np.isnan(result["qrs_to_total_energy_ratio"])
    else:
        assert result["qrs_to_total_energy_ratio"] == pytest.approx(0.1)


def test_qrs_region_missing_instead_of_clipped():
    result = heartbeat_features(np.arange(10), 1, 100, qrs_pre_ms=50, qrs_post_ms=50)
    assert np.isnan(result["qrs_region_energy"])
    assert np.isnan(result["qrs_to_total_energy_ratio"])
    assert result["energy"] == 285


def test_known_rr_context_and_boundaries():
    # At fs=100: RR = 1000, 500, 1500 ms. One interval each side.
    result = temporal_features([0, 100, 150, 300], 100, intervals_before=1, intervals_after=1)
    row = result.loc[100]
    assert row["previous_rr_ms"] == 1000
    assert row["next_rr_ms"] == 500
    assert row["previous_next_rr_ratio"] == 2
    assert row["local_mean_rr_ms"] == 750
    assert row["local_std_rr_ms"] == pytest.approx(np.sqrt(125000))
    assert row["rr_deviation_ms"] == 250
    assert row["local_heart_rate_bpm"] == 80
    assert row["local_rr_count"] == 2
    assert np.isnan(result.iloc[0]["previous_rr_ms"])
    assert np.isnan(result.iloc[-1]["next_rr_ms"])
    assert np.isnan(result.iloc[0]["local_mean_rr_ms"])
    assert np.isnan(result.iloc[-1]["local_std_rr_ms"])


@pytest.mark.parametrize("peaks", [[], [100]])
def test_insufficient_peaks(peaks):
    frame = temporal_features(peaks, 250)
    assert len(frame) == len(peaks)
    assert frame.drop(columns="local_rr_count").isna().all().all()


def test_one_interval_mean_can_be_allowed_but_sd_remains_missing():
    frame = temporal_features([100, 200], 100, minimum_local_intervals=1)
    np.testing.assert_array_equal(frame["local_mean_rr_ms"], [1000, 1000])
    assert frame["local_std_rr_ms"].isna().all()


def test_pipeline_aligns_features_with_full_peak_context():
    ecg = np.arange(1000, dtype=float) / 1000
    peaks = np.array([10, 100, 200, 950, 990])
    segments = segment_heartbeats(ecg, peaks, 100)
    original = ecg.copy()
    frame = extract_heartbeat_features(ecg, 100, peaks, segments, "fixture", amplitude_unit="mV")
    np.testing.assert_array_equal(frame["rpeak_sample"], [100, 200, 950])
    np.testing.assert_array_equal(frame["r_amplitude"], ecg[[100, 200, 950]])
    assert frame.iloc[0]["previous_rr_ms"] == 900  # Retains context from skipped boundary beat.
    assert frame.iloc[-1]["next_rr_ms"] == 400
    assert frame.iloc[0]["segment_start_sample"] == 80
    assert frame.iloc[0]["segment_stop_sample"] == 140
    assert frame.attrs["metadata_columns"] == list(METADATA_COLUMNS)
    assert frame.attrs["feature_columns"] == list(FEATURE_COLUMNS)
    assert set(METADATA_COLUMNS).isdisjoint(FEATURE_COLUMNS)
    assert len(FEATURE_COLUMNS) == 21
    np.testing.assert_array_equal(ecg, original)
    # Plain arrays from the existing segmenter are supported too.
    plain = extract_heartbeat_features(ecg, 100, peaks, segments.heartbeats, "fixture", amplitude_unit="mV")
    pd.testing.assert_frame_equal(frame, plain)


def test_empty_pipeline_keeps_schema_and_numeric_columns():
    ecg = np.zeros(1000)
    segments = segment_heartbeats(ecg, [], 100)
    frame = extract_heartbeat_features(ecg, 100, [], segments, "empty")
    assert frame.empty and list(frame.columns) == [*METADATA_COLUMNS, *FEATURE_COLUMNS]
    assert all(frame[column].dtype.kind == "f" for column in FEATURE_COLUMNS)


def test_pipeline_single_beat_missing_temporal_values():
    ecg = np.sin(np.arange(1000))
    segments = segment_heartbeats(ecg, [500], 250)
    frame = extract_heartbeat_features(ecg, 250, [500], segments, "single")
    assert len(frame) == 1
    assert frame.iloc[0]["local_rr_count"] == 0
    assert frame.iloc[0]["energy"] > 0
    assert np.isnan(frame.iloc[0]["previous_next_rr_ratio"])


@pytest.mark.parametrize("fault", ["samples", "row_order", "peak", "start", "time_grid", "nan"])
def test_alignment_and_missing_sample_errors(fault):
    ecg = np.arange(1000, dtype=float)
    peaks = [100, 300]
    segments = deepcopy(segment_heartbeats(ecg, peaks, 100))
    if fault == "samples":
        segments.heartbeats[0, 0] += 1
    elif fault == "row_order":
        segments.heartbeats = segments.heartbeats[::-1]
    elif fault == "peak":
        segments.rpeaks[0] = 101
    elif fault == "start":
        segments.start_samples[0] += 1
    elif fault == "time_grid":
        segments.relative_time_seconds *= 2
    else:
        segments.heartbeats[0, 0] = np.nan
    with pytest.raises(ValueError):
        extract_heartbeat_features(ecg, 100, peaks, segments, "fixture")


@pytest.mark.parametrize("kwargs", [{"sampling_frequency": 0}, {"sampling_frequency": True},
    {"sampling_frequency": np.nan}, {"intervals_before": -1}, {"intervals_before": 1.5},
    {"intervals_after": True}, {"intervals_before": 0, "intervals_after": 0},
    {"minimum_local_intervals": 0}])
def test_invalid_temporal_parameters(kwargs):
    arguments = {"sampling_frequency": 250, **kwargs}
    with pytest.raises(ValueError):
        temporal_features([100, 200], **arguments)


@pytest.mark.parametrize("peaks", [[100, 100], [200, 100], [-1, 100], [1.5, 2.5]])
def test_invalid_peaks_and_zero_rr_rejected(peaks):
    with pytest.raises(ValueError):
        temporal_features(peaks, 250)


@pytest.mark.parametrize("samples", [[1, np.nan], [1, np.inf], [1j, 1j], [[1, 2]], []])
def test_invalid_heartbeat_samples(samples):
    with pytest.raises(ValueError):
        heartbeat_features(samples, 0, 100)


def test_invalid_pipeline_identifier_and_ecg():
    with pytest.raises(ValueError):
        extract_heartbeat_features(np.zeros(1000), 250, [], np.empty((0, 150)), "")
    ecg = np.zeros(1000)
    ecg[10] = np.nan
    with pytest.raises(ValueError):
        extract_heartbeat_features(ecg, 250, [], np.empty((0, 150)), "fixture")


def test_feature_definitions_and_reproducibility():
    ecg = np.random.default_rng(42).normal(size=1000)
    peaks = [100, 300, 500, 700]
    segments = segment_heartbeats(ecg, peaks, 250)
    first = extract_heartbeat_features(ecg, 250, peaks, segments, "fixture")
    second = extract_heartbeat_features(ecg, 250, peaks, segments, "fixture")
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    definitions = feature_definitions("mV").set_index("column")
    assert set(definitions.index) == set(first.columns)
    assert definitions.loc["energy", "units"] == "mV^2"
    assert definitions.loc["recording_id", "role"] == "metadata"
    assert definitions.loc["next_rr_ms", "role"] == "feature"
    assert not any("label" in column or "annotation" in column for column in FEATURE_COLUMNS)
