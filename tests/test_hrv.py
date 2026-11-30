"""Recording variability formulas and gap-preserving validated NN support."""

import numpy as np
import pytest

from src.hrv import calculate_hrv, hrv_definitions, hrv_from_rpeaks


def test_known_rr_variability_values():
    rr = [1000, 1050, 1150, 1100]
    result = calculate_hrv(rr, recording_duration_seconds=5)
    assert result["interval_kind"] == "RR_unvalidated"
    assert result["mean_rr_ms"] == 1075
    assert result["average_heart_rate_bpm"] == pytest.approx(60000 / 1075)
    assert result["sdrr_ms"] == pytest.approx(np.sqrt(12500 / 3))
    assert result["rmssd_ms"] == pytest.approx(np.sqrt(5000))
    assert result["prr50_percent"] == pytest.approx(100 / 3)  # Exactly 50 ms is not >50.
    assert np.isnan(result["sdnn_ms"]) and np.isnan(result["pnn50_percent"])
    assert result["successive_difference_count"] == 3
    assert not result["recording_duration_sufficient"]


def test_validated_nn_changes_naming_not_formula():
    rr = [1000, 1050, 1150, 1100]
    result = calculate_hrv(rr, validated_nn_mask=[True] * 4)
    assert result["interval_kind"] == "NN_caller_validated"
    assert result["sdnn_ms"] == pytest.approx(np.sqrt(12500 / 3))
    assert result["pnn50_percent"] == pytest.approx(100 / 3)
    assert np.isnan(result["sdrr_ms"]) and np.isnan(result["prr50_percent"])


@pytest.mark.parametrize("mask_name", ["valid_mask", "validated_nn_mask"])
def test_rejected_intervals_are_never_bridged(mask_name):
    result = calculate_hrv([1000, 1100, 500, 800, 900], **{mask_name: [True, True, False, True, True]})
    assert result["accepted_interval_count"] == 4
    assert result["rejected_or_missing_interval_count"] == 1
    assert result["successive_difference_count"] == 2
    assert result["rmssd_ms"] == 100  # Only the two original adjacent 100 ms differences.
    assert result["longest_contiguous_accepted_seconds"] == pytest.approx(2.1)


def test_abnormal_beat_excludes_both_touching_intervals():
    normal_beats = np.array([True, True, False, True, True, True])
    validated_nn = normal_beats[:-1] & normal_beats[1:]
    result = calculate_hrv([900, 500, 1200, 1000, 1010], validated_nn_mask=validated_nn)
    assert result["accepted_interval_count"] == 3
    assert result["successive_difference_count"] == 1
    assert result["rmssd_ms"] == 10
    assert result["pnn50_percent"] == 0


def test_missing_rr_intervals_remain_gaps():
    result = calculate_hrv([1000, np.nan, 900, 950])
    assert result["accepted_interval_count"] == 3
    assert result["successive_difference_count"] == 1
    assert result["rmssd_ms"] == 50
    assert result["prr50_percent"] == 0
    assert result["mean_rr_ms"] == 950
    assert result["recording_duration_sufficient"] is None


@pytest.mark.parametrize("rr", [[], [np.nan], [1000]])
def test_empty_and_insufficient_intervals(rr):
    result = calculate_hrv(rr)
    assert result["status"] == "insufficient_intervals"
    assert np.isnan(result["sdrr_ms"]) and np.isnan(result["rmssd_ms"])
    assert np.isnan(result["prr50_percent"])
    if result["accepted_interval_count"] == 0:
        assert np.isnan(result["average_heart_rate_bpm"])


def test_no_adjacent_accepted_intervals():
    result = calculate_hrv([1000, np.nan, 900])
    assert result["status"] == "no_adjacent_accepted_intervals"
    assert np.isfinite(result["sdrr_ms"])
    assert result["successive_difference_count"] == 0
    assert np.isnan(result["rmssd_ms"])


def test_duration_flags_and_fragmentation():
    short = calculate_hrv(np.full(299, 1000), recording_duration_seconds=299)
    sufficient = calculate_hrv(np.full(300, 1000), recording_duration_seconds=300)
    assert not short["recording_duration_sufficient"]
    assert sufficient["recording_duration_sufficient"] and sufficient["contiguous_duration_sufficient"]
    assert sufficient["sdrr_ms"] == sufficient["rmssd_ms"] == sufficient["prr50_percent"] == 0
    fragmented = calculate_hrv(np.full(400, 1000), valid_mask=np.arange(400) % 2 == 0,
                               recording_duration_seconds=400)
    assert fragmented["recording_duration_sufficient"]
    assert not fragmented["contiguous_duration_sufficient"]
    assert fragmented["successive_difference_count"] == 0


@pytest.mark.parametrize("rr", [[0, 1000], [-1, 1000], [np.inf], [-np.inf], [[1000, 1100]], [1j], [True], ["1000"]])
def test_invalid_intervals(rr):
    with pytest.raises(ValueError):
        calculate_hrv(rr)


@pytest.mark.parametrize("kwargs", [{"valid_mask": [1, 0]}, {"valid_mask": [True]},
    {"validated_nn_mask": [True]}, {"validated_nn_mask": [1, 1]},
    {"recording_duration_seconds": 0}, {"recording_duration_seconds": 1},
    {"minimum_duration_seconds": 0}, {"minimum_duration_seconds": np.nan}])
def test_invalid_masks_and_durations(kwargs):
    with pytest.raises(ValueError):
        calculate_hrv([1000, 1100], **kwargs)


def test_peak_wrapper_and_reproducibility():
    peaks = [100, 350, 475]
    result = hrv_from_rpeaks(peaks, 250, recording_duration_seconds=2)
    assert result["mean_rr_ms"] == 750
    assert result["average_heart_rate_bpm"] == 80
    assert result["rmssd_ms"] == 500
    assert result == hrv_from_rpeaks(peaks, 250, recording_duration_seconds=2)
    assert hrv_from_rpeaks([], 250)["accepted_interval_count"] == 0
    with pytest.raises(ValueError):
        hrv_from_rpeaks([100, 100], 250)
    with pytest.raises(ValueError):
        hrv_from_rpeaks(peaks, 0)


def test_p50_uses_strict_threshold_on_360_hz_sample_grid():
    # These intervals differ by exactly 18/360 seconds = 50 ms, despite float
    # subtraction yielding a value slightly greater than 50 on this platform.
    result = hrv_from_rpeaks([0, 298, 614], 360)
    assert result["prr50_percent"] == 0
    assert result["rmssd_ms"] == pytest.approx(50)
    assert calculate_hrv([1000, 1050.000001])["prr50_percent"] == 100
    assert {item["column"] for item in hrv_definitions()} >= {"sdnn_ms", "rmssd_ms", "pnn50_percent"}
