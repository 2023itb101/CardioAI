"""Original-grid window alignment, units, rounding and boundary tests."""

import numpy as np
import pytest

from src.segmentation import segment_heartbeats


def test_default_windows_alignment_and_boundaries():
    raw = np.arange(1000, dtype=float)
    original = raw.copy()
    raw.setflags(write=False)
    result = segment_heartbeats(raw, [49, 50, 900, 901, 999], 250)
    assert result.heartbeats.shape == (2, 150)
    assert (result.pre_samples, result.post_samples) == (50, 100)
    np.testing.assert_array_equal(result.rpeaks, [50, 900])
    np.testing.assert_array_equal(result.start_samples, [0, 850])
    np.testing.assert_array_equal(result.stop_samples, [150, 1000])
    assert result.skipped_boundary_count == 3
    np.testing.assert_array_equal(result.heartbeats[:, 50], raw[result.rpeaks])
    np.testing.assert_array_equal(result.heartbeats[1], raw[850:1000])
    np.testing.assert_array_equal(raw, original)
    assert not np.shares_memory(raw, result.heartbeats)
    assert result.relative_time_seconds[50] == 0


@pytest.mark.parametrize("fs,pre,post", [(100, 20, 40), (250, 50, 100), (360, 72, 144), (500, 100, 200)])
def test_sampling_frequency_conversion(fs, pre, post):
    result = segment_heartbeats(np.zeros(fs * 5), [fs], fs)
    assert result.heartbeats.shape == (1, pre + post)
    assert result.pre_samples == pre and result.post_samples == post
    assert result.relative_time_seconds[0] == pytest.approx(-0.2)


def test_custom_duration_and_half_up_rounding():
    result = segment_heartbeats(np.arange(1000), [100, 200], 250, pre_ms=202, post_ms=402)
    assert (result.pre_samples, result.post_samples) == (51, 101)
    np.testing.assert_array_equal(result.heartbeats[0], np.arange(49, 201))


@pytest.mark.parametrize("peaks", [[], [0, 999]])
def test_no_complete_heartbeats(peaks):
    result = segment_heartbeats(np.zeros(1000), peaks, 250)
    assert result.heartbeats.shape == (0, 150)
    assert result.rpeaks.size == result.start_samples.size == result.stop_samples.size == 0
    assert result.skipped_boundary_count == len(peaks)


@pytest.mark.parametrize("kwargs", [{"sampling_frequency": 0}, {"sampling_frequency": np.nan},
    {"sampling_frequency": True}, {"pre_ms": 0}, {"post_ms": -1}, {"pre_ms": np.inf},
    {"pre_ms": 0.001}, {"post_ms": 0.001}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        segment_heartbeats(np.zeros(1000), [500], **kwargs)


@pytest.mark.parametrize("peaks", [[-1], [1000], [10.5], [[100]], [True]])
def test_invalid_peak_locations(peaks):
    with pytest.raises(ValueError):
        segment_heartbeats(np.zeros(1000), peaks)


def test_sorted_unique_peaks_and_overlapping_windows():
    result = segment_heartbeats(np.arange(1000), [300, 250, 300])
    np.testing.assert_array_equal(result.rpeaks, [250, 300])
    assert result.skipped_boundary_count == 0
    np.testing.assert_array_equal(result.heartbeats[0, 50:], result.heartbeats[1, :100])
