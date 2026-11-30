"""Known-truth metrics, protocol boundaries and whole-record processing tests."""

import csv
import json

import numpy as np
import pytest

from benchmark_filters import result_summary, save_rows
from src.evaluation import (OrderComparisonFilter, comparison_metrics,
                            evaluate_recording, evaluation_intervals)
from src.preprocessing import ECGFilterEngine, FilterResult


def test_protocol_intervals_cover_every_sample_once():
    intervals = evaluation_intervals(650000, 360)
    assert len(intervals) == 14
    assert intervals[0]["stop_sample"] == 108000
    assert intervals[1]["start_sample"] == 108000
    assert intervals[1]["stop_sample"] == 151200
    assert intervals[1]["interval_type"] == "noisy"
    assert intervals[2]["interval_type"] == "noise_free"
    assert intervals[-1]["interval_type"] == "noisy"
    assert intervals[-1]["stop_sample"] == 650000
    assert sum(item["stop_sample"] - item["start_sample"] for item in intervals) == 650000
    assert all(a["stop_sample"] == b["start_sample"] for a, b in zip(intervals, intervals[1:]))


@pytest.mark.parametrize("count,fs", [(0, 360), (1.5, 360), (100, 0), (100, np.nan), (100, 1.001)])
def test_invalid_interval_parameters(count, fs):
    with pytest.raises(ValueError):
        evaluation_intervals(count, fs)


def test_metrics_include_negative_results_and_centering():
    reference = np.tile([-1., 1.], 100)
    observed = reference + 0.1
    filtered = reference + 0.2
    result = comparison_metrics(reference, observed, filtered)
    assert result["input_snr_db"] == pytest.approx(20)
    assert result["output_snr_db"] == pytest.approx(13.97940009)
    assert result["snr_improvement_db"] == pytest.approx(-6.02059991)
    assert result["output_rmse_mv"] == pytest.approx(0.2)
    assert result["output_pearson"] == pytest.approx(1)
    assert result["centered_output_rmse_mv"] < 1e-14
    with pytest.raises(ValueError):
        comparison_metrics(reference, observed[:-1], filtered)


def test_filter_full_record_before_selecting_and_pool_by_samples():
    calls = []

    class TrackingEngine:
        sampling_frequency = 2

        def filter(self, values):
            calls.append(len(values))
            return FilterResult(values * 0.8, 0.01)

    # More than two complete noisy intervals, with a final partial interval.
    n = 1700
    reference = np.sin(np.arange(n))
    observed = reference + np.linspace(0.1, 1, n)
    rows, controls, filtered = evaluate_recording(reference, observed, TrackingEngine())
    assert calls == [n, n]
    pooled = next(row for row in rows if row["scope"] == "pooled" and row["interval_type"] == "noisy")
    selected = np.zeros(n, dtype=bool)
    for interval in evaluation_intervals(n, 2):
        if interval["interval_type"] == "noisy":
            selected[interval["start_sample"]:interval["stop_sample"]] = True
    expected = comparison_metrics(reference[selected], observed[selected], filtered[selected])
    assert pooled["output_snr_db"] == pytest.approx(expected["output_snr_db"])
    assert pooled["evaluated_samples"] == selected.sum()
    assert all(row["input_rmse_mv"] == 0 for row in controls)


@pytest.mark.parametrize("order", [2, 4, 6])
@pytest.mark.parametrize("notch", [None, 50, 60])
def test_order_adapter_uses_stable_sos_and_engine_filter(order, notch):
    engine = OrderComparisonFilter(360, order, notch_frequency=notch)
    assert len(engine.sos) == order + (notch is not None)
    time = np.arange(360 * 20) / 360
    reference = np.sin(2 * np.pi * 5 * time)
    noisy = reference + 0.5 * np.sin(2 * np.pi * 100 * time)
    output = engine.filter(noisy).filtered
    middle = slice(1800, -1800)
    assert np.sqrt(np.mean((reference[middle] - output[middle]) ** 2)) < 0.025
    if order == 4:
        baseline = ECGFilterEngine(360, notch_frequency=notch)
        np.testing.assert_array_equal(engine.sos, baseline.sos)
        np.testing.assert_array_equal(output, baseline.filter(noisy).filtered)


@pytest.mark.parametrize("order", [0, 3, 8, True])
def test_invalid_order(order):
    with pytest.raises(ValueError):
        OrderComparisonFilter(360, order)


def test_csv_json_export_handles_nonfinite_metrics(tmp_path):
    rows = [{"label": "perfect", "snr": float("inf"), "correlation": float("nan"), "rmse": 0.0}]
    save_rows(tmp_path, "fixture", rows)
    assert json.loads((tmp_path / "fixture.json").read_text())[0]["snr"] is None
    with (tmp_path / "fixture.csv").open(newline="") as stream:
        saved = list(csv.DictReader(stream))
    assert saved[0]["snr"] == ""
    assert float(saved[0]["rmse"]) == 0


def test_result_summary_retains_negative_cases():
    rows = []
    for order in (2, 4, 6):
        for change in (-2, 3):
            rows.append({"scope": "pooled", "interval_type": "noisy", "order": order,
                         "input_snr_db": 0, "output_snr_db": change, "snr_improvement_db": change,
                         "input_rmse_mv": 1, "output_rmse_mv": 1, "output_pearson": 0.5,
                         "centered_snr_improvement_db": change})
    summary = result_summary(rows, [])
    assert summary["pooled_noisy_by_order"]["4"]["negative_cases"] == 1
    assert summary["pooled_noisy_by_order"]["4"]["snr_improvement_db"]["min"] == -2
    assert summary["controlled_notch_output_snr_delta_db"] is None
