import numpy as np

from benchmark_adaptive import evaluate, synthetic_cases
from src.adaptive_preprocessing import filter_adaptively, select_filter


def test_notch_requires_explicit_permission():
    time = np.arange(3600) / 360
    signal = np.sin(2 * np.pi * 60 * time)
    assert select_filter(signal, 360).notch_hz is None
    assert select_filter(signal, 360, allow_notch=True).notch_hz == 60


def test_adaptive_filters_preserve_grid_and_report_synthetic_drift():
    case = next(case for case in synthetic_cases() if case[0] == "drift")
    _, fs, _, raw, _, _ = case
    before = raw.copy()
    result, decision = filter_adaptively(raw, fs)
    assert decision.highpass_hz == .75
    assert result.filtered.shape == raw.shape and np.array_equal(before, raw)
    fixed, adaptive, _ = evaluate(case)
    assert fixed["case"] == adaptive["case"] == "drift"
    assert np.isfinite(adaptive["rmse"]) and adaptive["f1_score"] == 1.0
