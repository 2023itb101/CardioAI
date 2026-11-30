"""Engineering checks use known synthetic truth, not clinical claims."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import neurokit2 as nk
import pytest

from src import ECGFilterEngine, load_ecg_csv
from src.signal_quality import assess_signal_quality, reference_metrics
from src.visualization import save_comparison_plots


@pytest.mark.parametrize("fs", [100, 250, 360, 500])
def test_valid_signal_and_input_preservation(fs):
    time = np.arange(fs * 20) / fs
    raw = np.sin(2 * np.pi * 5 * time)
    original = raw.copy()
    raw.setflags(write=False)
    result = ECGFilterEngine(fs).filter(raw)
    np.testing.assert_array_equal(raw, original)
    assert result.filtered.shape == raw.shape
    assert np.all(np.isfinite(result.filtered))
    assert not np.shares_memory(result.filtered, raw)
    assert result.processing_seconds >= 0


@pytest.mark.parametrize("kwargs", [
    {"sampling_frequency": value} for value in (0, -1, np.nan, np.inf, True, "250", 80, 1j)
] + [
    {"highpass_cutoff": 0}, {"highpass_cutoff": 40}, {"highpass_cutoff": np.nan},
    {"lowpass_cutoff": 125}, {"lowpass_cutoff": -1}, {"lowpass_cutoff": np.inf},
    {"notch_frequency": 49}, {"notch_frequency": True}, {"notch_quality": 0},
    {"sampling_frequency": 100, "notch_frequency": 50},
    {"sampling_frequency": 120, "notch_frequency": 60},
])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        ECGFilterEngine(**kwargs)


@pytest.mark.parametrize("samples", [[], [1], np.zeros(27), np.zeros((100, 1)),
    np.zeros((2, 100)), 1.0, [1, np.nan] * 50, [1, np.inf] * 50,
    [1, -np.inf] * 50, [1j] * 100, ["1"] * 100, [True] * 100])
def test_invalid_samples(samples):
    with pytest.raises(ValueError):
        ECGFilterEngine().filter(samples)


def test_padding_length_boundary():
    for notch in (None, 50, 60):
        engine = ECGFilterEngine(notch_frequency=notch)
        with pytest.raises(ValueError, match="at least"):
            engine.filter(np.zeros(engine.minimum_samples - 1))
        assert len(engine.filter(np.zeros(engine.minimum_samples)).filtered) == engine.minimum_samples


def test_noise_attenuation_and_clean_signal_distortion():
    fs = 250
    time = np.arange(fs * 40) / fs
    clean = np.sin(2 * np.pi * 5 * time) + 0.2 * np.sin(2 * np.pi * 15 * time)
    noisy = clean + 0.8 * np.sin(2 * np.pi * 0.2 * time) + 0.4 + 0.3 * np.sin(2 * np.pi * 80 * time)
    engine = ECGFilterEngine(fs)
    filtered = engine.filter(noisy).filtered
    interior = slice(5 * fs, -5 * fs)
    before = reference_metrics(clean[interior], noisy[interior])
    after = reference_metrics(clean[interior], filtered[interior])
    assert after["snr_db"] - before["snr_db"] > 20
    assert after["rmse"] < 0.03
    clean_result = engine.filter(clean).filtered
    distortion = reference_metrics(clean[interior], clean_result[interior])
    assert distortion["rmse"] < 0.01
    assert distortion["pearson_correlation"] > 0.999
    # Directly measure rejected low/high frequencies, excluding edge transients.
    for frequency in (0.2, 80):
        tone = np.sin(2 * np.pi * frequency * time)
        output = engine.filter(tone).filtered
        assert np.std(output[interior]) / np.std(tone[interior]) < 0.02


@pytest.mark.parametrize("frequency", [50, 60])
def test_optional_notch_attenuation(frequency):
    fs = 250
    time = np.arange(fs * 30) / fs
    tone = np.sin(2 * np.pi * frequency * time)
    default = ECGFilterEngine(fs)
    notch = ECGFilterEngine(fs, notch_frequency=frequency)
    middle = slice(5 * fs, -5 * fs)
    normal = default.filter(tone).filtered[middle]
    suppressed = notch.filter(tone).filtered[middle]
    assert default.notch_frequency is None
    # Project onto the notch frequency: total variance also includes slow edge
    # transients introduced by the high-pass, which are not notch leakage.
    basis = np.exp(-2j * np.pi * frequency * time[middle])
    assert abs(np.mean(suppressed * basis)) < abs(np.mean(normal * basis)) * 0.001


def test_welch_psd_frequency_and_power():
    fs = 250
    time = np.arange(fs * 10) / fs
    frequency, density = ECGFilterEngine(fs).power_spectral_density(np.sin(2 * np.pi * 10 * time))
    assert frequency[np.argmax(density)] == pytest.approx(10)
    assert np.trapezoid(density, frequency) == pytest.approx(0.5, abs=0.01)
    assert frequency[-1] <= fs / 2
    with pytest.raises(ValueError):
        ECGFilterEngine().power_spectral_density([1, np.nan])
    with pytest.raises(ValueError):
        ECGFilterEngine().power_spectral_density([1, 2], segment_seconds=0)


def test_csv_input(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("time,ecg\n0,1\n1,2\n2,3\n", encoding="utf-8")
    np.testing.assert_array_equal(load_ecg_csv(path, column=1, skip_header=1), [1, 2, 3])
    path.write_text("1\n2\n3\n", encoding="utf-8")
    np.testing.assert_array_equal(load_ecg_csv(path), [1, 2, 3])
    path.write_text("1\nNaN\n3\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_ecg_csv(path)
    with pytest.raises(ValueError):
        load_ecg_csv(path, column=-1)
    with pytest.raises(ValueError):
        load_ecg_csv(path, skip_header=0.5)


def test_quality_indicators():
    flat = assess_signal_quality(np.zeros(501), 250)
    assert flat["flatline_detected"]
    assert flat["longest_flatline_seconds"] == 2
    assert flat["clipping_detected"] is None
    assert not flat["excessive_amplitude_variation"]
    values = np.tile([-0.1, 0.1], 500)
    values[-1] = 10
    quality = assess_signal_quality(values, 250, adc_limits=(-1, 1))
    assert quality["clipping_detected"]
    assert quality["clipping_fraction"] == 0.001
    assert quality["excessive_amplitude_variation"]
    assert not quality["flatline_detected"]
    assert not assess_signal_quality(values[:-1], 250)["excessive_amplitude_variation"]
    # A partial flatline within an otherwise varying recording is also caught.
    values[100:401] = 0
    assert assess_signal_quality(values, 250)["flatline_detected"]


@pytest.mark.parametrize("kwargs", [{"adc_limits": (1, -1)}, {"adc_limits": (0, np.inf)},
    {"flatline_tolerance": -1}, {"flatline_seconds": 0}, {"variation_threshold": 0}])
def test_invalid_quality_parameters(kwargs):
    with pytest.raises(ValueError):
        assess_signal_quality([1, 2, 3], 250, **kwargs)


def test_reference_metrics():
    reference = np.array([-1.0, 1.0] * 10)
    metrics = reference_metrics(reference, reference + 0.1)
    assert metrics["snr_db"] == pytest.approx(20)
    assert metrics["rmse"] == pytest.approx(0.1)
    assert metrics["pearson_correlation"] == pytest.approx(1)
    assert np.isinf(reference_metrics(reference, reference)["snr_db"])
    assert np.isnan(reference_metrics([0, 0], [0, 0])["pearson_correlation"])
    with pytest.raises(ValueError):
        reference_metrics([1, 2], [1, 2, 3])


def test_clean_synthetic_ecg_distortion_and_reproducibility():
    options = dict(duration=30, sampling_rate=250, noise=0, random_state=42)
    clean = nk.ecg_simulate(**options)
    np.testing.assert_array_equal(clean, nk.ecg_simulate(**options))
    filtered = ECGFilterEngine().filter(clean).filtered
    # Absolute reference comparisons include removed baseline and boundary effects.
    full = reference_metrics(clean, filtered)
    interior = reference_metrics(clean[750:-750], filtered[750:-750])
    assert full["rmse"] < 0.12
    assert full["pearson_correlation"] > 0.90
    assert interior["pearson_correlation"] > 0.97


def test_visualization(tmp_path):
    engine = ECGFilterEngine()
    raw = np.sin(2 * np.pi * 5 * np.arange(1000) / 250)
    paths = save_comparison_plots(raw, engine.filter(raw).filtered, engine, tmp_path)
    for path in paths:
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert path.stat().st_size > 1000
    with pytest.raises(ValueError):
        save_comparison_plots(raw, raw[:-1], engine, tmp_path)


def test_csv_demo_end_to_end(tmp_path):
    fs = 250
    raw = np.sin(2 * np.pi * 5 * np.arange(2500) / fs)
    csv_path = tmp_path / "raw.csv"
    np.savetxt(csv_path, raw, delimiter=",")
    output = tmp_path / "output"
    completed = subprocess.run([sys.executable, "demo_filter.py", "--csv", str(csv_path),
                                "--fs", str(fs), "--output-dir", str(output)],
                               cwd=Path(__file__).resolve().parents[1],
                               capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr
    report = json.loads((output / "metrics.json").read_text())
    assert report["sample_count"] == len(raw)
    assert report["metrics_full_recording"] is None
    saved = np.loadtxt(output / "ecg_signals.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(saved[:, 1], raw)
    assert saved.shape == (len(raw), 3)
