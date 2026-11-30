"""Reproducible synthetic ECG demonstration or single-channel CSV filtration."""

import argparse
import json
from pathlib import Path
import platform

import neurokit2 as nk
import numpy as np
import scipy

from src import ECGFilterEngine, load_ecg_csv
from src.preprocessing import positive_number
from src.signal_quality import assess_signal_quality, reference_metrics
from src.visualization import save_comparison_plots


def json_safe(value):
    """Represent undefined/infinite measurements as JSON null, never invalid JSON."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fs", type=int, default=250, help="Sampling frequency in Hz")
    parser.add_argument("--duration", type=int, default=30, help="Synthetic duration in seconds")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--highpass", type=float, default=0.5)
    parser.add_argument("--lowpass", type=float, default=40.0)
    parser.add_argument("--baseline-amplitude", type=float, default=0.5)
    parser.add_argument("--baseline-frequency", type=float, default=0.2)
    parser.add_argument("--dc-offset", type=float, default=0.3)
    parser.add_argument("--high-frequency-amplitude", type=float, default=0.15)
    parser.add_argument("--high-frequency", type=float, default=80.0)
    parser.add_argument("--mains-amplitude", type=float, default=0.0, help="Optional 50 Hz interference")
    parser.add_argument("--notch", type=int, choices=[50, 60], default=None)
    parser.add_argument("--csv", type=Path, help="Use CSV instead of synthetic data")
    parser.add_argument("--column", type=int, default=0)
    parser.add_argument("--skip-header", type=int, default=0)
    parser.add_argument("--adc-min", type=float)
    parser.add_argument("--adc-max", type=float)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    try:
        engine = ECGFilterEngine(args.fs, args.highpass, args.lowpass, args.notch)
        if (args.adc_min is None) != (args.adc_max is None):
            raise ValueError("Supply both --adc-min and --adc-max.")
        adc_limits = None if args.adc_min is None else (args.adc_min, args.adc_max)
        reference = None
        if args.csv is not None:
            raw = load_ecg_csv(args.csv, args.column, args.skip_header)
        else:
            positive_number(args.duration, "Duration")
            for name in ("baseline_amplitude", "high_frequency_amplitude", "mains_amplitude"):
                value = getattr(args, name)
                if not np.isfinite(value) or value < 0:
                    raise ValueError(f"{name} must be finite and non-negative.")
            if not np.isfinite(args.dc_offset):
                raise ValueError("DC offset must be finite.")
            for amplitude, frequency in ((args.baseline_amplitude, args.baseline_frequency),
                                         (args.high_frequency_amplitude, args.high_frequency),
                                         (args.mains_amplitude, 50.0)):
                if amplitude > 0 and not 0 < positive_number(frequency, "Noise frequency") < args.fs / 2:
                    raise ValueError("Active noise frequencies must be below Nyquist.")
            reference = nk.ecg_simulate(duration=args.duration, sampling_rate=args.fs,
                                        noise=0, heart_rate=70, random_state=args.seed)
            time = np.arange(len(reference)) / args.fs
            raw = (reference + args.dc_offset
                   + args.baseline_amplitude * np.sin(2 * np.pi * args.baseline_frequency * time)
                   + args.high_frequency_amplitude * np.sin(2 * np.pi * args.high_frequency * time)
                   + args.mains_amplitude * np.sin(2 * np.pi * 50 * time))
        result = engine.filter(raw)
        quality = assess_signal_quality(raw, args.fs, adc_limits=adc_limits)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        plots = save_comparison_plots(raw, result.filtered, engine, args.output_dir,
                                      reference=reference)
        time = np.arange(len(raw)) / args.fs
        columns = [time, raw, result.filtered]
        header = "time_seconds,raw,filtered"
        if reference is not None:
            columns.append(reference)
            header += ",clean_reference"
        np.savetxt(args.output_dir / "ecg_signals.csv", np.column_stack(columns),
                   delimiter=",", header=header, comments="")
        report = {
            "source": "synthetic_neurokit2" if reference is not None else str(args.csv),
            "configuration": {key: str(value) if isinstance(value, Path) else value
                              for key, value in vars(args).items()},
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "scipy": scipy.__version__, "neurokit2": nk.__version__},
            "sample_count": len(raw), "duration_seconds": len(raw) / args.fs,
            "processing_seconds": result.processing_seconds,
            "quality_raw": quality,
            "quality_filtered": assess_signal_quality(result.filtered, args.fs),
            "metrics_full_recording": None,
            "metrics_interior": None,
            "limitations": ["Synthetic engineering demonstration, not clinical validation.",
                            "Offline rhythm-analysis bandwidth; edge effects and morphology changes remain.",
                            "Quality thresholds depend on amplitude units; no ADC limits assumed.",
                            "CSV has no known clean reference; reference metrics are unavailable.",
                            "Undefined or infinite numerical metrics are saved as JSON null."],
        }
        if reference is not None:
            report["metrics_full_recording"] = {
                "before": reference_metrics(reference, raw),
                "after": reference_metrics(reference, result.filtered),
                "clean_filter_distortion": reference_metrics(reference, engine.filter(reference).filtered),
            }
            # Separately label a fixed edge exclusion; never substitute it for full metrics.
            trim = int(3 * args.fs)
            if len(raw) - 2 * trim >= 2:
                report["metrics_interior"] = {
                    "excluded_seconds_each_edge": 3,
                    "before": reference_metrics(reference[trim:-trim], raw[trim:-trim]),
                    "after": reference_metrics(reference[trim:-trim], result.filtered[trim:-trim]),
                }
        report = json_safe(report)
        (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                     encoding="utf-8")
        print(f"Filtered {len(raw)} samples in {result.processing_seconds:.6f} s.")
        if reference is not None:
            metrics = report["metrics_full_recording"]
            print(f"Full-recording SNR: {metrics['before']['snr_db']:.3f} -> {metrics['after']['snr_db']:.3f} dB")
        print(f"Saved {plots[0]}, {plots[1]}, ecg_signals.csv and metrics.json in {args.output_dir}.")
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
