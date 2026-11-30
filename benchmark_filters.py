"""Acquire paired ECGs and benchmark offline filtering on documented NST intervals."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import wfdb

from demo_filter import json_safe
from src.dataset_loader import (REFERENCE_RECORDS, SNR_LEVELS, VERSION, cache_datasets,
                                cache_manifest, load_pair)
from src.evaluation import OrderComparisonFilter, evaluate_recording
from src.visualization import save_comparison_plots


def save_rows(directory, stem, rows):
    """Write matching CSV/strict JSON; non-finite metrics become null/blank."""
    # json_safe from the milestone-1 demo handles dictionaries/scalars; process
    # each row here because this benchmark serializes lists of measurements.
    safe = [json_safe(row) for row in rows]
    (directory / f"{stem}.json").write_text(json.dumps(safe, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (directory / f"{stem}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(safe[0]))
        writer.writeheader()
        writer.writerows(safe)


def result_summary(rows, mains_rows):
    """Descriptive ranges across cases, not population or patient estimates."""
    pooled = [row for row in rows if row["scope"] == "pooled" and row["interval_type"] == "noisy"]
    summary = {}
    metrics = ("input_snr_db", "output_snr_db", "snr_improvement_db", "input_rmse_mv",
               "output_rmse_mv", "output_pearson", "centered_snr_improvement_db")
    for order in (2, 4, 6):
        selected = [row for row in pooled if row["order"] == order]
        summary[str(order)] = {key: {"min": min(row[key] for row in selected),
                                     "max": max(row[key] for row in selected),
                                     "mean": float(np.mean([row[key] for row in selected]))}
                               for key in metrics}
        summary[str(order)]["negative_cases"] = sum(row["snr_improvement_db"] < 0 for row in selected)
    deltas = []
    pooled_mains = [row for row in mains_rows if row["scope"] == "pooled" and row["interval_type"] == "noisy"]
    for row in pooled_mains:
        if row["notch_frequency"] is not None:
            other = next(candidate for candidate in pooled_mains if candidate["notch_frequency"] is None
                         and all(candidate[key] == row[key] for key in ("reference_record", "channel", "nominal_snr_db")))
            deltas.append(row["output_snr_db"] - other["output_snr_db"])
    return {"pooled_noisy_by_order": summary,
            "controlled_notch_output_snr_delta_db": None if not deltas else {
                "min": min(deltas), "max": max(deltas), "mean": float(np.mean(deltas)),
                "positive_cases": sum(value > 0 for value in deltas), "cases": len(deltas)}}


def summary_plots(rows, output):
    """Show every record/channel separately; no patient-population averaging."""
    pooled = [row for row in rows if row["scope"] == "pooled" and row["interval_type"] == "noisy"]
    for metric, ylabel, filename in (
        ("snr_improvement_db", "SNR improvement (dB)", "snr_improvement.png"),
        ("output_rmse_mv", "Output RMSE (mV)", "rmse.png"),
        ("centered_snr_improvement_db", "Mean-centered SNR improvement (dB)", "filter_order_comparison.png"),
    ):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        for axis, (record, channel) in zip(axes.flat, [(r, c) for r in REFERENCE_RECORDS for c in ("MLII", "V1")]):
            for order in (2, 4, 6):
                selected = sorted([row for row in pooled if row["reference_record"] == record
                                   and row["channel"] == channel and row["order"] == order],
                                  key=lambda row: row["nominal_snr_db"])
                axis.plot([row["nominal_snr_db"] for row in selected], [row[metric] for row in selected],
                          marker="o", label=f"Order {order}")
            if "improvement" in metric:
                axis.axhline(0, color="black", linewidth=0.7)
            axis.set(title=f"Reference {record}, {channel}", ylabel=ylabel,
                     xlabel="Nominal NST SNR (dB)", xticks=SNR_LEVELS)
            axis.grid(alpha=0.2)
            axis.legend()
        fig.suptitle("Noisy intervals pooled by samples — 0.5–40 Hz, notch disabled")
        fig.tight_layout()
        fig.savefig(output / filename, dpi=130)
        plt.close(fig)


def run_benchmark(cache, output, mains_experiment=False, mains_frequency=50, mains_amplitude=0.1):
    """Evaluate both documented leads, all SNRs, and orders under fixed conditions."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    all_rows, clean_rows, mains_rows, pair_metadata = [], [], [], []
    for reference in REFERENCE_RECORDS:
        for snr in SNR_LEVELS:
            for channel in ("MLII", "V1"):
                pair = load_pair(cache, reference, snr, channel)
                pair_metadata.append(pair.metadata)
                for order in (2, 4, 6):
                    engine = OrderComparisonFilter(pair.sampling_frequency, order=order)
                    rows, controls, filtered = evaluate_recording(pair.reference, pair.observed, engine)
                    identity = {"reference_record": reference, "observed_record": pair.metadata["observed_record"],
                                "nominal_snr_db": snr, "channel": channel, "units": "mV",
                                "sampling_frequency": pair.sampling_frequency,
                                "order": order, "notch_frequency": None}
                    all_rows.extend({**identity, **row} for row in rows)
                    if snr == SNR_LEVELS[0]:
                        clean_identity = {key: value for key, value in identity.items()
                                          if key not in ("observed_record", "nominal_snr_db")}
                        clean_rows.extend({**clean_identity, **row} for row in controls)
                    if order == 4:
                        # Slice AFTER whole-record processing. Show a noisy ten-second
                        # window and PSD of the first complete noisy interval.
                        directory = output / "examples" / f"{pair.metadata['observed_record']}_{channel}"
                        start, stop = int(330 * pair.sampling_frequency), int(340 * pair.sampling_frequency)
                        save_comparison_plots(pair.observed[start:stop], filtered[start:stop], engine,
                                              directory, reference=pair.reference[start:stop])
                        # Replace the short-window PSD with a 120-second interval PSD.
                        fig, axis = plt.subplots(figsize=(10, 5))
                        section = slice(int(300 * pair.sampling_frequency), int(420 * pair.sampling_frequency))
                        for label, values in (("Reference", pair.reference), ("Observed (initial offset corrected)", pair.observed),
                                              ("Filtered", filtered)):
                            frequencies, density = engine.power_spectral_density(values[section])
                            axis.semilogy(frequencies, np.maximum(density, np.finfo(float).tiny), label=label)
                        axis.set(xlabel="Frequency (Hz)", ylabel="PSD (mV²/Hz)",
                                 title=f"{identity['observed_record']} {channel}, 300–420 s, order 4, no notch")
                        axis.legend()
                        axis.grid(alpha=0.2)
                        fig.tight_layout()
                        fig.savefig(directory / "psd_comparison.png", dpi=130)
                        plt.close(fig)
                if mains_experiment:
                    time = np.arange(len(pair.observed)) / pair.sampling_frequency
                    contaminated = pair.observed + mains_amplitude * np.sin(2 * np.pi * mains_frequency * time)
                    for notch in (None, mains_frequency):
                        engine = OrderComparisonFilter(pair.sampling_frequency, order=4, notch_frequency=notch)
                        rows, _, _ = evaluate_recording(pair.reference, contaminated, engine)
                        mains_rows.extend({**identity, "order": 4, "notch_frequency": notch,
                                           "scenario": "controlled_added_mains", "mains_frequency": mains_frequency,
                                           "mains_peak_amplitude_mv": mains_amplitude, **row} for row in rows)
            print(f"Evaluated {reference}, nominal {snr:+d} dB (both channels; orders 2/4/6).")
    save_rows(output, "measurements", all_rows)
    save_rows(output, "reference_distortion", clean_rows)
    if mains_rows:
        save_rows(output, "mains_experiment", mains_rows)
    (output / "summary.json").write_text(json.dumps(result_summary(all_rows, mains_rows), indent=2,
                                                    allow_nan=False) + "\n", encoding="utf-8")
    summary_plots(all_rows, output)
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "wfdb": wfdb.__version__, "datasets": VERSION},
        "pairs": pair_metadata, "cache_manifest": cache_manifest(cache),
        "configuration": {"records": REFERENCE_RECORDS, "nominal_snr_db": SNR_LEVELS,
                          "channels": ["MLII", "V1"], "orders": [2, 4, 6],
                          "highpass_hz": 0.5, "lowpass_hz": 40, "notch_default": None,
                          "mains_experiment": mains_experiment,
                          "mains_frequency_hz": mains_frequency if mains_experiment else None,
                          "mains_peak_amplitude_mv": mains_amplitude if mains_experiment else None},
        "methodology": {
            "intervals": "[0,300) s learning; [300,420) noisy; alternate 120 s; keep last partial interval.",
            "alignment": "No shift/resampling/gain fit. Audit annotation differences, verify quiet waveform shape; remove initial fixed NST header offset.",
            "filtering": "Filter full records before interval selection; no transition or boundary samples excluded.",
            "metrics": "Absolute original-reference metrics plus secondary separately mean-centered interval/pooled metrics; no filtered target.",
            "pooling": "Recompute using concatenated samples of each interval type, rather than averaging dB.",
            "timing": "Full-record validation/copy/filter wall seconds, repeated in interval rows; do not sum repeated timings.",
            "nonfinite": "JSON null / CSV blank for infinity or undefined metrics (including perfect-match input SNR).",
            "mains": "Optional controlled sinusoid with and without notch; not evidence of intrinsic dataset mains contamination.",
            "waveform_figures": "Order 4 no notch, 330–340 s; plotted relative time 0–10 s. PSD uses 300–420 s.",
        },
        "limitations": ["Only two underlying ECG reference recordings; variants/channels/intervals are not independent patients.",
                        "Preconstructed NST records primarily contain electrode-motion contamination, not separate pure bw/ma experiments.",
                        "Nominal NST SNR uses QRS/noise calibration, unlike these whole-sample reference metrics.",
                        "Noise-free means no added fluctuating electrode noise; retained offsets and real ECG artifacts remain.",
                        "Research rhythm-analysis prototype; no general clinical validation or cardiovascular risk prediction."],
        "rows": {"measurements": len(all_rows), "reference_distortion": len(clean_rows), "mains_experiment": len(mains_rows)},
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/benchmark"))
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--offline", action="store_true", help="Require cache; never access the network")
    parser.add_argument("--mains-experiment", action="store_true", help="Separate controlled mains/notch experiment")
    parser.add_argument("--mains-frequency", type=int, choices=[50, 60], default=50)
    parser.add_argument("--mains-amplitude", type=float, default=0.1, help="Controlled sinusoid peak amplitude in mV")
    args = parser.parse_args()
    if not np.isfinite(args.mains_amplitude) or args.mains_amplitude <= 0:
        parser.error("Mains amplitude must be finite and positive.")
    try:
        cache = cache_datasets(args.cache_dir, download=not args.offline)
        if args.download_only:
            # Validate downloaded data now instead of deferring failures to analysis.
            for reference in REFERENCE_RECORDS:
                for snr in SNR_LEVELS:
                    for channel in ("MLII", "V1"):
                        load_pair(cache, reference, snr, channel)
            print("Cached and verified 14 paired-dataset records (42 files).")
        else:
            report = run_benchmark(cache, args.output_dir, args.mains_experiment,
                                   args.mains_frequency, args.mains_amplitude)
            print(f"Saved benchmark in {args.output_dir}; row counts: {report['rows']}.")
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Benchmark failed: {error}\n")


if __name__ == "__main__":
    main()
