"""Offline raw/filtered NeuroKit peak benchmark using only the existing cache."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import wfdb

from benchmark_filters import save_rows
from src.dataset_loader import (REFERENCE_RECORDS, SNR_LEVELS, VERSION, cache_datasets,
                                cache_manifest, load_pair, read_cached_record)
from src.evaluation import evaluation_intervals
from src.preprocessing import ECGFilterEngine, positive_number
from src.rpeak_detection import (BEAT_SYMBOLS, PeakMatches, detect_rpeaks, load_beat_annotations,
                                 match_metrics, match_rpeaks)
from src.segmentation import segment_heartbeats


def select_matches(matches, intervals):
    """Stratify full-record matches: TP/FN by expert time, FP by detected time.

    Never rematch around artificial interval boundaries. Each event is assigned
    once when intervals form a partition; matched detections follow their expert
    anchor even when the two samples straddle a boundary.
    """
    def included(indices):
        mask = np.zeros(len(indices), dtype=bool)
        for interval in intervals:
            mask |= (indices >= interval["start_sample"]) & (indices < interval["stop_sample"])
        return mask

    paired = included(matches.matched_reference)
    return PeakMatches(matches.matched_reference[paired], matches.matched_detected[paired],
                       matches.unmatched_reference[included(matches.unmatched_reference)],
                       matches.unmatched_detected[included(matches.unmatched_detected)],
                       matches.timing_errors_ms[paired])


def performance_rows(matches, sample_count, fs, stratify):
    """Full-record evaluation plus NST interval/pooled partitions if requested."""
    rows = [{"scope": "full", "interval_type": "all", "interval_index": None,
             "start_sample": 0, "stop_sample": sample_count, "evaluated_samples": sample_count,
             **match_metrics(matches)}]
    if not stratify:
        return rows
    intervals = evaluation_intervals(sample_count, fs)
    for interval in intervals:
        rows.append({"scope": "interval", **interval,
                     "evaluated_samples": interval["stop_sample"] - interval["start_sample"],
                     **match_metrics(select_matches(matches, [interval]))})
    for kind in ("learning_noise_free", "noisy", "noise_free"):
        selected = [interval for interval in intervals if interval["interval_type"] == kind]
        if selected:
            rows.append({"scope": "pooled", "interval_type": kind, "interval_index": None,
                         "start_sample": None, "stop_sample": None,
                         "evaluated_samples": sum(item["stop_sample"] - item["start_sample"] for item in selected),
                         **match_metrics(select_matches(matches, selected))})
    return rows


def summarize_performance(rows):
    """Pool event counts descriptively; correlated leads are not new patients."""
    noisy = [row for row in rows if row["scope"] == "pooled" and row["interval_type"] == "noisy"]
    micro_rows, changes = [], []
    for level in SNR_LEVELS:
        for variant in ("raw", "filtered"):
            selected = [row for row in noisy if row["nominal_snr_db"] == level and row["variant"] == variant]
            tp = sum(row["true_positives"] for row in selected)
            fp = sum(row["false_positives"] for row in selected)
            fn = sum(row["false_negatives"] for row in selected)
            micro_rows.append({"nominal_snr_db": level, "variant": variant,
                               "true_positives": tp, "false_positives": fp, "false_negatives": fn,
                               "precision": tp / (tp + fp) if tp + fp else 0.0,
                               "recall": tp / (tp + fn) if tp + fn else 0.0,
                               "f1_score": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0})
    for raw in (row for row in noisy if row["variant"] == "raw"):
        filtered = next(row for row in noisy if row["record"] == raw["record"]
                        and row["channel"] == raw["channel"] and row["variant"] == "filtered")
        changes.append({"record": raw["record"], "channel": raw["channel"],
                        "raw_f1": raw["f1_score"], "filtered_f1": filtered["f1_score"],
                        "f1_change": filtered["f1_score"] - raw["f1_score"]})
    return {"noisy_micro_counts": micro_rows, "case_changes": changes,
            "improved_cases": sum(row["f1_change"] > 0 for row in changes),
            "unchanged_cases": sum(row["f1_change"] == 0 for row in changes),
            "worsened_cases": sum(row["f1_change"] < 0 for row in changes),
            "interpretation": "Counts pooled over two reference records and both leads, not independent-patient validation."}


def example_plots(directory, raw, filtered, detections, segments, annotations, fs, is_reference):
    """Compare a fixed ten-second view, full-record RR, and first three windows."""
    directory.mkdir(parents=True, exist_ok=True)
    begin = 30 if is_reference else 330
    start, stop = int(begin * fs), int((begin + 10) * fs)
    time = np.arange(start, stop) / fs
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for axis, (variant, values) in zip(axes, (("raw", raw), ("filtered", filtered))):
        peak = detections[variant].rpeaks
        peak = peak[(peak >= start) & (peak < stop)]
        expert = annotations[(annotations >= start) & (annotations < stop)]
        axis.plot(time, values[start:stop], linewidth=0.8, label=variant)
        axis.scatter(peak / fs, values[peak], s=28, facecolors="none", edgecolors="red", label="Detected")
        axis.scatter(expert / fs, values[expert], s=22, marker="x", color="black", label="Expert beat")
        axis.set_ylabel("ECG (mV)")
        axis.legend(loc="upper right")
        axis.grid(alpha=0.2)
    axes[-1].set_xlabel("Original recording time (s)")
    fig.suptitle(directory.name + " — fixed display window, no peak relocation")
    fig.tight_layout()
    fig.savefig(directory / "ecg_peaks.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
    for axis, variant in zip(axes, ("raw", "filtered")):
        result = detections[variant]
        axis.plot(result.rpeaks[1:] / fs, result.rr_milliseconds, linewidth=0.6, label=variant)
        axis.set_ylabel("Detected RR (ms)")
        axis.legend()
        axis.grid(alpha=0.2)
    axes[-1].set_xlabel("Time of second detected peak (s)")
    fig.suptitle("Uncorrected RR — missed/extra beats and ectopy remain")
    fig.tight_layout()
    fig.savefig(directory / "rr_intervals.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
    for row, variant in enumerate(("raw", "filtered")):
        result = segments[variant]
        for index in range(3):
            axis = axes[row, index]
            if index < len(result.rpeaks):
                axis.plot(result.relative_time_seconds * 1000, result.heartbeats[index], linewidth=0.8)
                axis.set_title(f"{variant}: original peak {result.rpeaks[index]}")
            else:
                axis.set_title(f"{variant}: no complete segment")
            axis.axvline(0, color="red", linewidth=0.7)
            axis.set(xlabel="Time from detected peak (ms)", ylabel="ECG (mV)")
            axis.grid(alpha=0.2)
    fig.suptitle("First three complete detections per variant — not matched beat pairs")
    fig.tight_layout()
    fig.savefig(directory / "heartbeat_segments.png", dpi=130)
    plt.close(fig)


def comparison_plots(rows, output):
    """Per-record/channel figures across nominal noise, plus reference controls."""
    noisy = [row for row in rows if row["scope"] == "pooled" and row["interval_type"] == "noisy"]
    identities = [(record, channel) for record in REFERENCE_RECORDS for channel in ("MLII", "V1")]
    for key, title in (("precision", "Precision"), ("recall", "Recall"), ("f1_score", "F1 score")):
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
        for axis, (record, channel) in zip(axes.flat, identities):
            for variant in ("raw", "filtered"):
                selected = sorted([row for row in noisy if row["reference_record"] == record
                                   and row["channel"] == channel and row["variant"] == variant],
                                  key=lambda row: row["nominal_snr_db"])
                axis.plot([row["nominal_snr_db"] for row in selected], [row[key] for row in selected],
                          marker="o", label=variant)
            axis.set(title=f"{record} {channel}", xlabel="Nominal NST SNR (dB)", ylabel=title,
                     ylim=(0, 1.02), xticks=SNR_LEVELS)
            axis.legend()
            axis.grid(alpha=0.2)
        fig.suptitle(title + f" — pooled noisy intervals, {rows[0]['tolerance_ms']:g} ms tolerance")
        fig.tight_layout()
        fig.savefig(output / f"{key}_comparison.png", dpi=130)
        plt.close(fig)
    fig, axis = plt.subplots(figsize=(10, 5))
    controls = [row for row in rows if row["source"] == "reference" and row["scope"] == "full"]
    x = np.arange(len(identities))
    for shift, variant in ((-0.18, "raw"), (0.18, "filtered")):
        values = [next(row["f1_score"] for row in controls if row["reference_record"] == record
                       and row["channel"] == channel and row["variant"] == variant) for record, channel in identities]
        axis.bar(x + shift, values, 0.36, label=variant)
    axis.set(xticks=x, xticklabels=[f"{record} {channel}" for record, channel in identities],
             ylim=(0, 1.02), ylabel="F1 score", title="Original reference ECG controls, full recording")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / "reference_performance.png", dpi=130)
    plt.close(fig)


def run_benchmark(cache, output, tolerance_ms=150, pre_ms=200, post_ms=400):
    """Run predeclared defaults on all 14 records, two leads, raw and filtered."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, manifests, annotation_audits, alignment_audits = [], [], [], []
    with (output / "rr_intervals.csv").open("w", newline="", encoding="utf-8") as stream:
        rr_writer = csv.writer(stream)
        rr_writer.writerow(["run_id", "first_peak_sample", "second_peak_sample", "rr_seconds", "rr_milliseconds"])
        for reference in REFERENCE_RECORDS:
            record = read_cached_record(cache, "mitdb", reference)
            annotations, audit = load_beat_annotations(Path(cache) / "mitdb" / VERSION / reference, record.sig_len)
            annotation_audits.append(audit)
            for level in (None, *SNR_LEVELS):
                for channel in ("MLII", "V1"):
                    if level is None:
                        raw = record.p_signal[:, record.sig_name.index(channel)]
                        name, source, fs = reference, "reference", float(record.fs)
                    else:
                        pair = load_pair(cache, reference, level, channel)
                        raw, fs, source = pair.observed, pair.sampling_frequency, "nst"
                        name = pair.metadata["observed_record"]
                        alignment_audits.append(pair.metadata)
                    engine = ECGFilterEngine(fs)
                    filtration = engine.filter(raw)
                    detected, segmented = {}, {}
                    for variant, values in (("raw", raw), ("filtered", filtration.filtered)):
                        result = detect_rpeaks(values, fs, input_kind=variant, filter_raw=False)
                        segments = segment_heartbeats(values, result.rpeaks, fs, pre_ms=pre_ms, post_ms=post_ms)
                        matches = match_rpeaks(annotations, result.rpeaks, fs, tolerance_ms)
                        detected[variant], segmented[variant] = result, segments
                        run_id = f"{name}_{channel}_{variant}"
                        identity = {"run_id": run_id, "reference_record": reference, "record": name,
                                    "source": source, "nominal_snr_db": level, "channel": channel,
                                    "variant": variant, "sampling_frequency": fs, "units": "mV",
                                    "sample_count": len(values), "detected_count_full_recording": len(result.rpeaks),
                                    "reference_count_full_recording": len(annotations), "tolerance_ms": tolerance_ms,
                                    "average_heart_rate_bpm_full_recording": result.average_heart_rate_bpm,
                                    "detection_seconds_full_recording": result.processing_seconds,
                                    "filter_seconds_full_recording": filtration.processing_seconds if variant == "filtered" else 0.0,
                                    "complete_segments_full_recording": len(segments.rpeaks),
                                    "skipped_boundary_segments_full_recording": segments.skipped_boundary_count,
                                    "detection_status": result.status}
                        rows.extend({**identity, **measurement} for measurement in performance_rows(
                            matches, len(values), fs, stratify=source == "nst"))
                        manifests.append({**identity, "rpeaks": result.rpeaks.tolist(),
                                          "segmented_rpeaks": segments.rpeaks.tolist(),
                                          "pre_samples": segments.pre_samples, "post_samples": segments.post_samples})
                        rr_writer.writerows((run_id, int(first), int(second), float(seconds), float(milliseconds))
                                            for first, second, seconds, milliseconds in zip(result.rpeaks[:-1], result.rpeaks[1:],
                                                                                          result.rr_seconds, result.rr_milliseconds))
                    example_plots(output / "examples" / f"{name}_{channel}", raw, filtration.filtered,
                                  detected, segmented, annotations, fs, is_reference=source == "reference")
                print(f"Evaluated {reference}: {'reference' if level is None else f'nominal {level:+d} dB'}, both leads, raw/filtered.")
    save_rows(output, "metrics", rows)
    summary = summarize_performance(rows)
    save_rows(output, "noise_summary", summary["noisy_micro_counts"])
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "detections.json").write_text(json.dumps(manifests, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    comparison_plots(rows, output)
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "versions": {"python": platform.python_version(), "neurokit2": nk.__version__,
                     "numpy": np.__version__, "wfdb": wfdb.__version__, "dataset": VERSION},
        "configuration": {"sampling_frequency": 360, "method": "neurokit", "correct_artifacts": False,
                          "neurokit_cleaning": False, "filter": "default ECGFilterEngine 0.5–40 Hz, order 4 each stage",
                          "notch": None, "tolerance_ms": tolerance_ms, "pre_ms": pre_ms, "post_ms": post_ms},
        "annotation_audits": annotation_audits, "alignment_audits": alignment_audits,
        "cache_manifest": cache_manifest(cache),
        "methodology": {
            "annotation_source": "Current MIT-BIH reference atr for both reference and NST; do not relocate peaks to older NST annotation times.",
            "beat_symbols": sorted(BEAT_SYMBOLS),
            "matching": "Full-record chronological earliest-feasible one-to-one matching, inclusive tolerance; max count, not minimum timing error.",
            "stratification": "Reuse NST intervals; matched TP and FN assigned by expert time, unmatched FP by detection time; pooled counts sum intervals.",
            "preprocessing": "Full-record filtering once for filtered branch; raw branch direct; no NeuroKit cleaning, artifact correction or polarity adaptation.",
            "rr": "Consecutive full-record detections; rate = 60/mean(RR seconds); no ectopic rejection or RR across concatenated disjoint intervals.",
            "segmentation": "Round duration*fs/1000 half upward; [peak-pre,peak+post); copy complete windows only, no padding/warping.",
            "plot_selection": "Fixed 30–40 s reference and 330–340 s NST display; first 3 complete segments independently per variant.",
            "timing": "Full-record detection includes validation/copy; filtered branch separately reports prior filter timing; repeated rows must not be summed.",
            "undefined": "Zero precision/recall/F1 for zero denominators; null heart rate with fewer than two peaks; null timing errors with no matches.",
            "tuning": "Detector defaults, 150 ms tolerance and windows declared before evaluation; descriptive development benchmark, no independent validation claim.",
        },
        "limitations": ["Only two underlying reference ECGs; correlated channels/variants/intervals, primarily electrode-motion contamination.",
                        "Positive local maxima may miss inverted/biphasic or atypical QRS; fixed default detector, no polarity tuning.",
                        "Expert beat fiducials are not necessarily the same local maximum on every lead.",
                        "Raw branch intentionally bypasses recommended cleaning; filtered branch still has residual artifact and morphology changes.",
                        "A 150 ms tolerance can hide localization error; timing statistics include only matched events.",
                        "RR/heart rate and detected-centered segments include missed/extra beats and ectopy; not clinical measurements.",
                        "No independent clinical validation, feature extraction, HRV analysis, abnormality classification or risk prediction."],
        "output_counts": {"runs": len(manifests), "metric_rows": len(rows)},
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} metric rows and {len(manifests)} detection runs in {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/rpeaks"))
    parser.add_argument("--tolerance-ms", type=float, default=150)
    parser.add_argument("--pre-ms", type=float, default=200)
    parser.add_argument("--post-ms", type=float, default=400)
    args = parser.parse_args()
    try:
        for value, name in ((args.tolerance_ms, "Tolerance"), (args.pre_ms, "Pre-window"), (args.post_ms, "Post-window")):
            positive_number(value, name)
        cache = cache_datasets(args.cache_dir, download=False)
        run_benchmark(cache, args.output_dir, args.tolerance_ms, args.pre_ms, args.post_ms)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"R-peak benchmark failed: {error}\n")


if __name__ == "__main__":
    main()
