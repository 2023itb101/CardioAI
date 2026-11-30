"""Extract offline features from cached references 118/119, one named lead each."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd
import scipy
import wfdb

from demo_filter import json_safe
from src.dataset_loader import REFERENCE_RECORDS, cache_manifest, read_cached_record
from src.feature_extraction import (FEATURE_COLUMNS, METADATA_COLUMNS, MORPHOLOGY_FEATURE_COLUMNS,
                                    TEMPORAL_FEATURE_COLUMNS, extract_heartbeat_features, feature_definitions)
from src.hrv import hrv_definitions, hrv_from_rpeaks
from src.preprocessing import ECGFilterEngine
from src.rpeak_detection import detect_rpeaks
from src.segmentation import segment_heartbeats


def distribution_plots(frame, output, definitions):
    """Show all 21 features; ignore missing values only for plotting."""
    units = definitions.set_index("column")["units"].to_dict()
    groups = [("temporal_distributions", TEMPORAL_FEATURE_COLUMNS),
              ("morphology_distributions_1", MORPHOLOGY_FEATURE_COLUMNS[:7]),
              ("morphology_distributions_2", MORPHOLOGY_FEATURE_COLUMNS[7:])]
    for name, columns in groups:
        fig, axes = plt.subplots(3, 3, figsize=(13, 10))
        for axis, column in zip(axes.flat, columns):
            finite = frame[column].dropna()
            if len(finite):
                edges = np.histogram_bin_edges(finite, bins=35)
                for record, group in frame.groupby("recording_id", sort=True):
                    axis.hist(group[column].dropna(), bins=edges, histtype="step", label=str(record))
            axis.set(title=column, xlabel=units[column], ylabel="Heartbeat count")
            axis.legend()
            axis.grid(alpha=0.2)
        for axis in list(axes.flat)[len(columns):]:
            axis.set_visible(False)
        fig.suptitle("Descriptive beat distributions — two reference ECGs, correlated beats")
        fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=130)
        plt.close(fig)


def correlation_plot(frame, output):
    """Metadata never enters the feature correlation matrix. Missing stays missing."""
    features = frame[list(FEATURE_COLUMNS)]
    correlations = features.corr(method="pearson", min_periods=3)
    available = features.notna().astype(np.int64)
    counts = available.T @ available
    correlations.to_csv(output / "feature_correlations.csv", index_label="feature")
    counts.to_csv(output / "correlation_pair_counts.csv", index_label="feature")
    fig, axis = plt.subplots(figsize=(12, 10))
    color_map = plt.get_cmap("coolwarm").copy()
    color_map.set_bad("lightgray")
    picture = axis.imshow(np.ma.masked_invalid(correlations.to_numpy()), vmin=-1, vmax=1, cmap=color_map)
    axis.set(xticks=range(len(FEATURE_COLUMNS)), yticks=range(len(FEATURE_COLUMNS)),
             xticklabels=FEATURE_COLUMNS, yticklabels=FEATURE_COLUMNS,
             title="Pooled descriptive feature correlations — 2 ECGs; no inferential claims")
    plt.setp(axis.get_xticklabels(), rotation=90, fontsize=8)
    plt.setp(axis.get_yticklabels(), fontsize=8)
    fig.colorbar(picture, ax=axis, label="Pairwise Pearson r (missing cells gray)")
    fig.tight_layout()
    fig.savefig(output / "feature_correlations.png", dpi=130)
    plt.close(fig)


def annotated_heartbeat(segments, frame, record, channel, unit, output, qrs_pre_ms, qrs_post_ms):
    """First complete beat, selected without using an annotation label."""
    if frame.empty:
        return
    row = frame.iloc[0]
    fig, axis = plt.subplots(figsize=(10, 5))
    time = segments.relative_time_seconds * 1000
    axis.plot(time, segments.heartbeats[0], label="Filtered heartbeat")
    axis.axvspan(-qrs_pre_ms, qrs_post_ms, color="orange", alpha=0.2, label="Fixed QRS-energy region")
    axis.scatter([0], [row["r_amplitude"]], color="red", zorder=3, label="Detected R position")
    axis.axhline(row["amplitude_mean"], color="gray", linestyle="--", label="Window mean")
    axis.set(xlabel="Time from detected peak (ms)", ylabel=f"Amplitude ({unit})",
             title=f"{record} {channel}, original sample {int(row['rpeak_sample'])}; fixed region, not QRS duration")
    axis.text(0.02, 0.03, f"Discrete energy: {row['energy']:.5f} {unit}²\nQRS-region / total: {row['qrs_to_total_energy_ratio']:.4f}",
              transform=axis.transAxes)
    axis.legend(loc="upper right")
    axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / f"heartbeat_{record}_{channel}.png", dpi=130)
    plt.close(fig)


def run_demo(cache, output, *, channel="MLII", intervals_before=5, intervals_after=5,
             minimum_local_intervals=2, qrs_pre_ms=50, qrs_post_ms=50):
    """No noisy variants, labels, training, balancing or clinical NN inference."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frames, variability_rows, timings, audits, rr_records = [], [], [], [], []
    for name in REFERENCE_RECORDS:
        begin = perf_counter()
        record = read_cached_record(cache, "mitdb", name)
        index = record.sig_name.index(channel)
        fs, unit = float(record.fs), record.units[index]
        raw = record.p_signal[:, index]
        loaded = perf_counter()
        filtration = ECGFilterEngine(fs).filter(raw)
        filtered_at = perf_counter()
        detection = detect_rpeaks(filtration.filtered, fs, input_kind="filtered")
        detected_at = perf_counter()
        segments = segment_heartbeats(filtration.filtered, detection.rpeaks, fs)
        segmented_at = perf_counter()
        frame = extract_heartbeat_features(
            filtration.filtered, fs, detection.rpeaks, segments, name,
            signal_channel=channel, amplitude_unit=unit, intervals_before=intervals_before,
            intervals_after=intervals_after, minimum_local_intervals=minimum_local_intervals,
            qrs_pre_ms=qrs_pre_ms, qrs_post_ms=qrs_post_ms)
        featured_at = perf_counter()
        variability = hrv_from_rpeaks(detection.rpeaks, fs, recording_duration_seconds=len(raw) / fs)
        finished = perf_counter()
        frames.append(frame)
        variability_rows.append({"recording_id": name, "signal_channel": channel,
                                 "sampling_frequency_hz": fs, **variability})
        timings.append({"recording_id": name, "signal_channel": channel,
                        "load_seconds": loaded - begin, "filter_seconds": filtered_at - loaded,
                        "detection_seconds": detected_at - filtered_at, "segmentation_seconds": segmented_at - detected_at,
                        "feature_seconds": featured_at - segmented_at, "variability_seconds": finished - featured_at,
                        "total_pipeline_seconds": finished - begin})
        audits.append({"recording_id": name, "signal_channel": channel, "sample_count": len(raw),
                       "detected_peaks": len(detection.rpeaks), "feature_rows": len(frame),
                       "skipped_boundary_segments": segments.skipped_boundary_count,
                       "missing_feature_cells": int(frame[list(FEATURE_COLUMNS)].isna().sum().sum()),
                       "missing_by_feature": {column: int(frame[column].isna().sum()) for column in FEATURE_COLUMNS},
                       "qrs_regions_incomplete": int((~frame["qrs_region_complete"].astype(bool)).sum()),
                       "detection_status": detection.status})
        rr_records.append((name, detection.rr_milliseconds))
        annotated_heartbeat(segments, frame, name, channel, unit, output, qrs_pre_ms, qrs_post_ms)
        print(f"{name} {channel}: {len(frame)} feature rows; {len(detection.rr_milliseconds)} unvalidated RR intervals.")
    frame = pd.concat(frames, ignore_index=True)
    variability_frame = pd.DataFrame(variability_rows)
    frame.to_csv(output / "heartbeat_features.csv", index=False, na_rep="")
    variability_frame.to_csv(output / "recording_variability.csv", index=False, na_rep="")
    (output / "recording_variability.json").write_text(
        json.dumps([json_safe(row) for row in variability_rows], indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pd.DataFrame(timings).to_csv(output / "processing_times.csv", index=False)
    definitions = feature_definitions(unit)
    definitions.to_csv(output / "feature_definitions.csv", index=False)
    pd.DataFrame(hrv_definitions()).to_csv(output / "variability_definitions.csv", index=False)
    schema = {"metadata_columns": list(METADATA_COLUMNS), "feature_columns": list(FEATURE_COLUMNS),
              "definitions": definitions.to_dict("records"),
              "future_samples": "Next RR, previous/next ratio and default local future context require future beats; segmentation and zero-phase filtration are offline.",
              "missing_values": "Blank CSV / JSON null means undefined, unavailable or insufficient; never imputed."}
    (output / "feature_schema.json").write_text(json.dumps(schema, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    distribution_plots(frame, output, definitions)
    correlation_plot(frame, output)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, (name, rr) in zip(axes, rr_records):
        axis.hist(rr, bins=40)
        axis.set(title=f"{name} {channel} — RR, not validated NN", xlabel="Detected RR (ms)", ylabel="Interval count")
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "rr_histograms.png", dpi=130)
    plt.close(fig)
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "neurokit2": nk.__version__, "wfdb": wfdb.__version__},
        "records": audits, "total_feature_rows": len(frame), "predictive_feature_count": len(FEATURE_COLUMNS),
        "metadata_column_count": len(METADATA_COLUMNS),
        "configuration": {"signal_channel": channel, "filter": "default fourth-order high/low 0.5–40 Hz, notch disabled",
                          "detector": "neurokit, no internal cleaning/artifact correction", "segmentation_ms": [200, 400],
                          "local_intervals_before": intervals_before, "local_intervals_after": intervals_after,
                          "minimum_local_intervals": minimum_local_intervals, "qrs_region_ms": [-qrs_pre_ms, qrs_post_ms],
                          "variability_minimum_reporting_seconds": 300},
        "cache_manifest": [item for item in cache_manifest(cache) if item["file"].startswith("mitdb/")],
        "methodology": ["Only reference 118 and 119, one named lead each; no noisy variants or training examples.",
                        "Filter the full raw record once, detect once without further cleaning, segment, then extract.",
                        "Feature context uses the full original peak sequence, not only retained window centers.",
                        "Metadata columns and annotations are excluded from predictive candidates; no labels are loaded.",
                        "Amplitude moments are population moments; local RR SD and SDRR/SDNN are sample SD (ddof=1).",
                        "Energy is sum(x^2), sampling-rate dependent; divide by fs to approximate an amplitude-squared time integral.",
                        "Variability uses all detected RR intervals with no rejection/interpolation/normal-beat assumption.",
                        "SDNN and pNN50 remain missing here; SDRR and pRR50 describe unvalidated RR variability.",
                        "Clinical HRV requires validated NN and an appropriate contiguous acquisition protocol; duration flags alone do not establish validity.",
                        "Pipeline timings exclude plotting/writing and do not establish a real-time guarantee."],
        "limitations": ["Only two reference recordings; correlated beats are not independent patients.",
                        "Ectopy, false/missed detections, filtration changes and baseline affect extracted values.",
                        "Fixed QRS-energy region is not clinical QRS duration or delineation.",
                        "Future RR/context, post-peak samples and zero-phase filtration make this an offline pipeline.",
                        "Pooled correlations are descriptive and can reflect between-record differences and algebraic feature relationships.",
                        "No classification, balancing, training, clinical risk inference or cardiovascular risk prediction."],
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(frame)} rows, {len(FEATURE_COLUMNS)} features and recording variability in {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/features"))
    parser.add_argument("--channel", choices=["MLII", "V1"], default="MLII")
    parser.add_argument("--intervals-before", type=int, default=5)
    parser.add_argument("--intervals-after", type=int, default=5)
    parser.add_argument("--minimum-local-intervals", type=int, default=2)
    parser.add_argument("--qrs-pre-ms", type=float, default=50)
    parser.add_argument("--qrs-post-ms", type=float, default=50)
    args = parser.parse_args()
    try:
        run_demo(args.cache_dir, args.output_dir, channel=args.channel, intervals_before=args.intervals_before,
                 intervals_after=args.intervals_after, minimum_local_intervals=args.minimum_local_intervals,
                 qrs_pre_ms=args.qrs_pre_ms, qrs_post_ms=args.qrs_post_ms)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Feature demo failed: {error}\nIf the cache is missing, run .\\.venv\\Scripts\\python.exe benchmark_filters.py --download-only\n")


if __name__ == "__main__":
    main()
