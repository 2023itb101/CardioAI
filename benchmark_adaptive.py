"""Compare fixed and adaptive offline filters on synthetic ECG and cached NST."""
from dataclasses import asdict
import json
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_rpeaks import select_matches
from src.adaptive_preprocessing import filter_adaptively
from src.dataset_loader import load_pair
from src.evaluation import evaluation_intervals
from src.preprocessing import ECGFilterEngine
from src.rpeak_detection import detect_rpeaks, load_beat_annotations, match_metrics, match_rpeaks
from src.signal_quality import reference_metrics


def synthetic_cases():
    fs = 360
    time = np.arange(30 * fs) / fs
    peaks = np.rint(np.arange(.7, 29.7, .82) * fs).astype(int)
    clean = np.zeros_like(time)
    for peak in peaks:
        t = time - peak / fs
        clean += (np.exp(-.5 * (t / .012) ** 2)
                  - .23 * np.exp(-.5 * ((t + .025) / .009) ** 2)
                  + .22 * np.exp(-.5 * ((t - .23) / .055) ** 2))
    drift = .65 * np.sin(2 * np.pi * .25 * time)
    mains = .45 * np.sin(2 * np.pi * 50 * time)
    random = np.random.default_rng(42).normal(0, .24, len(time))
    high = random - ECGFilterEngine(fs).filter(random).filtered
    for name, noise in (("clean", 0), ("drift", drift), ("mains_50", mains),
                        ("high_frequency", high), ("mixed", drift + mains + high)):
        yield name, fs, clean, clean + noise, peaks, None


def nst_cases():
    for record in ("118", "119"):
        for level in (-6, 0, 6, 12, 18, 24):
            pair = load_pair("data", record, level)
            peaks, _ = load_beat_annotations(Path("data/mitdb/1.0.0") / record, len(pair.reference))
            yield f"{record}/{level}", pair.sampling_frequency, pair.reference, pair.observed, peaks, record


def evaluate(case):
    name, fs, clean, raw, peaks, record = case
    fixed = ECGFilterEngine(fs).filter(raw).filtered
    default, default_decision = filter_adaptively(raw, fs)
    variants = [("fixed", fixed, None), ("adaptive", default.filtered, default_decision)]
    if record is None:
        optional, optional_decision = filter_adaptively(raw, fs, allow_notch=True)
        variants.append(("adaptive_notch_allowed", optional.filtered, optional_decision))
    intervals = None
    mask = np.ones(len(clean), dtype=bool)
    if record is not None:
        intervals = [item for item in evaluation_intervals(len(clean), fs)
                     if item["interval_type"] == "noisy"]
        mask[:] = False
        for interval in intervals:
            mask[interval["start_sample"]:interval["stop_sample"]] = True
    for method, output, decision in variants:
        detections = detect_rpeaks(output, fs, input_kind="filtered").rpeaks
        matches = match_rpeaks(peaks, detections, fs)
        if intervals is not None:
            matches = select_matches(matches, intervals)
        yield {"source": "nst" if record else "synthetic", "case": name, "method": method,
               **reference_metrics(clean[mask], output[mask]), **match_metrics(matches),
               **(asdict(decision) if decision else {"highpass_hz": .5, "lowpass_hz": 40.})}


def main():
    rows = [row for case in chain(synthetic_cases(), nst_cases()) for row in evaluate(case)]
    frame = pd.DataFrame(rows)
    output = Path("results/adaptive")
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "comparison.csv", index=False)
    summary = {}
    for source, cases in frame.groupby("source"):
        fixed = cases[cases.method.eq("fixed")].set_index("case")
        adaptive = cases[cases.method.eq("adaptive")].set_index("case")
        result = {"paired_cases": len(fixed)}
        for metric, sign in (("rmse", -1), ("f1_score", 1)):
            change = sign * (adaptive[metric] - fixed[metric])
            result[metric] = {"improved": int((change > 1e-10).sum()),
                              "worsened": int((change < -1e-10).sum()),
                              "tied": int((change.abs() <= 1e-10).sum()),
                              "mean_fixed": float(fixed[metric].mean()),
                              "mean_adaptive": float(adaptive[metric].mean())}
        summary[source] = result
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
