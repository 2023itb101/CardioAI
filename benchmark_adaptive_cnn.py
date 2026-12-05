"""Historical paired test of the frozen waveform CNN after adaptive filtering."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.adaptive_preprocessing import filter_adaptively
from src.dataset_builder import file_hash, read_primary_record
from src.external_validation import account_events, annotation_events, conditional_metrics, coverage
from src.label_mapping import exclusion_reason, map_annotation_symbol
from src.model_training import load_verified_splits
from src.preprocessing import ECGFilterEngine
from src.rpeak_detection import BEAT_SYMBOLS, detect_rpeaks
from src.segmentation import segment_heartbeats
from src.waveform_model import cnn_scores, make_cnn


def original_annotations(annotation, length):
    mapping = {}
    for symbol in set(annotation.symbol):
        mapped = map_annotation_symbol(symbol) is not None
        kind = "mapped_beat" if mapped else exclusion_reason(symbol)
        if kind not in {"paced_beat", "unknown_beat"} and not mapped:
            kind = "unmappable_beat" if symbol in BEAT_SYMBOLS else "non_beat"
        mapping[symbol] = {"kind": kind, "canonical_symbol": symbol if mapped else None,
                           "meaning": "Original MIT-BIH event", "rationale": "Reuse original beat mapping",
                           "source": "https://physionet.org/static/lightwave/doc/annotations.html"}
    return annotation_events(annotation.sample, annotation.symbol, length, mapping)


def score_windows(filtered, checkpoint, model):
    peaks = detect_rpeaks(filtered, 360, input_kind="filtered").rpeaks
    segments = segment_heartbeats(filtered, peaks, 360)
    windows = pd.DataFrame({"rpeak_sample": peaks, "window_stage": "incomplete_window",
                            "prediction": np.nan, "score": np.nan})
    complete = windows.rpeak_sample.isin(segments.rpeaks)
    if complete.any() and len(peaks) >= 2:
        scores = cnn_scores(model, segments.heartbeats, checkpoint["mean"], checkpoint["scale"])
        windows.loc[complete, "score"] = scores
        windows.loc[complete, "prediction"] = (scores > .5).astype(int)
        windows.loc[complete, "window_stage"] = "scored"
    elif complete.any():
        windows.loc[complete, "window_stage"] = "inference_blocked"
    return windows


def common_window_metrics(fixed, adaptive):
    key = ["recording_id", "annotation_index"]
    shared = fixed.loc[fixed.stage.eq("scored"), key].merge(
        adaptive.loc[adaptive.stage.eq("scored"), key], validate="one_to_one")
    return {name: conditional_metrics(events.merge(shared, on=key, validate="one_to_one"))
            for name, events in (("fixed", fixed), ("adaptive", adaptive))}


def add_stress_drift(raw):
    """Apply Milestone 10's synthetic drift profile on the original grid in mV."""
    return raw + .65 * np.sin(2 * np.pi * .25 * np.arange(len(raw)) / 360)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress-drift", action="store_true",
                        help="Separate historical replay with added 0.25 Hz, 0.65 mV drift.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    _, test, manifest = load_verified_splits()
    checkpoint_path = Path("data/waveform_cnn.pt")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = make_cnn()
    model.load_state_dict(checkpoint["state"])
    model.eval()
    all_events = {"fixed": [], "adaptive": []}
    all_detections = {"fixed": [], "adaptive": []}
    decisions = []
    rows = []
    for record in sorted(test.recording_id.unique()):
        raw, annotation, audit = read_primary_record(Path("data/mitdb/1.0.0"), record)
        patient = audit["patient_id"]
        expected = test[test.recording_id.eq(record)]
        annotations = original_annotations(annotation, len(raw))
        if args.stress_drift:
            raw = add_stress_drift(raw)
        adaptive, decision = filter_adaptively(raw, 360)
        fixed = ECGFilterEngine(360).filter(raw)
        decisions.append({"recording_id": record, "patient_id": patient, **asdict(decision)})
        for name, result in (("fixed", fixed), ("adaptive", adaptive)):
            windows = score_windows(result.filtered, checkpoint, model)
            events, detections = account_events(annotations, windows, record, patient)
            if name == "fixed" and not args.stress_drift:
                keys = ["annotation_index", "annotation_sample", "rpeak_sample", "class_label"]
                scored = events.loc[events.stage.eq("scored"), keys]
                if len(scored) != len(expected) or len(scored.merge(expected[keys], on=keys)) != len(expected):
                    raise ValueError(f"Fixed branch differs from the original holdout rows for {record}")
            all_events[name].append(events)
            all_detections[name].append(detections)
            rows.append({"method": name, "patient_id": patient, "recording_id": record,
                         **coverage(events, detections), **conditional_metrics(events)})
    pooled_events = {name: pd.concat(frames, ignore_index=True) for name, frames in all_events.items()}
    summary = {}
    for name, events in pooled_events.items():
        detections = pd.concat(all_detections[name], ignore_index=True)
        summary[name] = {"coverage": coverage(events, detections), "metrics": conditional_metrics(events)}
    if not args.stress_drift:
        previous = json.loads(Path("results/waveform/holdout.json").read_text())["cnn"]
        if any(summary["fixed"]["metrics"][key] != previous[key]
               for key in ("n_beats", "tp", "fp", "tn", "fn")):
            raise ValueError("Fixed-filter baseline differs from the saved CNN holdout results.")
    output = Path("results/adaptive_cnn")
    if args.stress_drift:
        output = output / "stress_drift"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).drop(columns="confusion_matrix").to_csv(output / "per_patient.csv", index=False)
    pd.DataFrame(decisions).to_csv(output / "filter_decisions.csv", index=False)
    payload = {"study": "Historical patient holdout. Fixed Milestone 10 rules and frozen waveform CNN.",
               "added_drift": {"hz": .25, "peak_mv": .65} if args.stress_drift else None,
               "changed_filter_records": sum(item["highpass_hz"] != .5 or item["lowpass_hz"] != 40.
                                             or item["notch_hz"] is not None for item in decisions),
               "threshold": .5, "notch_allowed": False, "checkpoint_sha256": file_hash(checkpoint_path),
               "test_sha256": manifest["test_sha256"], "holdout_patients": int(test.patient_id.nunique()),
               "branches": summary, "common_expert_beats": common_window_metrics(**pooled_events)}
    (output / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({name: {key: branch["metrics"][key] for key in ("recall", "fp", "f1")}
                      | {"end_to_end": branch["coverage"]["end_to_end_abnormal_capture"]}
                      for name, branch in summary.items()}))


if __name__ == "__main__":
    main()
