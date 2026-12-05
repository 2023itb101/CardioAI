"""Audit the existing MIT-BIH patient 212 and R-beat failures without refitting."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dataset_builder import file_hash, read_primary_record
from src.external_validation import account_events, annotation_events, coverage, frozen_windows, rate
from src.inference import ECGInput
from src.label_mapping import exclusion_reason, map_annotation_symbol
from src.model_evaluation import classification_metrics
from validate_external import new_run, read_json, software_versions, trusted_model, write_json, PROTOCOL_PATH

MODEL = "logistic_unweighted"
RECORD = "212"
ROOT = Path("data/mitdb/1.0.0")
SAVED = Path("results/ml")
DATASET = Path("results/dataset")
ANNOTATION_SOURCE = "https://physionet.org/physiobank/database/html/mitdbdir/records.htm"
FEATURES = ("previous_rr_ms", "local_std_rr_ms", "r_amplitude", "amplitude_peak_to_peak",
            "qrs_region_energy", "qrs_to_total_energy_ratio")
KEY = ["recording_id", "patient_id", "rpeak_sample", "annotation_index", "annotation_sample",
       "annotation_symbol", "class_label"]


def outcome_counts(frame):
    prediction, truth = frame.prediction, frame.class_label
    tp = int((truth.eq(1) & prediction.eq(1)).sum())
    fn = int((truth.eq(1) & prediction.eq(0)).sum())
    tn = int((truth.eq(0) & prediction.eq(0)).sum())
    fp = int((truth.eq(0) & prediction.eq(1)).sum())
    return {"scored": len(frame), "tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "correct_binary_rate": rate(tp + tn, len(frame)), "abnormal_sensitivity": rate(tp, tp + fn)}


def saved_evidence():
    paths = [SAVED / name for name in ("test_predictions.csv", "per_patient_metrics.csv",
                                       "per_annotation_metrics.csv", "cross_validation_results.csv",
                                       "cross_validation_summary.csv", "selection.json", "evaluation_summary.json")]
    predictions = pd.read_csv(paths[0], usecols=[*KEY, f"{MODEL}_prediction", f"{MODEL}_probability"],
                              dtype={"recording_id": str}).rename(
        columns={f"{MODEL}_prediction": "prediction", f"{MODEL}_probability": "score"})
    per_patient = pd.read_csv(paths[1]).query("model == @MODEL")
    per_symbol = pd.read_csv(paths[2]).query("model == @MODEL")
    cv_folds = pd.read_csv(paths[3]).query("model == @MODEL")
    cv_summary = pd.read_csv(paths[4]).query("model == @MODEL").iloc[0]
    selection, evaluation = read_json(paths[5]), read_json(paths[6])
    metrics = classification_metrics(predictions.class_label, predictions.prediction, predictions.score)
    saved_metrics = next(x for x in evaluation["results"] if x["model"] == MODEL)
    assert selection["selected_model"] == evaluation["selected_model"] == MODEL
    assert np.isclose(cv_folds.f1.mean(), cv_summary.cv_f1_mean, atol=1e-14, rtol=0)
    assert np.isclose(cv_folds.f1.std(ddof=1), cv_summary.cv_f1_std, atol=1e-14, rtol=0)
    for field in saved_metrics.keys() & metrics.keys():
        assert np.isclose(saved_metrics[field], metrics[field], rtol=0, atol=1e-14), field
    patient = predictions.loc[predictions.recording_id.eq(RECORD)]
    r_beats = predictions.loc[predictions.annotation_symbol.eq("R")]
    patient_outcome, r_outcome = outcome_counts(patient), outcome_counts(r_beats)
    patient_saved = per_patient.loc[per_patient.patient_id.eq(patient.patient_id.iloc[0])].iloc[0]
    symbol_saved = per_symbol.loc[per_symbol.annotation_symbol.eq("R")].iloc[0]
    assert (patient_outcome["tp"], patient_outcome["fn"]) == (patient_saved.tp, patient_saved.fn)
    assert (r_outcome["tp"], r_outcome["scored"]) == (symbol_saved.correct_binary_predictions, symbol_saved.n_beats)
    dashboard = Path("results/dashboard/verification.json")
    paths.append(dashboard)
    starting = {"model": MODEL, "patient_grouped_cv_folds": len(cv_folds), "cv_abnormal_f1_mean": float(cv_summary.cv_f1_mean),
                "cv_abnormal_f1_sample_sd": float(cv_summary.cv_f1_std), "holdout_metrics": metrics,
                "previous_dashboard_tests": read_json(dashboard)["automated_tests"]}
    return predictions, patient, r_beats, starting, paths


def subgroup_stages(predictions, output):
    """Reconcile stored detection and retention counts against saved scores for R."""
    audits = read_json(DATASET / "recording_audit.json")
    test_records = set(predictions.recording_id)
    rows = []
    patient_rows = []
    for audit in audits:
        record = audit["recording_id"]
        if record not in test_records:
            continue
        for by_symbol in audit["coverage_by_symbol"]:
            symbol = by_symbol["annotation_symbol"]
            if record != RECORD and symbol != "R":
                continue
            scored = predictions.loc[predictions.recording_id.eq(record) & predictions.annotation_symbol.eq(symbol)]
            expert, matched, retained = (by_symbol[k] for k in ("annotation_count", "matched_count", "retained_count"))
            assert len(scored) == retained
            row = {"recording_id": record, "patient_id": audit["patient_id"], "annotation_symbol": symbol,
                   "event_count": expert, "is_expert_beat": by_symbol["is_beat"], "matched": matched,
                   "unmatched_expert": expert - matched if by_symbol["is_beat"] else None,
                   "matched_without_complete_window": matched - retained if by_symbol["class_label"] is not None else None,
                   "annotation_exclusion": by_symbol["exclusion_reason"], **outcome_counts(scored)}
            if record == RECORD:
                patient_rows.append(row)
            if symbol == "R":
                rows.append(row)
    r_stages = pd.DataFrame(rows).sort_values(["patient_id", "recording_id"])
    r_outcomes = []
    for patient_id, records in predictions.groupby("patient_id", sort=True):
        scored_r = records.loc[records.annotation_symbol.eq("R")]
        source = r_stages.loc[r_stages.patient_id.eq(patient_id)]
        r_outcomes.append({"patient_id": patient_id, "records": ":".join(sorted(records.recording_id.unique())),
                           **{key: int(source[key].sum()) for key in (
                               "event_count", "matched", "unmatched_expert", "matched_without_complete_window")},
                           **outcome_counts(scored_r)})
    pd.DataFrame(patient_rows).to_csv(output / "patient_212_by_symbol.csv", index=False)
    pd.DataFrame(r_outcomes).to_csv(output / "r_outcomes_by_patient.csv", index=False)
    r_stages.to_csv(output / "r_stages_by_record.csv", index=False)
    return {key: int(r_stages[key].sum()) for key in ("event_count", "matched", "unmatched_expert",
                                                     "matched_without_complete_window", "scored", "tp", "fn")}


def replay_patient(patient, model, output):
    raw, source, source_audit = read_primary_record(ROOT, RECORD)
    mapping = {}
    for symbol in set(source.symbol):
        canonical = symbol if map_annotation_symbol(symbol) is not None else None
        kind = "mapped_beat" if canonical else exclusion_reason(symbol)
        mapping[symbol] = {"kind": kind, "canonical_symbol": canonical, "meaning": "MIT-BIH expert event",
                           "rationale": "Apply the original MIT-BIH beat and label policies.", "source": ANNOTATION_SOURCE}
    annotated = annotation_events(source.sample, source.symbol, len(raw), mapping)
    ecg = ECGInput(raw, 360, RECORD, "MLII", "mV", True, "MIT-BIH cached version 1.0.0")
    windows, filtered, segments, detection_status = frozen_windows(ecg, model)
    replay, detections = account_events(annotated, windows, RECORD, source_audit["patient_id"])
    scored = replay.loc[replay.stage.eq("scored"), [*KEY, "prediction", "score"]]
    overlap = patient.merge(scored, on=KEY, how="outer", suffixes=("_saved", "_replay"),
                            indicator=True, validate="one_to_one")
    same = overlap.loc[overlap._merge.eq("both")]
    error = (same.score_saved - same.score_replay).abs()
    disagreement = same.prediction_saved.ne(same.prediction_replay) | error.gt(1e-14)
    parity = {"overlap": len(same), "saved_only": int(overlap._merge.eq("left_only").sum()),
              "replay_only": int(overlap._merge.eq("right_only").sum()), "discrepancies": int(disagreement.sum()),
              "max_absolute_score_error": float(error.max()) if len(error) else None,
              "score_absolute_tolerance": 1e-14}
    if parity["saved_only"] or parity["replay_only"] or parity["discrepancies"]:
        write_json(output / "replay_discrepancy.json", parity)
        raise ValueError("Replay differs from saved predictions; inspect replay_discrepancy.json.")
    timing = []
    for symbol, rows in replay.groupby("annotation_symbol", sort=True):
        match = rows.matching_error_ms.dropna()
        timing.append({"symbol": symbol, "n_matched": len(match), "signed_mean_ms": match.mean(),
                       "absolute_median_ms": match.abs().median(), "absolute_max_ms": match.abs().max()})
    pd.DataFrame(timing).to_csv(output / "patient_212_match_timing.csv", index=False)
    replay.loc[replay.stage.ne("scored")].to_csv(output / "patient_212_unscored_events.csv", index=False)
    waveform_examples(patient, raw, filtered, segments, output)
    return {**parity, **coverage(replay, detections), "detector_status": detection_status,
            "boundary_windows": int(segments.skipped_boundary_count)}


def feature_summary(r_beats, output):
    features = pd.read_csv(DATASET / "test.csv", usecols=[*KEY, *FEATURES], dtype={"recording_id": str})
    combined = r_beats.merge(features, on=KEY, validate="one_to_one")
    assert len(combined) == len(r_beats)
    definitions = pd.read_csv(DATASET / "feature_definitions.csv").set_index("column")
    rows = []
    fig, ax = plt.subplots(figsize=(8.3, 4.2), layout="constrained")
    for scope, subset in (("R pooled", combined), ("R patient 212", combined.loc[combined.recording_id.eq(RECORD)]),
                          ("R other patients", combined.loc[combined.recording_id.ne(RECORD)])):
        for prediction, group in subset.groupby("prediction", sort=True):
            outcome = "TP" if prediction else "FN"
            for column in ("score", *FEATURES):
                values = group[column].dropna()
                row = {"group": scope, "outcome": outcome, "variable": column,
                       "unit": "unitless model score" if column == "score" else definitions.loc[column, "units"],
                       "n": len(group), "missing": len(group) - len(values)}
                for name, q in (("min", 0), ("p25", .25), ("median", .5), ("p75", .75), ("max", 1)):
                    row[name] = values.quantile(q) if len(values) else None
                rows.append(row)
    pd.DataFrame(rows).to_csv(output / "r_feature_and_score_distributions.csv", index=False)
    groups = [(record, label, combined.loc[combined.recording_id.eq(record) & combined.prediction.eq(prediction), "score"])
              for record in sorted(combined.recording_id.unique()) for prediction, label in ((0, "FN"), (1, "TP"))]
    ax.boxplot([values for _, _, values in groups],
               tick_labels=[f"{record}\n{len(values)} {label}" for record, label, values in groups],
               patch_artist=True, boxprops={"facecolor": "#b9dfe1"}, medianprops={"color": "#113950"})
    ax.axhline(.5, color="#bf5825", ls="--", lw=1, label="Default rule boundary")
    ax.set(ylim=(-.035, 1.035), ylabel="Abnormal score", xlabel="MIT-BIH held-out record and outcome",
           title="Internal MIT-BIH holdout · R-beat score distributions")
    ax.legend(loc="upper left")
    fig.savefig(output / "internal_r_scores.png", dpi=150)
    plt.close(fig)


def waveform_examples(patient, raw, filtered, segments, output):
    selectors = [("Normal · TN", "N", 0), ("R · FN", "R", 0), ("R · TP", "R", 1)]
    fig, axes = plt.subplots(1, len(selectors), sharey=True, figsize=(12, 3.7), layout="constrained")
    windows, metadata = [], []
    segment_pos = {int(peak): i for i, peak in enumerate(segments.rpeaks)}
    for ax, (label, symbol, prediction) in zip(axes, selectors, strict=True):
        group = patient.loc[patient.annotation_symbol.eq(symbol) & patient.prediction.eq(prediction)]
        group = group.sort_values(["score", "rpeak_sample"])
        if group.empty:
            ax.set_title(f"{label} · no examples")
            continue
        chosen = group.iloc[(len(group)-1)//2]
        center = int(chosen.rpeak_sample)
        start = int(segments.start_samples[segment_pos[center]])
        stop = int(segments.stop_samples[segment_pos[center]])
        indices = np.arange(start, stop)
        ms = (indices - center) / .36
        windows.append(pd.DataFrame({"example": label, "sample": indices, "relative_ms": ms,
                                     "raw_mV": raw[indices], "filtered_mV": filtered[indices]}))
        metadata.append({**chosen.to_dict(), "example": label, "group_size": len(group),
                         "window_start_sample": start, "window_stop_sample_exclusive": stop})
        ax.plot(ms, raw[indices], lw=1, color="#828995", label="Raw")
        ax.plot(ms, filtered[indices], lw=1.4, color="#087882", label="Filtered")
        ax.axvline(0, color="#243855", ls=":", label="Detection")
        ax.axvline((chosen.annotation_sample-center)/.36, color="#af522a", ls="--", label="Expert")
        ax.set(xlabel="Time from detection (ms)", title=f"{label} · score {chosen.score:.3f}")
    axes[0].set_ylabel("MLII amplitude (mV)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Internal MIT-BIH holdout · patient 212 representative windows")
    fig.savefig(output / "internal_212_waveforms.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(metadata).to_csv(output / "representative_windows.csv", index=False)
    pd.concat(windows, ignore_index=True).to_csv(output / "representative_waveforms.csv", index=False)


def run(output):
    begin = perf_counter()
    protocol = read_json(PROTOCOL_PATH)
    model = trusted_model(protocol)
    assert read_json(DATASET / "feature_columns.json") == protocol["feature_columns"]
    predictions, patient, r_beats, evidence, paths = saved_evidence()
    r_stages = subgroup_stages(predictions, output)
    replay = replay_patient(patient, model, output)
    feature_summary(r_beats, output)
    overlap = outcome_counts(patient.loc[patient.annotation_symbol.eq("R")])
    pa, r = outcome_counts(patient), outcome_counts(r_beats)
    paths += [DATASET / name for name in ("recording_audit.json", "test.csv", "feature_columns.json",
                                           "feature_definitions.csv", "split_manifest.json")]
    paths += [ROOT / f"{RECORD}.{extension}" for extension in ("hea", "atr", "dat")]
    write_json(output / "audit.json", {"status": "internal_holdout_audit", "external_evidence": False,
        "starting_evidence": evidence, "patient_212": pa, "r_beats": r, "r_stages": r_stages,
        "overlap": {**overlap, "share_of_r_false_negatives": rate(overlap["fn"], r["fn"]),
                    "share_of_patient_212_false_negatives": rate(overlap["fn"], pa["fn"])},
        "replay_212": replay, "selection_rule": "Lower median saved score within 212 N TN, R FN and R TP, sample breaks ties.",
        "command": [sys.executable, "audit_failures.py", *sys.argv[1:]],
        "software": software_versions(protocol), "sha256": {str(path): file_hash(path) for path in paths},
        "model_sha256": protocol["model_sha256"], "runtime_seconds": perf_counter() - begin})
    print(f"Internal audit · {output} · 212 {pa['tp']}/{pa['tp']+pa['fn']} abnormal; R {r['tp']}/{r['scored']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", help="Optional unique run name. Existing runs are refused.")
    args = parser.parse_args()
    try:
        run(new_run("audit", args.name))
    except (FileExistsError, ValueError) as error:
        parser.exit(2, f"{error}\n")
