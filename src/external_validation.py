"""Evaluate frozen heartbeat inference against documented external events."""

from collections import Counter
from time import perf_counter

import numpy as np
import pandas as pd

from .feature_extraction import FEATURE_COLUMNS, extract_heartbeat_features
from .inference import compatibility_issues
from .label_mapping import map_annotation_symbol
from .model_evaluation import classification_metrics
from .preprocessing import ECGFilterEngine, validate_signal
from .rpeak_detection import detect_rpeaks, match_rpeaks, validate_peak_indices
from .segmentation import segment_heartbeats

FS = 360
TOLERANCE_MS = 150
SEED = 824
BOOTSTRAP_REPLICATES = 1000
MIN_BOOTSTRAP_PATIENTS = 5
EXCLUDED_KINDS = ("paced_beat", "unknown_beat", "unmappable_beat")
BEAT_KINDS = ("mapped_beat", *EXCLUDED_KINDS)
EVENT_COLUMNS = ("recording_id", "patient_id", "annotation_index", "annotation_sample",
                 "annotation_symbol", "kind", "canonical_symbol", "class_label",
                 "rpeak_sample", "matching_error_ms", "stage", "window_stage",
                 "prediction", "score")
METRICS = ("accuracy", "balanced_accuracy", "precision", "recall", "specificity",
           "f1", "macro_f1", "auroc", "average_precision")
INTERVAL_ENDPOINTS = ("recall", "specificity", "f1", "auroc", "average_precision",
                      "end_to_end_abnormal_capture")
STAGES = ("non_beat", "unmatched_expert", "excluded_annotation", "incomplete_window",
          "inference_blocked", "feature_contract_rejected", "scored")


def beat_mapping(mapping):
    """Require explicit event type and cited semantic equivalence for each code."""
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Supply the source annotation dictionary.")
    for symbol, entry in mapping.items():
        if (not isinstance(symbol, str) or not isinstance(entry, dict)
                or entry.get("kind") not in (*BEAT_KINDS, "non_beat")
                or any(not isinstance(entry.get(key), str) or not entry[key].strip()
                       for key in ("meaning", "rationale", "source"))):
            raise ValueError(f"Document event kind, meaning, rationale and official source for {symbol!r}.")
        canonical = entry.get("canonical_symbol")
        if entry["kind"] == "mapped_beat":
            if not isinstance(canonical, str) or map_annotation_symbol(canonical) is None:
                raise ValueError(f"{symbol!r} must map unambiguously to one supported project beat.")
        elif canonical is not None:
            raise ValueError(f"Excluded event {symbol!r} cannot be assigned a project label.")
    return mapping


def annotation_events(samples, symbols, sample_count, mapping):
    """Validate original annotation order and preserve the source row indices."""
    mapping = beat_mapping(mapping)
    samples = np.asarray(samples)
    symbols = list(symbols)
    validate_peak_indices(samples, sample_count)
    if len(samples) != len(symbols) or not len(samples) or np.any(samples[1:] < samples[:-1]):
        raise ValueError("Expert annotations must be nonempty, aligned and sorted on the source sample grid.")
    unsupported = sorted({str(symbol) for symbol in symbols if not isinstance(symbol, str) or symbol not in mapping})
    if unsupported:
        raise ValueError(f"Undocumented code(s) {unsupported}; establish beat versus non-beat semantics before matching.")
    events = []
    for index, (sample, symbol) in enumerate(zip(samples, symbols, strict=True)):
        entry = mapping[symbol]
        canonical = entry.get("canonical_symbol")
        events.append({"annotation_index": index, "annotation_sample": int(sample),
                       "annotation_symbol": symbol, "kind": entry["kind"],
                       "canonical_symbol": canonical,
                       "class_label": map_annotation_symbol(canonical) if canonical is not None else None})
    beats = [x["annotation_sample"] for x in events if x["kind"] in BEAT_KINDS]
    if not beats:
        raise ValueError("Expert annotations contain no documented beat events.")
    validate_peak_indices(beats, sample_count, reject_duplicates=True)
    return pd.DataFrame(events)


def frozen_windows(ecg, model):
    """Run the shared engines on the full grid and apply the fitted steps only."""
    problems = compatibility_issues(ecg)
    if problems:
        raise ValueError(" ".join(problems))
    engine = ECGFilterEngine(FS)
    raw = validate_signal(ecg.samples, engine.minimum_samples)
    filtered = engine.filter(raw).filtered
    detection = detect_rpeaks(filtered, FS, input_kind="filtered", filter_raw=False)
    segments = segment_heartbeats(filtered, detection.rpeaks, FS)
    features = extract_heartbeat_features(filtered, FS, detection.rpeaks, segments, ecg.recording_id,
                                         signal_channel=ecg.lead, amplitude_unit=ecg.amplitude_unit)
    windows = pd.DataFrame({"rpeak_sample": detection.rpeaks})
    windows["window_stage"] = "incomplete_window"
    windows["prediction"] = np.nan
    windows["score"] = np.nan
    complete = windows.rpeak_sample.isin(segments.rpeaks)
    if len(detection.rpeaks) < 2:
        windows.loc[complete, "window_stage"] = "inference_blocked"
    elif complete.any():
        if not np.array_equal(features.rpeak_sample, segments.rpeaks):
            raise RuntimeError("Feature rows disagree with the complete segmentation windows.")
        windows.loc[complete, "window_stage"] = "feature_contract_rejected"
        # The training helper select_features calls fit on a temporary schema.
        # Here the fitted pipeline validates the exact same allowlist itself.
        if not features.columns.duplicated().any() and set(FEATURE_COLUMNS).issubset(features.columns):
            inputs = features.loc[:, list(FEATURE_COLUMNS)]
            if all(pd.api.types.is_numeric_dtype(dtype) for dtype in inputs.dtypes):
                valid = ~np.isinf(inputs.to_numpy(dtype=float)).any(axis=1)
                if valid.any():
                    positions = np.flatnonzero(complete)[valid]
                    windows.loc[positions, "prediction"] = model.predict(inputs.loc[valid])
                    windows.loc[positions, "score"] = model.predict_proba(inputs.loc[valid])[:, 1]
                    windows.loc[positions, "window_stage"] = "scored"
    return windows, filtered, segments, detection.status


def account_events(annotations, windows, recording_id, patient_id):
    """Match all known beats before annotation gating and retain every event."""
    annotated_beats = annotations.loc[annotations.kind.isin(BEAT_KINDS)]
    matching = match_rpeaks(annotated_beats.annotation_sample.to_numpy(),
                            windows.rpeak_sample.to_numpy(), FS, TOLERANCE_MS)
    pairs = pd.DataFrame({"annotation_sample": matching.matched_reference,
                          "rpeak_sample": matching.matched_detected,
                          "matching_error_ms": matching.timing_errors_ms})
    events = annotations.merge(pairs, on="annotation_sample", how="left", validate="many_to_one")
    non_beat = events.kind.eq("non_beat")
    events.loc[non_beat, ["rpeak_sample", "matching_error_ms"]] = np.nan
    events = events.merge(windows, on="rpeak_sample", how="left", validate="many_to_one")
    events["stage"] = events.window_stage.fillna("unmatched_expert")
    events.loc[non_beat, "stage"] = "non_beat"
    excluded = events.kind.isin(EXCLUDED_KINDS)
    events.loc[excluded & events.rpeak_sample.notna(), "stage"] = "excluded_annotation"
    detections = windows.copy()
    detections["matched"] = ~detections.rpeak_sample.isin(matching.unmatched_detected)
    for table in (events, detections):
        table["recording_id"], table["patient_id"] = recording_id, patient_id
    return events.loc[:, list(EVENT_COLUMNS)], detections


def evaluate_record(ecg, annotations, patient_id, model):
    begin = perf_counter()
    windows, _, _, detection_status = frozen_windows(ecg, model)
    events, detections = account_events(annotations, windows, ecg.recording_id, patient_id)
    return events, detections, {"detection_status": detection_status,
                                "processing_seconds": perf_counter() - begin}


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def coverage(events, detections=None):
    """Partition expert events by stage and reconcile detection-side counts."""
    stage = Counter(events.stage)
    expert = int(events.kind.isin(BEAT_KINDS).sum())
    matched = int(events.rpeak_sample.notna().sum())
    eligible = events.loc[events.class_label.notna()]
    eligible_matched = int(eligible.rpeak_sample.notna().sum())
    eligible_complete = int((eligible.rpeak_sample.notna() & eligible.window_stage.ne("incomplete_window")).sum())
    positives = events.loc[events.class_label.eq(1)]
    captured = int((positives.stage.eq("scored") & positives.prediction.eq(1)).sum())
    scored = stage["scored"]
    assert expert == matched + stage["unmatched_expert"]
    assert len(events) == sum(stage[key] for key in STAGES)
    assert eligible_matched == sum(stage[key] for key in STAGES[3:])
    assert eligible_complete == sum(stage[key] for key in STAGES[4:])
    result = {"expert_beats": expert, "matches": matched, **{key: stage[key] for key in STAGES},
              "eligible_expert_beats": len(eligible), "eligible_matches": eligible_matched,
              "eligible_complete_windows": eligible_complete, "eligible_abnormal_expert_beats": len(positives),
              "eligible_abnormal_unmatched": int(positives.stage.eq("unmatched_expert").sum()),
              "eligible_abnormal_matched_unscored": int((positives.rpeak_sample.notna() & positives.stage.ne("scored")).sum()),
              "eligible_abnormal_scored": int(positives.stage.eq("scored").sum()), "captured_abnormal": captured,
              "detection_coverage": rate(matched, expert),
              "complete_window_retention": rate(eligible_complete, len(eligible)),
              "scored_retention": rate(scored, len(eligible)),
              "end_to_end_abnormal_capture": rate(captured, len(positives))}
    for kind in EXCLUDED_KINDS:
        subset = events.loc[events.kind.eq(kind)]
        result[kind] = len(subset)
        result[f"matched_{kind}"] = int(subset.rpeak_sample.notna().sum())
    if detections is not None:
        extra = detections.loc[~detections.matched.astype(bool)]
        assert len(detections) == matched + len(extra)
        assert int(detections.matched.sum()) == matched
        result.update(detections=len(detections), unmatched_detections=len(extra),
                      detection_precision=rate(matched, len(detections)),
                      unmatched_incomplete_windows=int(extra.window_stage.eq("incomplete_window").sum()),
                      unmatched_inference_blocked=int(extra.window_stage.eq("inference_blocked").sum()),
                      unmatched_feature_contract_rejected=int(extra.window_stage.eq("feature_contract_rejected").sum()),
                      unmatched_scored=int(extra.window_stage.eq("scored").sum()),
                      unmatched_scored_positive=int(extra.prediction.eq(1).sum()))
    return result


def conditional_metrics(events):
    """Return existing metrics with explicit, metric-specific support."""
    scored = events.loc[events.stage.eq("scored")]
    if scored.empty:
        metrics = dict.fromkeys(METRICS)
        metrics.update(n_beats=0, abnormal_beats=0, normal_beats=0,
                       tn=0, fp=0, fn=0, tp=0, confusion_matrix=[[0, 0], [0, 0]])
    else:
        metrics = classification_metrics(scored.class_label, scored.prediction, scored.score)
    n, normal, abnormal = (metrics[key] for key in ("n_beats", "normal_beats", "abnormal_beats"))
    tp, tn, fp, fn = (metrics[key] for key in ("tp", "tn", "fp", "fn"))
    metrics.update(accuracy_denominator=n, recall_denominator=abnormal, specificity_denominator=normal,
                   precision_denominator=tp + fp, f1_denominator=2*tp + fp + fn,
                   macro_f1_abnormal_denominator=2*tp + fp + fn, macro_f1_normal_denominator=2*tn + fp + fn)
    for key in ("balanced_accuracy", "auroc", "average_precision"):
        metrics[f"{key}_normal_support"], metrics[f"{key}_abnormal_support"] = normal, abnormal
    return metrics


def summarize_groups(events, detections, records):
    """Include every admitted patient, even when no class metric is defined."""
    pooled = {**coverage(events, detections), **conditional_metrics(events)}
    patients = []
    for patient in sorted(set(records.patient_id)):
        rows = events.loc[events.patient_id.eq(patient)]
        peaks = detections.loc[detections.patient_id.eq(patient)]
        patients.append({"patient_id": patient, "records": int(records.patient_id.eq(patient).sum()),
                         **coverage(rows, peaks), **conditional_metrics(rows)})
    symbols = []
    for symbol, rows in events.groupby("annotation_symbol", sort=True, dropna=False):
        scored = rows.loc[rows.stage.eq("scored")]
        correct = int(scored.prediction.eq(scored.class_label).sum())
        symbols.append({"annotation_symbol": symbol, "kind": rows.kind.iloc[0],
                        "class_label": None if rows.class_label.isna().all() else int(rows.class_label.iloc[0]),
                        **coverage(rows), "correct_binary_predictions": correct,
                        "binary_target_recall": rate(correct, len(scored))})
    classes = [{"class_label": label, **coverage(events.loc[events.class_label.eq(label)])}
               for label in (0, 1)]
    pooled["patients"] = len(patients)
    pooled["patients_supporting"] = {key: sum(row[key] is not None for row in patients)
                                      for key in (*METRICS, "detection_coverage", "detection_precision", "complete_window_retention",
                                                  "scored_retention", "end_to_end_abnormal_capture")}
    pooled["patients_with_any_scored_abnormal"] = sum(row["abnormal_beats"] > 0 for row in patients)
    pooled["patients_with_any_scored_normal"] = sum(row["normal_beats"] > 0 for row in patients)
    return pooled, patients, symbols, classes


def bootstrap_patients(events, patient_ids, replicates=BOOTSTRAP_REPLICATES):
    """Percentile intervals on pooled rates after resampling entire patients."""
    patient_ids = sorted(set(patient_ids))
    patient_frames = [events.loc[events.patient_id.eq(patient)] for patient in patient_ids]
    supporting = Counter()
    for group in patient_frames:
        scored = group.loc[group.stage.eq("scored"), "class_label"]
        supporting["recall"] += int(scored.eq(1).any())
        supporting["specificity"] += int(scored.eq(0).any())
        supporting["end_to_end_abnormal_capture"] += int(group.class_label.eq(1).any())
    reasons = {}
    for key in INTERVAL_ENDPOINTS:
        needed = ("recall", "specificity") if key in ("f1", "auroc", "average_precision") else (key,)
        if len(patient_ids) < MIN_BOOTSTRAP_PATIENTS or min(supporting[k] for k in needed) < MIN_BOOTSTRAP_PATIENTS:
            reasons[key] = "Requires at least five distinct included patients and five supporting each relevant true class."
    eligible = [key for key in INTERVAL_ENDPOINTS if key not in reasons]
    estimates = {key: [] for key in eligible}
    rng = np.random.default_rng(SEED)
    if eligible:
        for selection in rng.integers(len(patient_ids), size=(replicates, len(patient_ids))):
            drawn = pd.concat([patient_frames[i] for i in selection], ignore_index=True)
            metrics = {**conditional_metrics(drawn), **coverage(drawn)}
            for key in eligible:
                if metrics[key] is not None:
                    estimates[key].append(metrics[key])
    intervals = {}
    for key in INTERVAL_ENDPOINTS:
        values = estimates.get(key, [])
        enough = len(values) >= max(2, int(np.ceil(0.8 * replicates)))
        intervals[key] = {"supporting_patients": supporting[key] if key in supporting
                           else {"with_abnormal": supporting["recall"], "with_normal": supporting["specificity"]},
                          "valid_replicates": len(values),
                          "interval": np.percentile(values, [2.5, 97.5]).tolist() if enough else None,
                          "reason": None if enough else reasons.get(key, "Fewer than 80% valid replicates.")}
    return {"seed": SEED, "requested_replicates": replicates, "replicates_run": replicates if eligible else 0,
            "resampling_unit": "patient", "intervals": intervals}
