"""Run the preregistered Semester VIII external ECG evaluation."""

import argparse
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb

from src.dataset_builder import file_hash
from src.external_cohort import TOKEN, original_input_hashes, read_external_record, review_manifest
from src.external_validation import bootstrap_patients, coverage, evaluate_record, summarize_groups
from src.inference import load_selected_model

OUTPUT_ROOT = Path("results/external_validation")
CACHE_ROOT = Path("data/external_validation")
PROTOCOL_PATH = OUTPUT_ROOT / "protocol_v1.json"
BLOCKER = ("No reviewed independent cohort documents native raw MLII at 360 Hz in calibrated mV, "
           "expert sample-level beat labels and verified patient grouping. The 360 Hz MIT-BIH ST Change "
           "release has generic channel names and unresolved patient grouping and MIT-BIH overlap.")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r} in {path}.")
            result[key] = value
        return result

    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys)


def new_run(kind, name=None):
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if name is None:
        return Path(mkdtemp(prefix=f"{kind}-", dir=OUTPUT_ROOT))
    if not TOKEN.fullmatch(name):
        raise ValueError("Use a plain run name without path separators.")
    output = OUTPUT_ROOT / f"{kind}-{name}"
    output.mkdir(exist_ok=False)
    return output


def software_versions(protocol):
    return {name: platform.python_version() if name == "python" else version(name) for name in protocol["software"]}


def trusted_model(protocol):
    if software_versions(protocol) != protocol["software"]:
        raise ValueError("Use the exact frozen Python and package versions recorded in the protocol.")
    if protocol["model_path"] != "models/selected_model.joblib":
        raise ValueError("The protocol must use the repository's trusted selected model.")
    if file_hash(protocol["model_path"]) != protocol["model_sha256"]:
        raise ValueError("The trusted model differs from the frozen protocol hash.")
    model, metadata = load_selected_model()
    if metadata["feature_columns"] != protocol["feature_columns"] or list(model.classes_) != protocol["class_order"]:
        raise ValueError("The model feature or class order disagrees with the protocol.")
    return model


def fixture_cohort(root):
    """Make waveforms only for smoke verification, using fixed analytic pulses."""
    root.mkdir(parents=True, exist_ok=False)
    cases = [("pulse_A", "fixture_A"), ("pulse_B", "fixture_A"), ("flat", "fixture_B")]
    records = []
    for index, (record, patient) in enumerate(cases):
        grid = np.arange(3600)
        peaks = np.arange(330, 3400, 360)
        samples = np.zeros(len(grid))
        if record != "flat":
            for j, p in enumerate(peaks):
                samples += (1 + 0.18*((j + index) % 2)) * np.exp(-0.5*((grid-p)/5)**2)
                samples -= 0.2 * np.exp(-0.5*((grid-p-13)/4)**2)
        wfdb.wrsamp(record, fs=360, units=["mV"], sig_name=["MLII"], p_signal=samples[:, None],
                    fmt=["16"], adc_gain=[10000], baseline=[0], write_dir=str(root))
        symbols = ["N", "R", "N", "/", "R", "N", "R", "N", "R"]
        wfdb.wrann(record, "atr", sample=peaks, symbol=symbols, write_dir=str(root))
        records.append({"recording_id": record, "patient_id": patient, "loader_development_exposure": False})
    definitions = {"N": ("mapped_beat", "N", "Synthetic normal label"),
                   "R": ("mapped_beat", "R", "Synthetic abnormal label"),
                   "/": ("paced_beat", None, "Synthetic excluded beat")}
    return {"cohort_id": "fixture", "release": "analytic-v1", "records": records,
            "source_url": "validate_external.py", "annotation_extension": "atr",
            "annotation_mapping": {symbol: {"kind": kind, "canonical_symbol": canonical, "meaning": meaning,
                                            "rationale": "Exercise the stated software branch only.",
                                            "source": "validate_external.py"}
                                   for symbol, (kind, canonical, meaning) in definitions.items()}}


def evaluate_cohort(root, manifest, model):
    expert_tables, peak_tables, record_audit = [], [], []
    previous_waveforms = set()
    originals = original_input_hashes()
    incomplete = False
    for entry in manifest["records"]:
        hashes = {}
        row = {"recording_id": entry["recording_id"], "patient_id": entry.get("patient_id"),
               "status": "excluded", "reason": entry.get("exclusion_reason"), "input_sha256": hashes}
        record_audit.append(row)
        if row["reason"]:
            row["status"] = "predeclared_exclusion"
            continue
        try:
            ecg, annotations = read_external_record(root, entry, manifest, hashes, originals)
        except FileNotFoundError as error:
            row.update(status="missing_input", reason=str(error))
            incomplete = True
            continue
        except (ValueError, TypeError, IndexError, OSError, EOFError) as error:
            row["reason"] = f"{type(error).__name__}: {error}"
            continue
        extension = manifest["annotation_extension"]
        payload = {value for name, value in hashes.items() if not name.endswith((".hea", f".{extension}"))}
        if payload & previous_waveforms:
            row.update(status="duplicate_input", reason="A waveform payload is shared with an earlier planned record.")
            incomplete = True
            continue
        previous_waveforms.update(payload)
        row.update(sample_count=len(ecg.samples), sampling_frequency_hz=ecg.sampling_frequency,
                   lead=ecg.lead, amplitude_unit=ecg.amplitude_unit)
        try:
            events, detections, stage = evaluate_record(ecg, annotations, row["patient_id"], model)
        except Exception as error:
            row.update(status="processing_error", reason=f"{type(error).__name__}: {error}")
            incomplete = True
            continue
        row.update(status="included", **stage, **coverage(events, detections))
        expert_tables.append(events)
        peak_tables.append(detections)
    return expert_tables, peak_tables, record_audit, incomplete


def plot_results(output, pooled, patients, title):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    matrix = np.array(pooled["confusion_matrix"])
    axes[0].imshow(matrix, cmap="Blues")
    for (row, column), count in np.ndenumerate(matrix):
        axes[0].text(column, row, str(count), ha="center", va="center",
                     color="white" if count and count > matrix.max()/2 else "#1a2940")
    classes = ["Normal", "Selected abnormal"]
    axes[0].set(xticks=[0, 1], yticks=[0, 1], xticklabels=classes, yticklabels=classes,
                xlabel="Predicted class", ylabel="Expert class", title="Scored matched windows")
    stage = ["Expert abnormal", "Matched", "Complete", "Scored", "Classified abnormal"]
    counts = [pooled["eligible_abnormal_expert_beats"], pooled["eligible_abnormal_expert_beats"] -
              pooled["eligible_abnormal_unmatched"], pooled["abnormal_complete_windows"],
              pooled["abnormal_beats"], pooled["tp"]]
    bars = axes[1].barh(stage[::-1], counts[::-1], color="#237d86")
    axes[1].bar_label(bars, padding=3)
    axes[1].set(xlim=(0, max(counts+[1])*1.2), xlabel="Count", title="Mapped abnormal beat coverage")
    fig.suptitle(title)
    fig.savefig(output / "coverage_and_confusion.png", dpi=150)
    plt.close(fig)
    if 1 <= len(patients) <= 35:
        fig, ax = plt.subplots(figsize=(8, max(3.2, len(patients)*0.34+1.6)), layout="constrained")
        for i, row in enumerate(patients):
            if row["recall"] is None:
                ax.text(0.03, i, "Undefined", va="center", color="#4a555e")
            else:
                ax.scatter(row["recall"], i, color="#237d86")
        ax.set(yticks=range(len(patients)),
               yticklabels=[f"{row['patient_id']}  (n={row['abnormal_beats']})" for row in patients],
               xlim=(-0.04, 1.04), ylim=(-0.55, len(patients)-0.45),
               xlabel="Conditional sensitivity", title=title)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25)
        fig.savefig(output / "patient_sensitivity.png", dpi=150)
        plt.close(fig)


def compare_holdout(pooled, events, manifest):
    saved = read_json("results/ml/evaluation_summary.json")
    metrics = next(item for item in saved["results"] if item["model"] == saved["selected_model"])
    comparison_keys = ("n_beats", "normal_beats", "abnormal_beats", "tn", "fp", "fn", "tp",
                       "recall", "specificity", "f1", "auroc", "average_precision")
    symbols = pd.read_csv("results/ml/per_annotation_metrics.csv")
    symbols = symbols.loc[symbols.model.eq(saved["selected_model"])]
    return {"holdout_patients": saved["evaluation_patients"], "external_patients": pooled["patients"],
            "mit_bih_holdout": {key: metrics[key] for key in comparison_keys},
            "external": {key: pooled[key] for key in comparison_keys},
            "external_cohort": {"release": manifest["release"], "acquisition_source": manifest["acquisition_source"],
                                "annotation_evidence": manifest["annotation_evidence"],
                                "record_selection": manifest["record_selection"]},
            "holdout_scored_symbol_support": dict(zip(symbols.annotation_symbol, symbols.n_beats, strict=True)),
            "external_scored_canonical_symbol_support": events.loc[events.stage.eq("scored"), "canonical_symbol"].value_counts().to_dict(),
            "interpretation": ("MIT-BIH uses selected approximately half-hour excerpts from 1975–1979 Beth Israel "
                               "ambulatory recordings. Compare source, annotation processes and label shares; "
                               "these descriptive differences do not identify a cause.")}


def findings_report(title, metrics, uncertainty):
    rows = [
        ("Accuracy", "accuracy", str(metrics["n_beats"])),
        ("Balanced accuracy", "balanced_accuracy", f"{metrics['normal_beats']} N / {metrics['abnormal_beats']} abnormal"),
        ("Precision", "precision", f"{metrics['precision_denominator']} predicted positive"),
        ("Sensitivity", "recall", f"{metrics['abnormal_beats']} scored abnormal"),
        ("Specificity", "specificity", f"{metrics['normal_beats']} scored N"),
        ("Abnormal F1", "f1", f"2TP + FP + FN = {metrics['f1_denominator']}"),
        ("Macro F1", "macro_f1", f"{metrics['macro_f1_normal_denominator']} N / {metrics['macro_f1_abnormal_denominator']} abnormal F1 denominators"),
        ("AUROC", "auroc", f"{metrics['normal_beats']} N / {metrics['abnormal_beats']} abnormal"),
        ("Average precision", "average_precision", f"{metrics['normal_beats']} N / {metrics['abnormal_beats']} abnormal"),
    ]
    text = [f"# {title}", "",
            f"{metrics['patients']} grouped patients, {metrics['records']} records and "
            f"{metrics['scored']} scored matched eligible beats.", "",
            "| Conditional metric | Estimate | Support |", "| --- | ---: | --- |"]
    for label, key, support in rows:
        value = metrics[key]
        text.append(f"| {label} | {'Undefined' if value is None else f'{value:.4f}'} | {support} |")
    text += ["", f"TN / FP / FN / TP = {metrics['tn']} / {metrics['fp']} / {metrics['fn']} / {metrics['tp']}.", "",
             f"The detector matched {metrics['matches']} of {metrics['expert_beats']} expert beats "
             f"with {metrics['unmatched_detections']} unmatched detections. "
             f"{metrics['unmatched_scored_positive']} of the unmatched detections scored positive and lack expert labels.",
             f"{metrics['eligible_complete_windows']} of {metrics['eligible_expert_beats']} mapped expert beats "
             f"had complete windows and {metrics['scored']} received scores.", "",
             f"End-to-end abnormal capture was {metrics['captured_abnormal']} of "
             f"{metrics['eligible_abnormal_expert_beats']} mapped abnormal expert beats. "
             f"This denominator includes {metrics['eligible_abnormal_unmatched']} unmatched abnormal beats "
             f"and {metrics['eligible_abnormal_matched_unscored']} matched abnormal beats without scores.", "",
             f"The patient bootstrap ran {uncertainty['replicates_run']} replicates. "
             "See metrics.json for endpoint support, the valid replicate counts and reasons for missing intervals.", "",
             "This is offline classification of selected expert beat categories. "
             "The endpoint cannot establish a patient diagnosis or prospective cardiovascular risk.", ""]
    return "\n".join(text)


def run(output, *, smoke=False, manifest_path=None, argv=()):
    start = perf_counter()
    protocol = read_json(PROTOCOL_PATH)
    write_json(output / "protocol.json", protocol)
    status = {"mode": "FIXTURE SMOKE" if smoke else "PRIMARY EXTERNAL", "status": "initializing",
              "external_evidence": False, "planned_records": 0, "attempted_records": 0,
              "included_records": 0, "included_patients": 0,
              "command": [sys.executable, "validate_external.py", *argv],
              "software": software_versions(protocol), "protocol_sha256": file_hash(PROTOCOL_PATH),
              "model_sha256": file_hash(protocol["model_path"]) if Path(protocol["model_path"]).is_file() else None}
    write_json(output / "status.json", status)
    try:
        if smoke:
            cache = CACHE_ROOT / output.name
            manifest = fixture_cohort(cache / "inputs")
            root = cache / "inputs"
        elif not manifest_path:
            raise ValueError(BLOCKER)
        else:
            manifest = review_manifest(read_json(manifest_path), protocol["protocol_id"])
            status["cohort_manifest_sha256"] = file_hash(manifest_path)
            root = CACHE_ROOT / manifest["cohort_id"] / manifest["release"]
        cache = CACHE_ROOT / output.name
        cache.mkdir(parents=True, exist_ok=True)
        write_json(cache / "cohort_manifest.json", manifest)
        status["cohort_manifest_snapshot_sha256"] = file_hash(cache / "cohort_manifest.json")
        status["cohort"] = {key: manifest[key] for key in ("cohort_id", "release", "source_url")}
        model = trusted_model(protocol)
        experts, peaks, audit, incomplete = evaluate_cohort(root, manifest, model)
        pd.DataFrame(audit).drop(columns="input_sha256").to_csv(output / "record_audit.csv", index=False)
        write_json(output / "record_audit.json", audit)
        status.update(planned_records=len(audit), attempted_records=sum(row["status"] != "predeclared_exclusion" for row in audit),
                      included_records=len(experts),
                      included_patients=len({row["patient_id"] for row in audit if row["status"] == "included"}))
        if incomplete or not experts:
            raise ValueError("Primary inputs are incomplete or processing failed; see record audit." if incomplete else
                             "No predeclared records passed objective eligibility checks; see record audit.")
        events, detections = pd.concat(experts, ignore_index=True), pd.concat(peaks, ignore_index=True)
        records = pd.DataFrame([row for row in audit if row["status"] == "included"])
        pooled, patients, symbols, classes = summarize_groups(events, detections, records)
        pooled["records"] = len(records)
        pooled["abnormal_complete_windows"] = classes[1]["eligible_complete_windows"]
        assert pooled["tp"] == pooled["captured_abnormal"] and pooled["scored"] == pooled["n_beats"]
        for name, rows in (("patient_metrics", patients), ("symbol_metrics", symbols), ("class_coverage", classes)):
            pd.DataFrame(rows).drop(columns="confusion_matrix", errors="ignore").to_csv(output / f"{name}.csv", index=False)
        events.to_csv(cache / "expert_events.csv.gz", index=False, compression="gzip")
        detections.to_csv(cache / "detections.csv.gz", index=False, compression="gzip")
        title = "Synthetic fixture workflow verification" if smoke else f"External validation · {manifest['cohort_id']}"
        plot_results(output, pooled, patients, title)
        if not smoke:
            write_json(output / "holdout_comparison.json", compare_holdout(pooled, events, manifest))
        uncertainty = bootstrap_patients(events, records.patient_id)
        write_json(output / "metrics.json", {"scope": title, "pooled": pooled, "uncertainty": uncertainty})
        status.update(status="fixture_verified" if smoke else "external_evaluated", external_evidence=not smoke)
        findings = findings_report(title, pooled, uncertainty)
    except (ValueError, FileNotFoundError) as error:
        status.update(status="fixture_failed" if smoke else "external_blocked", reason=str(error))
        findings = f"# {status['mode']} · blocked\n\n{error}\n\nNo aggregate performance estimates were produced.\n"
    status["runtime_seconds"] = perf_counter() - start
    (output / "findings.md").write_text(findings, encoding="utf-8")
    write_json(output / "status.json", status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Verify mechanics with synthetic WFDB fixtures.")
    mode.add_argument("--manifest", type=Path, help="Prospectively reviewed external cohort manifest.")
    parser.add_argument("--name", help="Optional unique run name. Existing runs are refused.")
    args = parser.parse_args()
    try:
        output = new_run("fixture" if args.smoke else "external", args.name)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    status = run(output, smoke=args.smoke, manifest_path=args.manifest, argv=sys.argv[1:])
    print(f"{status['status']} · {output}")
    if "reason" in status:
        print(status["reason"])
    return 0 if status["status"] in ("fixture_verified", "external_evaluated") else 2


if __name__ == "__main__":
    sys.exit(main())
