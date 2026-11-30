"""Reproduce fixed baseline training/CV and one held-out evaluation.

Run --smoke first: a small training-only plumbing check, with separate artifacts.
"""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from src.dataset_builder import file_hash
from src.feature_extraction import FEATURE_COLUMNS
from src.model_evaluation import classification_metrics, subgroup_metrics
from src.model_training import (cross_validate_models, fit_timed, load_verified_splits,
                                make_models, save_and_verify, select_features, smoke_sample)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def make_plots(root, comparison, cv, patients, importance, coefficients, truth, outputs):
    """Plots summarize fixed predictions; they never change models or thresholds."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for axis, row in zip(axes.flat, comparison.itertuples()):
        ConfusionMatrixDisplay(np.array([[row.tn, row.fp], [row.fn, row.tp]]),
                               display_labels=["N", "abnormal"]).plot(ax=axis, colorbar=False)
        axis.set_title(row.model)
    axes.flat[-1].set_visible(False)
    save_figure(fig, root / "confusion_matrices.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, (_, scores) in outputs.items():
        fpr, tpr, _ = roc_curve(truth, scores)
        precision, recall, _ = precision_recall_curve(truth, scores)
        axes[0].plot(fpr, tpr, label=name)
        axes[1].plot(recall, precision, label=name)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=.4)
    axes[0].set(xlabel="False positive rate", ylabel="Sensitivity", title="Held-out ROC")
    axes[1].axhline(np.mean(truth), color="black", linestyle="--", alpha=.4)
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Held-out precision-recall")
    for axis in axes:
        axis.legend(fontsize=7)
    save_figure(fig, root / "roc_precision_recall.png")
    fig, axis = plt.subplots(figsize=(11, 5))
    comparison.set_index("model")[["f1", "balanced_accuracy", "average_precision", "auroc"]].plot.bar(ax=axis)
    axis.set(title="Held-out performance; model already selected by training CV", ylim=(0, 1.05))
    axis.tick_params(axis="x", rotation=20)
    save_figure(fig, root / "model_performance.png")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for axis, metric in zip(axes, ("f1", "balanced_accuracy", "average_precision")):
        grouped = cv.groupby("model")[metric]
        means = grouped.mean()
        axis.bar(range(len(means)), means, yerr=grouped.std(), capsize=3)
        axis.set(xticks=range(len(means)), xticklabels=means.index,
                 title=f"Training grouped CV: {metric}", ylim=(0, 1.12))
        axis.tick_params(axis="x", rotation=70)
    save_figure(fig, root / "cross_validation.png")
    for table, column, filename, title in (
            (importance, "importance", "forest_feature_importance.png", "Training-fitted RF impurity importance"),
            (coefficients, "coefficient", "logistic_coefficients.png", "Training-fitted LR coefficients per standardized feature")):
        fig, axes = plt.subplots(1, 2, figsize=(14, 8))
        for axis, (name, subset) in zip(axes, table.groupby("model", sort=True)):
            subset = subset.sort_values(column)
            axis.barh(subset.feature, subset[column])
            axis.set_title(name)
        fig.suptitle(title + "\nAssociation is not causality or clinical significance")
        save_figure(fig, root / filename)
    fig, axis = plt.subplots(figsize=(13, 6))
    patients.pivot(index="patient_id", columns="model", values="f1").plot.bar(ax=axis)
    axis.set(title="Held-out abnormal-class F1 by patient (correlated beats)", ylim=(0, 1.05), ylabel="F1")
    axis.tick_params(axis="x", rotation=30)
    save_figure(fig, root / "per_patient_performance.png")


def train_models(dataset_directory="results/dataset", output_directory=None, model_directory=None, *, smoke=False):
    root = Path(output_directory or ("results/ml/smoke" if smoke else "results/ml"))
    model_root = Path(model_directory or ("models/smoke" if smoke else "models"))
    root.mkdir(parents=True, exist_ok=True)
    model_root.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    train, test, manifest = load_verified_splits(dataset_directory)
    missing_counts = {"train": int(select_features(train).isna().sum().sum()),
                      "test": int(select_features(test).isna().sum().sum())}
    # Only training rows enter the smoke. Never report its results as held-out performance.
    if smoke:
        train = smoke_sample(train)
    prototypes = make_models(trees=5 if smoke else 100, jobs=4)
    print(f"{'Smoke (training only)' if smoke else 'Full run'}: {len(train)} training beats; grouped CV starting.", flush=True)
    cv, cv_summary, selected, folds = cross_validate_models(train, prototypes, max_folds=3 if smoke else 5)
    cv.to_csv(root / "cross_validation_results.csv", index=False)
    cv_summary.to_csv(root / "cross_validation_summary.csv", index=False)
    write_json(root / "cv_folds.json", folds)
    # Persist selection BEFORE any model sees held-out predictions or performance.
    decision = {"selected_model": selected, "selection_source": "training patient-grouped CV only",
                "criterion": "Descending mean abnormal F1, then balanced accuracy, then AP; name breaks exact ties.",
                "threshold": "Classifier default predict rule; no threshold tuning",
                "folds": len(folds), "smoke": smoke}
    write_json(root / "selection.json", decision)
    print(f"CV complete ({len(folds)} folds); selected {selected}. Refitting fixed configurations.", flush=True)
    X, y = select_features(train), train.class_label.to_numpy()
    evaluation_frame = train if smoke else test
    X_eval, truth = select_features(evaluation_frame), evaluation_frame.class_label.to_numpy()
    comparisons, patient_tables, symbol_tables, importance, coefficients = [], [], [], [], []
    outputs, persistence, configurations = {}, {}, {}
    for name, prototype in prototypes.items():
        model = clone(prototype)
        elapsed = fit_timed(model, X, y)
        begin = perf_counter()
        prediction = model.predict(X_eval)
        scores = model.predict_proba(X_eval)[:, 1]
        inference = perf_counter() - begin
        metrics = classification_metrics(truth, prediction, scores)
        comparisons.append({"model": name, "selected": name == selected, "training_seconds": elapsed,
                            "inference_seconds": inference,
                            **{k: v for k, v in metrics.items() if k != "confusion_matrix"}})
        patients, symbols = subgroup_metrics(evaluation_frame, prediction, scores, name)
        patient_tables.append(patients)
        symbol_tables.append(symbols)
        outputs[name] = prediction, scores
        persistence[name] = {"path": str(model_root / f"{name}.joblib"),
                             "sha256": save_and_verify(model, model_root / f"{name}.joblib", X_eval),
                             "reload_exact_predictions_probability_atol_1e_minus14": True}
        if name == selected:
            persistence["selected_model"] = {"path": str(model_root / "selected_model.joblib"),
                "sha256": save_and_verify(model, model_root / "selected_model.joblib", X_eval),
                "reload_exact_predictions_probability_atol_1e_minus14": True}
        classifier = model.named_steps["classifier"]
        configurations[name] = classifier.get_params(deep=False)
        if name.startswith("forest"):
            importance.extend({"model": name, "feature": feature, "importance": float(value)}
                              for feature, value in zip(FEATURE_COLUMNS, classifier.feature_importances_))
        if name.startswith("logistic"):
            coefficients.extend({"model": name, "feature": feature, "coefficient": float(value)}
                                for feature, value in zip(FEATURE_COLUMNS, classifier.coef_[0]))
        print(f"  {name}: fitted and reload verified ({elapsed:.2f} s).", flush=True)
    comparison = pd.DataFrame(comparisons).merge(cv_summary, on="model", validate="one_to_one")
    patient_table, symbol_table = pd.concat(patient_tables), pd.concat(symbol_tables)
    importance_table, coefficient_table = pd.DataFrame(importance), pd.DataFrame(coefficients)
    comparison.to_csv(root / "model_comparison.csv", index=False)
    patient_table.to_csv(root / "per_patient_metrics.csv", index=False)
    symbol_table.to_csv(root / "per_annotation_metrics.csv", index=False)
    importance_table.to_csv(root / "feature_importance.csv", index=False)
    coefficient_table.to_csv(root / "logistic_coefficients.csv", index=False)
    prediction_table = evaluation_frame[["recording_id", "patient_id", "rpeak_sample", "annotation_index",
                                          "annotation_sample", "annotation_symbol", "class_label"]].copy()
    for name, (predicted, scores) in outputs.items():
        prediction_table[f"{name}_prediction"] = predicted
        prediction_table[f"{name}_probability"] = scores
    prediction_table.to_csv(root / ("training_smoke_predictions.csv" if smoke else "test_predictions.csv"), index=False)
    make_plots(root, comparison, cv, patient_table, importance_table, coefficient_table, truth, outputs)
    source = Path(dataset_directory)
    coverage = {"source": str(source / "dataset_summary.json"),
                "note": "Detection/annotation coverage is separate from conditional classification metrics."}
    for stem in ("coverage_by_class", "coverage_by_symbol"):
        table = pd.read_csv(source / f"{stem}.csv")
        table.to_csv(root / f"detection_{stem}.csv", index=False)
    summary = {**decision, "evaluation_partition": "resubstitution smoke; not held out" if smoke else "fixed held-out test",
               "feature_columns": list(FEATURE_COLUMNS), "train_rows": len(train), "evaluation_rows": len(evaluation_frame),
               "train_patients": int(train.patient_id.nunique()), "evaluation_patients": int(evaluation_frame.patient_id.nunique()),
               "original_patient_overlap": 0, "original_missing_feature_cells": missing_counts,
               "entirely_missing_training_features": X.columns[X.isna().all()].tolist(),
               "empty_feature_policy": "SimpleImputer(median, keep_empty_features=True): all-missing fit columns use 0; never drop columns.",
               "software": {"python": platform.python_version(), **{name: version(name) for name in
                            ("numpy", "scipy", "pandas", "scikit-learn", "joblib", "matplotlib")}},
               "data_hashes": {name: manifest[f"{name}_sha256"] for name in ("train", "test")},
               "input_manifest_sha256": file_hash(source / "split_manifest.json"),
               "configurations": configurations, "models": persistence, "detection_coverage": coverage,
               "results": comparison.to_dict(orient="records"),
               "confusion_matrices": {row.model: [[row.tn, row.fp], [row.fn, row.tp]]
                                      for row in comparison.itertuples()},
               "total_seconds": perf_counter() - start,
               "limitations": ["Offline binary heartbeat classification; not diagnosis or future cardiovascular disease risk.",
                   "Metrics apply only to matched, included annotation types with complete heartbeat windows.",
                   "Only 36 training and 9 held-out patients; correlated beats and rare subtypes limit generalization.",
                   "Fixed patient holdout, conditional detection selection bias and no external validation.",
                   "No threshold tuning, calibration, SMOTE, deep learning, SHAP or feature selection.",
                   "Impurity importance favors some correlated/continuous predictors; coefficients and importance are not causal.",
                   "Single-run timing includes predict and predict_proba; excludes signal processing."]}
    write_json(root / "evaluation_summary.json", summary)
    write_json(model_root / "model_metadata.json", summary)
    print(f"Complete: {root}; {len(comparison)} configurations; outputs and persisted predictions verified.", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dataset-directory", default="results/dataset")
    parser.add_argument("--output-directory")
    parser.add_argument("--model-directory")
    arguments = parser.parse_args()
    train_models(arguments.dataset_directory, arguments.output_directory, arguments.model_directory, smoke=arguments.smoke)
