"""Training-only feature EDA; descriptive label/count reporting for the holdout."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_dataset import write_json
from src.dataset_builder import file_hash, validate_dataset
from src.feature_extraction import FEATURE_COLUMNS


def explore_dataset(directory="results/dataset"):
    root = Path(directory)
    manifest = json.loads((root / "split_manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("split_performed"):
        raise ValueError("EDA requires a completed full patient holdout, not the generation-only smoke dataset.")
    for stem in ("train", "test"):
        if file_hash(root / f"{stem}.csv") != manifest[f"{stem}_sha256"]:
            raise ValueError("Split-file hashes disagree with their manifest.")
    train = pd.read_csv(root / "train.csv", dtype={"recording_id": str})
    test = pd.read_csv(root / "test.csv", dtype={"recording_id": str})
    validate_dataset(train)
    validate_dataset(test)
    if set(train.patient_id) & set(test.patient_id):
        raise ValueError("Patient overlap prevents valid EDA/holdout reporting.")
    # Only counts/metadata from test: no test feature distributions/correlations.
    train_features = train[list(FEATURE_COLUMNS)]
    units = pd.read_csv(root / "feature_definitions.csv").set_index("column")["units"].to_dict()
    statistics = train_features.describe().T
    statistics["missing_count"] = train_features.isna().sum()
    statistics["missing_percent"] = train_features.isna().mean() * 100
    statistics.to_csv(root / "feature_statistics.csv", index_label="feature")
    statistics[["missing_count", "missing_percent"]].to_csv(root / "feature_missing_values.csv", index_label="feature")
    corr = train_features.corr(min_periods=3)
    corr.to_csv(root / "train_feature_correlations.csv", index_label="feature")
    present = train_features.notna().astype(np.int64)
    (present.T @ present).to_csv(root / "train_correlation_pair_counts.csv", index_label="feature")
    fig, axis = plt.subplots(figsize=(12, 10))
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("lightgray")
    picture = axis.imshow(np.ma.masked_invalid(corr.to_numpy()), vmin=-1, vmax=1, cmap=cmap)
    axis.set(xticks=range(21), yticks=range(21), xticklabels=FEATURE_COLUMNS, yticklabels=FEATURE_COLUMNS,
             title="Training patients only — descriptive feature correlation")
    plt.setp(axis.get_xticklabels(), rotation=90, fontsize=8)
    plt.setp(axis.get_yticklabels(), fontsize=8)
    fig.colorbar(picture, ax=axis, label="Pearson r")
    fig.tight_layout()
    fig.savefig(root / "train_feature_correlations.png", dpi=130)
    plt.close(fig)
    for batch in range(3):
        columns = FEATURE_COLUMNS[batch * 7:(batch + 1) * 7]
        fig, axes = plt.subplots(3, 3, figsize=(13, 10))
        for axis, column in zip(axes.flat, columns):
            finite = train[column].dropna()
            if len(finite):
                edges = np.histogram_bin_edges(finite, bins=35)
                for label in (0, 1):
                    selected = train.loc[train.class_label == label, column].dropna()
                    if len(selected):
                        axis.hist(selected, bins=edges, histtype="step", density=True, label=f"Class {label}")
            axis.set(title=column, xlabel=units[column], ylabel="Density")
            axis.legend()
        for axis in list(axes.flat)[len(columns):]:
            axis.set_visible(False)
        fig.suptitle("Training patients only — class-conditional distributions; no resampling")
        fig.tight_layout()
        fig.savefig(root / f"train_feature_distributions_{batch + 1}.png", dpi=130)
        plt.close(fig)
    fig, axis = plt.subplots(figsize=(11, 5))
    axis.bar(FEATURE_COLUMNS, statistics["missing_percent"])
    axis.set(ylabel="Missing training values (%)", title="Training feature missingness — preserved, not imputed")
    plt.setp(axis.get_xticklabels(), rotation=90, fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "train_missing_values.png", dpi=130)
    plt.close(fig)
    label_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for axis, (name, frame) in zip(axes, (("All", pd.concat([train, test])), ("Train", train), ("Test", test))):
        counts = [int(frame.class_label.eq(label).sum()) for label in (0, 1)]
        axis.bar(["0: N", "1: selected abnormal"], counts)
        axis.set(title=f"{name}: {len(frame)} beats", ylabel="Heartbeat count")
        label_rows.extend({"split": name.lower(), "class_label": label, "count": count} for label, count in enumerate(counts))
    fig.tight_layout()
    fig.savefig(root / "class_distributions.png", dpi=130)
    plt.close(fig)
    pd.DataFrame(label_rows).to_csv(root / "class_distributions.csv", index=False)
    descriptive = pd.concat([train[["recording_id", "patient_id", "annotation_symbol"]],
                             test[["recording_id", "patient_id", "annotation_symbol"]]], ignore_index=True)
    symbols = descriptive.annotation_symbol.value_counts().sort_index()
    symbols.rename("count").to_csv(root / "annotation_symbol_distribution.csv", index_label="annotation_symbol")
    fig, axis = plt.subplots(figsize=(9, 4))
    axis.bar(symbols.index, symbols.to_numpy())
    axis.set(xlabel="Retained annotation symbol", ylabel="Heartbeat count", title="Descriptive labels across all patients")
    fig.tight_layout()
    fig.savefig(root / "annotation_symbols.png", dpi=130)
    plt.close(fig)
    patients = descriptive.groupby("patient_id").size().sort_index()
    patient_table = patients.rename("heartbeat_count").to_frame()
    patient_table["split"] = ["train" if patient in set(train.patient_id) else "test" for patient in patients.index]
    patient_table.to_csv(root / "heartbeat_counts_per_patient.csv", index_label="patient_id")
    fig, axis = plt.subplots(figsize=(14, 5))
    axis.bar(patients.index, patients.to_numpy(), color=["tab:blue" if patient in set(train.patient_id) else "tab:orange" for patient in patients.index])
    axis.set(ylabel="Supervised beat count", title="Descriptive patient counts — train blue, test orange")
    plt.setp(axis.get_xticklabels(), rotation=90, fontsize=7)
    fig.tight_layout()
    fig.savefig(root / "heartbeat_counts_per_patient.png", dpi=130)
    plt.close(fig)
    coverage = pd.read_csv(root / "coverage_by_class.csv")
    fig, axis = plt.subplots(figsize=(8, 4))
    x = np.arange(2)
    axis.bar(x - 0.18, coverage.detection_coverage, 0.36, label="Annotation matched")
    axis.bar(x + 0.18, coverage.retention_coverage, 0.36, label="Retained supervised window")
    axis.set(xticks=x, xticklabels=["0: N", "1: selected abnormal"], ylim=(0, 1), ylabel="Fraction of included expert annotations",
             title="Descriptive annotation-class coverage — selection bias remains")
    axis.legend()
    fig.tight_layout()
    fig.savefig(root / "annotation_coverage.png", dpi=130)
    plt.close(fig)
    write_json(root / "eda_manifest.json", {"feature_analysis_source": "train.csv only",
               "training_patients": train.patient_id.nunique(), "training_rows": len(train),
               "test_reporting": "Only counts, class/symbol composition, patient counts, schema checks and matching coverage; no test feature exploration.",
               "feature_columns": list(FEATURE_COLUMNS), "feature_statistics_rows": len(statistics),
               "preprocessing": "No scaling, imputation, oversampling or feature selection.",
               "train_sha256": manifest["train_sha256"], "test_sha256": manifest["test_sha256"]})
    print(f"Training-only EDA complete: {len(train)} beats, {train.patient_id.nunique()} patients, 21 features.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("results/dataset"))
    args = parser.parse_args()
    try:
        explore_dataset(args.dataset_dir)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"EDA failed: {error}\n")


if __name__ == "__main__":
    main()
